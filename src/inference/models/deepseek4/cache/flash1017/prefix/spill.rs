//! Conversations whose slot another one took, in host memory. The bytes are
//! those of a `--kv-persist` file and are checked the same way on return.
use super::*;

/// The most to keep on a Mac without room for all restore points.
pub(super) const TIGHT: u64 = 1 << 30;
/// Free memory and file cache that copies leave to everything else.
const LEFT_FREE: u64 = 4 << 30;

pub(super) struct Found {
    image: Vec<u8>,
    /// Continue from this point of a prompt that differs later on.
    at: Option<usize>,
    pub(super) depth: usize,
}

impl Found {
    pub(super) fn install(
        &self,
        cache: &mut Cache,
        input: &[u32],
        key: &Key,
        schedule: disk::Schedule,
    ) -> Result<bool> {
        disk::install(cache, &self.image, input, key, schedule, self.at)
    }
}

#[derive(Default)]
pub(super) struct Spill {
    /// Zero keeps nothing.
    pub(super) limit: u64,
    /// The one that waited longest comes first.
    images: Vec<Vec<u8>>,
}

fn bytes(image: &Vec<u8>) -> u64 {
    image.capacity() as u64
}

impl Spill {
    pub(super) fn clear(&mut self) {
        self.images.clear();
    }

    pub(super) fn put(&mut self, found: Found) {
        self.images.push(found.image);
    }

    /// Take out the state that reaches deepest into `input`, past `above`.
    pub(super) fn take(
        &mut self,
        input: &[u32],
        key: &Key,
        schedule: disk::Schedule,
        above: usize,
    ) -> Option<Found> {
        if !key.pictures.is_empty() {
            return None;
        }
        let depth = |image: &[u8]| -> Result<(usize, Option<usize>)> {
            let scope = schedule.scope(key);
            let (body, points) = super::super::image::split_points(image)?;
            let (end, shared) = super::super::image::shared_prompt(body, &scope, input)?;
            if shared == end && end < input.len() {
                return Ok((end, None));
            }
            let point = super::super::image::changed_depth(body, points, &scope, input)?;
            Ok((point, Some(point)))
        };
        let found = self.images.iter().enumerate();
        let found = found.filter_map(|(i, image)| depth(image).ok().map(|(n, at)| (n, i, at)));
        let (depth, i, at) = found.filter(|f| f.0 > above).max_by_key(|f| f.0)?;
        Some(Found { image: self.images.remove(i), at, depth })
    }

    /// Copy the last prompt of a slot that is about to be overwritten. Without
    /// room it is read again when it returns.
    pub(super) fn save(
        &mut self,
        cache: &Cache,
        turn: &Turn,
        schedule: disk::Schedule,
        returning: Option<&Found>,
    ) {
        if self.limit == 0 || turn.restore_only || !turn.key.pictures.is_empty() {
            return;
        }
        if let Err(error) = self.copy(cache, turn, schedule, returning) {
            tracing::debug!(%error, "conversation not kept for its return");
        }
    }

    fn copy(
        &mut self,
        cache: &Cache,
        turn: &Turn,
        schedule: disk::Schedule,
        returning: Option<&Found>,
    ) -> Result<()> {
        let end = turn.prompt.position;
        let tokens = cache.committed_tokens().get(..end).context("prompt was superseded")?;
        let scope = schedule.scope(&turn.key);
        let points = cache.points().iter().filter(|p| p.position <= end).count();
        let points = points.min(2 * disk::SAVED_POINTS);
        // Headers and digests stay far below 4 KiB; a token takes five bytes.
        let mut size = 4096 + 5 * end + points * (cache.plan().point_bytes() + 8);
        cache.plan().sections(end, true, |_, bytes| {
            size += bytes;
            Ok(())
        })?;
        let size = size as u64;
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        let free = crate::core::hardware::available_memory_bytes(&system).saturating_sub(LEFT_FREE);
        let held = |images: &[Vec<u8>]| images.iter().map(bytes).sum::<u64>();
        let before = held(&self.images);
        let out = returning.map_or(0, |found| bytes(&found.image));
        ensure!(out + size <= self.limit, "larger than the spill budget");
        // Room that older copies give back counts as free.
        ensure!(size <= free + before, "too little free memory");
        // This prompt replaces what it continues.
        self.images.retain(|image| {
            let shared = super::super::image::split_points(image)
                .and_then(|(body, _)| super::super::image::shared_prompt(body, &scope, tokens));
            !shared.is_ok_and(|(end, shared)| end == shared)
        });
        while !self.images.is_empty()
            && (out + held(&self.images) + size > self.limit
                || size > free + before - held(&self.images))
        {
            self.images.remove(0);
        }
        let mut image = Vec::new();
        image.try_reserve_exact(usize::try_from(size)?)?;
        disk::write(cache, &mut image, turn, schedule, size)?;
        self.images.push(image);
        Ok(())
    }
}

//! Synchronous conversation images, not layer blocks (the deepseek4_anchor
//! persistence model). One writer. Only the byte limit bounds the files; count
//! even the old destination and private pending file at write peak. Neither a
//! request nor the cache directory supplies the MAC key.
use super::*;
use crate::core::bounded_file::StableDirectory;
use rustix::fs::{openat, renameat, statat, unlinkat, AtFlags, Dir, FileType, Mode, OFlags};
use std::{
    ffi::CStr,
    fs::{File, Metadata},
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::MetadataExt,
    path::Path,
};

mod order;

const PENDING: &str = ".pending";
const MAGIC: &[u8; 8] = b"INKK1\0\x01\0";
const TAG: usize = 32;
const CHUNK: usize = 1 << 20;

/// RFC 2104 with a fixed-size independent 256-bit key, not a public hash of
/// the weights or of the file. The key never appears in a filename or receipt.
struct Mac {
    inner: Sha256,
    outer: Sha256,
}

impl Mac {
    fn new(key: &Hash) -> Self {
        let pad = |byte| {
            let mut block = [byte; 64];
            for (b, k) in block.iter_mut().zip(key) {
                *b ^= k;
            }
            Sha256::new().chain_update(block)
        };
        Self {
            inner: pad(0x36),
            outer: pad(0x5c),
        }
    }

    fn tag(self) -> Hash {
        self.outer
            .chain_update(self.inner.finalize())
            .finalize()
            .into()
    }

    fn write(&mut self, file: &mut File, bytes: &[u8]) -> Result<()> {
        for part in bytes.chunks(CHUNK) {
            self.inner.update(part);
            file.write_all(part)?;
        }
        Ok(())
    }

    fn read(&mut self, file: &mut File, bytes: &mut [u8]) -> Result<()> {
        for part in bytes.chunks_mut(CHUNK) {
            file.read_exact(part)?;
            self.inner.update(&*part);
        }
        Ok(())
    }

    fn expect(&mut self, file: &mut File, expected: &[u8]) -> Result<()> {
        let mut buf = [0; 4096];
        for part in expected.chunks(buf.len()) {
            self.read(file, &mut buf[..part.len()])?;
            ensure!(
                &buf[..part.len()] == part,
                "Inkling image identity or IDs differ"
            );
        }
        Ok(())
    }
}

struct Directory {
    root: File,
    budget: u64,
    key: Hash,
}

/// Clone handles to share one byte/count budget across a serial worker's lanes.
#[derive(Clone)]
pub struct Archive(Rc<Directory>);

/// Only the publishing ledger gets this receipt. Every writer, including
/// another lane, publishes a new inode by rename. Check change times as well
/// for in-place edits. This is never authority to *load* a frame without MAC.
pub(super) struct Publication {
    name: String,
    version: Metadata,
}

struct Entry {
    number: u64,
    bytes: u64,
    modified: (i64, i64),
}

impl Entry {
    fn name(&self) -> String {
        format!("{}.k1", self.number)
    }

    /// Ours only if it is exactly the name we would give it.
    fn number(name: &CStr) -> Option<u64> {
        let digits = name.to_str().ok()?.strip_suffix(".k1")?;
        let number = digits.parse::<u64>().ok()?;
        (number.to_string() == digits).then_some(number)
    }
}

fn uncached(_file: &File) -> Result<()> {
    // Streaming a second file-sized page cache would evade G2 admission.
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: F_NOCACHE takes an int and a live descriptor, not a pointer.
        if unsafe { libc::fcntl(_file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    Ok(())
}

impl Directory {
    fn open_entry(&self, name: &str) -> Result<File> {
        let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let file = File::from(openat(&self.root, name, flags, Mode::empty())?);
        ensure!(file.metadata()?.is_file(), "non-regular Inkling image");
        uncached(&file)?;
        Ok(file)
    }

    /// Sizes and times only: there may be more files than open descriptors.
    fn entries(&self) -> Result<Vec<Entry>> {
        let mut entries = Vec::new();
        for item in Dir::read_from(&self.root)? {
            let item = item?;
            let Some(number) = Entry::number(item.file_name()) else {
                continue;
            };
            let meta = statat(&self.root, item.file_name(), AtFlags::SYMLINK_NOFOLLOW)?;
            ensure!(
                FileType::from_raw_mode(meta.st_mode) == FileType::RegularFile,
                "non-regular Inkling image"
            );
            entries.push(Entry {
                number,
                bytes: meta.st_size.try_into()?,
                modified: (meta.st_mtime, meta.st_mtime_nsec),
            });
        }
        Ok(entries)
    }

    fn clear_pending(&self) -> Result<()> {
        match unlinkat(&self.root, PENDING, AtFlags::empty()) {
            Ok(()) | Err(rustix::io::Errno::NOENT) => Ok(()),
            Err(err) => Err(err.into()),
        }
    }

    /// Removes files until `bytes` more fit in the budget; keeps the rest.
    fn make_room(
        &self,
        entries: Vec<Entry>,
        bytes: u64,
        replacement: Option<u64>,
        new: Option<&order::Kept>,
    ) -> Result<Vec<Entry>> {
        let mut peak = entries
            .iter()
            .fold(u128::from(bytes), |n, e| n + u128::from(e.bytes));
        if peak <= u128::from(self.budget) {
            return Ok(entries);
        }
        let read = |e: &Entry| order::Kept::read(&self.open_entry(&e.name()).ok()?, e.bytes);
        let kept: Vec<_> = entries.iter().map(read).collect();
        let mut order: Vec<_> = order::ranks(&kept, new).into_iter().zip(entries).collect();
        // A file that can never fit goes before any that can.
        order.sort_by_key(|(rank, e)| (e.bytes <= self.budget, *rank, e.modified));
        let mut rest = Vec::with_capacity(order.len());
        for (_, entry) in order {
            if peak <= u128::from(self.budget) || Some(entry.number) == replacement {
                rest.push(entry);
                continue;
            }
            unlinkat(&self.root, entry.name(), AtFlags::empty())?;
            peak -= u128::from(entry.bytes);
        }
        self.root.sync_all()?;
        ensure!(
            peak <= u128::from(self.budget),
            "missing eligible Inkling spill eviction"
        );
        Ok(rest)
    }

    fn publish(
        &self,
        bytes: u64,
        same_prefix: impl Fn(&File) -> bool,
        new: Option<&order::Kept>,
        emit: impl FnOnce(&mut File) -> Result<()>,
    ) -> Result<Option<Publication>> {
        let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
        ensure!(
            bytes <= self.budget,
            "one saved state of this conversation takes {:.2} GiB, more than the limit of {:.2} GiB",
            gib(bytes),
            gib(self.budget)
        );
        let mut entries = self.entries()?;
        // Replaying the same prompt after reload must not evict an ancestor
        // to create a duplicate. This hint selects the file to REPLACE only;
        // it never permits reuse without writing or authenticating the body.
        let replacement = entries
            .iter()
            .filter(|e| e.bytes == bytes)
            .find(|e| self.open_entry(&e.name()).is_ok_and(|f| same_prefix(&f)))
            .map(|e| e.number);
        // The old same-prefix image remains committed until rename. Both it
        // and the pending image count at write peak; keep the old one if that
        // protected replacement cannot fit even after every other eviction.
        if replacement.is_some() && u128::from(bytes) * 2 > u128::from(self.budget) {
            return Ok(None);
        }
        entries = self.make_room(entries, bytes, replacement, new)?;
        let used: std::collections::HashSet<_> = entries.iter().map(|e| e.number).collect();
        let number = replacement
            .or_else(|| (0..).find(|n| !used.contains(n)))
            .context("missing Inkling spill destination")?;
        let destination = format!("{number}.k1");
        self.clear_pending()?;
        let flags =
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let mut file = File::from(openat(&self.root, PENDING, flags, Mode::RUSR | Mode::WUSR)?);
        let result = (|| {
            uncached(&file)?;
            emit(&mut file)?;
            ensure!(
                file.metadata()?.len() == bytes,
                "short Inkling persistence write"
            );
            file.sync_all()?;
            renameat(&self.root, PENDING, &self.root, &destination)?;
            self.root.sync_all()?;
            Ok(Some(Publication {
                name: destination.clone(),
                version: file.metadata()?,
            }))
        })();
        if result.is_err() {
            self.clear_pending()?;
        }
        result
    }
}

/// Header and ledger are regenerated by the consumer. The only parsed field
/// is a bounded candidate length. The tag covers that length, every control,
/// every original ID, the independently computed chain key, the complete
/// media binding when present, 48*6 planes and the last-logit journal.
/// Named text-only frames retain their exact G3 format. The consumer determines
/// whether the extra digest is required; no file chooses a shape or allocation.
struct Frame<'a> {
    identity: &'a [u8],
    session: Namespace,
    prefix: Hash,
    binding: Option<Hash>,
    ids: &'a [u32],
    layout: Layout,
}

impl<'a> Frame<'a> {
    fn new(
        t: &Target<'_>,
        identity: &'a [u8],
        session: Namespace,
        input: Prefix<'a>,
    ) -> Result<Self> {
        let layout = Layout::at(t, input.ids.len())?;
        Ok(Self {
            identity,
            session,
            prefix: input.keys(t.state.origin).1,
            binding: input.binding(),
            ids: input.ids,
            layout,
        })
    }

    fn bytes(&self) -> Result<u64> {
        [
            MAGIC.len(),
            8,
            self.identity.len(),
            self.session.bytes().len() + TAG,
            self.binding.as_ref().map_or(0, size_of_val),
            size_of_val(self.ids),
            self.layout.bytes,
            self.layout.journal,
            TAG,
        ]
        .into_iter()
        .try_fold(0u64, |a, b| {
            a.checked_add(b as u64)
                .context("Inkling disk extent overflow")
        })
    }

    fn same_prefix(&self, file: &File) -> bool {
        use std::os::unix::fs::FileExt;
        let mut keys = [0; 3 * TAG];
        let session = self.session.bytes();
        let end = session.len() + TAG;
        let bytes = end + self.binding.as_ref().map_or(0, size_of_val);
        file.read_exact_at(&mut keys[..bytes], (16 + self.identity.len()) as u64)
            .is_ok()
            && keys[..session.len()] == *session
            && keys[session.len()..end] == self.prefix
            && self.binding.is_none_or(|digest| keys[end..bytes] == digest)
    }

    fn emit(&self, key: &Hash, file: &mut File, views: &[&[u16]]) -> Result<()> {
        let mut mac = Mac::new(key);
        mac.write(file, MAGIC)?;
        mac.write(file, &(self.ids.len() as u64).to_le_bytes())?;
        mac.write(file, self.identity)?;
        mac.write(file, self.session.bytes())?;
        mac.write(file, &self.prefix)?;
        if let Some(binding) = &self.binding {
            mac.write(file, binding)?;
        }
        mac.write(file, bytemuck::cast_slice(self.ids))?;
        for view in views {
            mac.write(file, bytemuck::cast_slice(*view))?;
        }
        file.write_all(&mac.tag())?;
        Ok(())
    }

    fn load(
        &self,
        key: &Hash,
        file: &mut File,
        t: &mut Target<'_>,
        quota: usize,
    ) -> Result<Option<image::Storage>> {
        let mut mac = Mac::new(key);
        mac.inner.update(MAGIC);
        mac.inner.update((self.ids.len() as u64).to_le_bytes());
        mac.expect(file, self.identity)?;
        mac.expect(file, self.session.bytes())?;
        mac.expect(file, &self.prefix)?;
        if let Some(binding) = &self.binding {
            mac.expect(file, binding)?;
        }
        mac.expect(file, bytemuck::cast_slice(self.ids))?;
        let Some(mut image) = self.layout.stage(t, quota)? else {
            return Ok(None);
        };
        mac.read(file, image.data_mut()?)?;
        // G2's inactive rollback root has no readers at this settled boundary.
        // Verify before swapping it with the *valid* predecessor journal.
        t.state.staging.resize(self.layout.journal / 2, 0);
        mac.read(file, bytemuck::cast_slice_mut(&mut t.state.staging))?;
        let mut tag = [0; TAG];
        file.read_exact(&mut tag)?;
        ensure!(
            Sha256::digest(tag) == Sha256::digest(mac.tag()) && file.read(&mut [0])? == 0,
            "Inkling image authentication failed"
        );
        Ok(Some(image))
    }
}

pub(super) enum Snapshot<'a> {
    Live,
    Anchor(&'a Anchor),
    BeforeCue(&'a [u16]),
}

impl Frame<'_> {
    /// The cue journal contains the exact physical cells displaced by
    /// ASSISTANT. Stream those in place of the newer cells without trimming
    /// the live lane or copying a KV plane. The last-logit journal is older.
    fn before_cue<'a>(&self, t: &'a Target<'_>, journal: &'a [u16]) -> Result<Vec<&'a [u16]>> {
        let at = self.layout.position;
        ensure!(
            t.cursor == at + 1
                && t.state.previous == Some(self.prefix)
                && t.prefix_key() == extend(self.prefix, crate::core::inkling_encoding::ASSISTANT)
                && size_of_val(journal) == self.layout.journal,
            "stale Inkling image prompt journal"
        );
        let mut undo = t.state.undo.as_slice();
        let mut views = Vec::with_capacity(48 * 6 * 3 + 1);
        let ranges = t.slots.iter().flat_map(|slot| slot.regions(at, true));
        for (plane, range) in self.layout.planes(t)?.into_iter().zip(ranges) {
            if range.is_empty() {
                views.push(plane);
            } else {
                let (prior, rest) = undo
                    .split_at_checked(range.len())
                    .context("short Inkling cue undo")?;
                undo = rest;
                views.extend([&plane[..range.start], prior, &plane[range.end..]]);
            }
        }
        ensure!(undo.is_empty(), "excess Inkling cue undo");
        views.push(journal);
        Ok(views)
    }
}

/// The length of an image, if it could extend `held` rows of this prompt.
/// Compares the stored IDs first, which is cheaper than the keys of a prefix.
fn candidate(
    file: &File,
    identity: &[u8],
    session: Namespace,
    input: Prefix<'_>,
    held: usize,
) -> Option<usize> {
    use std::os::unix::fs::FileExt;
    let mut header = [0; 16];
    file.read_exact_at(&mut header, 0).ok()?;
    let n = u64::from_le_bytes(header[8..].try_into().ok()?) as usize;
    let last = input.ids.len().saturating_sub(1);
    if header[..8] != *MAGIC || n > input.ids.len() || n.min(last) <= held {
        return None;
    }
    let prefix = input.through(n)?;
    let mut at = 16 + identity.len() + session.bytes().len() + TAG;
    at += if prefix.media.is_empty() { 0 } else { TAG };
    let mut buf = [0; 1 << 14];
    for part in bytemuck::cast_slice::<u32, u8>(prefix.ids).chunks(buf.len()) {
        let read = &mut buf[..part.len()];
        file.read_exact_at(read, at as u64).ok()?;
        if read != part {
            return None;
        }
        at += part.len();
    }
    Some(n)
}

impl Archive {
    /// The operator owns the cache root and supplies an independent random
    /// key from outside it. Reopen with that same key after restart.
    pub fn open(root: &Path, budget: u64, key: [u8; 32]) -> Result<Self> {
        ensure!(key != [0; 32], "missing Inkling recovery key");
        let path = root.join("inkling2-loop-g3-v1");
        if let Ok(meta) = path.symlink_metadata() {
            ensure!(meta.is_dir(), "invalid Inkling spill directory");
        }
        let dir = StableDirectory::create_and_open(&path)?;
        let root = dir.try_clone()?;
        root.try_lock().context("Inkling archive already in use")?;
        let disk = Directory { root, budget, key };
        disk.clear_pending()?;
        // The limit may be lower than at the last start.
        disk.make_room(disk.entries()?, 0, None, None)?;
        Ok(Self(Rc::new(disk)))
    }

    /// The tokens of every saved conversation that this model can go on with.
    pub(crate) fn conversations(&self, recovery: &Recovery, mut each: impl FnMut(&[u32])) {
        let read = |e: &Entry| order::Kept::read(&self.0.open_entry(&e.name()).ok()?, e.bytes);
        let mut entries = self.0.entries().unwrap_or_default();
        entries.sort_by_key(|e| e.modified);
        let kept: Vec<_> = entries.iter().map(read).collect();
        for (kept, rank) in kept.iter().zip(order::ranks(&kept, None)) {
            if let Some(kept) = kept.as_ref().filter(|_| rank == order::NEWEST) {
                if let Some(ids) = kept.tokens(&recovery.identity) {
                    each(&ids);
                }
            }
        }
    }

    pub(super) fn current(&self, saved: &Publication) -> bool {
        let Ok(file) = self.0.open_entry(&saved.name) else {
            return false;
        };
        let Ok(now) = file.metadata() else {
            return false;
        };
        let then = &saved.version;
        now.dev() == then.dev()
            && now.ino() == then.ino()
            && now.len() == then.len()
            && now.ctime() == then.ctime()
            && now.ctime_nsec() == then.ctime_nsec()
            && now.mtime() == then.mtime()
            && now.mtime_nsec() == then.mtime_nsec()
    }

    pub(super) fn save(
        &self,
        t: &Target<'_>,
        identity: &[u8],
        session: Namespace,
        input: Prefix<'_>,
        snapshot: Snapshot<'_>,
    ) -> Result<Option<Publication>> {
        let frame = Frame::new(t, identity, session, input)?;
        let views = match snapshot {
            Snapshot::Anchor(anchor) => anchor.spill(t, input)?,
            Snapshot::BeforeCue(journal) => frame.before_cue(t, journal)?,
            Snapshot::Live => {
                ensure!(
                    t.position() == input.ids.len()
                        && t.prefix_key() == frame.prefix
                        && t.state.previous.is_some()
                        && t.state.undo.len() * 2 == frame.layout.journal,
                    "stale Inkling live spill"
                );
                let mut views = frame.layout.planes(t)?;
                views.push(&t.state.undo);
                views
            }
        };
        self.0.publish(
            frame.bytes()?,
            |file| frame.same_prefix(file),
            Some(&order::Kept::of(&frame)),
            |file| frame.emit(&self.0.key, file, &views),
        )
    }

    /// What staging the largest saved image takes that goes further into this
    /// prompt than `held`. Reads headers only; `find` authenticates a load.
    pub(super) fn holds_more(
        &self,
        t: &Target<'_>,
        identity: &[u8],
        session: Namespace,
        input: Prefix<'_>,
        held: usize,
    ) -> Option<usize> {
        let entries = self.0.entries().ok()?.into_iter();
        let more = entries.filter_map(|entry| {
            let file = self.0.open_entry(&entry.name()).ok()?;
            let n = candidate(&file, identity, session, input, held)?;
            let prefix = input.through(n)?;
            let frame = Frame::new(t, identity, session, prefix).ok()?;
            let same = frame.bytes().ok()? == entry.bytes && frame.same_prefix(&file);
            same.then_some(frame.layout.bytes)
        });
        more.max()
    }

    /// I/O and incompatible or unauthenticated candidates are optional cache
    /// misses. Applying a validated image is a separate, fallible graph step;
    /// its errors must reach the worker, never be turned into a cache miss.
    pub(super) fn find(
        &self,
        t: &mut Target<'_>,
        identity: &[u8],
        session: Namespace,
        input: Prefix<'_>,
        quota: usize,
        minimum: usize,
    ) -> Result<Option<(Layout, image::Storage)>> {
        let mut candidates = Vec::new();
        for entry in self.0.entries()? {
            let Ok(file) = self.0.open_entry(&entry.name()) else {
                continue;
            };
            if let Some(n) = candidate(&file, identity, session, input, minimum) {
                candidates.push((n, entry));
            }
        }
        candidates.sort_unstable_by_key(|(n, entry)| (*n, entry.modified));
        for (n, entry) in candidates.into_iter().rev() {
            let Some(prefix) = input.through(n) else {
                continue;
            };
            let frame = Frame::new(t, identity, session, prefix)?;
            if entry.bytes != frame.bytes()? {
                continue;
            }
            let Ok(mut file) = self.0.open_entry(&entry.name()) else {
                continue;
            };
            file.seek(SeekFrom::Start(16))?;
            match frame.load(&self.0.key, &mut file, t, quota) {
                Ok(Some(image)) => return Ok(Some((frame.layout, image))),
                Ok(None) => continue,
                Err(err) => tracing::debug!(%err, "rejected Inkling recovery image"),
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests;

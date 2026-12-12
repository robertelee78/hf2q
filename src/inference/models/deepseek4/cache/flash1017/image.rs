//! Little-endian V4.1 recovery image. Stream directly to a file: a full slot
//! can exceed 3 GiB. A reader can borrow an mmap; no second payload copy is
//! needed for validation. Never interpret a replay prefix as an exact anchor.

use std::io::Write;

use sha2::{Digest, Sha256};

use super::storage::Section;
use super::*;

fn magic(identity: &CacheIdentity) -> &'static [u8; 8] {
    if identity.is_approximate() {
        b"D41CED01"
    } else {
        b"D41ANC01"
    }
}

fn header(kind: Section, length: usize) -> Result<[u8; 13]> {
    let (tag, owner) = match kind {
        Section::Window(n) => (1, n),
        Section::Compressed(n) => (2, n),
        Section::Index(n) => (3, n),
        Section::PendingKv(n) => (4, n),
        Section::PendingScore(n) => (5, n),
        Section::DraftWindow(n) => (6, n),
    };
    let mut bytes = [tag; 13];
    bytes[1..5].copy_from_slice(&u32::try_from(owner)?.to_le_bytes());
    bytes[5..].copy_from_slice(&(length as u64).to_le_bytes());
    Ok(bytes)
}

fn take<'a>(input: &mut &'a [u8], count: usize) -> Result<&'a [u8]> {
    let (chunk, tail) = input
        .split_at_checked(count)
        .context("truncated V4.1 anchor")?;
    *input = tail;
    Ok(chunk)
}

fn number(input: &mut &[u8]) -> Result<usize> {
    Ok(u32::from_le_bytes(take(input, 4)?.try_into()?) as usize)
}

impl Cache {
    /// Call at a committed token boundary, after the encoder has completed.
    pub fn write_image(&self, mut out: impl Write) -> Result<()> {
        ensure!(!self.poisoned, "cannot persist a poisoned V4.1 cache");
        let mut hash = Sha256::new();
        let mut emit = |data: &[u8]| -> Result<()> {
            out.write_all(data)?;
            hash.update(data);
            Ok(())
        };
        emit(magic(&self.identity))?;
        emit(&self.fingerprint)?;
        for n in [
            self.plan().context(),
            self.position(),
            self.progress.decoder,
            self.progress.draft,
        ] {
            emit(&u32::try_from(n)?.to_le_bytes())?;
        }
        // Write bounded chunks rather than a syscall per token. The fifth
        // byte records images even when a text token has the same numeric ID.
        let mut chunk = [0u8; 5 * 1024];
        for (tokens, images) in self.tokens.chunks(1024).zip(self.images.chunks(1024)) {
            for ((id, image), row) in tokens.iter().zip(images).zip(chunk.chunks_exact_mut(5)) {
                row[..4].copy_from_slice(&id.to_le_bytes());
                row[4] = u8::from(*image);
            }
            emit(&chunk[..tokens.len() * 5])?;
        }
        for token in self.mapped_history() {
            emit(&token.to_le_bytes())?;
        }
        self.storage.sections(self.position(), true, |kind, data| {
            emit(&header(kind, data.len())?)?;
            emit(data)
        })?;
        out.write_all(&hash.finalize())?;
        Ok(())
    }

    /// Recompute section ownership and lengths from trusted model geometry.
    /// The caller chooses the allocation capacity; an image cannot enlarge it.
    pub fn hydrate(
        device: &MlxDevice,
        config: Arc<Deepseek4Config>,
        context: usize,
        identity: CacheIdentity,
        image: &[u8],
    ) -> Result<Self> {
        let (body, checksum) = image
            .split_at_checked(image.len().saturating_sub(32))
            .context("V4.1 anchor checksum")?;
        let mut input = body;
        ensure!(
            take(&mut input, 8)? == magic(&identity),
            "wrong V4.1 anchor contract"
        );
        ensure!(
            take(&mut input, 32)? == identity.fingerprint(&config)?,
            "foreign V4.1 anchor"
        );
        let original = number(&mut input)?;
        let position = number(&mut input)?;
        let progress = Progress {
            decoder: number(&mut input)?,
            draft: number(&mut input)?,
        };
        progress.validate(position, &identity)?;
        let from = Plan::new(&config, original, identity.has_draft())?;
        let to = Plan::new(&config, context, identity.has_draft())?;
        ensure!(
            from.prefix_compatible(&to, position),
            "incompatible V4.1 anchor plan"
        );
        let ledger = take(
            &mut input,
            position.checked_mul(5).context("ledger overflow")?,
        )?;
        let hash = hash_config(&config)?;
        let lookback = take(&mut input, 4 * position.min(hash.ngram_size() - 1))?;
        let mut sections = input;
        from.sections(position, true, |kind, len| {
            ensure!(
                take(&mut input, 13)? == header(kind, len)?,
                "wrong V4.1 section {kind:?}"
            );
            take(&mut input, len)?;
            Ok(())
        })?;
        ensure!(input.is_empty(), "trailing V4.1 anchor data");
        ensure!(
            &Sha256::digest(body)[..] == checksum,
            "V4.1 anchor checksum mismatch"
        );
        let mut tokens = Vec::new();
        let mut images = Vec::new();
        tokens.try_reserve_exact(position)?;
        images.try_reserve_exact(position)?;
        for row in ledger.chunks_exact(5) {
            let id = u32::from_le_bytes(row[..4].try_into()?);
            ensure!(
                id < config.vocab_size && row[4] <= 1,
                "invalid V4.1 anchor token or mask"
            );
            tokens.push(id);
            images.push(row[4] != 0);
        }
        let history = hash.restore_sequence(&tokens, &images)?;
        ensure!(
            history
                .mapped_history()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .eq(lookback.iter().copied()),
            "inconsistent V4.1 Engram lookback"
        );
        let mut cache = Self::allocate(device, config, context, identity)?;
        cache.storage.sections_mut(position, true, |kind, dst| {
            ensure!(
                take(&mut sections, 13)? == header(kind, dst.len())?,
                "migration shape mismatch"
            );
            dst.copy_from_slice(take(&mut sections, dst.len())?);
            Ok(())
        })?;
        cache.history = history;
        cache.tokens = tokens;
        cache.images = images;
        cache.progress = progress;
        Ok(cache)
    }
}

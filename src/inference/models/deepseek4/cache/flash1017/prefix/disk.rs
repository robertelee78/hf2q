mod store;
pub(super) use store::Store;

use std::{fs::OpenOptions, io::Write, os::unix::fs::OpenOptionsExt, path::Path};

use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use mlx_native::gguf::GgufFile;

use super::super::{
    identity::{AttentionPrecision, CacheIdentity, DraftPolicy, OutputHead, ReplayPolicy},
    image::Decoded,
};
use super::{Cache, Execution, Key, PrefixSource, Turn};
use crate::core::{
    bounded_file::{digests::sha256_members, StableRegularFile},
    split_artifact::{text_set_identity, BundleFileRecord},
};
use crate::inference::models::deepseek4::engram::reader::ENGRAM_TABLE_NAME;
use crate::serve::startup_progress::{load_tensors, LoadStage};

/// Content identity, not provenance. Use the converter's ordered-set domain
/// and hash each retained file only once. The Engram digest covers its GGUF
/// tensor directory (including the wire type), not just the payload bytes.
pub(super) fn identity(gguf: &GgufFile, execution: Execution) -> Result<CacheIdentity> {
    let table = gguf
        .tensor_info(ENGRAM_TABLE_NAME)
        .context("missing Flash-1017 Engram table")?;
    let mut retained = Vec::with_capacity(gguf.shard_count());
    let mut names = Vec::with_capacity(gguf.shard_count());
    for index in 0..gguf.shard_count() {
        let info = gguf
            .shard_info(index)
            .context("missing Flash-1017 member")?;
        let path = info
            .path
            .as_deref()
            .context("Flash-1017 requires file-backed members")?;
        let file = StableRegularFile::from_open_file(
            gguf.try_clone_shard_file(index)?,
            path,
            info.file_len,
        )?
        .context("Flash-1017 member changed before fingerprinting")?;
        retained.push(file);
        names.push((path, info.file_len));
    }
    // Decimal MB: whole-model totals stay exact enough to show real progress.
    let digests = sha256_members(
        &mut retained,
        crate::serve::api::state::default_cache_dir().as_deref(),
        |done, total| {
            load_tensors(
                LoadStage::ModelVerification,
                done / 1_000_000,
                Some((total / 1_000_000).max(1)),
            )
        },
    )?;
    let mut members = Vec::with_capacity(retained.len());
    for ((path, bytes), digest) in names.into_iter().zip(digests) {
        members.push(BundleFileRecord {
            name: path
                .file_name()
                .and_then(|s| s.to_str())
                .context("invalid Flash-1017 member name")?
                .to_owned(),
            bytes,
            sha256: digest
                .context("Flash-1017 member changed while hashing")?,
        });
    }
    for file in retained {
        ensure!(
            file.descriptor_is_stable()?,
            "Flash-1017 member changed during set fingerprinting"
        );
    }
    let mut model_sha256 = [0; 32];
    let mut engram_sha256 = [0; 32];
    hex::decode_to_slice(text_set_identity(&members)?, &mut model_sha256)?;
    hex::decode_to_slice(&members[table.shard_index].sha256, &mut engram_sha256)?;
    let (replay, attention, flash_attention, output_head) = match execution {
        Execution::Diagnostic { flash } => (
            ReplayPolicy::Exact,
            AttentionPrecision::Bf16,
            flash,
            OutputHead::AsLoaded,
        ),
        Execution::Served => (
            ReplayPolicy::CedLastWindow,
            AttentionPrecision::F16,
            true,
            OutputHead::Q8Group64,
        ),
    };
    Ok(CacheIdentity {
        model_sha256,
        engram_sha256,
        glp_sha256: None,
        graft_sha256: None,
        replay,
        attention,
        flash_attention,
        output_head,
        draft: DraftPolicy::Disabled,
        stored_dense: false,
    })
}

// Projection width and CED boundaries are numerical inputs. Bind the
// scheduler configuration, not a physical slot or transient occupancy.
#[derive(Clone, Copy)]
pub(super) enum Schedule {
    Serial { rows: usize },
    Inflight { rows: usize, slots: usize },
}

impl Schedule {
    // Inside the G3 checksum. Earlier prompt images omitted geometry and
    // are cold misses; the unscoped G3 image format does not change.
    fn scope(self, key: Key) -> [u8; 28] {
        let (mode, rows, slots) = match self {
            Self::Serial { rows } => (0, rows, 1),
            Self::Inflight { rows, slots } => (1, rows, slots),
        };
        let mut bytes = [0; 28];
        bytes[..8].copy_from_slice(b"D41PFX02");
        bytes[8..11].copy_from_slice(&key.controls);
        bytes[11] = mode;
        bytes[12..20].copy_from_slice(&(rows as u64).to_le_bytes());
        bytes[20..].copy_from_slice(&(slots as u64).to_le_bytes());
        bytes
    }
}

struct Bounded<'a> {
    file: &'a mut std::fs::File,
    left: u64,
}

impl Write for Bounded<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.len() as u64 > self.left {
            return Err(std::io::Error::other("Flash prompt exceeds the disk budget"));
        }
        let n = self.file.write(buf)?;
        self.left -= n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

pub(super) fn persist(
    cache: &Cache,
    path: &Path,
    turn: &Turn,
    schedule: Schedule,
    budget: u64,
) -> Result<()> {
    ensure!(!turn.restore_only, "cannot persist a suspended prompt");
    ensure!(turn.key.vision.is_none(), "image prompts are memory-only");
    ensure!(
        cache.fingerprint == turn.key.fingerprint,
        "foreign Flash-1017 prompt"
    );
    let mut temp =
        tempfile::NamedTempFile::new_in(path.parent().context("missing anchor directory")?)?;
    let writer = Bounded {
        file: temp.as_file_mut(),
        left: if budget == 0 { u64::MAX } else { budget },
    };
    cache.write_scoped_image(writer, &schedule.scope(turn.key), Some(&turn.prompt))?;
    temp.as_file().sync_all()?;
    temp.persist(path)?;
    Ok(())
}

fn map(path: &Path) -> Result<Mmap> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    ensure!(
        file.metadata()?.is_file(),
        "not a regular Flash-1017 anchor"
    );
    // SAFETY: this slot's private store publishes by atomic rename only. An
    // existing inode is immutable, even while a replacement is being written.
    Ok(unsafe { Mmap::map(&file)? })
}

pub(super) fn resume(
    cache: &mut Cache,
    path: &Path,
    input: &[u32],
    key: Key,
    schedule: Schedule,
) -> Result<Option<PrefixSource>> {
    // The on-disk text scope cannot authenticate image content.
    if key.vision.is_some() {
        return Ok(None);
    }
    let mapped = match map(path) {
        Ok(image) => image,
        Err(error) => {
            tracing::debug!(%error, "Flash-1017 checkpoint unavailable");
            return Ok(None);
        }
    };
    let image = match Decoded::parse(
        &mapped,
        &schedule.scope(key),
        Some(input),
        &cache.config,
        cache.plan(),
        cache.identity,
        &cache.fingerprint,
    ) {
        Ok(image) => image,
        Err(error) => {
            tracing::debug!(%error, "Flash-1017 checkpoint rejected");
            return Ok(None);
        }
    };
    // Do not turn an installation failure into a hit or run a partially
    // installed graph. Only validation failures above are ordinary misses.
    image.install(cache)?;
    Ok(Some(PrefixSource::Disk))
}

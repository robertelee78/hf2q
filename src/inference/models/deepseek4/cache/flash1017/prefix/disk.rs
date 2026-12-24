mod store;
pub(super) use store::Store;

use std::{
    fs::{File, OpenOptions},
    io::Write,
    os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
    path::Path,
};

use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use mlx_native::gguf::GgufFile;
use sha2::{Digest, Sha256};

use super::super::{
    identity::{AttentionPrecision, CacheIdentity, DraftPolicy, OutputHead, ReplayPolicy},
    image::Decoded,
};
use super::{Cache, Execution, Key, PrefixSource, Turn};
use crate::inference::models::deepseek4::engram::reader::ENGRAM_TABLE_NAME;

/// Which files these are, not what they contain: hashing a whole set takes a
/// minute or more. Any write or replacement changes an inode or a time, and a
/// copy starts cold. The device number is left out because macOS may change it
/// when it restarts.
fn member(file: &File, header_bytes: u64) -> Result<[u8; 32]> {
    let meta = file.metadata()?;
    let mut hash = Sha256::new();
    hash.update(b"hf2q\0flash41-file\0v1\0");
    hash.update(meta.ino().to_le_bytes());
    hash.update(meta.len().to_le_bytes());
    for time in [meta.mtime(), meta.mtime_nsec(), meta.ctime(), meta.ctime_nsec()] {
        hash.update(time.to_le_bytes());
    }
    let mut header = vec![0; usize::try_from(header_bytes.min(meta.len()))?];
    file.read_exact_at(&mut header, 0)?;
    hash.update(header);
    Ok(hash.finalize().into())
}

/// The open files of the set, kept to see whether loading read what
/// [`identity`] named.
pub(super) struct Members(Vec<(File, u64)>);

impl Members {
    pub(super) fn new(gguf: &GgufFile) -> Result<Self> {
        let files = (0..gguf.shard_count()).map(|index| {
            let info = gguf
                .shard_info(index)
                .context("missing Flash-1017 member")?;
            Ok((gguf.try_clone_shard_file(index)?, info.tensor_data_offset))
        });
        Ok(Self(files.collect::<Result<_>>()?))
    }

    /// The set and each of its files.
    fn digests(&self) -> Result<([u8; 32], Vec<[u8; 32]>)> {
        let files: Vec<_> =
            self.0.iter().map(|(file, header)| member(file, *header)).collect::<Result<_>>()?;
        Ok((Sha256::digest(files.concat()).into(), files))
    }

    pub(super) fn ensure_unchanged(&self, identity: &CacheIdentity) -> Result<()> {
        ensure!(
            self.digests()?.0 == identity.model_sha256,
            "the model file changed while it was loading"
        );
        Ok(())
    }
}

/// Names saved conversations after the retained shards, including the one that
/// holds the Engram table.
pub(super) fn identity(gguf: &GgufFile, execution: Execution) -> Result<CacheIdentity> {
    let table = gguf
        .tensor_info(ENGRAM_TABLE_NAME)
        .context("missing Flash-1017 Engram table")?;
    let (model_sha256, files) = Members::new(gguf)?.digests()?;
    let engram_sha256 = files[table.shard_index];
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
    fn scope(self, key: &Key) -> [u8; 28] {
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
    ensure!(turn.key.pictures.is_empty(), "image prompts are memory-only");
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
    cache.write_scoped_image(writer, &schedule.scope(&turn.key), Some(&turn.prompt))?;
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
    key: &Key,
    schedule: Schedule,
) -> Result<Option<PrefixSource>> {
    // The on-disk text scope cannot authenticate image content.
    if !key.pictures.is_empty() {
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

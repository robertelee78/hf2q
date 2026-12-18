use std::{fs::OpenOptions, os::unix::fs::OpenOptionsExt, path::Path};

use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use mlx_native::gguf::GgufFile;

use super::super::{
    identity::{AttentionPrecision, CacheIdentity, DraftPolicy, OutputHead, ReplayPolicy},
    image::Decoded,
};
use super::{Cache, Execution, Key, PrefixSource, Turn};
use crate::core::{
    bounded_file::StableRegularFile,
    split_artifact::{text_set_identity, BundleFileRecord},
};
use crate::inference::models::deepseek4::engram::reader::ENGRAM_TABLE_NAME;

/// Content identity, not provenance. Use the converter's ordered-set domain
/// and hash each retained file only once. The Engram digest covers its GGUF
/// tensor directory (including the wire type), not just the payload bytes.
pub(super) fn identity(gguf: &GgufFile, execution: Execution) -> Result<CacheIdentity> {
    let table = gguf
        .tensor_info(ENGRAM_TABLE_NAME)
        .context("missing Flash-1017 Engram table")?;
    let mut retained = Vec::with_capacity(gguf.shard_count());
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
        retained.push((file, path, info.file_len));
    }
    let mut members = Vec::with_capacity(retained.len());
    for (file, path, bytes) in &mut retained {
        members.push(BundleFileRecord {
            name: path
                .file_name()
                .and_then(|s| s.to_str())
                .context("invalid Flash-1017 member name")?
                .to_owned(),
            bytes: *bytes,
            sha256: file
                .sha256_retained_descriptor()?
                .context("Flash-1017 member changed while hashing")?,
        });
    }
    for (file, _, _) in retained {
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
    })
}

// The scope precedes the ordinary G3 magic and fingerprint, inside the same
// checksum. An unscoped cache image is not a prompt checkpoint or vice versa.
fn scope(key: Key) -> [u8; 11] {
    let mut bytes = *b"D41PFX01\0\0\0";
    bytes[8..].copy_from_slice(&key.controls);
    bytes
}

pub(super) fn persist(cache: &Cache, path: &Path, turn: &Turn) -> Result<()> {
    ensure!(turn.key.vision.is_none(), "image prompts are memory-only");
    ensure!(
        cache.fingerprint == turn.key.fingerprint,
        "foreign Flash-1017 prompt"
    );
    let mut temp =
        tempfile::NamedTempFile::new_in(path.parent().context("missing anchor directory")?)?;
    cache.write_scoped_image(temp.as_file_mut(), &scope(turn.key), Some(&turn.prompt))?;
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
        &scope(key),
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

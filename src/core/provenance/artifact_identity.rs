//! File authority is not a split-set content fingerprint. Local split
//! fingerprints bind all ordered members for cache identity, not provenance.

use std::path::Path;

use crate::core::bounded_file::StableRegularFile;
use anyhow::{Context, Result};
use mlx_native::gguf::GgufFile;
use sha2::{Digest, Sha256};

pub(crate) mod set;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IdentityKind {
    FileSha256,
    UnverifiedLocalSplitV1,
}

impl std::fmt::Display for IdentityKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::FileSha256 => "file-sha256",
            Self::UnverifiedLocalSplitV1 => "unverified-local-split-content-v1",
        })
    }
}

#[derive(Debug, thiserror::Error)]
#[error("artifact identity-kind mismatch: expected {expected}, got {actual}; a first-shard digest does not authenticate a split set")]
pub(crate) struct IdentityKindMismatch {
    pub(crate) expected: IdentityKind,
    pub(crate) actual: IdentityKind,
}

fn declared_count(gguf: &GgufFile) -> Option<u64> {
    use mlx_native::gguf::MetadataValue;
    match gguf.metadata("split.count")? {
        MetadataValue::Uint64(value) => Some(*value),
        MetadataValue::Int64(value) if *value >= 0 => Some(*value as u64),
        MetadataValue::Int8(value) if *value >= 0 => Some(*value as u64),
        MetadataValue::Int16(value) if *value >= 0 => Some(*value as u64),
        value => value.as_u32().map(u64::from),
    }
}

pub(crate) fn kind(gguf: &GgufFile) -> IdentityKind {
    if gguf.shard_count() > 1
        || gguf
            .metadata("split.count")
            .is_some_and(|_| !matches!(declared_count(gguf), Some(0 | 1)))
    {
        IdentityKind::UnverifiedLocalSplitV1
    } else {
        IdentityKind::FileSha256
    }
}

pub(crate) fn require_file_authority(
    gguf: &GgufFile,
) -> std::result::Result<(), IdentityKindMismatch> {
    let actual = kind(gguf);
    if actual != IdentityKind::FileSha256 {
        return Err(IdentityKindMismatch {
            expected: IdentityKind::FileSha256,
            actual,
        });
    }
    Ok(())
}

/// Legacy pair generations/journals describe two files. A legacy projector
/// SHA authenticates only a single-file projector, never a set fingerprint.
/// Unbound external local split pairs remain valid for compatibility checks.
pub(crate) fn validate_pair_authority(
    text: &GgufFile,
    projector: &GgufFile,
) -> std::result::Result<(), IdentityKindMismatch> {
    if text.metadata(super::KEY_MMPROJ_SHA256).is_some() {
        require_file_authority(projector)?;
    }
    let transactional = [text, projector].iter().any(|gguf| {
        gguf.metadata(crate::core::paired_artifact::KEY_PAIR_GENERATION)
            .is_some()
            || gguf
                .metadata(crate::core::paired_artifact::KEY_PAIR_SCHEMA_VERSION)
                .is_some()
    });
    if transactional {
        require_file_authority(text)?;
        require_file_authority(projector)?;
    }
    Ok(())
}

fn retained_source(
    gguf: &GgufFile,
    index: usize,
    diagnostic_path: &Path,
) -> Result<StableRegularFile> {
    let shard = gguf.shard_info(index).expect("native shard index");
    StableRegularFile::from_open_file(
        gguf.try_clone_shard_file(index)?,
        shard.path.as_deref().unwrap_or(diagnostic_path),
        shard.file_len,
    )?
    .with_context(|| {
        format!(
            "retained GGUF member {} changed before fingerprinting",
            index + 1
        )
    })
}

/// Preserve exact legacy SHA-256 for a single file. For a local split set,
/// SHA-256 hashes the domain below, LE u64 member count, then for every native
/// ordinal: LE u64 ordinal, LE u64 file length, and 64 ASCII lowercase hex
/// bytes of that complete member's SHA-256. Ordinals are stable member IDs;
/// filenames and rename location are deliberately not content identity.
///
/// This streams every member through retained, stability-checked descriptors.
/// It is runtime/cache identity only, never a Hub/receipt/pair authenticity
/// claim. Static info must not call it for unbound local sets.
pub(crate) fn fingerprint(gguf: &GgufFile, single_path: &Path) -> Result<String> {
    if kind(gguf) == IdentityKind::FileSha256 {
        return retained_source(gguf, 0, single_path)?
            .sha256_retained_descriptor()?
            .context("retained GGUF source changed while fingerprinting");
    }
    anyhow::ensure!(
        declared_count(gguf).unwrap_or(1).max(1)
            == crate::inference::gguf_storage::published_shards(gguf) as u64,
        "a split fingerprint requires the complete native-validated set, not a first-shard descriptor"
    );
    let mut retained = Vec::with_capacity(gguf.shard_count());
    for index in 0..gguf.shard_count() {
        let length = gguf.shard_info(index).expect("native shard index").file_len;
        retained.push((length, retained_source(gguf, index, single_path)?));
    }
    let mut hasher = Sha256::new();
    hasher.update(b"hf2q\0unverified-local\0gguf-split-content\0v1\0");
    hasher.update((gguf.shard_count() as u64).to_le_bytes());
    for (index, (length, authority)) in retained.iter_mut().enumerate() {
        let digest = authority
            .sha256_retained_descriptor()?
            .with_context(|| format!("split member {} changed while fingerprinting", index + 1))?;
        hasher.update((index as u64).to_le_bytes());
        hasher.update(length.to_le_bytes());
        hasher.update(digest.as_bytes());
    }
    for (_, authority) in &retained {
        anyhow::ensure!(
            authority.descriptor_is_stable()?,
            "split member changed during set fingerprinting"
        );
    }
    Ok(hex::encode(hasher.finalize()))
}

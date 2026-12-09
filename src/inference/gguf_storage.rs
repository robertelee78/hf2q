//! Local GGUF storage policy shared by static inspection and runtime loaders.
//!
//! Native owns shard validation and mapping geometry. This layer only selects
//! the exact CPU-only Engram tensor before any caller can create Metal storage.

use std::path::Path;

use anyhow::{Context, Result};
use mlx_native::gguf::{GgufFile, GgufMappedTensorPlan};

pub(crate) const ENGRAM_TENSOR: &str = "per_layer_token_embd.weight";

pub(crate) fn open(path: &Path) -> Result<GgufFile> {
    let snapshot = crate::core::split_artifact::resolve_split_bundle(path)?;
    let native_path = snapshot.as_ref().map(|bundle| bundle.first_shard_path()).unwrap_or(path);
    Ok(exclude_engram(GgufFile::open(native_path)?)?)
}

pub(crate) fn exclude_engram(gguf: GgufFile) -> mlx_native::Result<GgufFile> {
    if gguf.tensor_info(ENGRAM_TENSOR).is_some() {
        gguf.with_tensor_exclusions(&[ENGRAM_TENSOR])
    } else {
        Ok(gguf)
    }
}

/// Header-only plan using the host page size and no assumed device limit.
/// The runtime still checks the actual Metal buffer limit before mapping.
/// This is a body-storage charge, not a serving or hardware qualification.
pub(crate) fn plan(gguf: &GgufFile) -> Result<GgufMappedTensorPlan<'_>> {
    // SAFETY: sysconf has no pointer arguments or side effects.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = usize::try_from(page_size).context("read host page size")?;
    gguf.mapped_tensor_storage_plan_with_limits(page_size, usize::MAX)
        .map_err(Into::into)
}

pub(crate) fn resident_bytes(path: &Path) -> Result<u64> {
    let gguf = open(path).with_context(|| format!("open GGUF storage for {}", path.display()))?;
    body_bytes(&gguf)
}

pub(crate) fn body_bytes(gguf: &GgufFile) -> Result<u64> {
    Ok(u64::try_from(
        plan(gguf)?.storage_plan().physical_byte_len(),
    )?)
}

pub(crate) fn file_bytes(gguf: &GgufFile) -> Result<u64> {
    (0..gguf.shard_count()).try_fold(0_u64, |total, index| {
        total
            .checked_add(gguf.shard_info(index).expect("native shard index").file_len)
            .context("GGUF shard byte total overflow")
    })
}

/// Strip only the canonical five-digit GGUF split suffix. Similar names are
/// ordinary model names, not shards. Native validates the entry path on open.
pub(crate) fn model_name(name: &str) -> &str {
    let Some((left, count)) = name.rsplit_once("-of-") else {
        return name;
    };
    let Some((prefix, entry)) = left.rsplit_once('-') else {
        return name;
    };
    if !prefix.is_empty()
        && entry.len() == 5
        && count.len() == 5
        && entry.bytes().all(|c| c.is_ascii_digit())
        && count.bytes().all(|c| c.is_ascii_digit())
    {
        prefix
    } else {
        name
    }
}

pub(crate) fn path_model_id(path: &Path) -> Option<String> {
    if crate::core::split_artifact::is_split_document_path(path) {
        return path.file_name().and_then(|name| name.to_str())
            .and_then(|name| name.strip_suffix(".hf2q.json")).map(str::to_owned);
    }
    path.file_stem()
        .map(|stem| model_name(&stem.to_string_lossy()).to_owned())
}

#[cfg(test)]
#[path = "gguf_storage_tests.rs"]
mod tests;

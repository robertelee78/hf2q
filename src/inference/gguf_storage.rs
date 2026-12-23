//! Local GGUF storage policy shared by static inspection and runtime loaders.
//!
//! Native owns shard validation and mapping geometry. This layer only selects
//! the exact CPU-only Engram tensor before any caller can create Metal storage.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mlx_native::gguf::{GgufFile, GgufHeaderLimits, GgufMappedTensorPlan};

use super::models::deepseek4::ARCH_DEEPSEEK41;

pub(crate) const ENGRAM_TENSOR: &str = "per_layer_token_embd.weight";

pub(crate) fn open(path: &Path) -> Result<GgufFile> {
    let snapshot = crate::core::split_artifact::resolve_split_bundle(path)?;
    let native_path = snapshot.as_ref().map(|bundle| bundle.first_shard_path()).unwrap_or(path);
    let mut gguf = GgufFile::open(native_path)?;
    if lacks_engram(&gguf) {
        if let Some(table) = detached_engram(native_path) {
            gguf = gguf.with_detached_tensor(&table, ENGRAM_TENSOR)
                .with_context(|| format!("Engram table {}", table.display()))?;
        }
    }
    Ok(prepare(gguf)?)
}

/// Writers pad shapes with outer ones, and some keep the output projection's
/// groups as a dimension. The rows are the same rows either way.
fn restate_shapes(mut gguf: GgufFile) -> mlx_native::Result<GgufFile> {
    let restated: Vec<(String, Vec<usize>)> = gguf.tensor_names().into_iter().filter_map(|name| {
        let shape = &gguf.tensor_info(name)?.shape;
        let units = shape.iter().take_while(|&&dim| dim == 1).count().min(shape.len().saturating_sub(1));
        let real = &shape[units..];
        let real = match real {
            &[groups, rows, width] if name.ends_with(".attn_output_a.weight") => vec![groups.checked_mul(rows)?, width],
            _ => real.to_vec(),
        };
        (real != *shape).then(|| (name.to_owned(), real))
    }).collect();
    for (name, shape) in restated {
        gguf = gguf.with_tensor_shape(&name, &shape)?;
    }
    Ok(gguf)
}

/// Some publishers ship one Engram table for several quantizations, as a file
/// of its own beside them. Its directory identifies it; a name only sets the
/// order in which files are tried.
fn detached_engram(model: &Path) -> Option<PathBuf> {
    for folder in companion_folders(model) {
        let mut files: Vec<PathBuf> = std::fs::read_dir(folder).into_iter().flatten()
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")))
            .collect();
        files.sort_by_key(|path| {
            let name = path.file_name().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
            (!name.contains("engram"), name)
        });
        if let Some(table) = files.into_iter().find(|path| holds_only_engram(path)) {
            return Some(table);
        }
    }
    None
}

/// Where files published beside a model are found, nearest first.
pub(crate) fn companion_folders(model: &Path) -> Vec<PathBuf> {
    let mut folders = Vec::new();
    // Managed sets and Hub snapshots hold links. Look beside the link first.
    for model in [Some(model.to_owned()), model.canonicalize().ok()].into_iter().flatten() {
        let Some(folder) = model.parent() else { continue };
        let folder = if folder.as_os_str().is_empty() { Path::new(".") } else { folder };
        // Quantizations often have a folder each and share the files above.
        for base in [Some(folder), folder.parent()].into_iter().flatten() {
            folders.push(base.to_owned());
            // The Hub cache keeps the files of one revision under `snapshots`.
            folders.extend(std::fs::read_dir(base.join("snapshots")).into_iter().flatten()
                .filter_map(|revision| Some(revision.ok()?.path())));
        }
    }
    folders
}

pub(crate) fn lacks_engram(gguf: &GgufFile) -> bool {
    gguf.metadata_string("general.architecture") == Some(ARCH_DEEPSEEK41)
        && gguf.tensor_info(ENGRAM_TENSOR).is_none()
}

/// Files published as the model itself, without a table that `open` joined.
pub(crate) fn published_shards(gguf: &GgufFile) -> usize {
    let count = gguf.shard_count();
    let declared = gguf.metadata("split.count").and_then(|value| value.as_u32()).unwrap_or(1).max(1);
    let joined = gguf.tensor_info(ENGRAM_TENSOR)
        .is_some_and(|table| table.shard_index + 1 == count && declared as usize + 1 == count);
    count - usize::from(joined)
}

/// The tensor count and first name sit in front of any payload, so this costs
/// one small read for every other kind of file.
fn holds_only_engram(path: &Path) -> bool {
    let Ok(file) = std::fs::File::open(path) else { return false };
    let mut head = [0u8; 16];
    use std::os::unix::fs::FileExt;
    if file.read_exact_at(&mut head, 0).is_err()
        || head[..4] != *b"GGUF"
        || head[8..] != 1u64.to_le_bytes()
    {
        return false;
    }
    let limits = GgufHeaderLimits {
        max_read_bytes: 64 * 1024 * 1024,
        max_declared_allocation_bytes: 64 * 1024 * 1024,
        max_metadata_entries: 4096,
        max_tensors: 1,
        max_string_bytes: 1024 * 1024,
        max_total_array_elements: 1_000_000,
        max_nesting_depth: 4,
    };
    GgufFile::from_file_with_limits(file, limits)
        .is_ok_and(|gguf| gguf.tensor_info(ENGRAM_TENSOR).is_some())
}

/// One view of every publisher's layout: V4.1 shapes as the runtime names them
/// and the Engram table kept off the GPU.
pub(crate) fn prepare(gguf: GgufFile) -> mlx_native::Result<GgufFile> {
    let gguf = if gguf.metadata_string("general.architecture") == Some(ARCH_DEEPSEEK41) {
        restate_shapes(gguf)?
    } else {
        gguf
    };
    exclude_engram(gguf)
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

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
    let mut gguf = match crate::core::bounded_file::reopen_activation(native_path)? {
        Some(file) => GgufFile::from_file(file),
        None => GgufFile::open(native_path),
    }
    .map_err(|error| explain(error, native_path))?;
    gguf = join_local_engram(gguf, native_path)?;
    Ok(prepare(gguf)?)
}

/// The model file a user names. The parts of a split model find each other by
/// name, but a link may have any name: follow it, one link at a time, to the
/// first name that says the part. The Hub cache ends in a digest, so the last
/// name is not always the right one. Every other path stays as it is, also a
/// link to a whole model whose name was left over from its parts.
pub(crate) fn operand(path: &Path) -> PathBuf {
    let says_part = |path: &Path| {
        path.file_name().and_then(|name| name.to_str()?.strip_suffix(".gguf"))
            .is_some_and(|stem| model_name(stem) != stem)
    };
    let mut at = path.to_owned();
    // As many links as the system itself follows.
    for _ in 0..32 {
        if says_part(&at) {
            return if at == path || part_of(path).is_some() { at } else { break };
        }
        let Ok(target) = std::fs::read_link(&at) else { break };
        at = at.parent().unwrap_or(Path::new("")).join(target);
    }
    path.to_owned()
}

/// Which part of how many a file says it is.
fn part_of(path: &Path) -> Option<(u32, u32)> {
    let gguf = GgufFile::from_file(std::fs::File::open(path).ok()?).ok()?;
    let number = |key| gguf.metadata(key).and_then(|value| value.as_u32());
    let (part, count) = (number("split.no")?.checked_add(1)?, number("split.count")?);
    (count > 1 && part <= count).then_some((part, count))
}

/// A file that says it is one part of several, under a name that does not.
fn unnamed_part(path: &Path) -> Option<String> {
    let (part, count) = part_of(path)?;
    let stem = path.file_stem()?.to_string_lossy();
    let name = |part: u32| format!("{stem}-{part:05}-of-{count:05}.gguf");
    let missing: Vec<_> = (1..=count).filter(|&other| other != part).take(8).map(name).collect();
    let more = if count > 9 { ", and so on" } else { "" };
    Some(format!(
        "{} is part {part} of {count} of a model, and its name does not say so. Rename it to {} and put the other parts beside it as {}{more}; then open part 1",
        path.display(), name(part), missing.join(", "),
    ))
}

/// The reader's own words, unless hf2q can say more plainly what the file is.
fn explain(error: mlx_native::MlxError, path: &Path) -> anyhow::Error {
    let text = error.to_string();
    let tensor = text.split('\'').nth(1).unwrap_or("a tensor");
    let kind = if let Some((_, id)) = text.split_once("unsupported GGML type ID ") {
        let id = id.trim();
        match id {
            "3" => "Q4_1".to_owned(),
            "24" => "I8".to_owned(),
            "27" => "I64".to_owned(),
            "28" => "F64".to_owned(),
            "34" => "TQ1_0".to_owned(),
            "35" => "TQ2_0".to_owned(),
            _ => format!("type {id}, which is not a standard GGUF type"),
        }
    } else if text.contains("NVFP4 requires") {
        "NVFP4".to_owned()
    } else if holds_only_engram(path) {
        return anyhow::anyhow!(
            "this holds only the Engram table of a DeepSeek V4.1 model; keep it beside the model and serve the model"
        );
    } else if let Some(part) = text.contains("requires a validated").then(|| unnamed_part(path)).flatten() {
        return anyhow::anyhow!(part);
    } else {
        return error.into();
    };
    anyhow::anyhow!("hf2q cannot read {tensor}: it is stored as {kind}")
}

/// Join the table published beside a model that lacks one.
pub(crate) fn join_local_engram(gguf: GgufFile, model: &Path) -> Result<GgufFile> {
    if !lacks_engram(&gguf) {
        return Ok(gguf);
    }
    let Some(table) = detached_engram(model)? else { return Ok(gguf) };
    gguf.with_detached_tensor(&table, ENGRAM_TENSOR)
        .with_context(|| format!("Engram table {}", table.display()))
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
/// of its own. Nothing in a table names its checkpoint, so only its place can.
/// One Hub revision may offer several, and `table_order` chooses, as it did
/// for the download. Elsewhere two tables may belong to different models.
fn detached_engram(model: &Path) -> Result<Option<PathBuf>> {
    let model = std::path::absolute(model)?;
    let real = model.canonicalize().ok();
    for link in [Some(model.clone()), real.clone()].into_iter().flatten() {
        if let Some(root) = revision_root(&link) {
            // Another revision may have changed its table with the same model.
            return Ok(revision_table(root, &link));
        }
        for folder in link.ancestors().skip(1).take(2) {
            let tables = distinct(files(folder).into_iter().filter(|path| holds_only_engram(path)));
            if let Some(table) = only(tables, "lie beside this model; keep only its own")? {
                return Ok(Some(table));
            }
        }
    }
    let tables = distinct(revision_links(&model).into_iter()
        .filter_map(|link| revision_table(revision_root(&link)?, &link)));
    only(tables, "come from different revisions that hold this model; open it by its path in one of them")
}

fn only(mut tables: Vec<PathBuf>, problem: &str) -> Result<Option<PathBuf>> {
    anyhow::ensure!(
        tables.len() < 2,
        "several Engram tables {problem}: {}",
        tables.iter().map(|path| path.display().to_string()).collect::<Vec<_>>().join(", ")
    );
    Ok(tables.pop())
}

/// One path for each file, whatever the number of links to it.
fn distinct(paths: impl Iterator<Item = PathBuf>) -> Vec<PathBuf> {
    let mut seen = std::collections::HashSet::new();
    paths.filter(|path| seen.insert(path.canonicalize().unwrap_or_else(|_| path.clone()))).collect()
}

/// Which table of one repository revision a model uses, best first: one in its
/// own folder, then in the folder above, then elsewhere, and the largest of
/// those. Both names are relative to the revision.
pub(crate) fn table_order(model: &str, table: &str, bytes: u64) -> impl Ord {
    let folder = |name: &str| name.rsplit_once('/').map(|(folder, _)| folder.to_owned());
    let (own, place) = (folder(model), folder(table));
    let distance = if place == own {
        0
    } else if own.as_deref().is_some_and(|own| folder(own) == place) {
        1
    } else {
        2
    };
    (distance, std::cmp::Reverse(bytes), table.to_owned())
}

fn revision_table(root: &Path, model: &Path) -> Option<PathBuf> {
    let name = |path: &Path| Some(path.strip_prefix(root).ok()?.to_string_lossy().into_owned());
    let model = name(model)?;
    files_below(root).into_iter()
        .filter(|path| holds_only_engram(path))
        .filter_map(|path| Some((table_order(&model, &name(&path)?, path.metadata().ok()?.len()), path)))
        .min_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, path)| path)
}

/// The Hub cache keeps each revision's files under `snapshots/REVISION`.
fn revision_root(path: &Path) -> Option<&Path> {
    path.ancestors().skip(1).find(|folder| {
        folder.parent().and_then(Path::file_name).is_some_and(|name| name == "snapshots")
    })
}

fn files(folder: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(folder).into_iter().flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.is_file() && path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")))
        .collect();
    files.sort();
    files
}

fn files_below(folder: &Path) -> Vec<PathBuf> {
    let mut found = files(folder);
    // A revision holds real folders, and links only to files.
    for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            found.extend(files_below(&entry.path()));
        }
    }
    found
}

/// Where the Hub cache links this very file. A managed set says which revision
/// it came from; otherwise every revision that holds the file counts.
fn revision_links(model: &Path) -> Vec<PathBuf> {
    let Ok(real) = model.canonicalize() else { return Vec::new() };
    // A cached file is REPOSITORY/blobs/DIGEST.
    let Some(repository) = real.ancestors().nth(2) else { return Vec::new() };
    let mut revisions: Vec<_> = std::fs::read_dir(repository.join("snapshots")).into_iter().flatten()
        .filter_map(|revision| Some(revision.ok()?.path()))
        .collect();
    revisions.sort();
    let mut links: Vec<_> = revisions.iter()
        .filter_map(|root| files_below(root).into_iter()
            .find(|path| path.canonicalize().is_ok_and(|path| path == real)))
        .collect();
    let chosen = model.parent().and_then(crate::serve::managed_artifacts::sets::bound_revision);
    if let Some(chosen) = chosen {
        links.retain(|link| revision_root(link).is_some_and(|root| root.ends_with(&chosen)));
    }
    links
}

/// Where files published beside a model are found, nearest first.
pub(crate) fn companion_folders(model: &Path) -> Vec<PathBuf> {
    let model = std::path::absolute(model).unwrap_or_else(|_| model.to_owned());
    // Managed sets and Hub snapshots hold links. Look beside the link first.
    // Quantizations often have a folder each and share the files above.
    [Some(model.clone()), model.canonicalize().ok()].into_iter().flatten()
        .chain(revision_links(&model))
        .flat_map(|path| path.ancestors().skip(1).take(2).map(Path::to_owned).collect::<Vec<_>>())
        .collect()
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
pub(crate) fn holds_only_engram(path: &Path) -> bool {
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
    plain_weights(&gguf)?;
    let gguf = if gguf.metadata_string("general.architecture") == Some(ARCH_DEEPSEEK41) {
        restate_shapes(gguf)?
    } else {
        gguf
    };
    exclude_engram(split_joined_projections(gguf)?)
}

/// Some publishers store matrices rotated, and the runtime must rotate each
/// input to match. The tensors look ordinary, so without this check the model
/// would load and compute something else.
pub(crate) fn plain_weights(gguf: &GgufFile) -> mlx_native::Result<()> {
    if gguf.metadata("prism.hadamard.version").is_none() {
        return Ok(());
    }
    let block = gguf
        .metadata("prism.hadamard.block_size")
        .and_then(|value| value.as_u32());
    let signs = gguf
        .metadata_string("prism.hadamard.sign_mode")
        .unwrap_or("not given");
    // Blocks of one value without signs change nothing.
    if block == Some(1) && signs == "identity" {
        return Ok(());
    }
    Err(mlx_native::MlxError::InvalidArgument(format!(
        "the weights are stored rotated (prism.hadamard.*, sign mode {signs}), and hf2q cannot undo that yet; use a file of this model without the rotation"
    )))
}

/// Some converters store two Qwen projections of the same input as one tensor:
/// QKV rows then output-gate rows, and beta rows then alpha rows. Name the two
/// row ranges as every other publisher does; the bytes stay where they are.
fn split_joined_projections(mut gguf: GgufFile) -> mlx_native::Result<GgufFile> {
    let rows = |gguf: &GgufFile, name: &str| Some(*gguf.tensor_info(name)?.shape.first()?);
    let joined: Vec<(String, [(String, usize); 2])> = gguf.tensor_names().into_iter().filter_map(|name| {
        let total = rows(&gguf, name)?;
        let (block, [first, second], first_rows) = if let Some(block) = name.strip_suffix(".attn_qkv_gate.weight") {
            // The convolution runs over the QKV channels alone.
            (block, ["attn_qkv", "attn_gate"], rows(&gguf, &format!("{block}.ssm_conv1d.weight"))?)
        } else {
            (name.strip_suffix(".ssm_beta_alpha.weight")?, ["ssm_beta", "ssm_alpha"], total / 2)
        };
        let part = |role: &str, rows| (format!("{block}.{role}.weight"), rows);
        Some((name.to_owned(), [part(first, first_rows), part(second, total.checked_sub(first_rows)?)]))
    }).collect();
    for (name, [first, second]) in joined {
        gguf = gguf.with_split_rows(&name, &[(&first.0, first.1), (&second.0, second.1)])?;
    }
    Ok(gguf)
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

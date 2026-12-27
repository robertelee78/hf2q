//! Local GGUF storage policy shared by static inspection and runtime loaders.
//!
//! Native owns shard validation and mapping geometry. This layer only selects
//! the exact CPU-only Engram tensor before any caller can create Metal storage.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mlx_native::gguf::{GgufFile, GgufHeaderLimits, GgufMappedTensorPlan, GgufRowDecoder};

use super::models::deepseek4::ARCH_DEEPSEEK41;

const QWEN4: &str = crate::arch::entries::qwen4exp::ENTRY.arch;

pub(crate) const ENGRAM_TENSOR: &str = "per_layer_token_embd.weight";

pub(crate) fn open(path: &Path) -> Result<GgufFile> {
    Ok(prepare(published(path)?)?)
}

/// The model as published, with its own table joined and every name as the
/// file writes it.
pub(crate) fn published(path: &Path) -> Result<GgufFile> {
    let snapshot = crate::core::split_artifact::resolve_split_bundle(path)?;
    let native_path = snapshot.as_ref().map(|bundle| bundle.first_shard_path()).unwrap_or(path);
    let gguf = match crate::core::bounded_file::reopen_activation(native_path)? {
        Some(file) => GgufFile::from_file(file).map_err(|error| explain(error, native_path))?,
        None => part_or_whole(native_path)?,
    };
    let alone = part_of(&gguf) == Some((1, 2)) && gguf.shard_count() == 1;
    let joined = join_local_engram(gguf, native_path)?;
    anyhow::ensure!(
        !alone || !lacks_engram(&joined),
        "{} is part 1 of 2; the other part is the n-gram table (one file with only {ENGRAM_TENSOR}). Put that file beside this one or in a folder `ngram` there",
        native_path.display()
    );
    Ok(joined)
}

/// One file or a complete set; also a part 1 whose table is still to be found.
pub(crate) fn part_or_whole(path: &Path) -> Result<GgufFile> {
    GgufFile::open(path)
        .or_else(|error| lone_part(path, &error).ok_or(error))
        .map_err(|error| explain(error, path))
}

/// Part 1 of 2 without a part 2 of its name. A publisher who offers several
/// quantizations uploads the table they share once, under another name.
fn lone_part(path: &Path, error: &mlx_native::MlxError) -> Option<GgufFile> {
    use mlx_native::gguf::GgufShardError;
    let mlx_native::MlxError::GgufShardError(
        GgufShardError::MissingShard { .. } | GgufShardError::InvalidPath { .. },
    ) = error
    else {
        return None;
    };
    let gguf = GgufFile::from_file(std::fs::File::open(path).ok()?).ok()?;
    // Some publishers count the tensors of the whole set.
    let one_missing = gguf.metadata("split.tensors.count").and_then(|value| value.as_u32())
        .is_none_or(|all| all as usize == gguf.tensor_names().len() + 1);
    (part_of(&gguf) == Some((1, 2)) && one_missing && lacks_engram(&gguf)).then_some(gguf)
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
            let part = || part_of(&GgufFile::from_file(std::fs::File::open(path).ok()?).ok()?);
            return if at == path || part().is_some() { at } else { break };
        }
        let Ok(target) = std::fs::read_link(&at) else { break };
        at = at.parent().unwrap_or(Path::new("")).join(target);
    }
    path.to_owned()
}

/// Which part of how many a file says it is.
fn part_of(gguf: &GgufFile) -> Option<(u32, u32)> {
    let number = |key| gguf.metadata(key).and_then(|value| value.as_u32());
    let (part, count) = (number("split.no")?.checked_add(1)?, number("split.count")?);
    (count > 1 && part <= count).then_some((part, count))
}

/// A file that says it is one part of several, under a name that does not.
fn unnamed_part(path: &Path) -> Option<String> {
    let (part, count) = part_of(&GgufFile::from_file(std::fs::File::open(path).ok()?).ok()?)?;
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
    } else if let Some([_, width]) = lone_table(path) {
        return anyhow::anyhow!(only_a_table(width));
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
    let Some(table) = detached_engram(&gguf, model)? else { return Ok(gguf) };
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
/// of its own. Nothing in a table names its checkpoint, so only its place can:
/// the nearest folder that has one, and there the largest file. Files that
/// hold different tables may belong to different models, so they are refused.
fn detached_engram(gguf: &GgufFile, model: &Path) -> Result<Option<PathBuf>> {
    let fits = |path: &PathBuf| fits(gguf, path);
    let model = std::path::absolute(model)?;
    let real = model.canonicalize().ok();
    for link in [Some(model.clone()), real.clone()].into_iter().flatten() {
        if let Some(root) = revision_root(&link) {
            // Another revision may have changed its table with the same model.
            return revision_table(root, &link, fits);
        }
        // Beside the model, in the folders publishers use for tables, then
        // the same from the folder above.
        for folder in link.ancestors().skip(1).take(2) {
            let own = ["ngram", "ple", "engram"].into_iter().flat_map(|name| files(&folder.join(name)));
            for near in [files(folder), own.collect()] {
                if let Some(table) = one_table(distinct(near.into_iter().filter(fits)))? {
                    return Ok(Some(table));
                }
            }
        }
    }
    let mut tables = Vec::new();
    for link in revision_links(&model) {
        if let Some(root) = revision_root(&link) {
            tables.extend(revision_table(root, &link, fits)?);
        }
    }
    one_table(distinct(tables.into_iter()))
}

/// The largest of several files that hold the same table.
fn one_table(tables: Vec<PathBuf>) -> Result<Option<PathBuf>> {
    let mut tables: Vec<_> = tables.into_iter()
        .map(|path| (path.display().to_string(), path.metadata().map_or(0, |found| found.len()), path))
        .collect();
    tables.sort_by_key(|(_, bytes, _)| std::cmp::Reverse(*bytes));
    if tables.len() > 1 {
        settle(&tables, 0)?;
    }
    Ok(tables.into_iter().next().map(|(_, _, path)| path))
}

/// Refuse a choice between different tables, and say once which one is used.
/// Each has a name to show, its size, and a file with at least the sampled rows.
pub(crate) fn settle(tables: &[(String, u64, PathBuf)], best: usize) -> Result<()> {
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let names = |skipped: Option<usize>| tables.iter().enumerate()
        .filter(|(index, _)| Some(*index) != skipped)
        .map(|(_, (name, bytes, _))| format!("{name} ({:.1} GB)", *bytes as f64 / 1e9))
        .collect::<Vec<_>>().join(", ");
    let (name, bytes, path) = &tables[best];
    let rows = sampled_rows(path);
    anyhow::ensure!(
        tables.iter().enumerate().all(|(index, (_, _, other))| index == best || same_table(&rows, &sampled_rows(other))),
        "several n-gram (Engram) tables fit this model, and hf2q cannot see that they are the same: {}. Keep only its own in the model's folder; from a repository, download the two files into one folder first",
        names(None)
    );
    let line = format!(
        "n-gram (Engram) table {name} ({:.1} GB); also there: {}. A table directly beside the model is used first",
        *bytes as f64 / 1e9, names(Some(best))
    );
    let mut said = SAID.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if !said.contains(&line) {
        tracing::info!("{line}");
        said.push(line);
    }
    Ok(())
}

/// Where a few values lie that every table has, far apart. The decoder reads
/// 256 at a time: one row of a V4.1 table, two of a Qwen4 one.
fn samples(path: &Path) -> Option<(GgufRowDecoder, [u64; 4])> {
    let gguf = GgufFile::from_file(std::fs::File::open(path).ok()?).ok()?;
    let source = gguf.tensor_source(ENGRAM_TENSOR).ok()?;
    let (range, [rows, width]) = (source.range(), lone_table(path)?);
    let whole = (rows * width / 256) as u64;
    let bytes = (range.end - range.start) / rows as u64 * (whole * 256 / width as u64);
    let decoder = GgufRowDecoder::with_width(source.tensor_info().ggml_type, whole, 256, range.start, bytes);
    Some((decoder.ok()?, [1, 20_000_001, 40_000_001, 60_000_001]))
}

pub(crate) fn sampled_ranges(path: &Path) -> Option<Vec<std::ops::Range<u64>>> {
    let (decoder, rows) = samples(path)?;
    rows.iter().map(|&row| decoder.row_range(row).ok()).collect()
}

fn sampled_rows(path: &Path) -> Option<Vec<f64>> {
    use std::os::unix::fs::FileExt;
    let ((decoder, rows), file) = (samples(path)?, std::fs::File::open(path).ok()?);
    let mut out = vec![half::bf16::ZERO; rows.len() * decoder.width()];
    let whole = 0..file.metadata().ok()?.len();
    decoder.read_at_bf16(whole, |at, raw| file.read_exact_at(raw, at), &rows, &mut out, &mut Default::default()).ok()?;
    Some(out.into_iter().map(f64::from).collect())
}

/// The same table in another precision decodes to nearly the same values;
/// those of another table point elsewhere.
fn same_table(one: &Option<Vec<f64>>, other: &Option<Vec<f64>>) -> bool {
    let (Some(a), Some(b)) = (one, other) else { return false };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    dot(a, b) > 0.7 * (dot(a, a) * dot(b, b)).sqrt()
}

/// One path for each file, whatever the number of links to it.
fn distinct(paths: impl Iterator<Item = PathBuf>) -> Vec<PathBuf> {
    let mut seen = std::collections::HashSet::new();
    paths.filter(|path| seen.insert(path.canonicalize().unwrap_or_else(|_| path.clone()))).collect()
}

/// How far a table lies from its model in one repository revision: in the same
/// folder, in the folder above, or elsewhere. The nearest is used. Both names
/// are relative to the revision.
pub(crate) fn table_distance(model: &str, table: &str) -> u8 {
    let folder = |name: &str| name.rsplit_once('/').map(|(folder, _)| folder.to_owned());
    let (own, place) = (folder(model), folder(table));
    if place == own {
        0
    } else if own.as_deref().is_some_and(|own| folder(own) == place) {
        1
    } else {
        2
    }
}

fn revision_table(root: &Path, model: &Path, fits: impl Fn(&PathBuf) -> bool) -> Result<Option<PathBuf>> {
    let name = |path: &Path| path.strip_prefix(root).unwrap_or(path).to_string_lossy().into_owned();
    let model = name(model);
    let distance = |path: &PathBuf| table_distance(&model, &name(path));
    let mut tables: Vec<_> = files_below(root).into_iter().filter(fits).collect();
    let nearest = tables.iter().map(distance).min();
    tables.retain(|path| Some(distance(path)) == nearest);
    one_table(distinct(tables.into_iter()))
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

/// The model reads a table that is not in this file. A Qwen4 file with only
/// draft or projector tensors needs none, and one without the key has none.
pub(crate) fn lacks_engram(gguf: &GgufFile) -> bool {
    let uses_one = match gguf.metadata_string("general.architecture") {
        Some(ARCH_DEEPSEEK41) => true,
        Some(QWEN4) => gguf.metadata("qwen4exp.ple.layers").is_some()
            && gguf.tensor_names().iter().any(|name| name.starts_with("blk.0.")),
        _ => false,
    };
    uses_one && gguf.tensor_info(ENGRAM_TENSOR).is_none()
}

/// The table `open` joined to a model that was published without it.
pub(crate) fn joined_table(gguf: &GgufFile) -> Option<&Path> {
    let index = gguf.tensor_info(ENGRAM_TENSOR)?.shard_index;
    let table = gguf.shard_info(index).filter(|_| index > 0)?.path.as_deref()?;
    let whole = gguf.shard_info(0)?.path.as_deref().is_some_and(|first| {
        let name = |path: &Path| path.file_stem().map(|stem| model_name(&stem.to_string_lossy()).to_owned());
        first.parent() == table.parent() && name(first) == name(table)
    });
    (!whole).then_some(table)
}

/// No table this model can read is smaller: one bit for each value.
pub(crate) fn least_table_bytes(model: &GgufFile) -> u64 {
    match model.metadata_string("general.architecture") {
        Some(QWEN4) => 2_500_000_000,
        _ => 20_000_000_000,
    }
}

const DEEPSEEK41_WIDTH: usize = 256;
const QWEN4_WIDTH: usize = 128;

/// Whether this file holds a table that the model can read. Which checkpoint
/// a table was made for is written nowhere.
pub(crate) fn fits(model: &GgufFile, path: &Path) -> bool {
    let Some([rows, width]) = lone_table(path) else { return false };
    match model.metadata_string("general.architecture") {
        Some(QWEN4) => width == QWEN4_WIDTH
            && super::models::qwen4exp::ple::rows_needed(model).is_ok_and(|needed| rows >= needed),
        // A header that cannot say how many rows it needs is refused later.
        _ => width == DEEPSEEK41_WIDTH
            && super::models::deepseek4::engram::hash::EngramHashConfig::from_gguf(model)
                .map_or(true, |hash| hash.total_table_rows() == rows as u64),
    }
}

pub(crate) fn only_a_table(width: usize) -> &'static str {
    if width == QWEN4_WIDTH {
        "this holds only the n-gram table of a Qwen4 model; keep it beside the model and serve the model"
    } else {
        "this holds only the Engram table of a DeepSeek V4.1 model; keep it beside the model and serve the model"
    }
}

/// Files published as the model itself, without a table that `open` joined.
pub(crate) fn published_shards(gguf: &GgufFile) -> usize {
    let count = gguf.shard_count();
    let declared = gguf.metadata("split.count").and_then(|value| value.as_u32()).unwrap_or(1).max(1);
    let joined = gguf.tensor_info(ENGRAM_TENSOR)
        .is_some_and(|table| table.shard_index + 1 == count && declared as usize + 1 == count);
    count - usize::from(joined)
}

/// Rows and width of a file that holds only a table.
///
/// The tensor count and first name sit in front of any payload, so this costs
/// one small read for every other kind of file.
pub(crate) fn lone_table(path: &Path) -> Option<[usize; 2]> {
    let file = std::fs::File::open(path).ok()?;
    let mut head = [0u8; 16];
    use std::os::unix::fs::FileExt;
    if file.read_exact_at(&mut head, 0).is_err()
        || head[..4] != *b"GGUF"
        || head[8..] != 1u64.to_le_bytes()
    {
        return None;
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
    let gguf = GgufFile::from_file_with_limits(file, limits).ok()?;
    let shape = &gguf.tensor_info(ENGRAM_TENSOR)?.shape;
    let width = *shape.last()?;
    Some([shape.iter().product::<usize>().checked_div(width)?, width])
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

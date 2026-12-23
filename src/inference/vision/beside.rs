//! The projector (mmproj) next to a model, for every family. Publishers ship
//! one projector in several precisions, and people keep several models in one
//! directory. Files are judged by their tensors, never by name or publisher.

use anyhow::Result;
use mlx_native::gguf::GgufFile;
use mlx_native::gguf::GgufShardError::NonFirstEntry;
use mlx_native::GgmlType::{BF16, F16, F32, Q8_0};
use mlx_native::{GgmlType, MlxError};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// The model's directory, and in a Hub cache also the directories up to the
/// root of the repository snapshot: quantizations often have their own.
pub(crate) fn directories(model: &Path) -> Vec<PathBuf> {
    let above: Vec<&Path> = model.ancestors().skip(1).take(4).collect();
    let snapshot = above.iter().position(|dir| {
        dir.parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == "snapshots")
    });
    above
        .into_iter()
        .take(snapshot.unwrap_or(0) + 1)
        .map(Path::to_owned)
        .collect()
}

/// Whether the first bytes of a GGUF name the architecture of projectors.
/// Most neighbours are text models with large vocabularies, and their first
/// bytes already name another one. `None` when they name nothing.
pub(crate) fn declared(head: &[u8]) -> Option<bool> {
    let key = b"general.architecture\x08\0\0\0";
    if !head.starts_with(b"GGUF") {
        return Some(false);
    }
    let at = head.windows(key.len()).position(|bytes| bytes == key)?;
    let value = head.get(at + key.len()..)?;
    Some(value.starts_with(b"\x04\0\0\0\0\0\0\0clip"))
}

fn declared_in(path: &Path) -> Option<bool> {
    let mut head = Vec::new();
    let read = std::fs::File::open(path).and_then(|f| f.take(4096).read_to_end(&mut head));
    read.map_or(Some(false), |_| declared(&head))
}

fn width(gguf: &GgufFile, tensor: &str) -> Option<usize> {
    let shape = &gguf.tensor_info(tensor)?.shape;
    (shape.len() == 2).then(|| shape[if tensor.starts_with("mm.") { 0 } else { 1 }])
}

/// The width of the embeddings that a text model takes.
pub(crate) fn text_width(text: &GgufFile) -> Option<usize> {
    width(text, "token_embd.weight")
}

/// The width of the embeddings a projector makes: its last layer's rows.
fn output_width(gguf: &GgufFile) -> Option<usize> {
    let last = (0..16)
        .rev()
        .map(|layer| format!("mm.{layer}.weight"))
        .find(|name| gguf.tensor_info(name).is_some());
    width(gguf, last.as_deref().unwrap_or("mm.input_projection.weight"))
}

struct Candidate {
    path: PathBuf,
    gguf: GgufFile,
    bytes: usize,
    /// Mostly F32.
    full: bool,
}

/// The GGUF files in `dir`, other than the model, that can be projectors.
pub(crate) fn files(dir: &Path, model: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && p.is_file())
        .filter(|p| p != model && declared_in(p) != Some(false))
        .collect();
    paths.sort();
    paths
}

/// Opens `path` when it holds a projector. A projector that cannot be used is
/// named, because another one may be chosen in its place.
pub(crate) fn open(path: &Path) -> Option<GgufFile> {
    let skipped = |reason: &str| {
        // A shard or a table of a text model is no loss.
        if declared_in(path) != Some(true) {
            return;
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        tracing::warn!("skipped {name}: {reason}");
    };
    let gguf = match crate::inference::gguf_storage::open(path) {
        Ok(gguf) => gguf,
        Err(error) => {
            match error.downcast_ref::<MlxError>() {
                // A split file is entered through shard 1.
                Some(MlxError::GgufShardError(NonFirstEntry { .. })) => {}
                Some(_) => skipped("incomplete or damaged"),
                None => skipped(&format!("{error:#}")),
            }
            return None;
        }
    };
    let names = gguf.tensor_names();
    let holds = |prefix: &str| names.iter().any(|name| name.starts_with(prefix));
    if !holds("v.") || !holds("mm.") {
        return None;
    }
    if crate::inference::gguf_contract::check_extents(&gguf).is_err() {
        skipped("incomplete or damaged");
        return None;
    }
    Some(gguf)
}

/// The projectors that fit the text, the one to prefer first. Published
/// weights have 16 bits, so F32 only doubles the size. Otherwise the larger
/// one is more precise.
fn candidates(paths: Vec<PathBuf>, text: &GgufFile) -> Vec<Candidate> {
    let text_width = text_width(text);
    let mut found: Vec<_> = paths
        .into_iter()
        .filter_map(|path| {
            let gguf = open(&path)?;
            let fits = output_width(&gguf)
                .zip(text_width)
                .is_none_or(|(output, text)| output == text);
            let names = gguf.tensor_names();
            let tensors = || names.iter().filter_map(|name| gguf.tensor_info(name));
            let bytes = tensors().map(|tensor| tensor.byte_len).sum();
            let f32s = tensors().filter(|tensor| tensor.ggml_type == F32);
            let full = f32s.map(|tensor| tensor.byte_len).sum::<usize>() * 2 > bytes;
            fits.then_some(Candidate {
                path,
                gguf,
                bytes,
                full,
            })
        })
        .collect();
    found.sort_by(|a, b| {
        (a.full.cmp(&b.full))
            .then(b.bytes.cmp(&a.bytes))
            .then_with(|| a.path.cmp(&b.path))
    });
    found
}

fn different(found: &[Candidate], place: &str) -> anyhow::Error {
    let names: Vec<_> = found
        .iter()
        .filter_map(|c| c.path.file_name()?.to_str())
        .collect();
    anyhow::anyhow!(
        "different projectors are {place} ({}); choose one with --mmproj",
        names.join(", ")
    )
}

fn shapes(file: &GgufFile) -> BTreeMap<String, Vec<usize>> {
    let shape = |name: &str| Some((name.to_owned(), file.tensor_info(name)?.shape.clone()));
    file.tensor_names().into_iter().filter_map(shape).collect()
}

/// Which projector of a repository to download. Only the headers are here, so
/// equal tensor names and shapes count as one projector.
pub(crate) fn choose_header(headers: Vec<PathBuf>, text: &GgufFile) -> Result<Option<PathBuf>> {
    let found = candidates(headers, text);
    let Some(best) = found.first() else {
        return Ok(None);
    };
    if (found.iter()).any(|other| shapes(&other.gguf) != shapes(&best.gguf)) {
        return Err(different(&found, "in the repository"));
    }
    Ok(Some(best.path.clone()))
}

/// The most that storing 32 values can have changed one of them: half a step
/// of the type. Q8_0 has a scale for 32 values, itself rounded to F16.
fn rounding(kind: GgmlType, value: f32, largest: f32) -> Option<f32> {
    match kind {
        F32 => Some(0.0),
        BF16 => Some(value / 256.0),
        F16 => Some(value / 2048.0 + 2f32.powi(-25)),
        Q8_0 => Some(largest / 254.0 + largest / 2048.0 + 127.0 * 2f32.powi(-25)),
        _ => None,
    }
}

/// Whether two files hold one projector in different precisions: the same
/// tensors, whose values are equal where the types are, and otherwise differ
/// by no more than the rounding of the two types.
fn same(a: &GgufFile, b: &GgufFile) -> Result<bool> {
    let tensors = shapes(a);
    if tensors != shapes(b) {
        return Ok(false);
    }
    let equal = |(name, _): (&String, &Vec<usize>)| -> Result<bool> {
        let kind = |file: &GgufFile| file.tensor_info(name).map(|info| info.ggml_type);
        let (Some(kind_a), Some(kind_b)) = (kind(a), kind(b)) else {
            return Ok(false);
        };
        let (x, y) = (a.read_tensor_f32_host(name)?, b.read_tensor_f32_host(name)?);
        if kind_a == kind_b {
            return Ok(x == y);
        }
        let near = |(x, y): (&[f32], &[f32])| {
            let largest = x.iter().chain(y).fold(0f32, |m, v| m.max(v.abs()));
            x.iter().zip(y).all(|(x, y)| {
                let value = x.abs().max(y.abs());
                rounding(kind_a, value, largest)
                    .zip(rounding(kind_b, value, largest))
                    // The factor covers the arithmetic of this comparison.
                    .is_some_and(|(a, b)| (x - y).abs() <= (a + b) * 1.0001)
            })
        };
        Ok(x.chunks(32).zip(y.chunks(32)).all(near))
    };
    // Small tensors first: other checkpoints differ there already.
    let (small, large): (Vec<_>, Vec<_>) = tensors.iter().partition(|(_, s)| s.len() < 2);
    for group in [small, large] {
        let results: Vec<_> = group.into_par_iter().map(equal).collect::<Result<_>>()?;
        if results.contains(&false) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The name hf2q gives to the projector it converts with a model.
pub(crate) fn paired(text: &Path) -> Option<PathBuf> {
    let name = text.file_name()?.to_str()?;
    let stem = name
        .strip_suffix(".gguf")
        .or_else(|| name.strip_suffix(".GGUF"))?;
    Some(text.with_file_name(format!("{stem}-mmproj.gguf")))
}

/// The most precise projector next to `model` that fits its text. Different
/// projectors of one width belong to different models, and guessing between
/// those would give wrong answers about images: only hf2q's own
/// `<model>-mmproj.gguf` settles that, otherwise the user chooses.
pub(crate) fn choose(model: &Path, text: &GgufFile) -> Result<Option<PathBuf>> {
    let model = std::path::absolute(model)?;
    choose_in(directories(&model), &model, text)
}

/// The same choice from other directories than the model's.
pub(crate) fn choose_in(
    dirs: Vec<PathBuf>,
    model: &Path,
    text: &GgufFile,
) -> Result<Option<PathBuf>> {
    let paired = paired(model);
    for dir in dirs {
        let found = candidates(files(&dir, model), text);
        let own = found.iter().position(|c| Some(&c.path) == paired.as_ref());
        let Some(reference) = found.get(own.unwrap_or(0)) else {
            continue;
        };
        let mut best = None;
        for candidate in &found {
            if candidate.path == reference.path || same(&reference.gguf, &candidate.gguf)? {
                best = best.or(Some(&candidate.path));
            } else if own.is_none() {
                return Err(different(&found, "next to the model"));
            }
        }
        return Ok(best.cloned());
    }
    Ok(None)
}

//! The projector (mmproj) next to a model, for every family. Publishers ship
//! one projector in several precisions, and people keep several models in one
//! directory. Files are judged by their tensors, never by name or publisher.

use anyhow::{bail, Result};
use mlx_native::gguf::GgufFile;
use mlx_native::GgmlType::{BF16, F16, F32, Q8_0};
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

/// Most neighbours are text models with large vocabularies. Their first bytes
/// already name another architecture, so skip reading the rest.
fn may_be_projector(path: &Path) -> bool {
    let mut head = Vec::new();
    let read = std::fs::File::open(path).and_then(|f| f.take(4096).read_to_end(&mut head));
    let key = b"general.architecture\x08\0\0\0";
    let value = head
        .windows(key.len())
        .position(|bytes| bytes == key)
        .and_then(|at| head.get(at + key.len()..));
    read.is_ok()
        && head.starts_with(b"GGUF")
        && value.is_none_or(|value| value.starts_with(b"\x04\0\0\0\0\0\0\0clip"))
}

fn width(gguf: &GgufFile, tensor: &str) -> Option<usize> {
    let shape = &gguf.tensor_info(tensor)?.shape;
    (shape.len() == 2).then(|| shape[if tensor.starts_with("mm.") { 0 } else { 1 }])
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
}

/// The GGUF files in `dir`, other than the model, that can be projectors.
pub(crate) fn files(dir: &Path, model: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && p.is_file())
        .filter(|p| p != model && may_be_projector(p))
        .collect();
    paths.sort();
    paths
}

fn candidates(dir: &Path, model: &Path, text_width: Option<usize>) -> Vec<Candidate> {
    files(dir, model)
        .into_iter()
        .filter_map(|path| {
            // A split projector is one candidate, entered through shard 1.
            let gguf = crate::inference::gguf_storage::open(&path).ok()?;
            crate::inference::gguf_contract::check_extents(&gguf).ok()?;
            let names = gguf.tensor_names();
            let projector = names.iter().any(|name| name.starts_with("v."))
                && names.iter().any(|name| name.starts_with("mm."));
            let fits = output_width(&gguf)
                .zip(text_width)
                .is_none_or(|(output, text)| output == text);
            let bytes = names
                .iter()
                .filter_map(|name| Some(gguf.tensor_info(name)?.byte_len))
                .sum();
            (projector && fits).then_some(Candidate { path, gguf, bytes })
        })
        .collect()
}

/// Whether two files hold one projector in different precisions. The names,
/// shapes and unquantized norms and biases are then equal. A fine-tune can
/// keep all of those, so the weights must agree up to rounding too.
fn same(a: &GgufFile, b: &GgufFile) -> Result<bool> {
    let shapes = |file: &GgufFile| -> BTreeMap<String, Vec<usize>> {
        let shape = |name: &str| Some((name.to_owned(), file.tensor_info(name)?.shape.clone()));
        file.tensor_names().into_iter().filter_map(shape).collect()
    };
    let tensors = shapes(a);
    if tensors != shapes(b) {
        return Ok(false);
    }
    let equal = |(name, shape): (&String, &Vec<usize>)| -> Result<bool> {
        let (x, y) = (a.read_tensor_f32_host(name)?, b.read_tensor_f32_host(name)?);
        if shape.len() < 2 {
            return Ok(x == y);
        }
        // The largest error of a type, relative to the largest of 32 values.
        // Block scales are F16, which adds up to 1e-5 to near-zero blocks.
        let rounding = [a, b]
            .iter()
            .filter_map(|file| Some(file.tensor_info(name)?.ggml_type))
            .map(|kind| match kind {
                F32 | F16 | BF16 => 1.0 / 256.0,
                Q8_0 => 1.0 / 100.0,
                _ => 1.0 / 8.0,
            })
            .fold(0f32, f32::max);
        let near = |(x, y): (&[f32], &[f32])| {
            let largest = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            x.iter().zip(y).all(|(x, y)| (x - y).abs() <= largest * rounding + 1e-5)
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
    let paired = paired(&model);
    for dir in directories(&model) {
        let mut found = candidates(&dir, &model, width(text, "token_embd.weight"));
        found.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.path.cmp(&b.path)));
        let own = found.iter().position(|c| Some(&c.path) == paired.as_ref());
        let Some(reference) = found.get(own.unwrap_or(0)) else {
            continue;
        };
        let mut best = None;
        for candidate in &found {
            if candidate.path == reference.path || same(&reference.gguf, &candidate.gguf)? {
                best = best.or(Some(&candidate.path));
            } else if own.is_none() {
                let names: Vec<_> = found
                    .iter()
                    .filter_map(|c| c.path.file_name()?.to_str())
                    .collect();
                bail!(
                    "different projectors are next to the model ({}); choose one with --mmproj",
                    names.join(", ")
                );
            }
        }
        return Ok(best.cloned());
    }
    Ok(None)
}

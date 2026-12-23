//! The files next to a Qwen4 model: a projector for images and a draft (MTP)
//! block. They are recognized by their contents, never by name or publisher,
//! and a missing or unusable one never blocks the model.
use crate::inference::models::qwen4exp::files::Files;
use crate::models::vit::qwen4::Projector;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

pub(crate) struct Found {
    pub files: Files,
    /// One plain line for each thing that is on, missing or unusable.
    pub notes: Vec<String>,
}

/// The model's directory, and in a Hub cache also the directories up to the
/// root of the repository snapshot. Publishers put drafts in `MTP/`.
fn directories(model: &Path) -> Vec<PathBuf> {
    let above: Vec<&Path> = model.ancestors().skip(1).take(4).collect();
    let snapshot = above.iter().position(|dir| {
        dir.parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == "snapshots")
    });
    above
        .into_iter()
        .take(snapshot.unwrap_or(0) + 1)
        .flat_map(|dir| [dir.to_owned(), dir.join("MTP")])
        .collect()
}

/// Readable GGUF files that hold no part of the model itself.
fn neighbours(dir: &Path, model: &Path) -> Vec<PathBuf> {
    let set = |path: &Path| {
        let stem = path.file_stem()?.to_str()?;
        Some(stem.split_once("-of-").map_or(stem, |(s, _)| &s[..s.len().saturating_sub(6)]).to_owned())
    };
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && p.is_file())
        .filter(|p| !(p.parent() == model.parent() && set(p) == set(model)))
        .collect();
    paths.sort();
    paths.truncate(256);
    paths
}

/// Several files can hold the same projector in different precisions. Files
/// with different weights belong to different models, and guessing between
/// those would give wrong answers about images.
fn projector(model: &Path) -> Result<Option<Projector>> {
    for dir in directories(model) {
        let mut found = Vec::new();
        for path in neighbours(&dir, model) {
            if let Ok(projector) = Projector::open(&path) {
                let sample = projector.file().read_tensor_f32_host("v.post_ln.bias")?;
                found.push((std::fs::metadata(&path)?.len(), projector, sample));
            }
        }
        if let Some((.., first)) = found.first() {
            anyhow::ensure!(
                found.iter().all(|(.., sample)| sample == first),
                "several different projectors are next to the model; choose one with --mmproj"
            );
        }
        found.sort_by_key(|(bytes, ..)| *bytes);
        if let Some((_, projector, _)) = found.pop() {
            return Ok(Some(projector));
        }
    }
    Ok(None)
}

pub(crate) fn open(path: &Path, mmproj: Option<&Path>) -> Result<Found> {
    let bundle = crate::core::split_artifact::resolve_split_bundle(path)?;
    let path = bundle.as_ref().map_or(path, |b| b.first_shard_path());
    let mmproj = mmproj.or_else(|| bundle.as_ref().and_then(|b| b.projector_path()));
    let files = Files::open(path)?;
    let mut notes = Vec::new();
    let projector = match mmproj {
        Some(mmproj) => Some(
            Projector::open(mmproj)
                .with_context(|| format!("cannot use the projector {}", mmproj.display()))?,
        ),
        None => projector(path).unwrap_or_else(|error| {
            notes.push(format!("Images and video: off; {error:#}"));
            None
        }),
    };
    if projector.is_some() {
        notes.push("Images and video: on".into());
    } else if notes.is_empty() {
        notes.push("Images and video: off; no projector (mmproj) file next to the model".into());
    }
    // The block's own checks decide; a draft of other weights only guesses
    // badly, since the model itself picks every token.
    let mut files = files;
    if files.draft().is_none() {
        let found = directories(path)
            .iter()
            .flat_map(|dir| neighbours(dir, path))
            .find_map(|path| files.open_draft(&path).ok());
        if let Some(draft) = found {
            files = files.with_draft(draft)?;
        }
    }
    notes.push(if files.draft().is_some() {
        "Drafting: on, with the model's draft (MTP) block".into()
    } else {
        "Drafting: off; no draft (MTP) block in the model or next to it".into()
    });
    Ok(Found {
        files: files.with_projector(projector),
        notes,
    })
}

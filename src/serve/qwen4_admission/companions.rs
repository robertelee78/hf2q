//! The files next to a Qwen4 model: a projector for images and a draft (MTP)
//! block. They are recognized by their contents, never by name or publisher,
//! and a missing or unusable one never blocks the model.
use crate::inference::models::qwen4exp::files::Files;
use crate::inference::vision::beside;
use crate::models::vit::qwen4::Projector;
use anyhow::{ensure, Context, Result};
use std::path::{Path, PathBuf};

const SPECULATION: &str = "HF2Q_QWEN_SPECULATION";

pub(crate) struct Found {
    pub files: Files,
    /// One plain line for each thing that is on, missing or unusable.
    pub notes: Vec<String>,
}

/// Publishers put drafts next to the model or in `MTP/`.
fn draft_directories(model: &Path) -> Vec<PathBuf> {
    let dirs = beside::directories(model).into_iter();
    dirs.flat_map(|dir| [dir.clone(), dir.join("MTP")]).collect()
}

/// `model` for `model-00001-of-00003`, and any other name unchanged.
fn set_name(stem: &str) -> &str {
    let number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    stem.rsplit_once("-of-")
        .filter(|(_, count)| number(count))
        .and_then(|(rest, _)| rest.rsplit_once('-'))
        .filter(|(_, index)| number(index))
        .map_or(stem, |(name, _)| name)
}

/// Readable GGUF files that hold no part of the model itself.
fn neighbours(dir: &Path, model: &Path) -> Vec<PathBuf> {
    let set = |path: &Path| Some(set_name(path.file_stem()?.to_str()?).to_owned());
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

pub(crate) fn open(path: &Path, mmproj: Option<&Path>) -> Result<Found> {
    let bundle = crate::core::split_artifact::resolve_split_bundle(path)?;
    // Without a directory in its name the model is in the current one.
    let path = std::path::absolute(bundle.as_ref().map_or(path, |b| b.first_shard_path()))?;
    let path = path.as_path();
    let mmproj = mmproj.or_else(|| bundle.as_ref().and_then(|b| b.projector_path()));
    let files = Files::open(path)?;
    let open = |mmproj: &Path| {
        Projector::open(mmproj)
            .with_context(|| format!("cannot use the projector {}", mmproj.display()))
    };
    let found = match mmproj {
        Some(mmproj) => Ok(Some((mmproj.to_owned(), open(mmproj)?))),
        None => beside::choose(path, files.text())
            .and_then(|found| found.map(|path| Ok((path.clone(), open(&path)?))).transpose()),
    };
    let (projector, note) = match found {
        Ok(Some((path, projector))) => (Some(projector), crate::serve::images_line::on(&path, "takes video too")),
        Ok(None) => (None, "Images: off; no projector (mmproj) file next to the model".into()),
        Err(error) => (None, format!("Images: off; {error:#}")),
    };
    let mut notes = vec![note];
    // The block's own checks decide; a draft of other weights only guesses
    // badly, since the model itself picks every token.
    let mut files = files;
    let off = std::env::var_os(SPECULATION);
    ensure!(
        off.as_ref().is_none_or(|v| v == "off" || v == "0"),
        "{SPECULATION} can only be off with Qwen4; unset it to draft"
    );
    if off.is_some() {
        files = files.without_drafting();
    } else if files.draft().is_none() {
        let found = draft_directories(path)
            .iter()
            .flat_map(|dir| neighbours(dir, path))
            .find_map(|path| files.open_draft(&path).ok());
        if let Some(draft) = found {
            files = files.with_draft(draft)?;
        }
    }
    notes.push(if let Some(value) = off {
        format!("Drafting: off, as {SPECULATION}={} asks", value.display())
    } else if files.draft().is_some() {
        "Drafting: on, with the model's draft (MTP) block".into()
    } else {
        "Drafting: off; no draft (MTP) block in the model or next to it".into()
    });
    Ok(Found {
        files: files.with_projector(projector),
        notes,
    })
}

//! Locate and admit an optional tensor-compatible drafter before any placement.
use super::*;
use crate::inference::models::inkling2_loop::forward::draft;
use mlx_native::GgufFile;
use std::path::{Path, PathBuf};

type Found = (PathBuf, GgufFile);

fn beside(model: &Path, target: &GgufFile) -> Result<Option<Found>> {
    let directory = model.parent().context("model has no companion directory")?;
    let mut files = std::fs::read_dir(directory)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|path| path != model && path.extension().is_some_and(|x| x == "gguf"));
    files.sort();
    let mut rejected = None;
    for path in files {
        let file = match GgufFile::open(&path) {
            Ok(file) => file,
            Err(_) => continue,
        };
        let candidate = file.tensor_info("joint_proj.weight").is_some()
            && file.tensor_info("markov_w2.weight").is_some();
        if !candidate {
            continue;
        }
        match draft::compatible(target, &file) {
            Ok(()) => return Ok(Some((path, file))),
            Err(error) => rejected = Some(error.context(path.display().to_string())),
        }
    }
    match rejected {
        Some(error) => Err(error),
        None => Ok(None),
    }
}

pub(super) fn prepare<'a>(
    device: &MlxDevice,
    target: &'a GgufFile,
    path: &Path,
    request: admission::PublicRequest,
) -> Result<(admission::PublicPreflight<'a>, Option<Found>)> {
    let preflight = admission::PublicPreflight::new(device, target, request)?;
    use crate::serve::dflash2_policy as policy;
    let raw = std::env::var(policy::DFLASH2_ENV).ok();
    if policy::parse_policy(raw.as_deref()).map_err(anyhow::Error::msg)?
        == policy::PolicyRequest::Off
    {
        eprintln!("Inkling drafter: off ({})", policy::DFLASH2_ENV);
        return Ok((preflight, None));
    }
    let selected = match std::env::var_os(policy::DFLASH2_WEIGHTS_ENV) {
        Some(path) => {
            let path = PathBuf::from(path);
            GgufFile::open(&path)
                .map_err(anyhow::Error::from)
                .and_then(|file| {
                    draft::compatible(target, &file)
                        .with_context(|| path.display().to_string())?;
                    Ok(Some((path, file)))
                })
        }
        None => beside(path, target),
    };
    let found = match selected {
        Ok(Some(found)) => found,
        Ok(None) => {
            eprintln!("Inkling writes without a drafter: no compatible companion beside the model");
            return Ok((preflight, None));
        }
        Err(error) => {
            eprintln!("Inkling writes without a drafter: {error:#}");
            return Ok((preflight, None));
        }
    };
    match preflight.with_drafter(&found.1) {
        Ok(preflight) => Ok((preflight, Some(found))),
        Err(error) => {
            eprintln!("Inkling writes without a drafter: {error:#}");
            Ok((
                admission::PublicPreflight::new(device, target, request)?,
                None,
            ))
        }
    }
}

pub(super) fn attach(
    found: Option<Found>,
    geometry: &admission::PublicGeometry,
    targets: &mut [Target<'_>],
) {
    let Some((path, file)) = found else {
        return;
    };
    if geometry.drafter_dropped {
        eprintln!(
            "Inkling writes without a drafter: {}",
            geometry
                .drafter_constraint
                .as_deref()
                .unwrap_or("companion does not fit in memory")
        );
        return;
    }
    match Target::attach_drafter(targets, &file) {
        Ok(()) => eprintln!("Inkling drafter: {}", path.display()),
        Err(error) => eprintln!("Inkling writes without a drafter: {error:#}"),
    }
}

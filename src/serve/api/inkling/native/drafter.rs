//! Locate and admit an optional tensor-compatible drafter before any placement.
use super::*;
use crate::inference::models::inkling2_loop::forward::draft;
use mlx_native::GgufFile;
use std::path::{Path, PathBuf};

pub(super) struct Found {
    pub(super) path: PathBuf,
    file: GgufFile,
    required: bool,
}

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
            Err(error) => {
                if path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("dspark-"))
                {
                    rejected = Some(anyhow::Error::from(error).context(path.display().to_string()));
                }
                continue;
            }
        };
        let candidate = file.tensor_info("joint_proj.weight").is_some()
            && file.tensor_info("markov_w2.weight").is_some();
        if !candidate {
            continue;
        }
        match draft::compatible(target, &file) {
            Ok(()) => {
                return Ok(Some(Found {
                    path,
                    file,
                    required: false,
                }))
            }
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
    let requested = policy::parse_policy(raw.as_deref()).map_err(anyhow::Error::msg)?;
    let required = requested == policy::PolicyRequest::Required;
    if requested == policy::PolicyRequest::Off {
        tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET, "Inkling drafter: off ({})", policy::DFLASH2_ENV);
        return Ok((preflight, None));
    }
    let selected = match std::env::var_os(policy::DFLASH2_WEIGHTS_ENV) {
        Some(path) => {
            let path = PathBuf::from(path);
            GgufFile::open(&path)
                .map_err(anyhow::Error::from)
                .with_context(|| path.display().to_string())
                .and_then(|file| {
                    draft::compatible(target, &file)
                        .with_context(|| path.display().to_string())?;
                    Ok(Some(Found {
                        path,
                        file,
                        required,
                    }))
                })
        }
        None => beside(path, target),
    };
    let mut found = match selected {
        Ok(Some(found)) => found,
        Ok(None) => {
            ensure!(
                !required,
                "Inkling required drafter: no compatible companion beside the model"
            );
            tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET, "Inkling writes without a drafter: no compatible companion beside the model");
            return Ok((preflight, None));
        }
        Err(error) => {
            if required {
                return Err(error).context("Inkling required drafter");
            }
            tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET, "Inkling writes without a drafter: {error:#}");
            return Ok((preflight, None));
        }
    };
    found.required = required;
    match preflight.with_drafter(&found.file, required) {
        Ok(preflight) => Ok((preflight, Some(found))),
        Err(error) => {
            if required {
                return Err(error)
                    .with_context(|| format!("Inkling required drafter {}", found.path.display()));
            }
            tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET,
                "Inkling writes without a drafter: {}: {error:#}",
                found.path.display()
            );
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
) -> Result<bool> {
    let Some(found) = found else {
        return Ok(false);
    };
    if geometry.drafter_dropped {
        tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET,
            "Inkling writes without a drafter: {}",
            geometry
                .drafter_constraint
                .as_deref()
                .unwrap_or("companion does not fit in memory")
        );
        return Ok(false);
    }
    match Target::attach_drafter(targets, &found.file) {
        Ok(()) => {
            tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET, "Inkling drafter: {}", found.path.display());
            Ok(true)
        }
        Err(error) => {
            if found.required {
                return Err(error)
                    .with_context(|| format!("Inkling required drafter {}", found.path.display()));
            }
            tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET,
                "Inkling writes without a drafter: {}: {error:#}",
                found.path.display()
            );
            Ok(false)
        }
    }
}

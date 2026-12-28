//! Shared operator-facing model reference syntax and managed-model paths.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

use crate::serve::auto_pipeline::looks_like_hf_repo_id;
use crate::serve::quant_select::QuantType;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RepositoryModelSpec {
    pub(crate) repository: String,
    pub(crate) quant: Option<QuantType>,
    /// Exact publisher-facing hosted artifact selector supplied after `:`.
    /// This remains distinct from the runtime GGUF file type: publishers may
    /// name variants such as `UD-Q8_K_XL` whose header uses a canonical type.
    pub(crate) selector: Option<String>,
}

impl RepositoryModelSpec {
    pub(crate) fn requested_selector(&self) -> Option<&str> {
        self.selector.as_deref()
    }

    pub(crate) fn is_hosted_only(&self) -> bool {
        self.selector.is_some() && self.quant.is_none()
    }

    /// Match either an exact repository-relative GGUF filename or a literal
    /// `-<selector>` suffix on its basename stem. The suffix comparison is
    /// case-insensitive, while exact filenames retain Hub path semantics.
    pub(crate) fn matches_hosted_filename(&self, filename: &str) -> bool {
        let Some(selector) = self.requested_selector() else {
            return true;
        };
        if filename == selector {
            return true;
        }
        let Some(basename) = filename.rsplit('/').next() else {
            return false;
        };
        let Some(stem) = basename
            .get(..basename.len().saturating_sub(5))
            .filter(|_| basename.to_ascii_lowercase().ends_with(".gguf"))
        else {
            return false;
        };
        let stem = crate::inference::gguf_storage::model_name(stem);
        stem.to_ascii_lowercase()
            .ends_with(&format!("-{}", selector.to_ascii_lowercase()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ModelSpec {
    List,
    Path(PathBuf),
    Repository(RepositoryModelSpec),
}

/// Parse the common `serve` / `chat` model operand.
pub(crate) fn parse_model_spec(raw: &str) -> Result<ModelSpec> {
    if raw == "list" {
        return Ok(ModelSpec::List);
    }
    let path = Path::new(raw);
    if path.exists() || is_explicit_path(path) {
        return Ok(ModelSpec::Path(path.to_path_buf()));
    }
    parse_repository_spec(raw).map(ModelSpec::Repository)
}

/// Split an optional final quant suffix from a simple Hub repository id.
/// Canonical Hugging Face URLs are left intact for the existing URL parser.
pub(crate) fn split_repository_quant_suffix(raw: &str) -> (&str, Option<&str>) {
    match raw.rsplit_once(':') {
        Some((repository, suffix)) if looks_like_hf_repo_id(repository) => {
            (repository, Some(suffix))
        }
        _ => (raw, None),
    }
}

pub(crate) fn parse_repository_spec(raw: &str) -> Result<RepositoryModelSpec> {
    let (repository, suffix) = split_repository_quant_suffix(raw);
    if !looks_like_hf_repo_id(repository) {
        bail!(
            "model {raw:?} is neither an existing/explicit path nor a Hugging Face repository (expected owner/repository[:SELECTOR])"
        );
    }
    let selector = suffix.map(validate_repository_selector).transpose()?;
    let quant = selector
        .as_deref()
        .and_then(|value| QuantType::from_canonical_str(value).ok());
    Ok(RepositoryModelSpec {
        repository: repository.to_owned(),
        quant,
        selector,
    })
}

const MAX_REPOSITORY_SELECTOR_BYTES: usize = 512;

fn validate_repository_selector(value: &str) -> Result<String> {
    if value.is_empty() || value.len() > MAX_REPOSITORY_SELECTOR_BYTES {
        bail!("hosted artifact selector must contain 1..={MAX_REPOSITORY_SELECTOR_BYTES} bytes");
    }
    if !value.is_ascii()
        || value.starts_with('/')
        || value.ends_with('/')
        || value.contains('\\')
        || value
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'/'))
    {
        bail!(
            "hosted artifact selector must be a bounded safe label or repository-relative filename"
        );
    }
    Ok(value.to_owned())
}

pub(crate) fn is_explicit_path(path: &Path) -> bool {
    if path.is_absolute() {
        return true;
    }
    let rendered = path.as_os_str().to_string_lossy();
    matches!(rendered.as_ref(), "." | "..")
        || rendered.starts_with("./")
        || rendered.starts_with("../")
        || rendered.starts_with('~')
        || (!rendered.contains("://") && rendered.ends_with(".hf2q.json"))
}

/// `${XDG_DATA_HOME:-$HOME/.local/share}/hf2q/models`.
pub(crate) fn managed_model_root() -> Result<PathBuf> {
    managed_model_root_from(
        std::env::var_os("XDG_DATA_HOME").map(PathBuf::from),
        std::env::var_os("HOME").map(PathBuf::from),
    )
}

fn managed_model_root_from(
    xdg_data_home: Option<PathBuf>,
    home: Option<PathBuf>,
) -> Result<PathBuf> {
    let data_home = xdg_data_home
        .filter(|path| path.is_absolute())
        .or_else(|| {
            home.filter(|path| path.is_absolute())
                .map(|path| path.join(".local/share"))
        })
        .context("cannot resolve managed model root: set absolute XDG_DATA_HOME or HOME")?;
    Ok(data_home.join("hf2q/models"))
}

pub(crate) fn managed_revision_dir(
    root: &Path,
    repository: &str,
    revision: &str,
) -> Result<PathBuf> {
    if revision.len() != 40 || !revision.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        bail!("managed model revision must be an exact 40-hex commit, got {revision:?}");
    }
    if !looks_like_hf_repo_id(repository)
        || repository.contains("..")
        || repository.len() > crate::input::hf_reference::MAX_HF_REPO_ID_BYTES
    {
        bail!("managed model repository must be a bounded safe owner/repository identity");
    }
    let (owner, name) = repository
        .split_once('/')
        .context("managed model repository has no owner")?;
    Ok(root.join(owner).join(name).join(revision))
}

pub(crate) fn default_convert_output(
    root: &Path,
    repository: &str,
    revision: &str,
    quant_name: &str,
) -> Result<PathBuf> {
    let model_name = repository
        .rsplit_once('/')
        .map(|(_, name)| name)
        .filter(|name| !name.is_empty())
        .context("repository has no model name")?;
    Ok(
        managed_revision_dir(root, repository, revision)?.join(format!(
            "{model_name}-hf2q-{}.gguf",
            quant_name.to_ascii_lowercase()
        )),
    )
}

/// Existing directories are destinations; every other explicit path remains
/// an exact filename for backward compatibility.
pub(crate) fn resolve_output_path(
    explicit: Option<&Path>,
    default_path: PathBuf,
) -> Result<PathBuf> {
    let Some(explicit) = explicit else {
        return Ok(default_path);
    };
    if explicit.exists() && explicit.is_dir() {
        let filename = default_path
            .file_name()
            .context("default model output has no filename")?;
        Ok(explicit.join(filename))
    } else {
        Ok(explicit.to_path_buf())
    }
}

//! Resolve GLP modifiers without resolving or downloading the model again.
//! Explicit local paths and canonical Hub references share loader validation.
//! Automatic discovery is bounded to the public Weightless naming convention;
//! ambiguous repositories/files and incomplete searches are startup errors.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use mlx_native::gguf::GgufFile;

use super::compatibility::{validate_glp_for_model, CheckpointIdentity};
use super::envelope;
use crate::arch::entries::inkling2_loop;
use crate::core::bounded_file::StableRegularFile;
use crate::input::hf_download::{self, HubApi};
use crate::input::hf_reference::{HfModelReference, ResolvedHfModelReference};
use crate::progress::ProgressReporter;

const DISCOVERY_AUTHOR: &str = "msuiche";
const MAX_DISCOVERY_REPOS: usize = 100;

#[derive(Debug)]
pub struct ResolvedGlp {
    pub path: PathBuf,
    /// Hub identity is absent for an explicitly selected local file.
    pub source_repo: Option<String>,
    pub source_revision: Option<String>,
    pub source_filename: Option<String>,
}

/// Model architectures whose serving engines bind a GLP vector. Any other
/// architecture would silently ignore the vector, so loading one with GLP
/// requested is refused instead. gemma4 (ADR-053 dual hook sites, #299,
/// 2026-10-13) binds the `residual_stream_post_layer` site only — its engine
/// passes that single-site family set at bind, so a writer-site
/// (`ffn_out_pre_residual`) vector is refused by name on gemma4 even though
/// the architecture itself is servable with `--glp`.
pub const GLP_SERVING_ARCHITECTURES: &[&str] = &["qwen35", "qwen35moe", "deepseek4", "gemma4"];

type LoadResolutionKey = (PathBuf, PathBuf);

fn load_resolutions(
) -> &'static std::sync::Mutex<std::collections::HashMap<LoadResolutionKey, PathBuf>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<LoadResolutionKey, PathBuf>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// Why a model could not load with the server's GLP reference. Load paths
/// keep this type in the error chain so serving can report a GLP refusal as
/// such instead of an anonymous loader failure.
#[derive(Debug)]
pub enum GlpLoadError {
    /// The model's engine does not bind GLP vectors.
    UnsupportedArchitecture {
        architecture: String,
        model_path: PathBuf,
    },
    /// The reference could not be resolved or does not fit this model.
    Unusable(anyhow::Error),
}

impl std::fmt::Display for GlpLoadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedArchitecture {
                architecture,
                model_path,
            } => write!(
                formatter,
                "GLP steering is not supported for `{architecture}` models ({}); \
                 it is available for {}. Start the server without --glp to serve this model",
                model_path.display(),
                GLP_SERVING_ARCHITECTURES.join(", ")
            ),
            Self::Unusable(error) => write!(formatter, "{error:#}"),
        }
    }
}

impl std::error::Error for GlpLoadError {}

/// Resolve the server-wide GLP reference for one model as it loads.
///
/// `hf2q serve --glp` is steering policy for every model the server loads,
/// whether it was named at startup, activated later (as `hf2q chat --model`
/// does), or reloaded after eviction. Every load calls this with the exact
/// model file, so no load path can skip GLP. A reference that cannot be
/// resolved or bound for this model fails the load; it never falls back to
/// unsteered serving. Successful resolutions are cached per reference and
/// model so a reload does not consult the Hub again.
pub fn resolve_glp_for_load(
    reference: &Path,
    model_path: &Path,
    architecture: &str,
) -> std::result::Result<PathBuf, GlpLoadError> {
    if !GLP_SERVING_ARCHITECTURES.contains(&architecture) {
        return Err(GlpLoadError::UnsupportedArchitecture {
            architecture: architecture.to_string(),
            model_path: model_path.to_path_buf(),
        });
    }
    resolve_cached(reference, model_path).map_err(GlpLoadError::Unusable)
}

fn resolve_cached(reference: &Path, model_path: &Path) -> Result<PathBuf> {
    let model_key = std::fs::canonicalize(model_path)
        .with_context(|| format!("canonicalize model {} for GLP", model_path.display()))?;
    let key = (reference.to_path_buf(), model_key);
    if let Some(path) = load_resolutions()
        .lock()
        .map_err(|_| anyhow::anyhow!("GLP resolution cache poisoned"))?
        .get(&key)
        .filter(|path| path.is_file())
        .cloned()
    {
        return Ok(path);
    }
    let resolved = resolve_glp(reference, model_path, &ProgressReporter::new())
        .with_context(|| format!("resolve GLP modifier {}", reference.display()))?
        .path;
    load_resolutions()
        .lock()
        .map_err(|_| anyhow::anyhow!("GLP resolution cache poisoned"))?
        .insert(key, resolved.clone());
    Ok(resolved)
}

/// The model path is the file already selected by the serving resolver.
/// Repository IDs and Hugging Face tree/blob/resolve URLs use the canonical
/// parser, including embedded revisions and nested filenames.
pub fn resolve_glp(
    reference: &Path,
    model_path: &Path,
    _progress: &ProgressReporter,
) -> Result<ResolvedGlp> {
    // Resolve local files before constructing the Hub client: local modifiers
    // must continue working offline, without consulting Hub credentials.
    let search = || {
        let model = GgufFile::open(model_path).context("open resolved model for GLP discovery")?;
        discovery_search(&CheckpointIdentity::for_model_path(model_path, &model)?)
    };
    let resolved = resolve_with(reference, search, &mut LiveHub { api: None })?;
    let model = GgufFile::open(model_path).context("open resolved model for GLP binding")?;
    validate_glp_for_model(&resolved.path, model_path, &model)?;
    tracing::info!(
        repository = ?resolved.source_repo,
        revision = ?resolved.source_revision,
        filename = ?resolved.source_filename,
        path = %resolved.path.display(),
        "resolved GLP artifact"
    );
    Ok(resolved)
}

/// Inkling placement authenticates a split descriptor against H, not a single
/// model GGUF. Re-resolve on every activation and bind the very bytes read.
pub(crate) fn load_inkling_glp(reference: &Path, dose: Option<f32>) -> Result<envelope::Envelope> {
    load_inkling_with(reference, dose, &mut LiveHub { api: None })
        .with_context(|| format!("bind Inkling GLP modifier {}", reference.display()))
}

pub(crate) fn inkling_checkpoint() -> CheckpointIdentity {
    CheckpointIdentity {
        repository: Some(inkling2_loop::REPO.into()),
        revision: Some(inkling2_loop::REVISION.into()),
        ..Default::default()
    }
}

fn load_inkling_with(
    reference: &Path,
    dose: Option<f32>,
    hub: &mut impl GlpHub,
) -> Result<envelope::Envelope> {
    let checkpoint = inkling_checkpoint();
    let resolved = resolve_with(reference, || discovery_search(&checkpoint), hub)?;
    // Hub snapshots can be symlinks. Retain and check both link and file
    // through the bounded read. All 48 F32 directions occupy only 432 KiB.
    let size = resolved.path.metadata()?.len();
    let bytes = StableRegularFile::open_operator_path_exact(&resolved.path, size)?
        .context("expected a stable regular GLP file")?
        .read_bounded(1024 * 1024)?
        .context("Inkling GLP file changed or exceeds 1 MiB")?;
    let target = envelope::Target {
        architecture: inkling2_loop::ENTRY.arch,
        checkpoint: &checkpoint,
        layers: 24,
        hidden: 2304,
        residual_streams: 1,
    };
    envelope::Envelope::read(&bytes, &target, dose)
}

struct RepositoryInventory {
    revision: String,
    filenames: Vec<String>,
}

/// Isolate network I/O so adversarial inventories and mutable branch responses
/// are exercised without live Hub access or a model/device allocation.
trait GlpHub {
    fn search(&mut self, author: &str, search: &str, limit: usize) -> Result<Vec<String>>;
    fn inventory(&mut self, reference: &HfModelReference) -> Result<RepositoryInventory>;
    fn download(&mut self, reference: &ResolvedHfModelReference, filename: &str)
        -> Result<PathBuf>;
}

struct LiveHub {
    api: Option<HubApi>,
}

impl LiveHub {
    fn api(&mut self) -> Result<&HubApi> {
        if self.api.is_none() {
            self.api = Some(hf_download::build_hub_api(
                &hf_download::resolve_hf_cache_dir(),
                true,
            )?);
        }
        Ok(self.api.as_ref().expect("initialized Hub API"))
    }
}

impl GlpHub for LiveHub {
    fn search(&mut self, author: &str, search: &str, limit: usize) -> Result<Vec<String>> {
        Ok(hf_download::search_hub_model_repos(
            self.api()?,
            author,
            search,
            limit,
        )?)
    }

    fn inventory(&mut self, reference: &HfModelReference) -> Result<RepositoryInventory> {
        let repo = hf_download::hub_model_repo(self.api()?, reference.repo_id());
        let info = repo
            .info()
            .revision(reference.requested_revision().unwrap_or("main"))
            .send()
            .with_context(|| format!("GLP repository inventory for {}", reference.repo_id()))?;
        Ok(RepositoryInventory {
            revision: info
                .sha
                .context("GLP repository inventory omitted its exact commit")?,
            filenames: info
                .siblings
                .context("GLP repository omitted its file inventory")?
                .into_iter()
                .map(|entry| entry.rfilename)
                .collect(),
        })
    }

    fn download(
        &mut self,
        reference: &ResolvedHfModelReference,
        filename: &str,
    ) -> Result<PathBuf> {
        let repo = hf_download::hub_model_repo(self.api()?, reference.repo_id());
        Ok(hf_download::download_file(
            &repo,
            reference.repo_id(),
            reference.revision(),
            filename,
            None,
        )?)
    }
}

fn discovery_search(identity: &CheckpointIdentity) -> Result<String> {
    let slug = identity.slug().context("GLP auto-discovery needs a declared model identity; select a local file or Hub reference explicitly")?;
    Ok(format!("{}-abliterated-cyber-GLP-", slug.replace(' ', "-")))
}

fn resolve_with(
    reference: &Path,
    search: impl FnOnce() -> Result<String>,
    hub: &mut impl GlpHub,
) -> Result<ResolvedGlp> {
    if reference.is_file() {
        return Ok(ResolvedGlp {
            path: reference.to_owned(),
            source_repo: None,
            source_revision: None,
            source_filename: None,
        });
    }
    let value = reference
        .to_str()
        .context("GLP reference must be a UTF-8 path or Hub reference")?;
    if reference.exists()
        || reference.is_absolute()
        || value.starts_with('.')
        || (value.ends_with(".gguf") && !value.starts_with("https://"))
    {
        bail!(
            "GLP local file does not exist or is not a regular file: {}",
            reference.display()
        );
    }
    let parsed = if value == "auto" {
        let search = search()?;
        let found = hub.search(DISCOVERY_AUTHOR, &search, MAX_DISCOVERY_REPOS + 1)?;
        let repo = unique_discovery_repo(&search, found)?;
        HfModelReference::parse(&repo, None)?
    } else {
        HfModelReference::parse(value, None)
            .context("--glp expects a local file, owner/repo, or https://huggingface.co/owner/repo/resolve/revision/file.gguf")?
    };
    resolve_hub(parsed, hub)
}

fn unique_discovery_repo(search: &str, found: Vec<String>) -> Result<String> {
    if found.len() > MAX_DISCOVERY_REPOS {
        bail!("GLP discovery exceeded its repository limit; select an explicit Hub reference");
    }
    let prefix = format!("{DISCOVERY_AUTHOR}/{search}");
    let mut candidates = std::collections::BTreeSet::new();
    for repo in found {
        // A search result is not selection authority. Keep the exact author,
        // base slug and published coverage/layer/dose convention; validate
        // the ID independently before treating it as a candidate.
        HfModelReference::parse(&repo, None)?;
        if repo
            .strip_prefix(&prefix)
            .is_some_and(weightless_artifact_suffix)
        {
            candidates.insert(repo);
        }
    }
    match candidates.len() {
        0 => bail!(
            "no GLP repository matches {prefix}<N>; select an explicit local file or Hub reference"
        ),
        1 => Ok(candidates.into_iter().next().expect("one candidate")),
        _ => bail!(
            "ambiguous GLP repositories: {}; select an explicit Hub reference",
            candidates.into_iter().collect::<Vec<_>>().join(", ")
        ),
    }
}

/// Weightless repositories use GLP-<coverage>, optionally qualified by the
/// published -residual site label and -L<first>-<last>-a<dose> suffix. These
/// labels identify candidates; they never override the file's hook or dose.
fn weightless_artifact_suffix(tail: &str) -> bool {
    fn integer(value: &str) -> Option<u32> {
        (!value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| value.parse().ok())
            .flatten()
    }
    let (coverage, suffix) = match tail.split_once("-L") {
        Some((coverage, suffix)) => (coverage, Some(suffix)),
        None => (tail, None),
    };
    // Match the published qualifier exactly. Treating arbitrary text as a
    // site label could admit a different artifact as the only candidate.
    let coverage = coverage.strip_suffix("-residual").unwrap_or(coverage);
    if !integer(coverage).is_some_and(|coverage| coverage > 0) {
        return false;
    }
    let Some(suffix) = suffix else {
        return true;
    };
    let Some((layers, dose)) = suffix.split_once("-a") else {
        return false;
    };
    let Some((first, last)) = layers.split_once('-') else {
        return false;
    };
    let (Some(first), Some(last)) = (integer(first), integer(last)) else {
        return false;
    };
    if first == 0 || last < first {
        return false;
    }
    match dose.split_once('.') {
        Some((whole, fraction)) => integer(whole).is_some() && integer(fraction).is_some(),
        None => integer(dose).is_some(),
    }
}

fn resolve_hub(reference: HfModelReference, hub: &mut impl GlpHub) -> Result<ResolvedGlp> {
    let inventory = hub.inventory(&reference)?;
    let files =
        hf_download::validate_repo_inventory(inventory.filenames.iter().map(String::as_str))?;
    if let Some(requested) = reference.requested_revision() {
        if requested.len() == 40
            && requested.bytes().all(|b| b.is_ascii_hexdigit())
            && !requested.eq_ignore_ascii_case(&inventory.revision)
        {
            bail!(
                "GLP Hub lookup returned a different commit from the explicitly requested revision"
            );
        }
    }
    // Seal the returned commit before any download. Branch movement between
    // inventory and transfer cannot silently select different tensor bytes.
    let resolved = reference.resolve(&inventory.revision)?;
    let candidates: Vec<_> = files
        .into_iter()
        .filter(|name| name.to_ascii_lowercase().ends_with(".gguf"))
        .collect();
    let filename = if let Some(filename) = resolved.filename() {
        if !candidates.iter().any(|candidate| candidate == filename) {
            bail!("explicit GLP filename {filename} is not a GGUF in the resolved repository inventory");
        }
        filename.to_owned()
    } else {
        match candidates.as_slice() {
            [filename] => filename.clone(),
            [] => bail!("no GLP GGUF in {}", resolved.repo_id()),
            _ => bail!(
                "ambiguous GLP files in {}: {}; use a full Hub file URL",
                resolved.repo_id(),
                candidates.join(", ")
            ),
        }
    };
    let path = hub.download(&resolved, &filename)?;
    Ok(ResolvedGlp {
        path,
        source_repo: Some(resolved.repo_id().to_owned()),
        source_revision: Some(resolved.revision().to_owned()),
        source_filename: Some(filename),
    })
}

#[cfg(test)]
#[path = "discovery_tests.rs"]
mod tests;

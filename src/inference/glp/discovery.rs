//! Turn `--glp` into one checked GLP file for the model being loaded.
//!
//! Bare `--glp` uses the tested file in `checkpoint.rs` for the checkpoint the
//! weights match, and nothing else. A path, `OWNER/REPO` or Hugging Face file
//! URL is the user's choice and only has to be runnable.

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use mlx_native::gguf::GgufFile;
use sha2::{Digest, Sha256};

use super::checkpoint::{self, Finding, Identity};
use super::compatibility::CheckpointIdentity;
use super::envelope;
use super::standard::support::{self, Base, Geometry};
use crate::arch::entries::inkling2_loop;
use crate::core::bounded_file::StableRegularFile;
use crate::input::hf_download::{self, HubApi};
use crate::input::hf_reference::{HfModelReference, ResolvedHfModelReference};

struct ResolvedGlp {
    path: PathBuf,
    /// What the user can paste back to get the same file.
    source: String,
}

/// Model architectures whose serving engines bind a GLP vector. Any other
/// architecture would silently ignore the vector, so loading one with GLP
/// requested is refused instead. gemma4 (ADR-053 dual hook sites, #299,
/// 2026-10-13) binds the `residual_stream_post_layer` site only — its engine
/// passes that single-site family set at bind, so a writer-site
/// (`ffn_out_pre_residual`) vector is refused by name on gemma4 even though
/// the architecture itself is servable with `--glp`.
pub const GLP_SERVING_ARCHITECTURES: &[&str] =
    &["qwen35", "qwen35moe", "deepseek4", "gemma4", "deepseek41"];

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
/// resolved or run on this model fails the load; it never falls back to
/// unsteered serving.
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
    resolve_once(reference, model_path).map_err(GlpLoadError::Unusable)
}

/// Startup checks the reference before loading weights and the load asks again.
/// Say it, and reach for the network, only the first time.
fn resolve_once(reference: &Path, model_path: &Path) -> Result<PathBuf> {
    type Resolved = std::collections::HashMap<(PathBuf, PathBuf), PathBuf>;
    static RESOLVED: std::sync::LazyLock<std::sync::Mutex<Resolved>> =
        std::sync::LazyLock::new(Default::default);
    let model_key = std::fs::canonicalize(model_path)
        .with_context(|| format!("canonicalize model {} for GLP", model_path.display()))?;
    let key = (reference.to_path_buf(), model_key);
    let mut resolved = RESOLVED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(path) = resolved.get(&key).filter(|path| path.is_file()) {
        return Ok(path.clone());
    }
    let model = crate::inference::gguf_storage::open(model_path).context("open the model for GLP")?;
    let finding = checkpoint::identify(&model)?;
    let mut hub = LiveHub { api: None };
    let glp = if reference == Path::new("auto") && !reference.is_file() {
        resolve_default(&finding, &mut hub)?
    } else {
        let glp = resolve_reference(reference, &mut hub)
            .with_context(|| format!("resolve --glp {}", reference.display()))?;
        if let Some(warning) = check_choice(&glp, &model, &finding)? {
            eprintln!("GLP warning: {warning}");
        }
        glp
    };
    eprintln!("GLP: using {}; {}", glp.source, finding.text);
    resolved.insert(key, glp.path.clone());
    Ok(glp.path)
}

fn resolve_default(finding: &Finding, hub: &mut LiveHub) -> Result<ResolvedGlp> {
    match finding.identity {
        Identity::Matches(checkpoint) => resolve_pinned(checkpoint, hub),
        _ => bail!(
            "{}, so hf2q does not pick a GLP file for it; name one with --glp PATH, --glp OWNER/REPO or --glp URL{}",
            finding.text,
            match finding.nearest.and_then(|checkpoint| checkpoint.glp.as_ref()) {
                Some(default) => format!(" (the tested one for {} is {})", finding.nearest.map_or("", |c| c.name), default.url()),
                None => String::new(),
            }
        ),
    }
}

/// Refuse a file that cannot run here or was made for another model. Returns at
/// most one warning.
fn check_choice(glp: &ResolvedGlp, model: &GgufFile, finding: &Finding) -> Result<Option<String>> {
    let bytes = super::standard::read_bytes(&glp.path)?;
    if super::flash1017::native_namespace(&bytes)? {
        // Written by `hf2q calibrate`; the engine's own reader checks it.
        return Ok(None);
    }
    let problems = support::problems(&bytes, &Geometry::of(model)?.context(support::NOT_STEERED)?)
        .with_context(|| format!("{} is not a readable GLP file", glp.source))?;
    ensure!(
        problems.is_empty(),
        "hf2q cannot run {} on this model: {}",
        glp.source,
        problems.join("; ")
    );
    base_warning(&support::declared_base(&bytes)?, finding)
}

fn base_warning(base: &Base, finding: &Finding) -> Result<Option<String>> {
    let Identity::Matches(checkpoint) = finding.identity else {
        return Ok(Some("it is not known whether this file fits these weights; check its output".into()));
    };
    let plain = |name: &str| {
        name.rsplit('/')
            .next()
            .unwrap_or(name)
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '.')
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let ours = plain(checkpoint.name);
    Ok(match base {
        Base::Unnamed => Some(format!(
            "the file does not name the model it was made for, so whether it fits {} is unverified",
            checkpoint.name
        )),
        Base::Named(names) if names.iter().any(|name| plain(name) == ours) => None,
        Base::Named(names) if names.iter().any(|name| plain(name).contains(&ours)) => Some(format!(
            "the file was made for {}, a variant of {}",
            names[0], checkpoint.name
        )),
        Base::Named(names) => bail!(
            "this GLP file was made for {}, but the model is {}",
            names[0], checkpoint.name
        ),
    })
}

/// `hf2q glp-inspect --published`: what is on the Hub for this model, and
/// whether hf2q can run it. Changes nothing and picks nothing.
pub(crate) fn list_published(model_path: &Path) -> Result<()> {
    const MAX_REPOS: usize = 50;
    const MAX_BYTES: u64 = 16 * 1024 * 1024;
    let model = crate::inference::gguf_storage::open(model_path).context("open the model")?;
    let finding = checkpoint::identify(&model)?;
    println!("{}", finding.text);
    let nearest = finding.nearest.context("hf2q cannot search without knowing the model")?;
    let geometry = Geometry::of(&model)?;
    let default = nearest.glp.as_ref();
    if default.is_none() {
        println!("hf2q has no tested GLP for {} yet.", nearest.name);
    }
    let mut hub = LiveHub { api: None };
    let mut repos: std::collections::BTreeSet<_> = hf_download::search_hub_model_repos(
        hub.api()?,
        &format!("{} GLP", nearest.name),
        MAX_REPOS,
    )?
    .into_iter()
    .collect();
    repos.extend(default.map(|default| default.repository.to_owned()));
    for repo in repos {
        let inventory = match hub.inventory(&HfModelReference::parse(&repo, None)?) {
            Ok(inventory) => inventory,
            Err(error) => {
                println!("{repo}: cannot be read: {error:#}");
                continue;
            }
        };
        for filename in inventory.filenames.iter().filter(|name| is_gguf(name)) {
            let handle = hf_download::hub_model_repo(hub.api()?, &repo);
            let verdict = match handle
                .download_file_to_bytes()
                .filename(filename.clone())
                .revision(inventory.revision.clone())
                .range(0..MAX_BYTES)
                .send()
            {
                Err(hf_hub::HFError::Forbidden { .. } | hf_hub::HFError::AuthRequired { .. }) => {
                    format!("cannot be read: ask for access at https://huggingface.co/{repo}")
                }
                Err(error) => format!("cannot be read: {error}"),
                Ok(bytes) if bytes.len() as u64 == MAX_BYTES => "too large to be a GLP file".into(),
                Ok(bytes) => match geometry
                    .as_ref()
                    .map_or_else(|| Ok(vec![support::NOT_STEERED.into()]), |g| support::problems(&bytes, g))
                {
                    Err(error) => format!("not a readable GLP file: {error:#}"),
                    Ok(problems) if !problems.is_empty() => {
                        format!("hf2q cannot run it: {}", problems.join("; "))
                    }
                    Ok(_) => {
                        let tested = default
                            .is_some_and(|d| hex::encode(Sha256::digest(&bytes)) == d.sha256);
                        match (tested, support::declared_base(&bytes)
                            .and_then(|base| base_warning(&base, &finding)))
                        {
                            (true, _) => "runs; tested, used by bare --glp".into(),
                            (false, Ok(None)) => "runs; not tested by hf2q".into(),
                            (false, Ok(Some(warning))) => format!("runs; not tested by hf2q; {warning}"),
                            (false, Err(error)) => format!("refused: {error:#}"),
                        }
                    }
                },
            };
            println!("https://huggingface.co/{repo}/resolve/{}/{filename}\n    {verdict}", inventory.revision);
        }
    }
    Ok(())
}

fn is_gguf(name: &str) -> bool {
    name.to_ascii_lowercase().ends_with(".gguf")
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
    hub: &mut LiveHub,
) -> Result<envelope::Envelope> {
    let checkpoint = inkling_checkpoint();
    // The descriptor already fixed the checkpoint, so the weights need no look.
    let resolved = if reference == Path::new("auto") && !reference.is_file() {
        resolve_pinned(checkpoint::named(inkling2_loop::REPO), hub)?
    } else {
        resolve_reference(reference, hub)?
    };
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

    fn cached(&mut self, reference: &ResolvedHfModelReference, filename: &str) -> Option<PathBuf> {
        hf_download::cached_pinned_file(reference.repo_id(), reference.revision(), filename)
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

fn resolve_reference(reference: &Path, hub: &mut LiveHub) -> Result<ResolvedGlp> {
    if reference.is_file() {
        return Ok(ResolvedGlp {
            path: reference.to_owned(),
            source: reference.display().to_string(),
        });
    }
    let value = reference
        .to_str()
        .context("GLP reference must be a UTF-8 path or Hub reference")?;
    if reference.exists()
        || reference.is_absolute()
        || value.starts_with('.')
        || (is_gguf(value) && !value.starts_with("https://"))
    {
        bail!("GLP local file does not exist or is not a regular file: {}", reference.display());
    }
    let parsed = HfModelReference::parse(value, None)
        .context("--glp expects a local file, owner/repo, or https://huggingface.co/owner/repo/resolve/revision/file.gguf")?;
    resolve_hub(parsed, hub)
}

fn resolve_hub(reference: HfModelReference, hub: &mut LiveHub) -> Result<ResolvedGlp> {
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
        .filter(|name| is_gguf(name))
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
                "{} holds several GGUF files; name one:{}",
                resolved.repo_id(),
                candidates
                    .iter()
                    .map(|name| format!("\n  --glp {}", file_url(&resolved, name)))
                    .collect::<String>()
            ),
        }
    };
    let path = hub.download(&resolved, &filename)?;
    Ok(ResolvedGlp { path, source: file_url(&resolved, &filename) })
}

fn file_url(repo: &ResolvedHfModelReference, filename: &str) -> String {
    format!("https://huggingface.co/{}/resolve/{}/{filename}", repo.repo_id(), repo.revision())
}

fn resolve_pinned(checkpoint: &checkpoint::Checkpoint, hub: &mut LiveHub) -> Result<ResolvedGlp> {
    let name = checkpoint.name;
    let default = checkpoint.glp.as_ref().with_context(|| format!(
        "hf2q has no tested GLP file for {name} yet; name one with --glp PATH, --glp OWNER/REPO or --glp URL"
    ))?;
    let reference = HfModelReference::parse(default.repository, Some(default.revision))?
        .resolve(default.revision)?;
    // The cache comes first, so a default works offline once downloaded.
    let path = match hub.cached(&reference, default.filename) {
        Some(path) => path,
        None => hub
            .download(&reference, default.filename)
            .with_context(|| format!("download the tested GLP file for {name}"))?,
    };
    ensure!(
        hex::encode(Sha256::digest(super::standard::read_bytes(&path)?)) == default.sha256,
        "{} is not the tested GLP file for {name}: its SHA-256 differs; delete it to download it again",
        path.display()
    );
    Ok(ResolvedGlp { path, source: default.url() })
}

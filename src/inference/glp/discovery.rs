//! Turn `--glp` into one checked GLP file for the model being loaded.
//!
//! Bare `--glp` uses the tested file in `checkpoint.rs` for the checkpoint the
//! weights match or come close to, and nothing else. A path, `OWNER/REPO` or Hugging Face file
//! URL is the user's choice and only has to be runnable.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use mlx_native::gguf::GgufFile;
use sha2::{Digest, Sha256};

use super::checkpoint::{self, Finding, Identity};
use super::envelope::{Envelope, Target};
use super::standard::{self, support::{self, Geometry}};
use crate::arch::entries::inkling2_loop;
use crate::input::hf_download::{self, HubApi};
use crate::input::hf_reference::{HfModelReference, ResolvedHfModelReference};

/// The checked bytes of one GLP file. Engines bind these, not the path again.
pub struct Glp {
    pub bytes: Vec<u8>,
    /// What the user can paste back to get the same file.
    pub source: String,
    /// `source` without its place on this host.
    name: String,
}

impl Glp {
    /// The reference to pass on for the same file. It needs no Hub lookup.
    pub fn exact(&self, asked: &Path) -> PathBuf {
        if is_bare(asked) {
            return asked.to_path_buf();
        }
        PathBuf::from(&self.source)
    }
}

/// Whether a file runs on a model, for `serve`, `info` and `glp-inspect` alike.
pub(crate) struct Verdict {
    /// Every reason it cannot run here; empty when it can. Clients see these.
    pub problems: Vec<String>,
    /// What the file or its reader said, for the log.
    pub private: Vec<String>,
    /// At most one thing the user should know about a file that runs.
    pub warning: Option<String>,
}

/// Model architectures whose serving engines bind a GLP vector. Any other
/// architecture would silently ignore the vector, so loading one with GLP
/// requested is refused instead. gemma4 (ADR-053 dual hook sites, #299,
/// 2026-10-13) binds the `residual_stream_post_layer` site only — its engine
/// passes that single-site family set at bind, so a writer-site
/// (`ffn_out_pre_residual`) vector is refused by name on gemma4 even though
/// the architecture itself is servable with `--glp`.
pub const GLP_SERVING_ARCHITECTURES: &[&str] =
    &["qwen35", "qwen35moe", "qwen4exp", "deepseek4", "gemma4", "deepseek41"];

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

impl GlpLoadError {
    /// The reason for a client on another host, if hf2q wrote one for it.
    pub(crate) fn public_reason(&self) -> Option<&str> {
        let Self::Unusable(error) = self else { return None };
        error.downcast_ref::<Public>().map(|text| text.0.as_str())
    }
}

/// Text written for a client: it names files and never says where they are.
/// Every other error stays in the server log.
#[derive(Debug)]
struct Public(String);

impl std::fmt::Display for Public {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// The file name in a path or web URL. A directory's name is not shown.
fn short_name(reference: &Path) -> String {
    let text = reference.to_string_lossy();
    let path = match text.contains("://") {
        true => url::Url::parse(&text).ok().filter(|url| url.scheme() == "https")
            .map_or(String::new(), |url| url.path().to_owned()),
        false if reference.is_dir() => String::new(),
        false => text.split(['?', '#']).next().unwrap_or_default().to_owned(),
    };
    match path.rsplit('/').next() {
        Some(name) if !name.is_empty() => name.to_owned(),
        _ => "the given reference".into(),
    }
}

/// The model a GLP file names, for a client: a repository, or no name at all.
pub(super) fn model_name(declared: &str) -> String {
    HfModelReference::parse(declared, None).map_or("another model".into(), |repo| repo.repo_id().to_owned())
}

impl std::error::Error for GlpLoadError {}

/// Refuse `--glp` for a family whose engine would ignore it.
pub fn ensure_steerable(architecture: &str, model_path: &Path) -> std::result::Result<(), GlpLoadError> {
    if GLP_SERVING_ARCHITECTURES.contains(&architecture) {
        return Ok(());
    }
    Err(GlpLoadError::UnsupportedArchitecture {
        architecture: architecture.to_string(),
        model_path: model_path.to_path_buf(),
    })
}

/// Turn the server's `--glp` value into checked bytes for the model being
/// loaded. Every engine calls this with the file it opened, on every load, so a
/// model or GLP file replaced at the same path is judged again. A value that
/// cannot be resolved or run on this model fails the load; it never falls back
/// to unsteered serving.
pub fn admit(reference: &Path, model: &GgufFile) -> std::result::Result<Glp, GlpLoadError> {
    let (glp, finding, warning) = check_for(reference, model).map_err(GlpLoadError::Unusable)?;
    announce(&glp, &finding, warning);
    if let Some(steers) = super::envelope::published_use(model, &glp.bytes) {
        eprintln!("GLP: the file does not say how it applies to this model; hf2q uses {steers}");
    }
    Ok(glp)
}

/// [`admit`] without telling the operator, for decisions made before a load.
pub fn check(reference: &Path, model: &GgufFile) -> std::result::Result<Glp, GlpLoadError> {
    Ok(check_for(reference, model).map_err(GlpLoadError::Unusable)?.0)
}

fn check_for(reference: &Path, model: &GgufFile) -> Result<(Glp, Finding, Option<String>)> {
    let finding = checkpoint::identify(model)
        .context(Public("hf2q could not read the model's weights to identify it".into()))?;
    let glp = resolve(reference, &finding)?;
    let verdict = judge(&glp.bytes, model, &finding)
        .with_context(|| Public(format!("{} is not a readable GLP file", glp.name)))
        .with_context(|| format!("--glp {}", glp.source))?;
    if !verdict.problems.is_empty() {
        let public = Public(format!("hf2q cannot run {} on this model: {}", glp.name, verdict.problems.join("; ")));
        let error = match verdict.private.is_empty() {
            true => anyhow::Error::msg(public),
            false => anyhow::Error::msg(verdict.private.join("; ")).context(public),
        };
        return Err(error.context(format!("--glp {}", glp.source)));
    }
    Ok((glp, finding, verdict.warning))
}

/// Also when a file of that name lies here: nobody chose it. `./auto` names it.
fn is_bare(reference: &Path) -> bool {
    reference == Path::new("auto")
}

fn announce(glp: &Glp, finding: &Finding, warning: Option<String>) {
    if let Some(warning) = warning {
        eprintln!("GLP warning: {warning}");
    }
    eprintln!("GLP: using {}; {}", glp.source, finding.text);
}

fn resolve(reference: &Path, finding: &Finding) -> Result<Glp> {
    let mut hub = LiveHub { api: None };
    if is_bare(reference) {
        return resolve_default(finding, &mut hub);
    }
    resolve_reference(reference, &mut hub)
        .with_context(|| format!("--glp {}", reference.display()))
}

fn resolve_default(finding: &Finding, hub: &mut LiveHub) -> Result<Glp> {
    const NAME_ONE: &str = "name one with --glp PATH, --glp OWNER/REPO or --glp URL";
    if let Some((checkpoint, default)) = finding.default() {
        return resolve_pinned(checkpoint.name(), default, hub);
    }
    if let Identity::Matches(checkpoint) | Identity::Close(checkpoint) = finding.identity {
        if checkpoint.glp.is_none() {
            bail!(Public(format!(
                "{}. hf2q has no tested GLP file for {} yet; {NAME_ONE}",
                finding.text,
                checkpoint.name()
            )));
        }
    }
    let tested = finding.nearest.and_then(|near| Some((near.name(), near.glp.as_ref()?)));
    bail!(Public(format!(
        "{}. hf2q does not pick a GLP file for it; {NAME_ONE}{}",
        finding.text,
        tested.map_or(String::new(), |(name, file)| format!(" (the tested one for {name} is {})", file.url()))
    )))
}

/// The file bare `--glp` uses for this model. It needs no warning: the one for
/// Qwen3.8 names an earlier commit, the one for Inkling names no model.
fn is_tested(bytes: &[u8], finding: &Finding) -> bool {
    finding
        .default()
        .is_some_and(|(_, default)| default.sha256 == hex::encode(Sha256::digest(bytes)))
}

/// The models a GLP file says it was made for. `read` is the file as the
/// engine reads it; one that `hf2q calibrate` wrote says nothing without it.
fn made_for(bytes: &[u8], read: Option<&Envelope>) -> Result<Vec<String>> {
    if super::flash1017::native_namespace(bytes)? {
        return Ok(read.map(|envelope| envelope.checkpoint().names()).unwrap_or_default());
    }
    support::declared_base(bytes)
}

/// Errors only when the bytes are not a GLP file at all.
pub(crate) fn judge(bytes: &[u8], model: &GgufFile, finding: &Finding) -> Result<Verdict> {
    // Files `hf2q calibrate` wrote; only the engine's own reader knows the format.
    let native = match Geometry::of(model)? {
        Some(geometry) if geometry.architecture == "deepseek41" && super::flash1017::native_namespace(bytes)? => {
            Ok(super::flash1017::read_native(bytes, None))
        }
        Some(geometry) => Err(geometry),
        None if model.metadata_string("general.architecture") == Some(inkling2_loop::ENTRY.arch) => {
            Ok(read_inkling_for(bytes, None, Some("")))
        }
        None => {
            return Ok(Verdict { problems: vec![support::NOT_STEERED.into()], private: Vec::new(), warning: None });
        }
    };
    let mut private = Vec::new();
    let mut other_revision = None;
    let (mut problems, made_for) = match native {
        Ok(Ok(envelope)) => {
            other_revision = finding.revision_warning(envelope.checkpoint().revision.as_deref());
            (Vec::new(), made_for(bytes, Some(&envelope))?)
        }
        Ok(Err(error)) => {
            let reason = match error.downcast_ref::<super::envelope::Unfit>() {
                Some(unfit) => unfit.to_string(),
                None => {
                    private.push(format!("{error:#}"));
                    support::MALFORMED.into()
                }
            };
            (vec![reason], made_for(bytes, None)?)
        }
        Err(geometry) => {
            // Many published files state no revision.
            if let Some(own) = support::declared_revision(bytes)? {
                other_revision = finding.revision_warning(Some(&own));
            }
            (support::problems(bytes, &geometry, &mut private)?, support::declared_base(bytes)?)
        }
    };
    let warning = match finding.admit(&made_for) {
        Ok(warning) => warning.or(other_revision).filter(|_| !is_tested(bytes, finding)),
        Err(error) => {
            let named = [model_name(&made_for[0])];
            let public = finding.admit(&named).err().map(|p| p.to_string());
            let detail = error.to_string();
            if public.as_ref() != Some(&detail) {
                private.push(detail);
            }
            // First: the wrong model is why the rest does not fit. The Inkling
            // reader has already said it.
            let public = public.filter(|public| !problems.iter().any(|problem| problem.contains(public)));
            problems.splice(0..0, public);
            None
        }
    };
    Ok(Verdict { problems, private, warning })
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
    let default = nearest.glp.as_ref();
    let used = finding.default().is_some();
    if default.is_none() {
        println!("hf2q has no tested GLP for {} yet.", nearest.name());
    }
    let mut hub = LiveHub { api: None };
    let mut repos: std::collections::BTreeSet<_> = hf_download::search_hub_model_repos(
        hub.api()?,
        &format!("{} GLP", nearest.name()),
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
                Ok(bytes) if bytes.len() as u64 == MAX_BYTES => "not checked, it is larger than 16 MiB; to try it, name its URL with --glp".into(),
                Ok(bytes) => match judge(&bytes, &model, &finding) {
                    Err(error) => format!("not a readable GLP file: {error:#}"),
                    Ok(Verdict { problems, private, .. }) if !problems.is_empty() => {
                        format!("hf2q cannot run it: {}", [problems, private].concat().join("; "))
                    }
                    Ok(Verdict { warning, .. }) => {
                        let tested = default
                            .is_some_and(|d| hex::encode(Sha256::digest(&bytes)) == d.sha256);
                        let status = match (tested, used) {
                            (true, true) => "tested, used by bare --glp".into(),
                            (true, false) => format!("tested on {}, not on these weights", nearest.name()),
                            (false, _) => "not tested by hf2q".to_owned(),
                        };
                        match warning {
                            Some(warning) => format!("runs; {status}; {warning}"),
                            None => format!("runs; {status}"),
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

/// Inkling's own loaders call this with the text weights they are about to
/// place. `weights` identifies an ordinary GGUF file by its content.
pub(crate) fn load_inkling_glp(
    reference: &Path,
    dose: Option<f32>,
    model: &GgufFile,
    weights: Option<&str>,
) -> Result<Envelope> {
    let finding = checkpoint::identify(model)?;
    let glp = resolve(reference, &finding)?;
    let envelope = read_inkling_for(&glp.bytes, dose, weights)
        .with_context(|| format!("bind Inkling GLP modifier {}", glp.source))?;
    let warning = if is_tested(&glp.bytes, &finding) {
        None
    } else {
        let checkpoint = envelope.checkpoint();
        finding.admit(&made_for(&glp.bytes, Some(&envelope))?)?.or(finding.revision_warning(checkpoint.revision.as_deref()))
    };
    announce(&glp, &finding, warning);
    Ok(envelope)
}

pub(crate) fn read_inkling_glp(bytes: &[u8], dose: Option<f32>) -> Result<Envelope> {
    read_inkling_for(bytes, dose, None)
}

fn read_inkling_for(bytes: &[u8], dose: Option<f32>, weights: Option<&str>) -> Result<Envelope> {
    let target = Target {
        architecture: inkling2_loop::ENTRY.arch,
        checkpoint: &checkpoint::named(inkling2_loop::REPO).identity(),
        layers: 24,
        hidden: 2304,
        residual_streams: 1,
    };
    match weights {
        Some(weights) => Envelope::read_inkling_public(bytes, &target, dose, weights),
        None => Envelope::read(bytes, &target, dose),
    }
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
            .with_context(|| Public(format!("Hugging Face did not list the files of {}", reference.repo_id())))?;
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
        )
        .with_context(|| Public(format!("{} could not be downloaded", file_url(reference, filename))))?)
    }
}

fn read(path: &Path, source: String, name: String) -> Result<Glp> {
    if path.metadata().is_ok_and(|file| file.len() > standard::MAX_FILE_BYTES as u64) {
        bail!(Public(format!("{name} is too large to be a GLP file")));
    }
    let bytes = standard::read_bytes(path)
        .with_context(|| path.display().to_string())
        .with_context(|| Public(format!("hf2q could not read {name}")))?;
    Ok(Glp { bytes, source, name })
}

fn resolve_reference(reference: &Path, hub: &mut LiveHub) -> Result<Glp> {
    let name = short_name(reference);
    if reference.is_file() {
        return read(reference, reference.display().to_string(), name);
    }
    let value = reference
        .to_str()
        .context("GLP reference must be a UTF-8 path or Hub reference")?;
    if reference.symlink_metadata().is_ok()
        || reference.is_absolute()
        || value.starts_with('.')
        || (is_gguf(value) && !value.starts_with("https://"))
    {
        bail!(Public(format!("--glp cannot use {name}; it does not exist or is not a file")));
    }
    let parsed = HfModelReference::parse(value, None)
        .with_context(|| Public(format!("--glp cannot use {name}; it takes a local file, owner/repo, or https://huggingface.co/owner/repo/resolve/revision/file.gguf")))?;
    resolve_hub(parsed, hub)
}

fn resolve_hub(reference: HfModelReference, hub: &mut LiveHub) -> Result<Glp> {
    // An exact file needs no lookup, so it works offline once cached.
    if let (Some(revision), Some(filename)) = (reference.requested_revision(), reference.filename()) {
        if let Ok(exact) = reference.clone().resolve(revision) {
            if let Some(path) = hub.cached(&exact, filename) {
                let url = file_url(&exact, filename);
                return read(&path, url.clone(), url);
            }
        }
    }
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
            bail!(Public(format!("{} has no GGUF file {filename}", resolved.repo_id())));
        }
        filename.to_owned()
    } else {
        match candidates.as_slice() {
            [filename] => filename.clone(),
            [] => bail!(Public(format!("no GLP GGUF in {}", resolved.repo_id()))),
            _ => bail!(Public(format!(
                "{} holds several GGUF files; name one:{}",
                resolved.repo_id(),
                candidates
                    .iter()
                    .map(|name| format!("\n  --glp {}", file_url(&resolved, name)))
                    .collect::<String>()
            ))),
        }
    };
    let path = hub.download(&resolved, &filename)?;
    let url = file_url(&resolved, &filename);
    read(&path, url.clone(), url)
}

fn file_url(repo: &ResolvedHfModelReference, filename: &str) -> String {
    format!("https://huggingface.co/{}/resolve/{}/{filename}", repo.repo_id(), repo.revision())
}

fn resolve_pinned(name: &str, default: &checkpoint::Default, hub: &mut LiveHub) -> Result<Glp> {
    let reference = HfModelReference::parse(default.repository, Some(default.revision))?
        .resolve(default.revision)?;
    // The cache comes first, so a default works offline once downloaded.
    let path = match hub.cached(&reference, default.filename) {
        Some(path) => path,
        None => hub
            .download(&reference, default.filename)
            .with_context(|| {
                format!("download the tested GLP file for {name} (or use a file you have with --glp PATH)")
            })?,
    };
    let glp = read(&path, default.url(), default.url())?;
    if hex::encode(Sha256::digest(&glp.bytes)) != default.sha256 {
        return Err(anyhow::Error::msg(Public(format!(
            "the cached {} is not the tested GLP file for {name}: its SHA-256 differs; delete it to download it again",
            default.filename
        ))))
        .with_context(|| path.display().to_string());
    }
    Ok(glp)
}


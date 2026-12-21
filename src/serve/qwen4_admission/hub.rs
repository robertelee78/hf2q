//! Only the locked official source can create a missing publication, and only
//! from a CLI operand. Never treat arbitrary hosted GGUFs as C2 evidence.
use super::*;
use crate::{
    input::{
        hf_download::{
            self,
            qwen4::{REPOSITORY, REVISION},
        },
        hf_reference::HfModelReference,
    },
    model_spec::{managed_model_root, managed_revision_dir, RepositoryModelSpec},
    progress::ProgressReporter,
};
use std::{fs, path::PathBuf};

const NAME: &str = "Qwen4-35B-A3B-BF16.hf2q.json";

fn destination(repo: &RepositoryModelSpec, output: Option<&Path>) -> Result<PathBuf> {
    ensure!(
        repo.repository == REPOSITORY
            && repo
                .requested_selector()
                .is_none_or(|s| s.eq_ignore_ascii_case("bf16")),
        "only {REPOSITORY}[:BF16] at {REVISION} is admitted for Qwen4"
    );
    let path = match output {
        Some(path) if path.is_dir() => path.join(NAME),
        Some(path) => path.to_owned(),
        None => managed_revision_dir(&managed_model_root()?, REPOSITORY, REVISION)?.join(NAME),
    };
    ensure!(
        crate::core::split_artifact::is_split_document_path(&path),
        "Qwen4 Hub output must be a .hf2q.json descriptor or an existing directory"
    );
    Ok(path)
}

pub(super) fn resolve(
    repo: &RepositoryModelSpec,
    output: Option<&Path>,
    config: &EngineConfig,
    preflight: bool,
    images: bool,
) -> Result<PathBuf> {
    let path = destination(repo, output)?;
    if path.try_exists()? {
        // The caller runs C2 verification and D1 target/draft pins, even
        // when the operator selected a cached publication by Hub name.
        return Ok(path);
    }
    ensure!(
        !preflight,
        "Qwen4 static preflight will not download a missing publication"
    );
    ensure!(
        !std::env::var("HF_HUB_OFFLINE").is_ok_and(|v| {
            ["1", "true", "yes", "on"]
                .iter()
                .any(|s| v.eq_ignore_ascii_case(s))
        }),
        "missing local Qwen4 publication with HF_HUB_OFFLINE enabled"
    );
    let reference = HfModelReference::parse(REPOSITORY, Some(REVISION))?;
    let source = hf_download::resolve_native_source_plan(reference.clone())?;
    ensure!(
        source.repository == REPOSITORY && source.revision == REVISION,
        "Qwen4 source revision drift"
    );
    let device = MlxDevice::new()?;
    let (_, _reservation) = resident_memory::process().admit(&path, |other| {
        let limits = Limits::new(
            ple::Capacity::read(Some(&device))?,
            other,
            None,
            config.kv_cache_budget_bytes.filter(|n| *n != 0),
        );
        let peak = plan::before_transfer(source.total_weight_bytes, config, &limits, images)?;
        Ok::<_, anyhow::Error>((
            (),
            Commitment {
                model_file_bytes: peak,
                ..Default::default()
            },
        ))
    })?;
    drop(device);
    hf_download::check_native_source_conversion_plan(
        &source,
        &path,
        source.output_upper_bound_bytes,
    )?;
    let snapshot = hf_download::download_model_reference(reference, &ProgressReporter::new())?;
    ensure!(
        snapshot.reference().revision() == REVISION,
        "Qwen4 download revision drift"
    );
    // Hub snapshots may use symlinks. C2 requires regular no-follow inputs.
    // Pin the verified inodes with private, same-filesystem hardlinks; C2
    // hashes every input again. No model payload is copied or rewritten.
    let root = hf_download::resolve_hf_cache_dir().canonicalize()?;
    let inputs = tempfile::Builder::new()
        .prefix("qwen4-source-")
        .tempdir_in(&root)?;
    for record in snapshot.manifest() {
        let name = Path::new(&record.filename);
        ensure!(
            name.file_name() == Some(name.as_os_str()),
            "unexpected Qwen4 source path"
        );
        let file = snapshot.local_dir().join(name).canonicalize()?;
        ensure!(
            file.starts_with(&root) && file.is_file(),
            "Qwen4 source outside Hub cache"
        );
        fs::hard_link(file, inputs.path().join(name))?;
    }
    crate::convert::arch::qwen4exp::convert(
        "qwen4exp",
        inputs.path(),
        "bf16",
        &path,
        false,
        false,
    )?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_spec::parse_repository_spec;

    #[test]
    fn transfer_bounds_prepared_tags_and_all_slots() -> Result<()> {
        let mut config = EngineConfig {
            requested_context: operator_settings::requested_context(Some(8192), None)
                .map_err(anyhow::Error::msg)?,
            experimental_qwen4_ple: Some(ple::Placement::SsdPrefetch),
            engine_mode: EngineMode::SerialFifo,
            ..Default::default()
        };
        let live = super::super::tests::capacity();
        let mut limits = Limits::new(live, 0, Some(u64::MAX), None);
        let weights = 64 << 30;
        let peak = plan::before_transfer(weights, &config, &limits, false)?;
        limits.effective_peak_limit = peak;
        assert!(plan::before_transfer(weights, &config, &limits, true).is_err());
        // Another 256 pages of BF16 require one more page of tags, even
        // before conversion provides an exact projection inventory.
        let page = live.page as u64;
        let extra = 256 * page;
        limits.effective_peak_limit = peak + extra + page - 1;
        assert!(plan::before_transfer(weights + extra, &config, &limits, false).is_err());
        limits.effective_peak_limit += 1;
        plan::before_transfer(weights + extra, &config, &limits, false)?;
        config.engine_mode = EngineMode::SlotAware { max_slots: 4 };
        assert!(plan::before_transfer(weights, &config, &limits, false).is_err());
        Ok(())
    }

    #[test]
    fn hub_is_pinned_and_static_never_fetches() -> Result<()> {
        let root = tempfile::tempdir()?;
        let output = Some(root.path());
        let valid = parse_repository_spec(&format!("{REPOSITORY}:BF16"))?;
        assert_eq!(destination(&valid, output)?, root.path().join(NAME));
        for bad in ["other/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B:Q4_K_M"] {
            assert!(destination(&parse_repository_spec(bad)?, output).is_err());
        }
        let error = resolve(&valid, output, &EngineConfig::default(), true, false).unwrap_err();
        assert!(error.to_string().contains("will not download"));
        Ok(())
    }
}

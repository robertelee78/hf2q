//! Ordinary Inkling startup policy. Native execution and HTTP stay on the
//! same worker/parser/scheduler used by the separate source control.
use super::*;
use crate::inference::glp::{
    compatibility::CheckpointIdentity,
    envelope::{self, Envelope},
};
use mlx_native::gguf::GgufFile;

pub(super) fn load_glp(
    reference: &Path,
    model_path: &Path,
    file: &GgufFile,
    dose: Option<f32>,
    weight_identity: &str,
) -> Result<Envelope> {
    let resolved = crate::inference::glp::discovery::resolve_glp(
        reference,
        model_path,
        &crate::progress::ProgressReporter::new(),
    )?;
    let size = resolved.path.metadata()?.len();
    let bytes = crate::core::bounded_file::StableRegularFile::open_operator_path_exact(
        &resolved.path,
        size,
    )?
    .context("expected a stable regular Inkling GLP file")?
    .read_bounded(1024 * 1024)?
    .context("Inkling GLP changed or exceeds 1 MiB")?;
    // Ancestry is not evidence of a served checkpoint. The public envelope
    // reader binds the actual tensor identity separately from display metadata.
    let checkpoint = CheckpointIdentity::default();
    let target = envelope::Target {
        architecture: crate::arch::entries::inkling2_loop::ENTRY.arch,
        checkpoint: &checkpoint,
        layers: file
            .metadata_u32("inkling2_loop.block_count")
            .context("missing Inkling block count")?,
        hidden: file
            .metadata_u32("inkling2_loop.embedding_length")
            .context("missing Inkling width")?,
        residual_streams: 1,
    };
    Envelope::read_inkling_public(&bytes, &target, dose, weight_identity)
}

pub(super) fn validate_config(path: Option<&Path>, file: &GgufFile) -> Result<()> {
    let Some(path) = path else {
        return Ok(());
    };
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)
        .with_context(|| format!("read --config {}", path.display()))?;
    let text = value.get("text_config").unwrap_or(&value);
    anyhow::ensure!(
        matches!(
            value["model_type"].as_str(),
            Some("inkling2_loop" | "inkling2_loop_text")
        ),
        "--config is not an Inkling configuration"
    );
    for (field, key) in [
        ("hidden_size", "inkling2_loop.embedding_length"),
        ("num_hidden_layers", "inkling2_loop.block_count"),
        ("num_attention_heads", "inkling2_loop.attention.head_count"),
        (
            "num_key_value_heads",
            "inkling2_loop.attention.head_count_kv",
        ),
        ("num_local_experts", "inkling2_loop.expert_count"),
        ("num_experts_per_tok", "inkling2_loop.expert_used_count"),
    ] {
        if let Some(value) = text.get(field) {
            let expected = value
                .as_u64()
                .context("non-integer Inkling configuration dimension")?;
            let matches = match file.metadata(key) {
                Some(mlx_native::gguf::MetadataValue::Array(values)) => {
                    !values.is_empty()
                        && values
                            .iter()
                            .all(|value| value.as_u32().map(u64::from) == Some(expected))
                }
                _ => file.metadata_u32(key).map(u64::from) == Some(expected),
            };
            anyhow::ensure!(
                matches,
                "--config {field} disagrees with the actual GGUF {key}"
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn serve(
    args: &cli::ServeArgs,
    state: api::AppState,
    file: GgufFile,
    requested: Option<operator_settings::RequestedContext>,
    kv_ceiling: Option<u64>,
    launch_alias: Option<&str>,
    model_authority: Option<&crate::core::bounded_file::StableRegularFile>,
    projector_authority: Option<&crate::core::bounded_file::StableRegularFile>,
    automatic_projector: bool,
    inherited_listener: Option<std::net::TcpListener>,
    mut lifeline: Option<ChatParentLifeline>,
    mut progress: Option<ChatStartupProgress>,
    mut startup_ui: Option<DirectStartupUi>,
    mut log_capture: Option<operator_ui::StartupLogGuard>,
    log_format: cli::LogFormat,
) -> Result<()> {
    api::inkling::check_gate()?;
    let validate_authorities = || -> Result<()> {
        for (path, authority, role) in [
            (args.model.as_deref(), model_authority, "model"),
            (args.mmproj.as_deref(), projector_authority, "projector"),
        ] {
            if let (Some(path), Some(authority)) = (path, authority) {
                anyhow::ensure!(
                    authority.is_stable()?
                        && crate::core::bounded_file::regular_path_matches_identity(
                            path,
                            authority.identity()
                        )?,
                    "resolved Inkling {role} changed before native activation"
                );
            }
        }
        Ok(())
    };
    validate_authorities()?;
    let projector = args
        .mmproj
        .as_ref()
        .map(|path| {
            projector_authority
                .map(|authority| authority.activation_path())
                .unwrap_or_else(|| Ok(path.clone()))
        })
        .transpose()?;
    for (set, name) in [
        (args.embedding_model.is_some(), "--embedding-model"),
        (
            args.cache_dir.is_some(),
            "--cache-dir (the native worker exposes its loaded model only)",
        ),
        (args.dwq_overlay.is_some(), "--dwq-overlay"),
        (args.kv_graft.is_some(), "--kv-graft"),
        (args.planning.kv_persist_path.is_some(), "--kv-persist"),
        (
            args.planning.slot_spill_budget.is_some(),
            "--slot-spill-budget",
        ),
        (args.lcp_resume_budget.is_some(), "--lcp-resume-budget"),
        (
            args.experimental_qwen4_preflight,
            "--experimental-qwen4-preflight",
        ),
    ] {
        anyhow::ensure!(!set, "Inkling public serving does not support {name}");
    }
    validate_config(args.config.as_deref(), &file)?;
    let context_explicit = requested.is_some();
    let resolved = operator_settings::resolve_context_for_gguf(&file, requested)
        .map_err(anyhow::Error::msg)?;
    let context = if context_explicit {
        resolved.effective_tokens as usize
    } else {
        (resolved.declared_tokens as usize).min(8192)
    };
    anyhow::ensure!(
        matches!(args.overflow_policy, None | Some(cli::OverflowPolicyArg::Reject)),
        "Inkling public serving supports only --overflow-policy reject; native histories cannot be truncated or summarized"
    );
    let rt = tokio::runtime::Runtime::new().context("building Inkling runtime")?;
    let listener = rt.block_on(async {
        match inherited_listener {
            Some(listener) => {
                tokio::net::TcpListener::from_std(listener).context("adopt chat-owned listener")
            }
            None => tokio::net::TcpListener::bind((state.config.host.as_str(), state.config.port))
                .await
                .context("bind Inkling HTTP listener"),
        }
    })?;
    let address = listener.local_addr()?;
    let mut discovery_registration = None;
    let mut operator_guard = None;
    api::inkling::native::serve_public(
        args,
        state,
        file,
        context,
        context_explicit,
        kv_ceiling,
        launch_alias,
        projector.as_deref(),
        automatic_projector,
        &rt,
        listener,
        |listener, model, slots, context| {
            validate_authorities()?;
            drop(progress.take());
            if let Some(lifeline) = lifeline.as_mut() {
                lifeline.publish_ready(address.port())?;
            }
            if discovery::is_supported() {
                match rt.block_on(discovery::register_bound_listener(listener)) {
                    Ok(registration) => discovery_registration = Some(registration),
                    Err(error) => {
                        tracing::warn!(%error, "LocalOnly discovery unavailable; HTTP serving continues")
                    }
                }
            }
            if let Some(ui) = startup_ui.as_mut() {
                let _ = ui.listener_bound(&format!("http://{address}"), true);
            }
            drop(startup_ui.take());
            if let Some(capture) = log_capture.as_mut() {
                capture.finish()?;
            }
            operator_guard = operator_ui::start(
                args.operator_ui,
                matches!(log_format, cli::LogFormat::Text),
                model.to_owned(),
                "inkling2_loop".into(),
                format!("http://{address}"),
                slots,
            )?;
            if !args.quiet && matches!(log_format, cli::LogFormat::Text) {
                eprintln!("Inkling {model}: {slots} slot(s), context {context}, listening on http://{address}");
            }
            tracing::info!(%address, "hf2q HTTP server listening");
            Ok(())
        },
    )
}

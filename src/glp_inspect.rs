//! Format inspection and optional unchanged static binding, without a device.
use crate::cli::GlpInspectArgs;
use crate::inference::glp::envelope::Target;
use crate::inference::glp::standard::{read_bytes, BindingReport, StandardGlp};
use crate::inference::glp::CheckpointIdentity;
use anyhow::{Context, Result};
use mlx_native::gguf::GgufFile;
use std::path::Path;

fn binding_for_model(bytes: &[u8], path: &Path) -> BindingReport {
    let inspect = || -> Result<BindingReport> {
        // Same metadata/config readers as `info`; no tensor decoding, model
        // construction, tokenizer construction, or Metal initialization.
        let gguf = GgufFile::open(path).context("open target model metadata")?;
        let architecture = gguf
            .metadata_string("general.architecture")
            .context("target model is missing general.architecture")?;
        let (layers, hidden, streams) = match architecture {
            "qwen35" | "qwen35moe" => {
                let config =
                    crate::inference::models::qwen35::model::Qwen35Model::load_config_only(&gguf)
                        .context("target Qwen config validation")?;
                (config.num_hidden_layers, config.hidden_size, 1)
            }
            "gemma4" => {
                let config = crate::serve::config::Gemma4Config::from_gguf(&gguf)
                    .context("target Gemma config validation")?;
                (
                    u32::try_from(config.num_hidden_layers)?,
                    u32::try_from(config.hidden_size)?,
                    1,
                )
            }
            "deepseek4" | "deepseek41" => {
                let config =
                    crate::inference::models::deepseek4::Deepseek4Model::load_config_only(&gguf)
                        .context("target DeepSeek config validation")?;
                (
                    config.num_hidden_layers,
                    config.hidden_size,
                    config.hyper_connection_count,
                )
            }
            other => {
                return Ok(BindingReport::refused(format!(
                    "no existing GLP family contract for target architecture {other:?}"
                )))
            }
        };
        let checkpoint = CheckpointIdentity::for_model_path(path, &gguf)
            .context("target checkpoint identity")?;
        Ok(BindingReport::evaluate(
            bytes,
            &Target {
                architecture,
                checkpoint: &checkpoint,
                layers,
                hidden,
                residual_streams: streams,
            },
        ))
    };
    match inspect() {
        Ok(report) => report,
        Err(error) => BindingReport::refused(format!("{error:#}")),
    }
}

pub fn run(args: GlpInspectArgs) -> Result<()> {
    let bytes = read_bytes(&args.path).context("upstream GLP inspection failed")?;
    let vector = StandardGlp::from_bytes(&bytes).context("upstream GLP inspection failed")?;
    let binding = args
        .model
        .as_deref()
        .map(|model| binding_for_model(&bytes, model))
        .unwrap_or_else(BindingReport::not_evaluated);
    let mut report = vector.report();
    report["binding"] = serde_json::to_value(&binding)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Format: upstream GLP v{} (GGUF v3{})",
            vector.spec_version,
            if vector.legacy {
                "; legacy additive defaults"
            } else {
                ""
            }
        );
        println!("Mode: {}", report["mode"].as_str().unwrap_or(""));
        println!("Hook: {}", vector.hook.as_str());
        println!("Coverage: {}", report["coverage"]);
        println!(
            "Width: {}; rank: {}; alpha: {}",
            vector.width, vector.rank, vector.alpha_default
        );
        println!(
            "Clamp: {}; stream convention: {}",
            report["clamp"].as_str().unwrap_or(""),
            report["stream_convention"]
                .as_str()
                .unwrap_or("unresolved until model binding")
        );
        println!(
            "Probes: {}; affine biases: {}",
            vector.probes.len(),
            report["layer_biases"]
        );
        println!(
            "Content SHA-256: {} ({})",
            vector.content_sha256,
            if vector.declared_content_sha256.is_some() {
                "verified"
            } else {
                "computed; no producer digest"
            }
        );
        println!("File SHA-256: {}", vector.file_sha256);
        println!("Policy SHA-256: {}", vector.policy_sha256);
        println!(
            "Binding: {} — {}",
            binding.verdict.as_str().replace('_', " "),
            binding.reason.escape_debug()
        );
        println!("Execution admitted: false");
        for warning in &vector.warnings {
            println!("Warning: {warning}");
        }
    }
    Ok(())
}

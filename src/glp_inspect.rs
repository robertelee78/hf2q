//! Model-free inspection. Runtime compatibility is deliberately not inferred.
use crate::cli::GlpInspectArgs;
use crate::inference::glp::standard::StandardGlp;
use anyhow::{Context, Result};

pub fn run(args: GlpInspectArgs) -> Result<()> {
    let vector = StandardGlp::inspect(&args.path).context("upstream GLP inspection failed")?;
    let report = vector.report();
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
        println!("Hook: {}", report["hook"].as_str().unwrap_or(""));
        println!("Coverage: {}", report["coverage"]);
        println!(
            "Width: {}; rank: {}; alpha: {}",
            vector.width, vector.rank, vector.alpha_default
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
        println!("Binding: not evaluated; format recognition does not authorize execution");
        for warning in &vector.warnings {
            println!("Warning: {warning}");
        }
    }
    Ok(())
}

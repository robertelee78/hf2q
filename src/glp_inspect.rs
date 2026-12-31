//! Inspect a GLP file, or list the published ones, without loading a model.
use crate::cli::GlpInspectArgs;
use crate::inference::glp::checkpoint::identify;
use crate::inference::glp::discovery::{judge, list_published};
use crate::inference::glp::envelope::published_use;
use crate::inference::glp::flash1017::native_namespace;
use crate::inference::glp::standard::{read_bytes, support::declared_base, Error, StandardGlp};
use anyhow::{anyhow, bail, Context, Result};

pub fn run(args: GlpInspectArgs) -> Result<()> {
    if args.published {
        let model = args.model.as_deref().context("--published needs --model")?;
        return list_published(model);
    }
    let path = args.path.as_deref().context("name a GLP file")?;
    let bytes = read_bytes(path).context("upstream GLP inspection failed")?;
    if native_namespace(&bytes)? {
        bail!("this file was made by `hf2q calibrate`; `hf2q info --model MODEL --glp FILE` says whether it runs on a model");
    }
    // Checked first: it names everything hf2q lacks in a file the strict
    // decoder below would refuse at its first unknown.
    let model = args
        .model
        .as_deref()
        .map(|path| -> Result<_> {
            let gguf = crate::inference::gguf_storage::open(path)?;
            let finding = identify(&gguf)?;
            let verdict = judge(&bytes, &gguf, &finding)?;
            let steers = published_use(&gguf, &bytes).filter(|_| verdict.problems.is_empty());
            Ok((finding.text, [verdict.problems, verdict.private].concat(), verdict.warning, steers))
        })
        .transpose()
        .context("target model inspection failed")?;
    let verdict = model.as_ref().map(|(_, problems, ..)| match problems.as_slice() {
        [] => "hf2q can run this file on this model".to_owned(),
        problems => format!("hf2q cannot run this file on this model: {}", problems.join("; ")),
    });
    let vector = StandardGlp::from_bytes(&bytes).map_err(|error| match (&verdict, &error) {
        // Already said by the verdict.
        (Some(verdict), Error::Conformance(own)) if verdict.contains(own) => anyhow!(verdict.clone()),
        (Some(verdict), _) => anyhow!(error).context(verdict.clone()),
        (None, _) => {
            let made_for = declared_base(&bytes).ok().and_then(|names| names.into_iter().next());
            let made_for = made_for.map(|name| format!(" of a file made for {name:?}")).unwrap_or_default();
            anyhow!(error).context(format!("upstream GLP inspection{made_for} failed"))
        }
    })?;
    let mut report = vector.report();
    if let Some((identity, problems, warning, steers)) = &model {
        report["model"] = serde_json::json!({
            "identity": identity, "supported": problems.is_empty(), "problems": problems, "warning": warning,
            "applied_as": steers,
        });
    }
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
        if report["preserve_norm"] == true {
            println!("Keeps the length of every steered token");
        }
        println!("Hook: {}", vector.hook.as_str());
        println!("Coverage: {}", report["coverage"]);
        println!(
            "Width: {}; rank: {}; alpha: {}",
            vector.width,
            vector.rank,
            vector
                .alpha_default
                .map(|alpha| alpha.to_string())
                .unwrap_or_else(|| "not declared".into())
        );
        println!(
            "Clamp: {}; stream convention: {}",
            report["clamp"].as_str().unwrap_or(""),
            report["stream_convention"].as_str().unwrap_or("not declared")
        );
        println!(
            "Probes: {}; affine biases: {}",
            vector.probes.len(),
            report["layer_biases"].as_array().map_or(0, Vec::len)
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
        if let (Some((identity, _, warning, steers)), Some(verdict)) = (&model, &verdict) {
            println!("Model: {identity}");
            println!("{verdict}");
            if let Some(steers) = steers {
                println!("On this model hf2q applies it as: {steers}");
            }
            if let Some(warning) = warning {
                println!("Warning: {warning}");
            }
        }
        for warning in &vector.warnings {
            println!("Warning: {warning}");
        }
    }
    Ok(())
}

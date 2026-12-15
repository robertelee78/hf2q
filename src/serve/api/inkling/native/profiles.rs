//! Isolated C3 timing/quality consumer, never a public overlay route. Run the
//! ignored test alone with --nocapture. HF2Q_INKLING_HTTP_ARGS is a JSON list
//! of inkling-control arguments plus --quant and --artifact (expected loaded
//! identity). For a quantized arm also pass --overlay and --imatrix-sha256.
//! The external client owns requests, their seals, warmup and SIGTERM.
use super::*;
use crate::{
    core::split_artifact::INKLING_PROFILE,
    inference::models::inkling2_loop::forward::ProfileTarget, serve::resident_memory,
};
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser)]
struct Arm {
    #[command(flatten)]
    server: InklingControlArgs,
    #[arg(long, value_parser = ["inkling2-source-preserved", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"])]
    quant: String,
    #[arg(long)]
    artifact: String,
    #[arg(long, requires = "imatrix_sha256")]
    overlay: Option<PathBuf>,
    #[arg(long, requires = "overlay")]
    imatrix_sha256: Option<String>,
}

impl Arm {
    fn parse_args(args: Vec<String>) -> Result<Self> {
        let arm = Self::try_parse_from(std::iter::once("inkling-c3".to_owned()).chain(args))?;
        ensure!(
            arm.overlay.is_none() == (arm.quant == INKLING_PROFILE),
            "only quantized arms require an overlay"
        );
        for sha in std::iter::once(&arm.artifact).chain(arm.imatrix_sha256.iter()) {
            ensure!(
                sha.len() == 64
                    && sha
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
                "expected a lowercase SHA256"
            );
        }
        let s = &arm.server;
        ensure!(
            matches!(s.slots, 1 | 4) && matches!(s.context, 2048 | 8192 | 131072),
            "unmatched C3 control geometry"
        );
        Ok(arm)
    }

    fn load<'a>(&self, worker: &'a Worker<'_>) -> Result<Vec<Target<'a>>> {
        let s = &self.server;
        let start = Instant::now();
        let lanes = if let Some(path) = &self.overlay {
            ProfileTarget::measured_lanes(
                worker,
                &s.model,
                s.context as usize,
                usize::from(s.slots),
                &self.quant,
                path,
                &self.artifact,
                self.imatrix_sha256.as_deref().context("missing imatrix")?,
            )?
        } else {
            Target::load_lanes(worker, &s.model, s.context as usize, usize::from(s.slots))?
        };
        let load_ns = start.elapsed().as_nanos();
        let report = lanes[0].admission().context("missing C3 reservation")?;
        ensure!(
            report.value_mode == self.quant && report.identity == self.artifact,
            "C3 placement differs from selected arm"
        );
        eprintln!(
            "{}",
            json!({"stage":"placement", "admission":report, "load_ns":load_ns,
            "imatrix_sha256":self.imatrix_sha256, "committed_bytes":resident_memory::process().total()})
        );
        Ok(lanes)
    }
}

#[test]
#[ignore = "exclusive Metal; one externally driven C3 HTTP arm, send SIGTERM after the last reply"]
fn c3_http_arm() -> Result<()> {
    let args = env::var("HF2Q_INKLING_HTTP_ARGS")?;
    let arm = Arm::parse_args(serde_json::from_str(&args)?)?;
    check_gate()?;
    let _guard = crate::inference::hf2q_gpu_test_lock();
    ensure!(
        resident_memory::process().total() == 0,
        "C3 requires an idle ledger"
    );
    run_with(&arm.server, |worker| arm.load(worker))?;
    let remaining = resident_memory::process().total();
    eprintln!(
        "{}",
        json!({"stage":"retired", "artifact":arm.artifact, "committed_bytes":remaining})
    );
    ensure!(remaining == 0, "C3 reservation leak");
    Ok(())
}

#[test]
fn never_measure_a_different_arm_on_incomplete_overlay_arguments() {
    let sha = "e".repeat(64);
    let parse = |quant: &str, extra: &[&str]| {
        let args = [
            "--source",
            "assets",
            "--model",
            "model.hf2q.json",
            "--quant",
            quant,
            "--artifact",
            &sha,
        ];
        Arm::parse_args(
            args.into_iter()
                .chain(extra.iter().copied())
                .map(str::to_owned)
                .collect(),
        )
    };
    let overlay = ["--overlay", "arm.gguf", "--imatrix-sha256", &sha];
    assert!(parse(INKLING_PROFILE, &overlay).is_err());
    for name in ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"] {
        for bad in [&[][..], &overlay[..2], &overlay[2..]] {
            assert!(parse(name, bad).is_err());
        }
        let arm = parse(name, &overlay).unwrap();
        assert_eq!(arm.quant, name);
        assert_eq!(
            arm.overlay.as_deref(),
            Some(std::path::Path::new("arm.gguf"))
        );
    }
    assert!(parse(INKLING_PROFILE, &["--slots", "3"]).is_err());
    assert!(parse(INKLING_PROFILE, &["--context", "8191"]).is_err());
}

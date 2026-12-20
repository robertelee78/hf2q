//! Developer evidence producer. Never read expected features or reference
//! metrics here; the independent driver consumes the candidate's raw outputs.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context};
use image::RgbImage;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};

use super::*;
use crate::models::vit::qwen4::Profile;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    profile: String,
    cases: BTreeMap<String, Input>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum Input {
    Image,
    Video {
        width: u32,
        height: u32,
        count: usize,
        timescale: u32,
        duration: u32,
        nominal_fps: f32,
    },
    B2 {
        grid: [usize; 3],
    },
}

fn input(
    root: &Path,
    out: &Path,
    name: &str,
    spec: Input,
    profile: Profile,
) -> Result<(Grid, Vec<f32>)> {
    ensure!(
        !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
        "invalid V1 case name"
    );
    let mut stamps = vec![];
    let data = match spec {
        Input::Image => prepare_image(&fs::read(root.join(format!("{name}.png")))?)?,
        Input::Video {
            width,
            height,
            count,
            timescale,
            duration,
            nominal_fps,
        } => {
            let plan = VideoPlan::new(width, height, count, timescale, duration, nominal_fps)?;
            let data = plan.prepare(plan.indices().iter().map(|&i| {
                let bytes = fs::read(root.join(format!("{name}.{i}.rgb")))?;
                ensure!(
                    bytes.len() == width as usize * height as usize * 3,
                    "wrong RGB extent"
                );
                Ok((
                    i,
                    RgbImage::from_raw(width, height, bytes).context("invalid RGB frame")?,
                ))
            }))?;
            stamps = plan.timestamps().to_vec();
            data
        }
        Input::B2 {
            grid: [temporal, height, width],
        } => {
            ensure!(
                profile == Profile::B2,
                "direct patch input only supported by B2 proof"
            );
            let grid = Grid {
                temporal,
                height,
                width,
            };
            let path = root.join(format!("{name}.f32"));
            ensure!(
                path.metadata()?.len() == (grid.rows()? * PATCH_WIDTH * 4) as u64,
                "wrong B2 patch extent"
            );
            let bytes = fs::read(path)?;
            let x = bytes
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
                .collect();
            return Ok((grid, x));
        }
    };
    let g = data.grid();
    let receipt = json!({"frames":data.frames(), "timestamps":stamps, "grid":[g.temporal,g.height,g.width], "pads":data.tokens()});
    fs::write(
        out.join(format!("{name}.json")),
        serde_json::to_vec(&receipt)?,
    )?;
    fs::write(
        out.join(format!("{name}.patches")),
        bytemuck::cast_slice(data.patches()),
    )?;
    Ok((g, data.patches))
}

fn variable(key: &str) -> Result<PathBuf> {
    Ok(PathBuf::from(
        std::env::var_os(key).with_context(|| format!("set {key}"))?,
    ))
}

#[test]
#[ignore = "needs an independent V1 processor capture; CPU only"]
fn processor_capture() -> Result<()> {
    let root = variable("HF2Q_V1_PROOF")?;
    let plan: Plan = serde_json::from_slice(&fs::read(root.join("inputs.json"))?)?;
    ensure!(
        plan.profile == "processors" && !plan.cases.is_empty(),
        "invalid processor proof"
    );
    let out = root.join("candidate");
    fs::create_dir(&out)?;
    for (name, case) in plan.cases {
        input(&root, &out, &name, case, Profile::Official)?;
    }
    Ok(())
}

#[test]
#[ignore = "needs both verified C2 manifests and HF2Q_UNSAFE_EXPERIMENTS=1"]
fn reject_crossed_profiles() -> Result<()> {
    // A corrupt companion would stop in C2 before reaching the pair check.
    for (key, requested) in [
        ("HF2Q_V1_B2", Profile::Official),
        ("HF2Q_V1_OFFICIAL", Profile::B2),
    ] {
        let error = Pair::open(&variable(key)?, requested)
            .err()
            .context("accepted the wrong Qwen4 projector family")?;
        assert_eq!(
            error.to_string(),
            format!("wrong Qwen4 pair profile: expected {}", requested.name())
        );
        println!("{key}: {error}");
    }
    Ok(())
}

#[test]
#[ignore = "needs a checked C2 pair, independent V1 source cases and reserved Metal device"]
fn paired_vision_capture() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let root = variable("HF2Q_V1_PROOF")?;
    let plan: Plan = serde_json::from_slice(&fs::read(root.join("inputs.json"))?)?;
    let profile = match plan.profile.as_str() {
        "official" => Profile::Official,
        "b2" => Profile::B2,
        "q8_0" => Profile::Q8,
        "q4_k_m" => Profile::Q4,
        _ => bail!("unknown V1 proof profile"),
    };
    ensure!(!plan.cases.is_empty(), "empty V1 proof");
    let pair = Pair::open(&variable("HF2Q_V1_MANIFEST")?, profile)?;
    let out = root.join("candidate");
    fs::create_dir(&out)?;
    let file = pair.projector();
    let mut catalog = BTreeMap::new();
    for key in file.tensor_names() {
        let info = file.tensor_info(key).context("missing V1 payload")?;
        ensure!(
            info.ggml_type == mlx_native::GgmlType::BF16,
            "wrong V1 precision"
        );
        let bytes = file.read_tensor_bytes_host(key)?;
        catalog.insert(
            key,
            json!({"shape":info.shape, "sha256":format!("{:x}",Sha256::digest(&bytes))}),
        );
    }
    fs::write(out.join("catalog.json"), serde_json::to_vec(&catalog)?)?;
    let mut inputs = BTreeMap::new();
    for (name, case) in plan.cases {
        let prepared = input(&root, &out, &name, case, profile)?;
        inputs.insert(name, prepared);
    }
    for (label, mode) in [("f32", Arithmetic::F32), ("bf16", Arithmetic::Bf16)] {
        let mut tower = Tower::load(&pair, mode)?;
        for (name, (grid, patches)) in &inputs {
            let mut trace =
                BufWriter::new(File::create_new(out.join(format!("{name}.{label}.trace")))?);
            let features = tower.run(*grid, patches, Some(&mut trace))?;
            trace.flush()?;
            fs::write(
                out.join(format!("{name}.{label}.features")),
                bytemuck::cast_slice(&features),
            )?;
        }
    }
    Ok(())
}

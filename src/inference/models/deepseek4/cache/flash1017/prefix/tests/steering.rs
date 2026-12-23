//! One load per process: run disabled first, then each F1 canary at 0 and 1.
use super::*;
use crate::serve::api::{engine::LoadOptions, engine_deepseek41::Deepseek41LoadedModel};
use crate::serve::kv_persist::lcp_registry::LcpResumeBudget;
use sha2::Sha256;
use std::{env, path::PathBuf};

fn digest(logits: &MlxBuffer) -> Result<String> {
    let values = logits.as_logical_slice::<f32>()?;
    ensure!(values.iter().all(|x| x.is_finite()));
    Ok(hex::encode(Sha256::digest(bytemuck::cast_slice(values))))
}

#[test]
#[ignore = "requires C9a, exclusive Studio, served policy and F1/F7 vectors"]
fn trained_steering_routes() -> Result<()> {
    let control = PathBuf::from(env::var_os("HF2Q_F1_CONTROL").context("set HF2Q_F1_CONTROL")?);
    let glp_path = env::var_os("GLP").map(PathBuf::from);
    let glp_alpha = glp_path
        .as_ref()
        .map(|_| -> Result<f32> { Ok(env::var("GLP_ALPHA")?.parse()?) })
        .transpose()?;
    ensure!(matches!(glp_alpha, None | Some(0.0 | 1.0)));
    let opts = LoadOptions {
        model_path: env::var_os("MODEL").context("set MODEL")?.into(),
        tokenizer_path: None,
        config_path: None,
        dwq_overlay_path: None,
        kv_persist_dir: None,
        kv_persist_budget_bytes: 0,
        glp_path,
        glp_alpha,
        kv_graft_path: None,
        mmproj_path: None,
        lcp_resume_budget: LcpResumeBudget::DEFAULT,
    };
    let standard = if env::var_os("HF2Q_F7_STANDARD").is_some() {
        let reference = opts.glp_path.as_deref().context("F7 standard oracle needs GLP")?;
        let path = crate::inference::glp::resolve_glp_for_load(reference, &opts.model_path, "deepseek41")?;
        let bytes = crate::inference::glp::standard::read_bytes(&path)?;
        Some(crate::inference::glp::standard::StandardGlp::from_bytes(&bytes)?)
    } else {
        None
    };
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut loaded = Deepseek41LoadedModel::load_with_context(&opts, Some(2048), None)?;
    let model = &mut loaded.session.model;
    let ids = [0, 370, 840, 91, 173, 45];
    model.provision_slots(2)?;
    let empty = model.cache().snapshot()?;
    let captured = match &standard {
        Some(policy) => model.capture_standard_steering(&ids, policy, glp_alpha.context("missing F7 dose")?)?,
        None => model.capture_steering(&ids)?,
    };
    let result = digest(&captured)?;
    let key = model.cache().identity.glp_sha256;
    ensure!(key.is_some() == glp_alpha.is_some());
    println!("F1 logits={result} policy={:?}", key.map(hex::encode));
    model.cache().restore(&empty)?;
    let (verified, _, _) = model.verify_block(&ids, false, None)?;
    ensure!(digest(&verified)? == result, "verify differs from captured target");
    model.cache().restore(&empty)?;
    ensure!(digest(&model.forward(&ids)?)? == result, "cold target differs");
    model.cache().restore(&empty)?;
    let first = digest(&model.forward(&ids[..3])?)?;
    let second = digest(&model.forward(&ids[3..4])?)?;
    let last = digest(&model.forward(&ids[4..])?)?;
    model.cache().restore(&empty)?;
    let a = model.forward_batch(&[(0, &ids[..3]), (1, &ids[..3])])?;
    ensure!(digest(&a[0])? == first && digest(&a[1])? == first, "cooperative mismatch");
    let b = model.forward_batch(&[(1, &ids[3..]), (0, &ids[3..4])])?;
    ensure!(digest(&b[1])? == second, "mixed decode mismatch");
    let c = model.forward_batch(&[(0, &ids[4..]), (1, &ids[..1])])?;
    ensure!(digest(&c[0])? == last, "mixed chunk mismatch");
    model.cache().restore(&empty)?;
    model.forward(&ids[..3])?;
    ensure!(digest(&model.forward(&ids[3..])?)? == digest(&b[0])?, "mixed prefill mismatch");
    // A real encoder-only span followed by the last-window replay. Layer
    // 36 then operates on a nonzero-offset view of the original residual.
    let rows: Vec<_> = ids.iter().copied().cycle().take(385).collect();
    model.cache().restore(&empty)?;
    let mut scratch = Default::default();
    ensure!(model.prompt_chunk(&rows, &[], rows.len(), None, &mut scratch)?.is_none());
    let solo = model
        .prompt_chunk(&rows, &[], 0, None, &mut scratch)?
        .context("missing replay")?;
    model.cache().restore(&empty)?;
    let encode = model.serve_batch(&[
        (0, &rows, &[], Some(rows.len())),
        (1, &ids[..1], &[], None),
    ])?;
    ensure!(encode[0].is_none() && encode[1].is_some());
    let joint = model.serve_batch(&[(0, &rows, &[], Some(0)), (1, &ids[..1], &[], None)])?;
    let replay = digest(joint[0].as_ref().context("missing joint replay")?)?;
    ensure!(replay == digest(&solo)?, "cooperative CED mismatch");
    let observed = [result, first, second, last, replay].join("\n");
    match glp_alpha {
        None => {
            use std::io::Write;
            File::create_new(control)?.write_all(observed.as_bytes())?;
        }
        Some(alpha) => {
            let plain = std::fs::read_to_string(control)?;
            ensure!((plain == observed) == (alpha == 0.0), "unexpected GLP effect");
        }
    }
    Ok(())
}

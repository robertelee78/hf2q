//! ADR-066 F2. Derive a same-site direction in the served 1214 coordinate
//! system. Mechanical participation is not a behavioral efficacy result.
use super::{
    load_corpus, max_abs_diff, sidecar_path, write_glp_gguf, ArmSums, CalibrateConfig, CORPUS,
};
use anyhow::{ensure, Context, Result};
use mlx_native::{gguf::GgufFile, MlxBuffer};
use sha2::{Digest, Sha256};

use crate::core::deepseek_v41_encoding::{
    EncodeOptions, Message, ThinkingMode, V41PromptTokenizer,
};
use crate::inference::glp::{envelope::flash1214_coordinates, GlpHookPoint};
use crate::inference::models::deepseek4::{
    cache::flash1017::prefix::PrefixSession,
    flash1017::steering::{Capture, Hook},
};
use crate::serve::api::engine_deepseek41::Deepseek41LoadedModel;

const HIDDEN: usize = 5120;

fn site(cfg: &CalibrateConfig) -> Result<GlpHookPoint> {
    let hook = cfg
        .hook_point
        .or_else(|| cfg.capture_site.map(|s| s.as_hook_point()))
        .unwrap_or(GlpHookPoint::FfnOutPreResidual);
    ensure!(
        cfg.capture_site.is_none_or(|s| s.as_hook_point() == hook),
        "Flash-1214 GLP requires matching --capture-site and --hook-point"
    );
    ensure!(
        cfg.alpha.is_finite() && cfg.alpha > 0.0,
        "Flash-1214 calibration needs a positive finite live dose"
    );
    ensure!(
        cfg.refusal_prefix.is_none() && cfg.compliance_prefix == super::DEFAULT_COMPLIANCE_PREFIX,
        "Flash-1214 derives the prompt contrast only; forced prefixes are unsupported"
    );
    Ok(hook)
}

/// A calibration observation never supplies a prefix for another prompt or
/// another dose. Discard even the last committed checkpoint on a failed arm.
pub(super) fn cold(
    session: &mut PrefixSession,
    ids: &[u32],
    hook: Option<Hook<'_>>,
) -> Result<MlxBuffer> {
    session.reset()?;
    let result = session.prefill_with(
        ids,
        &EncodeOptions::new(ThinkingMode::Chat),
        None,
        &Default::default(),
        |model, chunk, remaining, scratch| model.calibration_chunk(chunk, remaining, scratch, hook),
    );
    session.reset()?;
    let prompt = result?;
    ensure!(
        prompt.cached_tokens == 0,
        "Flash-1214 calibration reused a prefix"
    );
    Ok(prompt.logits)
}

fn direction(pos: ArmSums, neg: ArmSums) -> Result<(Vec<f32>, Vec<f64>)> {
    let mut norms = Vec::with_capacity(pos.sums.len());
    let mut unit = Vec::with_capacity(pos.sums.iter().map(Vec::len).sum());
    for (i, (mut a, b)) in pos.mean().into_iter().zip(neg.mean()).enumerate() {
        for (v, n) in a.iter_mut().zip(b) {
            *v -= n;
        }
        let norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
        ensure!(
            norm.is_finite() && norm > 0.0,
            "invalid calibration direction in stream {i}"
        );
        norms.push(norm);
        unit.extend(a.into_iter().map(|v| (v / norm) as f32));
    }
    Ok((unit, norms))
}

pub(super) fn calibrate(cfg: CalibrateConfig, gguf: GgufFile) -> Result<()> {
    let site = site(&cfg)?;
    let layer = cfg.layer.unwrap_or(26);
    ensure!(
        (1..40).contains(&layer),
        "Flash-1214 calibration layer must be in 1..=39"
    );
    let coords = flash1214_coordinates(site)?;
    let streams = coords.streams as usize;
    let (pos, neg) = load_corpus(cfg.pairs)?;
    ensure!(
        pos.len() == cfg.pairs && neg.len() == cfg.pairs,
        "not enough Flash-1214 calibration pairs"
    );
    let pairs: Vec<_> = pos.iter().zip(&neg).collect();
    let selected = hex::encode(Sha256::digest(serde_json::to_vec(&pairs)?));
    let out = sidecar_path(&cfg.out);
    ensure!(
        !cfg.out.try_exists()? && !out.try_exists()?,
        "choose a new calibration output and report path"
    );
    let directory = cfg
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    let staged = tempfile::NamedTempFile::new_in(directory)?.into_temp_path();
    let finding = crate::inference::glp::checkpoint::identify(&gguf)?;
    eprintln!("[calibrate] {}", finding.text);
    let mut model = Deepseek41LoadedModel::for_calibration(&cfg.model, gguf)?;
    let tokenizer = V41PromptTokenizer::new(model.tokenizer)?;
    let encode = |text: &str| -> Result<Vec<u32>> {
        let (_, ids) = tokenizer.encode_messages(
            &[Message::new("user", text)],
            &[],
            EncodeOptions::new(ThinkingMode::Chat),
        )?;
        Ok(ids)
    };
    let capture = Capture::new(&model.device, layer, site)?;
    let mut positive = ArmSums::new(streams, HIDDEN);
    let mut negative = ArmSums::new(streams, HIDDEN);
    for (i, (a, b)) in pairs.into_iter().enumerate() {
        for (text, sums) in [(a, &mut positive), (b, &mut negative)] {
            cold(
                &mut model.session,
                &encode(text)?,
                Some(Hook::Capture(&capture)),
            )?;
            sums.add(capture.values()?, streams, HIDDEN);
        }
        eprintln!(
            "[calibrate] Flash-1214 pair {}/{} captured",
            i + 1,
            cfg.pairs
        );
    }
    let (values, norms) = direction(positive, negative)?;
    let digest = hex::encode(Sha256::digest(bytemuck::cast_slice::<f32, u8>(&values)));
    write_glp_gguf(
        &staged,
        layer,
        &values,
        cfg.alpha,
        &digest,
        &finding.label(),
        site,
        site.as_str(),
        Some(super::ExportCoordinates::Flash(&coords, cfg.pairs)),
    )?;

    let probe = encode("List three prime numbers under ten.")?;
    let base = cold(&mut model.session, &probe, None)?;
    let base = base.as_logical_slice::<f32>()?;
    ensure!(
        !base.is_empty() && base.iter().all(|v| v.is_finite()),
        "invalid Flash-1214 baseline logits"
    );
    let mut delta = |dose| -> Result<f32> {
        let envelope = crate::inference::glp::flash1017::read_native(&std::fs::read(&staged)?, dose)?;
        let vector = envelope.vector();
        ensure!(
            envelope.alpha() == dose.unwrap_or(cfg.alpha)
                && vector.alpha_default == cfg.alpha
                && vector.hook_point == site
                && vector.layers.len() == 1
                && vector.layers.get(&(layer as u32)) == Some(&values),
            "Flash-1214 export changed on re-read"
        );
        let bound = envelope.bind_flash1017(&model.device)?;
        let logits = cold(&mut model.session, &probe, Some(Hook::Apply(&bound)))?;
        let live = logits.as_logical_slice::<f32>()?;
        ensure!(
            live.len() == base.len() && live.iter().all(|v| v.is_finite()),
            "invalid Flash-1214 canary logits"
        );
        if dose == Some(0.0) {
            ensure!(
                base.iter()
                    .zip(live)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Flash-1214 zero-dose canary changed logits"
            );
        }
        Ok(max_abs_diff(base, live))
    };
    let zero = delta(Some(0.0))?;
    let live = delta(None)?;
    ensure!(
        live.is_finite() && live > 1e-3,
        "Flash-1214 live-dose canary failed: {live}"
    );
    let report = serde_json::json!({
        "family": "deepseek41", "coordinates": coords,
        "execution": "served", "attention": "F16", "ced": true, "draft": false,
        "thinking": false, "pairs": cfg.pairs,
        "corpus_sha256": hex::encode(Sha256::digest(CORPUS.as_bytes())), "selected_pairs_sha256": selected,
        "capture_site": site.as_str(), "hook_point": site.as_str(), "capture_layer": layer,
        "alpha": cfg.alpha, "per_stream_d_disp_norms": norms, "content_sha256": digest,
        "canary_zero_dose_max_abs_diff": zero, "canary_live_dose_max_abs_diff": live,
        "behavioral_efficacy": "not measured by calibrate",
    });
    let mut report_file = tempfile::NamedTempFile::new_in(directory)?;
    serde_json::to_writer_pretty(report_file.as_file_mut(), &report)?;
    crate::core::no_replace::persist_no_replace(report_file.into_temp_path(), &out)
        .with_context(|| format!("write {}", out.display()))?;
    crate::core::no_replace::persist_no_replace(staged, &cfg.out)
        .with_context(|| format!("publish {}", cfg.out.display()))?;
    eprintln!("[calibrate] Flash-1214 zero={zero}, live={live}; behavioral efficacy unmeasured");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::glp::envelope::{Envelope, Target};

    #[test]
    fn flash_refuses_cross_site_transfer_and_dead_canary_doses() {
        let mut cfg = CalibrateConfig {
            capture_site: Some(super::super::CaptureSite::ResidualStreamPostLayer),
            ..Default::default()
        };
        assert_eq!(site(&cfg).unwrap(), GlpHookPoint::ResidualStreamPostLayer);
        cfg.hook_point = Some(GlpHookPoint::FfnOutPreResidual);
        assert!(site(&cfg).unwrap_err().to_string().contains("matching"));
        cfg.capture_site = None;
        for dose in [0., -1., f32::NAN, f32::INFINITY] {
            cfg.alpha = dose;
            assert!(site(&cfg)
                .unwrap_err()
                .to_string()
                .contains("positive finite"));
        }
    }

    #[test]
    fn per_stream_projection_preserves_independent_norms_and_rejects_a_flat_slice() {
        let mut pos = ArmSums::new(4, 2);
        let mut neg = ArmSums::new(4, 2);
        pos.add(&[2., 0., 0., -3., 3., 4., 0., 1.], 4, 2);
        neg.add(&[0.; 8], 4, 2);
        let (values, norms) = direction(pos, neg).unwrap();
        assert_eq!(norms, [2., 3., 5., 1.]);
        assert_eq!(values, [1., 0., 0., -1., 0.6, 0.8, 0., 1.]);
        let mut pos = ArmSums::new(4, 1);
        pos.add(&[2., 3., 0., 1.], 4, 1);
        let mut neg = ArmSums::new(4, 1);
        neg.add(&[0.; 4], 4, 1);
        assert!(direction(pos, neg)
            .unwrap_err()
            .to_string()
            .contains("stream 2"));
    }

    #[test]
    fn flash_export_round_trips_both_coordinates_and_all_direction_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("calibration.gguf");
        let checkpoint = crate::inference::glp::envelope::flash1017_checkpoint();
        let target = Target {
            architecture: "deepseek41",
            checkpoint: &checkpoint,
            hidden: 5120,
            residual_streams: 4,
            layers: 40,
        };
        for (site, streams) in [
            (GlpHookPoint::FfnOutPreResidual, 1),
            (GlpHookPoint::ResidualStreamPostLayer, 4),
        ] {
            let coords = flash1214_coordinates(site).unwrap();
            let mut values = vec![0.0f32; HIDDEN * streams];
            for i in 0..streams {
                values[i * HIDDEN + i] = 1.0;
            }
            let digest = hex::encode(Sha256::digest(bytemuck::cast_slice::<f32, u8>(&values)));
            write_glp_gguf(
                &path,
                26,
                &values,
                0.5,
                &digest,
                &checkpoint,
                site,
                site.as_str(),
                Some(super::super::ExportCoordinates::Flash(&coords, 64)),
            )
            .unwrap();
            let raw = std::fs::read(&path).unwrap();
            let parsed = Envelope::read(&raw, &target, None).unwrap();
            assert_eq!(parsed.alpha(), 0.5);
            assert_eq!(parsed.vector().hook_point, site);
            assert_eq!(parsed.vector().derived_at.as_deref(), Some(site.as_str()));
            assert_eq!(parsed.coordinates().unwrap().streams as usize, streams);
            assert!(parsed.direction(25, 0).is_none());
            for (i, expected) in values.chunks_exact(HIDDEN).enumerate() {
                assert_eq!(parsed.direction(26, i as u32), Some(expected));
            }
            assert!(parsed.direction(26, streams as u32).is_none());
        }
    }
}

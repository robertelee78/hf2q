//! Generate the C3 imatrix from a verified source bundle. Use the ignored
//! c3_freeze_imatrix test with HF2Q_INKLING_C2 and a fresh output path in
//! HF2Q_INKLING_IMATRIX. Record its SHA-256 before selecting a profile.
use super::*;
use crate::convert::arch::inkling2_loop::profile::{self, EXPERTS, MID};
use std::path::PathBuf;

fn sorted_ids(ids: &[u32]) -> Result<[u32; S]> {
    let mut sorted: [u32; S] = ids.try_into()?;
    sorted.sort_unstable();
    ensure!(
        sorted[S - 1] < EXPERTS as u32 && sorted.windows(2).all(|w| w[0] != w[1]),
        "invalid C3 expert route"
    );
    Ok(sorted)
}

fn capture(w: &experts::Workspace, physical: usize, matrix: &mut profile::Calibration) -> Result<()> {
    // The router reports score order; W13 and the second activation plane
    // store rows in ascending logical expert order, not score rank.
    let ids = sorted_ids(w.ids.as_logical_slice()?)?;
    let codes = w.second.codes.as_logical_slice::<u8>()?;
    let scales = w.second.scales.as_logical_slice::<u8>()?;
    ensure!(
        codes.len() == S * MID && scales.len() == S * MID / 32 && w.second.outer.is_none(),
        "invalid C3 MXFP8 activation geometry"
    );
    let mut values = [0.; MID];
    for (i, id) in ids.into_iter().enumerate() {
        for (j, x) in values.iter_mut().enumerate() {
            let k = i * MID + j;
            *x = e4(codes[k]) * mx_scale(scales[k / 32]);
        }
        matrix.expert(physical, id as usize, &values)?;
    }
    Ok(())
}

fn capture_down(
    target: &mut Target<'_>,
    physical: usize,
    first: bool,
    matrix: &mut profile::Calibration,
) -> Result<()> {
    let w = &target.bank.layers[physical];
    let layer = w.expert.as_ref().context("missing calibrated experts")?;
    if layer.is_nv() {
        return Ok(());
    }
    let ops = &mut target.ops;
    let scratch = ops.scratch.0.as_mut().context("missing expert planes")?;
    capture(&scratch.mx, physical, matrix)?;
    if first {
        // The natural writer and its status check have completed. Pilot
        // rows consume the same first activation, never the next visit's.
        let mut registry = ops.registry.borrow_mut();
        for base in (0..EXPERTS).step_by(S) {
            scratch.mx.pilot(ops.device, &mut registry, layer, &scratch.status, base)?;
            check_status(&scratch.status, w)?;
            capture(&scratch.mx, physical, matrix)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "exclusive Metal, verified C2 and new calibration destination"]
fn c3_freeze_imatrix() -> Result<()> {
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let source = PathBuf::from(std::env::var("HF2Q_INKLING_C2")?);
    let output = PathBuf::from(std::env::var("HF2Q_INKLING_IMATRIX")?);
    ensure!(!output.try_exists()?, "imatrix already exists");
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let mut target = Target::load(&worker, &source, profile::CORPUS.len())?;
    let mut trace = Trace {
        imatrix: Some((0, profile::Calibration::new(target.identity()))),
        ..Trace::default()
    };
    let visits = VisitPlan::reference().0;
    for (pos, &token) in profile::CORPUS.iter().enumerate() {
        target.begin_row(token, false)?;
        for (logical, visit) in visits.iter().enumerate() {
            // One stage forces the ordinary serial host Q/K/V producer and
            // stops before the next visit can overwrite either set of inputs.
            trace.imatrix.as_mut().unwrap().0 = logical;
            let attention = target.run(&mut trace, 1, None, Target::head)?;
            ensure!(attention.result.is_pending(), "early calibration commit");
            let ffn = target.run(&mut trace, 1, None, Target::head)?;
            ensure!(ffn.result.is_ready() == (logical + 1 == visits.len()), "wrong visit boundary");
            capture_down(&mut target, visit.physical as usize, pos == 0, &mut trace.imatrix.as_mut().unwrap().1)?;
        }
    }
    let observed = target.observe()?;
    let (_, matrix) = trace.imatrix.unwrap();
    let digest = matrix.freeze(&output)?;
    eprintln!("{}", serde_json::json!({
        "imatrix_sha256":digest, "c2":target.identity(), "control":Target::ARITHMETIC,
        "observed":observed, "admission":target.admission(), "qualified":false
    }));
    Ok(())
}

#[test]
fn c3_down_uses_logical_not_score_order_and_rejects_duplicate_routes() {
    assert_eq!(
        sorted_ids(&[4, 7, 2, 0, 5, 6, 3, 1]).unwrap(),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert!(sorted_ids(&[4, 7, 2, 4, 5, 6, 3, 1]).is_err());
    assert!(sorted_ids(&[4, 7, 2, 128, 5, 6, 3, 1]).is_err());
}

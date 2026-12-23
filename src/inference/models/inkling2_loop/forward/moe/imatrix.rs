//! Generate the C3 imatrix from a verified source bundle. Use the ignored
//! c3_freeze_imatrix test with HF2Q_INKLING_C2 and a fresh output path in
//! HF2Q_INKLING_IMATRIX. Record its SHA-256 before selecting a profile.
use super::*;
use crate::convert::arch::inkling2_loop::profile::{self, EXPERTS, MID};
use std::path::PathBuf;

fn capture(
    w: &experts::Workspace,
    physical: usize,
    matrix: &mut profile::Calibration,
) -> Result<()> {
    let mut values = [0.; MID];
    mx_rows(w, |_, id, codes, scales| {
        decode_mx(&mut values, codes, scales);
        matrix.expert(physical, id as usize, &values)
    })?;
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
    let workspace = scratch.mx.as_mut().context("missing calibrated MXFP8 workspace")?;
    capture(workspace, physical, matrix)?;
    if first {
        // The natural writer and its status check have completed. Pilot
        // rows consume the same first activation, never the next visit's.
        let mut registry = ops.registry.borrow_mut();
        for base in (0..EXPERTS).step_by(S) {
            workspace.pilot(ops.device, &mut registry, layer, &scratch.status, base)?;
            check_status(&scratch.status, w)?;
            capture(workspace, physical, matrix)?;
        }
    }
    Ok(())
}

impl Target<'_> {
    pub(in super::super) fn collect_imatrix(&mut self) -> Result<profile::Calibration> {
        let mut trace = Trace {
            imatrix: Some((0, profile::Calibration::new(self.identity()))),
            ..Trace::default()
        };
        let visits = VisitPlan::reference().0;
        for (pos, &token) in profile::CORPUS.iter().enumerate() {
            self.begin_row(token, false)?;
            for (logical, visit) in visits.iter().enumerate() {
                // One stage forces the ordinary serial host Q/K/V producer and
                // stops before the next visit can overwrite either set of inputs.
                trace.imatrix.as_mut().unwrap().0 = logical;
                let attention = self.run(&mut trace, 1, None, Target::head)?;
                ensure!(attention.result.is_pending(), "early calibration commit");
                let ffn = self.run(&mut trace, 1, None, Target::head)?;
                ensure!(
                    ffn.result.is_ready() == (logical + 1 == visits.len()),
                    "wrong visit boundary"
                );
                capture_down(
                    self,
                    visit.physical as usize,
                    pos == 0,
                    &mut trace.imatrix.as_mut().unwrap().1,
                )?;
            }
        }
        Ok(trace.imatrix.unwrap().1)
    }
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
    let matrix = target.collect_imatrix()?;
    let observed = target.observe()?;
    let digest = matrix.freeze(&output)?;
    eprintln!(
        "{}",
        serde_json::json!({
            "imatrix_sha256":digest, "c2":target.identity(), "control":Target::ARITHMETIC,
            "observed":observed, "admission":target.admission(), "qualified":false
        })
    );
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

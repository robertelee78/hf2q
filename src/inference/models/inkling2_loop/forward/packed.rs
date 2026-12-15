//! All C3 replacements consume the exact G1 input stream. Only W2 uses
//! padding, on the right of EACH row. Do not change the expert routing order:
//! native W13 emits ascending-id rows but the reducer expects score-order IDs.
use super::*;
use experts::{Layer, Workspace, S};
use mlx_native::ops::{
    inkling_activation as aq, inkling_expert as op,
    quantized_matmul_ggml::{quantized_matmul_ggml, GgmlQuantizedMatmulParams},
    quantized_matmul_id_ggml::{quantized_matmul_id_ggml, GgmlQuantizedMatmulIdParams},
};
use profile::{Calibration, Overlay, Profile, CORPUS, EXPERTS, MID};
use std::path::Path;

/// Independent opt-in, deliberately not a C2 Target or an admitted serving route.
pub struct ProfileTarget<'a>(pub(super) Target<'a>);

impl<'a> ProfileTarget<'a> {
    pub fn load(
        worker: &'a Worker<'_>,
        c2: &Path,
        capacity: usize,
        name: &str,
        overlay: &Path,
        sha256: &str,
        imatrix_sha256: &str,
    ) -> Result<Self> {
        Self::bound(
            worker,
            &VerifiedSet::open(c2)?,
            capacity,
            name,
            overlay,
            sha256,
            imatrix_sha256,
        )
    }
    pub(super) fn bound(
        worker: &'a Worker<'_>,
        set: &VerifiedSet,
        capacity: usize,
        name: &str,
        overlay: &Path,
        sha256: &str,
        imatrix_sha256: &str,
    ) -> Result<Self> {
        Self::place(
            worker,
            set,
            capacity,
            1,
            name,
            overlay,
            sha256,
            imatrix_sha256,
        )?
        .pop()
        .map(Self)
        .context("missing C3 lane")
    }

    // Only the test executable can feed a C3 cohort to the HTTP scheduler.
    // The ordinary loader returns the opaque single-lane ProfileTarget.
    fn place(
        worker: &'a Worker<'_>,
        set: &VerifiedSet,
        capacity: usize,
        slots: usize,
        name: &str,
        overlay: &Path,
        sha256: &str,
        imatrix_sha256: &str,
    ) -> Result<Vec<Target<'a>>> {
        ensure!((1..=1 << 20).contains(&capacity), "invalid C3 context");
        let profile = Profile::parse(name)?;
        let artifact = Overlay::open(overlay, profile, &set.identity, imatrix_sha256, sha256)?;
        let d = worker.device;
        let lease =
            admission::reserve_overlay(d, overlay, set, &artifact, sha256, capacity, slots)?;
        let queue = admission::Queue::new(d, Some(&lease));
        let pool = cache::Pool::new(Some(lease), slots);
        let targets = mlx_native::metal::objc::rc::autoreleasepool(|| {
            let (shared, layers) = load::place(d, set, Some(&artifact))?;
            // Overlay digest covers C2 identity, profile, imatrix and arithmetic.
            let bank = Rc::new(Bank {
                identity: sha256.to_owned(),
                shared,
                layers,
                draft: None,
                _queue: queue,
            });
            (0..slots)
                .map(|_| Target::new(worker, Rc::clone(&bank), Rc::clone(&pool), capacity, VOCAB))
                .collect::<Result<Vec<_>>>()
        })?;
        targets[0].observe()?;
        Ok(targets)
    }

    #[cfg(test)]
    pub(crate) fn measured_lanes(
        worker: &'a Worker<'_>,
        c2: &Path,
        capacity: usize,
        slots: usize,
        name: &str,
        overlay: &Path,
        sha256: &str,
        imatrix_sha256: &str,
    ) -> Result<Vec<Target<'a>>> {
        let set = VerifiedSet::open(c2)?;
        Self::place(
            worker,
            &set,
            capacity,
            slots,
            name,
            overlay,
            sha256,
            imatrix_sha256,
        )
    }
    pub fn token(&mut self, token: u32) -> Result<Row> {
        self.0.token(token)
    }
}

/// Acquire an exclusive placement reservation before entering this producer.
/// Persist only a complete capture; pin its digest BEFORE running a converter.
pub fn calibrate(target: &mut Target<'_>, output: &Path) -> Result<String> {
    ensure!(
        target.cursor == 0
            && target.capacity >= CORPUS.len()
            && target
                .bank
                .layers
                .iter()
                .all(|layer| layer.packed.is_empty()),
        "calibration requires a fresh C2 target with at least {} positions",
        CORPUS.len()
    );
    let mut trace = Trace {
        calibration: Some(Calibration::new(target.identity())),
        ..Trace::default()
    };
    for &token in CORPUS {
        target.step(token, &mut trace, false)?;
    }
    trace
        .calibration
        .context("missing calibration")?
        .freeze(output)
}

pub(super) struct Matrix {
    pub(super) spec: profile::Matrix,
    pub(super) blocks: MlxBuffer,
    #[cfg(test)]
    pub(super) audit: Option<std::cell::RefCell<Vec<serde_json::Value>>>,
}
impl Matrix {
    pub(super) fn load(
        d: &MlxDevice,
        file: &mlx_native::GgufFile,
        spec: profile::Matrix,
    ) -> Result<Self> {
        let src = file.tensor_source(&spec.name())?;
        let mut blocks = alloc(d, DType::U8, &[spec.bytes()])?;
        src.read_exact_at(src.range().start, blocks.as_logical_mut_slice::<u8>()?)?;
        Ok(Self {
            spec,
            blocks,
            #[cfg(test)]
            audit: None,
        })
    }
    pub(super) fn dense(&self, o: &mut Ops<'_>, x: &[f32]) -> Result<Vec<f32>> {
        let m = self.spec;
        ensure!(
            m.experts() == 1 && m.stride() == x.len(),
            "C3 dense input mismatch"
        );
        let input = upload(o.device, DType::F32, &[1, x.len()], x)?;
        let dst = alloc(o.device, DType::F32, &[1, m.rows()])?;
        let mut cmd = o.device.command_encoder()?;
        quantized_matmul_ggml(
            &mut cmd,
            &mut o.registry.borrow_mut(),
            o.device,
            &input,
            &self.blocks,
            &dst,
            &GgmlQuantizedMatmulParams {
                m: 1,
                n: m.rows() as u32,
                k: x.len() as u32,
                ggml_type: m.native(),
            },
        )?;
        cmd.commit_and_wait()?;
        #[cfg(test)]
        profile_proof::audit(self, x, &[0], dst.as_logical_slice()?)?;
        Ok(dst
            .as_logical_slice::<f32>()?
            .iter()
            .copied()
            .map(bf)
            .collect())
    }
    pub(super) fn down(
        &self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        layer: &Layer,
        w: &mut Workspace,
        input: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<Vec<f32>> {
        let m = self.spec;
        ensure!(!layer.is_nv() && m.experts() == EXPERTS, "wrong C3 W2 bank");
        let mut cmd = d.command_encoder()?;
        w.encode_inputs(&mut cmd, r, d, layer, 1, &[1], input, status)?;
        cmd.commit_and_wait()?;
        check(status)?;
        let mut activations = alloc(d, DType::F32, &[S, m.stride()])?;
        let ids = decode(w, activations.as_logical_mut_slice()?, m.stride())?;
        let mut sorted = alloc(d, DType::U32, &[S])?;
        sorted.as_logical_mut_slice::<u32>()?.copy_from_slice(&ids);
        let output = alloc(d, DType::F32, &[S, WIDTH])?;
        let mut cmd = d.command_encoder()?;
        quantized_matmul_id_ggml(
            &mut cmd,
            r,
            d,
            &activations,
            &self.blocks,
            &sorted,
            &output,
            &GgmlQuantizedMatmulIdParams {
                n_tokens: S as u32,
                top_k: 1,
                n_experts: EXPERTS as u32,
                k: m.stride() as u32,
                n: WIDTH as u32,
                ggml_type: m.native(),
                expert_stride: (m.bytes() / EXPERTS) as u64,
            },
        )?;
        cmd.commit_and_wait()?;
        let out = output.as_logical_slice::<f32>()?;
        #[cfg(test)]
        profile_proof::audit(self, activations.as_logical_slice()?, &ids, out)?;
        for (dst, &value) in w.down.as_logical_mut_slice::<bf16>()?.iter_mut().zip(out) {
            *dst = bf16::from_f32(value);
            ensure!(dst.is_finite(), "invalid C3 W2 output");
        }
        let mut cmd = d.command_encoder()?;
        w.reduce(&mut cmd, r, d, op::Batch::new(1, &[1])?, status)?;
        cmd.commit_and_wait()?;
        check(status)?;
        floats(&w.output)
    }
}

fn check(status: &MlxBuffer) -> Result<()> {
    let status = status.as_logical_slice::<u32>()?[0];
    ensure!(status == 0, "Inkling C3 expert status {status:#x}");
    Ok(())
}

fn sorted_ids(ids: &[u32]) -> Result<[u32; S]> {
    let mut sorted: [u32; S] = ids.try_into()?;
    sorted.sort_unstable();
    ensure!(
        sorted[S - 1] < EXPERTS as u32 && sorted.windows(2).all(|w| w[0] != w[1]),
        "invalid C3 expert route"
    );
    Ok(sorted)
}

fn decode(w: &Workspace, dst: &mut [f32], stride: usize) -> Result<[u32; S]> {
    let ids = sorted_ids(w.ids.as_logical_slice()?)?;
    let codes = w.second.codes.as_logical_slice::<u8>()?;
    let scales = w.second.scales.as_logical_slice::<u8>()?;
    ensure!(
        codes.len() == S * MID
            && scales.len() == S * MID / 32
            && w.second.outer.is_none()
            && stride >= MID
            && dst.len() == S * stride,
        "invalid C3 MXFP8 activation geometry"
    );
    for (i, row) in dst.chunks_exact_mut(stride).enumerate() {
        for (j, x) in row[..MID].iter_mut().enumerate() {
            let k = i * MID + j;
            *x = moe::e4(codes[k]) * moe::mx_scale(scales[k / 32]);
        }
        row[MID..].fill(0.);
    }
    Ok(ids)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn capture_down(
    d: &MlxDevice,
    r: &mut KernelRegistry,
    layer: &Layer,
    w: &mut Workspace,
    status: &MlxBuffer,
    physical: usize,
    calibration: &mut Calibration,
    first: bool,
) -> Result<()> {
    let mut values = [0.; S * MID];
    let mut capture = |w: &Workspace| -> Result<()> {
        let ids = decode(w, &mut values, MID)?;
        for (id, x) in ids.into_iter().zip(values.chunks_exact(MID)) {
            calibration.expert(physical, id as usize, x)?;
        }
        Ok(())
    };
    capture(w)?;
    if first {
        // Replay the same first-row producer once for every expert. Never
        // manufacture statistics for rarely selected experts or route them
        // into the model result. Natural output has already been read back.
        for base in (0..EXPERTS).step_by(S) {
            for (i, id) in w.ids.as_logical_mut_slice::<u32>()?.iter_mut().enumerate() {
                *id = (base + i) as u32;
            }
            let mut cmd = d.command_encoder()?;
            w.encode_mid(
                &mut cmd,
                r,
                d,
                layer,
                op::Batch::new(1, &[1])?,
                aq::Batch::new(1, &[1])?,
                status,
            )?;
            cmd.commit_and_wait()?;
            check(status)?;
            capture(w)?;
        }
    }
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

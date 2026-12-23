//! All C3 replacements consume the exact G1 input stream. Only W2 uses
//! padding, on the right of EACH row. Do not change the expert routing order:
//! native W13 emits ascending-id rows but the reducer expects score-order IDs.
use super::*;
use experts::{Workspace, S};
use mlx_native::ops::{
    inkling_expert as op,
    quantized_matmul_ggml::{quantized_matmul_ggml, GgmlQuantizedMatmulParams},
    quantized_matmul_id_ggml::{quantized_matmul_id_ggml, GgmlQuantizedMatmulIdParams},
};
use profile::{Overlay, Profile, EXPERTS};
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
        ensure!((1..=1 << 20).contains(&capacity), "invalid C3 context");
        let profile = Profile::parse(name)?;
        let artifact = Overlay::open(overlay, profile, &set.identity, imatrix_sha256, sha256)?;
        let d = worker.device;
        let lease = admission::reserve_overlay(d, overlay, set, &artifact, sha256, capacity)?;
        let queue = admission::Queue::new(d, Some(&lease));
        let pool = cache::Pool::new(Some(lease), 1);
        let target = mlx_native::metal::objc::rc::autoreleasepool(|| -> Result<_> {
            let (shared, layers) = load::place(d, set, false, Some(&artifact))?;
            // The overlay digest covers the physical plan, source, imatrix and arithmetic.
            let bank = Rc::new(Bank {
                identity: sha256.to_owned(),
                tokenizer_identity: None,
                _public_draft: None,
                shared,
                layers,
                depth: Some(state::ordered::gate::Controller::new(d)?),
                glp: None,
                draft: None,
                joint: RefCell::default(),
                _queue: queue,
            });
            let mut target = Target::new(worker, bank, pool, capacity, VOCAB)?;
            let plane = || alloc(d, DType::F32, &[1, WIDTH]);
            target.ops.overlay_inputs = Some(Box::new([plane()?, plane()?, plane()?]));
            Ok(target)
        })?;
        target.observe()?;
        Ok(Self(target))
    }

    pub fn token(&mut self, token: u32) -> Result<Row> {
        self.0.token(token)
    }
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

    // The attention and history readers each round once on their first read.
    // Keep the raw F32 plane for the independent dot-product witness.
    pub(super) fn dense(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        input: &MlxBuffer,
        out: &MlxBuffer,
    ) -> Result<()> {
        let m = self.spec;
        ensure!(
            m.experts() == 1
                && input.element_count() == m.stride()
                && out.element_count() == m.rows(),
            "C3 dense shape mismatch"
        );
        quantized_matmul_ggml(
            e,
            r,
            d,
            input,
            &self.blocks,
            out,
            &GgmlQuantizedMatmulParams {
                m: 1,
                n: m.rows() as u32,
                k: m.stride() as u32,
                ggml_type: m.native(),
            },
        )?;
        // Inkling readers rely on the projection's output barrier. The
        // generic GGML path cannot infer the subsequent raw writer read.
        e.memory_barrier();
        Ok(())
    }

    pub(super) fn down(
        &self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        w: &mut Workspace,
        status: &MlxBuffer,
    ) -> Result<mlx_native::CommandEncoder> {
        let m = self.spec;
        ensure!(m.experts() == EXPERTS, "wrong C3 W2 bank");
        let mut activations = alloc(d, DType::F32, &[S, m.stride()])?;
        let stride = m.stride();
        let dst = activations.as_logical_mut_slice::<f32>()?;
        let ids = moe::mx_rows(w, |i, _, codes, scales| {
            moe::decode_mx(&mut dst[i * stride..(i + 1) * stride], codes, scales);
            Ok(())
        })?;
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
        Ok(cmd)
    }
}

//! ADR-070 I1. Resolve against logical execution order once at placement.
//! An inactive visit stays on the ordinary fused path, including at dose zero.
//! Steering is part of the GPU command of its visit, in the writing graph and
//! in prompt tiles alike; `ig_steer` in graph.metal is its only arithmetic.
use super::*;
use crate::inference::glp::{envelope::Envelope, GlpHookPoint, GlpMode};
use mlx_native::{
    metal::{ComputePipelineState, MTLSize},
    ops::encode_helpers::{as_bytes, KernelArg},
    CommandEncoder,
};

pub(super) struct Plan {
    pub(super) envelope: Rc<Envelope>,
    mask: u64,
}

impl Plan {
    pub(super) fn new(envelope: Envelope) -> Result<Self> {
        ensure!(
            envelope
                .coordinates()
                .is_some_and(|c| c.architecture == "inkling2_loop"),
            "expected a bound Inkling GLP envelope"
        );
        if envelope.vector().mode.projects() {
            for (key, direction) in &envelope.vector().layers {
                let norm: f32 = direction.iter().map(|x| x * x).sum();
                ensure!(
                    norm.is_finite() && norm > f32::EPSILON,
                    "unusable Inkling GLP projection norm at {key}"
                );
            }
        }
        let mut mask = 0;
        if envelope.alpha() != 0.0 {
            for logical in 0..VisitPlan::reference().0.len() {
                if envelope.direction(logical as u32, 0).is_some() {
                    mask |= 1u64 << logical;
                }
            }
        }
        Ok(Self {
            envelope: Rc::new(envelope),
            mask,
        })
    }

    /// The control vector of each logical visit that has one, on the GPU.
    pub(super) fn sites(
        &self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
    ) -> Result<Vec<Option<Rc<Site>>>> {
        const TILE: &str = "inkling_tile_steer";
        r.try_register_source(TILE, graph::SHADER)?;
        let tile = r.get_pipeline(TILE, d.metal_device())?;
        ensure!(
            tile.thread_execution_width() == 32 && tile.max_total_threads_per_threadgroup() >= 256,
            "{TILE} does not fit this GPU"
        );
        let vector = self.envelope.vector();
        (0..VisitPlan::reference().0.len())
            .map(|logical| {
                if self.mask & (1 << logical) == 0 {
                    return Ok(None);
                }
                let direction = self
                    .envelope
                    .direction(logical as u32, 0)
                    .context("missing bound Inkling GLP direction")?;
                Ok(Some(Rc::new(Site {
                    dose: Dose {
                        alpha: self.envelope.alpha(),
                        norm: direction.iter().map(|x| x * x).sum(),
                        project: vector.mode.projects().into(),
                        keep_norm: (vector.mode == GlpMode::ProjectKeepNorm).into(),
                        writer: (vector.hook_point == GlpHookPoint::FfnOutPreResidual).into(),
                    },
                    direction: upload(d, DType::F32, &[WIDTH], direction)?,
                    tile: tile.clone(),
                })))
            })
            .collect()
    }
}

/// `InkDose` of the shader.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Dose {
    alpha: f32,
    norm: f32,
    /// Remove the component along the direction, or else add it.
    project: u32,
    /// Then give the row its old length back.
    keep_norm: u32,
    /// Steer the experts' contribution before the residual is added.
    writer: u32,
}

/// The control vector of one visit, shared by all conversations.
pub(super) struct Site {
    pub(super) dose: Dose,
    pub(super) direction: MlxBuffer,
    tile: ComputePipelineState,
}

impl Site {
    pub(super) fn writer(&self) -> bool {
        self.dose.writer != 0
    }

    /// Steer the output of a prompt tile where it is, after its last writer.
    /// The convolution rings keep the values from before. Bit zero of `status`
    /// is set if a value is not finite.
    pub(super) fn encode_tile(
        &self,
        e: &mut CommandEncoder,
        result: &MlxBuffer,
        live: &MlxBuffer,
        status: &MlxBuffer,
    ) {
        let args = [
            (0, KernelArg::Bytes(as_bytes(&self.dose))),
            (1, KernelArg::Buffer(result)),
            (2, KernelArg::Buffer(live)),
            (3, KernelArg::Buffer(&self.direction)),
            (4, KernelArg::Buffer(status)),
        ];
        let rows = result.shape()[0] as u64;
        e.memory_barrier();
        e.encode_threadgroups_with_args(
            &self.tile,
            &args,
            MTLSize::new(rows, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        e.memory_barrier();
    }
}

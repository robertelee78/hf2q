//! ADR-069 F1. GLP steering of the target's layers. Every window of every
//! route goes through `Run::layer`, which calls this at each hook point. The
//! draft block has no steered layer: it only proposes, and the steered target
//! decides.
use super::block::{Run, Streams};
use super::gpu::Size;
use super::*;
use crate::inference::glp::{
    flash1017::{AdmittedStandard, BoundStandard},
    standard::{Hook, Stream as Reduction},
};

/// The values of a row's four streams, stream 0 first.
const WIDE: usize = 4 * 2048;

pub(super) struct Steering {
    bound: BoundStandard,
    hook: Hook,
    /// How the residual hook reads the four streams of a row.
    streams: Reduction,
    pub rank: usize,
}

impl Steering {
    pub fn new(glp: &AdmittedStandard, device: &MlxDevice) -> Result<Self> {
        let file = glp.standard();
        Ok(Self {
            bound: BoundStandard::bind(glp, device)?,
            hook: file.hook,
            // Directions four streams wide act on all of them as one state.
            streams: if file.width == WIDE {
                Reduction::Concat
            } else {
                file.stream_convention.unwrap_or(Reduction::Mean)
            },
            rank: file.rank as usize,
        })
    }
}

impl Run<'_, '_, '_> {
    /// The output of a layer's attention or recurrence. The format defines the
    /// fold hook together with the attention output of the same layer. It does
    /// not speak of recurrent layers; steering their output too, since it is
    /// written to the streams in the same place, is hf2q's interpretation.
    pub fn steer_mixer(&mut self, layer: usize) -> Result<()> {
        self.steer(layer, Hook::HcFoldPreEngram, "branch", self.rows, 2048, 1)
    }

    /// The output of a layer's experts, before it is written to the streams.
    pub fn steer_experts(&mut self, layer: usize) -> Result<()> {
        self.steer(layer, Hook::FfnOutPreResidual, "branch", self.rows, 2048, 1)
    }

    /// What a file with the residual hook and the mean of the streams acts on.
    fn observe(&mut self, layer: usize, x: &mut Streams) -> Result<()> {
        let Some(seen) = self.seen.filter(|_| (1..LAYERS).contains(&layer)) else {
            return Ok(());
        };
        self.settle(x, None, 0)?;
        self.pass.send()?;
        self.pass.wait(usize::MAX)?;
        let streams = self.s.b[x.at].as_logical_slice::<f32>()?;
        let last = &streams[(self.rows - 1) * 4 * 2048..][..4 * 2048];
        let mean = (0..2048).map(|i| (0..4).map(|s| last[s * 2048 + i]).sum::<f32>() / 4.0);
        seen.borrow_mut().push(mean.collect());
        Ok(())
    }

    /// The streams after a layer, before the n-gram rows of the next one.
    pub fn steer_streams(&mut self, layer: usize, x: &mut Streams) -> Result<()> {
        self.observe(layer, x)?;
        let Some(glp) = self.glp.filter(|g| g.bound.bank(layer as u32).is_some()) else {
            return Ok(());
        };
        if glp.hook == Hook::FfnOutPreResidual {
            return Ok(());
        }
        self.settle(x, None, 0)?;
        let (rows, width, streams) = match glp.streams {
            Reduction::Concat => (self.rows, WIDE, 1),
            // Each stream loses its own component, not that of their mean.
            Reduction::PerStream => (4 * self.rows, 2048, 1),
            _ => (self.rows, 2048, 4),
        };
        self.steer(layer, glp.hook, x.at, rows, width, streams)
    }

    fn steer(
        &mut self,
        layer: usize,
        hook: Hook,
        plane: &'static str,
        rows: usize,
        width: usize,
        streams: usize,
    ) -> Result<()> {
        let Some(glp) = self.glp.filter(|g| g.hook == hook) else {
            return Ok(());
        };
        let Some(bank) = glp.bound.bank(layer as u32) else {
            return Ok(());
        };
        let (state, coefficients) = (&self.s.b[plane], &self.s.b["steer"]);
        let probes = bank.probes.as_ref().unwrap_or(&bank.directions);
        let params = [rows, width, streams, glp.rank, usize::from(glp.bound.relu)];
        // `settle` ends with a barrier and whoever reads the result starts
        // with one.
        if plane == "branch" {
            self.pass.barrier();
        }
        self.pass.run(
            "glp_projection_coeff_f32",
            params,
            &[
                (1, state, 0),
                (2, probes, 0),
                (3, &bank.biases, 0),
                (4, &bank.strengths, 0),
                (5, coefficients, 0),
            ],
            Size::Groups(glp.rank, rows, 256),
        )?;
        self.pass.barrier();
        self.pass.run(
            "glp_projection_apply_f32",
            params,
            &[
                (1, state, 0),
                (2, &bank.directions, 0),
                (3, &bank.strengths, 0),
                (4, coefficients, 0),
            ],
            Size::Groups(width / 256, rows, 256),
        )
    }
}

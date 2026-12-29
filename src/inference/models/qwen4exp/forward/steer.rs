//! ADR-069 F1. GLP steering of the target's layers. Every window of every
//! route goes through `Run::layer`, which calls this at each hook point. The
//! draft block has no steered layer: it only proposes, and the steered target
//! decides.
use super::block::{Branch, Run, Streams};
use super::gpu::{Size, SMALL};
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

    pub fn direction(&self, layer: usize) -> Result<&B> {
        let bank = self.bound.bank(layer as u32);
        Ok(&bank.context("Qwen4 steering")?.directions)
    }
}

impl Run<'_, '_, '_> {
    /// Whether long windows keep what is added to the streams as F16. The kernels
    /// that steer such an output take F32.
    pub fn half_branches(&self) -> bool {
        let own = |g: &Steering| matches!(g.hook, Hook::HcFoldPreEngram | Hook::FfnOutPreResidual);
        self.pass.f16 && self.pass.tensor() && self.rows > SMALL && !self.glp.is_some_and(own)
    }

    /// The output of a layer's attention or recurrence. The format defines the
    /// fold hook together with the attention output of the same layer. It does
    /// not speak of recurrent layers; steering their output too, since it is
    /// written to the streams in the same place, is hf2q's interpretation.
    pub fn steer_mixer(&mut self, layer: usize) -> Result<()> {
        self.steer(layer, Hook::HcFoldPreEngram, "mixer", self.rows, 2048, 1)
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
        self.settle(x, None, 0, false)?;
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
        // The next layer adds the branch and takes the steering in one step.
        // For few rows the coefficients need one of their own.
        let one = glp.streams == Reduction::Concat && glp.rank == 1;
        if one && self.rows > SMALL {
            x.steer = Some(layer);
            return Ok(());
        }
        if one && self.pass.joined() {
            let bank = glp.bound.bank(layer as u32).context("Qwen4 steering")?;
            let s = self.s;
            let (branch, coeff) = x.branch();
            self.pass.barrier();
            self.pass.run(
                "q4_steer",
                [
                    self.rows,
                    usize::from(x.pending.is_some()),
                    usize::from(glp.bound.relu),
                    0,
                ],
                &[
                    (1, &s.b[x.at], 0),
                    (2, &s.b[coeff], 0),
                    (3, &s.b[branch], 0),
                    (4, bank.probes.as_ref().unwrap_or(&bank.directions), 0),
                    (5, &bank.biases, 0),
                    (6, &bank.strengths, 0),
                    (7, &s.b["steer"], 0),
                ],
                Size::Groups(self.rows, 1, 256),
            )?;
            x.steer = Some(layer);
            return Ok(());
        }
        self.settle(x, None, 0, false)?;
        let (rows, width, streams) = match glp.streams {
            Reduction::Concat => (self.rows, WIDE, 1),
            // Each stream loses its own component, not that of their mean.
            Reduction::PerStream => (4 * self.rows, 2048, 1),
            _ => (self.rows, 2048, 4),
        };
        self.steer(layer, glp.hook, x.at, rows, width, streams)
    }

    /// `settle` for a long window with a steering to take: the experts' branch,
    /// the steering and the mixer's branch in one step. With `hold` all three are
    /// taken again the next time.
    pub fn settle_steered(&mut self, x: &mut Streams, norm: Option<&B>, cut: usize, hold: bool) -> Result<()> {
        let glp = self.glp.context("Qwen4 steering")?;
        let bank = x.steer.and_then(|layer| glp.bound.bank(layer as u32)).context("Qwen4 steering")?;
        let experts = x.held || matches!(x.pending, Some(Branch::Experts));
        let mixer = matches!(x.pending, Some(Branch::Mixer));
        let flags = usize::from(experts)
            + 2 * usize::from(mixer)
            + 4 * usize::from(norm.is_some())
            + 8 * usize::from(!hold);
        let (s, to) = (self.s, x.other());
        let (branch, coeff) = Branch::Experts.planes();
        let (mixed, mixed_coeff) = Branch::Mixer.planes();
        self.pass.barrier();
        self.pass.run(
            "q4_streams_steered",
            [self.rows, flags, cut & 3 | x.halves(true), usize::from(glp.bound.relu)],
            &[
                (1, &s.b[x.at], 0),
                (2, &s.b[coeff], 0),
                (3, &s.b[branch], 0),
                (4, norm.unwrap_or(&s.b["norm"]), 0),
                (5, &s.b[to], 0),
                (6, &s.b["norm"], 0),
                (7, &s.b["broken"], self.flags),
                (8, &s.b[mixed_coeff], 0),
                (9, &s.b[mixed], 0),
                (10, bank.probes.as_ref().unwrap_or(&bank.directions), 0),
                (11, &bank.biases, 0),
                (12, &bank.strengths, 0),
                (13, &bank.directions, 0),
            ],
            Size::Groups(self.rows, 1, 256),
        )?;
        if hold {
            (x.pending, x.held) = (None, experts);
        } else {
            *x = Streams::new(to);
        }
        self.pass.barrier();
        Ok(())
    }

    /// Take a steering whose coefficients are known from settled streams.
    pub fn unsteer(&mut self, layer: usize, plane: &'static str) -> Result<()> {
        let glp = self.glp.context("Qwen4 steering")?;
        let bank = glp.bound.bank(layer as u32).context("Qwen4 steering")?;
        self.pass.run(
            "glp_projection_apply_f32",
            [self.rows, WIDE, 1, 1, usize::from(glp.bound.relu)],
            &[
                (1, &self.s.b[plane], 0),
                (2, &bank.directions, 0),
                (3, &bank.strengths, 0),
                (4, &self.s.b["steer"], 0),
            ],
            Size::Groups(WIDE / 256, self.rows, 256),
        )?;
        self.pass.barrier();
        Ok(())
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
        if matches!(plane, "branch" | "mixer") {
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

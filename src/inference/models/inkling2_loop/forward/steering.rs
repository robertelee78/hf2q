//! ADR-070 I1. Resolve against logical execution order once at placement.
//! An inactive visit stays on the ordinary fused path, including at dose zero.
use super::*;
use crate::inference::glp::{
    apply_layer_add, apply_layer_project, envelope::Envelope, GlpHookPoint, GlpMode,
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
        if envelope.vector().mode == GlpMode::Project {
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

    pub(super) fn attach(&self, slots: &mut [Slot]) {
        for (logical, visit) in VisitPlan::reference().0.iter().enumerate() {
            if self.mask & (1 << logical) != 0 {
                slots[visit.cache_slot as usize].steering = Some(Site {
                    envelope: Rc::clone(&self.envelope),
                    logical: logical as u32,
                });
            }
        }
    }

    /// What the writing graph applies after each logical visit.
    pub(super) fn directions(&self) -> Result<Vec<Option<Direction<'_>>>> {
        let vector = self.envelope.vector();
        (0..VisitPlan::reference().0.len())
            .map(|logical| {
                if self.mask & (1 << logical) == 0 {
                    return Ok(None);
                }
                let values = self
                    .envelope
                    .direction(logical as u32, 0)
                    .context("missing bound Inkling GLP direction")?;
                Ok(Some(Direction {
                    values,
                    alpha: self.envelope.alpha(),
                    project: vector.mode == GlpMode::Project,
                    writer: vector.hook_point == GlpHookPoint::FfnOutPreResidual,
                }))
            })
            .collect()
    }
}

/// The control vector of one visit.
pub(super) struct Direction<'a> {
    pub(super) values: &'a [f32],
    pub(super) alpha: f32,
    /// Remove the component along it, or else add it.
    pub(super) project: bool,
    /// Steer the experts' contribution before the residual is added.
    pub(super) writer: bool,
}

pub(super) struct Site {
    envelope: Rc<Envelope>,
    logical: u32,
}

impl Site {
    pub(super) fn writer(&self) -> bool {
        self.envelope.vector().hook_point == GlpHookPoint::FfnOutPreResidual
    }

    /// The writer kernel has fenced. The raw convolution rings already contain
    /// unmodified values, still provisional under the lane's rollback journal.
    pub(super) fn apply(&self, result: &mut [f32], residual: &[f32]) -> Result<()> {
        let direction = self
            .envelope
            .direction(self.logical, 0)
            .context("missing bound Inkling GLP direction")?;
        let apply = match self.envelope.vector().mode {
            GlpMode::Project => apply_layer_project,
            GlpMode::Add => apply_layer_add,
        };
        for row in result.chunks_mut(WIDTH) {
            apply(row, direction, self.envelope.alpha())?;
        }
        for x in result.iter_mut() {
            *x = bf(*x);
        }
        if self.writer() {
            for (x, &incoming) in result.iter_mut().zip(residual) {
                *x = bf(incoming + *x);
            }
        }
        Ok(())
    }
}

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

    // Do not encode a consumer in the same GPU submission as a steered producer.
    pub(super) fn unmodified_span(&self, logical: usize) -> usize {
        (self.mask >> logical).trailing_zeros() as usize
    }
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
    pub(super) fn apply(
        &self,
        result: &mut [f32],
        residual: &[f32],
        trace: &mut Trace,
    ) -> Result<()> {
        let direction = self
            .envelope
            .direction(self.logical, 0)
            .context("missing bound Inkling GLP direction")?;
        let apply = match self.envelope.vector().mode {
            GlpMode::Project => apply_layer_project,
            GlpMode::Add => apply_layer_add,
        };
        trace.record("glp_before", result);
        for row in result.chunks_mut(WIDTH) {
            apply(row, direction, self.envelope.alpha())?;
        }
        for x in result.iter_mut() {
            *x = bf(*x);
        }
        trace.record("glp_after", result);
        if self.writer() {
            for (x, &incoming) in result.iter_mut().zip(residual) {
                *x = bf(incoming + *x);
            }
        }
        Ok(())
    }
}

//! F1: steer the writer or complete residual, never the lagged pre-mix.
//! The same target layer runs for solo, cohort, replay and verification.
use super::*;
use crate::inference::glp::{apply_layer_gpu_in_session, apply_layer_gpu_mhc_in_session};

impl Encode<'_, '_> {
    pub(super) fn steer(
        &mut self,
        layer: usize,
        glp: Option<&BoundGlp>,
        site: GlpHookPoint,
        activation: &MlxBuffer,
    ) -> Result<()> {
        let Some(bound) = glp.filter(|g| g.vector.hook_point == site) else {
            return Ok(());
        };
        let Some(direction) = bound.direction_for(layer as u32) else {
            return Ok(());
        };
        #[cfg(test)]
        if trace::capturing() {
            self.session.barrier();
            trace::snapshot(self, &format!("blk.{layer}.glp_input"), activation)?;
        }
        if bound.alpha == 0.0 {
            return Ok(());
        }
        let rows = self.rows as u32;
        let hidden = self.cfg.hidden_size;
        self.session.barrier();
        match site {
            GlpHookPoint::FfnOutPreResidual => apply_layer_gpu_in_session(
                self.session,
                self.registry,
                activation,
                direction,
                bound.mode(),
                bound.alpha,
                rows,
                hidden,
            )?,
            GlpHookPoint::ResidualStreamPostLayer => apply_layer_gpu_mhc_in_session(
                self.session,
                self.registry,
                activation,
                direction,
                bound.alpha,
                rows,
                4,
                hidden,
            )?,
            GlpHookPoint::AttnOutPreResidual => anyhow::bail!("unsupported Flash-1017 GLP site"),
        }
        self.session.barrier();
        Ok(())
    }
}

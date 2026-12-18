//! I2 teacher forcing. Only the final FFN needs a read barrier. Earlier
//! positions run through ordinary prompt tiles; the final row stops before
//! the next visit can consume or restart the live stream.
use super::*;
use crate::inference::glp::GlpHookPoint;

impl Target<'_> {
    /// Dedicated calibration lane. Never publish a partial final row or reuse
    /// another arm's prefix. Return the same widened BF16 values GLP reads.
    pub(crate) fn capture_visit(
        &mut self,
        tokens: &[u32],
        logical: usize,
        site: GlpHookPoint,
    ) -> Result<Vec<f32>> {
        ensure!(
            self.bank.glp.is_none(),
            "capture requires an unsteered Inkling lane"
        );
        ensure!(
            logical < VisitPlan::reference().0.len(),
            "invalid Inkling logical visit"
        );
        let writer = match site {
            GlpHookPoint::FfnOutPreResidual => true,
            GlpHookPoint::ResidualStreamPostLayer => false,
            GlpHookPoint::AttnOutPreResidual => anyhow::bail!("unsupported Inkling capture site"),
        };
        let (&last, prefix) = tokens.split_last().context("empty Inkling capture")?;
        ensure!(
            tokens.len() <= self.capacity && tokens.iter().all(|&id| (id as usize) < self.valid),
            "invalid Inkling capture input"
        );
        self.reset()?;
        while self.cursor < prefix.len() {
            self.begin_prefill(&prefix[self.cursor..], false)?;
            if let Some(tile) = self.tile.take() {
                tile.resume(self, usize::MAX, || true)?;
            } else {
                self.run(&mut Trace::default(), usize::MAX, None, Self::head)?;
            }
        }
        // Reserve the head stage even on visit 47, so the journal remains
        // provisional. A one-stage FFN cut also excludes joined submissions.
        self.begin_row(last, true)?;
        self.run(&mut Trace::default(), 2 * logical + 1, None, Self::head)?;
        let mut read = Trace {
            ffn_writer: writer.then(Vec::new),
            ..Trace::default()
        };
        self.run(&mut read, 1, None, Self::head)?;
        let pending = self
            .pending
            .as_mut()
            .context("missing Inkling capture row")?;
        let reached = pending.logical;
        let values = read
            .ffn_writer
            .unwrap_or_else(|| std::mem::take(&mut pending.live));
        self.cancel_row()?;
        self.reset()?;
        ensure!(
            reached == logical + 1 && values.len() == WIDTH,
            "missing Inkling visit {logical} capture"
        );
        Ok(values)
    }
}

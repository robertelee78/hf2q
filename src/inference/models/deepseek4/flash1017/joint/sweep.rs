//! Each lane keeps its own attention cache, causal coordinates and HC mix.
//! Only whole, equally sized text Encode lanes enter this path.
use super::*;

impl<'a> Encode<'a, '_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sweep_layer(
        &mut self,
        layer: usize,
        lanes: &mut [Lane<'_>],
        phases: &'a [Option<Rotary>; MAX_SLOTS],
        selected: &[half::bf16],
        width: usize,
        states: &[Option<MlxBuffer>; MAX_SLOTS],
        mids: &mut [Option<MlxBuffer>; MAX_SLOTS],
        flash: bool,
        scratch: &mut MlxBufferPool,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<()> {
        let state = |i: usize| states[i].as_ref().expect("embedded lane");
        for lane in lanes.iter_mut() {
            self.select_lane(lane, phases);
            // Only the residual survives this scratch scope. A long-context
            // score tile must be reusable by the very next lane.
            let _layer = LayerScratch::enter(scratch);
            let coefficients = self.standard_coefficients(layer, glp)?;
            let mid = &mut mids[lane.order];
            *mid = Some(self.attention_residual(
                layer,
                lane.append.storage(),
                &mut lane.pass,
                state(lane.order),
                LayerRows::Ready(&selected[lane.selected.clone()]),
                width,
                flash,
                glp,
                coefficients.as_ref(),
                None,
                None,
                false,
                Some(mid.take().expect("attention output")),
            )?);
            self.session.barrier();
        }
        let mid = |i: usize| mids[i].as_ref().expect("attention output");
        let _layer = LayerScratch::enter(scratch);
        let mut pre = [const { None }; MAX_SLOTS];
        for (i, lane) in lanes.iter_mut().enumerate() {
            self.select_lane(lane, phases);
            let residual = mid(lane.order);
            pre[i] = Some(lane.pass.ffn_pre_mix(layer, |prev, next| {
                self.hc_pre(layer, "ffn", residual, prev, next)
            })?);
        }
        let mixes = |i: usize| pre[i].as_ref().expect("FFN input");
        let inputs = std::array::from_fn(|i| &mixes(i).0);
        // Equal lanes finish in order, so one coefficient bank serves all four.
        let coefficients = self.standard_coefficients(layer, glp)?;
        self.sweep_ffn(layer, inputs, |graph, i, y| {
            let order = lanes[i].order;
            let (_, post, comb) = mixes(i);
            if graph.joins_steering(layer, glp, state(order)) {
                return graph.hc_post_steered(layer, glp, mid(order), y, post, comb, state(order), true);
            }
            graph.steer(layer, glp, GlpHookPoint::FfnOutPreResidual, y)?;
            graph.hc_post_into(mid(order), y, post, comb, state(order))?;
            if glp.is_none() {
                return Ok(());
            }
            graph.session.barrier();
            let state = state(order);
            graph.steer(layer, glp, GlpHookPoint::ResidualStreamPostLayer, state)?;
            graph.steer_standard(layer, glp, coefficients.as_ref(), state, true)
        })?;
        self.session.barrier();
        Ok(())
    }
}

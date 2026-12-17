//! One submission for the attention and FFN of one visit.
//! GPU cache writes stay behind the row journal until all readbacks pass.
use super::*;

impl Slot {
    pub(in super::super::super) fn joined(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        depth: &state::ordered::gate::Controller,
        p: &mut Pending,
        until: Option<Instant>,
        trace: &mut Trace,
    ) -> Result<()> {
        let bank = if self.owner.pass > 1 {
            Some(p.bank.as_deref().context("missing previous pass")?)
        } else {
            None
        };
        let (inputs, messages) = depth::prepare(o, w, &p.live, &p.blocks, bank, trace)?;
        let batch = self.validate(w, &inputs, &p.live)?;
        let d = o.device;
        let (mut e, _uploads) = self.encode_body(
            o,
            w,
            batch,
            Some(Serial {
                inputs: &inputs,
                live: &p.live,
            }),
        )?;
        let shape = [1, WIDTH];
        let boundary = w.physical() % 6 == 0;
        let live = upload(d, DType::F32, &shape, &p.live)?;
        let saved = if boundary {
            Some(alloc(d, DType::F32, &shape)?)
        } else {
            None
        };
        let residual = alloc(d, DType::F32, &shape)?;
        let mut r = o.registry.borrow_mut();
        let row = &self.row;
        state::dispatch_ordered_projection(
            &mut e,
            &mut r,
            d,
            &row.gated.with_shape(vec![1, row.gated.element_count()])?,
            w.get("attn_output.weight")?,
            &row.raw[2],
        )?;
        let finish = match saved.as_ref() {
            Some(save) => state::Finish::Boundary { save },
            None => state::Finish::Attention,
        };
        batch.dispatch_writer(
            &mut e,
            &mut r,
            d,
            &self.cache(),
            &row.raw[2],
            w.taps("attn_sconv.weight")?,
            &live,
            finish,
            &residual,
        )?;
        if boundary {
            p.blocks.push(std::mem::take(&mut p.live));
        }
        // Respect a cooperative yield even when both stages fit the count budget.
        let result = if until.is_none_or(|end| Instant::now() < end) {
            moe::encode_depth(
                &mut o.scratch,
                &mut e,
                &mut r,
                d,
                depth,
                messages.as_deref(),
                w,
                &p.blocks,
                &residual,
                &mut self.row.raw[3],
            )?;
            let result = alloc(d, DType::F32, &shape)?;
            batch.dispatch_writer(
                &mut e,
                &mut r,
                d,
                &self.cache(),
                &self.row.raw[3],
                w.taps("ffn_sconv.weight")?,
                &residual,
                state::Finish::Ffn,
                &result,
            )?;
            batch.dispatch_commit(
                &mut e,
                &mut r,
                d,
                &self.cache(),
                &self.row.key,
                &self.row.value,
                self.row.raw.each_ref(),
                &[1],
            )?;
            Some(result)
        } else {
            None
        };
        drop(r);
        e.commit_and_wait()?;
        self.row
            .projections(|name, _, dst| check_projection(name, dst.as_logical_slice()?))?;
        check_projection("attn_output.weight", self.row.raw[2].as_logical_slice()?)?;
        self.check_gate(trace)?;
        finite("residual", residual.as_logical_slice()?)?;
        if let Some(result) = result {
            moe::check_depth(&o.scratch, p.blocks.len(), messages.is_some())?;
            moe::check_visit(&o.scratch, w, trace, &self.row.raw[3])?;
            p.live = self.finish_output(floats(&result)?, trace)?;
        } else {
            p.ffn = Some(Attention {
                residual: self.residual(w, batch, floats(&residual)?, trace)?,
                messages,
            });
        }
        Ok(())
    }
}

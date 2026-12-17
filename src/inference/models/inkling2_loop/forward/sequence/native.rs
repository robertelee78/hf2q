use super::*;

pub(in super::super) mod chain;
mod joined;

type Uploads = (MlxBuffer, Option<MlxBuffer>, Option<MlxBuffer>);

impl Slot {
    fn cache(&self) -> state::VisitCache<'_> {
        state::VisitCache {
            keys: &self.keys,
            values: &self.values,
            key_history: &self.history[0],
            value_history: &self.history[1],
            attention_history: &self.history[2],
            ffn_history: &self.history[3],
        }
    }

    fn encode_body(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        batch: state::Batch,
        inputs: &[Vec<f32>],
    ) -> Result<(mlx_native::CommandEncoder, Uploads)> {
        let d = o.device;
        let mut registry = o.registry.borrow_mut();
        let r = &mut *registry;
        let mut e = d.command_encoder()?;
        let uploads = self.row.encode_inputs(d, r, &mut e, w, inputs)?;
        self.encode_attention(d, r, &mut e, w, batch)?;
        Ok((e, uploads))
    }

    pub(super) fn encode_attention(
        &mut self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        e: &mut mlx_native::CommandEncoder,
        w: &Weights,
        batch: state::Batch,
    ) -> Result<()> {
        let scratch_shape = batch.attention_scratch_shape();
        if let Some(shape) = scratch_shape {
            if self.row.scratch.as_ref().is_none_or(|x| x.shape() != shape) {
                self.row.scratch = Some(alloc(d, DType::F32, &shape)?);
            }
        }
        let row = &self.row;
        let [kt, vt] = self.kv_taps(w)?;
        batch.dispatch_queries(
            e,
            r,
            d,
            &row.q,
            &row.rel,
            w.get("attn_q_clip.scale")?,
            w.get("attn_rel_clip.scale")?,
            &row.query,
            &row.relative,
        )?;
        batch.dispatch_kv(
            e,
            r,
            d,
            &self.cache(),
            &row.raw[0],
            &row.raw[1],
            kt,
            vt,
            row.dynamic.as_ref().map(|[k, v]| (k, v)),
            &row.key,
            &row.value,
        )?;
        batch.dispatch_attention(
            e,
            r,
            d,
            &row.query,
            &row.relative,
            w.get("attn_rel_logits.weight")?,
            &row.sink,
            &row.gate,
            &self.keys,
            &self.values,
            &row.key,
            &row.value,
            // Retain split scratch across rewinds, but never bind it for unsplit work.
            scratch_shape.and(row.scratch.as_ref()),
            &row.gated,
        )?;
        Ok(())
    }

    // The packed cohort projects the inputs and output across lanes. Serial
    // execution also includes the residual writer in the same submission.
    pub(super) fn attention(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        batch: state::Batch,
        trace: &mut Trace,
        inputs: depth::Streams<'_>,
        live: &[f32],
    ) -> Result<Vec<f32>> {
        #[cfg(test)]
        if self.shape.width == TINY.width {
            let depth::Streams::Host(inputs) = inputs else {
                anyhow::bail!("tiny fixture has no message controller")
            };
            self.row.projections(|name, i, dst| {
                project(o, w, name, inputs.get(i).unwrap_or(&inputs[0]), dst)
            })?;
            self.tiny_attention(w, trace)?;
            project(
                o,
                w,
                "attn_output.weight",
                self.row.gated.as_logical_slice()?,
                &mut self.row.raw[2],
            )?;
            return self.writer(o, w, batch, live, false, trace, None);
        }
        let d = o.device;
        let (mut e, _uploads, gates) = match inputs {
            depth::Streams::Host(xs) => {
                let (cmd, uploads) = self.encode_body(o, w, batch, &xs)?;
                (cmd, Some(uploads), &[][..])
            }
            depth::Streams::Gated(gates, mut cmd) => {
                let mut registry = o.registry.borrow_mut();
                let streams = std::array::from_fn(|i| &gates.get(i).unwrap_or(&gates[0]).result);
                self.row
                    .project_inputs(d, &mut registry, &mut cmd, w, streams)?;
                self.encode_attention(d, &mut registry, &mut cmd, w, batch)?;
                (cmd, None, gates)
            }
        };
        let mut registry = o.registry.borrow_mut();
        let r = &mut *registry;
        let row = &self.row;
        let rows = row.gated.shape()[0];
        let gated = row
            .gated
            .with_shape(vec![rows, row.gated.element_count() / rows])?;
        state::dispatch_ordered_projection(
            &mut e,
            r,
            d,
            &gated,
            w.get("attn_output.weight")?,
            &row.raw[2],
        )?;
        drop(registry);
        let result = self.writer(o, w, batch, live, false, trace, Some(e))?;
        // No CPU reads of controller scratch until the writer has drained.
        for gate in gates {
            gate.check()?;
        }
        // Attention, the writer, history snapshots and commit already
        // round on read. Only the diagnostic trace reads host F32 values.
        let validate = |name: &str, dst: &mut MlxBuffer| -> Result<()> {
            check_projection(name, dst.as_logical_slice()?)?;
            if trace.enabled() {
                for v in dst.as_logical_mut_slice::<f32>()? {
                    *v = bf(*v);
                }
            }
            Ok(())
        };
        self.row.projections(|name, _, dst| validate(name, dst))?;
        validate("attn_output.weight", &mut self.row.raw[2])?;
        if trace.enabled() {
            self.probabilities(w, trace)?;
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn writer(
        &self,
        o: &mut Ops<'_>,
        w: &Weights,
        batch: state::Batch,
        live: &[f32],
        ffn: bool,
        trace: &mut Trace,
        prior: Option<mlx_native::CommandEncoder>,
    ) -> Result<Vec<f32>> {
        let site = if ffn { "ffn" } else { "writer" };
        #[cfg(test)]
        if self.shape.width == TINY.width {
            let (taps, index) = if ffn {
                (w.taps("ffn_sconv.weight")?, 3)
            } else {
                (w.taps("attn_sconv.weight")?, 2)
            };
            let boundary = !ffn && w.physical() % 6 == 0;
            let mut writer = self.tiny_conv(index, taps, None)?;
            finite(site, &writer)?;
            trace.record(site, &writer);
            if !boundary {
                for (x, &incoming) in writer.iter_mut().zip(live) {
                    *x += incoming;
                    if ffn {
                        *x = bf(*x);
                    }
                }
            }
            return Ok(writer);
        }
        let mut e = match prior {
            Some(e) => e,
            None => o.device.command_encoder()?,
        };
        let data = self.encode_writer(o, w, batch, live, ffn, trace.enabled(), &mut e)?;
        e.commit_and_wait()?;
        if trace.enabled() {
            let conv = data
                .writer
                .as_ref()
                .unwrap_or(&data.result)
                .as_logical_slice::<f32>()?;
            finite(site, conv)?;
            trace.record(site, conv);
        }
        data.read()
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_writer(
        &self,
        o: &Ops<'_>,
        w: &Weights,
        batch: state::Batch,
        live: &[f32],
        ffn: bool,
        trace: bool,
        e: &mut mlx_native::CommandEncoder,
    ) -> Result<Writeback> {
        let (taps, index) = if ffn {
            (w.taps("ffn_sconv.weight")?, 3)
        } else {
            (w.taps("attn_sconv.weight")?, 2)
        };
        let boundary = !ffn && w.physical() % 6 == 0;
        let d = o.device;
        let r = &mut *o.registry.borrow_mut();
        let shape = [self.row.q.shape()[0], self.shape.width];
        let live = upload(d, DType::F32, &shape, live)?;
        let result = alloc(d, DType::F32, &shape)?;
        let save = (boundary || trace)
            .then(|| alloc(d, DType::F32, &shape))
            .transpose()?;
        let raw = &self.row.raw[index];
        let mut cache = self.cache();
        let finish = if boundary {
            state::Finish::Boundary {
                save: save.as_ref().context("missing boundary block")?,
            }
        } else if ffn {
            state::Finish::Ffn
        } else {
            state::Finish::Attention
        };
        batch.dispatch_writer(e, r, d, &cache, raw, taps, &live, finish, &result)?;
        // The ordinary finishes fuse the addition. Expose the unadded writer
        // via the same native boundary kernel and the same pre-commit history;
        // never subtract rounded outputs or feed the diagnostic back in.
        let writer = if let Some(save) = save.as_ref().filter(|_| !boundary) {
            let writer = alloc(d, DType::F32, &shape)?;
            if ffn {
                std::mem::swap(&mut cache.attention_history, &mut cache.ffn_history);
            }
            batch.dispatch_writer(
                e,
                r,
                d,
                &cache,
                raw,
                taps,
                &live,
                state::Finish::Boundary { save },
                &writer,
            )?;
            Some(writer)
        } else {
            None
        };
        if ffn {
            // Both writers must read the old rings. Commit only after the
            // writer barriers; the diagnostic cache above may have swapped
            // histories, so bind the original order here. This is still
            // provisional: serial and joint callers roll back the whole row
            // on any error, including a failed output check after this wait.
            batch.dispatch_commit(
                e,
                r,
                d,
                &self.cache(),
                &self.row.key,
                &self.row.value,
                self.row.raw.each_ref(),
                &[shape[0] as u32],
            )?;
        }

        Ok(Writeback {
            result,
            writer,
            _live: live,
            _save: save,
        })
    }
}

// All bindings stay alive until the whole writer wave completes.
pub(super) struct Writeback {
    result: MlxBuffer,
    writer: Option<MlxBuffer>,
    _live: MlxBuffer,
    _save: Option<MlxBuffer>,
}
impl Writeback {
    pub(super) fn read(self) -> Result<Vec<f32>> {
        floats(&self.result)
    }
}

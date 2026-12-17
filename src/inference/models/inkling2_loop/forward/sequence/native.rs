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
        serial: Option<Serial<'_>>,
    ) -> Result<(mlx_native::CommandEncoder, Option<Uploads>)> {
        let d = o.device;
        let mut registry = o.registry.borrow_mut();
        let r = &mut *registry;
        let mut e = d.command_encoder()?;
        let uploads = serial
            .map(|s| self.row.encode_inputs(d, r, &mut e, w, s.inputs))
            .transpose()?;
        self.encode_attention(d, r, &mut e, w, batch)?;
        Ok((e, uploads))
    }

    fn encode_attention(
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
        serial: Option<Serial<'_>>,
    ) -> Result<Option<Vec<f32>>> {
        #[cfg(test)]
        if self.shape.width == TINY.width {
            if let Some(Serial { inputs: xs, .. }) = serial {
                self.row.projections(|name, i, dst| {
                    project(o, w, name, xs.get(i).unwrap_or(&xs[0]), dst)
                })?;
            }
            self.tiny_attention(w, trace)?;
            if let Some(Serial { live, .. }) = serial {
                project(
                    o,
                    w,
                    "attn_output.weight",
                    self.row.gated.as_logical_slice()?,
                    &mut self.row.raw[2],
                )?;
                return self.writer(o, w, batch, live, false, trace, None).map(Some);
            }
            return Ok(None);
        }
        let d = o.device;
        let (mut e, _uploads) = self.encode_body(o, w, batch, serial)?;
        let mut registry = o.registry.borrow_mut();
        let r = &mut *registry;
        let row = &self.row;
        let residual = if let Some(Serial { live, .. }) = serial {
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
            Some(result)
        } else {
            e.commit_and_wait()?;
            None
        };
        if trace.enabled() {
            self.probabilities(w, trace)?;
        }
        Ok(residual)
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
        let (site, taps, index) = if ffn {
            ("ffn", w.taps("ffn_sconv.weight")?, 3)
        } else {
            ("writer", w.taps("attn_sconv.weight")?, 2)
        };
        let boundary = !ffn && w.physical() % 6 == 0;
        #[cfg(test)]
        if self.shape.width == TINY.width {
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
        let d = o.device;
        let r = &mut *o.registry.borrow_mut();
        let shape = [self.row.q.shape()[0], self.shape.width];
        let live = upload(d, DType::F32, &shape, live)?;
        let result = alloc(d, DType::F32, &shape)?;
        let save = (boundary || trace.enabled())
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
        let mut e = match prior {
            Some(e) => e,
            None => d.command_encoder()?,
        };
        batch.dispatch_writer(&mut e, r, d, &cache, raw, taps, &live, finish, &result)?;
        // The ordinary finishes fuse the addition. Expose the unadded writer
        // via the same native boundary kernel and the same pre-commit history;
        // never subtract rounded outputs or feed the diagnostic back in.
        let writer = if let Some(save) = save.as_ref().filter(|_| !boundary) {
            let writer = alloc(d, DType::F32, &shape)?;
            if ffn {
                std::mem::swap(&mut cache.attention_history, &mut cache.ffn_history);
            }
            batch.dispatch_writer(
                &mut e,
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
                &mut e,
                r,
                d,
                &self.cache(),
                &self.row.key,
                &self.row.value,
                self.row.raw.each_ref(),
                &[shape[0] as u32],
            )?;
        }
        e.commit_and_wait()?;
        if trace.enabled() {
            let conv = writer
                .as_ref()
                .unwrap_or(&result)
                .as_logical_slice::<f32>()?;
            finite(site, conv)?;
            trace.record(site, conv);
        }
        floats(&result)
    }
}

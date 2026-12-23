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
        let scratch_shape = (!self.row.wide)
            .then(|| batch.attention_scratch_shape())
            .flatten();
        if let Some(shape) = scratch_shape {
            if self.row.scratch.as_ref().is_none_or(|x| x.shape() != shape) {
                self.row.scratch = Some(alloc(d, DType::F32, &shape)?);
            }
        }
        let row = &self.row;
        let [kt, vt] = self.kv_taps(w)?;
        batch.dispatch_qkv(
            e,
            r,
            d,
            &row.q,
            &row.rel,
            w.get("attn_q_clip.scale")?,
            w.get("attn_rel_clip.scale")?,
            &row.query,
            &row.relative,
            &self.cache(),
            &row.raw[0],
            &row.raw[1],
            kt,
            vt,
            row.dynamic.as_ref().map(|[k, v]| (k, v)),
            &row.key,
            &row.value,
        )?;
        if row.wide {
            let history = wide::History {
                start: self.cursor.try_into()?,
                rows: row.q.shape()[0].try_into()?,
                capacity: self.capacity().try_into()?,
                global: u32::from(matches!(self.mode, state::Attention::Global { .. })),
            };
            let buffers = [
                &row.query,
                &row.relative,
                w.get("attn_rel_logits.weight")?,
                &row.sink,
                &row.gate,
                &self.keys,
                &self.values,
                &row.key,
                &row.value,
                &row.gated,
            ];
            wide::attention(e, r, d, history, &buffers)?;
            return Ok(());
        }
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
        data: &mut Writeback,
    ) -> Result<()> {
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
            self.writer(o, w, batch, data, false, trace, None)?;
            return self.check_gate(trace);
        }
        let (mut e, _uploads, gates) = match inputs {
            depth::Streams::Host(xs) => {
                let (cmd, uploads) = self.encode_body(o, w, batch, &xs)?;
                (cmd, Some(uploads), &[][..])
            }
            depth::Streams::Gated(gates, mut cmd) => {
                self.encode_gated(o, w, gates, &mut cmd, batch)?;
                (cmd, None, gates)
            }
        };
        self.encode_attention_output(batch, o, w, &mut e, gates)?;
        self.writer(o, w, batch, data, false, trace, Some(e))?;
        #[cfg(test)]
        if let Some((q, k, v)) = &_uploads {
            let inputs = [
                q,
                k.as_ref().unwrap_or(q),
                v.as_ref().unwrap_or(q),
                &self.row.gated,
            ];
            let outputs = [
                &self.row.q,
                &self.row.raw[0],
                &self.row.raw[1],
                &self.row.raw[2],
            ];
            for (i, name) in profile::DENSE.into_iter().enumerate() {
                if let Some(m) = w.matrix(name).filter(|m| m.audit.is_some()) {
                    profile_proof::audit(
                        m,
                        inputs[i].as_logical_slice()?,
                        &[0],
                        outputs[i].as_logical_slice()?,
                    )?;
                }
            }
        }
        self.check_attention_output(o, w, gates, trace)?;
        #[cfg(test)]
        if let Some((logical, matrix)) = &mut trace.imatrix {
            let (q, k, v) = _uploads
                .as_ref()
                .context("missing serial calibration inputs")?;
            matrix.attention(
                *logical,
                [
                    q.as_logical_slice()?,
                    k.as_ref().unwrap_or(q).as_logical_slice()?,
                    v.as_ref().unwrap_or(q).as_logical_slice()?,
                    self.row.gated.as_logical_slice()?,
                ],
            )?;
        }
        Ok(())
    }
    fn encode_gated(
        &mut self,
        o: &Ops<'_>,
        w: &Weights,
        gates: &[depth::Gate],
        cmd: &mut mlx_native::CommandEncoder,
        batch: state::Batch,
    ) -> Result<()> {
        let d = o.device;
        let mut registry = o.registry.borrow_mut();
        let streams = std::array::from_fn(|i| &gates.get(i).unwrap_or(&gates[0]).result);
        self.row.project_inputs(d, &mut registry, cmd, w, streams)?;
        self.encode_attention(d, &mut registry, cmd, w, batch)?;
        Ok(())
    }
    // A single shared scan pays for the dispatch only on longer prompts.
    fn device_attention_check(&self) -> bool {
        self.row.q.shape()[0] >= 28
    }
    fn project_output(
        &self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        e: &mut mlx_native::CommandEncoder,
        w: &Weights,
    ) -> Result<()> {
        let row = &self.row;
        let rows = row.gated.shape()[0];
        let gated = row
            .gated
            .with_shape(vec![rows, row.gated.element_count() / rows])?;
        w.project_output(e, r, d, &gated, &row.raw[2])?;
        Ok(())
    }

    fn encode_attention_output(
        &self,
        batch: state::Batch,
        o: &mut Ops<'_>,
        w: &Weights,
        e: &mut mlx_native::CommandEncoder,
        gates: &[depth::Gate],
    ) -> Result<()> {
        let d = o.device;
        let mut registry = o.registry.borrow_mut();
        let r = &mut *registry;
        let row = &self.row;
        self.project_output(d, r, e, w)?;
        // Each check ORs into one idle expert flag. Reset once, before the
        // submission, and never reuse the flag until the attention fence.
        let gate_check = gates.first().is_some_and(depth::Gate::device_check);
        let planes = self.device_attention_check();
        if gate_check || planes {
            let status = o.scratch.status()?;
            status.as_logical_mut_slice::<u32>()?[0] = 0;
            if gate_check {
                for gate in gates {
                    gate.encode_check(e, r, d, status)?;
                }
            }
            if planes {
                batch.dispatch_attention_check(
                    e,
                    r,
                    d,
                    state::AttentionPlanes {
                        q: &row.q,
                        gate: &row.gate,
                        rel: &row.rel,
                        sink: &row.sink,
                        k: &row.raw[0],
                        v: &row.raw[1],
                        dynamic: row.dynamic.as_ref().map(|[k, v]| (k, v)),
                        output: &row.raw[2],
                        gated: &row.gated,
                        query: &row.query,
                        key: &row.key,
                        value: &row.value,
                        relative: &row.relative,
                    },
                    status,
                )?;
            }
        }
        Ok(())
    }
    fn check_attention_output(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        gates: &[depth::Gate],
        trace: &mut Trace,
    ) -> Result<()> {
        // Diagnose faults in host order only after all writers have drained.
        let gate_check = gates.first().is_some_and(depth::Gate::device_check);
        let planes = self.device_attention_check();
        let failed =
            (planes || gate_check) && o.scratch.status()?.as_logical_slice::<u32>()?[0] != 0;
        if !gate_check || failed {
            for gate in gates {
                gate.check()?;
            }
        }
        if planes && !failed && !trace.enabled() {
            return Ok(());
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
        self.check_gate(trace)?;
        ensure!(!failed, "Inkling attention validation disagrees with host");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn paired_tile(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        ctl: &state::ordered::gate::Controller,
        blocks: &[MlxBuffer],
        message: Option<&MlxBuffer>,
        gates: &[depth::Gate],
        mixes: depth::Mixes<'_>,
        mut e: mlx_native::CommandEncoder,
        write: &mut Writeback,
        follow: &mut depth::Follow,
        experts: &mut moe::Scratch,
        has_time: &mut impl FnMut() -> bool,
        trace: &mut Trace,
    ) -> Result<bool> {
        let batch = self.visit_batch(w, write.live.as_logical_slice()?)?;
        self.encode_gated(o, w, gates, &mut e, batch)?;
        self.encode_attention_output(batch, o, w, &mut e, gates)?;
        #[cfg(test)]
        follow
            .residual
            .as_logical_mut_slice::<f32>()?
            .fill(f32::NAN);
        std::mem::swap(&mut write.result, &mut follow.residual);
        self.encode_writer(o, w, batch, write, false, false, &mut e)?;
        if !has_time() {
            e.commit_and_wait()?;
            self.check_attention_output(o, w, gates, trace)?;
            self.residual(w, batch, write.result.as_logical_slice()?, trace)?;
            return Ok(false);
        }
        std::mem::swap(&mut write.result, &mut follow.residual);
        follow.encode(&mut e, o, ctl, w, blocks, &write.live, message)?;
        // Keep attention and expert status in independent scratch until the fence.
        std::mem::swap(&mut o.scratch, experts);
        let encoded = moe::encode_visit(
            o,
            w,
            depth::Ffn::Gated(&follow.gate, e),
            &mut self.row.raw[3],
            trace.enabled(),
        );
        std::mem::swap(&mut o.scratch, experts);
        let (mut e, gate) = encoded?;
        // Preserve the attention boundary and recycle the existing output
        // plane. The FFN writer needs the residual as its incoming live row.
        let save = write.save.take();
        std::mem::swap(&mut write.live, &mut follow.residual);
        let encoded = self.encode_writer(o, w, batch, write, true, false, &mut e);
        std::mem::swap(&mut write.live, &mut follow.residual);
        // Keep both saves alive through the fence. Only the attention save
        // becomes a depth block; the FFN boundary copy is never a new block.
        let ffn_save = std::mem::replace(&mut write.save, save);
        encoded?;
        // Gate and attention checks own bit zero. Long paired visits also
        // validate active mix values and the residual in the same command.
        let scan = self.device_attention_check() && write.live.shape()[0] >= 60;
        if scan {
            mixes.encode_check(batch, &mut e, o, follow)?;
            batch.dispatch_prompt_check(
                &mut e,
                &mut o.registry.borrow_mut(),
                o.device,
                &write.result,
                &write.result,
                None,
                None,
                o.scratch.status()?,
            )?;
        }
        e.commit_and_wait()?;
        // Consume just bit one. Revisit failed values on the CPU in original
        // diagnostic order, including any simultaneous attention failure.
        write.spare.extend(ffn_save);
        let failed = if scan {
            let flags = &mut o.scratch.status()?.as_logical_mut_slice::<u32>()?[0];
            let mix_error = *flags & 2 != 0;
            *flags &= !2;
            mix_error
        } else {
            false
        };
        self.check_attention_output(o, w, gates, trace)?;
        #[cfg(test)]
        if scan {
            let host_error = finite("residual", follow.residual.as_logical_slice()?).is_err()
                || mixes.nonfinite_values(follow)?;
            assert_eq!(failed, host_error, "device and host prompt validation");
        }
        let verified = scan && !failed;
        if verified {
            follow.check_stats()?;
        } else {
            finite("residual", follow.residual.as_logical_slice()?)?;
            follow.check_mix()?;
        }
        moe::check_visit(experts, gate, w, trace, &self.row.raw[3])?;
        self.finish_planes(&mut write.result, &follow.residual, verified, trace)?;
        mixes.check(verified)?;
        ensure!(!failed, "Inkling prompt validation disagrees with host");
        Ok(true)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn writer(
        &self,
        o: &mut Ops<'_>,
        w: &Weights,
        batch: state::Batch,
        data: &mut Writeback,
        ffn: bool,
        trace: &mut Trace,
        prior: Option<mlx_native::CommandEncoder>,
    ) -> Result<()> {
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
                for (x, &incoming) in writer.iter_mut().zip(data.live.as_logical_slice::<f32>()?) {
                    *x += incoming;
                    if ffn {
                        *x = bf(*x);
                    }
                }
            }
            data.result
                .as_logical_mut_slice::<f32>()?
                .copy_from_slice(&writer);
            return Ok(());
        }
        let mut e = match prior {
            Some(e) => e,
            None => o.device.command_encoder()?,
        };
        let expose = trace.enabled() || (ffn && trace.ffn_writer.is_some());
        self.encode_writer(o, w, batch, data, ffn, expose, &mut e)?;
        e.commit_and_wait()?;
        if expose {
            let conv = data
                .writer
                .as_ref()
                .unwrap_or(&data.result)
                .as_logical_slice::<f32>()?;
            finite(site, conv)?;
            trace.record(site, conv);
            if ffn {
                if let Some(out) = &mut trace.ffn_writer {
                    out.extend_from_slice(conv);
                }
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_writer(
        &self,
        o: &Ops<'_>,
        w: &Weights,
        batch: state::Batch,
        data: &mut Writeback,
        ffn: bool,
        trace: bool,
        e: &mut mlx_native::CommandEncoder,
    ) -> Result<()> {
        let (taps, index) = if ffn {
            (w.taps("ffn_sconv.weight")?, 3)
        } else {
            (w.taps("attn_sconv.weight")?, 2)
        };
        let expose_ffn = ffn && self.steering.as_ref().is_some_and(steering::Site::writer);
        let boundary = expose_ffn || (!ffn && w.physical() % 6 == 0);
        let d = o.device;
        let r = &mut *o.registry.borrow_mut();
        let shape = [self.row.q.shape()[0], self.shape.width];
        let live = &data.live;
        data.save = if boundary || trace {
            Some(match data.spare.pop() {
                Some(plane) => plane,
                None => alloc(d, DType::F32, &shape)?,
            })
        } else {
            None
        };
        let raw = &self.row.raw[index];
        let mut cache = self.cache();
        if expose_ffn {
            // Boundary emits the convolved BF16 writer without adding live.
            // Select the FFN ring for that read only; commit uses original order.
            std::mem::swap(&mut cache.attention_history, &mut cache.ffn_history);
        }
        let finish = if boundary {
            state::Finish::Boundary {
                save: data.save.as_ref().context("missing boundary block")?,
            }
        } else if ffn {
            state::Finish::Ffn
        } else {
            state::Finish::Attention
        };
        batch.dispatch_writer(e, r, d, &cache, raw, taps, live, finish, &data.result)?;
        // The ordinary finishes fuse the addition. Expose the unadded writer
        // via the same native boundary kernel and the same pre-commit history;
        // never subtract rounded outputs or feed the diagnostic back in.
        data.writer = if let Some(save) = data.save.as_ref().filter(|_| !boundary) {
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
                live,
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

        Ok(())
    }
}

// Own both planes through the fence. A prompt reuses them across halves;
// serial and packed rows materialize a host result only at their boundary.
pub(in super::super) struct Writeback {
    pub(in super::super) live: MlxBuffer,
    pub(in super::super) result: MlxBuffer,
    writer: Option<MlxBuffer>,
    pub(in super::super) save: Option<MlxBuffer>,
    // Boundary planes of finished blocks, all of this tile's shape.
    pub(in super::super) spare: Vec<MlxBuffer>,
}
impl Writeback {
    pub(in super::super) fn new(d: &MlxDevice, live: MlxBuffer) -> Result<Self> {
        let result = alloc(d, DType::F32, live.shape())?;
        Ok(Self::into_plane(live, result))
    }
    pub(super) fn into_plane(live: MlxBuffer, result: MlxBuffer) -> Self {
        Self {
            live,
            result,
            writer: None,
            save: None,
            spare: Vec::new(),
        }
    }

    pub(in super::super) fn row(d: &MlxDevice, live: &[f32]) -> Result<Self> {
        Self::new(d, upload(d, DType::F32, &[1, live.len()], live)?)
    }
}

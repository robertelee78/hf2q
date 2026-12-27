use super::*;

const TALL: &str = "these projections cannot read so many rows at once";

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
}

impl Half<'_> {
    fn planes(&self) -> planes::Visit<'_> {
        planes::Visit {
            start: self.cursor,
            rows: self.row.q.shape()[0],
            global: matches!(self.mode, state::Attention::Global { .. }),
            cache: self.cache(),
        }
    }

    // Attention from projections stored as BF16.
    fn narrow_attention(
        &self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        e: &mut mlx_native::CommandEncoder,
        w: &Weights,
        status: &MlxBuffer,
    ) -> Result<()> {
        let row = &self.row;
        let of = planes::narrow;
        let [q, rel, sink, gate, gated] = [
            of(&row.q)?,
            of(&row.rel)?,
            of(&row.sink)?,
            of(&row.gate)?,
            of(&row.gated)?,
        ];
        let [k, v, ..] = row.raw()?;
        let dynamic = match &row.dynamic {
            Some([k, v]) => Some([of(k)?, of(v)?]),
            None => None,
        };
        let visit = self.planes();
        let inputs = planes::Inputs {
            q: &q,
            rel: &rel,
            k: &k,
            v: &v,
            dynamic: dynamic.as_ref().map(<[MlxBuffer; 2]>::each_ref),
            scales: [w.get("attn_q_clip.scale")?, w.get("attn_rel_clip.scale")?],
            taps: self.kv_taps(w)?,
            out: [&row.query, &row.relative, &row.key, &row.value],
        };
        visit.inputs(e, r, d, &inputs, status)?;
        let table = w.get("attn_rel_logits.weight")?;
        self.wide_attention(d, r, e, table, [&sink, &gate, &gated])
    }

    fn wide_attention(
        &self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        e: &mut mlx_native::CommandEncoder,
        table: &MlxBuffer,
        [sink, gate, gated]: [&MlxBuffer; 3],
    ) -> Result<()> {
        let row = &self.row;
        let history = wide::History {
            start: self.cursor.try_into()?,
            rows: row.q.shape()[0].try_into()?,
            capacity: self.capacity().try_into()?,
            skip: row.skip as u32,
        };
        let global = matches!(self.mode, state::Attention::Global { .. });
        let buffers = [
            &row.query,
            &row.relative,
            table,
            sink,
            gate,
            &self.keys,
            &self.values,
            &row.key,
            &row.value,
            gated,
        ];
        wide::attention(e, r, d, history, global, &buffers)
    }

    pub(super) fn encode_attention(
        &mut self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        e: &mut mlx_native::CommandEncoder,
        w: &Weights,
        batch: Option<state::Batch>,
        status: &MlxBuffer,
    ) -> Result<()> {
        if self.row.narrow {
            return self.narrow_attention(d, r, e, w, status);
        }
        let batch = batch.context(TALL)?;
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
            let table = w.get("attn_rel_logits.weight")?;
            let planes = [&row.sink, &row.gate, &row.gated];
            return self.wide_attention(d, r, e, table, planes);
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

    pub(super) fn encode_gated(
        &mut self,
        o: &mut Ops<'_>,
        w: &Weights,
        gates: &[depth::Gate],
        cmd: &mut mlx_native::CommandEncoder,
        batch: Option<state::Batch>,
    ) -> Result<()> {
        let d = o.device;
        let status = o.scratch.status();
        let mut registry = o.registry.borrow_mut();
        let streams = std::array::from_fn(|i| &gates.get(i).unwrap_or(&gates[0]).result);
        self.row.project_inputs(d, &mut registry, cmd, w, streams, status)?;
        self.encode_attention(d, &mut registry, cmd, w, batch, status)?;
        Ok(())
    }
    fn device_attention_check(&self) -> bool {
        self.row.device_check()
    }
    fn project_output(
        &self,
        d: &MlxDevice,
        r: &mut KernelRegistry,
        e: &mut mlx_native::CommandEncoder,
        w: &Weights,
        status: &MlxBuffer,
    ) -> Result<()> {
        let row = &self.row;
        let rows = row.gated.shape()[0];
        let gated = row
            .gated
            .with_shape(vec![rows, row.gated.element_count() / rows])?;
        let (mut gated, mut raw) = (gated, row.raw[2].clone());
        if row.narrow {
            (gated, raw) = (planes::narrow(&gated)?, planes::narrow(&raw)?);
        }
        if row.tiles && w.project_tile(e, r, d, OUTPUT, &gated, &raw, status)? {
            e.memory_barrier();
            return Ok(());
        }
        w.project_output(e, r, d, &gated, &row.raw[2])?;
        Ok(())
    }

    pub(super) fn encode_attention_output(
        &self,
        batch: Option<state::Batch>,
        o: &mut Ops<'_>,
        w: &Weights,
        e: &mut mlx_native::CommandEncoder,
        gates: &[depth::Gate],
    ) -> Result<()> {
        let d = o.device;
        let mut registry = o.registry.borrow_mut();
        let r = &mut *registry;
        self.project_output(d, r, e, w, o.scratch.status())?;
        let row = &self.row;
        // Each check ORs into the flag of the idle expert space, which the tile
        // cleared when it began.
        let gate_check = gates.first().is_some_and(depth::Gate::device_check);
        let planes = self.device_attention_check();
        if gate_check || planes {
            let status = o.scratch.status();
            if gate_check {
                for gate in gates {
                    gate.encode_check(e, r, d, status)?;
                }
            }
            if planes && !row.narrow {
                batch.context(TALL)?.dispatch_attention_check(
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
    pub(super) fn check_attention_output(
        &self,
        o: &mut Ops<'_>,
        gates: &[depth::Gate],
    ) -> Result<()> {
        // Diagnose faults in host order only after all writers have drained.
        let gate_check = gates.first().is_some_and(depth::Gate::device_check);
        let planes = self.device_attention_check();
        let failed =
            (planes || gate_check) && o.scratch.status().as_logical_slice::<u32>()?[0] != 0;
        if !gate_check || failed {
            for gate in gates {
                gate.check()?;
            }
        }
        if planes && !failed {
            return Ok(());
        }
        ensure!(!self.row.narrow, "nonfinite Inkling attention");
        // Attention, the writer, history snapshots and commit already
        // round on read.
        self.row.check_projections()?;
        self.check_gate()?;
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
        finish: impl FnOnce(&Ops<'_>, &mut mlx_native::CommandEncoder, &Writeback),
        flight: &mut flight::Flight,
        (index, trail, last): (usize, &MlxBuffer, bool),
    ) -> Result<bool> {
        let batch = self.visit_batch(&write.live)?;
        self.encode_gated(o, w, gates, &mut e, batch)?;
        self.encode_attention_output(batch, o, w, &mut e, gates)?;
        std::mem::swap(&mut write.result, &mut follow.residual);
        self.encode_writer(o, w, batch, write, false, &mut e)?;
        if !has_time() {
            // An error of a visit before this one must not hide behind a check.
            flight.finish(e)?;
            self.check_attention_output(o, gates)?;
            self.residual(w, batch, write.result.as_logical_slice()?)?;
            return Ok(false);
        }
        std::mem::swap(&mut write.result, &mut follow.residual);
        follow.encode(&mut e, o, ctl, w, blocks, &write.live, message)?;
        // Keep attention and expert status in independent scratch until the fence.
        std::mem::swap(&mut o.scratch, experts);
        let skip = self.row.skip;
        let encoded = moe::encode_tile(o, w, &follow.gate, &mut e, &mut self.row.raw[3], skip);
        std::mem::swap(&mut o.scratch, experts);
        encoded?;
        // Preserve the attention boundary and recycle the existing output
        // plane. The FFN writer needs the residual as its incoming live row.
        let save = write.save.take();
        std::mem::swap(&mut write.live, &mut follow.residual);
        let encoded = self.encode_writer(o, w, batch, write, true, &mut e);
        std::mem::swap(&mut write.live, &mut follow.residual);
        // Keep both saves alive through the fence. Only the attention save
        // becomes a depth block; the FFN boundary copy is never a new block.
        let ffn_save = std::mem::replace(&mut write.save, save);
        encoded?;
        // Gate and attention checks own bit zero. Long paired visits also
        // validate active mix values and the residual in the same command.
        let scan = self.device_attention_check() && write.live.shape()[0] >= 60;
        let wide = self.row.wide;
        if scan && !wide {
            mixes.encode_check(batch.context(TALL)?, &mut e, o, follow)?;
        }
        // The wide blends test what they write and what they read, so they find
        // a bad residual of this visit and a bad output of the one before.
        // The writer kernel for BF16 planes tests its own.
        if scan && (last || !wide) && !self.row.narrow {
            batch.context(TALL)?.dispatch_prompt_check(
                &mut e,
                &mut o.registry.borrow_mut(),
                o.device,
                &write.result,
                &write.result,
                None,
                None,
                o.scratch.status(),
            )?;
        }
        finish(o, &mut e, write);
        if scan && wide {
            // The GPU has all checks of this visit, so the next can follow
            // without a wait. The tile reads the flags when it lands.
            let row = write.live.shape()[0] - 5;
            let registry = &mut o.registry.borrow_mut();
            let width = trail.element_count() - RING;
            let writers = trail.slice_view((RING * 2) as u64, width);
            let raw = self.row.raw()?;
            wide::trail(&mut e, registry, o.device, row, raw.each_ref(), &writers)?;
            if write.live.shape()[0] > self.capacity() {
                let row = write.live.shape()[0] - 1 - WINDOW;
                let ring = [&self.row.key, &self.row.value];
                wide::ring(&mut e, registry, o.device, row, ring, trail)?;
            }
            write.spare.extend(ffn_save);
            flight.send(e, index)?;
            return Ok(true);
        }
        e.commit_and_wait()?;
        // Consume just bit one. Revisit failed values on the CPU in original
        // diagnostic order, including any simultaneous attention failure.
        write.spare.extend(ffn_save);
        let failed = if scan {
            let flags = &mut o.scratch.status().as_logical_mut_slice::<u32>()?[0];
            let mix_error = *flags & 2 != 0;
            *flags &= !2;
            mix_error
        } else {
            false
        };
        self.check_attention_output(o, gates)?;
        let verified = scan && !failed;
        if verified {
            follow.check_stats()?;
        } else {
            finite("residual", follow.residual.as_logical_slice()?)?;
            follow.check_mix()?;
        }
        moe::check_tile(experts, &follow.gate, w)?;
        self.finish_planes(&write.result, verified)?;
        mixes.check(verified)?;
        ensure!(!failed, "Inkling prompt validation disagrees with host");
        Ok(true)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_writer(
        &self,
        o: &mut Ops<'_>,
        w: &Weights,
        batch: Option<state::Batch>,
        data: &mut Writeback,
        ffn: bool,
        e: &mut mlx_native::CommandEncoder,
    ) -> Result<()> {
        let (taps, index) = if ffn {
            (w.taps("ffn_sconv.weight")?, 3)
        } else {
            (w.taps("attn_sconv.weight")?, 2)
        };
        let expose_ffn = ffn && self.steering.as_ref().is_some_and(|site| site.writer());
        let boundary = expose_ffn || (!ffn && w.physical() % 6 == 0);
        let d = o.device;
        let status = o.scratch.status();
        let r = &mut *o.registry.borrow_mut();
        let shape = [self.row.q.shape()[0], WIDTH];
        // An exposed writer of the experts leaves a plane that is no block.
        data.spare.extend(data.save.take());
        data.save = if boundary {
            Some(match data.spare.pop() {
                Some(plane) => plane,
                None => data.boundary(d, shape[0])?,
            })
        } else {
            None
        };
        let live = &data.live;
        let raws = self.row.raw()?;
        let raw = &raws[index];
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
        let result = &data.result;
        if self.row.narrow {
            let visit = planes::Visit {
                cache,
                ..self.planes()
            };
            visit.writer(e, r, d, raw, taps, live, finish, result, status)?;
        } else {
            let batch = batch.context(TALL)?;
            batch.dispatch_writer(e, r, d, &cache, raw, taps, live, finish, result)?;
        }
        if ffn && self.row.narrow {
            let kv = [&self.row.key, &self.row.value];
            let visit = self.planes();
            // The first of them may need what the ring still holds.
            let (slot, borders) = self.borders;
            for border in borders {
                border.encode(e, r, d, slot, &visit, kv, raws.each_ref())?;
            }
            visit.commit(e, r, d, kv, raws.each_ref())?;
        } else if ffn {
            // Both writers must read the old rings. Commit only after the
            // writer barriers; the diagnostic cache above may have swapped
            // histories, so bind the original order here. This is still
            // provisional: the tile rolls back all its rows
            // on any error, including a failed output check after this wait.
            batch.context(TALL)?.dispatch_commit(
                e,
                r,
                d,
                &self.cache(),
                &self.row.key,
                &self.row.value,
                raws.each_ref(),
                &[shape[0] as u32],
            )?;
        }
        if ffn {
            if let Some(site) = &self.steering {
                site.encode_tile(e, &data.result, live, status);
            }
        }

        Ok(())
    }
}

// Own both planes through the fence. A prompt reuses them across halves;
// serial and packed rows materialize a host result only at their boundary.
pub(in super::super) struct Writeback {
    pub(in super::super) live: MlxBuffer,
    pub(in super::super) result: MlxBuffer,
    pub(in super::super) save: Option<MlxBuffer>,
    // Boundary planes of finished blocks, all of this tile's shape.
    pub(in super::super) spare: Vec<MlxBuffer>,
    /// Every plane above at its full number of rows, wherever it is now.
    whole: Vec<MlxBuffer>,
}
impl Writeback {
    pub(in super::super) fn new(d: &MlxDevice, live: MlxBuffer) -> Result<Self> {
        let result = alloc(d, DType::F32, live.shape())?;
        Ok(Self {
            whole: vec![live.clone(), result.clone()],
            live,
            result,
            save: None,
            spare: Vec::new(),
        })
    }

    fn boundary(&mut self, d: &MlxDevice, rows: usize) -> Result<MlxBuffer> {
        let whole = alloc(d, DType::F32, self.whole[0].shape())?;
        self.whole.push(whole.clone());
        front(&whole, rows)
    }

    /// Use the front of the planes for a new tile of `rows` rows. Nothing of
    /// the last one may still be needed.
    pub(in super::super) fn fit(&mut self, rows: usize) -> Result<()> {
        let mut planes = self.whole.iter().map(|whole| front(whole, rows));
        self.live = planes.next().context("missing Inkling live plane")??;
        self.result = planes.next().context("missing Inkling result plane")??;
        self.save = None;
        self.spare = planes.collect::<Result<_>>()?;
        Ok(())
    }
}

fn front(whole: &MlxBuffer, rows: usize) -> Result<MlxBuffer> {
    Ok(whole
        .slice_view(0, rows * WIDTH)
        .with_shape(vec![rows, WIDTH])?)
}

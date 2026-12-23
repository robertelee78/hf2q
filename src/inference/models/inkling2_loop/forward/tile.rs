//! Layer-major prompt quanta. All rows of one visit share a causal
//! attention dispatch, but retain their own depth stack and loop messages.
//! The scheduler can yield or cancel after either half of every visit.
use super::*;

pub(super) struct Tile {
    span: cache::span::Span,
    // Live is the incoming depth plane at attention, then its residual at FFN.
    write: sequence::native::Writeback,
    blocks: Vec<MlxBuffer>,
    bank: Vec<MlxBuffer>,
    taps: Vec<Vec<f32>>,
    logical: usize,
    emit: bool,
    ffn: bool,
    planes: [sequence::Row; 2],
    scratch: moe::Scratch,
    gates: depth::Gates,
    follow: Option<depth::Follow>,
}

fn last_row(plane: &MlxBuffer) -> Result<Vec<f32>> {
    let values = plane.as_logical_slice::<f32>()?;
    Ok(values[values.len() - WIDTH..].to_vec())
}

impl Target<'_> {
    // Largest full tile supported by both grouped expert projections.
    pub(crate) const PREFILL_ROWS: usize = 128;

    // Bound both split scratch and causal work per visit. Count all 1024-key
    // blocks even when the one-row reduction wraps them onto 64 partitions.
    pub(super) const PREFILL_PARTITIONS: usize = 1024;

    fn tile_width(&self, available: usize) -> usize {
        let blocks = self.cursor / 1024 + 1;
        available
            .min(Self::PREFILL_ROWS)
            .min(Self::PREFILL_PARTITIONS / blocks)
            .min(1024 - self.cursor % 1024)
    }

    pub(crate) fn begin_prefill(&mut self, remaining: &[u32], final_span: bool) -> Result<()> {
        ensure!(
            !remaining.is_empty() && remaining.len() <= self.capacity - self.cursor,
            "invalid Inkling prompt extent"
        );
        let n = self.tile_width(remaining.len());
        let emit = final_span && n == remaining.len();
        if n == 1 {
            return self.begin_row(remaining[0], emit);
        }
        self.state.check(&self.slots, self.cursor)?;
        let ids = &remaining[..n];
        ensure!(
            self.valid == VOCAB && ids.iter().all(|&id| (id as usize) < self.valid),
            "invalid Inkling prompt token"
        );
        let d = self.ops.device;
        let mut live = alloc(d, DType::F32, &[n, WIDTH])?;
        for (&id, row) in ids
            .iter()
            .zip(live.as_mut_slice::<f32>()?.chunks_exact_mut(WIDTH))
        {
            row.copy_from_slice(&self.embedding(id as usize)?);
        }
        self.begin_tile(live, ids.iter().copied().map(InputKey::Text), emit)
    }

    // The projection replaces embedding lookup only. Keep the causal grid,
    // journal and stage boundaries identical to text, and leave the head to END.
    pub(crate) fn begin_image_prefill(&mut self, remaining: &[f32]) -> Result<()> {
        use sha2::{Digest, Sha256};
        let rows = remaining.len() / WIDTH;
        ensure!(
            rows > 0 && rows * WIDTH == remaining.len() && rows <= self.capacity - self.cursor,
            "invalid Inkling projected span"
        );
        let n = self.tile_width(rows);
        let values = &remaining[..n * WIDTH];
        if n == 1 {
            return self.begin_image_row(values, false);
        }
        self.state.check(&self.slots, self.cursor)?;
        ensure!(
            values
                .iter()
                .all(|x| x.is_finite() && x.to_bits() & 0xffff == 0),
            "expected projected Inkling BF16 rows"
        );
        let mut live = alloc(self.ops.device, DType::F32, &[n, WIDTH])?;
        live.as_mut_slice::<f32>()?.copy_from_slice(values);
        let keys = values
            .chunks_exact(WIDTH)
            .map(|row| InputKey::Image(Sha256::digest(bytemuck::cast_slice(row)).into()));
        self.begin_tile(live, keys, false)
    }

    fn begin_tile(
        &mut self,
        live: MlxBuffer,
        keys: impl ExactSizeIterator<Item = InputKey> + DoubleEndedIterator,
        emit: bool,
    ) -> Result<()> {
        let d = self.ops.device;
        let n = keys.len();
        let write = sequence::native::Writeback::new(d, live)?;
        let gates = depth::Gates::new(d, n)?;

        let planes = [
            sequence::Row::tile(d, n, false)?,
            sequence::Row::tile(d, n, true)?,
        ];
        let scratch = moe::Scratch::allocate(d, n)?;
        let span = cache::span::Span::begin(self, keys)?;
        self.tile = Some(Box::new(Tile {
            span,
            write,
            blocks: Vec::with_capacity(4),
            bank: Vec::new(),
            taps: Vec::new(),
            logical: 0,
            emit,
            ffn: false,
            planes,
            scratch,
            gates,
            follow: None,
        }));
        Ok(())
    }
}

impl Tile {
    pub(super) fn cancel(self, t: &mut Target<'_>) -> Result<()> {
        self.span.abort(t)
    }

    pub(super) fn resume(
        mut self: Box<Self>,
        t: &mut Target<'_>,
        budget: usize,
        has_time: impl FnMut() -> bool,
    ) -> Result<Slice> {
        let result =
            mlx_native::metal::objc::rc::autoreleasepool(|| self.evaluate(t, budget, has_time));
        match result {
            Ok(slice) => {
                if slice.result.is_ready() {
                    self.span.publish(t);
                } else {
                    t.tile = Some(self);
                }
                Ok(slice)
            }
            Err(error) => {
                self.span
                    .abort(t)
                    .with_context(|| format!("prompt rollback after {error:#}"))?;
                Err(error)
            }
        }
    }

    fn evaluate(
        &mut self,
        t: &mut Target<'_>,
        budget: usize,
        mut has_time: impl FnMut() -> bool,
    ) -> Result<Slice> {
        let plan = VisitPlan::reference().0;
        let mut stages = 0;
        let mut trace = Trace::default();
        let ctl = t.bank.depth.as_ref().context("missing prompt controller")?;
        while stages < budget && has_time() {
            let logical = self.logical;
            stages += 1;
            if logical == plan.len() {
                let blocks = self
                    .blocks
                    .iter()
                    .map(last_row)
                    .collect::<Result<Vec<_>>>()?;
                self.taps.push(depth::terminal(
                    &mut t.ops,
                    &t.bank.shared,
                    &last_row(&self.write.live)?,
                    &blocks,
                )?);
                let captures = std::mem::take(&mut self.taps)
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("missing prompt captures"))?;
                return Ok(Slice {
                    stages,
                    result: Poll::Ready(Some(t.head(captures, &mut trace)?)),
                });
            }
            let v = plan[logical];
            let w = &t.bank.layers[v.physical as usize];
            let slot = &mut t.slots[v.cache_slot as usize];
            let plane = &mut self.planes[usize::from(v.global)];
            if !self.ffn {
                ensure!(slot.matches(v, t.cursor), "wrong prompt visit owner");
                if v.physical == 6 && v.pass > 1 {
                    self.bank = restart(&mut self.blocks, &mut self.write.live)?;
                }
                if self.emit && TAPS.contains(&(logical as u32)) {
                    self.taps.push(last_row(&self.write.live)?);
                }
            }
            let pair = !self.ffn && stages < budget;
            let message = (pair && v.pass > 1)
                .then(|| self.gates.ffn_message())
                .transpose()?;
            let (paths, cmd, mixes) = self.gates.encode(
                &t.ops,
                ctl,
                w,
                v,
                &self.blocks,
                &self.write.live,
                &self.bank,
                self.ffn,
            )?;
            // A partially written plane must not pass validation by retaining
            // finite values from the previous visit.
            #[cfg(test)]
            self.write
                .result
                .as_logical_mut_slice::<f32>()?
                .fill(f32::NAN);
            let mut joined = false;
            if pair {
                // A one-credit FIFO turn needs no second controller workspace.
                let follow = match &mut self.follow {
                    Some(f) => f,
                    None => self.follow.insert(depth::Follow::new(
                        t.ops.device,
                        self.write.live.shape()[0],
                    )?),
                };
                joined = slot
                    .with_tile(plane, |slot| {
                        slot.paired_tile(
                            &mut t.ops,
                            w,
                            ctl,
                            &self.blocks,
                            message.as_ref(),
                            paths,
                            mixes,
                            cmd,
                            &mut self.write,
                            follow,
                            &mut self.scratch,
                            &mut has_time,
                            &mut trace,
                        )
                    })
                    .with_context(|| format!("prompt visit {logical} {v:?} FFN"))?;
                stages += usize::from(joined);
            } else if self.ffn {
                let x = depth::Ffn::Gated(&paths[0], cmd);
                std::mem::swap(&mut self.scratch, &mut t.ops.scratch);
                let result = slot.with_tile(plane, |slot| {
                    slot.experts(&mut t.ops, w, &mut self.write, x, &mut trace)
                });
                std::mem::swap(&mut self.scratch, &mut t.ops.scratch);
                result.with_context(|| format!("prompt visit {logical} {v:?} FFN"))?
            } else {
                let inputs = depth::Streams::Gated(paths, cmd);
                slot.with_tile(plane, |slot| {
                    slot.attend(&mut t.ops, w, inputs, &mut self.write, &mut trace)
                })
                .with_context(|| format!("prompt visit {logical} {v:?}"))?
            };
            if !joined {
                mixes.check(false)?;
            }
            if !self.ffn && v.physical % 6 == 0 {
                self.blocks
                    .push(self.write.save.take().context("missing prompt boundary")?);
            }
            if self.ffn || joined {
                self.span
                    .record(v.cache_slot as usize, &mut t.state, plane)?;
                self.logical += 1;
                if self.logical == plan.len() && !self.emit {
                    return Ok(Slice {
                        stages,
                        result: Poll::Ready(None),
                    });
                }
            }
            // The span owns rollback. Advance only after the fence and every
            // check; a yield resumes on the new live plane, even mid-visit.
            std::mem::swap(&mut self.write.live, &mut self.write.result);
            self.ffn = !self.ffn && !joined;
        }
        Ok(Slice {
            stages,
            result: Poll::Pending,
        })
    }
}

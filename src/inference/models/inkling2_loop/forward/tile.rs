//! Layer-major text prompt quanta. All rows of one visit share a causal
//! attention dispatch, but retain their own depth stack and loop messages.
//! The scheduler can yield or cancel after either half of every visit.
use super::*;

pub(super) struct Tile {
    span: cache::span::Span,
    // Live is the incoming depth plane at attention, then its residual at FFN.
    live: MlxBuffer,
    blocks: Vec<MlxBuffer>,
    bank: Vec<MlxBuffer>,
    taps: Vec<Vec<f32>>,
    logical: usize,
    emit: bool,
    ffn: bool,
    planes: [sequence::Row; 2],
    scratch: moe::Scratch,
    gates: depth::Gates,
}

fn last_row(plane: &MlxBuffer) -> Result<Vec<f32>> {
    let values = plane.as_logical_slice::<f32>()?;
    Ok(values[values.len() - WIDTH..].to_vec())
}

impl Target<'_> {
    // Largest full tile supported by both grouped expert projections.
    pub(crate) const PREFILL_ROWS: usize = 128;

    // A global native split owns 1024 keys. Keep every row on exactly
    // its one-row reduction tree, including the first split at key 1025.
    fn tile_width(&self, available: usize) -> usize {
        let block = self.cursor / 1024;
        let limit = if block == 0 {
            Self::PREFILL_ROWS
        } else {
            (64 / (block + 1)).max(1)
        };
        available.min(limit).min(1024 - self.cursor % 1024)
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
        let gates = depth::Gates::new(d, n)?;
        let planes = [
            sequence::Row::tile(d, n, false)?,
            sequence::Row::tile(d, n, true)?,
        ];
        let scratch = moe::Scratch::allocate(d, n)?;
        let span = cache::span::Span::begin(self, ids)?;
        self.tile = Some(Box::new(Tile {
            span,
            live,
            blocks: Vec::with_capacity(4),
            bank: Vec::new(),
            taps: Vec::new(),
            logical: 0,
            emit,
            ffn: false,
            planes,
            scratch,
            gates,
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
        until: Instant,
    ) -> Result<Slice> {
        let result =
            mlx_native::metal::objc::rc::autoreleasepool(|| self.evaluate(t, budget, until));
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

    fn evaluate(&mut self, t: &mut Target<'_>, budget: usize, until: Instant) -> Result<Slice> {
        let plan = VisitPlan::reference().0;
        let mut stages = 0;
        let mut trace = Trace::default();
        let ctl = t.bank.depth.as_ref().context("missing prompt controller")?;
        while stages < budget && Instant::now() < until {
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
                    &last_row(&self.live)?,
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
                    self.bank = restart(&mut self.blocks, &mut self.live)?;
                }
                if self.emit && TAPS.contains(&(logical as u32)) {
                    self.taps.push(last_row(&self.live)?);
                }
            }
            let (paths, cmd) = self.gates.encode(
                &t.ops,
                ctl,
                w,
                v,
                &self.blocks,
                &self.live,
                &self.bank,
                self.ffn,
            )?;
            let live = self.live.as_logical_slice::<f32>()?;
            let result = if self.ffn {
                let x = depth::Ffn::Gated(&paths[0], cmd);
                std::mem::swap(&mut self.scratch, &mut t.ops.scratch);
                let result = slot.with_tile(plane, |slot| {
                    slot.experts(&mut t.ops, w, live, x, &mut trace)
                });
                std::mem::swap(&mut self.scratch, &mut t.ops.scratch);
                result.with_context(|| format!("prompt visit {logical} {v:?} FFN"))?
            } else {
                let inputs = depth::Streams::Gated(paths, cmd);
                slot.with_tile(plane, |slot| {
                    slot.attend(&mut t.ops, w, inputs, live, &mut trace)
                })
                .with_context(|| format!("prompt visit {logical} {v:?}"))?
            };
            self.gates.check(v, self.ffn)?;
            if self.ffn {
                self.span
                    .record(v.cache_slot as usize, &mut t.state, plane)?;
                self.logical += 1;
                if self.logical == plan.len() && !self.emit {
                    return Ok(Slice {
                        stages,
                        result: Poll::Ready(None),
                    });
                }
            } else if v.physical % 6 == 0 {
                let next = alloc(t.ops.device, DType::F32, self.live.shape())?;
                self.blocks.push(std::mem::replace(&mut self.live, next));
            }
            self.live.as_mut_slice::<f32>()?.copy_from_slice(&result);
            self.ffn = !self.ffn;
        }
        Ok(Slice {
            stages,
            result: Poll::Pending,
        })
    }
}

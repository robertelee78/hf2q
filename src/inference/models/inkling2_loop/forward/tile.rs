//! Layer-major text prompt quanta. All rows of one visit share a causal
//! attention dispatch, but retain their own depth stack and loop messages.
//! The scheduler can yield or cancel after either half of every visit.
use super::*;

pub(super) struct Tile {
    span: cache::span::Span,
    rows: Vec<Pending>,
    planes: [sequence::Row; 2],
    scratch: moe::Scratch,
    gates: depth::Gates,
    messages: Option<Vec<Vec<f32>>>,
    residual: Option<Vec<f32>>,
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
        let rows = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                Ok(Pending::new(
                    InputKey::Text(id),
                    self.embedding(id as usize)?,
                    emit && i + 1 == n,
                ))
            })
            .collect::<Result<_>>()?;
        let d = self.ops.device;
        let planes = [
            sequence::Row::tile(d, n, false)?,
            sequence::Row::tile(d, n, true)?,
        ];
        let scratch = moe::Scratch::allocate(d, n)?;
        let span = cache::span::Span::begin(self, ids)?;
        self.tile = Some(Box::new(Tile {
            span,
            rows,
            planes,
            scratch,
            gates: depth::Gates::default(),
            messages: None,
            residual: None,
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
        while stages < budget && Instant::now() < until {
            let logical = self.rows[0].logical;
            stages += 1;
            if logical == plan.len() {
                let last = self.rows.last_mut().unwrap();
                last.taps.push(depth::terminal(
                    &mut t.ops,
                    &t.bank.shared,
                    &last.live,
                    &last.blocks,
                )?);
                let captures = std::mem::take(&mut last.taps)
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
            if let Some(residual) = self.residual.take() {
                let x = depth::tile_ffn(
                    &mut t.ops,
                    &mut self.gates,
                    t.bank.depth.as_ref().context("missing prompt controller")?,
                    w,
                    &residual,
                    &self.rows,
                    self.messages.take().as_deref(),
                )?;
                std::mem::swap(&mut self.scratch, &mut t.ops.scratch);
                let result = slot.with_tile(plane, |slot| {
                    slot.experts(&mut t.ops, w, &residual, &x, &mut trace)
                });
                std::mem::swap(&mut self.scratch, &mut t.ops.scratch);
                let result = result.with_context(|| format!("prompt visit {logical} {v:?} FFN"))?;
                self.span
                    .record(v.cache_slot as usize, &mut t.state, plane)?;
                for (p, y) in self.rows.iter_mut().zip(result.chunks_exact(WIDTH)) {
                    p.live.clear();
                    p.live.extend_from_slice(y);
                    p.logical += 1;
                }
                if logical + 1 == plan.len() && !self.rows.last().unwrap().emit {
                    return Ok(Slice {
                        stages,
                        result: Poll::Ready(None),
                    });
                }
            } else {
                ensure!(slot.matches(v, t.cursor), "wrong prompt visit owner");
                let (live, inputs, messages) = depth::tile_attention(
                    &mut t.ops,
                    &mut self.gates,
                    t.bank.depth.as_ref().context("missing prompt controller")?,
                    w,
                    v,
                    &mut self.rows,
                    &mut trace,
                )?;
                self.messages = messages;
                self.residual = Some(
                    slot.with_tile(plane, |slot| {
                        slot.attend(&mut t.ops, w, &inputs, &live, &mut trace)
                    })
                    .with_context(|| format!("prompt visit {logical} {v:?}"))?,
                );
            }
        }
        Ok(Slice {
            stages,
            result: Poll::Pending,
        })
    }
}

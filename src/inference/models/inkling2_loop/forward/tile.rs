//! Layer-major prompt quanta. All rows of one visit share a causal
//! attention dispatch, but retain their own depth stack and loop messages.
//! The scheduler can yield or cancel after either half of every visit.
use super::*;

pub(super) struct Tile {
    span: cache::span::Span,
    space: Box<Space>,
    blocks: Vec<MlxBuffer>,
    bank: Vec<MlxBuffer>,
    logical: usize,
    emit: bool,
    ffn: bool,
    conditioned: bool,
}

/// The buffers of a tile, kept for the next tile of the same prompt.
/// Allocating them zeroes hundreds of megabytes at the full width.
pub(super) struct Space {
    // Live is the incoming depth plane at attention, then its residual at FFN.
    write: sequence::native::Writeback,
    planes: [sequence::Row; 2],
    scratch: moe::Scratch,
    gates: depth::Gates,
    follow: Option<depth::Follow>,
    /// By cache slot, what one row of each visit left in the histories.
    trail: MlxBuffer,
    saved: Vec<u16>,
}

/// What one row leaves: its key and value for the ring, then the raw key,
/// value and both writers.
const TRAIL: usize = sequence::RING + 2 * (1024 + WIDTH);

impl Space {
    fn new(d: &MlxDevice, n: usize, reading: Reading, slots: usize) -> Result<Self> {
        Ok(Self {
            write: sequence::native::Writeback::new(d, alloc(d, DType::F32, &[n, WIDTH])?)?,
            planes: [
                sequence::Row::tile(d, n, false, reading)?,
                sequence::Row::tile(d, n, true, reading)?,
            ],
            scratch: moe::Scratch::allocate(d, n, reading == Reading::Tiles)?,
            gates: depth::Gates::new(d, n, reading != Reading::Narrow)?,
            follow: None,
            trail: alloc(d, DType::BF16, &[slots, TRAIL])?,
            saved: Vec::new(),
        })
    }
}

fn last_row(plane: &MlxBuffer) -> Result<Vec<f32>> {
    let values = plane.as_logical_slice::<f32>()?;
    Ok(values[values.len() - WIDTH..].to_vec())
}

impl Target<'_> {
    // Largest full tile supported by both grouped expert projections.
    pub(crate) const PREFILL_ROWS: usize = 128;

    /// Tiles for the wide kernels, best first; admission takes the first that
    /// fits. The first is only for a conversation that nobody waits for.
    pub(super) const WIDE_ROWS: [usize; 5] = [2048, 1024, 512, 256, Self::PREFILL_ROWS];
    /// The most rows of a tile while other conversations are at work: they
    /// wait for whole visits.
    pub(super) const SHARED_ROWS: usize = 1024;

    /// The most prompt tokens of a tile while other conversations are at work.
    /// Positions are saved at multiples of it.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.prompt_rows
    }

    // Bound both split scratch and causal work per visit. Count all 1024-key
    // blocks even when the one-row reduction wraps them onto 64 partitions.
    pub(super) const PREFILL_PARTITIONS: usize = 1024;

    fn tile_width(&self, available: usize) -> usize {
        if self.reading != Reading::Narrow {
            return available.min(self.tile_rows);
        }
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
        self.tile_rows = self.prompt_rows;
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
        let mut space = self.space(n)?;
        let live = space.write.live.as_logical_mut_slice::<f32>()?;
        for (&id, row) in ids.iter().zip(live.chunks_exact_mut(WIDTH)) {
            row.copy_from_slice(&self.embedding(id as usize)?);
        }
        self.begin_tile(space, ids.iter().copied().map(InputKey::Text), emit)
    }

    // The projection replaces embedding lookup only. Keep the causal grid,
    // journal and stage boundaries identical to text, and leave the head to END.
    // `span` names the rows; `remaining` are those from the cursor on.
    pub(crate) fn begin_image_prefill(
        &mut self,
        span: &cache::recovery::ImageSpan,
        remaining: &[f32],
    ) -> Result<()> {
        let rows = remaining.len() / WIDTH;
        ensure!(
            rows > 0
                && rows * WIDTH == remaining.len()
                && rows <= self.capacity - self.cursor
                && self.cursor + rows == span.start + span.tokens,
            "invalid Inkling projected span"
        );
        let n = self.tile_width(rows);
        let first = self.cursor - span.start;
        let values = &remaining[..n * WIDTH];
        if n == 1 {
            return self.begin_image_row(span.key(first), values, false);
        }
        self.state.check(&self.slots, self.cursor)?;
        ensure!(
            values
                .iter()
                .all(|x| x.is_finite() && x.to_bits() & 0xffff == 0),
            "expected projected Inkling BF16 rows"
        );
        let mut space = self.space(n)?;
        space
            .write
            .live
            .as_logical_mut_slice::<f32>()?
            .copy_from_slice(values);
        let keys = (first..first + n).map(|row| InputKey::Image(span.key(row)));
        self.begin_tile(space, keys, false)
    }

    /// Whether the tile under way is one that others must not wait for.
    pub(crate) fn reads_alone(&self) -> bool {
        let tile = self.tile.as_ref();
        tile.is_some_and(|tile| tile.space.write.live.shape()[0] > self.prompt_rows)
    }

    fn space(&mut self, n: usize) -> Result<Box<Space>> {
        let kept = self.space.take();
        match kept.filter(|space| space.write.live.shape()[0] == n) {
            Some(space) => Ok(space),
            None => Ok(Box::new(Space::new(
                self.ops.device,
                n,
                self.reading,
                self.slots.len(),
            )?)),
        }
    }

    fn begin_tile(
        &mut self,
        mut space: Box<Space>,
        keys: impl ExactSizeIterator<Item = InputKey> + DoubleEndedIterator,
        emit: bool,
    ) -> Result<()> {
        // A tile that failed can have left its flag.
        self.ops.scratch.status().as_mut_slice::<u32>()?[0] = 0;
        let saved = std::mem::take(&mut space.saved);
        let span = cache::span::Span::begin(self, keys, saved)?;
        self.tile = Some(Box::new(Tile {
            span,
            space,
            blocks: Vec::with_capacity(4),
            bank: Vec::new(),
            logical: 0,
            emit,
            ffn: false,
            conditioned: false,
        }));
        Ok(())
    }
}

impl Tile {
    pub(super) fn cancel(self, t: &mut Target<'_>) -> Result<()> {
        self.span.abort(t)?;
        t.rewind_drafts();
        // Its last visit may have left a flag for rows that are gone now.
        draft::cache::clear_tile(t)
    }

    pub(super) fn resume(
        mut self: Box<Self>,
        t: &mut Target<'_>,
        budget: usize,
        has_time: impl FnMut() -> bool,
    ) -> Result<Slice> {
        let result = mlx_native::metal::objc::rc::autoreleasepool(|| {
            let mut flight = flight::Flight::default();
            let result = self.evaluate(t, budget, has_time, &mut flight);
            // An error of the GPU ends the worker, so it goes before any other.
            result.map_err(|error| flight.settle().err().unwrap_or(error))
        });
        match result {
            Ok(slice) => {
                if slice.result.is_ready() {
                    if let Err(error) = draft::cache::check_tile(t) {
                        t.disable_drafts(&error);
                    }
                    let mut space = self.space;
                    space.saved = self.span.publish(t);
                    if !self.emit {
                        space.write.spare.extend(self.blocks);
                        space.write.spare.extend(self.bank);
                        t.space = Some(space);
                    }
                } else {
                    t.tile = Some(self);
                }
                Ok(slice)
            }
            Err(error) => {
                if self.conditioned {
                    t.disable_drafts(&error);
                }
                self.span
                    .abort(t)
                    .with_context(|| format!("prompt rollback after {error:#}"))?;
                Err(error)
            }
        }
    }

    /// Wait for the visits under way and take their results together.
    fn land(
        &mut self,
        ops: &mut Ops<'_>,
        state: &mut cache::State,
        flight: &mut flight::Flight,
    ) -> Result<()> {
        let slots = flight.land()?;
        if slots.is_empty() {
            return Ok(());
        }
        let space = &self.space;
        let follow = space.follow.as_ref().map(depth::Follow::flagged);
        for (site, flagged) in [
            ("attention or residual", moe::flagged(&ops.scratch)?),
            ("experts", moe::flagged(&space.scratch)?),
            ("blends", space.gates.flagged()?),
            (
                "message of the experts",
                follow.transpose()?.unwrap_or(false),
            ),
        ] {
            ensure!(
                !flagged,
                "nonfinite Inkling {site} in one of {} prompt visits before {}",
                slots.len(),
                self.logical
            );
        }
        self.span.keep(&slots, state, &space.trail)
    }

    fn evaluate(
        &mut self,
        t: &mut Target<'_>,
        budget: usize,
        mut has_time: impl FnMut() -> bool,
        flight: &mut flight::Flight,
    ) -> Result<Slice> {
        let plan = VisitPlan::reference().0;
        let mut stages = 0;
        let ctl = t.bank.depth.as_ref().context("missing prompt controller")?;
        while stages < budget && has_time() {
            let logical = self.logical;
            stages += 1;
            if logical == plan.len() {
                self.land(&mut t.ops, &mut t.state, flight)?;
                // The writing graph has the head for the last row.
                let rows = self.blocks.iter().chain([&self.space.write.live]);
                let rows = rows.map(last_row).collect::<Result<Vec<_>>>()?;
                return Ok(Slice {
                    stages,
                    result: Poll::Ready(Some(t.scores(&rows)?)),
                });
            }
            let pair = !self.ffn && stages < budget;
            if !pair {
                // Half a visit is checked on the CPU.
                self.land(&mut t.ops, &mut t.state, flight)?;
            }
            let v = plan[logical];
            let w = &t.bank.layers[v.physical as usize];
            let slot = &mut t.slots[v.cache_slot as usize];
            let plane = &mut self.space.planes[usize::from(v.global)];
            if !self.ffn {
                ensure!(slot.matches(v, t.cursor), "wrong prompt visit owner");
                if v.physical == 6 && v.pass > 1 {
                    let bank = restart(&mut self.blocks, &mut self.space.write.live)?;
                    self.space
                        .write
                        .spare
                        .extend(std::mem::replace(&mut self.bank, bank));
                }
            }
            let message = (pair && v.pass > 1)
                .then(|| self.space.gates.ffn_message())
                .transpose()?;
            let (paths, mut cmd, mixes) = self.space.gates.encode(
                &t.ops,
                ctl,
                w,
                v,
                &self.blocks,
                &self.space.write.live,
                &self.bank,
                self.ffn,
            )?;
            if !self.ffn {
                if let Some(memory) = t.memory.as_mut().filter(|memory| memory.active) {
                    if let Err(error) =
                        memory
                            .prompt
                            .record(&t.ops, &mut cmd, logical, &self.space.write.live)
                    {
                        memory.disable(&error);
                        t.kept = None;
                    }
                }
            }
            let bank = &t.bank;
            let memory = &mut t.memory;
            let kept = &mut t.kept;
            let end = t.cursor + self.space.write.live.shape()[0];
            let wide = t.reading != Reading::Narrow;
            let blocks = &self.blocks;
            let conditioned = &mut self.conditioned;
            let remember = |ops: &Ops<'_>,
                            encoder: &mut mlx_native::CommandEncoder,
                            write: &sequence::native::Writeback| {
                if logical + 1 != plan.len() {
                    return;
                }
                *conditioned = true;
                if !memory.as_ref().is_some_and(|memory| memory.active) {
                    return;
                }
                let sources = blocks.iter().chain([&write.result]).collect::<Vec<_>>();
                if let Err(error) =
                    draft::cache::encode_tile(ops, bank, memory, encoder, &sources, end, wide)
                {
                    if let Some(memory) = memory {
                        memory.disable(&error);
                    }
                    *kept = None;
                }
            };
            let mut joined = false;
            if pair {
                // A one-credit FIFO turn needs no second controller workspace.
                let follow = match &mut self.space.follow {
                    Some(f) => f,
                    None => self.space.follow.insert(depth::Follow::new(
                        t.ops.device,
                        self.space.write.live.shape()[0],
                        wide,
                    )?),
                };
                let index = v.cache_slot as usize;
                let trail = self
                    .space
                    .trail
                    .slice_view((index * TRAIL * 2) as u64, TRAIL);
                let mut half = sequence::Half { slot, row: plane };
                joined = half
                    .paired_tile(
                        &mut t.ops,
                        w,
                        ctl,
                        &self.blocks,
                        message.as_ref(),
                        paths,
                        mixes,
                        cmd,
                        &mut self.space.write,
                        follow,
                        &mut self.space.scratch,
                        &mut has_time,
                        remember,
                        flight,
                        (index, &trail),
                    )
                    .with_context(|| format!("prompt visit {logical} {v:?} FFN"))?;
                stages += usize::from(joined);
            } else if self.ffn {
                std::mem::swap(&mut self.space.scratch, &mut t.ops.scratch);
                let result = sequence::Half { slot, row: plane }.experts(
                    &mut t.ops,
                    w,
                    &paths[0],
                    cmd,
                    &mut self.space.write,
                    remember,
                );
                std::mem::swap(&mut self.space.scratch, &mut t.ops.scratch);
                result.with_context(|| format!("prompt visit {logical} {v:?} FFN"))?
            } else {
                sequence::Half { slot, row: plane }
                    .attend(&mut t.ops, w, paths, cmd, &mut self.space.write)
                    .with_context(|| format!("prompt visit {logical} {v:?}"))?
            };
            if !joined {
                mixes.check(false)?;
            }
            if !self.ffn && v.physical % 6 == 0 {
                self.blocks.push(
                    self.space
                        .write
                        .save
                        .take()
                        .context("missing prompt boundary")?,
                );
            }
            if self.ffn || joined {
                if !flight.holds(v.cache_slot as usize) {
                    self.span
                        .record(v.cache_slot as usize, &mut t.state, plane)?;
                }
                self.logical += 1;
                if self.logical == plan.len() && !self.emit {
                    self.land(&mut t.ops, &mut t.state, flight)?;
                    return Ok(Slice {
                        stages,
                        result: Poll::Ready(None),
                    });
                }
            }
            // The span owns rollback, and visits under way land before a yield,
            // which resumes on the new live plane, even mid-visit.
            std::mem::swap(&mut self.space.write.live, &mut self.space.write.result);
            self.ffn = !self.ffn && !joined;
        }
        self.land(&mut t.ops, &mut t.state, flight)?;
        Ok(Slice {
            stages,
            result: Poll::Pending,
        })
    }
}

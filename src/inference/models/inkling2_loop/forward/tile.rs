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
    /// Positions to keep on the way.
    borders: Vec<cache::recovery::Border>,
}

/// What to do about a position that a longer tile would pass.
pub(super) enum Passing {
    Free,
    /// Keep it on the way.
    Keep,
    /// Begin a tile there.
    Stop,
}

/// The buffers of a tile, kept for the next tile, also of another prompt.
/// Allocating them clears hundreds of megabytes.
pub(super) struct Space {
    /// The most rows it has room for.
    full: usize,
    whole: experts::Whole,
    follow_whole: experts::Whole,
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
            full: n,
            whole: experts::Whole::default(),
            follow_whole: experts::Whole::default(),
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

    /// Use the front of every plane for a tile of `rows` rows. Always all of
    /// them: a tile that was given up can have left some in each other's place.
    fn fit(&mut self, rows: usize) -> Result<()> {
        let planes = self.planes.iter_mut().flat_map(sequence::Row::planes);
        let planes = planes.chain(self.gates.planes(rows)).collect();
        self.whole.fit(planes, self.full, rows)?;
        self.scratch.fit(rows)?;
        self.write.fit(rows)?;
        if let Some(follow) = &mut self.follow {
            let planes = follow.planes(rows).collect();
            self.follow_whole.fit(planes, self.full, rows)?;
        }
        Ok(())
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
    /// fits. Those above `SHARED_ROWS` are only for the oldest prompt while
    /// nobody writes and no shorter prompt may go first.
    pub(super) const WIDE_ROWS: [usize; 7] = [8192, 4096, 2048, 1024, 512, 256, Self::PREFILL_ROWS];
    /// A wider tile than this gives way to a drafter that would not fit.
    pub(super) const PLAIN_ROWS: usize = 2048;
    /// The most rows of a tile while other conversations write: they wait for
    /// whole visits.
    pub(super) const SHARED_ROWS: usize = 1024;
    const FEW: usize = 32;

    /// The most prompt tokens of a tile while other conversations write.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.prompt_rows
    }

    // Bound both split scratch and causal work per visit. Count all 1024-key
    // blocks even when the one-row reduction wraps them onto 64 partitions.
    pub(super) const PREFILL_PARTITIONS: usize = 1024;

    /// The stages that the pending tile may take in a row beside other
    /// conversations, if it is wider than theirs: about 8,192 rows in all.
    pub(crate) fn few_stages(&self) -> Option<usize> {
        let rows = self.tile.as_ref()?.space.write.live.element_count() / WIDTH;
        (rows > Self::PLAIN_ROWS).then(|| 2 * (Self::WIDE_ROWS[0] / rows).max(1))
    }

    /// Whether this conversation has the work space for a wider tile than
    /// those beside others, in a tile or between two.
    pub(crate) fn holds_wide(&self) -> bool {
        let tile = self.tile.as_ref().map(|tile| &tile.space);
        let mut spaces = tile.into_iter().chain(&self.space);
        spaces.any(|space| space.full > self.prompt_rows)
    }

    /// Rows of the tile at `at` when `rows` more rows follow from there. The
    /// answer must not depend on other conversations, so where tiles end
    /// follows from the start of the read alone. A local ring holds as many
    /// positions as a tile has rows; long reads go to its next turn first,
    /// because only from there on tiles can be read as one (`run`).
    pub(super) fn cut(&self, at: usize, rows: usize) -> usize {
        if self.reading == Reading::Narrow {
            let blocks = at / 1024 + 1;
            return rows
                .min(Self::PREFILL_ROWS)
                .min(Self::PREFILL_PARTITIONS / blocks)
                .min(1024 - at % 1024);
        }
        let most = self.prompt_rows;
        if rows <= most {
            rows
        } else if at % most != 0 {
            if rows <= 2 * most {
                most
            } else {
                most - at % most
            }
        } else if rows > most + Self::FEW {
            most
        } else {
            // So few rows would be read by other kernels, which round differently.
            most - Self::FEW
        }
    }

    /// The rows of the tiles from here on that give the same bits when they are
    /// read as one, if they are more than one, and which borders between them
    /// to keep on the way. Keys are summed in blocks, first those of the ring
    /// from its first slot on, then the tile's own. That is one order only if
    /// the ring has not wrapped where a tile starts, or starts there anew.
    pub(super) fn run(
        &self,
        rows: usize,
        passing: impl Fn(usize) -> Passing,
    ) -> Option<(usize, Vec<usize>)> {
        let (at, most) = (self.cursor, self.prompt_rows);
        if self.reading == Reading::Narrow || at % most != 0 {
            return None;
        }
        let first = self.cut(at, rows);
        let (mut end, mut kept) = (first, Vec::new());
        while end < rows && (at + end < most || (at + end) % most == 0) {
            let next = self.cut(at + end, rows - end);
            if end + next > self.widest_rows {
                break;
            }
            match passing(end) {
                Passing::Free => (),
                // The ring there must be the tile's own.
                Passing::Keep if end >= sequence::WINDOW && self.tall => kept.push(end),
                Passing::Keep | Passing::Stop => break,
            }
            end += next;
        }
        (end > first).then_some((end, kept))
    }

    fn tile_width(&mut self, rows: usize) -> usize {
        let joined = self.joined.take().filter(|&n| n <= rows);
        joined.unwrap_or_else(|| self.cut(self.cursor, rows))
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
        let mut space = self.space(n)?;
        let live = space.write.live.as_logical_mut_slice::<f32>()?;
        self.embeddings(ids, live)?;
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

    /// The prompt is read: leave the tile buffers to whoever reads next.
    pub(super) fn give_space(&mut self) {
        // The narrow tiles keep the workspace of their exact size.
        let kept = self.space.take();
        if let Some(space) = kept.filter(|_| self.reading != Reading::Narrow) {
            let mut kept = self.state.pool.space.borrow_mut();
            if kept.as_ref().is_none_or(|kept| kept.full < space.full) {
                *kept = Some(space);
            }
        }
    }

    /// Read a prompt that nobody sent and forget it, so that the first long
    /// one does not wait for the buffers of the widest tile. One row more than
    /// a tile beside others has is enough for that.
    pub(crate) fn warm(&mut self) -> Result<()> {
        let n = (self.prompt_rows + 1).min(self.widest_rows);
        if self.reading == Reading::Narrow || n > self.capacity {
            return Ok(());
        }
        let ids: Vec<u32> = (0..n as u32).collect();
        self.joined = Some(n);
        let mut read = self.begin_prefill(&ids, true);
        while read.is_ok() && self.tile.is_some() {
            let until = Instant::now() + std::time::Duration::from_secs(1);
            read = self.resume_row(usize::MAX, until).map(|_| ());
        }
        match read {
            // Values are at fault: that is for the prompt that meets them.
            Err(error) if !self.recovered(&error) => return Err(error),
            _ => (),
        }
        self.reset()
    }

    fn space(&mut self, n: usize) -> Result<Box<Space>> {
        let (d, slots) = (self.ops.device, self.slots.len());
        if self.reading == Reading::Narrow {
            let kept = self.space.take();
            return match kept.filter(|space| space.write.live.shape()[0] == n) {
                Some(space) => Ok(space),
                None => Ok(Box::new(Space::new(d, n, self.reading, slots)?)),
            };
        }
        // Whatever is too small goes before a wider set is made.
        let own = self.space.take().filter(|space| space.full >= n);
        let kept = own.or_else(|| self.state.pool.space.take().filter(|space| space.full >= n));
        let mut space = match kept {
            Some(space) => space,
            None => {
                let most = if n > self.prompt_rows {
                    self.widest_rows
                } else {
                    self.prompt_rows
                };
                let full = most.min(self.capacity).max(n);
                Box::new(Space::new(d, full, self.reading, slots)?)
            }
        };
        space.fit(n)?;
        Ok(space)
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
        let mut borders = std::mem::take(&mut self.borders);
        borders.extend(self.finish.take());
        let span = cache::span::Span::begin(self, keys, saved, &mut borders)?;
        self.tile = Some(Box::new(Tile {
            span,
            space,
            blocks: Vec::with_capacity(4),
            bank: Vec::new(),
            logical: 0,
            emit,
            ffn: false,
            conditioned: false,
            borders,
        }));
        Ok(())
    }
}

impl Tile {
    pub(super) fn cancel(self, t: &mut Target<'_>) -> Result<()> {
        // Visits under way ended before the tile gave its place to others.
        if t.reading != Reading::Narrow {
            t.space = Some(self.space);
        }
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
                    t.passed = self.borders;
                    if t.reading == Reading::Narrow {
                        space.write.spare.extend(self.blocks);
                        space.write.spare.extend(self.bank);
                    }
                    t.space = Some(space);
                    if self.emit {
                        t.give_space();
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
            let borders = (v.cache_slot as usize, &self.borders[..]);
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
            // Only the scores and the short histories read what the last
            // visit leaves, unless a drafter reads all rows of it.
            let drafts = t.memory.as_ref().is_some_and(|memory| memory.active);
            // A position inside the tile needs the rows before it as well.
            let rows = self.space.write.live.shape()[0];
            let inside = self.borders.iter().any(|border| border.rows < rows);
            let end = logical + 1 == plan.len() && !drafts && !inside;
            plane.only_end(end);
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
                    none => {
                        let full = self.space.full;
                        let f = none.insert(depth::Follow::new(t.ops.device, full, wide)?);
                        let rows = self.space.write.live.shape()[0];
                        let planes = f.planes(rows).collect();
                        self.space.follow_whole.fit(planes, full, rows)?;
                        f
                    }
                };
                let index = v.cache_slot as usize;
                let trail = self
                    .space
                    .trail
                    .slice_view((index * TRAIL * 2) as u64, TRAIL);
                let mut half = sequence::Half {
                    slot,
                    row: plane,
                    borders,
                };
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
                        (index, &trail, logical + 1 == plan.len()),
                    )
                    .with_context(|| format!("prompt visit {logical} {v:?} FFN"))?;
                stages += usize::from(joined);
            } else if self.ffn {
                std::mem::swap(&mut self.space.scratch, &mut t.ops.scratch);
                let result = sequence::Half {
                    slot,
                    row: plane,
                    borders,
                }
                .experts(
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
                sequence::Half {
                    slot,
                    row: plane,
                    borders,
                }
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

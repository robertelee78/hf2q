//! Park an encoder only after a complete layer and a successful drain. The
//! worker can use the shared reader and executor for other slots between
//! calls. No token, draft cursor or logits escape until the final drain.
use super::super::super::{
    cache::flash1017::{arena::Cursor, Suspended},
    engram::reader::BackgroundRead,
    forward_support::WideLead,
};
use super::*;

/// Narrower spans take the ordinary path, which reads its own rows.
pub(crate) const MIN_SLICE: usize = 512;

pub(crate) struct Flight {
    revision: u64,
    slot: usize,
    start: usize,
    rows: usize,
    remaining: usize,
    pass: Cursor,
    append: Suspended,
    head: Box<Head>,
}

struct Head {
    rotary: Rotary,
    invalid: MlxBuffer,
    scratch: MlxBufferPool,
    state: Option<MlxBuffer>,
    read: SpanRead,
    gather: [Option<MlxBuffer>; 2],
    text: Option<[MlxBuffer; 2]>,
    // The wider of this span and the next one of the prompt.
    room: usize,
    // `state` in that width, if it is the next one: a view cannot grow back.
    wide_state: Option<MlxBuffer>,
    step: Step,
    seed: Option<draft::Seed>,
}

/// A finished prompt's wide buffers, which the caller sorts out once the
/// first token is out: that takes the host a few milliseconds.
pub(crate) struct Spent(Box<Head>);

impl Spent {
    pub(crate) fn into_spare(self) -> Spare {
        let Head { scratch, state, wide_state, gather, text, .. } = *self.0;
        Spare { scratch, state: wide_state.or(state), gather, text }
    }
}

/// The buffers of a finished span, for the next span of this prompt or of the
/// next one. New ones keep the GPU waiting about 30 ms for the host. They
/// hold nothing that the next span reads: it writes them first. Every span
/// ends drained, so the GPU no longer uses them either.
#[derive(Default)]
pub(crate) struct Spare {
    pub(super) scratch: MlxBufferPool,
    pub(super) state: Option<MlxBuffer>,
    pub(super) gather: [Option<MlxBuffer>; 2],
    // Token IDs and plain embeddings, of a short or a steered span.
    pub(super) text: Option<[MlxBuffer; 2]>,
}

impl Spare {
    pub(super) fn new() -> Self {
        Self { scratch: MlxBufferPool::packed(), ..Default::default() }
    }

    /// What to keep of `old` and the buffer now in its place: a view of the
    /// first rows cannot grow back.
    pub(super) fn wider(old: Option<MlxBuffer>, new: &MlxBuffer) -> Option<MlxBuffer> {
        let fits = |old: &MlxBuffer| {
            old.dtype() == new.dtype() && old.element_count() >= new.element_count()
        };
        Some(old.filter(fits).unwrap_or_else(|| new.clone()))
    }
}

/// The layers that add table rows, one table each.
const TABLES: [usize; 2] = [1, 14];

/// One span's table rows, read from storage while the GPU computes. The
/// first table comes first: the layers before the second need nothing else.
pub(crate) struct SpanRead {
    start: usize,
    rows: usize,
    ids: Vec<u64>,
    tables: [Option<BackgroundRead>; 2],
    // Goes with the prompt when it is cancelled or read another way. Never
    // more than a parked span holds, which the memory plan counts.
    spare: Spare,
}

impl SpanRead {
    pub(crate) fn reuse(&mut self, spare: Option<Spare>) {
        self.spare = spare.unwrap_or_else(Spare::new);
    }

    pub(crate) fn covers(&self, start: usize, rows: usize) -> bool {
        (self.start, self.rows) == (start, rows)
    }

    /// Reads one table after the other, and both after `previous`.
    fn begin(
        reader: &EngramReader,
        start: usize,
        rows: usize,
        ids: Vec<u64>,
        previous: Option<&mut SpanRead>,
    ) -> Result<Self> {
        let table = |t: usize| {
            let cols = ids.len() / rows / TABLES.len();
            ids.chunks_exact(cols).skip(t).step_by(TABLES.len()).flatten().copied().collect()
        };
        let previous = previous.and_then(|span| span.tables[1].as_mut());
        let mut first = reader.read_in_background(table(0), previous)?;
        let second = reader.read_in_background(table(1), Some(&mut first))?;
        Ok(Self {
            start,
            rows,
            tables: [Some(first), Some(second)],
            ids,
            spare: Spare::new(),
        })
    }

    fn upload(&mut self, table: usize, device: &MlxDevice, width: usize) -> Result<MlxBuffer> {
        let read = self.tables[table].take().context("missing prompt Engram read")?;
        let old = self.spare.gather[table].take();
        gather::gather_rows(device, old, self.rows, width, table, read.wait()?.finished_rows())
    }
}

impl Flight {
    /// The next layers need table rows that storage has not delivered yet.
    pub(crate) fn reading(&self) -> bool {
        let first = self.pass.layer;
        let layers = first..slice_end(first, self.rows);
        let read = &self.head.read;
        TABLES.iter().zip(&read.tables).any(|(layer, table)| {
            layers.contains(layer) && table.as_ref().is_some_and(|read| !read.ready())
        })
    }
}

/// Leave a turn for verification between similarly priced chunks.
fn slice_end(first: usize, rows: usize) -> usize {
    first
        + match (first, rows) {
            (0, _) => 1,
            (_, ..=4096) => 5,
            _ => 2,
        }
}

impl Flash1017 {
    /// Start reading the span that follows this slot's committed tokens.
    pub(in super::super::super) fn read_prompt(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<SpanRead> {
        let mut ids = self.selection(tokens.len())?;
        let cache = self.cache_at(slot)?;
        cache.preview_text(tokens, &mut ids)?;
        let start = cache.position();
        SpanRead::begin(&self.reader, start, tokens.len(), ids, None)
    }

    fn selection(&self, rows: usize) -> Result<Vec<u64>> {
        let Deepseek4Variant::V41Flash1017(extra) = &self.cfg.variant else {
            unreachable!()
        };
        Ok(vec![0; extra.engram.output_len(rows)?])
    }

    pub(in super::super::super) fn can_interleave(&self) -> bool {
        self.solo_rows == 8192
            && self.grouped_encode_enabled()
            && self.identity.graft_sha256.is_none()
    }

    pub(in super::super::super) fn prefill_slice(
        &mut self,
        slot: usize,
        revision: u64,
        tokens: &[u32],
        remaining: usize,
        draft: Option<&Draft>,
        saved: &mut Option<Flight>,
        reading: &mut Option<SpanRead>,
        ahead: &[u32],
        spent: &mut Option<Spent>,
    ) -> Result<Option<MlxBuffer>> {
        let rows = tokens.len();
        if saved.is_none() && reading.is_none() {
            *reading = Some(self.read_prompt(slot, tokens)?);
        }
        let mut next = self.selection(ahead.len())?;
        ensure!(
            self.can_interleave() && (MIN_SLICE..=8192).contains(&rows),
            "not a wide served prefill"
        );
        ensure!(
            self.identity.has_draft() == draft.is_some(),
            "DSpark requires target capture"
        );
        if let Some(draft) = draft {
            draft.check_target(self)?;
        }
        let cfg = &self.cfg;
        let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
            unreachable!()
        };
        let width = extra.engram.columns_per_layer() * extra.engram_head_dim as usize;
        let split = self.served.as_ref().unwrap().split;
        ensure!(
            extra.engram.layers().iter().map(|&l| l as usize).eq(TABLES) && split == 20
        );
        let (arena, cache) = if slot == 0 {
            (&mut self.arena, &mut self.cache)
        } else {
            let lane = self
                .extra_slots
                .get_mut(slot - 1)
                .context("head slot missing")?;
            (&mut lane.arena, &mut lane.cache)
        };
        let (executor, registry) = self.ctx.split();
        let device = executor.device();
        let start = cache.position();
        let (mut head, mut append, mut pass, first) = if let Some(old) = saved.take() {
            ensure!(
                (slot, revision, start, rows, remaining)
                    == (old.slot, old.revision, old.start, old.rows, old.remaining),
                "parked head mismatch"
            );
            let layer = old.pass.layer;
            (
                old.head,
                old.append.resume(cache, tokens)?,
                arena.resume_forward(start, rows, old.pass)?,
                layer,
            )
        } else {
            self.encode_scratch = None;
            let step = Step::plan(cache, true, rows, Intent::Prompt { remaining }, 512)?;
            ensure!(
                match step {
                    Step::Encode => matches!(rows, 2048 | 4096 | 8192),
                    Step::Replay => ced::wide_replay(rows),
                    _ => false,
                },
                "ineligible prefill slice"
            );
            cache.prepare_cut(device, rows, (remaining == 0).then_some(split))?;
            cache.prepare_points(device, rows, Some(split));
            let seed = match draft {
                Some(draft) if step == Step::Replay => Some(draft::Seed::prepare(
                    device, draft, cache, slot, step, rows, true, false, None,
                )?),
                _ => None,
            };
            let progress = Progress {
                decoder: step.decoder(cache, start + rows),
                draft: if seed.is_some() {
                    start + rows
                } else {
                    cache.progress().draft
                },
            };
            let ids = &mut self.hashes[..extra.engram.output_len(rows)?];
            let append = cache.prepare_append(tokens, None, progress, ids)?;
            let mut read = reading
                .take()
                .filter(|r| r.covers(start, rows))
                .context("missing prompt Engram read")?;
            ensure!(read.ids == *ids, "prompt Engram read mismatch");
            read.ids = Vec::new();
            if !ahead.is_empty() {
                // The next span's rows follow this one's.
                append.preview_text(ahead, &mut next)?;
                let (start, rows) = (start + rows, ahead.len());
                *reading = Some(SpanRead::begin(&self.reader, start, rows, next, Some(&mut read))?);
            }
            let mut scratch = std::mem::take(&mut read.spare.scratch);
            // A shorter span needs smaller buffers: drop as much as it adds.
            scratch.carry_over()?;
            // Make room for a wider next span now, while storage is still
            // reading for this one: new memory costs the host time, and
            // later the GPU would wait for it.
            let room = rows.max(ahead.len());
            let mut wide_state = None;
            if room > rows && read.spare.state.is_none() {
                let kind = if compact::compacts(&self.glp) { DType::BF16 } else { DType::F32 };
                let shape = vec![room, 4, self.shape.hidden_dim()];
                let state = alloc_overwritten(device, None, kind, shape, "HC embeddings")?;
                read.spare.state = Some(state.clone());
                wide_state = Some(state);
            }
            let head = Box::new(Head {
                room,
                wide_state,
                step,
                seed,
                rotary: Rotary::for_forward(device, cfg, start, rows, true)?,
                invalid: device.alloc_buffer(4, DType::U32, vec![1])?,
                scratch,
                state: None,
                read,
                gather: [None, None],
                text: None,
            });
            (head, append, arena.begin_forward(start, rows)?, 0)
        };
        let step = head.step;
        let stop = if first == split {
            cfg.layer_plans.len()
        } else {
            slice_end(first, rows).min(split)
        };
        let decoder = first == split;
        let mut prefix = None;
        let mut upload = None;
        let mut logits = None;
        let tail = if decoder {
            step.tail(&head.rotary, rows)?
        } else {
            None
        };
        let mut session = executor
            .begin()
            .map(crate::inference::native_observation::session)?;
        let first_span = first == 0 && head.scratch.free_count() == 0;
        let encoded = (|| -> Result<()> {
            let _lead = (head.room > rows).then(|| WideLead::enter(rows, head.room));
            let mut graph = Encode {
                session: &mut session,
                registry,
                device,
                cfg,
                weights: GraphWeights::Target(crate::inference::models::deepseek4::residency::for_rows(&self.weights, &self.restored, rows)),
                served: self.served.as_ref(),
                split_router: true,
                joint: false,
                tables: None,
                floor: None,
                shape: self.shape,
                start,
                rows,
                invalid: &head.invalid,
                rotary: &head.rotary,
            };
            if first == 0 {
                graph.prepare_phases(&head.rotary, start)?;
                let spare = &mut head.read.spare;
                let state = spare.state.take();
                head.state = Some(if !compact::compacts(&self.glp) {
                    let arena = graph.embed_steered(tokens, state, spare.text.take())?;
                    // Only a further span has a use for them.
                    head.text = reading.is_some().then_some([arena.ids, arena.gathered]);
                    arena.state
                } else {
                    graph.embed_compact(tokens, &mut upload, state)?
                });
            }
            if decoder {
                let input = head.state.take().unwrap();
                let glp = self.glp.as_ref().map(steering::Hook::from_policy);
                graph.compress_split(split, append.storage(), &mut pass, &input, &mut head.scratch, glp)?;
                if step == Step::Encode {
                    head.state = Some(input);
                    return Ok(());
                }
                head.state = Some(graph.replay_tail(split, &mut pass, &input, tail.as_ref().unwrap(), glp)?);
            }
            for layer in first..stop {
                let table = TABLES.iter().position(|&l| l == layer);
                if let Some(table) = table.filter(|&t| head.gather[t].is_none()) {
                    if layer > first {
                        prefix = graph.submit_layer_prefix()?;
                    }
                    head.gather[table] = Some(head.read.upload(table, device, width)?);
                }
                let source = match table.and_then(|t| head.gather[t].as_ref()) {
                    Some(rows) => LayerRows::Retained(rows),
                    None => LayerRows::Ready(&[]),
                };
                head.state = Some(graph.layer(
                    layer,
                    &mut head.scratch,
                    append.storage(),
                    &mut pass,
                    head.state.take().unwrap(),
                    source,
                    width,
                    self.flash,
                    self.glp.as_ref().map(steering::Hook::from_policy),
                    head.seed.as_ref().map(draft::Seed::taps),
                    None,
                    false,
                )?);
                if layer == 0 && first_span {
                    // Get the memory of the next layer while the GPU computes
                    // and storage reads.
                    prefix = graph.submit_layer_prefix()?;
                    graph.engram_room(&mut head.scratch, head.room, width)?;
                }
                if layer == 0 && head.read.tables[0].as_ref().is_some_and(BackgroundRead::ready) {
                    // Already there: copy them while the GPU computes.
                    if prefix.is_none() {
                        prefix = graph.submit_layer_prefix()?;
                    }
                    head.gather[0] = Some(head.read.upload(0, device, width)?);
                }
            }
            if decoder {
                if let (Some(draft), Some(seed)) = (draft, head.seed.as_mut()) {
                    seed.encode(draft, slot, &mut graph, false)?;
                }
                logits = Some(graph.logits(head.state.as_ref().unwrap(), &pass, step)?);
            }
            Ok(())
        })();
        finish_layers(session, prefix, false)?;
        encoded?;
        ensure!(
            head.invalid.as_slice::<u32>()?[0] == 0,
            "invalid interrupted Flash-1214 prefill"
        );
        if decoder {
            append.commit();
            if let Some(next) = reading {
                next.spare = Spent(head).into_spare();
            } else {
                *spent = Some(Spent(head));
            }
        } else {
            *saved = Some(Flight {
                revision,
                slot,
                start,
                rows,
                remaining,
                pass: pass.park()?,
                append: append.park()?,
                head,
            });
        }
        Ok(logits)
    }
}

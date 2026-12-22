//! Park an encoder only after a complete layer and a successful drain. The
//! worker can use the shared reader and executor for other slots between
//! calls. No token, draft cursor or logits escape until the final drain.
use super::super::super::cache::flash1017::{arena::Cursor, Suspended};
use super::*;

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
    gather: Option<MlxBuffer>,
    step: Step,
    seed: Option<draft::Seed>,
}

impl Flash1017 {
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
        draft: &Draft,
        saved: &mut Option<Flight>,
    ) -> Result<Option<MlxBuffer>> {
        let rows = tokens.len();
        ensure!(
            self.can_interleave() && (2048..=8192).contains(&rows),
            "not a wide served prefill"
        );
        draft.check_target(self)?;
        let cfg = &self.cfg;
        let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
            unreachable!()
        };
        let width = extra.engram.columns_per_layer() * extra.engram_head_dim as usize;
        let split = self.served.as_ref().unwrap().split;
        ensure!(extra.engram.layers() == [1, 14] && split == 20);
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
        let mut read = None;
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
            let seed = if step == Step::Replay {
                Some(draft::Seed::prepare(
                    device, draft, cache, slot, step, rows, true, false, None,
                )?)
            } else {
                None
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
            let head = Box::new(Head {
                step,
                seed,
                rotary: Rotary::for_forward(device, cfg, start, rows, true)?,
                invalid: device.alloc_buffer(4, DType::U32, vec![1])?,
                scratch: MlxBufferPool::new(),
                state: None,
                gather: None,
            });
            read = Some(self.reader.prefetch_flash1017(ids, rows)?);
            (head, append, arena.begin_forward(start, rows)?, 0)
        };
        let step = head.step;
        let stop = if first == split {
            cfg.layer_plans.len()
        } else {
            // Leave a turn for verification between similarly priced chunks.
            let n = if rows <= 4096 { 5 } else { 2 };
            (first + n).min(split)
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
        let encoded = (|| -> Result<()> {
            let mut graph = Encode {
                session: &mut session,
                registry,
                device,
                cfg,
                weights: GraphWeights::Target(&self.weights),
                served: self.served.as_ref(),
                split_router: true,
                floor: None,
                shape: self.shape,
                start,
                rows,
                invalid: &head.invalid,
                rotary: &head.rotary,
            };
            if first == 0 {
                graph.prepare_phases(&head.rotary, start)?;
                // Steered values are unrounded F32; see the joint compact path.
                head.state = Some(if self.glp.is_some() {
                    graph.embed_target(tokens, None)?
                } else {
                    graph.embed_compact(tokens, &mut upload, None)?
                });
            }
            if decoder {
                let input = head.state.take().unwrap();
                graph.compress_split(split, append.storage(), &mut pass, &input)?;
                if step == Step::Encode {
                    return Ok(());
                }
                head.state = Some(graph.replay_tail(&mut pass, &input, tail.as_ref().unwrap())?);
            }
            let mut selected = &[][..];
            for layer in first..stop {
                let source = if layer == 14 {
                    LayerRows::Retained(head.gather.as_ref().unwrap())
                } else {
                    LayerRows::Ready(selected)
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
                if layer == 0 {
                    prefix = graph.submit_layer_prefix()?;
                    selected = read.take().unwrap().wait()?;
                    head.gather = Some(gather::gather_rows(device, rows, width, 1, selected)?);
                }
            }
            if decoder {
                head.seed
                    .as_mut()
                    .unwrap()
                    .encode(draft, slot, &mut graph, false)?;
                logits = Some(graph.logits(head.state.as_ref().unwrap(), &pass, step)?);
            }
            Ok(())
        })();
        finish_layers(session, prefix)?;
        encoded?;
        ensure!(
            head.invalid.as_slice::<u32>()?[0] == 0,
            "invalid interrupted Flash-1214 prefill"
        );
        if decoder {
            append.commit();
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

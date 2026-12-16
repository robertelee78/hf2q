//! ADR-069 G2/G3. Preserved-value target graph. Each participating slot
//! consumes one indivisible contiguous window per call. The speculative
//! consumer, not the ordinary target, owns draft positions and draft state.
mod attention;
mod budget;
mod dense;
mod gdn;
mod joint;
mod load;
pub(crate) mod measure;
mod mixer;
mod moe;
#[cfg(test)]
mod proof;
mod single;

use super::{
    cache::{Cache, Component, Payload, Token},
    mtp, ple,
};
use crate::input::config_parser::qwen4::{self, Layer, IMAGE_ID, PLE_LAYER, VIDEO_ID};
use anyhow::{ensure, Context, Result};
pub use budget::{allot, Demand};
use dense::*;
use half::bf16;
pub use joint::{Cancelled, Joint, Lane, Width};
use load::{Bank, Weights};
pub use load::{Refusal, Source};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use std::sync::atomic::{AtomicBool, Ordering};

pub struct Graph<'d> {
    dense: Dense<'d>,
    registry: KernelRegistry,
    dtype: DType,
    descriptor: mtp::Descriptor,
    banks: Vec<Bank>,
    weight_bytes: usize,
    paired: bool,
}

/// Soft rows in original placeholder order for this window only. They never
/// replace the IDs used for history, n-gram lookup or position tracking.
#[derive(Default)]
pub struct Media<'a> {
    pub image: &'a [f32],
    pub video: &'a [f32],
}

pub struct Output {
    pub logits: Vec<f32>,
    pub pre_mixer: Vec<f32>,
}

pub struct Window<'a> {
    pub tokens: &'a [Token],
    pub media: Media<'a>,
    pub pending_limit: usize,
    pub cancel: &'a AtomicBool,
}

trait Observer {
    fn floats(&mut self, layer: usize, site: &str, x: &[f32]);
    fn integers(&mut self, layer: usize, site: &str, x: &[i64]);
}

type Updates = Vec<(Component, Vec<u8>)>;

struct History<'a> {
    tokens: &'a [Token],
    cache: &'a Cache,
    updates: &'a mut Updates,
}

// A packed projection has no privileged slot. Only a block bound to one
// real history can run QSA, recurrence, convolution or stage cache writes.
struct Block<'a, S = History<'a>> {
    device: &'a MlxDevice,
    dense: &'a Dense<'a>,
    registry: &'a mut KernelRegistry,
    weights: Weights<'a>,
    layer: usize,
    h: usize,
    dtype: DType,
    history: S,
    observer: Option<&'a mut dyn Observer>,
    qsa_probe: bool,
}

impl<'a> std::ops::Deref for Block<'a> {
    type Target = History<'a>;
    fn deref(&self) -> &Self::Target {
        &self.history
    }
}

impl<S> Block<'_, S> {
    fn capture(&mut self, site: &str, x: &[f32]) {
        if let Some(o) = self.observer.as_deref_mut() {
            o.floats(self.layer, site, x)
        }
    }
    fn integers(&mut self, site: &str, x: &[i64]) {
        if let Some(o) = self.observer.as_deref_mut() {
            o.integers(self.layer, site, x)
        }
    }
}

impl Block<'_> {
    fn update_bytes(&mut self, c: Component, x: &[u8]) -> Result<()> {
        ensure!(!x.is_empty(), Refusal::History);
        self.history.updates.push((c, x.to_vec()));
        Ok(())
    }
    fn update(&mut self, c: Component, x: &[f32]) -> Result<()> {
        if self.dtype == DType::F32 || matches!(c, Component::Recurrent(_)) {
            return self.update_bytes(c, bytemuck::cast_slice(x));
        }
        let data = x
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        self.history.updates.push((c, data));
        Ok(())
    }

    // PLE belongs to the input of its block, not the preceding block.
    // Preserve its history even when the decoder consumes the whole suffix.
    fn prepare_input(
        &mut self,
        x: &mut [f32],
        batch: Option<&ple::Batch<'_>>,
    ) -> Result<Option<MlxBuffer>> {
        measure::mark("ple", self.layer);
        self.capture("input", x);
        let mut norm = None;
        if let Some(batch) = batch {
            let source = bytemuck::cast_slice(batch.bf16_bits());
            let (delta, normalized) =
                if self.h == 2048 && self.dtype == DType::BF16 && measure::variant(measure::PLE) {
                    measure::mark("ple_pair", self.layer);
                    mixer::ple_pair(self, x, source)?
                } else {
                    mixer::ple(self, x, &decode(DType::BF16, source)?)?
                };
            if self.observer.is_some() {
                let ngrams = decode(DType::BF16, source)?;
                self.integers(
                    "ids",
                    &self
                        .tokens
                        .iter()
                        .map(|t| i64::from(t.id))
                        .collect::<Vec<_>>(),
                );
                self.integers("rows", bytemuck::cast_slice(batch.hashes()));
                self.capture("ngrams", &ngrams);
                self.capture("ple", &delta);
            }
            for (v, d) in x.iter_mut().zip(delta) {
                *v = round(self.dtype, *v + d);
            }
            norm = Some(normalized);
        }
        Ok(norm)
    }

    fn decoder(
        &mut self,
        kind: Layer,
        mut x: Vec<f32>,
        batch: Option<&ple::Batch<'_>>,
    ) -> Result<(Vec<f32>, Option<MlxBuffer>)> {
        let norm = self.prepare_input(&mut x, batch)?;
        measure::mark("attn_read", self.layer);
        self.capture("attn.input", &x);
        if self.h == 2048 && self.dtype == DType::BF16 && self.tokens.len() == 1 {
            measure::mark(
                match kind {
                    Layer::DeltaNet => "delta_block",
                    Layer::Qsa => "attention_block",
                },
                self.layer,
            );
            let post = single::run(self, kind, x)?;
            measure::retire();
            measure::mark("between", self.layer);
            return Ok((post, norm));
        }
        let (mixed, inject) = mixer::read(self, "attn", &x)?;
        self.capture("attn.mixed", &mixed);
        self.capture("attn.inject", &inject);
        measure::mark(
            match kind {
                Layer::DeltaNet => "gdn",
                Layer::Qsa => "qsa",
            },
            self.layer,
        );
        let branch = match kind {
            Layer::DeltaNet => gdn::apply(self, &mixed)?,
            Layer::Qsa => attention::apply(self, &mixed)?,
        };
        self.capture("branch", &branch);
        measure::mark("attn_write", self.layer);
        let residual = mixer::write(self, &x, &branch, &inject)?;
        self.capture("ffn.input", &residual);
        measure::mark("ffn_read", self.layer);
        let (mixed, inject) = mixer::read(self, "ffn", &residual)?;
        self.capture("ffn.mixed", &mixed);
        self.capture("ffn.inject", &inject);
        measure::mark("moe", self.layer);
        let writer = moe::apply(self, &mixed)?;
        self.capture("writer", &writer);
        measure::mark("ffn_write", self.layer);
        let post = mixer::write(self, &residual, &writer, &inject)?;
        self.capture("post", &post);
        measure::retire();
        measure::mark("between", self.layer);
        Ok((post, norm))
    }
}

impl Graph<'_> {
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    fn embeddings(&self, ids: impl Iterator<Item = u32>) -> Result<Vec<f32>> {
        let table = Weights(&self.banks[self.descriptor.block]).get("token_embd.weight")?;
        let stride = self.descriptor.hidden * self.dtype.size_of();
        let data = bytes(table)?;
        let mut x = Vec::with_capacity(ids.size_hint().0 * self.descriptor.hidden);
        for id in ids {
            let start = id as usize * stride;
            let row = data.get(start..start + stride).context(Refusal::History)?;
            if self.dtype == DType::BF16 {
                x.extend(
                    bytemuck::try_cast_slice::<u8, u16>(row)
                        .ok()
                        .context(Refusal::Artifact)?
                        .iter()
                        .map(|&b| bf16::from_bits(b).to_f32()),
                );
            } else {
                x.extend_from_slice(
                    bytemuck::try_cast_slice(row)
                        .ok()
                        .context(Refusal::Artifact)?,
                );
            }
        }
        Ok(x)
    }

    fn append_input(&self, x: &mut Vec<f32>, tokens: &[Token], media: &Media<'_>) -> Result<()> {
        let h = self.descriptor.hidden;
        let mut images = media.image;
        let mut videos = media.video;
        let embeddings = self.embeddings(tokens.iter().map(|t| t.id))?;
        for (token, original) in tokens.iter().zip(embeddings.chunks_exact(h)) {
            let row = match token.id {
                IMAGE_ID | VIDEO_ID => {
                    let src = if token.id == IMAGE_ID {
                        &mut images
                    } else {
                        &mut videos
                    };
                    ensure!(self.paired && src.len() >= h, Refusal::Media);
                    let (row, rest) = src.split_at(h);
                    *src = rest;
                    ensure!(
                        row.iter()
                            .all(|&v| v.is_finite() && round(self.dtype, v) == v),
                        Refusal::Media
                    );
                    row
                }
                _ => original,
            };
            for _ in 0..4 {
                x.extend_from_slice(row);
            }
        }
        ensure!(images.is_empty() && videos.is_empty(), Refusal::Media);
        Ok(())
    }

    fn validate_window(&self, slot: &Cache, tokens: &[Token]) -> Result<()> {
        let mut cursor = slot.progress().target;
        ensure!(
            self.descriptor.model_set == slot.plan().model_set()
                && !tokens.is_empty()
                && tokens.len() <= slot.capacity() - cursor.physical
                && tokens.len() <= mlx_native::ops::grouped_delta::MAX_ROWS as usize,
            Refusal::History
        );
        for &token in tokens {
            ensure!(
                token.valid && token.segment == 0 && token.absolute as usize == cursor.physical,
                Refusal::History
            );
            cursor.push(token, false).context(Refusal::History)?;
        }
        Ok(())
    }

    pub fn step(
        &mut self,
        slot: &mut Cache,
        table: &mut ple::Reader<'_>,
        window: Window<'_>,
    ) -> Result<Output> {
        self.execute(slot, table, window, None)
    }

    fn execute(
        &mut self,
        slot: &mut Cache,
        table: &mut ple::Reader<'_>,
        window: Window<'_>,
        observer: Option<&mut dyn Observer>,
    ) -> Result<Output> {
        self.process(slot, table, window, observer, true)?
            .context(Refusal::History)
    }

    /// Advance an indivisible prompt prefix. No prediction can be consumed
    /// at this cut. The final prompt row still uses the ordinary G2 step.
    pub(crate) fn prefix(
        &mut self,
        slot: &mut Cache,
        table: &mut ple::Reader<'_>,
        window: Window<'_>,
    ) -> Result<()> {
        self.process(slot, table, window, None, false)?;
        Ok(())
    }

    fn process(
        &mut self,
        slot: &mut Cache,
        table: &mut ple::Reader<'_>,
        window: Window<'_>,
        mut observer: Option<&mut dyn Observer>,
        emit: bool,
    ) -> Result<Option<Output>> {
        let Window {
            tokens,
            media,
            pending_limit,
            cancel,
        } = window;
        let h = self.descriptor.hidden;
        self.validate_window(slot, tokens)?;
        ensure!(
            table.charge().envelope.precision.dtype() == self.dtype,
            Refusal::History
        );
        measure::mark("embedding", 0);
        let mut hidden = Vec::with_capacity(tokens.len() * 4 * h);
        let chain =
            observer.is_none() && h == 2048 && self.dtype == DType::BF16 && tokens.len() == 1;
        let with_ple = chain
            && measure::experiment(measure::CHAIN_PLE)
            && measure::variant(measure::PLE)
            && measure::experiment(measure::DEVICE_PLE);
        let whole =
            with_ple && measure::experiment(measure::FULL_CHAIN) && measure::enabled(measure::FOLD);
        // No work for a future token. The settled history and this token's
        // embedding are independent of the n-gram SSD read for this position.
        let overlap_read = whole && measure::experiment(measure::START_ZERO);
        let gathered = if whole && !overlap_read {
            measure::mark("gather_embedding", 0);
            Some(table.gather(slot, tokens, cancel, || {
                self.append_input(&mut hidden, tokens, &media)
            })?)
        } else {
            self.append_input(&mut hidden, tokens, &media)?;
            None
        };
        let plan = qwen4::plan();
        let mut updates = Updates::new();
        let mut normalized = None;
        let mut classified = None;
        let mut destinations = self.dense.recurrent.borrow_mut();
        let mut staged = single::Staged::new(&mut destinations);
        let mut early = None;
        let stream = observer.is_none()
            && h == 2048
            && self.dtype == DType::BF16
            && tokens.len() > 1
            && measure::enabled(measure::STREAM);
        let mut decoder = |layer: usize,
                           end: usize,
                           x: Vec<f32>,
                           batch: Option<&ple::Batch<'_>>|
         -> Result<Vec<f32>> {
            ensure!(!cancel.load(Ordering::Relaxed), "cancelled Qwen4 forward");
            let mut b = Block {
                device: self.dense.device,
                dense: &self.dense,
                registry: &mut self.registry,
                weights: Weights(&self.banks[layer]),
                layer,
                h,
                dtype: self.dtype,
                history: History {
                    tokens,
                    cache: slot,
                    updates: &mut updates,
                },
                observer: observer.as_mut().map(|o| &mut **o as &mut dyn Observer),
                qsa_probe: false,
            };
            if overlap_read && batch.is_none() {
                // This is the current token, never the next one. Only the
                // first layer is independent of the pending n-gram lookup.
                early = Some(single::start_zero(
                    &mut b,
                    plan[0],
                    &x,
                    self.descriptor.block,
                )?);
                return Ok(x);
            }
            let resident_first = layer == 0
                && if stream {
                    measure::experiment(measure::WIDE_ZERO)
                } else {
                    chain && measure::experiment(measure::STAGE_ZERO)
                };
            if end > layer + 1 || resident_first {
                let mut x = x;
                let device_ple = batch.filter(|_| with_ple);
                if batch.is_some() && device_ple.is_none() {
                    normalized = b.prepare_input(&mut x, batch)?;
                }
                if resident_first {
                    measure::mark("resident_first", layer);
                }
                if stream {
                    return single::wide::layers(
                        &mut b,
                        &self.banks[layer..end],
                        &plan[layer..end],
                        x,
                        cancel,
                        (measure::experiment(measure::WIDE_STAGE)
                            && measure::enabled(measure::OUTPUT))
                        .then_some(&mut staged),
                        batch.and_then(|p| p.workers),
                    );
                }
                return single::chain(
                    &mut b,
                    &self.banks[layer..end],
                    &plan[layer..end],
                    x,
                    cancel,
                    measure::enabled(measure::OUTPUT).then_some(&mut staged),
                    device_ple.map(|p| (p.bf16_bits(), &mut normalized)),
                    &mut early,
                    if emit
                        && end == self.descriptor.block
                        && measure::variant(measure::TAIL)
                        && (Weights(&self.banks[end]).exact("output.weight").is_some()
                            || Weights(&self.banks[end])
                                .get("output.weight")?
                                .shape()
                                .len()
                                == 4
                            || measure::enabled(measure::DIRECT))
                    {
                        Some((Weights(&self.banks[end]), &mut classified))
                    } else {
                        None
                    },
                    #[cfg(test)]
                    None,
                );
            }
            let (post, norm) = b.decoder(plan[layer], x, batch)?;
            if norm.is_some() {
                normalized = norm;
            }
            Ok(post)
        };
        let batch = if let Some(done) = gathered {
            done
        } else {
            measure::mark("gather", 0);
            match table.gather(slot, tokens, cancel, || {
                hidden = decoder(0, 1, std::mem::take(&mut hidden), None)?;
                Ok(())
            }) {
                Ok(batch) => batch,
                Err(err) => return single::join(early, Err(err)),
            }
        };
        measure::read(batch.timing());
        let outcome = (|| -> Result<_> {
            let mut layer = if whole { 0 } else { 1 };
            while layer < self.descriptor.block {
                let mut end = layer + 1;
                // A QSA block is only eligible past the first stage if all
                // projection consumers stay on device. Histories are per-layer,
                // and the slot is immutable until ordered confirmation succeeds.
                let joined = layer == PLE_LAYER
                    && if stream {
                        measure::experiment(measure::WIDE_PLE)
                    } else {
                        chain && measure::experiment(measure::CHAIN_PLE)
                    };
                if stream && (layer > PLE_LAYER || joined) {
                    end = self.descriptor.block;
                } else if chain && (layer > PLE_LAYER || joined || whole) {
                    let resident = measure::enabled(measure::FOLD);
                    while end < self.descriptor.block
                        && (resident || matches!(plan[end], Layer::DeltaNet))
                    {
                        end += 1;
                    }
                }
                hidden = decoder(
                    layer,
                    end,
                    hidden,
                    (whole || layer == PLE_LAYER).then_some(&batch),
                )?;
                layer = end;
            }
            Ok(hidden)
        })();
        // Failure/cancellation inside gather or before the chain borrowed
        // its prefix cannot leave a command touching the next turn's slot.
        let hidden = single::join(early, outcome)?;
        let layer = self.descriptor.block;
        let result = if emit {
            let pre_mixer = hidden;
            let mut b = Block {
                device: self.dense.device,
                dense: &self.dense,
                registry: &mut self.registry,
                weights: Weights(&self.banks[layer]),
                layer,
                h,
                dtype: self.dtype,
                history: (),
                observer: observer.as_mut().map(|o| &mut **o as &mut dyn Observer),
                qsa_probe: false,
            };
            let logits = if let Some(output) = classified {
                measure::mark("chain_logits", layer);
                floats(&output)?
            } else {
                measure::mark("head_mixer", layer);
                b.capture("mtp.capture", &pre_mixer);
                let (collapse, _) = mixer::read(&mut b, "output", &pre_mixer)?;
                b.capture("collapse", &collapse);
                measure::mark("head", layer);
                b.linear("output.weight", &collapse)?
            };
            ensure!(
                if measure::experiment(measure::VECTOR_HEAD) {
                    // A non-short-circuit reduction lets LLVM check several logits per lane.
                    logits.iter().fold(true, |ok, v| ok & v.is_finite())
                } else {
                    logits.iter().all(|v| v.is_finite())
                },
                "nonfinite Qwen4 logits"
            );
            b.capture("logits", &logits);
            Some(Output { logits, pre_mixer })
        } else {
            drop(hidden);
            None
        };
        measure::mark("publish", layer);
        let boundaries = [tokens.len()];
        let pending = batch.roll(
            slot,
            bytes(&normalized.context(Refusal::History)?)?,
            &boundaries,
        )?;
        let (exchange, copy) = staged.split(measure::enabled(measure::EXCHANGE));
        measure::exchanged(exchange.len() * (32 * 128 * 128 * 4));
        let ready = pending.exchange(exchange).prepare(
            slot,
            &[],
            pending_limit,
            tokens.len(),
            |_, request| {
                let key = request.plane.component;
                if let Some(staged) = &copy {
                    if let Some(payload) = staged.get(key)? {
                        return Ok(payload);
                    }
                }
                let data = updates
                    .iter()
                    .find(|(c, _)| *c == key)
                    .context(Refusal::History)?;
                Ok(Payload::Host(&data.1))
            },
        )?;
        ready.publish();
        measure::retire();
        measure::mark("step_done", layer);
        Ok(result)
    }
}

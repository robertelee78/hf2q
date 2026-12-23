//! H's bundled DSpark. This is deliberately not an implementation of a generic
//! draft interface: no foreign rows, restore handles or unbound targets enter.
//! Proposal is read-only with respect to both histories. Acceptance is separate.
use super::*;
use sha2::{Digest, Sha256};
use std::path::Path;

mod decoder;
mod markov;
mod public;
pub use public::Public;
#[cfg(test)]
mod proof;
mod weights;

const BLOCK: usize = 8;
const STEPS: usize = BLOCK - 1;
const RANK: usize = 256;
const PADDED: usize = 201024;
const DIM: usize = 128;
const QUERY: usize = 24 * DIM;
const KV: usize = 8 * DIM;
const WINDOW: usize = 1024;
pub(super) const HEAD_TILE: usize = 4096;

pub(super) struct Model {
    binding: weights::Binding,
    alpha: [f32; 16],
    mask: Vec<f32>,
    layers: [decoder::Layer; 3],
    norm: Vec<f32>,
    markov: markov::Head,
}

pub struct Proposal {
    pub prefix_key: [u8; 32],
    pub anchor: u32,
    pub tokens: [u32; STEPS],
    /// Post-correction, post-cap scores over original token IDs, in proposal order.
    pub logits: [Vec<f32>; STEPS],
}

pub struct Bundled<'a> {
    // Drop lane-local Metal storage before the target's settlement guard.
    history: [decoder::History; 3],
    feature: Vec<f32>,
    target: Target<'a>,
}

impl<'a> Bundled<'a> {
    pub fn load_lanes(
        worker: &'a Worker<'_>,
        path: &Path,
        capacity: usize,
        lanes: usize,
    ) -> Result<Vec<Self>> {
        ensure!(
            capacity > BLOCK,
            "DSpark requires context plus a complete block"
        );
        let (targets, _) = Target::place(worker, path, capacity, lanes, admission::Route::Bundled)?;
        let lanes = targets
            .into_iter()
            .map(|target| {
                let local = || decoder::History::new(worker.device, WINDOW);
                Ok(Self {
                    history: [
                        local()?,
                        decoder::History::new(worker.device, capacity)?,
                        local()?,
                    ],
                    feature: Vec::new(),
                    target,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        lanes[0].target.observe()?;
        Ok(lanes)
    }

    pub fn position(&self) -> usize {
        self.target.position()
    }

    pub fn identity(&self) -> &str {
        &self.model().binding.identity
    }

    pub fn prefix_key(&self) -> [u8; 32] {
        Sha256::new()
            .chain_update(self.identity())
            .chain_update(self.target.prefix_key())
            .finalize()
            .into()
    }

    fn model(&self) -> &Model {
        self.target.bank.draft.as_ref().expect("bundled placement")
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Row> {
        let (&last, prefix) = tokens.split_last().context("empty DSpark prefill")?;
        ensure!(
            tokens.len() <= self.target.capacity - self.position(),
            "DSpark context exhausted"
        );
        ensure!(
            tokens.iter().all(|&id| (id as usize) < VOCAB),
            "invalid DSpark token"
        );
        for &token in prefix {
            self.advance(token, false, &mut Trace::default())?;
        }
        self.token(last)
    }

    pub fn token(&mut self, token: u32) -> Result<Row> {
        let (captures, logits) = self.advance(token, true, &mut Trace::default())?;
        Ok(Row {
            captures,
            logits: logits.context("missing target head")?,
        })
    }

    // The target journal is still open during all six projections. Prepare
    // every overwrite first. Neither publish phase can fail after the copy.
    fn advance(
        &mut self,
        token: u32,
        emit: bool,
        trace: &mut Trace,
    ) -> Result<([Vec<f32>; 4], Option<Vec<f32>>)> {
        let history = &mut self.history;
        let feature = &mut self.feature;
        self.target.begin_row(token, true)?;
        let slice = self
            .target
            .run(trace, usize::MAX, None, |target, taps, trace| {
                let (taps, logits) = if emit {
                    let row = target.head(taps, trace)?;
                    (row.captures, Some(row.logits))
                } else {
                    (taps, None)
                };
                let model = target
                    .bank
                    .draft
                    .as_ref()
                    .context("missing bundled model")?;
                let position = target.cursor;
                let angles = decoder::angles(position);
                let mut pending = Vec::with_capacity(3);
                for (i, (layer, cache)) in model.layers.iter().zip(history).enumerate() {
                    let mixed = model.mix(&taps, i, &layer.dflare);
                    let pair = layer.project(&target.ops, &mixed, &angles)?;
                    pending.push((cache.destinations(position)?, pair));
                }
                let next = model.mix(&taps, 3, &model.markov.dflare);
                ensure!(
                    next.iter().all(|v| v.is_finite()),
                    "nonfinite Markov feature"
                );
                for ((key, value), (k, v)) in pending {
                    key.copy_from_slice(&k);
                    value.copy_from_slice(&v);
                }
                *feature = next;
                Ok((taps, logits))
            })?;
        match slice.result {
            Poll::Ready(Some(row)) => Ok(row),
            _ => unreachable!("unbounded DSpark capture must finish"),
        }
    }

    /// The anchor is a target token at the *next* position; never include it
    /// in committed KV. A short tail is not a partial, differently masked block.
    pub fn propose(&mut self, anchor: u32) -> Result<Proposal> {
        self.run(anchor, &mut Trace::default())
    }

    fn run(&mut self, anchor: u32, trace: &mut Trace) -> Result<Proposal> {
        let position = self.position();
        self.target.state.check(&self.target.slots, position)?;
        ensure!(position > 0, "empty DSpark context");
        ensure!(
            self.target.capacity - position >= BLOCK,
            "insufficient DSpark block context"
        );
        ensure!((anchor as usize) < VOCAB, "invalid DSpark anchor");
        let prefix_key = self.prefix_key();
        mlx_native::metal::objc::rc::autoreleasepool(|| {
            let model = self
                .target
                .bank
                .draft
                .as_ref()
                .context("missing bundled model")?;
            let mut x = self.target.embedding(anchor as usize)?;
            x.reserve_exact(STEPS * WIDTH);
            for _ in 0..STEPS {
                x.extend_from_slice(&model.mask);
            }
            if trace.enabled() {
                trace.path = "draft".into();
                trace.record("block", &x);
                trace.record("alpha", &model.alpha);
            }
            for (i, (layer, cache)) in model.layers.iter().zip(&self.history).enumerate() {
                if trace.enabled() {
                    trace.path = format!("draft/layer{i}");
                }
                x = layer.decode(&self.target.ops, x, cache, position, trace)?;
            }
            let hidden = &mut x[WIDTH..];
            normalize(hidden, &model.norm);
            if trace.enabled() {
                trace.path = "draft".into();
                trace.record("hidden", hidden);
                trace.record("markov_feature", &self.feature);
            }
            let (tokens, logits) = model.markov.predict(
                &mut self.target.ops,
                self.target.bank.shared.get("output.weight")?,
                hidden,
                &self.feature,
                anchor,
                trace,
            )?;
            Ok(Proposal {
                prefix_key,
                anchor,
                tokens,
                logits,
            })
        })
    }
}

impl Model {
    fn mix(&self, taps: &[Vec<f32>; 4], index: usize, gain: &[f32]) -> Vec<f32> {
        let mut x = vec![0.; WIDTH];
        for (i, tap) in taps.iter().enumerate() {
            let a = self.alpha[4 * index + i];
            for (y, &v) in x.iter_mut().zip(tap) {
                *y += a * v;
            }
        }
        normalize(&mut x, gain);
        x
    }
}

fn normalize(x: &mut [f32], gain: &[f32]) {
    for row in x.chunks_exact_mut(gain.len()) {
        let unit = rms(row);
        for ((v, u), &g) in row.iter_mut().zip(unit).zip(gain) {
            *v = bf(u * g);
        }
    }
}

// B2 uses the CPU matrix reduction (increasing K), not target GEMV or
// block-of-32 quantized accumulation. Only the F32 operand selects that
// order in the published primitive. BF16 weights widen exactly at placement.
fn matrix(o: &Ops<'_>, weight: &MlxBuffer, x: &[f32], rounded: bool) -> Result<Vec<f32>> {
    use mlx_native::ops::deepseek41_projection::dispatch_deepseek41_dspark_projection;
    let &[n, k] = weight.shape() else {
        anyhow::bail!("expected DSpark matrix")
    };
    ensure!(weight.dtype() == DType::F32, "wrong DSpark reduction class");
    let rows = x.len() / k;
    let input = upload(o.device, DType::F32, &[rows, k], x)?;
    let dst = alloc(o.device, DType::F32, &[rows, n])?;
    let mut cmd = o.device.command_encoder()?;
    dispatch_deepseek41_dspark_projection(
        &mut cmd,
        &mut o.registry.borrow_mut(),
        o.device,
        &input,
        weight,
        &dst,
    )?;
    cmd.commit_and_wait()?;
    let mut output = floats(&dst)?;
    if rounded {
        for v in &mut output {
            *v = bf(*v);
        }
    }
    Ok(output)
}

//! Serial teacher forcing. One immutable bank per physical layer, one writable
//! history per visit. This is the experimental B2 arithmetic control, not proof
//! of H activation arithmetic or admission for a server, cache or transaction.
use super::experts;
use crate::arch::entries::inkling2_loop::{Visit, VisitPlan, TAPS};
use crate::convert::arch::inkling2_loop::profile;
use crate::convert::arch::inkling2_loop::VerifiedSet;
use anyhow::{ensure, Context, Result};
use half::bf16;
use mlx_native::{ops::inkling_state as state, DType, KernelRegistry, MlxBuffer, MlxDevice};

mod depth;
mod load;
mod moe;
mod ops;
mod packed;
pub use packed::{calibrate, ProfileTarget};
#[cfg(test)]
mod proof;
#[cfg(test)]
mod profile_proof;
mod sequence;
use load::Weights;
use ops::*;
use sequence::Slot;

const WIDTH: usize = 2304;
const VOCAB: usize = 200058;

pub struct Target<'a> {
    pub identity: String,
    shared: Weights,
    layers: Vec<Weights>,
    slots: Vec<Slot>,
    ops: Ops<'a>,
    cursor: usize,
    capacity: usize,
    valid: usize,
    poisoned: bool,
}

pub struct Row {
    pub logits: Vec<f32>,
    /// Hidden states before logical applications 5, 23, 41 and after final norm.
    pub captures: [Vec<f32>; 4],
}

impl Row {
    pub fn greedy(&self) -> usize {
        self.logits.iter().enumerate().fold(
            0,
            |best, (i, &x)| if x > self.logits[best] { i } else { best },
        )
    }
}

impl<'a> Target<'a> {
    pub const ARITHMETIC: &'static str = experts::CONTROL;

    /// Caller owns the exclusive device and placement reservation. Do not use
    /// this primitive to infer an admitted context from physical RAM.
    pub fn load(d: &'a MlxDevice, path: &std::path::Path, capacity: usize) -> Result<Self> {
        ensure!((1..=1 << 20).contains(&capacity), "invalid target context");
        let set = VerifiedSet::open(path)?;
        let (shared, layers) = load::physical_weights(d, &set)?;
        Self::new(d, set.identity, shared, layers, capacity, VOCAB)
    }

    fn new(
        d: &'a MlxDevice,
        identity: String,
        shared: Weights,
        layers: Vec<Weights>,
        capacity: usize,
        valid: usize,
    ) -> Result<Self> {
        let width = shared.width();
        let mut slots = Vec::with_capacity(48);
        // Allocation order is cache order. Coda slots precede repeated passes.
        let mut visits = VisitPlan::reference().0;
        visits.sort_unstable_by_key(|v| v.cache_slot);
        for visit in visits {
            ensure!(
                visit.cache_slot as usize == slots.len(),
                "repeated target cache slot"
            );
            slots.push(Slot::new(d, width, visit.global, capacity)?);
        }
        Ok(Self {
            identity,
            shared,
            layers,
            slots,
            ops: Ops::new(d, width)?,
            cursor: 0,
            capacity,
            valid,
            poisoned: false,
        })
    }

    pub fn token(&mut self, token: u32) -> Result<Row> {
        self.advance(token, &mut Trace::default())
    }

    fn advance(&mut self, token: u32, trace: &mut Trace) -> Result<Row> {
        ensure!(!self.poisoned, "discard target after failed visit");
        ensure!(self.cursor < self.capacity, "Inkling context exhausted");
        let token = token as usize;
        ensure!(token < self.valid, "padding or invalid Inkling token");
        let width = self.shared.width();
        let start = token * width;
        let table = self.shared.get("token_embd.weight")?.as_slice::<bf16>()?;
        let embedding: Vec<_> = table[start..start + width]
            .iter()
            .map(|v| v.to_f32())
            .collect();
        let mut live = rms(&embedding);
        for (x, g) in live.iter_mut().zip(
            self.shared
                .get("token_embd_norm.weight")?
                .as_slice::<bf16>()?,
        ) {
            *x = bf(*x * g.to_f32());
        }
        // Visits publish independently in this serial path. A failed row cannot
        // be retried against a mixture of the old and new cursors.
        self.poisoned = true;
        let mut blocks = Vec::with_capacity(4);
        let mut bank = None;
        let mut taps = Vec::with_capacity(4);
        for (logical, v) in VisitPlan::reference().0.into_iter().enumerate() {
            if v.physical == 6 && v.pass > 1 {
                bank = Some(restart(&mut blocks, &mut live)?);
            }
            if TAPS.contains(&(logical as u32)) {
                taps.push(live.clone());
            }
            let w = &self.layers[v.physical as usize];
            let slot = &mut self.slots[v.cache_slot as usize];
            if trace.calibration.is_some() {
                trace.logical = logical;
                trace.first = self.cursor == 0;
            }
            if trace.enabled() {
                trace.path = format!(
                    "target{}/visit{logical:02}.p{}.pass{}.slot{}",
                    self.cursor, v.physical, v.pass, v.cache_slot
                );
            }
            let incoming = if v.pass > 1 { bank.as_deref() } else { None };
            live = visit(
                &mut self.ops,
                w,
                v,
                slot,
                self.cursor,
                live,
                &mut blocks,
                incoming,
                trace,
            )
            .with_context(|| format!("position {} visit {logical} {v:?}", self.cursor))?;
        }
        let terminal = depth::terminal(&mut self.ops, &self.shared, &live, &blocks)?;
        let projected = self
            .ops
            .linear(self.shared.get("output.weight")?, &terminal, false)?;
        let logits = finish_head(projected, self.valid)?;
        taps.push(terminal);
        let row = Row {
            logits,
            captures: taps
                .try_into()
                .map_err(|_| anyhow::anyhow!("missing target capture"))?,
        };
        if trace.enabled() {
            trace.path = format!("target{}", self.cursor);
            trace.record("captures", &vecs(&row.captures));
            trace.record("logits", &row.logits);
            trace.ints("greedy", &[row.greedy() as i64]);
        }
        self.cursor += 1;
        self.poisoned = false;
        Ok(row)
    }
}

fn finish_head(mut projected: Vec<f32>, valid: usize) -> Result<Vec<f32>> {
    ensure!(projected.len() >= valid, "truncated target head");
    projected.truncate(valid);
    for x in &mut projected {
        ensure!(x.is_finite(), "nonfinite target projection");
        *x = (*x / 30.).tanh() * 30.;
    }
    Ok(projected)
}

// At each previous pass exit: [prelude block, saved restart, middle block].
// Preserve only the prelude in the new depth stack. The two prior pass outputs
// become the message bank; the restart itself is never a message.
fn restart(blocks: &mut Vec<Vec<f32>>, live: &mut Vec<f32>) -> Result<Vec<Vec<f32>>> {
    ensure!(blocks.len() == 3, "incomplete core depth stack");
    let middle = blocks.pop().unwrap();
    let previous = std::mem::replace(live, blocks.pop().unwrap());
    Ok(vec![middle, previous])
}

#[allow(clippy::too_many_arguments)]
fn visit(
    o: &mut Ops<'_>,
    w: &Weights,
    v: Visit,
    slot: &mut Slot,
    position: usize,
    live: Vec<f32>,
    blocks: &mut Vec<Vec<f32>>,
    bank: Option<&[Vec<f32>]>,
    trace: &mut Trace,
) -> Result<Vec<f32>> {
    ensure!(
        slot.cursor() == position && v.physical as usize == w.physical(),
        "visit owner or cursor mismatch"
    );
    ensure!(bank.is_some() == (v.pass > 1), "wrong message pass");
    trace.record("live", &live);
    trace.ints("blocks", &[blocks.len() as i64]);
    let (inputs, messages) = depth::prepare(o, w, &live, blocks, bank, trace)?;
    let residual = slot.attend(o, w, &inputs, &live, trace)?;
    if v.physical % 6 == 0 {
        blocks.push(live);
    }
    let x = depth::ffn(o, w, &residual, blocks, messages.as_deref(), trace)?;
    let out = moe::apply(o, w, &x, trace)?;
    let result = slot.finish(o, w, &residual, &out, trace)?;
    ensure!(
        slot.cursor() == position + 1 && result.iter().all(|x| x.is_finite()),
        "invalid visit result"
    );
    Ok(result)
}

#[derive(Default)]
struct Trace {
    path: String,
    logical: usize,
    first: bool,
    calibration: Option<profile::Calibration>,
    #[cfg(test)]
    tape: Option<proof::Tape>,
}
impl Trace {
    fn enabled(&self) -> bool {
        #[cfg(test)]
        {
            self.tape.is_some()
        }
        #[cfg(not(test))]
        {
            false
        }
    }
    fn record(&mut self, _field: &str, _values: &[f32]) {
        #[cfg(test)]
        if let Some(tape) = &mut self.tape {
            tape.add(&self.path, _field, _values, safetensors::Dtype::F32);
        }
    }
    fn ints(&mut self, _field: &str, _values: &[i64]) {
        #[cfg(test)]
        if let Some(tape) = &mut self.tape {
            tape.add(&self.path, _field, _values, safetensors::Dtype::I64);
        }
    }
}

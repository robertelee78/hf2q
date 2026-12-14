//! Serial B2 arithmetic control. Immutable physical weights are shared across
//! lanes; each lane publishes all visit histories at one token boundary.
//! Resource admission does not establish H activation or product qualification.
use super::experts;
use crate::arch::entries::inkling2_loop::{Visit, VisitPlan, TAPS};
use crate::convert::arch::inkling2_loop::VerifiedSet;
use anyhow::{ensure, Context, Result};
use half::bf16;
use mlx_native::{ops::inkling_state as state, DType, KernelRegistry, MlxBuffer, MlxDevice};
use std::{cell::RefCell, rc::Rc};

pub mod admission;
mod cache;
pub use cache::Checkpoint;

mod depth;
pub mod draft;
#[cfg(test)]
mod graft;
mod load;
mod moe;
mod ops;
#[cfg(test)]
mod proof;
mod sequence;
use load::Weights;
use ops::*;
use sequence::Slot;

const WIDTH: usize = 2304;
const VOCAB: usize = 200058;

/// Keep compiled pipelines for the lifetime of the serial Metal worker.
/// Lanes share dispatch metadata, never scratch, history or reservations.
pub struct Worker<'a> {
    device: &'a MlxDevice,
    registry: RefCell<KernelRegistry>,
}

impl<'a> Worker<'a> {
    pub fn new(device: &'a MlxDevice) -> Self {
        Self {
            device,
            registry: RefCell::new(KernelRegistry::new()),
        }
    }
}

struct Bank<'a> {
    identity: String,
    shared: Weights,
    layers: Vec<Weights>,
    draft: Option<draft::Model>,
    // Field drop order: settle after all weights and all lane buffers.
    _queue: admission::Queue<'a>,
}

pub struct Target<'a> {
    slots: Vec<Slot>,
    ops: Ops<'a>,
    bank: Rc<Bank<'a>>,
    cursor: usize,
    capacity: usize,
    valid: usize,
    state: cache::State,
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

    pub fn identity(&self) -> &str {
        &self.bank.identity
    }

    pub(crate) fn admission(&self) -> Option<&admission::Report> {
        self.state.admission()
    }

    fn observe(&self) -> Result<admission::Observation> {
        self.admission()
            .context("missing Inkling placement reservation")?
            .observe(admission::Sample::read(self.ops.device)?)
    }

    pub fn load(worker: &'a Worker<'_>, path: &std::path::Path, capacity: usize) -> Result<Self> {
        Self::load_lanes(worker, path, capacity, 1)?
            .pop()
            .context("missing target lane")
    }

    /// Single-device worker. Each lane owns its own workspace and history;
    /// releasing one cannot release the cohort's reservation.
    pub fn load_lanes(
        worker: &'a Worker<'_>,
        path: &std::path::Path,
        capacity: usize,
        lanes: usize,
    ) -> Result<Vec<Self>> {
        Self::place(worker, path, capacity, lanes, false)
    }

    fn place(
        worker: &'a Worker<'_>,
        path: &std::path::Path,
        capacity: usize,
        lanes: usize,
        bundled: bool,
    ) -> Result<Vec<Self>> {
        ensure!((1..=1 << 20).contains(&capacity), "invalid target context");
        ensure!((1..=4).contains(&lanes), "invalid Inkling slot count");
        let d = worker.device;
        let set = VerifiedSet::open(path)?;
        let lease = admission::reserve(d, path, &set, capacity, lanes, bundled)?;
        let queue = admission::Queue::new(d, Some(&lease));
        let pool = cache::Pool::new(Some(lease), lanes);
        let targets = mlx_native::metal::objc::rc::autoreleasepool(|| {
            let (shared, layers) = load::physical_weights(d, &set)?;
            let draft = bundled
                .then(|| draft::Model::load(d, &set, &shared))
                .transpose()?;
            let bank = Rc::new(Bank {
                identity: set.identity,
                shared,
                layers,
                draft,
                _queue: queue,
            });
            (0..lanes)
                .map(|_| Self::new(worker, Rc::clone(&bank), Rc::clone(&pool), capacity, VOCAB))
                .collect::<Result<Vec<_>>>()
        })?;
        // All lanes share one reservation. Check actual growth once after
        // placing the entire cohort and before publishing any lane.
        targets[0].observe()?;
        Ok(targets)
    }

    fn new(
        worker: &'a Worker<'_>,
        bank: Rc<Bank<'a>>,
        pool: Rc<cache::Pool>,
        capacity: usize,
        valid: usize,
    ) -> Result<Self> {
        let width = bank.shared.width();
        let mut slots = Vec::with_capacity(48);
        // Allocation order is cache order. Coda slots precede repeated passes.
        let mut visits = VisitPlan::reference().0;
        visits.sort_unstable_by_key(|v| v.cache_slot);
        for visit in visits {
            ensure!(
                visit.cache_slot as usize == slots.len(),
                "repeated target cache slot"
            );
            slots.push(Slot::new(worker.device, width, visit, capacity)?);
        }
        Ok(Self {
            state: cache::State::new(pool, &bank.identity, capacity, valid, &slots)?,
            bank,
            slots,
            ops: Ops::new(worker, width)?,
            cursor: 0,
            capacity,
            valid,
        })
    }

    pub fn token(&mut self, token: u32) -> Result<Row> {
        self.advance(token, &mut Trace::default())
    }

    fn advance(&mut self, token: u32, trace: &mut Trace) -> Result<Row> {
        self.step(token, trace, true)?
            .context("missing Inkling head")
    }

    fn step(&mut self, token: u32, trace: &mut Trace, emit: bool) -> Result<Option<Row>> {
        self.transaction(token, |target| {
            target
                .evaluate(token as usize, trace, emit)?
                .map(|captures| target.head(captures, trace))
                .transpose()
        })
    }

    fn transaction<T>(
        &mut self,
        token: u32,
        evaluate: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.state.check(&self.slots, self.cursor)?;
        ensure!(self.cursor < self.capacity, "Inkling context exhausted");
        ensure!(
            (token as usize) < self.valid,
            "padding or invalid Inkling token"
        );
        self.state.begin(&self.slots, self.cursor)?;
        let result = mlx_native::metal::objc::rc::autoreleasepool(|| evaluate(self));
        match result {
            Ok(row) => {
                self.state.publish(&mut self.slots, &mut self.cursor, token);
                Ok(row)
            }
            Err(error) => {
                self.state
                    .abort(&mut self.slots, self.cursor)
                    .with_context(|| format!("rollback after {error:#}"))?;
                Err(error)
            }
        }
    }

    fn embedding(&self, token: usize) -> Result<Vec<f32>> {
        let width = self.bank.shared.width();
        let start = token * width;
        let table = self
            .bank
            .shared
            .get("token_embd.weight")?
            .as_slice::<bf16>()?;
        let embedding: Vec<_> = table[start..start + width]
            .iter()
            .map(|v| v.to_f32())
            .collect();
        let mut live = rms(&embedding);
        for (x, g) in live.iter_mut().zip(
            self.bank
                .shared
                .get("token_embd_norm.weight")?
                .as_slice::<bf16>()?,
        ) {
            *x = bf(*x * g.to_f32());
        }
        Ok(live)
    }

    fn evaluate(
        &mut self,
        token: usize,
        trace: &mut Trace,
        emit: bool,
    ) -> Result<Option<[Vec<f32>; 4]>> {
        let mut live = self.embedding(token)?;
        let mut blocks = Vec::with_capacity(4);
        let mut bank = None;
        let mut taps = Vec::new();
        for (logical, v) in VisitPlan::reference().0.into_iter().enumerate() {
            if v.physical == 6 && v.pass > 1 {
                bank = Some(restart(&mut blocks, &mut live)?);
            }
            if emit && TAPS.contains(&(logical as u32)) {
                taps.push(live.clone());
            }
            let w = &self.bank.layers[v.physical as usize];
            let slot = &mut self.slots[v.cache_slot as usize];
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
        // A text-only prefix needs all visit writes but no output projection
        // or draft captures. The final row still returns the full vocabulary.
        if !emit {
            return Ok(None);
        }
        let terminal = depth::terminal(&mut self.ops, &self.bank.shared, &live, &blocks)?;
        taps.push(terminal);
        Ok(Some(
            taps.try_into()
                .map_err(|_| anyhow::anyhow!("missing target capture"))?,
        ))
    }

    fn head(&mut self, captures: [Vec<f32>; 4], trace: &mut Trace) -> Result<Row> {
        let projected =
            self.ops
                .linear(self.bank.shared.get("output.weight")?, &captures[3], false)?;
        let logits = finish_head(projected, self.valid)?;
        let row = Row { logits, captures };
        if trace.enabled() {
            trace.path = format!("target{}", self.cursor);
            trace.record("captures", &vecs(&row.captures));
            trace.record("logits", &row.logits);
            trace.ints("greedy", &[row.greedy() as i64]);
        }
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
        slot.matches(v, position) && v.physical as usize == w.physical(),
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
        slot.cursor() == position && result.iter().all(|x| x.is_finite()),
        "invalid visit result"
    );
    Ok(result)
}

#[derive(Default)]
struct Trace {
    path: String,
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

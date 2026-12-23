//! B2 arithmetic control for serial and joint lanes. Immutable physical weights are shared across
//! lanes; each lane publishes all visit histories at one token boundary.
//! Resource admission does not establish H activation or product qualification.
use super::{experts, vision::Tower};
use crate::arch::entries::inkling2_loop::{Visit, VisitPlan, TAPS};
use crate::convert::arch::inkling2_loop::{profile, VerifiedSet};
use admission::Route;
use anyhow::{ensure, Context, Result};
use half::bf16;
use mlx_native::{ops::inkling_state as state, DType, KernelRegistry, MlxBuffer, MlxDevice};
use std::{cell::RefCell, rc::Rc, task::Poll, time::Instant};

pub mod admission;
mod cache;
mod calibration;
pub use cache::{recovery, Checkpoint};
pub(crate) use calibration::Calibration;

mod depth;
pub mod draft;
#[cfg(test)]
mod graft;
pub mod joint;
mod load;
mod moe;
mod ops;
mod packed;
mod public;
pub use packed::ProfileTarget;
#[cfg(test)]
mod profile_proof;
#[cfg(test)]
mod proof;
#[cfg(test)]
mod public_proof;
mod sequence;
mod steering;
mod tile;
use load::Weights;
use ops::*;
use sequence::Slot;

const WIDTH: usize = 2304;
const VOCAB: usize = 200058;

/// Keep compiled pipelines for the lifetime of the serial Metal worker.
/// The worker shares dispatch metadata and a packed workspace, not lane history.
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
    tokenizer_identity: Option<String>,
    _public_draft: Option<draft::Public>,
    glp: Option<steering::Plan>,
    shared: Weights,
    layers: Vec<Weights>,
    // The reduced B2 fixture uses host depth instead.
    depth: Option<state::ordered::gate::Controller>,
    draft: Option<draft::Model>,
    // At most one in-flight joint batch on this worker, independent of lane order.
    joint: RefCell<joint::Scratch>,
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
    pending: Option<Pending>,
    tile: Option<Box<tile::Tile>>,
    #[cfg(test)]
    public_capture: Option<public_proof::Capture>,
}

/// Number of attention, FFN and head stages completed by this call.
/// A pending row has not advanced any visit's public cursor.
pub struct Slice<T = Row> {
    pub stages: usize,
    pub result: Poll<Option<T>>,
}

enum InputKey {
    Text(u32),
    Image([u8; 32]),
}

struct Pending {
    input: InputKey,
    emit: bool,
    logical: usize,
    live: Vec<f32>,
    blocks: Vec<Vec<f32>>,
    bank: Option<Vec<Vec<f32>>>,
    taps: Vec<Vec<f32>>,
    ffn: Option<Attention>,
    prepared: Option<Box<sequence::native::chain::Prepared>>,
}

impl Pending {
    fn new(input: InputKey, live: Vec<f32>, emit: bool) -> Self {
        Self {
            input,
            emit,
            logical: 0,
            live,
            blocks: Vec::with_capacity(4),
            bank: None,
            taps: if emit {
                Vec::with_capacity(4)
            } else {
                Vec::new()
            },
            ffn: None,
            prepared: None,
        }
    }

    fn enter(&mut self, v: Visit) -> Result<()> {
        // Both single-stage and packed re-entry abandon a prepared solo
        // submission before reusing any of this row's mutable scratch.
        self.prepared = None;
        if v.physical == 6 && v.pass > 1 {
            self.bank = Some(restart(&mut self.blocks, &mut self.live)?);
        }
        if self.emit && TAPS.contains(&(self.logical as u32)) {
            self.taps.push(self.live.clone());
        }
        Ok(())
    }
}

struct Attention {
    residual: Vec<f32>,
    messages: Option<Vec<Vec<f32>>>,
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
        Ok(Self::place(worker, path, capacity, lanes, Route::Serial)?.0)
    }

    pub(crate) fn load_serving(
        worker: &'a Worker<'_>,
        path: &std::path::Path,
        capacity: usize,
        lanes: usize,
        queue: usize,
        glp: Option<crate::inference::glp::envelope::Envelope>,
    ) -> Result<(Vec<Self>, Tower)> {
        let glp = glp.map(steering::Plan::new).transpose()?;
        let (targets, tower) =
            Self::place(worker, path, capacity, lanes, Route::Serving { queue, glp })?;
        Ok((targets, tower.context("missing Inkling serving projector")?))
    }

    fn place(
        worker: &'a Worker<'_>,
        path: &std::path::Path,
        capacity: usize,
        lanes: usize,
        route: Route,
    ) -> Result<(Vec<Self>, Option<Tower>)> {
        let bundled = matches!(route, Route::Bundled);
        ensure!((1..=1 << 20).contains(&capacity), "invalid target context");
        ensure!((1..=4).contains(&lanes), "invalid Inkling slot count");
        let d = worker.device;
        let set = VerifiedSet::open(path)?;
        let lease = admission::reserve(d, path, &set, capacity, lanes, &route)?;
        let queue = admission::Queue::new(d, Some(&lease));
        let pool = cache::Pool::new(Some(lease), lanes);
        let (targets, tower) = mlx_native::metal::objc::rc::autoreleasepool(|| -> Result<_> {
            // Read both from one immutable generation. physical_weights
            // validates the full retained set again after placement.
            let (tower, glp) = if let Route::Serving { glp, .. } = route {
                let tower = Tower::from_set(&set)?;
                ensure!(
                    tower.device().registry_id() == d.registry_id(),
                    "Inkling projector device mismatch"
                );
                (Some(tower), glp)
            } else {
                (None, None)
            };
            let (shared, layers) = load::physical_weights(d, &set, bundled)?;
            let draft = bundled
                .then(|| draft::Model::load(d, &set, &shared))
                .transpose()?;
            let bank = Rc::new(Bank {
                identity: set.identity,
                tokenizer_identity: None,
                _public_draft: None,
                glp,
                depth: Some(state::ordered::gate::Controller::new(d)?),
                shared,
                layers,
                draft,
                joint: RefCell::default(),
                _queue: queue,
            });
            let targets = (0..lanes)
                .map(|_| Self::new(worker, Rc::clone(&bank), Rc::clone(&pool), capacity, VOCAB))
                .collect::<Result<Vec<_>>>()?;
            Ok((targets, tower))
        })?;
        // All lanes share one reservation. Check actual growth once after
        // placing the entire cohort and before publishing any lane.
        targets[0].observe()?;
        Ok((targets, tower))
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
        if let Some(plan) = &bank.glp {
            plan.attach(&mut slots);
        }
        Ok(Self {
            state: cache::State::new(pool, &bank, capacity, valid, &slots)?,
            bank,
            slots,
            ops: Ops::new(worker, width)?,
            pending: None,
            tile: None,
            #[cfg(test)]
            public_capture: None,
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
        self.begin_row(token, emit)?;
        match self.run(trace, usize::MAX, None, Self::head)?.result {
            Poll::Ready(row) => Ok(row),
            Poll::Pending => unreachable!("unbounded step must finish"),
        }
    }

    /// A pending row or prompt tile excludes mutation until publication or cancellation.
    pub fn begin_row(&mut self, token: u32, emit: bool) -> Result<()> {
        self.state.check(&self.slots, self.cursor)?;
        ensure!(self.cursor < self.capacity, "Inkling context exhausted");
        ensure!(
            (token as usize) < self.valid,
            "padding or invalid Inkling token"
        );
        let live = self.embedding(token as usize)?;
        self.begin_input(InputKey::Text(token), live, emit)
    }

    /// The paired projector supplies an already normalized embedding.
    pub(crate) fn begin_image_row(&mut self, row: &[f32], emit: bool) -> Result<()> {
        use sha2::{Digest, Sha256};
        self.state.check(&self.slots, self.cursor)?;
        ensure!(self.cursor < self.capacity, "Inkling context exhausted");
        ensure!(
            row.len() == WIDTH
                && row
                    .iter()
                    .all(|x| x.is_finite() && x.to_bits() & 0xffff == 0),
            "expected one projected Inkling BF16 row"
        );
        let hash = Sha256::digest(bytemuck::cast_slice(row));
        self.begin_input(InputKey::Image(hash.into()), row.to_vec(), emit)
    }

    fn begin_input(&mut self, input: InputKey, live: Vec<f32>, emit: bool) -> Result<()> {
        self.state.begin(&self.slots, self.cursor)?;
        self.pending = Some(Pending::new(input, live, emit));
        Ok(())
    }

    pub fn cancel_row(&mut self) -> Result<()> {
        if let Some(tile) = self.tile.take() {
            return tile.cancel(self);
        }
        self.pending.take().context("no pending Inkling row")?;
        self.state.abort(&mut self.slots, self.cursor)
    }

    /// Yield only between completed native submissions.
    pub fn resume_row(&mut self, stages: usize, until: Instant) -> Result<Slice> {
        ensure!(stages > 0, "empty Inkling stage budget");
        if let Some(tile) = self.tile.take() {
            return tile.resume(self, stages, || Instant::now() < until);
        }
        self.run(&mut Trace::default(), stages, Some(until), Self::head)
    }

    // The terminal consumer, including any bundled draft writes, runs
    // inside the target journal and must succeed before publishing the row.
    fn run<T>(
        &mut self,
        trace: &mut Trace,
        stages: usize,
        until: Option<Instant>,
        complete: impl FnOnce(&mut Self, [Vec<f32>; 4], &mut Trace) -> Result<T>,
    ) -> Result<Slice<T>> {
        ensure!(stages > 0, "empty Inkling stage budget");
        let mut pending = self.pending.take().context("no pending Inkling row")?;
        let result = mlx_native::metal::objc::rc::autoreleasepool(|| {
            self.evaluate(&mut pending, trace, stages, until, complete)
        });
        match result {
            Ok(slice) => {
                if slice.result.is_ready() {
                    self.state
                        .publish(&mut self.slots, &mut self.cursor, pending.input);
                } else {
                    self.pending = Some(pending);
                }
                Ok(slice)
            }
            Err(error) => {
                drop(pending);
                self.state
                    .abort(&mut self.slots, self.cursor)
                    .with_context(|| format!("rollback after {error:#}"))?;
                Err(error)
            }
        }
    }

    fn embedding(&self, token: usize) -> Result<Vec<f32>> {
        let width = self.bank.shared.width();
        let embedding = if let Some(matrix) = self.bank.shared.matrices.get("token_embd.weight") {
            matrix.row(token)?
        } else {
            let start = token * width;
            let table = self.bank.shared.get("token_embd.weight")?.as_slice::<bf16>()?;
            table[start..start + width].iter().map(|v| v.to_f32()).collect()
        };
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

    fn evaluate<T>(
        &mut self,
        p: &mut Pending,
        trace: &mut Trace,
        budget: usize,
        until: Option<Instant>,
        complete: impl FnOnce(&mut Self, [Vec<f32>; 4], &mut Trace) -> Result<T>,
    ) -> Result<Slice<T>> {
        let plan = VisitPlan::reference().0;
        let mut stages = 0;
        while stages < budget && until.is_none_or(|end| Instant::now() < end) {
            let logical = p.logical;
            let mut count = ((budget - stages) / 2)
                .min(plan.len() - logical)
                .min(sequence::native::chain::VISITS);
            if let Some(glp) = &self.bank.glp {
                count = count.min(glp.unmodified_span(logical));
            }
            // The alternate MX down product needs sorted, decoded host rows.
            // End the command chain before its first visit.
            if self.ops.overlay_inputs.is_some() {
                count = plan[logical..logical + count]
                    .iter()
                    .take_while(|v| {
                        self.bank.layers[v.physical as usize]
                            .matrix(profile::DOWN)
                            .is_none()
                    })
                    .count();
            }
            if count >= 2 && p.ffn.is_none() && !trace.enabled() && self.bank.depth.is_some() {
                let solo = stages == 0 && budget == 2 * sequence::native::chain::VISITS;
                stages += sequence::native::chain::run(self, p, count, until, solo).with_context(
                    || format!("position {} joined span from {logical}", self.cursor),
                )?;
                if p.logical == plan.len() && !p.emit {
                    return Ok(Slice {
                        stages,
                        result: Poll::Ready(None),
                    });
                }
                continue;
            }
            stages += 1;
            if logical == plan.len() {
                let terminal =
                    depth::terminal(&mut self.ops, &self.bank.shared, &p.live, &p.blocks)?;
                p.taps.push(terminal);
                let taps = std::mem::take(&mut p.taps)
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("missing target capture"))?;
                return Ok(Slice {
                    stages,
                    result: Poll::Ready(Some(complete(self, taps, trace)?)),
                });
            }
            let v = plan[logical];
            let w = &self.bank.layers[v.physical as usize];
            let slot = &mut self.slots[v.cache_slot as usize];
            if let Some(attention) = p.ffn.take() {
                p.live = finish(
                    &mut self.ops,
                    w,
                    slot,
                    self.cursor,
                    attention,
                    &p.blocks,
                    trace,
                )
                .with_context(|| format!("position {} visit {logical} {v:?} FFN", self.cursor))?;
            } else if stages < budget
                && w.width() == WIDTH
                && self.bank.depth.is_some()
                && !trace.enabled()
                && self.ops.overlay_inputs.is_none()
                && slot.steering.is_none()
            {
                ensure!(
                    slot.matches(v, self.cursor) && v.physical as usize == w.physical(),
                    "visit owner or cursor mismatch"
                );
                p.enter(v)?;
                #[cfg(test)]
                if let Some(capture) = &mut self.public_capture {
                    capture.input(
                        self.cursor,
                        logical,
                        v,
                        &p.live,
                        &p.blocks,
                        if v.pass > 1 { p.bank.as_deref() } else { None },
                    )?;
                }
                let depth = self
                    .bank
                    .depth
                    .as_ref()
                    .context("missing Inkling depth map")?;
                slot.joined(&mut self.ops, w, depth, p, until, trace)
                    .with_context(|| {
                        format!("position {} visit {logical} {v:?} joined", self.cursor)
                    })?;
                if p.ffn.is_some() {
                    continue;
                }
                stages += 1;
            } else {
                p.enter(v)?;
                #[cfg(test)]
                if let Some(capture) = &mut self.public_capture {
                    capture.input(
                        self.cursor,
                        logical,
                        v,
                        &p.live,
                        &p.blocks,
                        if v.pass > 1 { p.bank.as_deref() } else { None },
                    )?;
                }
                if trace.enabled() {
                    trace.path = format!(
                        "target{}/visit{logical:02}.p{}.pass{}.slot{}",
                        self.cursor, v.physical, v.pass, v.cache_slot
                    );
                }
                let incoming = if v.pass > 1 { p.bank.as_deref() } else { None };
                let attention = attend(
                    &mut self.ops,
                    w,
                    v,
                    slot,
                    self.cursor,
                    std::mem::take(&mut p.live),
                    &mut p.blocks,
                    incoming,
                    trace,
                )
                .with_context(|| format!("position {} visit {logical} {v:?}", self.cursor))?;
                p.ffn = Some(attention);
                continue;
            }
            #[cfg(test)]
            if let Some(capture) = &mut self.public_capture {
                capture.output(self.cursor, logical, &p.live)?;
            }
            p.logical += 1;
            if p.logical == plan.len() && !p.emit {
                return Ok(Slice {
                    stages,
                    result: Poll::Ready(None),
                });
            }
        }
        Ok(Slice {
            stages,
            result: Poll::Pending,
        })
    }

    fn project_head(&mut self, state: &[f32]) -> Result<Vec<f32>> {
        let shared = &self.bank.shared;
        let projected = if shared.matrices.contains_key("output.weight") {
            floats(&self.ops.head(shared, std::iter::once(Ok(state)))?)?
        } else if let Some(head) = shared.classifier.as_deref() {
            floats(&self.ops.packed_head(head, std::iter::once(Ok(state)))?)?
        } else {
            self.ops.linear(shared.get("output.weight")?, state, false)?
        };
        finish_head(projected, self.valid)
    }

    fn head(&mut self, captures: [Vec<f32>; 4], trace: &mut Trace) -> Result<Row> {
        let logits = self.project_head(&captures[3])?;
        let row = Row { logits, captures };
        #[cfg(test)]
        if let Some(capture) = &mut self.public_capture {
            capture.row(self.cursor, &row)?;
        }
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
    use rayon::prelude::*;
    ensure!(projected.len() >= valid, "truncated target head");
    projected.truncate(valid);
    projected
        .par_chunks_mut(16 * 1024)
        .try_for_each(|chunk| -> Result<()> {
            for x in chunk {
                ensure!(x.is_finite(), "nonfinite target projection");
                *x = (*x / 30.).tanh() * 30.;
            }
            Ok(())
        })?;
    Ok(projected)
}

// At each previous pass exit: [prelude block, saved restart, middle block].
// Preserve only the prelude in the new depth stack. The two prior pass outputs
// become the message bank; the restart itself is never a message.
fn restart<T>(blocks: &mut Vec<T>, live: &mut T) -> Result<Vec<T>> {
    ensure!(blocks.len() == 3, "incomplete core depth stack");
    let middle = blocks.pop().unwrap();
    let previous = std::mem::replace(live, blocks.pop().unwrap());
    Ok(vec![middle, previous])
}

#[allow(clippy::too_many_arguments)]
fn attend(
    o: &mut Ops<'_>,
    w: &Weights,
    v: Visit,
    slot: &mut Slot,
    position: usize,
    live: Vec<f32>,
    blocks: &mut Vec<Vec<f32>>,
    bank: Option<&[Vec<f32>]>,
    trace: &mut Trace,
) -> Result<Attention> {
    ensure!(
        slot.matches(v, position) && v.physical as usize == w.physical(),
        "visit owner or cursor mismatch"
    );
    ensure!(bank.is_some() == (v.pass > 1), "wrong message pass");
    trace.record("live", &live);
    trace.ints("blocks", &[blocks.len() as i64]);
    let (inputs, messages) = depth::prepare(o, w, &live, blocks, bank, trace)?;
    let mut write = sequence::native::Writeback::row(o.device, &live)?;
    slot.attend(o, w, depth::Streams::Host(inputs), &mut write, trace)?;
    let residual = floats(&write.result)?;
    if v.physical % 6 == 0 {
        blocks.push(live);
    }
    Ok(Attention { residual, messages })
}

fn finish(
    o: &mut Ops<'_>,
    w: &Weights,
    slot: &mut Slot,
    position: usize,
    attention: Attention,
    blocks: &[Vec<f32>],
    trace: &mut Trace,
) -> Result<Vec<f32>> {
    let Attention { residual, messages } = attention;
    let x = depth::ffn(o, w, &residual, blocks, messages.as_deref(), trace)?;
    let mut write = sequence::native::Writeback::row(o.device, &residual)?;
    slot.experts(o, w, &mut write, depth::Ffn::Host(x), trace)?;
    let result = floats(&write.result)?;
    ensure!(
        slot.cursor() == position && result.iter().all(|x| x.is_finite()),
        "invalid visit result"
    );
    Ok(result)
}

#[derive(Default)]
struct Trace {
    path: String,
    // Requested for a single split FFN only, independent of the test tape.
    ffn_writer: Option<Vec<f32>>,
    #[cfg(test)]
    tape: Option<proof::Tape>,
    #[cfg(test)]
    imatrix: Option<(
        usize,
        crate::convert::arch::inkling2_loop::profile::Calibration,
    )>,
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

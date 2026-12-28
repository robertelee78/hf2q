//! B2 arithmetic control for serial and joint lanes. Immutable physical weights are shared across
//! lanes; each lane publishes all visit histories at one token boundary.
//! Resource admission does not establish H activation or product qualification.
use super::{experts, vision::Tower};
use crate::arch::entries::inkling2_loop::{Visit, VisitPlan};
use crate::convert::arch::inkling2_loop::VerifiedSet;
use admission::Route;
use anyhow::{ensure, Context, Result};
use half::bf16;
use mlx_native::{ops::inkling_state as state, DType, KernelRegistry, MlxBuffer, MlxDevice};
use std::{cell::RefCell, rc::Rc, task::Poll, time::Instant};

pub mod admission;
mod cache;
mod calibration;
pub use cache::recovery;
pub(crate) use calibration::Calibration;

mod depth;
pub mod draft;
mod flight;
pub(crate) mod graph;
mod load;
mod moe;
mod ops;
mod planes;
mod public;
mod sequence;
mod steering;
mod tile;
mod wide;
use load::Weights;
use ops::*;
use sequence::Slot;
use wide::Reading;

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
    glp: Option<steering::Plan>,
    shared: Weights,
    layers: Vec<Weights>,
    // The reduced B2 fixture uses host depth instead.
    depth: Option<state::ordered::gate::Controller>,
    // The one writing graph of this worker, for all conversations.
    graph: RefCell<graph::Graph>,
    draft: RefCell<Option<draft::Drafter>>,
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
    // Rows after the cursor that the last window computed for proposals.
    ahead: graph::Ahead,
    // Rows of the last window that this conversation kept, for the drafter.
    kept: Option<(u64, draft::Kept)>,
    memory: Option<draft::Memory>,
    tile: Option<Box<tile::Tile>>,
    space: Option<Box<tile::Space>>,
    // Prompt tiles use the tensor attention.
    reading: Reading,
    prompt_rows: usize,
    // Rows of the next text tile when it takes two at once, and the most that
    // memory is reserved for.
    joined: Option<usize>,
    /// Positions to keep inside the next tile, and those that the last one kept.
    borders: Vec<recovery::Border>,
    passed: Vec<recovery::Border>,
    /// The end of the prompt, if the next tile gets there.
    finish: Option<recovery::Border>,
    widest_rows: usize,
    tall: bool,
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

/// A row whose replaced cache cells are saved, ready for the writing graph.
struct Pending {
    input: InputKey,
    /// The row asks for scores.
    emit: bool,
    live: Vec<f32>,
    /// Tokens that may follow, with their input rows.
    proposals: Vec<(u32, Vec<f32>)>,
}

pub struct Row {
    pub logits: Vec<f32>,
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
    /// Names the arithmetic of the source bundle in saved conversations. It
    /// changes with the kernels, so that no state of other kernels resumes.
    pub const ARITHMETIC: &'static str = "inkling2-source-bundle-v2";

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
        Ok(Self::place(
            worker,
            VerifiedSet::open(path)?,
            path,
            capacity,
            lanes,
            Route::Serial,
        )?
        .0)
    }

    pub(crate) fn load_serving(
        worker: &'a Worker<'_>,
        path: &std::path::Path,
        capacity: usize,
        lanes: usize,
        queue: usize,
        glp: impl FnOnce(
            &mlx_native::gguf::GgufFile,
        ) -> Result<Option<crate::inference::glp::envelope::Envelope>>,
    ) -> Result<(Vec<Self>, Tower)> {
        let set = VerifiedSet::open(path)?;
        let glp = glp(&set.text)?.map(steering::Plan::new).transpose()?;
        let (targets, tower) = Self::place(
            worker,
            set,
            path,
            capacity,
            lanes,
            Route::Serving { queue, glp },
        )?;
        Ok((targets, tower.context("missing Inkling serving projector")?))
    }

    fn place(
        worker: &'a Worker<'_>,
        set: VerifiedSet,
        path: &std::path::Path,
        capacity: usize,
        lanes: usize,
        route: Route,
    ) -> Result<(Vec<Self>, Option<Tower>)> {
        ensure!((1..=1 << 20).contains(&capacity), "invalid target context");
        ensure!((1..=4).contains(&lanes), "invalid Inkling slot count");
        let d = worker.device;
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
            let (shared, layers) = load::place(d, &set)?;
            let graph = graph::Graph::new(
                d,
                &mut worker.registry.borrow_mut(),
                graph::ROWS,
                &shared,
                glp.as_ref(),
            )?;
            let bank = Rc::new(Bank {
                identity: set.identity,
                tokenizer_identity: None,
                glp,
                depth: Some(state::ordered::gate::Controller::new(d)?),
                shared,
                layers,
                graph: RefCell::new(graph),
                draft: RefCell::new(None),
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
        eprintln!("Inkling 2 Mini: this source bundle writes without its draft block");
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
        bank.graph.borrow().attach(&mut slots);
        // Admission allowed for the tiles of the wide kernels, or for the
        // narrow ones where the kernels cannot run.
        let plan = pool.plan();
        let reading = plan.map_or(Reading::Narrow, |plan| plan.reading);
        let prompt_rows = plan.map_or(Self::PREFILL_ROWS, |plan| plan.prompt_rows);
        let widest_rows = plan.map_or(prompt_rows, |plan| plan.widest_rows);
        Ok(Self {
            reading,
            prompt_rows,
            joined: None,
            borders: Vec::new(),
            passed: Vec::new(),
            finish: None,
            widest_rows,
            tall: plan.is_some_and(|plan| plan.tall),
            state: cache::State::new(pool, &bank, capacity, valid, &slots)?,
            bank,
            slots,
            ops: Ops::new(worker)?,
            pending: None,
            ahead: Default::default(),
            kept: None,
            memory: None,
            tile: None,
            space: None,
            cursor: 0,
            capacity,
            valid,
        })
    }

    pub fn token(&mut self, token: u32) -> Result<Row> {
        self.step(token, true)?.context("missing Inkling head")
    }

    fn step(&mut self, token: u32, emit: bool) -> Result<Option<Row>> {
        self.begin_row(token, emit)?;
        self.finish_row()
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
    pub(crate) fn begin_image_row(&mut self, key: [u8; 32], row: &[f32], emit: bool) -> Result<()> {
        self.state.check(&self.slots, self.cursor)?;
        ensure!(self.cursor < self.capacity, "Inkling context exhausted");
        ensure!(
            row.len() == WIDTH
                && row
                    .iter()
                    .all(|x| x.is_finite() && x.to_bits() & 0xffff == 0),
            "expected one projected Inkling BF16 row"
        );
        self.begin_input(InputKey::Image(key), row.to_vec(), emit)
    }

    fn begin_input(&mut self, input: InputKey, live: Vec<f32>, emit: bool) -> Result<()> {
        self.give_space();
        self.state.begin(&self.slots, self.cursor)?;
        self.ahead = Default::default();
        self.pending = Some(Pending {
            input,
            emit,
            live,
            proposals: Vec::new(),
        });
        Ok(())
    }

    /// Whether a failed row or tile was put back, and only its values were at
    /// fault. The lane can go on then; an error of the GPU ends the worker.
    pub(crate) fn recovered(&self, error: &anyhow::Error) -> bool {
        self.tile.is_none()
            && self.pending.is_none()
            && self.state.check(&self.slots, self.cursor).is_ok()
            && !error.chain().any(|e| e.is::<mlx_native::MlxError>())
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
        let row = self.finish_row()?;
        // The next window replaces the row, so the drafter reads it now.
        draft::remember(self);
        Ok(Slice {
            stages: 1,
            result: Poll::Ready(row),
        })
    }

    fn embedding(&self, token: usize) -> Result<Vec<f32>> {
        let mut live = vec![0.; self.bank.shared.width()];
        self.embeddings(&[token as u32], &mut live)?;
        Ok(live)
    }

    /// The normalized embeddings of `tokens`, one after the other. The GPU
    /// waits for those of a tile, so all cores share them.
    fn embeddings(&self, tokens: &[u32], live: &mut [f32]) -> Result<()> {
        use rayon::prelude::*;
        let shared = &self.bank.shared;
        let width = shared.width();
        ensure!(
            live.len() == tokens.len() * width,
            "invalid Inkling embedding rows"
        );
        let packed = shared.matrices.get("token_embd.weight");
        let packed = packed.map(load::public::Matrix::table).transpose()?;
        let plain = match packed {
            Some(_) => &[][..],
            None => shared.get("token_embd.weight")?.as_slice::<bf16>()?,
        };
        let gains = shared.get("token_embd_norm.weight")?.as_slice::<bf16>()?;
        let embed = |(&token, live): (&u32, &mut [f32])| -> Result<()> {
            let token = token as usize;
            let row = match &packed {
                Some(table) => table.row(token)?,
                None => {
                    let row = &plain[token * width..(token + 1) * width];
                    row.iter().map(|v| v.to_f32()).collect()
                }
            };
            for ((live, x), gain) in live.iter_mut().zip(normalized_values(&row)).zip(gains) {
                *live = bf(x * gain.to_f32());
            }
            Ok(())
        };
        if tokens.len() < 32 {
            return tokens.iter().zip(live.chunks_mut(width)).try_for_each(embed);
        }
        let rows = tokens.par_iter().zip(live.par_chunks_mut(width));
        rows.with_min_len(16).try_for_each(embed)
    }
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

/// Whether this file holds an Inkling 2 Mini that the runtime can load.
pub(crate) fn validate_public(file: &mlx_native::GgufFile) -> anyhow::Result<()> {
    load::public::validate(file).map(|_| ())
}

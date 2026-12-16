//! Local target-only measurement build, never enable for benchmark verdicts.
use anyhow::{ensure, Result};
use mlx_native::command_timeline as clock;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    fs::OpenOptions,
    io::{BufWriter, Write},
    os::unix::fs::OpenOptionsExt,
    path::PathBuf,
};

#[derive(Default, Serialize)]
struct Trace {
    marks: Vec<(&'static str, usize, f64)>,
    driver_marks: Vec<(&'static str, f64)>,
    windows: Vec<(usize, usize, f64)>,
    drains: Vec<(f64, f64)>,
    projections: Vec<(usize, usize, usize, bool, f64, f64, f64, f64)>,
    narrow: Vec<usize>,
    exchanged: Vec<usize>,
    // Confirmed (CPU) choices for replay, not provisional GPU top-k.
    routes: Vec<(usize, usize, [u8; 8])>,
    decisions: Vec<(f64, String)>,
    reads: Vec<super::ple::Timing>,
    #[serde(skip)]
    commands: Vec<clock::CommandTimeline>,
}
thread_local! {static TRACE:RefCell<Trace>=RefCell::default();}
pub(crate) const KV: u16 = 128;
pub(crate) const HEADS: u16 = 256;
pub(crate) const FOLD: u16 = 512;
pub(crate) const DIRECT: u16 = 1024;
pub(crate) const EXCHANGE: u16 = 2048;
pub(crate) const PIPE: u16 = 4096;
pub(crate) const STREAM: u16 = 8192;
pub(crate) const WIDE_QSA: u16 = 16384;

// Diagnostic binary only. One deck entry for each whole request; never
// switch while a slot, pending command or recovery branch is active.
pub(crate) const POOL: u16 = 1;
pub(crate) const GATE: u16 = 2;
pub(crate) const INPUT: u16 = 4;
pub(crate) const OUTPUT: u16 = 8;
pub(crate) const PREFIX: u16 = 16;
pub(crate) const ROWS: u16 = 32;
thread_local! {
    static ACTIVE:std::cell::Cell<u64>=const{std::cell::Cell::new(DEFAULT_MASK)};
    static OBSERVE:std::cell::Cell<bool>=const{std::cell::Cell::new(true)};
    static SEEN:std::cell::Cell<u64>=const{std::cell::Cell::new(0)};
    static FIRST_READ:std::cell::Cell<Option<super::ple::Timing>>=const{std::cell::Cell::new(None)};
}
#[inline]
pub(crate) fn enabled(bit: u16) -> bool {
    variant(u32::from(bit))
}
pub(super) const POOLS: u32 = 1 << 17;
pub(super) const PLE: u32 = 1 << 18;
pub(crate) fn reuse_backing() -> bool {
    experiment(REUSE_BACKING)
}
pub(crate) fn wide256() -> bool {
    variant(1 << 24)
}
pub(super) const TAIL: u32 = 1 << 19;
pub(super) const DEEP_OUT: u32 = 1 << 20;
pub(super) const SIBLINGS: u32 = 1 << 21;
pub(super) const STACK_ROUTE: u32 = 1 << 22;
pub(super) const JOIN: u32 = 1 << 23;
const DEFAULT_MASK: u64 = u64::MAX;
pub(super) const QSA_SCRATCH: u64 = 1 << 62;
pub(super) const FUSE_GATE: u64 = 1 << 63;
pub(super) const PREFIX_FIVE: u64 = 1 << 59;
pub(super) const SCAN_MANY: u64 = 1 << 60;
pub(in super::super) fn scan(rows: usize) -> bool {
    rows > 1 && experiment(SCAN_MANY)
}
pub(super) const START_ZERO: u64 = 1 << 61;
pub(super) const TILE_OUT: u64 = 1 << 48;
pub(super) const TILE_Z: u64 = 1 << 49;
pub(super) const VECTOR_HEAD: u64 = 1 << 50;
pub(super) const TILE_ALPHA: u64 = 1 << 51;
pub(super) const TILE_KV: u64 = 1 << 52;
pub(super) const TILE_SIBLINGS: u64 = 1 << 53;
pub(super) const TILE_SHARED: u64 = 1 << 54;
pub(crate) fn vector_selector() -> bool {
    experiment(1 << 55)
}
pub(super) const FUSE_WRITER: u64 = 1 << 56;
pub(in super::super) fn reader_order(rows: usize) -> (bool, bool) {
    if rows == 1 {
        (experiment(1 << 27), experiment(1 << 57))
    } else {
        (false, false)
    }
}
pub(super) const TILE_SCALE: u64 = 1 << 58;
pub(super) const DEVICE_PLE: u64 = 1 << 42;
pub(super) const FULL_CHAIN: u64 = 1 << 43;
pub(super) const DELTA_EARLY: u64 = 1 << 44;
pub(super) const QSA_EARLY: u64 = 1 << 45;
pub(super) const OVERLAP_HEAD: u64 = 1 << 46;
pub(super) const PARALLEL_ROUTING: u64 = 1 << 47;
pub(super) const CHAIN_PLE: u64 = 1 << 32;
pub(super) const STAGE_ZERO: u64 = 1 << 33;
pub(super) const WIDE_PLE: u64 = 1 << 34;
pub(super) const WIDE_ZERO: u64 = 1 << 35;
pub(super) const FULL_GATE: u64 = 1 << 36;
pub(super) const FULL_DOWN: u64 = 1 << 37;
pub(super) const FIXED_DOWN: u64 = 1 << 38;
pub(super) const FIXED_READ: u64 = 1 << 39;
pub(super) const REUSE_BACKING: u64 = 1 << 40;
pub(super) const WIDE_STAGE: u64 = 1 << 41;
pub(super) const OUT_AHEAD: u32 = 1 << 25;
pub(super) const QUERY_AHEAD: u32 = 1 << 26;
pub(super) const DEEP_SIBLINGS: u32 = 1 << 28;
pub(super) const DOWN_AHEAD: u32 = 1 << 29;
pub(super) const CARRY: u32 = 1 << 30;
pub(super) const PREFILL_ROUTE: u32 = 1 << 31;
pub(super) fn variant(bit: u32) -> bool {
    experiment(bit.into())
}
#[inline]
pub(super) fn experiment(bit: u64) -> bool {
    SEEN.set(SEEN.get() | bit);
    ACTIVE.get() & bit != 0
}
pub(super) fn tiles() -> (bool, bool) {
    const DOWN: u64 = 1 << 15;
    const READ: u64 = 1 << 16;
    SEEN.set(SEEN.get() | DOWN | READ);
    (ACTIVE.get() & DOWN != 0, ACTIVE.get() & READ != 0)
}
pub(crate) struct Choice {
    index: usize,
    mask: u64,
    job: String,
    dir: PathBuf,
}
impl Choice {
    pub(crate) fn start(id: &str) -> Option<Self> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static AT: AtomicUsize = AtomicUsize::new(0);
        let dir = PathBuf::from(std::env::var_os("Q4_ARM_LOG")?);
        let index = AT.fetch_add(1, Ordering::Relaxed);
        let deck = std::env::var("Q4_ARM_DECK").unwrap();
        let choice = u64::from_str_radix(&deck[17 * index..17 * index + 16], 16).unwrap();
        OBSERVE.set(match deck.as_bytes()[17 * index + 16] {
            b't' => true,
            b'u' => false,
            _ => panic!("invalid Qwen4 trace marker"),
        });
        let mask = choice as u16;
        assert!(mask & EXCHANGE == 0 || mask & OUTPUT != 0);
        assert!(mask & STREAM == 0 || mask & (ROWS | SHARED) == (ROWS | SHARED));
        assert!(mask & WIDE_QSA == 0 || mask & STREAM != 0);
        assert!(mask & PIPE == 0 || mask & FOLD != 0);
        assert!(mask & FOLD == 0 || mask & HEADS != 0);
        assert!(mask & HEADS == 0 || mask & GATE != 0);
        ACTIVE.set(choice);
        SEEN.set(0);
        FIRST_READ.set(None);
        Some(Self {
            index,
            mask: choice,
            job: hex::encode(Sha256::digest(id.as_bytes())),
            dir,
        })
    }
    pub(crate) fn finish(self, ok: bool, traced: bool) -> Result<()> {
        let path = self.dir.join(format!("{:04}.json", self.index));
        let data = serde_json::json!({"index":self.index,"job":self.job,"mask":self.mask,"trace":traced,"seen":SEEN.get(),"ok":ok,"first_read":FIRST_READ.take()});
        ACTIVE.set(DEFAULT_MASK);
        OBSERVE.set(true);
        serde_json::to_writer(
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)?,
            &data,
        )?;
        Ok(())
    }
}
pub(crate) const SHARED: u16 = 64;

pub(super) fn routes(layer: usize, ids: &[i64]) {
    if matches!(layer, 1 | 3) && clock::enabled() {
        TRACE.with_borrow_mut(|t| {
            t.routes.push((
                t.windows.len(),
                layer,
                std::array::from_fn(|i| ids[i] as u8),
            ))
        });
    }
}

#[inline]
pub(crate) fn mark(name: &'static str, layer: usize) {
    if clock::enabled() {
        TRACE.with_borrow_mut(|t| t.marks.push((name, layer, clock::now_seconds())));
    }
}

pub(crate) fn window(start: usize, n: usize) {
    if clock::enabled() {
        TRACE.with_borrow_mut(|t| t.windows.push((start, n, clock::now_seconds())));
    }
}

pub(super) fn narrow_io() {
    if clock::enabled() {
        TRACE.with_borrow_mut(|t| t.narrow.push(t.projections.len()));
    }
}
pub(super) fn exchanged(bytes: usize) {
    if clock::enabled() {
        TRACE.with_borrow_mut(|t| t.exchanged.push(bytes));
    }
}

pub(super) fn projection(m: u32, n: u32, k: u32, bf16: bool, begin: f64, encode: f64, ready: f64) {
    if clock::enabled() {
        TRACE.with_borrow_mut(|t| {
            t.projections.push((
                m as usize,
                n as usize,
                k as usize,
                bf16,
                begin,
                encode,
                ready,
                clock::now_seconds(),
            ))
        });
    }
}

#[inline]
pub(super) fn now() -> f64 {
    if clock::enabled() {
        clock::now_seconds()
    } else {
        0.
    }
}

pub(super) fn read(timing: super::ple::Timing) {
    // Already timed by the reader on every arm. No additional clocks,
    // per-token logging or command instrumentation on the clean path.
    if FIRST_READ.get().is_none() {
        FIRST_READ.set(Some(timing));
    }
    if clock::enabled() {
        TRACE.with_borrow_mut(|t| t.reads.push(timing));
    }
}

pub(crate) fn decision(x: &[f32]) {
    if clock::enabled() {
        let begin = clock::now_seconds();
        let hash = hex::encode(Sha256::digest(bytemuck::cast_slice(x)));
        TRACE.with_borrow_mut(|t| {
            t.decisions.push((begin, hash));
            t.drains.push((begin, clock::now_seconds()));
        });
    }
}

// Only after a synchronous layer. Any extra wait invalidates the observation.
pub(super) fn retire() {
    if clock::enabled() {
        let begin = clock::now_seconds();
        TRACE.with_borrow_mut(|t| {
            t.commands.extend(clock::drain());
            t.driver_marks.extend(clock::drain_marks());
            t.drains.push((begin, clock::now_seconds()));
        });
    }
}

fn counters() -> [u64; 3] {
    [
        mlx_native::commit_count(),
        mlx_native::dispatch_count(),
        mlx_native::barrier_count(),
    ]
}

pub(crate) struct Session {
    path: PathBuf,
    initial: [u64; 3],
}
impl Session {
    pub(crate) fn begin(id: &str) -> Option<Self> {
        if !OBSERVE.get() {
            return None;
        }
        let dir = PathBuf::from(std::env::var_os("HF2Q_QWEN4_MEASURE")?);
        let path = dir.join(format!(
            "{}.jsonl",
            hex::encode(Sha256::digest(id.as_bytes()))
        ));
        let initial = counters();
        clock::set_enabled(true);
        mark("prefill", 0);
        Some(Self { path, initial })
    }
    pub(crate) fn finish(
        &self,
        prompt: &[u32],
        cached: usize,
        generated: &[u32],
        commit: bool,
    ) -> Result<()> {
        mark("finished", 0);
        let last = counters();
        retire();
        clock::set_enabled(false);
        let t = TRACE.take();
        let mut out = BufWriter::new(
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(&self.path)?,
        );
        let valid = commit
            && last[0] == self.initial[0] + t.commands.len() as u64
            && clock::dropped() == 0
            && clock::dropped_marks() == 0
            && t.commands.iter().all(|c| {
                c.completed
                    && !c.waited_in_drain
                    && c.gpu_start_s > 0.
                    && c.gpu_end_s > c.gpu_start_s
            });
        let header = serde_json::json!({"clock":"mach_absolute_seconds","before":self.initial,"after":last,"prompt":prompt,"cached":cached,"generated":generated,"commit":commit,"valid":valid,"drops":[clock::dropped(),clock::dropped_marks()]});
        writeln!(out, "{header}")?;
        serde_json::to_writer(&mut out, &t)?;
        writeln!(out)?;
        for c in t.commands {
            serde_json::to_writer(
                &mut out,
                &(
                    c.label,
                    c.encode_begin_s,
                    c.commit_begin_s,
                    c.commit_end_s,
                    c.kernel_start_s,
                    c.kernel_end_s,
                    c.gpu_start_s,
                    c.gpu_end_s,
                    c.wait_begin_s,
                    c.wait_end_s,
                    c.dispatches_at_commit,
                    c.barriers_at_commit,
                    c.completed,
                    c.waited_in_drain,
                ),
            )?;
            writeln!(out)?;
        }
        out.flush()?;
        ensure!(!commit || valid, "incomplete Qwen4 measurement");
        Ok(())
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        if clock::enabled() {
            clock::set_enabled(false);
            drop(clock::drain());
            drop(clock::drain_marks());
            drop(TRACE.take());
        }
    }
}

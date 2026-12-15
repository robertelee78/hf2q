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
    decisions: Vec<(f64, String)>,
    reads: Vec<super::ple::Timing>,
    #[serde(skip)]
    commands: Vec<clock::CommandTimeline>,
}
thread_local! {static TRACE:RefCell<Trace>=RefCell::default();}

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

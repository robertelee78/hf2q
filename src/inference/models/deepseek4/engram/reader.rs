//! Bounded CPU-only Engram gathers from the parser's retained tensor descriptor.
//!
//! Exclude the table before creating any device mappings. This reader cannot
//! revoke mappings that a caller has already made. Same-inode writes are not
//! supported; replacing or unlinking the public pathname is safe.
use half::bf16;
use mlx_native::gguf::{GgufFile, GgufRowDecoder, GgufRowWorkspace, ENGRAM_ROW_WIDTH};
use mlx_native::MlxError;
use std::fs::File;
use std::io;
use std::mem::size_of;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

mod background;
mod seen;
mod singleton;
pub(in crate::inference::models::deepseek4) use background::BackgroundRead;
use seen::Seen;
use singleton::Lane;

// A single contiguous range can leave a few readers doing all the disk I/O.
// Give each worker a sorted slice of every band. Scatter visits the same
// slices in selection order, so duplicate rows still cost one physical read.
#[derive(Clone, Copy)]
struct Bands {
    capacity: usize,
    step: usize,
}

impl Bands {
    fn ranges(self) -> impl Iterator<Item = Range<usize>> {
        (0..self.capacity)
            .step_by(self.step)
            .map(move |start| start..(start + self.step).min(self.capacity))
    }
}
pub const ENGRAM_TABLE_NAME: &str = "per_layer_token_embd.weight";
const WORKER_STACK_BYTES: usize = 256 * 1024;
const MAX_WORKERS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramIoPolicy {
    /// Through the file cache, unless this machine is short of memory. Asked
    /// again for every prompt, so the cache never competes with a model.
    Buffered,
    /// Darwin F_NOCACHE, explicitly refused on other platforms.
    NoCache,
}

#[derive(Clone, Copy, Debug)]
pub struct EngramReaderConfig {
    pub max_selected_rows: usize,
    pub workers: usize,
    pub io_policy: EngramIoPolicy,
}

impl EngramReaderConfig {
    // Prompt gathers and parked decode share the same partition budget.
    pub(crate) const FLASH1017_WORKERS: usize = 16;
}

impl Default for EngramReaderConfig {
    fn default() -> Self {
        Self {
            max_selected_rows: 2048 * 24,
            workers: 4,
            io_policy: EngramIoPolicy::Buffered,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum EngramReadError {
    #[error("Engram table must be excluded before device mapping")]
    TableNotExcluded,
    #[error("invalid Engram reader configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("Engram selection has {selected} rows, capacity is {capacity}")]
    Capacity { selected: usize, capacity: usize },
    #[error("Engram row {row} at selection {index} exceeds row count {row_count}")]
    RowOutOfRange {
        index: usize,
        row: u64,
        row_count: u64,
    },
    #[error("F_NOCACHE is supported only on Darwin")]
    NoCacheUnsupported,
    #[error("Engram read cancelled")]
    Cancelled,
    #[error("Engram reader worker panicked")]
    WorkerPanicked,
    #[error(transparent)]
    Native(#[from] MlxError),
    #[error(transparent)]
    Io(#[from] io::Error),
}

type Result<T, E = EngramReadError> = std::result::Result<T, E>;

/// Exact fixed application-owned storage, independent of table size and batch
/// length. Includes both decoded staging and selection-order output, every
/// index, native workspace, fixed handle slot and owner/control structure.
/// Allocator and standard-library thread/Arc bookkeeping are not included.
/// Thread stack reservations are reported separately; table residency is zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramStagingAllocation {
    pub selection_index_bytes: usize,
    pub selected_output_bytes: usize,
    pub worker_row_ids_bytes: usize,
    pub worker_output_bytes: usize,
    pub native_workspace_bytes: usize,
    pub fixed_control_bytes: usize,
    pub worker_stack_reservation_bytes: usize,
}

impl EngramStagingAllocation {
    pub fn staging_bytes(self) -> usize {
        self.selection_index_bytes
            + self.selected_output_bytes
            + self.worker_row_ids_bytes
            + self.worker_output_bytes
            + self.native_workspace_bytes
            + self.fixed_control_bytes
    }

    pub fn including_worker_stacks_bytes(self) -> usize {
        self.staging_bytes() + self.worker_stack_reservation_bytes
    }
}

#[derive(Clone, Copy)]
struct Selection {
    row: u64,
    output_index: usize,
}

struct WorkerStaging {
    rows: Box<[u64]>,
    values: Box<[bf16]>,
    row_count: usize,
    workspace: GgufRowWorkspace,
}

struct Cancellation {
    cancelled: AtomicBool,
}

impl Cancellation {
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

// Also cancels peers on unwinding. The reader still owns and joins all handles.
struct CancelOnFailure<'a> {
    cancellation: &'a Cancellation,
    succeeded: bool,
}

impl Drop for CancelOnFailure<'_> {
    fn drop(&mut self) {
        if !self.succeeded {
            self.cancellation.cancel();
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // A worker panic can poison its workspace, but the next batch overwrites
    // its complete selected range. Retaining that allocation permits reuse.
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn apply_policy(file: &File, policy: EngramIoPolicy) -> Result<bool> {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let short = crate::core::hardware::memory_is_short();
        let no_cache = i32::from(short || policy == EngramIoPolicy::NoCache);
        tracing::debug!(memory_is_short = short, no_cache, "Engram table reads");
        // F_NOCACHE affects the retained open file description; explicitly set
        // either policy rather than assuming a cloned FD has fresh flags.
        let result = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, no_cache) };
        if result == -1 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(no_cache == 0)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = file;
        match policy {
            EngramIoPolicy::Buffered => Ok(true),
            EngramIoPolicy::NoCache => Err(EngramReadError::NoCacheUnsupported),
        }
    }
}

/// Owns a retained FD with a read-only map of rows read before (see `seen`) and
/// capacity-bounded staging, never a pathname or device object. Partitions are disjoint, sorted and
/// bounded by `workers`. Flash singleton lanes may park between successful
/// reads. A failed or cancelled job joins all readers before returning.
pub struct EngramReader {
    file: Arc<Seen>,
    decoder: GgufRowDecoder,
    source_range: Range<u64>,
    config: EngramReaderConfig,
    allocation: EngramStagingAllocation,
    selection: Box<[Selection]>,
    output: Box<[bf16]>,
    workers: Box<[Arc<Mutex<WorkerStaging>>]>,
    handles: Box<[Option<JoinHandle<Result<()>>>]>,
    lanes: Box<[Lane]>,
    pending: bool,
    /// A read that goes on between two steps (see `EngramPrefetch::park`).
    parked: Option<Job>,
    cancellation: Arc<Cancellation>,
    selected_rows: usize,
}

pub(in crate::inference::models::deepseek4) fn table_decoder(gguf: &GgufFile) -> Result<GgufRowDecoder> {
    let source = gguf.tensor_source(ENGRAM_TABLE_NAME)?;
    let info = source.tensor_info();
    let &[rows, width] = info.shape.as_slice() else {
        return Err(EngramReadError::InvalidConfig("expected a two-dimensional Engram table"));
    };
    let range = source.range();
    Ok(GgufRowDecoder::with_width(
        info.ggml_type, rows as u64, width, range.start, range.end - range.start,
    )?)
}

impl EngramReader {
    /// Exact constructor allocation plan, without opening the table, allocating
    /// staging or starting workers. Stack reservations are included separately.
    pub fn planned_staging(config: EngramReaderConfig) -> Result<EngramStagingAllocation> {
        if config.max_selected_rows == 0 {
            return Err(EngramReadError::InvalidConfig("capacity must be positive"));
        }
        if config.workers == 0
            || config.workers > MAX_WORKERS
            || config.workers > config.max_selected_rows
        {
            return Err(EngramReadError::InvalidConfig(
                "workers must be in 1..=min(32, capacity)",
            ));
        }
        let per_worker = config.max_selected_rows.div_ceil(config.workers);
        let checked_product = |a: usize, b: usize| {
            a.checked_mul(b).ok_or(EngramReadError::InvalidConfig(
                "staging allocation size overflows usize",
            ))
        };
        let output_values = checked_product(config.max_selected_rows, ENGRAM_ROW_WIDTH)?;
        let total_worker_rows = checked_product(per_worker, config.workers)?;
        let allocation = EngramStagingAllocation {
            selection_index_bytes: checked_product(
                config.max_selected_rows,
                size_of::<Selection>(),
            )?,
            selected_output_bytes: checked_product(output_values, size_of::<bf16>())?,
            worker_row_ids_bytes: checked_product(total_worker_rows, size_of::<u64>())?,
            worker_output_bytes: checked_product(
                checked_product(total_worker_rows, ENGRAM_ROW_WIDTH)?,
                size_of::<bf16>(),
            )?,
            native_workspace_bytes: checked_product(config.workers, size_of::<GgufRowWorkspace>())?,
            fixed_control_bytes: (size_of::<Self>() + size_of::<File>() + size_of::<Cancellation>())
                .checked_add(checked_product(
                    config.workers,
                    size_of::<Arc<Mutex<WorkerStaging>>>()
                        + size_of::<Option<JoinHandle<Result<()>>>>()
                        + Lane::BYTES
                        + size_of::<Mutex<WorkerStaging>>()
                        - size_of::<GgufRowWorkspace>(),
                )?)
                .ok_or(EngramReadError::InvalidConfig("fixed staging allocation size overflows usize"))?,
            worker_stack_reservation_bytes: checked_product(config.workers, WORKER_STACK_BYTES)?,
        };
        let mut total = 0usize;
        for bytes in [
            allocation.selection_index_bytes,
            allocation.selected_output_bytes,
            allocation.worker_row_ids_bytes,
            allocation.worker_output_bytes,
            allocation.native_workspace_bytes,
            allocation.fixed_control_bytes,
            allocation.worker_stack_reservation_bytes,
        ] {
            total = total
                .checked_add(bytes)
                .ok_or(EngramReadError::InvalidConfig(
                    "total staging allocation size overflows usize",
                ))?;
        }
        // Rust allocations must individually fit isize, even on 64-bit hosts.
        if total > isize::MAX as usize {
            return Err(EngramReadError::InvalidConfig("staging exceeds isize::MAX"));
        }
        Ok(allocation)
    }

    pub fn new(gguf: &GgufFile, config: EngramReaderConfig) -> Result<Self> {
        if !gguf.is_tensor_excluded(ENGRAM_TABLE_NAME) {
            return Err(EngramReadError::TableNotExcluded);
        }
        let source = gguf.tensor_source(ENGRAM_TABLE_NAME)?;
        let decoder = table_decoder(gguf)?;
        let file = source.try_clone_file()?;
        let kept = apply_policy(&file, config.io_policy)?;
        let file = Arc::new(Seen::new(file, source.range(), kept)?);
        file.look()?;
        Self::allocate(file, decoder, source.range(), config)
    }

    fn allocate(
        file: Arc<Seen>,
        decoder: GgufRowDecoder,
        source_range: Range<u64>,
        config: EngramReaderConfig,
    ) -> Result<Self> {
        let allocation = Self::planned_staging(config)?;
        let per_worker = config.max_selected_rows.div_ceil(config.workers);
        // Both products were checked by planned_staging before any allocation.
        let output_values = config.max_selected_rows * ENGRAM_ROW_WIDTH;
        let worker_values = per_worker * ENGRAM_ROW_WIDTH;
        let mut workers = Vec::with_capacity(config.workers);
        for _ in 0..config.workers {
            workers.push(Arc::new(Mutex::new(WorkerStaging {
                rows: vec![0; per_worker].into_boxed_slice(),
                values: vec![bf16::ZERO; worker_values].into_boxed_slice(),
                row_count: 0,
                workspace: GgufRowWorkspace::default(),
            })));
        }
        Ok(Self {
            file,
            decoder,
            source_range,
            config,
            allocation,
            selection: vec![
                Selection {
                    row: 0,
                    output_index: 0
                };
                config.max_selected_rows
            ]
            .into_boxed_slice(),
            output: vec![bf16::ZERO; output_values].into_boxed_slice(),
            workers: workers.into_boxed_slice(),
            handles: (0..config.workers)
                .map(|_| None)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            lanes: (0..config.workers).map(|_| Lane::default()).collect(),
            pending: false,
            parked: None,
            cancellation: Arc::new(Cancellation {
                cancelled: AtomicBool::new(false),
            }),
            selected_rows: 0,
        })
    }

    /// Call once the model is in memory: what is left then decides how much.
    /// `first` rows are those of the table that the GPU waits for.
    pub(in crate::inference::models::deepseek4) fn fill(&self, first: u64) -> Result<()> {
        let bytes = (self.source_range.end - self.source_range.start) / self.decoder.row_count();
        self.file.fill(self.source_range.start + first * bytes)
    }

    pub fn config(&self) -> EngramReaderConfig {
        self.config
    }

    pub fn row_count(&self) -> u64 {
        self.decoder.row_count()
    }

    pub fn source_range(&self) -> Range<u64> {
        self.source_range.clone()
    }

    pub fn staging_allocation(&self) -> EngramStagingAllocation {
        self.allocation
    }

    pub fn gather(&mut self, rows: &[u64]) -> Result<&[bf16]> {
        self.prefetch(rows)?.wait()
    }

    /// Only for the immediate consumer of a successfully joined read-ahead.
    /// Compare in selection order, including duplicate occurrences.
    pub(in crate::inference::models::deepseek4) fn prepared_rows(
        &self,
        rows: &[u64],
    ) -> Option<&[bf16]> {
        if rows.len() != self.selected_rows
            || self.selection[..rows.len()]
                .iter()
                .any(|item| rows[item.output_index] != item.row)
        {
            return None;
        }
        Some(&self.output[..rows.len() * self.decoder.width()])
    }

    /// All rows of the last finished job, in selection order.
    pub(in crate::inference::models::deepseek4) fn finished_rows(&self) -> &[bf16] {
        &self.output[..self.selected_rows * self.decoder.width()]
    }

    /// Copies only the bounded selection; the caller's slice need not outlive
    /// this call. The returned guard exclusively borrows the reader, not the
    /// independent layer computation with which this job may overlap.
    pub fn prefetch<'a>(&'a mut self, rows: &[u64]) -> Result<EngramPrefetch<'a>> {
        self.prefetch_partitions::<false>(rows, 0, false)
    }

    pub(in crate::inference::models::deepseek4) fn prefetch_lead(
        &mut self,
        rows: &[u64],
    ) -> Result<EngramPrefetch<'_>> {
        self.prefetch_partitions::<false>(rows, 0, true)
    }

    pub(in crate::inference::models::deepseek4) fn prefetch_flash1017(
        &mut self,
        rows: &[u64],
        tokens: usize,
    ) -> Result<EngramPrefetch<'_>> {
        if tokens == 1 {
            self.prefetch_decode(rows)
        } else {
            // Tool-result suffixes also wait for all partitions before use.
            self.prefetch(rows)
        }
    }

    /// Keep the admitted workers, not their data. A verification block
    /// partitions all selected rows together, never one team per token.
    pub(in crate::inference::models::deepseek4) fn prefetch_decode(
        &mut self,
        rows: &[u64],
    ) -> Result<EngramPrefetch<'_>> {
        self.prefetch_partitions::<true>(rows, 0, false)
    }

    /// Extend this round's settled seed, never a previous block or request.
    pub(in crate::inference::models::deepseek4) fn prefetch_after_seed(
        &mut self,
        rows: &[u64],
        seed: usize,
    ) -> anyhow::Result<EngramPrefetch<'_>> {
        anyhow::ensure!(
            rows.get(..seed)
                .and_then(|ids| self.prepared_rows(ids))
                .is_some(),
            "Engram verification seed mismatch"
        );
        Ok(self.prefetch_partitions::<true>(rows, seed, false)?)
    }

    fn prefetch_partitions<const PARKED: bool>(
        &mut self,
        rows: &[u64],
        seed: usize,
        lead: bool,
    ) -> Result<EngramPrefetch<'_>> {
        // Handles remain after `park`, or if a caller forgot its guard.
        // Reclaim those before touching any staging or starting another job.
        self.selected_rows = 0;
        if self.parked.take().is_some() {
            // A few rows: let the readers end, so that they stay ready.
            let _ = self.join_jobs(false);
        }
        if self.pending {
            self.cancel_jobs()?;
        }
        // Never charge two reader stacks to one admitted partition.
        if !PARKED {
            self.shutdown_lanes();
            self.file.apply(self.config.io_policy)?;
        }
        if rows.len() > self.config.max_selected_rows {
            return Err(EngramReadError::Capacity {
                selected: rows.len(),
                capacity: self.config.max_selected_rows,
            });
        }
        for (index, &row) in rows.iter().enumerate() {
            if row >= self.decoder.row_count() {
                return Err(EngramReadError::RowOutOfRange {
                    index,
                    row,
                    row_count: self.decoder.row_count(),
                });
            }
        }
        // Whole-selection validation above precedes all staging/output writes.
        let (ready, selection) = self.selection[..rows.len()].split_at_mut(seed);
        for (i, (&row, item)) in rows[seed..].iter().zip(selection.iter_mut()).enumerate() {
            *item = Selection {
                row,
                output_index: seed + i,
            };
        }
        // The singleton selection is sorted. Move any repeats of its rows
        // ahead of the pending range without changing the output layout.
        let mut reused = 0;
        if seed != 0 {
            let width = self.decoder.width();
            for i in 0..selection.len() {
                let item = selection[i];
                if let Ok(hit) = ready.binary_search_by_key(&item.row, |s| s.row) {
                    let from = ready[hit].output_index * width;
                    self.output
                        .copy_within(from..from + width, item.output_index * width);
                    selection.swap(reused, i);
                    reused += 1;
                }
            }
        }
        let selection = &mut selection[reused..];
        selection.sort_unstable_by_key(|item| item.row);
        let unique_count = selection
            .iter()
            .enumerate()
            .filter(|&(i, item)| i == 0 || selection[i - 1].row != item.row)
            .count();
        let partition = unique_count.div_ceil(self.config.workers).max(1);
        let stripe = lead
            && self.config.workers == EngramReaderConfig::FLASH1017_WORKERS
            && partition >= 1024;
        let bands = Bands {
            capacity: partition,
            step: if stripe {
                partition.div_ceil(8)
            } else {
                partition
            },
        };
        let mut selection_index = 0;
        for range in bands.ranges() {
            for worker in self.workers.iter() {
                let mut staging = lock(worker);
                if range.start == 0 {
                    staging.row_count = 0;
                }
                while selection_index < selection.len() && staging.row_count < range.end {
                    let row = selection[selection_index].row;
                    let index = staging.row_count;
                    staging.rows[index] = row;
                    staging.row_count += 1;
                    while selection_index < selection.len() && selection[selection_index].row == row
                    {
                        selection_index += 1;
                    }
                }
            }
        }
        self.pending = true;
        for (worker_index, worker) in self.workers.iter().enumerate() {
            if lock(worker).row_count == 0 {
                break;
            }
            if PARKED {
                // Waking a thread takes longer than copying a few rows.
                let near = {
                    let staging = lock(worker);
                    let bytes = (self.source_range.end - self.source_range.start)
                        / self.decoder.row_count();
                    staging.rows[..staging.row_count].iter().all(|row| {
                        let at = self.source_range.start + row * bytes;
                        self.file.holds(at..at + bytes)
                    })
                };
                if near {
                    let read = read_partition(
                        Arc::clone(worker),
                        &self.file,
                        self.decoder,
                        self.source_range.clone(),
                        &self.cancellation,
                    );
                    if let Err(err) = read {
                        let _ = self.cancel_jobs();
                        return Err(err);
                    }
                    continue;
                }
                if let Err(err) = self.lanes[worker_index].start(
                    worker,
                    &self.file,
                    self.decoder,
                    self.source_range.clone(),
                    &self.cancellation,
                ) {
                    let _ = self.cancel_jobs();
                    return Err(err);
                }
                continue;
            }
            let worker = Arc::clone(worker);
            let file = Arc::clone(&self.file);
            let cancellation = Arc::clone(&self.cancellation);
            let decoder = self.decoder;
            let source_range = self.source_range.clone();
            let handle = thread::Builder::new()
                .stack_size(WORKER_STACK_BYTES)
                .spawn(move || read_partition(worker, &file, decoder, source_range, &cancellation));
            match handle {
                Ok(handle) => self.handles[worker_index] = Some(handle),
                Err(error) => {
                    // Even a partial thread-start failure owns all earlier
                    // handles until they have been cancelled and joined.
                    let _ = self.cancel_jobs();
                    return Err(error.into());
                }
            }
        }
        Ok(EngramPrefetch {
            reader: Some(self),
            job: Job {
                rows: rows.len(),
                ready: seed + reused,
                bands,
            },
        })
    }

    /// Whether a parked read is for exactly these rows.
    pub(in crate::inference::models::deepseek4) fn resumes(&self, rows: &[u64]) -> bool {
        self.parked.as_ref().is_some_and(|job| job.rows == rows.len())
            && self.selection[..rows.len()]
                .iter()
                .all(|item| rows[item.output_index] == item.row)
    }

    pub(in crate::inference::models::deepseek4) fn resume(&mut self) -> Result<EngramPrefetch<'_>> {
        let job = self
            .parked
            .take()
            .ok_or(EngramReadError::InvalidConfig("no read to resume"))?;
        Ok(EngramPrefetch {
            reader: Some(self),
            job,
        })
    }

    fn shutdown_lanes(&mut self) {
        for lane in &mut self.lanes {
            lane.shutdown();
        }
    }

    fn join_jobs(&mut self, cancel: bool) -> Result<()> {
        if cancel {
            self.cancellation.cancel();
        }
        let mut failure = None;
        let mut cancelled = false;
        for index in 0..self.workers.len() {
            match self.join_job(index) {
                Ok(()) => {}
                Err(EngramReadError::Cancelled) => cancelled = true,
                Err(error) => {
                    self.cancellation.cancel();
                    if failure.is_none() {
                        failure = Some(error);
                    }
                }
            }
        }
        self.pending = false;
        // Every worker has seen it. Clearing it here, not when a job starts,
        // keeps a cancellation that arrives while the job is being prepared.
        self.cancellation.cancelled.store(false, Ordering::Release);
        if cancel || failure.is_some() || cancelled {
            self.shutdown_lanes();
        }
        if let Some(error) = failure {
            Err(error)
        } else if cancelled || cancel {
            Err(EngramReadError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn join_job(&mut self, index: usize) -> Result<()> {
        match self.handles[index].take() {
            Some(handle) => handle.join().unwrap_or(Err(EngramReadError::WorkerPanicked)),
            None => self.lanes[index].settle(),
        }
    }

    fn cancel_jobs(&mut self) -> Result<()> {
        match self.join_jobs(true) {
            Err(EngramReadError::Cancelled) => Ok(()),
            result => result,
        }
    }

    fn finish(&mut self, rows: usize, mut index: usize, bands: Bands) -> Result<&[bf16]> {
        self.join_jobs(false)?;
        let width = self.decoder.width();
        for range in bands.ranges() {
            for worker in 0..self.workers.len() {
                self.scatter(worker, range.clone(), rows, &mut index);
            }
        }
        debug_assert_eq!(index, rows);
        self.selected_rows = rows;
        Ok(&self.output[..rows * width])
    }
}

impl EngramReader {
    /// Each unique row is read exactly once. Scatter its BF16 bits to every
    /// original selection position, preserving duplicates without decoding.
    fn scatter(&mut self, worker: usize, range: Range<usize>, rows: usize, index: &mut usize) {
        let width = self.decoder.width();
        let staging = lock(&self.workers[worker]);
        for row_index in range.start..range.end.min(staging.row_count) {
            let row = staging.rows[row_index];
            let values = &staging.values[row_index * width..(row_index + 1) * width];
            while *index < rows && self.selection[*index].row == row {
                let start = self.selection[*index].output_index * width;
                self.output[start..start + width].copy_from_slice(values);
                *index += 1;
            }
        }
    }
}

impl Drop for EngramReader {
    fn drop(&mut self) {
        let _ = self.cancel_jobs();
    }
}

/// Dropping a guard cancels and joins; `wait` and `cancel` also join on errors.
#[must_use = "dropping the prefetch cancels and joins its readers"]
pub struct EngramPrefetch<'a> {
    reader: Option<&'a mut EngramReader>,
    job: Job,
}

#[derive(Clone, Copy)]
struct Job {
    rows: usize,
    ready: usize,
    bands: Bands,
}

impl<'a> EngramPrefetch<'a> {
    pub fn wait(mut self) -> Result<&'a [bf16]> {
        self.reader
            .take()
            .expect("owned prefetch reader")
            .finish(self.job.rows, self.job.ready, self.job.bands)
    }

    /// Wait only for the first table's rows, the first `columns` of every
    /// `per_token`. The slice covers both tables; the rest of it is not valid
    /// before `wait`. A layer far behind the first needs those rows.
    pub(in crate::inference::models::deepseek4) fn first_table(
        &mut self,
        columns: usize,
        per_token: usize,
    ) -> Result<&[bf16]> {
        let reader = self.reader.as_mut().expect("owned prefetch reader");
        let wanted = reader.selection[self.job.ready..self.job.rows]
            .iter()
            .rposition(|item| item.output_index % per_token < columns)
            .map_or(0, |last| self.job.ready + last + 1);
        let mut index = self.job.ready;
        debug_assert_eq!(self.job.bands.step, self.job.bands.capacity);
        for worker in 0..reader.workers.len() {
            if index >= wanted {
                break;
            }
            if let Err(error) = reader.join_job(worker) {
                let _ = reader.cancel_jobs();
                return Err(error);
            }
            reader.scatter(worker, 0..self.job.bands.capacity, self.job.rows, &mut index);
        }
        Ok(&reader.output[..self.job.rows * reader.decoder.width()])
    }

    /// The first upload must own its bytes before the same staging can
    /// serve a second layer. Never start the next job on a failed upload.
    pub(in crate::inference::models::deepseek4) fn wait_then<T>(
        self,
        next: &[u64],
        consume: impl FnOnce(&[bf16]) -> anyhow::Result<T>,
    ) -> anyhow::Result<(T, Self)> {
        let (value, reader) = self.hand_over(consume)?;
        Ok((value, reader.prefetch(next)?))
    }

    /// Like `wait_then`, but the caller starts the next job.
    pub(in crate::inference::models::deepseek4) fn hand_over<T>(
        mut self,
        consume: impl FnOnce(&[bf16]) -> anyhow::Result<T>,
    ) -> anyhow::Result<(T, &'a mut EngramReader)> {
        let reader = self.reader.take().expect("owned prefetch reader");
        let value = consume(reader.finish(self.job.rows, self.job.ready, self.job.bands)?)?;
        Ok((value, reader))
    }

    /// Let the read go on without a borrow. The next step resumes it if it
    /// needs the same rows; any other read waits for its end first.
    pub(in crate::inference::models::deepseek4) fn park(mut self) {
        if let Some(reader) = self.reader.take() {
            reader.parked = Some(self.job);
        }
    }

    pub fn cancel(mut self) -> Result<()> {
        self.reader
            .take()
            .expect("owned prefetch reader")
            .cancel_jobs()
    }
}

impl Drop for EngramPrefetch<'_> {
    fn drop(&mut self) {
        if let Some(reader) = self.reader.take() {
            let _ = reader.cancel_jobs();
        }
    }
}

fn read_partition(
    worker: Arc<Mutex<WorkerStaging>>,
    file: &Seen,
    decoder: GgufRowDecoder,
    source: Range<u64>,
    cancellation: &Cancellation,
) -> Result<()> {
    let mut on_failure = CancelOnFailure {
        cancellation,
        succeeded: false,
    };
    file.used();
    let mut staging = lock(&worker);
    let WorkerStaging {
        rows,
        values,
        row_count,
        workspace,
    } = &mut *staging;
    let width = decoder.width();
    for index in 0..*row_count {
        if cancellation.is_cancelled() {
            return Err(EngramReadError::Cancelled);
        }
        let mut cancelled_at_boundary = false;
        let result = decoder.read_at_bf16(
            source.clone(),
            |offset, bytes| {
                if cancellation.is_cancelled() {
                    cancelled_at_boundary = true;
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "Engram cancelled",
                    ));
                }
                file.read(bytes, offset)?;
                Ok(())
            },
            &rows[index..index + 1],
            &mut values[index * width..(index + 1) * width],
            workspace,
        );
        if cancelled_at_boundary {
            return Err(EngramReadError::Cancelled);
        }
        result?;
    }
    on_failure.succeeded = true;
    Ok(())
}

use super::admission::{BLOCK, STACK};
use super::{check, filled, Capacity, Descriptor, Envelope, Placement, Stored, HEADS};
use anyhow::{bail, ensure, Context, Result};
use mlx_native::ops::embedding_dense::{embedding_gather_dense, EmbeddingDenseParams};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use serde::Serialize;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread::JoinHandle;
use std::time::Instant;

/// Wall intervals on the submitting host. Overlap is the intersection of the
/// settled native callback and the reader interval, not GPU execution time.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Timing {
    pub combined_ns: u64,
    pub reader_ns: u64,
    pub layer_ns: u64,
    pub overlap_ns: u64,
    pub selected_bytes: usize,
    pub pread_payload_bytes: usize,
}

pub(super) enum Storage {
    /// Rows in their stored type, widened per lookup.
    Cpu(Vec<u8>),
    Gpu(Box<Gpu>),
    /// Rows stay in the file. Many small reads of one file wait for each
    /// other in the kernel, so it is mapped.
    SsdPrefetch(rayon::ThreadPool, Arc<memmap2::Mmap>, Ahead),
    /// The model has no table; its rows are never read.
    None,
}

/// Windows with fewer rows find their pages quickly enough themselves.
const LARGE: usize = 1024;

/// Brings the whole table into the file cache while the GPU works, and pauses
/// while a window waits for its own rows: a slow disk has no time for both.
/// The system takes the pages back when it needs the memory.
#[derive(Default)]
pub(super) struct Ahead {
    running: Option<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    waits: Arc<AtomicBool>,
}

/// A window waits for its rows until this is dropped.
struct Waits(Arc<AtomicBool>);

impl Drop for Waits {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Ahead {
    fn pause(&self) -> Waits {
        self.waits.store(true, Ordering::Release);
        Waits(self.waits.clone())
    }

    fn start(&mut self, table: &Stored, rows: usize, map: &[u8]) {
        if self.running.as_ref().is_some_and(|t| !t.is_finished()) || cached(map) {
            return;
        }
        // Without this much memory the pages would push out others.
        let room = Capacity::read(None).map_or(0, |c| c.available_bytes);
        if room < map.len() as u64 {
            return;
        }
        let table = table.clone();
        let (stop, waits) = (self.stop.clone(), self.waits.clone());
        let read = move || {
            let step = BLOCK / table.row_bytes;
            let mut raw = vec![0; step * table.row_bytes];
            for row in (0..rows).step_by(step) {
                let n = step.min(rows - row) * table.row_bytes;
                while waits.load(Ordering::Acquire) && !stop.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                // A window that needs these rows reports the error.
                if stop.load(Ordering::Acquire) || table.read(row, &mut raw[..n]).is_err() {
                    break;
                }
            }
        };
        let thread = std::thread::Builder::new().name("qwen4-ple-ahead".into());
        self.running = thread.stack_size(STACK).spawn(read).ok();
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.running.take() {
            let _ = thread.join();
        }
    }
}

/// Whether nine of ten pages, judged by 256 of them, are in memory.
fn cached(map: &[u8]) -> bool {
    const LOOKS: usize = 256;
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let first = map.as_ptr() as usize / page * page;
    let pages = (map.as_ptr() as usize + map.len() - first).div_ceil(page);
    let found = (0..LOOKS)
        .filter(|i| {
            let mut state = 0;
            let at = first + i * pages / LOOKS * page;
            // SAFETY: the page is part of the mapping, and one byte is written.
            let done = unsafe { libc::mincore(at as *const _, page, &mut state) };
            done == 0 && state & 1 != 0
        })
        .count();
    found * 10 >= LOOKS * 9
}

fn raw_rows(
    table: &Stored,
    first_row: usize,
    dst: &mut [u8],
    cancel: &AtomicBool,
) -> Result<()> {
    let stride = BLOCK / table.row_bytes;
    for (i, chunk) in dst.chunks_mut(stride * table.row_bytes).enumerate() {
        check(cancel)?;
        table
            .read(first_row + i * stride, chunk)
            .context("Qwen4 n-gram table")?;
    }
    Ok(())
}

fn fill(table: &Stored, first_row: u64, dst: &mut [u16], cancel: &AtomicBool) -> Result<()> {
    let count = BLOCK / table.row_bytes;
    let mut raw = vec![0; count.min(dst.len() / table.width) * table.row_bytes];
    for (i, out) in dst.chunks_mut(count * table.width).enumerate() {
        let raw = &mut raw[..out.len() / table.width * table.row_bytes];
        raw_rows(table, first_row as usize + i * count, raw, cancel)?;
        table.narrow(raw, bytemuck::cast_slice_mut(out))?;
    }
    Ok(())
}

struct GpuHead {
    table: MlxBuffer,
    ids: MlxBuffer,
    output: MlxBuffer,
}

pub(super) struct Gpu {
    device: MlxDevice,
    registry: KernelRegistry,
    heads: Vec<GpuHead>,
}

impl Gpu {
    fn load(
        source: &Descriptor,
        stored: &Stored,
        device: &MlxDevice,
        count: usize,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        let width = source.width;
        let mut heads = Vec::with_capacity(HEADS);
        for h in 0..HEADS {
            check(cancel)?;
            let rows = source.hash.sizes[h] as usize;
            let mut table =
                device.alloc_buffer(rows * width * 2, DType::BF16, vec![rows, width])?;
            fill(
                stored,
                source.hash.offsets[h],
                table.as_logical_mut_slice::<u16>()?,
                cancel,
            )?;
            let ids = device.alloc_buffer(count * 4, DType::U32, vec![count])?;
            let output = device.alloc_buffer(count * width * 4, DType::F32, vec![count, width])?;
            heads.push(GpuHead { table, ids, output });
        }
        Ok(Self {
            device: device.clone(),
            registry: KernelRegistry::new(),
            heads,
        })
    }

    fn gather(
        &mut self,
        source: &Descriptor,
        hashes: &[[u64; HEADS]],
        values: &mut [u16],
        cancel: &AtomicBool,
    ) -> Result<()> {
        let mut encoder = self.device.command_encoder()?;
        let width = source.width;
        for (h, head) in self.heads.iter_mut().enumerate() {
            check(cancel)?;
            for (dst, row) in head
                .ids
                .as_logical_mut_slice::<u32>()?
                .iter_mut()
                .zip(hashes)
            {
                *dst = (row[h] - source.hash.offsets[h]) as u32;
            }
            embedding_gather_dense(
                &mut encoder,
                &mut self.registry,
                &self.device,
                &head.table,
                &head.ids,
                &head.output,
                &EmbeddingDenseParams {
                    vocab_size: source.hash.sizes[h] as usize,
                    embed_dim: width,
                    n_tokens: hashes.len(),
                },
            )?;
        }
        encoder.commit_and_wait()?;
        check(cancel)?;
        for (h, head) in self.heads.iter().enumerate() {
            let data = head.output.as_logical_slice::<f32>()?;
            for (row, dst) in data
                .chunks_exact(width)
                .zip(values.chunks_exact_mut(width * HEADS))
            {
                // The native gather widens BF16 exactly; no second rounding.
                for (&v, out) in row.iter().zip(&mut dst[h * width..]) {
                    *out = (v.to_bits() >> 16) as u16;
                }
            }
        }
        Ok(())
    }
}

// Enqueue from one worker instead of waking every lane on the Metal
// submitter. The parent scope still joins all children on every exit.
fn dispatch<'s>(
    scope: &rayon::Scope<'s>,
    background: bool,
    enqueue: impl FnOnce(&rayon::Scope<'s>) + Send + 's,
) {
    if background {
        scope.spawn(enqueue);
    } else {
        enqueue(scope);
    }
}

impl Storage {
    pub(super) fn load(
        source: &Descriptor,
        placement: Placement,
        envelope: Envelope,
        device: Option<&MlxDevice>,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        let Some(table) = &source.table else {
            return Ok(Self::None);
        };
        match placement {
            Placement::Cpu => {
                let mut data = filled(source.hash.extent()? * table.row_bytes, 0u8)?;
                raw_rows(table, 0, &mut data, cancel)?;
                Ok(Self::Cpu(data))
            }
            Placement::Gpu => {
                let device = device.context("Qwen4 PLE GPU placement requires Metal")?;
                ensure!(
                    envelope.budget.registry == Some(device.registry_id()),
                    "foreign Qwen4 PLE device"
                );
                Ok(Self::Gpu(Box::new(Gpu::load(
                    source,
                    table,
                    device,
                    envelope.tokens,
                    cancel,
                )?)))
            }
            Placement::SsdPrefetch => {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(source.read_lanes(envelope.budget.page))
                    .stack_size(STACK)
                    .thread_name(|n| format!("qwen4-ple-{n}"))
                    .build()?;
                let map = table.map(source.rows)?;
                map.advise(memmap2::Advice::Random)?;
                Ok(Self::SsdPrefetch(pool, Arc::new(map), Ahead::default()))
            }
        }
    }

    /// Touch the pages of these rows on the threads that will read them, until
    /// a window waits for its own.
    pub(super) fn prefetch(&self, source: &Descriptor, rows: Vec<[u64; HEADS]>) {
        let (Self::SsdPrefetch(pool, map, ahead), Some(table)) = (self, &source.table) else {
            return;
        };
        let (rows, bytes) = (Arc::new(rows), table.row_bytes);
        let part = rows.len().div_ceil(pool.current_num_threads());
        for first in (0..rows.len()).step_by(part) {
            let (rows, map) = (rows.clone(), map.clone());
            let (stop, waits) = (ahead.stop.clone(), ahead.waits.clone());
            pool.spawn(move || {
                for &id in rows[first..rows.len().min(first + part)].as_flattened() {
                    if stop.load(Ordering::Acquire) || waits.load(Ordering::Acquire) {
                        break;
                    }
                    let at = id as usize * bytes;
                    std::hint::black_box((map[at], map[at + bytes - 1]));
                }
            });
        }
    }

    pub(super) fn gather(
        &mut self,
        source: &Descriptor,
        rows: &[[u64; HEADS]],
        output: &mut [u16],
        cancel: &AtomicBool,
        start: Instant,
        layer: impl FnOnce() -> Result<()>,
    ) -> Result<Timing> {
        let selected_bytes = std::mem::size_of_val(output);
        let span = |work: &mut dyn FnMut() -> Result<()>| -> Result<_> {
            let begin = Instant::now();
            work()?;
            Ok((begin, Instant::now()))
        };
        let run_layer = || -> Result<_> {
            check(cancel)?;
            let begin = Instant::now();
            layer()?;
            Ok((begin, Instant::now()))
        };
        let width = source.width;
        let Some(table) = &source.table else {
            let native = run_layer()?;
            return Ok(Timing {
                combined_ns: start.elapsed().as_nanos() as u64,
                reader_ns: 0,
                layer_ns: (native.1 - native.0).as_nanos() as u64,
                overlap_ns: 0,
                selected_bytes: 0,
                pread_payload_bytes: 0,
            });
        };
        let (read, native, pread_payload_bytes) = match self {
            Self::None => bail!("the Qwen4 n-gram table is not loaded"),
            Self::SsdPrefetch(pool, map, ahead) => {
                let map = &map[..];
                let _waits = ahead.pause();
                // The first windows of a start are large enough, too.
                if rows.len() >= LARGE {
                    ahead.start(table, source.rows, map);
                }
                let stop = AtomicBool::new(false);
                let failed = std::sync::OnceLock::new();
                let mut clocks = [None; HEADS];
                let count = rows
                    .as_flattened()
                    .len()
                    .div_ceil(pool.current_num_threads());
                let lanes = rows
                    .as_flattened()
                    .chunks(count)
                    .zip(output.chunks_mut(count * width))
                    .zip(&mut clocks);
                let native = pool.in_place_scope(|scope| {
                    let (stop, failed) = (&stop, &failed);
                    dispatch(scope, rows.len() == 1, move |scope| {
                        for ((ids, values), clock) in lanes {
                            scope.spawn(move |_| {
                                let begin = Instant::now();
                                for (&id, dst) in ids.iter().zip(values.chunks_exact_mut(width)) {
                                    if stop.load(Ordering::Acquire) {
                                        break;
                                    }
                                    let at = id as usize * table.row_bytes;
                                    let raw = &map[at..at + table.row_bytes];
                                    let done = check(cancel)
                                        .and_then(|_| table.narrow(raw, bytemuck::cast_slice_mut(dst)));
                                    if let Err(error) = done {
                                        let _ = failed.set(error);
                                        stop.store(true, Ordering::Release);
                                        break;
                                    }
                                }
                                *clock = Some((begin, Instant::now()));
                            });
                        }
                    });
                    let native = run_layer();
                    if native.is_err() {
                        stop.store(true, Ordering::Release);
                    }
                    native
                })?;
                if let Some(error) = failed.into_inner() {
                    return Err(error);
                }
                let read = clocks
                    .into_iter()
                    .flatten()
                    .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
                    .context("empty Qwen4 PLE gather")?;
                (read, native, selected_bytes)
            }
            Self::Cpu(data) => {
                let read = span(&mut || {
                    for (&id, dst) in rows
                        .as_flattened()
                        .iter()
                        .zip(output.chunks_exact_mut(width))
                    {
                        check(cancel)?;
                        let at = id as usize * table.row_bytes;
                        table.narrow(
                            &data[at..at + table.row_bytes],
                            bytemuck::cast_slice_mut(dst),
                        )?;
                    }
                    Ok(())
                })?;
                (read, run_layer()?, 0)
            }
            Self::Gpu(gpu) => {
                let read = span(&mut || gpu.gather(source, rows, output, cancel))?;
                (read, run_layer()?, 0)
            }
        };
        Ok(Timing {
            combined_ns: start.elapsed().as_nanos() as u64,
            reader_ns: (read.1 - read.0).as_nanos() as u64,
            layer_ns: (native.1 - native.0).as_nanos() as u64,
            overlap_ns: read
                .1
                .min(native.1)
                .saturating_duration_since(read.0.max(native.0))
                .as_nanos() as u64,
            selected_bytes,
            pread_payload_bytes,
        })
    }
}

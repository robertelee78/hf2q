use super::admission::{BLOCK, STACK};
use super::{check, filled, Descriptor, Envelope, Placement, HEADS};
use anyhow::{ensure, Context, Result};
use mlx_native::ops::embedding_dense::{embedding_gather_dense, EmbeddingDenseParams};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use serde::Serialize;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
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
    SsdPrefetch(rayon::ThreadPool, Arc<memmap2::Mmap>),
}

fn raw_rows(
    source: &Descriptor,
    first_row: usize,
    dst: &mut [u8],
    cancel: &AtomicBool,
) -> Result<()> {
    let stride = BLOCK / source.table.row_bytes;
    for (i, chunk) in dst.chunks_mut(stride * source.table.row_bytes).enumerate() {
        check(cancel)?;
        source
            .table
            .read(first_row + i * stride, chunk)
            .context("Qwen4 n-gram table")?;
    }
    Ok(())
}

fn fill(source: &Descriptor, first_row: u64, dst: &mut [u16], cancel: &AtomicBool) -> Result<()> {
    let count = BLOCK / source.table.row_bytes;
    let mut raw = vec![0; count.min(dst.len() / source.width) * source.table.row_bytes];
    for (i, out) in dst.chunks_mut(count * source.width).enumerate() {
        let raw = &mut raw[..out.len() / source.width * source.table.row_bytes];
        raw_rows(source, first_row as usize + i * count, raw, cancel)?;
        source.table.narrow(raw, bytemuck::cast_slice_mut(out))?;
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
                source,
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

/// Bring the table into the file cache, so that the first prompts do not wait
/// for thousands of single reads. The system takes these pages back whenever
/// it needs the memory. Ends early when the model is unloaded.
fn warm(map: &Arc<memmap2::Mmap>) {
    const STEP: usize = 64 << 20;
    let map = Arc::downgrade(map);
    let read = move || {
        for start in (0..).step_by(STEP) {
            let Some(map) = map.upgrade().filter(|m| start < m.len()) else {
                return;
            };
            let end = map.len().min(start + STEP);
            let _ = map.advise_range(memmap2::Advice::WillNeed, start, end - start);
            for at in (start..end).step_by(4096) {
                std::hint::black_box(map[at]);
            }
        }
    };
    let _ = std::thread::Builder::new().name("qwen4-ple-warm".into()).spawn(read);
}

impl Storage {
    pub(super) fn load(
        source: &Descriptor,
        placement: Placement,
        envelope: Envelope,
        device: Option<&MlxDevice>,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        match placement {
            Placement::Cpu => {
                let mut data = filled(source.hash.extent()? * source.table.row_bytes, 0u8)?;
                raw_rows(source, 0, &mut data, cancel)?;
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
                let map = source.table.map(source.rows)?;
                map.advise(memmap2::Advice::Random)?;
                let map = Arc::new(map);
                // Never at the cost of other programs.
                let free = super::admission::Capacity::read(None)?.available_bytes;
                if free > 2 * map.len() as u64 {
                    warm(&map);
                }
                Ok(Self::SsdPrefetch(pool, map))
            }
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
        let (read, native, pread_payload_bytes) = match self {
            Self::SsdPrefetch(pool, map) => {
                let table = &source.table;
                let map = &map[..];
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
                        let at = id as usize * source.table.row_bytes;
                        source.table.narrow(
                            &data[at..at + source.table.row_bytes],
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

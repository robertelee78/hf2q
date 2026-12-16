use super::admission::{BLOCK, STACK};
use super::{check, filled, Descriptor, Envelope, Placement, HEADS};
use anyhow::{ensure, Context, Result};
use mlx_native::ops::embedding_dense::{embedding_gather_dense, EmbeddingDenseParams};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use serde::Serialize;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, Ordering};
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
    #[cfg(test)]
    pub completed_preads_during_layer: usize,
}

pub(super) enum Storage {
    Cpu(Vec<u16>),
    Gpu(Box<Gpu>),
    SsdPrefetch(rayon::ThreadPool),
}

fn fill(source: &Descriptor, first_row: u64, dst: &mut [u16], cancel: &AtomicBool) -> Result<()> {
    let mut offset = source.start + first_row * (source.width * 2) as u64;
    for chunk in bytemuck::cast_slice_mut(dst).chunks_mut(BLOCK) {
        check(cancel)?;
        source
            .file
            .read_exact_at(chunk, offset)
            .with_context(|| format!("Qwen4 PLE read at {offset}"))?;
        offset += chunk.len() as u64;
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

impl Storage {
    pub(super) fn load(
        source: &Descriptor,
        placement: Placement,
        envelope: Envelope,
        device: Option<&MlxDevice>,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        super::VerifiedSet::prepare_table_reads(&source.file)?;
        match placement {
            Placement::Cpu => {
                let mut data = filled(source.hash.extent()? * source.width, 0u16)?;
                fill(source, 0, &mut data, cancel)?;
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
            Placement::SsdPrefetch => Ok(Self::SsdPrefetch(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(source.read_lanes(envelope.budget.page))
                    .stack_size(STACK)
                    .thread_name(|n| format!("qwen4-ple-{n}"))
                    .build()?,
            )),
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
        #[cfg(test)]
        let progress = std::sync::atomic::AtomicUsize::new(0);
        #[cfg(test)]
        let mut completed_preads_during_layer = 0;
        let (read, native, pread_payload_bytes) = match self {
            Self::SsdPrefetch(pool)
                if super::super::forward::measure::enabled(
                    super::super::forward::measure::POOL,
                ) =>
            {
                let stop = AtomicBool::new(false);
                let failed = std::sync::OnceLock::new();
                let mut clocks = [None; HEADS];
                let count = rows
                    .as_flattened()
                    .len()
                    .div_ceil(pool.current_num_threads());
                let (background, submit_first) =
                    super::super::forward::measure::reader_order(rows.len());
                let lanes = rows
                    .as_flattened()
                    .chunks(count)
                    .zip(output.chunks_mut(count * width))
                    .zip(&mut clocks);
                let native = pool.in_place_scope(|scope| {
                    let schedule = || {
                        let (stop, failed) = (&stop, &failed);
                        #[cfg(test)]
                        let progress = &progress;
                        dispatch(scope, background, move |scope| {
                            for ((ids, values), clock) in lanes {
                                scope.spawn(move |_| {
                                    let begin = Instant::now();
                                    for (&id, dst) in ids.iter().zip(values.chunks_exact_mut(width))
                                    {
                                        if stop.load(Ordering::Acquire) {
                                            break;
                                        }
                                        if let Err(error) = fill(source, id, dst, cancel) {
                                            let _ = failed.set(error);
                                            stop.store(true, Ordering::Release);
                                            break;
                                        }
                                        #[cfg(test)]
                                        progress.fetch_add(1, Ordering::Release);
                                    }
                                    *clock = Some((begin, Instant::now()));
                                });
                            }
                        });
                    };
                    // In the one-row chain the layer callback submits layer
                    // zero without waiting. Its GPU work can cover these reads.
                    if submit_first {
                        let submitted = run_layer()?;
                        schedule();
                        return Ok(submitted);
                    }
                    schedule();
                    #[cfg(test)]
                    let before = progress.load(Ordering::Acquire);
                    let native = run_layer();
                    #[cfg(test)]
                    {
                        completed_preads_during_layer = progress.load(Ordering::Acquire) - before;
                    }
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
            Self::SsdPrefetch(_) => {
                let stop = AtomicBool::new(false);
                std::thread::scope(|scope| -> Result<_> {
                    let worker = std::thread::Builder::new().stack_size(STACK).spawn_scoped(
                        scope,
                        || {
                            span(&mut || {
                                for (&id, dst) in rows
                                    .as_flattened()
                                    .iter()
                                    .zip(output.chunks_exact_mut(width))
                                {
                                    check(&stop)?;
                                    fill(source, id, dst, cancel)?;
                                    #[cfg(test)]
                                    progress.fetch_add(1, Ordering::Release);
                                }
                                Ok(())
                            })
                        },
                    )?;
                    #[cfg(test)]
                    let before = progress.load(Ordering::Acquire);
                    let native = run_layer();
                    #[cfg(test)]
                    {
                        completed_preads_during_layer = progress.load(Ordering::Acquire) - before;
                    }
                    if native.is_err() {
                        stop.store(true, Ordering::Release);
                    }
                    let read = worker
                        .join()
                        .map_err(|_| anyhow::anyhow!("Qwen4 PLE reader panicked"))?;
                    let native = native?;
                    Ok((read?, native, selected_bytes))
                })?
            }
            Self::Cpu(data) => {
                let read = span(&mut || {
                    for (&id, dst) in rows
                        .as_flattened()
                        .iter()
                        .zip(output.chunks_exact_mut(width))
                    {
                        check(cancel)?;
                        let at = id as usize * width;
                        dst.copy_from_slice(&data[at..at + width]);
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
            #[cfg(test)]
            completed_preads_during_layer,
        })
    }
}

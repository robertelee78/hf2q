use super::super::{
    files::{Descriptor, Files, Stored},
    layout::{self, ExpertBank, Experts, Matrix},
};
use super::*;
use mlx_native::ops::grouped_delta::single::{ExactExperts, ExactProjection, Kernels, Projection};
use mlx_native::GgmlType;
use std::{collections::HashMap, path::Path, sync::Arc};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum Refusal {
    #[error("incomplete Qwen4 graph weights")]
    Artifact,
    #[error("unsupported Qwen4 target graph profile")]
    Profile,
    #[error("the Qwen4 model does not fit in the memory set aside for it")]
    Placement,
    #[error("invalid or mismatched Qwen4 target history")]
    History,
    #[error("missing or incompatible Qwen4 media substitution")]
    Media,
}

pub struct Source {
    files: Arc<Files>,
    pub(super) descriptor: Descriptor,
    pub table: ple::Descriptor,
}

#[derive(Default)]
pub(super) struct Bank {
    tensors: HashMap<&'static str, MlxBuffer>,
    // At most one eligible projection per bank: QKV, sparse query or head.
    exact: Option<(&'static str, ExactProjection)>,
    experts: Option<ExactExperts>,
    blocks: Option<Blocks>,
}
#[derive(Clone, Copy)]
pub(super) struct Weights<'a>(pub &'a Bank);
impl<'a> Weights<'a> {
    pub(super) fn exact(self, suffix: &str) -> Option<&'a ExactProjection> {
        self.0
            .exact
            .as_ref()
            .filter(|(key, _)| *key == suffix)
            .map(|(_, projection)| projection)
    }
    pub(super) fn experts(self) -> Option<&'a ExactExperts> {
        self.0.experts.as_ref()
    }
    /// Experts that run in the block format of the file.
    pub(super) fn blocks(self) -> Option<&'a Blocks> {
        self.0.blocks.as_ref()
    }
    pub fn get(self, suffix: &str) -> Result<&'a MlxBuffer> {
        self.0
            .tensors
            .get(suffix)
            .with_context(|| format!("missing Qwen4 weight {suffix}"))
    }
}

/// One expert projection of a layer, mapped from the file as it is.
pub(super) struct Quantized {
    pub blocks: MlxBuffer,
    pub ty: GgmlType,
    /// Bytes from one expert to the next.
    pub stride: u64,
    pub rows: u32,
    pub width: u32,
}

pub(super) struct Blocks {
    pub gate: Quantized,
    pub up: Quantized,
    pub down: Quantized,
}

/// How the graph wants to see a weight.
enum Form {
    Dense(Matrix),
    Panel(Matrix),
    Exact(Matrix),
    Mapped(Experts),
}

struct Item {
    layer: usize,
    key: &'static str,
    shape: Vec<usize>,
    form: Form,
}

struct Plan {
    items: Vec<Item>,
    embedding: Stored,
    bytes: usize,
    largest: usize,
}

fn page() -> Result<usize> {
    // SAFETY: sysconf reads one scalar system parameter; no pointers.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
    ensure!(page.is_power_of_two(), "invalid Qwen4 page size");
    Ok(page)
}

// A mapped root owns its containing pages, including an unaligned prefix.
fn mapped_bytes(stored: &Stored, rows: usize, page: usize) -> usize {
    (rows * stored.row_bytes + stored.offset(0) as usize % page).next_multiple_of(page)
}

/// Whether gate and up are rows of one tensor, which is then mapped once.
fn joined(experts: &Experts) -> bool {
    experts.gate.name == experts.up.name
}

impl Plan {
    fn new(files: &Files, dtype: DType, only: Option<&[usize]>) -> Result<Self> {
        let g = files.geometry();
        let page = page()?;
        let native = dtype == DType::BF16 && g.hidden == 2048;
        let embedding = layout::embedding(files)?;
        let mut plan = Self {
            items: Vec::new(),
            bytes: mapped_bytes(&embedding, VOCAB, page),
            largest: 0,
            embedding,
        };
        for layer in 0..=g.layers {
            if layer < g.layers && only.is_some_and(|ids| !ids.contains(&layer)) {
                continue;
            }
            for m in layout::matrices(files, layer)? {
                let form = match m.key {
                    "attn_qkv.weight" | "attn_q.weight" | "output.weight" if native => Form::Exact,
                    "attn_gate.weight" | "ssm_out.weight" | "attn_output.weight" if native => {
                        Form::Panel
                    }
                    _ => Form::Dense,
                };
                plan.widened(layer, m.shape(), form(m), dtype, page);
            }
            if layer == g.layers {
                continue;
            }
            let experts = layout::experts(files, layer)?;
            if native && experts.packed() {
                let up = (!joined(&experts)).then_some(&experts.up);
                for b in [&experts.gate, &experts.down].into_iter().chain(up) {
                    let bytes = mapped_bytes(&b.stored, experts.count * b.stride, page);
                    plan.bytes += bytes;
                    plan.largest = plan.largest.max(bytes);
                }
                plan.items.push(Item {
                    layer,
                    key: "",
                    shape: Vec::new(),
                    form: Form::Mapped(experts),
                });
                continue;
            }
            for (m, exact) in [(experts.gate_up(), true), (experts.down(), false)] {
                let shape = vec![experts.count, m.rows / experts.count, m.width];
                let form = match (native, exact) {
                    (true, true) => Form::Exact(m),
                    (true, false) => Form::Panel(m),
                    _ => Form::Dense(m),
                };
                plan.widened(layer, shape, form, dtype, page);
            }
        }
        Ok(plan)
    }

    fn widened(
        &mut self,
        layer: usize,
        shape: Vec<usize>,
        form: Form,
        dtype: DType,
        page: usize,
    ) {
        let (Form::Dense(m) | Form::Panel(m) | Form::Exact(m)) = &form else {
            return;
        };
        let bytes = m.rows * m.width * dtype.size_of();
        // The ordinary reservation covers even an all-literal exact payload;
        // its tags come on top. While preparing one matrix at a time, the
        // original panel (at most 1 GiB) and the startup probes use the
        // otherwise idle 2 GiB graph workspace.
        let tags = match form {
            Form::Exact(_) => (bytes / 256).next_multiple_of(page),
            _ => 0,
        };
        let root = bytes.next_multiple_of(page);
        self.bytes += root + tags;
        self.largest = self.largest.max(root);
        self.items.push(Item {
            layer,
            key: m.key,
            shape,
            form,
        });
    }
}

const VOCAB: usize = crate::core::qwen4_encoding::VOCAB as usize;

impl Source {
    pub fn open(path: &Path) -> Result<Self> {
        Self::new(Arc::new(Files::open(path)?))
    }

    pub(crate) fn new(files: Arc<Files>) -> Result<Self> {
        Ok(Self {
            descriptor: files.descriptor().clone(),
            table: ple::Descriptor::from_set(&files)?,
            files,
        })
    }

    pub fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    pub(crate) fn files(&self) -> &Arc<Files> {
        &self.files
    }

    /// Exactly what `load` will hold, known before anything is allocated.
    pub(crate) fn weight_bytes(&self) -> Result<usize> {
        Ok(Plan::new(&self.files, DType::BF16, None)?.bytes)
    }

    // Unmapping a Metal root can leave its clean file pages on Darwin's
    // active list. The hint is only for a model that is no longer loaded.
    #[cfg(target_os = "macos")]
    pub(crate) fn retire_weights(&self) -> Result<()> {
        let text = self.files.text();
        for index in 0..text.shard_count() {
            let file = text.try_clone_shard_file(index)?;
            let map = memmap2::MmapOptions::new().map_raw_read_only(&file)?;
            // SAFETY: the temporary read-only view is never dereferenced or
            // exported. No Rust references or dirty data can be invalidated.
            unsafe { map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed)? };
        }
        Ok(())
    }

    pub fn load<'d>(&self, device: &'d MlxDevice, limit: usize) -> Result<Graph<'d>> {
        ensure!(self.descriptor.hidden == 2048, Refusal::Profile);
        self.map(device, DType::BF16, limit, None)
    }

    // `only` is for the independent real-shape layer probes. Such a graph
    // cannot run a full step: missing blocks have no substitute weights.
    pub(super) fn map<'d>(
        &self,
        device: &'d MlxDevice,
        dtype: DType,
        limit: usize,
        only: Option<&[usize]>,
    ) -> Result<Graph<'d>> {
        let d = &self.descriptor;
        ensure!(
            dtype == DType::BF16 || (d.hidden == 16 && dtype == DType::F32),
            Refusal::Profile
        );
        let plan = Plan::new(&self.files, dtype, only)?;
        ensure!(
            plan.largest <= device.metal_device().max_buffer_length() as usize
                && plan.bytes <= limit,
            Refusal::Placement
        );
        let mut banks: Vec<Bank> = (0..=d.block).map(|_| Bank::default()).collect();
        let mut registry = KernelRegistry::new();
        let kernels = Kernels::new(device, &mut registry)?;
        // Borrow 2 MiB of graph workspace until loading finishes. Write each
        // final panel on its device as we go, rather than faulting the whole
        // CPU-filled body back in on first decode.
        let mut stage = empty(device, DType::BF16, &[1 << 20])?;
        for item in plan.items {
            let bank = &mut banks[item.layer];
            let (matrix, exact) = match item.form {
                Form::Mapped(experts) => {
                    bank.blocks = Some(self.blocks(device, &experts)?);
                    continue;
                }
                Form::Dense(m) => {
                    let mut value = empty(device, dtype, &item.shape)?;
                    if dtype == DType::BF16 {
                        m.read(0, value.as_logical_mut_slice::<bf16>()?)?;
                    } else {
                        m.read(0, value.as_logical_mut_slice::<f32>()?)?;
                    }
                    bank.tensors.insert(item.key, value);
                    continue;
                }
                Form::Panel(m) => (m, false),
                Form::Exact(m) => (m, true),
            };
            let value = load_panels(device, &matrix, &item.shape, &kernels, &mut stage)?;
            if !exact {
                bank.tensors.insert(item.key, value);
                continue;
            }
            let stored = if item.shape.len() == 3 {
                let packed = ExactExperts::prepare(device, &mut registry, &value)?;
                // All operands were checked while packing. Exercise the
                // correction reader at both ends of the offset table.
                for expert in [0, 255usize] {
                    let n = 1024 * 2048;
                    let plane = value
                        .slice_view((expert * n * 2) as u64, n)
                        .with_shape(vec![64, 32, 16, 64])?;
                    verify_exact(device, &kernels, &plane, &packed.select(expert)?)?;
                }
                let bytes = packed.storage_bytes();
                bank.experts = Some(packed);
                bytes
            } else {
                let packed = ExactProjection::prepare(device, &mut registry, &value)?;
                verify_exact(device, &kernels, &value, &packed)?;
                let bytes = packed.storage_bytes();
                bank.exact = Some((item.key, packed));
                bytes
            };
            ensure!(
                stored <= value.data_byte_len() + value.data_byte_len() / 256,
                Refusal::Placement
            );
        }
        Ok(Graph {
            dense: Dense::new(device),
            registry,
            dtype,
            descriptor: d.clone(),
            banks,
            table: plan.embedding.map(VOCAB)?,
            embedding: plan.embedding,
            weight_bytes: plan.bytes,
            paired: self.files.projector().is_some(),
        })
    }

    fn blocks(&self, device: &MlxDevice, e: &Experts) -> Result<Blocks> {
        let load = |bank: &ExpertBank| self.files.text().load_tensor_mapped(&bank.name, device);
        let view = |bank: &ExpertBank, whole: &MlxBuffer| {
            let row = bank.stored.row_bytes;
            Quantized {
                blocks: whole.slice_view(
                    (bank.first * row) as u64,
                    whole.data_byte_len() - bank.first * row,
                ),
                ty: bank.stored.ty,
                stride: (bank.stride * row) as u64,
                rows: bank.rows as u32,
                width: bank.stored.width as u32,
            }
        };
        let gate = load(&e.gate)?;
        Ok(Blocks {
            up: if joined(e) {
                view(&e.up, &gate)
            } else {
                view(&e.up, &load(&e.up)?)
            },
            gate: view(&e.gate, &gate),
            down: view(&e.down, &load(&e.down)?),
        })
    }
}

// A register-layout check alone cannot attest that the consuming pipeline
// interpreted the operand the same way. Check both the decode and ragged
// prefill products before releasing each original matrix.
fn verify_exact(
    dev: &MlxDevice,
    kernels: &Kernels,
    panel: &MlxBuffer,
    exact: &ExactProjection,
) -> Result<()> {
    let n = panel.shape()[0] * 16;
    for rows in [1, 17] {
        let mut x = empty(dev, DType::BF16, &[rows, 2048])?;
        for (i, v) in x.as_logical_mut_slice::<bf16>()?.iter_mut().enumerate() {
            *v = bf16::from_f32(((i * 131 + 19) % 1009) as f32 / 512.0 - 1.);
        }
        let reference = empty(dev, DType::BF16, &[rows, n])?;
        let candidate = empty(dev, DType::BF16, &[rows, n])?;
        let mut enc = dev.command_encoder()?;
        kernels.project_ordered(
            &mut enc,
            dev,
            panel,
            &x,
            &reference,
            if rows == 1 && n == 8192 {
                Projection::Ahead
            } else {
                Projection::Standard
            },
        )?;
        exact.project(&mut enc, dev, &x, &candidate)?;
        enc.commit_and_wait()?;
        ensure!(
            reference.as_logical_slice::<u16>()? == candidate.as_logical_slice::<u16>()?,
            "Qwen4 packed projection startup mismatch rows={rows} outputs={n}"
        );
    }
    Ok(())
}

/// Widen one matrix into device panels, a chunk at a time.
fn load_panels(
    device: &MlxDevice,
    matrix: &Matrix,
    shape: &[usize],
    kernels: &Kernels,
    stage: &mut MlxBuffer,
) -> Result<MlxBuffer> {
    use mlx_native::ops::grouped_delta::single::panel_shape;
    let packed = empty(device, DType::BF16, &panel_shape(shape)?)?;
    let k = matrix.width;
    // 128 rows are whole panels, whole value heads and one decoding run.
    let piece = stage.element_count() / (128 * k) * (128 * k);
    ensure!(piece > 0, Refusal::Placement);
    let count = packed.element_count();
    for start in (0..count).step_by(piece) {
        let n = (count - start).min(piece);
        matrix.read(start / k, &mut stage.as_logical_mut_slice::<bf16>()?[..n])?;
        let src = stage.slice_view(0, n);
        let dst = packed.slice_view((start * 2) as u64, n);
        let mut enc = device.command_encoder()?;
        kernels.pack_panels(&mut enc, device, &src, &dst, k)?;
        enc.commit_and_wait()?;
    }
    Ok(packed)
}

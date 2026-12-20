use super::*;
use crate::convert::arch::qwen4exp::VerifiedSet;
use mlx_native::GgmlType;
use std::{collections::HashMap, path::Path, sync::Arc};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum Refusal {
    #[error("invalid Qwen4 graph source or missing authenticated companion")]
    Artifact,
    #[error("unsupported Qwen4 target graph profile")]
    Profile,
    #[error("Qwen4 target weights exceed placement budget")]
    Placement,
    #[error("invalid or mismatched Qwen4 target history")]
    History,
    #[error("missing or incompatible Qwen4 media substitution")]
    Media,
}

pub struct Source {
    set: Arc<VerifiedSet>,
    pub(super) descriptor: mtp::Descriptor,
    pub table: ple::Descriptor,
}

use mlx_native::ops::grouped_delta::single::{ExactExperts, ExactProjection, Kernels, Projection};

#[derive(Default)]
pub(super) struct Bank {
    // Mapped low-bit planes are all U8: retain the authenticated codec.
    tensors: HashMap<String, (MlxBuffer, GgmlType)>,
    // At most one eligible projection per bank: QKV, sparse query or untied head.
    exact: Option<(String, ExactProjection)>,
    experts: Option<ExactExperts>,
}
#[derive(Clone, Copy)]
pub(super) struct Weights<'a>(pub &'a Bank);
impl<'a> Weights<'a> {
    pub(super) fn exact(self, suffix: &str) -> Option<&'a ExactProjection> {
        self.0
            .exact
            .as_ref()
            .filter(|(key, _)| key == suffix)
            .map(|(_, projection)| projection)
    }
    pub(super) fn experts(self) -> Option<&'a ExactExperts> {
        self.0.experts.as_ref()
    }
    pub fn get(self, suffix: &str) -> Result<&'a MlxBuffer> {
        self.plane(suffix).map(|v| &v.0)
    }

    pub(super) fn plane(self, suffix: &str) -> Result<&'a (MlxBuffer, GgmlType)> {
        self.0
            .tensors
            .get(suffix)
            .with_context(|| format!("missing Qwen4 weight {suffix}"))
    }
}

// Use the same ownership boundary for the admission ledger and the loader.
// The appended block belongs to MTP, not to the target's prepared projections.
fn target_key<'a>(
    name: &'a str,
    block: usize,
    only: Option<&[usize]>,
) -> Result<Option<(usize, &'a str)>> {
    if name == ple::TABLE {
        return Ok(None);
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return Ok(Some((block, name)));
    };
    let (index, suffix) = rest.split_once('.').context(Refusal::Artifact)?;
    let index = index.parse::<usize>()?;
    ensure!(index <= block, Refusal::Artifact);
    Ok((index != block && only.is_none_or(|ids| ids.contains(&index))).then_some((index, suffix)))
}

// C2 has verified every shape and storage type. Classify each target matrix
// once by its authenticated profile, source dtype and projection geometry.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Mapped,
    Panel,
    Exact,
}

fn layout(ordered: bool, key: &str, ty: mlx_native::GgmlType, shape: &[usize]) -> Layout {
    if !ordered || ty != mlx_native::GgmlType::BF16 {
        return Layout::Mapped;
    }
    match key {
        "attn_qkv.weight" | "attn_q.weight" | "output.weight" | "ffn_gate_up_exps.weight"
            if shape.last() == Some(&2048) =>
        {
            Layout::Exact
        }
        "attn_gate.weight" | "ssm_out.weight" | "attn_output.weight" | "ffn_down_exps.weight" => {
            Layout::Panel
        }
        _ => Layout::Mapped,
    }
}

impl Layout {
    fn extra_bytes(self, bytes: usize, page: usize) -> Result<usize> {
        if self == Self::Exact {
            (bytes / 256)
                .checked_next_multiple_of(page)
                .context(Refusal::Placement)
        } else {
            Ok(0)
        }
    }
}

impl Source {
    // The ordinary matrix reservation covers even an all-literal payload.
    // Add page-rounded tags. While preparing one matrix at a time, the
    // original panel (at most 1 GiB) and startup probes use the otherwise
    // idle 2 GiB graph workspace. No original panel survives the iteration.
    pub(crate) fn exact_planes(
        set: &VerifiedSet,
        page: usize,
        block: usize,
        only: Option<&[usize]>,
    ) -> Result<usize> {
        let file = set.text();
        let ordered = set.profile.hidden() == 2048;
        let mut bytes = 0usize;
        for name in file.tensor_names() {
            let Some((_, key)) = target_key(name, block, only)? else {
                continue;
            };
            let info = file.tensor_info(name).context(Refusal::Artifact)?;
            let charge = layout(ordered, key, info.ggml_type, &info.shape)
                .extra_bytes(info.byte_len, page)?;
            bytes = bytes.checked_add(charge).context(Refusal::Placement)?;
        }
        Ok(bytes)
    }
    pub fn open(path: &Path) -> Result<Self> {
        let set = Arc::new(VerifiedSet::open(path).context(Refusal::Artifact)?);
        Self::from_verified(set)
    }

    pub(crate) fn from_verified(set: Arc<VerifiedSet>) -> Result<Self> {
        // D1 binds generation-independent target and draft value pins, even
        // when speculation is off. The table retains its own descriptor.
        let draft = mtp::Source::from_verified(Arc::clone(&set)).context(Refusal::Profile)?;
        let descriptor = draft.descriptor().clone();
        let table = ple::Descriptor::from_set(&set)?;
        Ok(Self {
            set,
            descriptor,
            table,
        })
    }

    pub fn descriptor(&self) -> &mtp::Descriptor {
        &self.descriptor
    }

    // Unmapping a Metal root can leave its clean file pages on Darwin's
    // active list. Hint only on the retired C2 body, using retained handles:
    // shard zero is metadata and the last shard is the independent PLE table.
    #[cfg(target_os = "macos")]
    pub(crate) fn retire_weights(&self) -> Result<()> {
        let text = self.set.text();
        for index in 1..text.shard_count() - 1 {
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
        let file = self.set.text();
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
        ensure!(page.is_power_of_two(), "invalid Qwen4 page size");
        let ordered = self.set.profile.hidden() == 2048;
        let mut total = 0usize;
        let mut plans = Vec::new();
        for name in file.tensor_names() {
            let Some((layer, key)) = target_key(name, d.block, only)? else {
                continue;
            };
            let info = file.tensor_info(name).context(Refusal::Artifact)?;
            let base = file
                .shard_info(info.shard_index)
                .context(Refusal::Artifact)?
                .tensor_data_offset;
            let root = if dtype == DType::BF16 {
                info.byte_len + ((base + info.offset) % page as u64) as usize
            } else {
                info.byte_len * 2
            }
            .next_multiple_of(page);
            let layout = layout(ordered, key, info.ggml_type, &info.shape);
            let extra = layout.extra_bytes(info.byte_len, page)?;
            total = total
                .checked_add(root)
                .and_then(|n| n.checked_add(extra))
                .context(Refusal::Placement)?;
            ensure!(
                root <= device.metal_device().max_buffer_length() as usize && total <= limit,
                Refusal::Placement
            );
            plans.push((name, layer, key, layout, info));
        }
        let mut banks: Vec<Bank> = (0..=d.block).map(|_| Bank::default()).collect();
        let mut registry = KernelRegistry::new();
        let mut packer = None;
        for (name, layer, key, layout, info) in plans {
            let value = if layout != Layout::Mapped {
                let base = file
                    .shard_info(info.shard_index)
                    .context(Refusal::Artifact)?
                    .tensor_data_offset;
                let offset = base.checked_add(info.offset).context(Refusal::Artifact)?;
                let bytes = info
                    .shape
                    .iter()
                    .try_fold(2usize, |a, &n| a.checked_mul(n))
                    .context(Refusal::Artifact)?;
                ensure!(bytes == info.byte_len, Refusal::Profile);
                let input = file.try_clone_shard_file(info.shard_index)?;
                // Verification used a different open file description. Avoid
                // caching a second body while filling the resident panels.
                VerifiedSet::prepare_table_reads(&input)?;
                // Borrow 2 MiB of graph workspace until loading finishes.
                // Write each final panel on its device as we go, rather than
                // faulting the whole CPU-filled body back in on first decode.
                if packer.is_none() {
                    packer = Some((
                        Kernels::new(device, &mut registry)?,
                        empty(device, DType::BF16, &[1 << 20])?,
                    ));
                }
                let (kernels, stage) = packer.as_mut().context(Refusal::Placement)?;
                load_panels(device, &input, offset, &info.shape, kernels, stage)?
            } else if dtype == DType::BF16 {
                file.load_tensor_mapped(name, device)?
            } else {
                file.load_tensor_f32(name, device)?
            };
            let expected = match info.ggml_type {
                GgmlType::BF16 => dtype,
                GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q8_0 if dtype == DType::BF16 => {
                    DType::U8
                }
                _ => return Err(Refusal::Profile.into()),
            };
            ensure!(
                value.dtype() == expected
                    && value.data_byte_len()
                        == info.byte_len * if dtype == DType::F32 { 2 } else { 1 },
                Refusal::Profile
            );
            if layout == Layout::Exact {
                let (kernels, _) = packer.as_ref().context(Refusal::Placement)?;
                let stored = if key == "ffn_gate_up_exps.weight" {
                    let bank = ExactExperts::prepare(device, &mut registry, &value)?;
                    // All operands were checked while packing. Exercise the
                    // correction reader at both ends of the offset table.
                    for expert in [0, 255usize] {
                        let n = 1024 * 2048;
                        let plane = value
                            .slice_view((expert * n * 2) as u64, n)
                            .with_shape(vec![64, 32, 16, 64])?;
                        verify_exact(device, kernels, &plane, &bank.select(expert)?)?;
                    }
                    let bytes = bank.storage_bytes();
                    ensure!(
                        banks[layer].experts.replace(bank).is_none(),
                        Refusal::Artifact
                    );
                    bytes
                } else {
                    let packed = ExactProjection::prepare(device, &mut registry, &value)?;
                    verify_exact(device, kernels, &value, &packed)?;
                    let bytes = packed.storage_bytes();
                    ensure!(
                        banks[layer]
                            .exact
                            .replace((key.to_owned(), packed))
                            .is_none(),
                        Refusal::Artifact
                    );
                    bytes
                };
                ensure!(
                    stored <= value.data_byte_len() + value.data_byte_len() / 256,
                    Refusal::Placement
                );
                continue;
            }
            banks[layer]
                .tensors
                .insert(key.to_owned(), (value, info.ggml_type));
        }
        Ok(Graph {
            dense: Dense::new(device),
            registry,
            dtype,
            descriptor: d.clone(),
            banks,
            weight_bytes: total,
            paired: self.set.projector().is_some(),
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

/// Consume an already authenticated tensor in contiguous chunks, not a
/// second persistent mapping. The destination becomes the sole device root.
fn load_panels(
    device: &MlxDevice,
    file: &std::fs::File,
    offset: u64,
    shape: &[usize],
    kernels: &Kernels,
    scratch: &mut MlxBuffer,
) -> Result<MlxBuffer> {
    use mlx_native::ops::grouped_delta::single::{panel_shape, PANEL_N};
    use std::os::unix::fs::FileExt;
    let layout = panel_shape(shape)?;
    let packed = empty(device, DType::BF16, &layout)?;
    let k = *shape.last().context(Refusal::Artifact)?;
    let piece = scratch.element_count() / (PANEL_N * k) * (PANEL_N * k);
    ensure!(piece > 0, Refusal::Placement);
    let mut cursor = offset;
    let count = packed.element_count();
    for start in (0..count).step_by(piece) {
        let n = (count - start).min(piece);
        let words = &mut scratch.as_logical_mut_slice::<u16>()?[..n];
        file.read_exact_at(bytemuck::cast_slice_mut(words), cursor)?;
        let src = scratch.slice_view(0, n);
        let dst = packed.slice_view((start * 2) as u64, n);
        let mut enc = device.command_encoder()?;
        kernels.pack_panels(&mut enc, device, &src, &dst, k)?;
        enc.commit_and_wait()?;
        cursor += (n * 2) as u64;
    }
    #[cfg(target_os = "macos")]
    {
        // A second activation can otherwise keep tens of GiB of the input
        // live alongside the completed device panels. Retire only the clean
        // copy of this tensor. This hint earns no credit in admission.
        let bytes = usize::try_from(cursor - offset)?;
        let source = memmap2::MmapOptions::new()
            .offset(offset)
            .len(bytes)
            .map_raw_read_only(file)?;
        // SAFETY: the authenticated source is immutable, and this temporary
        // view is never dereferenced. The packed destination is independent.
        unsafe { source.unchecked_advise(memmap2::UncheckedAdvice::DontNeed)? };
    }
    Ok(packed)
}

use super::*;
use crate::convert::arch::qwen4exp::VerifiedSet;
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

pub(super) type Bank = HashMap<String, MlxBuffer>;
#[derive(Clone, Copy)]
pub(super) struct Weights<'a>(pub &'a Bank);
impl<'a> Weights<'a> {
    pub fn get(self, suffix: &str) -> Result<&'a MlxBuffer> {
        self.0
            .get(suffix)
            .with_context(|| format!("missing Qwen4 weight {suffix}"))
    }
}

impl Source {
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
        let mut total = 0usize;
        let mut plans = Vec::new();
        for name in file.tensor_names() {
            if name == "per_layer_token_embd.weight" {
                continue;
            }
            let (layer, key) = if let Some(rest) = name.strip_prefix("blk.") {
                let (index, suffix) = rest.split_once('.').context(Refusal::Artifact)?;
                let index = index.parse::<usize>()?;
                if index == d.block || only.is_some_and(|ids| !ids.contains(&index)) {
                    continue;
                }
                ensure!(index < d.block, Refusal::Artifact);
                (index, suffix)
            } else {
                (d.block, name)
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
            total = total.checked_add(root).context(Refusal::Placement)?;
            ensure!(
                root <= device.metal_device().max_buffer_length() as usize && total <= limit,
                Refusal::Placement
            );
            plans.push((name, layer, key));
        }
        let mut banks: Vec<Bank> = (0..=d.block).map(|_| Bank::new()).collect();
        let mut panel_keys = 0usize;
        let mut panel_bytes = 0usize;
        let mut read_scratch = Vec::new();
        let start = std::time::Instant::now();
        let flags = match std::env::var("QWEN4_EXPERIMENTAL_PANELS").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("none") => 0u8,
            Ok("head") => 1,
            Ok("head+dense") => 3,
            Ok("all") => 7,
            _ => anyhow::bail!("invalid Qwen4 panel experiment"),
        };
        for (name, layer, key) in plans {
            let panel = match key {
                "output.weight" => flags & 1 != 0,
                "attn_qkv.weight" | "attn_gate.weight" | "ssm_out.weight" | "attn_q.weight"
                | "attn_output.weight" => flags & 2 != 0,
                "ffn_gate_up_exps.weight" | "ffn_down_exps.weight" => flags & 4 != 0,
                _ => false,
            };
            let value = if d.hidden == 2048 && dtype == DType::BF16 && panel {
                let info = file.tensor_info(name).context(Refusal::Artifact)?;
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
                if read_scratch.is_empty() {
                    // Startup only. Borrow 2 MiB of L2's 2 GiB graph workspace;
                    // `limit` covers persistent weight roots, not graph scratch.
                    read_scratch.resize(1 << 20, 0u16);
                }
                panel_bytes += bytes;
                panel_keys += 1;
                load_panels(device, &input, offset, &info.shape, &mut read_scratch)?
            } else if dtype == DType::BF16 {
                file.load_tensor_mapped(name, device)?
            } else {
                file.load_tensor_f32(name, device)?
            };
            ensure!(value.dtype() == dtype, Refusal::Profile);
            banks[layer].insert(key.to_owned(), value);
        }
        eprintln!(
            "Q4_LOAD panels={flags} bytes={panel_bytes} tensors={panel_keys} scratch={} us={}",
            read_scratch.len() * 2,
            start.elapsed().as_micros()
        );
        Ok(Graph {
            dense: Dense::new(device),
            registry: KernelRegistry::new(),
            dtype,
            descriptor: d.clone(),
            banks,
            weight_bytes: total,
            paired: self.set.projector().is_some(),
        })
    }
}

/// Consume an already authenticated tensor in contiguous chunks, not a
/// second persistent mapping. The destination becomes the sole device root.
fn load_panels(
    device: &MlxDevice,
    file: &std::fs::File,
    offset: u64,
    shape: &[usize],
    scratch: &mut [u16],
) -> Result<MlxBuffer> {
    use mlx_native::ops::grouped_delta::single::{pack_panels, panel_shape, PANEL_N};
    use std::os::unix::fs::FileExt;
    let layout = panel_shape(shape)?;
    let mut packed = empty(device, DType::BF16, &layout)?;
    let k = *shape.last().context(Refusal::Artifact)?;
    let piece = scratch.len() / (PANEL_N * k) * (PANEL_N * k);
    ensure!(piece > 0, Refusal::Placement);
    let mut cursor = offset;
    for dst in packed.as_logical_mut_slice::<u16>()?.chunks_mut(piece) {
        let src = &mut scratch[..dst.len()];
        file.read_exact_at(bytemuck::cast_slice_mut(src), cursor)?;
        pack_panels(src, dst, k)?;
        cursor += std::mem::size_of_val(src) as u64;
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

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
        for (name, layer, key) in plans {
            let value = if dtype == DType::BF16 {
                file.load_tensor_mapped(name, device)?
            } else {
                file.load_tensor_f32(name, device)?
            };
            ensure!(value.dtype() == dtype, Refusal::Profile);
            banks[layer].insert(key.to_owned(), value);
        }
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

//! ADR-069 D1: the native, appended QSA block. No external-drafter taps or
//! speculation policy. C2 owns artifact verification; this loader places only
//! the draft and the two untied tables it shares with the target.
mod binding;
mod fusion;
#[cfg(test)]
mod tests;

pub use binding::{CaptureSite, Descriptor, DraftKind, Refusal};
pub use fusion::{Fusion, PreMixer, Successor};

use super::cache::Fingerprint;
use crate::convert::arch::qwen4exp::VerifiedSet;
use crate::core::qwen4_encoding::VOCAB;
use anyhow::{ensure, Context, Result};
use mlx_native::{MlxBuffer, MlxDevice};
use std::{path::Path, sync::Arc};

// One typed role per *stored* tensor. The source's combined index projection
// becomes two row spans; fc_embedding and fc_hidden become two column spans.
macro_rules! roles {
    ($($role:ident => $suffix:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Weight { $($role),+ }
        impl Weight {
            pub const ALL: [Self; 31] = [$(Self::$role),+];
            pub fn suffix(self) -> &'static str {
                match self { $(Self::$role => concat!($suffix, ".weight")),+ }
            }
        }
    };
}
roles! {
    EmbeddingNorm => "nextn.enorm",
    HiddenNorm => "nextn.hnorm",
    Projection => "nextn.eh_proj",
    AttentionNorm => "hc_attn_norm",
    AttentionDown => "hc_attn_down",
    AttentionUp => "hc_attn_up",
    AttentionInject => "hc_attn_inject",
    Query => "attn_q",
    Key => "attn_k",
    Value => "attn_v",
    Output => "attn_output",
    QueryNorm => "attn_q_norm",
    KeyNorm => "attn_k_norm",
    IndexQuery => "indexer.q_proj",
    IndexKey => "indexer.k_proj",
    IndexQueryNorm => "indexer.q_norm",
    IndexKeyNorm => "indexer.k_norm",
    MlpNorm => "hc_ffn_norm",
    MlpDown => "hc_ffn_down",
    MlpUp => "hc_ffn_up",
    MlpInject => "hc_ffn_inject",
    Router => "ffn_gate_inp",
    ExpertGateUp => "ffn_gate_up_exps",
    ExpertDown => "ffn_down_exps",
    SharedRouter => "ffn_gate_inp_shexp",
    SharedGate => "ffn_gate_shexp",
    SharedUp => "ffn_up_shexp",
    SharedDown => "ffn_down_shexp",
    MixerNorm => "nextn.hc_head_norm",
    MixerDown => "nextn.hc_head_down",
    MixerUp => "nextn.hc_head_up",
}

const EMBEDDING: &str = "token_embd.weight";
const HEAD: &str = "output.weight";

/// Per-tensor mapped roots, including page prefixes and tails. Shared roots
/// are charged once for both consumers. Not an estimate of resident pages.
#[derive(Debug, Clone, Copy, Default)]
pub struct Placement {
    pub shared_bytes: usize,
    pub draft_bytes: usize,
    pub largest_root: usize,
}

impl Placement {
    pub fn total(self) -> usize {
        self.shared_bytes + self.draft_bytes
    }
}

pub struct Source {
    set: Arc<VerifiedSet>,
    descriptor: Descriptor,
    placement: Placement,
}

/// A no-copy tensor root owns its containing pages, including the prefix
/// before an unaligned tensor and the final partial page.
pub(crate) fn mapped_root_bytes(
    file: &mlx_native::GgufFile,
    name: &str,
    page: usize,
) -> Result<usize> {
    let info = file
        .tensor_info(name)
        .with_context(|| format!("missing {name}"))?;
    let base = file
        .shard_info(info.shard_index)
        .context("missing owner")?
        .tensor_data_offset;
    let prefix = usize::try_from((base + info.offset) % page as u64)?;
    Ok((info.byte_len + prefix).next_multiple_of(page))
}

impl Source {
    pub fn open(path: &Path) -> Result<Self> {
        Self::from_verified(Arc::new(VerifiedSet::open(path)?))
    }

    pub(crate) fn from_verified(set: Arc<VerifiedSet>) -> Result<Self> {
        let descriptor = Descriptor::inspect(&set)?;
        let text = set.text();
        // SAFETY: sysconf reads one scalar system parameter; no pointers.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
        ensure!(page.is_power_of_two(), "invalid host page size");
        let bytes = |name: &str| mapped_root_bytes(text, name, page);
        let mut placement = Placement::default();
        for name in [EMBEDDING, HEAD] {
            let n = bytes(name)?;
            placement.shared_bytes += n;
            placement.largest_root = placement.largest_root.max(n);
        }
        for role in Weight::ALL {
            let n = bytes(&descriptor.name(role))?;
            placement.draft_bytes += n;
            placement.largest_root = placement.largest_root.max(n);
        }
        Ok(Self {
            set,
            descriptor,
            placement,
        })
    }

    pub fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }
    pub fn placement(&self) -> Placement {
        self.placement
    }

    /// Validate the requested pairing *before* creating either owner's first
    /// mapping. The returned handles do not borrow the GGUF or its descriptors.
    pub fn load<'d>(
        &self,
        expected: &Descriptor,
        device: &'d MlxDevice,
        mapped_limit: usize,
    ) -> Result<(Arc<Target>, NativeMtp<'d>)> {
        self.descriptor.check(expected)?;
        ensure!(
            self.placement.total() <= mapped_limit
                && self.placement.largest_root
                    <= device.metal_device().max_buffer_length() as usize,
            Refusal::Placement
        );
        let map = |name: &str| {
            self.set
                .text()
                .load_tensor_mapped(name, device)
                .with_context(|| format!("mapping Qwen4 {name}"))
        };
        let target = Arc::new(Target {
            descriptor: self.descriptor.clone(),
            embedding: map(EMBEDDING)?,
            head: map(HEAD)?,
        });
        let weights = Weight::ALL
            .into_iter()
            .map(|role| map(&self.descriptor.name(role)))
            .collect::<Result<Vec<_>>>()?;
        let draft = NativeMtp {
            device,
            target: Arc::clone(&target),
            weights,
        };
        Ok((target, draft))
    }
}

/// Shared I/O of the exact target, not a copy of its vocabulary or a second
/// embedding model. Both buffers own their own native no-copy backing.
pub struct Target {
    descriptor: Descriptor,
    embedding: MlxBuffer,
    head: MlxBuffer,
}

impl Target {
    pub fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }
    pub fn embedding(&self) -> &MlxBuffer {
        &self.embedding
    }
    pub fn head(&self) -> &MlxBuffer {
        &self.head
    }

    pub fn embedding_row(&self, id: u32) -> Result<&[u16]> {
        ensure!(id < VOCAB, Refusal::TokenMap);
        let h = self.descriptor.hidden;
        let start = id as usize * h;
        Ok(&self.embedding.as_slice::<u16>()?[start..start + h])
    }
}

pub struct NativeMtp<'d> {
    device: &'d MlxDevice,
    target: Arc<Target>,
    weights: Vec<MlxBuffer>,
}

impl NativeMtp<'_> {
    pub fn target(&self) -> &Target {
        &self.target
    }
    pub fn weight(&self, role: Weight) -> &MlxBuffer {
        &self.weights[role as usize]
    }

    /// Value for G1's native_mtp field. Content, capture semantics and the
    /// complete target identity all participate, not just the appended block.
    pub fn fingerprint(&self) -> Result<Fingerprint> {
        self.target.descriptor.fingerprint()
    }
}

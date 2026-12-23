//! Content and effective execution policy for V4.1-1017 cache reuse.
//! Physical allocation size, source paths and in-process handles are not identity.

use anyhow::{bail, ensure, Result};
use sha2::{Digest, Sha256};

use crate::inference::models::deepseek4::{
    layer_plan::{LayerPlan, Source},
    Deepseek4Config, Deepseek4Variant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ReplayPolicy {
    Exact = 0,
    /// Encoder-only prefill followed by replay of the last sliding window.
    CedLastWindow = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AttentionPrecision {
    Bf16 = 0,
    F16 = 1,
    F32 = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OutputHead {
    AsLoaded = 0,
    Q8Group64 = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftPolicy {
    Disabled,
    Dspark {
        artifact_sha256: [u8; 32],
        /// Speculative-row execution, not the always-exact acceptance rule.
        exact_rows: bool,
        adaptive: bool,
        /// Resolved proposal depth, distinct from the model's block size.
        depth: u32,
    },
}

/// Bind the resolved modes, not requested flags or loading defaults. Digests
/// come from the loaded sources: the whole model (all ordered members for a
/// split set), the complete Engram shard, and the enabled draft artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheIdentity {
    pub model_sha256: [u8; 32],
    pub engram_sha256: [u8; 32],
    /// F1s binds raw vector bytes, target geometry, hook and effective dose.
    pub glp_sha256: Option<[u8; 32]>,
    /// Whole-file digest, including region topology and donor coordinates.
    pub graft_sha256: Option<[u8; 32]>,
    pub replay: ReplayPolicy,
    pub attention: AttentionPrecision,
    pub flash_attention: bool,
    pub output_head: OutputHead,
    pub draft: DraftPolicy,
    /// Quantized projections run as stored instead of restored to their grid.
    pub stored_dense: bool,
}

impl CacheIdentity {
    pub fn is_approximate(&self) -> bool {
        self.replay == ReplayPolicy::CedLastWindow
    }

    pub fn has_draft(&self) -> bool {
        matches!(self.draft, DraftPolicy::Dspark { .. })
    }

    /// Stable across processes and builds. Bump the domain version on changes
    /// to encoding or to graph semantics not represented by a field below.
    pub fn fingerprint(&self, config: &Deepseek4Config) -> Result<[u8; 32]> {
        let mut hash = Sha256::new();
        // Prior served images contain width-dependent verification and draft
        // rows. Full-forward arithmetic and its persisted images are unchanged.
        if self.is_approximate() {
            hash.update(b"hf2q\0deepseek41\0flash1017\0cache-identity\0v2\0");
        } else {
            hash.update(b"hf2q\0deepseek41\0flash1017\0cache-identity\0v1\0");
        }
        hash.update(self.model_sha256);
        hash.update(self.engram_sha256);
        hash.update([
            self.replay as u8,
            self.attention as u8,
            u8::from(self.flash_attention),
            self.output_head as u8,
        ]);
        match &self.draft {
            DraftPolicy::Disabled => hash.update([0]),
            DraftPolicy::Dspark {
                artifact_sha256,
                exact_rows,
                adaptive,
                depth,
            } => {
                hash.update([1, u8::from(*exact_rows), u8::from(*adaptive)]);
                hash.update(depth.to_le_bytes());
                hash.update(artifact_sha256);
            }
        }
        hash_topology(&mut hash, config)?;
        if let Some(key) = self.glp_sha256 {
            hash.update(b"\0glp\0v1\0");
            hash.update(key);
        }
        if let Some(key) = self.graft_sha256 {
            hash.update(b"\0graft\0flash1214\0v1\0");
            hash.update(key);
        }
        if self.stored_dense {
            hash.update(b"\0stored-dense\0v1\0");
        }
        Ok(hash.finalize().into())
    }
}

fn hash_topology(hash: &mut Sha256, config: &Deepseek4Config) -> Result<()> {
    let Deepseek4Variant::V41Flash1017(extra) = &config.variant else {
        bail!("V4.1 cache identity requires a Flash-1017 model");
    };
    let layers = config.num_hidden_layers as usize;
    ensure!(
        config.layer_plans.len() == layers
            && config.swiglu_clamp_experts.len() == layers
            && config.swiglu_clamp_shared.len() == layers,
        "V4.1 cache identity requires a complete per-layer configuration"
    );
    // All scalars have a fixed width. Hash floats by their IEEE bits, not
    // formatted decimals. The three per-layer arrays share one count.
    for word in [
        config.hidden_size,
        config.hidden_size_out,
        config.num_hidden_layers,
        config.max_position_embeddings,
        config.vocab_size,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
        config.rope_head_dim,
        config.rope_theta.to_bits(),
        config.rope_factor.to_bits(),
        config.original_context_length,
        config.yarn_beta_fast.to_bits(),
        config.yarn_beta_slow.to_bits(),
        config.q_lora_rank,
        config.o_lora_rank,
        config.output_groups,
        config.sliding_window,
        config.compress_rope_theta.to_bits(),
        config.index_num_heads,
        config.index_head_dim,
        config.index_top_k,
        config.rms_norm_eps.to_bits(),
        config.num_experts,
        config.num_experts_per_tok,
        config.num_shared_experts,
        config.expert_intermediate_size,
        config.route_scale.to_bits(),
        u32::from(config.normalize_topk),
        config.hyper_connection_count,
        config.hyper_connection_sinkhorn_iterations,
        config.hyper_connection_epsilon.to_bits(),
        config.hash_layer_count,
        extra.candidate_block_size,
        extra.candidate_top_k_blocks,
        extra.engram_head_dim,
    ] {
        hash.update(word.to_le_bytes());
    }
    hash.update(extra.engram.layout_fingerprint());
    for clamp in config
        .swiglu_clamp_experts
        .iter()
        .chain(&config.swiglu_clamp_shared)
    {
        hash.update(clamp.to_le_bytes());
    }
    for &plan in &config.layer_plans {
        let LayerPlan::Flash1017 {
            attention,
            engram_slot,
        } = plan
        else {
            bail!("V4.1 cache identity cannot include a 0731 layer");
        };
        match engram_slot {
            None => hash.update([0]),
            Some(slot) => {
                hash.update([1]);
                hash.update((slot as u64).to_le_bytes());
            }
        }
        // Ratio 0 is window-only. KV, index and candidate publication are
        // independent; fingerprint the resolved producer/consumer edges.
        hash.update(plan.ratio().to_le_bytes());
        if let Some(shared) = attention {
            for source in [Some(shared.kv), Some(shared.index), shared.candidates] {
                match source {
                    None => hash.update([0]),
                    Some(Source::Produce) => hash.update([1]),
                    Some(Source::Reuse(layer)) => {
                        hash.update([2]);
                        hash.update(layer.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;

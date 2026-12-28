//! Qwen3.5 / Qwen3.5-MoE inference support.
//!
//! Entry point for **both** variants:
//!
//! * **Dense** (`general.architecture = "qwen35"`) — 27B dense Qwen3.5.
//! * **MoE** (`general.architecture = "qwen35moe"`) — 35B-A3B mixture of experts.
//!
//! Both variants share ≥90% of the forward surface (linear-attention,
//! gated full-attention, MROPE, MTP, tokenizer, hybrid KV cache, every
//! mlx-native kernel). Only the FFN block differs.
//!
//! Owned by **ADR-013**. Companion conversion spec is ADR-012.
//!
//! # Module layout
//!
//! * `mod.rs` (this file) — shared: [`Qwen35Config`], [`Qwen35LayerKind`],
//!   [`Qwen35Variant`], metadata parser, `ARCH_QWEN35*` constants.
//! * `dense.rs` — 27B dense-specific: SwiGLU FFN, tensor-name resolution,
//!   dense forward entry point.
//! * `moe.rs` — MoE-specific: 256-expert dispatch, shared-expert-gate,
//!   MoE tensor-name resolution, MoE forward entry point.
//! * `kernels.rs` — thin wrappers around mlx-native's new ops.
//! * `kv_cache.rs` — hybrid cache (full-attention KV + linear-attention SSM state).

use anyhow::{anyhow, bail, Result};
use mlx_native::gguf::{GgufFile, MetadataValue};

pub mod activation_capture_real;
pub(crate) mod carry_memory;
pub mod chunk_allocs_arena;
pub mod decode_pool;
pub mod delta_net;
pub mod dense;
pub mod dense_ffn_arena;
pub mod dn_prefill_arena;
pub mod dump_bisect;
pub(super) mod encoder_stage;
pub(crate) mod execution_dispatch;
pub mod fa_prefill_arena;
pub mod fa_projections_arena;
pub mod ffn;
pub mod expert_storage;
pub(crate) mod canonical_experts;
mod gpu_expert_dispatch;
pub mod forward_cpu;
pub mod forward_gpu;
pub mod full_attn;
pub mod gpu_delta_net;
pub mod gpu_ffn;
pub mod gpu_full_attn;
pub(crate) mod prefill_memory;
pub(super) mod gqa_q2_policy;
pub mod in_memory_loader;
pub use chunk_allocs_arena::ChunkAllocsArena;
pub use dense_ffn_arena::{
    DenseFfnArena, DenseFfnOutputRingBuffer, LayerBoundaryArena, MoeFfnArena,
    MoeFfnOutputRingBuffer,
};
pub use dn_prefill_arena::DnPrefillArena;
pub use fa_prefill_arena::FaPrefillArena;
pub use fa_projections_arena::FaProjectionsArena;
pub mod io_heads;
pub(crate) mod joint_decode_core;
pub(crate) mod joint_decode_routes;
pub(crate) mod joint_mixer_fused;
pub(crate) mod joint_projection;
pub(crate) mod joint_step_options;
pub(crate) use forward_gpu::{
    Qwen35JointOutput, Qwen35JointRow, Qwen35JointRowOutput, Qwen35JointVerify,
    Qwen35JointVerifyLane, Qwen35JointVerifyPending,
};
pub mod kernels;
pub mod kv_cache;
pub mod model;
pub mod moe;
pub(crate) mod moe_batched;
mod moe_live_tiles;
mod moe_live_tiles_fused;
pub mod mtp;
pub mod mtp_weights_load;
pub(crate) mod prefill_fold;
pub(crate) mod prefill_joint;
pub(crate) mod prefill_keep_fresh;
pub(crate) mod prefill_prepared;
pub(crate) mod prepared_projection;
pub(crate) mod prepared_scratch;
pub(crate) mod replay_arena;
mod source_config;
pub(crate) mod source_precision;
pub(crate) mod resume_attn_fast;
pub mod routing_policy;
pub mod spec_decode;
pub mod tokenizer;
pub(crate) mod verify_attn_tile;
pub(crate) mod verifier_output_memory;
pub(crate) mod verify_decision;
pub mod wave5b8_profile;
pub mod weight_loader;
pub mod weight_pool;

/// `general.architecture` value for the dense variant.
pub const ARCH_QWEN35: &str = "qwen35";
/// `general.architecture` value for the MoE variant.
pub const ARCH_QWEN35MOE: &str = "qwen35moe";

/// Canonical GGUF shape for the sigmoid shared-expert router.
///
/// Hugging Face stores this linear weight as `[1, hidden]`; Qwen conversion
/// squeezes the singleton output dimension so the F32 GGUF tensor is the
/// length-`hidden` vector consumed by the runtime dot product.
pub(crate) fn shared_expert_gate_shape(hidden: usize) -> [usize; 1] {
    [hidden]
}

/// `general.architecture` value emitted by hf2q's Wedge-4f convert pipeline
/// for **Qwen3-VL text** models (`Qwen/Qwen3-VL-2B-Instruct`,
/// `Qwen/Qwen3-VL-4B-Instruct`, etc.).
///
/// This is the dense Qwen3-VL variant. Note the underscore: the value is
/// `qwen3_vl`, not the peer's `qwen3vl`. hf2q's convert pipeline
/// (`src/convert/...`) preserves HF's `model_type = "qwen3_vl_text"` family
/// stem when it stamps `general.architecture`. Both the underscored and
/// non-underscored variants are recognized by [`is_qwen3_vl_arch`] so we
/// stay forward-compatible with future convert-pipeline alignment.
///
/// Wedge-4 / iter-227 (2026-05-02) introduces this constant solely so the
/// runtime arch dispatch in `serve::cmd_generate` and
/// `serve::api::engine::LoadedModel::load` can detect Qwen3-VL GGUFs and
/// route them with an operator-actionable error rather than falling
/// through to the Gemma 4 path and dying inside the per-layer MoE expert
/// loader with `missing blk.0.ffn_gate_up_exps.weight`.
///
/// **Why not route to `Qwen35Model::load_from_gguf`?** Qwen3-VL text is a
/// plain dense transformer with `attn_{q,k,v,o}` + `ffn_{gate,up,down}`
/// tensors and zero SSM / DeltaNet structure. [`Qwen35Config::from_gguf`]
/// requires `{prefix}.ssm.{state_size,group_count,inner_size,conv_kernel}`
/// and `{prefix}.full_attention_interval` keys, none of which are emitted
/// by Wedge-4f convert (correctly: Qwen3-VL has none of those features).
/// A separate `Qwen3VlModel` load path is the structurally honest answer
/// and is iter-228+ scope; iter-227 closes only the dispatch gap.
pub const ARCH_QWEN3_VL: &str = "qwen3_vl";

/// The peer's `general.architecture` string for the same family
/// (no underscore). Recognized so a future convert-pipeline alignment to
/// that string doesn't silently re-break dispatch.
pub const ARCH_QWEN3VL_UPSTREAM: &str = "qwen3vl";

/// The peer's `general.architecture` string for the **MoE**
/// Qwen3-VL variant (e.g. `Qwen3-VL-30B-A3B`). hf2q does not yet emit
/// or load this variant, but it is recognized by [`is_qwen3_vl_arch`]
/// so the dispatch error message tells the operator we know what they
/// have but cannot serve it yet (rather than falling through silently).
pub const ARCH_QWEN3VLMOE_UPSTREAM: &str = "qwen3vlmoe";

/// True iff `arch` is any Qwen3-VL `general.architecture` string we
/// recognize — covers both hf2q's underscored convention (`qwen3_vl`) and
/// the peer's no-underscore convention (`qwen3vl`,
/// `qwen3vlmoe`). Used at the runtime dispatch sites in
/// `serve::cmd_generate` and `serve::api::engine::LoadedModel::load` so
/// either arch-string spelling lands on the same operator-actionable
/// error path.
///
/// Returns `false` for `qwen35` / `qwen35moe` (those route through the
/// existing Qwen3.5 dense + MoE paths) and for unrelated arches like
/// `gemma4`, `bert`, `nomic-bert`, etc.
pub fn is_qwen3_vl_arch(arch: &str) -> bool {
    arch == ARCH_QWEN3_VL || arch == ARCH_QWEN3VL_UPSTREAM || arch == ARCH_QWEN3VLMOE_UPSTREAM
}

/// True iff a Qwen3-VL `general.architecture` string identifies the
/// MoE variant (Qwen3-VL-30B-A3B etc.). Today only the upstream
/// `qwen3vlmoe` value triggers this; hf2q's convert pipeline does not
/// yet emit a Qwen3-VL-MoE GGUF, but the predicate is wired so the
/// dispatch error message can distinguish dense vs MoE Qwen3-VL.
pub fn is_qwen3_vl_moe_arch(arch: &str) -> bool {
    arch == ARCH_QWEN3VLMOE_UPSTREAM
}

/// Dense vs MoE flavor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen35Variant {
    Dense,
    Moe,
}

impl Qwen35Variant {
    /// Resolve from a `general.architecture` metadata string.
    pub fn from_arch(arch: &str) -> Option<Self> {
        match arch {
            ARCH_QWEN35 => Some(Qwen35Variant::Dense),
            ARCH_QWEN35MOE => Some(Qwen35Variant::Moe),
            _ => None,
        }
    }

    /// The metadata-key prefix this variant emits (e.g. `qwen35moe.`).
    pub fn key_prefix(&self) -> &'static str {
        match self {
            Qwen35Variant::Dense => ARCH_QWEN35,
            Qwen35Variant::Moe => ARCH_QWEN35MOE,
        }
    }
}

/// Per-layer kind for the Qwen3.5 interleaved hybrid stack.
///
/// **Distinct from Gemma-4's `LayerType::{Sliding, Full}`** (different
/// semantic axis). Per `project_model_class_split.md` and ADR-013
/// Decision 2, Qwen3.5 owns its own enum in its own module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen35LayerKind {
    /// Gated DeltaNet linear-attention block.
    LinearAttention,
    /// Gated full-attention block (standard SDPA with output gate).
    FullAttention,
}

/// MoE-only config fields. `None` on the dense variant.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35MoeConfig {
    /// Per-expert FFN hidden size (512 for Qwen3.5-MoE).
    pub moe_intermediate_size: u32,
    /// Total number of experts (256 for Qwen3.5-MoE).
    pub num_experts: u32,
    /// Experts activated per token (8 for Qwen3.5-MoE).
    pub num_experts_per_tok: u32,
    /// Shared-expert FFN hidden size (512 for Qwen3.5-MoE). Shared experts
    /// are gated by a separate sigmoid — see ADR-013 Decision 13.
    pub shared_expert_intermediate_size: u32,
}

/// Full architecture config for a Qwen3.5 or Qwen3.5-MoE model.
///
/// Source of truth is the GGUF metadata. See [`Qwen35Config::from_gguf`] for
/// the exact key-to-field mapping — grounded in the apex GGUF dump on
/// 2026-04-23.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    pub variant: Qwen35Variant,

    // --- Global dims / counts ---
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    /// Full-attention Q-head count.
    pub num_attention_heads: u32,
    /// Full-attention KV-head count (GQA).
    pub num_key_value_heads: u32,
    /// Full-attention per-head dim (= attention.key_length = attention.value_length; 256 for Qwen3.5).
    pub head_dim: u32,

    // --- Linear-attention (Gated DeltaNet) dims ---
    /// Number of K heads in the linear-attention branch.
    pub linear_num_key_heads: u32,
    /// Number of V heads in the linear-attention branch (>= linear_num_key_heads; GQA).
    pub linear_num_value_heads: u32,
    pub linear_key_head_dim: u32,
    pub linear_value_head_dim: u32,
    /// 1D conv kernel width for the SSM conv1d (4 for Qwen3.5).
    pub linear_conv_kernel_dim: u32,

    // --- Layer stack layout ---
    /// Full-attention layer period (4 for Qwen3.5: layers 3, 7, 11, ... are full attention).
    pub full_attention_interval: u32,
    /// Per-layer kind. Authoritative. Computed from `full_attention_interval`
    /// when `layer_types` is not emitted as an explicit GGUF array (current
    /// peer/apex convention; kept as a Vec so future metadata can
    /// override on a per-layer basis).
    pub layer_types: Vec<Qwen35LayerKind>,

    // --- RoPE / MROPE ---
    pub partial_rotary_factor: f32, // 0.25 for Qwen3.5 (rotary_dim / head_dim)
    pub rope_theta: f64,            // 1e7 for Qwen3.5
    pub rotary_dim: u32,            // 64 for Qwen3.5 (= partial_rotary_factor * head_dim)
    pub mrope_section: [u32; 4],    // [11, 11, 10, 0] for Qwen3.5
    /// IMROPE interleaved mode. Always `true` for Qwen3.5 (per the model family's
    /// runtime convention — `GGML_ROPE_TYPE_IMROPE == 40`).
    pub mrope_interleaved: bool,

    // --- Norm ---
    pub rms_norm_eps: f32, // 1e-6 for Qwen3.5

    // --- Misc runtime flags ---
    pub max_position_embeddings: u32,
    pub vocab_size: u32,
    pub attn_output_gate: bool,     // true for Qwen3.5
    pub mtp_num_hidden_layers: u32, // 0 if MTP absent (apex GGUF case)
    /// Whether the MTP NextN block carries its own dedicated `embed_tokens` table.
    ///
    /// Qwen3.5 MTP models (e.g. Qwen3.5-Coder) ship `mtp.embed_tokens.weight`; the
    /// HF config flag `mtp_use_dedicated_embeddings == True`.  Qwen3.6 27B + 35B-A3B
    /// instead share the main model's `token_embd.weight` (HF flag `False`); convert
    /// correctly skips emitting `blk.{N}.nextn.embed_tokens.weight` and the loader
    /// must reuse the main verifier embedding table.
    ///
    /// Default `true` matches the historical Qwen3.5 baseline assumed by ADR-013 P14.
    /// Read from GGUF metadata key `{arch}.nextn.use_dedicated_embeddings` when
    /// present, else inferred from tensor-presence at load time.
    pub mtp_use_dedicated_embeddings: bool,

    // --- FFN variant-specific ---
    pub intermediate_size: Option<u32>, // dense: Some(17408); moe: None
    pub moe: Option<Qwen35MoeConfig>,   // dense: None; moe: Some(...)
}

// ---------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------

fn required_u32(gguf: &GgufFile, key: &str) -> Result<u32> {
    gguf.metadata_u32(key).ok_or_else(|| {
        anyhow!(
            "qwen35 config: required key '{}' missing or wrong type",
            key
        )
    })
}

fn required_f32(gguf: &GgufFile, key: &str) -> Result<f32> {
    gguf.metadata_f32(key).ok_or_else(|| {
        anyhow!(
            "qwen35 config: required key '{}' missing or wrong type",
            key
        )
    })
}

fn required_i32_array_4(gguf: &GgufFile, key: &str) -> Result<[u32; 4]> {
    let mv = gguf
        .metadata(key)
        .ok_or_else(|| anyhow!("qwen35 config: required key '{}' missing", key))?;
    let arr = match mv {
        MetadataValue::Array(a) => a,
        _ => bail!(
            "qwen35 config: key '{}' is a {}, expected an array",
            key,
            crate::inference::gguf_contract::value_kind(mv)
        ),
    };
    if arr.len() != 4 {
        bail!(
            "qwen35 config: key '{}' length {} != 4 (mrope sections)",
            key,
            arr.len()
        );
    }
    let mut out = [0u32; 4];
    for (i, v) in arr.iter().enumerate() {
        out[i] = match v {
            MetadataValue::Int32(x) if *x >= 0 => *x as u32,
            MetadataValue::Uint32(x) => *x,
            MetadataValue::Int8(x) if *x >= 0 => *x as u32,
            MetadataValue::Int16(x) if *x >= 0 => *x as u32,
            MetadataValue::Uint8(x) => *x as u32,
            MetadataValue::Uint16(x) => *x as u32,
            other => bail!(
                "qwen35 config: key '{}' element {} is a {}, expected an integer",
                key,
                i,
                crate::inference::gguf_contract::value_kind(other)
            ),
        };
    }
    Ok(out)
}

/// Qwen3.5 / Qwen3.6 published partial-rotary factor: full-attention layers
/// rotate `head_dim / 4` dims (64 of 256). Default when a source config
/// omits it, and the value for loaders that carry no config metadata.
pub(crate) const QWEN35_DEFAULT_PARTIAL_ROTARY_FACTOR: f32 = 0.25;

/// Qwen3.5 / Qwen3.6 published IMROPE sections (sum 32 = rotary_dim / 2).
pub(crate) const QWEN35_DEFAULT_MROPE_SECTION: [u32; 4] = [11, 11, 10, 0];

/// Compute `layer_types` from `num_hidden_layers` and `full_attention_interval`.
///
/// Convention (verified against apex GGUF tensor dump on 2026-04-23 — layers
/// 0, 1, 2 are linear-attention and layer 3 is the first full-attention):
///
/// ```text
/// layer_types[i] = FullAttention   if (i + 1) % interval == 0
///                = LinearAttention otherwise
/// ```
///
/// For the default `full_attention_interval = 4`: layers {3, 7, 11, ...} are
/// FullAttention, all others are LinearAttention.
pub fn default_layer_types(num_hidden_layers: u32, interval: u32) -> Vec<Qwen35LayerKind> {
    if interval == 0 {
        return vec![Qwen35LayerKind::LinearAttention; num_hidden_layers as usize];
    }
    (0..num_hidden_layers)
        .map(|i| {
            if (i + 1) % interval == 0 {
                Qwen35LayerKind::FullAttention
            } else {
                Qwen35LayerKind::LinearAttention
            }
        })
        .collect()
}

/// The blocks that carry MTP draft tensors, in order.
fn nextn_layers(gguf: &GgufFile) -> std::collections::BTreeSet<u32> {
    gguf.tensor_names()
        .into_iter()
        .filter_map(|name| name.strip_prefix("blk.")?.split_once(".nextn.")?.0.parse().ok())
        .collect()
}

/// The number of verifier and of draft layers. The tensors decide: some
/// writers declare a drafter and leave it out, others keep one undeclared or
/// do not count it as a block. In doubt a block belongs to the verifier: a
/// model that is short of a layer would answer wrongly without a word.
pub(crate) fn layer_counts(gguf: &GgufFile, prefix: &str) -> (u32, u32) {
    let number = |key: &str| gguf.metadata_u32(&format!("{prefix}.{key}")).unwrap_or(0);
    let total = number("block_count");
    let interval = number("full_attention_interval");
    let declared = number("nextn_predict_layers").max(number("mtp.num_hidden_layers")).min(total);
    // The verifier's layers come in groups of `interval`, linear attention
    // except for the last of each. A draft layer has no linear attention, so
    // it can only stand behind a finished group.
    let starts_draft = |first: u32| {
        interval > 1
            && first % interval == 0
            && !(first..total).any(|layer| {
                gguf.tensor_info(&format!("blk.{layer}.attn_qkv.weight")).is_some()
            })
    };
    let found = nextn_layers(gguf);
    if let Some(first) = found
        .iter()
        .copied()
        .chain([total - declared])
        .find(|&first| first < total && starts_draft(first))
    {
        return (first, total - first);
    }
    (total, u32::from(found.last().is_some_and(|&last| last >= total)))
}

impl Qwen35Config {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        Self::from_gguf_with_draft(gguf).map(|(config, _)| config)
    }

    /// Parse a Qwen3.5 / Qwen3.5-MoE configuration from loaded GGUF
    /// metadata.
    ///
    /// Required keys (missing → error):
    ///
    /// ```text
    /// {prefix}.block_count                            u32
    /// {prefix}.embedding_length                       u32
    /// {prefix}.attention.head_count                   u32
    /// {prefix}.attention.head_count_kv                u32
    /// {prefix}.attention.key_length                   u32 (= head_dim)
    /// {prefix}.attention.value_length                 u32 (= head_dim)
    /// {prefix}.attention.layer_norm_rms_epsilon       f32
    /// {prefix}.context_length                         u32
    /// {prefix}.rope.freq_base                         f32
    /// {prefix}.rope.dimension_count                   u32 (rotary_dim)
    /// {prefix}.rope.dimension_sections                i32[4]
    /// {prefix}.full_attention_interval                u32
    /// {prefix}.ssm.state_size                         u32 (linear head_dim)
    /// {prefix}.ssm.group_count                        u32 (linear_num_key_heads)
    /// {prefix}.ssm.inner_size                         u32 (= linear_num_value_heads * state_size)
    /// {prefix}.ssm.conv_kernel                        u32 (linear_conv_kernel_dim)
    /// ```
    ///
    /// MoE variant additionally requires:
    ///
    /// ```text
    /// qwen35moe.expert_count                          u32
    /// qwen35moe.expert_used_count                     u32
    /// qwen35moe.expert_feed_forward_length            u32
    /// qwen35moe.expert_shared_feed_forward_length     u32
    /// ```
    ///
    /// Dense variant requires instead:
    ///
    /// ```text
    /// qwen35.feed_forward_length                      u32  (intermediate_size)
    /// ```
    ///
    /// Optional keys (fallback to Qwen3.5 documented defaults if absent):
    ///
    /// ```text
    /// {prefix}.nextn_predict_layers                  u32   default 0
    /// {prefix}.attention.output_gate                  bool  default true
    /// ```
    ///
    /// Draft layers that this build cannot run are left out of the config, and
    /// the second value says why. They only make replies faster.
    pub(crate) fn from_gguf_with_draft(gguf: &GgufFile) -> Result<(Self, Option<String>)> {
        let arch = gguf
            .metadata_string("general.architecture")
            .ok_or_else(|| anyhow!("GGUF missing required key 'general.architecture'"))?;

        let variant = Qwen35Variant::from_arch(arch).ok_or_else(|| {
            anyhow!(
                "general.architecture = {:?} is not a Qwen3.5 variant (expected {:?} or {:?})",
                arch,
                ARCH_QWEN35,
                ARCH_QWEN35MOE
            )
        })?;

        let p = variant.key_prefix();

        required_u32(gguf, &format!("{p}.block_count"))?;
        let full_attention_interval = required_u32(gguf, &format!("{p}.full_attention_interval"))?;
        let (num_hidden_layers, mtp_num_hidden_layers) = layer_counts(gguf, p);
        // A draft layer uses its own embedding when the file holds one, and the
        // verifier's otherwise. The value means nothing without draft layers.
        let mtp_use_dedicated_embeddings = mtp_num_hidden_layers == 0
            || gguf
                .tensor_info(&format!("blk.{num_hidden_layers}.nextn.embed_tokens.weight"))
                .is_some();
        let hidden_size = required_u32(gguf, &format!("{p}.embedding_length"))?;
        let num_attention_heads = required_u32(gguf, &format!("{p}.attention.head_count"))?;
        let num_key_value_heads = required_u32(gguf, &format!("{p}.attention.head_count_kv"))?;

        // Qwen3.5 has key_length == value_length == head_dim.
        let key_length = required_u32(gguf, &format!("{p}.attention.key_length"))?;
        let value_length = required_u32(gguf, &format!("{p}.attention.value_length"))?;
        if key_length != value_length {
            bail!(
                "qwen35 config: attention.key_length ({}) != attention.value_length ({}); \
                 Qwen3.5 requires them equal",
                key_length,
                value_length
            );
        }
        let head_dim = key_length;

        let rms_norm_eps = required_f32(gguf, &format!("{p}.attention.layer_norm_rms_epsilon"))?;
        let max_position_embeddings = required_u32(gguf, &format!("{p}.context_length"))?;
        let rope_theta = required_f32(gguf, &format!("{p}.rope.freq_base"))? as f64;
        let rotary_dim = required_u32(gguf, &format!("{p}.rope.dimension_count"))?;
        let mrope_section = required_i32_array_4(gguf, &format!("{p}.rope.dimension_sections"))?;

        // Linear attention (SSM keys).
        let ssm_state_size = required_u32(gguf, &format!("{p}.ssm.state_size"))?;
        let ssm_group_count = required_u32(gguf, &format!("{p}.ssm.group_count"))?;
        let ssm_inner_size = required_u32(gguf, &format!("{p}.ssm.inner_size"))?;
        let ssm_conv_kernel = required_u32(gguf, &format!("{p}.ssm.conv_kernel"))?;
        if ssm_state_size == 0 {
            bail!("qwen35 config: {p}.ssm.state_size must be > 0");
        }
        if ssm_inner_size % ssm_state_size != 0 {
            bail!(
                "qwen35 config: {p}.ssm.inner_size ({}) must be a multiple of \
                 {p}.ssm.state_size ({})",
                ssm_inner_size,
                ssm_state_size
            );
        }
        let linear_num_value_heads = ssm_inner_size / ssm_state_size;

        // Optional keys.
        let attn_output_gate = gguf
            .metadata(&format!("{p}.attention.output_gate"))
            .and_then(|v| match v {
                MetadataValue::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(true);

        // Partial rotary factor is derived from rotary_dim / head_dim.
        if head_dim == 0 {
            bail!("qwen35 config: head_dim is 0");
        }
        let partial_rotary_factor = (rotary_dim as f32) / (head_dim as f32);

        // Vocab size: prefer explicit metadata, else use tokenizer tokens array length.
        let vocab_size = gguf
            .metadata_u32(&format!("{p}.vocab_size"))
            .or_else(|| {
                gguf.metadata("tokenizer.ggml.tokens")
                    .and_then(|v| match v {
                        MetadataValue::Array(a) => Some(a.len() as u32),
                        _ => None,
                    })
            })
            .ok_or_else(|| {
                anyhow!(
                    "qwen35 config: can't determine vocab_size \
                     (neither {p}.vocab_size nor tokenizer.ggml.tokens present)"
                )
            })?;

        // FFN variant-specific.
        let (intermediate_size, moe) = match variant {
            Qwen35Variant::Dense => {
                let fl = required_u32(gguf, &format!("{p}.feed_forward_length"))?;
                (Some(fl), None)
            }
            Qwen35Variant::Moe => {
                let num_experts = required_u32(gguf, &format!("{p}.expert_count"))?;
                let num_experts_per_tok = required_u32(gguf, &format!("{p}.expert_used_count"))?;
                let moe_intermediate_size =
                    required_u32(gguf, &format!("{p}.expert_feed_forward_length"))?;
                let shared_expert_intermediate_size =
                    required_u32(gguf, &format!("{p}.expert_shared_feed_forward_length"))?;
                (
                    None,
                    Some(Qwen35MoeConfig {
                        moe_intermediate_size,
                        num_experts,
                        num_experts_per_tok,
                        shared_expert_intermediate_size,
                    }),
                )
            }
        };

        let layer_types = default_layer_types(num_hidden_layers, full_attention_interval);

        let mut config = Qwen35Config {
            variant,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            linear_num_key_heads: ssm_group_count,
            linear_num_value_heads,
            linear_key_head_dim: ssm_state_size,
            linear_value_head_dim: ssm_state_size,
            linear_conv_kernel_dim: ssm_conv_kernel,
            full_attention_interval,
            layer_types,
            partial_rotary_factor,
            rope_theta,
            rotary_dim,
            mrope_section,
            mrope_interleaved: true, // Qwen3.5 convention (see ADR-013 Decision 10).
            rms_norm_eps,
            max_position_embeddings,
            vocab_size,
            attn_output_gate,
            mtp_num_hidden_layers,
            mtp_use_dedicated_embeddings,
            intermediate_size,
            moe,
        };
        let problem = mtp_weights_load::validate_mtp_tensor_topology(gguf, &config)
            .err()
            .map(|error| format!("{error:#}"))
            .or_else(|| {
                let stray = nextn_layers(gguf).pop_first().filter(|_| mtp_num_hidden_layers == 0)?;
                Some(format!("blk.{stray} is one of the model's own layers"))
            });
        if problem.is_some() {
            config.mtp_num_hidden_layers = 0;
        }
        Ok((config, problem))
    }
}

// ---------------------------------------------------------------------
// Wave 5a — Qwen3.6 detection (separate from arch-string dispatch)
// ---------------------------------------------------------------------

/// True if a loaded GGUF's `general.name` metadata identifies it as a
/// Qwen3.6-family model (substring match on `qwen3.6`, case-insensitive).
///
/// **Why a separate helper, not the arch string?** Qwen3.6 reuses the
/// `general.architecture = "qwen35" | "qwen35moe"` metadata values from
/// its Qwen3.5 ancestor (per `project_qwen36_architecture.md` and
/// `arch/entries/qwen35{,moe}.rs`). The two families share ~all of the
/// forward path (linear-attn + gated full-attn + MROPE + tokenizer); the
/// only practical differentiator at GGUF level is the `general.name`
/// string.
///
/// This identifies the Qwen3.6 product label for load diagnostics. Qwen3.6
/// now uses the production Qwen3.5-compatible autoregressive graph by default;
/// the distinct unsafe chunk-scan experiment remains separately gated.
///
/// Returns `false` if `general.name` is missing — the conservative
/// default keeps known-good Qwen3.5 GGUFs on the existing path without
/// requiring the new env var.
pub fn is_qwen36_gguf(gguf: &mlx_native::gguf::GgufFile) -> bool {
    gguf.metadata_string("general.name")
        .map(|name| name.to_lowercase().contains("qwen3.6"))
        .unwrap_or(false)
}

pub(crate) mod admission;

pub(crate) mod tensor_admission;

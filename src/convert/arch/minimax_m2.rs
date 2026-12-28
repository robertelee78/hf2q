//! MiniMax-M2.7 HF→GGUF tensor-name + metadata mapper.
//!
//! Canonical MiniMax-M2 name mapping plus the common text-model
//! metadata keys and the MiniMax-specific overlay:
//!
//! ```python
//! self.gguf_writer.add_expert_feed_forward_length(self.find_hparam(["intermediate_size"]))
//! self.gguf_writer.add_rope_dimension_count(self.find_hparam(["rotary_dim"]))
//! ```
//!
//! MiniMax-M2.7 is an MoE model published in **FP8** source format
//! (`config.json::quantization_config.quant_method = "fp8"`). The
//! source-side load + dequant happens in
//! [`crate::convert::source_reader`] + [`crate::convert::source_dtype::fp8`];
//! by the time this mapper runs, every tensor is already F32. The
//! mapper itself is dtype-agnostic — it only re-names HF tensor paths
//! to GGUF tensor paths and emits the metadata KV pairs.
//!
//! Per ADR-033 §P0 "Per-arch convert-side mapping": convert-side mapper
//! for `LLM_ARCH_MINIMAXM2` (`gguf-py/gguf/constants.py:497`,
//! `:1012`). The GGUF architecture name is `"minimax-m2"`.
//!
//! Per [[feedback-no-backwards-compat-2026-05-18]]: every recognized
//! HF name maps to exactly one GGUF name; every other returns
//! `None` (caller surfaces as a typed error). Per
//! [[feedback-no-loop-suppression-2026-05-17]]: callers MUST NOT
//! silently skip a `None`.
//!
//! MiniMax-M2.7 architecture features (vs Llama-3):
//!
//! 1. **MoE FFN.** Each block has `num_local_experts` experts (typically
//!    32-256) with three weights per expert: `w1` (gate), `w3` (up),
//!    `w2` (down). HF stores them as separate per-expert tensors:
//!    `model.layers.<N>.block_sparse_moe.experts.<E>.w[1-3].weight`.
//!    The GGUF convention is to STACK them along a new expert axis,
//!    producing one tensor per (block, role) named
//!    `blk.<N>.ffn_{gate,up,down}_exps.weight` of shape
//!    `[n_experts, role_out, role_in]`. This mapper emits per-expert
//!    GGUF names ([`MappedTensor::ExpertWeight`]) and the orchestrator
//!    (or a downstream stacker) is responsible for the stack; this
//!    mirrors the Python `MiniMaxM2Model.modify_tensors` cache+stack
//!    pattern.
//!
//! 2. **Router.** Each block has one router gate
//!    `model.layers.<N>.block_sparse_moe.gate.weight` → `blk.<N>.ffn_gate_inp.weight`.
//!
//! 3. **Per-head Q/K LayerNorms** like Gemma-4 / Qwen3:
//!    `self_attn.q_norm.weight` / `self_attn.k_norm.weight` →
//!    `attn_q_norm.weight` / `attn_k_norm.weight`.
//!
//! 4. **Optional expert score bias.** Some MiniMax-M2.7 releases ship
//!    an expert-selection bias at
//!    `model.layers.<N>.block_sparse_moe.e_score_correction` →
//!    `blk.<N>.exp_probs_b.weight` (`MODEL_TENSOR.FFN_EXP_PROBS_B`,
//!    `gguf-py/gguf/tensor_mapping.py:464`).
//!
//! 5. **Rotary dim is explicit.** `rotary_dim` is required in
//!    `config.json` (the MiniMax convention; mirrors the Python
//!    `add_rope_dimension_count`).

use crate::backends::gguf::types::MetaValue;

// ============================================================================
// MappedTensor — MoE-aware mapper output
// ============================================================================

/// One mapped tensor. `Dense` is a 1:1 HF→GGUF name pair; `ExpertWeight`
/// carries the per-expert (block, expert_id, role) triple so the
/// downstream stacker can assemble the GGUF expert-stacked tensor.
/// `Router` is an alias for `Dense` with a tag — it lets a caller
/// special-case routers if needed (e.g. to avoid quantizing them) but
/// otherwise behaves identically.
///
/// **NOTE on cross-worker coordination.** This enum is the minimal
/// MoE-aware mapper output for MiniMax-M2.7. The parallel Qwen35Moe
/// worker is designing the same shape; once both land, the
/// downstream consolidator (P4+ convert orchestrator wiring) is
/// expected to merge them into a single canonical
/// `crate::convert::arch::MappedTensor` enum. The names + semantics
/// chosen here are intended to compose:
///
/// - `Dense { hf, gguf }` — both arches.
/// - `Router { hf, gguf }` — both arches; MiniMax `ffn_gate_inp`,
///   Qwen3moe `ffn_gate_inp`.
/// - `ExpertWeight { hf, layer, expert, role: ExpertRole, gguf_stacked }`
///   — both arches; `gguf_stacked` is the post-stack tensor name
///   (`blk.<N>.ffn_{gate,up,down}_exps.weight`) the stacker will
///   produce. Qwen35Moe's HF layout is the same `mlp.experts.<E>.{gate,up,down}_proj`
///   pattern (vs MiniMax's `block_sparse_moe.experts.<E>.w[1-3]`); the
///   `role` field abstracts that.
///
/// If the Qwen35Moe worker ships a different enum shape (e.g. flat
/// rather than tagged stack name), the consolidator can adapt — the
/// `role` + `expert` + `layer` triple is the load-bearing info.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MappedTensor {
    /// Standard 1:1 HF→GGUF tensor (embeddings, norms, attention
    /// projections, dense FFN, lm_head).
    Dense { hf: String, gguf: String },
    /// Per-expert weight that will be stacked along an expert axis
    /// before being written to GGUF. The stacker concatenates all
    /// `n_experts` instances at the same `(layer, role)` into one
    /// tensor named `gguf_stacked`.
    ExpertWeight {
        /// Original HF tensor name (per-expert).
        hf: String,
        /// Decoder block index.
        layer: u32,
        /// Expert index within the block.
        expert: u32,
        /// Which of the three SwiGLU weights this is.
        role: ExpertRole,
        /// Post-stack canonical GGUF name. Identical across every
        /// expert at the same `(layer, role)` — the stacker uses this
        /// as the grouping key.
        gguf_stacked: String,
    },
    /// Router gate / expert-selection bias — emitted as a single
    /// tensor per block; semantically distinct from `Dense` so a
    /// caller can apply a different quant policy if needed.
    Router { hf: String, gguf: String },
}

/// SwiGLU role for an expert weight. MiniMax follows the Mixtral
/// convention (`w1=gate, w2=down, w3=up`) on disk; the mapper
/// translates to GGUF's role-named tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertRole {
    Gate, // HF `w1` → GGUF `ffn_gate_exps`
    Up,   // HF `w3` → GGUF `ffn_up_exps`
    Down, // HF `w2` → GGUF `ffn_down_exps`
}

impl ExpertRole {
    /// Lowercase GGUF role suffix (without the `_exps.weight` tail).
    pub const fn gguf_prefix(self) -> &'static str {
        match self {
            ExpertRole::Gate => "ffn_gate",
            ExpertRole::Up => "ffn_up",
            ExpertRole::Down => "ffn_down",
        }
    }
}

// ============================================================================
// map_tensor_name — the canonical entry point
// ============================================================================

/// Translate one HuggingFace tensor name to its canonical GGUF mapping.
///
/// Returns `None` if `hf_name` is not one of the MiniMax-M2.7 weight
/// kinds. Per the no-loop-suppression rule, callers must surface
/// `None` as a typed error.
///
/// Inventory:
///
/// | HF name                                                                       | Output                                          |
/// |-------------------------------------------------------------------------------|-------------------------------------------------|
/// | `model.embed_tokens.weight`                                                   | `Dense` → `token_embd.weight`                   |
/// | `model.norm.weight`                                                           | `Dense` → `output_norm.weight`                  |
/// | `lm_head.weight`                                                              | `Dense` → `output.weight`                       |
/// | `model.layers.<N>.input_layernorm.weight`                                     | `Dense` → `blk.<N>.attn_norm.weight`            |
/// | `model.layers.<N>.post_attention_layernorm.weight`                            | `Dense` → `blk.<N>.ffn_norm.weight`             |
/// | `model.layers.<N>.self_attn.q_proj.weight`                                    | `Dense` → `blk.<N>.attn_q.weight`               |
/// | `model.layers.<N>.self_attn.k_proj.weight`                                    | `Dense` → `blk.<N>.attn_k.weight`               |
/// | `model.layers.<N>.self_attn.v_proj.weight`                                    | `Dense` → `blk.<N>.attn_v.weight`               |
/// | `model.layers.<N>.self_attn.o_proj.weight`                                    | `Dense` → `blk.<N>.attn_output.weight`          |
/// | `model.layers.<N>.self_attn.q_norm.weight`                                    | `Dense` → `blk.<N>.attn_q_norm.weight`          |
/// | `model.layers.<N>.self_attn.k_norm.weight`                                    | `Dense` → `blk.<N>.attn_k_norm.weight`          |
/// | `model.layers.<N>.block_sparse_moe.gate.weight`                               | `Router` → `blk.<N>.ffn_gate_inp.weight`        |
/// | `model.layers.<N>.block_sparse_moe.e_score_correction`                        | `Router` → `blk.<N>.exp_probs_b.weight`         |
/// | `model.layers.<N>.block_sparse_moe.experts.<E>.w1.weight`                     | `ExpertWeight` → `blk.<N>.ffn_gate_exps.weight` |
/// | `model.layers.<N>.block_sparse_moe.experts.<E>.w2.weight`                     | `ExpertWeight` → `blk.<N>.ffn_down_exps.weight` |
/// | `model.layers.<N>.block_sparse_moe.experts.<E>.w3.weight`                     | `ExpertWeight` → `blk.<N>.ffn_up_exps.weight`   |
pub fn map_tensor_name(hf_name: &str) -> Option<MappedTensor> {
    // ---- Globals ----------------------------------------------------------
    match hf_name {
        "model.embed_tokens.weight" => {
            return Some(MappedTensor::Dense {
                hf: hf_name.to_string(),
                gguf: "token_embd.weight".to_string(),
            })
        }
        "model.norm.weight" => {
            return Some(MappedTensor::Dense {
                hf: hf_name.to_string(),
                gguf: "output_norm.weight".to_string(),
            })
        }
        "lm_head.weight" => {
            return Some(MappedTensor::Dense {
                hf: hf_name.to_string(),
                gguf: "output.weight".to_string(),
            })
        }
        _ => {}
    }

    // ---- Per-block: `model.layers.<N>.<rest>` -----------------------------
    let stripped = hf_name.strip_prefix("model.layers.")?;
    let dot = stripped.find('.')?;
    let (layer_str, rest_with_dot) = stripped.split_at(dot);
    let layer: u32 = layer_str.parse().ok()?;
    if layer.to_string() != layer_str {
        return None; // reject leading zeros / signs
    }
    let rest = &rest_with_dot[1..]; // skip the dot

    // ---- Per-block dense kinds -------------------------------------------
    if let Some(suffix) = match_dense_suffix(rest) {
        return Some(MappedTensor::Dense {
            hf: hf_name.to_string(),
            gguf: format!("blk.{layer}.{suffix}"),
        });
    }

    // ---- Per-block router ------------------------------------------------
    match rest {
        "block_sparse_moe.gate.weight" => {
            return Some(MappedTensor::Router {
                hf: hf_name.to_string(),
                gguf: format!("blk.{layer}.ffn_gate_inp.weight"),
            });
        }
        // Real MiniMax-M2 HF checkpoints emit this as
        // `e_score_correction_bias` (single token; the canonical
        // converter renames the
        // `_bias` suffix to `.bias` before mapping). Mirrors GGUF
        // `MODEL_TENSOR.FFN_EXP_PROBS_B` named `blk.{bid}.exp_probs_b`
        // with the standard `.bias` suffix.
        "block_sparse_moe.e_score_correction_bias" | "block_sparse_moe.e_score_correction.bias" => {
            return Some(MappedTensor::Router {
                hf: hf_name.to_string(),
                gguf: format!("blk.{layer}.exp_probs_b.bias"),
            });
        }
        // Defensive: if a future MiniMax variant ships the bare
        // `.weight` form, still map (no canonical sighting yet).
        "block_sparse_moe.e_score_correction" | "block_sparse_moe.e_score_correction.weight" => {
            return Some(MappedTensor::Router {
                hf: hf_name.to_string(),
                gguf: format!("blk.{layer}.exp_probs_b.weight"),
            });
        }
        _ => {}
    }

    // ---- Per-block, per-expert MoE weights -------------------------------
    // Format: `block_sparse_moe.experts.<E>.w[1-3].weight`
    if let Some(rest2) = rest.strip_prefix("block_sparse_moe.experts.") {
        // Split into `<E>` + `.w[1-3].weight`.
        let dot2 = rest2.find('.')?;
        let (eid_str, after) = rest2.split_at(dot2);
        let expert: u32 = eid_str.parse().ok()?;
        if expert.to_string() != eid_str {
            return None;
        }
        let role = match after {
            ".w1.weight" => ExpertRole::Gate,
            ".w2.weight" => ExpertRole::Down,
            ".w3.weight" => ExpertRole::Up,
            _ => return None,
        };
        let gguf_stacked = format!("blk.{layer}.{}_exps.weight", role.gguf_prefix());
        return Some(MappedTensor::ExpertWeight {
            hf: hf_name.to_string(),
            layer,
            expert,
            role,
            gguf_stacked,
        });
    }

    None
}

/// Match the dense per-block suffixes (no MoE / router). Returns the
/// GGUF tensor-name suffix (without the `blk.<N>.` prefix) on hit.
fn match_dense_suffix(rest: &str) -> Option<&'static str> {
    Some(match rest {
        // Norms
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        // Attention projections
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        // Per-head Q/K norms
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        _ => return None,
    })
}

// ============================================================================
// build_metadata — config.json → GGUF KV pairs
// ============================================================================

/// Build the GGUF metadata KV pairs for a MiniMax-M2.7 model from its
/// HF `config.json`. Mirrors `MiniMaxM2Model.set_gguf_parameters` +
/// the inherited `TextModel::set_gguf_parameters` chain.
///
/// Required HF keys:
///   - `hidden_size`
///   - `num_hidden_layers`
///   - `num_attention_heads`
///   - `max_position_embeddings`
///   - `rms_norm_eps`
///   - `intermediate_size` (used for `expert_feed_forward_length` per
///     `minimax.py:21` AND as the model's `feed_forward_length`)
///   - `rotary_dim` (MiniMax-specific; emitted as
///     `minimax-m2.rope.dimension_count` per `minimax.py:22`)
///
/// Optional HF keys (defaulted):
///   - `num_key_value_heads` — defaults to `num_attention_heads`
///   - `rope_theta` — defaults to `10000.0`
///   - `num_experts` / `num_local_experts` — expert count; emitted as
///     `minimax-m2.expert_count`. Per `TextModel::set_gguf_parameters`
///     line 1194: the loader checks both names in order, taking the
///     first found.
///   - `num_experts_per_tok` — emitted as
///     `minimax-m2.expert_used_count`. (`base.py:1197`)
///   - `_name_or_path` — defaults to `"model"`
///
/// `file_type` is the chosen `GgufFtype` as a `u32`.
pub fn build_metadata(
    config: &serde_json::Value,
    file_type: u32,
    model_card: Option<&crate::convert::model_card::ModelCard>,
    sampling: Option<&crate::convert::model_card::SamplingConfig>,
    model_dir_basename: Option<&str>,
    size_label_override: Option<&str>,
) -> Vec<(String, MetaValue)> {
    use crate::convert::model_card::{
        emit_general_postlude, emit_general_prelude, get_model_id_components,
    };
    let raw_name = model_dir_basename
        .map(|s| s.to_string())
        .or_else(|| {
            config
                .get("_name_or_path")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| "model".to_string());
    let id_components = get_model_id_components(&raw_name);
    let display_name = id_components
        .name
        .clone()
        .unwrap_or_else(|| raw_name.clone());

    let hidden_size = config["hidden_size"]
        .as_u64()
        .expect("config.json missing required key `hidden_size`") as u32;
    let n_layers = config["num_hidden_layers"]
        .as_u64()
        .expect("config.json missing required key `num_hidden_layers`") as u32;
    let n_head = config["num_attention_heads"]
        .as_u64()
        .expect("config.json missing required key `num_attention_heads`") as u32;
    let ctx_len = config["max_position_embeddings"]
        .as_u64()
        .expect("config.json missing required key `max_position_embeddings`")
        as u32;
    let rms_eps = config["rms_norm_eps"]
        .as_f64()
        .expect("config.json missing required key `rms_norm_eps`") as f32;

    // `feed_forward_length` — MiniMax uses the same `intermediate_size`
    // for both the (theoretical) dense path AND each expert's FFN. The
    // Python writer emits it twice (`add_feed_forward_length` via base,
    // then `add_expert_feed_forward_length` overlay at minimax.py:21).
    let ffn_len = config["intermediate_size"]
        .as_u64()
        .expect("config.json missing required key `intermediate_size`") as u32;

    let rotary_dim = config["rotary_dim"]
        .as_u64()
        .expect("config.json missing required key `rotary_dim`") as u32;

    // ---- Optional with defaults ------------------------------------------
    let n_head_kv = config
        .get("num_key_value_heads")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32)
        .unwrap_or(n_head);
    let rope_theta = config
        .get("rope_theta")
        .and_then(|v| v.as_f64())
        .unwrap_or(10000.0) as f32;
    let head_dim = config
        .get("head_dim")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32);

    // Expert metadata.
    let n_experts = config
        .get("num_local_experts")
        .and_then(|v| v.as_u64())
        .or_else(|| config.get("num_experts").and_then(|v| v.as_u64()))
        .map(|x| x as u32);
    let n_experts_used = config
        .get("num_experts_per_tok")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32);

    // expert_gating_func per canonical base.py:1207-1211:
    //   scoring_func == "sigmoid" → ExpertGatingFuncType::SIGMOID = 2
    //   scoring_func == "softmax" → ExpertGatingFuncType::SOFTMAX = 1
    let expert_gating_func: Option<u32> = config
        .get("scoring_func")
        .or_else(|| config.get("score_function"))
        .or_else(|| config.get("score_func"))
        .or_else(|| config.get("moe_router_activation"))
        .or_else(|| config.get("moe_router_activation_func"))
        .and_then(|v| v.as_str())
        .and_then(|s| match s {
            "sigmoid" => Some(2),
            "softmax" => Some(1),
            _ => None,
        });

    let mut kv: Vec<(String, MetaValue)> = emit_general_prelude(
        "minimax-m2",
        display_name,
        &id_components,
        size_label_override,
        model_card,
        sampling,
    );
    // Canonical MiniMax-M2 arch-KV emit order (verified against
    // /opt/hf2q/cache/byte_cmp/MiniMaxAI-MiniMax-M2_canonical_q4_k_m.gguf
    // dump positions 15-29):
    //   block_count, context_length, embedding_length,
    //   feed_forward_length, attention.head_count,
    //   attention.head_count_kv, rope.freq_base,
    //   attention.layer_norm_rms_epsilon, expert_count,
    //   expert_used_count, expert_gating_func, attention.key_length,
    //   attention.value_length, expert_feed_forward_length,
    //   rope.dimension_count
    kv.push(("minimax-m2.block_count".into(), MetaValue::U32(n_layers)));
    kv.push(("minimax-m2.context_length".into(), MetaValue::U32(ctx_len)));
    kv.push((
        "minimax-m2.embedding_length".into(),
        MetaValue::U32(hidden_size),
    ));
    kv.push((
        "minimax-m2.feed_forward_length".into(),
        MetaValue::U32(ffn_len),
    ));
    kv.push((
        "minimax-m2.attention.head_count".into(),
        MetaValue::U32(n_head),
    ));
    kv.push((
        "minimax-m2.attention.head_count_kv".into(),
        MetaValue::U32(n_head_kv),
    ));
    kv.push((
        "minimax-m2.rope.freq_base".into(),
        MetaValue::F32(rope_theta),
    ));
    kv.push((
        "minimax-m2.attention.layer_norm_rms_epsilon".into(),
        MetaValue::F32(rms_eps),
    ));
    if let Some(n) = n_experts {
        kv.push(("minimax-m2.expert_count".into(), MetaValue::U32(n)));
    }
    if let Some(n) = n_experts_used {
        kv.push(("minimax-m2.expert_used_count".into(), MetaValue::U32(n)));
    }
    if let Some(g) = expert_gating_func {
        kv.push(("minimax-m2.expert_gating_func".into(), MetaValue::U32(g)));
    }
    if let Some(hd) = head_dim {
        kv.push(("minimax-m2.attention.key_length".into(), MetaValue::U32(hd)));
        kv.push((
            "minimax-m2.attention.value_length".into(),
            MetaValue::U32(hd),
        ));
    }
    kv.push((
        "minimax-m2.expert_feed_forward_length".into(),
        MetaValue::U32(ffn_len),
    ));
    kv.push((
        "minimax-m2.rope.dimension_count".into(),
        MetaValue::U32(rotary_dim),
    ));
    kv.extend(emit_general_postlude(file_type));
    kv
}

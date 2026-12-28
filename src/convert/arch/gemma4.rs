//! Gemma 4 (real release) HF→GGUF tensor-name + metadata mapper.
//!
//! Canonical Gemma 4 name mapping and metadata (common text-model
//! keys plus the Gemma 4-specific overlay). Cross-validated
//! against the operator's `/opt/hf2q/models/google-gemma-4-26b-a4b-it`
//! checkpoint and the canonical GEMMA4 tensor tables.
//!
//! Per ADR-033 §P0 + the 2026-05-18 real-model finding
//! (`docs/adr/033-real-model-findings/2026-05-18-gemma4-arch-mismatch.md`):
//! the prior mapper at this path was written against ADR-033's
//! "gemma4 = gemma3-shape" assumption, which is **wrong** for the
//! actual google-gemma-4-26b-a4b-it release. Real Gemma 4 is a
//! multimodal-wrapped, MoE+dense-hybrid architecture with FOUR norm
//! pairs per block, fused gate+up experts, a router sub-block, and a
//! per-layer `layer_scalar`. This file is the **full** port; the prior
//! gemma3-shape arms are deleted per [[feedback-no-backwards-compat-2026-05-18]].
//!
//! Per [[feedback-no-loop-suppression-2026-05-17]]: every unrecognized
//! tensor returns `None` (caller errors out); the explicit-drop variant
//! is reserved for vision / audio / multimodal-projector tensors the
//! caller knows are off-path.
//!
//! # Distinctive Gemma 4 quirks (vs Llama-3 / Qwen3MoE / Gemma 3)
//!
//! 1. **Multimodal wrapper.** The text decoder is nested under
//!    `model.language_model.` (the outer `model.` houses
//!    `vision_tower.*`, `embed_vision.*`, `audio_tower.*`). The mapper
//!    transparently strips `language_model.` so the rest of the table
//!    can be written against the same `model.layers.<N>.<rest>` shape
//!    used by Llama-3 / Qwen3MoE, mirroring the canonical strip.
//!
//! 2. **Fused gate+up experts.** Unlike Qwen3MoE (which has separate
//!    per-expert `experts.<E>.gate_proj` / `experts.<E>.up_proj` /
//!    `experts.<E>.down_proj` and needs MoE-stacking by the
//!    orchestrator), Gemma 4 ships **pre-fused** 3-D tensors:
//!      - `experts.gate_up_proj` shape `[n_experts, 2*moe_ffn, hidden]`
//!        (gate and up concatenated along the inner axis)
//!      - `experts.down_proj` shape `[n_experts, hidden, moe_ffn]`
//!    These map to the single GGUF tensor `blk.<N>.ffn_gate_up_exps.weight`
//!    and `blk.<N>.ffn_down_exps.weight` — NO stacking needed.
//!    The mapper returns `Direct` for both; the orchestrator's
//!    shape-reverse (`[E, 2*ffn, h] → [h, 2*ffn, E]` and `[E, h, ffn] →
//!    [ffn, h, E]`) lands the GGUF layout the peer's gemma4 loader
//!    expects.
//!
//! 3. **Four norm pairs per block (Gemma 4 hybrid attention + MoE).**
//!    HF                                                  GGUF
//!    `input_layernorm`                                   `attn_norm`
//!    `post_attention_layernorm`                          `post_attention_norm`
//!    `pre_feedforward_layernorm`                         `ffn_norm`        (FFN_PRE_NORM)
//!    `pre_feedforward_layernorm_2`                       `pre_ffw_norm_2`  (FFN_PRE_NORM_2; gemma4)
//!    `post_feedforward_layernorm`                        `post_ffw_norm`   (FFN_POST_NORM)
//!    `post_feedforward_layernorm_1`                      `post_ffw_norm_1` (FFN_POST_NORM_1; gemma4)
//!    `post_feedforward_layernorm_2`                      `post_ffw_norm_2` (FFN_POST_NORM_2; gemma4)
//!    The trailing-digit variants are unique to Gemma 4 and surface at
//!    the peer's loader as `FFN_{PRE,POST}_NORM_{1,2}` slots.
//!
//! 4. **Parallel dense FFN _and_ routed experts.** Every block carries
//!    BOTH `mlp.{gate,up,down}_proj.weight` (dense SwiGLU FFN with dim
//!    `intermediate_size`) AND the routed `experts.{gate_up,down}_proj`
//!    pair (dim `moe_intermediate_size`, per-expert). The peer's
//!    gemma4 arch includes both `FFN_{GATE,DOWN,UP}` and
//!    `FFN_{GATE_UP,DOWN}_EXP{,S}` slots; the
//!    runtime sums the two branches.
//!
//! 5. **Router sub-block.** Each block has a `router.proj.weight`
//!    (`[n_experts, hidden]`) that selects per-token experts. Maps to
//!    `blk.<N>.ffn_gate_inp.weight` (the canonical
//!    `FFN_GATE_INP` slot). The optional scalar
//!    `router.scale` (per-channel) and `router.per_expert_scale`
//!    (per-expert) become sub-name extensions of `ffn_gate_inp` and
//!    `ffn_down_exps` respectively:
//!      `router.scale`            → `blk.<N>.ffn_gate_inp.scale`
//!      `router.per_expert_scale` → `blk.<N>.ffn_down_exps.scale`
//!    (the per-expert scale folds onto the expert down-projection at
//!    runtime).
//!
//! 6. **`layer_scalar`.** A 1-D scalar tensor (shape `[1]`) per block
//!    that gates the layer's output contribution. Maps to
//!    `blk.<N>.layer_output_scale.weight`. The HF on-disk name
//!    has NO `.weight` suffix; the canonical converter appends one to
//!    make it match the canonical GGUF name. We do the same here (the
//!    bare HF name without `.weight` is the canonical match key).
//!
//! 7. **Tied embeddings.** Gemma 4 ties `lm_head` to `embed_tokens`;
//!    production checkpoints OMIT `lm_head.weight`. If a fork ships
//!    it the mapper returns `None` (the caller drops the duplicate or
//!    surfaces it as `UnmappedTensor`).
//!
//! 8. **GGUF architecture string is `"gemma4"`, NOT `"gemma3"`.**
//!    `gemma4` is a distinct arch entry with its own tensor list in
//!    stock GGUF consumers. The prior mapper
//!    at this path emitted `"gemma3"` per ADR-033's outdated spec — that
//!    is fixed here. hf2q's runtime already keys on `"gemma4"` (see
//!    `src/backends/gguf.rs:353,785,1999,2300,2972`,
//!    `src/quantize/ggml_quants/tensor_ref.rs:68`,
//!    `src/quantize/ggml_quants/apex/arches.rs:76`).

use crate::backends::gguf::types::MetaValue;
use crate::convert::source_reader::HfTensor;
use crate::quantize::ggml_quants::SourceDtype;

// ===========================================================================
// MappedTensor — Gemma 4 mapper output
// ===========================================================================

/// What the convert orchestrator should do with one HF tensor name once
/// the Gemma 4 mapper has classified it.
///
/// All on-disk Gemma 4 weight kinds collapse to one of these variants;
/// there is no MoE expert-stacking accumulator needed (the experts are
/// pre-fused on disk — see module-level comment #2). The `Drop` variant
/// fires for vision / audio / embed_vision tensors that the per-arch
/// mapper signs off as off-path for the text-decoder convert.
///
/// Per [[feedback-no-loop-suppression-2026-05-17]]: unrecognized names
/// return `None` from [`map_tensor_name`], NOT `Drop` — the caller MUST
/// surface unmapped tensors as a typed error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MappedTensor {
    /// 1:1 HF → GGUF rename. Carries the canonical GGUF tensor name
    /// (e.g. `blk.7.attn_q.weight`, `token_embd.weight`,
    /// `blk.0.ffn_gate_up_exps.weight`).
    Direct(String),

    /// Explicitly-discardable HF tensor. Used ONLY for tensors that
    /// belong to a sidecar / off-path modality (vision tower, embed
    /// vision, audio tower, std_bias / std_scale, etc.). The caller
    /// drops these silently because the mmproj sidecar / multimodal
    /// pipeline owns them — they are NOT part of the text-decoder
    /// GGUF output. Mirrors `Gemma4Model.filter_tensors` rejecting
    /// vision / audio paths in the text-only convert.
    Drop,
}

// ===========================================================================
// map_tensor_name — canonical entry point
// ===========================================================================

/// Translate one HuggingFace tensor name to its [`MappedTensor`] outcome
/// for Gemma 4. Returns `None` if `hf_name` is not one of the Gemma 4
/// text-decoder weight kinds.
///
/// Full Gemma 4 inventory (cross-checked against
/// `/opt/hf2q/models/google-gemma-4-26b-a4b-it/model.safetensors.index.json`
/// 2026-05-18 — 30-layer, 128-expert text decoder + vision/audio
/// sidecars):
///
/// | HF name (after `model.language_model.` strip)                       | Outcome                                            |
/// |---------------------------------------------------------------------|----------------------------------------------------|
/// | `model.embed_tokens.weight`                                         | `Direct("token_embd.weight")`                      |
/// | `model.norm.weight`                                                 | `Direct("output_norm.weight")`                     |
/// | `lm_head.weight` *(usually absent — tied embeddings)*               | `Direct("output.weight")`                          |
/// | `model.layers.<N>.input_layernorm.weight`                           | `Direct("blk.<N>.attn_norm.weight")`               |
/// | `model.layers.<N>.post_attention_layernorm.weight`                  | `Direct("blk.<N>.post_attention_norm.weight")`     |
/// | `model.layers.<N>.pre_feedforward_layernorm.weight`                 | `Direct("blk.<N>.ffn_norm.weight")`                |
/// | `model.layers.<N>.pre_feedforward_layernorm_2.weight`               | `Direct("blk.<N>.pre_ffw_norm_2.weight")`          |
/// | `model.layers.<N>.post_feedforward_layernorm.weight`                | `Direct("blk.<N>.post_ffw_norm.weight")`           |
/// | `model.layers.<N>.post_feedforward_layernorm_1.weight`              | `Direct("blk.<N>.post_ffw_norm_1.weight")`         |
/// | `model.layers.<N>.post_feedforward_layernorm_2.weight`              | `Direct("blk.<N>.post_ffw_norm_2.weight")`         |
/// | `model.layers.<N>.self_attn.q_proj.weight`                          | `Direct("blk.<N>.attn_q.weight")`                  |
/// | `model.layers.<N>.self_attn.k_proj.weight`                          | `Direct("blk.<N>.attn_k.weight")`                  |
/// | `model.layers.<N>.self_attn.v_proj.weight` *(KV-shared layers omit)*| `Direct("blk.<N>.attn_v.weight")`                  |
/// | `model.layers.<N>.self_attn.o_proj.weight`                          | `Direct("blk.<N>.attn_output.weight")`             |
/// | `model.layers.<N>.self_attn.q_norm.weight`                          | `Direct("blk.<N>.attn_q_norm.weight")`             |
/// | `model.layers.<N>.self_attn.k_norm.weight`                          | `Direct("blk.<N>.attn_k_norm.weight")`             |
/// | `model.layers.<N>.mlp.gate_proj.weight`                             | `Direct("blk.<N>.ffn_gate.weight")`                |
/// | `model.layers.<N>.mlp.up_proj.weight`                               | `Direct("blk.<N>.ffn_up.weight")`                  |
/// | `model.layers.<N>.mlp.down_proj.weight`                             | `Direct("blk.<N>.ffn_down.weight")`                |
/// | `model.layers.<N>.experts.gate_up_proj` *(no .weight on disk)*      | `Direct("blk.<N>.ffn_gate_up_exps.weight")`        |
/// | `model.layers.<N>.experts.down_proj` *(no .weight on disk)*         | `Direct("blk.<N>.ffn_down_exps.weight")`           |
/// | `model.layers.<N>.router.proj.weight`                               | `Direct("blk.<N>.ffn_gate_inp.weight")`            |
/// | `model.layers.<N>.router.scale` *(no .weight on disk)*              | `Direct("blk.<N>.ffn_gate_inp.scale")`             |
/// | `model.layers.<N>.router.per_expert_scale` *(no .weight on disk)*   | `Direct("blk.<N>.ffn_down_exps.scale")`            |
/// | `model.layers.<N>.layer_scalar` *(no .weight on disk)*              | `Direct("blk.<N>.layer_output_scale.weight")`      |
///
/// Off-path (returns `Drop` — caller silently discards; these belong to
/// the mmproj / audio sidecar pipelines, not the text-decoder GGUF):
///   - `model.vision_tower.<*>` — SigLIP vision encoder
///   - `model.embed_vision.<*>` — multimodal projection
///   - `model.audio_tower.<*>` — audio encoder (when present)
///   - `model.embed_audio.<*>` — audio projection (when present)
///   - `vision_model.<*>` / `audio_model.<*>` — alternate top-level
///     packaging seen on some Gemma 4 forks
///
/// Names returning `None` (caller errors out per
/// [[feedback-no-loop-suppression-2026-05-17]]):
///   - Linear biases (Gemma 4 has no biases).
///   - Per-block names with malformed integer indices (leading zeros,
///     signs).
///   - Any per-block suffix not in the table above.
pub fn map_tensor_name(hf_name: &str) -> Option<MappedTensor> {
    // ---- 1. Off-path vision / audio early-drop -----------------------------
    //
    // Vision tower / embed_vision / audio tower are handled by the
    // mmproj / audio sidecar pipelines — NOT the text-decoder GGUF this
    // mapper drives. Surface them as Drop so the caller's
    // `UnmappedTensor` error path doesn't trip on them; the
    // `is_vision_tensor_pattern` predicate in the inference path
    // already routes runtime loads correctly.
    if is_offpath_modality_tensor(hf_name) {
        return Some(MappedTensor::Drop);
    }

    // ---- 2. Multimodal wrapper strip ---------------------------------------
    //
    // Real Gemma 4 nests the text decoder under `model.language_model.`.
    // We strip that prefix so the rest of the match table is shape-shared
    // with Llama-3 / Qwen3MoE conventions (`model.<rest>`). Mirrors the
    // canonical Python strip at `conversion/base.py:540-541`.
    //
    // After strip, `model.language_model.foo` becomes `model.foo`, which
    // the per-block parser below recognizes. If the name didn't carry
    // the wrapper (older Gemma 4 forks pre-multimodal-bundle, or pure
    // language-model checkpoints), it falls through unchanged.
    let working_cow = strip_language_model_prefix(hf_name);
    let working: &str = working_cow.as_ref();

    // ---- 3. Globals -------------------------------------------------------
    match working {
        "model.embed_tokens.weight" => {
            return Some(MappedTensor::Direct("token_embd.weight".to_string()));
        }
        "model.norm.weight" => {
            return Some(MappedTensor::Direct("output_norm.weight".to_string()));
        }
        // Tied-embedding default omits lm_head; if a checkpoint ships it
        // anyway, map cleanly so the caller can decide whether to drop
        // the duplicate at the safetensors-load layer.
        "lm_head.weight" => {
            return Some(MappedTensor::Direct("output.weight".to_string()));
        }
        // Synthesized `rope_freqs.weight` — appended by
        // `build_synthesized_tensors` and fed back through this mapper
        // along the same `MapOutcome::Direct` path as on-disk tensors.
        // The 1:1 identity match here is intentional: it isolates the
        // synthesized name from any future HF-side rename collisions and
        // documents the convert-side ownership of this tensor's name.
        GEMMA4_ROPE_FREQS_TENSOR_NAME => {
            return Some(MappedTensor::Direct(
                GEMMA4_ROPE_FREQS_TENSOR_NAME.to_string(),
            ));
        }
        _ => {}
    }

    // ---- 4. Per-block: `model.layers.<N>.<rest>` --------------------------
    let stripped = working.strip_prefix("model.layers.")?;
    let dot = stripped.find('.')?;
    let (layer_str, rest_with_dot) = stripped.split_at(dot);
    // Strict layer-index parse (no leading zeros / signs) — matches
    // Llama-3 / Qwen3MoE / MiniMax-M2 policy.
    let layer: usize = layer_str.parse().ok()?;
    if layer.to_string() != layer_str {
        return None;
    }
    let rest = &rest_with_dot[1..]; // skip the dot

    let gguf_suffix: &str = match rest {
        // ---- 4a. Norm pairs (Gemma 4 quirk #3) -----------------------------
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "post_attention_norm.weight",

        // FFN_PRE_NORM + FFN_PRE_NORM_2 (the latter is gemma4-only).
        "pre_feedforward_layernorm.weight" => "ffn_norm.weight",
        "pre_feedforward_layernorm_2.weight" => "pre_ffw_norm_2.weight",

        // FFN_POST_NORM + FFN_POST_NORM_1 + FFN_POST_NORM_2 (latter two
        // gemma4-only). Order matters: longer suffixes must be matched
        // before shorter (`_2` and `_1` before bare). Rust's match on
        // string slices is exact, so the longer arms appear first
        // explicitly — no priority bug possible.
        "post_feedforward_layernorm.weight" => "post_ffw_norm.weight",
        "post_feedforward_layernorm_1.weight" => "post_ffw_norm_1.weight",
        "post_feedforward_layernorm_2.weight" => "post_ffw_norm_2.weight",

        // ---- 4b. Attention projections (same as Llama-3) -------------------
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",

        // Per-head Q/K norms (Gemma 4 quirk #3 part b — same as Qwen3).
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",

        // ---- 4c. Parallel dense FFN (Gemma 4 quirk #4) --------------------
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",

        // ---- 4d. Fused MoE experts (Gemma 4 quirk #2) ---------------------
        //
        // `gate_up_proj` is pre-fused gate+up `[n_experts, 2*moe_ffn,
        // hidden]` and lands on the canonical `MODEL_TENSOR.FFN_GATE_UP_EXP`
        // GGUF tensor (`constants.py:1086 — "blk.{bid}.ffn_gate_up_exps"`).
        // NO weight suffix on disk; we synthesize `.weight` at the GGUF
        // side to match the canonical name convention.
        //
        // `down_proj` is the standard FFN_DOWN_EXP (`constants.py:1085 —
        // "blk.{bid}.ffn_down_exps"`). Also NO weight suffix on disk.
        "experts.gate_up_proj" => "ffn_gate_up_exps.weight",
        "experts.down_proj" => "ffn_down_exps.weight",

        // ---- 4e. Router sub-block (Gemma 4 quirk #5) ----------------------
        //
        // `router.proj.weight` is the per-block expert-selection
        // projection — the standard `MODEL_TENSOR.FFN_GATE_INP`
        // (`tensor_mapping.py:451 — "model.layers.{bid}.router.proj" #
        // gemma4`).
        "router.proj.weight" => "ffn_gate_inp.weight",

        // `router.scale` is a per-channel (hidden-dim) scalar gate.
        // `gemma.py::Gemma4Model.modify_tensors:755-757` re-targets it as
        // a `.scale` sub-name of FFN_GATE_INP (the format_tensor_name
        // call passes `suffix=".scale"`). We mirror exactly.
        "router.scale" => "ffn_gate_inp.scale",

        // `router.per_expert_scale` is a `[n_experts]` vector that folds
        // onto each expert's down-projection at runtime. Per
        // `gemma.py::Gemma4Model.modify_tensors:759-762` it's a `.scale`
        // sub-name of FFN_DOWN_EXP.
        "router.per_expert_scale" => "ffn_down_exps.scale",

        // ---- 4f. Layer scalar (Gemma 4 quirk #6) --------------------------
        //
        // 1-D scalar per layer; HF stores without `.weight` suffix and
        // Python's `filter_tensors:747-748` appends one. The GGUF name
        // is `MODEL_TENSOR.LAYER_OUT_SCALE` →
        // `blk.{bid}.layer_output_scale.weight` (`constants.py:1091`).
        "layer_scalar" => "layer_output_scale.weight",

        _ => return None,
    };

    Some(MappedTensor::Direct(format!("blk.{layer}.{gguf_suffix}")))
}

/// Strip the multimodal-wrapper `language_model.` prefix when present,
/// returning the inner text-decoder name. Mirrors
/// `conversion/base.py:540-541`:
///
/// ```python
/// if "language_model." in name:
///     name = name.replace("language_model.", "")
/// ```
///
/// Concretely: `model.language_model.embed_tokens.weight` →
/// `model.embed_tokens.weight`. Names that DON'T contain
/// `language_model.` pass through unchanged. We use a `Cow`-less return
/// (always `&str`) by exploiting the fact that the inner slice is
/// already canonical when no strip is needed.
fn strip_language_model_prefix(hf_name: &str) -> std::borrow::Cow<'_, str> {
    if let Some(idx) = hf_name.find("language_model.") {
        // Concatenate the bytes before `language_model.` with the bytes
        // after, dropping the wrapper. Allocates only when needed.
        let head = &hf_name[..idx];
        let tail = &hf_name[idx + "language_model.".len()..];
        std::borrow::Cow::Owned(format!("{head}{tail}"))
    } else {
        std::borrow::Cow::Borrowed(hf_name)
    }
}

/// Predicate: should this HF tensor name be silently dropped by the
/// gemma4 text-decoder mapper because it belongs to a sidecar modality
/// (vision tower / audio tower / embed_vision / embed_audio)?
///
/// The convert-v2 pipeline emits the text-decoder GGUF only; sidecar
/// modalities are produced by separate mmproj / audio-tower convert
/// passes. Returning `Drop` (rather than `None`) signals to the driver
/// that the discard is sanctioned by the per-arch mapper, not an
/// unmapped-tensor bug.
///
/// Matches:
///   - `model.vision_tower.<*>` — SigLIP encoder + std_bias/std_scale
///   - `model.embed_vision.<*>` — vision→text projection
///   - `model.audio_tower.<*>` — Conformer audio encoder
///   - `model.embed_audio.<*>` — audio→text projection
///   - `vision_model.<*>` — alternate naming on some forks
///   - `audio_model.<*>` — alternate naming on some forks
fn is_offpath_modality_tensor(hf_name: &str) -> bool {
    hf_name.contains("model.vision_tower.")
        || hf_name.contains("model.embed_vision.")
        || hf_name.contains("model.audio_tower.")
        || hf_name.contains("model.embed_audio.")
        || hf_name.starts_with("vision_model.")
        || hf_name.starts_with("audio_model.")
}

// ===========================================================================
// build_metadata — GGUF KV pairs for Gemma 4
// ===========================================================================

/// Build the GGUF metadata KV pairs for a Gemma 4 model from its HF
/// `config.json`. Port of `conversion/gemma.py::Gemma4Model::set_gguf_parameters`
/// (`:655-700`) + the inherited `Gemma3Model.set_gguf_parameters` +
/// `TextModel.set_gguf_parameters` chain.
///
/// `general.architecture = "gemma4"`. KV prefix is `gemma4.*`. Mirrors
/// `MODEL_ARCH_NAMES[MODEL_ARCH.GEMMA4]` at `constants.py:947`.
///
/// **Caller flatten contract.** `config` is expected to be the **inner**
/// text-decoder config (post-`text_config` flatten). The driver at
/// `src/convert/cli_driver.rs::effective_config` performs this flatten
/// before calling `build_metadata_for_arch`, so callers that route
/// through the driver do not need to handle it here. If a raw outer
/// multimodal-wrapper config is passed, the `[]`-indexed required keys
/// will panic from missing fields — that's the canonical missing-config
/// signal per the per-arch mapper convention.
///
/// Required HF keys (mandatory; missing → panic from `[]` indexing):
///   - `hidden_size`
///   - `num_hidden_layers`
///   - `intermediate_size`         (dense FFN dim, parallel to MoE)
///   - `num_attention_heads`
///   - `max_position_embeddings`
///   - `rms_norm_eps`
///   - `head_dim`                  (sliding-window head dim — Gemma quirk)
///   - `num_kv_shared_layers`      (Gemma 4 KV-sharing count;
///                                  `gemma.py:659`)
///   - `layer_types`               (per-layer SWA/full classification;
///                                  `gemma.py:665-666`)
///
/// Optional keys (defaulted, mirroring `Gemma4Model.set_gguf_parameters`):
///   - `num_key_value_heads`         — defaults to `num_attention_heads`
///   - `global_head_dim`             — defaults to `head_dim` (Gemma 4-specific
///                                      override for global-attention layers)
///   - `moe_intermediate_size`       — per-expert FFN dim; absent on dense
///                                      Gemma 4 forks
///   - `num_experts`                 — MoE-only; absent on dense forks
///   - `top_k_experts`               — per-token activated experts; absent
///                                      on dense forks
///   - `sliding_window`              — defaults to 4096
///   - `rope_theta`                  — defaults to 10000.0. Gemma 4 hides
///                                      this inside `rope_parameters`; we
///                                      look there too.
///   - `_name_or_path`               — defaults to `"model"`
///   - `hidden_size_per_layer_input` — defaults to 0 (`gemma.py:663` — the
///                                      `or 0` fallback when the field is
///                                      absent on dense forks).
///   - `num_global_key_value_heads`  — when present alongside
///                                      `num_key_value_heads` AND differing,
///                                      `head_count_kv` becomes an array
///                                      (`gemma.py:687-691`).
///   - `use_double_wide_mlp`         — defaults to `false`; when `true`,
///                                      `feed_forward_length` becomes a
///                                      per-layer array (`gemma.py:680-684`).
///   - `rope_parameters.full_attention.partial_rotary_factor` — defaults
///                                      to 1.0 for the swa rope dim (the
///                                      gemma.py path uses
///                                      `hparams.get("partial_rotary_factor", 1.0)`
///                                      — that's a top-level fallback; we
///                                      mirror it for compatibility with
///                                      older forks).
///
/// `file_type` is the chosen `GgufFtype` as a `u32`.
pub fn build_metadata(
    config: &serde_json::Value,
    file_type: u32,
    model_card: Option<&crate::convert::model_card::ModelCard>,
    sampling: Option<&crate::convert::model_card::SamplingConfig>,
    model_dir_basename: Option<&str>,
) -> Vec<(String, MetaValue)> {
    use crate::convert::model_card::{
        emit_general_postlude, emit_general_prelude, get_model_id_components,
    };
    // Gemma 4 config.json typically has `_name_or_path = None`; we
    // fall back to the model directory's basename (e.g.
    // "google-gemma-4-26b-a4b-it") so the canonical
    // `get_model_id_components` heuristic can produce the
    // alphabet-aware basename/finetune/size_label fields that
    // canonical's GGUF dump shows.
    let raw_name = config
        .get("_name_or_path")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| model_dir_basename.map(|s| s.to_string()))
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
    let ffn_len = config["intermediate_size"]
        .as_u64()
        .expect("config.json missing required key `intermediate_size`") as u32;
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
    let head_dim = config["head_dim"]
        .as_u64()
        .expect("config.json missing required key `head_dim`") as u32;

    let n_head_kv = config
        .get("num_key_value_heads")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32)
        .unwrap_or(n_head);
    let global_head_dim = config
        .get("global_head_dim")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32)
        .unwrap_or(head_dim);
    let sliding_window = config
        .get("sliding_window")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32)
        .unwrap_or(4096);
    let rope_theta = resolve_rope_theta(config);

    // ---- Gemma 4-specific required hparams --------------------------------
    //
    // `num_kv_shared_layers` is REQUIRED by `Gemma4Model.set_gguf_parameters`
    // (`gemma.py:658-660`): the model loader uses the count to know how many
    // tail layers reuse the prior layer's K/V instead of allocating their
    // own. Per [[feedback-no-loop-suppression-2026-05-17]] we surface
    // missing-required via the `.expect()` panic convention used elsewhere
    // in this file (matches the "Caller flatten contract" doc above).
    let num_kv_shared_layers = config["num_kv_shared_layers"]
        .as_u64()
        .expect("config.json missing required key `num_kv_shared_layers`")
        as u32;

    // `layer_types` is REQUIRED by `Gemma4Model.set_gguf_parameters`
    // (`gemma.py:665-666`): an array of strings, one per block, each either
    // `"sliding_attention"` or `"full_attention"`. We classify each entry as
    // a boolean (`is_swa = (t == "sliding_attention")`) — the runtime needs
    // the per-layer SWA mask to dispatch the right attention kernel.
    let layer_types_raw = config["layer_types"]
        .as_array()
        .expect("config.json missing required key `layer_types` (array)");
    if layer_types_raw.len() as u32 != n_layers {
        panic!(
            "config.json `layer_types` array length {} does not match \
             `num_hidden_layers` {}",
            layer_types_raw.len(),
            n_layers,
        );
    }
    let sliding_window_pattern: Vec<bool> = layer_types_raw
        .iter()
        .map(|v| v.as_str().expect("`layer_types[i]` must be a string") == "sliding_attention")
        .collect();

    // ---- Gemma 4-specific optional hparams --------------------------------
    //
    // `hidden_size_per_layer_input` is OPTIONAL with a documented `or 0`
    // default at `gemma.py:663` (`self.hparams.get("hidden_size_per_layer_input") or 0`).
    let hidden_size_per_layer_input = config
        .get("hidden_size_per_layer_input")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32)
        .unwrap_or(0);

    // RoPE dims for global vs SWA layers (`gemma.py:695-700`):
    //   - n_rot_full = int(global_head_dim)   — proportional rope; the
    //     unrotated dims are zeroed via the synthesized `rope_freqs.weight`
    //     tensor (see `build_synthesized_tensors`).
    //   - n_rot_swa  = int(head_dim * partial_rotary_factor_swa)
    // `partial_rotary_factor` defaults to 1.0 per `gemma.py:696`
    // (`self.hparams.get("partial_rotary_factor", 1.0)`).
    let partial_rotary_factor_swa = config
        .get("partial_rotary_factor")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    let n_rot_full = global_head_dim;
    let n_rot_swa = (head_dim as f64 * partial_rotary_factor_swa) as u32;

    // Emit the canonical `general.*` prelude — architecture, type,
    // sampling.*, name, version/organization/finetune/basename,
    // size_label, license, base_model.*, tags, languages — in
    // canonical order matching `Metadata.set_gguf_meta_model`.
    let mut kv: Vec<(String, MetaValue)> = emit_general_prelude(
        "gemma4",
        display_name,
        &id_components,
        None, // Gemma's size_label comes from name parsing ("26B-a4B")
        model_card,
        sampling,
    );
    // Canonical Gemma 4 arch-KV emit order (verified against
    // `/opt/hf2q/cache/byte_cmp/google-gemma-4-26b-a4b-it_canonical_q4_k_m.gguf`
    // dump, positions 13-35):
    //
    //   block_count, context_length, embedding_length,
    //   feed_forward_length, attention.head_count,
    //   attention.head_count_kv, rope.freq_base, rope.freq_base_swa,
    //   attention.layer_norm_rms_epsilon, expert_count,
    //   expert_used_count, attention.key_length,
    //   attention.value_length, final_logit_softcapping,
    //   attention.sliding_window, attention.shared_kv_layers,
    //   embedding_length_per_layer_input,
    //   attention.sliding_window_pattern, attention.key_length_swa,
    //   attention.value_length_swa, expert_feed_forward_length,
    //   rope.dimension_count, rope.dimension_count_swa
    //
    // The order mirrors Python dict insertion semantics across
    // `base.py::TextModel.set_gguf_parameters` →
    // `gemma.py::Gemma3Model.set_gguf_parameters` →
    // `gemma.py::Gemma4Model.set_gguf_parameters` (each `add_*` call
    // inserts on first write, updates value on subsequent writes
    // without changing position).

    // Pre-compute the conditional `feed_forward_length` value (scalar
    // vs array depending on `use_double_wide_mlp`).
    let use_double_wide_mlp = config
        .get("use_double_wide_mlp")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let feed_forward_length_kv: MetaValue = if use_double_wide_mlp {
        let first_kv_shared_layer_idx = n_layers.saturating_sub(num_kv_shared_layers);
        let n_ff_arr: Vec<u32> = (0..n_layers)
            .map(|il| {
                if il < first_kv_shared_layer_idx {
                    ffn_len
                } else {
                    ffn_len * 2
                }
            })
            .collect();
        MetaValue::ArrayU32(n_ff_arr)
    } else {
        MetaValue::U32(ffn_len)
    };

    // Pre-compute the conditional `attention.head_count_kv` value
    // (scalar vs per-layer array depending on
    // `num_global_key_value_heads` presence + value).
    let num_global_kv = config
        .get("num_global_key_value_heads")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32);
    // Canonical emits the per-layer array as INT32 (signed) not
    // UINT32 — verified against canonical Q4_K_M dump where
    // `gemma4.attention.head_count_kv = [INT32]`. The Python
    // `add_head_count_kv` overload with a list calls
    // `add_array(..., GGUFValueType.INT32, ...)` for the array form
    // even though the scalar form uses UINT32. Mirror exactly for
    // byte-cmp parity.
    let head_count_kv_kv: MetaValue = if let Some(num_global_kv) = num_global_kv {
        if num_global_kv != n_head_kv {
            let arr: Vec<i32> = sliding_window_pattern
                .iter()
                .map(|&is_swa| {
                    if is_swa {
                        n_head_kv as i32
                    } else {
                        num_global_kv as i32
                    }
                })
                .collect();
            MetaValue::ArrayI32(arr)
        } else {
            MetaValue::U32(n_head_kv)
        }
    } else {
        MetaValue::U32(n_head_kv)
    };

    // Position 13: block_count (FIRST add in canonical base.py:1112).
    kv.push(("gemma4.block_count".into(), MetaValue::U32(n_layers)));
    // Positions 14-17: context_length, embedding_length,
    // feed_forward_length, attention.head_count (base.py:1114-1128).
    kv.push(("gemma4.context_length".into(), MetaValue::U32(ctx_len)));
    kv.push((
        "gemma4.embedding_length".into(),
        MetaValue::U32(hidden_size),
    ));
    kv.push(("gemma4.feed_forward_length".into(), feed_forward_length_kv));
    kv.push(("gemma4.attention.head_count".into(), MetaValue::U32(n_head)));
    // Position 18: attention.head_count_kv (base.py:1130 — scalar;
    // Gemma4Model overwrites with array via dict-update at gemma.py:693).
    kv.push(("gemma4.attention.head_count_kv".into(), head_count_kv_kv));
    // Positions 19-20: rope.freq_base, rope.freq_base_swa
    // (base.py:1182-1186).
    kv.push(("gemma4.rope.freq_base".into(), MetaValue::F32(rope_theta)));
    if let Some(swa_theta) = config
        .get("rope_parameters")
        .and_then(|v| v.get("sliding_attention"))
        .and_then(|v| v.get("rope_theta"))
        .and_then(|v| v.as_f64())
    {
        kv.push((
            "gemma4.rope.freq_base_swa".into(),
            MetaValue::F32(swa_theta as f32),
        ));
    }

    // Position 21: attention.layer_norm_rms_epsilon (base.py:1189).
    kv.push((
        "gemma4.attention.layer_norm_rms_epsilon".into(),
        MetaValue::F32(rms_eps),
    ));
    // Positions 22-23: expert_count, expert_used_count
    // (base.py:1194-1199 — only emitted when present in hparams).
    if let Some(n_experts) = config.get("num_experts").and_then(|v| v.as_u64()) {
        kv.push((
            "gemma4.expert_count".into(),
            MetaValue::U32(n_experts as u32),
        ));
    }
    if let Some(top_k) = config
        .get("top_k_experts")
        .or_else(|| config.get("num_experts_per_tok"))
        .and_then(|v| v.as_u64())
    {
        kv.push((
            "gemma4.expert_used_count".into(),
            MetaValue::U32(top_k as u32),
        ));
    }
    // Positions 24-25: attention.key_length, attention.value_length
    // (base.py:1217-1218 — initial scalar; then Gemma4Model overwrites
    // with global_head_dim at gemma.py:671-672 — same dict position).
    kv.push((
        "gemma4.attention.key_length".into(),
        MetaValue::U32(global_head_dim),
    ));
    kv.push((
        "gemma4.attention.value_length".into(),
        MetaValue::U32(global_head_dim),
    ));
    // Position 26: final_logit_softcapping (gemma.py:95-97 — Gemma3+ only).
    if let Some(softcap) = config
        .get("final_logit_softcapping")
        .and_then(|v| v.as_f64())
    {
        kv.push((
            "gemma4.final_logit_softcapping".into(),
            MetaValue::F32(softcap as f32),
        ));
    }
    // Position 27: attention.sliding_window (gemma.py:98).
    kv.push((
        "gemma4.attention.sliding_window".into(),
        MetaValue::U32(sliding_window),
    ));
    // Position 28: attention.shared_kv_layers (Gemma4Model first-write,
    // gemma.py:659).
    kv.push((
        "gemma4.attention.shared_kv_layers".into(),
        MetaValue::U32(num_kv_shared_layers),
    ));
    // Position 29: embedding_length_per_layer_input (gemma.py:663).
    kv.push((
        "gemma4.embedding_length_per_layer_input".into(),
        MetaValue::U32(hidden_size_per_layer_input),
    ));
    // Position 30: attention.sliding_window_pattern (gemma.py:666).
    kv.push((
        "gemma4.attention.sliding_window_pattern".into(),
        MetaValue::ArrayBool(sliding_window_pattern.clone()),
    ));
    // Positions 31-32: attention.key_length_swa, attention.value_length_swa
    // (gemma.py:673-674 — first-write Gemma4Model after the scalar
    // key_length/value_length updates).
    kv.push((
        "gemma4.attention.key_length_swa".into(),
        MetaValue::U32(head_dim),
    ));
    kv.push((
        "gemma4.attention.value_length_swa".into(),
        MetaValue::U32(head_dim),
    ));
    // Position 33: expert_feed_forward_length (gemma.py:677-678 — only
    // when `expert_intermediate_size` / `moe_intermediate_size` is set).
    if let Some(moe_ffn) = config
        .get("moe_intermediate_size")
        .or_else(|| config.get("expert_intermediate_size"))
        .and_then(|v| v.as_u64())
    {
        kv.push((
            "gemma4.expert_feed_forward_length".into(),
            MetaValue::U32(moe_ffn as u32),
        ));
    }
    // Positions 34-35: rope.dimension_count, rope.dimension_count_swa
    // (gemma.py:699-700).
    kv.push((
        "gemma4.rope.dimension_count".into(),
        MetaValue::U32(n_rot_full),
    ));
    kv.push((
        "gemma4.rope.dimension_count_swa".into(),
        MetaValue::U32(n_rot_swa),
    ));

    // Canonical emits `general.quantization_version` + `general.file_type`
    // LAST (positions 49-50 in the Q4_K_M dump). `cli_driver` pulls
    // these out of the prelude into a postlude that emits after the
    // tokenizer block. Place them here at the end of the arch keys so
    // single-shot consumers also see them last.
    kv.extend(emit_general_postlude(file_type));

    kv
}

// ===========================================================================
// build_synthesized_tensors — extra tensors NOT in safetensors
// ===========================================================================

/// Canonical GGUF tensor name for the Gemma 4 ROPE_FREQS table.
/// Matches `gguf-py/gguf/constants.py:1047` (`"rope_freqs"`) plus the
/// canonical `.weight` suffix appended by `format_tensor_name`.
pub const GEMMA4_ROPE_FREQS_TENSOR_NAME: &str = "rope_freqs.weight";

/// Build the list of synthesized tensors that Gemma 4 needs but are NOT
/// present in the safetensors. Port of
/// `conversion/gemma.py::Gemma4Model::generate_extra_tensors`
/// (`:702-718`).
///
/// **`rope_freqs.weight`** (REQUIRED, F32, shape `[global_head_dim / 2]`):
/// Gemma 4 full-attention layers use `rope_type = "proportional"` with a
/// `partial_rotary_factor < 1.0`. The expected ordering of cos/sin/zero
/// dims is `cc000000ss000000` but ggml's neox RoPE kernel only supports
/// `ccss000000000000` and we can't rearrange the head without breaking
/// `use_alternative_attention`. The fix is a per-dim freq_factors table:
/// the first `n_rot_full = int(global_head_dim * partial_rotary_factor_full / 2)`
/// entries are `1.0` (rotate normally) and the remaining
/// `int(global_head_dim / 2) - n_rot_full` entries are `1e30` (collapse
/// to zero rotation — these are the unrotated dims).
///
/// Per `gemma.py:715-717`:
/// ```python
/// values = [1.0] * n_rot_full + [1e30] * n_unrot_full
/// rope_freqs_full = torch.tensor(values, dtype=torch.float32)
/// yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FREQS), rope_freqs_full)
/// ```
///
/// Required HF keys (mandatory; missing → panic):
///   - `global_head_dim` *(optional in `build_metadata` — defaults to
///     `head_dim` there — but here we require it because the
///     proportional-rope path is only meaningful when there is an
///     explicit global head dim)*. We mirror `build_metadata`'s default
///     so synthesis succeeds on Gemma 3-shape forks without the override.
///   - `rope_parameters.full_attention.partial_rotary_factor` *(REQUIRED;
///     `gemma.py:712` `assert rope_params_full["rope_type"] == "proportional"`
///     and `partial_rotary_factor_full = rope_params_full["partial_rotary_factor"]`)*.
///
/// The returned tensor is in PyTorch-shape order (matches `HfTensor`
/// convention; the orchestrator reverses to GGUF order at the boundary).
/// Source dtype is `F32` because the synthesized values are exact —
/// there's no on-disk source to dequantize from.
pub fn build_synthesized_tensors(config: &serde_json::Value) -> Vec<HfTensor> {
    let head_dim = config["head_dim"]
        .as_u64()
        .expect("config.json missing required key `head_dim`") as u32;
    let global_head_dim = config
        .get("global_head_dim")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32)
        .unwrap_or(head_dim);

    // `partial_rotary_factor_full` from `rope_parameters.full_attention`.
    // `gemma.py:705` requires `rope_type == "proportional"`; if the
    // checkpoint lacks the nested dict we treat that as a malformed Gemma
    // 4 config (per [[feedback-no-loop-suppression-2026-05-17]] — no
    // silent default to 1.0 which would emit a no-op table).
    let rope_params_full = config
        .get("rope_parameters")
        .and_then(|v| v.get("full_attention"))
        .expect(
            "config.json missing required path \
             `rope_parameters.full_attention` (required for \
             ROPE_FREQS synthesis — see gemma.py:704-717)",
        );
    // gemma.py:705 — `assert rope_params_full["rope_type"] == "proportional"`.
    // The synthesized [1.0, …, 1e30, …] mask is mathematically only valid
    // for the proportional-rope variant; any other rope_type means the
    // synthesized table would be wrong, so this MUST hard-error rather
    // than silently emit it.
    let rope_type = rope_params_full
        .get("rope_type")
        .and_then(|v| v.as_str())
        .expect(
            "config.json missing required key \
             `rope_parameters.full_attention.rope_type` \
             (see gemma.py:705)",
        );
    assert_eq!(
        rope_type, "proportional",
        "ROPE_FREQS synthesis only valid for rope_type=proportional, got `{rope_type}` (gemma.py:705)"
    );
    let partial_rotary_factor_full = rope_params_full
        .get("partial_rotary_factor")
        .and_then(|v| v.as_f64())
        .expect(
            "config.json missing required key \
             `rope_parameters.full_attention.partial_rotary_factor`",
        );

    // `gemma.py:713-715` — exact formula from the reference.
    // `n_rot_full + n_unrot_full == table_len` by construction (the reference
    // computes `n_unrot_full = head_dim_full/2 - n_rot_full` as a direct
    // subtraction; any underflow would be a malformed config, not a runtime
    // recoverable state). Asserting matches gemma.py's implicit precondition
    // — `saturating_sub` would silently truncate a bad partial_rotary_factor.
    let table_len = (global_head_dim / 2) as usize;
    let n_rot_full = (global_head_dim as f64 * partial_rotary_factor_full / 2.0) as usize;
    assert!(
        n_rot_full <= table_len,
        "ROPE_FREQS synthesis: n_rot_full ({n_rot_full}) > table_len ({table_len}) — \
         invalid combination of global_head_dim={global_head_dim} and \
         partial_rotary_factor={partial_rotary_factor_full}; see gemma.py:713-715"
    );
    let n_unrot_full = table_len - n_rot_full;

    let mut values = Vec::with_capacity(table_len);
    values.extend(std::iter::repeat(1.0_f32).take(n_rot_full));
    values.extend(std::iter::repeat(1.0e30_f32).take(n_unrot_full));

    vec![HfTensor {
        name: GEMMA4_ROPE_FREQS_TENSOR_NAME.to_string(),
        shape: vec![table_len],
        source_dtype: SourceDtype::F32,
        data: values,
        raw_source: None,
    }]
}

/// Resolve `rope_theta` from the HF config. Gemma 4 hides this inside
/// `rope_parameters.full_attention.rope_theta` (the nested dict that
/// also carries `partial_rotary_factor` for the proportional-rope
/// path). Older Gemma 4 forks may use the flat top-level `rope_theta`;
/// we accept either, defaulting to `10000.0` if neither is present.
fn resolve_rope_theta(config: &serde_json::Value) -> f32 {
    if let Some(rt) = config.get("rope_theta").and_then(|v| v.as_f64()) {
        return rt as f32;
    }
    if let Some(rp) = config.get("rope_parameters") {
        // Try `full_attention.rope_theta` first (canonical Gemma 4 nest).
        if let Some(rt) = rp
            .get("full_attention")
            .and_then(|v| v.get("rope_theta"))
            .and_then(|v| v.as_f64())
        {
            return rt as f32;
        }
        // Fallback: flat `rope_parameters.rope_theta` (Gemma 3-shape).
        if let Some(rt) = rp.get("rope_theta").and_then(|v| v.as_f64()) {
            return rt as f32;
        }
    }
    10000.0
}

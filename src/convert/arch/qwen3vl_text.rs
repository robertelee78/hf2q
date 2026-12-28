//! Qwen3-VL **text-decoder** HF→GGUF tensor-name + metadata mapper.
//!
//! The tensor-name
//! mapping is identical to dense Qwen3 (Llama3 + per-head Q/K RMS norms,
//! same as Gemma-4 quirk #3). The Qwen3-VL-specific bits are:
//!
//!   1. **`thinker.` prefix stripping**: the multimodal `thinker.*`
//!      wrapper is unwrapped before the base name-mapping runs. The
//!      mapper accepts BOTH `thinker.model.embed_tokens.weight` AND bare
//!      `model.embed_tokens.weight`, since v1 HF shards have appeared in
//!      both shapes in the wild.
//!
//!   2. **`general.architecture = "qwen3vl"`**. KV prefix is
//!      `qwen3vl.*` accordingly.
//!
//!   3. **`qwen3vl.n_deepstack_layers`** (uint32).
//!      Counts the number of vision-side deepstack heads — the TEXT
//!      decoder needs the count so that the inference loader knows how
//!      many auxiliary residual injection points to wire. Sourced from
//!      `vision_config.deepstack_visual_indexes` (or
//!      `thinker_config.vision_config.deepstack_visual_indexes` on Omni
//!      configs). Defaults to 0 when vision_config is absent (text-only
//!      shard).
//!
//!   4. **`qwen3vl.rope.dimension_sections`** (array of uint32, padded
//!      to 4 with trailing zeros). Qwen3-VL uses **multi-modal
//!      RoPE (M-RoPE)** which splits the rope head-dim across [time,
//!      height, width, extra] axes. Sourced from
//!      `config["rope_scaling"]["mrope_section"]`; emitted only when
//!      present (text-only Qwen3 variants don't supply it).
//!
//!   5. **`qwen3vl.rope.freq_base` defaults to 1_000_000.0**, not the
//!      Llama3 / Gemma3 10_000.0. Every Qwen3-VL release the operator
//!      runs supplies `rope_theta` explicitly (typically `5_000_000.0`),
//!      so the default is only a defensive fallback.
//!
//! **Deepstack tensors live on the VISION (mmproj) side** — see
//! `/opt/hf2q/src/models/vit/convert.rs::hf_qwen3vl_deepstack_to_gguf`
//! and the test cases `wedge4f_qwen3vl_deepstack_*`. The text-side
//! mapper does NOT remap them; per
//! [[feedback-no-loop-suppression-2026-05-17]] we return `None` so the
//! caller can decide (drop for text-only convert, route to the mmproj
//! mapper for joint convert). Silent skip is forbidden.
//!
//! Per [[feedback-no-backwards-compat-2026-05-18]]: no fallback / no
//! aliasing — every HF name we recognize maps to exactly one GGUF name,
//! every other name returns `None`.

use crate::backends::gguf::types::MetaValue;

/// Translate one HuggingFace tensor name (as seen in `model.safetensors`)
/// to its canonical GGUF tensor name for the Qwen3-VL **text** decoder.
/// Returns `None` if `hf_name` is not one of the text-decoder weight
/// kinds.
///
/// Both bare (`model.embed_tokens.weight`) and `thinker.`-prefixed
/// (`thinker.model.embed_tokens.weight`) forms are accepted; the
/// prefix is stripped before matching per
/// `Qwen3VLTextModel.filter_tensors` at `conversion/qwen3vl.py:267`.
///
/// Qwen3-VL text-decoder weight kinds (globals + per-block):
///
/// | HF name                                                  | GGUF name                       |
/// |----------------------------------------------------------|----------------------------------|
/// | `model.embed_tokens.weight`                              | `token_embd.weight`              |
/// | `model.norm.weight`                                      | `output_norm.weight`             |
/// | `lm_head.weight` *(only if not tied)*                    | `output.weight`                  |
/// | `model.layers.<N>.input_layernorm.weight`                | `blk.<N>.attn_norm.weight`       |
/// | `model.layers.<N>.post_attention_layernorm.weight`       | `blk.<N>.ffn_norm.weight`        |
/// | `model.layers.<N>.self_attn.q_proj.weight`               | `blk.<N>.attn_q.weight`          |
/// | `model.layers.<N>.self_attn.k_proj.weight`               | `blk.<N>.attn_k.weight`          |
/// | `model.layers.<N>.self_attn.v_proj.weight`               | `blk.<N>.attn_v.weight`          |
/// | `model.layers.<N>.self_attn.o_proj.weight`               | `blk.<N>.attn_output.weight`     |
/// | `model.layers.<N>.self_attn.q_norm.weight`               | `blk.<N>.attn_q_norm.weight`     |
/// | `model.layers.<N>.self_attn.k_norm.weight`               | `blk.<N>.attn_k_norm.weight`     |
/// | `model.layers.<N>.mlp.gate_proj.weight`                  | `blk.<N>.ffn_gate.weight`        |
/// | `model.layers.<N>.mlp.up_proj.weight`                    | `blk.<N>.ffn_up.weight`           |
/// | `model.layers.<N>.mlp.down_proj.weight`                  | `blk.<N>.ffn_down.weight`        |
///
/// Explicitly NOT mapped (and `None` on encounter — caller MUST surface
/// per [[feedback-no-loop-suppression-2026-05-17]]):
///
/// - **Vision tensors** (`visual.*`, `model.visual.*`) — handled by the
///   vit/mmproj mapper at `src/models/vit/convert.rs`.
/// - **Deepstack merger tensors** (`visual.deepstack_merger_list.<N>.*`,
///   `model.visual.deepstack_merger_list.<N>.*`) — these are the
///   per-deepstack-head FC + norm tensors that live in the mmproj
///   GGUF, NOT the text decoder. Qwen3-VL injects vision features into
///   the text residual stream at certain text-layer indices, but the
///   weights for that injection ride in the mmproj file
///   (`v.deepstack.<abs_idx>.{norm,fc1,fc2}.{weight,bias}`). The text
///   decoder itself carries no deepstack-specific tensors.
/// - **MTP (multi-token-prediction) tensors** (`mtp.*`) — out of v1
///   scope.
/// - **Audio tower tensors** (`audio_tower.*`, `thinker.audio_tower.*`)
///   — Qwen3-Omni audio side, handled by a separate mapper.
pub fn map_tensor_name(hf_name: &str) -> Option<String> {
    // Strip Qwen3-VL's `thinker.` multimodal-wrapper prefix if present
    // (matches `Qwen3VLTextModel.filter_tensors` at
    // `conversion/qwen3vl.py:265`: `name = name.replace("thinker.", "")`).
    // We use a strict prefix strip (only at index 0), not a global
    // replace, because the canonical filter only touches the leading
    // wrapper — a mid-name `thinker.` would be a corrupted shard and
    // should fall through to the unmapped path.
    let name = hf_name.strip_prefix("thinker.").unwrap_or(hf_name);

    // Strip the `language_model.` infix (canonical base.py:540 —
    // `if "language_model." in name: name = name.replace("language_model.", "")`).
    // Real Qwen3-VL-8B / Qwen3-VL-MOE checkpoints wrap the text decoder
    // tensors as `model.language_model.layers.*.self_attn.q_proj.weight`;
    // after this strip they become `model.layers.*.self_attn.q_proj.weight`,
    // which the per-block mapper below recognizes. Surfaced 2026-05-20
    // by Qwen-Qwen3-VL-8B-Instruct real-model convert smoke test.
    let stripped: String;
    let name: &str = if name.contains("language_model.") {
        stripped = name.replace("language_model.", "");
        &stripped
    } else {
        name
    };

    // ---- Reject vision-side tensors explicitly (deepstack + visual
    // tower live in mmproj, NOT in the text decoder). ----------------
    if name.starts_with("visual.") || name.starts_with("model.visual.") {
        return None;
    }
    // MTP and audio-tower are also not text-decoder tensors.
    if name.starts_with("mtp.") || name.starts_with("audio_tower.") {
        return None;
    }

    // ---- Globals ----------------------------------------------------------
    match name {
        "model.embed_tokens.weight" => return Some("token_embd.weight".to_string()),
        "model.norm.weight" => return Some("output_norm.weight".to_string()),
        "lm_head.weight" => return Some("output.weight".to_string()),
        _ => {}
    }

    // ---- Per-block: `model.layers.<N>.<rest>` ----------------------------
    let stripped = name.strip_prefix("model.layers.")?;
    let dot = stripped.find('.')?;
    let (layer_str, rest_with_dot) = stripped.split_at(dot);
    // Parse layer index (must be a bare non-negative integer; reject
    // leading zeros / signs to keep the mapper strict — matches Llama-3
    // and Gemma-4 policy).
    let layer: usize = layer_str.parse().ok()?;
    if layer.to_string() != layer_str {
        return None;
    }
    let rest = &rest_with_dot[1..]; // skip the dot

    let suffix = match rest {
        // Block-level norms (Llama-style: 2 norms per block)
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",

        // Attention projections (Qwen3 has no biases)
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",

        // Per-head Q/K RMSNorms (Qwen3 family quirk — same as Gemma-4)
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",

        // FFN (SwiGLU)
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",

        _ => return None,
    };

    Some(format!("blk.{layer}.{suffix}"))
}

/// Count the number of deepstack vision injection points for a given
/// Qwen3-VL HF config. Returns the length of `deepstack_visual_indexes`
/// (looked up at `vision_config.deepstack_visual_indexes` OR
/// `thinker_config.vision_config.deepstack_visual_indexes` for the Omni
/// shape). Returns `0` when no vision_config is present (text-only
/// shard).
///
/// Per `Qwen3VLTextModel.set_gguf_parameters` at
/// `conversion/qwen3vl.py:252-259`:
///
/// ```python
/// if "thinker_config" in self.hparams:
///     vision_config = self.hparams["thinker_config"].get("vision_config", {})
/// else:
///     vision_config = self.hparams.get("vision_config", {})
/// deepstack_layer_num = len(vision_config.get("deepstack_visual_indexes", []))
/// ```
fn count_deepstack_layers(config: &serde_json::Value) -> u32 {
    let vc = config
        .get("thinker_config")
        .and_then(|tc| tc.get("vision_config"))
        .or_else(|| config.get("vision_config"));
    vc.and_then(|v| v.get("deepstack_visual_indexes"))
        .and_then(|a| a.as_array())
        .map(|a| a.len() as u32)
        .unwrap_or(0)
}

/// Build the GGUF metadata KV pairs for a Qwen3-VL **text decoder** from
/// its HF `config.json`. Port of
/// `conversion/qwen3vl.py::Qwen3VLTextModel::set_gguf_parameters` +
/// the chain it inherits (`Qwen3Model` → `Qwen2Model` → `TextModel`),
/// restricted to the keys every Qwen3-VL dense-text release carries.
///
/// Required HF keys (mandatory; missing → caller-side panic):
///   - `hidden_size`
///   - `num_hidden_layers`
///   - `intermediate_size`
///   - `num_attention_heads`
///   - `max_position_embeddings`
///   - `rms_norm_eps`
///
/// Optional HF keys (defaulted):
///   - `num_key_value_heads` — defaults to `num_attention_heads`
///   - `head_dim` — emitted as `qwen3vl.attention.{key,value}_length`
///     when present; omitted entirely when absent (matches
///     `base.py:1216` `if (head_dim := self.hparams.get("head_dim")) is
///     not None`).
///   - `rope_theta` — defaults to `1_000_000.0` (Qwen3-VL convention;
///     every Qwen3-VL release supplies it explicitly so the default is
///     a defensive fallback only).
///   - `rope_scaling.mrope_section` — when present, emitted as
///     `qwen3vl.rope.dimension_sections` (array of 4 uint32, padded
///     with trailing zeros per `base.py:1174-1180`).
///   - `_name_or_path` — defaults to `"model"`.
///   - `vision_config.deepstack_visual_indexes` /
///     `thinker_config.vision_config.deepstack_visual_indexes` —
///     length used to compute `qwen3vl.n_deepstack_layers`; defaults
///     to 0 when absent (text-only shard).
///
/// `file_type` is the chosen `GgufFtype` as a `u32` (matches
/// `gguf_writer.add_file_type(self.ftype)` at base.py:1220).
pub fn build_metadata(
    config: &serde_json::Value,
    file_type: u32,
    model_card: Option<&crate::convert::model_card::ModelCard>,
    sampling: Option<&crate::convert::model_card::SamplingConfig>,
    model_dir_basename: Option<&str>,
    n_deepstack_override: Option<u32>,
) -> Vec<(String, MetaValue)> {
    use crate::convert::model_card::{
        emit_general_postlude, emit_general_prelude, get_model_id_components,
    };
    // Qwen3-VL config.json's `_name_or_path` typically points at a
    // local snapshot dir. Prefer the model directory's basename for
    // get_model_id_components, matching canonical's behavior.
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

    // Optional with defaults — mirror Qwen3 / TextModel base behavior.
    let n_head_kv = config
        .get("num_key_value_heads")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32)
        .unwrap_or(n_head);
    let rope_theta = config
        .get("rope_theta")
        .and_then(|v| v.as_f64())
        .unwrap_or(1_000_000.0) as f32;
    let head_dim = config
        .get("head_dim")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32);

    // M-RoPE (multi-modal RoPE) section split. Per
    // `base.py:1174-1180`: pad to 4 entries with trailing zeros, take
    // first 4. Canonical emits as INT32 array (ArrayI32) — checked
    // against `Qwen-Qwen3-VL-8B-Instruct_canonical_q4_k_m.gguf` dump
    // position 21: `[INT32] | 4 | qwen3vl.rope.dimension_sections =
    // [24, 20, 20, 0]`.
    let mrope_section: Option<Vec<i32>> = config
        .get("rope_scaling")
        .and_then(|rs| rs.get("mrope_section"))
        .and_then(|m| m.as_array())
        .map(|arr| {
            let mut out: Vec<i32> = arr
                .iter()
                .filter_map(|v| v.as_i64().map(|x| x as i32))
                .collect();
            while out.len() < 4 {
                out.push(0);
            }
            out.truncate(4);
            out
        });

    // n_deepstack_layers comes from vision_config which lives at the
    // ORIGINAL config level (sibling to text_config). The caller
    // (cli_driver) has access to the un-unwrapped config and computes
    // this before invoking us. Fall back to the local-config probe
    // (works only on non-multimodal-wrapper variants).
    let n_deepstack = n_deepstack_override.unwrap_or_else(|| count_deepstack_layers(config));

    // Canonical `general.*` prelude — architecture, type, sampling.*,
    // name, version/organization/finetune/basename, size_label,
    // license, base_model.*, tags, languages.
    let mut kv: Vec<(String, MetaValue)> = emit_general_prelude(
        "qwen3vl",
        display_name,
        &id_components,
        None,
        model_card,
        sampling,
    );
    // Canonical Qwen3-VL arch-KV emit order (verified against
    // /opt/hf2q/cache/byte_cmp/Qwen-Qwen3-VL-8B-Instruct_canonical_q4_k_m.gguf
    // dump positions 15-26):
    //   block_count, context_length, embedding_length,
    //   feed_forward_length, attention.head_count,
    //   attention.head_count_kv, rope.dimension_sections,
    //   rope.freq_base, attention.layer_norm_rms_epsilon,
    //   attention.key_length, attention.value_length,
    //   n_deepstack_layers
    kv.push(("qwen3vl.block_count".into(), MetaValue::U32(n_layers)));
    kv.push(("qwen3vl.context_length".into(), MetaValue::U32(ctx_len)));
    kv.push((
        "qwen3vl.embedding_length".into(),
        MetaValue::U32(hidden_size),
    ));
    kv.push((
        "qwen3vl.feed_forward_length".into(),
        MetaValue::U32(ffn_len),
    ));
    kv.push((
        "qwen3vl.attention.head_count".into(),
        MetaValue::U32(n_head),
    ));
    kv.push((
        "qwen3vl.attention.head_count_kv".into(),
        MetaValue::U32(n_head_kv),
    ));
    if let Some(sections) = mrope_section {
        kv.push((
            "qwen3vl.rope.dimension_sections".into(),
            MetaValue::ArrayI32(sections),
        ));
    }
    kv.push(("qwen3vl.rope.freq_base".into(), MetaValue::F32(rope_theta)));
    kv.push((
        "qwen3vl.attention.layer_norm_rms_epsilon".into(),
        MetaValue::F32(rms_eps),
    ));
    if let Some(hd) = head_dim {
        kv.push(("qwen3vl.attention.key_length".into(), MetaValue::U32(hd)));
        kv.push(("qwen3vl.attention.value_length".into(), MetaValue::U32(hd)));
    }
    kv.push((
        "qwen3vl.n_deepstack_layers".into(),
        MetaValue::U32(n_deepstack),
    ));
    kv.extend(emit_general_postlude(file_type));
    kv
}

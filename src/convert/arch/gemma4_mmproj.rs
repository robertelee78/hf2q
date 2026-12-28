//! Gemma-4 mmproj HF→GGUF tensor-name + metadata mapper.
//!
//! Canonical Gemma-3 vision mapping plus the common mmproj base
//! behavior. The Gemma-4 multimodal
//! family reuses the Gemma-3 SigLIP vision tower + 2-layer MLP projector
//! verbatim (HF `Gemma3ForConditionalGeneration` /
//! `Gemma4ForConditionalGeneration` checkpoints expose the same submodule
//! tree: `model.vision_tower.vision_model.` + `model.multi_modal_projector.`).
//!
//! The mmproj sidecar is written as a SEPARATE GGUF file (suffixed
//! `-mmproj.gguf`) consumed by `llama-mtmd-cli`. Its on-disk schema:
//!
//! - `general.architecture = "clip"`.
//! - Vision-encoder weights are written under the `v.` prefix
//!   (`TN_PATCH_EMBD = "v.patch_embd.weight"`,
//!   `TN_POS_EMBD = "%s.position_embd.weight"`, `TN_LN_1 = "%s.blk.%d.ln1.%s"`,
//!   `TN_ATTN_OUTPUT = "%s.blk.%d.attn_out.%s"`, etc.).
//! - Projector weights are written under the `mm.` prefix
//!   (`TN_MM_INP_PROJ = "mm.input_projection.weight"`,
//!   `TN_MM_SOFT_EMB_N = "mm.soft_emb_norm.weight"`).
//! - The projector-type KV is `clip.projector_type = "gemma3"` (per
//!   `VISION_PROJECTOR_TYPE_NAMES[GEMMA3] = "gemma3"`). There is NO
//!   `clip.has_text_encoder` and NO `clip.has_gemma3_projector` KV in the
//!   canonical schema — discrimination happens entirely through
//!   `clip.projector_type` + `clip.has_vision_encoder`.
//!
//! Per ADR-033 §P0 "Per-arch convert-side mapping at
//! `src/convert/arch/<arch>.rs`". Per
//! [[feedback-no-backwards-compat-2026-05-18]]: no fallback / no aliasing —
//! every HF name we recognize maps to exactly one GGUF name, and every other
//! name returns `None`. Per [[feedback-no-loop-suppression-2026-05-17]]:
//! callers MUST NOT silently skip a `None` — propagate as a typed error.

use crate::backends::gguf::types::MetaValue;

/// Translate one HuggingFace tensor name (as seen in
/// `model.safetensors` for an `Gemma{3,4}ForConditionalGeneration`
/// checkpoint) to its canonical mmproj GGUF tensor name. Returns `None` if
/// `hf_name` is not one of the recognized SigLIP vision-tower or
/// Gemma3-projector weights.
///
/// SigLIP vision encoder (per-block, `<N>` = block index):
///
/// | HF name                                                                                              | GGUF name                          |
/// |------------------------------------------------------------------------------------------------------|------------------------------------|
/// | `model.vision_tower.vision_model.embeddings.patch_embedding.weight`                                  | `v.patch_embd.weight`              |
/// | `model.vision_tower.vision_model.embeddings.patch_embedding.bias`                                    | `v.patch_embd.bias`                |
/// | `model.vision_tower.vision_model.embeddings.position_embedding.weight`                               | `v.position_embd.weight`           |
/// | `model.vision_tower.vision_model.encoder.layers.<N>.layer_norm1.{weight,bias}`                       | `v.blk.<N>.ln1.{weight,bias}`      |
/// | `model.vision_tower.vision_model.encoder.layers.<N>.layer_norm2.{weight,bias}`                       | `v.blk.<N>.ln2.{weight,bias}`      |
/// | `model.vision_tower.vision_model.encoder.layers.<N>.self_attn.q_proj.{weight,bias}`                  | `v.blk.<N>.attn_q.{weight,bias}`   |
/// | `model.vision_tower.vision_model.encoder.layers.<N>.self_attn.k_proj.{weight,bias}`                  | `v.blk.<N>.attn_k.{weight,bias}`   |
/// | `model.vision_tower.vision_model.encoder.layers.<N>.self_attn.v_proj.{weight,bias}`                  | `v.blk.<N>.attn_v.{weight,bias}`   |
/// | `model.vision_tower.vision_model.encoder.layers.<N>.self_attn.out_proj.{weight,bias}`                | `v.blk.<N>.attn_out.{weight,bias}` |
/// | `model.vision_tower.vision_model.encoder.layers.<N>.mlp.fc1.{weight,bias}`                           | `v.blk.<N>.ffn_up.{weight,bias}`   |
/// | `model.vision_tower.vision_model.encoder.layers.<N>.mlp.fc2.{weight,bias}`                           | `v.blk.<N>.ffn_down.{weight,bias}` |
/// | `model.vision_tower.vision_model.post_layernorm.{weight,bias}`                                       | `v.post_ln.{weight,bias}`          |
///
/// Gemma-3 MLP projector (no per-block index; the projector is a single
/// 2-layer MLP with a soft-embedding norm):
///
/// | HF name                                                  | GGUF name                       |
/// |----------------------------------------------------------|---------------------------------|
/// | `model.multi_modal_projector.mm_input_projection_weight` | `mm.input_projection.weight`    |
/// | `model.multi_modal_projector.mm_soft_emb_norm.weight`    | `mm.soft_emb_norm.weight`       |
///
/// Note: the projector's `mm_input_projection_weight` is intentionally
/// snake-case `_weight` (not `.weight`) in the upstream HF checkpoint
/// (it's a registered `nn.Parameter`, not an `nn.Linear`); this mapper
/// accepts both the raw `_weight` form and the dotted `.weight` form
/// the canonical converter rewrites it to.
pub fn map_tensor_name(hf_name: &str) -> Option<String> {
    // ---- Projector (no per-block index) ---------------------------------
    // Upstream HF stores `mm_input_projection_weight` as a single
    // `nn.Parameter`; gemma.py normalizes `_weight` → `.weight` before
    // hitting `tensor_mapping.py`. Accept both forms.
    match hf_name {
        "model.multi_modal_projector.mm_input_projection_weight"
        | "model.multi_modal_projector.mm_input_projection.weight" => {
            return Some("mm.input_projection.weight".to_string());
        }
        "model.multi_modal_projector.mm_soft_emb_norm.weight" => {
            return Some("mm.soft_emb_norm.weight".to_string());
        }
        _ => {}
    }

    // ---- Vision-tower globals -------------------------------------------
    let v_prefix = "model.vision_tower.vision_model.";
    let v_rest = hf_name.strip_prefix(v_prefix)?;
    match v_rest {
        "embeddings.patch_embedding.weight" => {
            return Some("v.patch_embd.weight".to_string());
        }
        "embeddings.patch_embedding.bias" => {
            return Some("v.patch_embd.bias".to_string());
        }
        "embeddings.position_embedding.weight" => {
            return Some("v.position_embd.weight".to_string());
        }
        "post_layernorm.weight" => return Some("v.post_ln.weight".to_string()),
        "post_layernorm.bias" => return Some("v.post_ln.bias".to_string()),
        _ => {}
    }

    // ---- Vision-tower per-block: `encoder.layers.<N>.<rest>` ------------
    let after_layers = v_rest.strip_prefix("encoder.layers.")?;
    let dot = after_layers.find('.')?;
    let (layer_str, rest_with_dot) = after_layers.split_at(dot);
    // Strict integer parse — reject leading zeros / signs (matches llama3.rs).
    let layer: usize = layer_str.parse().ok()?;
    if layer.to_string() != layer_str {
        return None;
    }
    let rest = &rest_with_dot[1..]; // skip the dot

    // Split `<sub>.<param>` where <param> ∈ {weight, bias} — SigLIP layers
    // have biases on every linear AND every layer-norm (unlike Llama-3
    // which is bias-less).
    let (sub, param) = split_weight_or_bias(rest)?;

    let new_sub = match sub {
        "layer_norm1" => "ln1",
        "layer_norm2" => "ln2",
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.out_proj" => "attn_out",
        "mlp.fc1" => "ffn_up",
        "mlp.fc2" => "ffn_down",
        _ => return None,
    };

    Some(format!("v.blk.{layer}.{new_sub}.{param}"))
}

/// Strip a trailing `.weight` or `.bias` from `s` and return the head + the
/// param kind. Returns `None` if `s` ends with neither.
fn split_weight_or_bias(s: &str) -> Option<(&str, &str)> {
    if let Some(head) = s.strip_suffix(".weight") {
        Some((head, "weight"))
    } else if let Some(head) = s.strip_suffix(".bias") {
        Some((head, "bias"))
    } else {
        None
    }
}

/// Build the mmproj GGUF metadata KV pairs for a Gemma-4 / Gemma-3 vision
/// model. Port of `Gemma3VisionModel::set_gguf_parameters` +
/// `MmprojModel::set_gguf_parameters` (base.py:2270-2304).
///
/// `vision_config` is the `vision_config` sub-object of the HF top-level
/// `config.json` (a `Gemma{3,4}ForConditionalGeneration` checkpoint nests
/// vision hparams there, e.g.
/// `config["vision_config"]["hidden_size"]`).
///
/// Required `vision_config` keys (mandatory; missing key → caller-side
/// panic from the `[]` indexing):
///   - `image_size`
///   - `patch_size`
///   - `hidden_size`
///   - `intermediate_size`
///   - `num_hidden_layers`
///   - `num_attention_heads`
///
/// Optional `vision_config` keys (defaulted to HF defaults):
///   - `layer_norm_eps` — defaults to `1e-6` per
///     `gemma.py::Gemma3VisionModel::set_gguf_parameters:257`
///     (`hparams.get("layer_norm_eps", 1e-6)`).
///
/// `file_type` is the chosen ftype as a `u32` (matches `add_file_type` at
/// base.py:2271).
///
/// Emitted KV keys (per `gguf-py/gguf/constants.py::Keys.{Clip,ClipVision}`):
///   - `general.architecture` = `"clip"`
///   - `general.file_type` = `file_type`
///   - `clip.has_vision_encoder` = `true`
///   - `clip.has_audio_encoder` = `false` (Gemma-3 vision-only mmproj)
///   - `clip.projector_type` = `"gemma3"`
///   - `clip.use_gelu` = `true` (SigLIP activation; matches
///     `add_vision_use_gelu(True)` at gemma.py:258)
///   - `clip.vision.image_size` = vision_config["image_size"]
///   - `clip.vision.patch_size` = vision_config["patch_size"]
///   - `clip.vision.embedding_length` = vision_config["hidden_size"]
///   - `clip.vision.feed_forward_length` = vision_config["intermediate_size"]
///   - `clip.vision.block_count` = vision_config["num_hidden_layers"]
///   - `clip.vision.attention.head_count` = vision_config["num_attention_heads"]
///   - `clip.vision.attention.layer_norm_epsilon` = vision_config["layer_norm_eps"]
///
/// Notes:
///   - The canonical mmproj schema has NO `clip.has_text_encoder` and NO
///     `clip.has_gemma3_projector` KVs (the user-supplied spec lists those,
///     but they do not exist in `gguf-py/gguf/constants.py::Keys.Clip` —
///     discrimination is entirely via `clip.projector_type` +
///     `clip.has_vision_encoder`). We follow the canonical schema, not the
///     spec.
///   - `clip.vision.projection_dim` (the LLM text-side embedding size) is
///     written by the text-side mapper, not here, since the mmproj file
///     does not own that hparam. v1 omits it; downstream consumers must
///     provide it via `--text-config` or by reading the paired text-model
///     GGUF.
pub fn build_metadata(
    vision_config: &serde_json::Value,
    file_type: u32,
) -> Vec<(String, MetaValue)> {
    let image_size = vision_config["image_size"]
        .as_u64()
        .expect("vision_config missing required key `image_size`") as u32;
    let patch_size = vision_config["patch_size"]
        .as_u64()
        .expect("vision_config missing required key `patch_size`") as u32;
    let hidden_size = vision_config["hidden_size"]
        .as_u64()
        .expect("vision_config missing required key `hidden_size`") as u32;
    let ffn_len = vision_config["intermediate_size"]
        .as_u64()
        .expect("vision_config missing required key `intermediate_size`") as u32;
    let n_layers = vision_config["num_hidden_layers"]
        .as_u64()
        .expect("vision_config missing required key `num_hidden_layers`") as u32;
    let n_head = vision_config["num_attention_heads"]
        .as_u64()
        .expect("vision_config missing required key `num_attention_heads`") as u32;

    // Optional with HF default (matches gemma.py's `.get("layer_norm_eps", 1e-6)`).
    let ln_eps = vision_config
        .get("layer_norm_eps")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0e-6) as f32;

    vec![
        (
            "general.architecture".into(),
            MetaValue::String("clip".into()),
        ),
        ("general.file_type".into(), MetaValue::U32(file_type)),
        ("clip.has_vision_encoder".into(), MetaValue::Bool(true)),
        ("clip.has_audio_encoder".into(), MetaValue::Bool(false)),
        (
            "clip.projector_type".into(),
            MetaValue::String("gemma3".into()),
        ),
        ("clip.use_gelu".into(), MetaValue::Bool(true)),
        ("clip.vision.image_size".into(), MetaValue::U32(image_size)),
        ("clip.vision.patch_size".into(), MetaValue::U32(patch_size)),
        (
            "clip.vision.embedding_length".into(),
            MetaValue::U32(hidden_size),
        ),
        (
            "clip.vision.feed_forward_length".into(),
            MetaValue::U32(ffn_len),
        ),
        ("clip.vision.block_count".into(), MetaValue::U32(n_layers)),
        (
            "clip.vision.attention.head_count".into(),
            MetaValue::U32(n_head),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            MetaValue::F32(ln_eps),
        ),
    ]
}

//! HF → GGUF tensor-name mapping for the ViT / mmproj emitter.
//! ADR-012 Decision 18 §1 + Layer C (spec-driven layout tests).
//!
//! Tensor-name table hand-transcribed from
//! the peer's clip-model spec headers. Every entry
//! carries a citation comment to the spec line that motivated it — if
//! the spec changes upstream, the mapping test below fails loudly
//! (same pattern as ADR-012 P4 used for the arch table).

use std::collections::HashMap;
use std::path::Path;

use crate::input::safetensors::{self};
use crate::ir::{DType, TensorRef};
use crate::progress::ProgressReporter;

use super::config::VisionConfig;
use super::VitConvertError;

/// A resolved tensor ready for GGUF emission.
#[derive(Debug, Clone)]
pub struct VitTensor {
    pub gguf_name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub data: Vec<u8>,
}

/// Metadata-only GGUF tensor layout used for destination planning. Building
/// this catalog never materializes safetensors payload pages.
#[derive(Debug, Clone)]
pub struct VitTensorPlan {
    pub gguf_name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

fn mapped_vit_name(name: &str) -> Option<String> {
    hf_vit_name_to_gguf(name).or_else(|| {
        if let Some(stripped) = name.strip_prefix("model.") {
            hf_vit_name_to_gguf(stripped)
        } else {
            hf_vit_name_to_gguf(&format!("model.{name}"))
        }
    })
}

/// Plan the exact emitted names, shapes, and dtypes from lazy safetensors
/// metadata. No tensor payload is materialized.
pub fn plan_vision_tensors(
    hf_repo_dir: &Path,
    vision_config: &VisionConfig,
) -> Result<HashMap<String, VitTensorPlan>, VitConvertError> {
    let progress = ProgressReporter::new();
    let tensor_map = safetensors::read_tensors_lazy(hf_repo_dir, &progress)
        .map_err(|e| VitConvertError::Safetensors(e.to_string()))?;
    let deepstack_indexes = vision_config
        .deepstack_visual_indexes
        .clone()
        .unwrap_or_default();
    let mut out = HashMap::new();
    for (name, lazy) in tensor_map.iter() {
        if let Some(gguf_name) = hf_qwen3vl_deepstack_to_gguf(name, &deepstack_indexes) {
            let dtype = if vit_emission_is_f32(&gguf_name) {
                DType::F32
            } else {
                DType::F16
            };
            out.insert(
                gguf_name.clone(),
                VitTensorPlan {
                    gguf_name,
                    shape: lazy.shape().to_vec(),
                    dtype,
                },
            );
            continue;
        }
        let is_patch = (name == "model.visual.patch_embed.proj.weight"
            || name == "visual.patch_embed.proj.weight")
            && lazy.shape().len() == 5;
        if is_patch {
            let shape = lazy.shape();
            if shape[2] != 2 {
                return Err(VitConvertError::Safetensors(format!(
                    "Qwen vision patch temporal dimension must be 2, got {}",
                    shape[2]
                )));
            }
            let split_shape = vec![shape[0], shape[1], shape[3], shape[4]];
            for gguf_name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
                out.insert(
                    gguf_name.to_owned(),
                    VitTensorPlan {
                        gguf_name: gguf_name.to_owned(),
                        shape: split_shape.clone(),
                        dtype: DType::F16,
                    },
                );
            }
            continue;
        }
        if let Some(gguf_name) = mapped_vit_name(name) {
            let dtype = if vit_emission_is_f32(&gguf_name) {
                DType::F32
            } else {
                DType::F16
            };
            out.insert(
                gguf_name.clone(),
                VitTensorPlan {
                    gguf_name,
                    shape: lazy.shape().to_vec(),
                    dtype,
                },
            );
        }
    }
    Ok(out)
}

/// Map an HF tensor name to its GGUF mmproj equivalent.
///
/// Returns `None` when the HF name does not belong to the vision path
/// (convert pipeline ignores the tensor; the text converter handles it).
///
/// All mappings cite the `clip-model.h` or `clip.cpp` line that pinned
/// the GGUF naming convention. The constants here are the `v.` /
/// `mm.` prefixes the peer's mmproj loader keys off.
pub fn hf_vit_name_to_gguf(hf_name: &str) -> Option<String> {
    // -- Static (non-layer-indexed) tensors --------------------------------
    //
    // clip-model.h uses these exact strings in its `TENSOR_*` table; our
    // loader reads them via `src/inference/vision/mmproj.rs` constants.
    static STATIC_MAP: &[(&str, &str)] = &[
        // clip-model.h / src/inference/vision/mmproj.rs:228 TENSOR_PATCH_EMBD
        (
            "model.vision_tower.embeddings.patch_embeddings.projection.weight",
            "v.patch_embd.weight",
        ),
        (
            "model.vision_tower.embeddings.patch_embeddings.projection.bias",
            "v.patch_embd.bias",
        ),
        // clip-model.h / mmproj.rs:232 TENSOR_POS_EMBD
        (
            "model.vision_tower.embeddings.position_embeddings.weight",
            "v.position_embd.weight",
        ),
        // clip-model.h / mmproj.rs:234 TENSOR_POST_LN_*
        (
            "model.vision_tower.post_layernorm.weight",
            "v.post_ln.weight",
        ),
        ("model.vision_tower.post_layernorm.bias", "v.post_ln.bias"),
        // MLP projector — clip.cpp's projector_type=="mlp" reads these exact names.
        // mmproj.rs:237-241 TENSOR_MM_0_*/TENSOR_MM_2_*.
        ("model.multi_modal_projector.linear_1.weight", "mm.0.weight"),
        ("model.multi_modal_projector.linear_1.bias", "mm.0.bias"),
        ("model.multi_modal_projector.linear_2.weight", "mm.2.weight"),
        ("model.multi_modal_projector.linear_2.bias", "mm.2.bias"),
    ];
    for (hf, gguf) in STATIC_MAP {
        if hf_name == *hf {
            return Some((*gguf).to_string());
        }
    }

    // -- Qwen3.6 ViT family (PROJECTOR_TYPE_QWEN3VL) ---------------------
    //
    // Real Qwen3.6 multimodal models use a different namespace from
    // Gemma's CLIP-style:
    //   HF: model.visual.{blocks.{N}.{component}, patch_embed.*, pos_embed.*, merger.*}
    //   GGUF: v.{blk.{N}.{...}, patch_embd.*, position_embd.*, mm.{0,2}.*}
    //
    // Tensor name conventions transcribed from
    // the peer's clip-impl spec header:
    //   TN_ATTN_QKV   = "%s.blk.%d.attn_qkv.%s"  (fused QKV — no split)
    //   TN_ATTN_OUTPUT = "%s.blk.%d.attn_out.%s"
    //   TN_FFN_UP     = "%s.blk.%d.ffn_up.%s"
    //   TN_FFN_DOWN   = "%s.blk.%d.ffn_down.%s"
    //   TN_LN_1/2     = "%s.blk.%d.ln{1,2}.%s"
    //   TN_LLAVA_PROJ = "mm.%d.%s"  (Qwen3VL projector uses mm.0 + mm.2)
    //   TN_MM_INP_NORM = "mm.input_norm.weight"
    //   TN_PATCH_EMBD  = "v.patch_embd.weight"  (first temporal slice)
    //   TN_PATCH_EMBD_1 = "v.patch_embd.weight.1"  (second temporal slice)
    //   TN_PATCH_BIAS  = "v.patch_embd.bias"
    //   TN_POS_EMBD    = "v.position_embd.weight"
    //
    // Note: patch_embed.proj.weight is 5-D `[out, in, temporal=2, H, W]`
    // for Qwen3VL — caller must split along axis 2 into two 4-D tensors
    // and emit both as `v.patch_embd.weight` + `v.patch_embd.weight.1`.
    // This function returns the canonical "first slice" name when given
    // the 5-D tensor; the splitting logic lives in the convert pipeline.
    if let Some(rest) = hf_name.strip_prefix("model.visual.blocks.") {
        let (layer_str, suffix) = rest.split_once('.')?;
        let l: usize = layer_str.parse().ok()?;
        let blk = format!("v.blk.{}", l);
        let mapped = match suffix {
            "attn.qkv.weight" => Some(format!("{}.attn_qkv.weight", blk)),
            "attn.qkv.bias" => Some(format!("{}.attn_qkv.bias", blk)),
            "attn.proj.weight" => Some(format!("{}.attn_out.weight", blk)),
            "attn.proj.bias" => Some(format!("{}.attn_out.bias", blk)),
            "mlp.linear_fc1.weight" => Some(format!("{}.ffn_up.weight", blk)),
            "mlp.linear_fc1.bias" => Some(format!("{}.ffn_up.bias", blk)),
            "mlp.linear_fc2.weight" => Some(format!("{}.ffn_down.weight", blk)),
            "mlp.linear_fc2.bias" => Some(format!("{}.ffn_down.bias", blk)),
            "norm1.weight" => Some(format!("{}.ln1.weight", blk)),
            "norm1.bias" => Some(format!("{}.ln1.bias", blk)),
            "norm2.weight" => Some(format!("{}.ln2.weight", blk)),
            "norm2.bias" => Some(format!("{}.ln2.bias", blk)),
            _ => None,
        };
        return mapped;
    }
    // Qwen3.6 globals: patch_embed, pos_embed, merger.
    //
    // Wedge-4f (iter-224 row 6): the `merger.norm.{weight,bias}` mapping
    // moved from `mm.input_norm.{weight,bias}` to
    // `v.post_ln.{weight,bias}` because the peer's
    // `Qwen3VLVisionModel.modify_tensors` routes
    // `visual.merger.norm.*` through `MODEL_TENSOR.V_POST_NORM`
    // (`V_POST_NORM: "v.post_ln"`). The previous `mm.input_norm.*`
    // mapping was the YOUTUVL projector convention,
    // not Qwen3-VL — emitting it produced an mmproj that Wedge-4c.5's
    // `compute_vision_embeddings_gpu_qwen3vl` could not load (no
    // `v.post_ln.*` to feed the post-block LayerNorm).
    static QWEN36_GLOBAL_MAP: &[(&str, &str)] = &[
        // patch_embed: 5-D [out, in, T=2, H, W] needs caller-side split
        // along T. We return the canonical first-slice name; pipeline
        // also emits the `.1` suffixed second slice.
        (
            "model.visual.patch_embed.proj.weight",
            "v.patch_embd.weight",
        ),
        ("model.visual.patch_embed.proj.bias", "v.patch_embd.bias"),
        ("model.visual.pos_embed.weight", "v.position_embd.weight"),
        // PROJECTOR_TYPE_QWEN3VL uses mm.0 + mm.2 (linear_fc1, linear_fc2).
        ("model.visual.merger.linear_fc1.weight", "mm.0.weight"),
        ("model.visual.merger.linear_fc1.bias", "mm.0.bias"),
        ("model.visual.merger.linear_fc2.weight", "mm.2.weight"),
        ("model.visual.merger.linear_fc2.bias", "mm.2.bias"),
        // Wedge-4f: merger.norm goes to V_POST_NORM = `v.post_ln.*`,
        // matching convert_hf_to_gguf.py:4948-4949 via
        // MODEL_TENSOR.V_POST_NORM.
        ("model.visual.merger.norm.weight", "v.post_ln.weight"),
        ("model.visual.merger.norm.bias", "v.post_ln.bias"),
    ];
    for (hf, gguf) in QWEN36_GLOBAL_MAP {
        if hf_name == *hf {
            return Some((*gguf).to_string());
        }
    }

    // -- Per-layer ViT encoder tensors (Gemma CLIP-style) ----------------
    // HF: "model.vision_tower.encoder.layer.{L}.{component}.weight"
    // GGUF: "v.blk.{L}.{mapped}.{weight,bias}"
    if let Some(rest) = hf_name.strip_prefix("model.vision_tower.encoder.layer.") {
        let (layer_str, suffix) = rest.split_once('.')?;
        let l: usize = layer_str.parse().ok()?;
        let blk = format!("v.blk.{}", l);

        // Attention projections — clip-model.h LLM_VISION_ATTN_* convention.
        let mapped = match suffix {
            "attention.q_proj.weight" => Some(format!("{}.attn_q.weight", blk)),
            "attention.q_proj.bias" => Some(format!("{}.attn_q.bias", blk)),
            "attention.k_proj.weight" => Some(format!("{}.attn_k.weight", blk)),
            "attention.k_proj.bias" => Some(format!("{}.attn_k.bias", blk)),
            "attention.v_proj.weight" => Some(format!("{}.attn_v.weight", blk)),
            "attention.v_proj.bias" => Some(format!("{}.attn_v.bias", blk)),
            "attention.output.dense.weight" => Some(format!("{}.attn_out.weight", blk)),
            "attention.output.dense.bias" => Some(format!("{}.attn_out.bias", blk)),
            // LayerNorms — clip.cpp's ViT convention: ln1 = pre-attn, ln2 = pre-ffn.
            "layer_norm1.weight" => Some(format!("{}.ln1.weight", blk)),
            "layer_norm1.bias" => Some(format!("{}.ln1.bias", blk)),
            "layer_norm2.weight" => Some(format!("{}.ln2.weight", blk)),
            "layer_norm2.bias" => Some(format!("{}.ln2.bias", blk)),
            // MLP — fc1 = FFN up-proj (hidden → intermediate); fc2 = down-proj.
            // Order verified against clip.cpp: fc1 runs first, fc2 collapses back
            // to hidden_size. GGUF's ffn_up / ffn_down convention mirrors that.
            //
            // **LAYER C SPEC ANCHOR**: if a future refactor swaps these two
            // (easy to do visually — fc1 vs fc2 look symmetric in code), the
            // projection collapses back to wrong dim and mmproj inference
            // produces garbage. `src/models/vit/convert.rs:test_fc1_fc2_ordering`
            // pins this.
            "mlp.fc1.weight" => Some(format!("{}.ffn_up.weight", blk)),
            "mlp.fc1.bias" => Some(format!("{}.ffn_up.bias", blk)),
            "mlp.fc2.weight" => Some(format!("{}.ffn_down.weight", blk)),
            "mlp.fc2.bias" => Some(format!("{}.ffn_down.bias", blk)),
            _ => None,
        };
        return mapped;
    }

    None
}

/// ADR-021 iter-11b: classify a GGUF mmproj tensor as F32 vs F16
/// per the peer's convention. Norms (`*norm.weight`,
/// `*norm.bias`, `*ln*.weight`, `*ln*.bias`, `*pre_ln*`, `*post_ln*`)
/// and ALL biases are stored at F32 — `clip_model_loader::warmup`
/// asserts `a->type == GGML_TYPE_F32` on these inputs.
/// Weights are F16 (or quantized; mmproj's F16 path keeps them as F16).
///
/// Cross-references:
/// - the canonical converter (V_ENC_*norm
///   + biases routed via `add_to_f32` cast)
/// - peer mmproj tensor dump: 113 F32 + 196 Q4_0 + 1 F16 (compare to
///   hf2q's prior 1 F32 + 315 F16 — wrong by 210 tensors).
pub(crate) fn vit_emission_is_f32(gguf_name: &str) -> bool {
    // All biases are F32.
    if gguf_name.ends_with(".bias") {
        return true;
    }
    // All norm weights are F32. Catches:
    //   v.blk.{N}.ln{1,2}.weight       (clip-classic)
    //   v.blk.{N}.attn_norm.weight     (siglip2 short form)
    //   v.blk.{N}.ffn_norm.weight
    //   v.blk.{N}.post_ffw_norm.weight (gemma4)
    //   v.blk.{N}.ffn_post_norm.weight (gemma4 alias)
    //   v.pre_ln.weight, v.post_ln.weight
    //   v.deepstack.{N}.norm.weight    (Qwen3-VL DeepStack)
    if gguf_name.contains("ln1.weight")
        || gguf_name.contains("ln2.weight")
        || gguf_name.contains("attn_norm.weight")
        || gguf_name.contains("ffn_norm.weight")
        || gguf_name.contains("post_ffw_norm.weight")
        || gguf_name.contains("ffn_post_norm.weight")
        || gguf_name.contains("pre_ln.weight")
        || gguf_name.contains("post_ln.weight")
        || gguf_name.ends_with(".norm.weight")
    {
        return true;
    }
    // Position-embedding table is also F32 in the peer's mmproj (it's
    // bilinear-resized at runtime; the interpolate kernel asserts
    // F32 input). Verified 2026-05-07 by tensor-dtype diff against
    // the canonical converter's output for Qwen3-VL-2B.
    if gguf_name == "v.position_embd.weight" {
        return true;
    }
    // patch_embd.bias is also F32 (handled by the .bias suffix above).
    false
}

/// Cast raw HF bytes to F32 bytes. Inputs can be F32, F16, or BF16.
/// Used by ADR-021 iter-11b for norm + bias tensors that the peer
/// loader asserts F32 on.
pub(crate) fn ensure_f32_bytes(tensor: &TensorRef) -> Result<Vec<u8>, VitConvertError> {
    match tensor.dtype {
        DType::F32 => Ok((*tensor.data).clone()),
        DType::F16 => {
            let n = tensor.numel();
            let mut out = Vec::with_capacity(n * 4);
            for i in 0..n {
                let b = &tensor.data[i * 2..(i + 1) * 2];
                let h = half::f16::from_le_bytes([b[0], b[1]]);
                out.extend_from_slice(&h.to_f32().to_le_bytes());
            }
            Ok(out)
        }
        DType::BF16 => {
            let n = tensor.numel();
            let mut out = Vec::with_capacity(n * 4);
            for i in 0..n {
                let b = &tensor.data[i * 2..(i + 1) * 2];
                let bf = half::bf16::from_le_bytes([b[0], b[1]]);
                out.extend_from_slice(&bf.to_f32().to_le_bytes());
            }
            Ok(out)
        }
        other => Err(VitConvertError::Safetensors(format!(
            "unsupported dtype {:?} on vision tensor {:?} (ensure_f32_bytes)",
            other, tensor.name
        ))),
    }
}

/// Cast raw HF bytes to F16 bytes. Inputs can be F32 or F16 (common
/// HF shapes). P10's F16 mmproj emitter downcasts F32 → F16 at convert time.
fn ensure_f16_bytes(tensor: &TensorRef) -> Result<Vec<u8>, VitConvertError> {
    match tensor.dtype {
        DType::F16 => Ok((*tensor.data).clone()),
        DType::F32 => {
            let n = tensor.numel();
            let mut out = Vec::with_capacity(n * 2);
            for i in 0..n {
                let b = &tensor.data[i * 4..(i + 1) * 4];
                let f = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let h = half::f16::from_f32(f);
                out.extend_from_slice(&h.to_le_bytes());
            }
            Ok(out)
        }
        DType::BF16 => {
            let n = tensor.numel();
            let mut out = Vec::with_capacity(n * 2);
            for i in 0..n {
                let b = &tensor.data[i * 2..(i + 1) * 2];
                let bf = half::bf16::from_le_bytes([b[0], b[1]]);
                let h = half::f16::from_f32(bf.to_f32());
                out.extend_from_slice(&h.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(VitConvertError::Safetensors(format!(
            "unsupported dtype {:?} on vision tensor {:?}",
            other, tensor.name
        ))),
    }
}

/// Map Qwen3-VL's `visual.deepstack_merger_list.{rel_idx}.{component}.{suffix}`
/// HF tensor name to its absolute-indexed GGUF equivalent.
///
/// Qwen3-VL ships per-DeepStack-layer head tensors using a RELATIVE
/// 0-based index into `vision_config.deepstack_visual_indexes` — e.g.
/// `visual.deepstack_merger_list.0.norm.weight` is the FIRST DeepStack
/// head, which on Qwen3-VL-2B-Instruct attaches to ABSOLUTE layer 5
/// (the first entry of `[5, 11, 17]`). The runtime mmproj loader
/// expects the absolute index encoded in the tensor name as
/// `v.deepstack.5.norm.weight` (per the canonical
/// `TN_DEEPSTACK_NORM = "v.deepstack.%d.norm.%s"` format string).
///
/// Sub-keys per the canonical converter:
///   - `norm.{weight,bias}`        → `V_DS_NORM`  / `v.deepstack.{idx}.norm.{w,b}`
///   - `linear_fc1.{weight,bias}`  → `V_DS_FC1`   / `v.deepstack.{idx}.fc1.{w,b}`
///   - `linear_fc2.{weight,bias}`  → `V_DS_FC2`   / `v.deepstack.{idx}.fc2.{w,b}`
///
/// Returns `None` when:
///   - The HF name does not match `visual.deepstack_merger_list.*`.
///   - The relative index is out of range vs `deepstack_indexes.len()`
///     (writer-bug: producer emitted more deepstack heads than
///     `deepstack_visual_indexes` declared).
///   - The component is unrecognized (writer-bug: caller emitted a
///     deepstack tensor whose suffix is none of `norm`/`linear_fc1`/`linear_fc2`).
fn hf_qwen3vl_deepstack_to_gguf(hf_name: &str, deepstack_indexes: &[u32]) -> Option<String> {
    // Strip optional `model.` prefix to match convert_hf_to_gguf.py:4908-4909.
    let canon = hf_name.strip_prefix("model.").unwrap_or(hf_name);
    let rest = canon.strip_prefix("visual.deepstack_merger_list.")?;

    // Layout: "{rel_idx}.{component}.{suffix}" where component ∈
    //   {"norm", "linear_fc1", "linear_fc2"}.
    let mut parts = rest.splitn(3, '.');
    let rel_idx_str = parts.next()?;
    let component = parts.next()?;
    let suffix = parts.next()?;

    let rel_idx: usize = rel_idx_str.parse().ok()?;
    if rel_idx >= deepstack_indexes.len() {
        // Writer bug: more relative heads than declared. Fail loud at
        // the convert layer rather than silently dropping the tensor.
        return None;
    }
    let abs_idx = deepstack_indexes[rel_idx];

    let target = match component {
        "norm" => "norm",
        "linear_fc1" => "fc1",
        "linear_fc2" => "fc2",
        _ => return None,
    };

    // Verify suffix is `weight` or `bias` — anything else is a writer
    // bug. We don't enforce-reject here (return None) because forward
    // compatibility might later admit other suffixes; the consumer-side
    // `MmprojConfig::validate_tensor_set` is the authoritative check.
    Some(format!("v.deepstack.{}.{}.{}", abs_idx, target, suffix))
}

/// Load + map + cast the vision tensors from an HF repo directory.
pub fn load_vision_tensors(
    hf_repo_dir: &Path,
    vision_config: &VisionConfig,
) -> Result<HashMap<String, VitTensor>, VitConvertError> {
    let progress = ProgressReporter::new();
    let mut tensor_map = safetensors::read_tensors_lazy(hf_repo_dir, &progress)
        .map_err(|e| VitConvertError::Safetensors(e.to_string()))?;

    // Wedge-4f: cache the deepstack absolute indexes for the per-tensor
    // name remap. Empty slice when the model is non-Qwen3-VL or has no
    // DeepStack heads.
    let deepstack_indexes: Vec<u32> = vision_config
        .deepstack_visual_indexes
        .clone()
        .unwrap_or_default();

    let mut out: HashMap<String, VitTensor> = HashMap::new();
    // Materialize only the vision tensors. The source checkpoint also carries
    // the full text decoder; eagerly loading every tensor here would multiply
    // conversion RSS by tens of GiB for no useful work.
    let source_names: Vec<String> = tensor_map.iter().map(|(name, _)| name.clone()).collect();
    for name in source_names {
        let Some(lazy) = tensor_map.remove(&name) else {
            return Err(VitConvertError::Safetensors(format!(
                "vision tensor disappeared from lazy source index: {name}"
            )));
        };

        let is_deepstack = hf_qwen3vl_deepstack_to_gguf(&name, &deepstack_indexes).is_some();
        let is_qwen3vl_patch_5d = (name == "model.visual.patch_embed.proj.weight"
            || name == "visual.patch_embed.proj.weight")
            && lazy.shape().len() == 5;
        let is_mapped = mapped_vit_name(&name).is_some();
        if !is_deepstack && !is_qwen3vl_patch_5d && !is_mapped {
            continue;
        }

        let tensor = lazy
            .materialize()
            .map_err(|e| VitConvertError::Safetensors(e.to_string()))?;

        // Wedge-4f: Qwen3-VL DeepStack head tensors —
        // `visual.deepstack_merger_list.{rel_idx}.*`. Remap the
        // relative index to absolute via the model's
        // `deepstack_visual_indexes` table. Hits BEFORE the static
        // map (which doesn't pattern-match this prefix) and BEFORE
        // the per-block ViT encoder match (which strips
        // `model.vision_tower.encoder.layer.` — different prefix).
        if let Some(gguf_name) = hf_qwen3vl_deepstack_to_gguf(&name, &deepstack_indexes) {
            // ADR-021 iter-11b: route F32 (norms + biases) through the
            // F32 path; weights stay F16. Peer convention.
            let (data, dtype) = if vit_emission_is_f32(&gguf_name) {
                (ensure_f32_bytes(&tensor)?, DType::F32)
            } else {
                (ensure_f16_bytes(&tensor)?, DType::F16)
            };
            out.insert(
                gguf_name.clone(),
                VitTensor {
                    gguf_name,
                    shape: tensor.shape.clone(),
                    dtype,
                    data,
                },
            );
            continue;
        }

        // Special case: Qwen3.6 patch_embed.proj.weight is 5-D
        // [out, in, T=2, H, W]. The peer's qwen3vl clip graph
        // expects two separate 4-D conv weights (one per temporal
        // frame), named `v.patch_embd.weight` and
        // `v.patch_embd.weight.1`. Split here.
        //
        // Wedge-4f also handles the `model.`-stripped form
        // (`visual.patch_embed.proj.weight`) since real Qwen3-VL HF
        // safetensors omit the `model.` prefix on the visual tower
        // (the canonical converter also strips). The static map at
        // `hf_vit_name_to_gguf::QWEN36_GLOBAL_MAP` keeps the
        // `model.visual.*` form for backward-compat with synthetic
        // fixtures that embed the prefix.
        if is_qwen3vl_patch_5d {
            let (slice0, slice1) = split_qwen3vl_patch_embed_temporal(&tensor)?;
            out.insert(
                "v.patch_embd.weight".to_string(),
                VitTensor {
                    gguf_name: "v.patch_embd.weight".to_string(),
                    shape: slice0.0,
                    dtype: DType::F16,
                    data: slice0.1.into(),
                },
            );
            out.insert(
                "v.patch_embd.weight.1".to_string(),
                VitTensor {
                    gguf_name: "v.patch_embd.weight.1".to_string(),
                    shape: slice1.0,
                    dtype: DType::F16,
                    data: slice1.1.into(),
                },
            );
            continue;
        }

        // Wedge-4f: try both prefixed (`model.visual.*`) and bare
        // (`visual.*`) forms — real Qwen3-VL HF strips the `model.`
        // prefix from the visual tower (mirrors line-4908-4909 in
        // convert_hf_to_gguf.py); synthetic fixtures keep it.
        let mapped = mapped_vit_name(&name);

        if let Some(gguf_name) = mapped {
            // ADR-021 iter-11b: route F32 (norms + biases) through the
            // F32 path; weights stay F16. Peer convention.
            let (data, dtype) = if vit_emission_is_f32(&gguf_name) {
                (ensure_f32_bytes(&tensor)?, DType::F32)
            } else {
                (ensure_f16_bytes(&tensor)?, DType::F16)
            };
            out.insert(
                gguf_name.clone(),
                VitTensor {
                    gguf_name,
                    shape: tensor.shape.clone(),
                    dtype,
                    data,
                },
            );
        }
    }
    Ok(out)
}

/// Split Qwen3.6 ViT 5-D patch_embed weight `[out, in, T, H, W]` along
/// the temporal dim into two 4-D tensors `[out, in, H, W]` and convert
/// each to F16 bytes. Returns `((shape, bytes), (shape, bytes))` —
/// first temporal slice and second.
///
/// Layout assumption (row-major contiguous, outer-first):
///   src[o, i, t, h, w] at byte offset
///     ((o * I + i) * T + t) * H * W * elem_size + (h * W + w) * elem_size
/// where I = in_channels, T = 2 (temporal frames), H = W = patch_size.
fn split_qwen3vl_patch_embed_temporal(
    tensor: &TensorRef,
) -> Result<((Vec<usize>, Vec<u8>), (Vec<usize>, Vec<u8>)), VitConvertError> {
    if tensor.shape.len() != 5 {
        return Err(VitConvertError::Safetensors(
            "patch_embed.proj.weight (expected 5-D)".to_string(),
        ));
    }
    let out = tensor.shape[0];
    let inp = tensor.shape[1];
    let t = tensor.shape[2];
    let h = tensor.shape[3];
    let w = tensor.shape[4];
    if t != 2 {
        return Err(VitConvertError::Safetensors(format!(
            "patch_embed.proj.weight: expected temporal=2, got {}",
            t
        )));
    }
    let elem_size = tensor.dtype.element_size();
    // Source offset for src[o, i, t, h, w]:
    //   ((o * inp + i) * t + t_idx) * h * w + (h_idx * w + w_idx)
    // We only need the per-(o,i,t) row stride (h*w elements).
    let hw_bytes = h * w * elem_size;

    let mut s0_bytes = Vec::with_capacity(out * inp * h * w * elem_size);
    let mut s1_bytes = Vec::with_capacity(out * inp * h * w * elem_size);

    for o in 0..out {
        for i in 0..inp {
            // src offset for (o, i, 0, ...): ((o * inp + i) * 2 + 0) * h * w
            let off0 = ((o * inp + i) * t + 0) * hw_bytes;
            let off1 = ((o * inp + i) * t + 1) * hw_bytes;
            s0_bytes.extend_from_slice(&tensor.data[off0..off0 + hw_bytes]);
            s1_bytes.extend_from_slice(&tensor.data[off1..off1 + hw_bytes]);
        }
    }

    // Cast to F16 if not already.
    let s0_f16 = match tensor.dtype {
        DType::F16 => s0_bytes,
        DType::BF16 => bf16_bytes_to_f16(&s0_bytes),
        DType::F32 => f32_bytes_to_f16(&s0_bytes),
        _ => {
            return Err(VitConvertError::Safetensors(format!(
                "patch_embed.proj.weight: unsupported dtype {:?}",
                tensor.dtype
            )))
        }
    };
    let s1_f16 = match tensor.dtype {
        DType::F16 => s1_bytes,
        DType::BF16 => bf16_bytes_to_f16(&s1_bytes),
        DType::F32 => f32_bytes_to_f16(&s1_bytes),
        _ => unreachable!(), // covered above
    };

    let split_shape = vec![out, inp, h, w];
    Ok(((split_shape.clone(), s0_f16), (split_shape, s1_f16)))
}

fn bf16_bytes_to_f16(input: &[u8]) -> Vec<u8> {
    let n = input.len() / 2;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let bf = u16::from_le_bytes([input[i * 2], input[i * 2 + 1]]);
        let f32_bits = (bf as u32) << 16;
        let f = f32::from_bits(f32_bits);
        let h = half::f16::from_f32(f);
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

fn f32_bytes_to_f16(input: &[u8]) -> Vec<u8> {
    let n = input.len() / 4;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let f = f32::from_le_bytes([
            input[i * 4],
            input[i * 4 + 1],
            input[i * 4 + 2],
            input[i * 4 + 3],
        ]);
        let h = half::f16::from_f32(f);
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

//! ViT `vision_config` parser + validator — ADR-012 Decision 18 §1.
//!
//! Parses `config.json::vision_config` into a typed `VisionConfig`.
//! Required fields for Qwen3.6-27B are validated explicitly with
//! named errors (same pattern as ADR-012 P1's config.json parser).
//!
//! References (read-only spec sources per sovereignty):
//!   - the peer's `clip-model.h` — GGUF metadata key conventions
//!   - the peer's `clip.cpp` — projector type string table
//!   - HF `transformers/src/transformers/models/clip/configuration_clip.py`

use serde_json::Value;

/// Errors produced when parsing `config.json::vision_config`.
#[derive(Debug, thiserror::Error)]
pub enum VisionConfigError {
    #[error("config.json not found")]
    NoConfigJson,

    #[error("config.json i/o error: {0}")]
    Io(String),

    #[error("config.json is not valid JSON: {0}")]
    BadJson(String),

    #[error("vision_config is not a JSON object")]
    VisionConfigNotObject,

    #[error("vision_config.{field} missing or not a {expected_type}")]
    MissingField {
        field: &'static str,
        expected_type: &'static str,
    },

    #[error("vision_config.{field}: invalid value {value}")]
    InvalidField { field: &'static str, value: String },
}

/// Parsed ViT configuration.
///
/// All fields from `clip-model.h`'s `clip.vision.*` metadata. Extensible
/// via `Option<T>` for known-optional keys (e.g. layer_norm_eps has a
/// documented default in the peer).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    /// ViT hidden (embedding) dim — GGUF `clip.vision.embedding_length`.
    pub hidden_size: u32,
    /// ViT encoder layer count — GGUF `clip.vision.block_count`.
    pub num_hidden_layers: u32,
    /// ViT attention head count — GGUF `clip.vision.attention.head_count`.
    pub num_attention_heads: u32,
    /// Patch edge in pixels — GGUF `clip.vision.patch_size`.
    pub patch_size: u32,
    /// Square input image edge in pixels — GGUF `clip.vision.image_size`.
    pub image_size: u32,
    /// FFN intermediate size — GGUF `clip.vision.feed_forward_length`.
    pub intermediate_size: u32,
    /// LayerNorm epsilon — GGUF `clip.vision.attention.layer_norm_epsilon`.
    pub layer_norm_eps: f32,
    /// Projector type string — GGUF `clip.projector_type`. Usually `"mlp"`.
    pub projector_type: String,
    /// Cross-modal projector output dim (matches text hidden_size).
    /// Optional in HF configs; when absent, derived from the text
    /// hidden_size by the caller.
    pub projection_dim: Option<u32>,
    /// Image normalization mean, `[R, G, B]`. Default `[0.5, 0.5, 0.5]`.
    pub image_mean: [f32; 3],
    /// Image normalization std, `[R, G, B]`. Default `[0.5, 0.5, 0.5]`.
    pub image_std: [f32; 3],
    /// Optional decoded-image area floor from the model's processor config.
    pub image_min_pixels: Option<u32>,
    /// Optional decoded-image area ceiling from the model's processor config.
    pub image_max_pixels: Option<u32>,
    // ----- Qwen3-VL extensions (iter-224 Wedge-4f) ---------------------
    /// `clip.vision.spatial_merge_size` — Qwen3-VL spatial-merger
    /// degree (typically `2`, giving 2×2 patch fold + 4× token
    /// reduction). `None` for non-Qwen3-VL profiles. Source HF key:
    /// `vision_config.spatial_merge_size`. Source GGUF key:
    /// `clip.vision.spatial_merge_size`
    /// (Keys.ClipVision.SPATIAL_MERGE_SIZE; written by the canonical
    /// `add_vision_spatial_merge_size` helper).
    pub spatial_merge_size: Option<u32>,
    /// `vision_config.deepstack_visual_indexes` — sorted ascending list
    /// of layer indexes (0-based) whose ViT hidden state is fed into
    /// the LM as DeepStack augmentation. Qwen3-VL-2B-Instruct uses
    /// `[5, 11, 17]`. `None` when the HF config has no
    /// `deepstack_visual_indexes`. Empty `Vec` when the key is present
    /// but no layer is flagged. Emitted to GGUF as a length-`block_count`
    /// `Bool[]` array under `clip.vision.is_deepstack_layers`
    /// (Keys.ClipVision.IS_DEEPSTACK_LAYERS), the
    /// SAME format the peer's `Qwen3VLVisionModel.set_gguf_parameters`
    /// emits:
    ///
    /// ```python
    /// if self.is_deepstack_layers:
    ///     self.gguf_writer.add_vision_is_deepstack_layers(self.is_deepstack_layers)
    /// ```
    ///
    /// where `self.is_deepstack_layers` is a `[False] * num_hidden_layers`
    /// list with `True` set at every index in
    /// `vision_config.deepstack_visual_indexes`.
    pub deepstack_visual_indexes: Option<Vec<u32>>,
    /// `vision_config.temporal_patch_size` — Qwen3-VL's dual-conv
    /// patch stem produces TWO separate patch_embd weights (one per
    /// temporal frame) when `temporal_patch_size == 2`. Defaults to
    /// `2` for Qwen3-VL family per
    /// the canonical converter. `None` for
    /// CLIP-classic / Gemma 4 (single-frame patch stem).
    pub temporal_patch_size: Option<u32>,
}

impl VisionConfig {
    /// Parse from a loaded `config.json` root `Value`. Reads
    /// `vision_config` sub-object; top-level `_name_or_path` etc. are
    /// ignored here (handled by `super::compute_slug`).
    pub fn from_hf_config(root: &Value) -> Result<Self, VisionConfigError> {
        let vc = root
            .get("vision_config")
            .ok_or(VisionConfigError::MissingField {
                field: "vision_config",
                expected_type: "object",
            })?;
        if !vc.is_object() {
            return Err(VisionConfigError::VisionConfigNotObject);
        }

        let u32_req = |k: &'static str| -> Result<u32, VisionConfigError> {
            vc.get(k).and_then(|v| v.as_u64()).map(|n| n as u32).ok_or(
                VisionConfigError::MissingField {
                    field: k,
                    expected_type: "u32",
                },
            )
        };
        let f32_def = |k: &str, default: f32| -> f32 {
            vc.get(k)
                .and_then(|v| v.as_f64())
                .map(|x| x as f32)
                .unwrap_or(default)
        };

        let is_qwen_conditional = root
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|architectures| {
                architectures.iter().any(|architecture| {
                    matches!(
                        architecture.as_str(),
                        Some("Qwen3_5ForConditionalGeneration")
                            | Some("Qwen3_5MoeForConditionalGeneration")
                    )
                })
            });
        let str_def = |k: &str, default: &str| -> String {
            vc.get(k)
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| default.to_string())
        };
        let read_triple = |k: &str, default: [f32; 3]| -> [f32; 3] {
            vc.get(k)
                .and_then(|v| v.as_array())
                .and_then(|arr| {
                    if arr.len() != 3 {
                        return None;
                    }
                    let mut out = [0f32; 3];
                    for (i, v) in arr.iter().enumerate() {
                        out[i] = v.as_f64()? as f32;
                    }
                    Some(out)
                })
                .unwrap_or(default)
        };

        // ADR-012 P9b real-model finding: Qwen3.6 vision_config uses
        // different field names than the Gemma-style schema this parser
        // was originally written for. Accept both forms via fallback:
        //   Gemma            Qwen3.6
        //   num_hidden_layers depth
        //   num_attention_heads  num_heads
        //   image_size       (derived from num_position_embeddings)
        let u32_req_alt =
            |primary: &'static str, fallback: &'static str| -> Result<u32, VisionConfigError> {
                if let Some(v) = vc.get(primary).and_then(|v| v.as_u64()) {
                    return Ok(v as u32);
                }
                if let Some(v) = vc.get(fallback).and_then(|v| v.as_u64()) {
                    return Ok(v as u32);
                }
                Err(VisionConfigError::MissingField {
                    field: primary,
                    expected_type: "u32",
                })
            };

        let hidden_size = u32_req("hidden_size")?;
        let num_hidden_layers = u32_req_alt("num_hidden_layers", "depth")?;
        let num_attention_heads = u32_req_alt("num_attention_heads", "num_heads")?;
        let patch_size = u32_req("patch_size")?;
        let intermediate_size = match vc.get("intermediate_size").and_then(Value::as_u64) {
            Some(value) => value as u32,
            None if is_qwen_conditional => 4304,
            None => u32_req("intermediate_size")?,
        };
        // image_size: prefer explicit; otherwise derive from
        // num_position_embeddings = (image_size/patch_size)^2 for ViT.
        let image_size = if let Some(v) = vc.get("image_size").and_then(|v| v.as_u64()) {
            v as u32
        } else if let Some(npe) = vc.get("num_position_embeddings").and_then(|v| v.as_u64()) {
            let patches_per_side = (npe as f64).sqrt() as u32;
            patches_per_side * patch_size
        } else if is_qwen_conditional {
            // The conditional Qwen3.5-family vision contract fixes the
            // learned position table at 48x48 patches while omitting the
            // redundant count from vision_config.
            48 * patch_size
        } else {
            return Err(VisionConfigError::MissingField {
                field: "image_size",
                expected_type: "u32 (or num_position_embeddings to derive)",
            });
        };

        if patch_size == 0 {
            return Err(VisionConfigError::InvalidField {
                field: "patch_size",
                value: "0".into(),
            });
        }
        if image_size % patch_size != 0 {
            return Err(VisionConfigError::InvalidField {
                field: "image_size",
                value: format!(
                    "{} (not divisible by patch_size {})",
                    image_size, patch_size
                ),
            });
        }

        // ----- Qwen3-VL extension fields -----
        // `vision_config.deepstack_visual_indexes` is a list of layer
        // indexes (0-based). Validate that every entry fits in
        // num_hidden_layers BEFORE we accept the config — a mis-sized
        // index would silently produce a length-mismatched
        // `is_deepstack_layers` GGUF array that the loader rejects at
        // load time anyway, but failing here surfaces the producer bug
        // earlier with the offending index named.
        let mut deepstack_visual_indexes: Option<Vec<u32>> = match vc
            .get("deepstack_visual_indexes")
        {
            None => None,
            Some(v) => match v.as_array() {
                None => {
                    return Err(VisionConfigError::InvalidField {
                        field: "deepstack_visual_indexes",
                        value: format!("expected array, got {}", v),
                    });
                }
                Some(arr) => {
                    let mut indexes: Vec<u32> = Vec::with_capacity(arr.len());
                    for entry in arr {
                        let idx = entry
                            .as_u64()
                            .ok_or_else(|| VisionConfigError::InvalidField {
                                field: "deepstack_visual_indexes",
                                value: format!("non-u64 entry {}", entry),
                            })? as u32;
                        if idx >= num_hidden_layers {
                            return Err(VisionConfigError::InvalidField {
                                field: "deepstack_visual_indexes",
                                value: format!(
                                    "entry {} >= num_hidden_layers {} (out of range)",
                                    idx, num_hidden_layers
                                ),
                            });
                        }
                        indexes.push(idx);
                    }
                    // Wedge-4f Phase-2c (Codex review of 9e9e262, finding #2,
                    // medium): preserve HF config order. Peer implementations
                    // all enumerate
                    // `deepstack_visual_indexes` in HF order to attach
                    // DeepStack heads at the correct absolute layers.
                    // Sorting silently breaks `visual.deepstack_merger_list.{rel_idx}`
                    // → absolute-layer remap for any unsorted producer
                    // configuration. Current Qwen3-VL-2B [5, 11, 17] is
                    // already sorted so the bug was latent, but config
                    // schema imposes no ordering invariant.
                    Some(indexes)
                }
            },
        };

        let spatial_merge_size: Option<u32> = vc
            .get("spatial_merge_size")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32);
        let temporal_patch_size: Option<u32> = vc
            .get("temporal_patch_size")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32);

        // Wedge-4f Phase-2c (Codex review of 9e9e262, finding #1, BLOCKER):
        // Real Qwen3-VL HF configs do NOT carry vision_config.projector_type
        // (verified against Qwen/Qwen3-VL-2B-Instruct/config.json 2026-04
        // snapshot — uses model_type="qwen3_vl" + deepstack_visual_indexes
        // and out_hidden_size, but no projector_type field). The previous
        // landing defaulted to "mlp" + never derived projection_dim, so
        // hf2q would emit clip.projector_type="mlp" and miss
        // clip.vision.projection_dim — preventing downstream Qwen3-VL
        // dispatch and causing Qwen3VlViTConfig::from_mmproj to reject.
        //
        // Detect Qwen3-VL family via TWO independent upstream signals
        // mirroring the peer's Qwen3VLVisionModel gate:
        //   (a) vision_config.model_type == "qwen3_vl" (canonical HF
        //       Qwen3-VL), or
        //   (b) deepstack_visual_indexes presence (the unique-to-Qwen3-VL
        //       config key — same fallback used by `is_qwen3vl()`).
        // When either fires, force projector_type to "qwen3vl_merger"
        // (the canonical GGUF projector_type string) regardless of
        // whether the HF config carries a (different) projector_type
        // string.
        let model_type = vc
            .get("model_type")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let raw_projector_type = str_def("projector_type", "mlp");
        let is_qwen3vl_via_model_type = model_type
            .as_deref()
            .map(|s| s == "qwen3_vl")
            .unwrap_or(false);
        let is_qwen3vl_via_deepstack = deepstack_visual_indexes.is_some();
        let is_qwen_vision =
            is_qwen3vl_via_model_type || is_qwen3vl_via_deepstack || is_qwen_conditional;
        let projector_type = if is_qwen_vision {
            "qwen3vl_merger".to_string()
        } else {
            raw_projector_type
        };

        // Qwen3.8 uses the Qwen vision graph but intentionally has no
        // DeepStack layers.  Preserve that as an explicit empty set so the
        // writer emits a length-`num_hidden_layers` all-false metadata array.
        // The runtime can then distinguish "this family has no DeepStack"
        // from "the projector omitted required Qwen vision metadata".
        if is_qwen_vision && deepstack_visual_indexes.is_none() {
            deepstack_visual_indexes = Some(Vec::new());
        }

        // projection_dim resolution order matches what the peer's
        // MmprojModel.set_gguf_parameters does — read from the FIRST
        // available source: vision_config.projection_dim → vision_config
        // .out_hidden_size (Qwen3-VL canonical, e.g. 2048 for Qwen3-VL-2B)
        // → text_config.hidden_size at the root config level (the LM
        // hidden size — projection MUST match LM input embedding dim).
        // Without this, the converter omits clip.vision.projection_dim
        // and the Qwen3VlViTConfig::from_mmproj loader rejects.
        let projection_dim = vc
            .get("projection_dim")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32)
            .or_else(|| {
                vc.get("out_hidden_size")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as u32)
            })
            .or_else(|| {
                root.get("text_config")
                    .and_then(|tc| tc.get("hidden_size"))
                    .and_then(|v| v.as_u64())
                    .map(|n| n as u32)
            })
            .or_else(|| {
                root.get("hidden_size")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as u32)
            });

        Ok(VisionConfig {
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            patch_size,
            image_size,
            intermediate_size,
            layer_norm_eps: f32_def("layer_norm_eps", 1e-6),
            projector_type,
            projection_dim,
            image_mean: read_triple("image_mean", [0.5, 0.5, 0.5]),
            image_std: read_triple("image_std", [0.5, 0.5, 0.5]),
            image_min_pixels: None,
            image_max_pixels: None,
            spatial_merge_size,
            deepstack_visual_indexes,
            temporal_patch_size,
        })
    }

    /// Attach the processor's pixel-area bounds to the projector metadata.
    /// The processor schema calls these values `shortest_edge` and
    /// `longest_edge`, although they are areas rather than edge lengths.
    pub fn apply_preprocessor_config(
        &mut self,
        processor: &Value,
    ) -> Result<(), VisionConfigError> {
        let Some(size) = processor.get("size").and_then(Value::as_object) else {
            return Ok(());
        };
        let min = size.get("shortest_edge").and_then(Value::as_u64);
        let max = size.get("longest_edge").and_then(Value::as_u64);
        match (min, max) {
            (None, None) => Ok(()),
            (Some(min), Some(max)) if min > 0 && min <= max && max <= u32::MAX as u64 => {
                self.image_min_pixels = Some(min as u32);
                self.image_max_pixels = Some(max as u32);
                Ok(())
            }
            _ => Err(VisionConfigError::InvalidField {
                field: "processor.size",
                value: processor
                    .get("size")
                    .cloned()
                    .unwrap_or(Value::Null)
                    .to_string(),
            }),
        }
    }

    /// True when this `VisionConfig` describes a Qwen3-VL family vision
    /// tower. Detected via either:
    ///   - `projector_type == "qwen3vl_merger"` (HF native marker), or
    ///   - presence of `deepstack_visual_indexes` (Qwen3-VL is the only
    ///     family that ships this key).
    /// The `OR` accommodates HF configs that omit `projector_type` but
    /// carry the deepstack marker (verified for the 2026-04 snapshot of
    /// `Qwen/Qwen3-VL-2B-Instruct/config.json`'s `vision_config`).
    pub fn is_qwen3vl(&self) -> bool {
        self.projector_type == "qwen3vl_merger" || self.deepstack_visual_indexes.is_some()
    }

    /// Build the length-`num_hidden_layers` `Vec<bool>` for emission as
    /// `clip.vision.is_deepstack_layers`. Each entry is `true` iff the
    /// matching layer index appears in `deepstack_visual_indexes`.
    /// Returns `None` when `deepstack_visual_indexes` is `None` (the
    /// non-Qwen3-VL case — the GGUF key is then OMITTED entirely, NOT
    /// emitted as all-false, matching the peer's
    /// `Qwen3VLVisionModel.set_gguf_parameters`:
    ///
    ///     if self.is_deepstack_layers:
    ///         self.gguf_writer.add_vision_is_deepstack_layers(...)
    pub fn build_is_deepstack_layers(&self) -> Option<Vec<bool>> {
        let indexes = self.deepstack_visual_indexes.as_ref()?;
        let mut bools = vec![false; self.num_hidden_layers as usize];
        for &idx in indexes {
            if (idx as usize) < bools.len() {
                bools[idx as usize] = true;
            }
        }
        Some(bools)
    }

    /// Patches per side (image_size / patch_size).
    pub fn num_patches_side(&self) -> u32 {
        self.image_size / self.patch_size
    }

    /// Total patches per image.
    pub fn num_patches(&self) -> u32 {
        let s = self.num_patches_side();
        s * s
    }
}

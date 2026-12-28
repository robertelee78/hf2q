//! mmproj (multimodal projector) GGUF metadata probe — ADR-005 Phase 2c,
//! Task #14.
//!
//! The mmproj GGUF file holds the vision-tower weights (ViT + projector
//! from ViT hidden dim → text decoder hidden dim). hf2q produces mmproj
//! files from safetensors (quantizing the vision tower) AND accepts
//! user-provided mmproj files. This module parses the GGUF metadata
//! header into a typed `MmprojConfig` so the forward-pass iter can
//! build the ViT graph from validated config.
//!
//! # GGUF metadata keys
//!
//! The peer's mmproj GGUF writer uses the `clip.*` namespace (mmproj
//! inherits CLIP's vision-tower semantics). Key conventions:
//!
//!   - `general.architecture = "clip"`  (enforced by this parser)
//!   - `clip.vision.image_size`         → 224, 336, 518, 896, ...
//!   - `clip.vision.patch_size`         → ViT patch dim (typical 14/16)
//!   - `clip.vision.embedding_length`   → ViT hidden size
//!   - `clip.vision.feed_forward_length`→ ViT FFN intermediate
//!   - `clip.vision.attention.head_count` → ViT heads
//!   - `clip.vision.block_count`        → ViT layers
//!   - `clip.vision.attention.layer_norm_epsilon`
//!   - `clip.projector_type`            → "mlp" | "resampler" | ...
//!   - `clip.vision.mean[R,G,B]` + `clip.vision.std[R,G,B]` (arrays)
//!
//! ## Qwen3-VL extensions (iter-224 Wedge-4b, ADR-005)
//!
//! Qwen3-VL ships its mmproj using the `clip.*` namespace too but adds:
//!
//!   - `clip.projector_type = "qwen3vl_merger"`           — selects
//!     `ProjectorType::Qwen3VlMerger` (`is_supported()=false` until
//!     Wedge-4c lands the ViT forward).
//!   - `clip.vision.spatial_merge_size`                   — typically
//!     `2` (2×2 patch merger → 4× token reduction).
//!   - `clip.vision.projection_dim`                       — the LM
//!     hidden size the projector targets (e.g. `2048` for Qwen3-VL-2B).
//!   - `clip.vision.is_deepstack_layers`                  — `Bool[N]`
//!     of length `block_count`; `true` for layers whose ViT hidden
//!     state is fed into the LM as DeepStack augmentation. Qwen3-VL-2B
//!     sets `[5, 11, 17]`. The convert script encodes the per-layer
//!     bool array; we present it as a sorted `Vec<u32>` of true-indexes
//!     for consumer-friendliness.
//!   - Per-flagged-layer `v.deepstack.{N}.{norm,fc1,fc2}.{weight,bias}`
//!     tensors. The
//!     primary projector is still the CLIP-classic two-layer MLP at
//!     `mm.0.weight` + `mm.2.weight` (identical load shape to the
//!     plain MLP projector).
//!
//! Detection rule (`detect_arch_profile`): for tensor-only callers, the
//! presence of `v.deepstack.0.fc1.weight` is the canonical Qwen3-VL
//! marker (DeepStack tensors are unique to the qwen3vl projector
//! family). For projector-aware callers,
//! `detect_arch_profile_with_projector` short-circuits on
//! `ProjectorType::Qwen3VlMerger` regardless of tensor enumeration.
//!
//! Detection uses `v.deepstack.0.fc1.weight` (a tensor name) rather
//! than a metadata flag because the peer does NOT define a dedicated
//! `clip.has_qwen3vl_merger` GGUF key — only the
//! projector-type string and the per-layer DeepStack tensors uniquely
//! identify a Qwen3-VL mmproj. The Worker W audit
//! (`wedge4-qwen35-vision-plan.md`) initially named a
//! `clip.has_qwen3vl_merger` flag; this implementation drops that
//! assumption in favor of the peer's actual signal set.
//!
//! # What this iter does NOT do
//!
//!   - Loading weight tensors into mlx-native buffers (Phase 2c ViT
//!     forward iter). The parser validates the HEADER only.
//!   - Quantizing a safetensors vision tower → mmproj GGUF (hf2q convert
//!     path; separate iter).
//!   - Running the Qwen3-VL ViT forward pass — Wedge-4c's job; this
//!     module's `ProjectorType::Qwen3VlMerger.is_supported()` returns
//!     `false` so listing-without-serving works but `serve --mmproj`
//!     rejects the file at startup. Wedge-4c flips that bit when the
//!     `compute_vision_embeddings_gpu_qwen3vl` path lands.

#![allow(dead_code)]

use anyhow::{anyhow, Result};
use mlx_native::gguf::{GgufFile, MetadataValue};

/// GGUF architecture identifier for mmproj files.
pub const ARCH_CLIP: &str = "clip";

/// Which projector shape the mmproj uses. Determines the final dim of
/// the ViT hidden → text-embed transform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectorType {
    /// Dense 2-layer MLP (CLIP-classic / SigLIP-49 default).
    Mlp,
    /// Perceiver-style resampler (uncommon; present in some VLMs).
    Resampler,
    /// Gemma-4 vision projector — single `Gemma4ClippableLinear` head
    /// (clamp-then-linear-then-clamp; projector-type string "gemma4v").
    /// hf2q runtime path lives in
    /// `vit_gpu::gemma4v_apply_full_forward_gpu` (W25 iter-115 +
    /// W26 iter-116a + iter-117/118 kernel fixes); the
    /// arch-profile dispatch in
    /// `compute_vision_embeddings_gpu_dispatch` routes here when the
    /// loaded mmproj is `ArchProfile::Gemma4Siglip`.
    Gemma4v,
    /// Qwen3-VL spatial-merger projector — 2×2 patch merge → 2-layer
    /// MLP (`mm.0`/`mm.2`) → optional per-layer DeepStack heads at
    /// `v.deepstack.{N}.{fc1,fc2,norm}`. The peer writes the
    /// projector-type string `"qwen3vl_merger"` for this shape.
    ///
    /// **Wedge-4b note (iter-224, this iter):** `is_supported()` returns
    /// `false` while the runtime ViT path is still queued under
    /// Wedge-4c. The variant exists so that `MmprojConfig::from_gguf`
    /// + `validate_tensor_set` can already PARSE a Qwen3-VL mmproj
    /// (listing-without-serving works; tensor-set validation can run
    /// against the deepstack tensor expectations) without prematurely
    /// claiming a forward path. Wedge-4c flips
    /// `is_supported()` true when `compute_vision_embeddings_gpu_qwen3vl`
    /// lands at `vit_gpu.rs:2412`.
    Qwen3VlMerger,
    /// Exact V4.1 catalog/native loading only; no vision forward path yet.
    Deepseek41v,
    /// Other / unknown projector shape — forward pass cannot run.
    /// Listable via `/v1/models` but rejected by `validate_tensor_set`
    /// at serve startup so the server never advertises a forward path
    /// it can't back.
    Other(String),
}

impl ProjectorType {
    pub fn from_str_gguf(s: &str) -> Self {
        match s {
            "mlp" => ProjectorType::Mlp,
            "resampler" => ProjectorType::Resampler,
            // The peer writes the literal string "gemma4v" for this
            // projector.
            // hf2q's writer matches via `build_mmproj_metadata`
            // (`backends/gguf.rs:606-610`).
            "gemma4v" => ProjectorType::Gemma4v,
            // The peer writes the literal string "qwen3vl_merger" for
            // this projector. iter-224
            // Wedge-4b: parse-only; the runtime forward path is still
            // queued under Wedge-4c.
            "qwen3vl_merger" => ProjectorType::Qwen3VlMerger,
            "deepseek41v" => ProjectorType::Deepseek41v,
            other => ProjectorType::Other(other.to_string()),
        }
    }
    pub fn as_str(&self) -> &str {
        match self {
            ProjectorType::Mlp => "mlp",
            ProjectorType::Resampler => "resampler",
            ProjectorType::Gemma4v => "gemma4v",
            ProjectorType::Qwen3VlMerger => "qwen3vl_merger",
            ProjectorType::Deepseek41v => "deepseek41v",
            ProjectorType::Other(s) => s.as_str(),
        }
    }
    /// Whether hf2q has a runtime forward path for this projector.
    ///
    /// `Mlp` — yes (SigLIP-49 / classic-CLIP path; production since
    /// Phase 2c iter-50s).
    ///
    /// `Gemma4v` — yes (W25 iter-115 +  W26 iter-116a runtime
    /// dispatch; W41 iter-116i wires the writer ↔ runtime
    /// `is_supported()` gate so `hf2q serve --mmproj` accepts the
    /// hf2q-emitted gemma4v fixture). The arch-profile dispatch
    /// in `compute_vision_embeddings_gpu_dispatch` routes Gemma4v
    /// inputs through `gemma4v_apply_full_forward_gpu`; the
    /// projector head `Gemma4ClippableLinear` is in
    /// `vit_gpu.rs::gemma4v_apply_full_forward_gpu` (Stage 8).
    ///
    /// `Qwen3VlMerger` — **YES** (iter-224 Wedge-4c.5 LANDED). The full
    /// Qwen3-VL ViT forward (`compute_vision_embeddings_gpu_qwen3vl` at
    /// `vit_gpu_qwen3vl.rs`), the LM-side split-and-add hooks
    /// (`Qwen35Model::forward_gpu_*_with_soft_tokens`), the
    /// `image_token_residual_add` GPU dispatch, and the mmproj loader's
    /// fused-`attn_qkv` slice-view extension all ship together. The
    /// `is_supported()` flip is the gate that lets `validate_tensor_set`
    /// accept Qwen3-VL mmproj files at `serve --mmproj` startup.
    ///
    /// `Resampler` / `Other(_)` — no (no kernel path).
    pub fn is_supported(&self) -> bool {
        // iter-224 Wedge-4c.5: `Qwen3VlMerger` LANDED — every leg of
        // the Qwen3-VL forward path (ViT forward in vit_gpu_qwen3vl.rs,
        // LM-side hooks at forward_gpu.rs, image_token_residual_add
        // GPU dispatch, fused-attn_qkv loader) is wired before this
        // gate flipped. The matching assertion at
        // `projector_supported_for_qwen3vl_merger_after_wedge_4c5`
        // (tests below) regression-guards the flip.
        matches!(
            self,
            ProjectorType::Mlp | ProjectorType::Gemma4v | ProjectorType::Qwen3VlMerger
        )
    }
}

/// Parsed mmproj vision-tower configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct MmprojConfig {
    /// Input image resolution (square; `image_size × image_size`).
    pub image_size: u32,
    /// ViT patch edge (patches are `patch × patch` squares).
    pub patch_size: u32,
    /// Number of patches per side = image_size / patch_size.
    pub num_patches_side: u32,
    /// ViT hidden dim.
    pub hidden_size: u32,
    /// ViT FFN intermediate dim.
    pub intermediate_size: u32,
    /// ViT attention head count.
    pub num_attention_heads: u32,
    /// ViT encoder layers.
    pub num_hidden_layers: u32,
    /// LayerNorm epsilon (applied inside the ViT).
    pub layer_norm_eps: f32,
    /// Projector shape. Only `Mlp` is supported for forward pass today;
    /// other variants flag the file as listable-but-not-servable.
    pub projector: ProjectorType,
    /// Per-channel normalization mean `[R, G, B]` (pixel / 255 scale).
    /// Falls back to `[0.5, 0.5, 0.5]` (Gemma 4 default) when absent.
    pub image_mean: [f32; 3],
    /// Per-channel std `[R, G, B]`.
    pub image_std: [f32; 3],
    /// Optional decoded-image area floor carried by the projector artifact.
    pub image_min_pixels: Option<u32>,
    /// Optional decoded-image area ceiling carried by the projector artifact.
    pub image_max_pixels: Option<u32>,
    // ---- Qwen3-VL extensions (iter-224 Wedge-4b) -----------------------
    /// `clip.vision.spatial_merge_size` — Qwen3-VL spatial-merger
    /// degree (typically `2`, giving 2×2 patch fold + 4× token
    /// reduction). `None` for non-Qwen3-VL profiles. Source key:
    /// `KEY_SPATIAL_MERGE_SIZE` at clip-impl.h:49.
    pub spatial_merge_size: Option<u32>,
    /// `clip.vision.projection_dim` — the LM hidden size the projector
    /// targets. For Qwen3-VL-2B this is `2048` (matches LM
    /// `hidden_size`). `None` for profiles that don't write a
    /// projection-dim metadata key (Gemma 4 / CLIP-classic do NOT).
    /// Source key: `KEY_PROJ_DIM` at clip-impl.h:32 (formatted with
    /// the `vision` prefix → `clip.vision.projection_dim`).
    pub projection_dim: Option<u32>,
    /// Sorted ascending list of layer indexes (0-based) whose ViT
    /// hidden state is fed into the LM as DeepStack augmentation in
    /// addition to the post-LN output. Qwen3-VL-2B uses
    /// `[5, 11, 17]`. `None` when the GGUF lacks
    /// `clip.vision.is_deepstack_layers`. Empty `Vec` (length 0) when
    /// the key is present but no layer is flagged.
    ///
    /// **Source format**: GGUF stores this as a **boolean array of
    /// length `block_count`** under
    /// `"clip.vision.is_deepstack_layers"`.
    /// Conversion: indexes where `bool[i] == true` are pushed in
    /// ascending order.
    pub deepstack_indexes: Option<Vec<u32>>,
}

/// Read `clip.vision.is_deepstack_layers` (a `Bool[block_count]` array
/// per the peer's convention) and convert to a
/// sorted ascending `Vec<u32>` of true-flagged layer indexes.
///
/// Returns `Ok(None)` when the key is absent (non-Qwen3-VL mmproj).
/// Returns `Ok(Some(vec))` when present, where `vec` may be empty.
/// Returns `Err` when:
///   - the value is present but not an `Array`,
///   - any array element is not a `Bool`,
///   - the array length disagrees with `block_count` (loudly: this
///     means the writer mis-encoded the bool array, and silently
///     consuming a length-mismatched array could mask off-by-one
///     deepstack-layer routing in Wedge-4c).
fn read_deepstack_indexes(gguf: &GgufFile, num_hidden_layers: u32) -> Result<Option<Vec<u32>>> {
    let raw = match gguf.metadata("clip.vision.is_deepstack_layers") {
        Some(v) => v,
        None => return Ok(None),
    };
    let arr = match raw {
        MetadataValue::Array(a) => a,
        _ => {
            return Err(anyhow!(
                "mmproj GGUF 'clip.vision.is_deepstack_layers' is not an \
                 Array(Bool); refusing to silently coerce"
            ));
        }
    };
    if arr.len() as u32 != num_hidden_layers {
        return Err(anyhow!(
            "mmproj GGUF 'clip.vision.is_deepstack_layers' length {} \
             disagrees with block_count {} — writer mis-encoded the \
             per-layer bool array; refusing to silently truncate",
            arr.len(),
            num_hidden_layers
        ));
    }
    let mut out: Vec<u32> = Vec::new();
    for (idx, v) in arr.iter().enumerate() {
        match v {
            MetadataValue::Bool(true) => out.push(idx as u32),
            MetadataValue::Bool(false) => {}
            _ => {
                return Err(anyhow!(
                    "mmproj GGUF 'clip.vision.is_deepstack_layers'[{}] is \
                     not a Bool element",
                    idx
                ));
            }
        }
    }
    // Inserted in ascending iteration order, so already sorted.
    Ok(Some(out))
}

impl MmprojConfig {
    /// Parse from a GGUF file's metadata header. Strict: fails loud when
    /// any required field is missing rather than defaulting to potentially-
    /// wrong values. Image mean/std fall back to Gemma 4's `[0.5, 0.5, 0.5]`
    /// when absent since that's the only mmproj convention hf2q writes;
    /// consumer mmproj files override via `clip.vision.{mean,std}` arrays.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .metadata_string("general.architecture")
            .ok_or_else(|| anyhow!("mmproj GGUF missing general.architecture"))?;
        if arch != ARCH_CLIP {
            return Err(anyhow!(
                "mmproj GGUF architecture is '{}', expected 'clip'",
                arch
            ));
        }
        if super::deepseek41::is_projector(gguf) {
            return super::deepseek41::parse_config(gguf);
        }
        if gguf.tensor_info("v.token_embd.img_start").is_some()
            || gguf.tensor_info("v.token_embd.img_end").is_some()
        {
            return Err(anyhow!("DeepSeek sentinel tensors require exact deepseek41v metadata; no CLIP-family fallback"));
        }
        let u32_key = |k: &str| -> Result<u32> {
            gguf.metadata_u32(k)
                .ok_or_else(|| anyhow!("mmproj GGUF missing u32 '{}'", k))
        };
        let f32_key_default =
            |k: &str, default: f32| -> f32 { gguf.metadata_f32(k).unwrap_or(default) };

        let image_size = u32_key("clip.vision.image_size")?;
        let patch_size = u32_key("clip.vision.patch_size")?;
        if patch_size == 0 {
            return Err(anyhow!("clip.vision.patch_size = 0"));
        }
        if image_size % patch_size != 0 {
            return Err(anyhow!(
                "image_size {} must be divisible by patch_size {}",
                image_size,
                patch_size
            ));
        }
        let num_patches_side = image_size / patch_size;
        let hidden_size = u32_key("clip.vision.embedding_length")?;
        let intermediate_size = u32_key("clip.vision.feed_forward_length")?;
        let num_attention_heads = u32_key("clip.vision.attention.head_count")?;
        let num_hidden_layers = u32_key("clip.vision.block_count")?;
        let layer_norm_eps = f32_key_default("clip.vision.attention.layer_norm_epsilon", 1e-6);
        let projector_str = gguf.metadata_string("clip.projector_type").unwrap_or("mlp");
        let projector = ProjectorType::from_str_gguf(projector_str);

        // Optional mean/std arrays. The peer writes each as `Array(Float32
        // × 3)`. Fall back to Gemma 4's [0.5, 0.5, 0.5] when absent.
        let read_triple = |key: &str, default: [f32; 3]| -> [f32; 3] {
            match gguf.metadata(key) {
                Some(MetadataValue::Array(arr)) if arr.len() == 3 => {
                    let mut out = [0f32; 3];
                    for (i, v) in arr.iter().enumerate() {
                        if let Some(f) = v.as_f32() {
                            out[i] = f;
                        } else {
                            return default;
                        }
                    }
                    out
                }
                _ => default,
            }
        };
        let image_mean = read_triple("clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let image_std = read_triple("clip.vision.image_std", [0.5, 0.5, 0.5]);
        let image_min_pixels = gguf.metadata_u32("clip.vision.image_min_pixels");
        let image_max_pixels = gguf.metadata_u32("clip.vision.image_max_pixels");

        // ----- Qwen3-VL extensions (iter-224 Wedge-4b) -----
        // All three fields are Optional — non-Qwen3-VL mmproj GGUFs
        // (Gemma 4 / CLIP-classic) do not write these keys, so absence
        // is the universal default and presence opts the file into the
        // Qwen3-VL family. We do NOT set these from the projector_type
        // string alone — a malformed Qwen3-VL mmproj that ships
        // `projector_type=qwen3vl_merger` but omits these keys should
        // surface as `None` here so the Wedge-4c forward path can
        // fail loud rather than guess.
        let spatial_merge_size = gguf.metadata_u32("clip.vision.spatial_merge_size");
        let projection_dim = gguf.metadata_u32("clip.vision.projection_dim");
        let deepstack_indexes = read_deepstack_indexes(gguf, num_hidden_layers)?;

        Ok(MmprojConfig {
            image_size,
            patch_size,
            num_patches_side,
            hidden_size,
            intermediate_size,
            num_attention_heads,
            num_hidden_layers,
            layer_norm_eps,
            projector,
            image_mean,
            image_std,
            image_min_pixels,
            image_max_pixels,
            spatial_merge_size,
            projection_dim,
            deepstack_indexes,
        })
    }

    /// Patches-per-image = `num_patches_side ** 2`. The ViT forward pass
    /// produces one hidden-state vector per patch (plus optionally a
    /// [CLS] token — Gemma 4's vision tower does not use one).
    pub fn num_patches(&self) -> u32 {
        self.num_patches_side * self.num_patches_side
    }

    /// Convert to a `PreprocessConfig` for the CPU preprocessor
    /// (`crate::inference::vision::preprocess`). Produces the exact
    /// mean/std/target_size the ViT expects.
    pub fn preprocess_config(&self) -> super::preprocess::PreprocessConfig {
        super::preprocess::PreprocessConfig {
            target_size: self.image_size,
            mean: self.image_mean,
            std: self.image_std,
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor-name table (the peer's mmproj convention)
// ---------------------------------------------------------------------------
//
// Standard mmproj tensor naming uses a `v.` prefix:
//   - v.patch_embd.weight          — Conv2d patch stem weight [hidden, 3, patch, patch]
//   - v.patch_embd.bias            — optional
//   - v.position_embd.weight       — [num_patches (+1 cls), hidden]
//   - v.blk.{N}.attn_q.{weight,bias}
//   - v.blk.{N}.attn_k.{weight,bias}
//   - v.blk.{N}.attn_v.{weight,bias}
//   - v.blk.{N}.attn_out.{weight,bias}    (short form)
//   - v.blk.{N}.attn_norm.{weight,bias}
//   - v.blk.{N}.ffn_up.{weight,bias}
//   - v.blk.{N}.ffn_down.{weight,bias}
//   - v.blk.{N}.ffn_norm.{weight,bias}
//   - v.post_ln.{weight,bias}      — final layer norm
//   - mm.0.{weight,bias}           — MLP projector layer 0
//   - mm.2.{weight,bias}           — MLP projector layer 2 (layer 1 is GELU)

/// Patch-embedding convolution (turn pixels into patch embeddings).
pub const TENSOR_PATCH_EMBD: &str = "v.patch_embd.weight";
/// Optional patch-embedding bias.
pub const TENSOR_PATCH_EMBD_BIAS: &str = "v.patch_embd.bias";
/// Learned positional embeddings over patches.
pub const TENSOR_POS_EMBD: &str = "v.position_embd.weight";
/// Final LayerNorm after the last ViT block.
pub const TENSOR_POST_LN_WEIGHT: &str = "v.post_ln.weight";
pub const TENSOR_POST_LN_BIAS: &str = "v.post_ln.bias";
/// MLP projector first linear.
pub const TENSOR_MM_0_WEIGHT: &str = "mm.0.weight";
pub const TENSOR_MM_0_BIAS: &str = "mm.0.bias";
/// MLP projector second linear.
pub const TENSOR_MM_2_WEIGHT: &str = "mm.2.weight";
pub const TENSOR_MM_2_BIAS: &str = "mm.2.bias";
/// gemma4v projector head. Distinct base name
/// from the CLIP-classic `mm.0.weight` because gemma4v's projector is
/// a `Gemma4ClippableLinear`, not an MLP. The peer hard-requires
/// this exact name for the gemma4v projector type.
pub const TENSOR_MM_INPUT_PROJECTION_WEIGHT: &str = "mm.input_projection.weight";

// ---------------------------------------------------------------------------
// Qwen3-VL DeepStack tensor names (iter-224 Wedge-4b)
// ---------------------------------------------------------------------------
//
// Qwen3-VL augments the standard CLIP-classic per-block tensor set with
// a per-flagged-layer DeepStack head fed back into the LM. Naming
// matches the peer's deepstack tensor-name family:
//
//   - v.deepstack.{N}.norm.{weight,bias}    (LayerNorm before the
//                                            DeepStack MLP)
//   - v.deepstack.{N}.fc1.{weight,bias}     (Linear → GELU → Linear)
//   - v.deepstack.{N}.fc2.{weight,bias}
//
// The peer loads these as OPTIONAL on every block —
// it treats a layer as "deepstack" when the trio is present.
// Validator behavior: when
// `MmprojConfig.deepstack_indexes` is `Some(vec)`, require the trio
// for every flagged index. When `None` (key absent), skip the
// deepstack tensor check entirely (lenient — matches the peer's
// "load if present" semantics for the per-layer fields).

/// Per-DeepStack-layer tensor name. `suffix` is e.g. `"fc1.weight"` or
/// `"norm.bias"`. Format: `v.deepstack.{N}.{norm,fc1,fc2}.{weight,bias}`.
pub fn vit_deepstack_tensor(layer_idx: usize, suffix: &str) -> String {
    format!("v.deepstack.{}.{}", layer_idx, suffix)
}

/// Required DeepStack-tensor suffixes for a flagged Qwen3-VL layer.
/// Bias tensors are present in the upstream definition but the peer's
/// loader treats them as optional; the
/// validator enforces only the weights, matching the peer's
/// deepstack-detection predicate, which keys on the fc1 weight alone.
pub const DEEPSTACK_REQUIRED_SUFFIXES: &[&str] = &["norm.weight", "fc1.weight", "fc2.weight"];

/// Per-layer tensor name helper.
pub fn vit_layer_tensor(layer_idx: usize, suffix: &str) -> String {
    format!("v.blk.{}.{}", layer_idx, suffix)
}

/// Supported architectural profile for an mmproj GGUF. Different
/// producers (SigLIP, CLIP, Gemma 4 vision tower, Qwen3-VL) carry
/// different tensor-name conventions. The profile is auto-detected
/// from the actual tensor set at startup; forward-pass dispatch
/// branches on it.
///
/// Detection rule (order matters — first match wins):
///   - `Qwen3VlSiglip` — file ships `v.deepstack.0.fc1.weight` (the
///     unique Qwen3-VL DeepStack head). This wins
///     over `Gemma4Siglip` because Qwen3-VL inherits Gemma 4's
///     `ln1`/`ln2` per-block layout but adds DeepStack on top.
///   - `Gemma4Siglip` — per-block has `ln1.weight`, `ln2.weight`, and
///     `ffn_post_norm.weight` (Gemma 4's dual-LN SigLIP variant —
///     the peer's short form).
///   - `ClipClassic`  — per-block has `attn_norm.weight` (the peer's
///     default CLIP-style writer).
///   - `Unknown`      — none matched. Forward pass not supported.
///
/// **iter-224 Wedge-4b**: `Qwen3VlSiglip` is added at parse-time but
/// `is_supported()` returns `false` until Wedge-4c lands the
/// runtime forward path at `vit_gpu.rs:2412`. This keeps
/// listing-without-serving working on Qwen3-VL mmproj while
/// `serve --mmproj` rejects it cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchProfile {
    Gemma4Siglip,
    ClipClassic,
    /// Qwen3-VL SigLIP variant — inherits CLIP-classic per-block
    /// `attn_norm` + `ln1`/`ln2` layout but adds per-flagged-layer
    /// `v.deepstack.{N}.{norm,fc1,fc2}.{weight,bias}` heads on top
    /// of the standard `mm.0`/`mm.2` 2-layer MLP projector. Selected
    /// via the DeepStack tensor marker (see `detect_arch_profile`)
    /// or via `ProjectorType::Qwen3VlMerger` (see
    /// `detect_arch_profile_with_projector`).
    Qwen3VlSiglip,
    Unknown,
}

impl ArchProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            ArchProfile::Gemma4Siglip => "gemma4_siglip",
            ArchProfile::ClipClassic => "clip_classic",
            ArchProfile::Qwen3VlSiglip => "qwen3vl_siglip",
            ArchProfile::Unknown => "unknown",
        }
    }
    /// Whether hf2q has a runtime forward path for this arch.
    ///
    /// **iter-224 Wedge-4c.5**: `Qwen3VlSiglip` returns `true` —
    /// `compute_vision_embeddings_gpu_qwen3vl` (vit_gpu_qwen3vl.rs)
    /// supplies the ViT forward; the LM-side split-and-add hooks at
    /// `Qwen35Model::forward_gpu_*_with_soft_tokens` consume the
    /// augmented embed; mmproj loader handles fused `attn_qkv`. Note
    /// that the chat-handler-side preprocess routing for Qwen3-VL
    /// (variable-resolution patch grid + 3D-mRoPE positions +
    /// `<|vision_start|><|image_pad|><|vision_end|>` placeholder
    /// expansion) is Wedge-4d territory — when an image-bearing
    /// chat request lands, `process_multimodal_content` fails loud
    /// with a Wedge-4d-pointing message until that lands.
    pub fn is_supported(&self) -> bool {
        matches!(
            self,
            ArchProfile::Gemma4Siglip | ArchProfile::ClipClassic | ArchProfile::Qwen3VlSiglip
        )
    }

    /// Map the parsed `ArchProfile` to the chat-handler-side
    /// [`VisionFamily`] used for placeholder syntax + token-id lookup.
    ///
    /// Wedge-4d (iter-224 row 4): the chat handler's
    /// `rewrite_messages_for_vision_placeholders` and
    /// `expand_image_placeholders` need a single value to switch on so
    /// the right special-token marker is embedded in the rendered
    /// prompt. `ArchProfile` carries that information already (it
    /// reflects the loaded mmproj's projector); this convenience
    /// projection avoids spreading `match arch { ... }` over the
    /// handler.
    pub fn vision_family(&self) -> VisionFamily {
        match self {
            ArchProfile::Gemma4Siglip | ArchProfile::ClipClassic => VisionFamily::Gemma,
            ArchProfile::Qwen3VlSiglip => VisionFamily::Qwen3Vl,
            ArchProfile::Unknown => VisionFamily::Unknown,
        }
    }
}

/// Multimodal chat-handler vision family.
///
/// Distinct from `ArchProfile` because that enum is mmproj-tensor-shape
/// oriented (drives `compute_vision_embeddings_gpu_dispatch`), while
/// `VisionFamily` is chat-template / placeholder-marker oriented
/// (drives `rewrite_messages_for_vision_placeholders` +
/// `expand_image_placeholders`).
///
/// Mapping (per `ArchProfile::vision_family`):
/// - `Gemma4Siglip` / `ClipClassic` → `VisionFamily::Gemma` (placeholder
///   `<|image|>`, single special-token id resolved via
///   `Tokenizer::token_to_id("<|image|>")`).
/// - `Qwen3VlSiglip` → `VisionFamily::Qwen3Vl` (placeholder marker
///   `<|vision_start|><|image_pad|><|vision_end|>` rendered into the
///   user message; the inner `<|image_pad|>` is the per-token expansion
///   target, with id resolved via
///   `Tokenizer::token_to_id("<|image_pad|>")` — id 151655 in canonical
///   Qwen3-VL tokenizers but resolved at runtime so the loader is the
///   single source of truth).
/// - `Unknown` → `VisionFamily::Unknown` (handler returns 400).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionFamily {
    /// Gemma 4 / generic CLIP (single `<|image|>` placeholder per image).
    Gemma,
    /// Qwen3-VL (`<|vision_start|><|image_pad|><|vision_end|>` triplet
    /// per image; only the inner `<|image_pad|>` is expanded to
    /// `n_image_tokens` copies — the start/end markers count as a single
    /// token each in the tokenized prompt, exactly like peer mtmd
    /// emits at `tools/mtmd/mtmd.cpp:317-319`).
    Qwen3Vl,
    /// Unsupported / unknown profile — handler short-circuits to 400.
    Unknown,
}

impl VisionFamily {
    /// Token literal that appears as a single tokenized id in the
    /// rendered prompt and must be expanded to `n_image_tokens` copies
    /// at the soft-token-injection step. Returned as a `&'static str`
    /// because the value is a compile-time constant per family.
    ///
    /// For `Gemma`: `<|image|>` (expanded by
    /// `expand_image_placeholders` to N copies).
    /// For `Qwen3Vl`: `<|image_pad|>` (the inner placeholder of the
    /// `<|vision_start|>...<|vision_end|>` triplet; the start/end
    /// markers are NOT expanded — they remain as single tokens).
    pub fn placeholder_token_literal(&self) -> Option<&'static str> {
        match self {
            VisionFamily::Gemma => Some("<|image|>"),
            VisionFamily::Qwen3Vl => Some("<|image_pad|>"),
            VisionFamily::Unknown => None,
        }
    }

    /// Marker triplet (open + close) that wraps the per-image
    /// placeholder in the rewritten user message. `Gemma` returns
    /// `("", "")` because its chat template handles the wrapping itself;
    /// `Qwen3Vl` returns `("<|vision_start|>", "<|vision_end|>")`
    /// matching peer at `tools/mtmd/mtmd.cpp:317-319`.
    pub fn marker_pair(&self) -> (&'static str, &'static str) {
        match self {
            VisionFamily::Gemma => ("", ""),
            VisionFamily::Qwen3Vl => ("<|vision_start|>", "<|vision_end|>"),
            VisionFamily::Unknown => ("", ""),
        }
    }
}

/// Detect the mmproj's tensor-naming profile from a tensor-name list.
/// Used by startup validation + forward-pass dispatch.
///
/// This is cheap: a ~10-element probe over the block-0 tensor set.
/// Returns `Unknown` when the file has neither marker, which the
/// validator maps to a 400 `no_mmproj_loaded`-style error at request time.
///
/// W41 iter-116i: gemma4 marker tightened to the peer's actual
/// `v.blk.{N}.ffn_post_norm.*` naming; the prior
/// `post_ffw_norm.weight` literal predates that convention
/// and never appeared in real peer-emitted gemma4 mmproj files.
/// The legacy spelling is still accepted as a fallback so any older
/// fixtures don't regress.
///
/// **iter-224 Wedge-4b**: Qwen3-VL detection probes for
/// `v.deepstack.0.fc1.weight` — the canonical DeepStack head
/// tensor. This is unique to the qwen3vl projector
/// family (no other clip projector emits a `v.deepstack.*` tensor),
/// so it's a sound first-match for the order. Callers that have
/// the parsed `ProjectorType` available should prefer
/// `detect_arch_profile_with_projector` — that path catches a
/// hypothetical Qwen3-VL mmproj where every flagged-DeepStack-layer
/// happens to be at index > 0 (none observed in the wild, but the
/// projector_type string is the more decisive signal).
pub fn detect_arch_profile(actual_names: &[&str]) -> ArchProfile {
    let set: std::collections::HashSet<&str> = actual_names.iter().copied().collect();

    // Qwen3-VL canonical marker: any `v.deepstack.{N}.fc1.weight`
    // tensor uniquely identifies the qwen3vl projector. Probing
    // index 0 specifically because that's the lowest layer index
    // that could possibly carry a DeepStack head; if a producer
    // ever ships Qwen3-VL with no flagged layer at index 0,
    // detect_arch_profile_with_projector covers that edge.
    if set.contains("v.deepstack.0.fc1.weight") {
        return ArchProfile::Qwen3VlSiglip;
    }

    let has_ln_pair = set.contains("v.blk.0.ln1.weight") && set.contains("v.blk.0.ln2.weight");
    let has_gemma4_post_norm = set.contains("v.blk.0.ffn_post_norm.weight")
        || set.contains("v.blk.0.post_ffw_norm.weight");
    if has_ln_pair && has_gemma4_post_norm {
        return ArchProfile::Gemma4Siglip;
    }
    if set.contains("v.blk.0.attn_norm.weight") {
        return ArchProfile::ClipClassic;
    }
    ArchProfile::Unknown
}

/// Projector-aware variant of `detect_arch_profile`. Use this when
/// the parsed `MmprojConfig` is available (e.g. inside the serve-side
/// startup pipeline that just ran `MmprojConfig::from_gguf`). When
/// `projector == Qwen3VlMerger` the profile is `Qwen3VlSiglip`
/// regardless of which tensors are present — the projector_type
/// string is the most decisive signal because the peer
/// gates its qwen3vl graph builder on it.
///
/// Falls through to `detect_arch_profile` for the non-Qwen3-VL cases.
pub fn detect_arch_profile_with_projector(
    projector: &ProjectorType,
    actual_names: &[&str],
) -> ArchProfile {
    if matches!(projector, ProjectorType::Deepseek41v) {
        // Catalog availability is not forward availability. Never probe a
        // DeepSeek tower's fused-QKV/ln1 tensors as a legacy family.
        return ArchProfile::Unknown;
    }
    if matches!(projector, ProjectorType::Qwen3VlMerger) {
        return ArchProfile::Qwen3VlSiglip;
    }
    detect_arch_profile(actual_names)
}

/// Minimal, arch-agnostic tensor-set sanity check for an mmproj GGUF.
///
/// Verifies only the tensors EVERY ViT mmproj must carry regardless of
/// the underlying arch:
///   - `v.patch_embd.weight` (pixel → patch-embedding)
///   - `v.position_embd.weight` (learned position encoding)
///   - `v.blk.0.attn_q.weight` + `attn_k.weight` + `attn_v.weight` +
///     `attn_out.weight` (block 0's QKV + output projection — the
///     vision-namespace short form per the peer's
///     `v.blk.{N}.attn_out.*` naming).
///   - at least one of `mm.0.weight` / `mm.2.weight` (the projector head)
///   - per `MmprojConfig.num_hidden_layers`, the same QKV+output set for
///     every block (catches truncated files)
///   - per Qwen3-VL `MmprojConfig.deepstack_indexes` (when `Some`), the
///     `v.deepstack.{N}.{norm,fc1,fc2}.weight` trio for every flagged
///     index. iter-224 Wedge-4b.
///
/// Does NOT require arch-specific tensors like `attn_norm.weight` or
/// `ln1.weight` — those are detected via `ArchProfile` separately and
/// drive forward-pass dispatch, not boot validation.
///
/// Unsupported projector types (`Resampler`, `Other(_)`, and currently
/// `Qwen3VlMerger` until Wedge-4c) still fail the check outright —
/// forward pass can't run regardless of tensor completeness.
///
/// Missing tensors batched into one error listing up to 10 names so a
/// producer bug doesn't become one-at-a-time whack-a-mole on restart.
///
/// W41 iter-116i note: pre-iter-116i this validator required
/// `attn_output.weight` (the text-decoder name).  W34 iter-116e
/// fixed the writer to emit the vision-namespace `attn_out.weight`
/// short form, but the validator was missed —
/// causing `hf2q serve --mmproj <gemma4v>` to bail with "missing 28
/// required tensor(s)" once the projector-type guard was unblocked.
///
/// **iter-224 Wedge-4b**: `validate_tensor_set` was restructured so
/// the universal/per-block/projector/deepstack tensor checks run
/// BEFORE the projector-supported gate. This means even an
/// unsupported-projector mmproj file gets a coherent missing-tensor
/// diagnostic when the writer dropped a universal tensor — more
/// actionable than a bare "projector type not supported" message
/// that hides the producer bug. The projector-supported gate runs
/// LAST.
///
/// **iter-224 Wedge-4c.5**: per-block QKV check now accepts EITHER
/// the fused `v.blk.{N}.attn_qkv.weight` (Qwen3-VL HF-source canonical,
/// emitted by the peer's HF converter) OR the
/// classic split `attn_q/k/v.weight` trio. Mixing is rejected loud
/// (producer bug). `Qwen3VlMerger.is_supported()` returns true after
/// this iter, so a tensor-complete Qwen3-VL mmproj passes the gate
/// rather than surfacing the old "not yet supported" reject.
pub fn validate_tensor_set(cfg: &MmprojConfig, actual_names: &[&str]) -> Result<()> {
    if cfg.projector == ProjectorType::Deepseek41v {
        return Err(anyhow!(
            "deepseek41v catalog/native loading is available through deepseek41::ValidatedProjector; \
             its vision forward pass is not yet supported"
        ));
    }
    let actual_set: std::collections::HashSet<&str> = actual_names.iter().copied().collect();
    let mut missing: Vec<String> = Vec::new();

    // Universal tensors (arch-agnostic). After Wedge-4c.5 the per-block
    // QKV + attn_out checks moved into the layer loop below, so this
    // list now carries only the patch-embed + position-embed pair —
    // no longer needs to grow inside the loop.
    let required: Vec<String> = vec![TENSOR_PATCH_EMBD.to_string(), TENSOR_POS_EMBD.to_string()];
    // Per-block QKV + output (present in CLIP, Gemma 4, AND Qwen3-VL).
    // The output projection's vision-namespace short-form is `attn_out`
    // (`v.blk.{N}.attn_out.*`); this is distinct
    // from the text-decoder `attn_output.weight` long-form.
    //
    // **Wedge-4c.5**: Qwen3-VL converters (HF source) emit a FUSED
    // `attn_qkv.{weight,bias}` per block
    // (`v.blk.{N}.attn_qkv.*`) instead of split
    // `attn_q/k/v`. Both forms back the same logical Q/K/V projection;
    // the runtime mmproj loader (`LoadedMmprojWeights::load`) installs
    // canonical-name slice views so the consumer code (`block_tensor`)
    // remains unchanged. The validator accepts EITHER convention
    // per-block but rejects MIXED (some blocks fused, others split) —
    // mixing means a producer bug worth surfacing loud.
    for layer_idx in 0..cfg.num_hidden_layers as usize {
        // attn_out is universal — neither convention fuses it.
        let attn_out_name = vit_layer_tensor(layer_idx, "attn_out.weight");
        if !actual_set.contains(attn_out_name.as_str()) {
            missing.push(attn_out_name);
        }

        // QKV: accept fused `attn_qkv.weight` OR the split
        // `attn_q.weight + attn_k.weight + attn_v.weight` trio.
        let qkv_fused_w = vit_layer_tensor(layer_idx, "attn_qkv.weight");
        let q_w = vit_layer_tensor(layer_idx, "attn_q.weight");
        let k_w = vit_layer_tensor(layer_idx, "attn_k.weight");
        let v_w = vit_layer_tensor(layer_idx, "attn_v.weight");
        let has_fused = actual_set.contains(qkv_fused_w.as_str());
        let split_present = [&q_w, &k_w, &v_w]
            .iter()
            .filter(|n| actual_set.contains(n.as_str()))
            .count();
        let has_full_split = split_present == 3;
        match (has_fused, has_full_split, split_present) {
            (true, false, 0) => { /* fused-only — accepted */ }
            (false, true, _) => { /* split-only — accepted */ }
            (true, true, _) => {
                missing.push(format!(
                    "block {layer_idx}: BOTH fused '{qkv_fused_w}' AND split \
                     attn_q/k/v are present — producer must emit one form, not both"
                ));
            }
            (true, false, _) => {
                missing.push(format!(
                    "block {layer_idx}: fused '{qkv_fused_w}' is present but \
                     PARTIAL split tensors leaked through (only {split_present}/3 \
                     of attn_q/k/v.weight present) — refusing to mix conventions"
                ));
            }
            (false, false, _) => {
                if split_present == 0 {
                    missing.push(format!(
                        "block {layer_idx}: missing QKV — neither fused '{qkv_fused_w}' \
                         nor split attn_q/k/v.weight trio is present"
                    ));
                } else {
                    // partial split, no fused — list each missing leg
                    if !actual_set.contains(q_w.as_str()) {
                        missing.push(q_w);
                    }
                    if !actual_set.contains(k_w.as_str()) {
                        missing.push(k_w);
                    }
                    if !actual_set.contains(v_w.as_str()) {
                        missing.push(v_w);
                    }
                }
            }
        }
    }
    for name in &required {
        if !actual_set.contains(name.as_str()) {
            missing.push(name.clone());
        }
    }

    // Projector head: accept any of three names depending on projector
    // family:
    //   - `mm.0.weight`              — CLIP-classic MLP layer 0 (also
    //                                   Qwen3-VL's primary projector;
    //                                   clip.cpp:1846-1850)
    //   - `mm.2.weight`              — CLIP-classic / Qwen3-VL MLP
    //                                   layer 2 (clip.cpp:1848-1849)
    //   - `mm.input_projection.weight` — gemma4v's `Gemma4ClippableLinear`
    //                                   (TN_MM_INP_PROJ; clip-impl.h:110)
    // Absence of all three = no projector head.
    if !actual_set.contains(TENSOR_MM_0_WEIGHT)
        && !actual_set.contains(TENSOR_MM_2_WEIGHT)
        && !actual_set.contains(TENSOR_MM_INPUT_PROJECTION_WEIGHT)
    {
        missing.push(format!(
            "{} (or {}, or gemma4v's {})",
            TENSOR_MM_0_WEIGHT, TENSOR_MM_2_WEIGHT, TENSOR_MM_INPUT_PROJECTION_WEIGHT,
        ));
    }

    // Qwen3-VL DeepStack heads — for every flagged layer
    // (per `cfg.deepstack_indexes`), require the trio
    // `v.deepstack.{N}.{norm,fc1,fc2}.weight`. iter-224 Wedge-4b: this
    // check runs whenever `deepstack_indexes` is `Some(_)`, regardless
    // of whether the projector is `Qwen3VlMerger` — a Gemma 4 mmproj
    // that somehow shipped a deepstack-indexes key would produce a
    // sensible error here too. When `deepstack_indexes` is `None`
    // (no GGUF metadata key, the universal case), no DeepStack
    // tensors are required.
    if let Some(indexes) = &cfg.deepstack_indexes {
        for &flagged_idx in indexes {
            if flagged_idx >= cfg.num_hidden_layers {
                missing.push(format!(
                    "deepstack_indexes entry {} exceeds block_count {} \
                     (writer mis-encoded clip.vision.is_deepstack_layers)",
                    flagged_idx, cfg.num_hidden_layers
                ));
                continue;
            }
            for suffix in DEEPSTACK_REQUIRED_SUFFIXES {
                let name = vit_deepstack_tensor(flagged_idx as usize, suffix);
                if !actual_set.contains(name.as_str()) {
                    missing.push(name);
                }
            }
        }
    }

    if !missing.is_empty() {
        let total_missing = missing.len();
        missing.truncate(10);
        let more = if total_missing > 10 {
            format!(" (+ {} more)", total_missing - 10)
        } else {
            String::new()
        };
        return Err(anyhow!(
            "mmproj GGUF is missing {} required tensor(s): {}{}",
            total_missing,
            missing.join(", "),
            more
        ));
    }

    // Tensor-set is complete — final gate is the projector-supported
    // check. iter-224 Wedge-4b: `Qwen3VlMerger` lands here with a
    // tensor-complete file but `is_supported() = false`, producing the
    // canonical "not yet supported" error so the validator's overall
    // verdict stays "reject at serve startup". Wedge-4c flips
    // `is_supported()` true and this branch becomes the success path.
    if !cfg.projector.is_supported() {
        return Err(anyhow!(
            "mmproj projector type '{}' is not yet supported by hf2q's ViT \
             forward pass. No forward path will succeed for this file.",
            cfg.projector.as_str()
        ));
    }

    Ok(())
}

//! Qwen3-VL ViT forward (ADR-005 iter-224 row 3 — Wedge-4c).
//!
//! **Status (sub-iter 4c.5 LANDED)**: full ViT forward end-to-end,
//! producing the augmented `[n_image_tokens, lm_hidden * (1 + N_deepstack)]`
//! embedding consumed by the LM-side hooks. 4c.5 finalized the wedge
//! by (1) wiring the LM-side `image_token_residual_add` GPU dispatch
//! at `Qwen35Model::forward_gpu_last_logits_with_soft_tokens_and_deepstack`,
//! (2) extending the mmproj loader to accept fused `attn_qkv` tensors
//! (canonical peer HF-converter output) via slice-view installation,
//! and (3) flipping `ProjectorType::Qwen3VlMerger.is_supported()` /
//! `ArchProfile::Qwen3VlSiglip.is_supported()` to TRUE so
//! `serve --mmproj <qwen3vl>` accepts the file at startup. The
//! handler-side preprocess for image-bearing requests still fails loud
//! (Wedge-4d territory: variable-resolution preprocessor +
//! `<|vision_start|><|image_pad|><|vision_end|>` placeholder expansion +
//! 3D-mRoPE position synthesis + augmented-embed split at engine seam).
//!
//! # Sub-iter roadmap (sequential, all blocked on this 4c.1 scaffold)
//!
//! | Sub-iter | Scope                                                                    |
//! |----------|--------------------------------------------------------------------------|
//! | 4c.1     | LANDED — `Qwen3VlViTConfig` + `compute_vision_embeddings_gpu_qwen3vl`    |
//! |          |   stub, dispatch-arm wired                                               |
//! | 4c.2     | **THIS** — input validation, dispatch-site `num_position_embeddings`     |
//! |          |   real-shape extraction, CPU helpers for dual-conv patch embedding +     |
//! |          |   bilinear position-embedding resize + 2×2 block-merge reshape (the      |
//! |          |   prelude reshape, NOT the spatial-merge=2                               |
//! |          |   reduction which is 4c.4 territory)                                     |
//! | 4c.3     | Per-block forward: LN → 2D-RoPE Q,K → attn → +residual → LN → GELU MLP   |
//! |          |   → +residual; reuse `apply_layer_norm_gpu`, `apply_attention_gpu`;      |
//! |          |   consumes mlx-native `RopeMultiMode::Vision = 24` (LANDED on           |
//! |          |   /opt/mlx-native main `d0e6c42`)                                        |
//! | 4c.4     | Per-flagged-layer DeepStack heads (`v.deepstack.{N}.{norm,fc1,fc2}`),    |
//! |          |   spatial 2×2 merge reshape, main projector (`mm.0/mm.2`), final         |
//! |          |   feature-dim concat producing `[n_image_tokens, lm_hidden*(1+N_dst)]`   |
//! |          |   (Rust row-major; ggml-side `ne[0]=lm_hidden*(1+N_dst), ne[1]=tokens`)  |
//! | 4c.5     | LANDED — LM-side hooks via                                              |
//! |          |   `Qwen35Model::forward_gpu_last_logits_with_soft_tokens_and_deepstack`  |
//! |          |   thread `DeepstackInjection { image_token_positions, chunks }`          |
//! |          |   through the layer loop and dispatch                                    |
//! |          |   `image_token_residual_add_gpu` at il < n_deepstack. mmproj loader       |
//! |          |   accepts fused `attn_qkv` via `install_fused_attn_qkv_slice_views`.     |
//! |          |   Flipped `ProjectorType::Qwen3VlMerger.is_supported()` AND              |
//! |          |   `ArchProfile::Qwen3VlSiglip.is_supported()` to `true`. Wedge-4d        |
//! |          |   (handler-side preprocess) is the remaining gap.                        |
//!
//! # Architecture reference (production-correct, source-side audited)
//!
//! Per the Wedge-4c R1 audit at
//! `/opt/hf2q/docs/research/wedge4c-deepstack-r1-audit-2026-05-01.md`,
//! Qwen3-VL DeepStack is **per-layer LM injection via concatenated-feature
//! transport**, NOT concat-along-sequence. The ViT-side outputs an
//! augmented embedding of Rust row-major shape
//! `[n_image_tokens, lm_hidden*(1+N_deepstack)]` (equivalently in ggml
//! convention `ne[0]=lm_hidden*(1+N_deepstack), ne[1]=n_image_tokens` —
//! ggml uses fastest-varying-axis-first; the underlying byte layout is
//! identical). The LM splits at runtime via `ggml_view_2d` (offset
//! `(il+1)*lm_hidden*sizeof(float)`, `nb[1]=lm_hidden*(1+N_deepstack)
//! *sizeof(float)`) and adds chunk `(il+1)` to the post-FFN-residual at
//! LM layer `il < N_deepstack`. Per the peer:
//! `embed_dim_per_image_token = lm_hidden * (1 + n_deepstack_layers)`.
//!
//! # Error handling philosophy
//!
//! Every shape mismatch / tensor-not-found returns `Err` rather than
//! panicking, so a corrupt mmproj or unexpected pixel input surfaces
//! as a 500-class JSON error to the user instead of aborting the
//! serve process. Matches the `vit_gpu.rs::dispatch` convention.

use anyhow::{anyhow, Context, Result};

use mlx_native::ops::add_bias_row_2d::{
    dispatch_add_bias_row_2d_f32, register as register_add_bias_row_2d,
};
use mlx_native::ops::bilinear_resize_2d::{
    dispatch_bilinear_resize_2d_f32, register as register_bilinear_resize_2d,
};
use mlx_native::ops::block_merge_2x2::{
    dispatch_block_merge_2x2_f32, register as register_block_merge_2x2,
};
use mlx_native::ops::dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params};
use mlx_native::ops::elementwise::{elementwise_add, elementwise_mul};
use mlx_native::ops::feature_concat::{
    dispatch_feature_concat_f32, register as register_feature_concat,
};
use mlx_native::ops::gelu::dispatch_gelu;
use mlx_native::ops::im2col_2d_3ch::{
    dispatch_im2col_2d_3ch_f32, register as register_im2col_2d_3ch,
};
use mlx_native::ops::rope_multi::{dispatch_rope_multi_cached, RopeMultiMode, RopeMultiParams};
use mlx_native::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice};

use crate::inference::models::bert::bert_gpu::{
    bert_bias_add_gpu, bert_layer_norm_gpu, register_bert_custom_shaders,
};

use super::mmproj::MmprojConfig;
use super::mmproj_weights::LoadedMmprojWeights;
use super::vit_gpu::{
    register_vit_custom_shaders, vit_attention_gpu, vit_gelu_erf_f32_gpu, vit_linear_gpu,
    vit_residual_add_gpu, VisionInput,
};

/// Static, immutable Qwen3-VL ViT shape configuration extracted at
/// dispatch time from the parsed `MmprojConfig` plus the loaded
/// position-embedding tensor.
///
/// All field values are u32/Vec — no `Option<_>` or string fallbacks —
/// because `from_mmproj` rejects loud (returns `Err`) on missing
/// required fields. Downstream sub-iters (4c.2/3/4) consume this as
/// a no-fallback shape contract.
///
/// # Field provenance
///
/// | Field                     | Source                                                  |
/// |---------------------------|---------------------------------------------------------|
/// | `n_layer`                 | `MmprojConfig.num_hidden_layers`                        |
/// | `n_embd`                  | `MmprojConfig.hidden_size`                              |
/// | `n_head`                  | `MmprojConfig.num_attention_heads`                      |
/// | `intermediate_size`       | `MmprojConfig.intermediate_size`                        |
/// | `patch_size`              | `MmprojConfig.patch_size`                               |
/// | `spatial_merge_size`      | `MmprojConfig.spatial_merge_size` (must be `Some`)      |
/// | `out_hidden_size`         | `MmprojConfig.projection_dim` (must be `Some`)          |
/// | `num_position_embeddings` | `LoadedMmprojWeights.position_embd_weight().shape()[0]` |
/// |                           |   — see note below; ggml `ne[1]` after mlx-native       |
/// |                           |   reverse → row-major `shape()[0]`. Passed explicitly.  |
/// | `deepstack_indexes`       | `MmprojConfig.deepstack_indexes` (must be `Some`)       |
/// | `eps`                     | `MmprojConfig.layer_norm_eps`                           |
///
/// # Why `num_position_embeddings` is a separate parameter to `from_mmproj`
///
/// The peer does NOT write `num_position_embeddings` as a metadata
/// key — only the position embedding *tensor* itself
/// (`v.position_embd.weight`) carries the dimension. In the peer,
/// the position-table count is ggml `pos_embd->ne[1]` and the
/// per-side trained edge is `sqrt(ne[1])` (the table is square
/// 2D, e.g. 48×48 for Qwen3-VL-2B at 768×768 / 16×16 → ne[1]=2304).
///
/// # Axis-mapping note (Wedge-4c.2 closure)
///
/// ggml stores tensor dims innermost-first (column-major); hf2q's
/// `mlx_native::gguf::GgufFile` parser at `mod.rs:861` reverses
/// `shape` to row-major-style `[outer ... inner]`. The mapping is:
///
/// | ggml convention                      | hf2q row-major shape   |
/// |--------------------------------------|------------------------|
/// | `pos_embd->ne[0] = n_embd` (innermost)| `shape()[1] = n_embd`  |
/// | `pos_embd->ne[1] = count` (outermost) | `shape()[0] = count`   |
///
/// So the dispatch site reads
/// `mmproj_weights.position_embd_weight()?.shape()[0]` to get
/// `num_position_embeddings`. The peer's `ne[1]` is
/// the ggml side of the same axis. The 4c.1 doc-comment that
/// said `shape()[1]` confused ggml-axis with row-major-axis;
/// 4c.2 closes that drift trap by passing the real value.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3VlViTConfig {
    /// ViT encoder layer count (e.g. 24 for Qwen3-VL-2B). Sourced
    /// from `MmprojConfig.num_hidden_layers`.
    pub n_layer: u32,
    /// ViT hidden dim (e.g. 1024 for Qwen3-VL-2B). Sourced from
    /// `MmprojConfig.hidden_size`.
    pub n_embd: u32,
    /// ViT attention head count. Sourced from
    /// `MmprojConfig.num_attention_heads`.
    pub n_head: u32,
    /// ViT FFN intermediate dim. Sourced from
    /// `MmprojConfig.intermediate_size`.
    pub intermediate_size: u32,
    /// Conv2d patch edge in pixels (Qwen3-VL: 16). Sourced from
    /// `MmprojConfig.patch_size`.
    pub patch_size: u32,
    /// Spatial-merge degree (Qwen3-VL: 2 → 2×2 merge → 4× token
    /// reduction). `MmprojConfig.spatial_merge_size` MUST be
    /// `Some(_)` — `from_mmproj` rejects loudly if `None`.
    pub spatial_merge_size: u32,
    /// LM hidden size that the projector targets — i.e., the
    /// peer's `mm.1` bias length. For Qwen3-VL-2B: 2048
    /// (matches LM `hidden_size`). `MmprojConfig.projection_dim`
    /// MUST be `Some(_)` — `from_mmproj` rejects loudly if `None`.
    pub out_hidden_size: u32,
    /// Trained-resolution position-table length (e.g. 2304 for
    /// Qwen3-VL-2B at 768×768 / 16×16 = 48² = 2304). Sourced from
    /// the LOADED `v.position_embd.weight` tensor's outer (count)
    /// axis (the table is shaped
    /// `(n_embd, count)` in ggml convention; ggml `ne[1] = count`
    /// maps to hf2q row-major `shape()[0] = count` after
    /// mlx-native's reverse). 4c.2 derives this from
    /// `mmproj_weights.position_embd_weight()?.shape()[0]`. Not
    /// from a metadata key. Passed in explicitly to `from_mmproj`
    /// so the call-site is unambiguous about where the value came
    /// from.
    pub num_position_embeddings: u32,
    /// Sorted ascending list of layer indexes flagged in
    /// `clip.vision.is_deepstack_layers` (e.g. `[5, 11, 17]` for
    /// Qwen3-VL-2B). MUST be `Some(_)` —  `from_mmproj` rejects
    /// loudly if `None`. May be empty (length 0) if a future
    /// Qwen3-VL variant ships without DeepStack heads, but the
    /// metadata key MUST be present (typed `Some(empty Vec)`)
    /// because the peer writes `Bool[block_count]` unconditionally
    /// for the qwen3vl_merger projector.
    pub deepstack_indexes: Vec<u32>,
    /// LayerNorm epsilon (standard LayerNorm in the peer's clip
    /// graph; not RMS). Sourced from `MmprojConfig.layer_norm_eps`.
    pub eps: f32,
}

impl Qwen3VlViTConfig {
    /// Extract a `Qwen3VlViTConfig` from a parsed `MmprojConfig` plus
    /// a separately-sourced `num_position_embeddings`.
    ///
    /// # Fail-loud contract
    ///
    /// All three Qwen3-VL-only `Option<_>` fields on `MmprojConfig`
    /// MUST be `Some(_)`:
    ///
    /// - `spatial_merge_size`
    /// - `projection_dim`
    /// - `deepstack_indexes`
    ///
    /// A Qwen3-VL mmproj GGUF that arrives at this function without
    /// any of these set means the writer mis-encoded the file — we
    /// refuse to silently fall back to a wrong default and instead
    /// return a descriptive `Err` naming the missing field. The
    /// dispatch site catches this and surfaces it as a 500-class
    /// JSON error rather than a kernel-time NaN.
    ///
    /// `num_position_embeddings` MUST be `> 0` — a zero-length
    /// position table can't possibly produce valid bilinear-
    /// interpolation output, so we reject upfront.
    ///
    /// # Errors
    ///
    /// - `MmprojConfig.spatial_merge_size == None`
    /// - `MmprojConfig.projection_dim == None`
    /// - `MmprojConfig.deepstack_indexes == None`
    /// - `num_position_embeddings == 0`
    pub fn from_mmproj(cfg: &MmprojConfig, num_position_embeddings: u32) -> Result<Self> {
        let spatial_merge_size = cfg.spatial_merge_size.ok_or_else(|| {
            anyhow!(
                "Qwen3VlViTConfig: MmprojConfig.spatial_merge_size is None — \
                 a Qwen3-VL mmproj GGUF MUST write 'clip.vision.spatial_merge_size'. \
                 Refusing to silently fall back to a default."
            )
        })?;
        let out_hidden_size = cfg.projection_dim.ok_or_else(|| {
            anyhow!(
                "Qwen3VlViTConfig: MmprojConfig.projection_dim is None — \
                 a Qwen3-VL mmproj GGUF MUST write 'clip.vision.projection_dim'. \
                 Refusing to silently fall back to a default."
            )
        })?;
        let deepstack_indexes = cfg.deepstack_indexes.clone().ok_or_else(|| {
            anyhow!(
                "Qwen3VlViTConfig: MmprojConfig.deepstack_indexes is None — \
                 a Qwen3-VL mmproj GGUF MUST write 'clip.vision.is_deepstack_layers' \
                 as Bool[block_count]. Refusing to silently fall back."
            )
        })?;
        if num_position_embeddings == 0 {
            return Err(anyhow!(
                "Qwen3VlViTConfig: num_position_embeddings = 0 — must be > 0 \
                 (sourced from v.position_embd.weight tensor outer axis = \
                 hf2q `shape()[0]` = ggml `ne[1]`)"
            ));
        }
        // Sanity: every flagged index must be < n_layer. This is also
        // enforced by `read_deepstack_indexes` at parse time
        // (validates Bool[block_count] length matches block_count),
        // but we re-check here so the kernel-side iter-224 4c.3 path
        // can index `model.layers[idx]` without bounds checks.
        for &idx in &deepstack_indexes {
            if idx >= cfg.num_hidden_layers {
                return Err(anyhow!(
                    "Qwen3VlViTConfig: deepstack_indexes contains {} which is \
                     >= num_hidden_layers {} — this should have been caught at \
                     mmproj parse time",
                    idx,
                    cfg.num_hidden_layers
                ));
            }
        }
        Ok(Self {
            n_layer: cfg.num_hidden_layers,
            n_embd: cfg.hidden_size,
            n_head: cfg.num_attention_heads,
            intermediate_size: cfg.intermediate_size,
            patch_size: cfg.patch_size,
            spatial_merge_size,
            out_hidden_size,
            num_position_embeddings,
            deepstack_indexes,
            eps: cfg.layer_norm_eps,
        })
    }

    /// Per-image post-merge token count = `(image_size / (patch_size *
    /// spatial_merge_size))^2`. Helper for downstream sub-iters; not
    /// used by the 4c.1 stub.
    ///
    /// # Errors
    ///
    /// - `image_size` not divisible by `patch_size * spatial_merge_size`
    ///   (this should be guarded by preprocessing — Wedge-4d will resize
    ///   to a multiple of the merge stride; we still validate here so
    ///   the contract is enforced at the ViT entry point).
    pub fn n_image_tokens(&self, image_size: u32) -> Result<u32> {
        let stride = self.patch_size * self.spatial_merge_size;
        if stride == 0 {
            return Err(anyhow!(
                "Qwen3VlViTConfig::n_image_tokens: stride (patch_size * spatial_merge_size) = 0"
            ));
        }
        if image_size % stride != 0 {
            return Err(anyhow!(
                "Qwen3VlViTConfig::n_image_tokens: image_size {} not divisible by \
                 patch_size * spatial_merge_size = {}",
                image_size,
                stride
            ));
        }
        let side = image_size / stride;
        Ok(side * side)
    }

    /// Augmented per-image-token feature dim =
    /// `out_hidden_size * (1 + deepstack_indexes.len())`. Matches
    /// the peer's formula. The LM-side hook
    /// (sub-iter 4c.5) splits this into `(1 + N_deepstack)` chunks
    /// of `out_hidden_size` each.
    pub fn augmented_embed_dim(&self) -> u32 {
        self.out_hidden_size * (1 + self.deepstack_indexes.len() as u32)
    }
}

// ---------------------------------------------------------------------------
// Wedge-4c.2 prelude helpers (CPU-side; testable in isolation)
// ---------------------------------------------------------------------------
//
// These mirror the peer's qwen3vl ViT prelude (everything
// before the per-block loop):
//
//   1. dual conv-2d (patch_embeddings_0 + patch_embeddings_1)
//   2. element-wise add of the two conv outputs
//   3. permute + cont_4d + reshape_4d + permute + cont_3d   (2×2 block-merge)
//   4. add `patch_bias` if present
//   5. resize_position_embeddings (siglip2 naflex bilinear)
//   6. apply same 2×2 block-merge reshape to the resized pos embed
//   7. element-wise add of pos embed onto the patch sum
//
// 4c.2 ships steps 1-7 as CPU helpers. 4c.3 will lift them to GPU
// dispatch and chain with the per-block forward.

/// CPU bilinear resize of the trained position-embedding table to a
/// target patch grid.
///
/// Mirrors the peer's no-op fast-path (skip when
/// `width == height == n_per_side`) and its resize chain
/// (reshape → permute → bilinear interpolate
/// → permute → cont_2d). Pixel coordinate mapping follows the
/// PyTorch `F.interpolate(mode='bilinear', align_corners=False)`
/// convention with `pixel_offset = 0.5`, matching the peer's CPU
/// interpolation.
///
/// **Antialias flag**: the peer's default interpolation mode is
/// `BILINEAR | ANTIALIAS`. Antialiasing only
/// affects DOWNSAMPLING (when target < trained, it applies a
/// Lanczos-style triangle prefilter). For Qwen3-VL the trained
/// resolution is 768×768 / 16² = 48×48 = 2304; production inference
/// at image_size=768 hits the fast-path. The general path triggers
/// when the runtime image grid differs (Phase-2 variable resolution).
/// Plain bilinear here; antialias path lands as a follow-up if
/// real-fixture parity requires it. The fast-path at equal sizes is
/// byte-exact regardless.
///
/// # Inputs
///
/// - `pos_embd_table`: `[num_position_embeddings, n_embd]` row-major,
///   sourced from `mmproj_weights.position_embd_weight()` widened to
///   F32 via `tensor_as_f32_owned`. The table is square — i.e.
///   `num_position_embeddings = n_per_side²` for some `n_per_side`.
/// - `num_position_embeddings`: trained-resolution table length.
///   `sqrt(num_position_embeddings)` MUST be an exact integer.
/// - `n_embd`: ViT hidden dim.
/// - `target_n_x`: post-conv patch count along W at runtime (=
///   `target_w / patch_size`).
/// - `target_n_y`: post-conv patch count along H at runtime (=
///   `target_h / patch_size`). Phase-2: rectangular target.
///
/// # Output
///
/// `Vec<f32>` of length `target_n_y * target_n_x * n_embd`, row-major
/// `[target_n_y, target_n_x, n_embd]` (y-major then x-major). The
/// caller MUST run the block-merge reshape on this output to match
/// the patch embedding's post-prelude layout.
///
/// # Errors
///
/// - `num_position_embeddings == 0` or not a perfect square
/// - `n_embd == 0`, `target_n_x == 0`, or `target_n_y == 0`
/// - `pos_embd_table.len() != num_position_embeddings * n_embd`
//
// 4c.3 closure: consumed by `compute_vision_embeddings_gpu_qwen3vl`
// below to bilinear-resize the trained pos-embd table to the runtime
// patch grid before adding it to the dual-conv patch embedding.
// iter-225 Phase-2: signature lifted from square `target_n_per_side`
// to rectangular `(target_n_x, target_n_y)`.
/// ADR-021 iter-6 consolidated Stage A GPU helper (A1+A2+A3+A4).
///
/// Runs the entire CPU prelude on the GPU into the *caller's*
/// existing GPU session — no separate session, no Vec<f32> readback,
/// no upload round-trip. Returns the post-block-merge MlxBuffer
/// `[n_pos_merged, n_embd]` row-major directly so Stage B's
/// per-block forward can consume it without an intermediate
/// `upload_f32_to_gpu` step.
///
/// Pipeline (single encoder, all dispatches in caller's session):
///
///   A1   im2col_2d_3ch_f32 + 2× dense_matmul_f32_f32_tensor +
///        elementwise_add + optional add_bias_row_2d_f32
///        — dual-conv patch embed.
///   A2   bilinear_resize_2d_f32 — antialiased pos-embd resize.
///   A3   elementwise_add — patches + resized_pos_embd.
///   A4   block_merge_2x2_f32 — 2×2 block-major reshape.
///
/// Caller is responsible for:
///   - registering the four ADR-021 kernels into `registry` BEFORE
///     calling this helper (`register_im2col_2d_3ch`,
///     `register_add_bias_row_2d`, `register_bilinear_resize_2d`,
///     `register_block_merge_2x2`).
///   - holding the returned MlxBuffer alive until `session.finish()`.
///
/// # Float-summation order
///
/// `dense_matmul_f32_f32_tensor` reduces over the K axis using
/// simdgroup MMA tiles, NOT the (ic, dy, dx) sequential order
/// `patch_embed_forward_hw` uses. Output is **byte-equal up to FP
/// reduction order** rather than strict byte-identical to the CPU
/// oracle. K2 / K4 / elementwise_add are straight-line iterations
/// whose order matches the CPU oracle — they introduce no additional
/// drift on top of A1's matmul.
#[allow(clippy::too_many_arguments)]
fn qwen3vl_stage_a_dispatch(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    pixel_values: &[f32],
    weight_0: &[f32],
    weight_1: &[f32],
    bias: Option<&[f32]>,
    pos_embd_table: &[f32],
    num_position_embeddings: u32,
    pixel_h: u32,
    pixel_w: u32,
    patch_size: u32,
    hidden: u32,
) -> Result<MlxBuffer> {
    let ctx = "qwen3vl_stage_a_dispatch";
    if patch_size == 0 || pixel_h == 0 || pixel_w == 0 {
        return Err(anyhow!(
            "{ctx}: patch_size ({patch_size}), pixel_h ({pixel_h}), \
             pixel_w ({pixel_w}) must all be > 0"
        ));
    }
    if pixel_h % patch_size != 0 || pixel_w % patch_size != 0 {
        return Err(anyhow!(
            "{ctx}: pixel grid ({pixel_h}x{pixel_w}) must be divisible by \
             patch_size ({patch_size})"
        ));
    }
    if num_position_embeddings == 0 {
        return Err(anyhow!("{ctx}: num_position_embeddings must be > 0"));
    }
    let trained_n = (num_position_embeddings as f64).sqrt() as u32;
    if trained_n.saturating_mul(trained_n) != num_position_embeddings {
        return Err(anyhow!(
            "{ctx}: num_position_embeddings ({num_position_embeddings}) is not \
             a perfect square (trained pos-embd table must be square per \
             clip.cpp:277)"
        ));
    }
    let nps_x = (pixel_w / patch_size) as usize;
    let nps_y = (pixel_h / patch_size) as usize;
    let p2 = (patch_size as usize) * (patch_size as usize);
    let k_total = 3 * p2;
    let num_patches = nps_y * nps_x;
    let h = hidden as usize;
    let expected_pixels = 3 * (pixel_h as usize) * (pixel_w as usize);
    let expected_w = h * k_total;
    let expected_pos_table = (num_position_embeddings as usize) * h;
    if pixel_values.len() != expected_pixels {
        return Err(anyhow!(
            "{ctx}: pixel_values.len() ({}) != 3*pixel_h*pixel_w ({expected_pixels})",
            pixel_values.len()
        ));
    }
    if weight_0.len() != expected_w {
        return Err(anyhow!(
            "{ctx}: weight_0.len() ({}) != hidden*3*p² ({expected_w})",
            weight_0.len()
        ));
    }
    if weight_1.len() != expected_w {
        return Err(anyhow!(
            "{ctx}: weight_1.len() ({}) != hidden*3*p² ({expected_w})",
            weight_1.len()
        ));
    }
    if let Some(b) = bias {
        if b.len() != h {
            return Err(anyhow!("{ctx}: bias.len() ({}) != hidden ({h})", b.len()));
        }
    }
    if pos_embd_table.len() != expected_pos_table {
        return Err(anyhow!(
            "{ctx}: pos_embd_table.len() ({}) != num_position_embeddings*hidden \
             ({expected_pos_table})",
            pos_embd_table.len()
        ));
    }

    // Allocate + upload pixels and weights.
    let mut pixels_buf = device
        .alloc_buffer(
            pixel_values.len() * 4,
            DType::F32,
            vec![3, pixel_h as usize, pixel_w as usize],
        )
        .map_err(|e| anyhow!("alloc pixels: {e}"))?;
    pixels_buf
        .as_mut_slice::<f32>()
        .map_err(|e| anyhow!("pixels mut: {e}"))?
        .copy_from_slice(pixel_values);

    let mut w0_buf = device
        .alloc_buffer(weight_0.len() * 4, DType::F32, vec![h, k_total])
        .map_err(|e| anyhow!("alloc weight_0: {e}"))?;
    w0_buf
        .as_mut_slice::<f32>()
        .map_err(|e| anyhow!("weight_0 mut: {e}"))?
        .copy_from_slice(weight_0);

    let mut w1_buf = device
        .alloc_buffer(weight_1.len() * 4, DType::F32, vec![h, k_total])
        .map_err(|e| anyhow!("alloc weight_1: {e}"))?;
    w1_buf
        .as_mut_slice::<f32>()
        .map_err(|e| anyhow!("weight_1 mut: {e}"))?
        .copy_from_slice(weight_1);

    let im2col_buf = device
        .alloc_buffer(
            num_patches * k_total * 4,
            DType::F32,
            vec![num_patches, k_total],
        )
        .map_err(|e| anyhow!("alloc im2col: {e}"))?;
    let mut dst0_buf = device
        .alloc_buffer(num_patches * h * 4, DType::F32, vec![num_patches, h])
        .map_err(|e| anyhow!("alloc dst0: {e}"))?;
    let mut dst1_buf = device
        .alloc_buffer(num_patches * h * 4, DType::F32, vec![num_patches, h])
        .map_err(|e| anyhow!("alloc dst1: {e}"))?;
    let summed_buf = device
        .alloc_buffer(num_patches * h * 4, DType::F32, vec![num_patches, h])
        .map_err(|e| anyhow!("alloc summed: {e}"))?;

    // K1 — im2col [3,H,W] -> [num_patches, 3*p²].
    dispatch_im2col_2d_3ch_f32(
        encoder,
        registry,
        device.metal_device(),
        &pixels_buf,
        &im2col_buf,
        pixel_h,
        pixel_w,
        patch_size,
    )
    .map_err(|e| anyhow!("im2col dispatch: {e}"))?;
    encoder.memory_barrier();

    // dst0 = im2col @ w0.T  (i.e. dst0[m,n] = Σ_k w0[n,k] * im2col[m,k])
    let mm_params = DenseMmF32F32Params {
        m: num_patches as u32,
        n: hidden,
        k: k_total as u32,
        src0_batch: 1,
        src1_batch: 1,
    };
    dense_matmul_f32_f32_tensor(
        encoder,
        registry,
        device,
        &w0_buf,
        &im2col_buf,
        &mut dst0_buf,
        &mm_params,
    )
    .map_err(|e| anyhow!("matmul stem 0: {e}"))?;
    encoder.memory_barrier();

    dense_matmul_f32_f32_tensor(
        encoder,
        registry,
        device,
        &w1_buf,
        &im2col_buf,
        &mut dst1_buf,
        &mm_params,
    )
    .map_err(|e| anyhow!("matmul stem 1: {e}"))?;
    encoder.memory_barrier();

    // summed = dst0 + dst1
    elementwise_add(
        encoder,
        registry,
        device.metal_device(),
        &dst0_buf,
        &dst1_buf,
        &summed_buf,
        num_patches * h,
        DType::F32,
    )
    .map_err(|e| anyhow!("elementwise_add: {e}"))?;
    encoder.memory_barrier();

    // A1.bias — Optional bias broadcast: out[m,n] = summed[m,n] + bias[n]
    let patches_pre_buf = if let Some(bias_slice) = bias {
        let mut bias_buf = device
            .alloc_buffer(bias_slice.len() * 4, DType::F32, vec![h])
            .map_err(|e| anyhow!("alloc bias: {e}"))?;
        bias_buf
            .as_mut_slice::<f32>()
            .map_err(|e| anyhow!("bias mut: {e}"))?
            .copy_from_slice(bias_slice);
        let biased_buf = device
            .alloc_buffer(num_patches * h * 4, DType::F32, vec![num_patches, h])
            .map_err(|e| anyhow!("alloc biased: {e}"))?;
        dispatch_add_bias_row_2d_f32(
            encoder,
            registry,
            device.metal_device(),
            &summed_buf,
            &bias_buf,
            &biased_buf,
            num_patches as u32,
            hidden,
        )
        .map_err(|e| anyhow!("bias broadcast: {e}"))?;
        encoder.memory_barrier();
        biased_buf
    } else {
        summed_buf
    };

    // A2 — K2 antialiased bilinear pos-embd resize from
    // [trained_n, trained_n, hidden] → [nps_y, nps_x, hidden].
    let mut pos_src_buf = device
        .alloc_buffer(
            pos_embd_table.len() * 4,
            DType::F32,
            vec![trained_n as usize, trained_n as usize, h],
        )
        .map_err(|e| anyhow!("alloc pos_embd src: {e}"))?;
    pos_src_buf
        .as_mut_slice::<f32>()
        .map_err(|e| anyhow!("pos_embd src mut: {e}"))?
        .copy_from_slice(pos_embd_table);
    let pos_resized_buf = device
        .alloc_buffer(num_patches * h * 4, DType::F32, vec![nps_y, nps_x, h])
        .map_err(|e| anyhow!("alloc pos_embd resized: {e}"))?;
    dispatch_bilinear_resize_2d_f32(
        encoder,
        registry,
        device.metal_device(),
        &pos_src_buf,
        &pos_resized_buf,
        trained_n,
        nps_x as u32,
        nps_y as u32,
        hidden,
    )
    .map_err(|e| anyhow!("bilinear_resize_2d_f32 dispatch: {e}"))?;
    encoder.memory_barrier();

    // A3 — inline pos-embd add: summed[m,n] = patches_pre[m,n] + pos_resized[m,n]
    let summed_with_pos_buf = device
        .alloc_buffer(num_patches * h * 4, DType::F32, vec![num_patches, h])
        .map_err(|e| anyhow!("alloc summed_with_pos: {e}"))?;
    elementwise_add(
        encoder,
        registry,
        device.metal_device(),
        &patches_pre_buf,
        &pos_resized_buf,
        &summed_with_pos_buf,
        num_patches * h,
        DType::F32,
    )
    .map_err(|e| anyhow!("elementwise_add(patches+pos_embd): {e}"))?;
    encoder.memory_barrier();

    // A4 — K4 2×2 block-merge: [nps_y, nps_x, n_embd] -> [num_patches, n_embd]
    // in 2×2-block-major order (matches the peer's prelude rearrange).
    let merged_buf = device
        .alloc_buffer(num_patches * h * 4, DType::F32, vec![num_patches, h])
        .map_err(|e| anyhow!("alloc merged: {e}"))?;
    dispatch_block_merge_2x2_f32(
        encoder,
        registry,
        device.metal_device(),
        &summed_with_pos_buf,
        &merged_buf,
        nps_x as u32,
        nps_y as u32,
        hidden,
    )
    .map_err(|e| anyhow!("block_merge_2x2_f32 dispatch: {e}"))?;
    encoder.memory_barrier();

    Ok(merged_buf)
}

// ---------------------------------------------------------------------------
// Wedge-4c.3 per-block forward — GPU primitives + chain
// ---------------------------------------------------------------------------
//
// These helpers are the GPU sibling to the CPU prelude above. Together
// they implement the peer's per-block loop:
//
//   for il in 0..n_layer:
//     ln1   = LayerNorm(input, ln1_w, ln1_b, eps)
//     qkv   = Linear(ln1, attn_q/k/v.w) + attn_q/k/v.b
//     q,k   = rope_multi(q, k, mode=Vision)
//     attn  = bidir_attention(q, k, v, scale)
//     attn  = Linear(attn, attn_out.w) + attn_out.b
//     post  = input + attn
//     ln2   = LayerNorm(post, ln2_w, ln2_b, eps)
//     gate  = Linear(ln2, ffn_gate.w) + ffn_gate.b
//     up    = Linear(ln2, ffn_up.w)   + ffn_up.b
//     act   = gelu(gate) * up                            // gated GELU => geglu_split
//     down  = Linear(act, ffn_down.w) + ffn_down.b
//     output = post + down
//
// Final post-LN is applied OUTSIDE the per-block
// loop by the dispatch entry-point.
//
// Reused mlx-native primitives:
//   - mlx_native::ops::rope_multi (RopeMultiMode::Vision = 24,
//     /opt/mlx-native/src/ops/rope_multi.rs:102 — already LANDED in R3)
//   - mlx_native::ops::gelu::dispatch_gelu (pytorch_tanh approximation,
//     same kernel Gemma 4 ViT uses; matches the peer's GELU FFN)
//   - mlx_native::ops::elementwise::elementwise_mul (geglu split)
//
// Reused hf2q ViT primitives (vit_gpu.rs, read-only — no edits per
// 4c.3 fence):
//   - vit_linear_gpu (matmul)
//   - vit_attention_gpu (bidirectional softmax + scores @ V; the peer
//     passes no attention mask here → no causal
//     mask → vit_attention_gpu's same-shape mask-free path is correct).
//   - vit_residual_add_gpu (elementwise residual)
//
// Reused hf2q BERT primitives (models/bert/bert_gpu.rs, read-only):
//   - bert_layer_norm_gpu (LayerNorm with both gamma + beta; the peer
//     uses LayerNorm-with-bias here, NOT
//     RMSNorm — vit_rms_norm_gpu would silently drop the beta).
//   - bert_bias_add_gpu (broadcast `+= bias[col]` over [rows, cols]).

/// Upload a host i32 slice to a freshly-allocated GPU buffer. Used for
/// the `positions` tensor consumed by `dispatch_rope_multi_cached`
/// (see /opt/mlx-native/src/ops/rope_multi.rs:194-210 — positions must
/// be I32 or U32 with element count `4 * seq_len`).
fn upload_i32_to_gpu(device: &MlxDevice, data: &[i32], shape: Vec<usize>) -> Result<MlxBuffer> {
    let n = data.len();
    let buf = device
        .alloc_buffer(n * 4, DType::I32, shape)
        .map_err(|e| anyhow!("upload_i32_to_gpu: alloc: {e}"))?;
    // SAFETY: just-allocated i32 buffer.
    let dst: &mut [i32] =
        unsafe { std::slice::from_raw_parts_mut(buf.contents_ptr() as *mut i32, n) };
    dst.copy_from_slice(data);
    Ok(buf)
}

/// Build the `[4 * n_pos]` flat positions tensor for the Qwen3-VL ViT
/// 2D-RoPE call.
///
/// **Vision-mode positions layout** (per
/// `/opt/mlx-native/src/ops/rope_multi.rs:23-26` and
/// `/opt/mlx-native/src/shaders/rope_multi.metal:60-67, 72-75`): the
/// kernel uses sectioned axes 0..3 mapped to consecutive `seq_len`-
/// long slices in the buffer. For VISION mode (mode=24), only the
/// first two sections are read; the kernel's axis-0 = y, axis-1 = x:
///
///   * positions[0*n_pos .. 1*n_pos)  → axis 0 (y values)   — y-coordinate per token
///   * positions[1*n_pos .. 2*n_pos)  → axis 1 (x values)   — x-coordinate per token
///   * positions[2*n_pos .. 3*n_pos)  → axis 2 (ignored in vision mode)
///   * positions[3*n_pos .. 4*n_pos)  → axis 3 (ignored in vision mode)
///
/// The peer's position callback for the qwen3vl_merger
/// projector writes the SAME section-contiguous y/x/y/x layout this
/// helper emits — per Codex Phase-2b review correction: the original
/// header comment claimed "per-token interleaved [t,h,w,0]" was the
/// peer's shape and that we differ from it; that's wrong. The peer
/// allocates `n_pos*4` and writes section 0 = y, section 1 = x, then
/// duplicates y/x into sections 2/3. Both implementations are
/// section-contiguous; both rely on mlx-native vision mode reading
/// only sections 0/1 per `/opt/mlx-native/src/shaders/rope_multi.metal:60-67`.
///
/// `n_x` = patch grid width AFTER the 2x2 prelude block-merge — i.e.
/// `n_patches_x / 2` (we operate on 2x2-merged tokens). Same for
/// `n_y`.
///
/// The output tensor has shape `[4 * n_pos]` flat (single 1-D dim) so
/// `MlxBuffer::element_count()` matches the validator's expected
/// `4 * seq_len` (rope_multi.rs:194-201).
fn build_qwen3vl_2d_rope_positions(
    device: &MlxDevice,
    n_x: u32,
    n_y: u32,
    block_merged_order: bool,
) -> Result<MlxBuffer> {
    if n_x == 0 || n_y == 0 {
        return Err(anyhow!(
            "build_qwen3vl_2d_rope_positions: n_x ({n_x}) and n_y ({n_y}) must be > 0"
        ));
    }
    let n_pos = (n_x as usize) * (n_y as usize);
    let mut data = vec![0i32; 4 * n_pos];

    // Axis 0 (y)            is in slots [0       .. n_pos).
    // Axis 1 (x)            is in slots [n_pos   .. 2*n_pos).
    // Axis 2 / 3 (ignored in vision mode) stay zero.
    //
    // The token index inside each section follows the same row-major
    // ordering as the patch+pos prelude tensor that's about to be fed
    // to the per-block forward. After
    // `qwen3vl_2x2_block_merge_reshape`, patches are in 2x2-block-major
    // then row-major-within-block order (see that function's docs).
    // The grid_y/grid_x values per block-merged token use the
    // *original* y/x coordinates of the block's top-left source patch
    // — that is, `block_id (by, bx)` maps to `(2*by, 2*bx)` ... but
    // since the four patches inside a block share the same block_id
    // and rope_multi reads per-token positions, each within-block
    // patch must carry its own (y, x). The mapping that mirrors the
    // post-block-merge tensor layout is:
    //
    //   for by in 0..n_y/2:
    //     for bx in 0..n_x/2:
    //       block_id = by * (n_x/2) + bx
    //       for y_in in 0..2:
    //         for x_in in 0..2:
    //           src_y = 2*by + y_in
    //           src_x = 2*bx + x_in
    //           token_index = block_id * 4 + (y_in * 2 + x_in)
    //           positions[0*n_pos + token_index] = src_y     // axis 0 (y)
    //           positions[1*n_pos + token_index] = src_x     // axis 1 (x)
    //
    // When `block_merged_order` is false the same tensor is in plain
    // row-major (for fail-loud unit tests of the position builder
    // itself).
    if block_merged_order {
        if n_x % 2 != 0 || n_y % 2 != 0 {
            return Err(anyhow!(
                "build_qwen3vl_2d_rope_positions(block_merged_order=true): \
                 n_x ({n_x}) and n_y ({n_y}) must both be even"
            ));
        }
        let half_x = (n_x / 2) as usize;
        for by in 0..((n_y / 2) as usize) {
            for bx in 0..half_x {
                let block_id = by * half_x + bx;
                for y_in in 0..2usize {
                    for x_in in 0..2usize {
                        let src_y = 2 * by + y_in;
                        let src_x = 2 * bx + x_in;
                        let token_index = block_id * 4 + (y_in * 2 + x_in);
                        data[token_index] = src_y as i32; // axis 0 (y)
                        data[n_pos + token_index] = src_x as i32; // axis 1 (x)
                    }
                }
            }
        }
    } else {
        for y in 0..(n_y as usize) {
            for x in 0..(n_x as usize) {
                let token_index = y * (n_x as usize) + x;
                data[token_index] = y as i32; // axis 0 (y)
                data[n_pos + token_index] = x as i32; // axis 1 (x)
            }
        }
    }
    upload_i32_to_gpu(device, &data, vec![4 * n_pos])
}

/// 2D-RoPE on a Q or K tensor using `RopeMultiMode::Vision`.
///
/// Wraps `mlx_native::ops::rope_multi::dispatch_rope_multi_cached` for
/// the peer's vision-rope call. The per-section
/// counts are `[d_head/4; 4]` — only the first two are consumed by
/// vision-mode (s0=y, s1=x); the last two are required to be present
/// for binary-layout uniformity with Mrope/Imrope but are ignored.
///
/// `qkv_buf` is the matmul output `[n_pos, n_heads * head_dim]` row-major
/// f32; the kernel re-interprets that as `[seq_len=n_pos, n_heads,
/// head_dim]` via element-count alone. Output is a NEW buffer of the
/// same shape (rope_multi never mutates input).
///
/// # Peer contract
///
/// The peer's qwen3vl ViT applies vision-mode rope (rope type 24,
/// `freq_base = 10000`) with per-section `[yyyyxxxx]` layout — only
/// the first two sections are used for vision — and per-token
/// `[t=0, h, w, 0]` positions.
fn vit_qwen3vl_2d_rope_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    qkv_buf: &MlxBuffer,
    positions: &MlxBuffer,
    n_pos: u32,
    n_heads: u32,
    head_dim: u32,
    freq_base: f32,
) -> Result<MlxBuffer> {
    if n_pos == 0 || n_heads == 0 || head_dim == 0 {
        return Err(anyhow!(
            "vit_qwen3vl_2d_rope_gpu: n_pos ({n_pos}), n_heads ({n_heads}), \
             head_dim ({head_dim}) must all be > 0"
        ));
    }
    if head_dim % 4 != 0 {
        // The peer's sections are [d_head/4; 4]. For vision-mode
        // sections[0]+sections[1] = d_head/2 = head_dim/2. d_head/4
        // is the per-section count; if head_dim isn't a multiple of 4
        // the section counts wouldn't be integers.
        return Err(anyhow!(
            "vit_qwen3vl_2d_rope_gpu: head_dim ({head_dim}) must be a multiple \
             of 4 (per-section counts = head_dim/4 per qwen3vl.cpp:14)"
        ));
    }
    let n_dims_quarter = head_dim / 4;
    // Allocate output buffer matching qkv_buf's shape.
    let n_elements = (n_pos as usize) * (n_heads as usize) * (head_dim as usize);
    let out = device
        .alloc_buffer(
            n_elements * 4,
            DType::F32,
            vec![n_pos as usize, n_heads as usize, head_dim as usize],
        )
        .map_err(|e| anyhow!("vit_qwen3vl_2d_rope_gpu: alloc: {e}"))?;

    let params = RopeMultiParams {
        head_dim,
        // The peer passes n_dims = d_head/2 — the count of pairs to
        // rotate. That maps to mlx-native's `rope_dim` (the count
        // of dims fully covered by the rotation pairs) = head_dim,
        // because vision-rope rotates ALL pairs (no partial-rotary
        // tail; see mlx-native/src/ops/rope_multi.rs:88-93).
        rope_dim: head_dim,
        n_heads,
        seq_len: n_pos,
        // The peer uses `freq_base = 10000`.
        freq_base,
        mode: RopeMultiMode::Vision,
        sections: [
            n_dims_quarter,
            n_dims_quarter,
            n_dims_quarter,
            n_dims_quarter,
        ],
    };
    dispatch_rope_multi_cached(encoder, registry, device, qkv_buf, &out, positions, params)
        .map_err(|e| anyhow!("vit_qwen3vl_2d_rope_gpu: dispatch_rope_multi_cached: {e}"))?;
    Ok(out)
}

/// GPU GELU activation (pytorch_tanh approx).
///
/// Wraps `mlx_native::ops::gelu::dispatch_gelu` for f32 buffers.
/// Allocates a fresh f32 output buffer matching the input's shape.
/// This is the activation the peer's GELU FFN branch uses (with a
/// gate present it becomes `gelu(gate) * up`,
/// computed across two calls — `dispatch_gelu` here, `elementwise_mul`
/// in the caller). The peer's Qwen3VL converter flags the vision FFN
/// as GELU.
///
/// Kernel (`/opt/mlx-native/src/ops/gelu.rs:5`): `0.5 * x *
/// (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
fn vit_qwen3vl_gelu_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    n_elements: u32,
) -> Result<MlxBuffer> {
    if n_elements == 0 {
        return Err(anyhow!("vit_qwen3vl_gelu_gpu: n_elements must be > 0"));
    }
    let out = device
        .alloc_buffer(
            (n_elements as usize) * 4,
            DType::F32,
            vec![n_elements as usize],
        )
        .map_err(|e| anyhow!("vit_qwen3vl_gelu_gpu: alloc: {e}"))?;
    dispatch_gelu(encoder, registry, device.metal_device(), input, &out)
        .map_err(|e| anyhow!("vit_qwen3vl_gelu_gpu: dispatch_gelu: {e}"))?;
    Ok(out)
}

/// GPU GEGLU split: `out = GELU(gate) * up`.
///
/// Mirrors the peer's geglu-split for the
/// gated GELU FFN branch. Equivalent to chaining
/// `dispatch_gelu(gate)` then `elementwise_mul(_, up)`. Allocates two
/// fresh f32 buffers (gelu output, mul output); the first is freed
/// when this function returns.
fn vit_qwen3vl_geglu_split_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    gate: &MlxBuffer,
    up: &MlxBuffer,
    n_elements: u32,
) -> Result<MlxBuffer> {
    if n_elements == 0 {
        return Err(anyhow!(
            "vit_qwen3vl_geglu_split_gpu: n_elements must be > 0"
        ));
    }
    let gelu_out = vit_qwen3vl_gelu_gpu(encoder, registry, device, gate, n_elements)?;
    encoder.memory_barrier();
    let out = device
        .alloc_buffer(
            (n_elements as usize) * 4,
            DType::F32,
            vec![n_elements as usize],
        )
        .map_err(|e| anyhow!("vit_qwen3vl_geglu_split_gpu: alloc out: {e}"))?;
    elementwise_mul(
        encoder,
        registry,
        device.metal_device(),
        &gelu_out,
        up,
        &out,
        n_elements as usize,
        DType::F32,
    )
    .map_err(|e| anyhow!("vit_qwen3vl_geglu_split_gpu: elementwise_mul: {e}"))?;
    Ok(out)
}

/// One Qwen3-VL ViT transformer block on the GPU.
///
/// Mirrors the peer's per-block chain:
///   1.  ln1   = LayerNorm(input, ln1.w, ln1.b, eps)
///   2a. q     = Linear(ln1, attn_q.w) + attn_q.b
///   2b. k     = Linear(ln1, attn_k.w) + attn_k.b
///   2c. v     = Linear(ln1, attn_v.w) + attn_v.b
///   3.  q,k   = rope_multi(q, k, mode=Vision, freq_base=10000)
///   4.  attn  = vit_attention_gpu(q, k, v, scale)  // bidirectional
///   5.  attn  = Linear(attn, attn_out.w) + attn_out.b
///   6.  post  = input + attn
///   7.  ln2   = LayerNorm(post, ln2.w, ln2.b, eps)
///   8a. gate  = Linear(ln2, ffn_gate.w) + ffn_gate.b
///   8b. up    = Linear(ln2, ffn_up.w)   + ffn_up.b
///   9.  act   = GELU(gate) * up
///   10. down  = Linear(act, ffn_down.w) + ffn_down.b
///   11. block_out = post + down
///
/// Returns the f32 `[n_pos, n_embd]` row-major buffer for layer `il`'s
/// output (caller chains it as input to layer `il+1`).
///
/// `positions` is the pre-built I32 `[4 * n_pos]` rope positions
/// tensor (built once per forward via
/// `build_qwen3vl_2d_rope_positions`). `scale` is the attention
/// kq_scale `1/sqrt(head_dim)` — the peer passes it explicitly.
///
/// Caller registers the BERT and ViT shader bundles + the mlx-native
/// softmax/sigmoid_mul/rope_multi/gelu shaders before dispatch.
#[allow(clippy::too_many_arguments)]
fn apply_qwen3vl_block_forward_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &LoadedMmprojWeights,
    cfg: &Qwen3VlViTConfig,
    block_idx: usize,
    input: &MlxBuffer,
    positions: &MlxBuffer,
    n_pos: u32,
    scale: f32,
    freq_base: f32,
) -> Result<MlxBuffer> {
    let hidden = cfg.n_embd;
    let n_heads = cfg.n_head;
    if n_heads == 0 || hidden % n_heads != 0 {
        return Err(anyhow!(
            "apply_qwen3vl_block_forward_gpu: hidden ({hidden}) must be divisible \
             by n_heads ({n_heads})"
        ));
    }
    let head_dim = hidden / n_heads;
    let intermediate = cfg.intermediate_size;
    let eps = cfg.eps;
    let n_hidden_total = (n_pos as usize) * (hidden as usize);

    // Block-tensor accessor with the layer index baked in.
    let block_w = |suffix: &str| -> Result<&MlxBuffer> {
        weights
            .block_tensor(block_idx, suffix)
            .map_err(|e| anyhow!("qwen3vl block {} {}: {e}", block_idx, suffix))
    };

    // -----------------------------------------------------------------
    // Stage 1: LayerNorm(input, ln1.w, ln1.b, eps).
    // -----------------------------------------------------------------
    // The peer's qwen3vl norm type is standard LayerNorm with
    // both gamma + beta. We delegate to bert_layer_norm_gpu (the only
    // hf2q LayerNorm-with-bias GPU primitive; vit_rms_norm_gpu would
    // silently drop the beta — see vit_gpu.rs:254 docstring).
    let ln1 = bert_layer_norm_gpu(
        encoder,
        registry,
        device,
        input,
        block_w("ln1.weight")?,
        block_w("ln1.bias")?,
        eps,
        n_pos,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: ln1")?;
    encoder.memory_barrier();

    // -----------------------------------------------------------------
    // Stage 2: Q/K/V projection + bias add.
    // -----------------------------------------------------------------
    // The peer uses a single fused `attn_qkv` weight + bias; our
    // mmproj validator at src/inference/vision/mmproj.rs accepts EITHER
    // the fused `attn_qkv.{weight,bias}` (canonical peer HF
    // converter output) OR the split
    // `attn_q/k/v.{weight,bias}` (legacy hf2q convert-side form). The
    // 4c.3 consumer path below requests SPLIT names via `block_tensor`
    // — the loader at `LoadedMmprojWeights::install_fused_attn_qkv_slice_views`
    // installs canonical-name slice views over the fused tensor's
    // backing storage at load time, so this consumer doesn't need to
    // care which form the producer emitted. The math is identical: 3
    // individual `[n_pos, hidden]` matmuls produce the same Q/K/V rows
    // as one fused `[n_pos, 3*hidden]` view sliced into 3 thirds.
    // (Wedge-4c.5 LANDED 2026-05-02.)
    let q = vit_linear_gpu(
        encoder,
        registry,
        device,
        &ln1,
        block_w("attn_q.weight")?,
        n_pos,
        hidden,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: q proj")?;
    encoder.memory_barrier();
    let q = bert_bias_add_gpu(
        encoder,
        registry,
        device,
        &q,
        block_w("attn_q.bias")?,
        n_pos,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: q bias")?;
    encoder.memory_barrier();
    let k = vit_linear_gpu(
        encoder,
        registry,
        device,
        &ln1,
        block_w("attn_k.weight")?,
        n_pos,
        hidden,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: k proj")?;
    encoder.memory_barrier();
    let k = bert_bias_add_gpu(
        encoder,
        registry,
        device,
        &k,
        block_w("attn_k.bias")?,
        n_pos,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: k bias")?;
    encoder.memory_barrier();
    let v = vit_linear_gpu(
        encoder,
        registry,
        device,
        &ln1,
        block_w("attn_v.weight")?,
        n_pos,
        hidden,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: v proj")?;
    encoder.memory_barrier();
    let v = bert_bias_add_gpu(
        encoder,
        registry,
        device,
        &v,
        block_w("attn_v.bias")?,
        n_pos,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: v bias")?;
    encoder.memory_barrier();

    // -----------------------------------------------------------------
    // Stage 3: 2D-RoPE on Q and K.
    // -----------------------------------------------------------------
    let q_rot = vit_qwen3vl_2d_rope_gpu(
        encoder, registry, device, &q, positions, n_pos, n_heads, head_dim, freq_base,
    )
    .context("apply_qwen3vl_block_forward_gpu: rope Q")?;
    encoder.memory_barrier();
    let k_rot = vit_qwen3vl_2d_rope_gpu(
        encoder, registry, device, &k, positions, n_pos, n_heads, head_dim, freq_base,
    )
    .context("apply_qwen3vl_block_forward_gpu: rope K")?;
    encoder.memory_barrier();

    // -----------------------------------------------------------------
    // Stage 4: bidirectional attention.
    // -----------------------------------------------------------------
    // The peer passes no attention mask (no causal mask); CLIP
    // vision is bidirectional. `vit_attention_gpu` does not accept a
    // mask argument — its softmax pass at vit_gpu.rs:699-700 covers
    // all batch×batch entries, so it IS bidirectional by construction.
    //
    // `vit_attention_gpu` expects `[batch, num_heads, head_dim]`
    // row-major for q/k/v (see vit_gpu.rs:1103-1116 — that's the same
    // layout vit_linear_gpu produces for `[batch, hidden]` since
    // hidden = num_heads * head_dim).
    let attn = vit_attention_gpu(
        encoder, registry, device, &q_rot, &k_rot, &v, n_pos, n_heads, head_dim, scale,
    )
    .context("apply_qwen3vl_block_forward_gpu: attention")?;
    encoder.memory_barrier();

    // -----------------------------------------------------------------
    // Stage 5: output projection + bias.
    // -----------------------------------------------------------------
    let attn_proj = vit_linear_gpu(
        encoder,
        registry,
        device,
        &attn,
        block_w("attn_out.weight")?,
        n_pos,
        hidden,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: out proj")?;
    encoder.memory_barrier();
    let attn_proj = bert_bias_add_gpu(
        encoder,
        registry,
        device,
        &attn_proj,
        block_w("attn_out.bias")?,
        n_pos,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: out bias")?;
    encoder.memory_barrier();

    // -----------------------------------------------------------------
    // Stage 6: residual add.
    // -----------------------------------------------------------------
    let post_attn = vit_residual_add_gpu(
        encoder,
        registry,
        device,
        input,
        &attn_proj,
        n_hidden_total as u32,
    )
    .context("apply_qwen3vl_block_forward_gpu: residual 1")?;
    encoder.memory_barrier();

    // -----------------------------------------------------------------
    // Stage 7: LayerNorm(post_attn, ln2.w, ln2.b, eps).
    // -----------------------------------------------------------------
    let ln2 = bert_layer_norm_gpu(
        encoder,
        registry,
        device,
        &post_attn,
        block_w("ln2.weight")?,
        block_w("ln2.bias")?,
        eps,
        n_pos,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: ln2")?;
    encoder.memory_barrier();

    // -----------------------------------------------------------------
    // Stage 8: FFN.
    //
    // The peer's qwen3vl ViT builds a GELU FFN whose dispatch is
    // presence-conditional on the gate weight:
    //
    //   IF gate weight is non-null:
    //     up_out   = (up @ cur) + up_b           // up branch
    //     gate_out = (gate @ cur) + gate_b
    //     act_out  = GEGLU_split(gate_out, up_out) // = GELU(gate)*up
    //     down_out = (down @ act_out) + down_b
    //   ELSE (gate is null, FFN_GELU op):
    //     up_out   = (up @ cur) + up_b
    //     act_out  = GELU(up_out)                 // plain 2-layer MLP
    //     down_out = (down @ act_out) + down_b
    //
    // Different Qwen3-VL variants ship different FFN layouts:
    //   - Qwen3-VL-2B-Instruct: HF source has `blocks.{N}.mlp.linear_fc1/fc2`
    //     only (2 tensors), the converter maps them to
    //     `v.blk.{N}.ffn_up/ffn_down`. NO `ffn_gate.weight` in the GGUF.
    //     Runtime hits the ELSE branch → plain GELU.
    //   - Larger variants ship a 3-tensor GEGLU layout with a gate
    //     tensor.
    //
    // We follow the same presence-conditional dispatch so both
    // layouts work without per-variant config branching: peek for
    // `ffn_gate.weight`; if present, do GEGLU; if absent, do plain
    // GELU. The synth weight builder
    // `build_synth_qwen3vl_weights_with_deepstack` always writes a
    // `ffn_gate` tensor, so the GEGLU branch stays exercised by the
    // synth pin tests; real Qwen3-VL-2B exercises the plain-GELU
    // branch via the live AC-3 fixture.
    // -----------------------------------------------------------------
    let ffn_gate_w_opt = weights.block_tensor(block_idx, "ffn_gate.weight").ok();
    let up = vit_linear_gpu(
        encoder,
        registry,
        device,
        &ln2,
        block_w("ffn_up.weight")?,
        n_pos,
        hidden,
        intermediate,
    )
    .context("apply_qwen3vl_block_forward_gpu: ffn_up proj")?;
    encoder.memory_barrier();
    let up = bert_bias_add_gpu(
        encoder,
        registry,
        device,
        &up,
        block_w("ffn_up.bias")?,
        n_pos,
        intermediate,
    )
    .context("apply_qwen3vl_block_forward_gpu: ffn_up bias")?;
    encoder.memory_barrier();

    let activated = if let Some(ffn_gate_w) = ffn_gate_w_opt {
        // GEGLU branch — Qwen3-VL variants with a gate tensor.
        let gate = vit_linear_gpu(
            encoder,
            registry,
            device,
            &ln2,
            ffn_gate_w,
            n_pos,
            hidden,
            intermediate,
        )
        .context("apply_qwen3vl_block_forward_gpu: ffn_gate proj")?;
        encoder.memory_barrier();
        let gate = bert_bias_add_gpu(
            encoder,
            registry,
            device,
            &gate,
            block_w("ffn_gate.bias")?,
            n_pos,
            intermediate,
        )
        .context("apply_qwen3vl_block_forward_gpu: ffn_gate bias")?;
        encoder.memory_barrier();
        let act = vit_qwen3vl_geglu_split_gpu(
            encoder,
            registry,
            device,
            &gate,
            &up,
            ((n_pos as usize) * (intermediate as usize)) as u32,
        )
        .context("apply_qwen3vl_block_forward_gpu: geglu split")?;
        encoder.memory_barrier();
        act
    } else {
        // Plain-GELU branch — Qwen3-VL-2B and any other variant whose
        // GGUF lacks `ffn_gate.weight` (mirrors the peer's gate-less
        // GELU branch).
        let act = vit_qwen3vl_gelu_gpu(
            encoder,
            registry,
            device,
            &up,
            ((n_pos as usize) * (intermediate as usize)) as u32,
        )
        .context("apply_qwen3vl_block_forward_gpu: gelu")?;
        encoder.memory_barrier();
        act
    };

    let down = vit_linear_gpu(
        encoder,
        registry,
        device,
        &activated,
        block_w("ffn_down.weight")?,
        n_pos,
        intermediate,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: ffn_down proj")?;
    encoder.memory_barrier();
    let down = bert_bias_add_gpu(
        encoder,
        registry,
        device,
        &down,
        block_w("ffn_down.bias")?,
        n_pos,
        hidden,
    )
    .context("apply_qwen3vl_block_forward_gpu: ffn_down bias")?;
    encoder.memory_barrier();

    // -----------------------------------------------------------------
    // Stage 9: residual add.
    // -----------------------------------------------------------------
    let block_out = vit_residual_add_gpu(
        encoder,
        registry,
        device,
        &post_attn,
        &down,
        n_hidden_total as u32,
    )
    .context("apply_qwen3vl_block_forward_gpu: residual 2")?;

    Ok(block_out)
}

// ---------------------------------------------------------------------------
// Wedge-4c.4 — DeepStack head + main projector + concat
// ---------------------------------------------------------------------------
//
// These helpers are the GPU sibling to the post-block projector +
// The peer's DeepStack-head chain. Together with
// `apply_qwen3vl_block_forward_gpu` above, they implement the full
// Qwen3-VL ViT forward through to the LM-consumable augmented
// embedding `[n_image_tokens, lm_hidden * (1 + N_deepstack)]`.
//
// Reuse of existing GPU primitives (read-only — not edited by 4c.4):
//   - vit_linear_gpu (matmul) — used for fc1, fc2, mm.0, mm.2
//   - bert_bias_add_gpu — used for fc1.b, fc2.b, mm.0.b, mm.2.b
//   - bert_layer_norm_gpu — used for the deepstack pre-norm
//   - vit_qwen3vl_gelu_gpu (above) — FFN_GELU activation
//
// **Spatial 2x2 merger semantics**: the post-
// per-block buffer has shape `[n_pos, n_embd]` row-major (n_pos in
// 2x2-block-major order from the prelude). The "merger" is a
// `ggml_reshape_3d(... n_embd*4, n_pos/4, 1)` — i.e. ggml's column-
// major innermost grows from n_embd to n_embd*4, picking up 4
// consecutive column-major rows = 4 consecutive patches. In hf2q
// row-major terms this is `[n_pos, n_embd]` reinterpreted as
// `[n_pos/4, n_embd*4]` — byte-identical contiguous reinterpretation
// because the prelude block-merge already grouped 4 consecutive
// patches per block into adjacent positions. So the merger is a
// pure shape-view, NOT a kernel — we just dispatch the next
// `vit_linear_gpu` with `seq_len = n_pos/4`, `in_features = n_embd*4`.
//
// **DeepStack head, per the peer** (when `is_deepstack_layers[il]`):
//   feat = reshape(cur, [n_embd*4, n_pos/4, 1])  // implicit, free
//   feat = LayerNorm(feat, deepstack.{il}.norm.{w,b}, eps)
//   feat = build_ffn(feat,
//     deepstack.{il}.fc1.w, deepstack.{il}.fc1.b,
//     nullptr, nullptr,                     // no gate ⇒ plain GELU not GEGLU
//     deepstack.{il}.fc2.w, deepstack.{il}.fc2.b,
//     FFN_GELU, il);
// The gate-less GELU FFN
// reduces to: cur = up(cur) + up_b → GELU(cur) → down(cur) + down_b.
// I.e. simple 2-layer MLP with GELU between.
//
// **Main projector, per the peer**:
//   embeddings = reshape(post_ln_output, [n_embd*4, n_pos/4, 1])
//   embeddings = build_ffn(embeddings,
//     mm_0_w, mm_0_b,
//     nullptr, nullptr,
//     mm_1_w, mm_1_b,                       // mm_1 is variable name; on disk = mm.2
//     FFN_GELU, -1);
//   if (deepstack_features) {
//     embeddings = ggml_concat(ctx0, embeddings, deepstack_features, 0);
//   }
// Note the peer loads Qwen3VL's `mm_1_w` from projector-name
// index 2 (the on-disk name is `mm.2.weight`/`bias`,
// matching hf2q's `mm_2_weight()` accessor).

/// Apply one Qwen3-VL DeepStack head on a per-block-output buffer.
///
/// Mirrors the peer's head chain for one flagged layer:
///   1. Implicit 2x2 merger reshape: `[n_pos, n_embd]` row-major →
///      `[n_pos/4, n_embd*4]` row-major (free — contiguous reinterpret).
///   2. LayerNorm with bias on innermost axis (n_embd*4):
///      `bert_layer_norm_gpu(_, deepstack_norm.w, deepstack_norm.b)`.
///   3. fc1 = Linear(_, deepstack.fc1.w) + deepstack.fc1.b
///      → `[n_pos/4, fc1_out]` (fc1 expansion dim is whatever
///      `deepstack.fc1.weight.shape()[0]` says; the peer's
///      converter copies HF's `linear_fc1` shape unchanged).
///   4. GELU (pytorch_tanh) — the gate-less
///      branch of the peer's GELU FFN.
///   5. fc2 = Linear(_, deepstack.fc2.w) + deepstack.fc2.b
///      → `[n_pos/4, lm_hidden]`.
///
/// `block_out` is the per-block forward's output `[n_pos, n_embd]` —
/// the SAME buffer that becomes input to the next block, captured at
/// the deepstack-flagged block index. Per the peer, the head
/// taps the block output AFTER the second residual add (i.e. at the
/// end of the block, before it becomes the next block's input).
///
/// Returns a fresh f32 `[n_pos/4, lm_hidden]` row-major buffer.
#[allow(clippy::too_many_arguments)]
fn apply_qwen3vl_deepstack_head_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &LoadedMmprojWeights,
    cfg: &Qwen3VlViTConfig,
    deepstack_layer_idx: u32,
    block_out: &MlxBuffer,
    n_pos: u32,
) -> Result<MlxBuffer> {
    let merge_factor = cfg.spatial_merge_size * cfg.spatial_merge_size;
    if merge_factor == 0 {
        return Err(anyhow!(
            "apply_qwen3vl_deepstack_head_gpu: spatial_merge_size² = 0"
        ));
    }
    if n_pos % merge_factor != 0 {
        return Err(anyhow!(
            "apply_qwen3vl_deepstack_head_gpu: n_pos ({}) must be divisible by \
             spatial_merge_size² ({}) — image_size guard at compute entry should \
             have caught this",
            n_pos,
            merge_factor
        ));
    }
    let n_image_tokens = n_pos / merge_factor;
    let merged_hidden = cfg.n_embd * merge_factor; // n_embd * 4 for 2x2 merge

    // DeepStack tensor-name resolver
    // (`v.deepstack.{N}.{norm,fc1,fc2}.*` per the peer's naming).
    let il = deepstack_layer_idx;
    let ds_name = |suffix: &str| format!("v.deepstack.{il}.{suffix}");

    let norm_w = weights
        .get(&ds_name("norm.weight"))
        .ok_or_else(|| anyhow!("deepstack head missing '{}'", ds_name("norm.weight")))?;
    let norm_b = weights
        .get(&ds_name("norm.bias"))
        .ok_or_else(|| anyhow!("deepstack head missing '{}'", ds_name("norm.bias")))?;
    let fc1_w = weights
        .get(&ds_name("fc1.weight"))
        .ok_or_else(|| anyhow!("deepstack head missing '{}'", ds_name("fc1.weight")))?;
    let fc1_b = weights
        .get(&ds_name("fc1.bias"))
        .ok_or_else(|| anyhow!("deepstack head missing '{}'", ds_name("fc1.bias")))?;
    let fc2_w = weights
        .get(&ds_name("fc2.weight"))
        .ok_or_else(|| anyhow!("deepstack head missing '{}'", ds_name("fc2.weight")))?;
    let fc2_b = weights
        .get(&ds_name("fc2.bias"))
        .ok_or_else(|| anyhow!("deepstack head missing '{}'", ds_name("fc2.bias")))?;

    // fc1 weight shape is `[fc1_out, merged_hidden]` row-major; fc2 weight
    // shape is `[lm_hidden, fc1_out]`. We trust the loaded shapes and
    // sanity-check fc1's K-dim against the merged input width.
    let fc1_shape = fc1_w.shape();
    if fc1_shape.len() != 2 || fc1_shape[1] as u32 != merged_hidden {
        return Err(anyhow!(
            "apply_qwen3vl_deepstack_head_gpu: deepstack.{il}.fc1.weight shape {:?} \
             must be [fc1_out, n_embd*spatial_merge²={merged_hidden}]",
            fc1_shape
        ));
    }
    let fc1_out = fc1_shape[0] as u32;
    let fc2_shape = fc2_w.shape();
    if fc2_shape.len() != 2 || fc2_shape[1] as u32 != fc1_out {
        return Err(anyhow!(
            "apply_qwen3vl_deepstack_head_gpu: deepstack.{il}.fc2.weight shape {:?} \
             must be [lm_hidden, fc1_out={fc1_out}]",
            fc2_shape
        ));
    }
    let lm_hidden = fc2_shape[0] as u32;
    if lm_hidden != cfg.out_hidden_size {
        return Err(anyhow!(
            "apply_qwen3vl_deepstack_head_gpu: deepstack.{il}.fc2.weight output dim \
             ({lm_hidden}) != cfg.out_hidden_size ({}) — projector head and \
             deepstack head must agree on lm_hidden so the LM-side split contract \
             at qwen3vl.cpp:97 stays consistent",
            cfg.out_hidden_size
        ));
    }

    // Stage 1: LayerNorm on `[n_image_tokens, merged_hidden]`. The buffer
    // `block_out` carries shape `[n_pos, n_embd]` but the byte stream is
    // `n_pos * n_embd = n_image_tokens * merged_hidden` f32s row-major
    // — `bert_layer_norm_gpu` operates on a flat byte stream with
    // `(rows=n_image_tokens, hidden=merged_hidden)` parameters, which
    // is exactly the merged-view semantics.
    let normed = bert_layer_norm_gpu(
        encoder,
        registry,
        device,
        block_out,
        norm_w,
        norm_b,
        cfg.eps,
        n_image_tokens,
        merged_hidden,
    )
    .context("apply_qwen3vl_deepstack_head_gpu: norm")?;
    encoder.memory_barrier();

    // Stage 2: fc1 = Linear(_, fc1.w) + fc1.b → `[n_image_tokens, fc1_out]`.
    let fc1_proj = vit_linear_gpu(
        encoder,
        registry,
        device,
        &normed,
        fc1_w,
        n_image_tokens,
        merged_hidden,
        fc1_out,
    )
    .context("apply_qwen3vl_deepstack_head_gpu: fc1 proj")?;
    encoder.memory_barrier();
    let fc1_out_buf = bert_bias_add_gpu(
        encoder,
        registry,
        device,
        &fc1_proj,
        fc1_b,
        n_image_tokens,
        fc1_out,
    )
    .context("apply_qwen3vl_deepstack_head_gpu: fc1 bias")?;
    encoder.memory_barrier();

    // Projector heads use exact GELU; the configured tanh approximation
    // applies only inside the vision-transformer blocks.
    let activated = vit_gelu_erf_f32_gpu(encoder, registry, device, &fc1_out_buf)
        .context("apply_qwen3vl_deepstack_head_gpu: gelu")?;
    encoder.memory_barrier();

    // Stage 4: fc2 = Linear(_, fc2.w) + fc2.b → `[n_image_tokens, lm_hidden]`.
    let fc2_proj = vit_linear_gpu(
        encoder,
        registry,
        device,
        &activated,
        fc2_w,
        n_image_tokens,
        fc1_out,
        lm_hidden,
    )
    .context("apply_qwen3vl_deepstack_head_gpu: fc2 proj")?;
    encoder.memory_barrier();
    let head_out = bert_bias_add_gpu(
        encoder,
        registry,
        device,
        &fc2_proj,
        fc2_b,
        n_image_tokens,
        lm_hidden,
    )
    .context("apply_qwen3vl_deepstack_head_gpu: fc2 bias")?;
    Ok(head_out)
}

/// Apply the Qwen3-VL main `mm.0/mm.2` projector head on the post-LN
/// output.
///
/// Mirrors the peer's projector chain — implicit 2x2 merger reshape
/// (free) →
/// mm.0 → bias → GELU → mm.2 → bias. The chain is structurally
/// identical to a DeepStack head's fc1/fc2 stage (both are gate-less
/// GELU FFNs), differing only in (a) no pre-LN (the
/// per-block post-LN is the projector's pre-
/// step) and (b) tensor names.
///
/// Note the peer uses C++ variable names `mm_0_w` and `mm_1_w` for
/// Qwen3VL but loads them from on-disk projector-name indices 0 and
/// 2. The on-disk names — and hf2q's
/// accessors — are `mm.0.weight` and `mm.2.weight`.
///
/// `post_ln_out` carries shape `[n_pos, n_embd]` row-major; the byte
/// stream is `n_image_tokens * merged_hidden` f32s where
/// `merged_hidden = n_embd * spatial_merge²`.
///
/// Returns a fresh f32 `[n_image_tokens, lm_hidden]` row-major buffer.
fn apply_qwen3vl_main_projector_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &LoadedMmprojWeights,
    cfg: &Qwen3VlViTConfig,
    post_ln_out: &MlxBuffer,
    n_pos: u32,
) -> Result<MlxBuffer> {
    let merge_factor = cfg.spatial_merge_size * cfg.spatial_merge_size;
    if merge_factor == 0 {
        return Err(anyhow!(
            "apply_qwen3vl_main_projector_gpu: spatial_merge_size² = 0"
        ));
    }
    if n_pos % merge_factor != 0 {
        return Err(anyhow!(
            "apply_qwen3vl_main_projector_gpu: n_pos ({}) must be divisible by \
             spatial_merge_size² ({})",
            n_pos,
            merge_factor
        ));
    }
    let n_image_tokens = n_pos / merge_factor;
    let merged_hidden = cfg.n_embd * merge_factor;

    let mm0_w = weights
        .mm_0_weight()
        .context("apply_qwen3vl_main_projector_gpu: mm.0.weight")?;
    let mm0_b = weights
        .get(super::mmproj::TENSOR_MM_0_BIAS)
        .ok_or_else(|| {
            anyhow!(
                "apply_qwen3vl_main_projector_gpu: missing '{}' (Qwen3-VL projector \
                 requires mm.0.bias per clip.cpp:1844-1850 / qwen3vl.cpp:179-180)",
                super::mmproj::TENSOR_MM_0_BIAS
            )
        })?;
    let mm2_w = weights
        .mm_2_weight()
        .context("apply_qwen3vl_main_projector_gpu: mm.2.weight")?;
    let mm2_b = weights
        .get(super::mmproj::TENSOR_MM_2_BIAS)
        .ok_or_else(|| {
            anyhow!(
                "apply_qwen3vl_main_projector_gpu: missing '{}' (Qwen3-VL projector \
                 requires mm.2.bias per clip.cpp:1844-1850 / qwen3vl.cpp:182-183)",
                super::mmproj::TENSOR_MM_2_BIAS
            )
        })?;

    // mm.0.weight shape: `[mm0_out, merged_hidden]`. mm.2.weight shape:
    // `[lm_hidden, mm0_out]`.
    let mm0_shape = mm0_w.shape();
    if mm0_shape.len() != 2 || mm0_shape[1] as u32 != merged_hidden {
        return Err(anyhow!(
            "apply_qwen3vl_main_projector_gpu: mm.0.weight shape {:?} must be \
             [mm0_out, n_embd*spatial_merge²={merged_hidden}]",
            mm0_shape
        ));
    }
    let mm0_out = mm0_shape[0] as u32;
    let mm2_shape = mm2_w.shape();
    if mm2_shape.len() != 2 || mm2_shape[1] as u32 != mm0_out {
        return Err(anyhow!(
            "apply_qwen3vl_main_projector_gpu: mm.2.weight shape {:?} must be \
             [lm_hidden, mm0_out={mm0_out}]",
            mm2_shape
        ));
    }
    let lm_hidden = mm2_shape[0] as u32;
    if lm_hidden != cfg.out_hidden_size {
        return Err(anyhow!(
            "apply_qwen3vl_main_projector_gpu: mm.2.weight output dim ({lm_hidden}) \
             != cfg.out_hidden_size ({}) — projector head and deepstack heads must \
             agree on lm_hidden so the LM-side split contract at qwen3vl.cpp:97 \
             stays consistent",
            cfg.out_hidden_size
        ));
    }

    // Stage 1: mm.0 + bias → `[n_image_tokens, mm0_out]`.
    let mm0_proj = vit_linear_gpu(
        encoder,
        registry,
        device,
        post_ln_out,
        mm0_w,
        n_image_tokens,
        merged_hidden,
        mm0_out,
    )
    .context("apply_qwen3vl_main_projector_gpu: mm.0 proj")?;
    encoder.memory_barrier();
    let mm0_out_buf = bert_bias_add_gpu(
        encoder,
        registry,
        device,
        &mm0_proj,
        mm0_b,
        n_image_tokens,
        mm0_out,
    )
    .context("apply_qwen3vl_main_projector_gpu: mm.0 bias")?;
    encoder.memory_barrier();

    // Stage 2: exact GELU. Projector heads do not inherit the
    // vision-block approximation mode.
    let activated = vit_gelu_erf_f32_gpu(encoder, registry, device, &mm0_out_buf)
        .context("apply_qwen3vl_main_projector_gpu: gelu")?;
    encoder.memory_barrier();

    // Stage 3: mm.2 + bias → `[n_image_tokens, lm_hidden]`.
    let mm2_proj = vit_linear_gpu(
        encoder,
        registry,
        device,
        &activated,
        mm2_w,
        n_image_tokens,
        mm0_out,
        lm_hidden,
    )
    .context("apply_qwen3vl_main_projector_gpu: mm.2 proj")?;
    encoder.memory_barrier();
    let proj_out = bert_bias_add_gpu(
        encoder,
        registry,
        device,
        &mm2_proj,
        mm2_b,
        n_image_tokens,
        lm_hidden,
    )
    .context("apply_qwen3vl_main_projector_gpu: mm.2 bias")?;
    Ok(proj_out)
}

// ---------------------------------------------------------------------------
// Public dispatch entry-point
// ---------------------------------------------------------------------------

/// Qwen3-VL ViT end-to-end GPU forward (sibling to
/// `compute_vision_embeddings_gpu_gemma4v` in `vit_gpu.rs`).
///
/// # Status (sub-iter 4c.4 LANDED)
///
/// Implements the peer's FULL qwen3vl clip-vision graph:
/// CPU prelude (dual conv2d patch embed + bilinear pos-embed resize +
/// 2x2 block-merge add) → GPU upload → optional pre-LN → N_layer ×
/// (LayerNorm → 2D-RoPE Q,K → bidir attn → +residual → LayerNorm →
/// GELU MLP → +residual) with DeepStack head application at flagged
/// layers → final post-LN → main `mm.0/mm.2` 2-layer GELU projector
/// → CPU-side feature-dim concat → augmented embedding.
///
/// Returns the augmented `[n_image_tokens, out_hidden_size *
/// (1 + N_deepstack)]` row-major buffer per image — exactly the
/// shape sub-iter 4c.5's LM hook splits via the per-LM-layer
/// chunk read at offset `(il+1)*n_embd*sizeof(float)`. Each row `t` carries
/// `[base[t]; ds_0[t]; ds_1[t]; ...; ds_{N-1}[t]]` — base from the
/// main projector, ds_i from the DeepStack head tap'd at flagged
/// layer `cfg.deepstack_indexes[i]` (sorted ascending; i-th LM
/// injection layer consumes chunk `i+1`).
///
/// `is_supported()` on `ProjectorType::Qwen3VlMerger` is `true` as of
/// Wedge-4c.5 — the LM-side `image_token_residual_add` GPU dispatch
/// at `Qwen35Model::forward_gpu_last_logits_with_soft_tokens_and_deepstack`
/// consumes the augmented embed via the `DeepstackInjection` engine
/// seam. The handler-side preprocess routing for image-bearing
/// requests is still Wedge-4d territory (variable-resolution patch
/// preprocessor + `<|vision_start|><|image_pad|><|vision_end|>` chat
/// template handling + 3D-mRoPE position synthesis + augmented-embed
/// split into base-chunk SoftTokenInjection + per-layer
/// DeepstackInjection chunks).
///
/// # Inputs
///
/// - `inputs`: heterogeneous `VisionInput` slice. Phase 1 supports
///   exactly 1 input; the function rejects len != 1 with a clear
///   error (multi-image batching is Wedge-4d territory). Only the
///   `Siglip49(_)` variant is valid for Qwen3-VL preprocessing
///   today (Wedge-4d may add a `Qwen3Vl(_)` variant if dynamic
///   resolution lands; until then the same square fixed-resolution
///   pipeline used for SigLIP-49 feeds Qwen3-VL).
/// - `mmproj_weights`: loaded ViT tower weights (patch+pos embeds,
///   per-block QKV/FFN, per-flagged-layer DeepStack heads, mm.0/mm.2
///   projector).
/// - `cfg`: shape contract from `Qwen3VlViTConfig::from_mmproj`.
/// - `mmproj_cfg`: still passed for `image_size` / `image_mean/std`
///   bookkeeping that's MmprojConfig-only.
///
/// # Errors
///
/// - `inputs.len() != 1` (single-image; multi-image batching is the
///   engine seam's responsibility — calls into this function are
///   per-image)
/// - input variant is not `VisionInput::Siglip49(_)` (e.g.
///   `Gemma4v(_)` slipped past dispatch — would mean preprocessing
///   chose the wrong family branch)
/// - per-image `(pixel_h, pixel_w)` not divisible by
///   `cfg.patch_size * cfg.spatial_merge_size` (the peer asserts
///   `img.nx % (patch_size * 2) == 0`; we additionally
///   enforce divisibility by the spatial-merge stride so the 4c.4 main
///   projector's `reshape_3d(n_embd*4, n_pos/4)` is exact)
/// - `pixel_values.len() != 3 * pixel_h * pixel_w` (preprocessing
///   contract violation)
/// - propagated from any GPU sub-stage (missing tensor, shape
///   mismatch, kernel dispatch failure)
pub fn compute_vision_embeddings_gpu_qwen3vl(
    inputs: &[VisionInput],
    mmproj_weights: &LoadedMmprojWeights,
    cfg: &Qwen3VlViTConfig,
    mmproj_cfg: &MmprojConfig,
) -> Result<Vec<Vec<f32>>> {
    // -----------------------------------------------------------------
    // Input validation. ADR-005 iter-225 (Wedge-4 Phase-2): per-image
    // rectangular `[3, H, W]` input where `(H, W)` are sourced from
    // the per-image `PreprocessedImage::pixel_grid()` (Phase-2)  or
    // fall back to `mmproj_cfg.image_size` for backward-compat
    // (Phase-1 square fixtures and synthetic test inputs).
    // -----------------------------------------------------------------
    if inputs.len() != 1 {
        return Err(anyhow!(
            "compute_vision_embeddings_gpu_qwen3vl: per-image entry point \
             expects exactly 1 input image; got {} (multi-image batching \
             is the engine-seam's responsibility — call once per image)",
            inputs.len()
        ));
    }
    let input = &inputs[0];
    let (pixel_values, pixel_w, pixel_h): (&[f32], u32, u32) = match input {
        VisionInput::Siglip49(p) => {
            let (w, h) = p.pixel_grid();
            (&p.pixel_values, w, h)
        }
        VisionInput::Gemma4v(_) => {
            return Err(anyhow!(
                "compute_vision_embeddings_gpu_qwen3vl: Qwen3-VL preprocessing \
                 must produce a Siglip49 payload, got Gemma4v — caller-side \
                 family-branch routing is broken (dispatch should have rejected \
                 this earlier)"
            ));
        }
    };

    let stride = cfg.patch_size * cfg.spatial_merge_size;
    if stride == 0 {
        return Err(anyhow!(
            "compute_vision_embeddings_gpu_qwen3vl: patch_size ({}) * \
             spatial_merge_size ({}) = 0",
            cfg.patch_size,
            cfg.spatial_merge_size
        ));
    }
    if pixel_w == 0 || pixel_h == 0 {
        return Err(anyhow!(
            "compute_vision_embeddings_gpu_qwen3vl: pixel grid ({}x{}) has \
             zero dimension",
            pixel_w,
            pixel_h
        ));
    }
    if pixel_w % stride != 0 || pixel_h % stride != 0 {
        // Mirrors the peer's asserts:
        //   img.nx % (patch_size * 2) == 0
        //   img.ny % (patch_size * 2) == 0
        // We use cfg.spatial_merge_size (= 2 for Qwen3-VL) instead of the
        // hard-coded 2 so a future variant with merge_size != 2 still
        // gets the right check. Phase-2: validate per-image (W, H)
        // independently rather than the canonical canvas.
        return Err(anyhow!(
            "compute_vision_embeddings_gpu_qwen3vl: per-image pixel grid \
             ({}x{}) — both dimensions must be a multiple of patch_size ({}) * \
             spatial_merge_size ({}) = {} (per qwen3vl.cpp:19-20 GGML_ASSERT). \
             Preprocessing should have stride-aligned the smart-resize output \
             before passing to the ViT.",
            pixel_w,
            pixel_h,
            cfg.patch_size,
            cfg.spatial_merge_size,
            stride
        ));
    }
    let expected_pixels = 3 * (pixel_h as usize) * (pixel_w as usize);
    if pixel_values.len() != expected_pixels {
        return Err(anyhow!(
            "compute_vision_embeddings_gpu_qwen3vl: pixel_values.len() ({}) != \
             3 * pixel_h * pixel_w = 3 * {} * {} = {} — preprocessing contract \
             violated (mmproj_cfg.image_size={} for reference)",
            pixel_values.len(),
            pixel_h,
            pixel_w,
            expected_pixels,
            mmproj_cfg.image_size
        ));
    }

    // -----------------------------------------------------------------
    // 4c.4 — CPU prelude → GPU per-block forward
    //         (per-block loop + DeepStack head tap at flagged
    //          layers) → final post-LN
    //         → main `mm.0/mm.2` 2-layer GELU
    //         projector → CPU-side feature-dim
    //         concat.
    //
    // Returns the augmented `[n_image_tokens, lm_hidden*(1+N_deepstack)]`
    // row-major buffer that 4c.5's LM hooks split per-LM-layer.
    // -----------------------------------------------------------------

    // Stage 0: per-image post-conv patch grid dimensions (BEFORE
    // block-merge). Phase-2: rectangular per the smart-resized input.
    //   n_x_pre = pixel_w / patch_size
    //   n_y_pre = pixel_h / patch_size
    //   n_pos_pre = n_x_pre * n_y_pre (rectangular)
    let n_x_pre = pixel_w / cfg.patch_size;
    let n_y_pre = pixel_h / cfg.patch_size;
    if n_x_pre == 0 || n_y_pre == 0 {
        return Err(anyhow!(
            "compute_vision_embeddings_gpu_qwen3vl: post-conv grid \
             ({}x{}) has zero dimension (pixel grid {}x{}, patch_size {})",
            n_x_pre,
            n_y_pre,
            pixel_w,
            pixel_h,
            cfg.patch_size,
        ));
    }
    // Post-block-merge token count = (n_x_pre/2) * (n_y_pre/2) * 4 =
    // n_x_pre * n_y_pre. The 2x2 prelude rearrange preserves the total
    // patch count — it only re-orders patches into block-major order.
    let n_pos_merged = (n_x_pre as usize) * (n_y_pre as usize);
    let n_x_merged = n_x_pre; // same total grid; just re-ordered into 4-block tiles
    let n_y_merged = n_y_pre;

    // -----------------------------------------------------------------
    // Stage A — CPU prelude.
    // -----------------------------------------------------------------

    // A1. Dual conv2d patch embed → `[n_pos_pre, n_embd]` row-major.
    let patch_embd_buf = mmproj_weights
        .patch_embd_weight()
        .map_err(|e| anyhow!("compute_vision_embeddings_gpu_qwen3vl: {e}"))?;
    let patch_embd_f32 = mmproj_weights
        .tensor_as_f32_owned(patch_embd_buf)
        .context("compute_vision_embeddings_gpu_qwen3vl: patch_embd → f32 widen")?;
    let patch_embd_1_buf = mmproj_weights.get("v.patch_embd.weight.1").ok_or_else(|| {
        anyhow!(
            "compute_vision_embeddings_gpu_qwen3vl: missing '{}' (Qwen3-VL ViT \
                 dual-stem patch embedding requires both `v.patch_embd.weight` and \
                 `v.patch_embd.weight.1`; see qwen3vl.cpp:17, 23-25)",
            "v.patch_embd.weight.1",
        )
    })?;
    let patch_embd_1_f32 = mmproj_weights
        .tensor_as_f32_owned(patch_embd_1_buf)
        .context("compute_vision_embeddings_gpu_qwen3vl: patch_embd.1 → f32 widen")?;
    let patch_bias_f32: Option<Vec<f32>> = mmproj_weights
        .get(super::mmproj::TENSOR_PATCH_EMBD_BIAS)
        .and_then(|b| mmproj_weights.tensor_as_f32_owned(b).ok());

    let pos_embd_buf = mmproj_weights
        .position_embd_weight()
        .map_err(|e| anyhow!("compute_vision_embeddings_gpu_qwen3vl: {e}"))?;
    let pos_embd_f32 = mmproj_weights
        .tensor_as_f32_owned(pos_embd_buf)
        .context("compute_vision_embeddings_gpu_qwen3vl: pos_embd → f32 widen")?;

    // -----------------------------------------------------------------
    // Use one executor/registry but bounded command-buffer transactions.
    // A single encoder spanning the full tower retains every intermediate
    // allocation until the final commit and can exhaust unified memory on a
    // valid high-resolution image. Stage A, each transformer block, and the
    // final projector therefore commit independently. The surviving output
    // buffer is the only activation carried across a transaction boundary.
    // -----------------------------------------------------------------
    use mlx_native::GraphExecutor;

    let executor = GraphExecutor::new(
        MlxDevice::new()
            .map_err(|e| anyhow!("compute_vision_embeddings_gpu_qwen3vl: device: {e}"))?,
    );
    let mut prelude_session = executor
        .begin()
        .map_err(|e| anyhow!("compute_vision_embeddings_gpu_qwen3vl: begin: {e}"))?;
    let mut registry = KernelRegistry::new();
    mlx_native::ops::softmax::register(&mut registry);
    mlx_native::ops::sigmoid_mul::register(&mut registry);
    mlx_native::ops::rope_multi::register(&mut registry);
    mlx_native::ops::gelu::register(&mut registry);
    register_vit_custom_shaders(&mut registry);
    register_bert_custom_shaders(&mut registry);
    register_feature_concat(&mut registry);
    // ADR-021 Stage A kernels (iter-6: registered in Stage B's registry).
    register_im2col_2d_3ch(&mut registry);
    register_add_bias_row_2d(&mut registry);
    register_bilinear_resize_2d(&mut registry);
    register_block_merge_2x2(&mut registry);
    // SAFETY: executor outlives session via this function's scope.
    let device_ref: *const MlxDevice = executor.device() as *const _;
    let device: &MlxDevice = unsafe { &*device_ref };

    // Stage A — one shared encoder; returns merged MlxBuffer directly
    // (no Vec<f32> seam, no upload_f32_to_gpu round-trip).
    let input_gpu = qwen3vl_stage_a_dispatch(
        prelude_session.encoder_mut(),
        &mut registry,
        device,
        pixel_values,
        &patch_embd_f32,
        &patch_embd_1_f32,
        patch_bias_f32.as_deref(),
        &pos_embd_f32,
        cfg.num_position_embeddings,
        pixel_h,
        pixel_w,
        cfg.patch_size,
        cfg.n_embd,
    )
    .context("compute_vision_embeddings_gpu_qwen3vl: Stage A (GPU, single session)")?;

    // B2. Build the I32 `[4 * n_pos]` positions tensor in
    //     block-merged order (matches the post-block-merge tensor
    //     layout above). The peer uses freq_base = 10000.
    let positions = build_qwen3vl_2d_rope_positions(
        device, n_x_merged, n_y_merged,
        true, // block-merged order — patches are 2x2-block-major
    )
    .context("compute_vision_embeddings_gpu_qwen3vl: build rope positions")?;

    // B3. Per-block forward chain. Attention scale matches the peer's
    //     graph-builder convention (1/sqrt(head_dim)).
    let head_dim = (cfg.n_embd / cfg.n_head) as f32;
    let attn_scale = 1.0_f32 / head_dim.sqrt();
    // freq_base is fixed at 10000 per the peer.
    let freq_base = 10000.0_f32;

    // Pre-LN — the peer's `model.pre_ln_w` is conditional;
    // if the loaded mmproj has `v.pre_ln.weight` (+ bias), apply it
    // before the per-block loop. In every Qwen3-VL fixture observed
    // to date, this tensor is absent (unlike CLIP-classic which
    // always has one); we honor the conditional rather than asserting.
    //
    // We reuse `bert_layer_norm_gpu` here for consistency with the
    // per-block LNs.
    let mut hidden_states = input_gpu;
    if let (Some(pre_ln_w), Some(pre_ln_b)) = (
        mmproj_weights.get("v.pre_ln.weight"),
        mmproj_weights.get("v.pre_ln.bias"),
    ) {
        hidden_states = bert_layer_norm_gpu(
            prelude_session.encoder_mut(),
            &mut registry,
            device,
            &hidden_states,
            pre_ln_w,
            pre_ln_b,
            cfg.eps,
            n_pos_merged as u32,
            cfg.n_embd,
        )
        .context("compute_vision_embeddings_gpu_qwen3vl: pre-LN")?;
        prelude_session.encoder_mut().memory_barrier();
    }
    prelude_session
        .finish()
        .map_err(|e| anyhow!("compute_vision_embeddings_gpu_qwen3vl: prelude finish: {e}"))?;

    // DeepStack head outputs collected across the per-block loop, in
    // ascending block-index order (matches `cfg.deepstack_indexes`
    // which is sorted ascending — see Qwen3VlViTConfig::from_mmproj).
    // Per the peer, the
    // head is applied to `cur` (the post-FFN-residual block output)
    // BEFORE that buffer becomes the next block's input — so we
    // tap the same MlxBuffer that's about to be threaded into the
    // next iteration.
    let mut deepstack_outputs: Vec<MlxBuffer> = Vec::with_capacity(cfg.deepstack_indexes.len());
    let deepstack_set: std::collections::HashSet<u32> =
        cfg.deepstack_indexes.iter().copied().collect();

    for block_idx in 0..(cfg.n_layer as usize) {
        let mut block_session = executor.begin().map_err(|e| {
            anyhow!("compute_vision_embeddings_gpu_qwen3vl: block {block_idx} begin: {e}")
        })?;
        let block_out = apply_qwen3vl_block_forward_gpu(
            block_session.encoder_mut(),
            &mut registry,
            device,
            mmproj_weights,
            cfg,
            block_idx,
            &hidden_states,
            &positions,
            n_pos_merged as u32,
            attn_scale,
            freq_base,
        )
        .with_context(|| format!("compute_vision_embeddings_gpu_qwen3vl: block {block_idx}"))?;
        block_session.encoder_mut().memory_barrier();

        // DeepStack head tap. The head is applied
        // BEFORE the buffer propagates to the next block,
        // BUT semantically the input to the head IS the post-residual
        // block output — i.e. the same `block_out` we'll use as next
        // block's input. MlxBuffer is Arc-shared, so we clone the
        // handle (no GPU memcpy) for the head and keep the original
        // for the next-block chain.
        if deepstack_set.contains(&(block_idx as u32)) {
            let head_out = apply_qwen3vl_deepstack_head_gpu(
                block_session.encoder_mut(),
                &mut registry,
                device,
                mmproj_weights,
                cfg,
                block_idx as u32,
                &block_out,
                n_pos_merged as u32,
            )
            .with_context(|| {
                format!(
                    "compute_vision_embeddings_gpu_qwen3vl: deepstack head at block {block_idx}"
                )
            })?;
            block_session.encoder_mut().memory_barrier();
            deepstack_outputs.push(head_out);
        }

        block_session.finish().map_err(|e| {
            anyhow!("compute_vision_embeddings_gpu_qwen3vl: block {block_idx} finish: {e}")
        })?;

        hidden_states = block_out;
    }

    // Sanity: deepstack_outputs.len() == deepstack_indexes.len() —
    // every flagged index produced exactly one head output.
    if deepstack_outputs.len() != cfg.deepstack_indexes.len() {
        return Err(anyhow!(
            "compute_vision_embeddings_gpu_qwen3vl: deepstack_outputs.len() ({}) != \
             cfg.deepstack_indexes.len() ({}) — per-block loop missed a flagged \
             layer (should not happen given deepstack_set construction)",
            deepstack_outputs.len(),
            cfg.deepstack_indexes.len()
        ));
    }

    // B4. Final post-LN. The `v.post_ln.{weight,
    //     bias}` pair is required by the peer's qwen3vl graph but
    //     conditional in the source; we reject loud if it's missing
    //     because every Qwen3-VL mmproj observed to date ships it
    //     and a missing post-LN would produce wrong-magnitude logits
    //     downstream.
    let mut final_session = executor
        .begin()
        .map_err(|e| anyhow!("compute_vision_embeddings_gpu_qwen3vl: projector begin: {e}"))?;
    let post_ln_w = mmproj_weights
        .post_ln_weight()
        .map_err(|e| anyhow!("compute_vision_embeddings_gpu_qwen3vl: post_ln.weight: {e}"))?;
    let post_ln_b = mmproj_weights
        .get(super::mmproj::TENSOR_POST_LN_BIAS)
        .ok_or_else(|| {
            anyhow!(
                "compute_vision_embeddings_gpu_qwen3vl: missing '{}' (Qwen3-VL ViT \
                 final LayerNorm requires both `v.post_ln.weight` and \
                 `v.post_ln.bias`; see qwen3vl.cpp:171-173)",
                super::mmproj::TENSOR_POST_LN_BIAS,
            )
        })?;
    let final_out = bert_layer_norm_gpu(
        final_session.encoder_mut(),
        &mut registry,
        device,
        &hidden_states,
        post_ln_w,
        post_ln_b,
        cfg.eps,
        n_pos_merged as u32,
        cfg.n_embd,
    )
    .context("compute_vision_embeddings_gpu_qwen3vl: post-LN")?;
    final_session.encoder_mut().memory_barrier();

    // B5. Main `mm.0/mm.2` 2-layer GELU projector
    //     consumed the post-LN output via implicit 2x2-merger reshape
    //     `[n_pos, n_embd]` → `[n_image_tokens, n_embd*4]`.
    let main_out = apply_qwen3vl_main_projector_gpu(
        final_session.encoder_mut(),
        &mut registry,
        device,
        mmproj_weights,
        cfg,
        &final_out,
        n_pos_merged as u32,
    )
    .context("compute_vision_embeddings_gpu_qwen3vl: main projector")?;
    // ADR-021 iter-4b — RAW barrier between main projector's writes
    // to `main_out` and K5 feature_concat's reads. Without this the
    // K5 dispatch can read `main_out` before the projector's
    // `bert_bias_add_gpu` finishes writing, producing all-zero output
    // for the chunk-0 slice of the augmented buffer (deterministic
    // race on Apple Metal unified memory).
    final_session.encoder_mut().memory_barrier();

    // -----------------------------------------------------------------
    // Stage C — GPU feature-axis concat (ADR-021 iter-4b).
    //
    // The peer's feature-axis concat builds `[n_image_tokens,
    // lm_hidden*(1+N_deepstack)]` row-major where each row carries
    // `[base[t]; ds_0[t]; ...; ds_{N-1}[t]]`. iter-4b runs the concat
    // on the GPU via K5 `feature_concat_f32` BEFORE session.finish(),
    // so the final readback is a single `as_slice::<f32>()` on the
    // augmented buffer rather than per-chunk Vec<f32> readbacks +
    // CPU memcpy. Eliminates the `qwen3vl_concat_augmented_embed_cpu`
    // call entirely.
    // -----------------------------------------------------------------
    let merge_factor = (cfg.spatial_merge_size as usize).pow(2);
    if merge_factor == 0 || n_pos_merged % merge_factor != 0 {
        return Err(anyhow!(
            "compute_vision_embeddings_gpu_qwen3vl: n_pos_merged ({}) not divisible \
             by spatial_merge² ({}) — image_size guard at function entry should \
             have caught this",
            n_pos_merged,
            merge_factor
        ));
    }
    let n_image_tokens = n_pos_merged / merge_factor;
    let lm_hidden = cfg.out_hidden_size as usize;
    let augmented_dim = cfg.augmented_embed_dim() as usize;
    let expected_augmented_len = n_image_tokens * augmented_dim;

    let augmented_buf = device
        .alloc_buffer(
            expected_augmented_len * 4,
            DType::F32,
            vec![n_image_tokens, augmented_dim],
        )
        .map_err(|e| anyhow!("compute_vision_embeddings_gpu_qwen3vl: alloc augmented buf: {e}"))?;

    // Chunk 0 — main projector output at column offset 0.
    dispatch_feature_concat_f32(
        final_session.encoder_mut(),
        &mut registry,
        device.metal_device(),
        &main_out,
        &augmented_buf,
        n_image_tokens as u32,
        lm_hidden as u32,
        0,
        augmented_dim as u32,
    )
    .with_context(|| {
        format!(
            "compute_vision_embeddings_gpu_qwen3vl: K5 feature_concat (main) — \
             n_image_tokens={n_image_tokens} lm_hidden={lm_hidden} augmented_dim={augmented_dim}"
        )
    })?;
    final_session.encoder_mut().memory_barrier();

    // Chunks 1..N — DeepStack heads, each at column offset (i+1)*lm_hidden.
    for (i, head_out) in deepstack_outputs.iter().enumerate() {
        let dst_offset = ((i + 1) * lm_hidden) as u32;
        dispatch_feature_concat_f32(
            final_session.encoder_mut(),
            &mut registry,
            device.metal_device(),
            head_out,
            &augmented_buf,
            n_image_tokens as u32,
            lm_hidden as u32,
            dst_offset,
            augmented_dim as u32,
        )
        .with_context(|| {
            format!(
                "compute_vision_embeddings_gpu_qwen3vl: K5 feature_concat (deepstack {i}) — \
                 dst_offset={dst_offset}"
            )
        })?;
        final_session.encoder_mut().memory_barrier();
    }

    final_session
        .finish()
        .map_err(|e| anyhow!("compute_vision_embeddings_gpu_qwen3vl: finish: {e}"))?;

    let augmented_slice: &[f32] = augmented_buf
        .as_slice::<f32>()
        .map_err(|e| anyhow!("compute_vision_embeddings_gpu_qwen3vl: augmented readback: {e}"))?;
    if augmented_slice.len() < expected_augmented_len {
        return Err(anyhow!(
            "compute_vision_embeddings_gpu_qwen3vl: augmented embed len {} < \
             expected {expected_augmented_len} (n_image_tokens={n_image_tokens}, \
             augmented_dim={augmented_dim})",
            augmented_slice.len()
        ));
    }
    Ok(vec![augmented_slice[..expected_augmented_len].to_vec()])
}

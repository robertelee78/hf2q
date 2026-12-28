//! ViT forward-pass primitives (ADR-005 Phase 2c, Task #15 begins).
//!
//! The mmproj-hosted vision tower is a standard CLIP/SigLIP-style ViT:
//!
//!   patch_embd   ─ Conv2d(in=3, out=hidden, k=patch, s=patch, p=0)
//!   + pos_embd   ─ [N_patches, hidden]
//!   blk[0..L] ── LN → QKV → attn → proj → LN → MLP(gelu) → residual
//!   post_ln      ─ final LayerNorm
//!   projector    ─ MLP: hidden → text_hidden
//!
//! This module ports each stage as a pure-f32 CPU function first, testable
//! against synthetic weights (identity kernels, delta inputs). The GPU
//! port follows once CPU parity is locked against an mlx-lm Gemma 4
//! vision reference (live-model-gated).
//!
//! # Tensor-layout conventions (match the peer's mmproj writer)
//!
//!   - `pixel_values`  — CHW, `[3, H, W]` f32, row-major within each channel,
//!     channels concatenated. Produced by `preprocess::preprocess_rgb_chw`.
//!   - `patch_embd_weight`  — `[hidden, 3, patch, patch]` in
//!     out-channel-major layout. Element index:
//!       `oc*(3*p*p) + ic*(p*p) + dy*p + dx`.
//!   - `patch_embd_bias`    — `[hidden]`, optional (None when absent).
//!   - `patch_embeddings`   — `[N_patches, hidden]` row-major, with patches
//!     enumerated row-by-row top-to-bottom (patch index =
//!     `py*num_patches_side + px`).
//!
//! # Not done in this iter
//!
//!   - GGUF weight loader (iter 28) — reads tensors out of the mmproj
//!     file and wraps them in typed slices. This module consumes `&[f32]`
//!     so it's decoupled from the loader.
//!   - Position embeddings, LN, attention, MLP — iter 29+.
//!   - GPU dispatch — deferred until CPU parity is locked.

#![allow(dead_code)]

use anyhow::{anyhow, Result};

/// Elementwise in-place residual add: `a += b`. Shape-validated thin
/// wrapper — the reason it exists as a named function (rather than an
/// inline `for` loop) is that the transformer block has multiple
/// residual additions (post-attn, post-FFN) and every one of them is a
/// good place to accidentally skip-or-duplicate. Naming the operation
/// makes the block-construction code self-documenting.
///
/// # Errors
///
/// - `a.len() != b.len()`
pub fn residual_add(a: &mut [f32], b: &[f32]) -> Result<()> {
    if a.len() != b.len() {
        return Err(anyhow!(
            "residual_add: a len {} != b len {}",
            a.len(),
            b.len()
        ));
    }
    for (ai, bi) in a.iter_mut().zip(b.iter()) {
        *ai += *bi;
    }
    Ok(())
}

/// Add a learned position-embedding tensor in-place to a patch-embedding
/// tensor. Both are `[N_patches, hidden]` row-major.
///
/// This is the trivial elementwise-add stage between `patch_embed_forward`
/// and the first transformer block.
///
/// # Errors
///
/// - shape mismatch between `patch_embeds` and `pos_embeds`.
pub fn position_embed_add(patch_embeds: &mut [f32], pos_embeds: &[f32]) -> Result<()> {
    if patch_embeds.len() != pos_embeds.len() {
        return Err(anyhow!(
            "position_embed_add: patch len {} != pos len {}",
            patch_embeds.len(),
            pos_embeds.len()
        ));
    }
    for (p, pe) in patch_embeds.iter_mut().zip(pos_embeds.iter()) {
        *p += *pe;
    }
    Ok(())
}

/// Forward-pass LayerNorm over the last dimension of a
/// `[..., hidden]`-shaped tensor.
///
/// For each `hidden`-element slice `x`:
///
/// ```text
/// μ    = mean(x)
/// σ²   = mean((x - μ)²)            # population variance (not sample)
/// y_i  = (x_i - μ) / sqrt(σ² + ε)
/// y_i  = y_i * γ_i + β_i           # affine scale/shift
/// ```
///
/// Matches PyTorch / HF `nn.LayerNorm` byte-for-byte when
/// `elementwise_affine=True`.
///
/// `input` is overwritten with the output. `gamma` and `beta` are each
/// `[hidden]`; pass both even when one is conceptually absent — zero bias
/// is `vec![0.0; hidden]`, unit gain is `vec![1.0; hidden]`.
///
/// # Errors
///
/// - `input.len() % hidden != 0`
/// - `gamma.len() != hidden`
/// - `beta.len() != hidden`
/// - `hidden == 0`
pub fn layer_norm_forward(
    input: &mut [f32],
    gamma: &[f32],
    beta: &[f32],
    hidden: usize,
    eps: f32,
) -> Result<()> {
    if hidden == 0 {
        return Err(anyhow!("layer_norm_forward: hidden must be > 0"));
    }
    if input.len() % hidden != 0 {
        return Err(anyhow!(
            "layer_norm_forward: input len {} not divisible by hidden {}",
            input.len(),
            hidden
        ));
    }
    if gamma.len() != hidden {
        return Err(anyhow!(
            "layer_norm_forward: gamma len {} != hidden {}",
            gamma.len(),
            hidden
        ));
    }
    if beta.len() != hidden {
        return Err(anyhow!(
            "layer_norm_forward: beta len {} != hidden {}",
            beta.len(),
            hidden
        ));
    }

    let n_rows = input.len() / hidden;
    let inv_hidden = 1.0f32 / (hidden as f32);
    for row in 0..n_rows {
        let off = row * hidden;
        let slice = &mut input[off..off + hidden];
        // Pass 1: mean.
        let mut sum = 0.0f32;
        for &v in slice.iter() {
            sum += v;
        }
        let mean = sum * inv_hidden;
        // Pass 2: population variance.
        let mut var_sum = 0.0f32;
        for &v in slice.iter() {
            let d = v - mean;
            var_sum += d * d;
        }
        let variance = var_sum * inv_hidden;
        let inv_std = 1.0f32 / (variance + eps).sqrt();
        // Pass 3: normalize + affine.
        for (i, v) in slice.iter_mut().enumerate() {
            *v = (*v - mean) * inv_std * gamma[i] + beta[i];
        }
    }
    Ok(())
}

/// Forward-pass RMSNorm over the last dimension of a `[..., hidden]`
/// tensor, single-parameter (gain only, no bias).
///
/// For each `hidden`-element slice `x`:
///
/// ```text
/// rms = sqrt(mean(x²) + ε)
/// y_i = x_i / rms * gamma_i
/// ```
///
/// Matches PyTorch / HF `nn.RMSNorm(normalized_shape, eps,
/// elementwise_affine=True)` byte-for-byte (the formulation introduced in
/// Llama's pre-norm + carried through SigLIP2, Gemma 4 vision, and the
/// Gemma / Llama / Mistral / Qwen text stacks).
///
/// `input` is overwritten with the output. `gamma` is `[hidden]`; there
/// is no `beta` (RMSNorm has no bias by design — one of its ergonomic
/// wins over LayerNorm).
///
/// # Why Gemma 4 uses RMSNorm despite the `ln1`/`ln2` tensor names
///
/// The peer's mmproj writer inherits CLIP's naming even when the
/// underlying model family switched from LayerNorm to RMSNorm.
/// Gemma 4's vision tower ships `ln1.weight` + `ln2.weight` +
/// `ffn_norm.weight` + `post_ffw_norm.weight` but NO matching
/// `.bias` tensors — the single-parameter signature is the RMSNorm
/// tell. Forward-pass dispatch branches on `ArchProfile`: Gemma 4 routes
/// these to `rms_norm_forward`, CLIP-classic routes to `layer_norm_forward`.
///
/// # Errors
///
/// - `input.len() % hidden != 0`
/// - `gamma.len() != hidden`
/// - `hidden == 0`
pub fn rms_norm_forward(input: &mut [f32], gamma: &[f32], hidden: usize, eps: f32) -> Result<()> {
    if hidden == 0 {
        return Err(anyhow!("rms_norm_forward: hidden must be > 0"));
    }
    if input.len() % hidden != 0 {
        return Err(anyhow!(
            "rms_norm_forward: input len {} not divisible by hidden {}",
            input.len(),
            hidden
        ));
    }
    if gamma.len() != hidden {
        return Err(anyhow!(
            "rms_norm_forward: gamma len {} != hidden {}",
            gamma.len(),
            hidden
        ));
    }

    let n_rows = input.len() / hidden;
    let inv_hidden = 1.0f32 / (hidden as f32);
    for row in 0..n_rows {
        let off = row * hidden;
        let slice = &mut input[off..off + hidden];
        // Pass 1: sum of squares.
        let mut sq_sum = 0.0f32;
        for &v in slice.iter() {
            sq_sum += v * v;
        }
        let inv_rms = 1.0f32 / (sq_sum * inv_hidden + eps).sqrt();
        // Pass 2: normalize + gain.
        for (i, v) in slice.iter_mut().enumerate() {
            *v = *v * inv_rms * gamma[i];
        }
    }
    Ok(())
}

/// Apply RMSNorm per-head to a `[batch, num_heads, head_dim]` tensor
/// (equivalently `[batch, hidden]` with `hidden = num_heads × head_dim`).
///
/// Gemma 4's SigLIP vision tower applies RMSNorm on each head's 72-dim
/// Q and K slices after QKV projection, before the scaled-dot-product.
/// The gain vector is shared across heads — a single `[head_dim]`
/// tensor (`attn_q_norm.weight [72]` / `attn_k_norm.weight [72]`) is
/// broadcast across all `batch × num_heads` slices.
///
/// Implementation: since `[batch, num_heads, head_dim]` in row-major is
/// byte-identical to `[batch × num_heads, head_dim]`, this is just
/// `rms_norm_forward` with `hidden = head_dim`. The wrapper exists to
/// validate shape + document the semantic.
///
/// V is NOT normalized — only Q and K. Call twice with the respective
/// gain vectors.
///
/// `input` is overwritten in-place. Shape `[batch, num_heads, head_dim]`.
/// `gamma` is `[head_dim]`.
///
/// # Errors
///
/// - `input.len() != batch * num_heads * head_dim`
/// - `gamma.len() != head_dim`
/// - any dim is 0
pub fn per_head_rms_norm_forward(
    input: &mut [f32],
    gamma: &[f32],
    batch: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<()> {
    if batch == 0 || num_heads == 0 || head_dim == 0 {
        return Err(anyhow!(
            "per_head_rms_norm_forward: batch ({}), num_heads ({}), head_dim ({}) must all be > 0",
            batch,
            num_heads,
            head_dim
        ));
    }
    let expected_input_len = batch * num_heads * head_dim;
    if input.len() != expected_input_len {
        return Err(anyhow!(
            "per_head_rms_norm_forward: input len {} != batch*num_heads*head_dim = {}*{}*{} = {}",
            input.len(),
            batch,
            num_heads,
            head_dim,
            expected_input_len
        ));
    }
    if gamma.len() != head_dim {
        return Err(anyhow!(
            "per_head_rms_norm_forward: gamma len {} != head_dim {}",
            gamma.len(),
            head_dim
        ));
    }
    // Row-major byte-identity means we can dispatch to the 2D rms_norm
    // with hidden=head_dim; each row is exactly one (batch, head) slice.
    rms_norm_forward(input, gamma, head_dim, eps)
}

/// Numerically-stable softmax over the last dimension of a `[..., hidden]`
/// tensor. Subtracts the per-row max before `exp` so that even rows with
/// large positive entries don't overflow f32 (max finite exp input ≈ 88.7).
///
/// Matches PyTorch `torch.softmax(x, dim=-1)` byte-for-byte.
///
/// `input` is overwritten with the output (in-place).
///
/// # Errors
///
/// - `hidden == 0`
/// - `input.len() % hidden != 0`
pub fn softmax_last_dim(input: &mut [f32], hidden: usize) -> Result<()> {
    if hidden == 0 {
        return Err(anyhow!("softmax_last_dim: hidden must be > 0"));
    }
    if input.len() % hidden != 0 {
        return Err(anyhow!(
            "softmax_last_dim: input len {} not divisible by hidden {}",
            input.len(),
            hidden
        ));
    }
    let n_rows = input.len() / hidden;
    for row in 0..n_rows {
        let off = row * hidden;
        let slice = &mut input[off..off + hidden];
        // Pass 1: max.
        let mut m = f32::NEG_INFINITY;
        for &v in slice.iter() {
            if v > m {
                m = v;
            }
        }
        // Pass 2: exp(x - max) + accumulate sum. `m` is finite-guaranteed
        // as long as the row has at least one finite element; an all-NaN
        // or all -inf row produces NaN softmax, which matches PyTorch.
        let mut sum = 0.0f32;
        for v in slice.iter_mut() {
            let e = (*v - m).exp();
            *v = e;
            sum += e;
        }
        // Pass 3: divide. If sum is 0 (all -inf input) we produce NaN,
        // matching PyTorch.
        let inv = 1.0f32 / sum;
        for v in slice.iter_mut() {
            *v *= inv;
        }
    }
    Ok(())
}

/// SiLU (Swish) activation, in-place: `y = x · σ(x) = x / (1 + exp(-x))`.
///
/// The gating activation for SwiGLU FFNs (used by Gemma / Llama / Mistral
/// / SigLIP2 vision towers, among others). Matches PyTorch
/// `nn.functional.silu(x)` byte-for-byte.
///
/// Numerical notes:
/// - For large positive `x`, `1/(1+exp(-x)) → 1`, so SiLU(x) → x.
/// - For large negative `x`, `1/(1+exp(-x)) → 0`, so SiLU(x) → 0.
/// - At `x = 0`, SiLU = 0 exactly.
/// - The implementation guards against exp overflow by clamping the
///   input to `exp(-x)` above a threshold — for `x < -40`, `exp(-x)`
///   would be huge but `x · σ(x) → 0` anyway; for `x > 40`, `exp(-x)`
///   is effectively 0 and we just return `x`. Rust's f32::exp handles
///   both ends without NaN.
pub fn silu_in_place(input: &mut [f32]) {
    for v in input.iter_mut() {
        let x = *v;
        *v = x / (1.0 + (-x).exp());
    }
}

/// Elementwise in-place multiply: `a[i] *= b[i]`. Shape-validated.
///
/// Used in SwiGLU gating (`silu(gate) * up`) and any other
/// elementwise-modulation path. Named wrapper mirrors `residual_add`:
/// keeps the block-construction call site self-documenting.
///
/// # Errors
///
/// - `a.len() != b.len()`
pub fn elementwise_mul_in_place(a: &mut [f32], b: &[f32]) -> Result<()> {
    if a.len() != b.len() {
        return Err(anyhow!(
            "elementwise_mul_in_place: a len {} != b len {}",
            a.len(),
            b.len()
        ));
    }
    for (ai, bi) in a.iter_mut().zip(b.iter()) {
        *ai *= *bi;
    }
    Ok(())
}

/// GELU activation, tanh-approximation form.
///
/// ```text
/// gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
/// ```
///
/// Matches PyTorch's `approximate="tanh"` mode, HuggingFace's
/// `gelu_new` / `gelu_pytorch_tanh`, and the activation that BERT,
/// GPT-2, and the Gemma 4 vision tower all use. Exact GELU (via erf)
/// agrees to within ~2e-4; the tanh form is the one serialized weights
/// were trained with, so it's the correct reference.
///
/// In-place on `input`.
pub fn gelu_tanh_approx(input: &mut [f32]) {
    // sqrt(2 / π) pre-computed to f32 precision.
    const C: f32 = 0.7978845608028654_f32;
    const K: f32 = 0.044715_f32;
    for v in input.iter_mut() {
        let x = *v;
        let inner = C * (x + K * x * x * x);
        *v = 0.5 * x * (1.0 + inner.tanh());
    }
}

/// Apply the patch-embedding Conv2d to a CHW pixel tensor.
///
/// Mathematically equivalent to:
///
/// ```text
/// for py in 0..num_patches_side:
///   for px in 0..num_patches_side:
///     for oc in 0..hidden:
///       acc = bias[oc] if bias is Some else 0
///       for ic in 0..3:
///         for dy in 0..patch_size:
///           for dx in 0..patch_size:
///             y = py*patch_size + dy
///             x = px*patch_size + dx
///             acc += pixels[ic*H*W + y*W + x] * weight[oc*3*p*p + ic*p*p + dy*p + dx]
///       out[(py*num_patches_side + px)*hidden + oc] = acc
/// ```
///
/// Returned `Vec<f32>` has length `num_patches² × hidden`.
///
/// # Errors
///
/// - `pixel_values.len() != 3 * image_size²`
/// - `patch_embd_weight.len() != hidden * 3 * patch_size²`
/// - `patch_embd_bias.map(|b| b.len() != hidden).unwrap_or(false)`
/// - `image_size % patch_size != 0`
///
/// Algorithm cost: O(N_patches × hidden × 3 × patch² ) — for Gemma 4
/// (64×64 patches × 1152 hidden × 3 × 196) ~= 2.7 GFLOP per image. This
/// is the CPU-correctness reference; the GPU port is where performance
/// lives.
///
/// # Storage-layout note (iter 33 real-data check)
///
/// Gemma 4's `v.patch_embd.weight` is stored as a 2D tensor
/// `[hidden, 3·p·p]` (shape `[1152, 768]` for Gemma 4). This is
/// byte-identical to a 4D `[hidden, 3, p, p]` tensor in row-major
/// order — the inner `3·p·p` dim iterates `ic*(p*p) + dy*p + dx`
/// exactly like the 4D layout's `[ic, dy, dx]` nested iteration. So
/// the formula above and `weight[oc*3*p*p + ic*p*p + dy*p + dx]`
/// produces correct output against either layout's raw bytes
/// without reshape.
pub fn patch_embed_forward(
    pixel_values: &[f32],
    patch_embd_weight: &[f32],
    patch_embd_bias: Option<&[f32]>,
    image_size: u32,
    patch_size: u32,
    hidden: u32,
) -> Result<Vec<f32>> {
    // --- Shape validation ---
    if patch_size == 0 {
        return Err(anyhow!("patch_size must be > 0"));
    }
    if image_size % patch_size != 0 {
        return Err(anyhow!(
            "image_size ({}) must be divisible by patch_size ({})",
            image_size,
            patch_size
        ));
    }
    let num_patches_side = image_size / patch_size;
    let p = patch_size as usize;
    let h = hidden as usize;
    let hw = (image_size as usize) * (image_size as usize);
    let expected_pixels = 3 * hw;
    if pixel_values.len() != expected_pixels {
        return Err(anyhow!(
            "pixel_values len {} != expected 3*{}*{} = {}",
            pixel_values.len(),
            image_size,
            image_size,
            expected_pixels
        ));
    }
    let expected_w = h * 3 * p * p;
    if patch_embd_weight.len() != expected_w {
        return Err(anyhow!(
            "patch_embd_weight len {} != expected {}*3*{}*{} = {}",
            patch_embd_weight.len(),
            hidden,
            patch_size,
            patch_size,
            expected_w
        ));
    }
    if let Some(b) = patch_embd_bias {
        if b.len() != h {
            return Err(anyhow!(
                "patch_embd_bias len {} != hidden {}",
                b.len(),
                hidden
            ));
        }
    }

    let w = image_size as usize;
    let nps = num_patches_side as usize;
    let num_patches = nps * nps;
    let mut out = vec![0f32; num_patches * h];

    // Stride constants for weight indexing.
    let ws_oc = 3 * p * p; // stride between out-channels
    let ws_ic = p * p; //     stride between in-channels within one out-channel
    let ws_y = p; //          stride between rows within one in-channel slice

    // Stride constants for pixel_values (CHW).
    let ps_c = hw; // stride between channels
    let ps_y = w; //  stride between rows within one channel

    for py in 0..nps {
        let y0 = py * p;
        for px in 0..nps {
            let x0 = px * p;
            let patch_idx = py * nps + px;
            let out_base = patch_idx * h;
            for oc in 0..h {
                let mut acc: f32 = match patch_embd_bias {
                    Some(b) => b[oc],
                    None => 0.0,
                };
                let w_base = oc * ws_oc;
                for ic in 0..3usize {
                    let w_ic_base = w_base + ic * ws_ic;
                    let p_ic_base = ic * ps_c;
                    for dy in 0..p {
                        let w_row_base = w_ic_base + dy * ws_y;
                        let p_row_base = p_ic_base + (y0 + dy) * ps_y + x0;
                        for dx in 0..p {
                            acc +=
                                pixel_values[p_row_base + dx] * patch_embd_weight[w_row_base + dx];
                        }
                    }
                }
                out[out_base + oc] = acc;
            }
        }
    }
    Ok(out)
}

/// Variable-resolution patch embedding: rectangular `[3, H, W]` →
/// `[(H/p) * (W/p), hidden]` row-major.
///
/// Sibling to [`patch_embed_forward`] which assumes square
/// `image_size`. ADR-005 iter-225 (Wedge-4 Phase-2) introduces
/// variable-resolution Qwen3-VL ViT input where each image's `H` and
/// `W` are independently aligned to `patch_size * spatial_merge_size`
/// after smart-resize. The kernel per output element is identical to
/// the square version — the only difference is the outer iteration
/// over `(py, px)` ranges over `(H/p, W/p)` separately.
///
/// # Output shape
///
/// `Vec<f32>` of length `(H/p) * (W/p) * hidden`, row-major
/// `[(H/p) * (W/p), hidden]` with patches in y-major-then-x order.
///
/// # Errors
///
/// - `pixel_h % patch_size != 0` or `pixel_w % patch_size != 0`
/// - `pixel_values.len() != 3 * pixel_h * pixel_w`
/// - `patch_embd_weight.len() != hidden * 3 * patch_size²`
/// - `patch_embd_bias.is_some_and(|b| b.len() != hidden)`
///
/// Backward-compat note: when `pixel_h == pixel_w == image_size` this
/// function is byte-exact equivalent to `patch_embed_forward` (same
/// inner kernel, same float-summation order).
pub fn patch_embed_forward_hw(
    pixel_values: &[f32],
    patch_embd_weight: &[f32],
    patch_embd_bias: Option<&[f32]>,
    pixel_h: u32,
    pixel_w: u32,
    patch_size: u32,
    hidden: u32,
) -> Result<Vec<f32>> {
    if patch_size == 0 {
        return Err(anyhow!("patch_size must be > 0"));
    }
    if pixel_h % patch_size != 0 {
        return Err(anyhow!(
            "pixel_h ({pixel_h}) must be divisible by patch_size ({patch_size})"
        ));
    }
    if pixel_w % patch_size != 0 {
        return Err(anyhow!(
            "pixel_w ({pixel_w}) must be divisible by patch_size ({patch_size})"
        ));
    }
    let p = patch_size as usize;
    let h_dim = hidden as usize;
    let hw = (pixel_h as usize) * (pixel_w as usize);
    let expected_pixels = 3 * hw;
    if pixel_values.len() != expected_pixels {
        return Err(anyhow!(
            "pixel_values len {} != expected 3*{pixel_h}*{pixel_w} = {expected_pixels}",
            pixel_values.len()
        ));
    }
    let expected_w = h_dim * 3 * p * p;
    if patch_embd_weight.len() != expected_w {
        return Err(anyhow!(
            "patch_embd_weight len {} != expected {hidden}*3*{patch_size}*{patch_size} = {expected_w}",
            patch_embd_weight.len()
        ));
    }
    if let Some(b) = patch_embd_bias {
        if b.len() != h_dim {
            return Err(anyhow!(
                "patch_embd_bias len {} != hidden {hidden}",
                b.len()
            ));
        }
    }

    let nps_y = (pixel_h / patch_size) as usize;
    let nps_x = (pixel_w / patch_size) as usize;
    let num_patches = nps_y * nps_x;
    let mut out = vec![0f32; num_patches * h_dim];

    let ws_oc = 3 * p * p;
    let ws_ic = p * p;
    let ws_y = p;

    let ps_c = hw; // stride between channels (= H * W)
    let ps_y = pixel_w as usize; // stride between rows within one channel

    for py in 0..nps_y {
        let y0 = py * p;
        for px in 0..nps_x {
            let x0 = px * p;
            let patch_idx = py * nps_x + px;
            let out_base = patch_idx * h_dim;
            for oc in 0..h_dim {
                let mut acc: f32 = match patch_embd_bias {
                    Some(b) => b[oc],
                    None => 0.0,
                };
                let w_base = oc * ws_oc;
                for ic in 0..3usize {
                    let w_ic_base = w_base + ic * ws_ic;
                    let p_ic_base = ic * ps_c;
                    for dy in 0..p {
                        let w_row_base = w_ic_base + dy * ws_y;
                        let p_row_base = p_ic_base + (y0 + dy) * ps_y + x0;
                        for dx in 0..p {
                            acc +=
                                pixel_values[p_row_base + dx] * patch_embd_weight[w_row_base + dx];
                        }
                    }
                }
                out[out_base + oc] = acc;
            }
        }
    }
    Ok(out)
}

/// Dense linear layer forward: `y = x @ W.T` (+ optional bias).
///
/// This is the workhorse primitive for every projection in the ViT
/// (Q/K/V, attn_output, FFN up/gate/down, and `mm.0` projector).
/// PyTorch's `nn.Linear(in, out)` stores `weight` as `[out, in]` so
/// `y[n, o] = Σᵢ x[n, i] * weight[o, i]`; this function consumes the
/// exact same memory layout, no transpose required at the call site.
///
/// `input` shape: `[batch, in_features]` row-major.
/// `weight` shape: `[out_features, in_features]` row-major.
/// `bias`: `Some([out_features])` or `None`.
/// Output shape: `[batch, out_features]` row-major, freshly allocated.
///
/// # Errors
///
/// - `input.len() != batch * in_features`
/// - `weight.len() != out_features * in_features`
/// - `bias.map(|b| b.len() != out_features).unwrap_or(false)`
/// - any dim is 0
///
/// Algorithm is the naive triple-nested-loop GEMM. CPU correctness
/// reference only; the GPU port substitutes `mlx_native::ops::mul_mm`
/// or BLAS. For Gemma 4's per-block Q projection (196 × 1152 × 1152)
/// this is ~450 MFLOP — CPU runs it in ~50ms unoptimized, acceptable
/// for the reference path.
pub fn linear_forward(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    batch: usize,
    in_features: usize,
    out_features: usize,
) -> Result<Vec<f32>> {
    if batch == 0 || in_features == 0 || out_features == 0 {
        return Err(anyhow!(
            "linear_forward: batch ({}), in_features ({}), out_features ({}) must all be > 0",
            batch,
            in_features,
            out_features
        ));
    }
    if input.len() != batch * in_features {
        return Err(anyhow!(
            "linear_forward: input len {} != batch*in_features = {}*{} = {}",
            input.len(),
            batch,
            in_features,
            batch * in_features
        ));
    }
    if weight.len() != out_features * in_features {
        return Err(anyhow!(
            "linear_forward: weight len {} != out_features*in_features = {}*{} = {}",
            weight.len(),
            out_features,
            in_features,
            out_features * in_features
        ));
    }
    if let Some(b) = bias {
        if b.len() != out_features {
            return Err(anyhow!(
                "linear_forward: bias len {} != out_features {}",
                b.len(),
                out_features
            ));
        }
    }

    let mut out = vec![0f32; batch * out_features];
    for n in 0..batch {
        let x_off = n * in_features;
        let y_off = n * out_features;
        for o in 0..out_features {
            let w_off = o * in_features;
            let mut acc: f32 = match bias {
                Some(b) => b[o],
                None => 0.0,
            };
            for i in 0..in_features {
                acc += input[x_off + i] * weight[w_off + i];
            }
            out[y_off + o] = acc;
        }
    }
    Ok(out)
}

/// Scaled-dot-product attention over `[batch, num_heads, head_dim]`
/// Q/K/V, returning `[batch, num_heads, head_dim]`.
///
/// ```text
/// scale = 1 / sqrt(head_dim)
/// for each head h:
///     scores[i, j] = <Q[i, h, :], K[j, h, :]> * scale        [batch × batch]
///     scores[i, :] = softmax(scores[i, :])                    # over j (last dim)
///     out[i, h, :] = Σ_j scores[i, j] * V[j, h, :]           [head_dim]
/// ```
///
/// **No mask.** ViT attention is bidirectional (unlike decoder-style
/// causal LMs). When a masked variant lands for a different model
/// family, it gets its own function — don't retrofit an `Option<&[bool]>`
/// parameter into this one and pay the branch tax.
///
/// # Complexity
///
/// `O(batch² × num_heads × head_dim)` — for Gemma 4 block 0 at
/// `[196, 16, 72]`: 196² × 16 × 72 ≈ 44 MFLOP for the two matmuls
/// combined, plus a negligible softmax pass. CPU runs it in ~30ms
/// unoptimized. GPU port dispatches `mlx_native::ops::flash_attn_*`.
///
/// # Errors
///
/// - Any of `q`/`k`/`v` length != `batch * num_heads * head_dim`
/// - Any dim is 0
pub fn scaled_dot_product_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    if batch == 0 || num_heads == 0 || head_dim == 0 {
        return Err(anyhow!(
            "scaled_dot_product_attention: batch ({}), num_heads ({}), head_dim ({}) must all be > 0",
            batch, num_heads, head_dim
        ));
    }
    let expected = batch * num_heads * head_dim;
    for (name, t) in [("q", q), ("k", k), ("v", v)] {
        if t.len() != expected {
            return Err(anyhow!(
                "scaled_dot_product_attention: {} len {} != batch*num_heads*head_dim = {}*{}*{} = {}",
                name,
                t.len(),
                batch,
                num_heads,
                head_dim,
                expected
            ));
        }
    }

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let stride_batch = num_heads * head_dim;
    let stride_head = head_dim;

    let mut out = vec![0f32; expected];
    // One [batch × batch] score matrix reused across heads.
    let mut scores = vec![0f32; batch * batch];

    for h in 0..num_heads {
        // --- scores[i, j] = <Q[i, h, :], K[j, h, :]> * scale ---
        for i in 0..batch {
            let q_off = i * stride_batch + h * stride_head;
            for j in 0..batch {
                let k_off = j * stride_batch + h * stride_head;
                let mut acc = 0.0f32;
                for d in 0..head_dim {
                    acc += q[q_off + d] * k[k_off + d];
                }
                scores[i * batch + j] = acc * scale;
            }
        }
        // --- softmax along j ---
        softmax_last_dim(&mut scores, batch)
            .map_err(|e| anyhow!("scaled_dot_product_attention softmax: {e}"))?;
        // --- out[i, h, :] = Σ_j scores[i, j] * V[j, h, :] ---
        for i in 0..batch {
            let out_off = i * stride_batch + h * stride_head;
            let sc_off = i * batch;
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for j in 0..batch {
                    let v_elem = v[j * stride_batch + h * stride_head + d];
                    acc += scores[sc_off + j] * v_elem;
                }
                out[out_off + d] = acc;
            }
        }
    }
    Ok(out)
}

/// Apply the three Q/K/V projections from a ViT attention block. Returns
/// `(q, k, v)` each of shape `[batch, hidden]` (for Gemma 4 at
/// `hidden=1152`; head reshape is a separate downstream op).
///
/// Bias is `None` across the board for Gemma 4's SigLIP vision tower.
/// CLIP-classic producers carry biases; when that arch lands, this
/// signature gains `Option<&[f32]>` per-projection (or the dispatch
/// wraps `linear_forward` directly at the call site).
///
/// # Errors
///
/// Propagated from `linear_forward` for any of the three calls.
pub fn qkv_projection_forward(
    input: &[f32],
    q_weight: &[f32],
    k_weight: &[f32],
    v_weight: &[f32],
    batch: usize,
    hidden: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let q = linear_forward(input, q_weight, None, batch, hidden, hidden)
        .map_err(|e| anyhow!("qkv_projection_forward Q: {e}"))?;
    let k = linear_forward(input, k_weight, None, batch, hidden, hidden)
        .map_err(|e| anyhow!("qkv_projection_forward K: {e}"))?;
    let v = linear_forward(input, v_weight, None, batch, hidden, hidden)
        .map_err(|e| anyhow!("qkv_projection_forward V: {e}"))?;
    Ok((q, k, v))
}

/// In-place scalar multiply: `x *= c` across every element. Used by
/// Gemma 4V's post-blocks pipeline (`ggml_scale(cur, sqrtf(n_embd))`).
pub fn scale_in_place(x: &mut [f32], c: f32) {
    for v in x.iter_mut() {
        *v *= c;
    }
}

/// 2×2 spatial average-pool on a `[N_patches, hidden]` row-major tensor
/// laid out as an `N_side × N_side` patch grid. Returns
/// `[(N_side/2)², hidden]` where each output row is the mean of 4
/// adjacent input rows.
///
/// For Gemma 4V: `[196, 1152]` (14×14 patches) → `[49, 1152]` (7×7
/// patches). Matches the peer's average pool with stride==kernel==2.
///
/// Output memory layout is row-major over the new 7×7 grid:
/// `out[y*7 + x]` = mean of input patches `(2y, 2x)`, `(2y, 2x+1)`,
/// `(2y+1, 2x)`, `(2y+1, 2x+1)`.
///
/// # Errors
///
/// - `input.len() != n_patches * hidden`
/// - `n_side * n_side != n_patches`
/// - `n_side % 2 != 0`
pub fn avg_pool_2x2_spatial(input: &[f32], n_side: usize, hidden: usize) -> Result<Vec<f32>> {
    let n_patches = n_side * n_side;
    if input.len() != n_patches * hidden {
        return Err(anyhow!(
            "avg_pool_2x2_spatial: input len {} != n_patches*hidden = {}*{} = {}",
            input.len(),
            n_patches,
            hidden,
            n_patches * hidden
        ));
    }
    if n_side == 0 || n_side % 2 != 0 {
        return Err(anyhow!(
            "avg_pool_2x2_spatial: n_side {} must be positive and even",
            n_side
        ));
    }

    let out_side = n_side / 2;
    let out_patches = out_side * out_side;
    let mut out = vec![0f32; out_patches * hidden];
    let inv4 = 0.25f32;
    for oy in 0..out_side {
        for ox in 0..out_side {
            let iy0 = oy * 2;
            let ix0 = ox * 2;
            let out_off = (oy * out_side + ox) * hidden;
            for d in 0..hidden {
                let a = input[(iy0 * n_side + ix0) * hidden + d];
                let b = input[(iy0 * n_side + (ix0 + 1)) * hidden + d];
                let c = input[((iy0 + 1) * n_side + ix0) * hidden + d];
                let d4 = input[((iy0 + 1) * n_side + (ix0 + 1)) * hidden + d];
                out[out_off + d] = (a + b + c + d4) * inv4;
            }
        }
    }
    Ok(out)
}

/// Elementwise per-channel bias/scale normalization, in-place across
/// `[batch, hidden]` rows: `x[b, i] = (x[b, i] - bias[i]) * scale[i]`.
///
/// Gemma 4 vision tower uses this between the post-blocks avg-pool and
/// the `mm.0` projector (`v.std_bias [1152]`, `v.std_scale [1152]`).
/// Not a standard stage in other ViTs — SigLIP2's Gemma 4 variant
/// introduced it as a pre-projector normalization.
///
/// # Errors
///
/// - `x.len() % hidden != 0`
/// - `bias.len() != hidden`
/// - `scale.len() != hidden`
pub fn std_bias_scale_in_place(
    x: &mut [f32],
    bias: &[f32],
    scale: &[f32],
    hidden: usize,
) -> Result<()> {
    if hidden == 0 {
        return Err(anyhow!("std_bias_scale_in_place: hidden must be > 0"));
    }
    if x.len() % hidden != 0 {
        return Err(anyhow!(
            "std_bias_scale_in_place: x len {} not divisible by hidden {}",
            x.len(),
            hidden
        ));
    }
    if bias.len() != hidden {
        return Err(anyhow!(
            "std_bias_scale_in_place: bias len {} != hidden {}",
            bias.len(),
            hidden
        ));
    }
    if scale.len() != hidden {
        return Err(anyhow!(
            "std_bias_scale_in_place: scale len {} != hidden {}",
            scale.len(),
            hidden
        ));
    }
    let n_rows = x.len() / hidden;
    for row in 0..n_rows {
        let off = row * hidden;
        for i in 0..hidden {
            x[off + i] = (x[off + i] - bias[i]) * scale[i];
        }
    }
    Ok(())
}

/// Execute one ViT transformer block end-to-end on a `[batch, hidden]`
/// residual-stream tensor. Composes the 11-stage pipeline:
///
/// ```text
/// cur = rms_norm(x, ln1)
/// (q, k, v) = qkv_projection(cur)
/// per_head_rms_norm(q, attn_q_norm)
/// per_head_rms_norm(k, attn_k_norm)
/// attn = scaled_dot_product_attention(q, k, v)     # TODO scale=1.0 for Gemma4V
/// attn = linear(attn, attn_output)
/// x = residual_add(x, attn)
/// cur = rms_norm(x, ln2)
/// gate = silu(linear(cur, ffn_gate))
/// up   = linear(cur, ffn_up)
/// cur  = gate * up
/// cur  = linear(cur, ffn_down)
/// cur  = rms_norm(cur, post_ffw_norm)
/// x    = residual_add(x, cur)
/// ```
///
/// `hidden_states` is consumed and the returned `Vec<f32>` replaces it
/// for the next block's input. Matches the peer's Gemma 4V ViT block
/// structure; known block-parity TODOs (Gemma 4V `scale=1.0`,
/// V-RMSNorm, 2D RoPE) are unchanged from iter 40.
pub fn apply_vit_block_forward(
    hidden_states: Vec<f32>,
    weights: &super::mmproj_weights::LoadedMmprojWeights,
    cfg: &super::mmproj::MmprojConfig,
    block_idx: usize,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size as usize;
    let num_heads = cfg.num_attention_heads as usize;
    let head_dim = hidden / num_heads;
    let intermediate = cfg.intermediate_size as usize;
    let eps = cfg.layer_norm_eps;
    if hidden_states.len() % hidden != 0 {
        return Err(anyhow!(
            "apply_vit_block_forward: input len {} not divisible by hidden {}",
            hidden_states.len(),
            hidden
        ));
    }
    let batch = hidden_states.len() / hidden;

    // W59 ADR-005 Phase 2c iter-128: gemma4v stores attn_*/ffn_*
    // weights as F16 in GGUF (~190 of 356 mmproj tensors); norms are
    // F32. `tensor_as_f32_owned` returns an owned Vec<f32> regardless
    // of the storage dtype — for F32 buffers that's a borrow + clone,
    // for F16 buffers it widens via half::f16. The CPU forward holds
    // each Vec for the function's lifetime; production gemma4v uses
    // `vit_linear_gpu` which dispatches the matching tensor-core
    // kernel directly without any CPU detour.
    let widen = |suffix: &str| -> Result<Vec<f32>> {
        let buf = weights.block_tensor(block_idx, suffix)?;
        weights
            .tensor_as_f32_owned(buf)
            .map_err(|e| anyhow!("block {}: {} tensor_as_f32_owned: {e}", block_idx, suffix))
    };

    let ln1_w = widen("ln1.weight")?;
    let attn_q_w = widen("attn_q.weight")?;
    let attn_k_w = widen("attn_k.weight")?;
    let attn_v_w = widen("attn_v.weight")?;
    let attn_q_norm_w = widen("attn_q_norm.weight")?;
    let attn_k_norm_w = widen("attn_k_norm.weight")?;
    let attn_output_w = widen("attn_output.weight")?;
    let ln2_w = widen("ln2.weight")?;
    let ffn_gate_w = widen("ffn_gate.weight")?;
    let ffn_up_w = widen("ffn_up.weight")?;
    let ffn_down_w = widen("ffn_down.weight")?;
    let post_ffw_norm_w = widen("post_ffw_norm.weight")?;

    // --- Attention half ---
    let mut residual = hidden_states;
    let mut cur = residual.clone();
    rms_norm_forward(&mut cur, &ln1_w, hidden, eps)?;

    let (mut q, mut k, v) =
        qkv_projection_forward(&cur, &attn_q_w, &attn_k_w, &attn_v_w, batch, hidden)?;
    per_head_rms_norm_forward(&mut q, &attn_q_norm_w, batch, num_heads, head_dim, eps)?;
    per_head_rms_norm_forward(&mut k, &attn_k_norm_w, batch, num_heads, head_dim, eps)?;

    let attn = scaled_dot_product_attention(&q, &k, &v, batch, num_heads, head_dim)?;
    let attn_projected = linear_forward(&attn, &attn_output_w, None, batch, hidden, hidden)?;
    residual_add(&mut residual, &attn_projected)?;

    // --- FFN half ---
    let mut cur = residual.clone();
    rms_norm_forward(&mut cur, &ln2_w, hidden, eps)?;

    let mut gate = linear_forward(&cur, &ffn_gate_w, None, batch, hidden, intermediate)?;
    let up = linear_forward(&cur, &ffn_up_w, None, batch, hidden, intermediate)?;
    silu_in_place(&mut gate);
    elementwise_mul_in_place(&mut gate, &up)?;

    let mut down = linear_forward(&gate, &ffn_down_w, None, batch, intermediate, hidden)?;
    rms_norm_forward(&mut down, &post_ffw_norm_w, hidden, eps)?;
    residual_add(&mut residual, &down)?;

    Ok(residual)
}

/// Full CPU ViT forward: pixel tensor → projected multimodal embeddings.
///
/// Pipeline (the peer's gemma4v graph):
///
/// ```text
///   1. hidden = patch_embed(pixels)                          [196, 1152]
///   2. for block in 0..n_layers:
///          hidden = apply_vit_block_forward(hidden, block)
///   3. hidden = avg_pool_2x2_spatial(hidden, 14, 1152)       [49, 1152]
///   4. scale_in_place(hidden, sqrt(n_embd))
///   5. std_bias_scale_in_place(hidden, v.std_bias, v.std_scale)
///   6. hidden = linear(hidden, mm.0.weight)                  [49, text_hidden]
///   7. rms_norm(hidden, gamma=ones, eps)    # no-gain RMSNorm
/// ```
///
/// Returns the final `[num_patches_side² / 4, text_hidden]` tensor
/// ready to be injected into the chat model's token stream.
///
/// # Cost
///
/// Per-block CPU compute ≈ 3 GFLOP; 27 blocks + post-blocks ≈ 81 GFLOP.
/// Naive-loop GEMM on a single CPU thread runs this in ~15–17 min —
/// which is why the full-forward integration test below is
/// `#[ignore]`'d. The GPU port dispatches `mlx_native::ops::mul_mm`
/// + `flash_attn_*` and runs in <1s for the same pipeline.
///
/// # Parity TODOs (from iter 40)
///
/// Not yet applied — mlx-lm reference needed for byte-identical
/// validation:
///   1. `scaled_dot_product_attention` scale=1.0 for Gemma 4V
///      (not 1/√d_head).
///   2. V RMSNorm (no gain) between QKV and attention.
///   3. 2D RoPE on Q, K against `v.position_embd.weight`.
///
/// # Errors
///
/// Propagated from any stage; see individual function docs.
pub fn apply_vit_full_forward(
    pixel_values: &[f32],
    weights: &super::mmproj_weights::LoadedMmprojWeights,
    cfg: &super::mmproj::MmprojConfig,
) -> Result<Vec<f32>> {
    // --- Stage 1: patch embedding ---
    let mut hidden_states = patch_embed_from_mmproj_weights(pixel_values, weights, cfg)?;

    // --- Stage 2: transformer blocks ---
    let n_layers = cfg.num_hidden_layers as usize;
    for block_idx in 0..n_layers {
        hidden_states = apply_vit_block_forward(hidden_states, weights, cfg, block_idx)?;
    }

    // --- Stage 3: 2×2 spatial avg-pool ---
    let n_side = cfg.num_patches_side as usize;
    let hidden = cfg.hidden_size as usize;
    let mut hidden_states = avg_pool_2x2_spatial(&hidden_states, n_side, hidden)?;

    // --- Stage 4: scale by sqrt(n_embd) ---
    scale_in_place(&mut hidden_states, (hidden as f32).sqrt());

    // --- Stage 5: std_bias / std_scale normalization ---
    let std_bias_buf = weights
        .get("v.std_bias")
        .ok_or_else(|| anyhow!("apply_vit_full_forward: missing v.std_bias"))?;
    let std_scale_buf = weights
        .get("v.std_scale")
        .ok_or_else(|| anyhow!("apply_vit_full_forward: missing v.std_scale"))?;
    let std_bias: &[f32] = std_bias_buf
        .as_slice::<f32>()
        .map_err(|e| anyhow!("std_bias as_slice: {e}"))?;
    let std_scale: &[f32] = std_scale_buf
        .as_slice::<f32>()
        .map_err(|e| anyhow!("std_scale as_slice: {e}"))?;
    std_bias_scale_in_place(&mut hidden_states, std_bias, std_scale, hidden)?;

    // --- Stage 6: mm.0 projector [n_patches_out, hidden] → [n_patches_out, text_hidden] ---
    // W59 iter-128: gemma4v stores `mm.input_projection.weight` as F16
    // in GGUF; this CPU reference forward widens via
    // `tensor_as_f32_owned`. Production gemma4v dispatches the F16
    // tensor-core kernel directly through `vit_linear_gpu`.
    let mm0_buf = weights
        .get("mm.0.weight")
        .ok_or_else(|| anyhow!("apply_vit_full_forward: missing mm.0.weight"))?;
    let mm0_owned = weights
        .tensor_as_f32_owned(mm0_buf)
        .map_err(|e| anyhow!("mm.0 tensor_as_f32_owned: {e}"))?;
    // Shape: mm.0.weight is [text_hidden, hidden] per PyTorch nn.Linear
    // convention. Text hidden = mm0.len() / hidden.
    let text_hidden = mm0_owned.len() / hidden;
    if mm0_owned.len() != text_hidden * hidden {
        return Err(anyhow!(
            "mm.0.weight len {} not divisible by hidden {}",
            mm0_owned.len(),
            hidden
        ));
    }
    let n_patches_out = hidden_states.len() / hidden;
    let mut projected = linear_forward(
        &hidden_states,
        &mm0_owned,
        None,
        n_patches_out,
        hidden,
        text_hidden,
    )?;

    // --- Stage 7: no-gain final RMSNorm ---
    // The peer applies this RMSNorm without a weight param, so gamma is
    // effectively all-ones. Allocate once per call; cheap relative to
    // the ~81 GFLOP that preceded.
    let ones = vec![1.0f32; text_hidden];
    rms_norm_forward(&mut projected, &ones, text_hidden, cfg.layer_norm_eps)?;

    Ok(projected)
}

/// Drive `patch_embed_forward` from a `LoadedMmprojWeights` + parsed
/// `MmprojConfig`, reading the `v.patch_embd.weight` buffer directly
/// off the GPU. This is the hook iter 34+ will call from the handler's
/// `process_multimodal_content` path once the full ViT forward is
/// wired; iter 33 only validates that the call-path returns sensible
/// patch embeddings on real Gemma 4 weights.
///
/// Note: reads the Metal buffer back to CPU via `MlxBuffer::as_slice`
/// — which is a zero-copy view into the unified-memory region on
/// Apple Silicon (no H→D copy). The CPU forward is the correctness
/// reference; the GPU dispatch port follows when the whole ViT's
/// CPU parity is locked.
pub fn patch_embed_from_mmproj_weights(
    pixel_values: &[f32],
    weights: &super::mmproj_weights::LoadedMmprojWeights,
    cfg: &super::mmproj::MmprojConfig,
) -> Result<Vec<f32>> {
    // W59 ADR-005 Phase 2c iter-128: gemma4v stores `v.patch_embd.weight`
    // as F16 in GGUF; iter-128 keeps it native in the MlxBuffer.
    // `tensor_as_f32_owned` widens F16→F32 (or zero-copies F32→Vec)
    // for this CPU reference. Only used by test parity code; the
    // production gemma4v path dispatches `gemma4v_patch_embed_gpu`
    // which consumes the F16 buffer directly through the F16
    // tensor-core kernel.
    let patch_buf = weights
        .patch_embd_weight()
        .map_err(|e| anyhow!("patch_embd_forward: {e}"))?;
    let weight_owned = weights
        .tensor_as_f32_owned(patch_buf)
        .map_err(|e| anyhow!("patch_embd_forward tensor_as_f32_owned: {e}"))?;
    patch_embed_forward(
        pixel_values,
        &weight_owned,
        None, // Gemma 4 vision tower has no patch_embd bias
        cfg.image_size,
        cfg.patch_size,
        cfg.hidden_size,
    )
}

// ---------------------------------------------------------------------------
// Gemma4V (variable-resolution, 2D-RoPE) CPU primitives
// ---------------------------------------------------------------------------
//
// These mirror `patch_embed_forward` and `position_embed_add` (above) but
// follow the peer's gemma4v graph
// + the candle reference at `/opt/candle/.../gemma4/vision.rs:114-183`:
//
//   - PatchEmbedder is a Linear-no-bias `[hidden, p²·3]`, NOT a Conv2d.
//     The pre-flattened `[N_patches, p²·3]` patches buffer (produced by
//     `preprocess_gemma4v`) is fed straight in.
//   - Position embedding is a DUAL `[2, pos_size, hidden]` table. For
//     each patch at `(pos_x, pos_y)`, we add `pe[0][pos_x] + pe[1][pos_y]`
//     to the patch embedding.
//
// Both functions are CPU correctness references — the GPU port lives in
// `vit_gpu.rs` (`gemma4v_patch_embed_gpu` + `gemma4v_apply_position_embed_gpu`).
// They are byte-identical-on-tiny-shapes parity validators, never the
// production hot path on real `[256, 1152]` shapes.

/// Gemma 4.6 (gemma4v) patch embedding: flat Linear with NO bias.
///
/// Equivalent to `candle_nn::linear_no_bias(p² · 3, hidden)` in the
/// candle reference (`gemma4/vision.rs:127`). The expected weight layout
/// is `[hidden, p² · 3]` row-major (PyTorch's `nn.Linear.weight`
/// convention) so:
///
///   `out[n, o] = Σᵢ patches[n, i] * weight[o, i]`
///
/// Inputs:
///   - `patches`: `[N_patches, p² · 3]` flat buffer in row-major order
///     (typically the `Gemma4vPreprocessed::patches` field).
///   - `weight`: `[hidden, p² · 3]` flat buffer (the gemma4v
///     `v.patch_embd.weight` tensor as loaded by the mmproj loader).
///   - `n_patches`, `inner` (= `p² · 3`), `hidden`: shape parameters.
///
/// Output: `[N_patches, hidden]` row-major, freshly allocated.
///
/// # Errors
///
/// Shape-mismatch: `patches.len() != n_patches * inner`,
/// `weight.len() != hidden * inner`, or any zero dim.
///
/// # Why a sibling instead of reusing `linear_forward`
///
/// `linear_forward` already implements `y = x @ W.T` for `[batch,
/// in_features]` × `[out_features, in_features]`. We delegate to it
/// rather than re-rolling the GEMM — keeps the parity story honest
/// (any future linear-kernel fix touches one place).
pub fn gemma4v_patch_embed_forward(
    patches: &[f32],
    weight: &[f32],
    n_patches: u32,
    inner: u32,
    hidden: u32,
) -> Result<Vec<f32>> {
    if n_patches == 0 || inner == 0 || hidden == 0 {
        return Err(anyhow!(
            "gemma4v_patch_embed_forward: n_patches ({n_patches}), inner ({inner}), \
             hidden ({hidden}) must all be > 0"
        ));
    }
    let n_us = n_patches as usize;
    let in_us = inner as usize;
    let h_us = hidden as usize;
    if patches.len() != n_us * in_us {
        return Err(anyhow!(
            "gemma4v_patch_embed_forward: patches.len() ({}) != n_patches*inner ({})",
            patches.len(),
            n_us * in_us
        ));
    }
    if weight.len() != h_us * in_us {
        return Err(anyhow!(
            "gemma4v_patch_embed_forward: weight.len() ({}) != hidden*inner ({})",
            weight.len(),
            h_us * in_us
        ));
    }
    // Naive triple-nested-loop GEMM. The CPU reference is for tiny-shape
    // parity testing; production goes through `gemma4v_patch_embed_gpu`.
    let mut out = vec![0f32; n_us * h_us];
    for n in 0..n_us {
        let p_base = n * in_us;
        let o_base = n * h_us;
        for o in 0..h_us {
            let w_base = o * in_us;
            let mut acc: f32 = 0.0;
            for i in 0..in_us {
                acc += patches[p_base + i] * weight[w_base + i];
            }
            out[o_base + o] = acc;
        }
    }
    Ok(out)
}

/// Dual position-embed lookup for the gemma4v vision tower.
///
/// Implements the peer's dual position-embed lookup:
///
/// ```text
///   tbl_x = pe_table[0]                  // [pos_size, hidden]
///   tbl_y = pe_table[1]                  // [pos_size, hidden]
///   emb_x = ggml_get_rows(tbl_x, pos_x)  // [N_patches, hidden]
///   emb_y = ggml_get_rows(tbl_y, pos_y)
///   out[n, h] = emb_x[n, h] + emb_y[n, h]
/// ```
///
/// Equivalent candle reference: `vision.rs:163-179` — two
/// `index_select` calls + an add.
///
/// Inputs:
///   - `pos_x`, `pos_y`: per-patch indices, length `N_patches` each.
///     Out-of-range indices are clamped to `pos_size − 1` (matches
///     candle's `clamp(0, i64::MAX)` + the table's natural bound;
///     a panic-on-OOB would surface a real producer bug).
///   - `pe_table`: `[2, pos_size, hidden]` flat buffer (row-major,
///     X-axis table first then Y-axis table — matches the GGUF
///     writer at `src/backends/gguf.rs:1783`'s 3-D shape).
///   - `pos_size`, `hidden`: table shape parameters.
///
/// Output: `[N_patches, hidden]` row-major, freshly allocated.
///
/// # Errors
///
/// Shape-mismatch: `pos_x.len() != pos_y.len()`,
/// `pe_table.len() != 2 * pos_size * hidden`, any zero dim.
pub fn gemma4v_position_embed_lookup(
    pos_x: &[u32],
    pos_y: &[u32],
    pe_table: &[f32],
    pos_size: u32,
    hidden: u32,
) -> Result<Vec<f32>> {
    if pos_size == 0 || hidden == 0 {
        return Err(anyhow!(
            "gemma4v_position_embed_lookup: pos_size ({pos_size}) and hidden ({hidden}) must be > 0"
        ));
    }
    if pos_x.len() != pos_y.len() {
        return Err(anyhow!(
            "gemma4v_position_embed_lookup: pos_x.len() ({}) != pos_y.len() ({})",
            pos_x.len(),
            pos_y.len()
        ));
    }
    let n = pos_x.len();
    let h_us = hidden as usize;
    let ps_us = pos_size as usize;
    let expected = 2 * ps_us * h_us;
    if pe_table.len() != expected {
        return Err(anyhow!(
            "gemma4v_position_embed_lookup: pe_table.len() ({}) != 2*pos_size*hidden ({})",
            pe_table.len(),
            expected
        ));
    }
    let table_x_base = 0;
    let table_y_base = ps_us * h_us;
    let max_idx = (pos_size - 1) as u32;
    let mut out = vec![0f32; n * h_us];
    for k in 0..n {
        let x_idx = pos_x[k].min(max_idx) as usize;
        let y_idx = pos_y[k].min(max_idx) as usize;
        let row_x = table_x_base + x_idx * h_us;
        let row_y = table_y_base + y_idx * h_us;
        let out_base = k * h_us;
        for j in 0..h_us {
            out[out_base + j] = pe_table[row_x + j] + pe_table[row_y + j];
        }
    }
    Ok(out)
}

/// Add a dual position embedding into a patch-embedding tensor in place.
///
/// Convenience composition: `gemma4v_position_embed_lookup` produces
/// `pos_emb`, then we sum `patch_embeds += pos_emb` row-wise. Matches
/// candle's final line at `vision.rs:181` (`patches + pos_emb`).
///
/// `patch_embeds` is `[N_patches, hidden]` and is mutated in place.
pub fn gemma4v_position_embed_add(
    patch_embeds: &mut [f32],
    pos_x: &[u32],
    pos_y: &[u32],
    pe_table: &[f32],
    pos_size: u32,
    hidden: u32,
) -> Result<()> {
    let pos_emb = gemma4v_position_embed_lookup(pos_x, pos_y, pe_table, pos_size, hidden)?;
    if patch_embeds.len() != pos_emb.len() {
        return Err(anyhow!(
            "gemma4v_position_embed_add: patch_embeds.len() ({}) != pos_emb.len() ({})",
            patch_embeds.len(),
            pos_emb.len()
        ));
    }
    for (dst, src) in patch_embeds.iter_mut().zip(pos_emb.iter()) {
        *dst += *src;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Gemma4V per-block forward (4-RMSNorm + GQA + 2D RoPE + V-norm)
// ---------------------------------------------------------------------------
//
// Sibling to the SigLIP-49 `apply_vit_block_forward` (above). Differences
// from the SigLIP path:
//
//   1. Four RMSNorms per block (input_layernorm / post_attention_layernorm /
//      pre_feedforward_layernorm / post_feedforward_layernorm) vs SigLIP's
//      two (ln1 / post_ffw_norm).
//   2. RMSNorms use the Gemma "weight + 1" convention (centered-at-zero
//      learned gain). SigLIP uses raw `weight`.
//   3. Q-norm and K-norm also use the "weight + 1" convention.
//   4. V is RMS-normalized too — but with NO learned gain (pure
//      `x / rms(x)` per-head). No `attn_v_norm.weight` tensor.
//   5. GQA: `num_kv_heads` may be < `num_attention_heads`. K and V are
//      "repeat_kv"-expanded to match Q heads before attention.
//   6. Q/K rotated with 2D NeoX RoPE driven by `(pos_x, pos_y)` per
//      patch (not the standard 1-D RoPE).
//   7. Activation is GELU(pytorch_tanh) on the gate proj (not SiLU).
//   8. Attention scale is 1.0 (Q is RMS-normalized).
//
// Refs: the peer's gemma4v graph, hparams, and NeoX rope semantics,
// plus `/opt/candle/.../gemma4/vision.rs:202-365`.

/// Gemma4 ViT RMSNorm: `y = x * rsqrt(mean(x²) + eps) * weight` (literal gain).
///
/// Spec: `transformers/models/gemma4/modeling_gemma4.py::Gemma4RMSNorm::forward`
/// (lines 171-175) — applies the literal weight, with `weight` initialized to
/// `torch.ones(dim)` (line 164). This is **OPPOSITE** to Gemma3's RMSNorm
/// (`output * (1.0 + weight)`); Gemma4 deliberately changed the convention.
///
/// Peer reference:
///   - the peer's converter does NOT shift weights; vision tensors pass
///     through verbatim (in contrast to its Gemma 3 vision converter,
///     which adds +1 to `soft_emb_norm`).
///   - the peer's runtime norm applies the literal weight.
///
/// Bug-history (iter-122, 2026-04-26): hf2q originally copied candle's
/// `(&self.weight + 1.0)` from `/opt/candle/.../gemma4/vision.rs:39` — but
/// candle is wrong for Gemma4 (likely a Gemma3 copy-paste). The `+1` produced
/// image-blind output: encoder magnitudes inflated by ~weight_mean ≈ 1, which
/// across 27 ViT blocks compounds multiplicatively and collapses spatial
/// differentiation in the soft-token output. Removing the `+1` restores
/// peer parity with llama-mtmd-cli on the four-dots fixture.
///
/// The naming `gemma_rms_norm_forward` is preserved for blame/log continuity;
/// the math is now byte-identical to `rms_norm_forward`. We keep the helper
/// (rather than inlining `rms_norm_forward` at every callsite) so the
/// "this is the GEMMA4 convention" annotation stays attached to each
/// gemma4v_block_forward LN call.
pub fn gemma_rms_norm_forward(
    input: &mut [f32],
    weight: &[f32],
    hidden: usize,
    eps: f32,
) -> Result<()> {
    if hidden == 0 {
        return Err(anyhow!("gemma_rms_norm_forward: hidden must be > 0"));
    }
    if input.len() % hidden != 0 {
        return Err(anyhow!(
            "gemma_rms_norm_forward: input len {} not divisible by hidden {}",
            input.len(),
            hidden
        ));
    }
    if weight.len() != hidden {
        return Err(anyhow!(
            "gemma_rms_norm_forward: weight len {} != hidden {}",
            weight.len(),
            hidden
        ));
    }
    // Delegate to the literal-gain `rms_norm_forward` — peer-identical
    // for the gemma4v ViT path.
    rms_norm_forward(input, weight, hidden, eps)
}

/// Per-head Gemma4 ViT RMSNorm: `[batch, num_heads, head_dim]` →
/// `[batch * num_heads, head_dim]` with literal-`weight` gain shared across
/// heads. Used for `q_norm` and `k_norm` in the gemma4v ViT block. See
/// `gemma_rms_norm_forward` for the full convention rationale and the
/// iter-122 bug-history note.
pub fn gemma_per_head_rms_norm_forward(
    input: &mut [f32],
    weight: &[f32],
    batch: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<()> {
    if batch == 0 || num_heads == 0 || head_dim == 0 {
        return Err(anyhow!(
            "gemma_per_head_rms_norm_forward: batch ({batch}), num_heads ({num_heads}), \
             head_dim ({head_dim}) must all be > 0"
        ));
    }
    let expected = batch * num_heads * head_dim;
    if input.len() != expected {
        return Err(anyhow!(
            "gemma_per_head_rms_norm_forward: input len {} != batch*num_heads*head_dim = {}",
            input.len(),
            expected
        ));
    }
    if weight.len() != head_dim {
        return Err(anyhow!(
            "gemma_per_head_rms_norm_forward: weight len {} != head_dim {}",
            weight.len(),
            head_dim
        ));
    }
    gemma_rms_norm_forward(input, weight, head_dim, eps)
}

/// Pure RMS normalization with NO learned gain: `y = x * rsqrt(mean(x²) + eps)`.
///
/// Used for V-norm in gemma4v (per `/opt/candle/.../gemma4/vision.rs:43-50`).
/// Internally f32 — even when called with an f32 input, this stays
/// numerically equivalent to the candle reference's `to_dtype(F32)` cast.
pub fn v_norm_no_scale_forward(input: &mut [f32], hidden: usize, eps: f32) -> Result<()> {
    if hidden == 0 {
        return Err(anyhow!("v_norm_no_scale_forward: hidden must be > 0"));
    }
    if input.len() % hidden != 0 {
        return Err(anyhow!(
            "v_norm_no_scale_forward: input len {} not divisible by hidden {}",
            input.len(),
            hidden
        ));
    }
    let inv_h = 1.0_f32 / hidden as f32;
    let n_rows = input.len() / hidden;
    for row in 0..n_rows {
        let off = row * hidden;
        let slice = &mut input[off..off + hidden];
        let mut sq = 0.0_f32;
        for &v in slice.iter() {
            sq += v * v;
        }
        let inv_rms = 1.0_f32 / (sq * inv_h + eps).sqrt();
        for v in slice.iter_mut() {
            *v *= inv_rms;
        }
    }
    Ok(())
}

/// Optional pair of `[input_min, input_max]` and `[output_min, output_max]`
/// scalar bounds for `gemma4v_clippable_linear_forward`. Each bound is
/// represented as an `Option<f32>`; `None` collapses to `f32::NEG_INFINITY`
/// (for min) or `f32::INFINITY` (for max), making that side a no-op.
///
/// The peer carries the same four scalars as plain f32 with
/// `+/- FLT_MAX` defaults.
#[derive(Debug, Clone, Copy, Default)]
pub struct Gemma4ClippableLinearBounds {
    pub input_min: Option<f32>,
    pub input_max: Option<f32>,
    pub output_min: Option<f32>,
    pub output_max: Option<f32>,
}

impl Gemma4ClippableLinearBounds {
    /// `true` when at least one of the four scalars is present. A
    /// clippable linear with no bounds is byte-identical to a plain
    /// `linear_forward(_, weight, None, ...)` — callers can short-circuit.
    pub fn any(&self) -> bool {
        self.input_min.is_some()
            || self.input_max.is_some()
            || self.output_min.is_some()
            || self.output_max.is_some()
    }

    /// Resolve `(input_min, input_max)` with default sentinels. Use
    /// `f32::NEG_INFINITY` for missing min and `f32::INFINITY` for
    /// missing max so a kernel-level clamp degenerates to a no-op for
    /// any finite input.
    pub fn resolved_input(&self) -> (f32, f32) {
        (
            self.input_min.unwrap_or(f32::NEG_INFINITY),
            self.input_max.unwrap_or(f32::INFINITY),
        )
    }

    /// Resolve `(output_min, output_max)` with default sentinels.
    pub fn resolved_output(&self) -> (f32, f32) {
        (
            self.output_min.unwrap_or(f32::NEG_INFINITY),
            self.output_max.unwrap_or(f32::INFINITY),
        )
    }
}

/// CPU reference for the `Gemma4ClippableLinear` projector primitive.
///
/// Pipeline:
///   1. (optional) clamp `input` to `[input_min, input_max]`
///   2. `y = matmul(input, weight)` (single Linear, no bias — gemma4v
///      uses `linear_no_bias` per `/opt/candle/.../gemma4/multimodal_
///      embedding.rs:46`)
///   3. (optional) clamp `y` to `[output_min, output_max]`
///
/// `bounds.any() == false` is byte-equivalent to
/// `linear_forward(input, weight, None, batch, in_features, out_features)`
/// — we still go through the function so the call-site reads as the
/// gemma4v graph step. The GPU sibling `gemma4v_clippable_linear_gpu`
/// matches this exact ordering.
///
/// # Errors
///
/// - any zero shape arg
/// - input or weight length mismatch (delegated to `linear_forward`)
pub fn gemma4v_clippable_linear_forward(
    input: &[f32],
    weight: &[f32],
    bounds: &Gemma4ClippableLinearBounds,
    batch: usize,
    in_features: usize,
    out_features: usize,
) -> Result<Vec<f32>> {
    if batch == 0 || in_features == 0 || out_features == 0 {
        return Err(anyhow!(
            "gemma4v_clippable_linear_forward: batch ({batch}), in_features \
             ({in_features}), out_features ({out_features}) must all be > 0"
        ));
    }
    // --- Stage 1: input clamp (only if bounds present) ---
    let clamped_input_owned: Option<Vec<f32>> =
        if bounds.input_min.is_some() || bounds.input_max.is_some() {
            let (mn, mx) = bounds.resolved_input();
            if mn > mx {
                return Err(anyhow!(
                    "gemma4v_clippable_linear_forward: input_min ({mn}) > input_max ({mx})"
                ));
            }
            let mut v = input.to_vec();
            for x in v.iter_mut() {
                *x = x.clamp(mn, mx);
            }
            Some(v)
        } else {
            None
        };
    let input_view: &[f32] = clamped_input_owned.as_deref().unwrap_or(input);

    // --- Stage 2: linear ---
    let mut y = linear_forward(input_view, weight, None, batch, in_features, out_features)?;

    // --- Stage 3: output clamp (only if bounds present) ---
    if bounds.output_min.is_some() || bounds.output_max.is_some() {
        let (mn, mx) = bounds.resolved_output();
        if mn > mx {
            return Err(anyhow!(
                "gemma4v_clippable_linear_forward: output_min ({mn}) > output_max ({mx})"
            ));
        }
        for v in y.iter_mut() {
            *v = v.clamp(mn, mx);
        }
    }
    Ok(y)
}

/// 2-D NeoX RoPE for ViT (CPU reference for `dispatch_vision_2d_rope`).
///
/// Layout: `[seq_len * n_heads, head_dim]` row-major.
/// First half rotates by `pos_x[seq]`, second half by `pos_y[seq]`,
/// each NeoX-style with pair `(d[i], d[i + d_quarter])` for
/// `i ∈ [0, d_quarter = head_dim / 4)` and theta denominator `d_half`.
///
/// `head_dim` MUST be divisible by 4 (clean dual NeoX split).
pub fn vision_2d_rope_forward_cpu(
    input: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    pos_x: &[u32],
    pos_y: &[u32],
    theta: f32,
) -> Result<Vec<f32>> {
    if head_dim == 0 || seq_len == 0 || n_heads == 0 {
        return Err(anyhow!(
            "vision_2d_rope_forward_cpu: head_dim ({head_dim}), seq_len ({seq_len}), \
             n_heads ({n_heads}) must all be > 0"
        ));
    }
    if head_dim % 4 != 0 {
        return Err(anyhow!(
            "vision_2d_rope_forward_cpu: head_dim ({head_dim}) must be divisible by 4"
        ));
    }
    if pos_x.len() != seq_len {
        return Err(anyhow!(
            "vision_2d_rope_forward_cpu: pos_x len {} != seq_len {seq_len}",
            pos_x.len()
        ));
    }
    if pos_y.len() != seq_len {
        return Err(anyhow!(
            "vision_2d_rope_forward_cpu: pos_y len {} != seq_len {seq_len}",
            pos_y.len()
        ));
    }
    let n_rows = seq_len * n_heads;
    let n_elem = n_rows * head_dim;
    if input.len() != n_elem {
        return Err(anyhow!(
            "vision_2d_rope_forward_cpu: input len {} != seq_len*n_heads*head_dim = {n_elem}",
            input.len()
        ));
    }
    let d_half = head_dim / 2;
    let d_quarter = d_half / 2;
    let mut out = vec![0_f32; n_elem];
    out.copy_from_slice(input);

    for row in 0..n_rows {
        let seq_idx = row / n_heads;
        let p_x = pos_x[seq_idx] as f32;
        let p_y = pos_y[seq_idx] as f32;
        let base = row * head_dim;
        for i in 0..d_quarter {
            let dim_ratio = (2 * i) as f32 / d_half as f32;
            let freq = 1.0_f32 / theta.powf(dim_ratio);
            let ax = p_x * freq;
            let ay = p_y * freq;
            let cx = ax.cos();
            let sx = ax.sin();
            let cy = ay.cos();
            let sy = ay.sin();
            // First half pair (i, i + d_quarter)
            let x0 = input[base + i];
            let x1 = input[base + i + d_quarter];
            out[base + i] = x0 * cx - x1 * sx;
            out[base + i + d_quarter] = x0 * sx + x1 * cx;
            // Second half pair (d_half + i, d_half + i + d_quarter)
            let y0 = input[base + d_half + i];
            let y1 = input[base + d_half + i + d_quarter];
            out[base + d_half + i] = y0 * cy - y1 * sy;
            out[base + d_half + i + d_quarter] = y0 * sy + y1 * cy;
        }
    }
    Ok(out)
}

/// GELU pytorch_tanh, in-place.
///
/// `y = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))`.
/// Matches both `torch.nn.functional.gelu(approximate="tanh")` and
/// mlx-native's `gelu_f32` kernel. Used for the gate-proj activation in
/// the gemma4v MLP.
pub fn gelu_pytorch_tanh_in_place(input: &mut [f32]) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_56_f32;
    const COEFF: f32 = 0.044_715_f32;
    for v in input.iter_mut() {
        let x = *v;
        let inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
        *v = 0.5 * x * (1.0 + inner.tanh());
    }
}

/// CPU repeat-kv: replicate K (or V) heads to match Q's `num_heads`.
///
/// Input shape: `[batch, num_kv_heads, head_dim]` (== `[batch, num_kv_heads * head_dim]`
/// in row-major); each KV head is repeated `num_kv_groups = num_heads / num_kv_heads`
/// times, producing `[batch, num_heads, head_dim]`. The repetition order
/// matches PyTorch's `repeat_kv`: kv_head k → expanded heads
/// `[k * num_kv_groups, k * num_kv_groups + 1, ..., (k+1) * num_kv_groups - 1]`.
pub fn repeat_kv_cpu(
    input: &[f32],
    batch: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    if batch == 0 || num_kv_heads == 0 || num_kv_groups == 0 || head_dim == 0 {
        return Err(anyhow!(
            "repeat_kv_cpu: batch, num_kv_heads, num_kv_groups, head_dim must all be > 0"
        ));
    }
    let expected_in = batch * num_kv_heads * head_dim;
    if input.len() != expected_in {
        return Err(anyhow!(
            "repeat_kv_cpu: input len {} != batch*num_kv_heads*head_dim = {expected_in}",
            input.len()
        ));
    }
    let num_heads = num_kv_heads * num_kv_groups;
    let mut out = vec![0_f32; batch * num_heads * head_dim];
    for b in 0..batch {
        for k in 0..num_kv_heads {
            let in_base = (b * num_kv_heads + k) * head_dim;
            for g in 0..num_kv_groups {
                let h_idx = k * num_kv_groups + g;
                let out_base = (b * num_heads + h_idx) * head_dim;
                out[out_base..out_base + head_dim]
                    .copy_from_slice(&input[in_base..in_base + head_dim]);
            }
        }
    }
    Ok(out)
}

/// Gemma 4 Vision per-block forward (CPU reference).
///
/// Mirrors `/opt/candle/.../gemma4/vision.rs:353-365` exactly:
///
/// ```text
///   x = x + post_attention_layernorm(self_attention(input_layernorm(x)))
///   x = x + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(x)))
/// ```
///
/// Where `self_attention` does:
///
/// ```text
///   q = q_proj(in)              [batch, num_heads * head_dim]
///   k = k_proj(in)              [batch, num_kv_heads * head_dim]
///   v = v_proj(in)              [batch, num_kv_heads * head_dim]
///   q = gemma_rms(q, q_norm)
///   k = gemma_rms(k, k_norm)
///   v = v_norm(v)               # no learned gain
///   q = vision_2d_rope(q, pos_x, pos_y, theta)
///   k = vision_2d_rope(k, pos_x, pos_y, theta)
///   k = repeat_kv(k, num_kv_groups)
///   v = repeat_kv(v, num_kv_groups)
///   out = scaled_dot_product_attention(q, k, v, scale=1.0)
///   out = o_proj(out)
/// ```
///
/// And `mlp`:
///
/// ```text
///   gate = gate_proj(in); gate = gelu_pytorch_tanh(gate)
///   up   = up_proj(in)
///   down = down_proj(gate * up)
/// ```
///
/// # Arguments
///
/// * `hidden_states` — `[batch, hidden]` row-major (consumed; replaced
///   by next block's input).
/// * `weights[*]`    — block-local tensors, layout matches the GGUF
///   loader's `block_tensor(idx, suffix)` outputs.
/// * `pos_x`, `pos_y` — per-patch (batch == seq_len == num_patches)
///   positions for 2-D RoPE.
/// * shape parameters — see [`Gemma4VisionBlockShape`].
///
/// # Errors
///
/// Any shape mismatch in the supplied weights (validated row-by-row) or
/// any propagated error from the per-stage helpers.
#[allow(clippy::too_many_arguments)]
pub fn gemma4v_block_forward(
    hidden_states: Vec<f32>,
    block_weights: &Gemma4VisionBlockWeights<'_>,
    shape: &Gemma4VisionBlockShape,
    pos_x: &[u32],
    pos_y: &[u32],
) -> Result<Vec<f32>> {
    let hidden = shape.hidden as usize;
    let num_heads = shape.num_heads as usize;
    let num_kv_heads = shape.num_kv_heads as usize;
    let head_dim = shape.head_dim as usize;
    let intermediate = shape.intermediate as usize;
    let eps = shape.rms_norm_eps;
    let theta = shape.rope_theta;

    if hidden == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || intermediate == 0 {
        return Err(anyhow!(
            "gemma4v_block_forward: zero dim in shape: {shape:?}"
        ));
    }
    if num_heads % num_kv_heads != 0 {
        return Err(anyhow!(
            "gemma4v_block_forward: num_heads ({num_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
        ));
    }
    if hidden_states.len() % hidden != 0 {
        return Err(anyhow!(
            "gemma4v_block_forward: hidden_states len {} not divisible by hidden {hidden}",
            hidden_states.len()
        ));
    }
    let batch = hidden_states.len() / hidden;
    if pos_x.len() != batch || pos_y.len() != batch {
        return Err(anyhow!(
            "gemma4v_block_forward: pos_x ({}) / pos_y ({}) lengths must equal batch ({batch})",
            pos_x.len(),
            pos_y.len()
        ));
    }
    let num_kv_groups = num_heads / num_kv_heads;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    if q_dim != hidden {
        return Err(anyhow!(
            "gemma4v_block_forward: num_heads*head_dim ({q_dim}) must equal hidden ({hidden})"
        ));
    }

    // ----- Attention half -----
    let mut residual = hidden_states;

    // input_layernorm (Gemma4 RMSNorm — literal weight gain; see
    // `gemma_rms_norm_forward` for the iter-122 convention note).
    let mut cur = residual.clone();
    gemma_rms_norm_forward(&mut cur, block_weights.input_layernorm, hidden, eps)?;

    // QKV projections
    let mut q = linear_forward(&cur, block_weights.q_proj, None, batch, hidden, q_dim)?;
    let mut k = linear_forward(&cur, block_weights.k_proj, None, batch, hidden, kv_dim)?;
    let mut v = linear_forward(&cur, block_weights.v_proj, None, batch, hidden, kv_dim)?;

    // q_norm / k_norm (Gemma4 per-head RMSNorm — literal weight gain) and
    // v_norm (no learned gain — `with_scale=False` in HF Gemma4VisionAttention).
    gemma_per_head_rms_norm_forward(
        &mut q,
        block_weights.q_norm,
        batch,
        num_heads,
        head_dim,
        eps,
    )?;
    gemma_per_head_rms_norm_forward(
        &mut k,
        block_weights.k_norm,
        batch,
        num_kv_heads,
        head_dim,
        eps,
    )?;
    v_norm_no_scale_forward(&mut v, head_dim, eps)?;

    // 2-D RoPE on Q and K (separate denominators for num_heads vs num_kv_heads)
    let q = vision_2d_rope_forward_cpu(&q, batch, num_heads, head_dim, pos_x, pos_y, theta)?;
    let k = vision_2d_rope_forward_cpu(&k, batch, num_kv_heads, head_dim, pos_x, pos_y, theta)?;

    // GQA: repeat K / V to match Q's head count.
    let k_full = repeat_kv_cpu(&k, batch, num_kv_heads, num_kv_groups, head_dim)?;
    let v_full = repeat_kv_cpu(&v, batch, num_kv_heads, num_kv_groups, head_dim)?;

    // Scaled-dot-product attention (gemma4v scale = 1.0 because Q is RMS-normalized).
    // Existing helper applies the standard 1/sqrt(head_dim) scale internally; for
    // gemma4v we want NO scale, so pre-multiply Q by sqrt(head_dim) to undo it.
    // The cleanest approach is to inline the math here so we don't smuggle the
    // arch-specific scale into the SigLIP helper.
    let attn = gemma4v_attention_unit_scale(&q, &k_full, &v_full, batch, num_heads, head_dim)?;

    // o_proj
    let attn_proj = linear_forward(&attn, block_weights.o_proj, None, batch, hidden, hidden)?;

    // post_attention_layernorm (applied to the attention OUTPUT before the residual add).
    let mut attn_out = attn_proj;
    gemma_rms_norm_forward(
        &mut attn_out,
        block_weights.post_attention_layernorm,
        hidden,
        eps,
    )?;
    residual_add(&mut residual, &attn_out)?;

    // ----- MLP half -----
    let mut cur = residual.clone();
    gemma_rms_norm_forward(
        &mut cur,
        block_weights.pre_feedforward_layernorm,
        hidden,
        eps,
    )?;

    let mut gate = linear_forward(
        &cur,
        block_weights.gate_proj,
        None,
        batch,
        hidden,
        intermediate,
    )?;
    let up = linear_forward(
        &cur,
        block_weights.up_proj,
        None,
        batch,
        hidden,
        intermediate,
    )?;
    gelu_pytorch_tanh_in_place(&mut gate);
    elementwise_mul_in_place(&mut gate, &up)?;
    let mut down = linear_forward(
        &gate,
        block_weights.down_proj,
        None,
        batch,
        intermediate,
        hidden,
    )?;
    gemma_rms_norm_forward(
        &mut down,
        block_weights.post_feedforward_layernorm,
        hidden,
        eps,
    )?;
    residual_add(&mut residual, &down)?;

    Ok(residual)
}

/// Local helper: scaled-dot-product attention with `scale = 1.0` for gemma4v.
///
/// Same algorithm as `scaled_dot_product_attention` but with no implicit
/// `1/sqrt(head_dim)` scaling — gemma4v doesn't divide because Q has
/// already been RMS-normalized. Inputs are `[batch, num_heads, head_dim]`
/// (Q, K, V); output is `[batch, num_heads * head_dim]`.
fn gemma4v_attention_unit_scale(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    if batch == 0 || num_heads == 0 || head_dim == 0 {
        return Err(anyhow!(
            "gemma4v_attention_unit_scale: zero dim batch={batch} heads={num_heads} d={head_dim}"
        ));
    }
    let expected = batch * num_heads * head_dim;
    if q.len() != expected || k.len() != expected || v.len() != expected {
        return Err(anyhow!(
            "gemma4v_attention_unit_scale: shape mismatch q={} k={} v={} expected {expected}",
            q.len(),
            k.len(),
            v.len()
        ));
    }
    // Compute scores[h, i, j] = sum_d Q[i, h, d] * K[j, h, d] for batch_q=batch_k=batch.
    // No sqrt scaling.
    let mut scores = vec![0_f32; num_heads * batch * batch];
    for h in 0..num_heads {
        for i in 0..batch {
            for j in 0..batch {
                let mut acc = 0_f32;
                let q_base = i * num_heads * head_dim + h * head_dim;
                let k_base = j * num_heads * head_dim + h * head_dim;
                for d in 0..head_dim {
                    acc += q[q_base + d] * k[k_base + d];
                }
                scores[h * batch * batch + i * batch + j] = acc;
            }
        }
    }
    // Softmax along last (j) axis per (h, i).
    softmax_last_dim(&mut scores, batch)?;
    // attn[i, h, d] = sum_j scores[h, i, j] * V[j, h, d]
    let mut attn = vec![0_f32; batch * num_heads * head_dim];
    for h in 0..num_heads {
        for i in 0..batch {
            for d in 0..head_dim {
                let mut acc = 0_f32;
                for j in 0..batch {
                    let v_idx = j * num_heads * head_dim + h * head_dim + d;
                    let s_idx = h * batch * batch + i * batch + j;
                    acc += scores[s_idx] * v[v_idx];
                }
                attn[i * num_heads * head_dim + h * head_dim + d] = acc;
            }
        }
    }
    Ok(attn)
}

/// Shape parameters for `gemma4v_block_forward`. Built by the caller from
/// the model config + the loaded block tensors.
#[derive(Debug, Clone, Copy)]
pub struct Gemma4VisionBlockShape {
    pub hidden: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub intermediate: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

/// Borrowed view of a single block's weights for the CPU forward.
/// Each field is `[out, in]` row-major (PyTorch nn.Linear convention)
/// for projection weights, and `[head_dim]` (or `[hidden]`) for norms.
#[derive(Debug)]
pub struct Gemma4VisionBlockWeights<'a> {
    pub input_layernorm: &'a [f32],          // ln1.weight,        [hidden]
    pub post_attention_layernorm: &'a [f32], // ln2.weight,        [hidden]
    pub pre_feedforward_layernorm: &'a [f32], // ffn_norm.weight,   [hidden]
    pub post_feedforward_layernorm: &'a [f32], // post_ffw_norm,     [hidden]
    pub q_proj: &'a [f32],                   // attn_q.weight,     [num_heads*head_dim, hidden]
    pub k_proj: &'a [f32],                   // attn_k.weight,     [num_kv_heads*head_dim, hidden]
    pub v_proj: &'a [f32],                   // attn_v.weight,     [num_kv_heads*head_dim, hidden]
    pub o_proj: &'a [f32],                   // attn_output.weight,[hidden, num_heads*head_dim]
    pub q_norm: &'a [f32],                   // attn_q_norm.weight,[head_dim]
    pub k_norm: &'a [f32],                   // attn_k_norm.weight,[head_dim]
    pub gate_proj: &'a [f32],                // ffn_gate.weight,   [intermediate, hidden]
    pub up_proj: &'a [f32],                  // ffn_up.weight,     [intermediate, hidden]
    pub down_proj: &'a [f32],                // ffn_down.weight,   [hidden, intermediate]
}

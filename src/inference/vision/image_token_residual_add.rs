//! Image-token-positioned residual add (ADR-005 iter-224 row 3 — Wedge-4c.5).
//!
//! Implements the LM-side counterpart of the peer's per-layer deepstack
//! residual add:
//!
//! ```text
//! if (il < (int) n_deepstack_layers) {
//!     ggml_tensor * ds = ggml_view_2d(ctx0, res->t_inp_embd, n_embd, n_tokens,
//!         res->t_inp_embd->nb[1], (il + 1) * n_embd * sizeof(float));
//!     cur = ggml_add(ctx0, cur, ds);
//! }
//! ```
//!
//! In peer's path, `ds` has `n_tokens` columns and non-image positions
//! carry zeros (filled by the token-embedding path's `ggml_pad`); the
//! add is therefore full-tensor but a no-op at non-image positions.
//!
//! Hf2q's path does NOT pre-zero the deepstack chunks across all
//! positions — the `compute_vision_embeddings_gpu_qwen3vl` augmented
//! buffer is dense over `n_image_tokens` rows, not the full LM
//! sequence. We could pre-zero a `[n_tokens, hidden]` scatter at the
//! engine seam (simpler, one-time CPU cost) BUT processing all
//! `n_tokens * hidden` floats per LM layer scales O(seq_len) when only
//! the image-token rows ever change. The position-gated kernel here
//! processes exactly `n_image_tokens * hidden` floats per call —
//! O(image-tokens) scaling regardless of prompt length.
//!
//! ## Mathematical contract
//!
//! Inputs:
//!   - `cur`: post-FFN-residual tensor, shape `[n_tokens, hidden]`
//!     row-major F32. Mutated in-place.
//!   - `chunk_il_plus_1`: deepstack chunk for the current LM layer,
//!     shape `[n_image_tokens, hidden]` row-major F32.
//!   - `image_token_positions`: `&[u32]` of length `n_image_tokens`
//!     listing the positions in `cur`'s n_tokens axis where the image
//!     tokens reside. Must satisfy `0 <= positions[k] < n_tokens` and
//!     all positions distinct (caller's contract — handler-side
//!     placeholder expansion ensures this; we don't re-validate
//!     uniqueness at GPU dispatch time).
//!
//! Operation:
//!   ```
//!   for k in 0..n_image_tokens:
//!     for h in 0..hidden:
//!       cur[positions[k]][h] += chunk[k][h]
//!   ```
//!
//! Other positions in `cur` are unchanged.
//!
//! ## Why a fresh module instead of extending vit_gpu.rs
//!
//! - `vit_gpu.rs` is the ViT-side toolbox — its primitives target the
//!   `[n_patches, hidden]` flow, not the LM's `[n_tokens, hidden]`
//!   stream. The LM-side hook lives at the engine seam where the
//!   per-layer kv_cache + soft-tokens already mix; pulling the kernel
//!   into a vision module would smear concerns.
//! - The kernel is tightly scoped: one Metal compute pipeline + one
//!   Rust dispatch wrapper + position-gated tests. A standalone module
//!   keeps the diff readable and the test surface compact.

use anyhow::{anyhow, Result};

use mlx_native::metal::MTLSize;
use mlx_native::ops::encode_helpers::KernelArg;
use mlx_native::{CommandEncoder, KernelRegistry, MlxBuffer, MlxDevice};

/// Per-dispatch shape parameters consumed by the Metal kernel.
///
/// Kept small (4×u32) so the encoder passes the struct via
/// `setBytes:length:atIndex:` rather than allocating a parameter
/// buffer.
#[repr(C)]
#[derive(Clone, Copy)]
struct ImageTokenResidualAddParams {
    /// `n_image_tokens` — number of image-token rows in `chunk` AND
    /// length of the `image_token_positions` array.
    n_image_tokens: u32,
    /// `hidden` — feature dim per row in both `cur` and `chunk`.
    hidden: u32,
    /// `n_tokens` — total token count along `cur`'s leading axis. Used
    /// only for a defensive in-kernel bounds check (positions must be
    /// `< n_tokens`).
    n_tokens: u32,
    /// Padding to align the struct to 16 bytes.
    _pad: u32,
}

/// Metal source for the in-place position-gated residual add. Each
/// thread handles one `(token, hidden_idx)` pair.
const IMAGE_TOKEN_RESIDUAL_ADD_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct ImageTokenResidualAddParams {
    uint n_image_tokens;
    uint hidden;
    uint n_tokens;
    uint _pad;
};

// In-place: cur[positions[k], h] += chunk[k, h]  for k in [0, n_image_tokens),
//                                                h in [0, hidden).
// One thread per (k, h) pair; threads outside that grid early-return.
//
// Position bounds-check: a position >= n_tokens silently clamps to a
// no-op rather than corrupting memory. The caller (LM forward
// `embed_tokens_gpu_with_soft_tokens` + image-token expansion path)
// already validates positions before dispatch; this in-kernel guard
// is defense-in-depth so a future refactor can't turn a position
// off-by-one into a heap-overrun.
kernel void image_token_residual_add_f32(
    device       float* cur               [[buffer(0)]],
    device const float* chunk             [[buffer(1)]],
    device const uint*  positions         [[buffer(2)]],
    constant ImageTokenResidualAddParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint k = gid.y;
    if (h >= params.hidden || k >= params.n_image_tokens) return;
    uint pos = positions[k];
    if (pos >= params.n_tokens) return;
    uint cur_idx   = pos * params.hidden + h;
    uint chunk_idx = k   * params.hidden + h;
    cur[cur_idx] = cur[cur_idx] + chunk[chunk_idx];
}
"#;

/// Register the residual-add shader source with `registry`. Idempotent;
/// safe to call multiple times against the same registry. Caller invokes
/// once per fresh `KernelRegistry` (typically at engine warm-up).
pub fn register_image_token_residual_add_shader(registry: &mut KernelRegistry) {
    registry.register_source(
        "image_token_residual_add_f32",
        IMAGE_TOKEN_RESIDUAL_ADD_SHADER,
    );
}

/// View any `Copy + repr(C)` POD as a byte slice (matches the
/// `pod_as_bytes` helper in vit_gpu.rs).
fn pod_as_bytes<T: Copy>(p: &T) -> &[u8] {
    // SAFETY: `T: Copy + repr(C)` with primitive fields means the
    // in-memory representation is contiguous and exactly
    // `size_of::<T>()` bytes.
    unsafe { std::slice::from_raw_parts(p as *const T as *const u8, std::mem::size_of::<T>()) }
}

/// Position-gated residual add for image-token rows (in-place).
///
/// See module docstring for the mathematical contract. Caller must:
///   1. Register the shader source first via
///      `register_image_token_residual_add_shader(&mut registry)`.
///   2. Encode any preceding writes to `cur` and `chunk` BEFORE this
///      dispatch — the kernel reads `chunk` and reads-modifies-writes
///      `cur`. A `memory_barrier()` before/after the dispatch is the
///      caller's responsibility.
///
/// `image_token_positions` must be a non-empty `&[u32]` of length
/// equal to `n_image_tokens`. We upload it to a fresh F32-typed
/// MlxBuffer (the dtype is irrelevant for binding; the kernel reads it
/// as `device const uint*`).
///
/// # Errors
///
/// - `n_image_tokens == 0` (no work — caller should skip this dispatch).
/// - `hidden == 0` or `n_tokens == 0`.
/// - `image_token_positions.len() != n_image_tokens`.
/// - `cur.byte_len() < n_tokens * hidden * 4` (cur's storage too small).
/// - `chunk.byte_len() < n_image_tokens * hidden * 4` (chunk too small).
/// - propagated from kernel pipeline compile failures.
pub fn image_token_residual_add_gpu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    cur: &MlxBuffer,
    chunk: &MlxBuffer,
    image_token_positions: &[u32],
    n_tokens: u32,
    n_image_tokens: u32,
    hidden: u32,
) -> Result<()> {
    if n_image_tokens == 0 {
        return Err(anyhow!(
            "image_token_residual_add_gpu: n_image_tokens must be > 0 \
             (caller should skip this dispatch when no image tokens are present)"
        ));
    }
    if hidden == 0 || n_tokens == 0 {
        return Err(anyhow!(
            "image_token_residual_add_gpu: hidden ({}) and n_tokens ({}) must be > 0",
            hidden,
            n_tokens
        ));
    }
    if image_token_positions.len() != n_image_tokens as usize {
        return Err(anyhow!(
            "image_token_residual_add_gpu: image_token_positions.len()={} != \
             n_image_tokens={}",
            image_token_positions.len(),
            n_image_tokens
        ));
    }
    let cur_required = (n_tokens as usize) * (hidden as usize) * 4;
    let chunk_required = (n_image_tokens as usize) * (hidden as usize) * 4;
    // We compare against the slice's logical span (byte_len - byte_offset)
    // so a buffer view backed by a larger storage still validates.
    let cur_span = cur.byte_len().saturating_sub(cur.byte_offset() as usize);
    let chunk_span = chunk
        .byte_len()
        .saturating_sub(chunk.byte_offset() as usize);
    if cur_span < cur_required {
        return Err(anyhow!(
            "image_token_residual_add_gpu: cur span {} < required {} \
             (n_tokens={} * hidden={} * 4)",
            cur_span,
            cur_required,
            n_tokens,
            hidden
        ));
    }
    if chunk_span < chunk_required {
        return Err(anyhow!(
            "image_token_residual_add_gpu: chunk span {} < required {} \
             (n_image_tokens={} * hidden={} * 4)",
            chunk_span,
            chunk_required,
            n_image_tokens,
            hidden
        ));
    }

    // Upload the positions array as a fresh u32-shaped F32-dtype
    // MlxBuffer (the kernel reads `device const uint*` regardless of
    // the dtype label; binding goes through metal_buffer + byte_offset
    // which are dtype-agnostic).
    let positions_bytes = (n_image_tokens as usize) * std::mem::size_of::<u32>();
    let mut positions_buf = device
        .alloc_buffer(
            positions_bytes,
            mlx_native::DType::F32,
            vec![n_image_tokens as usize],
        )
        .map_err(|e| anyhow!("image_token_residual_add_gpu: alloc positions buffer: {e}"))?;
    {
        // SAFETY: just-allocated F32 buffer of n_image_tokens elements;
        // we view it as u32 (same byte width). Apple Silicon shared
        // memory is CPU-writable; no GPU work touches this buffer
        // before our dispatch.
        let dst: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(
                positions_buf.contents_ptr() as *mut u32,
                n_image_tokens as usize,
            )
        };
        dst.copy_from_slice(image_token_positions);
        // Silence unused_mut warning when the compiler can't see the
        // mutation through unsafe. The contents_ptr write above is the
        // mutation; positions_buf must be `mut` so we can pass &mut later
        // if the API ever requires it (today it doesn't).
        let _ = &mut positions_buf;
    }

    let pipeline = registry
        .get_pipeline("image_token_residual_add_f32", device.metal_device())
        .map_err(|e| anyhow!("image_token_residual_add_gpu: get_pipeline: {e}"))?;

    let params = ImageTokenResidualAddParams {
        n_image_tokens,
        hidden,
        n_tokens,
        _pad: 0,
    };
    let bytes = pod_as_bytes(&params);
    // Grid: x = hidden (row-axis parallelism), y = n_image_tokens.
    let grid = MTLSize::new(hidden as u64, n_image_tokens as u64, 1);
    // Threadgroup: keep small along y to fit common image-token counts
    // (256-1024 typical); along x clamp to 64 (Metal SIMD-group width
    // multiple) or `hidden` whichever is smaller.
    let tg_x = std::cmp::min(64u64, hidden as u64);
    let tg_y = std::cmp::min(8u64, n_image_tokens as u64);
    let tg = MTLSize::new(tg_x, tg_y.max(1), 1);
    encoder.encode_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(cur)),
            (1, KernelArg::Buffer(chunk)),
            (2, KernelArg::Buffer(&positions_buf)),
            (3, KernelArg::Bytes(bytes)),
        ],
        grid,
        tg,
    );
    Ok(())
}

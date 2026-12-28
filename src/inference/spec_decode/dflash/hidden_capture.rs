//! DFlash target hidden-state capture buffer (ADR-030 Phase 4).
//!
//! Defines the buffer layout + helpers used by the spec-decode
//! orchestrator to consume per-layer hidden states from the TARGET
//! model's forward pass at `cfg.target_layer_ids` positions.
//!
//! ## Capture buffer layout
//!
//! The capture buffer is a single flat `[f32]` slice of length
//! `num_capture_layers * seq_len * hidden_size`. Layout is row-major
//! by (capture_layer_idx, token_pos, dim):
//!
//! ```text
//!   captured[(capture_layer_idx * seq_len + token_pos) * hidden_size + dim]
//! ```
//!
//! `capture_layer_idx` indexes into `target_layer_ids` (0..N), NOT
//! into the target's full layer count (0..30 for gemma-4).
//!
//! ## Concat semantics for drafter input
//!
//! `dispatch_dflash_fc` expects `target_hidden_concat` shape
//! `[ctx_seq_len, num_capture_layers * hidden_size]` — i.e., for each
//! token position, the N captured hidden vectors are concatenated
//! along the last axis. The capture buffer layout above gives the
//! TRANSPOSE of this. The orchestrator must permute
//! `[capture_layer, token, dim]` → `[token, capture_layer, dim]`
//! before feeding to `dispatch_dflash_fc`.
//!
//! Legacy callers permute on the host. Production DFlash2 captures use one
//! shared Metal allocation; ingest gathers each existing projection pass into
//! the caller's retained row tile without a second full capture-sized upload.
//! CPU capture writes are framed by the target's checked capture waits.

use super::config::DFlashConfig;
use anyhow::{anyhow, Result};
use mlx_native::{DType, MlxBuffer, MlxDevice};
use std::ops::{Deref, DerefMut};

/// Capture storage has one owner. Shared production captures expose the same
/// allocation to checked GPU copies and to the target's waited CPU capture hook.
/// Cloning always takes a deep host snapshot, never a mutable Metal alias.
#[derive(Debug)]
pub struct CaptureHiddenStorage(CaptureHiddenBacking);

#[derive(Debug)]
enum CaptureHiddenBacking {
    Host(Vec<f32>),
    Shared(MlxBuffer),
}

impl Default for CaptureHiddenStorage {
    fn default() -> Self {
        Self::from(Vec::new())
    }
}

impl From<Vec<f32>> for CaptureHiddenStorage {
    fn from(values: Vec<f32>) -> Self {
        Self(CaptureHiddenBacking::Host(values))
    }
}

impl Clone for CaptureHiddenStorage {
    fn clone(&self) -> Self {
        Self::from(self.to_vec())
    }
}

impl Deref for CaptureHiddenStorage {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        match &self.0 {
            CaptureHiddenBacking::Host(values) => values,
            CaptureHiddenBacking::Shared(buffer) => {
                // Only new_shared constructs this variant, with F32 storage,
                // checked dimensions and validated CPU access. Capture writes
                // occur after the target's existing checked capture waits;
                // ingest only reads it and completes before returning.
                buffer.as_slice::<f32>().expect("validated shared capture")
            }
        }
    }
}

impl DerefMut for CaptureHiddenStorage {
    fn deref_mut(&mut self) -> &mut [f32] {
        match &mut self.0 {
            CaptureHiddenBacking::Host(values) => values,
            CaptureHiddenBacking::Shared(buffer) => {
                buffer.as_mut_slice::<f32>().expect("validated shared capture")
            }
        }
    }
}

impl CaptureHiddenStorage {
    /// Shared handles never escape the capture/ingest implementation.
    pub(crate) fn shared_buffer(&self) -> Result<&MlxBuffer> {
        match &self.0 {
            CaptureHiddenBacking::Shared(buffer) => Ok(buffer),
            CaptureHiddenBacking::Host(_) => Err(anyhow!("DFlash2 ingest requires shared capture storage")),
        }
    }
}

/// Strict shape descriptor + flat buffer for target hidden capture.
///
/// Lifetime parameter: the inner buffers borrow from caller-supplied
/// storage; `PrefillCapture` itself is a typed view.
pub struct PrefillCapture<'a> {
    /// Layer indices (in target's 0..num_target_layers numbering) at
    /// which to capture pf_hidden.
    pub target_layer_ids: &'a [usize],
    /// Captured hidden states: flat F32, length
    /// `target_layer_ids.len() * seq_len * hidden_size`.
    /// Layout (row-major): `[(layer_idx_in_capture, token_pos, dim)]`.
    pub hidden_output: &'a mut [f32],
    /// Per-position argmaxes from the target's LM head. Length =
    /// seq_len. Pre-allocated by caller. When None, the legacy
    /// single-row argmax return is preserved.
    pub per_position_argmaxes: Option<&'a mut [u32]>,
}

/// Trim a `DFlashCaptureSession`'s hidden_output down to the first
/// `new_seq_len` positions per captured layer.
///
/// Used by the multi-round orchestrator after `step_round_from_argmaxes`
/// reports `accept_count + 1` accepted tokens. Per Python
/// `model_mlx.py:567` `hidden = hidden[:, :accepted + 1, :]`, the
/// drafter's ctx K/V for the next round must reflect ONLY the
/// target-accepted positions. Without this trim, the drafter would
/// see all K+1 verify positions as ctx, including rejected ones —
/// breaks Phase 4 coherence.
///
/// This is an in-place buffer rewrite (allocates a smaller Vec,
/// copies slabs, swaps). Cost is proportional to
/// `target_layer_ids.len() * new_seq_len * hidden_size` floats.
pub fn trim_capture_to(
    session: &mut super::hidden_capture::DFlashCaptureSession,
    new_seq_len: usize,
) {
    if new_seq_len >= session.seq_len {
        return;
    }
    let n_layers = session.target_layer_ids.len();
    let hs = session.hidden_size;
    let old_seq_len = session.seq_len;
    let mut new_buf = vec![0.0f32; n_layers * new_seq_len * hs];
    for l in 0..n_layers {
        for t in 0..new_seq_len {
            let src = (l * old_seq_len + t) * hs;
            let dst = (l * new_seq_len + t) * hs;
            new_buf[dst..dst + hs].copy_from_slice(&session.hidden_output[src..src + hs]);
        }
    }
    session.hidden_output = new_buf.into();
    session.seq_len = new_seq_len;
    if let Some(pa) = session.per_position_argmaxes.as_mut() {
        pa.truncate(new_seq_len);
    }
}

impl<'a> PrefillCapture<'a> {
    /// Validate that the buffer sizes match the declared seq_len +
    /// hidden_size + num_capture_layers. Cheap check at call boundary
    /// to avoid silent buffer overruns deep in the layer loop.
    pub fn validate(&self, seq_len: usize, hidden_size: usize) -> Result<()> {
        let expected = self.target_layer_ids.len().checked_mul(seq_len)
            .and_then(|count| count.checked_mul(hidden_size))
            .ok_or_else(|| anyhow!("PrefillCapture: shape overflow"))?;
        if self.hidden_output.len() != expected {
            return Err(anyhow!(
                "PrefillCapture: hidden_output len {} != target_layer_ids({}) * seq_len({}) * hidden_size({}) = {}",
                self.hidden_output.len(),
                self.target_layer_ids.len(),
                seq_len,
                hidden_size,
                expected
            ));
        }
        if let Some(ref pa) = self.per_position_argmaxes {
            if pa.len() != seq_len {
                return Err(anyhow!(
                    "PrefillCapture: per_position_argmaxes len {} != seq_len {}",
                    pa.len(),
                    seq_len
                ));
            }
        }
        // Validate target_layer_ids: strictly increasing, all in bounds
        // (caller's responsibility — we can't know num_target_layers here).
        for w in self.target_layer_ids.windows(2) {
            if w[0] >= w[1] {
                return Err(anyhow!(
                    "PrefillCapture: target_layer_ids must be strictly increasing; got {:?}",
                    self.target_layer_ids
                ));
            }
        }
        Ok(())
    }

    /// Compute the byte offset (in `hidden_output`) where the captured
    /// row for `(capture_layer_idx, token_pos)` begins. `hidden_size`
    /// elements follow contiguously.
    pub fn offset_for(
        capture_layer_idx: usize,
        token_pos: usize,
        seq_len: usize,
        hidden_size: usize,
    ) -> usize {
        (capture_layer_idx * seq_len + token_pos) * hidden_size
    }

    /// Write one (capture_layer_idx, all token positions) slab into
    /// `hidden_output`. Used by the target's layer-loop end hook:
    /// pf_hidden contains the layer's `[seq_len, hidden_size]` output;
    /// this copies all rows in one memcpy if `pf_hidden_data` is
    /// row-major contiguous.
    pub fn write_layer_slab(
        &mut self,
        capture_layer_idx: usize,
        pf_hidden_data: &[f32],
        seq_len: usize,
        hidden_size: usize,
    ) -> Result<()> {
        let slab_len = seq_len.checked_mul(hidden_size)
            .ok_or_else(|| anyhow!("PrefillCapture::write_layer_slab: shape overflow"))?;
        if pf_hidden_data.len() != slab_len {
            return Err(anyhow!(
                "PrefillCapture::write_layer_slab: pf_hidden_data len {} != seq_len({}) * hidden_size({}) = {}",
                pf_hidden_data.len(), seq_len, hidden_size, slab_len
            ));
        }
        let start = capture_layer_idx.checked_mul(slab_len)
            .ok_or_else(|| anyhow!("PrefillCapture::write_layer_slab: offset overflow"))?;
        let end = start.checked_add(slab_len)
            .ok_or_else(|| anyhow!("PrefillCapture::write_layer_slab: end overflow"))?;
        if end > self.hidden_output.len() {
            return Err(anyhow!(
                "PrefillCapture::write_layer_slab: write out of bounds (start {}, end {}, buf {})",
                start,
                end,
                self.hidden_output.len()
            ));
        }
        self.hidden_output[start..end].copy_from_slice(pf_hidden_data);
        Ok(())
    }

    /// Permute `[capture_layer, token, dim]` → `[token, capture_layer, dim]`
    /// into a freshly-allocated Vec<f32>. Used by the orchestrator to
    /// build the `target_hidden_concat` argument for the drafter's
    /// `dispatch_dflash_fc` (which expects `[seq_len, num_layers * hidden]`
    /// flat = `[seq_len, num_layers, hidden]` with last 2 dims merged).
    pub fn permute_to_concat(&self, seq_len: usize, hidden_size: usize) -> Vec<f32> {
        let n_layers = self.target_layer_ids.len();
        let mut out = vec![0.0f32; seq_len * n_layers * hidden_size];
        for layer_idx in 0..n_layers {
            for t in 0..seq_len {
                let src = (layer_idx * seq_len + t) * hidden_size;
                let dst = (t * n_layers + layer_idx) * hidden_size;
                out[dst..dst + hidden_size]
                    .copy_from_slice(&self.hidden_output[src..src + hidden_size]);
            }
        }
        out
    }
}

/// Compute total flat buffer length for the hidden capture.
pub fn capture_buffer_len(cfg: &DFlashConfig, seq_len: usize) -> usize {
    cfg.target_layer_ids.len() * seq_len * cfg.hidden_size
}

/// Extract drafter's `target_layer_ids` slabs from a COMBINED capture
/// buffer (which may include additional layers like the final layer for
/// argmax purposes) and produce the drafter-input concat layout
/// `[seq_len, drafter_n_layers * hidden_size]`.
///
/// ## When this is used
///
/// The multi-round orchestrator wrapper installs a SINGLE capture
/// session per target forward call, with `target_layer_ids` = drafter's
/// `[1, 6, 11, 17, 22, 27]` ∪ `[final_layer_idx]`. After the forward,
/// it needs to produce TWO things from the same `hidden_output`:
/// - drafter's input: `[seq_len, drafter_n_layers * hs]` (this helper)
/// - target's argmax input: `[seq_len, hs]` (final layer slab only)
///
/// ## Layout
///
/// Input: `hidden_output` layout `[combined_capture_layer, seq_len, hs]`
/// row-major where `combined_capture_layer_ids` is the merged set.
///
/// Output: `[seq_len, drafter_n_layers, hs]` flat row-major (= same as
/// `[seq_len, drafter_n_layers * hs]` after final-axis merge), matching
/// what `dispatch_dflash_fc` expects as `target_hidden_concat`.
pub fn extract_drafter_concat(
    hidden_output: &[f32],
    combined_capture_layer_ids: &[usize],
    drafter_target_layer_ids: &[usize],
    seq_len: usize,
    hidden_size: usize,
) -> Result<Vec<f32>> {
    let drafter_n = drafter_target_layer_ids.len();
    let total_in = combined_capture_layer_ids.len() * seq_len * hidden_size;
    if hidden_output.len() != total_in {
        return Err(anyhow!(
            "extract_drafter_concat: hidden_output len {} != combined_layers({}) * seq_len({}) * hs({}) = {}",
            hidden_output.len(), combined_capture_layer_ids.len(), seq_len, hidden_size, total_in
        ));
    }

    // Map each drafter layer id to its index in combined_capture_layer_ids
    let mut drafter_to_combined: Vec<usize> = Vec::with_capacity(drafter_n);
    for &dl in drafter_target_layer_ids {
        match combined_capture_layer_ids.iter().position(|&c| c == dl) {
            Some(idx) => drafter_to_combined.push(idx),
            None => {
                return Err(anyhow!(
                    "extract_drafter_concat: drafter target_layer_id {} not in combined capture set {:?}",
                    dl, combined_capture_layer_ids
                ));
            }
        }
    }

    // Output layout: for each (t, drafter_l, d) put hidden_output at
    // (combined_idx, t, d) into out at ((t * drafter_n + drafter_l), d).
    let mut out = vec![0.0f32; seq_len * drafter_n * hidden_size];
    for (drafter_l, &combined_idx) in drafter_to_combined.iter().enumerate() {
        for t in 0..seq_len {
            let src = (combined_idx * seq_len + t) * hidden_size;
            let dst = (t * drafter_n + drafter_l) * hidden_size;
            out[dst..dst + hidden_size].copy_from_slice(&hidden_output[src..src + hidden_size]);
        }
    }
    Ok(out)
}

/// Extract the final-layer slab `[seq_len, hidden_size]` from a
/// combined capture buffer. Used by the multi-round orchestrator's
/// per-round argmax step.
pub fn extract_final_layer_slab(
    hidden_output: &[f32],
    combined_capture_layer_ids: &[usize],
    final_layer_idx: usize,
    seq_len: usize,
    hidden_size: usize,
) -> Result<Vec<f32>> {
    let final_combined_idx = combined_capture_layer_ids
        .iter()
        .position(|&c| c == final_layer_idx)
        .ok_or_else(|| {
            anyhow!(
                "extract_final_layer_slab: final_layer_idx {} not in combined capture set {:?}",
                final_layer_idx,
                combined_capture_layer_ids
            )
        })?;
    let start = final_combined_idx * seq_len * hidden_size;
    let end = start + seq_len * hidden_size;
    if end > hidden_output.len() {
        return Err(anyhow!(
            "extract_final_layer_slab: end offset {} > buffer len {}",
            end,
            hidden_output.len()
        ));
    }
    Ok(hidden_output[start..end].to_vec())
}

/// Owned variant of `PrefillCapture` for installation as a model field.
/// Host fixtures and legacy callers own a Vec; production DFlash2 captures
/// own one shared Metal allocation with direct CPU slice access.
///
/// Set `seq_len` and `hidden_size` at install time so the layer-loop
/// hook can compute offsets without re-deriving them. The
/// `target_layer_ids` are checked once at install via `validate()`.
#[derive(Debug, Default, Clone)]
pub struct DFlashCaptureSession {
    pub target_layer_ids: Vec<usize>,
    pub hidden_output: CaptureHiddenStorage,
    pub per_position_argmaxes: Option<Vec<u32>>,
    /// Cached so the hook doesn't need to re-derive.
    pub seq_len: usize,
    pub hidden_size: usize,
}

impl DFlashCaptureSession {
    /// Allocate a capture session with the given layout. Buffers are
    /// pre-sized to `target_layer_ids.len() * seq_len * hidden_size`
    /// (and `seq_len` for argmaxes if requested).
    pub fn new(
        target_layer_ids: Vec<usize>,
        seq_len: usize,
        hidden_size: usize,
        with_argmaxes: bool,
    ) -> Self {
        let hidden_output = vec![0.0f32; target_layer_ids.len() * seq_len * hidden_size];
        let per_position_argmaxes = if with_argmaxes {
            Some(vec![0u32; seq_len])
        } else {
            None
        };
        Self {
            target_layer_ids,
            hidden_output: hidden_output.into(),
            per_position_argmaxes,
            seq_len,
            hidden_size,
        }
    }

    /// Allocate the single production layer-major capture backing. Normal CPU
    /// capture writes use the target's existing checked waits; GPU ingest is a
    /// read-only consumer and drains its single submission before returning.
    pub fn new_shared(
        device: &MlxDevice,
        target_layer_ids: Vec<usize>,
        seq_len: usize,
        hidden_size: usize,
        with_argmaxes: bool,
    ) -> Result<Self> {
        let elements = target_layer_ids.len().checked_mul(seq_len)
            .and_then(|count| count.checked_mul(hidden_size))
            .ok_or_else(|| anyhow!("shared capture shape overflow"))?;
        let bytes = elements.checked_mul(std::mem::size_of::<f32>())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or_else(|| anyhow!("shared capture byte length overflow"))?;
        anyhow::ensure!(elements > 0, "shared capture dimensions must be nonzero");
        let buffer = device.alloc_buffer(
            bytes, DType::F32, vec![target_layer_ids.len(), seq_len, hidden_size],
        )?;
        anyhow::ensure!(
            buffer.dtype() == DType::F32 && buffer.byte_offset() == 0
                && buffer.data_byte_len() == bytes,
            "invalid shared capture allocation"
        );
        Ok(Self {
            target_layer_ids,
            hidden_output: CaptureHiddenStorage(CaptureHiddenBacking::Shared(buffer)),
            per_position_argmaxes: with_argmaxes.then(|| vec![0; seq_len]),
            seq_len,
            hidden_size,
        })
    }

    /// Find the capture index (0..num_capture_layers) for a given
    /// target layer index, or None if this layer is not captured.
    pub fn capture_index_for(&self, target_layer_idx: usize) -> Option<usize> {
        self.target_layer_ids
            .iter()
            .position(|&i| i == target_layer_idx)
    }

    /// Write one layer's full `[seq_len, hidden_size]` row-major slab
    /// from a target hidden buffer into the capture. Used by the
    /// layer-loop hook in `forward_prefill_batched`.
    pub fn write_layer_slab(
        &mut self,
        capture_layer_idx: usize,
        pf_hidden_data: &[f32],
    ) -> Result<()> {
        let seq_len = self.seq_len;
        let hidden_size = self.hidden_size;
        self.as_view().write_layer_slab(capture_layer_idx, pf_hidden_data, seq_len, hidden_size)
    }

    /// Convenience: borrow as a `PrefillCapture` view for consumers
    /// that need the borrowed-buffer API.
    pub fn as_view(&mut self) -> PrefillCapture<'_> {
        PrefillCapture {
            target_layer_ids: &self.target_layer_ids,
            hidden_output: &mut self.hidden_output,
            per_position_argmaxes: self.per_position_argmaxes.as_deref_mut(),
        }
    }
}

/// ADR-030 iter-76 — append `n_committed` accepted positions from
/// `verify_captured` onto `prior_captured`, returning a fresh
/// `DFlashCaptureSession` whose `seq_len = prior.seq_len + n_committed`.
///
/// Used by the Option A orchestrator path: each round's verify pass
/// captures K+1 positions starting at `start_pos = output.len() - 1`.
/// After accept-prefix, the first `n_committed` of those positions
/// are accepted into the committed prefix and need to be merged into
/// the persistent prior_captured slab for the next round's drafter
/// input.
///
/// Layout: both sessions store `hidden_output` as flat
/// `[num_target_layers, seq_len, hidden_size]` row-major.  The
/// returned session's seq_len = prior.seq_len + n_committed; for each
/// capture layer, positions `[0..prior.seq_len)` come from `prior`
/// and positions `[prior.seq_len..prior.seq_len + n_committed)` come
/// from `verify_captured`'s first `n_committed` rows.
///
/// Both sessions must have IDENTICAL `target_layer_ids` and
/// `hidden_size`.  Panics in debug mode otherwise.
pub fn append_capture_positions(
    prior: &DFlashCaptureSession,
    verify_captured: &DFlashCaptureSession,
    n_committed: usize,
) -> Result<DFlashCaptureSession> {
    debug_assert_eq!(prior.target_layer_ids, verify_captured.target_layer_ids);
    debug_assert_eq!(prior.hidden_size, verify_captured.hidden_size);
    if n_committed > verify_captured.seq_len {
        return Err(anyhow!(
            "append_capture_positions: n_committed ({}) > verify_captured.seq_len ({})",
            n_committed,
            verify_captured.seq_len
        ));
    }
    let hs = prior.hidden_size;
    let num_layers = prior.target_layer_ids.len();
    let prior_seq = prior.seq_len;
    let new_seq = prior_seq + n_committed;
    let mut new_hidden = vec![0.0f32; num_layers * new_seq * hs];
    for layer in 0..num_layers {
        let new_layer_base = layer * new_seq * hs;
        // (a) Copy prior's positions [0..prior_seq) for this layer.
        let prior_layer_base = layer * prior_seq * hs;
        new_hidden[new_layer_base..new_layer_base + prior_seq * hs].copy_from_slice(
            &prior.hidden_output[prior_layer_base..prior_layer_base + prior_seq * hs],
        );
        // (b) Append verify_captured's positions [0..n_committed) for this layer.
        let verify_layer_base = layer * verify_captured.seq_len * hs;
        let new_extended = new_layer_base + prior_seq * hs;
        new_hidden[new_extended..new_extended + n_committed * hs].copy_from_slice(
            &verify_captured.hidden_output[verify_layer_base..verify_layer_base + n_committed * hs],
        );
    }
    Ok(DFlashCaptureSession {
        target_layer_ids: prior.target_layer_ids.clone(),
        hidden_output: new_hidden.into(),
        per_position_argmaxes: None,
        seq_len: new_seq,
        hidden_size: hs,
    })
}

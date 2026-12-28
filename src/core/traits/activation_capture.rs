//! Activation capture interface for DWQ calibration (ADR-013 Decision 16).
//!
//! Defines the cross-ADR contract between ADR-013 (inference) and ADR-012
//! (DWQ conversion). ADR-012's P6 runs a calibration pass to collect
//! per-layer activation statistics for activation-aware quantization; the
//! `ActivationCapture` trait is the runtime-agnostic interface it consumes.
//!
//! # Why a trait, not a concrete method
//!
//! ADR-012 wires DWQ calibration against `Box<dyn ActivationCapture>`;
//! hf2q's real implementation lives in [`super::activation_capture_real`]
//! (`impl ActivationCapture for Qwen35Model` plus the `RealActivationCapture`
//! load-from-GGUF wrapper).
//!
//! # Mock implementation
//!
//! [`MockActivationCapture`] returns deterministic synthetic activations
//! that match the `LayerActivations` shape. It's intended for:
//!
//! 1. ADR-012's calibration tests (they can inject the mock instead of
//!    a real model to validate their accumulator logic).
//! 2. hf2q-side trait-impl smoke tests (this file).
//!
//! # Acceptance (ADR-013 Decision 16)
//!
//! * Trait defined in hf2q before ADR-012 P6 starts wiring. ✓
//! * Mock impl exists for ADR-012-side tests. ✓ (MockActivationCapture)
//! * Real impl on Qwen35Model. ✓ (see [`super::activation_capture_real`])
//! * No dependency on end-to-end inference at merge time. ✓

use anyhow::Result;

// ================================================================
// Data types
// ================================================================

/// Per-layer activation snapshots collected during a calibration forward pass.
///
/// Layout: `layer_inputs[layer_idx]` is the residual stream entering layer
/// `layer_idx` (after `token_embd` for layer 0, after the previous layer's
/// residual add for subsequent layers). `layer_outputs[layer_idx]` is the
/// residual stream leaving the same layer.
///
/// Each entry is flattened f32 row-major `[seq_len, hidden_size]`.
///
/// # Why both inputs and outputs
///
/// ADR-012's DWQ calibration needs **inputs** (to compute activation-range
/// statistics for quantizer calibration — "what values does this layer see?")
/// and sometimes **outputs** (to verify quantization error propagation).
/// Most quantizers use inputs only; outputs are recorded for completeness.
#[derive(Debug, Clone)]
pub struct LayerActivations {
    /// Per-layer residual-stream inputs. `len() == num_layers`.
    /// When [`Self::target_layer_filter`] is `Some`, non-target indices
    /// receive empty `Vec<f32>` entries (length-preserving so
    /// `layer_inputs[layer_idx]` is still valid indexing).
    pub layer_inputs: Vec<Vec<f32>>,
    /// Per-layer residual-stream outputs. `len() == num_layers`.
    /// When [`Self::target_layer_filter`] is `Some`, non-target indices
    /// receive empty `Vec<f32>` entries.
    pub layer_outputs: Vec<Vec<f32>>,
    /// Number of hidden layers captured (== `len()` of both vecs above).
    pub num_layers: u32,
    /// Sequence length of the calibration prompt.
    pub seq_len: u32,
    /// Residual-stream hidden dimension.
    pub hidden_size: u32,
    /// ADR-034 task #78 Step 3c.A.4 (2026-05-21) — when `Some`, the
    /// capture writer ONLY populates `layer_inputs` / `layer_outputs`
    /// at the listed indices; non-target indices receive an empty Vec.
    ///
    /// Use case: DFlash speculative decoding captures hidden states at
    /// just `drafter.target_layer_ids ∪ {final_layer_idx}` — typically
    /// 4–5 layers out of 64. Without this filter, the LayerActivations
    /// capture path would `download_f32` ALL 64 layers per forward,
    /// consuming `2 * 64 * seq_len * hidden_size * 4` bytes (~5 GB for
    /// P=2000 on Qwen 3.6 27B). With the filter, only the target layers
    /// pay the GPU→CPU download + heap alloc — ~10x reduction at
    /// typical drafter configs.
    ///
    /// Default `None` preserves the original DWQ-calibration semantics
    /// (ALL layers captured) so this is a backward-compatible
    /// extension. Filter values are treated as a set — order is not
    /// significant, duplicates are tolerated (the downstream check is
    /// `contains`).
    pub target_layer_filter: Option<Vec<usize>>,
}

impl LayerActivations {
    /// Total number of f32 values across all captured tensors (for memory
    /// accounting / logs).
    ///
    /// When [`Self::target_layer_filter`] is `Some`, this reports the
    /// **filter-aware** count — only target layers are counted, since
    /// non-target indices hold empty Vecs (codex /cfa 2026-05-21).
    /// When `None`, returns the full
    /// `num_layers * seq_len * hidden_size * 2` count.
    pub fn element_count(&self) -> usize {
        let per_layer = (self.seq_len as usize) * (self.hidden_size as usize) * 2;
        match self.target_layer_filter.as_ref() {
            Some(filter) => {
                filter
                    .iter()
                    .filter(|&&i| i < (self.num_layers as usize))
                    .count()
                    * per_layer
            }
            None => (self.num_layers as usize) * per_layer,
        }
    }

    /// ADR-034 task #78 Step 3c.A.4 (2026-05-21) — convenience helper
    /// that returns `true` if `layer_idx` should be downloaded by the
    /// capture writer. Encapsulates the filter check at the two layer-
    /// loop push sites in `forward_gpu_impl`. Per codex /cfa suggestion.
    pub fn is_target_layer(&self, layer_idx: usize) -> bool {
        self.target_layer_filter
            .as_ref()
            .map_or(true, |f| f.contains(&layer_idx))
    }

    /// Validate internal shape consistency. Returns the first error, or Ok.
    ///
    /// When `target_layer_filter` is `Some`, non-target indices are
    /// allowed to be empty `Vec<f32>`. Target indices must have the
    /// expected `seq_len * hidden_size` length.
    pub fn validate(&self) -> Result<()> {
        if self.layer_inputs.len() != self.num_layers as usize {
            anyhow::bail!(
                "LayerActivations: layer_inputs.len() = {} != num_layers = {}",
                self.layer_inputs.len(),
                self.num_layers
            );
        }
        if self.layer_outputs.len() != self.num_layers as usize {
            anyhow::bail!(
                "LayerActivations: layer_outputs.len() = {} != num_layers = {}",
                self.layer_outputs.len(),
                self.num_layers
            );
        }
        let expected_per_layer = (self.seq_len as usize) * (self.hidden_size as usize);
        // ADR-034 task #78 Step 3c.A.4 (cont. — codex /cfa Minor #2):
        // reject out-of-range filter entries so a typo like
        // `target_layer_filter=Some(vec![999])` doesn't silently pass
        // (all in-range layers would be empty + accepted).
        if let Some(filter) = self.target_layer_filter.as_ref() {
            for &f in filter {
                if f >= (self.num_layers as usize) {
                    anyhow::bail!(
                        "LayerActivations: target_layer_filter contains out-of-range index {} (num_layers={})",
                        f,
                        self.num_layers,
                    );
                }
            }
        }
        let is_target = |i: usize| -> bool { self.is_target_layer(i) };
        for (i, v) in self.layer_inputs.iter().enumerate() {
            // Non-target indices are allowed to be empty when a filter
            // is set; only enforce the full per-layer length on target
            // layers.
            if !is_target(i) {
                if !v.is_empty() {
                    anyhow::bail!(
                        "LayerActivations: layer_inputs[{}] non-target index expected empty, got len={}",
                        i,
                        v.len(),
                    );
                }
                continue;
            }
            if v.len() != expected_per_layer {
                anyhow::bail!(
                    "LayerActivations: layer_inputs[{}].len() = {} != seq_len({}) * hidden_size({}) = {}",
                    i,
                    v.len(),
                    self.seq_len,
                    self.hidden_size,
                    expected_per_layer
                );
            }
        }
        for (i, v) in self.layer_outputs.iter().enumerate() {
            if !is_target(i) {
                if !v.is_empty() {
                    anyhow::bail!(
                        "LayerActivations: layer_outputs[{}] non-target index expected empty, got len={}",
                        i,
                        v.len(),
                    );
                }
                continue;
            }
            if v.len() != expected_per_layer {
                anyhow::bail!(
                    "LayerActivations: layer_outputs[{}].len() = {} != {}",
                    i,
                    v.len(),
                    expected_per_layer
                );
            }
        }
        Ok(())
    }
}

// ================================================================
// Trait
// ================================================================

/// Runtime-agnostic calibration interface (ADR-013 Decision 16).
///
/// ADR-012's DWQ calibration pass consumes this. Implementations run a
/// forward pass through a full model (or any calibration harness) and
/// return per-layer activation snapshots.
///
/// # Lifecycle
///
/// * `run_calibration_prompt(tokens)` may be called multiple times with
///   different prompts. Each call produces a fresh `LayerActivations`;
///   the caller aggregates across calls if their quantizer needs a
///   multi-prompt average.
///
/// * Implementations are free to mutate internal state (e.g. zero KV
///   cache between calls), hence `&mut self`.
///
/// # Errors
///
/// Any failure in the forward pass (tokenizer, kernel, OOM, etc.) returns
/// `Err`. Implementations should not panic.
pub trait ActivationCapture {
    /// Run a forward pass over `tokens` and capture per-layer activation
    /// snapshots.
    fn run_calibration_prompt(&mut self, tokens: &[u32]) -> Result<LayerActivations>;
}

// ================================================================
// Mock implementation
// ================================================================

/// Deterministic synthetic [`ActivationCapture`] for tests.
///
/// Returns activations shaped by the configured `num_layers`, `seq_len`
/// (derived from `tokens.len()`), and `hidden_size`. Contents are
/// deterministic as a function of `tokens`, layer index, and position —
/// no randomness, no state — so ADR-012 tests can pin expected values
/// in a round-trip.
pub struct MockActivationCapture {
    pub num_layers: u32,
    pub hidden_size: u32,
}

impl MockActivationCapture {
    pub fn new(num_layers: u32, hidden_size: u32) -> Self {
        Self {
            num_layers,
            hidden_size,
        }
    }
}

impl ActivationCapture for MockActivationCapture {
    fn run_calibration_prompt(&mut self, tokens: &[u32]) -> Result<LayerActivations> {
        if tokens.is_empty() {
            anyhow::bail!("MockActivationCapture: tokens must be non-empty");
        }
        let seq = tokens.len();
        let h = self.hidden_size as usize;
        let mut layer_inputs = Vec::with_capacity(self.num_layers as usize);
        let mut layer_outputs = Vec::with_capacity(self.num_layers as usize);

        // Deterministic function: input[l][t, j] = (token[t] * 0.001 + l * 0.01 + j * 0.0001).
        // Output differs by + 1.0 so tests can distinguish.
        for l in 0..self.num_layers as usize {
            let mut inp = vec![0.0f32; seq * h];
            let mut out = vec![0.0f32; seq * h];
            for t in 0..seq {
                for j in 0..h {
                    let base = (tokens[t] as f32) * 0.001 + (l as f32) * 0.01 + (j as f32) * 0.0001;
                    inp[t * h + j] = base;
                    out[t * h + j] = base + 1.0;
                }
            }
            layer_inputs.push(inp);
            layer_outputs.push(out);
        }

        Ok(LayerActivations {
            layer_inputs,
            layer_outputs,
            num_layers: self.num_layers,
            seq_len: seq as u32,
            hidden_size: self.hidden_size,
            target_layer_filter: None,
        })
    }
}

//! Real (non-mock) `ActivationCapture` for `Qwen35Model` — GPU-only.
//!
//! ADR-012 P9 / ADR-013 Decision 16. Lands on top of the ADR-013 merge
//! (`236abb8` — full Qwen3.5/3.6 forward) which closed P12 with trait+mock
//! only and explicitly deferred the real impl. This file finishes that
//! deferred contract.
//!
//! # Path: GPU only
//!
//! Per `feedback_gpu_everything.md` ("All ops on Metal GPU, no CPU
//! fallbacks. CPU inference == poop.") and
//! `feedback_tests_on_gpu_not_cpu.md` ("Test-path runs on Metal GPU"),
//! activation capture has exactly one execution path: `forward_gpu_with_capture`
//! → `mlx-native::quantized_matmul_ggml` for native MoeQ experts,
//! `mul_mm_id` for F32-expanded experts, dense GEMM kernels for Dense
//! FFN. Unit tests build production-shaped synthetic models (`hidden_size`
//! divisible by 32 to satisfy the Q4_0 lm_head packing constraint) so they
//! run through the same code path as production calibration.
//!
//! # Surfaces
//!
//! * [`run_calibration_prompt_gpu`] — free function that takes a
//!   `&Qwen35Model` and a token list, allocates a fresh `HybridKvCache`,
//!   drives `forward_gpu_with_capture`, and returns a populated
//!   `LayerActivations`. Power callers that already hold a model use this.
//! * [`RealActivationCapture`] — convenience wrapper for the DWQ
//!   calibration pipeline: it loads a `Qwen35Model` from a GGUF on the fly
//!   and delegates `run_calibration_prompt` to the GPU path. The
//!   `not_ready()` constructor remains for unit tests that pin the
//!   no-fallback guard surface.
//!
//! # Capture semantics
//!
//! For each transformer block `l` (`0 ≤ l < num_hidden_layers`):
//!
//! * `layer_inputs[l]` — residual stream entering layer `l`. For `l == 0`
//!   this is the embedding output; for `l > 0` this is `layer_outputs[l-1]`.
//! * `layer_outputs[l]` — residual stream leaving layer `l` after FFN
//!   residual add (matches the per-block `ffn_residual + ffn_out` shape
//!   in `forward_gpu`).
//!
//! Each captured tensor is row-major `[seq_len, hidden_size]` flattened
//! to `Vec<f32>` per the `LayerActivations` contract. Capture is performed
//! by `forward_gpu_with_capture` via a `download_f32` round-trip at the
//! start and end of each layer iteration.
//!
//! # Variants supported
//!
//! All Qwen3.5/3.6 weight variants — Dense, F32-expanded MoE, native
//! GGML-block-quantized MoeQ — go through the same GPU path. No F32
//! expansion of 256-expert MoE; no fallback.
//!
//! # No fallback
//!
//! Per `feedback_never_ship_fallback_without_rootcause.md`: if the GPU
//! forward errors out (OOM, kernel failure, malformed weights) we return
//! a typed error, not synthetic activations. Callers must handle this
//! rather than silently routing around it.

use anyhow::{Context, Result};
use mlx_native::MlxDevice;
use thiserror::Error;
use tokenizers::Tokenizer;

use super::kv_cache::HybridKvCache;
use super::model::Qwen35Model;
use crate::core::traits::activation_capture::{ActivationCapture, LayerActivations};
use crate::ir::lazy::LazyTensorMap;

// ================================================================
// Error type
// ================================================================

/// Errors returned by the real ActivationCapture path. `NotReady` is
/// retained for the `not_ready()` factory used in dependency-blocked
/// unit tests; `ForwardPass` is the production error variant naming the
/// specific layer / reason; `Load` covers GGUF open / parse failures.
#[derive(Debug, Error)]
pub enum RealActivationCaptureError {
    /// Constructor was called via [`RealActivationCapture::not_ready`].
    /// This exists so a unit test can validate the no-fallback guard
    /// behavior without needing a real GGUF.
    #[error(
        "RealActivationCapture: explicit not_ready() shim invoked. The \
         real implementation is wired up; this variant is reserved for \
         dependency-test scenarios that want to pin the no-fallback \
         contract surface."
    )]
    NotReady,

    /// Forward pass failed at a specific layer with a named reason.
    #[error("qwen35 forward failed at layer {layer}: {reason}")]
    ForwardPass { layer: u32, reason: String },

    /// Constructor failed to load a `Qwen35Model` from the supplied GGUF
    /// path (file missing, malformed, or unsupported variant).
    #[error("RealActivationCapture::new failed to load model from {path}: {reason}")]
    Load { path: String, reason: String },
}

// ================================================================
// GPU capture path (ADR-012 P9b — sole execution path)
// ================================================================

/// Run a calibration prompt through the GPU forward and capture per-layer
/// residual streams. Drives [`Qwen35Model::forward_gpu_with_capture`],
/// which dispatches `mlx-native::quantized_matmul_ggml` for native MoeQ
/// experts — no F32 expansion, no OOM, runs at production decode speed.
///
/// Allocates a fresh `HybridKvCache` sized to `tokens.len()` for the
/// calibration pass; the cache is dropped on return so subsequent
/// inference sessions are unaffected.
pub fn run_calibration_prompt_gpu(model: &Qwen35Model, tokens: &[u32]) -> Result<LayerActivations> {
    if tokens.is_empty() {
        anyhow::bail!("run_calibration_prompt_gpu: tokens must be non-empty");
    }

    let seq_len = tokens.len() as u32;
    // Text-only positions: one axis per token, replicated across all 4 MROPE
    // sectors. Matches `text_positions` in the GPU forward.
    let mut positions_flat: Vec<i32> = Vec::with_capacity((4 * seq_len) as usize);
    for _ in 0..4 {
        for i in 0..seq_len as i32 {
            positions_flat.push(i);
        }
    }
    debug_assert_eq!(positions_flat.len(), (4 * seq_len) as usize);

    let device = MlxDevice::new().context("run_calibration_prompt_gpu: MlxDevice::new")?;

    let mut kv_cache = HybridKvCache::new(&model.cfg, &device, seq_len.max(1), 1)
        .context("run_calibration_prompt_gpu: HybridKvCache::new")?;

    let num_layers = model.cfg.num_hidden_layers as usize;
    let mut acts = LayerActivations {
        layer_inputs: Vec::with_capacity(num_layers),
        layer_outputs: Vec::with_capacity(num_layers),
        num_layers: model.cfg.num_hidden_layers,
        seq_len,
        hidden_size: model.cfg.hidden_size,
        target_layer_filter: None,
    };

    let _logits = model
        .forward_gpu_with_capture(tokens, &positions_flat, &mut kv_cache, &mut acts)
        .context("run_calibration_prompt_gpu: forward_gpu_with_capture")?;

    acts.validate()
        .context("run_calibration_prompt_gpu: captured activations failed validate()")?;

    Ok(acts)
}

// ================================================================
// Convenience wrapper — RealActivationCapture
// ================================================================

/// Production wrapper that owns a `Qwen35Model` loaded from disk and
/// drives the GPU activation capture path.
pub struct RealActivationCapture {
    inner: RealCaptureBackend,
}

enum RealCaptureBackend {
    /// Real model — capture proceeds.
    Loaded(Qwen35Model),
    /// Explicit not-ready shim for unit tests of the no-fallback guard.
    NotReady,
}

impl std::fmt::Debug for RealActivationCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.inner {
            RealCaptureBackend::Loaded(m) => f
                .debug_struct("RealActivationCapture")
                .field("variant", &m.cfg.variant)
                .field("num_hidden_layers", &m.cfg.num_hidden_layers)
                .finish(),
            RealCaptureBackend::NotReady => f
                .debug_struct("RealActivationCapture")
                .field("inner", &"NotReady")
                .finish(),
        }
    }
}

impl RealActivationCapture {
    /// Construct a NotReady shim — used only by unit tests that pin the
    /// no-fallback guard surface. Production callers use [`Self::new`].
    pub fn not_ready() -> Self {
        Self {
            inner: RealCaptureBackend::NotReady,
        }
    }

    /// Construct a real capture by loading a `Qwen35Model` from a GGUF.
    /// `_tokenizer_json` is reserved for future use (e.g. tokenizing
    /// calibration prompts directly inside this wrapper); presently the
    /// caller pre-tokenizes and passes `&[u32]` to `run_calibration_prompt`.
    pub fn new(
        model_gguf: &std::path::Path,
        _tokenizer_json: &std::path::Path,
    ) -> std::result::Result<Self, RealActivationCaptureError> {
        let gguf = mlx_native::gguf::GgufFile::open(model_gguf).map_err(|e| {
            RealActivationCaptureError::Load {
                path: model_gguf.display().to_string(),
                reason: format!("GgufFile::open: {e}"),
            }
        })?;
        // Silent progress: activation capture is a non-CLI test/lab
        // tool; per-layer `\r` overwrites would mangle the test stderr
        // output. Mirrors the SERVE-side silent-progress pattern.
        let mut progress = crate::serve::header::LoadProgress::new(false, 1, 0);
        let model = Qwen35Model::load_from_gguf(&gguf, &mut progress)
            .and_then(Qwen35Model::finalize_canonical_experts)
            .map_err(|e| {
                // `{e:#}` displays the anyhow context chain on one line so the
                // inner cause (e.g. specific tensor name + shape) is visible.
                RealActivationCaptureError::Load {
                    path: model_gguf.display().to_string(),
                    reason: format!("Qwen35Model::load_from_gguf: {e:#}"),
                }
            })?;
        Ok(Self {
            inner: RealCaptureBackend::Loaded(model),
        })
    }

    /// Construct a real capture directly from a transformed lazy tensor map,
    /// avoiding the ADR-012 P9b intermediate-GGUF round trip. `_tokenizer`
    /// is reserved for parity with the disk constructor and future prompt
    /// tokenization inside this wrapper.
    pub fn from_lazy_tensor_map(
        model: &LazyTensorMap,
        _tokenizer: &Tokenizer,
    ) -> std::result::Result<Self, RealActivationCaptureError> {
        let loaded = Qwen35Model::load_from_lazy_tensor_map(model)
            .and_then(Qwen35Model::finalize_canonical_experts)
            .map_err(|e| {
                RealActivationCaptureError::Load {
                    path: "<lazy-tensor-map>".to_string(),
                    reason: format!("Qwen35Model::load_from_lazy_tensor_map: {e:#}"),
                }
            })?;
        Ok(Self {
            inner: RealCaptureBackend::Loaded(loaded),
        })
    }

    /// Construct directly from an already-loaded `Qwen35Model`. Useful for
    /// callers that share a model with an inference session.
    pub fn from_model(model: Qwen35Model) -> Self {
        Self {
            inner: RealCaptureBackend::Loaded(model),
        }
    }
}

impl ActivationCapture for RealActivationCapture {
    fn run_calibration_prompt(&mut self, tokens: &[u32]) -> Result<LayerActivations> {
        match &self.inner {
            RealCaptureBackend::Loaded(model) => run_calibration_prompt_gpu(model, tokens),
            RealCaptureBackend::NotReady => {
                Err(anyhow::anyhow!(RealActivationCaptureError::NotReady))
            }
        }
    }
}

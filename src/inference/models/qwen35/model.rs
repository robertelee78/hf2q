//! Top-level `Qwen35Model` struct — the load target for Qwen3.5 / Qwen3.5-MoE
//! GGUFs.
//!
//! Ties together every component that preceding phases delivered:
//!
//! - [`Qwen35Config`](super::Qwen35Config) from the GGUF metadata parser.
//! - Per-layer weights: `Qwen35LayerWeights` enum (FullAttn or LinearAttn).
//! - FFN variant: `Qwen35FfnWeights` enum (dense SwiGLU or MoE).
//! - Optional [`MtpWeights`](super::mtp::MtpWeights) for MTP speculative decoding.
//! - Global tensors: `token_embd`, `output_weight`, `output_norm`.

use anyhow::{anyhow, ensure, Context, Result};

use super::delta_net::DeltaNetLayerWeights;
use super::ffn::{DenseFfnWeights, MoeFfnWeights};
use super::full_attn::FullAttnLayerWeights;
use super::gpu_delta_net::DeltaNetWeightsGpu;
use super::gpu_full_attn::FullAttnWeightsGpu;
use super::mtp::{load_mtp_weights_if_present_with_shared_head, MtpWeights};
use super::weight_loader::{DenseFfnWeightsQ, MoeFfnWeightsQ};
use super::{weight_loader, Qwen35Config, Qwen35LayerKind, Qwen35Variant};
use crate::serve::forward_mlx_shared::MlxQWeight;

use mlx_native::gguf::GgufFile;
use mlx_native::MlxDevice;

// ================================================================
// Layer weight enums
// ================================================================

/// FFN weights for a single Qwen3.5 layer. Qwen3.5 dense uses SwiGLU;
/// Qwen3.5-MoE uses a 256-expert router with a sigmoid-gated shared
/// expert. Exactly one variant is populated per layer per model.
pub enum Qwen35FfnWeights {
    Dense(DenseFfnWeights),
    /// Quantized dense SwiGLU weights loaded directly from GGUF (production path).
    /// Gate/up/down tensors stay in GGML block format on the Metal device;
    /// no F32 expansion occurs during load. Used for 27B dense DWQ GGUFs.
    DenseQ(DenseFfnWeightsQ),
    /// F32-dequantized MoE weights (unit tests / synthetic models only).
    Moe(MoeFfnWeights),
    /// Quantized MoE weights loaded directly from GGUF (production path).
    /// Expert tensors stay in GGML block format on the Metal device;
    /// no F32 expansion occurs during load.
    MoeQ(MoeFfnWeightsQ),
}

impl Qwen35FfnWeights {
    pub fn variant(&self) -> &'static str {
        match self {
            Qwen35FfnWeights::Dense(_) => "dense",
            Qwen35FfnWeights::DenseQ(_) => "dense-q",
            Qwen35FfnWeights::Moe(_) => "moe",
            Qwen35FfnWeights::MoeQ(_) => "moe-q",
        }
    }
}

/// Per-layer weight bundle. The attention variant is determined by the
/// `Qwen35LayerKind` at the corresponding position in `cfg.layer_types`;
/// the FFN variant is determined by `cfg.variant` (Dense or Moe) and is
/// the same across all layers.
pub enum Qwen35LayerWeights {
    /// Gated full-attention layer (every 4th layer for Qwen3.5).
    FullAttn {
        attn: FullAttnLayerWeights,
        ffn: Qwen35FfnWeights,
    },
    /// Linear-attention (Gated DeltaNet) layer.
    LinearAttn {
        attn: DeltaNetLayerWeights,
        ffn: Qwen35FfnWeights,
    },
    /// Production GGUF full-attention layer. Large projections retain the
    /// exact conversion-emitted blocks and GGML type.
    NativeFullAttn {
        attn: FullAttnWeightsGpu,
        ffn: Qwen35FfnWeights,
    },
    /// Production GGUF DeltaNet layer with native projection storage.
    NativeLinearAttn {
        attn: DeltaNetWeightsGpu,
        ffn: Qwen35FfnWeights,
    },
}

impl Qwen35LayerWeights {
    pub fn kind(&self) -> Qwen35LayerKind {
        match self {
            Qwen35LayerWeights::FullAttn { .. } => Qwen35LayerKind::FullAttention,
            Qwen35LayerWeights::LinearAttn { .. } => Qwen35LayerKind::LinearAttention,
            Qwen35LayerWeights::NativeFullAttn { .. } => Qwen35LayerKind::FullAttention,
            Qwen35LayerWeights::NativeLinearAttn { .. } => Qwen35LayerKind::LinearAttention,
        }
    }

    pub fn ffn(&self) -> &Qwen35FfnWeights {
        match self {
            Qwen35LayerWeights::FullAttn { ffn, .. } => ffn,
            Qwen35LayerWeights::LinearAttn { ffn, .. } => ffn,
            Qwen35LayerWeights::NativeFullAttn { ffn, .. } => ffn,
            Qwen35LayerWeights::NativeLinearAttn { ffn, .. } => ffn,
        }
    }

    /// Mutable FFN access during loading. Expert overlays require a unique raw
    /// owner; execution caches and completed storage are immutable.
    pub fn ffn_mut(&mut self) -> &mut Qwen35FfnWeights {
        match self {
            Qwen35LayerWeights::FullAttn { ffn, .. } => ffn,
            Qwen35LayerWeights::LinearAttn { ffn, .. } => ffn,
            Qwen35LayerWeights::NativeFullAttn { ffn, .. } => ffn,
            Qwen35LayerWeights::NativeLinearAttn { ffn, .. } => ffn,
        }
    }
}

// ================================================================
// Top-level model
// ================================================================

/// Complete Qwen3.5 / Qwen3.5-MoE model: config + weights + MTP.
///
/// # Construction
///
/// Use [`Qwen35Model::load_from_gguf`] to populate from a GGUF file;
/// or [`Qwen35Model::empty_from_cfg`] for tests that construct zero-weight
/// models of a given shape.
pub struct Qwen35Model {
    pub cfg: Qwen35Config,
    /// Per-layer weight bundles. `len() == cfg.num_hidden_layers`.
    pub layers: Vec<Qwen35LayerWeights>,
    /// Token-embedding table (vocab_size × hidden_size, row-major).
    /// Populated only by synthetic/lazy fixtures.
    pub token_embd: Vec<f32>,
    /// Exact GGUF representation of `token_embd.weight` for production GPU
    /// inference. Indexed rows are decoded directly by the matching native
    /// embedding kernel; the full table is never expanded to F32.
    pub token_embd_native: Option<MlxQWeight>,
    /// LM-head output projection (hidden_size × vocab_size, row-major per
    /// GGUF's `[out_dim, in_dim]` convention).
    pub output_weight: Vec<f32>,
    /// Native GGUF representation of `output.weight` for production GPU
    /// inference.  Quantization is a conversion-time decision: serving must
    /// consume these exact encoded blocks instead of dequantizing and silently
    /// re-quantizing the head to a different format.
    ///
    /// Synthetic/lazy test models have no GGUF backing and leave this `None`.
    /// Explicit DWQ overlays also clear it when they replace `output_weight`.
    pub output_weight_native: Option<MlxQWeight>,
    /// GGUF-native tied-embedding contract. When true, `output.weight` is
    /// intentionally absent and the exact `token_embd.weight` buffer is also
    /// the output projection. This is explicit because `None` alone already
    /// means an F32 synthetic/lazy head on older construction paths.
    pub tied_word_embeddings: bool,
    /// The native output head's prepared planes, shared by the joint target
    /// head and the staged DFlash2 draft (`HF2Q_REPACKED_GGUF_SHARED_HEAD=1`).
    /// Empty until a consumer first asks for them; dropped with the model.
    pub(crate) prepared_output_head: super::prepared_projection::SharedHead,
    /// Final-layer RMSNorm weight, shape `[hidden_size]`.
    pub output_norm: Vec<f32>,
    /// Optional MTP draft block. Executed only by speculative decoding, never
    /// by the verifier's main layer loop.
    pub mtp: Option<MtpWeights>,
    /// ADR-053: optional GLP runtime steering. When bound, each steered
    /// layer's post-residual `hidden` is projected/add-steered at the
    /// layer-loop tail (the `hidden = ffn_out` assignment point). Off
    /// unless `--glp`/`--gcd` bound one at serve time.
    pub glp: Option<crate::inference::glp::BoundGlp>,
    /// ADR-059: optional KV-cache graft. When bound, the bank is spliced
    /// into a fresh slot's full-attention caches at admission
    /// (`HybridKvCache::splice_graft_for_slot`) as fabricated history at
    /// positions `0..n_slots`; the request path applies the resulting
    /// position offset. Off unless `--kv-graft` bound one at serve time.
    pub kv_graft: Option<crate::inference::graft::BoundGraft>,
    /// GGML routing policy of this model, resolved once at load (#729) and
    /// frozen into every `KernelRegistry` its forwards use. Loaders start
    /// from the operator environment; `hf2q serve` rebinds it from the
    /// model's identity with [`Self::bind_ggml_routing_policy`] before the
    /// first forward.
    pub(crate) ggml_routing_policy: mlx_native::GgmlRoutingPolicy,
    /// Native target header admission, frozen after validating the loaded config.
    pub(super) q8_dflash2_mma_admitted: bool,
    /// The actual GGUF loading queue/residency set, retained across handoff.
    pub(super) weight_device: Option<MlxDevice>,
    /// Converted main experts, committed only after source-set retirement.
    pub(super) canonical_expert_storage_bytes:
        super::expert_storage::CanonicalExpertStorageBytes,
}

impl Qwen35Model {
    pub(crate) fn weight_device(&self) -> Option<&MlxDevice> {
        self.weight_device.as_ref()
    }

    pub(crate) fn canonical_expert_storage_bytes(
        &self,
    ) -> super::expert_storage::CanonicalExpertStorageBytes {
        self.canonical_expert_storage_bytes
    }

    /// Parse only the [`Qwen35Config`] from a GGUF without allocating
    /// weights. Cheap — useful for introspection (e.g. `hf2q info`).
    pub fn load_config_only(gguf: &GgufFile) -> Result<Qwen35Config> {
        Qwen35Config::from_gguf(gguf).context("Qwen35Config::from_gguf")
    }

    /// Construct a zero-weighted model of the shape prescribed by `cfg`.
    ///
    /// Useful for test harnesses that want to populate weights by hand
    /// (e.g. fuzzing per-layer forward with synthetic data). The MTP
    /// field is `None` (no MTP in an empty model).
    pub fn empty_from_cfg(cfg: Qwen35Config) -> Self {
        let h = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
        for kind in &cfg.layer_types {
            let ffn = empty_ffn_for(&cfg);
            let layer = match kind {
                Qwen35LayerKind::FullAttention => Qwen35LayerWeights::FullAttn {
                    attn: empty_full_attn_weights(&cfg),
                    ffn,
                },
                Qwen35LayerKind::LinearAttention => Qwen35LayerWeights::LinearAttn {
                    attn: empty_delta_net_weights(&cfg),
                    ffn,
                },
            };
            layers.push(layer);
        }

        Self {
            layers,
            token_embd: vec![0.0f32; vocab * h],
            token_embd_native: None,
            output_weight: vec![0.0f32; h * vocab],
            output_weight_native: None,
            tied_word_embeddings: false,
            prepared_output_head: Default::default(),
            output_norm: vec![1.0f32; h],
            mtp: None,
            glp: None,
            kv_graft: None,
            ggml_routing_policy: mlx_native::ggml_routing_policy_from_environment(),
            q8_dflash2_mma_admitted: false,
            weight_device: None,
            canonical_expert_storage_bytes: Default::default(),
            cfg,
        }
    }

    /// Resolve the exact native output projection and its physical GGUF
    /// source. Tied Qwen3.5 artifacts reuse the token-embedding allocation;
    /// they never upload, register, or account a duplicate output buffer.
    pub(crate) fn resolved_native_output_head(
        &self,
    ) -> Result<Option<(&MlxQWeight, &'static str)>> {
        if self.tied_word_embeddings {
            ensure!(
                self.output_weight_native.is_none() && self.output_weight.is_empty(),
                "tied Qwen3.5 output head must not carry a dedicated output.weight"
            );
            let token_embedding = self
                .token_embd_native
                .as_ref()
                .context("tied Qwen3.5 output head requires native token_embd.weight storage")?;
            ensure!(
                token_embedding.affine.is_none(),
                "tied Qwen3.5 output head cannot use affine embedding metadata"
            );
            return Ok(Some((token_embedding, "token_embd.weight")));
        }
        Ok(self
            .output_weight_native
            .as_ref()
            .map(|output| (output, "output.weight")))
    }

    /// The shared prepared planes of the native output head, or `None` when
    /// the switch is off or the head is not one the prepared kernels take.
    pub(crate) fn shared_prepared_output_head(
        &self,
        registry: &mut mlx_native::KernelRegistry,
        device: &mlx_native::MlxDevice,
    ) -> Result<Option<&mlx_native::ops::repacked_gguf_mm::PreparedGgufWeightPlanes>> {
        let Some((head, _)) = self.resolved_native_output_head()? else {
            return Ok(None);
        };
        let (ggml_type, in_features, out_features) = (
            head.info.ggml_dtype,
            u32::try_from(head.info.cols)?,
            u32::try_from(head.info.rows)?,
        );
        if head.affine.is_some()
            || !super::prepared_projection::SharedHead::serves(
                &head.buffer,
                ggml_type,
                in_features,
                out_features,
            )
        {
            return Ok(None);
        }
        self.prepared_output_head
            .get_or_prepare(
                registry,
                device,
                &head.buffer,
                ggml_type,
                in_features,
                out_features,
            )
            .map(Some)
    }

    /// Load a complete model from a GGUF file.
    ///
    /// Acquires a Metal GPU device, loads the global tensors, then iterates
    /// over all layers. Large GGUF weights retain their recorded native GGML
    /// representation; only declared floating-point norms/state tensors are
    /// materialized as F32.
    ///
    /// For MoE models the expert weight tensors (`ffn_{gate,up,down}_exps`)
    /// are kept in their native GGML block quantization via
    /// [`weight_loader::load_moe_ffn_quantized`].  This prevents the ~128 GB
    /// Metal working-set OOM that an F32-expanded load would cause for the
    /// 35B-A3B apex model.
    ///
    /// Dense FFN and attention projections use the same native-block contract
    /// as MoE experts. There is no production fallback that expands a
    /// quantized model and re-encodes it under another codec.
    ///
    /// `progress` drives the default-mode in-place `\r`-overwrite progress
    /// line on stderr (mirrors the Gemma path at [`crate::inference::models::gemma4::MlxModelWeights::load_from_gguf`]).
    /// It is a no-op when stderr isn't a TTY or verbosity > 0 (tracing
    /// debug events then cover per-layer detail). Pass a silent progress
    /// (`LoadProgress::new(false, 1, n_layers)`) from non-CLI call sites
    /// — `RealActivationCapture::new`, `ppl_driver`, the integration test
    /// at `model.rs:622` — to suppress output cleanly.
    pub fn load_from_gguf(
        gguf: &GgufFile,
        progress: &mut crate::serve::header::LoadProgress,
    ) -> Result<Self> {
        let mut cfg = Self::load_config_only(gguf)?;

        let device =
            MlxDevice::new().map_err(|e| anyhow!("MlxDevice::new for weight loading: {e}"))?;

        let token_embd = Vec::new();
        let token_embd_native =
            crate::serve::forward_mlx_shared::load_gguf_qweight(gguf, "token_embd.weight", &device)
                .context("load native token_embd.weight")?;
        super::forward_gpu::ensure_native_embedding_admitted(&token_embd_native)
            .context("admit native token_embd.weight execution")?;
        super::weight_pool::register_weight_buffer(&device, &token_embd_native.buffer)
            .context("register native token_embd.weight")?;
        let output_weight = Vec::new();
        let output_norm = weight_loader::load_f32_tensor(gguf, "output_norm.weight", &device)
            .context("load output_norm.weight")?;
        let tied_word_embeddings = gguf.tensor_info("output.weight").is_none();
        let output_weight_native = if tied_word_embeddings {
            None
        } else {
            let output =
                crate::serve::forward_mlx_shared::load_gguf_qweight(gguf, "output.weight", &device)
                    .context("load native output.weight")?;
            super::weight_pool::register_weight_buffer(&device, &output.buffer)
                .context("register native output.weight")?;
            Some(output)
        };
        let output_head = output_weight_native.as_ref().unwrap_or(&token_embd_native);

        // The output head defines the logits width. The embedding table may
        // legally contain additional input-only rows, but neither tensor is
        // padded or rewritten by inference.
        let h = cfg.hidden_size as usize;
        ensure!(
            token_embd_native.info.cols == h,
            "token_embd.weight cols {} != hidden_size {h}",
            token_embd_native.info.cols
        );
        ensure!(
            output_head.info.cols == h,
            "resolved output head cols {} != hidden_size {h}",
            output_head.info.cols
        );
        if !tied_word_embeddings {
            ensure!(
                token_embd_native.info.rows >= output_head.info.rows,
                "token_embd.weight rows {} < output.weight rows {}",
                token_embd_native.info.rows,
                output_head.info.rows
            );
        }
        if cfg.vocab_size as usize != output_head.info.rows {
            tracing::info!(
                metadata_vocab = cfg.vocab_size,
                output_rows = output_head.info.rows,
                "qwen35 vocab metadata differs from native output head; using exact output row count"
            );
            cfg.vocab_size = output_head.info.rows as u32;
        }

        let mtp =
            load_mtp_weights_if_present_with_shared_head(gguf, &cfg, &device, Some(output_head))
                .context("load_mtp_weights_if_present")?;

        // MoE experts must retain their GGUF-quantized representation. An
        // F16/F32 expert artifact would require a different native execution
        // path; silently expanding it during load is not admitted.
        use mlx_native::ops::quantized_matmul_ggml::GgmlType;
        if cfg.variant == Qwen35Variant::Moe {
            if let Some(info) = gguf.tensor_info("blk.0.ffn_gate_exps.weight") {
                if matches!(info.ggml_type, GgmlType::F16 | GgmlType::F32) {
                    return Err(anyhow!(
                        "qwen35moe load: MoE expert tensor 'blk.0.ffn_gate_exps.weight' \
                         is dtype {:?}; native ggml-block quantization (Q4_0, Q5_K, Q6_K, Q8_0) \
                         is required. Re-emit the GGUF with quantized MoE experts — no \
                         F32-expansion fallback is permitted by the native-storage contract.",
                        info.ggml_type
                    ));
                }
            }
        }

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
        for i in 0..cfg.num_hidden_layers {
            // Default-mode CLI progress line: `\r loading {i}/{n} layers`.
            // No-op for SERVE / tests / non-TTY callers (the `progress`
            // they pass is a `LoadProgress::new(false, 1, _)` silent
            // sentinel). The `i+1` form matches the Gemma path
            // (`forward_mlx::MlxModelWeights::load_from_gguf` which calls
            // `progress.on_layer(i + 1)` per layer).
            progress.on_layer(i as usize + 1);
            let kind = cfg
                .layer_types
                .get(i as usize)
                .copied()
                .ok_or_else(|| anyhow!("layer_idx {i} out of range"))?;
            let ffn = weight_loader::load_ffn(gguf, &cfg, i, &device)
                .with_context(|| format!("load native FFN layer {i}"))?;
            let layer = match kind {
                Qwen35LayerKind::FullAttention => Qwen35LayerWeights::NativeFullAttn {
                    attn: weight_loader::load_full_attn_layer_native(gguf, &cfg, i, &device)
                        .with_context(|| format!("load native full-attention layer {i}"))?,
                    ffn,
                },
                Qwen35LayerKind::LinearAttention => Qwen35LayerWeights::NativeLinearAttn {
                    attn: weight_loader::load_delta_net_layer_native(gguf, &cfg, i, &device)
                        .with_context(|| format!("load native DeltaNet layer {i}"))?,
                    ffn,
                },
            };
            layers.push(layer);
        }

        // Clear the progress line so any subsequent stderr output
        // (e.g. tracing log lines, banner emission) starts on a clean
        // row. Mirrors the Gemma path's terminal-side hygiene.
        progress.finish();

        let q8_dflash2_mma_admitted =
            super::routing_policy::qwen38_q8_dflash2_mma_admitted(gguf, &cfg);
        tracing::info!(
            q8_dflash2_mma_admitted,
            "qwen35 native Q8 DFlash2 MMA admission"
        );

        Ok(Self {
            cfg,
            layers,
            token_embd,
            token_embd_native: Some(token_embd_native),
            output_weight,
            output_weight_native,
            tied_word_embeddings,
            prepared_output_head: Default::default(),
            output_norm,
            mtp,
            glp: None,
            kv_graft: None,
            ggml_routing_policy: mlx_native::ggml_routing_policy_from_environment(),
            q8_dflash2_mma_admitted,
            weight_device: Some(device),
            canonical_expert_storage_bytes: Default::default(),
        })
    }

    /// Bind the model-lifetime GGML routing policy before serving. The GPU
    /// cache freezes the bound policy into its registry and only matches a
    /// model whose policy equals the frozen one, so a cache primed under a
    /// different policy is rebuilt rather than reused.
    pub fn bind_ggml_routing_policy(&mut self, policy: mlx_native::GgmlRoutingPolicy) {
        self.ggml_routing_policy = policy;
    }

    /// The model-lifetime GGML routing policy.
    pub fn ggml_routing_policy(&self) -> &mlx_native::GgmlRoutingPolicy {
        &self.ggml_routing_policy
    }

    /// Report the active FFN variant (Dense or Moe) determined by config.
    pub fn ffn_variant(&self) -> Qwen35Variant {
        self.cfg.variant
    }

    /// Per-layer metadata helper: number of linear-attention layers.
    pub fn num_linear_attn_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| {
                matches!(
                    l,
                    Qwen35LayerWeights::LinearAttn { .. }
                        | Qwen35LayerWeights::NativeLinearAttn { .. }
                )
            })
            .count()
    }

    /// Per-layer metadata helper: number of full-attention layers.
    pub fn num_full_attn_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| {
                matches!(
                    l,
                    Qwen35LayerWeights::FullAttn { .. } | Qwen35LayerWeights::NativeFullAttn { .. }
                )
            })
            .count()
    }

    /// Per-layer kind lookup.
    pub fn layer_kind(&self, idx: u32) -> Option<Qwen35LayerKind> {
        self.layers.get(idx as usize).map(|l| l.kind())
    }

    /// ADR-020 AC#5 Iter C2.4 — overlay a DWQ-trained mlx-affine
    /// safetensors file on top of an already-GGUF-loaded Qwen35 model.
    ///
    /// Walks the safetensors stems looking for SEPARATE per-expert
    /// gate/up/down stems (`blk.{i}.ffn_gate.{e}`, `ffn_up.{e}`,
    /// `ffn_down.{e}`).  Aggregates into stacked `MlxAffineMoeStack`
    /// per (layer, role) bucket and assigns to
    /// `MoeFfnWeightsQ.expert_{gate,up,down}_affine`.
    ///
    /// Note Qwen35 splits gate + up (no fused `ffn_gate_up.{e}`
    /// — that's Gemma 4's convention).  Dense Qwen35 layers are not
    /// covered (the production qwen35 path's dense layers go through
    /// DenseFfnWeightsQ, not MlxModelWeights).  The overlay's `format`
    /// metadata field is validated; `bits`/`group_size` come from
    /// metadata too (default 4 / 32 if absent).
    ///
    /// Returns the count of MoE buckets overridden.  Logs each
    /// unmatched stem at `tracing::warn!`.
    pub fn apply_dwq_overlay(
        &mut self,
        device: &mlx_native::MlxDevice,
        path: &std::path::Path,
    ) -> anyhow::Result<usize> {
        use crate::core::mlx_safetensors_loader::MlxAffineLinear;
        use crate::serve::forward_mlx_shared::{
            parse_dwq_moe_expert_role, parse_dwq_overlay_metadata, MlxAffineMoeStack, MoeBaseRole,
        };
        use anyhow::Context;

        let bytes = std::fs::read(path)
            .with_context(|| format!("qwen35 apply_dwq_overlay: read {}", path.display()))?;
        let (_n, metadata_obj) = safetensors::SafeTensors::read_metadata(&bytes)
            .map_err(|e| anyhow::anyhow!("qwen35 apply_dwq_overlay: read_metadata: {e:?}"))?;
        let (bits, group_size) = parse_dwq_overlay_metadata(metadata_obj.metadata().as_ref())
            .with_context(|| format!("qwen35 apply_dwq_overlay: metadata of {}", path.display()))?;
        let st = safetensors::SafeTensors::deserialize(&bytes)
            .map_err(|e| anyhow::anyhow!("qwen35 apply_dwq_overlay: deserialize: {e:?}"))?;

        let mut moe_buckets: std::collections::HashMap<
            (usize, MoeBaseRole),
            Vec<(usize, MlxAffineLinear)>,
        > = std::collections::HashMap::new();
        let mut unknown_skipped: usize = 0;
        // Track whether lm_head ("output") was overlaid. Synthetic models
        // retain the exact dequantized replacement as F32. Native GGUF models
        // fail closed above until direct affine execution is implemented;
        // inference never re-quantizes the replacement to another codec.
        let mut lm_head_overridden: bool = false;
        // ADR-020 AC#7 iter B2.A — count of dense attention projections
        // overlaid in legacy synthetic/F32 models. Native GGUF layers fail
        // closed below: inference must never dequantize and re-encode their
        // declared artifact weights.
        let mut overridden_dense_attn: usize = 0;
        // ADR-020 AC#7 iter B2.B — count of legacy synthetic dense FFN
        // projections overlaid. Native GGUF DenseQ layers reject this path;
        // a future overlay must carry and execute its own declared format.
        let mut overridden_dense_ffn: usize = 0;

        for name in st.names() {
            let stem = match name.strip_suffix(".weight") {
                Some(s) => s,
                None => continue,
            };
            if st.tensor(&format!("{stem}.scales")).is_err()
                || st.tensor(&format!("{stem}.biases")).is_err()
            {
                continue;
            }
            // ── lm_head ("output.weight") special-case ─────────────────────
            // The Phase 3c trainer emits `output.weight` for the LM head
            // (per `dwq_loop.rs::3949`); it does NOT have the `blk.{i}.`
            // prefix, so dispatch it here before the per-layer parser.
            if stem == "output" {
                let linear = MlxAffineLinear::from_safetensors(&st, stem, bits, group_size)
                    .with_context(|| format!("qwen35 apply_dwq_overlay: parse {stem}"))?;
                let h = self.cfg.hidden_size as usize;
                let v = self
                    .resolved_native_output_head()?
                    .map(|(weight, _)| weight.info.rows)
                    .unwrap_or_else(|| self.output_weight.len() / h.max(1));
                if linear.n != v || linear.k != h {
                    anyhow::bail!(
                        "qwen35 DWQ overlay: output shape ({}, {}) != model lm_head ({}, {})",
                        linear.n,
                        linear.k,
                        v,
                        h,
                    );
                }
                if self.resolved_native_output_head()?.is_some() {
                    anyhow::bail!(
                        "qwen35 DWQ overlay: output.weight direct affine execution is not wired \
                         for the native GGUF model; refusing the old affine -> F32 -> Q4_0 \
                         rewrite. Convert the safetensors overlay into the final GGUF artifact \
                         or add an exact affine output-head route first"
                    );
                }
                self.output_weight = linear.dequantize_to_f32();
                // The overlay is an explicit replacement format. Do not keep
                // routing a stale GGUF-native head after replacement.
                self.output_weight_native = None;
                lm_head_overridden = true;
                continue;
            }
            let after_blk = match stem.strip_prefix("blk.") {
                Some(s) => s,
                None => continue,
            };
            let dot = match after_blk.find('.') {
                Some(d) => d,
                None => continue,
            };
            let layer_idx: usize = match after_blk[..dot].parse() {
                Ok(v) => v,
                Err(_) => continue,
            };
            if layer_idx >= self.layers.len() {
                continue;
            }
            let role = &after_blk[(dot + 1)..];

            // ── ADR-020 AC#7 iter B2.A — dense attention Q/K/V/O ──────────────
            // The Phase 3c trainer trained these 4 Linears per FullAttn layer
            // (jointly with lm_head + dense FFN gate/up/down via cross-layer
            // KL gradients).  Without this branch they would hit
            // `unknown_skipped` and the model would receive a partial overlay
            // where the lm_head was tuned to match a fully-DWQ-trained dense
            // stack but the dense stack is still vanilla Q4_0 — the
            // partial-application mismatch documented in the F2 round-trip
            // measurement memory.
            //
            // Storage is `FullAttnLayerWeights.wq/wk/wv/wo: Vec<f32>`; the
            // GPU upload path goes through `upload_q4_0_from_f32` per
            // `gpu_full_attn.rs::FullAttnWeightsGpu::from_cpu` (lines
            // 334-340), the same Q4_0 codec the iter-B1 lm_head Vec<f32>
            // overwrite path uses.  F2 measurement (`hf2q dwq-overlay-drift`
            // on a real 27B 20-step overlay) confirmed all 4 attn roles
            // round-trip with `relative_rms < 0.10` (codec preserves >90%
            // of DWQ signal per Linear).
            //
            // DeltaNet (LinearAttention) layers are not trained by the
            // wrapper (skipped in `train_all_linears_full_model_dwq`'s
            // layer iter), so a DeltaNet stem would mean a malformed
            // overlay; we log + skip rather than panic.
            let attn_role_target: Option<AttnRole> = match role {
                "attn_q" => Some(AttnRole::Q),
                "attn_k" => Some(AttnRole::K),
                "attn_v" => Some(AttnRole::V),
                "attn_output" => Some(AttnRole::Output),
                _ => None,
            };
            if let Some(role_kind) = attn_role_target {
                let linear = MlxAffineLinear::from_safetensors(&st, stem, bits, group_size)
                    .with_context(|| format!("qwen35 apply_dwq_overlay: parse {stem}"))?;
                if matches!(
                    self.layers[layer_idx],
                    Qwen35LayerWeights::NativeFullAttn { .. }
                ) {
                    anyhow::bail!(
                        "qwen35 DWQ overlay: {stem} direct affine execution is not wired for \
                         native full attention; refusing the old affine -> F32 -> Q4_0 rewrite"
                    );
                }
                let layer_kind_label = format!("{role_kind:?}");
                match overwrite_full_attn_f32_linear(
                    &mut self.layers[layer_idx],
                    role_kind,
                    &linear,
                    layer_idx,
                    stem,
                ) {
                    Ok(()) => {
                        // Diagnostic drift readout — never fatal (mirrors
                        // the lm_head path).
                        match linear.q4_0_round_trip_drift() {
                            Ok(d) => eprintln!(
                                "[qwen35 DWQ overlay] {role_label} \
                                 (layer {layer_idx}) Q4_0 round-trip drift: \
                                 rms={rms:.4e} max={max:.4e} \
                                 relative_rms={rrms:.4} bias_fraction={bf:.4}",
                                role_label = layer_kind_label,
                                rms = d.rms_drift,
                                max = d.max_abs_drift,
                                rrms = d.relative_rms,
                                bf = d.bias_fraction,
                            ),
                            Err(e) => tracing::warn!(error = %e,
                                "qwen35 DWQ overlay: {} layer {} drift skipped",
                                layer_kind_label, layer_idx),
                        }
                        overridden_dense_attn += 1;
                    }
                    Err(e) => {
                        tracing::warn!(error = %e,
                            "qwen35 DWQ overlay: {} layer {} skipped",
                            layer_kind_label, layer_idx);
                        unknown_skipped += 1;
                    }
                }
                continue;
            }

            // ── ADR-020 AC#7 iter B2.B — dense FFN gate/up/down ───────────────
            // The Phase 3c trainer trained these 3 Linears per FullAttn layer
            // (jointly with attn + lm_head).  Without this branch dense FFN
            // training would be silently dropped at serve, defeating the
            // cross-layer KL signal.  Routes only when ffn variant is DenseQ;
            // MoE per-expert stems (`ffn_gate.{e}` etc.) take the bucket
            // path below.
            //
            // The legacy synthetic DenseQ fixture stores GGML Q4_0 blocks, so
            // this test-only compatibility path rebuilds its buffer. Native
            // GGUF layers fail closed above; production serving never rewrites
            // an artifact tensor during overlay application.
            let dense_ffn_role: Option<DenseFfnRole> = match role {
                "ffn_gate" => Some(DenseFfnRole::Gate),
                "ffn_up" => Some(DenseFfnRole::Up),
                "ffn_down" => Some(DenseFfnRole::Down),
                _ => None,
            };
            if let Some(ffn_role) = dense_ffn_role {
                let linear = MlxAffineLinear::from_safetensors(&st, stem, bits, group_size)
                    .with_context(|| format!("qwen35 apply_dwq_overlay: parse {stem}"))?;
                if matches!(
                    self.layers[layer_idx],
                    Qwen35LayerWeights::NativeFullAttn { .. }
                        | Qwen35LayerWeights::NativeLinearAttn { .. }
                ) {
                    anyhow::bail!(
                        "qwen35 DWQ overlay: {stem} direct affine execution is not wired for \
                         native dense FFN weights; refusing the old affine -> F32 -> Q4_0 rewrite"
                    );
                }
                let role_label = format!("{ffn_role:?}");
                match overwrite_dense_ffn_q4_0_linear(
                    &mut self.layers[layer_idx],
                    ffn_role,
                    &linear,
                    layer_idx,
                    stem,
                    device,
                ) {
                    Ok(()) => {
                        match linear.q4_0_round_trip_drift() {
                            Ok(d) => eprintln!(
                                "[qwen35 DWQ overlay] {role_label} \
                                 (layer {layer_idx}) Q4_0 round-trip drift: \
                                 rms={rms:.4e} max={max:.4e} \
                                 relative_rms={rrms:.4} bias_fraction={bf:.4}",
                                rms = d.rms_drift,
                                max = d.max_abs_drift,
                                rrms = d.relative_rms,
                                bf = d.bias_fraction,
                            ),
                            Err(e) => tracing::warn!(error = %e,
                                "qwen35 DWQ overlay: {} layer {} drift skipped",
                                role_label, layer_idx),
                        }
                        overridden_dense_ffn += 1;
                    }
                    Err(e) => {
                        // MoE FFN: the bucket path will pick it up under
                        // the per-expert stem pattern (ffn_gate.{e}); not a
                        // failure for that variant.  Errors from native-
                        // type / shape mismatch ARE surfaced.
                        tracing::warn!(error = %e,
                            "qwen35 DWQ overlay: {} layer {} skipped",
                            role_label, layer_idx);
                        unknown_skipped += 1;
                    }
                }
                continue;
            }

            // MoE per-expert stems (gate.{e}, up.{e}, down.{e}) — bucketed
            // and applied below.
            if let Some((base, expert_idx)) = parse_dwq_moe_expert_role(role) {
                let linear = MlxAffineLinear::from_safetensors(&st, stem, bits, group_size)
                    .with_context(|| format!("qwen35 apply_dwq_overlay: parse {stem}"))?;
                moe_buckets
                    .entry((layer_idx, base))
                    .or_default()
                    .push((expert_idx, linear));
            } else {
                unknown_skipped += 1;
            }
        }

        let mut moe_stacked: usize = 0;
        for ((layer_idx, base), mut linears) in moe_buckets.into_iter() {
            linears.sort_by_key(|(e, _)| *e);
            let n_experts = linears.len();
            for (i, (e, _)) in linears.iter().enumerate() {
                if *e != i {
                    anyhow::bail!(
                        "qwen35 DWQ overlay: bucket (layer={layer_idx}, base={:?}) non-contiguous expert idx (got {} at slot {})",
                        base, e, i,
                    );
                }
            }
            let n = linears[0].1.n;
            let k = linears[0].1.k;
            let bits_per = linears[0].1.bits;
            let gs_per = linears[0].1.group_size;
            for (e, l) in &linears[1..] {
                if l.n != n || l.k != k || l.bits != bits_per || l.group_size != gs_per {
                    anyhow::bail!(
                        "qwen35 DWQ overlay: bucket (layer={layer_idx}, base={:?}) expert {} shape mismatch",
                        base, e,
                    );
                }
            }
            if bits_per != 4 || gs_per != 32 {
                anyhow::bail!(
                    "qwen35 DWQ overlay: only bits=4 group_size=32 supported (got bits={}, gs={})",
                    bits_per,
                    gs_per,
                );
            }
            let pack_factor = 32 / bits_per as usize;
            let k_packed = k / pack_factor;
            let groups_per_row = k / (gs_per as usize);

            // Pack + BF16 conversion + upload.
            let stack_words = n_experts * n * k_packed;
            let mut packed_stack: Vec<u32> = vec![0u32; stack_words];
            let mut scales_stack_bf16: Vec<u16> = vec![0u16; n_experts * n * groups_per_row];
            let mut biases_stack_bf16: Vec<u16> = vec![0u16; n_experts * n * groups_per_row];
            for (e, lin) in &linears {
                for row in 0..n {
                    for kp in 0..k_packed {
                        let mut word: u32 = 0;
                        for j in 0..pack_factor {
                            let code = lin.q_int[row * k + kp * pack_factor + j] as u32;
                            debug_assert!(code <= 0xF);
                            word |= (code & 0xF) << (j * 4);
                        }
                        packed_stack[((*e * n) + row) * k_packed + kp] = word;
                    }
                }
                let s_offset = e * n * groups_per_row;
                for (i, v) in lin.scales.iter().enumerate() {
                    scales_stack_bf16[s_offset + i] = half::bf16::from_f32(*v).to_bits();
                }
                for (i, v) in lin.biases.iter().enumerate() {
                    biases_stack_bf16[s_offset + i] = half::bf16::from_f32(*v).to_bits();
                }
            }

            let mut weight_buf = device
                .alloc_buffer(
                    stack_words * std::mem::size_of::<u32>(),
                    mlx_native::DType::U32,
                    vec![n_experts, n, k_packed],
                )
                .map_err(|e| anyhow::anyhow!("qwen35 MoE stack weight alloc: {e}"))?;
            weight_buf
                .as_mut_slice::<u32>()
                .map_err(|e| anyhow::anyhow!("qwen35 MoE stack weight slice: {e}"))?
                .copy_from_slice(&packed_stack);
            let mut scales_buf = device
                .alloc_buffer(
                    scales_stack_bf16.len() * std::mem::size_of::<u16>(),
                    mlx_native::DType::BF16,
                    vec![n_experts, n, groups_per_row],
                )
                .map_err(|e| anyhow::anyhow!("qwen35 MoE stack scales alloc: {e}"))?;
            scales_buf
                .as_mut_slice::<u16>()
                .map_err(|e| anyhow::anyhow!("qwen35 MoE stack scales slice: {e}"))?
                .copy_from_slice(&scales_stack_bf16);
            let mut biases_buf = device
                .alloc_buffer(
                    biases_stack_bf16.len() * std::mem::size_of::<u16>(),
                    mlx_native::DType::BF16,
                    vec![n_experts, n, groups_per_row],
                )
                .map_err(|e| anyhow::anyhow!("qwen35 MoE stack biases alloc: {e}"))?;
            biases_buf
                .as_mut_slice::<u16>()
                .map_err(|e| anyhow::anyhow!("qwen35 MoE stack biases slice: {e}"))?
                .copy_from_slice(&biases_stack_bf16);

            let stack = MlxAffineMoeStack {
                weight: weight_buf,
                scales: scales_buf,
                biases: biases_buf,
                n,
                k,
                bits: bits_per,
                group_size: gs_per as u32,
                num_experts: n_experts,
            };

            // Assign to the right MoE slot.
            let layer = &mut self.layers[layer_idx];
            if let Qwen35FfnWeights::MoeQ(moeq) = layer.ffn_mut() {
                let experts = std::sync::Arc::get_mut(&mut moeq.experts)
                    .and_then(super::expert_storage::MoeExpertStorage::raw_mut)
                    .ok_or_else(|| anyhow!(
                        "expert overlays require unshared raw storage; reload before replacing canonical experts"
                    ))?;
                match base {
                    MoeBaseRole::Gate => experts.gate = super::expert_storage::RawExpertRole::Affine(stack),
                    MoeBaseRole::Up => experts.up = super::expert_storage::RawExpertRole::Affine(stack),
                    MoeBaseRole::Down => experts.down = super::expert_storage::RawExpertRole::Affine(stack),
                    MoeBaseRole::GateUp => {
                        tracing::warn!(
                            layer_idx,
                            n_experts,
                            "qwen35 DWQ overlay: fused ffn_gate_up.{{e}} not supported (Gemma 4 convention); skipping bucket"
                        );
                        continue;
                    }
                }
                moe_stacked += 1;
                tracing::debug!(
                    layer_idx,
                    ?base,
                    n_experts,
                    n,
                    k,
                    "qwen35 DWQ overlay applied"
                );
            } else {
                tracing::warn!(
                    layer_idx,
                    "qwen35 DWQ overlay: layer FFN is not MoeQ; skipping {:?} bucket",
                    base
                );
            }
        }

        tracing::info!(
            moe_stacked,
            overridden_dense_attn,
            overridden_dense_ffn,
            lm_head_overridden,
            unknown_skipped,
            bits,
            group_size,
            "qwen35 DWQ overlay applied: {moe_stacked} MoE expert stacks + \
             {overridden_dense_attn} dense attn Linears + \
             {overridden_dense_ffn} dense FFN Linears{}",
            if lm_head_overridden { " + lm_head" } else { "" }
        );
        Ok(moe_stacked
            + overridden_dense_attn
            + overridden_dense_ffn
            + if lm_head_overridden { 1 } else { 0 })
    }
}

/// ADR-020 AC#7 iter B2.A — internal role tag for the dense-attention
/// overlay path.  Decouples stem-string parsing (`"attn_q"` etc.) from
/// the Vec<f32> overwrite logic in [`overwrite_full_attn_f32_linear`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttnRole {
    Q,
    K,
    V,
    Output,
}

/// ADR-020 AC#7 iter B2.B — internal role tag for the dense-FFN overlay
/// path.  Decouples stem-string parsing (`"ffn_gate"` / `"ffn_up"` /
/// `"ffn_down"`) from the Q4_0-rebuild logic in
/// [`overwrite_dense_ffn_q4_0_linear`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseFfnRole {
    Gate,
    Up,
    Down,
}

/// ADR-020 AC#7 iter B2.B — pure CPU helper: dequantize a DWQ-trained
/// dense FFN Linear into the GGUF-native row-major F32 layout that
/// [`upload_q4_0_from_f32`] expects.
///
/// Shape contract (the trainer wrapper at
/// `dwq_loop.rs::3911-3925` / our iter-A transpose fix):
///   - `Gate`/`Up`: DWQ stores `[n=hidden, k=intermediate]`; GGUF native
///     is `[intermediate, hidden]` row-major.  Transpose direction:
///     `(hidden, intermediate)` → `(intermediate, hidden)`.
///   - `Down`: DWQ stores `[n=intermediate, k=hidden]`; GGUF native is
///     `[hidden, intermediate]` row-major.  Transpose direction:
///     `(intermediate, hidden)` → `(hidden, intermediate)`.
///
/// In every case the output's row length is `hidden` for gate/up and
/// `intermediate` for down — both multiples of `QK4_0=32` for the
/// Qwen3.6-27B-MTP fixture validated by F2 (`hidden=5120`,
/// `intermediate=17408`).  The downstream Q4_0 codec
/// (`quantize_row_q4_0_to_bytes`) row-quantizes one matrix row at a
/// time, so the transposed layout matches what the GGML Q4_0 matmul
/// kernel reads at serve.
fn dwq_to_native_q4_0_f32(
    linear: &crate::core::mlx_safetensors_loader::MlxAffineLinear,
    role: DenseFfnRole,
    intermediate: usize,
    hidden: usize,
) -> anyhow::Result<Vec<f32>> {
    // Validate DWQ shape against role-expected (n, k).  These must hold
    // because the trainer wrapper packs every dense FFN Linear with
    // these exact dimensions; a mismatch here means the overlay was
    // produced for a different model.
    let (expect_n, expect_k) = match role {
        DenseFfnRole::Gate | DenseFfnRole::Up => (hidden, intermediate),
        DenseFfnRole::Down => (intermediate, hidden),
    };
    if linear.n != expect_n || linear.k != expect_k {
        anyhow::bail!(
            "dwq_to_native_q4_0_f32: {role:?} shape ({}, {}) != expected ({}, {})",
            linear.n,
            linear.k,
            expect_n,
            expect_k,
        );
    }

    let dwq_flat = linear.dequantize_to_f32(); // [n, k] row-major
    debug_assert_eq!(dwq_flat.len(), expect_n * expect_k);

    // Transpose into GGUF native layout (rows = output dim).
    // src/dst sizes are role-specific; src_cols is what we index into
    // dwq_flat with (it equals dst's row dim, by construction of transpose).
    let (out_rows, out_cols, src_cols) = match role {
        DenseFfnRole::Gate | DenseFfnRole::Up => {
            // src: [hidden rows, intermediate cols] → dst: [intermediate rows, hidden cols]
            (intermediate, hidden, intermediate)
        }
        DenseFfnRole::Down => {
            // src: [intermediate rows, hidden cols] → dst: [hidden rows, intermediate cols]
            (hidden, intermediate, hidden)
        }
    };
    let mut out = vec![0f32; out_rows * out_cols];
    for r in 0..out_rows {
        for c in 0..out_cols {
            // dst[r, c] = src[c, r]  (transpose)
            out[r * out_cols + c] = dwq_flat[c * src_cols + r];
        }
    }
    Ok(out)
}

/// ADR-020 AC#7 iter B2.B — overwrite a single dense FFN projection
/// (Gate, Up, or Down) on a [`Qwen35LayerWeights::FullAttn`] layer
/// whose FFN variant is [`Qwen35FfnWeights::DenseQ`] (a legacy synthetic
/// compatibility path; native production layers are rejected by the caller).
///
/// Unlike the iter-B2.A attn path (which overwrites a `Vec<f32>` and
/// lets the next forward's `upload_q4_0_from_f32` handle the GPU
/// upload), DenseFfnWeightsQ stores raw GGML blocks directly as
/// `MlxBuffer`.  This helper:
///   1. Dequantizes the DWQ-trained values via `dwq_to_native_q4_0_f32`
///      (transpose-included)
///   2. Re-quantizes to Q4_0 bytes via `upload_q4_0_from_f32`
///   3. Replaces the target buffer slot (gate_q / up_q / down_q)
///
/// Errors:
///   - Layer is `LinearAttention`: DeltaNet doesn't have dense FFN
///     overrideable via this stem; trainer never emits FFN stems for
///     LinearAttn layers anyway.
///   - FFN variant is not DenseQ (Dense/Moe/MoeQ): MoeQ goes through
///     the existing MoE bucket path; Dense/Moe wouldn't appear in a
///     production GGUF-loaded model.
///   - Native ggml type is not Q4_0: the trainer was validated against
///     Qwen3.6-27B-MTP (all-Q4_0 dense FFN, confirmed by gguf-dump).
///     Other recorded types are rejected; supporting an overlay there requires
///     its own exact native representation and qualification.
fn overwrite_dense_ffn_q4_0_linear(
    layer: &mut Qwen35LayerWeights,
    role: DenseFfnRole,
    linear: &crate::core::mlx_safetensors_loader::MlxAffineLinear,
    layer_idx: usize,
    stem: &str,
    device: &mlx_native::MlxDevice,
) -> anyhow::Result<()> {
    use mlx_native::ops::quantized_matmul_ggml::GgmlType;

    let ffn = match layer {
        Qwen35LayerWeights::FullAttn { ffn, .. }
        | Qwen35LayerWeights::NativeFullAttn { ffn, .. } => ffn,
        Qwen35LayerWeights::LinearAttn { .. } | Qwen35LayerWeights::NativeLinearAttn { .. } => {
            anyhow::bail!(
                "qwen35 DWQ overlay: layer {layer_idx} is LinearAttention; \
                 FFN-role stem '{stem}' not applicable"
            );
        }
    };
    let dq = match ffn {
        Qwen35FfnWeights::DenseQ(d) => d,
        other => {
            anyhow::bail!(
                "qwen35 DWQ overlay: layer {layer_idx} ffn variant is {} \
                 (expected DenseQ); MoeQ goes through the MoE bucket path",
                other.variant()
            );
        }
    };
    // Native ggml type gate: trainer validated against Q4_0 only.
    let native_t = match role {
        DenseFfnRole::Gate => dq.ggml_type_gate,
        DenseFfnRole::Up => dq.ggml_type_up,
        DenseFfnRole::Down => dq.ggml_type_down,
    };
    if native_t != GgmlType::Q4_0 {
        anyhow::bail!(
            "qwen35 DWQ overlay: layer {layer_idx} {role:?} native ggml type \
             is {native_t:?}; only the legacy synthetic Q4_0 fixture is \
             supported by iter-B2.B"
        );
    }

    let intermediate = dq.intermediate_size as usize;
    let hidden = dq.hidden_size as usize;
    let native_f32 = dwq_to_native_q4_0_f32(linear, role, intermediate, hidden)?;
    let new_buf =
        crate::inference::models::qwen35::gpu_full_attn::upload_q4_0_from_f32(&native_f32, device)
            .with_context(|| format!("qwen35 DWQ overlay: re-Q4_0 upload {stem}"))?;
    match role {
        DenseFfnRole::Gate => dq.gate_q = new_buf,
        DenseFfnRole::Up => dq.up_q = new_buf,
        DenseFfnRole::Down => dq.down_q = new_buf,
    }
    Ok(())
}

/// ADR-020 AC#7 iter B2.A — overwrite a single dense attention F32
/// projection (Q, K, V, or Output) on a [`Qwen35LayerWeights::FullAttn`]
/// layer with DWQ-trained values.
///
/// This legacy path applies only to synthetic/F32 models. Native GGUF layers
/// fail closed rather than dequantizing their artifact weights and re-encoding
/// them to a different runtime codec.
///
/// Errors when:
///   - The layer at `layer_idx` is `LinearAttention` (DeltaNet); the
///     wrapper does not train DeltaNet layers, so a DeltaNet stem in
///     the overlay is malformed and not silently applied.
///   - The DWQ tensor's (n, k) does not match the live weight shape;
///     this would indicate the overlay was produced from a different
///     model architecture.
fn overwrite_full_attn_f32_linear(
    layer: &mut Qwen35LayerWeights,
    role: AttnRole,
    linear: &crate::core::mlx_safetensors_loader::MlxAffineLinear,
    layer_idx: usize,
    stem: &str,
) -> anyhow::Result<()> {
    let attn = match layer {
        Qwen35LayerWeights::FullAttn { attn, .. } => attn,
        Qwen35LayerWeights::NativeFullAttn { .. } => {
            anyhow::bail!(
                "qwen35 DWQ overlay: native full-attention layer {layer_idx} cannot be replaced through the legacy F32→Q4_0 path; an overlay must provide and route its declared native format"
            );
        }
        Qwen35LayerWeights::LinearAttn { .. } | Qwen35LayerWeights::NativeLinearAttn { .. } => {
            anyhow::bail!(
                "qwen35 DWQ overlay: layer {layer_idx} is LinearAttention \
                 (DeltaNet); attn-role stem '{stem}' is not applicable \
                 (the wrapper does not train DeltaNet layers)"
            );
        }
    };
    // Target Vec<f32> slot for this role (mut borrow needed; pick after
    // the LinearAttn rejection).
    let (slot, expected_label): (&mut Vec<f32>, &'static str) = match role {
        AttnRole::Q => (&mut attn.wq, "wq"),
        AttnRole::K => (&mut attn.wk, "wk"),
        AttnRole::V => (&mut attn.wv, "wv"),
        AttnRole::Output => (&mut attn.wo, "wo"),
    };
    if linear.n * linear.k != slot.len() {
        anyhow::bail!(
            "qwen35 DWQ overlay: {expected_label} layer {layer_idx} shape \
             mismatch — overlay [{} x {}] = {} elements vs live slot {} elements",
            linear.n,
            linear.k,
            linear.n * linear.k,
            slot.len(),
        );
    }
    *slot = linear.dequantize_to_f32();
    Ok(())
}

// ================================================================
// Empty-weight constructors (for tests)
// ================================================================

fn empty_full_attn_weights(cfg: &Qwen35Config) -> FullAttnLayerWeights {
    let h = cfg.hidden_size as usize;
    let nh = cfg.num_attention_heads as usize;
    let nkv = cfg.num_key_value_heads as usize;
    let d = cfg.head_dim as usize;
    let q_total = nh * d;
    let kv_total = nkv * d;
    FullAttnLayerWeights {
        attn_norm: vec![1.0f32; h],
        post_attn_norm: vec![1.0f32; h],
        wq: vec![0.0f32; q_total * h],
        wk: vec![0.0f32; kv_total * h],
        wv: vec![0.0f32; kv_total * h],
        w_gate: vec![0.0f32; q_total * h],
        attn_q_norm: vec![1.0f32; d],
        attn_k_norm: vec![1.0f32; d],
        wo: vec![0.0f32; h * q_total],
    }
}

fn empty_delta_net_weights(cfg: &Qwen35Config) -> DeltaNetLayerWeights {
    let h = cfg.hidden_size as usize;
    let nk = cfg.linear_num_key_heads as usize;
    let nv = cfg.linear_num_value_heads as usize;
    let dk = cfg.linear_key_head_dim as usize;
    let dv = cfg.linear_value_head_dim as usize;
    let k_width = cfg.linear_conv_kernel_dim as usize;
    let qkv_channels = 2 * nk * dk + nv * dv;
    let z_channels = nv * dv;
    DeltaNetLayerWeights {
        attn_norm: vec![1.0f32; h],
        post_attn_norm: vec![1.0f32; h],
        attn_qkv: vec![0.0f32; qkv_channels * h],
        attn_gate: vec![0.0f32; z_channels * h],
        ssm_conv1d: vec![0.0f32; k_width * qkv_channels],
        ssm_alpha: vec![0.0f32; nv * h],
        ssm_dt_bias: vec![0.0f32; nv],
        ssm_beta: vec![0.0f32; nv * h],
        ssm_a: vec![0.0f32; nv],
        // ssm_norm shape is [D_v], broadcast across n_v_heads per token.
        ssm_norm: vec![1.0f32; dv],
        ssm_out: vec![0.0f32; h * z_channels],
    }
}

fn empty_ffn_for(cfg: &Qwen35Config) -> Qwen35FfnWeights {
    match cfg.variant {
        Qwen35Variant::Dense => {
            let h = cfg.hidden_size as usize;
            let m = cfg
                .intermediate_size
                .expect("dense variant requires intermediate_size") as usize;
            Qwen35FfnWeights::Dense(DenseFfnWeights {
                gate: vec![0.0f32; m * h],
                up: vec![0.0f32; m * h],
                down: vec![0.0f32; h * m],
            })
        }
        Qwen35Variant::Moe => {
            let moe_cfg = cfg.moe.as_ref().expect("moe variant requires moe config");
            let h = cfg.hidden_size as usize;
            let ne = moe_cfg.num_experts as usize;
            let m_moe = moe_cfg.moe_intermediate_size as usize;
            let m_sh = moe_cfg.shared_expert_intermediate_size as usize;
            Qwen35FfnWeights::Moe(MoeFfnWeights {
                router: vec![0.0f32; ne * h],
                expert_gate: vec![0.0f32; ne * m_moe * h],
                expert_up: vec![0.0f32; ne * m_moe * h],
                expert_down: vec![0.0f32; ne * h * m_moe],
                shared_gate_logit: vec![0.0f32; h],
                shared_gate: vec![0.0f32; m_sh * h],
                shared_up: vec![0.0f32; m_sh * h],
                shared_down: vec![0.0f32; h * m_sh],
            })
        }
    }
}

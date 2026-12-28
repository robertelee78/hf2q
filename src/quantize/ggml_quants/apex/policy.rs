//! `ApexPolicy` — pure-Rust port of `mudler/apex-quant`'s per-tier
//! tensor-type-file rules, dispatched through the same
//! `QuantPolicy::target_for(TensorRef) -> Result<GgmlType, _>`
//! contract as `StandardPolicy`.
//!
//! Per ADR-033 §"Plan" / Pa. Vendored mudler reference:
//! `/opt/hf2q/vendor/apex-quant/` @ pinned SHA
//! `63c5048b7dc9ff230f2397d7bc445ca28894b769`.
//!
//! Resolution order (per ADR Decision §3 + §9):
//!
//! 1. **Vision/audio gate** — handled UPSTREAM at the convert
//!    dispatcher (`is_vision_tensor_pattern` / `is_audio_tensor_pattern`
//!    in `src/quantize/ggml_quants/vision.rs`). `ApexPolicy::target_for`
//!    is **not called** for those tensors; modality-side weights emit
//!    F16 outside the policy.
//!
//! 2. **Fingerprint match** (Decision §9) — performed UPSTREAM by the
//!    Apex driver against `data/apex-references/manifest.json`. If a
//!    per-model override matched, `target_for` is bypassed for that
//!    tensor in favor of the vendored config's verbatim assignment.
//!    `ApexPolicy::target_for` is the **algorithmic-generator path**
//!    only. (Per-model override dispatch lives in P4a's CLI driver,
//!    not in this file — Pa is rules + classifier scaffolding only.)
//!
//! 3. **Role classification** — `classify_moe_tensor(arch, name)`
//!    returns a `MoeTensorRole`.
//!
//! 4. **Layer-region partition** — `exp_region / shared_region /
//!    attn_region` for routed/shared/attention tensors respectively.
//!    Asymmetric: EXP/SHARED use a 5-wide edge band; ATTN uses 3-wide.
//!
//! 5. **Picker** — `tier_rules(tier)` returns the 7-tuple; we pick
//!    the slot indexed by `(role, region)`. Globals (`token_embd`,
//!    `output`) and structural tensors (`Norm`, `RouterGate`) have
//!    hard-coded picks not in the per-tier table.
//!
//! Per [[feedback-no-loop-suppression-2026-05-17]]: unsupported
//! arch / tier / dense model / missing hparam → typed `Err`. Never
//! silent F16 demotion.

use super::super::ggml_type::GgmlType;
use super::super::tensor_ref::{ArchName, TensorRef};
use super::arches::{classify_moe_tensor, is_apex_supported_arch, MoeTensorRole};
use super::error::ApexError;
use super::mudler_config::MudlerConfig;
use super::rules::{
    attn_region, exp_region, shared_region, tier_rules, ApexTier, AttnRegion, ExpRegion,
    SharedRegion,
};

/// `ApexPolicy` — per-tier algorithmic quant-target picker for MoE
/// arches. Constructed once per `convert` invocation; consumed by the
/// per-tensor dispatch loop.
///
/// Construction validates that:
///   - `arch` is in the v1 Apex supported set
///     (`Qwen35Moe / Gemma4 / MiniMaxM2`)
///   - `n_expert > 1` (dense models error early; Apex is MoE-only
///     by design)
///   - `n_layers > 0`
///
/// Post-construction, `target_for` is infallible w.r.t. these
/// preconditions; the only runtime errors are `MissingLayerIndex` /
/// `LayerIndexOutOfRange` (dispatcher bugs).
///
/// ADR §9 per-model override: when the CLI driver's fingerprint
/// dispatch matches a manifest entry, it wraps the matched
/// `MudlerConfig` via [`ApexPolicy::with_mudler_override`]. The
/// override path lifts every `target_for` query through the vendored
/// per-tensor map and surfaces missing tensors as
/// [`ApexError::TensorNotInMudlerConfig`] — no silent fall-through to
/// the algorithmic generator (ADR §9 line 102: "the vendored config's
/// rules win over the algorithmic generator's output").
/// ADR-033 §Pi: arches for which an I-tier APEX request CAN be
/// honored when imatrix data is present.
///
/// Phase A v1: the imatrix subsystem can ingest an externally-produced
/// `.imatrix.gguf` (typically from stock `llama-imatrix`) for any of
/// the v1 Apex-supported MoE arches. The policy itself doesn't care
/// where the imatrix came from; it only needs to know that the
/// per-tensor dispatch surface (P4b's imatrix-aware quantizer wiring)
/// can consume the data for this arch.
///
/// `Llama3` and `MiniMaxM2` are convert-only arches (no hf2q inference
/// support); the in-tree generation path can't run them. Operators who
/// already have an external `.imatrix.gguf` for those arches can still
/// pass it via `--imatrix <path>` — at which point this list controls
/// whether the policy LAYER accepts it. Phase A keeps these out of
/// `SUPPORTED_FOR_IMATRIX` to stay aligned with ADR-033 §Pi line 359
/// ("Pi only runs against arches with hf2q inference support").
pub const SUPPORTED_FOR_IMATRIX: &[&str] = &["qwen3moe", "qwen35moe", "gemma4"];

#[derive(Debug, Clone, Copy)]
pub struct ApexPolicy {
    /// The selected Apex tier.
    pub tier: ApexTier,
    /// Source model's `config.json::num_hidden_layers` (auto-detected
    /// at convert time; no env-var override per ADR §"Per-model APEX
    /// config override").
    pub n_layers: u32,
    /// Source model's `config.json::num_experts` (Qwen35Moe naming) /
    /// `num_local_experts` (Mixtral naming) / equivalent per-arch
    /// field. Used at construction to gate the dense-model error;
    /// `target_for` doesn't re-check it.
    pub n_expert: u32,
    /// Arch for tensor classification.
    pub arch: ArchName,
    /// ADR §9 per-model override. When `Some`, `target_for` consults
    /// the vendored per-tensor map first; algorithmic generator is
    /// bypassed entirely. `'static` because the cache lives in the
    /// process-wide `mudler_config::cache_slot`. Defaults to `None`
    /// (algorithmic).
    pub mudler_override: Option<&'static MudlerConfig>,
}

impl ApexPolicy {
    /// Construct an `ApexPolicy`, validating preconditions up-front.
    /// Errors:
    ///   - `UnsupportedArch` if the arch isn't in the Apex v1 set.
    ///   - `DenseModelNotSupported` if `n_expert <= 1` (Apex is
    ///     MoE-only).
    ///   - `MissingHParam` if `n_layers == 0`.
    pub fn new(
        tier: ApexTier,
        arch: ArchName,
        n_layers: u32,
        n_expert: u32,
    ) -> Result<Self, ApexError> {
        if !is_apex_supported_arch(arch) {
            return Err(ApexError::unsupported_arch(arch));
        }
        if n_layers == 0 {
            return Err(ApexError::MissingHParam {
                hparam: "num_hidden_layers",
            });
        }
        if n_expert <= 1 {
            return Err(ApexError::DenseModelNotSupported {
                arch: arch.name(),
                n_expert,
            });
        }
        // ADR-033 §Pi: I-tier variants require per-row imatrix data.
        // v1's `tier_rules` maps {Quality,IQuality}, {Balanced,IBalanced},
        // {Compact,ICompact} to identical TierRules — so absent imatrix
        // data the I-tier silently produces bytes byte-identical to its
        // non-I sibling, defeating the operator's intent.
        //
        // `ApexPolicy::new` is the "no imatrix data supplied" entry
        // point and continues to reject I-tier on every arch — the
        // operator must use `new_with_imatrix` (which threads a
        // `LoadedImatrix` from `--imatrix <file>`) to request an I-tier.
        // Phase A's `SUPPORTED_FOR_IMATRIX` lists arches that can be
        // RUN against a pre-computed imatrix (i.e. arches the policy
        // knows how to dispatch tensors for — same set as the v1 Apex
        // supported MoE arches). Phase B will widen this set further
        // when in-tree generation lands.
        if tier.requires_imatrix() {
            return Err(ApexError::ImatrixRequiresInference {
                tier: tier.cli_name(),
                arch: arch.name(),
                supported_for_imatrix: SUPPORTED_FOR_IMATRIX,
            });
        }
        Ok(Self {
            tier,
            n_layers,
            n_expert,
            arch,
            mudler_override: None,
        })
    }

    /// Construct an `ApexPolicy` with imatrix data attached.
    ///
    /// This entry point accepts I-tier variants because the caller has
    /// committed to a `LoadedImatrix` (typically loaded from
    /// `--imatrix <file>` in Phase A; in Phase B from in-tree
    /// generation against a calibration corpus).
    ///
    /// The pre-conditions are the same as [`ApexPolicy::new`] minus the
    /// I-tier-requires-imatrix gate. Per ADR-033 §Pi the arch MUST be in
    /// [`SUPPORTED_FOR_IMATRIX`] — even with imatrix data present,
    /// convert-only arches (Llama3, MiniMaxM2) lack the per-tensor
    /// dispatch surface the imatrix-aware quantizer needs to consume
    /// the data.
    ///
    /// Phase A note: `_imatrix_provenance` is recorded only for
    /// diagnostic logging; the per-tensor `LoadedImatrix` data itself
    /// is consumed at the quantizer layer (P4b), not here. The policy
    /// layer's only job for I-tier is the upfront "yes we can run this
    /// configuration" gate; the per-row weighting is applied during
    /// `Quantizer::quantize(..., imatrix: Option<&[f32]>)`.
    pub fn new_with_imatrix(
        tier: ApexTier,
        arch: ArchName,
        n_layers: u32,
        n_expert: u32,
    ) -> Result<Self, ApexError> {
        if !is_apex_supported_arch(arch) {
            return Err(ApexError::unsupported_arch(arch));
        }
        if n_layers == 0 {
            return Err(ApexError::MissingHParam {
                hparam: "num_hidden_layers",
            });
        }
        if n_expert <= 1 {
            return Err(ApexError::DenseModelNotSupported {
                arch: arch.name(),
                n_expert,
            });
        }
        // If the I-tier is requested but the arch isn't in the
        // imatrix-supported set, the operator's I-tier intent can't be
        // honored even with imatrix data — surface the same typed
        // error as `new`, but with the (still-accurate) supported set.
        if tier.requires_imatrix() && !SUPPORTED_FOR_IMATRIX.contains(&arch.name()) {
            return Err(ApexError::ImatrixRequiresInference {
                tier: tier.cli_name(),
                arch: arch.name(),
                supported_for_imatrix: SUPPORTED_FOR_IMATRIX,
            });
        }
        Ok(Self {
            tier,
            n_layers,
            n_expert,
            arch,
            mudler_override: None,
        })
    }

    /// Attach an ADR §9 mudler per-model override to the policy.
    ///
    /// The override wins over `target_for`'s algorithmic generator for
    /// every tensor name present in the parsed [`MudlerConfig`]; a
    /// missing tensor surfaces as
    /// [`ApexError::TensorNotInMudlerConfig`] rather than fall
    /// through. Caller (CLI driver) is responsible for logging the
    /// match for debug transparency — see ADR §9 line 104's "surprise
    /// risk" mitigation.
    pub fn with_mudler_override(mut self, mudler: &'static MudlerConfig) -> Self {
        self.mudler_override = Some(mudler);
        self
    }

    /// Decide the disk-format `GgmlType` for one tensor.
    ///
    /// Resolution order per ADR Decision §3 (vision-gate and §9
    /// fingerprint lookup are upstream of this function):
    ///   1. Classify via `classify_moe_tensor(arch, name)`.
    ///   2. For role ∈ {RoutedExpert, SharedExpert, Attention, Ssm,
    ///      Other}: compute the layer-region, index into the per-tier
    ///      7-tuple.
    ///   3. For role ∈ {TokenEmbd, Output, RouterGate, Norm}: return
    ///      the hardcoded picks (Q6_K / Q5_0 / F32).
    pub fn target_for(&self, tensor: &TensorRef) -> Result<GgmlType, ApexError> {
        // ADR §9 per-model override: if the CLI driver attached a
        // mudler config, IT IS authoritative (line 102). We do NOT
        // fall through to the algorithmic generator on a tensor miss
        // — `mudler_config::MudlerConfig::target_for` surfaces a
        // typed `TensorNotInMudlerConfig` so the no-silent-fallback
        // rule holds.
        //
        // Exception: structural tensors that mudler's files do NOT
        // enumerate (norms, token_embd, output, router gate). For
        // those, the algorithmic generator's hardcoded picks (F32 /
        // Q6_K / Q5_0) apply — they're not part of mudler's per-tier
        // surface by design (mudler's `generate_config.sh` only emits
        // the routed/shared/attn/ssm lines). To keep the override
        // strict on the tensors mudler DOES enumerate (and silent on
        // the ones it doesn't), we apply override-first for the
        // four MoE roles below; the structural arms below fall
        // through to the algorithmic hardcodes.
        if let Some(mudler) = self.mudler_override {
            if mudler.contains_match(tensor.name) {
                return mudler.target_for(tensor.name);
            }
            // Structural tensors mudler doesn't enumerate: token_embd,
            // output, output_norm, blk.N.{attn,ffn}_norm, router gate
            // (ffn_gate_inp). Fall through to the algorithmic
            // hardcodes below — this preserves the override's
            // strictness on the enumerated tensors (per-layer attn /
            // exps / shexp / ssm) while letting the small structural
            // set use stock `llama-quantize`'s defaults, exactly
            // mirroring its `--tensor-type-file` semantics.
            let role = classify_moe_tensor(self.arch, tensor.name);
            match role {
                MoeTensorRole::TokenEmbd
                | MoeTensorRole::Output
                | MoeTensorRole::RouterGate
                | MoeTensorRole::Norm => {
                    // OK — fall through to algorithmic below.
                }
                MoeTensorRole::RoutedExpert
                | MoeTensorRole::SharedExpert
                | MoeTensorRole::Attention
                | MoeTensorRole::Ssm
                | MoeTensorRole::Other => {
                    // Mudler's surface SHOULD enumerate these. Missing
                    // entry → typed error per the strict-override rule.
                    return Err(ApexError::TensorNotInMudlerConfig {
                        source_path: mudler.source_path.to_string(),
                        tensor_name: tensor.name.to_string(),
                    });
                }
            }
        }

        let role = classify_moe_tensor(self.arch, tensor.name);

        // Per-tier rule table for `RoutedExpert / SharedExpert / Attention / Ssm`.
        let rules = tier_rules(self.tier);

        match role {
            // --- Global / structural tensors (no layer index needed) ---
            // Mudler convention: token_embd and output stay at Q6_K
            // (implicit — stock llama-quantize's default for these
            // when no `--token-embedding-type` / `--output-tensor-type`
            // override is given is Q6_K). We mirror that explicitly
            // so `target_for`'s contract stays "policy chooses
            // everything".
            MoeTensorRole::TokenEmbd => Ok(GgmlType::Q6_K),
            MoeTensorRole::Output => Ok(GgmlType::Q6_K),
            // Router gate is a small per-token expert selector. Mudler
            // doesn't list it in `generate_config.sh`, so stock
            // llama-quantize's default fires — preserved at Q5_0
            // (small, perf-critical).
            MoeTensorRole::RouterGate => Ok(GgmlType::Q5_0),
            // Norms are never quantized. F32 always.
            MoeTensorRole::Norm => Ok(GgmlType::F32),

            // --- Per-block tensors (layer-indexed) ---
            MoeTensorRole::RoutedExpert => {
                let layer = self.require_layer_index(tensor)?;
                Ok(match exp_region(layer, self.n_layers) {
                    ExpRegion::Edge => rules.edge_exp,
                    ExpRegion::Near => rules.near_exp,
                    ExpRegion::Mid => rules.mid_exp,
                })
            }
            MoeTensorRole::SharedExpert => {
                let layer = self.require_layer_index(tensor)?;
                Ok(match shared_region(layer, self.n_layers) {
                    SharedRegion::Edge => rules.edge_shared,
                    SharedRegion::Mid => rules.mid_shared,
                })
            }
            MoeTensorRole::Attention => {
                let layer = self.require_layer_index(tensor)?;
                Ok(match attn_region(layer, self.n_layers) {
                    AttnRegion::Edge => rules.edge_attn,
                    AttnRegion::Mid => rules.mid_attn,
                })
            }
            MoeTensorRole::Ssm => {
                // SSM tensors pair with attention's `attn_type` per
                // `generate_config.sh:189-192`.
                let layer = self.require_layer_index(tensor)?;
                Ok(match attn_region(layer, self.n_layers) {
                    AttnRegion::Edge => rules.edge_attn,
                    AttnRegion::Mid => rules.mid_attn,
                })
            }
            MoeTensorRole::Other => {
                // Catch-all: route to attention-region quant for the
                // active layer. Mudler's bash doesn't enumerate
                // "everything else"; this is hf2q's choice to keep
                // the policy total (no silent escape).
                //
                // For a global "Other" tensor (no layer_index — e.g.
                // a future un-classified global) we fall back to
                // mid_attn since we have no layer to index.
                let region = match tensor.layer_index {
                    Some(l) => attn_region(l, self.n_layers),
                    None => AttnRegion::Mid,
                };
                Ok(match region {
                    AttnRegion::Edge => rules.edge_attn,
                    AttnRegion::Mid => rules.mid_attn,
                })
            }
        }
    }

    /// Helper: require a layer index for per-block tensors. The
    /// convert dispatcher is responsible for parsing `blk.<i>.` and
    /// setting `TensorRef::layer_index`; this errors if it forgot.
    fn require_layer_index(&self, tensor: &TensorRef) -> Result<usize, ApexError> {
        let layer = tensor
            .layer_index
            .ok_or_else(|| ApexError::MissingLayerIndex {
                name: tensor.name.to_string(),
            })?;
        if (layer as u64) >= (self.n_layers as u64) {
            return Err(ApexError::LayerIndexOutOfRange {
                name: tensor.name.to_string(),
                layer_index: layer,
                n_layers: self.n_layers,
            });
        }
        Ok(layer)
    }
}

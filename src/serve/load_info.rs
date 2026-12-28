//! Unified per-load metadata snapshot — the type-and-helper foundation for
//! the load-UX uniformity migration described in
//! `docs/research/model_load_ux_uniformity_2026-05-01.md` and accepted by
//! ADR-018.
//!
//! # Scope (commit C1)
//!
//! C1 of the migration introduces the type definitions and the two
//! GGUF-derivation helpers (`infer_quant_label`, `compute_bpw`) and
//! relocates the previously-duplicated `infer_quant_type_from_gguf`
//! body out of `serve::api::engine` and `serve::api::engine_qwen35` into
//! the single home here.
//!
//! C1 deliberately stops short of:
//!   * the `LoadInfoBuilder` trait + per-variant impls (C2),
//!   * `print_banner` / `emit_tracing` (C2),
//!   * any wiring of the new types into call sites (C3 / C4),
//!   * `/v1/models` propagation (C5).
//!
//! Visible behaviour delta in C1: zero.  This file is library code that no
//! production call site invokes yet — `infer_quant_label` IS already wired
//! (it replaces the two byte-identical legacy bodies), but its behaviour is
//! provably identical to what shipped before, so user-visible output is
//! unchanged.
//!
//! # Why a snapshot type, not borrowed state
//!
//! `LoadInfo` is constructed by each `*LoadedModel::load` *after* the
//! underlying load succeeds.  It owns no live model state (no buffers, no
//! tokenizer, no weights) — it is a snapshot of the relevant facts at
//! load-completion time.  This makes it cheap to clone into tracing
//! fields, the SERVE-mode banner, and `/v1/models` without leaking model
//! lifetimes into request handlers.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::core::provenance::Provenance;

const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

// ---------------------------------------------------------------------------
// Origin enums — uniform across arches
// ---------------------------------------------------------------------------

/// Origin of the chat template string actually in effect for a load.
///
/// Live origins plus an explicit `None` for pre-Wedge-3 GGUFs that lack the
/// key and haven't been routed through a fallback yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatTemplateSource {
    /// Lifted verbatim from the GGUF metadata key
    /// `tokenizer.chat_template`.
    GgufEmbedded,
    /// Operator override via `--chat-template` (CLI generate flag).
    CliOverride,
    /// Hard-coded fallback (e.g. `GEMMA4`).  The named string identifies
    /// *which* fallback is in effect so the banner can name it without
    /// reaching back into `crate::serve::*` constants.
    HardcodedFallback {
        /// Stable identifier for the fallback in effect.  `&'static str`
        /// because every fallback is a compile-time constant.
        name: &'static str,
    },
    /// Architecture-owned encoder that implements the upstream prompt
    /// protocol directly instead of interpreting a Jinja template.
    NativeEncoding {
        /// Stable protocol/encoder identifier shown in the load banner.
        name: &'static str,
    },
    /// Empty / not yet rendered.  Pre-Wedge-3 Qwen35 GGUFs lacked
    /// `tokenizer.chat_template`; the engine emits a `tracing::warn!` at
    /// load and substitutes a hard-coded fallback.  `None` documents the
    /// raw absence; once the fallback is selected the variant flips to
    /// `HardcodedFallback`.
    None,
}

/// Source of the active tokenizer.
///
/// `HfTokenizerJson` is the path Gemma takes today (a `tokenizer.json`
/// loaded via `tokenizers::Tokenizer::from_file`), and `GgufEmbedded` is
/// the path Qwen3.5/3.6 takes (`build_tokenizer_from_gguf` mirroring
/// `llama-vocab.cpp:2197-2253` to avoid the apex-GGUF OOB-token bug
/// documented at engine_qwen35.rs:148-178).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerSource {
    /// `tokenizers::Tokenizer::from_file(<path>)`.
    HfTokenizerJson {
        /// Filesystem path to the `tokenizer.json` actually loaded.
        path: PathBuf,
    },
    /// `build_tokenizer_from_gguf` — reads `tokenizer.ggml.tokens`,
    /// `tokenizer.ggml.merges`, and per-token type metadata directly from
    /// the GGUF KV section.
    GgufEmbedded,
}

// ---------------------------------------------------------------------------
// Architecture facts
// ---------------------------------------------------------------------------

/// Mixture-of-Experts shape, when applicable.  `None` (the wrapping
/// `Option<MoeShape>` on `LoadInfo`) for dense models.
///
/// `n_experts_per_tok` is the routed-experts count actually firing per
/// token — for MoE+shared-expert architectures this is `top_k`, NOT
/// `top_k + 1`.  The shared expert is implicit in this banner field;
/// surfacing it explicitly is a future enhancement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeShape {
    /// Total expert count in the layer (`{arch}.expert_count`).
    pub n_experts: u32,
    /// Routed experts per token (`{arch}.expert_used_count`).
    pub n_experts_per_tok: u32,
}

/// Vision-projector pairing — `None` if no mmproj is loaded.
///
/// The runtime-computed identity is the unchanged file SHA-256 for a single
/// GGUF, or the domain-separated ordered whole-set content fingerprint for an
/// unverified-local split projector. It is not source/receipt authority.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionProjector {
    /// Filesystem path to the projector GGUF.
    pub mmproj_path: PathBuf,
    /// Runtime content SHA-256 (file or domain-separated local set), never
    /// substituted for a legacy file-authenticated projector binding.
    pub mmproj_sha256: Option<String>,
}

/// One-of-many fact: which forward-pass family this model dispatches to.
///
/// This is *not* the GGUF `general.architecture` string — that is a
/// finer-grained name (e.g. `qwen35moe`).  `ArchFamily` is the dispatch
/// bucket, used by both the banner (display) and any future code path
/// that needs to dispatch on family without re-parsing the arch string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchFamily {
    /// Gemma4 / gemma4-shaped (sliding-window hybrid + global; MoE
    /// optional).
    Gemma4,
    /// Qwen3.5 / Qwen3.6 (DeltaNet linear-attn + periodic full-attn,
    /// dense or MoE).
    Qwen35,
    /// Qwen3-VL **text** LM (plain dense GQA + per-head Q/K RMSNorm +
    /// 3D-mRoPE + DeepStack-residual injection). The vision side is a
    /// separate ViT (Wedge-4c) that produces image-token embeddings the
    /// text LM consumes. ADR-005 Wedge-4 / iter-228a.
    Qwen3VlText,
    /// DeepSeek-V4-Flash verifier with compressed/indexed sparse attention.
    Deepseek4,
    /// Experimental text-only Flash-1017.
    Deepseek41,
    /// Reserved — Llama4 (placeholder; the dispatcher errors at the
    /// `LoadedModel::load` arch peek today).
    Llama4Reserved,
}

impl ArchFamily {
    /// Stable lowercase string form, suitable for banner output and
    /// `tracing::info!` field values.
    pub fn as_str(&self) -> &'static str {
        match self {
            ArchFamily::Gemma4 => "gemma4",
            ArchFamily::Qwen35 => "qwen35",
            ArchFamily::Qwen3VlText => "qwen3vl-text",
            ArchFamily::Deepseek4 => "deepseek4",
            ArchFamily::Deepseek41 => "deepseek41",
            ArchFamily::Llama4Reserved => "llama4",
        }
    }

    /// `true` iff this architecture supports a separate mmproj GGUF for
    /// vision (so the banner should distinguish "mmproj-required (none
    /// loaded)" from "n/a (text-only arch)").  Gemma4 ships as
    /// text+mmproj pairs; Qwen3-VL text LM has a companion ViT. Qwen35 is a
    /// mixed registry family, so its serve banner is upgraded from the loaded
    /// projector rather than inferring a requirement for every checkpoint.
    pub fn supports_mmproj(&self) -> bool {
        matches!(self, ArchFamily::Gemma4)
    }
}

// ---------------------------------------------------------------------------
// LoadInfo — the snapshot
// ---------------------------------------------------------------------------

/// Unified per-load metadata snapshot.
///
/// All facts about a successful load that the unified banner, structured
/// tracing, and (eventually) the OpenAI-compatible `/v1/models` response
/// need.
///
/// Fields are grouped (and ordered) the same way the on-screen banner
/// renders them — Identity, Hardware, Architecture, Quantization,
/// Tokenizer, Provenance, Vision, Wall-clock — so a `Debug`-formatted
/// dump is readable as-is.
///
/// Field count and shape match the design doc spec at
/// `docs/research/model_load_ux_uniformity_2026-05-01.md` §5.1.
#[derive(Debug, Clone)]
pub struct LoadInfo {
    // ---------- Identity ----------
    /// `general.name` if present, else the file stem of `model_path`.
    /// Same shape as today's `LoadedModel::model_id()`.
    pub model_id: String,
    /// Raw GGUF `general.architecture` value (e.g. `"gemma4"`,
    /// `"qwen35"`, `"qwen35moe"`).
    pub arch_str: String,
    /// Coarse dispatch bucket — see [`ArchFamily`].
    pub arch_family: ArchFamily,
    /// Stable operator-facing GGUF path. Retained structural activation may
    /// open the same inode through `/dev/fd/N` without exposing that alias.
    pub model_path: PathBuf,
    /// On-disk GGUF size in bytes, as reported by
    /// `std::fs::metadata(...).len()`.
    pub on_disk_bytes: u64,

    // ---------- Hardware / backend ----------
    /// `gpu.gpu_name()` — e.g. `"Apple M5 Max"` *before* `short_chip_label`
    /// strips the vendor prefix.
    pub backend_chip: String,
    /// Backend label — `"mlx-native"` today.  `&'static str` because the
    /// only legal value is compile-time fixed per ADR-008.
    pub backend: &'static str,

    // ---------- Architecture facts ----------
    /// Number of transformer layers actually resident.
    pub n_layers: u32,
    /// Hidden / model dimension.
    pub hidden_size: u32,
    /// Tokenizer vocabulary size.
    pub vocab_size: u32,
    /// Multi-head attention head count.
    pub n_attention_heads: u32,
    /// KV-head count — equals `n_attention_heads` for vanilla MHA, less
    /// for GQA.
    pub n_key_value_heads: u32,
    /// Per-head dimension.  Qwen3.5 stores it explicitly; Gemma4 derives
    /// it from `hidden_size / n_attention_heads`.
    pub head_dim: u32,
    /// Sliding-window size in tokens — `None` for full-attention-only
    /// models.  Gemma4 sets this; Qwen35 leaves it `None` and surfaces
    /// `full_attention_interval` instead.
    pub sliding_window: Option<u32>,
    /// Qwen35-specific: full-attention layer period (one full-attn layer
    /// every `n` layers).  `None` for arches without this concept.
    pub full_attention_interval: Option<u32>,
    /// Maximum context length declared by the GGUF
    /// (`{arch}.context_length`).
    pub max_context_length: Option<u32>,
    /// MoE shape if the model is MoE; `None` for dense.
    pub moe: Option<MoeShape>,

    // ---------- Quantization ----------
    /// Dominant non-fp tensor type (e.g. `"Q4_K"`, `"Q6_K"`) — produced
    /// by [`infer_quant_label`].  `None` for pure-fp models.
    pub quant_label: Option<String>,
    /// Bits-per-weight, parameter-weighted average across non-fp tensors
    /// — produced by [`compute_bpw`].  `None` if there are no non-fp
    /// tensors or if computation was skipped.
    pub quant_bpw: Option<f32>,

    // ---------- Tokenizer / chat template ----------
    /// Where the active tokenizer came from.
    pub tokenizer_source: TokenizerSource,
    /// Every token id treated as end-of-sequence by the engine.  Always
    /// non-empty in practice (at least `tokenizer.ggml.eos_token_id`).
    pub eos_token_ids: Vec<u32>,
    /// BOS token if the GGUF declared one
    /// (`tokenizer.ggml.bos_token_id`); `None` for tokenizers that don't.
    pub bos_token_id: Option<u32>,
    /// Where the chat template in effect came from.
    pub chat_template_source: ChatTemplateSource,

    // ---------- Provenance (ADR-017 §F4) ----------
    /// Mirrors `LoadedModel::provenance()`.  Populated for both arches
    /// in commit C2 below (today only Gemma populates a non-`External`
    /// value).
    pub provenance: Provenance,

    // ---------- Vision / multimodal ----------
    /// `Some` only if the operator passed `--mmproj` *and* the load path
    /// supports it for this arch.  Today: Gemma yes, Qwen35 no (vision
    /// path returns 501 — engine.rs:2192+).
    pub vision_projector: Option<VisionProjector>,

    // ---------- Wall-clock / memory ----------
    /// Wall-clock time spent in `*LoadedModel::load`, GPU-init through
    /// weights-resident.
    pub load_wall_clock: Duration,
    /// Best-effort post-load resident bytes for weights (ADR-017's
    /// `resident_bytes_weights`).  `None` if not measured (Qwen35 today).
    pub resident_weight_bytes: Option<u64>,
    /// KV-cache memory budget for the engine, derived from
    /// `EngineConfig` in SERVE mode and from `args.max_tokens` in CLI
    /// mode.  `None` for the CLI Gemma path (which lazily allocates
    /// per-prefill — current behaviour).
    pub kv_cache_budget_bytes: Option<u64>,

    // ---------- KV-persist / spill (ADR-017) ----------
    /// `true` iff the engine will bind a KV-spill hook for this load
    /// (i.e. `--kv-persist=PATH` is set AND a per-family factory matched).
    /// Always `false` for Qwen35 today — see ADR-017 Phase B-hybrid
    /// fence.
    pub kv_spill_active: bool,

    /// ADR-027 Phase B iter-17 — `true` iff this load will allocate
    /// TQ-active full-attn KV buffers (sourced from `HF2Q_TQ_KV` env
    /// at engine load via `is_tq_active_mode()`). When `true`, every
    /// per-prefill cache allocates ONLY the TQ-encoded buffers
    /// (`k_packed`/`k_norms`/`v_packed`/`v_norms` per full-attn slot);
    /// the F32 K/V backing is DROPPED at alloc time per iter-34
    /// (sub-iter 23c-β.5) for the **3.94× per-slot KV memory savings**
    /// vs the F32-only baseline. The decode SDPA dispatch routes
    /// through `flash_attn_vec_tq_hb`; the prefill resume SDPA dequants
    /// slot.tq → temp F32 (unrotated) and dispatches the same dense
    /// resume kernel via `apply_flash_attn_prefill_seq_major_resume_via_tq_cache`
    /// (iter-33). iter-16 validated coherence on real qwen36
    /// 35B-A3B-APEX-Q5_K_M (output BYTE-IDENTICAL to F32 baseline at
    /// ~128 tok/s); iter-43 extended byte-identity to 32K context.
    ///
    /// Currently surfaced only for `Qwen35` family; Gemma's TQ-on
    /// state is reflected in `kv_spill_active` via the
    /// `tq_packed_descriptor` engine binding (different mechanism;
    /// future iter may unify).
    pub tq_kv_active: bool,

    /// Exact token-linear physical KV cost for the active architecture path.
    ///
    /// When `Some(n)`, [`Self::kv_bytes_per_token`] returns `n` verbatim
    /// instead of the flattened `n_layers × n_kv_heads × head_dim × 4 × 2`
    /// fallback. Fixed recurrent state and sliding-window rings are allocated
    /// with the slot scaffold; this value covers only cursor-visible storage
    /// that grows with the request's logical context.
    pub kv_bytes_per_token_override: Option<u64>,

    /// Physical KV bytes committed for each slot when its family scaffold is
    /// provisioned, independent of logical context length. This includes
    /// Gemma sliding rings and Qwen DeltaNet recurrent/conv state.
    pub kv_fixed_bytes_per_slot_override: Option<u64>,

    /// Gemma 4 warm live-resume attention kernel resolved at model load
    /// (`HF2Q_GEMMA_WARM_TILED_ATTENTION`, ADR-063): `VecHybrid` or `TiledF16`.
    /// `None` for every other family. Published as
    /// `active_controls.gemma_warm_attention_kernel` in `/hf2q/v1/runtime`.
    pub gemma_warm_attention_kernel: Option<&'static str>,

    /// Default-on routes resolved at model load, each with its source
    /// (`default`, `env`, `fallback`): the Gemma 4 and DeepSeek-V4
    /// release-gate routes (ADR-063 Q4). Empty for every other family.
    /// Shown in the load banner as `routes = …` and published as
    /// `active_controls.default_routes` in `/hf2q/v1/runtime`.
    pub default_routes: Vec<crate::inference::models::route_default::RouteAudit>,
}

impl LoadInfo {
    /// Token-linear physical KV bytes retained by this loaded model.
    ///
    /// The formula mirrors [`estimate_kv_tokens`] (used for the load
    /// banner), generalised to the production
    /// legacy F32 K+V shape so the engine seam can
    /// compute `kv_bytes_needed = (prompt_tokens + max_tokens) *
    /// kv_bytes_per_token()` at admit time without needing per-arch
    /// model state.
    ///
    /// Per-token cost (bytes):
    ///
    /// ```text
    /// n_layers × n_kv_heads × head_dim × dtype_bytes × 2  (K and V)
    /// ```
    ///
    /// where `dtype_bytes = 4` (F32). Family builders MUST set the override
    /// for hybrid, packed, recurrent, or mixed-layer cache layouts.
    ///
    /// Returns `0` when any of `n_layers`, `n_key_value_heads`, or
    /// `head_dim` is zero (the synthetic-fixture / test-loader path);
    /// callers MUST treat `0` as "do not enforce" (mirrors
    /// [`crate::serve::scheduler::AdmitRequest::kv_bytes_needed`]'s
    /// `0`-means-disabled semantics).
    ///
    /// Family-specific layout math is computed at load time and stored in
    /// [`Self::kv_bytes_per_token_override`], keeping the scheduler generic.
    pub fn kv_bytes_per_token(&self) -> u64 {
        if let Some(exact) = self.kv_bytes_per_token_override {
            return exact;
        }
        let n_layers = u64::from(self.n_layers);
        let n_kv = u64::from(self.n_key_value_heads);
        let hd = u64::from(self.head_dim);
        if n_layers == 0 || n_kv == 0 || hd == 0 {
            return 0;
        }
        // F32 (4 bytes) × 2 (K and V) — conservative upper bound.
        n_layers
            .saturating_mul(n_kv)
            .saturating_mul(hd)
            .saturating_mul(4)
            .saturating_mul(2)
    }

    /// Fixed physical KV floor already resident for every provisioned slot.
    pub fn kv_fixed_bytes_per_slot(&self) -> u64 {
        self.kv_fixed_bytes_per_slot_override.unwrap_or(0)
    }

    /// **ADR-040 §3.5 iter-A5b** — compute the KV byte cost a request
    /// of `(prompt_tokens + max_tokens)` tokens would put on a single
    /// physical KV slot. Returns `0` when [`Self::kv_bytes_per_token`]
    /// is `0` (synthetic loader / missing arch facts) — caller treats
    /// `0` as "do not enforce" per the scheduler's
    /// `kv_bytes_needed: 0` opt-out contract.
    ///
    /// Saturating-arithmetic throughout — a u32×u32 multiply that
    /// overflows surfaces as `u64::MAX`, which the per-slot budget
    /// check trivially rejects (the operator-actionable failure mode
    /// — caller is asking for absurd seq_len).
    pub fn kv_bytes_for_request(&self, prompt_tokens: u32, max_tokens: u32) -> u64 {
        let per_token = self.kv_bytes_per_token();
        if per_token == 0 {
            return 0;
        }
        let total_tokens = u64::from(prompt_tokens).saturating_add(u64::from(max_tokens));
        total_tokens.saturating_mul(per_token)
    }
}

/// Token-linear physical KV bytes for Gemma 4's active slot-aware path.
/// Sliding layers are fixed-size rings; only full-attention rows grow with
/// logical context. The formula mirrors the selected cache allocator.
pub fn gemma4_slot_kv_bytes_per_token(cfg: &crate::serve::config::Gemma4Config) -> u64 {
    use crate::debug::investigation_env::INVESTIGATION_ENV;
    use crate::serve::config::LayerType;

    cfg.layer_types
        .iter()
        .enumerate()
        .filter(|(_, kind)| matches!(kind, LayerType::Full))
        .fold(0u64, |total, (layer_idx, _)| {
            let nkv = cfg.num_kv_heads_for_layer(layer_idx) as u64;
            let hd = cfg.head_dim_for_layer(layer_idx) as u64;
            let norms = (hd / 256).max(1);
            let elems = nkv.saturating_mul(hd);
            let norm_bytes = nkv.saturating_mul(norms).saturating_mul(4);
            let layer_bytes = if INVESTIGATION_ENV.use_dense {
                let dtype_bytes = if INVESTIGATION_ENV.f16_kv { 2 } else { 4 };
                elems.saturating_mul(dtype_bytes).saturating_mul(2)
            } else if INVESTIGATION_ENV.tq_codebook_bits == 0 {
                elems
                    .saturating_div(2)
                    .saturating_mul(2)
                    .saturating_add(norm_bytes.saturating_mul(2))
            } else if INVESTIGATION_ENV.hybrid_kv {
                let full_f16_v = std::env::var("HF2Q_FULL_F16_KV")
                    .ok()
                    .is_some_and(|value| matches!(value.as_str(), "1" | "true" | "on"));
                let v_bytes = if full_f16_v {
                    elems.saturating_mul(2)
                } else {
                    elems.saturating_add(norm_bytes)
                };
                let xlen_bytes = if std::env::var("HF2Q_DFLASH_XLEN_SDPA").as_deref() == Ok("1") {
                    elems.saturating_mul(4)
                } else {
                    0
                };
                elems
                    .saturating_mul(2)
                    .saturating_add(v_bytes)
                    .saturating_add(xlen_bytes)
            } else {
                elems
                    .saturating_mul(2)
                    .saturating_add(norm_bytes.saturating_mul(2))
            };
            total.saturating_add(layer_bytes)
        })
}

/// Fixed per-slot Gemma KV bytes committed at SlotAware provisioning.
pub fn gemma4_fixed_kv_bytes_per_slot(cfg: &crate::serve::config::Gemma4Config) -> u64 {
    use crate::debug::investigation_env::INVESTIGATION_ENV;
    use crate::serve::config::LayerType;

    let (live_scaffold, active_anchor) = cfg
        .layer_types
        .iter()
        .enumerate()
        .filter(|(_, kind)| matches!(kind, LayerType::Sliding))
        .fold((0u64, 0u64), |(total, anchor), (layer_idx, _)| {
            let nkv = cfg.num_kv_heads_for_layer(layer_idx) as u64;
            let hd = cfg.head_dim_for_layer(layer_idx) as u64;
            let norms = (hd / 256).max(1);
            let elems = nkv.saturating_mul(hd);
            let norm_bytes = nkv.saturating_mul(norms).saturating_mul(4);
            // The HB scaffold is mandatory even when another path is active.
            let mut per_position = elems
                .saturating_mul(2)
                .saturating_add(norm_bytes.saturating_mul(2));
            let mut active_per_position = 0u64;
            if INVESTIGATION_ENV.hybrid_kv {
                let full_f16_v = std::env::var("HF2Q_FULL_F16_KV")
                    .ok()
                    .is_some_and(|value| matches!(value.as_str(), "1" | "true" | "on"));
                active_per_position = active_per_position
                    .saturating_add(elems.saturating_mul(2))
                    .saturating_add(if full_f16_v {
                        elems.saturating_mul(2)
                    } else {
                        elems.saturating_add(norm_bytes)
                    });
                if std::env::var("HF2Q_DFLASH_XLEN_SDPA").as_deref() == Ok("1") {
                    active_per_position =
                        active_per_position.saturating_add(elems.saturating_mul(4));
                }
            }
            if INVESTIGATION_ENV.use_dense {
                let dtype_bytes = if INVESTIGATION_ENV.f16_kv { 2 } else { 4 };
                active_per_position = active_per_position
                    .saturating_add(elems.saturating_mul(dtype_bytes).saturating_mul(2));
            }
            if INVESTIGATION_ENV.tq_codebook_bits == 0 {
                active_per_position = active_per_position
                    .saturating_add(elems)
                    .saturating_add(norm_bytes.saturating_mul(2));
            }
            per_position = per_position.saturating_add(active_per_position);
            let window = cfg.sliding_window as u64;
            (
                total.saturating_add(per_position.saturating_mul(window)),
                anchor.saturating_add(active_per_position.saturating_mul(window)),
            )
        });

    // A live slot owns the mandatory HB ring plus the selected active ring.
    // Prompt-boundary replacement constructs the new active-ring anchor before
    // dropping the old one, so admission must cover two anchors transiently.
    round_up_bytes(
        live_scaffold.saturating_add(active_anchor.saturating_mul(2)),
        16 * 1024 * 1024,
    )
}

/// Token-linear physical KV bytes for Qwen3.5/3.6.
/// Gated-DeltaNet state is fixed-size; full-attention (and optional MTP)
/// cache rows are the only context-linear storage.
pub fn qwen35_slot_kv_bytes_per_token(
    cfg: &crate::inference::models::qwen35::Qwen35Config,
    tq_kv_active: bool,
) -> u64 {
    use crate::inference::models::qwen35::Qwen35LayerKind;
    let full_layers = cfg
        .layer_types
        .iter()
        .filter(|kind| matches!(kind, Qwen35LayerKind::FullAttention))
        .count() as u64
        + u64::from(cfg.mtp_num_hidden_layers > 0);
    let nkv = u64::from(cfg.num_key_value_heads);
    let hd = u64::from(cfg.head_dim);
    let per_layer = if tq_kv_active {
        let norms = (hd / 256).max(1);
        nkv.saturating_mul(hd)
            .saturating_add(nkv.saturating_mul(norms).saturating_mul(4))
            .saturating_mul(2)
    } else {
        nkv.saturating_mul(hd).saturating_mul(4).saturating_mul(2)
    };
    full_layers.saturating_mul(per_layer)
}

/// Fixed per-slot Qwen DeltaNet state committed at cache construction.
pub fn qwen35_fixed_kv_bytes_per_slot(cfg: &crate::inference::models::qwen35::Qwen35Config) -> u64 {
    use crate::inference::models::qwen35::Qwen35LayerKind;
    let linear_layers = cfg
        .layer_types
        .iter()
        .filter(|kind| matches!(kind, Qwen35LayerKind::LinearAttention))
        .count() as u64;
    let conv_channels = u64::from(
        2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim,
    );
    let conv = conv_channels
        .saturating_mul(u64::from(
            cfg.linear_conv_kernel_dim.saturating_sub(1).max(1),
        ))
        .saturating_mul(4)
        .saturating_mul(2);
    let recurrent = u64::from(cfg.linear_key_head_dim)
        .saturating_mul(u64::from(cfg.linear_value_head_dim))
        .saturating_mul(u64::from(cfg.linear_num_value_heads))
        .saturating_mul(4)
        .saturating_mul(2);
    let live_scaffold = linear_layers.saturating_mul(conv.saturating_add(recurrent));
    // Each prompt anchor owns one copy of the current (not scratch) conv and
    // recurrent state. Anchor replacement briefly retains old + new, which is
    // exactly another full live-scaffold equivalent. Round to a 16 MiB page /
    // metadata boundary; the canonical Qwen3.6 artifact becomes 256 MiB.
    round_up_bytes(live_scaffold.saturating_mul(2), 16 * 1024 * 1024)
}

/// Fixed DeepSeek-V4 window/compressor state plus the compact recovery anchor.
pub fn deepseek4_fixed_kv_bytes_per_slot(
    cfg: &crate::inference::models::deepseek4::Deepseek4Config,
    linear_bytes_per_token: u64,
) -> u64 {
    use crate::inference::models::deepseek4::cache::Deepseek4CachePlan;

    let context = cfg.sliding_window.max(1) as usize;
    let live_plan = match Deepseek4CachePlan::for_context(cfg, context) {
        Ok(plan) => plan,
        Err(_) => return 0,
    };
    let context_linear = (context as u64).saturating_mul(linear_bytes_per_token);
    let live_fixed = live_plan.resident_bytes.saturating_sub(context_linear);
    // The recovery snapshot duplicates exactly the circular window and
    // compressor state represented by `live_fixed`.
    round_up_bytes(live_fixed.saturating_mul(2), 16 * 1024 * 1024)
}

fn round_up_bytes(value: u64, quantum: u64) -> u64 {
    if value == 0 || quantum == 0 {
        return value;
    }
    value
        .saturating_add(quantum.saturating_sub(1))
        .saturating_div(quantum)
        .saturating_mul(quantum)
}

/// Implemented by each loaded-model variant to produce the shared load
/// snapshot from owned model state plus the still-open GGUF metadata.
pub trait LoadInfoBuilder {
    fn build_load_info(
        &self,
        gguf: &mlx_native::gguf::GgufFile,
        load_wall_clock: std::time::Duration,
        kv_cache_budget_bytes: Option<u64>,
        kv_spill_active: bool,
    ) -> LoadInfo;
}

pub(crate) fn model_id_from_gguf(gguf: &mlx_native::gguf::GgufFile, model_path: &Path) -> String {
    gguf.metadata_string("general.name")
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            model_path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown".to_string())
        })
}

pub(crate) fn arch_str_from_gguf(gguf: &mlx_native::gguf::GgufFile) -> String {
    gguf.metadata_string("general.architecture")
        .unwrap_or("unknown")
        .to_string()
}

pub(crate) fn on_disk_bytes(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

pub(crate) fn chat_template_source(
    gguf: &mlx_native::gguf::GgufFile,
    fallback_name: Option<&'static str>,
) -> ChatTemplateSource {
    if gguf.metadata_string("tokenizer.chat_template").is_some() {
        ChatTemplateSource::GgufEmbedded
    } else if let Some(name) = fallback_name {
        ChatTemplateSource::HardcodedFallback { name }
    } else {
        ChatTemplateSource::None
    }
}

/// Estimate training-time dense KV token capacity for the banner.  This is
/// only a display hint; callers still pass the authoritative byte budget.
fn estimate_kv_tokens(info: &LoadInfo) -> Option<u64> {
    let budget = info.kv_cache_budget_bytes?;
    let per_token = u64::from(info.n_layers)
        .checked_mul(u64::from(info.n_key_value_heads))?
        .checked_mul(u64::from(info.head_dim))?
        .checked_mul(4)?;
    if per_token == 0 {
        return None;
    }
    Some(budget / per_token)
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / 1024.0 / 1024.0 / 1024.0
}

fn fmt_gib(bytes: u64) -> String {
    format!("{:.2} GiB", gib(bytes))
}

fn fmt_opt_u32(v: Option<u32>) -> String {
    v.map(|v| v.to_string())
        .unwrap_or_else(|| "none".to_string())
}

fn fmt_opt_bytes(v: Option<u64>) -> String {
    v.map(fmt_gib).unwrap_or_else(|| "none".to_string())
}

fn fmt_tokenizer_source(source: &TokenizerSource) -> String {
    match source {
        TokenizerSource::HfTokenizerJson { path } => {
            format!("hf-tokenizer-json ({})", path.display())
        }
        TokenizerSource::GgufEmbedded => "gguf-embedded (validated ID bounds)".to_string(),
    }
}

fn fmt_chat_template_source(source: &ChatTemplateSource) -> String {
    match source {
        ChatTemplateSource::GgufEmbedded => "gguf-embedded".to_string(),
        ChatTemplateSource::CliOverride => "cli-override".to_string(),
        ChatTemplateSource::HardcodedFallback { name } => format!("hardcoded-fallback ({name})"),
        ChatTemplateSource::NativeEncoding { name } => format!("native-encoding ({name})"),
        ChatTemplateSource::None => "none".to_string(),
    }
}

fn fmt_moe(moe: Option<MoeShape>) -> String {
    moe.map(|m| format!("{} experts/{} active", m.n_experts, m.n_experts_per_tok))
        .unwrap_or_else(|| "none".to_string())
}

fn fmt_quant(info: &LoadInfo) -> String {
    let label = info.quant_label.as_deref().unwrap_or("none");
    let bpw = info
        .quant_bpw
        .map(|v| format!("~{v:.2} bpw"))
        .unwrap_or_else(|| "none".to_string());
    let resident = fmt_opt_bytes(info.resident_weight_bytes);
    if label == "none" {
        format!("none dominant, {bpw}, mlx-native resident {resident}")
    } else {
        format!("{label} dominant, {bpw}, mlx-native resident {resident}")
    }
}

fn fmt_provenance(provenance: &Provenance) -> String {
    match provenance {
        Provenance::External => "external".to_string(),
        Provenance::Hf2q {
            producer_version,
            source_sha256,
            ..
        } => {
            let prefix: String = source_sha256.chars().take(4).collect();
            format!("hf2q (producer {producer_version}, source_sha {prefix}…)")
        }
    }
}

fn fmt_vision(arch: ArchFamily, vision: &Option<VisionProjector>) -> String {
    match vision {
        Some(v) => {
            let sha = v.mmproj_sha256.as_deref().unwrap_or("none");
            format!("{} (sha256 {sha})", v.mmproj_path.display())
        }
        None if arch.supports_mmproj() => {
            "mmproj-required (no mmproj loaded; pass --mmproj)".to_string()
        }
        None => "n/a (text-only arch)".to_string(),
    }
}

fn fmt_kv_budget(info: &LoadInfo) -> String {
    match info.kv_cache_budget_bytes {
        // Family overrides describe mixed fixed + token-linear layouts and
        // the serve path applies this budget across all slots. A single
        // "~N tokens" quotient would therefore be false operator telemetry.
        // The exact per-slot context and family estimator are logged by the
        // engine when SlotAware serving is configured.
        Some(bytes)
            if info.kv_bytes_per_token_override.is_some()
                || info.kv_fixed_bytes_per_slot_override.is_some() =>
        {
            format!("{} shared", fmt_gib(bytes))
        }
        Some(bytes) => match estimate_kv_tokens(info) {
            Some(tokens) => format!("{} (~{} tokens)", fmt_gib(bytes), tokens),
            None => fmt_gib(bytes),
        },
        None => "none".to_string(),
    }
}

/// Print the unified 13-line load banner.
pub fn print_banner<W: std::io::Write>(
    info: &LoadInfo,
    w: &mut W,
    tty: bool,
) -> std::io::Result<()> {
    let (d, r) = if tty { (DIM, RESET) } else { ("", "") };
    writeln!(
        w,
        "{d}hf2q load: backend = {} ({}){r}",
        info.backend,
        crate::serve::header::short_chip_label(&info.backend_chip)
    )?;
    writeln!(
        w,
        "{d}hf2q load: model = {} (arch = {}, family = {}){r}",
        info.model_id,
        info.arch_str,
        info.arch_family.as_str()
    )?;
    writeln!(
        w,
        "{d}hf2q load: source = {} ({} on disk){r}",
        info.model_path.display(),
        fmt_gib(info.on_disk_bytes)
    )?;
    writeln!(
        w,
        "{d}hf2q load: layout = {} layers, {} heads ({} kv), head_dim={}, hidden={}, vocab={}{r}",
        info.n_layers,
        info.n_attention_heads,
        info.n_key_value_heads,
        info.head_dim,
        info.hidden_size,
        info.vocab_size
    )?;
    writeln!(
        w,
        "{d}hf2q load: features = sliding_window={}, full_attn_every={}, moe={}{r}",
        fmt_opt_u32(info.sliding_window),
        fmt_opt_u32(info.full_attention_interval),
        fmt_moe(info.moe)
    )?;
    writeln!(w, "{d}hf2q load: quant = {}{r}", fmt_quant(info))?;
    writeln!(
        w,
        "{d}hf2q load: max_ctx_train = {}, kv_budget = {}{r}",
        fmt_opt_u32(info.max_context_length),
        fmt_kv_budget(info)
    )?;
    writeln!(
        w,
        "{d}hf2q load: tokenizer = {}{r}",
        fmt_tokenizer_source(&info.tokenizer_source)
    )?;
    writeln!(
        w,
        "{d}hf2q load: chat_template = {}{r}",
        fmt_chat_template_source(&info.chat_template_source)
    )?;
    writeln!(
        w,
        "{d}hf2q load: provenance = {}{r}",
        fmt_provenance(&info.provenance)
    )?;
    writeln!(
        w,
        "{d}hf2q load: vision = {}{r}",
        fmt_vision(info.arch_family, &info.vision_projector)
    )?;
    writeln!(
        w,
        "{d}hf2q load: kv_spill = {}{r}",
        if info.kv_spill_active {
            "active"
        } else {
            "inactive"
        }
    )?;
    // ADR-027 Phase B iter-17 — surface TQ-on state to operators so
    // HF2Q_TQ_KV=1 loads are visibly distinct from the F32 default at
    // load time. Format mirrors `kv_spill = {active|inactive}` for
    // grep symmetry. iter-48 (sub-iter 23e+1) extends the active
    // string with the iter-34 memory-savings ratio so operators see
    // the realized 3.94× savings at load time without having to
    // consult the ADR.
    //
    // 2026-05-23: extended to also surface Gemma 4's TQ-on state
    // (ADR-007 Path C close). On Gemma 4, TQ is the production
    // default (8-bit Lloyd-Max + D1 SRHT via `flash_attn_vec_tq_hb`
    // / `flash_attn_vec_tq`); inactive only when the operator opts
    // out via `HF2Q_USE_DENSE=1` or `HF2Q_LAYER_POLICY=dense_all`.
    // The active-string text branches on `arch_family` so the
    // Qwen35-specific "ADR-027 Phase B; 3.94×" callout doesn't leak
    // onto the Gemma 4 banner.
    let tq_kv_text: &str = if info.tq_kv_active {
        match info.arch_family {
            ArchFamily::Qwen35 => "active (8-bit Lloyd-Max + D1 SRHT, ADR-027 Phase B; F32 K/V dropped at alloc — 3.94× per-slot KV savings)",
            ArchFamily::Gemma4 => "active (8-bit Lloyd-Max + D1 SRHT, ADR-007 Path C; production default; HF2Q_USE_DENSE=1 to opt out)",
            _ => "active (8-bit Lloyd-Max + D1 SRHT)",
        }
    } else {
        "inactive"
    };
    writeln!(w, "{d}hf2q load: tq_kv = {}{r}", tq_kv_text)?;
    // Families with default-on release-gate routes (Gemma 4, DeepSeek-V4)
    // show what each resolved to and why; other families print no line.
    if !info.default_routes.is_empty() {
        writeln!(
            w,
            "{d}hf2q load: routes = {}{r}",
            crate::inference::models::route_default::audit_text(&info.default_routes)
        )?;
    }
    writeln!(
        w,
        "{d}hf2q load: ready in {:.2} s{r}",
        info.load_wall_clock.as_secs_f64()
    )?;
    w.flush()
}

/// Emit the banner facts as structured tracing events. Field names match
/// `LoadInfo` exactly so JSON logs remain grep- and diff-friendly.
pub fn emit_tracing(info: &LoadInfo) {
    tracing::info!(model_id = %info.model_id);
    tracing::info!(arch_str = %info.arch_str);
    tracing::info!(arch_family = %info.arch_family.as_str());
    tracing::info!(model_path = %info.model_path.display());
    tracing::info!(on_disk_bytes = info.on_disk_bytes);
    tracing::info!(backend_chip = %info.backend_chip, backend = info.backend);
    tracing::info!(
        n_layers = info.n_layers,
        hidden_size = info.hidden_size,
        vocab_size = info.vocab_size,
        n_attention_heads = info.n_attention_heads,
        n_key_value_heads = info.n_key_value_heads,
        head_dim = info.head_dim
    );
    tracing::info!(
        sliding_window = ?info.sliding_window,
        full_attention_interval = ?info.full_attention_interval,
        max_context_length = ?info.max_context_length,
        moe = ?info.moe
    );
    tracing::info!(quant_label = ?info.quant_label, quant_bpw = ?info.quant_bpw);
    tracing::info!(
        tokenizer_source = ?info.tokenizer_source,
        eos_token_ids = ?info.eos_token_ids,
        bos_token_id = ?info.bos_token_id,
        chat_template_source = ?info.chat_template_source
    );
    tracing::info!(provenance = ?info.provenance);
    tracing::info!(vision_projector = ?info.vision_projector);
    tracing::info!(
        load_wall_clock = ?info.load_wall_clock,
        resident_weight_bytes = ?info.resident_weight_bytes,
        kv_cache_budget_bytes = ?info.kv_cache_budget_bytes,
        kv_spill_active = info.kv_spill_active
    );
}

// ---------------------------------------------------------------------------
// Helpers — derivation from an open GGUF
// ---------------------------------------------------------------------------

/// Exact GGUF quantization profile, falling back to the dominant non-fp
/// tensor-type label for legacy or custom artifacts.
///
/// Standard mixed profiles such as Q5_K_M cannot be inferred from one tensor:
/// a Q5_K_M artifact intentionally contains Q5_K and Q6_K tensors. Prefer its
/// authoritative `general.file_type` identity. Builds a histogram only when
/// that metadata is absent or outside the runtime pool's supported profile
/// set, preserving observability for legacy and custom artifacts.
///
/// Returns `None` for pure-fp GGUFs (every tensor is `F32`, `F16`, or `BF16`) and
/// for empty GGUFs.
///
/// # Why this lives here
///
/// Two byte-identical copies of this 27-LOC body shipped in
/// `engine.rs:3148-3174` and `engine_qwen35.rs:246-272` prior to C1.  The
/// design doc §5.7 promotes both call sites to this single home so that
/// future arches (Llama4 reserved) inherit it for free, and so the
/// histogram algorithm can grow atomically (e.g. to surface BPW alongside
/// the label) without re-syncing two private copies.
pub fn infer_quant_label(gguf: &mlx_native::gguf::GgufFile) -> Option<String> {
    if let Some(profile) =
        gguf.metadata_string(crate::quantize::ggml_quants::DEEPSEEK4_AGENTIC_Q2_METADATA_KEY)
    {
        return Some(profile.to_string());
    }
    if let Some(profile) = gguf
        .metadata_u32("general.file_type")
        .and_then(crate::serve::quant_select::QuantType::from_gguf_file_type)
    {
        return Some(profile.as_str().to_string());
    }

    use mlx_native::GgmlType;
    use std::collections::HashMap;

    let mut histogram: HashMap<String, usize> = HashMap::new();
    for name in gguf.tensor_names() {
        let Some(info) = gguf.tensor_info(name) else {
            continue;
        };
        if matches!(
            info.ggml_type,
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16
        ) {
            continue;
        }
        let label = format!("{:?}", info.ggml_type);
        *histogram.entry(label).or_insert(0) += 1;
    }
    histogram
        .into_iter()
        .max_by_key(|(_, n)| *n)
        .map(|(k, _)| k)
}

/// Parameter-weighted bits-per-weight, averaged across all non-fp
/// tensors in the open GGUF.
///
/// # Algorithm
///
/// For each tensor whose `ggml_type` is not `F32`, `F16`, or `BF16`:
///   1. `n_elements = shape.iter().product::<usize>()` — total elements
///      stored.
///   2. `block_count = n_elements / block_values` — must be exact (GGUF
///      enforces shape-block alignment at parse time via
///      `compute_byte_len`; we re-verify here defensively, returning
///      `None` rather than panicking on a malformed file).
///   3. `tensor_bytes = block_count * block_bytes`.
///   4. Accumulate into `total_elements` and `total_bytes`.
///
/// Final BPW = `(total_bytes * 8) / total_elements`.  Returns `None` if
/// no non-fp tensors were seen (pure-fp GGUF) or if any tensor's element
/// count was not block-aligned.
///
/// # Why parameter-weighted, not type-weighted
///
/// The naive approach — average BPW across distinct types — would
/// overweight a single small int-token-type-id tensor.  We weight by
/// element count so the headline number reflects the dominant
/// contributor to the file's quantized footprint, the same way
/// the peer reports a single BPW for the load.
///
/// # Closed-form sanity
///
/// For a single-type GGUF, the result equals the type's intrinsic
/// `block_bytes * 8 / block_values`:
///   * Q4_K → 144 × 8 / 256 = 4.5 bpw exactly
///   * Q6_K → 210 × 8 / 256 = 6.5625 bpw exactly
///   * Q4_0 → 18 × 8 / 32 = 4.5 bpw
///   * Q8_0 → 34 × 8 / 32 = 8.5 bpw
pub fn compute_bpw(gguf: &mlx_native::gguf::GgufFile) -> Option<f32> {
    use mlx_native::GgmlType;

    let mut total_elements: u128 = 0;
    let mut total_bytes: u128 = 0;

    for name in gguf.tensor_names() {
        let Some(info) = gguf.tensor_info(name) else {
            continue;
        };
        if matches!(
            info.ggml_type,
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16
        ) {
            continue;
        }

        let n_elements: usize = info.shape.iter().product();
        if n_elements == 0 {
            continue;
        }

        let block_values = info.ggml_type.block_values() as usize;
        let block_bytes = info.ggml_type.block_bytes() as usize;
        if block_values == 0 {
            // Defensive: every legal GgmlType has block_values >= 1.
            return None;
        }
        if n_elements % block_values != 0 {
            // GGUF parse already validated shape divisibility (see
            // `mlx_native::gguf::compute_byte_len`).  Reaching this branch
            // would mean a TensorInfo invariant was violated — bail out
            // rather than emit a misleading BPW.
            return None;
        }
        let block_count = n_elements / block_values;
        let tensor_bytes = block_count.checked_mul(block_bytes)?;

        total_elements = total_elements.checked_add(n_elements as u128)?;
        total_bytes = total_bytes.checked_add(tensor_bytes as u128)?;
    }

    if total_elements == 0 {
        return None;
    }

    Some((total_bytes as f64 * 8.0 / total_elements as f64) as f32)
}

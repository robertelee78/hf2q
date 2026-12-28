//! Scheduler trait + FIFO adapter + InflightBatched FSM
//! (ADR-040 Phase B iter-1 + iter-1.5 + iter-B3 + iter-2.5 + iter-C2.5 +
//! **iter-A5**).
//!
//! # Full-context slots — shared physical KV enforcement
//!
//! Every slot advertises the full model context. `kv_cache_budget_bytes` is a
//! shared physical high-water budget across retained slot arenas; it is never
//! divided by `max_slots`. A request larger than the whole budget is
//! structurally rejected. Transient aggregate pressure is surfaced as queue
//! pressure until the worker owns request-payload promotion end to end.
//!
//! iter-A5 implements the **admit-time** half of this contract. The
//! complementary append-time half (defense-in-depth at the per-model
//! `MultiSeqKvCache::append_for_seq` site) is deliberately NOT shipped:
//! today's per-model impls (Qwen35 `HybridKvCache`, Gemma 4
//! `MultiSeqHbKvBuffers`) pre-allocate full `max_seq_len` K/V buffers per
//! slot at `new` / `alloc_hb_kv_for_layer` time, so a per-token append
//! cannot OOM at the buffer layer — the only place OOM can be
//! operator-actionable is before the work starts, at admission.
//!
//! Concretely iter-A5 adds:
//!
//! - [`AdmitRequest::kv_bytes_needed`] — caller-computed physical high-water
//!   the request would establish for one full-context slot (typically
//!   `(prompt_tokens + max_tokens) * kv_bytes_per_token`).  `0` means
//!   "caller did not compute; do not enforce" — preserves byte-equivalence
//!   for callers that have not yet wired the byte-cost computation
//!   (today: every caller — Phase C2c will wire it).
//! - [`FifoSchedulerAdapter::new_with_kv_budget`] +
//!   [`InflightBatchedScheduler::new_with_kv_budget`] — opt-in
//!   constructors that take the shared physical byte budget. The 0-budget
//!   default reached via `new` (no env, no flag) preserves
//!   byte-equivalence.
//! - [`AdmitError::SlotBudgetExceeded`] — typed admit-time rejection
//!   mapped to HTTP 429 + `Retry-After: 1` upstream (parallel to
//!   `QueueFull`; ADR-040 §3.5 explicitly preserves the Decision #19
//!   wire-level contract).
//!
//! **Why bytes, not tokens** (Step 4 design seam — see ADR-040 §6.1.13
//! for the full closure block): the scheduler tracks BYTES directly,
//! and callers compute `kv_bytes_needed` per-arch.  Two alternatives
//! were considered:
//!
//! 1. Tokens-via-conversion: scheduler stores `per_slot_budget_tokens:
//!    u32`; the worker converts `kv_cache_budget_bytes →
//!    per_slot_budget_tokens` using a per-arch `kv_bytes_per_token`
//!    constant at engine-spawn time.  Rejected because: (a) it bakes
//!    per-arch math into the scheduler (a pure data primitive should
//!    stay arch-agnostic — same reason `SlotId` and `RequestId` are not
//!    arch-typed); (b) `kv_bytes_per_token` varies per layer for hybrid
//!    architectures (Gemma 4: full vs sliding layers have different
//!    head_dim × n_kv; Qwen3.5: full vs linear-attn layers diverge
//!    further) so a single scalar would either under-count (false
//!    accepts) or wildly over-count (false rejects) — neither is
//!    operator-honest.
//! 2. Bytes-direct (chosen): the legacy-named scheduler field stores the
//!    aggregate physical pool `per_slot_kv_budget_bytes`:
//!    u64`; caller passes `kv_bytes_needed: u64` on each `AdmitRequest`.
//!    Caller (Phase C2c+ for per-arch SlotAware workers) computes the
//!    byte cost using the per-arch `KvSpillDescriptor` / per-layer
//!    `head_dim × n_kv × dtype_size × max_seq_len` math the existing
//!    `kv_spill_descriptor.rs` already does.  Scheduler stays arch-
//!    agnostic; the conversion lives at the per-arch seam where it
//!    belongs.
//!
//! Per-arch `kv_bytes_per_token` wiring is **deferred to Phase C2c+**
//! when the SlotAware runtime lands for each arch.  iter-A5 ships the
//! scheduler-side enforcement + the typed error + the schema-side 429
//! mapping; the actual per-arch byte-cost computation lands when the
//! worker arm that needs it (Qwen35 SlotAware iter-C2c, Gemma 4
//! SlotAware iter-C2d) wires `kv_bytes_needed` into the per-request
//! `AdmitRequest`.  Until then, `kv_bytes_needed: 0` ⇒ enforcement
//! disabled ⇒ byte-equivalent to pre-A5.
//!
//! (ADR-040 Phase B iter-1 + iter-1.5 + iter-B3 + iter-2.5 + iter-C2.5.)
//!
//! This module is the **pure data primitive** that ADR-040 Phase C (iter-2)
//! wires into `serve::api::engine::Engine`. It contains *no* engine load,
//! *no* GPU code, *no* `AppState` wiring — those land in Phase C. The
//! pattern mirrors `serve::multi_model` (W74 iter-206): a synthetic-fixture-
//! tested data structure that later iters glue into the live serve path.
//!
//! # What this module does (iter-1 + iter-1.5 + iter-B3 + iter-2.5)
//!
//! - Declares the `Scheduler` trait surface (`admit`, `step`, `release`,
//!   `stats`, `policy`) — see ADR-040 §3.2 + AC-2.
//! - Ships `FifoSchedulerAdapter` — the **byte-equivalent** wrapper of the
//!   existing ADR-005 Phase 2 Decision #2 contract (one in-flight request,
//!   bounded queue, 429 on overflow).
//! - Ships the production `InflightBatchedScheduler` with a real `step()`
//!   FSM body that mirrors the peer's `-cb` (continuous-batching)
//!   admission-during-decode semantics per ADR-040 §3.3.
//! - **iter-2.5 (this commit)** closes 3 CRITICAL + 1 MAJOR adversarial
//!   findings (cfa-iter2.5 #C1/C2/C3/M2) by:
//!   - **C1 — SlotHandle (TOCTOU race fix)**: the driver-callback APIs
//!     (`advance_after_prefill`/`advance_after_decode`/`release`) no longer
//!     key off a raw `SlotId`. They take an opaque `SlotHandle` that carries
//!     both the physical `SlotId` AND a per-slot generation counter. The
//!     scheduler validates generation == current on every callback; a stale
//!     handle (the previous occupant of a recycled slot) is silently dropped
//!     as a no-op. Without this, an auto-release of `SlotId(0)` followed
//!     by an immediate promote of a queued request onto `SlotId(0)` left
//!     in-flight callbacks for the OLD occupant free to mutate the NEW
//!     occupant's state.
//!   - **C2 — RequestId (queued-sentinel collision fix)**: queued requests
//!     no longer share the sentinel `SlotId(u32::MAX)`. They carry a fresh
//!     `RequestId` (a monotonic u64) so `cancel_queued(request_id)` removes
//!     exactly ONE queued request (the previous `release(SlotId(u32::MAX))`
//!     used `retain != SlotId(u32::MAX)` which removed ALL queued requests
//!     — silent data loss).
//!   - **C3 — step() priority (older-prefilling-wins fix)**: after promoting
//!     one queued slot into `in_flight`, `step()` picks the FIRST
//!     `Prefilling` slot in insertion order (FIFO across in_flight). The
//!     previous code special-cased "if I just promoted, emit Mixed for
//!     the promoted slot" which starved an OLDER mid-chunk Prefilling slot.
//!     Now: Mixed/Prefill always uses `first_prefilling_idx()`; the promoted
//!     slot is just the slot that lands at the end of the `in_flight`
//!     vector and waits its turn.
//!   - **M2 — prompt_tokens=0 deadlock fix**: a request admitted with
//!     `prompt_tokens == 0` now transitions DIRECTLY to `Decoding` (skips
//!     `Prefilling` entirely — a zero-token prompt has nothing to prefill).
//!     Without this, `step()` would emit `Prefill { n_tokens: 0 }` and a
//!     driver that treated zero-token prefill as no-work would deadlock.
//!     A request admitted with `max_tokens == 0` is recognized at admit
//!     time as zero-budget: the scheduler returns
//!     `RequestSlot { handle: None, .. }` and bumps `completed_total`
//!     without creating an in-flight slot. (cfa-iter-C2.5 M1: closes the
//!     stuck-Decoding-slot risk Codex flagged — the prior implementation
//!     was a documentation lie: the comment claimed "auto-releases at
//!     admit time" but `initial_phase` still pushed a `Decoding{ tokens_
//!     produced:0, max_tokens:0 }` slot into in_flight, and only the
//!     Embed worker arm's explicit post-prefill `release` avoided the
//!     leak. Now the scheduler enforces it structurally: a zero-budget
//!     admit allocates no physical slot, and the caller observes
//!     `handle.is_none()` and skips the drive loop.)
//! - Pins the prefill chunk-size default at `DEFAULT_PREFILL_CHUNK_TOKENS
//!   = 512` — matches the peer's `-ub` (ubatch) default.
//!
//! # What this module does NOT do (iter-2.5 scope)
//!
//! - Hold an `Engine` (or any `mlx_native` buffers) — `RequestSlot` is a
//!   pure descriptor. Phase C iter-2's `Engine::spawn` will accept an
//!   injected `Box<dyn Scheduler>` and dispatch against this trait.
//! - Touch `serve::api::engine`, `serve::mod::cmd_serve`, or any handler —
//!   wiring is Phase C.
//! - Build paged-KV blocks — ADR-040 §3.1 picks `SeparateSlots` first.
//! - Execute forward passes — `step()` returns a `SchedulerStep`
//!   discriminant describing what the driver loop SHOULD do; the driver
//!   loop (Phase C iter-2) actually calls `forward_prefill` /
//!   `forward_decode` and reports back via `advance_after_*`.
//! - Thread `slot_id` through `forward_prefill.rs` /
//!   `forward_prefill_batched.rs` — Phase B iter-4.
//! - Handle multi-prefill batching in `Mixed` — `Mixed` carries exactly
//!   ONE prefill (the first `Prefilling` slot in FIFO order) batched with
//!   N decode slots.
//!
//! # Backward-compat contract (ADR-040 §3.6)
//!
//! `FifoSchedulerAdapter` MUST behave bit-equivalently to the pre-ADR-040
//! `Engine::spawn` channel + worker thread. Specifically:
//!
//! 1. At most one in-flight request (Decision #2 — `max_slots == 1`).
//! 2. Bounded queue with capacity = `queue_capacity` from `Engine::spawn`
//!    (Decision #19 — channel buffer at `queue_capacity.max(1)`). The
//!    `.max(1)` normalization is mirrored in `FifoSchedulerAdapter::new`.
//! 3. Overflow returns `AdmitError::QueueFull`, which the handler layer
//!    maps to HTTP 429 + `Retry-After: 1`.
//! 4. FIFO ordering preserved: pop order == push order. Physical `SlotId`
//!    returned from `admit()` is **always `SlotId(0)`** for the FIFO
//!    policy (iter-1.5 F3b) — single physical slot reused as queued
//!    requests get promoted. Per-admit identity is now disambiguated via
//!    the new `RequestId` field carried inside `RequestSlot` (iter-2.5 C2).
//!
//! # iter-2.5 adversarial-review findings addressed
//!
//! - **C1 (Codex+Claude CRITICAL — SlotId TOCTOU race)**: see above.
//! - **C2 (Codex+Claude CRITICAL — queued-sentinel collision)**: see above.
//! - **C3 (Codex+Claude CRITICAL — step priority bug)**: see above.
//! - **M2 (Codex MAJOR — prompt_tokens=0 deadlock risk)**: see above.

use std::collections::VecDeque;
use std::fmt;
use std::time::Instant;

// ---------------------------------------------------------------------------
// SlotId — re-exported from Phase A iter-1.
// ---------------------------------------------------------------------------

pub use crate::serve::multi_seq_kv::SlotId;

// ---------------------------------------------------------------------------
// RequestId — per-admit logical identifier (iter-2.5 C2 fix).
// ---------------------------------------------------------------------------

/// Logical request identifier assigned at admit time, distinct from the
/// physical `SlotId`. Used to cancel queued requests before they get
/// promoted to a physical slot.
///
/// (cfa-iter2.5 C2: closes the `SlotId(u32::MAX)` collision among queued
/// requests. The prior implementation used `SlotId(u32::MAX)` as a
/// sentinel for ALL queued slots and `release(SlotId(u32::MAX))` used
/// `retain != SlotId(u32::MAX)` which removed ALL queued requests at
/// once — silent data loss for any concurrent client. Now: each admit
/// gets a unique monotonic `RequestId`, and `cancel_queued(request_id)`
/// removes exactly one.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

// ---------------------------------------------------------------------------
// SlotHandle — per-admit-or-promote handle (iter-2.5 C1 fix).
// ---------------------------------------------------------------------------

/// Per-admit-or-promote handle for an in-flight slot. Callers MUST pass
/// this back to [`InflightBatchedScheduler::advance_after_prefill`],
/// [`InflightBatchedScheduler::advance_after_decode`], and
/// [`InflightBatchedScheduler::release`] (and the equivalent FIFO entry
/// points) so the scheduler can validate the callback is for the
/// CURRENT occupant of that physical slot, not a recycled occupant.
///
/// (cfa-iter2.5 C1: closes the TOCTOU race where auto-release on
/// `max_tokens` + immediate promote of a queued request onto the same
/// `SlotId` let stale in-flight callbacks for the OLD occupant mutate
/// the NEW occupant's state. The generation counter is bumped on every
/// release; any callback with a generation that does not match the
/// scheduler's current generation for that slot is silently dropped as
/// a no-op.)
///
/// Stale callbacks are NOT an error condition — they happen legitimately
/// under any locking discipline that drops the scheduler lock between
/// `step()` and the driver-side `advance_after_*` callback. The scheduler
/// is defensive by construction; the driver does not need to know
/// whether its callback "won" or was superseded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotHandle {
    /// Physical slot index — always in `[0, max_slots)` for
    /// `InflightBatched`, always `SlotId(0)` for `FifoSerial`.
    pub slot_id: SlotId,
    /// Monotonic per-slot generation. Bumped on every release. A
    /// callback whose `generation` does not match the scheduler's
    /// current generation for `slot_id` is a no-op.
    pub generation: u64,
}

// ---------------------------------------------------------------------------
// Scheduler policy (ADR-040 §3.2)
// ---------------------------------------------------------------------------

/// Which scheduling discipline an `Engine` uses (ADR-040 §3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerPolicy {
    /// One in-flight request, bounded queue, 429 on overflow.
    /// Mirrors `Engine::spawn`'s mpsc-channel + single-worker semantics.
    FifoSerial,
    /// Admission-during-decode with up to `max_slots` concurrent requests.
    /// Mirrors the peer's `-cb` (ADR-040 §3.3 reference choice).
    InflightBatched,
}

// ---------------------------------------------------------------------------
// Slot descriptor + admit request
// ---------------------------------------------------------------------------

/// An admitted request's slot handle.
///
/// `RequestSlot` is the **pure descriptor** the scheduler hands back from
/// `admit`.
///
/// iter-2.5 changes:
/// - `request_id` (new): always set, unique per-admit logical id (C2).
/// - `handle` (new): `Some` when the slot is in `in_flight` immediately
///   after admit; `None` when the slot was queued (the real `SlotHandle`
///   is allocated at promotion time and observed via
///   `SchedulerStep::Prefill { handle }`).
/// - `slot_id` (removed): callers now read `handle.slot_id` when present,
///   or treat the request as queued.
#[derive(Debug, Clone)]
pub struct RequestSlot {
    /// Per-admit logical id, unique for the lifetime of the scheduler
    /// (modulo u64 wraparound, which at 1 KHz takes 580M years).
    /// Always set — callers use this to cancel queued requests via
    /// `cancel_queued(request_id)` and to disambiguate two successive
    /// admits in `RequestSlot.handle == None` (queued) state.
    pub request_id: RequestId,
    /// `Some` when the request landed directly in `in_flight` at admit
    /// time. `None` when the request was queued (no physical slot yet);
    /// the handle is allocated at promotion time and observed via
    /// `SchedulerStep::Prefill { handle: SlotHandle, .. }`.
    pub handle: Option<SlotHandle>,
    /// Wall-clock instant `admit()` returned `Ok` for this slot.
    pub admitted_at: Instant,
    /// Prompt-token count as passed to `admit()` (post-template, pre-prefill).
    pub prompt_tokens: u32,
    /// Maximum new tokens the request may emit (sampler stop budget).
    pub max_tokens: u32,
}

/// Caller-supplied request bookkeeping handed to `Scheduler::admit`.
#[derive(Debug, Clone)]
pub struct AdmitRequest {
    /// Tokenized prompt length after chat-template rendering.
    pub prompt_tokens: u32,
    /// Maximum new tokens the request may emit.
    pub max_tokens: u32,
    /// **ADR-040 §3.5 iter-A5** — caller-computed byte cost the request
    /// would establish as that full-context slot's physical high-water,
    /// typically
    /// `(prompt_tokens + max_tokens) * per_arch_kv_bytes_per_token`.
    ///
    /// Set to `0` to opt out of shared physical KV-budget enforcement (the
    /// scheduler treats `0` as "caller did not compute; do not enforce").
    /// Today every caller in `worker_run` passes `0` — byte-equivalence
    /// with pre-A5 is preserved.  Phase C2c (Qwen35 SlotAware) and
    /// C2d (Gemma 4 SlotAware) wire the real per-arch byte cost so
    /// admission can fail-fast under aggregate budget pressure (per
    /// ADR-040 §3.5: "per-slot OOM returns 429 to the admitting
    /// handler").
    ///
    /// `0`-default also handles the per-iter back-compat surface for
    /// pre-A5 callsites that still construct `AdmitRequest { prompt_tokens,
    /// max_tokens }` literally — those callsites compile against the new
    /// field only if they switch to functional update (`..Default::default()`)
    /// or explicit `kv_bytes_needed: 0`; iter-A5's worker_run edits add
    /// the explicit field at each of the 4 admit sites.
    pub kv_bytes_needed: u64,
    /// Caller-evaluated token-linear bytes retained after prompt prefill,
    /// excluding the scheduler's fixed per-slot scaffold. Keeping this
    /// explicit avoids reconstructing prompt residency by dividing a
    /// worst-case reservation, which is invalid for capped/mixed caches.
    pub prompt_kv_bytes: u64,
    /// Idle physical slot that already owns the best reusable state for this
    /// request. Family workers derive this from their exact rendered-token
    /// ledgers. The scheduler honors it when the slot is available and the
    /// shared physical KV budget permits the requested growth; otherwise it
    /// selects another fitting slot and the worker performs a cold prefill.
    pub preferred_slot: Option<SlotId>,
}

impl Default for AdmitRequest {
    fn default() -> Self {
        Self {
            prompt_tokens: 0,
            max_tokens: 0,
            kv_bytes_needed: 0,
            prompt_kv_bytes: 0,
            preferred_slot: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Scheduler step variant (ADR-040 AC-2)
// ---------------------------------------------------------------------------

/// What the scheduler decided the next forward pass should do.
///
/// iter-2.5 shape change: all variant fields that previously carried
/// `SlotId` now carry `SlotHandle` (C1 — TOCTOU race). The driver
/// callbacks (`advance_after_prefill` / `advance_after_decode`) take
/// the handle directly off this discriminant and pass it back to the
/// scheduler; the scheduler validates generation and silently drops
/// stale callbacks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerStep {
    /// No work available; the engine loop should park.
    Idle,
    /// Run prefill for one slot for `n_tokens` tokens. The driver MUST
    /// call `Scheduler::advance_after_prefill(handle, n_consumed)` after
    /// running the forward pass.
    Prefill { handle: SlotHandle, n_tokens: u32 },
    /// Run decode for the listed slots (one forward, batched in slot dim).
    /// The driver MUST call `Scheduler::advance_after_decode(handle)` for
    /// each handle per emitted token.
    Decode { handles: Vec<SlotHandle> },
    /// Run prefill for one slot AND decode for the listed slots in one
    /// forward. The driver MUST call `advance_after_prefill` for the
    /// prefill handle AND `advance_after_decode` for each decode handle.
    ///
    /// iter-2.5 C3 fix: `prefill` is now the FIRST `Prefilling` slot in
    /// insertion (FIFO) order — NOT necessarily the just-promoted slot.
    /// An older mid-chunk prefill always wins over a freshly-promoted
    /// queued slot so chunk continuation cannot be starved.
    Mixed {
        prefill: SlotHandle,
        n_prefill_tokens: u32,
        decode_handles: Vec<SlotHandle>,
    },
}

// ---------------------------------------------------------------------------
// Prefill chunk size — (ADR-040 §3.3 peer -cb mirror)
// ---------------------------------------------------------------------------

/// Default number of prompt tokens consumed per `Prefill` step.
///
/// Pinned at 512 to mirror the peer's `-ub` (ubatch) default.
pub const DEFAULT_PREFILL_CHUNK_TOKENS: u32 = 512;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Why `Scheduler::admit` rejected a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmitError {
    /// Queue + in-flight slots are at the configured cap. Maps to HTTP 429.
    QueueFull {
        queue_capacity: u32,
        total_admissible: u32,
        in_flight: u32,
    },
    /// Scheduler is no longer accepting work (post-shutdown).
    SchedulerStopped,
    /// The request's caller-computed KV-byte high-water requirement exceeds
    /// the configured shared physical KV budget. Maps to HTTP 429 +
    /// `Retry-After: 1` upstream per Decision #19, parallel to
    /// `QueueFull`.  Distinct from `QueueFull` so observability +
    /// alerting can differentiate "too many concurrent requests"
    /// (transient — capacity will free) from "this single request asks
    /// for more KV than any single slot can hold" (operator-actionable
    /// — reduce `max_tokens` or use a shorter prompt).
    ///
    /// The fields are populated so the operator-facing 429 body can
    /// name what was attempted vs what was permitted — same shape as
    /// `MultiSeqError::SlotOom`'s `needed_bytes` / `budget_bytes` pair
    /// (`src/serve/multi_seq_kv.rs:265`).
    SlotBudgetExceeded {
        /// Bytes the admit attempt would need (from `AdmitRequest::kv_bytes_needed`).
        needed_bytes: u64,
        /// Shared physical KV budget configured on the scheduler.
        budget_bytes: u64,
    },
    /// The request's caller-computed KV-byte high-water exceeds a hard
    /// ceiling it can NEVER satisfy — the FIFO per-slot budget, or the
    /// SlotAware TOTAL shared budget considered in isolation. No other
    /// request's completion can relieve it.
    ///
    /// Guarantees tune-up item 4 (2026-08-20): split out of
    /// [`Self::SlotBudgetExceeded`], which used to cover BOTH this
    /// permanent case and the transient aggregate-pressure case under
    /// one 429 + `Retry-After: 1` — an agent honoring Retry-After would
    /// loop forever on a request that can never fit. This variant maps
    /// to a NON-RETRYABLE 400 (`kv_budget_unsatisfiable`, no
    /// Retry-After) upstream; transient budget pressure (retained
    /// idle-slot high-water that recycling can relieve) stays
    /// [`Self::SlotBudgetExceeded`] → 429.
    KvBudgetUnsatisfiable {
        /// Bytes the admit attempt would need (from `AdmitRequest::kv_bytes_needed`).
        needed_bytes: u64,
        /// The hard ceiling this request can never satisfy (FIFO
        /// per-slot budget or SlotAware total shared budget).
        budget_bytes: u64,
    },
}

impl fmt::Display for AdmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdmitError::QueueFull {
                queue_capacity,
                total_admissible,
                in_flight,
            } => write!(
                f,
                "queue_full: queue full (queue_capacity={}, total_admissible={}, in_flight={})",
                queue_capacity, total_admissible, in_flight,
            ),
            AdmitError::SchedulerStopped => write!(f, "scheduler stopped"),
            AdmitError::SlotBudgetExceeded {
                needed_bytes,
                budget_bytes,
            } => write!(
                f,
                "slot_budget_exceeded: shared KV budget exceeded (needed_bytes={}, budget_bytes={}) \
                 — ADR-040 full-context slots: reduce max_tokens, shorten the prompt, \
                 or raise the physical KV budget",
                needed_bytes, budget_bytes,
            ),
            AdmitError::KvBudgetUnsatisfiable {
                needed_bytes,
                budget_bytes,
            } => write!(
                f,
                "kv_budget_unsatisfiable: request can never fit the physical KV budget \
                 (needed_bytes={}, budget_bytes={}) — non-retryable: reduce max_tokens, \
                 shorten the prompt, or raise the physical KV budget",
                needed_bytes, budget_bytes,
            ),
        }
    }
}

/// Why `Scheduler::step` failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepError {
    /// The underlying engine forward-pass returned an error. Reserved
    /// for Phase C iter-2 wiring; the scheduler itself is structurally
    /// infallible.
    EngineFailed(String),
}

// ---------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------

/// Lifetime counters + current resident state, for `/metrics` + ops view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerStats {
    pub policy: SchedulerPolicy,
    pub in_flight_slots: u32,
    pub queue_capacity: u32,
    pub admitted_total: u64,
    pub rejected_429_total: u64,
    /// Admission rejections that can NEVER succeed (guarantees tune-up
    /// item 4, 2026-08-20): the request alone exceeds a hard KV
    /// ceiling. Mapped to a non-retryable 400 upstream
    /// (`kv_budget_unsatisfiable`), so counted separately from
    /// `rejected_429_total` (transient pressure — retryable 429s).
    pub rejected_unsatisfiable_total: u64,
    pub completed_total: u64,
}

// ---------------------------------------------------------------------------
// Trait
// ---------------------------------------------------------------------------

/// The ADR-040 §2.1 scheduler surface.
///
/// iter-2.5 changes the callback identities on `release` from `SlotId`
/// to `SlotHandle` (C1 — TOCTOU race fix). The
/// `advance_after_prefill`/`advance_after_decode` driver callbacks live
/// on the concrete `InflightBatchedScheduler` / `FifoSchedulerAdapter`
/// types because their input types differ slightly (FIFO has no real
/// chunking) and the Phase C iter-2 engine loop dispatches against the
/// concrete type after the policy enum branch.
pub trait Scheduler: Send {
    /// Which discipline this scheduler implements.
    fn policy(&self) -> SchedulerPolicy;
    /// Admit a new request. Returns the slot handle on success or an
    /// `AdmitError::QueueFull` when the queue + in-flight set is at cap.
    fn admit(&mut self, req: AdmitRequest) -> Result<RequestSlot, AdmitError>;
    /// Decide what the next forward pass should do.
    fn step(&mut self) -> Result<SchedulerStep, StepError>;
    /// Drop an in-flight slot (completion, error, or client-disconnect).
    /// `handle` is the handle observed at admit (or at promotion via the
    /// `SchedulerStep::Prefill` discriminant). Stale handles are silently
    /// dropped as no-ops (iter-2.5 C1).
    fn release(&mut self, handle: SlotHandle);
    /// Snapshot of lifetime counters + current resident state.
    fn stats(&self) -> SchedulerStats;
}

// ---------------------------------------------------------------------------
// FifoSchedulerAdapter — byte-equivalent wrap of pre-ADR-040 Engine
// ---------------------------------------------------------------------------

/// Byte-equivalent wrap of the existing `Engine::spawn` FIFO contract
/// (Decision #2 + Decision #19).
///
/// `max_slots` is always 1 under this policy. The physical `SlotId` is
/// always `SlotId(0)`; the generation counter on `SlotId(0)` bumps on
/// every release so stale callbacks across recycled occupants are
/// rejected (iter-2.5 C1). Queued requests carry a `RequestId` (not a
/// sentinel SlotId — iter-2.5 C2) and are cancellable via
/// [`Self::cancel_queued`].
pub struct FifoSchedulerAdapter {
    queue_capacity: u32,
    /// Queued requests not yet promoted. Each carries a unique
    /// `RequestId` so cancellation removes exactly one. The
    /// `prompt_tokens` / `max_tokens` are captured at admit time.
    queue: VecDeque<QueuedFifoRequest>,
    /// Current in-flight slot (FIFO has max_slots=1).
    in_flight: Option<InFlightFifoSlot>,
    /// Generation counter for SlotId(0). Bumped on every release; the
    /// new occupant after a recycle observes a generation one higher
    /// than the prior occupant's.
    slot_generation: u64,
    next_request_id: u64,
    admitted_total: u64,
    rejected_429_total: u64,
    rejected_unsatisfiable_total: u64,
    completed_total: u64,
    /// **ADR-040 §3.5 iter-A5** — physical KV budget in bytes. `0`
    /// disables enforcement (preserves byte-equivalence for pre-A5
    /// callers). Under FIFO this is necessarily one slot. When > 0,
    /// `admit` rejects requests whose
    /// `AdmitRequest::kv_bytes_needed` exceeds this value with
    /// [`AdmitError::SlotBudgetExceeded`] (HTTP 429 + Retry-After
    /// upstream per Decision #19).
    per_slot_kv_budget_bytes: u64,
    fixed_kv_bytes_per_slot: u64,
}

/// Per-queued-request state for FIFO.
#[derive(Debug, Clone)]
struct QueuedFifoRequest {
    request_id: RequestId,
    admitted_at: Instant,
    prompt_tokens: u32,
    max_tokens: u32,
}

/// Per-in-flight-slot state for FIFO.
#[derive(Debug, Clone)]
struct InFlightFifoSlot {
    request_id: RequestId,
    handle: SlotHandle,
    admitted_at: Instant,
    prompt_tokens: u32,
    max_tokens: u32,
    /// `Some(remaining)` when prefill is incomplete (multi-chunk).
    /// `None` after prefill finishes (slot is Decoding).
    prefill_remaining: Option<u32>,
    /// Decode tokens emitted so far.
    tokens_produced: u32,
}

impl FifoSchedulerAdapter {
    /// Build a FIFO scheduler with the given queue cap and no per-slot
    /// KV budget enforcement (iter-A5: `per_slot_kv_budget_bytes = 0`
    /// preserves byte-equivalence with pre-A5 callers).
    pub fn new(queue_capacity: u32) -> Self {
        Self::new_with_kv_budget(queue_capacity, 0)
    }

    /// **ADR-040 §3.5 iter-A5** — build a FIFO scheduler with explicit
    /// per-slot KV byte budget.  `0` disables enforcement (equivalent
    /// to [`Self::new`]).  When > 0, `admit` rejects requests whose
    /// `AdmitRequest::kv_bytes_needed` exceeds `per_slot_kv_budget_bytes`
    /// with [`AdmitError::SlotBudgetExceeded`].
    pub fn new_with_kv_budget(queue_capacity: u32, per_slot_kv_budget_bytes: u64) -> Self {
        Self::new_with_kv_budget_and_floor(queue_capacity, per_slot_kv_budget_bytes, 0)
    }

    pub fn new_with_kv_budget_and_floor(
        queue_capacity: u32,
        per_slot_kv_budget_bytes: u64,
        fixed_kv_bytes_per_slot: u64,
    ) -> Self {
        let queue_capacity = queue_capacity.max(1);
        Self {
            queue_capacity,
            queue: VecDeque::new(),
            in_flight: None,
            slot_generation: 0,
            next_request_id: 0,
            admitted_total: 0,
            rejected_429_total: 0,
            rejected_unsatisfiable_total: 0,
            completed_total: 0,
            per_slot_kv_budget_bytes,
            fixed_kv_bytes_per_slot,
        }
    }

    /// **ADR-040 §3.5 iter-A5** — read the configured per-slot KV
    /// budget (bytes).  `0` means enforcement disabled.
    pub fn per_slot_kv_budget_bytes(&self) -> u64 {
        self.per_slot_kv_budget_bytes
    }

    fn in_flight_count(&self) -> u32 {
        if self.in_flight.is_some() {
            1
        } else {
            0
        }
    }

    fn total_admissible(&self) -> u32 {
        self.queue_capacity.saturating_add(1)
    }

    fn next_request_id(&mut self) -> RequestId {
        let id = RequestId(self.next_request_id);
        self.next_request_id = self.next_request_id.wrapping_add(1);
        id
    }

    /// Construct the in-flight slot for the given admit, using the current
    /// generation counter. Honours iter-2.5 M2: a `prompt_tokens == 0`
    /// request transitions directly to decoding (no prefill).
    ///
    /// Caller MUST have already short-circuited the iter-C2.5 M1
    /// `max_tokens == 0` case (see `classify_admit`) — this constructor
    /// always allocates a physical slot and assumes a non-zero decode
    /// budget. Passing `max_tokens == 0` would build a `Decoding {
    /// tokens_produced: 0, max_tokens: 0 }` slot that auto-releases on
    /// the very first `advance_after_decode`, i.e. the stuck-state bug
    /// the M1 short-circuit eliminates.
    fn build_in_flight(
        &self,
        request_id: RequestId,
        admitted_at: Instant,
        prompt_tokens: u32,
        max_tokens: u32,
    ) -> InFlightFifoSlot {
        InFlightFifoSlot {
            request_id,
            handle: SlotHandle {
                slot_id: SlotId(0),
                generation: self.slot_generation,
            },
            admitted_at,
            prompt_tokens,
            max_tokens,
            // iter-2.5 M2: prompt_tokens==0 skips prefill entirely.
            prefill_remaining: if prompt_tokens == 0 {
                None
            } else {
                Some(prompt_tokens)
            },
            tokens_produced: 0,
        }
    }

    /// Cancel a queued request. Returns `true` if found, `false` otherwise.
    /// Does NOT affect the in-flight slot. (iter-2.5 C2 fix — the prior
    /// `release(SlotId(u32::MAX))` removed ALL queued requests at once.)
    pub fn cancel_queued(&mut self, request_id: RequestId) -> bool {
        let before = self.queue.len();
        self.queue.retain(|q| q.request_id != request_id);
        let removed = before > self.queue.len();
        if removed {
            self.completed_total = self.completed_total.saturating_add(1);
        }
        removed
    }

    /// Test-only generation accessor for SlotId(0). Always `SlotId(0)`
    /// for FIFO; ignores the argument's slot_id field.
    pub fn slot_generation(&self, _slot_id: SlotId) -> u64 {
        self.slot_generation
    }

    fn trace_snapshot(&self, cause: &'static str) {
        if !crate::serve::phase_trace::enabled() { return; }
        let states = self.in_flight.iter().map(|slot| crate::serve::phase_trace::SlotState {
            request_id:slot.request_id.0, slot_id:slot.handle.slot_id.0,
            generation:slot.handle.generation,
            phase:if slot.prefill_remaining.is_some() { "prefill" } else { "decode" },
            active:true, forward_eligibility:None, runnable_forward:None, runnable_emit:None, inflight:None,
            blocked:Some("EngineReadinessUnknown"),
        }).collect();
        crate::serve::phase_trace::scheduler(states, cause);
    }

    /// Promote the next queued request into the in-flight slot. Caller
    /// guarantees `self.in_flight.is_none()` (asserted in debug builds).
    ///
    /// iter-C2.5 M1: if the next queued request has `max_tokens == 0`,
    /// it completes-at-promote (bump `completed_total`, do NOT allocate
    /// a physical slot) and the loop continues to the NEXT queued
    /// request. This mirrors the admit-time short-circuit so a future
    /// caller that enqueues zero-budget work directly cannot leak a
    /// stuck slot. Under normal use (`admit` short-circuits FIRST), the
    /// branch is defensive.
    fn promote_one(&mut self) {
        debug_assert!(
            self.in_flight.is_none(),
            "promote_one called with in_flight occupied"
        );
        while let Some(q) = self.queue.pop_front() {
            if classify_admit(q.prompt_tokens, q.max_tokens)
                == InitialAdmitOutcome::CompletedAtAdmit
            {
                self.completed_total = self.completed_total.saturating_add(1);
                continue;
            }
            self.in_flight = Some(self.build_in_flight(
                q.request_id,
                q.admitted_at,
                q.prompt_tokens,
                q.max_tokens,
            ));
            return;
        }
    }

    /// Driver callback: report that `n_consumed` tokens of prefill were
    /// just executed against the handle. Stale handles are no-ops.
    /// Transitions to decoding once `prefill_remaining` hits 0.
    pub fn advance_after_prefill(&mut self, handle: SlotHandle, n_consumed: u32) {
        let Some(slot) = self.in_flight.as_mut() else {
            return;
        };
        if slot.handle != handle {
            return;
        }
        let Some(remaining) = slot.prefill_remaining else {
            return;
        };
        let new_remaining = remaining.saturating_sub(n_consumed);
        slot.prefill_remaining = if new_remaining == 0 {
            None
        } else {
            Some(new_remaining)
        };
        let committed_position = slot.prompt_tokens.saturating_sub(new_remaining);
        self.trace_snapshot("fifo_committed_prefill");
        if remaining > new_remaining && crate::serve::phase_trace::enabled() {
            crate::serve::phase_trace::publish("progress", serde_json::json!({
                "slot_id":handle.slot_id.0,"generation":handle.generation,
                "source":"committed_prefill","tokens":remaining-new_remaining,
                "committed_position":committed_position}));
        }
    }

    /// Driver callback: report that the slot just emitted one decode
    /// token. Auto-releases when `tokens_produced >= max_tokens`. Stale
    /// handles are no-ops.
    pub fn advance_after_decode(&mut self, handle: SlotHandle) {
        let should_release = {
            let Some(slot) = self.in_flight.as_mut() else {
                return;
            };
            if slot.handle != handle {
                return;
            }
            // Reject decode advance for a slot that is still prefilling.
            if slot.prefill_remaining.is_some() {
                return;
            }
            slot.tokens_produced = slot.tokens_produced.saturating_add(1);
            if crate::serve::phase_trace::enabled() {
                crate::serve::phase_trace::publish("progress", serde_json::json!({
                    "slot_id":handle.slot_id.0,"generation":handle.generation,
                    "source":"generated_publication","tokens":1,
                    "committed_position":slot.tokens_produced}));
            }
            slot.tokens_produced >= slot.max_tokens
        };
        if should_release {
            self.release(handle);
        } else {
            self.trace_snapshot("fifo_committed_decode");
        }
    }
}

impl Scheduler for FifoSchedulerAdapter {
    fn policy(&self) -> SchedulerPolicy {
        SchedulerPolicy::FifoSerial
    }

    fn admit(&mut self, mut req: AdmitRequest) -> Result<RequestSlot, AdmitError> {
        if req.kv_bytes_needed > 0 {
            req.kv_bytes_needed = req
                .kv_bytes_needed
                .saturating_add(self.fixed_kv_bytes_per_slot);
        }
        // ADR-040 §3.5 iter-A5 — physical KV budget check FIRST. A
        // request that cannot fit in the FIFO worker's only slot
        // cannot be served regardless of queue state; rejecting before
        // the queue check is operator-honest. Budget == 0 disables the
        // check entirely (pre-A5 byte-equivalence). Guarantees tune-up
        // item 4 (2026-08-20): this is the NEVER-fits case — no other
        // request's completion can relieve it — so it returns the
        // non-retryable `KvBudgetUnsatisfiable` (→ 400, no Retry-After)
        // instead of the retryable SlotBudgetExceeded 429.
        if self.per_slot_kv_budget_bytes > 0 && req.kv_bytes_needed > self.per_slot_kv_budget_bytes
        {
            self.rejected_unsatisfiable_total = self.rejected_unsatisfiable_total.saturating_add(1);
            return Err(AdmitError::KvBudgetUnsatisfiable {
                needed_bytes: req.kv_bytes_needed,
                budget_bytes: self.per_slot_kv_budget_bytes,
            });
        }

        if self.queue.len() as u32 >= self.queue_capacity && self.in_flight.is_some() {
            self.rejected_429_total = self.rejected_429_total.saturating_add(1);
            return Err(AdmitError::QueueFull {
                queue_capacity: self.queue_capacity,
                total_admissible: self.total_admissible(),
                in_flight: self.in_flight_count(),
            });
        }

        let request_id = self.next_request_id();
        let admitted_at = Instant::now();
        self.admitted_total = self.admitted_total.saturating_add(1);

        // cfa-iter-C2.5 M1: zero-budget (`max_tokens == 0`) short-circuits.
        // No physical slot allocated, no queue entry, no generation bump
        // (no slot lifecycle to track). The caller observes
        // `handle.is_none()` and skips the drive loop.
        if classify_admit(req.prompt_tokens, req.max_tokens)
            == InitialAdmitOutcome::CompletedAtAdmit
        {
            self.completed_total = self.completed_total.saturating_add(1);
            return Ok(RequestSlot {
                request_id,
                handle: None,
                admitted_at,
                prompt_tokens: req.prompt_tokens,
                max_tokens: req.max_tokens,
            });
        }

        let public = if self.in_flight.is_none() {
            let slot =
                self.build_in_flight(request_id, admitted_at, req.prompt_tokens, req.max_tokens);
            let public = RequestSlot {
                request_id,
                handle: Some(slot.handle),
                admitted_at,
                prompt_tokens: req.prompt_tokens,
                max_tokens: req.max_tokens,
            };
            self.in_flight = Some(slot);
            public
        } else {
            self.queue.push_back(QueuedFifoRequest {
                request_id,
                admitted_at,
                prompt_tokens: req.prompt_tokens,
                max_tokens: req.max_tokens,
            });
            RequestSlot {
                request_id,
                handle: None,
                admitted_at,
                prompt_tokens: req.prompt_tokens,
                max_tokens: req.max_tokens,
            }
        };
        self.trace_snapshot("fifo_admission");
        Ok(public)
    }

    fn step(&mut self) -> Result<SchedulerStep, StepError> {
        self.trace_snapshot("fifo_step");
        let Some(slot) = self.in_flight.as_ref() else {
            return Ok(SchedulerStep::Idle);
        };
        match slot.prefill_remaining {
            Some(remaining) => Ok(SchedulerStep::Prefill {
                handle: slot.handle,
                n_tokens: remaining,
            }),
            None => Ok(SchedulerStep::Decode {
                handles: vec![slot.handle],
            }),
        }
    }

    fn release(&mut self, handle: SlotHandle) {
        // Stale or unknown handle — silent no-op (iter-2.5 C1).
        let Some(slot) = self.in_flight.as_ref() else {
            return;
        };
        if slot.handle != handle {
            return;
        }
        self.in_flight = None;
        // Bump generation so the next admit/promote sees a fresh value.
        self.slot_generation = self.slot_generation.saturating_add(1);
        self.completed_total = self.completed_total.saturating_add(1);
        // Promote next queued if any.
        self.promote_one();
        self.trace_snapshot("fifo_release_after_promotion");
    }

    fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            policy: SchedulerPolicy::FifoSerial,
            in_flight_slots: self.in_flight_count(),
            queue_capacity: self.queue_capacity,
            admitted_total: self.admitted_total,
            rejected_429_total: self.rejected_429_total,
            rejected_unsatisfiable_total: self.rejected_unsatisfiable_total,
            completed_total: self.completed_total,
        }
    }
}

// ---------------------------------------------------------------------------
// InflightBatchedScheduler — production FSM (ADR-040 §3.3)
// ---------------------------------------------------------------------------

/// Per-slot lifecycle state for the InflightBatched FSM.
///
/// iter-2.5 M2 change: a request with `prompt_tokens == 0` admits
/// directly to `Decoding` (no `Prefilling` phase). The Decoding variant
/// is reachable from admit/promote for that case in addition to the
/// normal Prefilling → Decoding transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotPhase {
    Prefilling {
        tokens_remaining: u32,
    },
    Decoding {
        tokens_produced: u32,
        max_tokens: u32,
    },
}

/// Outcome of evaluating a fresh admit request's prompt/budget shape.
///
/// (cfa-iter-C2.5 M1 fix.) `initial_admit_outcome` returns this so the
/// admit body can dispatch:
///
/// - `PhaseToPrefilling`: normal admit — slot transitions through
///   `SlotPhase::Prefilling` first.
/// - `PhaseToDecoding`: `prompt_tokens == 0` admit (iter-2.5 M2) — slot
///   skips prefill, transitions directly to `SlotPhase::Decoding`.
/// - `CompletedAtAdmit`: `max_tokens == 0` admit — no decode budget.
///   The scheduler does NOT allocate a physical slot; admit bumps
///   `admitted_total` + `completed_total` and returns
///   `RequestSlot { handle: None, .. }`. The caller observes
///   `handle.is_none()` and skips the drive loop entirely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InitialAdmitOutcome {
    PhaseToPrefilling,
    PhaseToDecoding,
    CompletedAtAdmit,
}

/// Shared admit-shape classifier used by both `FifoSchedulerAdapter` +
/// `InflightBatchedScheduler` (cfa-iter-C2.5 M1). Pure function — no
/// scheduler state touched — so the two adapters share one classifier
/// without a cross-type method call indirection.
///
/// `max_tokens == 0` takes priority over `prompt_tokens == 0`: a
/// request with no decode budget has nothing to do regardless of
/// prompt length. See [`InitialAdmitOutcome`] variant docs.
fn classify_admit(prompt_tokens: u32, max_tokens: u32) -> InitialAdmitOutcome {
    if max_tokens == 0 {
        return InitialAdmitOutcome::CompletedAtAdmit;
    }
    if prompt_tokens == 0 {
        return InitialAdmitOutcome::PhaseToDecoding;
    }
    InitialAdmitOutcome::PhaseToPrefilling
}

/// In-flight slot bookkeeping.
#[derive(Debug, Clone)]
struct InflightSlot {
    request_id: RequestId,
    handle: SlotHandle,
    admitted_at: Instant,
    prompt_tokens: u32,
    max_tokens: u32,
    kv_bytes_needed: u64,
    prompt_kv_bytes: u64,
    phase: SlotPhase,
}

/// Queued request bookkeeping (no physical slot yet — iter-2.5 C2).
#[derive(Debug, Clone)]
struct QueuedInflightRequest {
    request_id: RequestId,
    admitted_at: Instant,
    prompt_tokens: u32,
    max_tokens: u32,
    kv_bytes_needed: u64,
    prompt_kv_bytes: u64,
    preferred_slot: Option<SlotId>,
}

/// Production continuous-batching scheduler (ADR-040 §3.3).
pub struct InflightBatchedScheduler {
    queue_capacity: u32,
    max_slots: u32,
    in_flight: Vec<InflightSlot>,
    queue: VecDeque<QueuedInflightRequest>,
    slot_id_free_list: Vec<SlotId>,
    next_fresh_slot_id: u32,
    /// Generation counter per physical slot index — bumped on every
    /// release. Length is always exactly `max_slots`. (iter-2.5 C1.)
    slot_generations: Vec<u64>,
    next_request_id: u64,
    admitted_total: u64,
    rejected_429_total: u64,
    rejected_unsatisfiable_total: u64,
    completed_total: u64,
    /// Shared physical KV budget across every logical slot. `0` disables
    /// enforcement. Logical context capacity is independent of this value.
    total_kv_budget_bytes: u64,
    fixed_kv_bytes_per_slot: u64,
    /// Committed physical KV high-water for each slot. Metal shared-buffer
    /// pages remain resident while the arena lives, so completion cannot
    /// reduce this value below the largest prefix actually written.
    slot_high_water_bytes: Vec<u64>,
    /// Worst-case physical target reserved by the active occupant of each
    /// slot. This includes its generation budget and protects decode from a
    /// mid-request OOM without permanently charging unused `max_tokens`.
    slot_reserved_bytes: Vec<u64>,
    /// Actual retained high-water reported by a family worker before release.
    /// When no exact cursor is reported, release keeps the prior measured
    /// high-water plus the caller-evaluated prompt extent; the unused
    /// generation reservation never becomes permanent residency.
    slot_committed_on_release: Vec<Option<u64>>,
    /// Maximum logical prompt progress a driver may consume in one prefill
    /// step. Families with their own atomic matrix transaction choose the
    /// actual value at or below this bound and report it exactly.
    prefill_chunk_tokens: u32,
}

impl InflightBatchedScheduler {
    /// Build an InflightBatched scheduler with the given queue cap +
    /// per-slot concurrency cap and no shared KV budget enforcement
    /// (`total_kv_budget_bytes = 0` preserves
    /// byte-equivalence with pre-A5 callers).
    pub fn new(queue_capacity: u32, max_slots: u32) -> Self {
        Self::new_with_kv_budget(queue_capacity, max_slots, 0)
    }

    /// Build an InflightBatched scheduler with an explicit aggregate physical
    /// KV byte budget. `0` disables enforcement. Each slot still has the full
    /// logical context; admission charges only the increase over that slot's
    /// retained physical high-water mark.
    pub fn new_with_kv_budget(
        queue_capacity: u32,
        max_slots: u32,
        total_kv_budget_bytes: u64,
    ) -> Self {
        Self::new_with_kv_budget_and_floor(queue_capacity, max_slots, total_kv_budget_bytes, 0)
    }

    pub fn new_with_kv_budget_and_floor(
        queue_capacity: u32,
        max_slots: u32,
        total_kv_budget_bytes: u64,
        fixed_kv_bytes_per_slot: u64,
    ) -> Self {
        let queue_capacity = queue_capacity.max(1);
        let max_slots = max_slots.max(1);
        Self {
            queue_capacity,
            max_slots,
            in_flight: Vec::with_capacity(max_slots as usize),
            queue: VecDeque::new(),
            slot_id_free_list: Vec::new(),
            next_fresh_slot_id: 0,
            slot_generations: vec![0; max_slots as usize],
            next_request_id: 0,
            admitted_total: 0,
            rejected_429_total: 0,
            rejected_unsatisfiable_total: 0,
            completed_total: 0,
            total_kv_budget_bytes,
            fixed_kv_bytes_per_slot,
            slot_high_water_bytes: vec![fixed_kv_bytes_per_slot; max_slots as usize],
            slot_reserved_bytes: vec![0; max_slots as usize],
            slot_committed_on_release: vec![None; max_slots as usize],
            prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
        }
    }

    pub fn set_prefill_chunk_tokens(&mut self, tokens: u32) {
        self.prefill_chunk_tokens = tokens.max(1);
    }

    /// Read the configured shared physical KV budget. `0` is unbounded.
    pub fn total_kv_budget_bytes(&self) -> u64 {
        self.total_kv_budget_bytes
    }

    /// Compatibility accessor for older metrics/tests. In the batched
    /// scheduler this now returns the shared budget; it is never divided by
    /// `max_slots`.
    pub fn per_slot_kv_budget_bytes(&self) -> u64 {
        self.total_kv_budget_bytes
    }

    /// Sum of retained per-slot physical high-water marks.
    pub fn resident_high_water_bytes(&self) -> u64 {
        self.slot_high_water_bytes
            .iter()
            .copied()
            .fold(0u64, u64::saturating_add)
    }

    /// Aggregate physical high-water after active worst-case reservations.
    pub fn reserved_high_water_bytes(&self) -> u64 {
        self.slot_high_water_bytes
            .iter()
            .zip(&self.slot_reserved_bytes)
            .map(|(&resident, &reserved)| resident.max(reserved))
            .fold(0u64, u64::saturating_add)
    }

    /// Choose an idle or fresh slot whose additional physical demand fits the
    /// shared budget. Best-fit reuse preserves larger arenas for larger
    /// contexts and avoids needless growth.
    fn select_available_slot(
        &self,
        needed_bytes: u64,
        preferred_slot: Option<SlotId>,
    ) -> Option<SlotId> {
        let reserved_total = self.reserved_high_water_bytes();
        let fits = |slot: SlotId| {
            let prior = self.slot_high_water_bytes[slot.0 as usize];
            let delta = needed_bytes.saturating_sub(prior);
            self.total_kv_budget_bytes == 0
                || reserved_total.saturating_add(delta) <= self.total_kv_budget_bytes
        };

        if let Some(preferred) = preferred_slot.filter(|slot| {
            ((slot.0 < self.next_fresh_slot_id && self.slot_id_free_list.contains(slot))
                || (slot.0 == self.next_fresh_slot_id && slot.0 < self.max_slots))
                && fits(*slot)
        }) {
            return Some(preferred);
        }

        // A cold conversation must claim an untouched arena while one is
        // available. Otherwise staggered agents repeatedly overwrite the
        // warmest released slot and never establish independent prefixes.
        // Exact-prefix affinity above still wins for normal continuations.
        if self.next_fresh_slot_id < self.max_slots {
            let fresh = SlotId(self.next_fresh_slot_id);
            if fits(fresh) {
                return Some(fresh);
            }
        }

        self.slot_id_free_list
            .iter()
            .copied()
            .filter(|&slot| fits(slot))
            .min_by_key(|slot| {
                let prior = self.slot_high_water_bytes[slot.0 as usize];
                (needed_bytes.saturating_sub(prior), prior)
            })
    }

    /// Claim a slot selected by [`Self::select_available_slot`] and reserve
    /// its worst-case physical target for the active request.
    fn claim_slot(&mut self, slot_id: SlotId, needed_bytes: u64) {
        if slot_id.0 == self.next_fresh_slot_id {
            self.next_fresh_slot_id += 1;
        } else if let Some(pos) = self
            .slot_id_free_list
            .iter()
            .position(|&candidate| candidate == slot_id)
        {
            self.slot_id_free_list.swap_remove(pos);
        } else {
            debug_assert!(false, "claim_slot called for a non-available slot");
        }
        let idx = slot_id.0 as usize;
        self.slot_reserved_bytes[idx] = self.slot_high_water_bytes[idx].max(needed_bytes);
        self.slot_committed_on_release[idx] = None;
    }

    /// Record the actual retained KV high-water before a successful release.
    /// The active reservation remains charged until release, so reporting a
    /// smaller value cannot make another request overcommit the pool while the
    /// current request is still running.
    pub fn record_slot_high_water(&mut self, handle: SlotHandle, retained_bytes: u64) {
        if !self.in_flight.iter().any(|slot| slot.handle == handle) {
            return;
        }
        let idx = handle.slot_id.0 as usize;
        let retained_bytes = retained_bytes.saturating_add(self.fixed_kv_bytes_per_slot);
        self.slot_committed_on_release[idx] =
            Some(self.slot_high_water_bytes[idx].max(retained_bytes));
    }

    fn inferred_committed_bytes(&self, slot: &InflightSlot) -> u64 {
        // Prefill is synchronous in every family worker. If cancellation or
        // error releases without an exact cursor report, the prompt extent is
        // still known exactly from the caller-evaluated estimator. Decode
        // paths report their actual cursor before reset/release.
        slot.prompt_kv_bytes
    }

    fn finish_slot_accounting(&mut self, slot_id: SlotId, inferred_committed_bytes: u64) {
        let idx = slot_id.0 as usize;
        let committed = self.slot_committed_on_release[idx]
            .take()
            // A reservation is a worst-case admission bound, not evidence
            // that those pages were touched. On cancellation/error, retain
            // only the previously measured physical high-water unless the
            // worker explicitly reports a larger committed prefix.
            .unwrap_or_else(|| self.slot_high_water_bytes[idx].max(inferred_committed_bytes));
        self.slot_high_water_bytes[idx] = self.slot_high_water_bytes[idx].max(committed);
        self.slot_reserved_bytes[idx] = 0;
    }

    fn total_admissible(&self) -> u32 {
        self.queue_capacity.saturating_add(self.max_slots)
    }

    fn next_request_id(&mut self) -> RequestId {
        let id = RequestId(self.next_request_id);
        self.next_request_id = self.next_request_id.wrapping_add(1);
        id
    }

    /// Test-only: read the current generation counter for a slot.
    pub fn slot_generation(&self, slot_id: SlotId) -> u64 {
        let idx = slot_id.0 as usize;
        debug_assert!(
            idx < self.slot_generations.len(),
            "slot_generation called with out-of-bounds slot_id"
        );
        self.slot_generations[idx]
    }

    /// Compute the admit outcome for a request. Thin associated-fn
    /// wrapper around the module-level [`classify_admit`] free function
    /// — kept on the impl so call sites read symmetrically against the
    /// FIFO + InflightBatched adapters.
    fn initial_admit_outcome(prompt_tokens: u32, max_tokens: u32) -> InitialAdmitOutcome {
        classify_admit(prompt_tokens, max_tokens)
    }

    /// Try to promote one queued request into `in_flight`. Returns the
    /// new handle if a promotion happened.
    ///
    /// iter-2.5 C2: queued requests no longer carry sentinel slot ids.
    /// The real handle (slot_id + generation) is freshly allocated here.
    /// iter-2.5 M2: zero-prompt requests promote directly to decoding.
    /// iter-C2.5 M1: zero-budget (`max_tokens == 0`) queued requests
    /// complete-at-promote without allocating a physical slot. This
    /// path is reachable when admit was queued (in_flight was at cap)
    /// for a zero-budget request — `admit` short-circuits zero-budget
    /// FIRST so under normal use this branch is defensive, but the
    /// invariant is enforced here too so future call sites cannot leak
    /// a stuck slot by queuing zero-budget work directly.
    fn try_promote_one_queued(&mut self) -> Option<SlotHandle> {
        if (self.in_flight.len() as u32) >= self.max_slots {
            return None;
        }
        // iter-C2.5 M1: skip past zero-budget queued entries (they
        // complete-at-promote without consuming a physical slot) until
        // we find a real promotion candidate or the queue is empty.
        // Under normal use the admit-time short-circuit prevents zero-
        // budget entries from ever entering the queue, so this loop is
        // defensive; the test
        // `inflight_promote_queued_with_max_tokens_0_does_not_leak`
        // synthesizes the direct-push case to pin the invariant.
        while let Some(q) = self.queue.front().cloned() {
            match classify_admit(q.prompt_tokens, q.max_tokens) {
                InitialAdmitOutcome::CompletedAtAdmit => {
                    self.queue.pop_front();
                    self.completed_total = self.completed_total.saturating_add(1);
                    continue;
                }
                outcome @ (InitialAdmitOutcome::PhaseToPrefilling
                | InitialAdmitOutcome::PhaseToDecoding) => {
                    let slot_id =
                        self.select_available_slot(q.kv_bytes_needed, q.preferred_slot)?;
                    self.queue.pop_front();
                    self.claim_slot(slot_id, q.kv_bytes_needed);
                    let generation = self.slot_generations[slot_id.0 as usize];
                    let handle = SlotHandle {
                        slot_id,
                        generation,
                    };
                    let phase = match outcome {
                        InitialAdmitOutcome::PhaseToPrefilling => SlotPhase::Prefilling {
                            tokens_remaining: q.prompt_tokens,
                        },
                        InitialAdmitOutcome::PhaseToDecoding => SlotPhase::Decoding {
                            tokens_produced: 0,
                            max_tokens: q.max_tokens,
                        },
                        InitialAdmitOutcome::CompletedAtAdmit => {
                            unreachable!("inner match already discriminated CompletedAtAdmit")
                        }
                    };
                    self.in_flight.push(InflightSlot {
                        request_id: q.request_id,
                        handle,
                        admitted_at: q.admitted_at,
                        prompt_tokens: q.prompt_tokens,
                        max_tokens: q.max_tokens,
                        kv_bytes_needed: q.kv_bytes_needed,
                        prompt_kv_bytes: q.prompt_kv_bytes,
                        phase,
                    });
                    return Some(handle);
                }
            }
        }
        None
    }

    /// Diagnostic snapshot AFTER scheduler mutations. Engine readiness remains
    /// unknown here: a scheduler phase is not a runnable graph or GPU row map.
    fn trace_snapshot(&self, cause: &'static str) {
        if !crate::serve::phase_trace::enabled() { return; }
        if self.in_flight.len() > 256 {
            crate::serve::phase_trace::invalidate("slot metadata bound exceeded");
            return;
        }
        let states = self.in_flight.iter().map(|slot| crate::serve::phase_trace::SlotState {
            request_id:slot.request_id.0, slot_id:slot.handle.slot_id.0,
            generation:slot.handle.generation,
            phase:match slot.phase { SlotPhase::Prefilling { .. } => "prefill",
                SlotPhase::Decoding { .. } => "decode" },
            active:true, forward_eligibility:None, runnable_forward:None, runnable_emit:None, inflight:None,
            blocked:Some("EngineReadinessUnknown"),
        }).collect();
        crate::serve::phase_trace::scheduler(states, cause);
    }

    /// Rejoin owning-worker work facts to CURRENT scheduler generations.
    /// Absent facts stay Unknown; this is not native submitted-work evidence.
    pub(crate) fn trace_work_states(&self, facts: Vec<crate::serve::phase_trace::WorkState>) {
        if !crate::serve::phase_trace::enabled() { return; }
        if facts.len() > 256 || facts.iter().enumerate().any(|(i,fact)| {
            facts[..i].iter().any(|old| old.handle == fact.handle)
                || !self.in_flight.iter().any(|slot| slot.handle == fact.handle)
        }) {
            crate::serve::phase_trace::invalidate("work facts have duplicate/stale owner");
            return;
        }
        let states = self.in_flight.iter().map(|slot| {
            let fact = facts.iter().find(|fact| fact.handle == slot.handle);
            crate::serve::phase_trace::SlotState {
                request_id:slot.request_id.0,slot_id:slot.handle.slot_id.0,
                generation:slot.handle.generation,
                phase:match slot.phase { SlotPhase::Prefilling { .. } => "prefill",
                    SlotPhase::Decoding { .. } => "decode" },active:true,
                forward_eligibility:fact.and_then(|f| f.forward_eligibility),
                runnable_forward:fact.and_then(|f| f.runnable_forward),
                runnable_emit:fact.and_then(|f| f.runnable_emit),
                // Only actual native receipts can establish submitted outstanding work.
                inflight:None,blocked:match fact { Some(f) => f.blocked,
                    None => Some("EngineReadinessUnknown") },
            }
        }).collect();
        crate::serve::phase_trace::scheduler(states,"owning_worker_work_state");
    }

    /// This boundary is a validated family transaction selection, NOT evidence
    /// that its internal graphs share physical rows or have already submitted.
    pub(crate) fn trace_transaction(&self, family: &'static str, operation: &'static str,
        handles: &[SlotHandle]) -> crate::inference::native_observation::Invocation {
        if !crate::serve::phase_trace::enabled() {
            return crate::inference::native_observation::invocation(Vec::new());
        }
        if handles.len() > 256 {
            crate::serve::phase_trace::invalidate("transaction metadata bound exceeded");
            return crate::inference::native_observation::invocation(Vec::new());
        }
        let lanes: Vec<_> = handles.iter().map(|handle| {
            let request = self.in_flight.iter().find(|s| s.handle == *handle)
                .map(|s| s.request_id.0);
            serde_json::json!({"request_id":request,"slot_id":handle.slot_id.0,
                "generation":handle.generation})
        }).collect();
        crate::serve::phase_trace::publish("transaction", serde_json::json!({
            "family":family,"operation":operation,"logical_lanes":lanes,
            "physical_membership":"Unknown",
            "reason":"exact native graph submit/drain and token-row hook required"}));
        let owners: Vec<_> = handles.iter().filter_map(|handle| {
            self.in_flight.iter().find(|slot| slot.handle == *handle).map(|slot| {
                crate::serve::phase_trace::SlotState {
                    request_id:slot.request_id.0,slot_id:handle.slot_id.0,generation:handle.generation,
                    phase:match slot.phase { SlotPhase::Prefilling { .. } => "prefill",
                        SlotPhase::Decoding { .. } => "decode" },active:true,
                    forward_eligibility:None,runnable_forward:None,runnable_emit:None,inflight:None,blocked:None,
                }
            })
        }).collect();
        if owners.len() != handles.len() || handles.iter().enumerate()
            .any(|(index,handle)| handles[..index].contains(handle)) {
            crate::serve::phase_trace::invalidate("native invocation missing/duplicate owner");
            return crate::inference::native_observation::invocation(Vec::new());
        }
        // The owning thread now enters a transaction: it cannot schedule
        // another graph or emit another slot's buffered work during this call.
        // SubmittedOutstanding is established separately by actual native CBs.
        let busy = self.in_flight.iter().map(|slot| {
            crate::serve::phase_trace::SlotState {
                request_id:slot.request_id.0,slot_id:slot.handle.slot_id.0,
                generation:slot.handle.generation,
                phase:match slot.phase { SlotPhase::Prefilling { .. } => "prefill",
                    SlotPhase::Decoding { .. } => "decode" },active:true,
                forward_eligibility:crate::inference::native_observation::owner_forward_eligibility(slot.handle),
                runnable_forward:Some(false),runnable_emit:Some(false),inflight:None,
                blocked:Some("OwningWorkerTransaction"),
            }
        }).collect();
        crate::serve::phase_trace::transaction_states(busy, handles);
        crate::inference::native_observation::invocation(owners)
    }

    /// Find the index of the first Prefilling slot (insertion / FIFO order).
    fn first_prefilling_idx(&self) -> Option<usize> {
        self.in_flight
            .iter()
            .position(|s| matches!(s.phase, SlotPhase::Prefilling { .. }))
    }

    /// Collect handles for all currently-Decoding slots.
    fn collect_decoding_handles(&self) -> Vec<SlotHandle> {
        self.in_flight
            .iter()
            .filter(|s| matches!(s.phase, SlotPhase::Decoding { .. }))
            .map(|s| s.handle)
            .collect()
    }

    /// Return every in-flight prefill handle in admission/FIFO order.
    /// Family workers may use this read-only view to form an immediately
    /// available cooperative transaction; it never waits for another lane or
    /// changes scheduler ownership.
    pub(crate) fn prefill_handles_fifo(&self) -> Vec<SlotHandle> {
        self.in_flight
            .iter()
            .filter(|slot| matches!(slot.phase, SlotPhase::Prefilling { .. }))
            .map(|slot| slot.handle)
            .collect()
    }

    /// Every in-flight prefill in admission/FIFO order with the chunk quantum
    /// [`Scheduler::step`] would hand that slot were it the oldest: its
    /// remaining tokens capped at the prefill chunk ceiling. The first entry
    /// is the slot the current step selects. Read-only, like
    /// [`Self::prefill_handles_fifo`]; a family worker uses it to run the
    /// chunks of several waiting slots as one transaction.
    pub(crate) fn prefill_quanta_fifo(&self) -> Vec<(SlotHandle, u32)> {
        self.in_flight
            .iter()
            .filter_map(|slot| match slot.phase {
                SlotPhase::Prefilling { tokens_remaining } => Some((
                    slot.handle,
                    tokens_remaining.min(self.prefill_chunk_tokens),
                )),
                SlotPhase::Decoding { .. } => None,
            })
            .collect()
    }

    /// Driver callback: report `n_consumed` tokens of prefill were
    /// executed against `handle`. Stale handles, wrong-phase slots, and
    /// unknown handles are silent no-ops.
    pub fn advance_after_prefill(&mut self, handle: SlotHandle, n_consumed: u32) {
        let Some(idx) = self.in_flight.iter().position(|s| s.handle == handle) else {
            return;
        };
        let slot = &mut self.in_flight[idx];
        let SlotPhase::Prefilling { tokens_remaining } = slot.phase else {
            return;
        };
        let new_remaining = tokens_remaining.saturating_sub(n_consumed);
        slot.phase = if new_remaining == 0 {
            SlotPhase::Decoding {
                tokens_produced: 0,
                max_tokens: slot.max_tokens,
            }
        } else {
            SlotPhase::Prefilling {
                tokens_remaining: new_remaining,
            }
        };
        let committed_position = slot.prompt_tokens.saturating_sub(new_remaining);
        self.trace_snapshot("committed_prefill");
        if tokens_remaining > new_remaining && crate::serve::phase_trace::enabled() {
            crate::serve::phase_trace::publish("progress", serde_json::json!({
                "slot_id":handle.slot_id.0,"generation":handle.generation,
                "source":"committed_prefill","tokens":tokens_remaining-new_remaining,
                "committed_position":committed_position}));
        }
    }

    /// Move a still-prefilling request behind its prefilling peers.
    ///
    /// This is an explicit driver callback rather than the scheduler's
    /// global default: Qwen long-context serving uses it after each bounded
    /// transaction so two cold agents alternate, while families with proven
    /// cohort/FIFO policies remain unchanged.
    pub fn yield_prefill_turn(&mut self, handle: SlotHandle) {
        let Some(index) = self.in_flight.iter().position(|slot| {
            slot.handle == handle && matches!(slot.phase, SlotPhase::Prefilling { .. })
        }) else {
            return;
        };
        let slot = self.in_flight.remove(index);
        self.in_flight.push(slot);
    }

    /// Driver callback: report that `handle` just emitted one decode
    /// token. Auto-releases when `tokens_produced >= max_tokens`. Stale
    /// handles, wrong-phase slots, and unknown handles are silent no-ops.
    pub fn advance_after_decode(&mut self, handle: SlotHandle) {
        let Some(idx) = self.in_flight.iter().position(|s| s.handle == handle) else {
            return;
        };
        let SlotPhase::Decoding {
            tokens_produced,
            max_tokens,
        } = self.in_flight[idx].phase
        else {
            return;
        };
        let new_produced = tokens_produced.saturating_add(1);
        if new_produced >= max_tokens {
            // Auto-release: bump generation, recycle id.
            let slot_id = handle.slot_id;
            self.in_flight[idx].phase = SlotPhase::Decoding {
                tokens_produced: new_produced,
                max_tokens,
            };
            let inferred = self.inferred_committed_bytes(&self.in_flight[idx]);
            self.in_flight.remove(idx);
            self.finish_slot_accounting(slot_id, inferred);
            let gen_idx = slot_id.0 as usize;
            self.slot_generations[gen_idx] = self.slot_generations[gen_idx].saturating_add(1);
            self.slot_id_free_list.push(slot_id);
            self.completed_total = self.completed_total.saturating_add(1);
        } else {
            self.in_flight[idx].phase = SlotPhase::Decoding {
                tokens_produced: new_produced,
                max_tokens,
            };
        }
        if crate::serve::phase_trace::enabled() {
            crate::serve::phase_trace::publish("progress", serde_json::json!({
                "slot_id":handle.slot_id.0,"generation":handle.generation,
                "source":"generated_publication","tokens":1,
                "committed_position":new_produced}));
        }
        self.trace_snapshot("committed_decode");
    }

    /// Cancel a queued (not-yet-promoted) request. Returns `true` if
    /// found, `false` otherwise. Does NOT affect in-flight slots.
    /// (iter-2.5 C2 fix.)
    pub fn cancel_queued(&mut self, request_id: RequestId) -> bool {
        let before = self.queue.len();
        self.queue.retain(|q| q.request_id != request_id);
        let removed = before > self.queue.len();
        if removed {
            self.completed_total = self.completed_total.saturating_add(1);
        }
        removed
    }
}

impl Scheduler for InflightBatchedScheduler {
    fn policy(&self) -> SchedulerPolicy {
        SchedulerPolicy::InflightBatched
    }

    fn admit(&mut self, mut req: AdmitRequest) -> Result<RequestSlot, AdmitError> {
        if req.kv_bytes_needed > 0 {
            req.kv_bytes_needed = req
                .kv_bytes_needed
                .saturating_add(self.fixed_kv_bytes_per_slot);
            req.prompt_kv_bytes = req
                .prompt_kv_bytes
                .saturating_add(self.fixed_kv_bytes_per_slot);
        }
        // One request can never fit if its physical demand exceeds the whole
        // shared budget. Concurrency pressure below is queueable.
        // Guarantees tune-up item 4 (2026-08-20): NEVER-fits →
        // non-retryable `KvBudgetUnsatisfiable` (→ 400, no Retry-After);
        // the aggregate retained-high-water case further down stays the
        // retryable SlotBudgetExceeded 429 (recycling relieves it).
        if self.total_kv_budget_bytes > 0 && req.kv_bytes_needed > self.total_kv_budget_bytes {
            self.rejected_unsatisfiable_total = self.rejected_unsatisfiable_total.saturating_add(1);
            return Err(AdmitError::KvBudgetUnsatisfiable {
                needed_bytes: req.kv_bytes_needed,
                budget_bytes: self.total_kv_budget_bytes,
            });
        }

        let in_flight = self.in_flight.len() as u32;
        let queued = self.queue.len() as u32;
        if in_flight >= self.max_slots && queued >= self.queue_capacity {
            self.rejected_429_total = self.rejected_429_total.saturating_add(1);
            return Err(AdmitError::QueueFull {
                queue_capacity: self.queue_capacity,
                total_admissible: self.total_admissible(),
                in_flight,
            });
        }

        let request_id = self.next_request_id();
        let admitted_at = Instant::now();
        self.admitted_total = self.admitted_total.saturating_add(1);

        // cfa-iter-C2.5 M1: dispatch on admit outcome. CompletedAtAdmit
        // (max_tokens == 0) short-circuits — no physical slot allocated,
        // no queue entry, handle: None. Other outcomes follow the
        // pre-existing in_flight-or-queue path.
        let outcome = Self::initial_admit_outcome(req.prompt_tokens, req.max_tokens);
        if matches!(outcome, InitialAdmitOutcome::CompletedAtAdmit) {
            self.completed_total = self.completed_total.saturating_add(1);
            return Ok(RequestSlot {
                request_id,
                handle: None,
                admitted_at,
                prompt_tokens: req.prompt_tokens,
                max_tokens: req.max_tokens,
            });
        }

        let selected_slot = if in_flight < self.max_slots {
            self.select_available_slot(req.kv_bytes_needed, req.preferred_slot)
        } else {
            None
        };
        let public = if let Some(slot_id) = selected_slot {
            // Admit directly to in_flight: allocate handle, set phase
            // (honouring iter-2.5 M2 for zero-prompt requests).
            self.claim_slot(slot_id, req.kv_bytes_needed);
            let generation = self.slot_generations[slot_id.0 as usize];
            let handle = SlotHandle {
                slot_id,
                generation,
            };
            let phase = match outcome {
                InitialAdmitOutcome::PhaseToPrefilling => SlotPhase::Prefilling {
                    tokens_remaining: req.prompt_tokens,
                },
                InitialAdmitOutcome::PhaseToDecoding => SlotPhase::Decoding {
                    tokens_produced: 0,
                    max_tokens: req.max_tokens,
                },
                InitialAdmitOutcome::CompletedAtAdmit => {
                    unreachable!("CompletedAtAdmit already handled by the early-return above")
                }
            };
            self.in_flight.push(InflightSlot {
                request_id,
                handle,
                admitted_at,
                prompt_tokens: req.prompt_tokens,
                max_tokens: req.max_tokens,
                kv_bytes_needed: req.kv_bytes_needed,
                prompt_kv_bytes: req.prompt_kv_bytes,
                phase,
            });
            RequestSlot {
                request_id,
                handle: Some(handle),
                admitted_at,
                prompt_tokens: req.prompt_tokens,
                max_tokens: req.max_tokens,
            }
        } else if in_flight >= self.max_slots {
            self.queue.push_back(QueuedInflightRequest {
                request_id,
                admitted_at,
                prompt_tokens: req.prompt_tokens,
                max_tokens: req.max_tokens,
                kv_bytes_needed: req.kv_bytes_needed,
                prompt_kv_bytes: req.prompt_kv_bytes,
                preferred_slot: req.preferred_slot,
            });
            RequestSlot {
                request_id,
                handle: None,
                admitted_at,
                prompt_tokens: req.prompt_tokens,
                max_tokens: req.max_tokens,
            }
        } else {
            // The request fits the shared budget in isolation, but every
            // available physical slot would grow the aggregate retained
            // high-water beyond it. The current family workers retain the
            // request payload outside this pure scheduler, so returning a
            // queued descriptor here would lose the reply/token payload at
            // promotion. Surface transient queue pressure instead. The
            // client can retry after an idle slot with sufficient high-water
            // becomes reusable; logical context is never reduced.
            self.admitted_total = self.admitted_total.saturating_sub(1);
            self.rejected_429_total = self.rejected_429_total.saturating_add(1);
            let reserved = self.reserved_high_water_bytes();
            let aggregate_needed = self
                .slot_id_free_list
                .iter()
                .copied()
                .chain(
                    (self.next_fresh_slot_id < self.max_slots)
                        .then_some(SlotId(self.next_fresh_slot_id)),
                )
                .map(|slot| {
                    reserved.saturating_add(
                        req.kv_bytes_needed
                            .saturating_sub(self.slot_high_water_bytes[slot.0 as usize]),
                    )
                })
                .min()
                .unwrap_or_else(|| reserved.saturating_add(req.kv_bytes_needed));
            return Err(AdmitError::SlotBudgetExceeded {
                needed_bytes: aggregate_needed,
                budget_bytes: self.total_kv_budget_bytes,
            });
        };
        self.trace_snapshot("admission");
        Ok(public)
    }

    fn step(&mut self) -> Result<SchedulerStep, StepError> {
        // Priority 1: promote one queued request if room. Promotion does
        // NOT short-circuit — it just adds a slot to the back of
        // `in_flight`; selection below uses first_prefilling_idx() so an
        // older mid-chunk Prefilling slot wins (iter-2.5 C3 fix).
        let _ = self.try_promote_one_queued();
        self.trace_snapshot("step_after_promotion");

        // Priority 2: find FIRST Prefilling slot in FIFO order.
        let prefill_idx = self.first_prefilling_idx();

        // Collect all Decoding handles (always batched in one forward).
        let decode_handles = self.collect_decoding_handles();

        match (prefill_idx, decode_handles.is_empty()) {
            (Some(idx), false) => {
                // Mixed: oldest Prefilling slot batched with all Decoding.
                let SlotPhase::Prefilling { tokens_remaining } = self.in_flight[idx].phase else {
                    // first_prefilling_idx only returns Prefilling slots.
                    return Err(StepError::EngineFailed(
                        "first_prefilling_idx returned non-Prefilling index — invariant violated"
                            .to_string(),
                    ));
                };
                Ok(SchedulerStep::Mixed {
                    prefill: self.in_flight[idx].handle,
                    n_prefill_tokens: tokens_remaining.min(self.prefill_chunk_tokens),
                    decode_handles,
                })
            }
            (Some(idx), true) => {
                let SlotPhase::Prefilling { tokens_remaining } = self.in_flight[idx].phase else {
                    return Err(StepError::EngineFailed(
                        "first_prefilling_idx returned non-Prefilling index — invariant violated"
                            .to_string(),
                    ));
                };
                Ok(SchedulerStep::Prefill {
                    handle: self.in_flight[idx].handle,
                    n_tokens: tokens_remaining.min(self.prefill_chunk_tokens),
                })
            }
            (None, false) => Ok(SchedulerStep::Decode {
                handles: decode_handles,
            }),
            (None, true) => Ok(SchedulerStep::Idle),
        }
    }

    fn release(&mut self, handle: SlotHandle) {
        // Stale or unknown handle — silent no-op (iter-2.5 C1).
        let Some(idx) = self.in_flight.iter().position(|s| s.handle == handle) else {
            return;
        };
        let inferred = self.inferred_committed_bytes(&self.in_flight[idx]);
        self.in_flight.remove(idx);
        self.finish_slot_accounting(handle.slot_id, inferred);
        let gen_idx = handle.slot_id.0 as usize;
        self.slot_generations[gen_idx] = self.slot_generations[gen_idx].saturating_add(1);
        self.slot_id_free_list.push(handle.slot_id);
        self.completed_total = self.completed_total.saturating_add(1);
        self.trace_snapshot("release_after_generation_advance");
        // Promotion is the responsibility of step(); not done here to
        // avoid release-vs-step double-promotion races.
    }

    fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            policy: SchedulerPolicy::InflightBatched,
            in_flight_slots: self.in_flight.len() as u32,
            queue_capacity: self.queue_capacity,
            admitted_total: self.admitted_total,
            rejected_429_total: self.rejected_429_total,
            rejected_unsatisfiable_total: self.rejected_unsatisfiable_total,
            completed_total: self.completed_total,
        }
    }
}

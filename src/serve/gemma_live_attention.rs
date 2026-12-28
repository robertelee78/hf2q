//! Gemma 4 live-resume (warm suffix) attention: the one per-sequence function
//! used by a single-slot warm prefill and by every lane of a resumed
//! multi-sequence prefill (ADR-063 Stage 2).
//!
//! A live resume appends `rows` suffix rows to a slot that already holds
//! `start` valid tokens. Row-parallel work (projections, norms, FFN/MoE, head)
//! runs once over the concatenated suffix stream in
//! `forward_prefill_batched`; this module runs attention for each sequence
//! against that sequence's own KV view, addressed as slot 0:
//!
//! * global layers append the whole suffix first (append-only storage), then
//!   attend `[0, graft + start + chunk_end)`;
//! * sliding layers stage the ring's chronological history plus the chunk's
//!   own rows, attend, and only then commit the chunk into the ring, so later
//!   suffix rows never overwrite history an earlier query reads;
//! * TQ-HB V is quantized exactly as decode stores it, and the FWHT sign undo
//!   runs once over the layer's output rows.
//!
//! Three kernels implement the attention step:
//!
//! * [`GemmaLiveKernel::TiledF16`]: compact K to dense F16, dequantize (or
//!   compact) the active V range to F16, then tiled flash attention: d256
//!   with an SWA mask and tile-skip `blk` for sliding layers (1024-query
//!   chunks), `flash_attn_prefill_f16_d512_resume` for global layers
//!   (4096-query chunks). One `batch = 1` dispatch per (sequence, chunk):
//!   no block-diagonal mask is involved.
//! * [`GemmaLiveKernel::TensorF16`] (ADR-063 gap program F1): the same
//!   compaction and F16 V expansion into a dense range whose 64-row key tiles
//!   are aligned to absolute positions, then mlx-native's tensor-API flash
//!   attention (`flash_attn_prefill_tensor_f16_d{256,512}`) reading the
//!   layer's F32 Q rows and writing its F32 output rows in place; same
//!   chunks as `TiledF16`.
//! * [`GemmaLiveKernel::VecHybrid`]: `flash_attn_vec_hybrid_batched`, one
//!   decode-style threadgroup per (query, head), in 256-query chunks split
//!   at the 512/1024 cache-length buckets.
//!
//! Transient scratch of the tensor route. Sliding layers stage at most one
//! window of history plus the chunk, so their scratch is bounded by the
//! suffix rows. Global layers attend the whole history: the dense F16 K and V
//! copies cost `4 · nkv · hd` bytes per key, the additive mask
//! `2 · rows · keys` bytes and its tile classification (`blk`) one byte per
//! tile of queries-per-threadgroup × 64 keys. [`LiveScratch`] keeps that history-proportional
//! part bounded for one forward: a sequence's dense K/V are built once per
//! global layer, its queries run in sub-chunks whose mask stays under
//! [`TENSOR_GLOBAL_MASK_BYTES_MAX`], and the forward waits for the GPU
//! before it would hold more than [`TENSOR_GLOBAL_SCRATCH_BUDGET_BYTES`] of
//! submitted global scratch. Every buffer the global path allocates is
//! accounted at its exact size: both dense copies, each mask and each `blk`
//! buffer (`tensor_global_envelope_bytes`, used by the tests, is the
//! resulting bound). Sub-chunks start on threadgroup boundaries and
//! the waits only order work, so every output bit equals the unsplit route.
//!
//! Everything that reaches a kernel is a function of the sequence alone
//! (its rows, start, KV view and Q/K/V rows), so a lane of a joint cohort is
//! bitwise equal to the same sequence prefilled alone whenever both resolve
//! the same kernel. [`LiveRoute`] guarantees that: a single-slot resume and
//! every multi-sequence lane resolve the one warm route.
use std::ffi::OsStr;

use anyhow::Result;
use mlx_native::{DType, GraphExecutor, GraphSession, KernelRegistry, MlxBuffer, MlxDevice};

use crate::inference::models::gemma4::{GemmaLiveKernel, HybridKvBuffers};
use crate::inference::models::route_default::{is_kill_spelling, Resolved, RouteSource};
use crate::serve::forward_prefill::GEMMA_SLOT_BATCHED_PREFILL_MIN_TOKENS;

/// Vec-hybrid query chunk: bounds the attention scratch while keeping every
/// dispatch in a single hybrid-kernel scheduling bucket.
pub(crate) const VEC_QUERY_CHUNK: usize = 256;
/// Tiled sliding-layer query chunk: one sliding window of queries, so the
/// ring stage (`cap - 1` history rows plus the chunk) holds every key any
/// chunk query can see.
pub(crate) const TILED_SLIDING_QUERY_CHUNK: usize = 1024;
/// Tiled global-layer query chunk. It equals the Gemma 4 transaction row
/// cap: slot-aware warm prefills and installed lanes never exceed it, and
/// SerialFifo rejects Gemma prompts above it
/// (`validate_serial_prefill_family`), so in serving every sequence takes one
/// global chunk. The split only guards direct callers of the live resume
/// against unbounded F16 Q/O scratch.
pub(crate) const TILED_GLOBAL_QUERY_CHUNK: usize = 4096;
/// Warm suffixes shorter than this keep the vec-hybrid kernel under
/// [`GemmaLiveKernel::TiledF16`]: below the 32-token batched-prefill
/// containment boundary (ADR-040, 2026-08-14 tiny-prefill fault) the tiled
/// route has no serving evidence, and the joint cohort never admits such a
/// lane.
pub(crate) const WARM_TILED_MIN_ROWS: usize = GEMMA_SLOT_BATCHED_PREFILL_MIN_TOKENS;

/// Largest additive mask of one tensor global-layer dispatch. A sequence's
/// queries split into sub-chunks under it; 64 MiB leaves a 4,096-row suffix
/// unsplit up to 8,192 keys.
pub(crate) const TENSOR_GLOBAL_MASK_BYTES_MAX: u64 = 64 << 20;
/// Submitted-but-unfinished global-layer tensor scratch one forward may hold
/// before it waits for the GPU. One sequence's dense K/V of one layer may
/// exceed it alone (4 KiB per key on Gemma 4 26B-A4B: 1 GiB at 262,144
/// keys); the forward then holds that one pair plus one mask.
pub(crate) const TENSOR_GLOBAL_SCRATCH_BUDGET_BYTES: u64 = 512 << 20;

/// Limits of the tensor route's history-proportional scratch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TensorScratchLimits {
    pub(crate) mask_bytes: u64,
    pub(crate) budget_bytes: u64,
}

impl TensorScratchLimits {
    pub(crate) const SERVING: Self = Self {
        mask_bytes: TENSOR_GLOBAL_MASK_BYTES_MAX,
        budget_bytes: TENSOR_GLOBAL_SCRATCH_BUDGET_BYTES,
    };
}

/// What one forward's [`LiveScratch`] did.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct LiveScratchStats {
    /// GPU waits taken to release submitted scratch.
    pub(crate) waits: u32,
    /// Largest accounted global-layer tensor scratch alive at once.
    pub(crate) peak_bytes: u64,
}

/// Accounting of the tensor route's global-layer scratch across one forward.
///
/// `held` is scratch the encoder still owns (a sequence's dense K/V while
/// its sub-chunks run); `submitted` is scratch whose owner dropped it but
/// whose command buffers may not have finished, so Metal still holds it.
/// Before admitting more than the budget the forward finishes the session
/// (a full GPU wait) and continues in a fresh one, which releases everything
/// submitted. The accounting assumes no command buffer finishes on its own,
/// so it is an upper bound.
pub(crate) struct LiveScratch<'e> {
    exec: &'e GraphExecutor,
    limits: TensorScratchLimits,
    /// False while the layer's session cannot be split (recorded graph
    /// sessions of `HF2Q_GRAPH_OPT_PREFILL=1`): an admission that would
    /// need a wait is then an error, so the bound holds by refusal.
    can_wait: bool,
    held: u64,
    submitted: u64,
    stats: LiveScratchStats,
}

impl<'e> LiveScratch<'e> {
    pub(crate) fn new(exec: &'e GraphExecutor) -> Self {
        let limits = TensorScratchLimits::SERVING;
        Self {
            exec,
            limits,
            can_wait: true,
            held: 0,
            submitted: 0,
            stats: LiveScratchStats::default(),
        }
    }

    /// Whether the current layer's session may be finished and reopened.
    pub(crate) fn set_can_wait(&mut self, can_wait: bool) {
        self.can_wait = can_wait;
    }

    /// The layer boundary waited for the GPU: nothing submitted remains.
    pub(crate) fn layer_finished(&mut self) {
        self.submitted = 0;
    }

    fn admit(&mut self, s: &mut GraphSession<'e>, bytes: u64, held: bool) -> Result<()> {
        if self.submitted > 0
            && self
                .held
                .saturating_add(self.submitted)
                .saturating_add(bytes)
                > self.limits.budget_bytes
        {
            // A recorded session cannot be finished mid-layer, so nothing
            // submitted can be released: refuse rather than exceed the
            // bound. Model load keeps the tensor route off recorded
            // sessions (`admit_recorded_prefill`), so this is the invariant
            // behind that guard, not a serving path.
            anyhow::ensure!(
                self.can_wait,
                "live tensor attention would hold {} bytes of global-layer scratch (budget {}) in \
                 a recorded prefill session ({GRAPH_OPT_PREFILL_ENV}=1), which cannot be drained",
                self.held
                    .saturating_add(self.submitted)
                    .saturating_add(bytes),
                self.limits.budget_bytes
            );
            if crate::serve::gemma_prefill_catsplit::enabled() {
                // Keep the warm-prefill split's attention time whole.
                crate::serve::gemma_prefill_catsplit::boundary(
                    s,
                    self.exec,
                    crate::serve::gemma_prefill_catsplit::Cat::Attention,
                )?;
            } else {
                let fresh = self
                    .exec
                    .begin()
                    .map(crate::inference::native_observation::session)
                    .map_err(|e| anyhow::anyhow!("live tensor scratch re-begin: {e}"))?;
                std::mem::replace(s, fresh)
                    .finish()
                    .map_err(|e| anyhow::anyhow!("live tensor scratch wait: {e}"))?;
            }
            self.submitted = 0;
            self.stats.waits += 1;
        }
        if held {
            self.held = self.held.saturating_add(bytes);
        } else {
            self.submitted = self.submitted.saturating_add(bytes);
        }
        self.stats.peak_bytes = self
            .stats
            .peak_bytes
            .max(self.held.saturating_add(self.submitted));
        Ok(())
    }

    /// The encoder dropped `bytes` of held scratch; Metal keeps it until
    /// the command buffers that use it finish.
    fn release(&mut self, bytes: u64) {
        self.held = self.held.saturating_sub(bytes);
        self.submitted = self.submitted.saturating_add(bytes);
    }
}

impl Drop for LiveScratch<'_> {
    fn drop(&mut self) {
        if self.stats.waits > 0 {
            tracing::debug!(
                waits = self.stats.waits,
                peak_bytes = self.stats.peak_bytes,
                "Gemma live tensor attention waited to bound its global-layer scratch"
            );
        }
    }
}

/// Query rows per tensor global-layer dispatch of a sequence whose padded
/// key count is `kv_pad`: the largest multiple of the kernel's queries per
/// threadgroup (`bq`) whose `[rows, kv_pad]` F16 mask stays under
/// `mask_bytes`, at least `bq` and at most [`TILED_GLOBAL_QUERY_CHUNK`]. A
/// function of the sequence's own keys, so a lane splits exactly as the
/// same sequence alone.
fn tensor_global_query_rows(kv_pad: usize, bq: usize, mask_bytes: u64) -> usize {
    let row_bytes = (kv_pad as u64)
        .saturating_mul(DType::F16.size_of() as u64)
        .max(1);
    let rows = usize::try_from(mask_bytes / row_bytes).unwrap_or(usize::MAX);
    (rows / bq * bq).clamp(bq, TILED_GLOBAL_QUERY_CHUNK)
}

pub(crate) const WARM_TILED_ATTENTION_ENV: &str = "HF2Q_GEMMA_WARM_TILED_ATTENTION";
/// Development flag that records each prefill layer's session for the
/// fusion pass. A recorded session cannot be finished mid-layer, so the
/// tensor route's scratch could not be drained under it.
pub(crate) const GRAPH_OPT_PREFILL_ENV: &str = "HF2Q_GRAPH_OPT_PREFILL";
/// Unset default: the tensor-API route of the Gemma 4 release gate (ADR-063
/// Q4-GEMMA-ATTN, campaign `q4-gemma-release-gate-max40-v3`). The tiled F16
/// route stays opt-in: under a four-agent cohort it moved a lane's decision
/// logits enough to change its greedy choice at a 1.5-nat solo margin
/// (quality gate, 2026-11-01).
const WARM_ATTENTION_DEFAULT: GemmaLiveKernel = GemmaLiveKernel::TensorF16;
/// Kill-switch route (`0`/`off`/`false`), and the route an unset switch
/// falls back to on a device without the Metal tensor API.
const WARM_ATTENTION_STOCK: GemmaLiveKernel = GemmaLiveKernel::VecHybrid;

/// `tensor` selects the gap-program F1 route `TensorF16` (also the unset
/// default), `1`/`on`/`true` `TiledF16`, `0`/`off`/`false`/`stock`
/// vec-hybrid; anything else is an error.
fn parse_warm_tiled_switch(
    raw: Option<&OsStr>,
) -> std::result::Result<Resolved<GemmaLiveKernel>, String> {
    let raw = raw
        .map(|raw| {
            raw.to_str()
                .ok_or_else(|| format!("{WARM_TILED_ATTENTION_ENV} is not valid UTF-8"))
        })
        .transpose()?;
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(Resolved::default_value(WARM_ATTENTION_DEFAULT));
    };
    match raw.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" => Ok(Resolved::environment(GemmaLiveKernel::TiledF16)),
        "tensor" => Ok(Resolved::environment(GemmaLiveKernel::TensorF16)),
        value if is_kill_spelling(value) => Ok(Resolved::environment(WARM_ATTENTION_STOCK)),
        _ => Err(format!(
            "{WARM_TILED_ATTENTION_ENV} must be tensor, 1/on/true or 0/off/false/stock, got {raw:?}"
        )),
    }
}

/// Keeps the tensor route off recorded prefill sessions
/// (`HF2Q_GRAPH_OPT_PREFILL=1`), where its global-layer scratch could not be
/// bounded: the unset default serves vec-hybrid instead, and an explicit
/// `tensor` is refused at load rather than silently replaced or left
/// unbounded. Every other kernel and every non-recorded process is
/// unchanged.
fn admit_recorded_prefill(
    resolved: Resolved<GemmaLiveKernel>,
    recorded: bool,
) -> std::result::Result<Resolved<GemmaLiveKernel>, String> {
    if !recorded || resolved.value != GemmaLiveKernel::TensorF16 {
        return Ok(resolved);
    }
    match resolved.source {
        RouteSource::Default => Ok(Resolved::fallback(WARM_ATTENTION_STOCK)),
        _ => Err(format!(
            "{WARM_TILED_ATTENTION_ENV}=tensor is incompatible with {GRAPH_OPT_PREFILL_ENV}=1: a \
             recorded prefill session cannot be drained, so the tensor route's scratch would \
             not be bounded. Unset one of them"
        )),
    }
}

/// Outcome of probing the tensor warm attention pipelines on a device.
#[derive(Clone, Debug, Eq, PartialEq)]
enum TensorProbe {
    /// Both head-dim pipelines build.
    Available,
    /// The toolchain or device lacks the Metal tensor API: a capability the
    /// host does not have.
    MissingApi(String),
    /// A pipeline failed to build for another reason on a device that has
    /// the API: a defect, never reported as a missing capability. Carries
    /// the probe's error.
    BuildFailed(String),
}

/// Applies the device probe to a resolved switch. Only the tensor route is
/// probed. An unset switch falls back to vec-hybrid only when the host lacks
/// the tensor API. A pipeline build defect refuses the load under both the
/// default and an explicit `tensor`, preserving the probe's error.
fn admit_warm_kernel(
    resolved: Resolved<GemmaLiveKernel>,
    probe: impl FnOnce() -> TensorProbe,
) -> std::result::Result<(Resolved<GemmaLiveKernel>, TensorProbe), String> {
    if resolved.value != GemmaLiveKernel::TensorF16 {
        return Ok((resolved, TensorProbe::Available));
    }
    let outcome = probe();
    match (&outcome, resolved.source) {
        (TensorProbe::Available, _) => Ok((resolved, outcome)),
        (TensorProbe::MissingApi(_), RouteSource::Default) => {
            Ok((Resolved::fallback(WARM_ATTENTION_STOCK), outcome))
        }
        (TensorProbe::MissingApi(reason), _) => Err(format!(
            "{WARM_TILED_ATTENTION_ENV}=tensor cannot run on this host: {reason}. Unset it for \
             the automatic route (vec-hybrid here) or set 0 for vec-hybrid"
        )),
        (TensorProbe::BuildFailed(error), _) => Err(format!(
            "{WARM_TILED_ATTENTION_ENV}: the tensor warm attention pipeline failed to \
             build on a device that has the Metal tensor API (a defect, not a missing \
             capability): {error}"
        )),
    }
}

/// Probes both tensor-API warm attention pipelines on `device`. mlx-native
/// answers `Ok(false)` only for a missing tensor API; any other compile
/// failure is an error and stays one here.
fn probe_tensor_route(registry: &mut KernelRegistry, device: &MlxDevice) -> TensorProbe {
    use mlx_native::ops::flash_attn_prefill_tensor::flash_attn_prefill_tensor_available;
    for head_dim in [256, 512] {
        match flash_attn_prefill_tensor_available(registry, device, head_dim) {
            Ok(true) => {}
            Ok(false) => {
                return TensorProbe::MissingApi(format!(
                "the Metal tensor API is unavailable for the d{head_dim} warm attention pipeline"
            ))
            }
            Err(error) => {
                return TensorProbe::BuildFailed(format!(
                    "d{head_dim} tensor warm attention pipeline: {error}"
                ))
            }
        }
    }
    TensorProbe::Available
}

/// Kernel for warm live-resume attention (single-slot resumes, joint warm
/// cohorts and installed long-prompt lanes), resolved once per model load
/// from `HF2Q_GEMMA_WARM_TILED_ATTENTION`. Unset selects the tensor-API
/// route where the host supports it and vec-hybrid otherwise. An invalid
/// value refuses the load: a mistyped kill switch must never serve the
/// route it was meant to turn off.
pub(crate) fn warm_live_kernel_from_env(
    registry: &mut KernelRegistry,
    device: &MlxDevice,
) -> Result<Resolved<GemmaLiveKernel>> {
    let raw = std::env::var_os(WARM_TILED_ATTENTION_ENV);
    let resolved = parse_warm_tiled_switch(raw.as_deref()).map_err(anyhow::Error::msg)?;
    let recorded = std::env::var(GRAPH_OPT_PREFILL_ENV).as_deref() == Ok("1");
    let unguarded = resolved;
    let resolved = admit_recorded_prefill(resolved, recorded).map_err(anyhow::Error::msg)?;
    if resolved != unguarded {
        tracing::warn!(
            kernel = ?resolved.value,
            "Gemma warm live attention default is not used with HF2Q_GRAPH_OPT_PREFILL=1 \
             (recorded prefill sessions cannot bound its scratch); using the stock kernel"
        );
    }
    let (kernel, probe) = admit_warm_kernel(resolved, || probe_tensor_route(registry, device))
        .map_err(anyhow::Error::msg)?;
    match &probe {
        TensorProbe::Available => {}
        TensorProbe::MissingApi(reason) => tracing::warn!(
            reason,
            kernel = ?kernel.value,
            "Gemma warm live attention default is unavailable; using the stock kernel"
        ),
        TensorProbe::BuildFailed(_) => unreachable!("pipeline defects refuse admission"),
    }
    tracing::info!(
        kernel = ?kernel.value,
        source = kernel.source.as_str(),
        "Gemma warm live attention kernel"
    );
    Ok(kernel)
}

/// Attention route of one live-resume forward: the model's warm kernel, with
/// suffixes under [`WARM_TILED_MIN_ROWS`] on `VecHybrid`. Single-slot
/// resumes and every multi-sequence lane take this one route.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LiveRoute {
    kernel: GemmaLiveKernel,
}

impl LiveRoute {
    pub(crate) fn resolve(warm_kernel: GemmaLiveKernel) -> Self {
        Self {
            kernel: warm_kernel,
        }
    }

    pub(crate) fn seq_kernel(self, rows: usize) -> GemmaLiveKernel {
        match self.kernel {
            GemmaLiveKernel::TiledF16 if rows >= WARM_TILED_MIN_ROWS => GemmaLiveKernel::TiledF16,
            GemmaLiveKernel::TensorF16 if rows >= WARM_TILED_MIN_ROWS => GemmaLiveKernel::TensorF16,
            _ => GemmaLiveKernel::VecHybrid,
        }
    }

    pub(crate) fn uses_vec(self, spans: &[LiveSpan]) -> bool {
        spans
            .iter()
            .any(|span| self.seq_kernel(span.rows) == GemmaLiveKernel::VecHybrid)
    }

    /// Prefill banner fragment.
    pub(crate) fn label(self) -> &'static str {
        match self.kernel {
            GemmaLiveKernel::VecHybrid => "vec-hybrid",
            GemmaLiveKernel::TiledF16 => "tiled-f16 (vec-hybrid below 32 rows)",
            GemmaLiveKernel::TensorF16 => "tensor-f16 (vec-hybrid below 32 rows)",
        }
    }
}

/// Rows of one sequence inside the concatenated suffix stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LiveSpan {
    /// First row in the concatenated stream.
    pub(crate) offset: usize,
    pub(crate) rows: usize,
    /// Prompt-indexed position of the first suffix row (cached tokens).
    pub(crate) start: usize,
}

/// One sequence's KV view of the current layer plus its stream rows.
pub(crate) struct LiveSeq<'a> {
    pub(crate) kv: &'a HybridKvBuffers,
    pub(crate) span: LiveSpan,
}

fn vec_query_chunk_len(start_pos: usize, remaining: usize) -> usize {
    let mut len = remaining.min(VEC_QUERY_CHUNK);
    for boundary in [512usize, 1024usize] {
        if start_pos < boundary && start_pos.saturating_add(len) > boundary {
            len = boundary - start_pos;
            break;
        }
    }
    len.max(1)
}

fn chunk_len(kernel: GemmaLiveKernel, is_ring: bool, start_pos: usize, remaining: usize) -> usize {
    match kernel {
        GemmaLiveKernel::VecHybrid => vec_query_chunk_len(start_pos, remaining),
        GemmaLiveKernel::TiledF16 | GemmaLiveKernel::TensorF16 if is_ring => {
            remaining.min(TILED_SLIDING_QUERY_CHUNK)
        }
        GemmaLiveKernel::TiledF16 | GemmaLiveKernel::TensorF16 => {
            remaining.min(TILED_GLOBAL_QUERY_CHUNK)
        }
    }
}

/// `(local_start, len)` query chunks of a sequence that starts at absolute
/// prompt position `start`.
fn chunks(
    kernel: GemmaLiveKernel,
    is_ring: bool,
    start: usize,
    rows: usize,
) -> impl Iterator<Item = (usize, usize)> {
    let mut local = 0usize;
    std::iter::from_fn(move || {
        if local >= rows {
            return None;
        }
        let len = chunk_len(kernel, is_ring, start + local, rows - local);
        let chunk = (local, len);
        local += len;
        Some(chunk)
    })
}

/// Query rows a sliding-layer stage holds after its `cap - 1` history rows.
fn stage_query_rows(kernel: GemmaLiveKernel, rows: usize) -> usize {
    rows.min(match kernel {
        GemmaLiveKernel::VecHybrid => VEC_QUERY_CHUNK,
        GemmaLiveKernel::TiledF16 | GemmaLiveKernel::TensorF16 => TILED_SLIDING_QUERY_CHUNK,
    })
}

/// Logical query offset inside a chronological sliding-cache stage. The
/// stage copies up to `cache_capacity - 1` history rows before the chunk;
/// capping at the model sliding-window size instead would point long
/// linear-resume queries at the wrong staged rows.
fn stage_history_len(absolute_start: usize, cache_capacity: usize) -> usize {
    absolute_start.min(cache_capacity.saturating_sub(1))
}

/// Keys a chunk attends and the absolute key index of its first query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ChunkKeys {
    kv_seq_len: usize,
    query_offset: usize,
}

fn chunk_keys(
    is_ring: bool,
    cache_capacity: usize,
    graft_len: usize,
    absolute_start: usize,
    len: usize,
) -> ChunkKeys {
    // Sliding rings are prompt-indexed and never hold graft rows; global
    // rows are absolute, graft rows first (ADR-059).
    let query_offset = if is_ring {
        stage_history_len(absolute_start, cache_capacity)
    } else {
        graft_len + absolute_start
    };
    ChunkKeys {
        kv_seq_len: query_offset + len,
        query_offset,
    }
}

/// Fill the vec-hybrid sliding-stage query positions of `span`.
fn fill_vec_stage_positions(values: &mut [u32], span: LiveSpan, cache_capacity: usize) {
    for (local_start, len) in chunks(GemmaLiveKernel::VecHybrid, true, span.start, span.rows) {
        let history = stage_history_len(span.start + local_start, cache_capacity);
        let base = span.offset + local_start;
        for (local, value) in values[base..base + len].iter_mut().enumerate() {
            *value = (history + local) as u32;
        }
    }
}

/// Per-forward inputs of the vec-hybrid kernel: per-row slot ids (always
/// view slot 0), per-row sliding-stage positions and the split-K scratch.
pub(crate) struct LiveVecScratch {
    slot_ids: MlxBuffer,
    stage_positions: MlxBuffer,
    tmp: MlxBuffer,
}

impl LiveVecScratch {
    /// `None` when no sequence of this forward takes the vec-hybrid kernel.
    pub(crate) fn alloc(
        dev: &MlxDevice,
        route: LiveRoute,
        spans: &[LiveSpan],
        sliding_capacity: usize,
        total_rows: usize,
        nh: usize,
        max_hd: usize,
    ) -> Result<Option<Self>> {
        if !route.uses_vec(spans) {
            return Ok(None);
        }
        let alloc_u32 = |name: &str| -> Result<MlxBuffer> {
            dev.alloc_buffer(total_rows * 4, DType::U32, vec![total_rows])
                .map_err(|e| anyhow::anyhow!("batched live {name}: {e}"))
        };
        let mut slot_ids = alloc_u32("slot ids")?;
        slot_ids
            .as_mut_slice::<u32>()
            .map_err(|e| anyhow::anyhow!("live slot ids write: {e}"))?
            .fill(0);
        let mut stage_positions = alloc_u32("stage positions")?;
        {
            let values = stage_positions
                .as_mut_slice::<u32>()
                .map_err(|e| anyhow::anyhow!("live stage positions write: {e}"))?;
            for &span in spans {
                fill_vec_stage_positions(values, span, sliding_capacity);
            }
        }
        let chunk_queries = total_rows.min(VEC_QUERY_CHUNK);
        let tmp_bytes = mlx_native::ops::flash_attn_vec_tq_hb::tmp_buffer_bytes(
            (chunk_queries * nh) as u32,
            max_hd as u32,
        );
        let tmp = dev
            .alloc_buffer(tmp_bytes, DType::F32, vec![tmp_bytes / 4])
            .map_err(|e| anyhow::anyhow!("batched live sdpa tmp: {e}"))?;
        Ok(Some(Self {
            slot_ids,
            stage_positions,
            tmp,
        }))
    }
}

/// Layer-wide inputs of the live attention.
pub(crate) struct LiveLayer<'a> {
    pub(crate) layer_idx: usize,
    pub(crate) nh: usize,
    pub(crate) nkv: usize,
    pub(crate) hd: usize,
    pub(crate) sliding_window: u32,
    pub(crate) graft_len: usize,
    pub(crate) tq_scale_factor_d512: f32,
    pub(crate) tq_codebook_bits: u32,
    /// Normed, RoPE'd Q of every stream row, `[rows, nh, hd]` F32.
    pub(crate) q: &'a MlxBuffer,
    /// Normed K / V of every stream row, `[rows, nkv, hd]` F32.
    pub(crate) k: &'a MlxBuffer,
    pub(crate) v: &'a MlxBuffer,
    /// Attention output, `[rows, nh, hd]` F32.
    pub(crate) out: &'a MlxBuffer,
    /// Absolute (graft-shifted) RoPE position of every stream row.
    pub(crate) positions: &'a MlxBuffer,
    pub(crate) vec: Option<&'a LiveVecScratch>,
    /// Rows of the whole stream (the FWHT undo extent).
    pub(crate) total_rows: usize,
}

/// Encode one layer's live attention for every sequence, then the FWHT sign
/// undo. A single-slot resume passes one sequence; a multi-sequence resume
/// passes each lane's own slot view.
pub(crate) fn encode_live_layer_attention<'a, 'e>(
    s: &mut GraphSession<'e>,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    layer: &LiveLayer<'_>,
    route: LiveRoute,
    seqs: impl IntoIterator<Item = LiveSeq<'a>>,
    scratch: &mut LiveScratch<'e>,
) -> Result<()> {
    let mut packed_v: Option<bool> = None;
    for seq in seqs {
        let seq_packed = seq.kv.v_packed.dtype() != DType::F16;
        anyhow::ensure!(
            *packed_v.get_or_insert(seq_packed) == seq_packed,
            "live attention L{}: sequences disagree on the V storage dtype",
            layer.layer_idx
        );
        encode_live_seq(
            s,
            reg,
            dev,
            layer,
            &seq,
            route.seq_kernel(seq.span.rows),
            scratch,
        )?;
    }
    if packed_v == Some(true) {
        s.barrier_between(&[layer.out], &[layer.out]);
        mlx_native::ops::fwht_standalone::dispatch_fwht_sign_undo_f32(
            s.encoder_mut(),
            reg,
            dev.metal_device(),
            layer.out,
            (layer.total_rows * layer.nh) as u32,
            layer.hd as u32,
        )
        .map_err(|e| anyhow::anyhow!("live hybrid FWHT undo L{}: {e}", layer.layer_idx))?;
    }
    Ok(())
}

/// Chronological sliding stage: up to `cap - 1` history rows plus one chunk.
struct RingStage {
    k: MlxBuffer,
    v: MlxBuffer,
    norms: MlxBuffer,
    capacity: usize,
}

impl RingStage {
    fn alloc(
        dev: &MlxDevice,
        kv: &HybridKvBuffers,
        nkv: usize,
        hd: usize,
        query_rows: usize,
        layer_idx: usize,
    ) -> Result<Self> {
        let capacity = kv.capacity.saturating_sub(1) + query_rows;
        let norms_per_pos = kv.norms_per_pos;
        anyhow::ensure!(
            capacity > 0 && norms_per_pos > 0,
            "live ring stage L{layer_idx} has invalid shape"
        );
        let v_dtype = kv.v_packed.dtype();
        // SAFETY: every chunk initializes the history + suffix prefix it
        // reads before any attention dispatch; tail rows are never read.
        // F16-V attention never reads the norms.
        let k = unsafe {
            dev.alloc_buffer_for_overwrite(
                nkv * capacity * hd * DType::F16.size_of(),
                DType::F16,
                vec![nkv, capacity, hd],
            )
        }
        .map_err(|e| anyhow::anyhow!("live ring stage K L{layer_idx}: {e}"))?;
        let v = unsafe {
            dev.alloc_buffer_for_overwrite(
                nkv * capacity * hd * v_dtype.size_of(),
                v_dtype,
                vec![nkv, capacity, hd],
            )
        }
        .map_err(|e| anyhow::anyhow!("live ring stage V L{layer_idx}: {e}"))?;
        let norms = unsafe {
            dev.alloc_buffer_for_overwrite(
                nkv * capacity * norms_per_pos * DType::F32.size_of(),
                DType::F32,
                vec![nkv, capacity, norms_per_pos],
            )
        }
        .map_err(|e| anyhow::anyhow!("live ring stage norms L{layer_idx}: {e}"))?;
        Ok(Self {
            k,
            v,
            norms,
            capacity,
        })
    }
}

/// Write `len` stream rows starting at `src_row` into `dst` rows
/// `[dst_pos, dst_pos + len)` of a `[nkv, capacity, hd]` cache: K as F16, V
/// as F16 or TQ-HB (`ring` selects the ring-wrapping quantize write).
#[allow(clippy::too_many_arguments)]
fn write_kv_rows(
    s: &mut GraphSession<'_>,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    layer: &LiveLayer<'_>,
    (k, v, norms): (&MlxBuffer, &MlxBuffer, &MlxBuffer),
    capacity: usize,
    dst_pos: usize,
    len: usize,
    src_row: usize,
    ring: bool,
    what: &str,
) -> Result<()> {
    let metal_dev = dev.metal_device();
    let (nkv, hd, layer_idx) = (layer.nkv as u32, layer.hd as u32, layer.layer_idx);
    mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy_seq_f32_to_f16(
        s.encoder_mut(),
        reg,
        metal_dev,
        layer.k,
        k,
        nkv,
        hd,
        capacity as u32,
        dst_pos as u32,
        len as u32,
        src_row as u32,
    )
    .map_err(|e| anyhow::anyhow!("live {what} K L{layer_idx}: {e}"))?;
    if v.dtype() == DType::F16 {
        mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy_seq_f32_to_f16(
            s.encoder_mut(),
            reg,
            metal_dev,
            layer.v,
            v,
            nkv,
            hd,
            capacity as u32,
            dst_pos as u32,
            len as u32,
            src_row as u32,
        )
        .map_err(|e| anyhow::anyhow!("live {what} V L{layer_idx}: {e}"))?;
    } else {
        mlx_native::ops::hadamard_quantize_kv::dispatch_hadamard_quantize_kv_hb_seq(
            s.encoder_mut(),
            reg,
            metal_dev,
            layer.v,
            v,
            norms,
            nkv,
            hd,
            capacity as u32,
            dst_pos as u32,
            len as u32,
            src_row as u32,
            ring,
            layer.tq_scale_factor_d512,
            layer.tq_codebook_bits,
        )
        .map_err(|e| anyhow::anyhow!("live {what} FWHT V L{layer_idx}: {e}"))?;
    }
    Ok(())
}

/// Copy the `history` rows ending at logical position `logical_end` of a
/// head-major `[nkv, src_capacity, row]` ring into rows `[0, history)` of a
/// head-major `[nkv, dst_capacity, row]` buffer, chronologically.
#[allow(clippy::too_many_arguments)]
fn linearize_rows(
    s: &mut GraphSession<'_>,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    (src, dst): (&MlxBuffer, &MlxBuffer),
    nkv: usize,
    (src_capacity, dst_capacity): (usize, usize),
    (history, logical_end): (usize, usize),
    row_bytes: usize,
    layer_idx: usize,
    what: &str,
) -> Result<()> {
    mlx_native::ops::kv_cache_copy::dispatch_kv_cache_linearize_ring_bytes(
        s.encoder_mut(),
        reg,
        dev.metal_device(),
        src,
        dst,
        nkv as u32,
        src_capacity as u32,
        dst_capacity as u32,
        history as u32,
        logical_end as u32,
        row_bytes as u32,
    )
    .map_err(|e| anyhow::anyhow!("live {what} L{layer_idx}: {e}"))
}

fn encode_live_seq<'e>(
    s: &mut GraphSession<'e>,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    layer: &LiveLayer<'_>,
    seq: &LiveSeq<'_>,
    kernel: GemmaLiveKernel,
    scratch: &mut LiveScratch<'e>,
) -> Result<()> {
    let kv = seq.kv;
    let span = seq.span;
    let (cap, is_ring, layer_idx) = (kv.capacity, kv.is_sliding, layer.layer_idx);
    let (nkv, hd) = (layer.nkv, layer.hd);
    let row_elems = layer.nh * hd;
    let kv_bufs = (&kv.k, &kv.v_packed, &kv.v_norms);

    // Global storage is append-only: the whole suffix lands before its
    // queries run. Its write position is absolute (graft rows first).
    if !is_ring {
        let write_start = layer.graft_len + span.start;
        anyhow::ensure!(
            write_start + span.rows <= cap,
            "live global KV overflow L{layer_idx}: start={write_start} len={} cap={cap}",
            span.rows
        );
        s.barrier_between(&[layer.k, layer.v], &[&kv.k, &kv.v_packed, &kv.v_norms]);
        write_kv_rows(
            s,
            reg,
            dev,
            layer,
            kv_bufs,
            cap,
            write_start,
            span.rows,
            span.offset,
            false,
            "global append",
        )?;
    }

    if !is_ring && kernel == GemmaLiveKernel::TensorF16 {
        return encode_tensor_global_seq(s, reg, dev, layer, seq, scratch);
    }

    let stage = if is_ring {
        Some(RingStage::alloc(
            dev,
            kv,
            nkv,
            hd,
            stage_query_rows(kernel, span.rows),
            layer_idx,
        )?)
    } else {
        None
    };
    for (local_start, len) in chunks(kernel, is_ring, span.start, span.rows) {
        let stream_row = span.offset + local_start;
        let absolute_start = span.start + local_start;
        let keys = chunk_keys(is_ring, cap, layer.graft_len, absolute_start, len);
        let q = layer
            .q
            .slice_view((stream_row * row_elems * 4) as u64, len * row_elems);
        let out = layer
            .out
            .slice_view((stream_row * row_elems * 4) as u64, len * row_elems);
        let (attn_k, attn_v, attn_norms, kv_capacity) = if let Some(stage) = stage.as_ref() {
            let history = keys.query_offset;
            // The stage copies this chunk's suffix rows out of the normed
            // K/V stream, so declare those reads too: the head norm/RoPE that
            // writes them may still be in the current concurrent group.
            s.barrier_between(
                &[&kv.k, &kv.v_packed, &kv.v_norms, layer.k, layer.v],
                &[&stage.k, &stage.v, &stage.norms],
            );
            let rings = (cap, stage.capacity);
            let range = (history, absolute_start);
            let f16_row = hd * DType::F16.size_of();
            let v_row = hd * kv.v_packed.dtype().size_of();
            let (k_pair, v_pair) = ((&kv.k, &stage.k), (&kv.v_packed, &stage.v));
            linearize_rows(
                s, reg, dev, k_pair, nkv, rings, range, f16_row, layer_idx, "stage K",
            )?;
            linearize_rows(
                s, reg, dev, v_pair, nkv, rings, range, v_row, layer_idx, "stage V",
            )?;
            if kv.v_packed.dtype() != DType::F16 {
                let norm_row = kv.norms_per_pos * DType::F32.size_of();
                let norms = (&kv.v_norms, &stage.norms);
                linearize_rows(
                    s,
                    reg,
                    dev,
                    norms,
                    nkv,
                    rings,
                    range,
                    norm_row,
                    layer_idx,
                    "stage norms",
                )?;
            }
            write_kv_rows(
                s,
                reg,
                dev,
                layer,
                (&stage.k, &stage.v, &stage.norms),
                stage.capacity,
                history,
                len,
                stream_row,
                false,
                "ring stage suffix",
            )?;
            (&stage.k, &stage.v, &stage.norms, stage.capacity)
        } else {
            (&kv.k, &kv.v_packed, &kv.v_norms, cap)
        };

        match kernel {
            GemmaLiveKernel::TiledF16 => encode_tiled_chunk(
                s,
                reg,
                dev,
                layer,
                (attn_k, attn_v, attn_norms),
                kv_capacity,
                is_ring,
                keys,
                len,
                &q,
                &out,
            )?,
            GemmaLiveKernel::TensorF16 => {
                // Absolute position of dense row 0 (the stage starts at the
                // oldest staged history row; global rows are absolute).
                let first_key_abs = if is_ring {
                    absolute_start - keys.query_offset
                } else {
                    0
                };
                encode_tensor_chunk(
                    s,
                    reg,
                    dev,
                    layer,
                    (attn_k, attn_v, attn_norms),
                    kv_capacity,
                    is_ring,
                    keys,
                    first_key_abs,
                    len,
                    &q,
                    &out,
                )?
            }
            GemmaLiveKernel::VecHybrid => {
                let scratch = layer.vec.ok_or_else(|| {
                    anyhow::anyhow!("live vec-hybrid attention L{layer_idx} has no scratch")
                })?;
                let slot_chunk = scratch.slot_ids.slice_view(0, len);
                let pos_source = if is_ring {
                    &scratch.stage_positions
                } else {
                    layer.positions
                };
                let pos_chunk = pos_source.slice_view((stream_row * 4) as u64, len);
                let kv_seq_len = keys.kv_seq_len as u32;
                let params = mlx_native::ops::flash_attn_vec_hybrid::FlashAttnVecTqHbParams {
                    num_heads: layer.nh as u32,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    kv_seq_len,
                    kv_capacity: kv_capacity as u32,
                    scale: 1.0,
                    mask_type: if is_ring { 3 } else { 1 },
                    sliding_window: if is_ring { layer.sliding_window } else { 0 },
                    softcap: 0.0,
                    ring_start: 0,
                    scale_factor_d512: layer.tq_scale_factor_d512,
                    codebook_bits: layer.tq_codebook_bits,
                    fuse_fwht_pre: 0,
                    nsg: mlx_native::ops::flash_attn_vec_tq_hb::compute_nsg(kv_seq_len),
                };
                s.barrier_between(
                    &[
                        &q,
                        attn_k,
                        attn_v,
                        attn_norms,
                        &scratch.tmp,
                        &slot_chunk,
                        &pos_chunk,
                    ],
                    &[&out, &scratch.tmp],
                );
                mlx_native::ops::flash_attn_vec_hybrid::flash_attn_vec_hybrid_batched(
                    s.encoder_mut(),
                    reg,
                    dev,
                    len as u32,
                    &q,
                    attn_k,
                    attn_v,
                    attn_norms,
                    &out,
                    &scratch.tmp,
                    &slot_chunk,
                    &pos_chunk,
                    &params,
                )
                .map_err(|e| anyhow::anyhow!("live hybrid SDPA L{layer_idx}: {e}"))?;
            }
        }

        // The chunk's history has been read; commit its rows into the ring.
        if is_ring {
            s.barrier_between(&[layer.k, layer.v], &[&kv.k, &kv.v_packed, &kv.v_norms]);
            write_kv_rows(
                s,
                reg,
                dev,
                layer,
                kv_bufs,
                cap,
                absolute_start,
                len,
                stream_row,
                true,
                "ring commit",
            )?;
        }
    }
    Ok(())
}

/// Tiled F16 flash attention for one chunk of one sequence: compact K,
/// expand V to F16, attend with `batch = 1`, and write F32 rows back.
#[allow(clippy::too_many_arguments)]
fn encode_tiled_chunk(
    s: &mut GraphSession<'_>,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    layer: &LiveLayer<'_>,
    (src_k, src_v, src_norms): (&MlxBuffer, &MlxBuffer, &MlxBuffer),
    src_capacity: usize,
    is_ring: bool,
    keys: ChunkKeys,
    len: usize,
    q: &MlxBuffer,
    out: &MlxBuffer,
) -> Result<()> {
    let metal_dev = dev.metal_device();
    let (nh, nkv, hd, layer_idx) = (layer.nh, layer.nkv, layer.hd, layer.layer_idx);
    let row_elems = nh * hd;
    let kv_seq_len = keys.kv_seq_len;
    let scratch = |elements: usize, dtype: DType, shape: Vec<usize>, what: &str| {
        // SAFETY: the compaction / dequantization / permute dispatches below
        // initialize every element the attention reads; O is fully written
        // by the attention kernel before the cast reads it.
        let buffer =
            unsafe { dev.alloc_buffer_for_overwrite(elements * dtype.size_of(), dtype, shape) };
        buffer.map_err(|e| anyhow::anyhow!("live tiled {what} scratch L{layer_idx}: {e}"))
    };
    let dense_k = scratch(
        nkv * kv_seq_len * hd,
        DType::F16,
        vec![nkv, kv_seq_len, hd],
        "K",
    )?;
    let dense_v = scratch(
        nkv * kv_seq_len * hd,
        DType::F16,
        vec![nkv, kv_seq_len, hd],
        "V",
    )?;
    let q_f16 = scratch(len * row_elems, DType::F16, vec![nh, len, hd], "Q")?;
    let out_f16 = scratch(len * row_elems, DType::F16, vec![nh, len, hd], "O")?;
    let out_f32_head = scratch(len * row_elems, DType::F32, vec![nh, len, hd], "O32")?;

    s.barrier_between(&[src_k, src_v, src_norms, q], &[&dense_k, &dense_v, &q_f16]);
    // `history = logical_end = kv_seq_len` copies rows `[0, kv_seq_len)`:
    // the stage is already chronological and global rows are linear.
    let rings = (src_capacity, kv_seq_len);
    let range = (kv_seq_len, kv_seq_len);
    let f16_row = hd * DType::F16.size_of();
    let k_pair = (src_k, &dense_k);
    linearize_rows(
        s, reg, dev, k_pair, nkv, rings, range, f16_row, layer_idx, "tiled K",
    )?;
    if src_v.dtype() == DType::F16 {
        let v_pair = (src_v, &dense_v);
        linearize_rows(
            s, reg, dev, v_pair, nkv, rings, range, f16_row, layer_idx, "tiled V",
        )?;
    } else {
        mlx_native::ops::tq_dequantize_kv::dispatch_tq_dequantize_hb_kv_seq_f16(
            s.encoder_mut(),
            reg,
            metal_dev,
            src_v,
            src_norms,
            &dense_v,
            nkv as u32,
            hd as u32,
            src_capacity as u32,
            0,
            kv_seq_len as u32,
            layer.tq_scale_factor_d512,
            layer.tq_codebook_bits,
        )
        .map_err(|e| anyhow::anyhow!("live tiled V expand L{layer_idx}: {e}"))?;
    }
    mlx_native::ops::transpose::permute_021_f32_to_f16(
        s.encoder_mut(),
        reg,
        metal_dev,
        q,
        &q_f16,
        len,
        nh,
        hd,
    )
    .map_err(|e| anyhow::anyhow!("live tiled Q permute L{layer_idx}: {e}"))?;

    if is_ring {
        let mask = mlx_native::ops::flash_attn_prefill_mask::build_sdpa_mask_f16(
            dev,
            reg,
            s.encoder_mut(),
            &mlx_native::ops::flash_attn_prefill_mask::SdpaMaskParams {
                seq_len_q: len as u32,
                seq_len_k: kv_seq_len as u32,
                window_size: Some(layer.sliding_window),
                causal: true,
                q_abs_offset: keys.query_offset as u32,
            },
        )
        .map_err(|e| anyhow::anyhow!("live tiled mask L{layer_idx}: {e}"))?;
        // The mask buffer is allocated inside its builder, so its write was
        // never declared to the conflict tracker: without this fence the
        // `blk` classifier below runs concurrently with the mask fill and
        // can classify a partly written (zero = attended) mask, letting the
        // tile-skip path attend future or out-of-window keys. The fence also
        // completes the K/V compaction and Q permute above.
        s.barrier();
        let blk_params = mlx_native::ops::flash_attn_prefill_blk::BlkParams {
            seq_len_q: len as u32,
            seq_len_k: kv_seq_len as u32,
            bq: 32,
            bk: 16,
        };
        let blk = mlx_native::ops::flash_attn_prefill_blk::alloc_blk_buffer(dev, &blk_params)
            .map_err(|e| anyhow::anyhow!("live tiled blk alloc L{layer_idx}: {e}"))?;
        s.barrier_between(&[&mask], &[&blk]);
        mlx_native::ops::flash_attn_prefill_blk::dispatch_flash_attn_prefill_blk_f16(
            s.encoder_mut(),
            dev,
            reg,
            &mask,
            &blk,
            &blk_params,
        )
        .map_err(|e| anyhow::anyhow!("live tiled blk L{layer_idx}: {e}"))?;
        s.barrier_between(&[&q_f16, &dense_k, &dense_v, &mask, &blk], &[&out_f16]);
        mlx_native::ops::flash_attn_prefill::dispatch_flash_attn_prefill_f16_d256_with_blk(
            s.encoder_mut(),
            dev,
            reg,
            &q_f16,
            &dense_k,
            &dense_v,
            Some(&mask),
            Some(&blk),
            &out_f16,
            &mlx_native::ops::flash_attn_prefill::FlashAttnPrefillParams {
                n_heads: nh as u32,
                n_kv_heads: nkv as u32,
                head_dim: hd as u32,
                seq_len_q: len as u32,
                seq_len_k: kv_seq_len as u32,
                batch: 1,
                scale: 1.0,
                do_causal: false,
            },
        )
        .map_err(|e| anyhow::anyhow!("live tiled sliding FA L{layer_idx}: {e}"))?;
    } else {
        anyhow::ensure!(
            hd == 512,
            "live tiled global layer L{layer_idx} has head_dim={hd}"
        );
        s.barrier_between(&[&q_f16, &dense_k, &dense_v], &[&out_f16]);
        mlx_native::ops::flash_attn_prefill_d512::dispatch_flash_attn_prefill_f16_d512_resume(
            s.encoder_mut(),
            dev,
            reg,
            &q_f16,
            &dense_k,
            &dense_v,
            &out_f16,
            &mlx_native::ops::flash_attn_prefill::FlashAttnPrefillResumeParams {
                n_heads: nh as u32,
                n_kv_heads: nkv as u32,
                head_dim: hd as u32,
                seq_len_q: len as u32,
                seq_len_k: kv_seq_len as u32,
                batch: 1,
                scale: 1.0,
                do_causal: true,
                q_offset_in_k: keys.query_offset as u32,
                kv_capacity: kv_seq_len as u32,
            },
        )
        .map_err(|e| anyhow::anyhow!("live tiled global FA L{layer_idx}: {e}"))?;
    }
    s.barrier_between(&[&out_f16], &[&out_f32_head]);
    mlx_native::ops::elementwise::cast(
        s.encoder_mut(),
        reg,
        metal_dev,
        &out_f16,
        &out_f32_head,
        len * row_elems,
        mlx_native::ops::elementwise::CastDirection::F16ToF32,
    )
    .map_err(|e| anyhow::anyhow!("live tiled O cast L{layer_idx}: {e}"))?;
    s.barrier_between(&[&out_f32_head], &[out]);
    mlx_native::ops::transpose::permute_021_f32(
        s.encoder_mut(),
        reg,
        metal_dev,
        &out_f32_head,
        out,
        nh,
        len,
        hd,
    )
    .map_err(|e| anyhow::anyhow!("live tiled O permute L{layer_idx}: {e}"))?;
    Ok(())
}

/// Dense F16 K/V of one sequence for the tensor-API kernel (gap program
/// F1). Dense row `r` holds absolute position `first_key_abs - lead + r`
/// with `lead = first_key_abs % 64`: the kernel's 64-row key tiles then
/// start at absolute multiples of 64, so a row's result does not depend on
/// where its chunk or stage begins (design §3). The `lead` rows before the
/// first key and the rows past the last key up to the padded length are zero
/// and masked `-inf`.
///
/// Layout of each buffer: `lead · hd` zeros, then the compacted
/// `[nkv, rows, hd]` rows, then `(kv_pad − lead − rows) · hd` zeros. Head
/// `h`, dense row `r` is element `h · rows · hd + r · hd`, so rows outside a
/// head's own range read neighbouring finite rows (another head's, a later
/// key of the same head, or the zero lead/tail), all masked.
struct TensorDenseKv {
    k: MlxBuffer,
    v: MlxBuffer,
    lead: usize,
    /// Key rows compacted per head.
    rows: usize,
}

/// Bytes of both dense buffers for `rows` keys per head starting at
/// absolute position `first_key_abs`.
fn tensor_dense_kv_bytes(nkv: usize, hd: usize, rows: usize, first_key_abs: usize) -> u64 {
    let step = mlx_native::ops::flash_attn_prefill_tensor::CACHE_ROWS_PER_STEP as usize;
    let lead = first_key_abs % step;
    let pad = (lead + rows).div_ceil(step) * step;
    let elems = (pad - rows) * hd + nkv * rows * hd;
    2 * (elems * DType::F16.size_of()) as u64
}

/// Compact (K) and expand or compact (V) the first `rows` chronological
/// rows of a `[nkv, src_capacity, hd]` cache into fresh dense buffers.
#[allow(clippy::too_many_arguments)]
fn build_tensor_dense_kv(
    s: &mut GraphSession<'_>,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    layer: &LiveLayer<'_>,
    (src_k, src_v, src_norms): (&MlxBuffer, &MlxBuffer, &MlxBuffer),
    src_capacity: usize,
    rows: usize,
    first_key_abs: usize,
) -> Result<TensorDenseKv> {
    use mlx_native::ops::flash_attn_prefill_tensor as tensor;
    let (nkv, hd, layer_idx) = (layer.nkv, layer.hd, layer.layer_idx);
    let step = tensor::CACHE_ROWS_PER_STEP as usize;
    let lead = first_key_abs % step;
    let kv_pad = tensor::kv_pad((lead + rows) as u32) as usize;
    let tail = kv_pad - lead - rows;
    let dense_elems = (lead + tail) * hd + nkv * rows * hd;
    let dense = |what: &str| -> Result<MlxBuffer> {
        let mut buffer = dev
            .alloc_buffer(dense_elems * 2, DType::F16, vec![dense_elems])
            .map_err(|e| anyhow::anyhow!("live tensor {what} scratch L{layer_idx}: {e}"))?;
        // The lead and tail rows are read by the kernel (masked) and must be
        // finite; the compaction below writes everything between them.
        let halves = buffer
            .as_mut_slice::<u16>()
            .map_err(|e| anyhow::anyhow!("live tensor {what} zero fill L{layer_idx}: {e}"))?;
        halves[..lead * hd].fill(0);
        halves[dense_elems - tail * hd..].fill(0);
        Ok(buffer)
    };
    let dense_k = dense("K")?;
    let dense_v = dense("V")?;
    let body_bytes = (lead * hd * 2) as u64;
    let body_elems = nkv * rows * hd;
    let k_body = dense_k.slice_view(body_bytes, body_elems);
    let v_body = dense_v.slice_view(body_bytes, body_elems);

    s.barrier_between(&[src_k, src_v, src_norms], &[&dense_k, &dense_v]);
    let rings = (src_capacity, rows);
    let range = (rows, rows);
    let f16_row = hd * DType::F16.size_of();
    linearize_rows(
        s,
        reg,
        dev,
        (src_k, &k_body),
        nkv,
        rings,
        range,
        f16_row,
        layer_idx,
        "tensor K",
    )?;
    if src_v.dtype() == DType::F16 {
        linearize_rows(
            s,
            reg,
            dev,
            (src_v, &v_body),
            nkv,
            rings,
            range,
            f16_row,
            layer_idx,
            "tensor V",
        )?;
    } else {
        mlx_native::ops::tq_dequantize_kv::dispatch_tq_dequantize_hb_kv_seq_f16(
            s.encoder_mut(),
            reg,
            dev.metal_device(),
            src_v,
            src_norms,
            &v_body,
            nkv as u32,
            hd as u32,
            src_capacity as u32,
            0,
            rows as u32,
            layer.tq_scale_factor_d512,
            layer.tq_codebook_bits,
        )
        .map_err(|e| anyhow::anyhow!("live tensor V expand L{layer_idx}: {e}"))?;
    }
    Ok(TensorDenseKv {
        k: dense_k,
        v: dense_v,
        lead,
        rows,
    })
}

/// Padded key count of a tensor dispatch whose last key is dense row
/// `lead + kv_seq_len - 1`.
fn tensor_kv_pad(lead: usize, kv_seq_len: usize) -> usize {
    mlx_native::ops::flash_attn_prefill_tensor::kv_pad((lead + kv_seq_len) as u32) as usize
}

/// Bytes of the additive mask of one `len`-query dispatch over `kv_pad` keys.
fn tensor_mask_bytes(len: usize, kv_pad: usize) -> u64 {
    (len * kv_pad * DType::F16.size_of()) as u64
}

/// Tile classification of one `len`-query dispatch over `kv_pad` keys with
/// `bq` queries per threadgroup: the parameters [`encode_tensor_attend`]
/// allocates and dispatches with.
fn tensor_blk_params(
    len: usize,
    kv_pad: usize,
    bq: usize,
) -> mlx_native::ops::flash_attn_prefill_blk::BlkParams {
    mlx_native::ops::flash_attn_prefill_blk::BlkParams {
        seq_len_q: len as u32,
        seq_len_k: kv_pad as u32,
        bq: bq as u32,
        bk: mlx_native::ops::flash_attn_prefill_tensor::CACHE_ROWS_PER_STEP,
    }
}

/// Bytes one tensor dispatch allocates beside the dense K/V: its additive
/// mask and its `blk` buffer, the latter at mlx-native's own size
/// (`blk_buffer_byte_len`: one byte per tile, padded to 32).
fn tensor_dispatch_scratch_bytes(len: usize, kv_pad: usize, bq: usize) -> Result<u64> {
    let blk = mlx_native::ops::flash_attn_prefill_blk::blk_buffer_byte_len(&tensor_blk_params(
        len, kv_pad, bq,
    ))
    .map_err(|e| anyhow::anyhow!("live tensor blk size: {e}"))?;
    Ok(tensor_mask_bytes(len, kv_pad) + blk as u64)
}

/// One tensor-API dispatch: `len` queries of `q` against the first
/// `keys.kv_seq_len` rows of `dense`, written to `out`.
#[allow(clippy::too_many_arguments)]
fn encode_tensor_attend(
    s: &mut GraphSession<'_>,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    layer: &LiveLayer<'_>,
    dense: &TensorDenseKv,
    is_ring: bool,
    keys: ChunkKeys,
    len: usize,
    q: &MlxBuffer,
    out: &MlxBuffer,
) -> Result<()> {
    use mlx_native::ops::flash_attn_prefill_tensor as tensor;
    let (nh, nkv, hd, layer_idx) = (layer.nh, layer.nkv, layer.hd, layer.layer_idx);
    anyhow::ensure!(
        keys.kv_seq_len <= dense.rows,
        "live tensor L{layer_idx}: {} keys exceed the {} dense rows",
        keys.kv_seq_len,
        dense.rows
    );
    let kv_pad = tensor_kv_pad(dense.lead, keys.kv_seq_len);
    let mask = mlx_native::ops::flash_attn_prefill_mask::build_sdpa_mask_f16(
        dev,
        reg,
        s.encoder_mut(),
        &mlx_native::ops::flash_attn_prefill_mask::SdpaMaskParams {
            seq_len_q: len as u32,
            seq_len_k: kv_pad as u32,
            window_size: is_ring.then_some(layer.sliding_window),
            causal: true,
            q_abs_offset: (dense.lead + keys.query_offset) as u32,
        },
    )
    .map_err(|e| anyhow::anyhow!("live tensor mask L{layer_idx}: {e}"))?;
    // The mask is allocated inside its builder, so its write is undeclared:
    // fence before the blk classifier reads it (see `encode_tiled_chunk`).
    s.barrier();
    let bq = tensor::queries_per_threadgroup(hd as u32)
        .map_err(|e| anyhow::anyhow!("live tensor L{layer_idx}: {e}"))?;
    let blk_params = tensor_blk_params(len, kv_pad, bq as usize);
    let blk = mlx_native::ops::flash_attn_prefill_blk::alloc_blk_buffer(dev, &blk_params)
        .map_err(|e| anyhow::anyhow!("live tensor blk alloc L{layer_idx}: {e}"))?;
    s.barrier_between(&[&mask], &[&blk]);
    mlx_native::ops::flash_attn_prefill_blk::dispatch_flash_attn_prefill_blk_f16(
        s.encoder_mut(),
        dev,
        reg,
        &mask,
        &blk,
        &blk_params,
    )
    .map_err(|e| anyhow::anyhow!("live tensor blk L{layer_idx}: {e}"))?;
    s.barrier_between(&[q, &dense.k, &dense.v, &mask, &blk], &[out]);
    tensor::dispatch_flash_attn_prefill_tensor_f16(
        s.encoder_mut(),
        reg,
        dev,
        q,
        &dense.k,
        &dense.v,
        &mask,
        &blk,
        out,
        &tensor::FlashAttnPrefillTensorParams {
            rows: len as u32,
            n_heads: nh as u32,
            n_kv_heads: nkv as u32,
            head_dim: hd as u32,
            kv_pad: kv_pad as u32,
            q_row_stride: (nh * hd) as u32,
            q_head_stride: hd as u32,
            k_row_stride: hd as u32,
            k_head_stride: (dense.rows * hd) as u32,
            v_row_stride: hd as u32,
            v_head_stride: (dense.rows * hd) as u32,
            scale: 1.0,
        },
    )
    .map_err(|e| anyhow::anyhow!("live tensor FA L{layer_idx}: {e}"))?;
    Ok(())
}

/// Tensor-API flash attention for one sliding-layer chunk of one sequence:
/// its stage (at most one window of history plus the chunk) is compacted
/// and attended in one dispatch.
#[allow(clippy::too_many_arguments)]
fn encode_tensor_chunk(
    s: &mut GraphSession<'_>,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    layer: &LiveLayer<'_>,
    src: (&MlxBuffer, &MlxBuffer, &MlxBuffer),
    src_capacity: usize,
    is_ring: bool,
    keys: ChunkKeys,
    first_key_abs: usize,
    len: usize,
    q: &MlxBuffer,
    out: &MlxBuffer,
) -> Result<()> {
    let dense = build_tensor_dense_kv(
        s,
        reg,
        dev,
        layer,
        src,
        src_capacity,
        keys.kv_seq_len,
        first_key_abs,
    )?;
    encode_tensor_attend(s, reg, dev, layer, &dense, is_ring, keys, len, q, out)
}

/// Tensor-API flash attention of one sequence on a global layer, with
/// history-proportional scratch bounded by `scratch` (module doc). The
/// suffix is already appended, so one dense K/V pair over
/// `graft + start + rows` keys serves every sub-chunk; sub-chunk `c` attends
/// its first `graft + start + end_c` rows and masks the rest, which is what
/// a dispatch over exactly those rows computes.
fn encode_tensor_global_seq<'e>(
    s: &mut GraphSession<'e>,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    layer: &LiveLayer<'_>,
    seq: &LiveSeq<'_>,
    scratch: &mut LiveScratch<'e>,
) -> Result<()> {
    use mlx_native::ops::flash_attn_prefill_tensor as tensor;
    let (kv, span) = (seq.kv, seq.span);
    let (nkv, hd, layer_idx) = (layer.nkv, layer.hd, layer.layer_idx);
    let row_elems = layer.nh * hd;
    let total_keys = layer.graft_len + span.start + span.rows;
    let bq = tensor::queries_per_threadgroup(hd as u32)
        .map_err(|e| anyhow::anyhow!("live tensor L{layer_idx}: {e}"))? as usize;
    let sub_rows =
        tensor_global_query_rows(tensor_kv_pad(0, total_keys), bq, scratch.limits.mask_bytes);

    let dense_bytes = tensor_dense_kv_bytes(nkv, hd, total_keys, 0);
    scratch.admit(s, dense_bytes, true)?;
    let dense = build_tensor_dense_kv(
        s,
        reg,
        dev,
        layer,
        (&kv.k, &kv.v_packed, &kv.v_norms),
        kv.capacity,
        total_keys,
        0,
    )?;
    let mut local = 0usize;
    while local < span.rows {
        let len = sub_rows.min(span.rows - local);
        let keys = chunk_keys(false, kv.capacity, layer.graft_len, span.start + local, len);
        // The dispatch's mask and `blk` buffer, both alive until its
        // command buffer finishes.
        scratch.admit(
            s,
            tensor_dispatch_scratch_bytes(len, tensor_kv_pad(dense.lead, keys.kv_seq_len), bq)?,
            false,
        )?;
        let stream_row = span.offset + local;
        let q = layer
            .q
            .slice_view((stream_row * row_elems * 4) as u64, len * row_elems);
        let out = layer
            .out
            .slice_view((stream_row * row_elems * 4) as u64, len * row_elems);
        encode_tensor_attend(s, reg, dev, layer, &dense, false, keys, len, &q, &out)?;
        local += len;
    }
    drop(dense);
    scratch.release(dense_bytes);
    Ok(())
}

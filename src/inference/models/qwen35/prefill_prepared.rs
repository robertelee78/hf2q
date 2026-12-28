//! Prompt-prefill route through the prepared Q4_K / Q6_K row-tile MM
//! (`HF2Q_QWEN_PREFILL_PREPARED=1`).
//!
//! The stock GGML matmul runs a chunk of more than eight rows on 128-row
//! tiles and pays a whole tile for every started one, so a 31-row chunk costs
//! what 128 rows cost and a 157-row chunk what 256 cost. The prepared kernel
//! works in 32-row tiles, the last one partial, and its output row depends
//! only on that input row and the weight: not on the chunk size and not on
//! the row's position in the chunk. It is the kernel the width-32 joint
//! target step already runs (`HF2Q_REPACKED_GGUF_M32`,
//! `HF2Q_REPACKED_GGUF_M32_PROJ`), and the prefill route shares that step's
//! load-once planes, so a prefilled row and a decoded row see one kernel.
//!
//! Against the stock route the activation is rounded to BF16 and the
//! accumulation order differs (Q1 Class B). The route applies inside
//! [`PrefillScope`] only: the bounded prompt prefill opens it around its
//! target forward; MTP catch-up, verify windows and decode run outside it
//! and keep their kernels.

use std::cell::Cell;

use mlx_native::ops::quantized_matmul_ggml::GgmlType;
use mlx_native::{DType, MlxBuffer};

use super::joint_step_options::parse_switch;
use crate::inference::spec_decode::dflash2::route_profile;

/// Switch: `1`/`on`/`true` routes prompt-prefill chunks through the prepared
/// row-tile MM. On in the route profile of a qualified DFlash2 pair, off for
/// every other artifact; an explicit value wins either way.
pub(crate) const QWEN_PREFILL_PREPARED_ENV: &str = "HF2Q_QWEN_PREFILL_PREPARED";

/// The switch as resolved for the model this thread serves. An invalid value
/// warns once and keeps the route off.
pub(crate) fn enabled() -> bool {
    const SWITCH: route_profile::Switch = route_profile::switch(QWEN_PREFILL_PREPARED_ENV);
    route_profile::with_value(SWITCH, |raw| parse_switch(QWEN_PREFILL_PREPARED_ENV, raw))
        .unwrap_or_else(|error| {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    error,
                    fallback = false,
                    "invalid Qwen prepared-prefill switch"
                );
            });
            false
        })
}

/// Layers between host waits of a prompt-prefill chunk of more than 32 rows,
/// `1` (default) to `8`.
///
/// The layer loop of a large chunk waits for the GPU after every layer, which
/// bounds how long a Metal fault goes unobserved; the GPU then idles while
/// the host encodes the next layer. With a value above 1 a layer's command
/// buffer is committed without a wait and the host waits once per that many
/// layers, so the GPU runs a layer while the host encodes the next one. A
/// layer whose output the host copies (a DFlash2 target layer, a calibration
/// capture) still waits, and so does the last layer. The dispatches, their
/// order and their operands do not change, so neither does any bit.
pub(crate) const QWEN_PREFILL_WAIT_LAYERS_ENV: &str = "HF2Q_QWEN_PREFILL_WAIT_LAYERS";

/// Longest stretch of layers a large prefill chunk may run without a wait:
/// the cadence chunks of at most 32 rows already have.
pub(crate) const MAX_WAIT_LAYERS: usize = 8;

/// [`QWEN_PREFILL_WAIT_LAYERS_ENV`] as an operator wrote it: unset or blank
/// is 1, anything outside `1..=MAX_WAIT_LAYERS` is an error.
pub(crate) fn parse_wait_layers(raw: Option<&str>) -> Result<usize, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(1),
        Some(value) => value
            .parse::<usize>()
            .ok()
            .filter(|layers| (1..=MAX_WAIT_LAYERS).contains(layers))
            .ok_or_else(|| {
                format!(
                    "{QWEN_PREFILL_WAIT_LAYERS_ENV} must be 1..={MAX_WAIT_LAYERS}, got {value:?}"
                )
            }),
    }
}

fn resolved_wait_layers() -> usize {
    const SWITCH: route_profile::Switch = route_profile::switch(QWEN_PREFILL_WAIT_LAYERS_ENV);
    route_profile::with_value(SWITCH, parse_wait_layers).unwrap_or_else(|error| {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(error, fallback = 1, "invalid Qwen prefill wait-layers value");
        });
        1
    })
}

thread_local! {
    static SCOPE: Cell<bool> = const { Cell::new(false) };
    static WAIT: Cell<usize> = const { Cell::new(1) };
}

/// Marks this thread's forward as a prompt-prefill chunk until dropped.
pub(crate) struct PrefillScope {
    previous: bool,
    previous_wait: usize,
}

impl PrefillScope {
    /// Open the scope; the route is taken only when the switch is on.
    pub(crate) fn enter() -> Self {
        Self::with(enabled(), resolved_wait_layers())
    }

    fn with(route: bool, wait_layers: usize) -> Self {
        Self {
            previous: SCOPE.with(|cell| cell.replace(route)),
            previous_wait: WAIT.with(|cell| cell.replace(wait_layers)),
        }
    }
}

impl Drop for PrefillScope {
    fn drop(&mut self) {
        SCOPE.with(|cell| cell.set(self.previous));
        WAIT.with(|cell| cell.set(self.previous_wait));
    }
}

/// Pooled scratch a forward that skips host waits
/// ([`QWEN_PREFILL_WAIT_LAYERS_ENV`] above 1) may have out when a layer
/// ends without a wait. The worker's scratch pool takes its buffers back
/// only at a host wait, so layers that do not wait accumulate theirs; a
/// layer that ends with more than this out waits. This is a threshold, not
/// a cap: the layer that crosses it has already allocated, so between two
/// host waits up to this plus that one layer's scratch is out.
pub(crate) const WAIT_LAYERS_WINDOW_SCRATCH_BYTES: usize = 1 << 27;

/// Free bytes retained after a checked reset. At up to 2080 rows Qwen3.8's
/// prepared dense-FFN BF16 hidden activation requests 2080 * 17408 * 2 =
/// 72,417,280 bytes, requiring a 128 MiB bucket. FA Q/gate and BF16 staging
/// now borrow their forward arenas instead of warming pooled roots. Keep one
/// large prepared bucket/window warm; reset releases free buffers above it,
/// not merely their accounting charge.
pub(crate) const PREFILL_RETAINED_SCRATCH_BYTES: usize = 1 << 27;

/// What the pool may hold at any time while a joint forward or a forward
/// that skips host waits runs, and until the reset after it. Checked before
/// every pooled allocation ([`super::decode_pool::cap_pool`]): a request
/// that could take the pool over it is served by a plain buffer that is
/// released at the next host wait. A hard cap, so it holds for every model
/// geometry, slot count, shared-prefix layout and sequence of forwards.
pub(crate) const PREFILL_POOL_CAP_BYTES: usize =
    PREFILL_RETAINED_SCRATCH_BYTES + WAIT_LAYERS_WINDOW_SCRATCH_BYTES;

/// [`WAIT_LAYERS_WINDOW_SCRATCH_BYTES`] (a test may lower it).
pub(crate) fn window_scratch_threshold() -> usize {
    WAIT_LAYERS_WINDOW_SCRATCH_BYTES
}

/// The pool caps of a joint forward and of a forward that skips host waits
/// (a test may lower them).
pub(crate) fn prefill_pool_caps() -> super::decode_pool::PoolCaps {
    super::decode_pool::PoolCaps {
        pool: PREFILL_POOL_CAP_BYTES,
        retained: PREFILL_RETAINED_SCRATCH_BYTES,
    }
}

/// Maximum sum of buckets for at most two nonempty segments with combined
/// rows <= `rows`, for one allocation of `bytes_per_row` per segment.
///
/// Let T = rows*C and B = next_pow2(T). If neither payload exceeds B/2,
/// their two buckets sum to <= B. Otherwise exactly one does, rounding to
/// B. Its smallest possible row count is floor((B/2)/C)+1; assigning every
/// remaining row to the other segment maximizes that segment's bucket.
/// If no row remains, only the one-segment bucket B is possible. Monotone
/// buckets also cover lanes with fewer than `rows` rows. Checked arithmetic
/// rejects zero/overflow instead of inventing a smaller allocation bound.
fn two_segment_bucket_bytes(rows: u128, bytes_per_row: u128) -> Option<u128> {
    if rows == 0 || bytes_per_row == 0 {
        return None;
    }
    let bucket = rows.checked_mul(bytes_per_row)?.checked_next_power_of_two()?;
    let first = (bucket / 2 / bytes_per_row).checked_add(1)?;
    if first < rows {
        let tail = (rows - first).checked_mul(bytes_per_row)?.checked_next_power_of_two()?;
        bucket.checked_add(tail)
    } else {
        Some(bucket)
    }
}

/// Couple the pooled attention requests of one lane's at most two segments.
///
/// With no short segment, independent two-segment bucket maxima remain a
/// conservative bound. With one short segment s <= 32, only one long segment
/// can remain; its requests are monotone, so use at most rows - s rows.
/// With two short segments, their combined rows are <= min(rows, 64).
/// For a fixed first segment, the second segment's requests are monotone on
/// 2..=32; check its largest legal size and the separate seq=1 fallback.
/// Thus these 32 candidates cover every split, fewer rows, either ordering,
/// and a single segment, without enumerating the forward's row capacity.
fn coupled_attention_lane_scratch_bytes(
    rows: u128,
    h: u128,
    heads: u128,
    head_dim: u128,
    shared_attention_result: bool,
) -> Option<u128> {
    if rows == 0 || h == 0 || heads == 0 || head_dim == 0 {
        return None;
    }
    let q = heads.checked_mul(head_dim)?;
    let bucket = |rows: u128, width: u128| {
        rows.checked_mul(width)?.checked_next_power_of_two()
    };
    let widths = [
        h.checked_mul(4)?,
        if h > q { h.checked_mul(2)? } else { 0 },
        if shared_attention_result { 0 } else { q.checked_mul(4)? },
    ];
    let pooled = |rows| {
        widths.into_iter().filter(|&width| width != 0).try_fold(0u128, |sum, width| {
            sum.checked_add(bucket(rows, width)?)
        })
    };
    // seq=1 bypasses sequence staging and the Q/gate helper root. If h>q,
    // its BF16 input is already included in `widths`. Decode's attention
    // result is pooled even when multi-row results can use the shared root.
    let single_row = bucket(1, q.checked_mul(8)?)?
        .checked_add(bucket(1, q.checked_mul(2)?)?)?
        .checked_add(if h <= q { bucket(1, h.checked_mul(2)?)? } else { 0 })?
        .checked_add(if shared_attention_result { bucket(1, q.checked_mul(4)?)? } else { 0 })?;
    // tmp_buffer_bytes charges all 32 KV workgroups for every query head,
    // not just the active history tiles. Both row-id lists are separate roots.
    let tq_width = 4u128.checked_mul(32)?.checked_mul(heads)?
        .checked_mul(head_dim.checked_add(2)?)?;
    let short = |rows| {
        pooled(rows)?.checked_add(bucket(rows, tq_width)?)?
            .checked_add(bucket(rows, 4)?.checked_mul(2)?)?
            .checked_add(if rows == 1 { single_row } else { 0 })
    };
    let mut maximum = if rows > 32 {
        widths.into_iter().filter(|&width| width != 0).try_fold(0u128, |sum, width| {
            sum.checked_add(two_segment_bucket_bytes(rows, width)?)
        })?
    } else {
        0
    };
    let one = short(1)?;
    for first in 1..=rows.min(32) {
        let first_bytes = short(first)?;
        maximum = maximum.max(first_bytes);
        let remaining = rows - first;
        if remaining > 0 {
            maximum = maximum.max(first_bytes.checked_add(short(remaining.min(32))?.max(one))?);
        }
        if remaining > 32 {
            maximum = maximum.max(first_bytes.checked_add(pooled(remaining)?)?);
        }
    }
    Some(maximum)
}

/// Upper bound of the scratch one layer of a prompt-prefill forward on the
/// prepared route requests from the worker's scratch pool (bucket bytes,
/// whether the pool or a plain buffer serves them), for a forward of
/// `forward_rows` rows over `lanes` slots.
///
/// Derived from the requests the prepared route makes (`pooled_alloc_buffer`
/// call sites; each request occupies its next-power-of-two bucket):
/// - A DeltaNet layer runs its projections once over all rows `R`: the BF16
///   copy of the normed input (`2Rh`), the fused alpha/beta logits
///   (`4R·ab`, `ab` = 2·heads rounded up to 64), their two halves
///   (`4R·heads` each), the BF16 copy of the gated values (`2R·z`,
///   `z` = value heads × value head dim) and the output projection (`4Rh`).
/// - A full-attention layer's multi-row segments reuse the combined Q helper
///   root for fused Q/gate and sequence staging for gated BF16 inputs. The
///   normalized BF16 input also borrows staging when h <= q. The output
///   projection (`4rh`) and an unshared attention result (`4rq`) remain pooled.
///   A one-row segment bypasses the arenas, so charge its input/Q-gate/gated
///   copies separately. A <=32-row segment adds direct-TQ scratch
///   (`4·r·32·heads·(head dim + 2)`) and two r-entry row-id lists.
///   `PlanLane::segments` splits only at the optional content/cue boundary:
///   combined rows, including a private shared-prefix copy, are <= R, since
///   `plan` validates R = shared_rows + sum(each lane's own rows). The pooled
///   requests use `coupled_attention_lane_scratch_bytes`, so two short scratch
///   roots cannot coexist with long-segment pooled maxima. The
///   segmented forward also owns its joined output (`4Rh`).
/// - The dense FFN requests the BF16 copies of its input (`2Rh`) and of its
///   hidden activations (`2Rm`); the MoE FFN the shared expert's output
///   (`4rh`) per call: one call over the long segments' rows and one per
///   short segment.
/// - Outside the layers, in the same window: the token embedding when it is
///   not gathered natively (`4Rh`) and, per slot, two output-head norm rows.
///
/// It holds for the D256 prepared route (`HF2Q_QWEN_PREFILL_PREPARED`, every
/// projection of the layer on the prepared kernel, per-forward arenas),
/// which is the route joint forwards and the served profiles run; non-D256
/// and legacy routes request other scratch and are not covered. The forward
/// checks every layer against it and reports a layer that exceeds it
/// (`decode_pool::note_layer_scratch`).
/// `shared_attention_result` is a proven route capability: joint D256
/// attention, TQ-only cache, and the enabled fast resume workspace. Its
/// large fresh/resumed results alias one forward root. The <=32-row direct
/// route's plain outputs are charged across their actual held window by
/// `prefill_memory::bound`, not disguised as pooled requests. Unknown and
/// legacy routes must pass false. Short MoE calls include staged gathers and
/// both live-tile implementations, not just the shared expert's output.
pub(crate) fn prefill_layer_scratch_bound_bytes(
    cfg: &super::Qwen35Config,
    forward_rows: usize,
    lanes: usize,
    shared_attention_result: bool,
) -> u64 {
    if forward_rows == 0 || lanes == 0
        || forward_rows > u32::MAX as usize || lanes > u32::MAX as usize
    {
        return u64::MAX;
    }
    let bucket = |bytes: u128| bytes.next_power_of_two();
    let rows = forward_rows as u128;
    let lanes = lanes as u128;
    let h = u128::from(cfg.hidden_size);
    let heads = u128::from(cfg.num_attention_heads);
    let head_dim = u128::from(cfg.head_dim);
    let q = heads * head_dim;
    let value_heads = u128::from(cfg.linear_num_value_heads);
    let z = value_heads * u128::from(cfg.linear_value_head_dim);
    if h == 0 || q == 0 || z == 0 || cfg.intermediate_size == Some(0)
        || q > u32::MAX as u128 || z > u32::MAX as u128
    {
        return u64::MAX;
    }
    let ab = (2 * value_heads).div_ceil(64) * 64;
    let short_segments = 2 * lanes;
    // Private shared-prefix rows are included in each lane's <=R rows.
    // Direct short outputs are plain allocations charged by prefill_memory;
    // only multi-row shared results can omit the pooled attention root.
    let Some(per_lane) = coupled_attention_lane_scratch_bytes(
        rows, h, heads, head_dim, shared_attention_result,
    ) else {
        return u64::MAX;
    };
    let attention = lanes * per_lane + bucket(4 * rows * h);
    let delta_net = bucket(2 * rows * h)
        + bucket(4 * rows * ab)
        + 2 * bucket(4 * rows * value_heads)
        + bucket(2 * rows * z)
        + bucket(4 * rows * h);
    let ffn = match cfg.intermediate_size {
        Some(m) => bucket(2 * rows * h) + bucket(2 * rows * u128::from(m)),
        None => 2 * 4 * h * rows
            + short_segments * u128::from(super::prefill_memory::short_moe_scratch_bytes(cfg)),
    };
    let outside = bucket(4 * rows * h) + 2 * lanes * (bucket(4 * h) + bucket(8));
    u64::try_from(attention.max(delta_net) + ffn + outside).unwrap_or(u64::MAX)
}


/// Layers between host waits for a chunk of more than 32 rows on this
/// thread: the operator's value inside a prompt-prefill scope, 1 outside.
pub(crate) fn wait_layers() -> usize {
    WAIT.with(Cell::get)
}

thread_local! {
    static SINGLE_COMMAND_LAYERS: Cell<bool> = const { Cell::new(false) };
}

/// While alive, the layer builders of this thread's forward keep every
/// stage of a layer in the encoder session's open command buffer instead of
/// committing each stage on its own. The layer loop sets it for a forward
/// that submits one command buffer per layer
/// ([`QWEN_PREFILL_WAIT_LAYERS_ENV`] above 1).
pub(crate) struct SingleCommandLayers {
    previous: bool,
}

impl SingleCommandLayers {
    pub(crate) fn set(on: bool) -> Self {
        Self {
            previous: SINGLE_COMMAND_LAYERS.with(|cell| cell.replace(on)),
        }
    }
}

impl Drop for SingleCommandLayers {
    fn drop(&mut self) {
        SINGLE_COMMAND_LAYERS.with(|cell| cell.set(self.previous));
    }
}

/// Whether this thread's forward keeps a layer in one command buffer.
pub(crate) fn single_command_layers() -> bool {
    SINGLE_COMMAND_LAYERS.with(Cell::get)
}

/// The prompt-prefill switches of a SlotAware Qwen worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillSwitches {
    pub(crate) prepared: bool,
    pub(crate) fold_cue: bool,
    pub(crate) joint: bool,
    /// Layers between host waits of a chunk of more than 32 rows.
    pub(crate) wait_layers: usize,
    /// Whether a decoding worker keeps the prefill-only weights fresh.
    pub(crate) keep_fresh: bool,
}

/// The switches as an operator wrote them, read strictly: an invalid value
/// is an error, not a fallback, and so are the two combinations that cannot
/// keep their promise. With the chunk-scan DeltaNet investigation route on,
/// alpha and beta would stay on the stock kernel beside prepared qkv, gate
/// and output, and a row's bits would depend on whether its chunk is a
/// multiple of 64 rows. The cue fold and the joint prefill are exact only on
/// the prepared kernels.
pub(crate) fn resolve_switches(
    prepared: Option<&str>,
    fold_cue: Option<&str>,
    joint: Option<&str>,
    wait_layers: Option<&str>,
    keep_fresh: Option<&str>,
    chunk_scan_prefill: bool,
) -> Result<PrefillSwitches, String> {
    use super::prefill_fold::QWEN_PREFILL_FOLD_CUE_ENV;
    use super::prefill_joint::QWEN_PREFILL_JOINT_ENV;
    let switches = PrefillSwitches {
        prepared: parse_switch(QWEN_PREFILL_PREPARED_ENV, prepared)?,
        fold_cue: parse_switch(QWEN_PREFILL_FOLD_CUE_ENV, fold_cue)?,
        joint: parse_switch(QWEN_PREFILL_JOINT_ENV, joint)?,
        wait_layers: parse_wait_layers(wait_layers)?,
        keep_fresh: parse_switch(
            super::prefill_keep_fresh::QWEN_PREFILL_KEEP_FRESH_ENV,
            keep_fresh,
        )?,
    };
    if switches.prepared && chunk_scan_prefill {
        return Err(format!(
            "{QWEN_PREFILL_PREPARED_ENV} cannot be combined with the chunk-scan prefill \
             investigation route: its alpha/beta projections keep the stock kernel"
        ));
    }
    if switches.fold_cue && !switches.prepared {
        return Err(format!(
            "{QWEN_PREFILL_FOLD_CUE_ENV} requires {QWEN_PREFILL_PREPARED_ENV}"
        ));
    }
    if switches.joint && !switches.prepared {
        return Err(format!(
            "{QWEN_PREFILL_JOINT_ENV} requires {QWEN_PREFILL_PREPARED_ENV}"
        ));
    }
    // A forward skips host waits only on the prepared route: its scratch
    // bound is derived for that route alone.
    if switches.wait_layers > 1 && !switches.prepared {
        return Err(format!(
            "{QWEN_PREFILL_WAIT_LAYERS_ENV} above 1 requires {QWEN_PREFILL_PREPARED_ENV}"
        ));
    }
    Ok(switches)
}

/// [`resolve_switches`] with the refusal an operator reads: the spawn path
/// prints an error's outer message only, so the variable and the reason are
/// in it.
pub(crate) fn switches_or_refusal(
    prepared: Option<&str>,
    fold_cue: Option<&str>,
    joint: Option<&str>,
    wait_layers: Option<&str>,
    keep_fresh: Option<&str>,
    chunk_scan_prefill: bool,
) -> anyhow::Result<PrefillSwitches> {
    resolve_switches(
        prepared,
        fold_cue,
        joint,
        wait_layers,
        keep_fresh,
        chunk_scan_prefill,
    )
    .map_err(|cause| anyhow::anyhow!("Qwen prompt prefill switches: {cause}"))
}

/// Whether this thread's forward runs in a prefill scope with the prepared
/// route on.
pub(crate) fn route_in_scope() -> bool {
    SCOPE.with(Cell::get)
}

/// The switches as resolved for the model this thread loads or serves, read
/// strictly. Called before a Qwen model is loaded, so a mistyped value is
/// refused before the load is paid for.
pub(crate) fn switches_from_process() -> anyhow::Result<PrefillSwitches> {
    let routes = route_profile::current();
    let read = |name| routes.value(route_profile::switch(name));
    switches_or_refusal(
        read(QWEN_PREFILL_PREPARED_ENV),
        read(super::prefill_fold::QWEN_PREFILL_FOLD_CUE_ENV),
        read(super::prefill_joint::QWEN_PREFILL_JOINT_ENV),
        read(QWEN_PREFILL_WAIT_LAYERS_ENV),
        read(super::prefill_keep_fresh::QWEN_PREFILL_KEEP_FRESH_ENV),
        crate::debug::INVESTIGATION_ENV.chunk_scan_prefill,
    )
}

/// Validate the switches when a SlotAware worker provisions its slots, so a
/// mistyped value stops the server instead of warning at the first prefill,
/// and log what the worker will run.
pub(crate) fn validate_at_worker_start() -> anyhow::Result<PrefillSwitches> {
    let switches = switches_from_process()?;
    tracing::info!(
        target: "hf2q::serve::api::engine_qwen35::progress",
        prepared = switches.prepared,
        fold_cue = switches.fold_cue,
        joint = switches.joint,
        wait_layers = switches.wait_layers,
        keep_fresh = switches.keep_fresh,
        "Qwen prompt prefill configuration"
    );
    Ok(switches)
}

/// Whether the prepared kernel serves this weight shape.
fn shape_admitted(ggml_type: GgmlType, in_features: u32, out_features: u32) -> bool {
    matches!(ggml_type, GgmlType::Q4_K | GgmlType::Q6_K)
        && out_features % 64 == 0
        && in_features % 256 == 0
}

/// Whether this product of a multi-row prefill chunk takes the prepared
/// route: the scope is open with the route on, the weight is a raw GGML block
/// matrix, the prepared kernel serves its shape, and this host's GPU runs
/// the prepared kernels ([`super::gpu_ffn::prepared_mm_runs`]). The host is
/// asked here, at every decision, not when the scope opens: a scope opened
/// before the host was probed must not admit a product the host cannot run.
/// The cue fold asks this for every shared product, so it keeps its two
/// forwards on such a host.
pub(crate) fn admits(
    rows: u32,
    weight: &MlxBuffer,
    ggml_type: GgmlType,
    in_features: u32,
    out_features: u32,
) -> bool {
    rows > 1
        && SCOPE.with(Cell::get)
        && weight.dtype() == DType::U8
        && shape_admitted(ggml_type, in_features, out_features)
        && super::gpu_ffn::prepared_mm_runs()
}

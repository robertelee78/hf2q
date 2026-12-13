//! Logical scratch roots for one Flash-1017 serving worker (mlx-native 0.28.22).
//! The caller binds the lossless Main geometry, served CED/Head8, no draft,
//! in-memory prefixes and a single synchronous graph owner. Not a measurement.
//! Weights (including Head8 and periods), configured KV, host Engram staging,
//! vision encoder/projector and runtime/OS reserves have separate owners.

use anyhow::{ensure, Context, Result};
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::deepseek41_indexer::{
    deepseek41_indexer_topk_scratch_elements, DEEPSEEK41_INDEXER_HEADS,
    DEEPSEEK41_INDEXER_HEAD_DIM, DEEPSEEK41_INDEXER_TOP_K,
};

use super::super::engram::MAX_ENGRAM_CHUNK_TOKENS;
use super::{add, calibration::SERVED, product, SharedKvPlan};

const WORD: u64 = 4; // F32 or 32-bit ID
const HALF: u64 = 2;
const HIDDEN: u64 = DeepSeek41Shape::Main.hidden_dim() as u64;
const INTER: u64 = DeepSeek41Shape::Main.intermediate_dim() as u64;
const EXPERTS: u64 = DeepSeek41Shape::Main.experts() as u64;
const ROUTES: u64 = DeepSeek41Shape::Main.top_k() as u64;
const LAYERS: u64 = 40;
const VOCAB: u64 = 129_280;
const HC: u64 = 4;
const HEADS: u64 = 64;
const DIM: u64 = 512;
const Q_RANK: u64 = 1280;
const INDEX_HEADS: u64 = DEEPSEEK41_INDEXER_HEADS as u64;
const INDEX_DIM: u64 = DEEPSEEK41_INDEXER_HEAD_DIM as u64;
const TOP_K: u64 = DEEPSEEK41_INDEXER_TOP_K as u64;
const ENGRAM_WIDTH: u64 = 3 * 8 * 256; // 2-, 3- and 4-grams

// Each pair is (allocation count, bytes per query per allocation). Allow
// linear::round_owned's BF16 temporary even on fused projection routes.
// compressor.rs: KV, gate, pooled/normalized latent, rotated latent; key
// projection, norm and rotation. Only the last short index_keys span can
// allocate a rounding plane. Quantized destinations are ForwardArena views.
const COMPRESSOR: &[(u64, u64)] = &[
    (4, WORD * DIM),
    (2, HALF * DIM),
    (3, WORD * INDEX_DIM),
    (2, HALF * INDEX_DIM),
];

const LAYER: &[(u64, u64)] = &[
    // hc.rs: two pre-mixes (dot, post, comb, collapse, norm). Attention
    // expands once; FFN writes back into the original embedding root.
    (2, WORD * (2 + HC) * HC),
    (2, WORD * HC),
    (2, WORD * HC * HC),
    (4, WORD * HIDDEN),
    (1, WORD * HC * HIDDEN),
    // inject_engram: unpack, project, narrow, gate streams, widen.
    (1, WORD * ENGRAM_WIDTH),
    (1, WORD * (HC + 1) * HIDDEN),
    (1, HALF * (HC + 1) * HIDDEN),
    (2, HALF * HC * HIDDEN),
    (1, WORD * HC * HIDDEN),
    // attention.rs: Q-A + norm, Q-B + output, Q rounding + rotation,
    // window projection/norm/rope/quantization, grouped A and output B.
    (2, WORD * Q_RANK),
    (1, HALF * Q_RANK),
    (2, WORD * HEADS * DIM),
    (2, HALF * HEADS * DIM),
    (3, WORD * DIM),
    (3, HALF * DIM),
    (1, WORD * 8 * 1024),
    (1, WORD * HIDDEN),
    (1, HALF * HIDDEN),
    // index.rs: projected, rounded, rotated, widened and quantized Q;
    // head weights. The two prefix-wide tiles are accounted separately.
    (2, WORD * INDEX_HEADS * INDEX_DIM),
    (3, HALF * INDEX_HEADS * INDEX_DIM),
    (1, WORD * INDEX_HEADS),
    (1, HALF * INDEX_HEADS),
    // ffn.rs and ffn/served.rs: router, IDs/weights/safe IDs, activated
    // routes and down products, shared gate/up/SwiGLU, down and sum.
    (1, WORD * EXPERTS),
    (3, WORD * ROUTES),
    (1, WORD * ROUTES * INTER),
    (1, WORD * ROUTES * HIDDEN),
    (3, WORD * INTER),
    (2, HALF * INTER),
    (2, WORD * HIDDEN),
    (1, HALF * HIDDEN),
    // Compact inputs coexist with the graph's F32 values: Engram, main
    // and index Q-B, O-B, routed gate/up and shared down. The original
    // F32 head and weighted-expert roots above cover either storage width.
    (1, HALF * ENGRAM_WIDTH),
    (2, HALF * Q_RANK),
    (1, HALF * 8 * 1024),
    (1, HALF * HIDDEN),
    (1, HALF * INTER),
];

// LayerScratch resets after each (layer, lane), not after each allocation.
// MlxBufferPool::new reuses exact power-of-two buckets. For each ordinal
// allow every bucket from 1 through B simultaneously (sum B + B-1). This
// covers unequal lane sizes, changing prefixes and a cropped CED tail even
// if none of their roots can be reused. The whole pool dies per submission.
fn history(bytes: u64) -> Result<u64> {
    let bucket = bytes
        .checked_next_power_of_two()
        .context("served scratch bucket overflow")?;
    add(bucket, bucket - 1, "served scratch bucket history")
}

fn index_tiles(context: u64, rows: u64) -> Result<u64> {
    // select_index_tiles reuses one pair over all spans. Ratio one sees
    // the entire prefix. Candidate maxima alias the ping-pong banks.
    let tile = rows.min(256);
    let banks = deepseek41_indexer_topk_scratch_elements(
        1,
        usize::try_from(tile)?,
        usize::try_from(context)?,
    )?;
    add(
        history(product(&[WORD, tile, context], "served index scores")?)?,
        history(product(&[WORD, u64::try_from(banks)?], "served index banks")?)?,
        "served index tiles",
    )
}

fn layer_pool(context: u64, rows: u64) -> Result<u64> {
    let mut total = index_tiles(context, rows)?;
    for &(count, width) in LAYER.iter().chain(COMPRESSOR) {
        let bytes = history(product(&[rows, width], "served layer plane")?)?;
        total = add(total, product(&[count, bytes], "served planes")?, "served pool")?;
    }
    // Decode attention has eight partials per head. Fused decode activates
    // a seventh (shared) expert; its sum fits the ordinary FFN sum above.
    for bytes in [
        rows.min(16) * WORD * HEADS * 8 * (DIM + 2),
        rows.min(6) * WORD * (ROUTES + 1) * INTER,
    ] {
        total = add(total, history(bytes)?, "served short-row pool")?;
    }
    Ok(total)
}

fn graph(rows: u64, slots: u64) -> Result<u64> {
    // No LayerScratch around embedding, ced::compress_split or logits.
    // Retain all direct allocations through session.finish(). Across lanes
    // the sum of row counts is bounded by rows, including odd pair starts.
    let compressor: u64 = COMPRESSOR.iter().map(|&(n, width)| n * width).sum();
    let per_row = [
        WORD + 2, // token ID and optional host/device text masks
        WORD * (1 + HC) * HIDDEN, // gathered embedding and residual
        WORD * 3 * 64, // base, compressed and pair phases; replay uses views
        HALF * 2 * ENGRAM_WIDTH, // persistent GPU gathers at layers 1 and 14
        WORD * 2 * HIDDEN + compressor, // split collapse, norm, publication
        WORD * (2 * HIDDEN + VOCAB), // collapse, norm, logits even for Step::All
    ];
    let direct = product(&[rows, per_row.into_iter().sum()], "served direct graph")?;

    // Native quantized_matmul_id_ggml/served_mxfp4.rs allocates a compact
    // map outside the pool for >16 tokens. Bound each lane separately at
    // full capacity, every layer, through the joint fence. ggml_capability
    // uses a count + three words per tile and one list pad per expert.
    let routed = rows * ROUTES;
    let tiles = routed.min(routed.div_ceil(32) + routed.min(EXPERTS) - 1);
    let map_words = 1 + 3 * tiles + routed + EXPERTS;
    let maps = product(&[slots, LAYERS, WORD, map_words], "served expert maps")?;
    // Prompt intent projects only the last row; unassisted decode appends
    // one token. Allow a prior result per slot alongside the new roots and
    // the submission's single sticky invalid flag.
    let retained = WORD * (slots * VOCAB + 1);
    add(add(direct, maps, "served graph")?, retained, "served outputs")
}

fn slot_state(context: u64, rows: u64, cache: SharedKvPlan) -> Result<u64> {
    // joint::provision_slots allocates the FULL aggregate row budget for
    // each arena, not the scheduler's per-lane share. Compact block IDs
    // live across layers, not a dense [rows, context] candidate mask.
    let blocks = context.div_ceil(8).min(2048);
    let arena = rows * (WORD * (2 * HC + TOP_K + blocks) + HALF * (DIM + INDEX_DIM));
    // prefix::Turn retains prompt + recovery. suspend keeps at most one
    // while Pending builds its replacement; publish takes the old anchor
    // before snapshotting. Append-only compressed KV and keys aren't copied.
    let compact = add(cache.window_bytes, cache.compressor_state_bytes, "served snapshot")?;
    let snapshots = product(&[2, compact], "served recovery anchors")?;
    // Cache::prepare_append reserves u32 IDs and bool image flags. During
    // Vec growth the old capacity is < required and the new capacity at
    // most twice required (allow the minimum eight-element allocation).
    let ledger = 3 * context.max(8) * (WORD + 1);
    add(arena + ledger, snapshots, "served slot state")
}

pub(super) fn bound(context: u64, slots: u32, rows: u64, cache: SharedKvPlan) -> Result<u64> {
    ensure!((1..=1_048_576).contains(&context), "invalid served scratch context");
    ensure!((1..=4).contains(&slots), "invalid served scratch slot count");
    ensure!(
        (1..=MAX_ENGRAM_CHUNK_TOKENS as u64).contains(&rows),
        "invalid served scratch row budget"
    );
    // Match load_with_context. Fixed-shape products below are bounded by
    // these caps; independently supplied cache sizes always use checked math.
    let rows = rows.min(context);
    let mut pool = layer_pool(context, rows)?;
    // Preserve the observed high-water for every envelope containing
    // the measured one. Do not add a second copy of those same roots.
    if slots == SERVED.envelope.slots
        && rows >= SERVED.envelope.prefill_rows
        && context >= SERVED.envelope.context_tokens
    {
        pool = pool.max(SERVED.bytes);
    }
    let slots = u64::from(slots);
    let state = product(&[slots, slot_state(context, rows, cache)?], "served slots")?;
    let forward = add(pool, graph(rows, slots)?, "served forward")?;
    // Cache::grow migrates one backing synchronously and publishes only
    // after copying. Allow one extra full slot, not the configured KV again.
    add(
        add(state, forward, "served scratch")?,
        cache.resident_bytes_per_slot,
        "served cache growth overlap",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: SharedKvPlan = SharedKvPlan {
        window_bytes: 5_242_880,
        compressed_bytes: 2_684_354_560,
        index_key_bytes: 671_088_640,
        compressor_state_bytes: 24_576,
        bytes_per_token: 3200,
        resident_bytes_per_slot: 3_360_710_656,
    };

    #[test]
    fn structural_history_covers_the_observed_joint_pool() -> Result<()> {
        let measured = SERVED.envelope;
        let bytes = layer_pool(measured.context_tokens, measured.prefill_rows)?;
        assert!(bytes >= SERVED.bytes && bytes >= SERVED.decode_bytes);
        Ok(())
    }

    #[test]
    fn score_and_merge_histories_keep_both_sides_of_a_bucket_boundary() -> Result<()> {
        // 1025 keys need two 1024-thread blocks. One query occupies
        // 4100 score bytes and 8192 ping-pong bytes, both in bucket 8192.
        assert_eq!(index_tiles(1024, 1)?, 2 * (8192 - 1));
        assert_eq!(index_tiles(1025, 1)?, 2 * (16384 - 1));
        // A 257th query reuses the first tile rather than doubling it.
        assert_eq!(index_tiles(1 << 20, 257)?, 2 * ((1_u64 << 31) - 1));
        Ok(())
    }

    #[test]
    fn full_cohort_covers_independent_arenas_recovery_and_one_growth() -> Result<()> {
        let rows = 8192;
        let one = bound(1 << 20, 1, rows, FULL)?;
        let four = bound(1 << 20, 4, rows, FULL)?;
        let arena = rows * (2 * 4 * 4 + (512 + 128) * 2 + (512 + 2048) * 4);
        let anchors = 2 * (FULL.window_bytes + FULL.compressor_state_bytes);
        assert!(four - one >= 3 * (arena + anchors));
        assert!(four - one < FULL.resident_bytes_per_slot);
        let without_growth = SharedKvPlan { resident_bytes_per_slot: 0, ..FULL };
        assert_eq!(four - bound(1 << 20, 4, rows, without_growth)?, FULL.resident_bytes_per_slot);
        Ok(())
    }

    #[test]
    fn unsupported_extents_and_overflow_fail_closed() {
        for (context, slots, rows) in [
            (0, 1, 1),
            (1_048_577, 1, 1),
            (1 << 20, 0, 1),
            (1 << 20, 5, 1),
            (1 << 20, 1, 0),
            (1 << 20, 1, 8193),
        ] {
            assert!(bound(context, slots, rows, FULL).is_err());
        }
        for cache in [
            SharedKvPlan { window_bytes: u64::MAX, ..FULL },
            SharedKvPlan { compressor_state_bytes: u64::MAX / 4, ..FULL },
            SharedKvPlan { resident_bytes_per_slot: u64::MAX, ..FULL },
        ] {
            assert!(bound(1 << 20, 4, 8192, cache).is_err());
        }
    }
}

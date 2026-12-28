//! Source-derived default 0731 bounds for ONE thread-local pool owner, using
//! mlx-native 0.27.2 allocation recipes. These are not measured calibration or
//! authorization for eight-slot/1M serving. `rows` bounds the owner's covered
//! history, not merely the last transaction. The caller binds the real profile;
//! persistence, GLP/grafts, diagnostics and unbounded request ownership are not
//! included here. No environment, device, tensor payload or filesystem access.

use anyhow::{ensure, Context, Result};

use super::super::{cache::Deepseek4CachePlan, Deepseek4Config};

const NATIVE_CONTEXT_MAX: u64 = 1_048_576;
const PREFILL_ROWS_MAX: u64 = 4_096;
const DECODE_WIDTH_MAX: u64 = 8;
const F32_BYTES: u64 = 4;
const ID_BYTES: u64 = 4;
const GATHER_TILE_ROWS: u64 = 256;
const INDEXER_BLOCK_THREADS: u64 = 1_024;
const PREFILL_SMALL_ORDINALS: u64 = 60; // 61 GPU ordinals minus one gathered tile.
const PREFILL_INPUT_ORDINALS: u64 = 52;
const PREFILL_GROUP_LAYERS: u64 = 4;
// IdMmScratch::alloc bounds top_k by eight; compact schedules use 32-row tiles.
const NATIVE_EXPERT_TOP_K_MAX: u64 = 8;
const NATIVE_EXPERT_TILE_ROWS: u64 = 32;
const NATIVE_ONE_ROW_ATTENTION_BYTES: u64 = 32_768;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct CanonicalScratchBound {
    pub(super) prefill_pool_bytes: u64,
    pub(super) decode_pool_bytes: u64,
    pub(super) prefill_graph_bytes: u64,
    pub(super) decode_graph_bytes: u64,
    pub(super) output_head_bytes: u64,
    pub(super) retained_logits_bytes: u64,
    pub(super) compact_snapshots_bytes: u64,
    pub(super) growth_cache_bytes: u64,
    pub(super) swap_cache_bytes: u64,
}

fn product(values: &[u64], term: &str) -> Result<u64> {
    values.iter().try_fold(1_u64, |total, &value| {
        total
            .checked_mul(value)
            .with_context(|| format!("canonical scratch overflow: {term}"))
    })
}

fn sum(values: &[u64], term: &str) -> Result<u64> {
    values.iter().try_fold(0_u64, |total, &value| {
        total
            .checked_add(value)
            .with_context(|| format!("canonical scratch overflow: {term}"))
    })
}

fn bucket(bytes: u64) -> Result<u64> {
    bytes
        .max(1)
        .checked_next_power_of_two()
        .context("canonical scratch power-of-two bucket overflow")
}

/// Sum of every power-of-two generation for each allocation ordinal: 2b-1.
/// Summing a family's maximum buckets first gives 2*bucket_sum-ordinals.
fn generations(bucket_sum: u64, ordinals: u64, family: &str) -> Result<u64> {
    bucket_sum
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_sub(ordinals))
        .with_context(|| format!("canonical scratch generation closure overflow: {family}"))
}

// Native ggml_capability.rs schedule sizing and IdMmScratch::alloc_with_top_k
// reserve the maximum of uniform and compact storage separately for each of
// htpe/hids. Two constructor objects coexist; neither belongs to the pool.
fn native_expert_mm_scratch_bytes(rows: u64, experts: u64) -> Result<u64> {
    let routed_rows = product(
        &[rows, NATIVE_EXPERT_TOP_K_MAX],
        "native expert routed-row capacity",
    )?;
    let compact_tiles = sum(
        &[
            routed_rows.div_ceil(NATIVE_EXPERT_TILE_ROWS),
            experts.min(routed_rows),
        ],
        "native expert compact tiles",
    )?
    .checked_sub(1)
    .context("native expert compact tile bound underflow")?
    .min(routed_rows);
    let uniform_htpe = product(&[ID_BYTES, experts], "native uniform expert counts")?;
    let compact_htpe = product(
        &[
            ID_BYTES,
            sum(
                &[
                    1,
                    product(&[3, compact_tiles], "native compact tile descriptors")?,
                ],
                "native compact descriptor words",
            )?,
        ],
        "native compact expert counts",
    )?;
    let uniform_hids = product(
        &[ID_BYTES, experts, rows],
        "native uniform expert row lists",
    )?;
    let compact_hids = product(
        &[
            ID_BYTES,
            sum(&[routed_rows, experts], "native compact expert row entries")?,
        ],
        "native compact expert row lists",
    )?;
    product(
        &[
            2,
            sum(
                &[
                    uniform_htpe.max(compact_htpe),
                    uniform_hids.max(compact_hids),
                ],
                "native constructor buffers",
            )?,
        ],
        "two native expert-MM constructors",
    )
}

fn canonical_geometry(cfg: &Deepseek4Config) -> bool {
    use super::super::layer_plan::Route0731;
    cfg.num_hidden_layers == 43
        && cfg.hidden_size == 4096
        && cfg.hidden_size_out == 16_384
        && cfg.hyper_connection_count == 4
        && cfg.num_attention_heads == 64
        && cfg.num_key_value_heads == 1
        && cfg.head_dim == 512
        && cfg.q_lora_rank == 1024
        && cfg.output_groups == 8
        && cfg.o_lora_rank == 1024
        && cfg.num_experts == 256
        && cfg.num_experts_per_tok == 6
        && cfg.num_shared_experts == 1
        && cfg.expert_intermediate_size == 2048
        && cfg.index_num_heads == 64
        && cfg.index_head_dim == 128
        && cfg.index_top_k == 512
        && cfg.sliding_window == 128
        && cfg.rope_head_dim == 64
        && cfg.vocab_size == 129_280
        && cfg.layer_plans.len() == 43
        && cfg.layer_plans.iter().try_fold([0; 3], |mut counts, plan| {
            let index = match plan.route0731()? {
                Route0731::Window => 0,
                Route0731::Indexed => 1,
                Route0731::Dense => 2,
            };
            counts[index] += 1;
            Some(counts)
        }) == Some([2, 21, 20])
}

/// Checked structural accounting for the default, ungrafted/non-GLP/
/// non-diagnostic route, not a serving-policy or measured-profile decision.
pub(super) fn canonical(
    cfg: &Deepseek4Config,
    context: u64,
    slots: u32,
    rows: u64,
) -> Result<Option<CanonicalScratchBound>> {
    ensure!(
        (1..=NATIVE_CONTEXT_MAX).contains(&context),
        "canonical scratch context must be in 1..={NATIVE_CONTEXT_MAX}"
    );
    ensure!(
        context <= u64::from(cfg.max_position_embeddings),
        "canonical scratch context exceeds the model-declared maximum"
    );
    ensure!(
        (1..=8).contains(&slots),
        "canonical scratch slots must be in 1..=8"
    );
    ensure!(rows > 0, "canonical scratch rows must be positive");
    if rows > PREFILL_ROWS_MAX || !canonical_geometry(cfg) {
        return Ok(None);
    }

    let hidden = u64::from(cfg.hidden_size);
    let hc = u64::from(cfg.hyper_connection_count);
    let heads = u64::from(cfg.num_attention_heads);
    let dim = u64::from(cfg.head_dim);
    let window = u64::from(cfg.sliding_window);
    let top_k = u64::from(cfg.index_top_k);
    let vocab = u64::from(cfg.vocab_size);
    let layers = u64::from(cfg.num_hidden_layers);

    // prefill_flash_attention.rs:49-96; compressed_attention_indexer/{layout,
    // plan}.rs; verifier_forward.rs grouped reset/input lifetimes. A dense
    // alternative has valid_compressed=0, hence rows<=127, and cannot combine
    // the largest context with the largest dense mask.
    let tile_rows = rows.min(GATHER_TILE_ROWS);
    let v4 = context / 4;
    let v128 = context / 128;
    let width =
        sum(&[window, top_k], "sparse width")?.max(sum(&[window, v128], "ratio-128 width")?);
    let gathered = bucket(product(&[2, tile_rows, width, dim], "gathered BF16 tile")?)?;
    let input_request = product(&[ID_BYTES, rows, width], "submission indices")?;
    let inputs = bucket(input_request)?;
    let candidates = [
        product(&[F32_BYTES, rows, heads, dim], "prefill Q/attention")?,
        product(
            &[2, dim, sum(&[window, rows, v4], "compact ratio-four rows")?],
            "compact ratio-four KV",
        )?,
        product(&[F32_BYTES, tile_rows, v4.max(1)], "indexer scores")?,
        product(
            &[
                F32_BYTES,
                tile_rows,
                2,
                v4.max(1).div_ceil(INDEXER_BLOCK_THREADS),
                top_k,
            ],
            "indexer top-k",
        )?,
        input_request,
        product(&[F32_BYTES, heads, width], "one-row logits")?,
    ];
    let small = bucket(candidates.into_iter().fold(0, u64::max))?;
    let prefill_pool_bytes = sum(
        &[
            generations(gathered, 1, "gathered tile")?,
            product(
                &[
                    PREFILL_SMALL_ORDINALS,
                    generations(small, 1, "ordinary prefill")?,
                ],
                "ordinary prefill histories",
            )?,
            product(
                &[
                    PREFILL_INPUT_ORDINALS,
                    generations(inputs, 1, "prefill input")?,
                ],
                "prefill input histories",
            )?,
        ],
        "prefill retained closure",
    )?;

    // compressed_attention_common.rs; ffn_forward.rs; joint_decode_core.rs;
    // joint_decode_rows.rs; native ops/deepseek_rows.rs. Each pair is the
    // audited sum of maximum buckets and allocation ordinals PER LAYER for
    // native context<=1M and independent/sequential width<=8. Alternative
    // families coexist conservatively across pool histories.
    let decode_families = [
        ("shared attention", 7_841_568, 27),
        ("FFN", 3_877_424, 23),
        ("eight per-row cores", 51_374_144, 160),
        ("batched core plan", 60_811_328, 23),
        ("projection fallback", 346_112, 48),
    ];
    let per_layer =
        decode_families
            .into_iter()
            .try_fold(0_u64, |total, (family, buckets, ordinals)| {
                sum(
                    &[total, generations(buckets, ordinals, family)?],
                    "decode layer closure",
                )
            })?;
    // joint_decode.rs: two 128-byte frequency buffers and 32-byte positions.
    let decode_pool_bytes = sum(
        &[
            product(&[layers, per_layer], "all decode layers")?,
            generations(288, 3, "global decode tables")?,
        ],
        "decode retained closure",
    )?;
    // Includes free AND in-use generations. Do not add the completion-only
    // 256 MiB retained cap for this same decode owner a second time.

    // forward.rs:57-87 and verifier_forward.rs cohort ownership. `rows` is
    // the maximum aggregate rows, not a payload-dependent routing result.
    let prefill_state = product(&[rows, hc, hidden, F32_BYTES], "prefill HC state")?;
    let prefill_graph_bytes = sum(
        &[
            product(&[3, prefill_state], "persistent cohort states")?,
            prefill_state,
            product(&[rows, hidden, F32_BYTES], "prefill gathered embeddings")?,
            product(&[rows, ID_BYTES], "prefill token IDs")?,
            native_expert_mm_scratch_bytes(rows, u64::from(cfg.num_experts))?,
            product(&[PREFILL_GROUP_LAYERS, ID_BYTES], "prefill MoE status")?,
            product(
                &[PREFILL_GROUP_LAYERS, NATIVE_ONE_ROW_ATTENTION_BYTES],
                "prefill native one-row attention",
            )?,
        ],
        "prefill graph coexistence",
    )?;
    // ffn_forward.rs persistent outputs/status survive until decode drain;
    // default forced-MV decode creates no native expert-MM constructor scratch.
    let decode_state = product(
        &[DECODE_WIDTH_MAX, hc, hidden, F32_BYTES],
        "decode HC state",
    )?;
    let decode_graph_bytes = sum(
        &[
            product(&[layers, decode_state], "persistent decode FFN outputs")?,
            product(&[layers, ID_BYTES], "decode MoE status")?,
            decode_state,
            product(
                &[DECODE_WIDTH_MAX, hidden, F32_BYTES],
                "decode gathered embeddings",
            )?,
            product(&[DECODE_WIDTH_MAX, ID_BYTES], "decode token IDs")?,
            product(
                &[layers, DECODE_WIDTH_MAX, NATIVE_ONE_ROW_ATTENTION_BYTES],
                "decode native attention",
            )?,
        ],
        "decode graph coexistence",
    )?;

    // output_forward.rs:85-121,217-260. Argmax's 12 KiB is threadgroup-local,
    // not a Metal allocation; only its three four-byte GPU buffers are added.
    let output_row = sum(
        &[
            product(
                &[F32_BYTES, u64::from(cfg.hidden_size_out)],
                "output HC input",
            )?,
            product(&[2, F32_BYTES, hc], "output HC pre/post")?,
            product(&[2, F32_BYTES, hidden], "output hidden intermediates")?,
            product(&[F32_BYTES, vocab], "output vocabulary")?,
        ],
        "output row",
    )?;
    let output_head_bytes = sum(
        &[
            product(&[DECODE_WIDTH_MAX, output_row], "width-eight output head")?,
            16,
            product(&[3, ID_BYTES], "greedy GPU buffers")?,
        ],
        "output head",
    )?;
    // Row views may retain their whole width-eight root. Deliberately count
    // aliases conservatively: session/request pairs, staging and a new root.
    let retained_logits_bytes = product(
        &[
            sum(
                &[
                    product(&[2, u64::from(slots)], "session/request logit roots")?,
                    2,
                ],
                "all logit roots",
            )?,
            DECODE_WIDTH_MAX,
            F32_BYTES,
            vocab,
        ],
        "retained logits",
    )?;

    // cache.rs snapshots copy only window + recurrent state, not compressed
    // or index KV. Use the actual public plan, avoiding a second state-layout
    // convention. The 128-token plan also supplies the swap cache allocation.
    let swap_plan = Deepseek4CachePlan::for_context(cfg, usize::try_from(window)?)?;
    let mut compact = 0_u64;
    let mut full_windows = 0_u64;
    for layer in &swap_plan.layers {
        full_windows = sum(
            &[full_windows, layer.window_kv.bytes],
            "full snapshot windows",
        )?;
        compact = sum(
            &[compact, layer.window_kv.bytes],
            "compact snapshot windows",
        )?;
        for state in [
            layer.main_kv_state.as_ref(),
            layer.main_score_state.as_ref(),
            layer.indexer_kv_state.as_ref(),
            layer.indexer_score_state.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            compact = sum(&[compact, state.bytes], "compact snapshot recurrent state")?;
        }
    }
    let compact_snapshots_bytes = product(
        &[2, u64::from(slots), compact],
        "two compact snapshots per slot",
    )?;
    let swap_cache_bytes = swap_plan.resident_bytes;
    let growth_cache_bytes = if context == window {
        swap_cache_bytes
    } else {
        let live_plan = Deepseek4CachePlan::for_context(cfg, usize::try_from(context)?)?;
        let live_windows = live_plan.layers.iter().try_fold(0_u64, |total, layer| {
            sum(&[total, layer.window_kv.bytes], "live cache windows")
        })?;
        // Keep the recipe's full-window M even for C<128: conservative, without
        // changing the configured context. For C>=128 this adjustment is zero.
        let window_allowance = full_windows
            .checked_sub(live_windows)
            .context("live cache windows exceed the canonical window bound")?;
        sum(
            &[live_plan.resident_bytes, window_allowance],
            "one extra growing cache",
        )?
    };

    Ok(Some(CanonicalScratchBound {
        prefill_pool_bytes,
        decode_pool_bytes,
        prefill_graph_bytes,
        decode_graph_bytes,
        output_head_bytes,
        retained_logits_bytes,
        compact_snapshots_bytes,
        growth_cache_bytes,
        swap_cache_bytes,
    }))
}

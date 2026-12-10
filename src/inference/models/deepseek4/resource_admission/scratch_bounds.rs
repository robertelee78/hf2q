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
        && cfg.compress_ratios.len() == 43
        && cfg
            .compress_ratios
            .iter()
            .filter(|&&ratio| ratio == 0)
            .count()
            == 2
        && cfg
            .compress_ratios
            .iter()
            .filter(|&&ratio| ratio == 4)
            .count()
            == 21
        && cfg
            .compress_ratios
            .iter()
            .filter(|&&ratio| ratio == 128)
            .count()
            == 20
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::models::deepseek4::cache_tests::config;

    fn canonical_config() -> Deepseek4Config {
        config(
            (0..43)
                .map(|layer| {
                    if layer < 2 {
                        0
                    } else if layer % 2 == 0 {
                        4
                    } else {
                        128
                    }
                })
                .collect(),
        )
    }

    #[test]
    fn noncanonical_geometry_does_not_acquire_the_recipe() {
        let mutations: [fn(&mut Deepseek4Config); 23] = [
            |cfg| cfg.num_hidden_layers = 42,
            |cfg| cfg.hidden_size = 2048,
            |cfg| cfg.hidden_size_out = 8192,
            |cfg| cfg.hyper_connection_count = 2,
            |cfg| cfg.num_attention_heads = 32,
            |cfg| cfg.num_key_value_heads = 2,
            |cfg| cfg.head_dim = 256,
            |cfg| cfg.q_lora_rank = 512,
            |cfg| cfg.output_groups = 4,
            |cfg| cfg.o_lora_rank = 512,
            |cfg| cfg.num_experts = 128,
            |cfg| cfg.num_experts_per_tok = 4,
            |cfg| cfg.num_shared_experts = 2,
            |cfg| cfg.expert_intermediate_size = 1024,
            |cfg| cfg.index_num_heads = 32,
            |cfg| cfg.index_head_dim = 64,
            |cfg| cfg.index_top_k = 256,
            |cfg| cfg.sliding_window = 64,
            |cfg| cfg.rope_head_dim = 32,
            |cfg| cfg.vocab_size = 128_000,
            |cfg| cfg.compress_ratios[0] = 4,
            |cfg| cfg.compress_ratios[2] = 8,
            |cfg| {
                let _ = cfg.compress_ratios.pop();
            },
        ];
        for mutate in mutations {
            let mut cfg = canonical_config();
            mutate(&mut cfg);
            assert_eq!(canonical(&cfg, 524_288, 4, 2048).unwrap(), None);
        }
    }

    #[test]
    fn invalid_numeric_envelopes_fail_closed() {
        let cfg = canonical_config();
        for context in [0, NATIVE_CONTEXT_MAX + 1, u64::MAX] {
            assert!(canonical(&cfg, context, 4, 2048).is_err());
        }
        for slots in [0, 9, u32::MAX] {
            assert!(canonical(&cfg, 524_288, slots, 2048).is_err());
        }
        assert!(canonical(&cfg, 524_288, 4, 0).is_err());
        for rows in [4097, u64::MAX] {
            assert_eq!(canonical(&cfg, 524_288, 4, rows).unwrap(), None);
        }
        let mut shorter = cfg;
        shorter.max_position_embeddings = 131_072;
        assert!(canonical(&shorter, 131_073, 4, 2048).is_err());
    }

    #[test]
    fn context_growth_preserves_pool_and_extra_cache_bounds() {
        let cfg = canonical_config();
        let mut previous = canonical(&cfg, 1, 8, 2048).unwrap().unwrap();
        for context in [4, 127, 128, 4096, 524_288, 1_048_576] {
            let next = canonical(&cfg, context, 8, 2048).unwrap().unwrap();
            assert!(next.prefill_pool_bytes >= previous.prefill_pool_bytes);
            assert!(next.decode_pool_bytes >= previous.decode_pool_bytes);
            assert!(next.growth_cache_bytes >= previous.growth_cache_bytes);
            previous = next;
        }
        let smaller = canonical(&cfg, 524_288, 8, 2048).unwrap().unwrap();
        assert!(previous.prefill_pool_bytes > smaller.prefill_pool_bytes);
        let live = Deepseek4CachePlan::for_context(&cfg, 1_048_576).unwrap();
        let swap = Deepseek4CachePlan::for_context(&cfg, 128).unwrap();
        assert_eq!(previous.growth_cache_bytes, live.resident_bytes);
        assert_eq!(previous.swap_cache_bytes, swap.resident_bytes);
        assert!(previous.growth_cache_bytes > previous.swap_cache_bytes);
    }

    #[test]
    fn compact_rollback_and_logits_ownership_scale_without_full_kv_copies() {
        let cfg = canonical_config();
        let one = canonical(&cfg, 1_048_576, 1, 2048).unwrap().unwrap();
        let eight = canonical(&cfg, 1_048_576, 8, 2048).unwrap().unwrap();
        // Independently audited snapshot payload: full windows plus recurrent
        // main/indexer states, never the context-linear compressed KV arrays.
        assert_eq!(one.compact_snapshots_bytes, 2 * 17_842_176);
        assert_eq!(eight.compact_snapshots_bytes, 16 * 17_842_176);
        assert!(eight.compact_snapshots_bytes < one.growth_cache_bytes);
        assert_eq!(eight.growth_cache_bytes, one.growth_cache_bytes);
        assert_eq!(eight.swap_cache_bytes, one.swap_cache_bytes);
        assert!(eight.retained_logits_bytes > one.retained_logits_bytes);
        let shallow = canonical(&cfg, 128, 8, 2048).unwrap().unwrap();
        assert_eq!(
            shallow.compact_snapshots_bytes,
            eight.compact_snapshots_bytes
        );
    }
    #[test]
    fn larger_default_serial_chunks_include_growing_native_constructor_storage() {
        let cfg = canonical_config();
        let small = canonical(&cfg, 1_048_576, 8, 2048).unwrap().unwrap();
        let large = canonical(&cfg, 1_048_576, 8, 4096).unwrap().unwrap();
        assert!(large.prefill_pool_bytes > small.prefill_pool_bytes);
        // Extra HC/cohort states, embedding and IDs alone are insufficient:
        // the two native constructor objects grow from 4,212,720 to 8,419,312
        // bytes (published native uniform/compact per-buffer maxima).
        let added_rows = 4096_u64 - 2048;
        let state_embedding_ids = added_rows * (4 * 4 * 4096 * 4 + 4096 * 4 + 4);
        assert_eq!(
            large.prefill_graph_bytes - small.prefill_graph_bytes,
            state_embedding_ids + (8_419_312 - 4_212_720)
        );
        assert_eq!(large.decode_pool_bytes, small.decode_pool_bytes);
        assert_eq!(large.decode_graph_bytes, small.decode_graph_bytes);
        assert_eq!(large.growth_cache_bytes, small.growth_cache_bytes);
        assert_eq!(large.compact_snapshots_bytes, small.compact_snapshots_bytes);
    }
}

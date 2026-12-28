//! Shared actual caller geometry; no GPU allocation or selection work.
use super::super::attention::{
    append_prefill_window_indices, compressed_attention_index_plan, compressed_indices,
    window_indices,
};
use super::super::layer_plan::Route0731;
use anyhow::{ensure, Context, Result};

pub(crate) struct AttentionLayout {
    pub(crate) index_storage: Vec<i32>,
    pub(crate) storage_stride: usize,
    pub(crate) attention_width: usize,
    pub(crate) indexer_output_offset: Option<usize>,
    pub(crate) raw_prefix_len: usize,
    pub(crate) compact_raw_kv_len: usize,
    pub(crate) compact_prefill_kv_len: usize,
    pub(crate) compressed_attention_offset: usize,
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_layout(
    route: Route0731,
    rows: usize,
    start_position: usize,
    graft: usize,
    window_capacity: usize,
    valid_compressed: usize,
    index_top_k: usize,
    prefill: bool,
) -> Result<AttentionLayout> {
    ensure!(
        rows > 0 && window_capacity > 0,
        "DeepSeek-V4 empty attention layout"
    );
    let end = start_position
        .checked_add(rows)
        .context("DeepSeek-V4 attention end overflow")?;
    u32::try_from(end).context("DeepSeek-V4 attention end exceeds u32")?;
    let raw_prefix_len = usize::from(rows > 1 && start_position > 0) * window_capacity;
    let compact_raw_kv_len = raw_prefix_len
        .checked_add(rows)
        .context("DeepSeek-V4 raw span overflow")?;
    let compact_prefill_kv_len = compact_raw_kv_len
        .checked_add(graft)
        .and_then(|v| v.checked_add(valid_compressed))
        .context("DeepSeek-V4 compact span overflow")?;
    let compressed_attention_offset = if rows > 1 {
        compact_raw_kv_len
    } else {
        window_capacity
    };
    let max_width = window_capacity
        .checked_add(graft)
        .and_then(|v| {
            v.checked_add(if route.indexed() {
                index_top_k
            } else {
                graft.checked_add(valid_compressed)?
            })
        })
        .context("DeepSeek-V4 index width overflow")?;
    rows.checked_mul(max_width)
        .and_then(|v| v.checked_mul(4))
        .context("DeepSeek-V4 index storage overflow")?;
    i32::try_from(
        compressed_attention_offset
            .checked_add(graft)
            .context("DeepSeek-V4 attention offset overflow")?,
    )
    .context("DeepSeek-V4 attention offset exceeds i32")?;
    let (index_storage, storage_stride, attention_width, indexer_output_offset) = if prefill {
        let window = if raw_prefix_len > 0 {
            append_prefill_window_indices(window_capacity, rows, start_position)?
        } else {
            window_indices(window_capacity, rows, start_position)?
        };
        // ADR-059 #308: fabricated graft rows index BETWEEN the
        // window and the compressed series (ratio 128) or the
        // ratio-4 indexer output region (the indexer kernel writes
        // its top-k slots at `indexer_output_offset`, past the
        // graft block, so the graft indices survive it).
        let tail_width = if route.indexed() {
            index_top_k
        } else {
            graft + valid_compressed
        };
        let raw_index_width = window
            .first()
            .map(Vec::len)
            .context("DeepSeek-V4 append window index row missing")?;
        let width = raw_index_width + graft + tail_width;
        let mut storage = vec![-1_i32; rows * width];
        let compressed = (route == Route0731::Dense)
            .then(|| {
                compressed_indices(
                    route.ratio() as usize,
                    rows,
                    start_position,
                    compressed_attention_offset,
                    graft,
                )
            })
            .transpose()?;
        for query in 0..rows {
            let row = &mut storage[query * width..(query + 1) * width];
            row[..raw_index_width].copy_from_slice(&window[query]);
            if route.indexed() {
                // The ratio-4 tail is the indexer output region
                // (filled by the lightning indexer kernel): the
                // graft block is planted here, ahead of it.
                for slot in 0..graft {
                    row[raw_index_width + slot] = (compressed_attention_offset + slot) as i32;
                }
            }
            // ratio-128: `compressed_indices` already emits the
            // graft block then the shifted real completed groups.
            if let Some(compressed) = compressed.as_ref() {
                row[raw_index_width + graft..].copy_from_slice(&compressed[query]);
            }
        }
        (
            storage,
            width,
            width,
            route.indexed().then_some(raw_index_width + graft),
        )
    } else {
        let plan = compressed_attention_index_plan(
            route,
            window_capacity,
            index_top_k,
            start_position,
            graft,
        )?;
        let storage_stride = plan.storage.len();
        (
            plan.storage,
            storage_stride,
            plan.attention_width,
            plan.indexer_output_offset,
        )
    };
    Ok(AttentionLayout {
        index_storage,
        storage_stride,
        attention_width,
        indexer_output_offset,
        raw_prefix_len,
        compact_raw_kv_len,
        compact_prefill_kv_len,
        compressed_attention_offset,
    })
}

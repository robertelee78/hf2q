//! Saved image construction; never reads live linear state as saved state.
use super::*;
use crate::inference::models::qwen35::kv_cache::{FullAttnKvSlot, HybridKvSlotAnchor};
use mlx_native::MlxBuffer;
fn buffers(layer: &FullAttnKvSlot) -> impl Iterator<Item = &MlxBuffer> {
    layer.tq.as_ref().into_iter()
        .flat_map(|tq| [&tq.k_packed, &tq.k_norms, &tq.v_packed, &tq.v_norms])
        .chain(layer.k.iter()).chain(layer.v.iter())
}
pub(super) struct SavedPlan {
    pub layout: state_layout::StateLayout,
    pub metadata: Value,
    cursors: Vec<u32>, mtp: Option<u32>, image_words: usize,
}
pub(super) fn plan(cache: &HybridKvCache, slot: SlotId, anchor: &HybridKvSlotAnchor,
    prefix: &[u32]) -> Result<SavedPlan> {
    let (length, generation, graft, cursors, mtp) = anchor.test_geometry();
    ensure!(length == prefix.len() && graft == 0 && cursors.len() == cache.full_attn.len(), "saved prefix/geometry mismatch");
    ensure!(mtp.is_some() == cache.mtp_slot.is_some(), "saved MTP geometry mismatch");
    let mut regions = Vec::new();
    for (layer, valid) in cache.full_attn.iter().zip(cursors.iter().copied())
        .chain(cache.mtp_slot.iter().zip(mtp)) {
        ensure!(valid <= layer.current_len[slot.0 as usize], "saved KV prefix is not append-only available");
        for b in buffers(layer) {
            let s = b.shape(); ensure!(s.len() == 4 && s[0] == cache.n_seqs as usize && valid as usize <= s[2], "saved KV descriptor");
            let bytes = s[1].checked_mul(valid as usize).and_then(|n| n.checked_mul(s[3]))
                .and_then(|n| n.checked_mul(b.dtype().size_of())).context("saved KV extent overflow")?;
            regions.push(bytes);
        }
    }
    let mut words = 0usize;
    for l in &cache.linear_attn {
        let s = l.conv_state.shape();
        ensure!(s.len() == 3 && s[2] == cache.n_seqs as usize && l.recurrent.element_count() % cache.n_seqs as usize == 0, "saved linear descriptor");
        let conv = s[0].checked_mul(s[1]).context("saved conv extent")?;
        let recurrent = l.recurrent.element_count() / cache.n_seqs as usize;
        words = words.checked_add(conv).and_then(|n| n.checked_add(recurrent)).context("saved image extent")?;
        regions.push(conv.checked_mul(4).context("conv bytes")?);
        regions.push(recurrent.checked_mul(4).context("recurrent bytes")?);
    }
    let layout = state_layout::StateLayout { cursors: cursors.len() + usize::from(mtp.is_some()),
        parity: cache.linear_attn.len(), regions, ledger: prefix.len() };
    layout.logical_bytes()?;
    Ok(SavedPlan { layout, metadata: serde_json::json!({"length":length,"state_generation":generation,"graft_len":graft,"prefix":prefix}),
        cursors: cursors.to_vec(), mtp, image_words: words })
}
pub(super) fn read(cache: &HybridKvCache, slot: SlotId, anchor: &HybridKvSlotAnchor,
    plan: &mut SavedPlan) -> Result<trace::State> {
    let mut regions = Vec::with_capacity(plan.layout.regions.len());
    for (layer, valid) in cache.full_attn.iter().zip(plan.cursors.iter().copied())
        .chain(cache.mtp_slot.iter().zip(plan.mtp)) {
        for b in buffers(layer) { regions.push(trace::rows(b, slot, valid)?); }
    }
    let image = anchor.test_image_words();
    ensure!(image.len() == plan.image_words, "saved image extent differs from pre-read plan");
    let mut offset = 0;
    for l in &cache.linear_attn {
        let recurrent = l.recurrent.element_count() / cache.n_seqs as usize;
        let s = l.conv_state.shape(); let conv = s[0] * s[1];
        let recurrent_words = &image[offset..offset + recurrent]; offset += recurrent;
        let conv_words = localization::conv_to_live(&image[offset..offset + conv], s[0], s[1])?; offset += conv;
        regions.push(bytemuck::cast_slice(&conv_words).to_vec());
        regions.push(bytemuck::cast_slice(recurrent_words).to_vec());
    }
    Ok(trace::State { target: std::mem::take(&mut plan.cursors), mtp: plan.mtp,
        parity: vec![false; cache.linear_attn.len()], regions })
}

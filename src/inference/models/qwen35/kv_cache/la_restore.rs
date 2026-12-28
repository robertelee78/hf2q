use anyhow::{anyhow, Context, Result};
use mlx_native::ops::copy::{dispatch_strided_copy_f32, StridedCopyParams};
use mlx_native::{CommandEncoder, DType, KernelRegistry, MlxBuffer};

use crate::serve::multi_seq_kv::SlotId;

use super::{HybridKvCache, LinearAttnStateSlot, SlotStateLineage};
use crate::inference::models::qwen35::Qwen35Variant;

/// DeltaNet capture-to-state restore implementation selected for a cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaRestoreRoute {
    Host,
    Gpu,
}

impl LaRestoreRoute {
    pub(crate) fn resolve(value: Option<&str>, variant: Qwen35Variant) -> Result<Self> {
        match value.map(str::trim) {
            Some("0") => Ok(Self::Host),
            Some("1") => Ok(Self::Gpu),
            Some(value) => Err(anyhow!(
                "HF2Q_QWEN_LA_GPU_RESTORE must be 0 or 1 (got {value:?})"
            )),
            None => match variant {
                // The matched P4b A/B was a Win with every promotion gate
                // passing. Qwen3.6 remains host-only without an override.
                Qwen35Variant::Dense => Ok(Self::Gpu),
                Qwen35Variant::Moe => Ok(Self::Host),
            },
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Gpu => "gpu",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaRestoreItem {
    pub slot: SlotId,
    pub capture_row: u32,
}

#[derive(Clone)]
pub(crate) struct LaAnchorImage {
    storage: MlxBuffer,
    layers: Vec<LaAnchorLayer>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LaAnchorLayer {
    recurrent_offset: usize,
    recurrent_elements: usize,
    conv_offset: usize,
    conv_elements: usize,
    channels: usize,
    k_minus_one: usize,
}

impl LaAnchorImage {
    pub(super) fn storage(&self) -> &MlxBuffer {
        &self.storage
    }

    /// Each layer's convolution and recurrent state, in the layout of a slot.
    pub(super) fn slot_regions(&self) -> Result<Vec<[Vec<u8>; 2]>> {
        let words = self.storage.as_slice::<u32>().context("map anchor image")?;
        let bytes = |words: &[u32]| words.iter().flat_map(|word| word.to_ne_bytes()).collect();
        let regions = self.layers.iter().map(|layer| {
            let image = &words[layer.conv_offset..layer.conv_offset + layer.conv_elements];
            let mut conv = vec![0; layer.conv_elements];
            for k in 0..layer.k_minus_one {
                for channel in 0..layer.channels {
                    conv[channel * layer.k_minus_one + k] = image[k * layer.channels + channel];
                }
            }
            let recurrent = layer.recurrent_offset..layer.recurrent_offset + layer.recurrent_elements;
            [bytes(&conv), bytes(&words[recurrent])]
        });
        Ok(regions.collect())
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.storage.data_byte_len()
    }

    pub(super) fn validate_cache_layout(&self, cache: &HybridKvCache) -> Result<()> {
        anyhow::ensure!(
            self.layers.len() == cache.linear_attn.len(),
            "anchor image: linear-attention layer count mismatch"
        );
        let elements = visit_anchor_layout(cache, |index, expected| {
            anyhow::ensure!(
                self.layers[index] == expected,
                "anchor image geometry mismatch at layer {index}"
            );
            Ok(())
        })?;
        anyhow::ensure!(
            self.storage.element_count() == elements,
            "anchor image geometry mismatch"
        );
        Ok(())
    }

    pub(crate) fn is_right_sized(&self) -> bool {
        self.storage.byte_len() == self.storage.data_byte_len()
    }

    /// Root identity, not equal image bytes. Each handle retains the owner
    /// for the entire comparison, so native IDs/Metal objects cannot be reused.
    pub(crate) fn shares_owner_with(&self, other: &Self) -> bool {
        match (self.storage.root_origin_snapshot(), other.storage.root_origin_snapshot()) {
            (mlx_native::RootOriginSnapshot::KnownNative { id: left, .. },
             mlx_native::RootOriginSnapshot::KnownNative { id: right, .. }) => left == right,
            _ => std::ptr::eq(&**self.storage.metal_buffer(), &**other.storage.metal_buffer()),
        }
    }

    /// Linear-attention layers this image holds.
    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Layer `layer`'s regions of the image, for a forward that writes the
    /// checkpoint itself (the cue fold): the recurrent state in the slot
    /// layout, and the convolution state in the image's `[K-1, channels]`
    /// layout.
    pub(crate) fn boundary_views(&self, layer: usize) -> Result<LaBoundaryViews> {
        let layout = self
            .layers
            .get(layer)
            .ok_or_else(|| anyhow!("anchor image has no linear layer {layer}"))?;
        Ok(LaBoundaryViews {
            recurrent: f32_view(
                &self.storage,
                layout.recurrent_offset,
                layout.recurrent_elements,
                "anchor image boundary recurrent",
            )?,
            conv: f32_view(
                &self.storage,
                layout.conv_offset,
                layout.conv_elements,
                "anchor image boundary conv",
            )?,
        })
    }

}

/// One layer's destinations in a checkpoint image (see
/// [`LaAnchorImage::boundary_views`]).
pub(crate) struct LaBoundaryViews {
    pub(crate) recurrent: MlxBuffer,
    pub(crate) conv: MlxBuffer,
}

pub(crate) struct LaAnchorRestorePlan {
    slot: SlotId,
    lineage: SlotStateLineage,
    cursors: Vec<u32>,
    mtp_cursor: Option<u32>,
    copies: LaRestorePlan,
}

struct ConvCopy {
    source: MlxBuffer,
    destination: MlxBuffer,
    channels: u32,
    k_minus_one: u32,
}

struct RecurrentCopy {
    source: MlxBuffer,
    destination: MlxBuffer,
    bytes: u64,
}

struct RestoreCopy {
    conv: ConvCopy,
    recurrent: RecurrentCopy,
}

struct SnapshotCopy {
    conv_source: MlxBuffer,
    conv_destination: MlxBuffer,
    recurrent_source: MlxBuffer,
    recurrent_destination: MlxBuffer,
    recurrent_bytes: u64,
    channels: u32,
    k_minus_one: u32,
}

/// Fully validated capture-to-state restore. Every view is bounded before an
/// encoder is created, so a refusal cannot partially mutate GPU state.
pub(crate) struct LaRestorePlan {
    copies: Vec<RestoreCopy>,
}

fn current_recurrent(layer: &LinearAttnStateSlot, slot: usize) -> &MlxBuffer {
    if layer.pp_flipped[slot] {
        &layer.recurrent_scratch
    } else {
        &layer.recurrent
    }
}

fn current_conv(layer: &LinearAttnStateSlot, slot: usize) -> &MlxBuffer {
    if layer.pp_flipped[slot] {
        &layer.conv_state_scratch
    } else {
        &layer.conv_state
    }
}

fn f32_view(
    buffer: &MlxBuffer,
    offset_elements: usize,
    elements: usize,
    what: &str,
) -> Result<MlxBuffer> {
    if buffer.dtype() != DType::F32 {
        return Err(anyhow!("{what}: expected F32, got {:?}", buffer.dtype()));
    }
    let offset_bytes = offset_elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("{what}: byte offset overflow"))?;
    let byte_len = elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("{what}: byte length overflow"))?;
    let end = offset_bytes
        .checked_add(byte_len)
        .ok_or_else(|| anyhow!("{what}: byte range overflow"))?;
    if end > buffer.data_byte_len() {
        return Err(anyhow!(
            "{what}: byte range [{offset_bytes}, {end}) exceeds logical length {}",
            buffer.data_byte_len()
        ));
    }
    let relative_offset =
        u64::try_from(offset_bytes).context("f32_view: offset does not fit u64")?;
    buffer
        .byte_offset()
        .checked_add(relative_offset)
        .ok_or_else(|| anyhow!("{what}: absolute byte offset overflow"))?;
    Ok(buffer.slice_view(relative_offset, elements))
}

fn views_overlap(left: &MlxBuffer, right: &MlxBuffer) -> Result<bool> {
    if left.contents_ptr() != right.contents_ptr() {
        return Ok(false);
    }
    let left_end = left
        .byte_offset()
        .checked_add(
            u64::try_from(left.data_byte_len())
                .context("views_overlap: left length does not fit u64")?,
        )
        .ok_or_else(|| anyhow!("views_overlap: left range overflow"))?;
    let right_end = right
        .byte_offset()
        .checked_add(
            u64::try_from(right.data_byte_len())
                .context("views_overlap: right length does not fit u64")?,
        )
        .ok_or_else(|| anyhow!("views_overlap: right range overflow"))?;
    Ok(left.byte_offset() < right_end && right.byte_offset() < left_end)
}

fn visit_anchor_layout(
    cache: &HybridKvCache, mut visit: impl FnMut(usize, LaAnchorLayer) -> Result<()>,
) -> Result<usize> {
    let n_seqs = cache.n_seqs as usize;
    anyhow::ensure!(n_seqs > 0, "anchor image: n_seqs is zero");
    let mut offset = 0usize;
    for (index, layer) in cache.linear_attn.iter().enumerate() {
        anyhow::ensure!(
            layer.recurrent.element_count() % n_seqs == 0,
            "anchor image: recurrent layer {index} is not slot-aligned"
        );
        let recurrent_elements = layer.recurrent.element_count() / n_seqs;
        let shape = layer.conv_state.shape();
        anyhow::ensure!(
            shape.len() == 3 && shape[2] == n_seqs,
            "anchor image: conv layer {index} shape {shape:?} is not [channels, K-1, n_seqs]"
        );
        let channels = shape[0];
        let k_minus_one = shape[1];
        let conv_elements = channels
            .checked_mul(k_minus_one)
            .ok_or_else(|| anyhow!("anchor image: conv element overflow"))?;
        let recurrent_offset = offset;
        offset = offset
            .checked_add(recurrent_elements)
            .ok_or_else(|| anyhow!("anchor image: recurrent offset overflow"))?;
        let conv_offset = offset;
        offset = offset
            .checked_add(conv_elements)
            .ok_or_else(|| anyhow!("anchor image: conv offset overflow"))?;
        visit(index, LaAnchorLayer {
            recurrent_offset,
            recurrent_elements,
            conv_offset,
            conv_elements,
            channels,
            k_minus_one,
        })?;
    }
    Ok(offset)
}

fn anchor_layout(cache: &HybridKvCache) -> Result<(Vec<LaAnchorLayer>, usize)> {
    let mut layers = Vec::with_capacity(cache.linear_attn.len());
    let elements = visit_anchor_layout(cache, |_, layer| {
        layers.push(layer);
        Ok(())
    })?;
    Ok((layers, elements))
}

impl HybridKvCache {
    pub(crate) fn set_la_restore_route(&mut self, route: LaRestoreRoute) {
        self.la_restore_route = route;
    }

    pub(crate) fn slot_anchor_image_bytes(&self) -> Result<usize> {
        let (_, elements) = anchor_layout(self)?;
        elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow!("anchor image byte length overflow"))
    }

    /// A zeroed, right-sized checkpoint image with this cache's layout.
    fn allocate_anchor_image(&self) -> Result<LaAnchorImage> {
        let (layers, elements) = anchor_layout(self)?;
        let bytes = elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow!("anchor image byte length overflow"))?;
        let image = LaAnchorImage {
            storage: self
                .device
                .alloc_buffer(bytes, DType::F32, vec![elements])
                .map_err(|error| anyhow!("allocate anchor image: {error}"))?,
            layers,
        };
        anyhow::ensure!(
            image.is_right_sized(),
            "anchor image owner is not right-sized"
        );
        Ok(image)
    }

    /// The image whose [`LaAnchorImage::storage`] held `bytes`.
    pub(super) fn anchor_image_from(&self, bytes: &[u8]) -> Result<LaAnchorImage> {
        let mut image = self.allocate_anchor_image()?;
        let storage = image.storage.as_mut_slice::<u8>().context("map anchor image")?;
        anyhow::ensure!(storage.len() == bytes.len(), "the saved state has another size");
        storage.copy_from_slice(bytes);
        Ok(image)
    }

    /// An empty checkpoint image for a boundary that a forward crosses and
    /// captures itself: its DeltaNet layers write their state at the
    /// boundary into [`LaAnchorImage::boundary_views`], in the layout
    /// [`Self::snapshot_la_anchor`] gives a snapshot taken there.
    pub(crate) fn boundary_anchor_image(&self) -> Result<LaAnchorImage> {
        self.allocate_anchor_image()
    }

    pub(crate) fn snapshot_la_anchor(&mut self, slot: SlotId) -> Result<LaAnchorImage> {
        let slot_index = slot.0 as usize;
        let n_seqs = self.n_seqs as usize;
        anyhow::ensure!(
            slot_index < n_seqs,
            "snapshot_la_anchor: slot {} outside n_seqs={}",
            slot.0,
            self.n_seqs
        );
        let mut image = self.allocate_anchor_image()?;

        match self.la_restore_route {
            LaRestoreRoute::Host => {
                let destination = image
                    .storage
                    .as_mut_slice::<u32>()
                    .context("snapshot_la_anchor: map image")?;
                for (layer, layout) in self.linear_attn.iter().zip(&image.layers) {
                    let recurrent_per_slot = layout.recurrent_elements;
                    let recurrent_start = slot_index
                        .checked_mul(recurrent_per_slot)
                        .ok_or_else(|| anyhow!("snapshot_la_anchor: recurrent slot overflow"))?;
                    let recurrent = current_recurrent(layer, slot_index)
                        .as_slice::<u32>()
                        .context("snapshot_la_anchor: map recurrent state")?;
                    destination
                        [layout.recurrent_offset..layout.recurrent_offset + recurrent_per_slot]
                        .copy_from_slice(
                            &recurrent[recurrent_start..recurrent_start + recurrent_per_slot],
                        );

                    let conv_start = slot_index
                        .checked_mul(layout.conv_elements)
                        .ok_or_else(|| anyhow!("snapshot_la_anchor: conv slot overflow"))?;
                    let conv = current_conv(layer, slot_index)
                        .as_slice::<u32>()
                        .context("snapshot_la_anchor: map conv state")?;
                    let output = &mut destination
                        [layout.conv_offset..layout.conv_offset + layout.conv_elements];
                    for k in 0..layout.k_minus_one {
                        for channel in 0..layout.channels {
                            output[k * layout.channels + channel] =
                                conv[conv_start + channel * layout.k_minus_one + k];
                        }
                    }
                }
            }
            LaRestoreRoute::Gpu => {
                let mut copies = Vec::with_capacity(self.linear_attn.len());
                for (layer, layout) in self.linear_attn.iter().zip(&image.layers) {
                    let recurrent_source = f32_view(
                        current_recurrent(layer, slot_index),
                        slot_index
                            .checked_mul(layout.recurrent_elements)
                            .ok_or_else(|| {
                                anyhow!("snapshot_la_anchor: recurrent source overflow")
                            })?,
                        layout.recurrent_elements,
                        "snapshot_la_anchor recurrent source",
                    )?;
                    let recurrent_destination = f32_view(
                        &image.storage,
                        layout.recurrent_offset,
                        layout.recurrent_elements,
                        "snapshot_la_anchor recurrent destination",
                    )?;
                    let conv_source = f32_view(
                        current_conv(layer, slot_index),
                        slot_index
                            .checked_mul(layout.conv_elements)
                            .ok_or_else(|| anyhow!("snapshot_la_anchor: conv source overflow"))?,
                        layout.conv_elements,
                        "snapshot_la_anchor conv source",
                    )?;
                    let conv_destination = f32_view(
                        &image.storage,
                        layout.conv_offset,
                        layout.conv_elements,
                        "snapshot_la_anchor conv destination",
                    )?;
                    copies.push(SnapshotCopy {
                        conv_source,
                        conv_destination,
                        recurrent_source,
                        recurrent_destination,
                        recurrent_bytes: u64::try_from(
                            layout.recurrent_elements * std::mem::size_of::<f32>(),
                        )
                        .context("snapshot_la_anchor: recurrent bytes do not fit u64")?,
                        channels: u32::try_from(layout.channels)
                            .context("snapshot_la_anchor: channels do not fit u32")?,
                        k_minus_one: u32::try_from(layout.k_minus_one)
                            .context("snapshot_la_anchor: K-1 does not fit u32")?,
                    });
                }
                let mut encoder = self
                    .device
                    .command_encoder()
                    .context("snapshot_la_anchor: create command encoder")?;
                let registry = self
                    .la_restore_registry
                    .get_or_insert_with(KernelRegistry::new);
                for copy in &copies {
                    dispatch_strided_copy_f32(
                        &mut encoder,
                        registry,
                        self.device.metal_device(),
                        &copy.conv_source,
                        &copy.conv_destination,
                        &StridedCopyParams {
                            rows: copy.k_minus_one,
                            cols: copy.channels,
                            stride_row: 1,
                            stride_col: copy.k_minus_one,
                        },
                    )
                    .context("snapshot_la_anchor: conv strided copy")?;
                }
                for copy in &copies {
                    encoder
                        .blit_copy_bytes(
                            &copy.recurrent_source,
                            0,
                            &copy.recurrent_destination,
                            0,
                            copy.recurrent_bytes,
                        )
                        .context("snapshot_la_anchor: recurrent blit")?;
                }
                encoder
                    .commit_and_wait_labeled("qwen35.anchor_snapshot")
                    .context("snapshot_la_anchor: GPU snapshot")?;
            }
        }
        Ok(image)
    }

    pub(super) fn validate_anchor_restore(
        &self,
        slot: SlotId,
        image: &LaAnchorImage,
        cursors: &[u32],
        mtp_cursor: Option<u32>,
    ) -> Result<()> {
        let slot_index = slot.0 as usize;
        anyhow::ensure!(
            slot_index < self.n_seqs as usize,
            "plan_anchor_restore: slot {} outside n_seqs={}",
            slot.0,
            self.n_seqs
        );
        anyhow::ensure!(
            cursors.len() == self.full_attn.len(),
            "plan_anchor_restore: full-attention layer count mismatch"
        );
        image.validate_cache_layout(self)?;
        for (index, (layer, &saved)) in self.full_attn.iter().zip(cursors).enumerate() {
            let live = *layer
                .current_len
                .get(slot_index)
                .ok_or_else(|| anyhow!("plan_anchor_restore: cursor missing at layer {index}"))?;
            anyhow::ensure!(
                live.max(layer.initialized_len[slot_index]) >= saved,
                "plan_anchor_restore: initialized rows behind saved cursor {saved} at layer {index}"
            );
        }
        match (&self.mtp_slot, mtp_cursor) {
            (Some(mtp), Some(saved)) => {
                let live = *mtp.current_len.get(slot_index).ok_or_else(|| {
                    anyhow!(
                        "plan_anchor_restore: MTP cursor missing for slot {}",
                        slot.0
                    )
                })?;
                anyhow::ensure!(
                    live.max(mtp.initialized_len[slot_index]) >= saved,
                    "plan_anchor_restore: initialized MTP rows behind saved {saved}"
                );
            }
            (None, None) => {}
            _ => anyhow::bail!("plan_anchor_restore: MTP presence mismatch"),
        }
        Ok(())
    }

    pub(crate) fn plan_anchor_restore(
        &self, slot: SlotId, image: &LaAnchorImage, cursors: &[u32],
        mtp_cursor: Option<u32>,
    ) -> Result<LaAnchorRestorePlan> {
        self.validate_anchor_restore(slot, image, cursors, mtp_cursor)?;
        let slot_index = slot.0 as usize;

        let mut copies = Vec::with_capacity(self.linear_attn.len());
        for (layer, layout) in self.linear_attn.iter().zip(&image.layers) {
            let recurrent_source = f32_view(
                &image.storage,
                layout.recurrent_offset,
                layout.recurrent_elements,
                "plan_anchor_restore recurrent source",
            )?;
            let recurrent_destination = f32_view(
                &layer.recurrent,
                slot_index
                    .checked_mul(layout.recurrent_elements)
                    .ok_or_else(|| {
                        anyhow!("plan_anchor_restore: recurrent destination overflow")
                    })?,
                layout.recurrent_elements,
                "plan_anchor_restore recurrent destination",
            )?;
            let conv_source = f32_view(
                &image.storage,
                layout.conv_offset,
                layout.conv_elements,
                "plan_anchor_restore conv source",
            )?;
            let conv_destination = f32_view(
                &layer.conv_state,
                slot_index
                    .checked_mul(layout.conv_elements)
                    .ok_or_else(|| anyhow!("plan_anchor_restore: conv destination overflow"))?,
                layout.conv_elements,
                "plan_anchor_restore conv destination",
            )?;
            anyhow::ensure!(
                !views_overlap(&recurrent_source, &recurrent_destination)?
                    && !views_overlap(&conv_source, &conv_destination)?,
                "plan_anchor_restore: source overlaps destination"
            );
            copies.push(RestoreCopy {
                conv: ConvCopy {
                    source: conv_source,
                    destination: conv_destination,
                    channels: u32::try_from(layout.channels)
                        .context("plan_anchor_restore: channels do not fit u32")?,
                    k_minus_one: u32::try_from(layout.k_minus_one)
                        .context("plan_anchor_restore: K-1 does not fit u32")?,
                },
                recurrent: RecurrentCopy {
                    source: recurrent_source,
                    destination: recurrent_destination,
                    bytes: u64::try_from(layout.recurrent_elements * std::mem::size_of::<f32>())
                        .context("plan_anchor_restore: recurrent bytes do not fit u64")?,
                },
            });
        }
        Ok(LaAnchorRestorePlan {
            slot,
            lineage: self.slot_state_lineage(slot)?,
            cursors: cursors.to_vec(),
            mtp_cursor,
            copies: LaRestorePlan { copies },
        })
    }

    pub(crate) fn apply_anchor_restore(&mut self, mut plan: LaAnchorRestorePlan) -> Result<()> {
        anyhow::ensure!(
            self.slot_state_lineage(plan.slot)? == plan.lineage,
            "apply_anchor_restore: slot lineage changed after preflight"
        );
        // An anchor can restore deeper than today's cursor after a shallow
        // restore. Preserve every initialized high water before publication.
        let required = plan.cursors.iter().copied().chain(plan.mtp_cursor)
            .max().unwrap_or(0);
        self.ensure_fa_backing(required as usize)?;
        match self.la_restore_route {
            LaRestoreRoute::Host => {
                for copy in &mut plan.copies.copies {
                    let source = copy
                        .conv
                        .source
                        .as_slice::<u32>()
                        .context("apply_anchor_restore: map conv source")?;
                    let destination = copy
                        .conv
                        .destination
                        .as_mut_slice::<u32>()
                        .context("apply_anchor_restore: map conv destination")?;
                    let channels = copy.conv.channels as usize;
                    let k_minus_one = copy.conv.k_minus_one as usize;
                    for channel in 0..channels {
                        for k in 0..k_minus_one {
                            destination[channel * k_minus_one + k] = source[k * channels + channel];
                        }
                    }
                    let source = copy
                        .recurrent
                        .source
                        .as_slice::<u8>()
                        .context("apply_anchor_restore: map recurrent source")?;
                    let destination = copy
                        .recurrent
                        .destination
                        .as_mut_slice::<u8>()
                        .context("apply_anchor_restore: map recurrent destination")?;
                    destination.copy_from_slice(source);
                }
            }
            LaRestoreRoute::Gpu => {
                let mut encoder = self
                    .device
                    .command_encoder()
                    .context("apply_anchor_restore: create command encoder")?;
                self.encode_la_restore(&mut encoder, &plan.copies)?;
                encoder
                    .commit_and_wait_labeled("qwen35.anchor_restore")
                    .context("apply_anchor_restore: GPU restore")?;
            }
        }
        let slot_index = plan.slot.0 as usize;
        for (layer, saved) in self.full_attn.iter_mut().zip(plan.cursors) {
            layer.current_len[slot_index] = saved;
        }
        if let (Some(mtp), Some(saved)) = (self.mtp_slot.as_mut(), plan.mtp_cursor) {
            mtp.current_len[slot_index] = saved;
        }
        for layer in &mut self.linear_attn {
            layer.pp_flipped[slot_index] = false;
        }
        Ok(())
    }

    /// Validate every layer and destination before any GPU command is encoded.
    pub(crate) fn plan_la_restore(&self, items: &[LaRestoreItem]) -> Result<LaRestorePlan> {
        for (index, item) in items.iter().enumerate() {
            if item.slot.0 >= self.n_seqs {
                return Err(anyhow!(
                    "plan_la_restore: SlotOutOfRange slot={} max_slots={}",
                    item.slot.0,
                    self.n_seqs
                ));
            }
            if items[..index].iter().any(|prior| prior.slot == item.slot) {
                return Err(anyhow!(
                    "plan_la_restore: duplicate destination slot {}",
                    item.slot.0
                ));
            }
        }
        if items.is_empty() {
            return Ok(LaRestorePlan { copies: Vec::new() });
        }

        let copy_count = self
            .linear_attn
            .len()
            .checked_mul(items.len())
            .ok_or_else(|| anyhow!("plan_la_restore: copy-count overflow"))?;
        let mut copies = Vec::with_capacity(copy_count);
        let n_seqs = self.n_seqs as usize;

        for (layer_index, layer) in self.linear_attn.iter().enumerate() {
            let capture = layer.capture_states.as_ref().ok_or_else(|| {
                anyhow!("plan_la_restore: linear_attn[{layer_index}].capture_states is absent")
            })?;
            let conv_capture = layer.conv_capture_states.as_ref().ok_or_else(|| {
                anyhow!("plan_la_restore: linear_attn[{layer_index}].conv_capture_states is absent")
            })?;

            let recurrent_total = layer.recurrent.element_count();
            if recurrent_total == 0 || recurrent_total % n_seqs != 0 {
                return Err(anyhow!(
                    "plan_la_restore: linear_attn[{layer_index}] recurrent elements {recurrent_total} are not a positive multiple of n_seqs {n_seqs}"
                ));
            }
            let recurrent_per_slot = recurrent_total / n_seqs;
            let capture_denominator = recurrent_per_slot
                .checked_mul(n_seqs)
                .ok_or_else(|| anyhow!("plan_la_restore: recurrent denominator overflow"))?;
            if capture.element_count() % capture_denominator != 0 {
                return Err(anyhow!(
                    "plan_la_restore: linear_attn[{layer_index}] capture geometry is not slot/token aligned"
                ));
            }
            let capture_rows = capture.element_count() / capture_denominator;

            let conv_shape = layer.conv_state.shape();
            if conv_shape.len() != 3 || conv_shape[2] != n_seqs {
                return Err(anyhow!(
                    "plan_la_restore: linear_attn[{layer_index}] conv_state shape {:?} is not [channels, K-1, n_seqs={n_seqs}]",
                    conv_shape
                ));
            }
            let channels = conv_shape[0];
            let k_minus_one = conv_shape[1];
            let conv_per_slot = channels
                .checked_mul(k_minus_one)
                .ok_or_else(|| anyhow!("plan_la_restore: conv geometry overflow"))?;
            if conv_per_slot == 0
                || layer.conv_state.element_count()
                    != conv_per_slot
                        .checked_mul(n_seqs)
                        .ok_or_else(|| anyhow!("plan_la_restore: conv slot geometry overflow"))?
            {
                return Err(anyhow!(
                    "plan_la_restore: linear_attn[{layer_index}] conv state geometry is inconsistent"
                ));
            }
            let conv_denominator = conv_per_slot
                .checked_mul(n_seqs)
                .ok_or_else(|| anyhow!("plan_la_restore: conv denominator overflow"))?;
            if conv_capture.element_count() % conv_denominator != 0 {
                return Err(anyhow!(
                    "plan_la_restore: linear_attn[{layer_index}] conv capture geometry is not slot/token aligned"
                ));
            }
            let conv_capture_rows = conv_capture.element_count() / conv_denominator;
            if conv_capture_rows != capture_rows {
                return Err(anyhow!(
                    "plan_la_restore: linear_attn[{layer_index}] recurrent capture depth {capture_rows} differs from conv depth {conv_capture_rows}"
                ));
            }

            for item in items {
                let row = (item.slot.0 as usize)
                    .checked_mul(capture_rows)
                    .and_then(|base| base.checked_add(item.capture_row as usize))
                    .ok_or_else(|| anyhow!("plan_la_restore: capture row overflow"))?;
                if item.capture_row as usize >= capture_rows {
                    return Err(anyhow!(
                        "plan_la_restore: capture row {} >= depth {} for linear_attn[{layer_index}]",
                        item.capture_row,
                        capture_rows
                    ));
                }
                let slot = item.slot.0 as usize;
                let recurrent_source = f32_view(
                    capture,
                    row.checked_mul(recurrent_per_slot)
                        .ok_or_else(|| anyhow!("plan_la_restore: recurrent source overflow"))?,
                    recurrent_per_slot,
                    "plan_la_restore recurrent source",
                )?;
                let recurrent_destination = f32_view(
                    current_recurrent(layer, slot),
                    slot.checked_mul(recurrent_per_slot).ok_or_else(|| {
                        anyhow!("plan_la_restore: recurrent destination overflow")
                    })?,
                    recurrent_per_slot,
                    "plan_la_restore recurrent destination",
                )?;
                if views_overlap(&recurrent_source, &recurrent_destination)? {
                    return Err(anyhow!(
                        "plan_la_restore: linear_attn[{layer_index}] recurrent source overlaps destination"
                    ));
                }
                let recurrent_bytes = recurrent_per_slot
                    .checked_mul(std::mem::size_of::<f32>())
                    .ok_or_else(|| anyhow!("plan_la_restore: recurrent byte length overflow"))?;
                let recurrent = RecurrentCopy {
                    source: recurrent_source,
                    destination: recurrent_destination,
                    bytes: u64::try_from(recurrent_bytes)
                        .context("plan_la_restore: recurrent byte length does not fit u64")?,
                };
                let conv_source = f32_view(
                    conv_capture,
                    row.checked_mul(conv_per_slot)
                        .ok_or_else(|| anyhow!("plan_la_restore: conv source overflow"))?,
                    conv_per_slot,
                    "plan_la_restore conv source",
                )?;
                let conv_destination = f32_view(
                    current_conv(layer, slot),
                    slot.checked_mul(conv_per_slot)
                        .ok_or_else(|| anyhow!("plan_la_restore: conv destination overflow"))?,
                    conv_per_slot,
                    "plan_la_restore conv destination",
                )?;
                if views_overlap(&conv_source, &conv_destination)? {
                    return Err(anyhow!(
                        "plan_la_restore: linear_attn[{layer_index}] conv source overlaps destination"
                    ));
                }
                let conv = ConvCopy {
                    source: conv_source,
                    destination: conv_destination,
                    channels: u32::try_from(channels)
                        .context("plan_la_restore: channels do not fit u32")?,
                    k_minus_one: u32::try_from(k_minus_one)
                        .context("plan_la_restore: K-1 does not fit u32")?,
                };
                copies.push(RestoreCopy { conv, recurrent });
            }
        }

        Ok(LaRestorePlan { copies })
    }

    /// Encode compute copies first, then recurrent blits, matching the P4a
    /// ordering that passed both metallib paths.
    pub(crate) fn encode_la_restore(
        &mut self,
        encoder: &mut CommandEncoder,
        plan: &LaRestorePlan,
    ) -> Result<()> {
        let registry = self
            .la_restore_registry
            .get_or_insert_with(KernelRegistry::new);
        for copy in &plan.copies {
            let copy = &copy.conv;
            dispatch_strided_copy_f32(
                encoder,
                registry,
                self.device.metal_device(),
                &copy.source,
                &copy.destination,
                &StridedCopyParams {
                    rows: copy.channels,
                    cols: copy.k_minus_one,
                    stride_row: 1,
                    stride_col: copy.channels,
                },
            )
            .context("encode_la_restore: conv strided copy")?;
        }
        for copy in &plan.copies {
            let copy = &copy.recurrent;
            encoder
                .blit_copy_bytes(&copy.source, 0, &copy.destination, 0, copy.bytes)
                .context("encode_la_restore: recurrent blit")?;
        }
        Ok(())
    }

    /// Restore one speculative capture row through the configured route.
    pub(crate) fn rollback_la(&mut self, slot: SlotId, capture_row: u32) -> Result<()> {
        match self.la_restore_route {
            LaRestoreRoute::Host => self.rollback_la_to(slot, capture_row),
            LaRestoreRoute::Gpu => {
                let plan = self.plan_la_restore(&[LaRestoreItem { slot, capture_row }])?;
                if plan.copies.is_empty() {
                    return Ok(());
                }
                let mut encoder = self
                    .device
                    .command_encoder()
                    .context("rollback_la: create command encoder")?;
                self.encode_la_restore(&mut encoder, &plan)?;
                encoder
                    .commit_and_wait_labeled("qwen35.la_restore")
                    .context("rollback_la: GPU capture restore")
            }
        }
    }
}

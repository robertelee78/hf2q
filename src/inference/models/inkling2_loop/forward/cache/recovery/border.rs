//! Positions inside a tile. The rings on their way would be gone when the
//! tile ends, so each visit writes them into the image of the position itself.
use super::super::super::{planes, sequence::WINDOW, wide};
use super::image::Storage;
use super::*;
use mlx_native::{
    metal::MTLResourceOptions, ops::inkling_state::VisitCache, CommandEncoder, DType,
    KernelRegistry, MlxBuffer, MlxDevice,
};
use rayon::prelude::*;

const PAGE: usize = 16384;

/// What one visit leaves at the border, as parts of the image.
struct Part {
    /// Key and value of the ring. A global visit only appends.
    ring: Option<[MlxBuffer; 2]>,
    history: [MlxBuffer; 4],
    /// The rows that the last step before the border displaced.
    undo: MlxBuffer,
}

pub(in crate::inference::models::inkling2_loop::forward) struct Border {
    /// Rows of the tile before it.
    pub(in crate::inference::models::inkling2_loop::forward) rows: usize,
    /// Set when the tile begins.
    pub(in crate::inference::models::inkling2_loop::forward) prefix: Hash,
    layout: Layout,
    // Before the memory that they show.
    parts: Vec<Part>,
    image: Storage,
}

impl Border {
    pub(super) fn position(&self) -> usize {
        self.layout.position
    }

    pub(super) fn charge(&self) -> usize {
        self.image.charge
    }

    /// Room for the position `rows` after the cursor, which lies in the tile
    /// that begins there.
    pub(super) fn new(t: &Target<'_>, rows: usize) -> Result<Option<Self>> {
        let layout = Layout::at(t, t.cursor + rows)?;
        let bytes = layout.rings + layout.journal;
        let Some((mut image, warm)) = Storage::reserve(t, bytes, usize::MAX)? else {
            return Ok(None);
        };
        let data = image.data_mut()?;
        if !warm {
            // The first write to each new page costs more than the copy itself.
            let pages = data.par_chunks_mut(PAGE).with_min_len(64);
            pages.for_each(|page| page[0] = 0);
        }
        // The mapping starts on a page and holds whole pages.
        let whole = t.ops.device.metal_device().new_buffer_with_bytes_no_copy(
            data.as_mut_ptr().cast(),
            bytes.next_multiple_of(PAGE) as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );
        let whole = MlxBuffer::from_raw(whole, DType::BF16, vec![bytes / 2]);
        let mut at = 0;
        let mut take = |elements: usize| {
            let part = whole.slice_view(2 * at as u64, elements);
            at += elements;
            part
        };
        let mut rings = Vec::with_capacity(t.slots.len());
        for (slot, &global) in t.slots.iter().zip(&layout.global) {
            let size = slot.regions(layout.position, false).map(|r| r.len());
            let ring = (!global).then(|| [take(size[0]), take(size[1])]);
            rings.push((ring, [2, 3, 4, 5].map(|i| take(size[i]))));
        }
        let parts = rings
            .into_iter()
            .zip(&t.slots)
            .map(|((ring, history), slot)| {
                let undo = take(slot.history_len(layout.position - 1, true));
                Part {
                    ring,
                    history,
                    undo,
                }
            });
        let parts = parts.collect();
        ensure!(at * 2 == bytes, "wrong Inkling border extent");
        Ok(Some(Self {
            rows,
            prefix: [0; 32],
            layout,
            parts,
            image,
        }))
    }

    /// Write what the visit of `slot` leaves there, before it commits. All
    /// rows of the ring come from the tile itself.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::inference::models::inkling2_loop::forward) fn encode(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        slot: usize,
        visit: &planes::Visit<'_>,
        kv: [&MlxBuffer; 2],
        raw: [&MlxBuffer; 4],
    ) -> Result<()> {
        ensure!(self.rows >= WINDOW, "Inkling border too early");
        let Part {
            ring,
            history: [kh, vh, ah, fh],
            undo,
        } = &self.parts[slot];
        let writers = 2 * raw[0].shape()[1] + 2 * raw[2].shape()[1];
        let displaced = undo.element_count() - writers;
        if displaced > 0 {
            if self.rows > WINDOW {
                wide::ring(e, r, d, self.rows - 1 - WINDOW, kv, undo)?;
            } else {
                // The row before the tile, in the last place of the ring.
                let ring = [visit.cache.keys, visit.cache.values]
                    .map(|plane| plane.with_shape(vec![WINDOW, plane.element_count() / WINDOW]));
                let [key, value] = ring;
                wide::ring(e, r, d, WINDOW - 1, [&key?, &value?], undo)?;
            }
        }
        let writers = undo.slice_view(2 * displaced as u64, writers);
        wide::trail(e, r, d, self.rows - 5, raw, &writers)?;
        let there = planes::Visit {
            rows: self.rows,
            cache: VisitCache {
                keys: ring.as_ref().map_or(kh, |ring| &ring[0]),
                values: ring.as_ref().map_or(vh, |ring| &ring[1]),
                key_history: kh,
                value_history: vh,
                attention_history: ah,
                ffn_history: fh,
            },
            ..*visit
        };
        let copied = if ring.is_some() { WINDOW } else { 0 };
        there.copy(e, r, d, kv, raw, copied)
    }

    /// The position, once the tile has settled.
    pub(super) fn anchor(self) -> Anchor {
        Anchor::of(self.layout, self.prefix, self.image, self.parts)
    }
}

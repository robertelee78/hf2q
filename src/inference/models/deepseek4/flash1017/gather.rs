//! Only the layer-zero prefix may be in flight while the host fills the
//! verification tail. Its two Engram tables use separate, persistent roots.
use super::*;

pub(super) enum LayerRows<'a> {
    Ready(&'a [half::bf16]),
    // This layer's table, uploaded by an interrupted prompt.
    Retained(&'a MlxBuffer),
    Deferred(&'a mut TailRows),
    // Both uploads are already populated before an earlier group submits.
    Prepared(&'a TailRows),
}

#[derive(Default)]
pub(super) struct TailRows([Option<MlxBuffer>; 2]);

impl TailRows {
    pub(super) fn reserve(&mut self, device: &MlxDevice, rows: usize, width: usize) -> Result<()> {
        for root in &mut self.0 {
            ensure!(root.is_none(), "duplicate verification upload");
            *root = Some(allocate(device, rows, width)?);
        }
        Ok(())
    }

    pub(super) fn fill(&mut self, selected: &[half::bf16], width: usize) -> Result<()> {
        for (slot, buffer) in self.0.iter_mut().enumerate() {
            let buffer = buffer
                .as_mut()
                .context("missing verification Engram binding")?;
            upload(buffer, selected, slot, width)?;
        }
        Ok(())
    }
}

pub(super) fn upload(
    buffer: &mut MlxBuffer,
    selected: &[half::bf16],
    slot: usize,
    width: usize,
) -> Result<()> {
    let rows = buffer.shape()[0];
    let dest = buffer.as_mut_slice::<u16>()?;
    if selected.len() == dest.len() {
        dest.copy_from_slice(selected.reinterpret_cast());
    } else {
        let per_token = selected.len() / rows;
        for (out, token) in dest
            .chunks_exact_mut(width)
            .zip(selected.chunks_exact(per_token))
        {
            out.copy_from_slice(token[slot * width..(slot + 1) * width].reinterpret_cast());
        }
    }
    Ok(())
}

impl Encode<'_, '_> {
    pub(super) fn layer_engram(
        &mut self,
        layer: usize,
        input: &MlxBuffer,
        selected: LayerRows<'_>,
        width: usize,
        text_mask: Option<&MlxBuffer>,
    ) -> Result<Option<MlxBuffer>> {
        let LayerPlan::Flash1017 {
            engram_slot: Some(slot),
            ..
        } = self.cfg.layer_plans[layer]
        else {
            return Ok(None);
        };
        let gathered;
        let binding = match selected {
            LayerRows::Ready(rows) => {
                let mut root = allocate(self.device, self.rows, width)?;
                upload(&mut root, rows, slot, width)?;
                gathered = root;
                &gathered
            }
            LayerRows::Retained(rows) => {
                ensure!(
                    rows.shape() == [self.rows, width],
                    "invalid retained Engram rows"
                );
                rows
            }
            LayerRows::Prepared(tail) => {
                let root = tail.0[slot]
                    .as_ref()
                    .context("unprepared verification upload")?;
                ensure!(root.shape() == [self.rows, width], "verification upload shape");
                root
            }
            LayerRows::Deferred(tail) => {
                ensure!(tail.0[slot].is_none(), "duplicate verification Engram slot");
                tail.0[slot].insert(allocate(self.device, self.rows, width)?)
            }
        };
        self.inject_engram(layer, input, binding, text_mask)
            .map(Some)
    }
}

pub(super) fn allocate(device: &MlxDevice, rows: usize, width: usize) -> Result<MlxBuffer> {
    alloc_persistent(device, DType::BF16, vec![rows, width], "Engram layer rows")
}

/// One table's rows for a wide prompt span, in the buffer of the span before.
pub(super) fn gather_rows(
    device: &MlxDevice,
    previous: Option<MlxBuffer>,
    rows: usize,
    width: usize,
    slot: usize,
    selected: &[half::bf16],
) -> Result<MlxBuffer> {
    // The upload below writes `width` values into every row.
    let shape = vec![rows, width];
    let mut buffer = alloc_overwritten(device, previous, DType::BF16, shape, "Engram layer rows")?;
    upload(&mut buffer, selected, slot, width)?;
    Ok(buffer)
}

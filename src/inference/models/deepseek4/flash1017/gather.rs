//! Only the layer-zero prefix may be in flight while the host fills the
//! verification tail. Its two Engram tables use separate, persistent roots.
use super::*;

pub(super) enum LayerRows<'a> {
    Ready(&'a [half::bf16]),
    Deferred(&'a mut TailRows),
}

#[derive(Default)]
pub(super) struct TailRows([Option<MlxBuffer>; 2]);

impl TailRows {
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

fn upload(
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
        let mut gathered = alloc_persistent(
            self.device,
            DType::BF16,
            vec![self.rows, width],
            "Engram layer rows",
        )?;
        let binding = match selected {
            LayerRows::Ready(rows) => {
                upload(&mut gathered, rows, slot, width)?;
                &gathered
            }
            LayerRows::Deferred(tail) => {
                ensure!(tail.0[slot].is_none(), "duplicate verification Engram slot");
                tail.0[slot].insert(gathered)
            }
        };
        self.inject_engram(layer, input, binding, text_mask)
            .map(Some)
    }
}

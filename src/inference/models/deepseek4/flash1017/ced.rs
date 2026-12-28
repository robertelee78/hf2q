//! Transaction plan for the causal encoder/decoder split. The caller supplies
//! distance to the next required anchor, not just distance to end-of-request.
use super::super::layer_plan::Compressor1017;
use super::*;

pub(super) const WINDOW: usize = 128;
pub(super) const MIN_SPAN: usize = WINDOW + 256;

// A whole terminal span replaces Encode*, Replay and a short Last with one
// Replay. Tool results are mostly a few hundred to two thousand tokens, and
// each extra transaction costs more than the rows it carries.
pub(super) fn wide_replay(rows: usize) -> bool {
    (MIN_SPAN..=8192).contains(&rows)
}

// Only concatenate complete 512-row Encode steps. Split the router at
// 2048 and above, never the expert map. Leave Replay/Last alone.
pub(super) fn encode_group(available: usize, remaining: usize) -> Option<usize> {
    let whole = available.min(remaining.saturating_sub(MIN_SPAN)) / 512;
    match whole {
        0..=1 => None,
        2..=3 => Some(whole * 512),
        4..=7 => Some(2048),
        8..=15 => Some(4096),
        _ => Some(8192),
    }
}

#[derive(Clone, Copy)]
pub(super) enum Intent {
    All,
    Prompt { remaining: usize },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    All,
    Last,
    Encode,
    Replay,
}

impl Step {
    pub(super) fn plan(
        cache: &Cache,
        served: bool,
        rows: usize,
        intent: Intent,
        lane_budget: usize,
    ) -> Result<Self> {
        Self::resolve(
            served,
            cache.progress().decoder != cache.position(),
            rows,
            intent,
            lane_budget,
        )
    }
    fn resolve(
        served: bool,
        stale: bool,
        rows: usize,
        intent: Intent,
        lane_budget: usize,
    ) -> Result<Self> {
        let Intent::Prompt { remaining } = intent else {
            ensure!(!stale, "decode or verify on stale V4.1 decoder");
            return Ok(Self::All);
        };
        if !served {
            return Ok(Self::All);
        }
        if rows >= MIN_SPAN && remaining >= MIN_SPAN && lane_budget >= WINDOW {
            return Ok(Self::Encode);
        }
        ensure!(
            !stale || rows >= WINDOW,
            "V4.1 decoder requires a complete replay window"
        );
        Ok(if stale || rows >= MIN_SPAN {
            Self::Replay
        } else {
            Self::Last
        })
    }
    pub(super) fn decoder(self, cache: &Cache, end: usize) -> usize {
        if self == Self::Encode {
            cache.progress().decoder
        } else {
            end
        }
    }
    pub(super) fn tail(self, rotary: &Rotary, rows: usize) -> Result<Option<Rotary>> {
        if self != Self::Replay {
            return Ok(None);
        }
        let last = |buf: &MlxBuffer| tail(buf, rows, WINDOW);
        Ok(Some(Rotary {
            base: last(&rotary.base)?,
            compressed: last(&rotary.compressed)?,
            pairs: None,
        }))
    }
}

fn tail(buf: &MlxBuffer, rows: usize, keep: usize) -> Result<MlxBuffer> {
    let stride = buf.element_count() / rows;
    let mut shape = buf.shape().to_vec();
    shape[0] = keep;
    Ok(buf
        .slice_view(
            ((rows - keep) * stride * buf.dtype().size_of()) as u64,
            keep * stride,
        )
        .with_shape(shape)?)
}

impl<'a> Encode<'a, '_> {
    pub(super) fn compress_split(
        &mut self,
        layer: usize,
        storage: &Storage,
        pass: &mut Forward<'_>,
        state: &MlxBuffer,
        scratch: &mut MlxBufferPool,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<()> {
        // Everything allocated here is an input of the compressed rows, which
        // live in the arena. Lend it the layers' buffers: fresh ones would be
        // cleared by the host while the GPU waits.
        let recycle = true;
        let _layer = recycle.then(|| LayerScratch::enter(scratch));
        // Only the lagged mix feeds the compressor. The new HC coefficients
        // belong to the attention residual, so compute them on replayed rows only.
        let [coeff, _] = pass.steering();
        let x = pass.attention_pre_mix(layer, |prev, _| {
            if let Some(x) = self.compressor_input(layer, state, prev, &coeff, glp)? {
                return Ok(x);
            }
            let input = self.collapse(state, prev)?;
            self.norm(&input, &format!("blk.{layer}.attn_norm.weight"))
        })?;
        let buffers = storage.layer(layer, self.start + self.rows)?;
        self.publish_compressed_rows(layer, Compressor1017::Projection, &x, pass, &buffers)?;
        // The next layer may write to the same buffers.
        self.session.barrier();
        Ok(())
    }
    pub(super) fn enter_tail(&mut self, rotary: &'a Rotary) {
        self.start += self.rows - WINDOW;
        self.rows = WINDOW;
        self.rotary = rotary;
        self.floor = Some(self.start);
    }
    pub(super) fn replay_tail(
        &mut self,
        layer: usize,
        pass: &mut Forward<'_>,
        state: &MlxBuffer,
        rotary: &'a Rotary,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<MlxBuffer> {
        let [coeff, _] = pass.steering();
        let coeff = tail(&coeff, self.rows, WINDOW)?;
        let state = tail(state, self.rows, WINDOW)?;
        let state = self.wide_tail(layer, state, &coeff, glp)?;
        pass.replay_window(WINDOW)?;
        self.enter_tail(rotary);
        Ok(state)
    }
    pub(super) fn logits(
        &mut self,
        state: &MlxBuffer,
        pass: &Forward<'_>,
        step: Step,
    ) -> Result<MlxBuffer> {
        let mix = pass.head_pre_mix()?;
        if step == Step::All || self.rows == 1 {
            return self.forward_logits(state, mix);
        }
        let residual = tail(state, self.rows, 1)?;
        let mix = tail(mix, self.rows, 1)?;
        self.rows = 1;
        self.forward_logits(&residual, &mix)
    }
}

pub(super) fn tail_mask(mask: Option<&MlxBuffer>, rows: usize) -> Result<Option<MlxBuffer>> {
    let Some(mask) = mask else { return Ok(None) };
    Ok(Some(
        mask.slice_view((rows - WINDOW) as u64, WINDOW)
            .with_shape(vec![1, WINDOW])?,
    ))
}

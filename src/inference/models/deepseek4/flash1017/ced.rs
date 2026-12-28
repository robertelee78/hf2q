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
    #[cfg(test)]
    Slice,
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
        #[cfg(not(test))]
        let recycle = true;
        #[cfg(test)]
        let recycle = !trace::capturing();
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encode_groups_preserve_the_exact_replay_and_last_boundaries() -> Result<()> {
        assert_eq!(encode_group(1023, 8192), None);
        assert_eq!(encode_group(2048, 1024 + MIN_SPAN - 1), None);
        assert_eq!(encode_group(2048, 1024 + MIN_SPAN), Some(1024));
        assert_eq!(encode_group(2048, 1536 + MIN_SPAN - 1), Some(1024));
        assert_eq!(encode_group(2048, 1536 + MIN_SPAN), Some(1536));
        assert_eq!(encode_group(2047, 8192), Some(1536));
        assert_eq!(encode_group(2048, 2048 + MIN_SPAN - 1), Some(1536));
        assert_eq!(encode_group(2048, 2048 + MIN_SPAN), Some(2048));
        assert_eq!(encode_group(8192, 4479), Some(2048));
        assert_eq!(encode_group(8192, 4480), Some(4096));
        assert_eq!(encode_group(8192, 8575), Some(4096));
        assert_eq!(encode_group(8192, 8576), Some(8192));
        // Expand every offered group back to its control units. Include
        // sub-window remainders, exact multiples and the whole Replay tail.
        for span in 1..=9000 {
            for offer in [512, 1023, 1024, 1535, 1536, 2048, 8192] {
                let mut left = span;
                let mut stale = false;
                while left != 0 {
                    let rows = encode_group(offer, left).unwrap_or(left.min(512));
                    let plan = |stale, rows, remaining| {
                        Step::resolve(true, stale, rows, Intent::Prompt { remaining }, 512)
                    };
                    let group = plan(stale, rows, left - rows)?;
                    let mut width = rows;
                    while width != 0 {
                        let part = width.min(512);
                        left -= part;
                        width -= part;
                        assert_eq!(plan(stale, part, left)?, group);
                        stale = group == Step::Encode;
                        if rows > 512 {
                            assert!(stale);
                        }
                    }
                }
                assert!(!stale);
            }
        }
        Ok(())
    }

    #[test]
    fn one_replay_finishes_any_span_that_rebuilds_the_window() {
        assert!((MIN_SPAN..=8192).all(wide_replay));
        assert!(!wide_replay(MIN_SPAN - 1) && !wide_replay(8193));
    }

    #[test]
    fn stale_decoder_requires_the_entire_window_before_any_anchor_or_draw() -> Result<()> {
        let plan = |rows, remaining, stale| {
            Step::resolve(true, stale, rows, Intent::Prompt { remaining }, 512)
        };
        assert_eq!(plan(384, 384, false)?, Step::Encode);
        assert_eq!(plan(384, 383, false)?, Step::Replay);
        assert_eq!(plan(383, 384, false)?, Step::Last);
        assert_eq!(plan(128, 0, true)?, Step::Replay);
        assert!(plan(127, 0, true).is_err());
        assert!(Step::resolve(true, true, 6, Intent::All, 512).is_err());
        assert_eq!(
            Step::resolve(true, false, 384, Intent::Prompt { remaining: 1000 }, 127)?,
            Step::Replay
        );
        assert_eq!(Step::resolve(true, false, 6, Intent::All, 512)?, Step::All);
        assert_eq!(
            Step::resolve(false, false, 2048, Intent::Prompt { remaining: 8192 }, 512)?,
            Step::All
        );
        Ok(())
    }
}

#[cfg(test)]
impl Flash1017 {
    pub(crate) fn teacher_window(&mut self, tokens: &[u32], draft: &Draft) -> Result<()> {
        ensure!(
            tokens.len() == WINDOW && self.served.is_some(),
            "invalid teacher window"
        );
        let taps = MainTaps::allocate(self, WINDOW)?;
        self.forward_inner(
            tokens,
            &[],
            Some(&taps),
            Step::Slice,
            None,
            &mut PromptScratch::default(),
        )?;
        draft.capture(self, &taps, 0..WINDOW)
    }
}

//! Shared randomness for sampled speculative decoding.
//!
//! Adding independent Gumbel noise to scaled logits and taking the maximum
//! draws from their softmax. When the target and its drafter add the *same*
//! noise, their draws agree far more often than a greedy guess does, and the
//! target's own draw never depends on what the drafter proposed.
//!
//! Every token at every position has its own noise, a pure function of the
//! request seed, output index and token.
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

const BINS: usize = 4096;
// Outside these bins the quantile curves too fast to interpolate.
const EXACT: usize = BINS / 64;
// The target reads the rows its drafter just used: six for each of four slots.
const RECENT: usize = 32;
const STEP: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dice {
    pub(crate) seed: u64,
    /// Output index of the next draw.
    pub(crate) index: usize,
    pub(crate) temperature: f32,
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(STEP);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn quantile(u: f64) -> f32 {
    -(-u.ln()).ln() as f32
}

/// Interior quantiles at the bin edges, as (value, slope) pairs.
fn curve() -> &'static [(f32, f32)] {
    static CURVE: OnceLock<Vec<(f32, f32)>> = OnceLock::new();
    CURVE.get_or_init(|| {
        let edge = |i: usize| quantile(i.clamp(1, BINS - 1) as f64 / BINS as f64);
        (0..BINS).map(|i| (edge(i), edge(i + 1) - edge(i))).collect()
    })
}

fn gumbel(curve: &[(f32, f32)], bits: u64) -> f32 {
    let bin = (bits >> 52) as usize;
    if (EXACT..BINS - EXACT).contains(&bin) {
        let (value, slope) = curve[bin];
        let fraction = ((bits >> 28) & 0xff_ffff) as f32 * (1. / (1 << 24) as f32);
        return value + fraction * slope;
    }
    // Strictly inside (0, 1), so both logarithms are finite.
    quantile(((bits >> 12) as f64 + 0.5) / (1u64 << 52) as f64)
}

type Row = ((u64, u64, usize), Arc<[f32]>);

impl Dice {
    /// Noise for the draw `ahead` positions after `index`.
    pub(crate) fn row(&self, ahead: usize, vocab: usize) -> Arc<[f32]> {
        static ROWS: Mutex<VecDeque<Row>> = Mutex::new(VecDeque::new());
        let key = (self.seed, (self.index + ahead) as u64, vocab);
        let rows = || ROWS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, row)) = rows().iter().find(|(k, _)| *k == key) {
            return row.clone();
        }
        let base = mix(mix(self.seed) ^ key.1);
        let curve = curve();
        let row: Arc<[f32]> = (0..vocab as u64)
            .map(|id| gumbel(curve, mix(base.wrapping_add(id.wrapping_mul(STEP)))))
            .collect();
        let mut rows = rows();
        if rows.len() == RECENT {
            rows.pop_front();
        }
        rows.push_back((key, row.clone()));
        row
    }
}

//! Shared randomness for sampled speculative decoding.
//!
//! Adding independent Gumbel noise to scaled logits and taking the maximum
//! draws from their softmax. When the target and its drafter add the *same*
//! noise, their draws agree far more often than a greedy guess does, and the
//! target's own draw never depends on what the drafter proposed.
//!
//! Each position reads a pseudorandom window of one fixed table, so its noise
//! is a pure function of the request seed and output index.
use std::sync::OnceLock;

const TABLE: usize = 1 << 22;
const MAX_VOCAB: usize = 1 << 18;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dice {
    pub(crate) seed: u64,
    /// Output index of the next draw.
    pub(crate) index: usize,
    pub(crate) temperature: f32,
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn table() -> &'static [f32] {
    static VALUES: OnceLock<Vec<f32>> = OnceLock::new();
    VALUES.get_or_init(|| {
        (0..(TABLE + MAX_VOCAB) as u64)
            .map(|i| {
                // Strictly inside (0, 1), so both logarithms are finite.
                let u = ((mix(i ^ 0x6866_3271) >> 12) as f64 + 0.5) / (1u64 << 52) as f64;
                -(-u.ln()).ln() as f32
            })
            .collect()
    })
}

/// Build the table before the first request needs it.
pub(crate) fn prepare() {
    table();
}

impl Dice {
    pub(crate) fn supports(vocab: usize) -> bool {
        vocab <= MAX_VOCAB
    }

    /// Noise for the draw `ahead` positions after `index`.
    pub(crate) fn row(&self, ahead: usize, vocab: usize) -> &'static [f32] {
        let position = (self.index + ahead) as u64;
        let first = mix(mix(self.seed) ^ position) as usize % TABLE;
        &table()[first..first + vocab]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_noise_draws_from_the_softmax() {
        let logits = [2.0f32, 1.0, 0.0, -1.0, 0.5];
        let total: f32 = logits.iter().map(|x| x.exp()).sum();
        let mut counts = [0usize; 5];
        let draws = 200_000;
        for index in 0..draws {
            let dice = Dice { seed: 7, index, temperature: 1.0 };
            let noise = dice.row(0, logits.len());
            let score = |i: usize| logits[i] + noise[i];
            let best = (1..5).fold(0, |a, b| if score(b) > score(a) { b } else { a });
            counts[best] += 1;
        }
        for (count, logit) in counts.into_iter().zip(logits) {
            let (seen, expected) = (count as f32 / draws as f32, logit.exp() / total);
            assert!((seen - expected).abs() < 0.005, "{seen} {expected}");
        }
    }
}

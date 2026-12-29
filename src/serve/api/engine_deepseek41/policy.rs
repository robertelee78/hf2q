//! B6 DSpark policy: request-local confidence calibration.
//! The policy never samples and never sees unverified tokens.

// M5 Ultra prior, ms for the target token plus 0..5 proposed tokens. Scaling
// every rung to the measured plain cost cancels out of the width comparison.
// Proposal increments are 0.7 of the first measurement: paired sampled runs with
// identical text were faster at 0.7 than at 1.0 or 1.3, and no faster at 0.5.
const COST: [f32; 6] = [17.7, 23.2, 26.0, 28.8, 31.1, 35.0];

#[derive(Default)]
struct Bin {
    hits: f32,
    seen: f32,
}
#[derive(Default)]
pub(super) struct Policy {
    bins: [Bin; 12],
    selected: [usize; 5],
}
impl Policy {
    /// Choose the shortest prefix within 2% of the best expected tokens/ms.
    pub(super) fn choose(&mut self, logits: &[f32]) -> usize {
        let mut rates = [0.; 6];
        rates[0] = 1. / COST[0];
        let mut tokens = 1.;
        let mut survival = 1.;
        let mut best = rates[0];
        for (i, &logit) in logits.iter().enumerate() {
            let confidence = 1. / (1. + (-logit).exp());
            let bin = ((-4. * (1. - confidence).max(1e-3).log10()) as usize).min(11);
            self.selected[i] = bin;
            let b = &self.bins[bin];
            survival *= (b.hits + 3. * confidence) / (b.seen + 3.);
            tokens += survival;
            rates[i + 1] = tokens / COST[i + 1];
            best = best.max(rates[i + 1]);
        }
        rates.iter().position(|&r| r >= 0.98 * best).unwrap_or(0)
    }
    pub(super) fn observe(&mut self, depth: usize, accepted: usize, consumed: usize) {
        // Only reached proposals are observations. The mismatch is included;
        // neither a bonus draw nor the rejected suffix trains calibration.
        for (i, &index) in self.selected[..depth.min(consumed)].iter().enumerate() {
            let b = &mut self.bins[index];
            b.seen = b.seen * 0.97 + 1.;
            b.hits = b.hits * 0.97 + if i < accepted { 1. } else { 0. };
        }
    }
}

/// What a whole drafted round costs a lone agent, by its number of guesses. A
/// guess costs an M5 Max three times what it costs an M5 Ultra, so every Mac
/// learns its own numbers. They change speed only, never an answer.
pub(in crate::serve::api) struct RoundCost {
    /// Decayed count and sum of milliseconds for 0..=5 guesses.
    seen: [[f32; 2]; 6],
}

impl Default for RoundCost {
    fn default() -> Self {
        // Measured on M5 Ultra. A few rounds on this Mac outweigh it.
        const FIRST: [f32; 6] = [22.8, 26.4, 30.3, 34.1, 38.7, 42.9];
        Self { seen: FIRST.map(|ms| [0.5, 0.5 * ms]) }
    }
}

impl RoundCost {
    pub(in crate::serve::api) fn observe(&mut self, guesses: usize, round: std::time::Duration) {
        let Some(bin) = self.seen.get_mut(guesses) else { return };
        let ms = round.as_secs_f32() * 1e3;
        // A round that waited for something else says nothing about guesses.
        if bin[0] > 4. && ms > 2. * bin[1] / bin[0] {
            return;
        }
        *bin = [bin[0] * 0.98 + 1., bin[1] * 0.98 + ms];
    }

    /// Own measurements where there are enough, else the line through all.
    fn estimate(&self) -> [f32; 6] {
        let mut sums = [0f32; 4];
        for (x, [n, ms]) in self.seen.iter().enumerate() {
            let x = x as f32;
            for (sum, add) in sums.iter_mut().zip([*n, n * x, n * x * x, ms * x]) {
                *sum += add;
            }
        }
        let [n, nx, nxx, xy] = sums;
        let y: f32 = self.seen.iter().map(|bin| bin[1]).sum();
        let slope = ((n * xy - nx * y) / (n * nxx - nx * nx)).max(0.);
        let base = (y - slope * nx) / n;
        std::array::from_fn(|x| {
            let [count, ms] = self.seen[x];
            const LINE: f32 = 4.;
            ((ms + LINE * (base + slope * x as f32)) / (count + LINE)).max(1.)
        })
    }
}

/// Weight of the shared noise in a lone agent's guesses. The drafter is less
/// certain than the target, so full noise overrules it too often.
pub(super) const SOLO_NOISE: f32 = 0.75;

/// Length for a lone agent: most expected tokens per ms, from the confidence
/// and lead of each guess. Fitted for ADR-066 R1. With several agents a longer
/// draft delays everyone, so those rounds keep `Policy::choose`.
pub(super) fn solo(confidence: &[f32], leads: &[f32], cost: &RoundCost) -> usize {
    let cost = cost.estimate();
    let (mut tokens, mut survival) = (1., 1.);
    let (mut best, mut depth) = (1. / cost[0], 0);
    for (i, (c, lead)) in confidence.iter().zip(leads).enumerate() {
        survival /= 1. + (0.95 - 0.72 * c - 0.52 * lead.min(6.)).exp();
        tokens += survival;
        let rate = tokens / cost[i + 1];
        if rate > best {
            (best, depth) = (rate, i + 1);
        }
    }
    depth
}

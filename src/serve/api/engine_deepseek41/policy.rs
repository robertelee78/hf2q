//! B6 DSpark policy: request-local confidence calibration and probe backoff.
//! Only the cost of a plain step is shared across requests on a loaded model.
//! The policy never samples and never sees unverified tokens.
use std::time::Duration;

// M5 Ultra prior, ms for the target token plus 0..5 proposed tokens. Scaling
// every rung to the measured plain cost cancels out of the width comparison.
// Proposal increments are 0.7 of the first measurement: paired sampled runs with
// identical text were faster at 0.7 than at 1.0 or 1.3, and no faster at 0.5.
const COST: [f32; 6] = [17.7, 23.2, 26.0, 28.8, 31.1, 35.0];

pub(super) struct PlainCost {
    ms: f32,
    seeds: u8,
}
impl Default for PlainCost {
    fn default() -> Self {
        Self {
            ms: COST[0],
            seeds: 3,
        }
    }
}
impl PlainCost {
    pub(super) fn sample(&mut self, time: Duration) {
        let ms = time.as_secs_f32() * 1000.;
        if ms <= 0. {
            return;
        }
        if self.seeds > 0 {
            self.ms = if self.seeds == 3 { ms } else { self.ms.min(ms) };
            self.seeds -= 1;
        } else {
            self.ms += 0.1 * (ms.clamp(self.ms * 0.8, self.ms * 1.25) - self.ms);
        }
    }
}

#[derive(Default)]
struct Bin {
    hits: f32,
    seen: f32,
}
#[derive(Default)]
pub(super) struct Policy {
    bins: [Bin; 12],
    selected: [usize; 5],
    gain: f32,
    wall: f32,
    owed: u8,
    period: u8,
    pub(super) skipped: usize,
}
impl Policy {
    pub(super) fn draft(&mut self) -> bool {
        if self.owed == 0 {
            return true;
        }
        self.owed -= 1;
        self.skipped += 1;
        false
    }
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
    pub(super) fn record(
        &mut self,
        plain: &PlainCost,
        depth: usize,
        accepted: usize,
        consumed: usize,
        time: Duration,
    ) {
        self.observe(depth, accepted, consumed);
        let gain = plain.ms * consumed as f32;
        let wall = time.as_secs_f32() * 1000.;
        if self.wall == 0. {
            self.gain = gain;
            self.wall = wall.min(2. * gain);
        } else {
            self.gain += 0.3 * (gain - self.gain);
            self.wall += 0.3 * (wall.min(2. * self.wall) - self.wall);
        }
        if self.gain >= self.wall {
            self.period = (self.period / 2).max(1);
        } else {
            self.owed = self.period.max(1);
            self.period = (2 * self.owed).min(32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn width_stops_at_low_confidence_and_ignores_unreached_tail() {
        let mut p = Policy::default();
        let cost = PlainCost::default();
        assert_eq!(p.choose(&[-10.; 5]), 0);
        assert_eq!(p.choose(&[10., 10., -10., 10., 10.]), 2);
        assert_eq!(p.choose(&[10.; 5]), 5);
        // One proposed row costs less than before, so it takes one more miss.
        for _ in 0..4 {
            let depth = p.choose(&[0.9, 10., 10., 10., 10.]);
            assert!(depth > 0);
            p.record(&cost, depth, 0, 1, Duration::from_millis(10));
        }
        assert_eq!(p.choose(&[0.9]), 0);
        assert_eq!(p.choose(&[10.; 5]), 5);
    }
    #[test]
    fn probes_back_off_and_recover_without_retaining_request_history() {
        let mut p = Policy::default();
        let mut cost = PlainCost::default();
        for ms in [400, 100, 120, 900] {
            cost.sample(Duration::from_millis(ms));
        }
        assert!((cost.ms - 102.5).abs() < 0.001);
        for skip in [1, 2, 4, 8, 16, 32, 32] {
            assert!(p.draft());
            p.record(&cost, 0, 0, 1, Duration::from_secs(1));
            for _ in 0..skip {
                assert!(!p.draft());
            }
        }
        for _ in 0..12 {
            while !p.draft() {}
            p.record(&cost, 5, 5, 6, Duration::from_millis(10));
        }
        assert!(p.draft());
        assert!(Policy::default().draft());
    }
}

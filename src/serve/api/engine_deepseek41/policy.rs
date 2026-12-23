//! B6 DSpark policy: draft length from forecast odds, and probe backoff.
//! Only the cost of a plain step is shared across requests on a loaded model.
//! The policy never samples and never sees unverified tokens.
use std::time::Duration;

// M5 Ultra, ms for one whole drafted round with 0..5 guesses (ADR-066 R1).
const COST: [f32; 6] = [22.8, 26.4, 30.3, 34.1, 38.7, 42.9];
// With three or four agents a guess lengthens everyone's shared round. Price
// each at this share of a round without guesses (ADR-066 R1).
const SHARED_GUESS: f32 = 0.35;

pub(super) struct PlainCost {
    ms: f32,
    seeds: u8,
}
impl Default for PlainCost {
    fn default() -> Self {
        Self {
            ms: 17.7,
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

/// Best expected tokens per unit of round time. `odds` are the log odds
/// that the target draws each guess, given that it drew every earlier one.
/// `live` counts the agents decoding in this round.
pub(super) fn choose(odds: &[f32], live: usize) -> usize {
    let cost = |guesses: usize| {
        if live >= 3 {
            1. + SHARED_GUESS * guesses as f32
        } else {
            COST[guesses] / COST[0]
        }
    };
    let mut tokens = 1.;
    let mut survival = 1.;
    let (mut best, mut depth) = (1., 0);
    for (i, &x) in odds.iter().enumerate() {
        survival /= 1. + (-x).exp();
        tokens += survival;
        let rate = tokens / cost(i + 1);
        if rate > best {
            (best, depth) = (rate, i + 1);
        }
    }
    depth
}

#[derive(Default)]
pub(super) struct Policy {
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
    pub(super) fn record(
        &mut self,
        plain: &PlainCost,
        consumed: usize,
        time: Duration,
    ) {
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
        assert_eq!(choose(&[-10.; 5], 1), 0);
        assert_eq!(choose(&[10., 10., -10., 10., 10.], 1), 2);
        assert_eq!(choose(&[10.; 5], 1), 5);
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
            p.record(&cost, 1, Duration::from_secs(1));
            for _ in 0..skip {
                assert!(!p.draft());
            }
        }
        for _ in 0..12 {
            while !p.draft() {}
            p.record(&cost, 6, Duration::from_millis(10));
        }
        assert!(p.draft());
        assert!(Policy::default().draft());
    }
}

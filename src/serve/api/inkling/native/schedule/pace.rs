//! How many guesses are worth a row, from what the running server measures.
//!
//! A guess counts only if all guesses before it do, so its chance is the
//! product of theirs. Its row pays while that chance, in tokens, is more than
//! an average round would write in the time that the row adds.
//! The choice changes the time only: the text is the same with any number.

use super::draft;

/// Weight that an earlier round keeps with each new one.
const KEEP: f64 = 0.98;
/// Every so many rounds one guess more or less than the best is checked. If
/// all steps had the same rows, the cost of a row could not be seen.
const LOOK: u32 = 16;

#[derive(Default)]
pub(super) struct Pace {
    weight: f64,
    /// Averages over the steps: guesses and milliseconds.
    guesses: f64,
    time: f64,
    /// How both vary around them, for the straight line through the steps.
    spread: f64,
    slope: f64,
    /// Tokens and milliseconds of the rounds with a drafter.
    tokens: f64,
    total: f64,
    round: u32,
    /// What the drafter took for the step that comes next.
    pub(super) drafting: Option<f64>,
}

impl Pace {
    /// Leaves each conversation the guesses that are worth checking.
    pub(super) fn choose(&mut self, requests: &mut [draft::Request<'_, '_>]) {
        if self.spread <= 0.0 || self.total <= 0.0 {
            return;
        }
        let row = self.slope / self.spread;
        let least = row * self.tokens / self.total;
        self.round = self.round.wrapping_add(1);
        let look = self.round % LOOK == 0;
        for draft::Request {
            tokens, chances, ..
        } in requests
        {
            let mut chance = 1.0;
            let mut count = chances
                .iter()
                .take_while(|&&next| {
                    chance *= f64::from(next);
                    chance > least
                })
                .count();
            if look {
                count = count.checked_sub(1).unwrap_or(chances.len().min(1));
            }
            tokens.truncate(count);
        }
    }

    /// A step took `time` and wrote `tokens`.
    pub(super) fn record(&mut self, guesses: usize, time: f64, tokens: usize) {
        // Something else on the Mac may have held up a step.
        let time = if self.weight > 0.0 {
            time.min(2.0 * self.time)
        } else {
            time
        };
        self.weight = KEEP * self.weight + 1.0;
        let new = 1.0 / self.weight;
        let off = (guesses as f64 - self.guesses, time - self.time);
        self.guesses += new * off.0;
        self.time += new * off.1;
        self.spread = (1.0 - new) * (self.spread + new * off.0 * off.0);
        self.slope = (1.0 - new) * (self.slope + new * off.0 * off.1);
        if let Some(drafting) = self.drafting.take() {
            self.tokens = KEEP * self.tokens + tokens as f64;
            self.total = KEEP * self.total + drafting + time;
        }
    }
}

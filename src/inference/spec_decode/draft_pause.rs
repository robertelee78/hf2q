//! When drafting stops for a while.
//!
//! A drafted step pays when the tokens it kept are worth at least its wall
//! time in plain steps. After a step where recent drafts did not pay, the
//! model decodes plainly for 1, 2, 4, up to 32 steps, then tries again.
use std::time::Duration;

#[derive(Default)]
pub(crate) struct DraftPause {
    gain: f32,
    wall: f32,
    owed: u8,
    period: u8,
    pub(crate) skipped: usize,
}

impl DraftPause {
    pub(crate) fn draft(&mut self) -> bool {
        if self.owed == 0 {
            return true;
        }
        self.owed -= 1;
        self.skipped += 1;
        false
    }

    pub(crate) fn paused(&self) -> bool {
        self.owed > 0
    }

    /// `kept` tokens per conversation in `time`, against plain steps of
    /// `plain_ms`; `weight` is the share of this step in the running means.
    pub(crate) fn record(&mut self, plain_ms: f32, kept: f32, time: Duration, weight: f32) {
        let gain = plain_ms * kept;
        let wall = time.as_secs_f32() * 1000.;
        if self.wall == 0. {
            self.gain = gain;
            self.wall = wall.min(2. * gain);
        } else {
            self.gain += weight * (gain - self.gain);
            self.wall += weight * (wall.min(2. * self.wall) - self.wall);
        }
        if self.gain >= self.wall {
            self.period = (self.period / 2).max(1);
        } else {
            self.owed = self.period.max(1);
            self.period = (2 * self.owed).min(32);
        }
    }
}

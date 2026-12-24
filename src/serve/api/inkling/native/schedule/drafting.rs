//! Eight-round net-time trials, with eight target steps between losing trials.
use std::time::Duration;

#[derive(Default)]
pub(super) struct Speed {
    cooldown: usize,
    trial_rounds: usize,
    trial_cost: f64,
    trial_saved: f64,
    cohort: usize,
    baseline: f64,
    offered: usize,
    pending: usize,
    last_target: f64,
    last_draft: f64,
    last_accepted: usize,
    accepted: usize,
    verified: usize,
}

impl Speed {
    pub(super) fn limit(&self, wanted: usize, cohort: usize) -> usize {
        let no_guard = std::env::var("INK_DRAFT_PROOF_NO_GUARD").as_deref() == Ok("1");
        if (self.cooldown == 0 || no_guard) && self.cohort == cohort && self.baseline > 0. {
            wanted
        } else {
            0
        }
    }

    pub(super) fn scheduled(&mut self, proposals: usize) {
        self.pending = proposals;
    }

    pub(super) fn target(&mut self, elapsed: Duration, cohort: usize) {
        let proposals = std::mem::take(&mut self.pending);
        let seconds = elapsed.as_secs_f64();
        self.offered = proposals;
        self.verified += proposals;
        self.last_target = seconds;
        self.last_accepted = 0;
        if self.cohort != cohort {
            self.trial_rounds = 0;
            self.trial_cost = 0.;
            self.trial_saved = 0.;
        }
        if proposals == 0 {
            self.cooldown = self.cooldown.saturating_sub(1);
            self.baseline = if self.cohort == cohort && self.baseline > 0. {
                (self.baseline + seconds) * 0.5
            } else {
                seconds
            };
            self.cohort = cohort;
        }
    }

    pub(super) fn accepted(&mut self, elapsed: Duration) {
        self.accepted += 1;
        self.last_accepted += 1;
        self.last_target += elapsed.as_secs_f64();
    }

    pub(super) fn drafted(&mut self, elapsed: Duration, generated: usize) {
        if generated != 0 {
            self.last_draft = elapsed.as_secs_f64();
        }
    }

    pub(super) fn finish_window(&mut self) {
        if self.offered != 0 {
            self.trial_rounds += 1;
            self.trial_cost += self.last_target + self.last_draft;
            self.trial_saved += self.baseline * (self.last_accepted + 1) as f64;
            if self.trial_rounds == 8 {
                self.cooldown = if self.trial_cost >= self.trial_saved {
                    8
                } else {
                    0
                };
                self.trial_rounds = 0;
                self.trial_cost = 0.;
                self.trial_saved = 0.;
            }
        }
        self.offered = 0;
    }

    pub(super) fn proof_totals(&self) -> (usize, usize) {
        (self.accepted, self.verified)
    }

    pub(super) fn report(&self) {
        if self.verified != 0 {
            tracing::info!(
                accepted = self.accepted,
                offered = self.verified,
                "Inkling draft"
            );
        }
    }
}

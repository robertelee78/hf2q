//! Eight-round net-time trials, with eight target steps between losing trials.
use std::time::Duration;

#[derive(Clone, Copy, Default)]
struct Shape {
    steps: usize,
    accepted: usize,
    seconds: f64,
}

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
    generated: usize,
    steps: usize,
    rounds: usize,
    target_seconds: f64,
    draft_seconds: f64,
    shapes: [Shape; 5],
    accepted_lengths: [usize; 8],
}

impl Default for Speed {
    fn default() -> Self {
        Self {
            cooldown: 0,
            trial_rounds: 0,
            trial_cost: 0.,
            trial_saved: 0.,
            cohort: 0,
            baseline: 0.,
            offered: 0,
            pending: 0,
            last_target: 0.,
            last_draft: 0.,
            last_accepted: 0,
            accepted: 0,
            verified: 0,
            generated: 0,
            steps: 0,
            rounds: 0,
            target_seconds: 0.,
            draft_seconds: 0.,
            shapes: [Shape::default(); 5],
            accepted_lengths: [0; 8],
        }
    }
}

impl Speed {
    pub(super) fn limit(&self, wanted: usize, cohort: usize) -> usize {
        if self.cooldown == 0 && self.cohort == cohort && self.baseline > 0. {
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
        self.steps += 1;
        self.target_seconds += seconds;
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
        self.target_seconds += elapsed.as_secs_f64();
    }

    pub(super) fn drafted(&mut self, elapsed: Duration, generated: usize) {
        if generated != 0 {
            self.rounds += 1;
            self.generated += generated;
            self.last_draft = elapsed.as_secs_f64();
            self.draft_seconds += self.last_draft;
        }
    }

    pub(super) fn finish_window(&mut self) {
        let shape = &mut self.shapes[self.offered.min(4)];
        shape.steps += 1;
        shape.accepted += self.last_accepted;
        shape.seconds += self.last_target;
        if self.offered != 0 {
            self.accepted_lengths[self.last_accepted] += 1;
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

    #[cfg(test)]
    fn round(&mut self, accepted: usize) {
        self.drafted(Duration::from_millis(4), 7);
        self.scheduled(7);
        self.target(Duration::from_millis(20), 1);
        for _ in 0..accepted {
            self.accepted(Duration::ZERO);
        }
        self.finish_window();
    }

    pub(super) fn report(&self) {
        if self.rounds != 0 {
            let pending = self.shapes.iter().map(|s| s.steps).sum::<usize>() < self.steps;
            let mut accepted_lengths = self.accepted_lengths;
            if pending && self.offered != 0 {
                accepted_lengths[self.last_accepted] += 1;
            }
            tracing::info!(
                ?accepted_lengths,
                accepted = self.accepted,
                verified = self.verified,
                generated = self.generated,
                target_steps = self.steps,
                draft_rounds = self.rounds,
                target_cohort_ms_per_step = self.target_seconds * 1000. / self.steps as f64,
                draft_cohort_ms_per_round = self.draft_seconds * 1000. / self.rounds as f64,
                retry_after_steps = self.cooldown,
                "Inkling draft (cohort times are shared, not additive across conversations)"
            );
            // A terminal sample retires its lane before finish_window runs.
            let mut shapes = self.shapes;
            if pending {
                let shape = &mut shapes[self.offered.min(4)];
                shape.steps += 1;
                shape.accepted += self.last_accepted;
                shape.seconds += self.last_target;
            }
            for (i, shape) in shapes.iter().enumerate().filter(|(_, s)| s.steps != 0) {
                tracing::info!(
                    rows = i + 1,
                    includes_larger = i == 4,
                    target_steps = shape.steps,
                    accepted = shape.accepted,
                    target_cohort_ms_per_step = shape.seconds * 1000. / shape.steps as f64,
                    "Inkling verification shape (cohort times are shared)"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready() -> Speed {
        let mut speed = Speed::default();
        speed.target(Duration::from_millis(10), 1);
        speed
    }

    #[test]
    fn rejection_does_not_hide_profitable_later_rounds() {
        let mut speed = ready();
        speed.round(0);
        assert_eq!(speed.limit(7, 1), 7);
        for _ in 0..7 {
            speed.round(3);
        }
        assert_eq!(speed.limit(7, 1), 7);
    }

    #[test]
    fn losing_window_retries_after_eight_target_steps() {
        let mut speed = ready();
        for _ in 0..8 {
            speed.round(0);
        }
        assert_eq!(speed.limit(7, 1), 0);
        for _ in 0..7 {
            speed.target(Duration::from_millis(10), 1);
            speed.finish_window();
            assert_eq!(speed.limit(7, 1), 0);
        }
        speed.target(Duration::from_millis(10), 1);
        speed.finish_window();
        assert_eq!(speed.limit(7, 1), 7);
    }

    #[test]
    fn changed_cohort_does_not_inherit_a_partial_trial() {
        let mut speed = ready();
        for _ in 0..7 {
            speed.round(0);
        }
        speed.target(Duration::from_millis(15), 4);
        assert_eq!(speed.limit(1, 4), 1);
        assert_eq!(speed.trial_rounds, 0);
        assert_eq!(speed.limit(7, 1), 0);
    }
}

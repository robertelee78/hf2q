//! Alternate one drained prefill slice with bounded decoder work. Oldest
//! first is admission order, never the order of reusable physical slots. A
//! short prompt may go ahead of longer ones a bounded number of times.
use super::*;

/// A prompt with at most this many unread tokens may pass longer ones.
const SHORT: usize = 2048;
/// No waiting prompt is passed more often, or after this long.
const PASSES: u32 = 4;
const PASS_WINDOW: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Turn {
    Joint,
    Decode,
    Prompt { index: usize, live: usize },
}

impl Turn {
    pub(super) fn includes(self, index: usize, decoding: bool) -> bool {
        match self {
            Self::Joint => true,
            Self::Decode => decoding,
            Self::Prompt { index: head, .. } => index == head,
        }
    }
}

#[derive(Default)]
struct Queue {
    head: Option<(u64, usize)>,
    waiting: usize,
    live: usize,
    long: bool,
    vision: bool,
    parked: bool,
}

impl Queue {
    fn offer(&mut self, index: usize, order: u64, uncached: usize, parked: bool) {
        self.waiting += 1;
        self.long |= uncached >= 512;
        self.parked |= parked;
        if self.head.is_none_or(|(old, _)| order < old) {
            self.head = Some((order, index));
        }
    }

    fn pick(self, owed: &mut usize) -> Turn {
        let turns = std::mem::take(owed);
        let Some((_, oldest)) = self.head else {
            return Turn::Joint;
        };
        if !self.parked && (!self.long || self.vision || self.live + self.waiting == 1) {
            return Turn::Joint;
        }
        if self.live > 0 && turns > 0 {
            *owed = turns - 1;
            return Turn::Decode;
        }
        *owed = 1;
        Turn::Prompt {
            index: oldest,
            live: self.live,
        }
    }
}

impl Worker {
    /// Move the oldest short prompt that has not started to the front. It
    /// may interrupt a parked span: that state belongs to its own slot. Only
    /// one prompt passes at a time, so at most one span stays parked behind it.
    fn let_short_pass(&mut self) {
        let mut waiting = Vec::with_capacity(self.slots.len());
        for (i, lane) in self.slots.iter().enumerate() {
            let Some(slot) = lane else { continue };
            if slot.params.vision_fingerprint.is_some() {
                return;
            }
            if slot.token.is_none() {
                let left = self.cohort.uncached(&slot.pending, &slot.prompt);
                waiting.push((slot.arrival, i, left));
            }
        }
        waiting.sort_unstable();
        let Some(at) = waiting.iter().position(|w| w.2 <= SHORT) else {
            return;
        };
        let (_, short, left) = waiting[at];
        let ahead = &waiting[..at];
        // Position zero is already next, including a short one that passed.
        if ahead.is_empty()
            || ahead.iter().any(|&(_, i, _)| {
                self.slots[i].as_ref().is_some_and(|s| {
                    s.passed >= PASSES || s.passed_at.is_some_and(|t| t.elapsed() >= PASS_WINDOW)
                })
            })
        {
            return;
        }
        for &(_, i, _) in ahead {
            if let Some(slot) = &mut self.slots[i] {
                slot.passed += 1;
                slot.passed_at.get_or_insert_with(Instant::now);
            }
        }
        if let Some(slot) = &mut self.slots[short] {
            // Admission counts from one, and nothing else is at the front.
            slot.arrival = 0;
        }
        tracing::debug!(slot = short, left, "Flash-1017 short prompt goes first");
    }

    pub(super) fn next_turn(&mut self) -> Turn {
        if !self.interleave {
            return Turn::Joint;
        }
        self.let_short_pass();
        let mut q = Queue::default();
        for (i, lane) in self.slots.iter().enumerate() {
            let Some(slot) = lane else { continue };
            q.vision |= slot.params.vision_fingerprint.is_some();
            if slot.token.is_some() {
                q.live += 1;
            } else {
                q.offer(
                    i,
                    slot.arrival,
                    slot.prompt.tokens().len() - slot.pending.cached_tokens,
                    slot.prompt.parked(),
                );
            }
        }
        q.pick(&mut self.owed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_order_survives_slot_reuse_and_decoder_turns_are_bounded() {
        let mut owed = 2;
        for expected in [
            Turn::Decode,
            Turn::Decode,
            Turn::Prompt { index: 3, live: 1 },
        ] {
            let mut q = Queue {
                live: 1,
                ..Queue::default()
            };
            q.offer(0, 9, 8192, false);
            q.offer(3, 7, 8192, false);
            assert_eq!(q.pick(&mut owed), expected);
        }
        let mut q = Queue {
            vision: true,
            ..Queue::default()
        };
        q.offer(3, 7, 8192, true);
        q.offer(1, 10, 19, false);
        assert_eq!(q.pick(&mut owed), Turn::Prompt { index: 3, live: 0 });
    }

    #[test]
    fn no_debt_after_cancel_and_no_new_interleave_for_mixed_vision_or_small_suffixes() {
        let mut owed = 1;
        for (vision, rows) in [(true, 8192), (false, 511)] {
            let mut q = Queue {
                vision,
                live: 1,
                ..Queue::default()
            };
            q.offer(1, 3, rows, false);
            assert_eq!(q.pick(&mut owed), Turn::Joint);
            assert_eq!(owed, 0);
        }
        let mut q = Queue {
            live: 1,
            ..Queue::default()
        };
        q.offer(1, 4, 512, false);
        assert_eq!(q.pick(&mut owed), Turn::Prompt { index: 1, live: 1 });
        assert_eq!(
            Queue {
                live: 1,
                ..Queue::default()
            }
            .pick(&mut owed),
            Turn::Joint
        );
        assert_eq!(owed, 0);
    }
}

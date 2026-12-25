//! Alternate one drained prefill slice with bounded decoder work. Oldest
//! first is admission order, never the order of reusable physical slots. A
//! short prompt may go ahead of longer ones at a bounded rate. Short prompts
//! are read whole and one by one: together they take as long, and then every
//! one of them waits for all.
use super::*;

/// A prompt with at most this many unread tokens may pass longer ones, once
/// for each long span that finishes. Neither side can starve the other.
pub(super) const SHORT: usize = 2048;

/// Running agents write again once this many tokens of undivided prompts were
/// read.
pub(super) const PAUSE: usize = 512;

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
    live: usize,
    vision: bool,
    parked: bool,
}

impl Queue {
    fn offer(&mut self, index: usize, order: u64, parked: bool) {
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
        if !self.parked && self.vision {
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
            if !slot.params.pictures.is_empty() {
                return;
            }
            if slot.token.is_none() {
                let left = self.cohort.uncached(&slot.pending, &slot.prompt);
                waiting.push((slot.arrival, i, left));
            }
        }
        if waiting.is_empty() {
            self.passed = false;
        }
        waiting.sort_unstable();
        let Some(at) = waiting.iter().position(|w| w.2 <= SHORT) else {
            return;
        };
        let (_, short, left) = waiting[at];
        // Position zero is already next, including a short one that passed.
        if at == 0 || self.passed {
            return;
        }
        self.passed = true;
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
            q.vision |= !slot.params.pictures.is_empty();
            if slot.token.is_some() {
                q.live += 1;
            } else {
                q.offer(i, slot.arrival, slot.prompt.parked());
            }
        }
        // The small rest of an undivided prompt that was just read goes first.
        let next = q.head.and_then(|(_, i)| self.slots[i].as_ref());
        if self.read > 0
            && next.is_some_and(|s| {
                let at = s.pending.cursor();
                at > s.pending.cached_tokens && s.prompt.tokens().len() - at < PAUSE
            })
        {
            self.owed = 0;
        }
        let turn = q.pick(&mut self.owed);
        let Turn::Prompt { index, live } = turn else {
            self.read = 0;
            return turn;
        };
        let prompt = |i: usize| self.slots[i].as_ref().map(|s| &s.prompt);
        if !prompt(index).is_some_and(Prompt::reading) {
            return turn;
        }
        // Use the GPU for something else until the storage read is done.
        if let Some(index) = (0..self.slots.len())
            .find(|&i| prompt(i).is_some_and(|p| p.parked() && !p.reading())) {
            return Turn::Prompt { index, live };
        }
        if live > 0 {
            self.owed = 0;
            self.read = 0;
            return Turn::Decode;
        }
        turn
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
            q.offer(0, 9, false);
            q.offer(3, 7, false);
            assert_eq!(q.pick(&mut owed), expected);
        }
        let mut q = Queue {
            vision: true,
            ..Queue::default()
        };
        q.offer(3, 7, true);
        q.offer(1, 10, false);
        assert_eq!(q.pick(&mut owed), Turn::Prompt { index: 3, live: 0 });
    }

    #[test]
    fn no_debt_after_cancel_and_no_new_interleave_for_mixed_vision() {
        let mut owed = 1;
        let mut q = Queue {
            vision: true,
            live: 1,
            ..Queue::default()
        };
        q.offer(1, 3, false);
        assert_eq!(q.pick(&mut owed), Turn::Joint);
        assert_eq!(owed, 0);
        let mut q = Queue {
            live: 1,
            ..Queue::default()
        };
        q.offer(1, 4, false);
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

//! B6 DSpark policy: request-local confidence calibration.
//! The policy never samples and never sees unverified tokens.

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
    /// The chance that each guess is reached and right.
    pub(super) fn odds(&mut self, logits: &[f32]) -> [f32; 5] {
        let mut odds = [0.; 5];
        let mut survival = 1.;
        for (i, &logit) in logits.iter().enumerate() {
            let confidence = 1. / (1. + (-logit).exp());
            let bin = ((-4. * (1. - confidence).max(1e-3).log10()) as usize).min(11);
            self.selected[i] = bin;
            let b = &self.bins[bin];
            survival *= (b.hits + 3. * confidence) / (b.seen + 3.);
            odds[i] = survival;
        }
        odds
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
/// draft delays everyone, see [`SharedCost`].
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

/// What a round costs agents that write together. Every guess delays all of
/// them, and so does running the drafter. Learned on this Mac like
/// [`RoundCost`], and like it only a matter of speed.
pub(in crate::serve::api) struct SharedCost {
    /// Milliseconds of drafting for each number of agents drafted for.
    draft: [f32; 4],
    /// Milliseconds of a round without guesses, by number of agents. Such a
    /// round has a graph of its own, which a single guess gives up.
    plain: [f32; 4],
    /// Rounds with guesses, by number of agents: decayed sums of 1, x, x*x,
    /// ms and x*ms, where x is the number of guesses of all agents.
    verify: [[f32; 5]; 4],
}

impl Default for SharedCost {
    fn default() -> Self {
        // Measured on M5 Ultra: a round before its guesses, and what each adds.
        const FIRST: [[f32; 2]; 4] = [[18., 4.], [27.5, 4.7], [35., 5.], [41.5, 5.6]];
        Self {
            draft: [4., 6.1, 9.6, 11.9],
            plain: [18., 27., 34., 38.5],
            verify: FIRST.map(|[base, each]| {
                [2., 8., 64., 2. * base + 8. * each, 8. * base + 64. * each]
            }),
        }
    }
}

impl SharedCost {
    pub(in crate::serve::api) fn observe(
        &mut self,
        agents: usize,
        drafted: usize,
        guesses: usize,
        draft: std::time::Duration,
        verify: std::time::Duration,
    ) {
        let ms = verify.as_secs_f32() * 1e3;
        if let Some(mean) = drafted.checked_sub(1).and_then(|i| self.draft.get_mut(i)) {
            *mean += 0.05 * (draft.as_secs_f32() * 1e3 - *mean);
        }
        let plain = &mut self.plain[agents - 1];
        if guesses == 0 {
            // One that waited for something else moves the mean only so far.
            *plain += 0.05 * (ms.min(2. * *plain) - *plain);
            return;
        }
        let x = guesses as f32;
        let (base, each) = self.verify(agents);
        if self.verify[agents - 1][0] > 20. && ms > 2. * (base + each * x) {
            return;
        }
        for (sum, add) in self.verify[agents - 1].iter_mut().zip([1., x, x * x, ms, x * ms]) {
            *sum = *sum * 0.98 + add;
        }
    }

    /// A round with guesses before the first one, and what each one adds.
    fn verify(&self, agents: usize) -> (f32, f32) {
        let [n, x, xx, y, xy] = self.verify[agents - 1];
        // Rounds of one length only keep the first slope.
        let each = ((n * xy - x * y) / (n * xx - x * x).max(0.1)).clamp(0.5, 100.);
        (((y - each * x) / n).max(1.), each)
    }

    /// The number of guesses for each agent that gives all of them together
    /// the most tokens per ms, and what drafting for the agent was worth in
    /// tokens, against writing without. `free` counts guesses that were copied
    /// from the text and are checked anyway.
    pub(in crate::serve::api) fn share(
        &self,
        agents: usize,
        free: usize,
        odds: &[Option<[f32; 5]>; 4],
    ) -> [(usize, f32); 4] {
        let (base, each) = self.verify(agents);
        let drafted = odds.iter().flatten().count();
        let drafting = drafted.checked_sub(1).map_or(0., |i| self.draft[i]);
        let mut tokens = (agents + free) as f32;
        let mut ms = base + drafting + each * free as f32;
        let mut depth = [0; 4];
        // The odds of an agent only fall, so the best guess left is always
        // the next one of some agent.
        loop {
            let next = (0..4)
                .filter_map(|i| Some((i, *odds[i].as_ref()?.get(depth[i])?)))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            let Some((i, chance)) = next.filter(|(_, chance)| chance * ms > tokens * each) else {
                break;
            };
            depth[i] += 1;
            tokens += chance;
            ms += each;
        }
        let usual = self.plain[agents - 1];
        let plain = agents as f32 / usual;
        if free == 0 && tokens * (usual + drafting) <= agents as f32 * ms {
            depth = [0; 4];
        }
        let guessing = depth.iter().filter(|&&d| d > 0).count().max(1) as f32;
        let one = drafting / drafted.max(1) as f32;
        let first = (base - usual).max(0.) / guessing;
        std::array::from_fn(|i| {
            let gain: f32 = odds[i].iter().flat_map(|o| &o[..depth[i]]).sum();
            let extra = if depth[i] > 0 { first + each * depth[i] as f32 } else { 0. };
            (depth[i], gain - plain * (one + extra))
        })
    }
}

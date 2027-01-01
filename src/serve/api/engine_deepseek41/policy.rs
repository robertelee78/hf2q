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

/// Most guesses in one round: five for each of four agents.
const GUESSES: usize = 20;

/// What a round costs agents that write together. Every guess delays all of
/// them, and so does running the drafter. Learned on this Mac like
/// [`RoundCost`], and like it only a matter of speed.
pub(in crate::serve::api) struct SharedCost {
    /// Milliseconds of drafting for each number of agents drafted for.
    draft: [f32; 4],
    /// Rounds by number of agents and of their guesses: decayed count and sum
    /// of milliseconds. The time has steps where the rows of a round outgrow
    /// a kernel, so a line does not describe it.
    verify: [[[f32; 2]; GUESSES + 1]; 4],
    /// Tokens per millisecond lately, by number of agents.
    rate: [f32; 4],
}

impl Default for SharedCost {
    fn default() -> Self {
        // Measured on M5 Ultra: a round without guesses, a round with guesses
        // before the first one, and what each adds. Rows after the twelfth
        // need a second pass.
        const FIRST: [[f32; 3]; 4] = [[18., 18., 4.], [24., 22.3, 3.9], [28., 27.3, 3.9], [31.3, 32., 3.9]];
        const SECOND: f32 = 11.;
        Self {
            draft: [4., 5.8, 7.1, 8.],
            verify: std::array::from_fn(|i| {
                let [plain, base, each] = FIRST[i];
                std::array::from_fn(|x| {
                    let second = if i + 1 + x > 12 { SECOND } else { 0. };
                    [1., if x == 0 { plain } else { base + each * x as f32 + second }]
                })
            }),
            rate: std::array::from_fn(|i| (i + 1) as f32 / FIRST[i][0]),
        }
    }
}

impl SharedCost {
    pub(in crate::serve::api) fn observe(
        &mut self,
        agents: usize,
        drafted: usize,
        guesses: usize,
        tokens: usize,
        draft: std::time::Duration,
        verify: std::time::Duration,
    ) {
        let (draft, verify) = (draft.as_secs_f32() * 1e3, verify.as_secs_f32() * 1e3);
        if let Some(mean) = drafted.checked_sub(1).and_then(|i| self.draft.get_mut(i)) {
            *mean += 0.05 * (draft - *mean);
        }
        // A round that waited for something else says nothing about guesses.
        let usual = self.cost(agents, guesses);
        let ms = verify.min(2. * usual);
        // Another Mac is slower or faster at every length: what one round
        // shows is news about the others as well.
        let news = 0.05 * (ms / usual - 1.);
        for bin in &mut self.verify[agents - 1] {
            bin[1] *= 1. + news;
        }
        let bin = &mut self.verify[agents - 1][guesses.min(GUESSES)];
        *bin = [bin[0] * 0.95 + 1., bin[1] * 0.95 + ms];
        let rate = &mut self.rate[agents - 1];
        *rate += 0.03 * (tokens as f32 / (draft + ms) - *rate);
    }

    /// Milliseconds of a round with this many guesses.
    fn cost(&self, agents: usize, guesses: usize) -> f32 {
        let [count, ms] = self.verify[agents - 1][guesses.min(GUESSES)];
        ms / count
    }

    /// The number of guesses for each agent that gives all of them together
    /// the most tokens for the time, and what drafting for the agent was worth
    /// in tokens, against writing without. `free` counts guesses that were
    /// copied from the text and are checked anyway.
    pub(in crate::serve::api) fn share(
        &self,
        agents: usize,
        free: usize,
        odds: &[Option<[f32; 5]>; 4],
    ) -> [(usize, f32); 4] {
        let drafted = odds.iter().flatten().count();
        let drafting = drafted.checked_sub(1).map_or(0., |i| self.draft[i]);
        let usual = self.cost(agents, free);
        // A millisecond is worth the tokens it gives in other rounds.
        let plain = agents as f32 / self.cost(agents, 0);
        let rate = self.rate[agents - 1].max(plain);
        let (mut depth, mut best, mut most) = ([0; 4], [0; 4], 0.);
        let (mut tokens, mut guesses) = (0., free);
        // The odds of an agent only fall, so the best guess left is always
        // the next one of some agent.
        while let Some((i, chance)) = (0..4)
            .filter_map(|i| Some((i, *odds[i].as_ref()?.get(depth[i])?)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, chance)| *chance > 0.)
        {
            depth[i] += 1;
            guesses += 1;
            tokens += chance;
            let gain = tokens - rate * (self.cost(agents, guesses) - usual);
            if gain > most {
                (best, most) = (depth, gain);
            }
        }
        let total: usize = best.iter().sum();
        let each = (self.cost(agents, free + total) - usual) / total.max(1) as f32;
        let one = drafting / drafted.max(1) as f32;
        std::array::from_fn(|i| {
            let gain: f32 = odds[i].iter().flat_map(|o| &o[..best[i]]).sum();
            (best[i], gain - plain * (one + each * best[i] as f32))
        })
    }
}

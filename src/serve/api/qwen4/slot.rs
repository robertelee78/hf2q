//! A worker-private G1 slot. No sampling state is cached: every request starts
//! a new E2 decoder. Even in the same session every reused ID must match.
use crate::inference::models::qwen4exp::{
    cache::{Backend, Cache, Identity, Plan, Precision, Prompt, Stream},
    mtp,
};
use crate::serve::qwen4_admission::ancestor_cut;
use anyhow::{ensure, Context, Result};
use mlx_native::MlxDevice;
use sha2::{Digest, Sha256};

pub(super) struct Slot {
    context: usize,
    committed: usize,
    anchor: usize,
    current: Option<Cache>,
    // E1 may normalize the assistant response, so the prompt can still
    // match when the generated rows do not.
    prompt: Prompt,
    ancestor: Prompt,
}

fn matching(
    cache: &Cache,
    mark: &Prompt,
    ancestor: &Prompt,
    prompt: &[u32],
) -> Result<Option<usize>> {
    let rows = cache.progress().target.physical;
    // All live boundaries share one ledger. Scan it once, leaving at
    // least the final input for the sampler.
    let cuts = [Some(rows), mark.rows(cache), ancestor.rows(cache)];
    let best = |prefix| {
        cuts.into_iter()
            .flatten()
            .filter(|&n| n < prompt.len() && n <= prefix)
            .max()
    };
    let Some(limit) = best(rows) else {
        return Ok(None);
    };
    let positions = cache.positions(Stream::Target)?;
    ensure!(positions.len() == rows, "corrupt Qwen4 prefix length");
    for (i, (token, &id)) in positions.take(limit).zip(prompt).enumerate() {
        if token?.id != id {
            return Ok(best(i));
        }
    }
    Ok(Some(limit))
}

impl Slot {
    pub(super) fn new(context: usize, committed: usize, anchor: usize) -> Self {
        Self {
            context,
            committed,
            anchor,
            current: None,
            prompt: Prompt::default(),
            ancestor: Prompt::default(),
        }
    }

    pub(super) fn begin(
        &mut self,
        device: &MlxDevice,
        descriptor: &mtp::Descriptor,
        namespace: [u8; 32],
        prompt: &[u32],
    ) -> Result<usize> {
        let plan = Plan::new(&Identity {
            conversation: namespace,
            generation: 0,
            model_set: descriptor.model_set,
            profile: Sha256::digest(descriptor.profile.as_bytes()).into(),
            tokenizer: descriptor.token_map,
            encoding: Sha256::digest(b"qwen4exp.e1.original-bpe").into(),
            media: None,
            numerics: Sha256::digest(b"qwen4exp.g2.bf16.f32-recurrent").into(),
            precision: Precision::Bf16,
            sampling: Sha256::digest(b"qwen4exp.e2.fresh-decoder").into(),
            native_mtp: None,
            external_draft: None,
            steering: Vec::new(),
            graft: None,
            extensions: Vec::new(),
            packed: false,
        })?;
        self.select(Backend::Metal(device), plan, prompt)
    }

    fn select(&mut self, backend: Backend<'_>, plan: Plan, prompt: &[u32]) -> Result<usize> {
        ensure!(
            !prompt.is_empty() && prompt.len() <= self.context,
            "invalid Qwen4 prompt length"
        );
        if let Some(current) = &mut self.current {
            if current.plan().fingerprint() == plan.fingerprint() {
                if let Some(rows) = matching(current, &self.prompt, &self.ancestor, prompt)? {
                    if rows != current.progress().target.physical {
                        if self.prompt.rows(current) == Some(rows) {
                            self.prompt.rewind_preserving(current, &mut self.ancestor)?;
                        } else {
                            self.ancestor.rewind(current)?;
                        }
                    }
                    return Ok(rows);
                }
            }
        }
        // Reuse only this worker's storage. Neither conversation history nor
        // either checkpoint may span an identity or LCP miss.
        if self.current.as_mut().is_some_and(|c| c.reset_for(&plan)) {
            return Ok(0);
        }
        self.finish(false)?;
        self.current = Some(Cache::allocate(
            plan,
            self.context,
            backend,
            self.committed,
        )?);
        Ok(0)
    }

    pub(super) fn cache(&mut self) -> Result<&mut Cache> {
        self.current.as_mut().context("Qwen4 slot not active")
    }

    /// Both workers must stop before crossing either live mark, even
    /// when a scheduler grant straddles it or starts at a warm prefix.
    pub(super) fn prefill_rows(cursor: usize, len: usize) -> usize {
        if let Some(cut) = ancestor_cut(len).filter(|&cut| cursor < cut) {
            return cut - cursor;
        }
        (len - cursor - 1).max(1)
    }

    pub(super) fn checkpoint(&mut self, len: usize) -> Result<()> {
        let active = self.current.as_ref().context("Qwen4 slot not active")?;
        let cursor = active.progress().target.physical;
        if cursor + 1 == len {
            self.prompt.save(active, self.anchor)?;
        } else if ancestor_cut(len) == Some(cursor) {
            self.ancestor.save(active, self.anchor)?;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self, commit: bool) -> Result<()> {
        if !commit {
            // A G2 step publishes one window; never reuse an earlier window
            // of a failed request as if the whole turn had succeeded.
            self.current = None;
            self.prompt = Prompt::default();
            self.ancestor = Prompt::default();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::models::qwen4exp::cache::{tests, Payload, Token};

    fn append(slot: &mut Slot, id: u32) -> Result<()> {
        let cache = slot.cache()?;
        let absolute = cache.progress().target.physical as u32;
        let zero = vec![0; cache.owned().total()?];
        let mut tx = cache.transaction(cache.ticket(), zero.len())?;
        tx.stage(
            &[Token {
                id,
                absolute,
                rope: [absolute; 3],
                segment: 0,
                valid: true,
            }],
            &[],
            |r| Ok(Payload::Host(&zero[..r.rows * r.plane.row_bytes])),
        )?;
        tx.prepare(1)?.publish();
        Ok(())
    }

    #[test]
    fn long_edits_survive_exact_replays_and_ragged_grants() -> Result<()> {
        let plan = tests::tiny(&tests::identity())?;
        let bytes = plan.bytes(1537, false)?.total()?;
        let zero = vec![0; bytes];
        let mut tokens = Vec::new();
        assert_eq!(Slot::prefill_rows(0, 257), 256);
        for (len, grant) in [(258, 1), (385, 37), (1536, 128), (1537, 256)] {
            let mut slot = Slot::new(1537, bytes, plan.prompt_bytes()?);
            let mut ids = vec![7; len];
            let cut = len - 128;
            for (id, expected) in [(7, 0), (7, len - 1), (8, cut), (8, len - 1), (9, cut)] {
                ids[cut] = id;
                let mut cursor = slot.select(Backend::Host, plan.clone(), &ids)?;
                assert_eq!(cursor, expected);
                while cursor < len {
                    let count = Slot::prefill_rows(cursor, len).min(grant);
                    slot.checkpoint(len)?;
                    super::super::worker::tokens(&mut tokens, cursor, &ids[cursor..cursor + count]);
                    let cache = slot.cache()?;
                    let mut tx = cache.transaction(cache.ticket(), bytes)?;
                    tx.stage(&tokens, &[], |r| {
                        Ok(Payload::Host(&zero[..r.rows * r.plane.row_bytes]))
                    })?;
                    tx.prepare(count)?.publish();
                    cursor += count;
                }
                slot.finish(true)?;
            }
            ids[cut - 1] ^= 1;
            assert_eq!(slot.select(Backend::Host, plan.clone(), &ids)?, 0);
            assert_eq!(slot.ancestor.rows(slot.current.as_ref().unwrap()), None);
            slot.finish(false)?;
        }
        Ok(())
    }

    #[test]
    fn new_prompt_never_exposes_recycled_fixed_planes_or_anchor() -> Result<()> {
        let mut identity = tests::identity();
        identity.native_mtp = None;
        identity.extensions.clear();
        let plan = tests::tiny(&identity)?;
        let bytes = plan.bytes(8, false)?.total()?;
        let mut slot = Slot::new(8, bytes, bytes);
        slot.select(Backend::Host, plan.clone(), &[1, 2, 3])?;
        append(&mut slot, 1)?;
        append(&mut slot, 2)?;
        slot.checkpoint(3)?;
        append(&mut slot, 3)?;
        let old = slot.cache()?.ticket();
        identity.conversation[0] ^= 1;
        let fresh = tests::tiny(&identity)?;
        assert_eq!(slot.select(Backend::Host, fresh.clone(), &[1, 2, 3, 4])?, 0);
        assert_eq!(slot.prompt.rows(slot.current.as_ref().unwrap()), None);
        let cache = slot.cache()?;
        assert!(cache.transaction(old, bytes).is_err());
        assert_eq!(cache.plan().fingerprint(), fresh.fingerprint());
        for p in cache.plan().planes() {
            assert!(cache.read(p.component)?.is_empty());
        }
        append(&mut slot, 7)?;
        slot.checkpoint(2)?;
        append(&mut slot, 8)?;
        assert_eq!(slot.select(Backend::Host, fresh.clone(), &[7, 9])?, 1);
        assert_eq!(slot.select(Backend::Host, fresh, &[5, 6])?, 0);
        slot.finish(false)?;
        assert!(slot.current.is_none());
        Ok(())
    }

    #[test]
    fn append_normalized_edit_namespace_and_abort() -> Result<()> {
        let mut identity = tests::identity();
        identity.native_mtp = None;
        identity.extensions.clear();
        let plan = tests::tiny(&identity)?;
        let bytes = plan.bytes(8, false)?.total()?;
        let mut slot = Slot::new(8, bytes, bytes);
        assert_eq!(slot.select(Backend::Host, plan.clone(), &[1, 2])?, 0);
        append(&mut slot, 1)?;
        slot.checkpoint(2)?;
        append(&mut slot, 2)?;
        slot.finish(true)?;
        assert_eq!(slot.select(Backend::Host, plan.clone(), &[1, 2, 3])?, 2);
        assert_eq!(slot.select(Backend::Host, plan.clone(), &[1, 4, 3])?, 1);
        slot.checkpoint(2)?;
        append(&mut slot, 4)?;
        append(&mut slot, 3)?;
        slot.finish(true)?;
        assert_eq!(slot.select(Backend::Host, plan.clone(), &[1, 4, 3])?, 1);
        assert_eq!(slot.cache()?.progress().target.physical, 1);
        append(&mut slot, 4)?;
        slot.finish(true)?;
        assert_eq!(slot.select(Backend::Host, plan.clone(), &[9, 4, 3])?, 0);
        slot.finish(false)?;
        assert_eq!(slot.select(Backend::Host, plan, &[1, 4, 3])?, 0);
        append(&mut slot, 1)?;
        slot.checkpoint(2)?;
        slot.finish(true)?;
        identity.conversation[0] ^= 1;
        assert_eq!(
            slot.select(Backend::Host, tests::tiny(&identity)?, &[1, 2])?,
            0
        );
        Ok(())
    }
}

//! A worker-private G1 slot. No sampling state is cached: every request starts
//! a new E2 decoder. Even in the same session every reused ID must match.
use crate::inference::models::qwen4exp::forward::measure;
use crate::inference::models::qwen4exp::{
    cache::{Backend, Cache, Identity, Plan, Precision, Stream},
    mtp,
};
use anyhow::{ensure, Context, Result};
use mlx_native::MlxDevice;
use sha2::{Digest, Sha256};

pub(super) struct Slot {
    context: usize,
    committed: usize,
    anchor: usize,
    current: Option<Cache>,
    // A second, exact G1 host image, bounded by L2's one-anchor allowance.
    // E1 may normalize the assistant response (including BPE at its start),
    // so an append can hit the prompt even if it misses generated rows.
    prompt: Option<Cache>,
}

fn matching(cache: &Cache, plan: &Plan, prompt: &[u32]) -> Result<Option<usize>> {
    let rows = cache.progress().target.physical;
    if cache.plan().fingerprint() != plan.fingerprint() || rows >= prompt.len() {
        return Ok(None);
    }
    let positions = cache.positions(Stream::Target)?;
    ensure!(positions.len() == rows, "corrupt Qwen4 prefix length");
    for (token, &id) in positions.zip(prompt) {
        if token?.id != id {
            return Ok(None);
        }
    }
    Ok(Some(rows))
}

impl Slot {
    pub(super) fn new(context: usize, committed: usize, anchor: usize) -> Self {
        Self {
            context,
            committed,
            anchor,
            current: None,
            prompt: None,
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
            if let Some(rows) = matching(current, &plan, prompt)? {
                return Ok(rows);
            }
            if let Some(saved) = &self.prompt {
                if let Some(rows) = matching(saved, &plan, prompt)? {
                    current.migrate_from(saved)?;
                    return Ok(rows);
                }
            }
        }
        // Reuse only this worker's storage. Neither conversation history nor
        // the alternate prompt checkpoint may span an identity or LCP miss.
        if measure::reuse_backing() && self.current.as_mut().is_some_and(|c| c.reset_for(&plan)) {
            if let Some(saved) = &mut self.prompt {
                if !saved.reset_for(&plan) {
                    self.prompt = None;
                }
            }
            measure::mark("empty_backing", 0);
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

    pub(super) fn checkpoint(&mut self) -> Result<()> {
        let active = self.current.as_ref().context("Qwen4 slot not active")?;
        if let Some(saved) = self.prompt.as_mut() {
            saved.migrate_from(active)?;
        } else {
            self.prompt = Some(
                active.fork(
                    self.context,
                    Backend::Host,
                    self.committed
                        .checked_add(self.anchor)
                        .context("slot peak")?,
                )?,
            );
        }
        Ok(())
    }

    pub(super) fn finish(&mut self, commit: bool) -> Result<()> {
        if !commit {
            // A G2 step publishes one window; never reuse an earlier window
            // of a failed request as if the whole turn had succeeded.
            self.current = None;
            self.prompt = None;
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
        slot.checkpoint()?;
        append(&mut slot, 3)?;
        let old = [
            slot.current.as_ref().unwrap().ticket(),
            slot.prompt.as_ref().unwrap().ticket(),
        ];
        identity.conversation[0] ^= 1;
        let fresh = tests::tiny(&identity)?;
        assert_eq!(slot.select(Backend::Host, fresh.clone(), &[1, 2, 3, 4])?, 0);
        for (cache, ticket) in [
            slot.current.as_mut().unwrap(),
            slot.prompt.as_mut().unwrap(),
        ]
        .into_iter()
        .zip(old)
        {
            assert!(cache.transaction(ticket, bytes).is_err());
            assert_eq!(cache.plan().fingerprint(), fresh.fingerprint());
            for p in cache.plan().planes() {
                assert!(cache.read(p.component)?.is_empty());
            }
        }
        append(&mut slot, 7)?;
        slot.checkpoint()?;
        append(&mut slot, 8)?;
        assert_eq!(slot.select(Backend::Host, fresh.clone(), &[7, 9])?, 1);
        assert_eq!(slot.select(Backend::Host, fresh.clone(), &[5, 6])?, 0);
        slot.finish(false)?;
        assert!(slot.current.is_none() && slot.prompt.is_none());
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
        slot.checkpoint()?;
        append(&mut slot, 2)?;
        slot.finish(true)?;
        assert_eq!(slot.select(Backend::Host, plan.clone(), &[1, 2, 3])?, 2);
        assert_eq!(slot.select(Backend::Host, plan.clone(), &[1, 4, 3])?, 1);
        slot.finish(false)?;
        assert_eq!(slot.select(Backend::Host, plan, &[1, 4, 3])?, 0);
        append(&mut slot, 1)?;
        slot.checkpoint()?;
        slot.finish(true)?;
        identity.conversation[0] ^= 1;
        assert_eq!(
            slot.select(Backend::Host, tests::tiny(&identity)?, &[1, 2])?,
            0
        );
        Ok(())
    }
}

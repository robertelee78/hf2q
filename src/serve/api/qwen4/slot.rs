//! A worker-private G1 slot. No sampling state is cached: every request starts
//! a new E2 decoder. Even in the same session every reused ID must match.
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
}

fn matching(cache: &Cache, plan: &Plan, prompt: &[u32]) -> Result<usize> {
    let rows = cache.progress().target.physical;
    if cache.plan().fingerprint() != plan.fingerprint() {
        return Ok(0);
    }
    let positions = cache.positions(Stream::Target)?;
    ensure!(positions.len() == rows, "corrupt Qwen4 prefix length");
    // Re-evaluate the last prompt token for logits, even on an exact hit.
    let mut matched = 0;
    for (token, &id) in positions.zip(&prompt[..prompt.len() - 1]) {
        if token?.id != id {
            break;
        }
        matched += 1;
    }
    Ok(matched)
}

impl Slot {
    pub(super) fn new(context: usize, committed: usize, anchor: usize) -> Self {
        Self {
            context,
            committed,
            anchor,
            current: None,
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
            let prefix = matching(current, &plan, prompt)?;
            let rows = current.rewind(prefix)?;
            if rows != 0 {
                return Ok(rows);
            }
        }
        // Free the previous allocation *before* replacing it. This also
        // prevents a shorter conversation observing stale physical tails.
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

    // Keep the preceding complete page as well as the exact replay point.
    // Both the single-lane and interleaved worker must respect the same cuts.
    fn page(len: usize) -> usize {
        len.saturating_sub(2) / Plan::PREFIX_PAGE * Plan::PREFIX_PAGE
    }

    pub(super) fn prefill_rows(cursor: usize, len: usize) -> usize {
        let page = Self::page(len);
        if cursor < page {
            page - cursor
        } else {
            (len - cursor - 1).max(1)
        }
    }

    pub(super) fn checkpoint(&mut self, cursor: usize, len: usize) -> Result<()> {
        if cursor != 0 && (cursor == Self::page(len) || cursor + 1 == len) {
            let limit = self.anchor;
            self.cache()?.checkpoint(limit)?;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self, commit: bool) -> Result<()> {
        if !commit {
            // A G2 step publishes one window; never reuse an earlier window
            // of a failed request as if the whole turn had succeeded.
            self.current = None;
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
    fn exact_replay_and_ancestor_cuts_for_ragged_grants() {
        for (len, expected) in [
            (1, vec![]),
            (2, vec![1]),
            (129, vec![128]),
            (130, vec![128, 129]),
            (249, vec![128, 248]),
            (1536, vec![1408, 1535]),
        ] {
            for grant in [1, 37, 128, 256] {
                let mut cuts = Vec::new();
                let mut cursor = 0;
                while cursor < len {
                    if cursor > 0 && (cursor == Slot::page(len) || cursor == len - 1) {
                        cuts.push(cursor);
                    }
                    let count = Slot::prefill_rows(cursor, len).min(grant);
                    assert!(count > 0 && cursor + count <= len);
                    cursor += count;
                }
                assert_eq!(cuts, expected);
            }
        }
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
        slot.checkpoint(1, 2)?;
        append(&mut slot, 2)?;
        slot.finish(true)?;
        assert_eq!(slot.select(Backend::Host, plan.clone(), &[1, 2, 3])?, 2);
        assert_eq!(slot.select(Backend::Host, plan.clone(), &[1, 4, 3])?, 1);
        slot.finish(false)?;
        assert_eq!(slot.select(Backend::Host, plan, &[1, 4, 3])?, 0);
        append(&mut slot, 1)?;
        slot.checkpoint(1, 2)?;
        slot.finish(true)?;
        identity.conversation[0] ^= 1;
        assert_eq!(
            slot.select(Backend::Host, tests::tiny(&identity)?, &[1, 2])?,
            0
        );
        Ok(())
    }
}

//! A worker-private G1 slot. No sampling state is cached: every request starts
//! a new E2 decoder. Even in the same session every reused ID must match.
use crate::core::qwen4_encoding::Span;
use crate::inference::models::qwen4exp::{
    cache::{Archive, Backend, Cache, Identity, Journal, Plan, Precision, Prompt, Stream},
    files,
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
    journal: Option<Journal>,
    // E1 may normalize the assistant response, so the prompt can still
    // match when the generated rows do not.
    prompt: Prompt,
    ancestor: Prompt,
    // Desired boundary for this prefill, not evidence of a cache hit.
    cut: Option<usize>,
}

fn common_prefix(cache: &Cache, prompt: &[u32], spans: &[Span]) -> Result<usize> {
    let rows = cache.progress().target.physical;
    let positions = cache.positions(Stream::Target)?;
    ensure!(positions.len() == rows, "corrupt Qwen4 prefix length");
    // Leave the last input for the sampler. A mismatch earlier than
    // that is a useful fork even if no saved state reaches it yet.
    let limit = rows.min(prompt.len() - 1);
    for (i, (token, &id)) in positions.take(limit).zip(prompt).enumerate() {
        let token = token?;
        if token.id != id || token.rope != Span::rope(spans, i) {
            return Ok(i);
        }
    }
    Ok(limit)
}

/// The last position up to `prefix` that a slot can return to.
fn last_cut(cache: &Cache, marks: [&Prompt; 2], prefix: usize) -> Option<usize> {
    marks
        .into_iter()
        .filter_map(|mark| mark.rows(cache))
        .chain([cache.progress().target.physical])
        .filter(|&rows| rows <= prefix)
        .max()
}

impl Slot {
    pub(super) fn new(
        context: usize,
        committed: usize,
        anchor: usize,
        archive: Option<&Archive>,
    ) -> Self {
        Self {
            context,
            committed,
            anchor,
            current: None,
            journal: archive.map(Archive::journal),
            prompt: Prompt::default(),
            ancestor: Prompt::default(),
            cut: None,
        }
    }

    fn plan(
        descriptor: &files::Descriptor,
        namespace: [u8; 32],
        projector: [u8; 32],
        req: &super::Request,
    ) -> Result<Plan> {
        Plan::new(&Identity {
            conversation: namespace,
            generation: 0,
            model_set: descriptor.model_set,
            profile: Sha256::digest(b"qwen4exp").into(),
            tokenizer: descriptor.token_map,
            encoding: Sha256::digest(b"qwen4exp.e1.original-bpe").into(),
            media: req.media.identity(projector)?,
            numerics: Sha256::digest(b"qwen4exp.g2.bf16.f32-recurrent").into(),
            precision: Precision::Bf16,
            sampling: Sha256::digest(b"qwen4exp.e2.fresh-decoder").into(),
            native_mtp: None,
            external_draft: None,
            steering: Vec::new(),
            graft: None,
            extensions: Vec::new(),
            packed: false,
        })
    }

    /// Rows of a request that this slot could keep. Nothing changes yet.
    pub(super) fn reusable(
        &self,
        descriptor: &files::Descriptor,
        namespace: [u8; 32],
        projector: [u8; 32],
        req: &super::Request,
    ) -> Result<usize> {
        let plan = Self::plan(descriptor, namespace, projector, req)?;
        let Some(current) = self
            .current
            .as_ref()
            .filter(|c| c.plan().fingerprint() == plan.fingerprint() && !req.prompt.is_empty())
        else {
            return Ok(0);
        };
        let prefix = common_prefix(current, &req.prompt, &req.media.spans)?;
        Ok(last_cut(current, [&self.prompt, &self.ancestor], prefix).unwrap_or(0))
    }

    pub(super) fn begin(
        &mut self,
        device: &MlxDevice,
        descriptor: &files::Descriptor,
        namespace: [u8; 32],
        projector: [u8; 32],
        req: &super::Request,
    ) -> Result<usize> {
        let plan = Self::plan(descriptor, namespace, projector, req)?;
        self.select(Backend::Metal(device), plan, &req.prompt, &req.media.spans)
    }

    fn select(
        &mut self,
        backend: Backend<'_>,
        plan: Plan,
        prompt: &[u32],
        spans: &[Span],
    ) -> Result<usize> {
        ensure!(
            !prompt.is_empty() && prompt.len() <= self.context,
            "invalid Qwen4 prompt length"
        );
        self.cut = ancestor_cut(prompt.len());
        if self
            .current
            .as_ref()
            .is_some_and(|c| c.plan().fingerprint() == plan.fingerprint())
        {
            if let Some(rows) = self.reuse(prompt, spans)? {
                return Ok(rows);
            }
        }
        // Only empty, unpublished storage can be a disk destination. Any
        // failed hydration leaves all planes invisible at the zero cursor.
        if !self.current.as_mut().is_some_and(|c| c.reset_for(&plan)) {
            self.finish(false)?;
            self.current = Some(Cache::allocate(
                plan,
                self.context,
                backend,
                self.committed,
            )?);
        }
        if let Some(journal) = &mut self.journal {
            let cache = self.current.as_mut().context("Qwen4 slot not active")?;
            match journal.restore(cache, [&mut self.prompt, &mut self.ancestor], prompt, spans) {
                Ok(true) => {
                    return self
                        .reuse(prompt, spans)?
                        .context("Qwen4 disk prefix mismatch")
                }
                Ok(false) => (),
                Err(error) => {
                    journal.reset();
                    tracing::warn!(%error, "Qwen4 archive unavailable; starting cold");
                }
            }
        }
        Ok(0)
    }

    fn reuse(&mut self, prompt: &[u32], spans: &[Span]) -> Result<Option<usize>> {
        let current = self.current.as_mut().context("Qwen4 slot not active")?;
        let prefix = common_prefix(current, prompt, spans)?;
        let end = current.progress().target.physical;
        if self.cut.is_some() && (1..end.min(prompt.len() - 1)).contains(&prefix) {
            // Retain the observed fork during refill, even on a full miss.
            self.cut = Some(prefix);
        }
        let mark = self.prompt.rows(current);
        let Some(rows) = last_cut(current, [&self.prompt, &self.ancestor], prefix) else {
            return Ok(None);
        };
        if rows != end {
            if mark == Some(rows) {
                self.prompt.rewind_preserving(current, &mut self.ancestor)?;
            } else {
                self.ancestor.rewind(current)?;
            }
        }
        if let Some(journal) = &mut self.journal {
            journal.retain(rows);
        }
        Ok(Some(rows))
    }

    pub(super) fn cache(&mut self) -> Result<&mut Cache> {
        self.current.as_mut().context("Qwen4 slot not active")
    }

    /// Both workers must stop before crossing either live mark, even
    /// when a scheduler grant straddles it or starts at a warm prefix.
    pub(super) fn prefill_rows(&self, cursor: usize, len: usize) -> usize {
        if let Some(cut) = self.cut.filter(|&cut| cursor < cut) {
            return cut - cursor;
        }
        (len - cursor - 1).max(1)
    }

    pub(super) fn checkpoint(&mut self, len: usize) -> Result<()> {
        let active = self.current.as_ref().context("Qwen4 slot not active")?;
        let cursor = active.progress().target.physical;
        if cursor + 1 == len {
            self.prompt.save(active, self.anchor)?;
        } else if self.cut == Some(cursor) {
            self.ancestor.save(active, self.anchor)?;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self, commit: bool) -> Result<()> {
        if commit {
            if let (Some(journal), Some(cache)) = (&mut self.journal, &self.current) {
                if let Err(error) = journal.save(cache, [&self.prompt, &self.ancestor]) {
                    tracing::warn!(%error, "Qwen4 archive write skipped");
                }
            }
        } else {
            if let Some(journal) = &mut self.journal {
                journal.reset();
            }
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
    fn media_across_an_archive_page_keeps_axes_and_ple_after_rewind() -> Result<()> {
        use crate::inference::models::qwen4exp::cache::Media;
        let dir = tempfile::tempdir()?;
        let mut identity = tests::identity();
        let text = tests::tiny(&identity)?;
        identity.media = Some(Media {
            content: [1; 32],
            frames: [2; 32],
            grids: [3; 32],
            projector: [4; 32],
        });
        let plan = tests::tiny(&identity)?;
        let mut ids = vec![11; 1061];
        let spans = [Span::after(&[], 0, 0..64, 995, 8)];
        ids[995..1059].fill(248056);
        let bytes = plan.bytes(1062, false)?.total()?;
        let archive = Archive::open(dir.path(), 1 << 26, [9; 32])?;
        let open = || Slot::new(1062, bytes, bytes, Some(&archive));
        let mut slot = open();
        let mut rows = Vec::new();
        let zero = vec![0; bytes];
        let mut feed = |slot: &mut Slot, start: usize, end: usize| -> Result<()> {
            super::super::worker::tokens(&mut rows, start, &ids[start..end], &spans);
            slot.checkpoint(ids.len())?;
            let cache = slot.cache()?;
            let mut tx = cache.transaction(cache.ticket(), bytes)?;
            tx.stage(&rows, &[], |r| {
                Ok(Payload::Host(&zero[..r.rows * r.plane.row_bytes]))
            })?;
            tx.prepare(end - start)?.publish();
            Ok(())
        };
        assert_eq!(slot.select(Backend::Host, text, &ids[..995], &[])?, 0);
        feed(&mut slot, 0, 994)?;
        // A new visual attachment must not reuse a text-only position plan.
        assert_eq!(slot.select(Backend::Host, plan.clone(), &ids, &spans)?, 0);
        for (start, end) in [(0, 1000), (1000, 1024), (1024, 1060), (1060, 1061)] {
            feed(&mut slot, start, end)?;
        }
        slot.finish(true)?;
        assert_eq!(
            slot.select(Backend::Host, plan.clone(), &ids, &spans)?,
            1060
        );
        assert_eq!(slot.cache()?.progress().target.lookback, [248056, 11]);
        slot.finish(false)?;
        drop(slot);
        let mut slot = open();
        assert_eq!(
            slot.select(Backend::Host, plan.clone(), &ids, &spans)?,
            1060
        );
        let cursor = slot.cache()?.progress().target;
        assert_eq!(cursor.rope_delta(), -56);
        assert_eq!(cursor.lookback, [248056, 11]);
        assert_eq!(
            slot.cache()?
                .positions(Stream::Target)?
                .nth(1024)
                .unwrap()?
                .rope,
            [995, 998, 1000]
        );
        // Physical IDs alone agree, but a different geometry cannot hydrate.
        let other = [Span::after(&[], 0, 0..64, 995, 16)];
        slot.finish(false)?;
        assert_eq!(slot.select(Backend::Host, plan, &ids, &other)?, 0);
        slot.finish(false)?;
        identity.media.as_mut().unwrap().content[0] ^= 1;
        assert_eq!(
            slot.select(Backend::Host, tests::tiny(&identity)?, &ids, &spans)?,
            0
        );
        Ok(())
    }

    #[test]
    fn cancelled_refill_does_not_replace_durable_prompt_or_its_exact_mark() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let plan = tests::tiny(&tests::identity())?;
        let bytes = plan.bytes(8, false)?.total()?;
        let key = [7; 32];
        let open = || -> Result<Slot> {
            let archive = Archive::open(dir.path(), 1 << 20, key)?;
            Ok(Slot::new(8, bytes, plan.prompt_bytes()?, Some(&archive)))
        };
        let original = [7, 8, 9];
        {
            let mut slot = open()?;
            slot.select(Backend::Host, plan.clone(), &original, &[])?;
            for &id in &original {
                slot.checkpoint(original.len())?;
                append(&mut slot, id)?;
            }
            append(&mut slot, 10)?;
            slot.finish(true)?;
        }
        {
            let mut slot = open()?;
            assert_eq!(slot.select(Backend::Host, plan.clone(), &original, &[])?, 2);
            append(&mut slot, 33)?;
            slot.finish(false)?;
        }
        let mut slot = open()?;
        assert_eq!(
            slot.select(Backend::Host, plan.clone(), &[7, 8, 9, 10, 11], &[])?,
            4
        );
        assert_eq!(
            slot.select(Backend::Host, plan.clone(), &[7, 8, 33, 11], &[])?,
            2
        );
        assert_eq!(slot.select(Backend::Host, plan, &[7, 3, 9, 10], &[])?, 0);
        Ok(())
    }

    #[test]
    fn long_edits_survive_exact_replays_and_ragged_grants() -> Result<()> {
        let plan = tests::tiny(&tests::identity())?;
        let bytes = plan.bytes(1537, false)?.total()?;
        let zero = vec![0; bytes];
        let mut tokens = Vec::new();
        for (len, grant) in [(258, 1), (385, 37), (1536, 128), (1537, 256)] {
            let mut slot = Slot::new(1537, bytes, plan.prompt_bytes()?, None);
            let mut ids = vec![7; len];
            let cut = len - 128;
            for (at, id, expected) in [
                (cut, 7, 0),
                (cut, 7, len - 1),
                (cut, 8, cut),
                (cut, 8, len - 1),
                (cut, 9, cut),
                // First edit after the saved cut, then a deeper edit
                // requiring a full refill. Repeats must preserve each fork.
                (cut + 13, 8, cut),
                (cut + 13, 8, len - 1),
                (cut + 13, 7, cut + 13),
                (cut - 1, 8, 0),
                (cut - 1, 8, len - 1),
                (cut - 1, 7, cut - 1),
                (cut - 1, 9, cut - 1),
            ] {
                ids[at] = id;
                let mut cursor = slot.select(Backend::Host, plan.clone(), &ids, &[])?;
                assert_eq!(cursor, expected);
                while cursor < len {
                    let count = slot.prefill_rows(cursor, len).min(grant);
                    slot.checkpoint(len)?;
                    super::super::worker::tokens(
                        &mut tokens,
                        cursor,
                        &ids[cursor..cursor + count],
                        &[],
                    );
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
            slot.finish(false)?;
            assert_eq!(slot.select(Backend::Host, plan.clone(), &ids, &[])?, 0);
            assert_eq!(slot.ancestor.rows(slot.current.as_ref().unwrap()), None);
            assert_eq!(slot.prefill_rows(0, len), cut);
            slot.finish(false)?;
            slot.select(Backend::Host, plan.clone(), &ids[..257], &[])?;
            assert_eq!(slot.prefill_rows(0, 257), 256);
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
        let mut slot = Slot::new(8, bytes, bytes, None);
        slot.select(Backend::Host, plan.clone(), &[1, 2, 3], &[])?;
        append(&mut slot, 1)?;
        append(&mut slot, 2)?;
        slot.checkpoint(3)?;
        append(&mut slot, 3)?;
        let old = slot.cache()?.ticket();
        identity.conversation[0] ^= 1;
        let fresh = tests::tiny(&identity)?;
        assert_eq!(
            slot.select(Backend::Host, fresh.clone(), &[1, 2, 3, 4], &[])?,
            0
        );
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
        assert_eq!(slot.select(Backend::Host, fresh.clone(), &[7, 9], &[])?, 1);
        assert_eq!(slot.select(Backend::Host, fresh, &[5, 6], &[])?, 0);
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
        let mut slot = Slot::new(8, bytes, bytes, None);
        assert_eq!(slot.select(Backend::Host, plan.clone(), &[1, 2], &[])?, 0);
        append(&mut slot, 1)?;
        slot.checkpoint(2)?;
        append(&mut slot, 2)?;
        slot.finish(true)?;
        assert_eq!(
            slot.select(Backend::Host, plan.clone(), &[1, 2, 3], &[])?,
            2
        );
        assert_eq!(
            slot.select(Backend::Host, plan.clone(), &[1, 4, 3], &[])?,
            1
        );
        slot.checkpoint(2)?;
        append(&mut slot, 4)?;
        append(&mut slot, 3)?;
        slot.finish(true)?;
        assert_eq!(
            slot.select(Backend::Host, plan.clone(), &[1, 4, 3], &[])?,
            1
        );
        assert_eq!(slot.cache()?.progress().target.physical, 1);
        append(&mut slot, 4)?;
        slot.finish(true)?;
        assert_eq!(
            slot.select(Backend::Host, plan.clone(), &[9, 4, 3], &[])?,
            0
        );
        slot.finish(false)?;
        assert_eq!(slot.select(Backend::Host, plan, &[1, 4, 3], &[])?, 0);
        append(&mut slot, 1)?;
        slot.checkpoint(2)?;
        slot.finish(true)?;
        identity.conversation[0] ^= 1;
        assert_eq!(
            slot.select(Backend::Host, tests::tiny(&identity)?, &[1, 2], &[])?,
            0
        );
        Ok(())
    }
}

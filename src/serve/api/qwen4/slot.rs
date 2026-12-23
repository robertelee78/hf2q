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

    pub(super) fn begin(
        &mut self,
        device: &MlxDevice,
        descriptor: &files::Descriptor,
        namespace: [u8; 32],
        projector: [u8; 32],
        req: &super::Request,
    ) -> Result<usize> {
        let plan = Plan::new(&Identity {
            conversation: namespace,
            generation: 0,
            model_set: descriptor.model_set,
            profile: Sha256::digest(b"qwen4exp").into(),
            tokenizer: descriptor.token_map,
            encoding: Sha256::digest(b"qwen4exp.e1.original-bpe").into(),
            media: req.media.identity(projector)?,
            numerics: Sha256::digest(b"qwen4exp.d2.bf16.f32-recurrent").into(),
            precision: Precision::Bf16,
            sampling: Sha256::digest(b"qwen4exp.e2.fresh-decoder").into(),
            native_mtp: descriptor.draft,
            external_draft: None,
            steering: Vec::new(),
            graft: None,
            extensions: Vec::new(),
            packed: false,
        })?;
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
        let cuts = [Some(end), mark, self.ancestor.rows(current)];
        let Some(rows) = cuts.into_iter().flatten().filter(|&n| n <= prefix).max() else {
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

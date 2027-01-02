//! Every conversation the server remembers: up to four in graph slots, more
//! copied out to memory, and saved ones on disk with `--kv-persist`.
//!
//! A request finds its history by its tokens alone. Equal tokens, positions
//! and media give equal state, so no client id is needed and any conversation
//! may start from another one's prefix.
use crate::inference::models::qwen4exp::cache::{
    ledger, whole, Archive, Backend, Cache, Identity, Journal, Mark, Plan, Precision, Stash, Steering, Token,
};
use crate::inference::glp::flash1017::AdmittedStandard;
use crate::inference::models::qwen4exp::files;
use crate::inference::models::qwen4exp::forward::{Graph, EMITTED, GROUP};
use crate::serve::qwen4_admission::{Runtime, MARKS};
use anyhow::{Context, Result};
use mlx_native::MlxDevice;
use sha2::{Digest, Sha256};

/// Recomputing this many rows is cheaper than keeping or copying state.
const SMALL: usize = 1024;

/// Rows at the end of a prompt that need no mark: to read them again takes
/// less time than a mark.
const CLOSE: usize = 256;

pub(super) struct Slot {
    cache: Option<Cache>,
    journal: Option<Journal>,
    /// What has been copied of `cache` while nobody waited, for the time when
    /// another conversation takes this slot.
    copy: Vec<Vec<u8>>,
    /// Ascending rows, all within `cache`.
    marks: Vec<Mark>,
    /// Rows of the running prompt that still get a mark, ascending.
    cuts: Vec<usize>,
    /// The cut near the end of the prompt, or 0.
    near: usize,
    /// The last prompt's rows without its last one.
    asked: usize,
    /// The capacity that `cache` has or is growing to.
    room: usize,
    /// The running prompt, as token rows.
    want: Vec<u8>,
    /// The prompt ends a user's turn, not a tool step.
    turn: bool,
    busy: bool,
    /// The disk was too far behind to save the last answer.
    unsaved: bool,
    used: u64,
}

/// Rows computed under one steering are never read under another.
fn steering(glp: &AdmittedStandard) -> Vec<Steering> {
    let file = glp.standard();
    glp.layers()
        .map(|layer| Steering {
            layer,
            site: file.hook as u32,
            mode: file.mode as u32,
            dose_bits: glp.alpha().to_bits(),
            vector: glp.cache_identity(),
        })
        .collect()
}

/// So many new conversations find their memory ready.
const READY: usize = 4;

/// Bytes to copy at once while nobody waits: a few milliseconds.
const STEP: usize = 16 << 20;

/// Rows to allocate for a conversation of `rows` rows.
fn room(rows: usize, context: usize) -> usize {
    (rows + rows / 4).next_power_of_two().max(32 << 10).min(context)
}

fn common(a: &[u8], b: &[u8]) -> usize {
    const BLOCK: usize = 128 * Token::BYTES;
    let same = a
        .chunks(BLOCK)
        .zip(b.chunks(BLOCK))
        .take_while(|(a, b)| a == b)
        .count()
        * BLOCK;
    let start = same.min(a.len()).min(b.len());
    let rows = |x: &[u8]| x[start..].len() / Token::BYTES;
    start / Token::BYTES
        + a[start..]
            .chunks_exact(Token::BYTES)
            .zip(b[start..].chunks_exact(Token::BYTES))
            .take(rows(a).min(rows(b)))
            .take_while(|(a, b)| a == b)
            .count()
}

/// How much of a remembered conversation a prompt repeats, and from which
/// saved row it can continue.
#[derive(Clone, Copy, Default)]
struct Match {
    common: usize,
    rows: usize,
}

impl Match {
    fn new(have: &[u8], marks: &[Mark], want: &[u8]) -> Self {
        let common = common(have, want).min(want.len() / Token::BYTES - 1);
        let end = have.len() / Token::BYTES;
        let rows = marks
            .iter()
            .map(Mark::rows)
            .chain([end])
            .filter(|&n| n <= common && whole(want, n))
            .max()
            .unwrap_or(0);
        Self { common, rows }
    }
}

impl Slot {
    fn rows(&self) -> usize {
        self.cache
            .as_ref()
            .map_or(0, |c| c.progress().target.physical)
    }

    /// A prompt with fewer rows in common is not this conversation going on.
    fn asked(&self) -> usize {
        self.asked.min(self.rows())
    }

    fn matches(&self, want: &[u8]) -> Result<Match> {
        let Some(cache) = &self.cache else {
            return Ok(Match::default());
        };
        let have = ledger(cache.plan(), &cache.planes()?);
        Ok(Match::new(have, &self.marks, want))
    }

    /// Rows another prompt could continue from once this one is read.
    fn promised(&self, want: &[u8]) -> usize {
        let common = common(&self.want, want);
        let reached = |n: &usize| *n <= common;
        self.cuts.iter().copied().filter(reached).max().unwrap_or(0)
    }

    /// Memory that `copy` takes.
    fn copied(&self) -> usize {
        self.copy.iter().map(Vec::capacity).sum()
    }

    pub(super) fn cache(&mut self) -> Result<&mut Cache> {
        self.cache.as_mut().context("Qwen4 slot not active")
    }

    /// Stop each window at the next row that gets a mark.
    /// `left`: the rows up to the end of the prompt. `inside`: the window can
    /// keep the state at one row in it.
    pub(super) fn prefill_rows(&self, cursor: usize, left: usize, inside: bool) -> usize {
        let mut cuts = self.cuts.iter().filter(|&&cut| cut > cursor).peekable();
        if inside && cuts.peek().is_some_and(|&&cut| cut > cursor + EMITTED) {
            cuts.next();
        }
        cuts.next().map_or(left, |cut| cut - cursor)
    }

    /// How many rows into the window of `rows` rows from `cursor` on it has
    /// to keep the state; 0: nowhere.
    pub(super) fn inside(&self, cursor: usize, rows: usize) -> usize {
        let inside = |cut: &&usize| (cursor + 1..cursor + rows).contains(*cut);
        self.cuts.iter().find(inside).map_or(0, |cut| cut - cursor)
    }

    /// Call before reading the window that starts at `cursor`.
    pub(super) fn checkpoint(&mut self, cursor: usize) -> Result<()> {
        if self.cuts.first() != Some(&cursor) {
            return Ok(());
        }
        if self.marks.last().is_some_and(|m| m.rows() == cursor) {
            self.cuts.remove(0);
            return Ok(());
        }
        let mark = self.cache()?.mark(false)?;
        self.keep(mark);
        Ok(())
    }

    /// Add the mark for the next cut.
    pub(super) fn keep(&mut self, mut mark: Mark) {
        self.cuts.remove(0);
        mark.turn = mark.rows() != self.near && (!self.cuts.is_empty() || self.turn);
        self.thin(MARKS - 1);
        self.marks.push(mark);
    }

    /// Keep `most` marks. The first one ends the system prompt and tools, and
    /// the one near the end of the last prompt has just been paid for.
    fn thin(&mut self, most: usize) {
        while self.marks.len() > most {
            let spare = |m: &Mark| !m.turn && m.rows() != self.near;
            let step = self.marks.iter().skip(1).position(spare);
            self.marks.remove(1 + step.unwrap_or(0));
        }
    }

    /// To its end, or to a row that has a mark. `parts`: another conversation
    /// goes on from there, and the saved copy of this one stays. The same prompt
    /// with another answer replaces it.
    fn rewind(&mut self, rows: usize, parts: bool) -> Result<()> {
        if rows < self.rows() {
            let mark = self.marks.iter().find(|m| m.rows() == rows).cloned();
            self.cache()?.rewind(&mark.context("missing Qwen4 mark")?)?;
        }
        self.marks.retain(|m| m.rows() <= rows);
        if let Some(cache) = &self.cache {
            cache.settled(&mut self.copy);
        }
        if let Some(journal) = &mut self.journal {
            if parts {
                journal.fork(rows);
            } else {
                journal.retain(rows);
            }
        }
        Ok(())
    }

    /// Forget the conversation but keep the memory for the next one.
    fn clear(&mut self) {
        if let Some(journal) = &mut self.journal {
            journal.reset();
        }
        self.copy = Vec::new();
        self.marks.clear();
        self.near = 0;
        self.asked = 0;
    }

    /// Every published row is exactly what the ledger says, so a cancelled
    /// request leaves its progress to the next one.
    pub(super) fn finish(&mut self) {
        self.busy = false;
        self.cuts.clear();
        self.want.clear();
    }

    /// Save what the prompt has read so far.
    pub(super) fn grow(&mut self) {
        if let (Some(journal), Some(cache)) = (&mut self.journal, &self.cache) {
            if let Err(error) = journal.grow(cache) {
                tracing::warn!("Qwen4 prompt not saved to disk: {error:#}");
            }
        }
    }

    /// Slow, so only after the client has its answer. Without `wait` it may be
    /// left for `Conversations::save`.
    pub(super) fn save(&mut self, wait: bool) {
        self.unsaved = false;
        if let (Some(journal), Some(cache)) = (&mut self.journal, &self.cache) {
            let first = self.marks.first().filter(|_| self.marks.len() > 1);
            match journal.save(cache, [first, self.marks.last()], wait) {
                Ok(saved) => self.unsaved = !saved,
                Err(error) => tracing::warn!("Qwen4 conversation not saved to disk: {error:#}"),
            }
        }
    }
}

/// Move the marks of a prompt that is read from `cached` to `limit`, so that
/// its rows round the same with other marks: they lie between two groups of
/// rows, counted from `cached` as the graph does, and what is read between
/// them is more than a small window. None lies where `want` does not yet name
/// its last picture in full: no prompt could continue there.
fn whole_groups(want: &[u8], cuts: Vec<usize>, cached: usize, limit: usize) -> Vec<usize> {
    let mut kept: Vec<usize> = Vec::new();
    for n in cuts {
        let n = n.min(limit.saturating_sub(EMITTED + 1)).max(cached);
        let mut n = n - (n - cached) % GROUP;
        while n > cached && !whole(want, n) {
            n -= GROUP;
        }
        let last = kept.last().copied().unwrap_or(cached);
        if n > last + EMITTED {
            kept.push(n);
        } else if kept.is_empty() && cached > 0 {
            // It needs no window of its own there.
            kept.push(cached);
        }
    }
    kept
}

/// Where the beginning of a prompt comes from, when not from its own slot.
enum Source {
    /// With the rows that memory had.
    Disk(usize),
    Slot(usize),
    Stash(Stash),
}

pub(super) struct Conversations {
    context: usize,
    committed: usize,
    plan: Plan,
    slots: Vec<Slot>,
    /// Oldest first.
    stash: Vec<Stash>,
    /// Memory reserved for the stash, and the most it takes while the slots
    /// leave some of theirs.
    own: usize,
    parked: usize,
    /// What the graph's unpacked matrices take of the slots' memory.
    borrowed: usize,
    clock: u64,
}

impl Conversations {
    pub(super) fn new(runtime: &Runtime, model: &files::Descriptor) -> Result<Self> {
        let journal = || runtime.archive.as_ref().map(Archive::journal);
        Ok(Self {
            context: runtime.context,
            committed: runtime.committed,
            plan: Plan::new(&Identity {
                conversation: [0; 32],
                generation: 0,
                model_set: model.model_set,
                profile: match model.used {
                    8 => Sha256::digest(b"qwen4exp").into(),
                    n => Sha256::digest(format!("qwen4exp.{n}-experts")).into(),
                },
                tokenizer: model.token_map,
                encoding: Sha256::digest(b"qwen4exp.e1.original-bpe").into(),
                media: None,
                numerics: Sha256::digest(b"qwen4exp.d2.bf16.f32-recurrent").into(),
                precision: Precision::Bf16,
                sampling: Sha256::digest(b"qwen4exp.e2.fresh-decoder").into(),
                native_mtp: model.draft,
                external_draft: None,
                steering: runtime.glp.as_ref().map_or_else(Vec::new, steering),
                graft: None,
                extensions: Vec::new(),
                packed: false,
            })?,
            slots: (0..runtime.slots)
                .map(|_| Slot {
                    cache: None,
                    journal: journal(),
                    copy: Vec::new(),
                    marks: Vec::new(),
                    cuts: Vec::new(),
                    near: 0,
                    asked: 0,
                    room: 0,
                    want: Vec::new(),
                    turn: false,
                    busy: false,
                    unsaved: false,
                    used: 0,
                })
                .collect(),
            stash: Vec::new(),
            own: runtime.stash,
            parked: runtime.parked,
            borrowed: runtime.borrowed,
            clock: 0,
        })
    }

    /// What the slots leave of their memory when slot `grows` gets room for
    /// `rows` rows.
    fn free(&self, grows: usize, rows: usize) -> Result<usize> {
        let mut free = self.committed * self.slots.len();
        for (i, slot) in self.slots.iter().enumerate() {
            let has = slot.cache.as_ref().map_or(0, |c| c.capacity().max(slot.room));
            let rows = if i == grows { has.max(rows) } else { has };
            if rows > 0 {
                free = free.saturating_sub(self.plan.bytes(rows.min(self.context), true)?.total()?);
            }
        }
        Ok(free)
    }

    /// What the stash may take then.
    fn budget(&self, grows: usize, rows: usize) -> Result<usize> {
        let free = self.free(grows, rows)?;
        Ok(self.parked.min(self.own + free).max(self.own))
    }

    /// Whether the unpacked matrices still fit when slot `grows` gets room for
    /// `rows` rows and copies take `held` bytes. What goes away only afterwards
    /// counts too: the old memory of every slot that grows. And so do larger
    /// planes that a prompt left when it was given up.
    fn fits(&self, grows: usize, rows: usize, held: usize) -> Result<bool> {
        let mut used = self.borrowed + held.saturating_sub(self.own);
        for (i, slot) in self.slots.iter().enumerate() {
            let old = slot.cache.as_ref().map_or(0, Cache::capacity);
            if let Some(cache) = &slot.cache {
                let counted = self.plan.bytes(old.max(slot.room).min(self.context), true)?.total()?;
                used += cache.allocated()?.saturating_sub(counted);
            }
            if i == grows || slot.room > old {
                used += self.plan.bytes(old.max(room(0, self.context)), true)?.total()?;
            }
        }
        Ok(used <= self.free(grows, rows)?)
    }

    /// Before slot `grows` gets memory for `rows` rows, or a copy of `more`
    /// bytes is made or used: the unpacked matrices only save time, so they go
    /// first, and no conversation is forgotten for them.
    fn close_matrices(&mut self, graph: &mut Graph<'_>, grows: usize, rows: usize, more: usize) -> Result<()> {
        if self.borrowed > 0 && !self.fits(grows, rows, self.held().max(self.own) + more)? {
            tracing::info!("the conversations need the memory of the unpacked matrices; long prompts are read a little slower now");
            graph.close_matrices();
            self.borrowed = 0;
        }
        Ok(())
    }

    /// Every conversation on disk that this model can go on with.
    pub(super) fn saved(&self, runtime: &Runtime, each: impl FnMut(&[Token])) {
        if let Some(archive) = &runtime.archive {
            if let Err(error) = archive.conversations(&self.plan, each) {
                tracing::warn!("saved Qwen4 conversations unreadable: {error:#}");
            }
        }
    }

    pub(super) fn slot(&mut self, i: usize) -> &mut Slot {
        &mut self.slots[i]
    }

    /// Save the answers that the disk was not ready for. False if some remain.
    pub(super) fn save(&mut self, wait: bool) -> bool {
        let ready = |s: &&mut Slot| s.unsaved && (wait || !s.busy);
        self.slots.iter_mut().filter(ready).for_each(|s| s.save(wait));
        !self.slots.iter().any(|s| s.unsaved)
    }

    pub(super) fn blank(&self, device: &MlxDevice, rows: usize) -> Result<Cache> {
        let rows = room(rows, self.context);
        Ok(Cache::allocate(self.plan.clone(), rows, Backend::Metal(device), self.committed)?)
    }

    /// Do a small part of what the next new conversations would wait for. True
    /// if there is more to do. Nothing while the Mac is short of memory.
    pub(super) fn prepare(&mut self, device: &MlxDevice, graph: &mut Graph<'_>) -> Result<bool> {
        if crate::core::hardware::memory_is_short() {
            return Ok(false);
        }
        Ok(self.make_ready(device, graph)? || self.copy_ahead()?)
    }

    /// The idle slots, in the order in which new conversations take them: the
    /// emptiest or oldest first.
    fn idle(&self) -> Vec<usize> {
        let mut idle: Vec<_> = (0..self.slots.len()).filter(|&i| !self.slots[i].busy).collect();
        idle.sort_by_key(|&i| (self.slots[i].rows() != 0, self.slots[i].used));
        idle
    }

    /// Copy a part of the conversations that must leave their slots next, if the
    /// copies fit without another one being forgotten for them. Several agents
    /// may start at once. A copy stays good while its conversation goes on, so
    /// only what is new gets copied after each answer.
    fn copy_ahead(&mut self) -> Result<bool> {
        let mut held = self.held();
        for i in self.idle() {
            let slot = &self.slots[i];
            if slot.rows() <= SMALL {
                continue;
            }
            let cache = slot.cache.as_ref().context("Qwen4 slot not active")?;
            held += cache.stash_bytes(&slot.marks)?.saturating_sub(slot.copied());
// A copy made early is not worth the unpacked matrices.
            let lent = self.borrowed > 0 && !self.fits(i, 0, held)?;
            if lent || held > self.budget(i, 0)? {
                return Ok(false);
            }
            let slot = &mut self.slots[i];
            if let (Some(cache), copy) = (&slot.cache, &mut slot.copy) {
                if cache.copy_ahead(copy, STEP)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Bytes of all conversations in memory outside the slots.
    fn held(&self) -> usize {
        self.stash.iter().map(Stash::bytes).sum::<usize>() + self.slots.iter().map(Slot::copied).sum::<usize>()
    }

    /// Forget the oldest conversations until the rest take `budget` bytes at
    /// most, but first the copies of those that are still in a slot. Returns
    /// the last one forgotten.
    fn make_room(&mut self, budget: usize) -> Option<Stash> {
        let mut order: Vec<_> = (0..self.slots.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.slots[i].used));
        for i in order {
            if self.held() > budget {
                self.slots[i].copy = Vec::new();
            }
        }
        let mut last = None;
        while self.held() > budget && !self.stash.is_empty() {
            last = Some(self.stash.remove(0));
        }
        last
    }

    /// Set up one plane of a new conversation's memory: all of them take 30 ms.
    fn make_ready(&mut self, device: &MlxDevice, graph: &mut Graph<'_>) -> Result<bool> {
        let rows = room(0, self.context);
        let mut fresh = (0..self.slots.len()).filter(|&i| !self.slots[i].busy && self.slots[i].rows() == 0).take(READY);
        let short = |&i: &usize| self.slots[i].cache.as_ref().is_none_or(|c| c.capacity() < rows);
        let Some(i) = fresh.find(short) else {
            return Ok(false);
        };
        self.close_matrices(graph, i, rows, 0)?;
        let slot = &mut self.slots[i];
        if slot.cache.is_none() {
            let metal = Backend::Metal(device);
            slot.cache = Some(Cache::allocate(self.plan.clone(), 1, metal, self.committed)?);
        }
        slot.room = rows;
        slot.cache()?.grow(device, rows, 1)?;
        Ok(true)
    }

    /// Let a slot hold `rows` rows. A cache grows with its conversation: a
    /// whole context would take seconds to set up and tens of gigabytes. The
    /// answers of others must not pause for it: a prompt of `prompt` rows gets
    /// its memory while it is read, a share with each of its next `more` rows,
    /// and an answer gets one plane per window near the end.
    pub(super) fn reserve(
        &mut self,
        device: &MlxDevice,
        graph: &mut Graph<'_>,
        i: usize,
        rows: usize,
        prompt: usize,
        more: usize,
    ) -> Result<()> {
        let context = self.context;
        let have = self.slots[i].cache()?.capacity();
        let next = if have < rows.min(context) {
            room(prompt.max(rows), context)
        } else if have < prompt.min(context) {
            room(prompt, context)
        } else if have < context && rows > have - have / 16 {
            (2 * have).min(context)
        } else {
            return Ok(());
        };
        self.close_matrices(graph, i, next, 0)?;
        // Parked conversations make way for one that needs its memory.
        let budget = self.budget(i, next)?;
        self.make_room(budget);
        self.slots[i].room = next;
        let cache = self.slots[i].cache()?;
        if have < rows.min(context) {
            cache.grow(device, next, usize::MAX)?;
        } else if have < prompt.min(context) {
            // By the last window that still fits into what there is.
            let share = |short: usize| short.div_ceil((have - rows) / more.max(1) + 1);
            cache.grow_ahead(device, next, share)?;
        } else {
            cache.grow_ahead(device, next, |_| 1)?;
        }
        Ok(())
    }

    pub(super) fn caches(&mut self) -> Vec<Option<&mut Cache>> {
        self.slots.iter_mut().map(|s| s.cache.as_mut()).collect()
    }

    /// Place a request whose rows are `want` in an idle slot; returns the slot
    /// and the rows it already holds. `None` means that a running request is
    /// about to finish reading the same beginning, so waiting is faster.
    pub(super) fn begin(
        &mut self,
        device: &MlxDevice,
        graph: &mut Graph<'_>,
        req: &super::Request,
        want: &[u8],
    ) -> Result<Option<(usize, usize)>> {
        let limit = req.prompt.len() - 1;
        let mut best = Match::default();
        // The longest known beginning, also where it cannot be continued yet.
        let mut known = 0;
        let mut own = None;
        for (i, slot) in self.slots.iter().enumerate() {
            let m = slot.matches(want)?;
            known = known.max(m.common);
            // Prefer an idle slot: only that one can continue without a copy.
            if m.rows > best.rows || m.rows > 0 && m.rows == best.rows && !slot.busy {
                (best, own) = (m, Some(i));
            }
        }
        let mut copied = None;
        for (i, stash) in self.stash.iter().enumerate() {
            let have = ledger(&self.plan, &stash.planes());
            let m = Match::new(have, &stash.marks, want);
            known = known.max(m.common);
            if m.rows > best.rows {
                (best, copied) = (m, Some(i));
            }
        }
        let mut saved = None;
        if limit > best.rows {
            if let Some(journal) = &self.slots[0].journal {
                match journal.longest(&self.plan, self.context, want, best.rows) {
                    Ok(Some(rows)) => {
                        saved = Some(best.rows);
                        best.rows = rows;
                        (own, copied) = (None, None);
                    }
                    Ok(None) => (),
                    Err(error) => tracing::warn!("saved Qwen4 conversations unreadable: {error:#}"),
                }
            }
        }
        let busy = self.slots.iter().filter(|s| s.busy);
        if busy.map(|s| s.promised(want)).max().unwrap_or(0) > best.rows + SMALL {
            return Ok(None);
        }

        let oldest = self.idle().first().copied().context("no idle Qwen4 slot")?;
        // The same conversation goes on where it is. A different one that
        // only shares a beginning gets the emptiest slot.
        let stays = own.filter(|&i| {
            let slot = &self.slots[i];
            let full = self.slots[oldest].rows() != 0;
            copied.is_none()
                && !slot.busy
                && (i == oldest
                    || best.common >= slot.asked()
                    || full && slot.rows() - best.rows <= SMALL)
        });
        let dest = stays.unwrap_or(oldest);
        // An answer that this one does not go on from must be on its way to disk.
        let slot = &mut self.slots[dest];
        let parts = best.common < slot.asked();
        if slot.unsaved && (stays.is_none() || parts) {
            slot.save(true);
        }
        let source = match (stays, copied, own) {
            (None, Some(i), _) => Some(Source::Stash(self.stash.remove(i))),
            (None, None, Some(i)) => Some(Source::Slot(i)),
            _ => saved.map(Source::Disk),
        };
        let cached = match self.fill(device, graph, dest, source, best.rows, parts, want) {
            Ok(rows) => rows,
            Err(error) => {
                self.slots[dest].clear();
                self.slots[dest].cache = None;
                self.slots[dest].room = 0;
                return Err(error);
            }
        };

        // Mark where the next request may part from this one: at each user
        // message, and where this one parted from what was known.
        let mut cuts: Vec<_> = req.turns.clone();
        cuts.push(known);
        cuts.retain(|&n| n > cached && n < limit);
        cuts.sort_unstable();
        let mut cuts = whole_groups(want, cuts, cached, limit);
        if cuts.len() > MARKS - 2 {
            cuts.drain(1..cuts.len() - (MARKS - 3));
        }
        // A client may add to its last message and send it again, or send the
        // same prompt again.
        let last = cuts.last().copied().unwrap_or(cached);
        let mut near = 0;
        if limit - last > CLOSE {
            near = whole_groups(want, vec![limit], cached, limit).pop().unwrap_or(0);
            cuts.extend((near > last + EMITTED).then_some(near));
        }
        if cuts.is_empty() && cached > 0 {
            // It needs no window of its own there.
            cuts.push(cached);
        }
        self.clock += 1;
        let slot = &mut self.slots[dest];
        slot.cuts = cuts;
        slot.near = near;
        slot.asked = limit;
        slot.want = want.to_vec();
        if let Some(journal) = &mut slot.journal {
            if let Err(error) = journal.reserve(&self.plan, want, cached) {
                tracing::warn!("Qwen4 conversation will not be saved to disk: {error:#}");
            }
        }
        slot.turn = req.user;
        slot.busy = true;
        slot.used = self.clock;
        Ok(Some((dest, cached)))
    }

    /// Bring an idle slot to the first `rows` rows of `want`: its own when no
    /// other source is given.
    fn fill(
        &mut self,
        device: &MlxDevice,
        graph: &mut Graph<'_>,
        dest: usize,
        source: Option<Source>,
        rows: usize,
        parts: bool,
        want: &[u8],
    ) -> Result<usize> {
        let stays = source.is_none() && rows > 0;
        if self.slots[dest].rows() - if stays { rows } else { 0 } > SMALL {
            let held = match &source {
                Some(Source::Stash(stash)) => stash.bytes(),
                _ => 0,
            };
            self.keep(graph, dest, held)?;
        }
        if stays {
            self.slots[dest].rewind(rows, parts)?;
            return Ok(rows);
        }
        let copied = match &source {
            Some(Source::Stash(stash)) => stash.bytes(),
            _ => 0,
        };
        self.close_matrices(graph, dest, room(rows, self.context), copied)?;
        let slot = &mut self.slots[dest];
        slot.clear();
        if let Some(cache) = &mut slot.cache {
            cache.reset_for(&self.plan);
            // A request came while it was being prepared.
            if cache.capacity() < room(0, self.context) {
                cache.grow(device, room(0, self.context), usize::MAX)?;
            }
        } else {
            self.slots[dest].cache = Some(self.blank(device, rows)?);
            self.slots[dest].room = 0;
        }
        self.reserve(device, graph, dest, rows, rows, 0)?;
        let exact = |marks: &[Mark]| {
            let mark = marks.iter().find(|m| m.rows() == rows).cloned();
            mark.context("missing Qwen4 mark")
        };
        match source {
            None => (),
            Some(Source::Disk(least)) => {
                // A saved conversation may be longer than what it shares with
                // this prompt, and needs memory for all of it first.
                self.close_matrices(graph, dest, self.context, 0)?;
                self.slots.iter_mut().for_each(|slot| slot.copy = Vec::new());
                let slot = &mut self.slots[dest];
                let saved = match (&mut slot.journal, &mut slot.cache) {
                    (Some(journal), Some(cache)) => {
                        journal.restore(cache, device, self.context, want, least)
                    }
                    _ => Ok(None),
                };
                match saved {
                    Ok(marks) => slot.marks = marks.unwrap_or_default(),
                    Err(error) => {
                        tracing::warn!("saved Qwen4 conversation unusable: {error:#}");
                        slot.clear();
                        slot.cache()?.reset_for(&self.plan);
                    }
                }
                let Match { common, rows } = slot.matches(want)?;
                // Its last mark is at most so far before the end of its prompt.
                let parts = slot.marks.last().is_some_and(|m| common <= m.rows() + EMITTED);
                slot.rewind(rows, parts)?;
                return Ok(rows);
            }
            Some(Source::Slot(i)) => {
                let [source, slot] = self
                    .slots
                    .get_disjoint_mut([i, dest])
                    .context("Qwen4 slot copied onto itself")?;
                let mark = match source.rows() == rows {
                    true => source.cache()?.mark(false)?,
                    false => exact(&source.marks)?,
                };
                slot.cache()?.adopt(&source.cache()?.planes()?, &mark)?;
                slot.marks.clone_from(&source.marks);
            }
            Some(Source::Stash(source)) => {
                let mark = exact(&source.marks)?;
                let slot = &mut self.slots[dest];
                slot.cache()?.adopt(&source.planes(), &mark)?;
                slot.marks.clone_from(&source.marks);
                // Still a different conversation, unless this continues it.
                if source.marks.last().is_some_and(|end| end.rows() > rows + SMALL) {
                    if let Some(rest) = self.budget(dest, rows)?.checked_sub(source.bytes()) {
                        self.make_room(rest);
                        self.stash.push(source);
                    }
                }
            }
        }
        let slot = &mut self.slots[dest];
        slot.marks.retain(|m| m.rows() <= rows);
        // A copy in memory has one more, for its end.
        slot.thin(MARKS);
        Ok(rows)
    }

    /// Copy a slot's conversation to memory, unless it is larger than what is
    /// allowed next to the `held` bytes of a copy in use.
    fn keep(&mut self, graph: &mut Graph<'_>, i: usize, held: usize) -> Result<()> {
        let slot = &self.slots[i];
        let Some(cache) = &slot.cache else {
            return Ok(());
        };
        let bytes = cache.stash_bytes(&slot.marks)? + held;
        let budget = self.budget(i, 0)?;
        if bytes > budget {
            return Ok(());
        }
        self.close_matrices(graph, i, 0, bytes)?;
        // The copy is a part of these bytes, and used here or not at all.
        let copy = std::mem::take(&mut self.slots[i].copy);
        let old = self.make_room(budget - bytes);
        let slot = &self.slots[i];
        let cache = slot.cache.as_ref().context("Qwen4 slot not active")?;
        match cache.stash(slot.marks.clone(), copy, old) {
            Ok(stash) => self.stash.push(stash),
            // Without the copy that conversation is read again.
            Err(error) => tracing::warn!("Qwen4 conversation not kept in memory: {error:#}"),
        }
        Ok(())
    }
}

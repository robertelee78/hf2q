//! Conversations on disk, for `--kv-persist`. A turn commits at one root
//! rename. Settled page hashes may only cross a rewind below the retained rows.
mod image;
mod store;

use super::{whole, Cache, Mark};
use crate::inference::models::qwen4exp::cache::{Plan, Token};
use anyhow::{ensure, Context, Result};
use image::{Part, CUTS, PAGE};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, io::Write, path::Path, rc::Rc};
use store::{Hash, Index, Store};

#[derive(Clone)]
pub(crate) struct Archive(Rc<Store>);

impl Archive {
    pub(crate) fn open(root: &Path, budget: u64) -> Result<Self> {
        Ok(Self(Rc::new(Store::open(root, budget)?)))
    }

    pub(crate) fn journal(&self) -> Journal {
        Journal {
            store: self.0.clone(),
            slot: None,
            pages: self.0.pages(),
            ahead: 0,
        }
    }
}

pub(crate) struct Journal {
    store: Rc<Store>,
    slot: Option<usize>,
    /// Pages of this conversation on disk, whether a root names them yet.
    pages: Rc<RefCell<Vec<Hash>>>,
    /// Disk space promised to pages of the running prompt.
    ahead: u64,
}
impl Drop for Journal {
    fn drop(&mut self) {
        self.reset();
    }
}

/// Rows read from disk in the time it takes to compute one, at least.
const READ_SPEED: usize = 64;

impl Index {
    /// The longest saved cut that `want` continues, leaving a row to sample
    /// from. All of the conversation is read from disk to use it, so what it
    /// adds to the `least` rows at hand must be worth that.
    fn matching(&self, plan: &Plan, capacity: usize, want: &[u8], least: usize) -> Option<usize> {
        if self.cuts[0] <= least || self.plan != plan.fingerprint() || self.cuts[0] > capacity {
            return None;
        }
        self.cuts
            .into_iter()
            .zip(self.ids)
            .filter(|&(n, id)| {
                let end = n * Token::BYTES;
                n > least
                    && (n - least) * READ_SPEED > self.cuts[0]
                    && end < want.len()
                    && whole(want, n)
                    && <[u8; 32]>::from(Sha256::digest(&want[..end])) == id
            })
            .map(|(n, _)| n)
            .max()
    }

    fn tail_bytes(&self, plan: &Plan) -> usize {
        Part::tail(self.cuts[0]).bytes(plan)
            + self.cuts[1..]
                .iter()
                .map(|&n| image::undo_bytes(plan, n))
                .sum::<usize>()
    }
}

impl Journal {
    pub(crate) fn reset(&mut self) {
        self.promise(0);
        if let Some(slot) = self.slot.take() {
            self.store.release(slot);
        }
        self.pages.borrow_mut().clear();
    }

    pub(crate) fn retain(&mut self, n: usize) {
        self.pages.borrow_mut().truncate(n / PAGE);
    }

    /// Rows of `want` to take from a saved conversation when `least` are at hand.
    pub(crate) fn longest(
        &self,
        plan: &Plan,
        capacity: usize,
        want: &[u8],
        least: usize,
    ) -> Result<Option<usize>> {
        let roots = self.store.roots()?;
        let rows = |r: &store::Root| r.index.matching(plan, capacity, want, least);
        Ok(roots.iter().filter_map(rows).max())
    }

    /// This conversation parts from the saved one, which stays as it is. They
    /// share the pages of the first `n` rows.
    pub(crate) fn fork(&mut self, n: usize) {
        if let Some(slot) = self.slot.take() {
            self.store.release(slot);
        }
        self.retain(n);
    }

    /// Fill an empty cache with the saved conversation that `longest` found.
    pub(crate) fn restore(
        &mut self,
        cache: &mut Cache,
        want: &[u8],
        least: usize,
    ) -> Result<Option<Vec<Mark>>> {
        self.reset();
        image::check_plan(&cache.plan)?;
        let mut roots = self.store.roots()?;
        let best = roots
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                let rows = r.index.matching(&cache.plan, cache.capacity, want, least)?;
                Some(((rows, r.modified), i))
            })
            .max();
        let Some((_, i)) = best else { return Ok(None) };
        let mut root = roots.swap_remove(i);
        let page_bytes = Part::page(0).bytes(&cache.plan);
        for (i, &hash) in root.index.pages.iter().enumerate() {
            self.store
                .read_page(hash, page_bytes, |src| Part::page(i).fill(cache, src))?;
        }
        let cuts = root.index.cuts;
        let mut undo = [Vec::new(), Vec::new()];
        root.load(root.index.tail_bytes(&cache.plan), |src| {
            Part::tail(cuts[0]).fill(cache, src)?;
            for (bytes, &n) in undo.iter_mut().zip(&cuts[1..]) {
                *bytes = image::read_mark(src, &cache.plan, n)?;
            }
            Ok(())
        })?;
        let marks = image::publish(cache, undo, cuts, root.index.ids)?;
        // A sibling may own this root. Its next save can retire these pages
        // before ours, so only an unowned root is taken over.
        if self.store.try_hold(root.slot) {
            self.slot = Some(root.slot);
            *self.pages.borrow_mut() = root.index.pages;
        }
        Ok(Some(marks))
    }

    fn promise(&mut self, bytes: u64) {
        let ahead = &self.store.ahead;
        ahead.set(ahead.get() - self.ahead + bytes);
        self.ahead = bytes;
    }

    /// Take back the place on disk that this conversation had before it left
    /// its slot: the one whose last prompt is among the `cached` rows of `want`.
    fn reclaim(&mut self, plan: &Plan, want: &[u8], cached: usize) -> Result<()> {
        let known = |n: usize, id: Hash| {
            let end = n * Token::BYTES;
            (1..=cached).contains(&n) && <Hash>::from(Sha256::digest(&want[..end])) == id
        };
        let mut best: Option<(usize, usize, Vec<Hash>)> = None;
        for root in self.store.roots()? {
            let Index { cuts, ids, .. } = root.index;
            if root.index.plan != plan.fingerprint() {
                continue;
            }
            // The end first: it is the longest.
            let rows = [0, CUTS - 1].into_iter().find(|&i| known(cuts[i], ids[i]));
            let rows = rows.map(|i| cuts[i]);
            if rows > best.as_ref().map(|&(n, ..)| n) && self.store.is_free(root.slot) {
                best = rows.map(|n| (n, root.slot, root.index.pages));
            }
        }
        if let Some((rows, slot, mut pages)) = best {
            if self.store.try_hold(slot) {
                pages.truncate(rows / PAGE);
                self.slot = Some(slot);
                *self.pages.borrow_mut() = pages;
            }
        }
        Ok(())
    }

    /// Make room for the prompt `want` before the rows after `cached` are read.
    pub(crate) fn reserve(&mut self, plan: &Plan, want: &[u8], cached: usize) -> Result<()> {
        self.promise(0);
        image::check_plan(plan)?;
        if self.slot.is_none() {
            self.reclaim(plan, want, cached)?;
        }
        let rows = want.len() / Token::BYTES;
        let extra = (rows / PAGE).saturating_sub(self.pages.borrow().len());
        if extra > 0 {
            let bytes = (extra * Part::page(0).bytes(plan)) as u64;
            self.store.admit(self.store.roots()?, self.slot, bytes)?;
            self.promise(bytes);
        }
        Ok(())
    }

    /// Write the pages a prompt has filled so far. A long prompt is so on disk
    /// when its turn ends, and the next request need not wait for that.
    pub(crate) fn grow(&mut self, cache: &Cache) -> Result<()> {
        let left = self.ahead;
        if left == 0 {
            return Ok(());
        }
        // An error leaves nothing promised, which stops it for this prompt.
        self.promise(0);
        let bytes = self.write(cache)?;
        self.promise(left.saturating_sub(bytes));
        Ok(())
    }

    /// Returns the bytes of the new pages.
    fn write(&mut self, cache: &Cache) -> Result<u64> {
        let size = Part::page(0).bytes(&cache.plan);
        let mut pages = self.pages.borrow_mut();
        let known = pages.len();
        for i in known..cache.progress.target.physical / PAGE {
            pages.push(
                self.store
                    .page(size, |dst| Part::page(i).emit(cache, dst))?,
            );
        }
        Ok(((pages.len() - known) * size) as u64)
    }

    /// Write the rows added since the last save, the end and two marks.
    pub(crate) fn save(&mut self, cache: &Cache, marks: [Option<&Mark>; 2]) -> Result<()> {
        self.promise(0);
        let plan = &cache.plan;
        image::check_plan(plan)?;
        let n = cache.progress.target.physical;
        ensure!(
            n > 0 && cache.progress.target.valid == n,
            "invalid Qwen4 archive cursor"
        );
        let [a, b] = marks.map(|m| m.map_or(0, Mark::rows));
        let cuts = [n, a, b];
        let roots = self.store.roots()?;
        let slot = match self.slot {
            Some(i) => i,
            None => self.store.available(&roots)?,
        };
        let full = n / PAGE;
        let mut index = Index {
            plan: plan.fingerprint(),
            cuts,
            ids: image::prefixes(image::ledger(cache)?, cuts)?,
            pages: Vec::new(),
            tail: [0; 32],
        };
        let tail = index.tail_bytes(plan);
        let size = Part::page(0).bytes(plan);
        let extra = full
            .checked_sub(self.pages.borrow().len())
            .context("stale Qwen4 disk lineage")?;
        self.store
            .admit(roots, Some(slot), (Index::bytes(n) + tail + extra * size) as u64)?;
        self.write(cache)?;
        index.pages.clone_from(&self.pages.borrow());
        self.store.publish(slot, &mut index, tail, |dst| {
            Part::tail(n).emit(cache, dst)?;
            for mark in marks.into_iter().flatten() {
                dst.write_all(&mark.bytes)?;
            }
            Ok(())
        })?;
        // Only claim a fresh root after success, so a refused first save
        // cannot pin an unrelated conversation.
        if self.slot.is_none() {
            ensure!(self.store.try_hold(slot), "Qwen4 archive root taken");
            self.slot = Some(slot);
        }
        Ok(())
    }
}

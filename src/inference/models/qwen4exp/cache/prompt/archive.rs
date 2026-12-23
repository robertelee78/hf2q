//! Conversations on disk, for `--kv-persist`. A turn commits at one root
//! rename. Settled page hashes may only cross a rewind below the retained rows.
mod image;
mod store;

use mlx_native::MlxDevice;
use super::{whole, Cache, Mark};
use crate::inference::models::qwen4exp::cache::{Plan, Token};
use anyhow::{ensure, Context, Result};
use image::{Part, PAGE};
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

impl Index {
    /// The longest saved cut over `least` that `want` continues, leaving a row
    /// to sample from.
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
                    && end < want.len()
                    && whole(want, n)
                    && <[u8; 32]>::from(Sha256::digest(&want[..end])) == id
            })
            .map(|(n, _)| n)
            .max()
    }

    fn tail_bytes(&self, plan: &Plan) -> usize {
        Part::tail(plan, self.cuts[0]).bytes(plan)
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

    /// Rows of `want` that a saved conversation holds, if more than `least`.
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

    /// Fill an empty cache with the saved conversation that shares the most
    /// rows with `want`.
    pub(crate) fn restore(
        &mut self,
        cache: &mut Cache,
        device: &MlxDevice,
        context: usize,
        want: &[u8],
    ) -> Result<Option<Vec<Mark>>> {
        self.reset();
        image::check_plan(&cache.plan)?;
        let mut roots = self.store.roots()?;
        let best = roots
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                let rows = r.index.matching(&cache.plan, context, want, 0)?;
                Some(((rows, r.modified), i))
            })
            .max();
        let Some((_, i)) = best else { return Ok(None) };
        let mut root = roots.swap_remove(i);
        let plan = cache.plan.clone();
        let rows = root.index.cuts[0];
        if rows > cache.capacity {
            cache.grow(device, rows.next_power_of_two().min(context))?;
        }
        for (i, &hash) in root.index.pages.iter().enumerate() {
            let page = Part::page(&plan, i);
            self.store
                .read_page(hash, page.bytes(&plan), |src| page.fill(cache, src))?;
        }
        let cuts = root.index.cuts;
        let mut undo = [Vec::new(), Vec::new()];
        root.load(root.index.tail_bytes(&cache.plan), |src| {
            Part::tail(&plan, cuts[0]).fill(cache, src)?;
            for (bytes, &n) in undo.iter_mut().zip(&cuts[1..]) {
                *bytes = image::read_mark(src, &plan, n)?;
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

    /// Make room for a prompt of `rows` rows before it is read.
    pub(crate) fn reserve(&mut self, plan: &Plan, rows: usize) -> Result<()> {
        self.promise(0);
        image::check_plan(plan)?;
        let extra = (rows / PAGE).saturating_sub(self.pages.borrow().len());
        if extra > 0 {
            let bytes = (extra * Part::page(plan, 1).bytes(plan)) as u64;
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
        let mut pages = self.pages.borrow_mut();
        let mut written = 0;
        for i in pages.len()..cache.progress.target.physical / PAGE {
            let page = Part::page(&cache.plan, i);
            let bytes = page.bytes(&cache.plan);
            pages.push(self.store.page(bytes, |dst| page.emit(cache, dst))?);
            written += bytes as u64;
        }
        Ok(written)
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
        // The first page is the smallest one.
        let size = Part::page(plan, 1).bytes(plan);
        let extra = full
            .checked_sub(self.pages.borrow().len())
            .context("stale Qwen4 disk lineage")?;
        self.store
            .admit(roots, Some(slot), (Index::bytes(n) + tail + extra * size) as u64)?;
        self.write(cache)?;
        index.pages.clone_from(&self.pages.borrow());
        self.store.publish(slot, &mut index, tail, |dst| {
            Part::tail(plan, n).emit(cache, dst)?;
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

//! A turn commits at one root rename. Settled page hashes may only cross
//! a rewind below the actual retained row count. Never persist a cancelled
//! request or hydrate over the bytes of a live request.
mod image;
mod store;

use super::{Cache, Prompt};
use crate::inference::models::qwen4exp::cache::Plan;
use anyhow::{ensure, Context, Result};
use image::{Part, PAGE};
use sha2::{Digest, Sha256};
use std::{io::Write, path::Path, rc::Rc};
use store::{Hash, Index, Store};

#[derive(Clone)]
pub(crate) struct Archive(Rc<Store>);

impl Archive {
    pub(crate) fn open(root: &Path, budget: u64, key: Hash) -> Result<Self> {
        Ok(Self(Rc::new(Store::open(root, budget, key)?)))
    }

    pub(crate) fn journal(&self) -> Journal {
        Journal {
            store: self.0.clone(),
            slot: None,
            pages: Vec::new(),
        }
    }
}

pub(crate) struct Journal {
    store: Rc<Store>,
    slot: Option<usize>,
    pages: Vec<Hash>,
}
impl Drop for Journal {
    fn drop(&mut self) {
        self.reset();
    }
}

impl Index {
    fn match_rows(&self, plan: &Plan, capacity: usize, prompt: &[u32]) -> Option<usize> {
        if self.plan != plan.fingerprint() || self.cuts[0] > capacity {
            return None;
        }
        self.cuts
            .into_iter()
            .zip(self.ids)
            .filter_map(|(n, expected)| {
                if n == 0 || n >= prompt.len() {
                    return None;
                }
                let actual: Hash = Sha256::digest(bytemuck::cast_slice(&prompt[..n])).into();
                (actual == expected).then_some(n)
            })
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
        if let Some(slot) = self.slot.take() {
            self.store.release(slot);
        }
        self.pages.clear();
    }

    pub(crate) fn retain(&mut self, n: usize) {
        self.pages.truncate(n / PAGE);
    }

    pub(crate) fn restore(
        &mut self,
        cache: &mut Cache,
        marks: [&mut Prompt; 2],
        prompt: &[u32],
        spans: &[crate::core::qwen4_encoding::Span],
    ) -> Result<bool> {
        self.reset();
        image::check_plan(&cache.plan)?;
        let mut roots = self.store.roots()?;
        let best = roots
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                let rows = r.index.match_rows(&cache.plan, cache.capacity, prompt)?;
                Some(((rows, r.modified), i))
            })
            .max();
        let Some((_, i)) = best else { return Ok(false) };
        let mut root = roots.swap_remove(i);
        let plan = cache.plan.clone();
        for (i, &hash) in root.index.pages.iter().enumerate() {
            let page = Part::page(&plan, i);
            self.store
                .read_page(hash, page.bytes(&plan), |src| page.fill(cache, src))?;
        }
        let cuts = root.index.cuts;
        let [prompt, ancestor] = marks;
        root.load(root.index.tail_bytes(&cache.plan), |src| {
            Part::tail(&plan, cuts[0]).fill(cache, src)?;
            image::read_mark(src, &cache.plan, prompt, cuts[1])?;
            image::read_mark(src, &cache.plan, ancestor, cuts[2])
        })?;
        image::publish(cache, [prompt, ancestor], cuts, root.index.ids, spans)?;
        // A concurrent sibling may be borrowing this same root. Its next
        // publication can retire those pages before we get to our own commit.
        if self.store.try_hold(root.slot) {
            self.slot = Some(root.slot);
            self.pages = root.index.pages;
        }
        Ok(true)
    }

    pub(crate) fn save(&mut self, cache: &Cache, marks: [&Prompt; 2]) -> Result<()> {
        let plan = &cache.plan;
        image::check_plan(plan)?;
        let n = cache.progress.target.physical;
        ensure!(
            n > 0 && cache.progress.target.valid == n,
            "invalid Qwen4 archive cursor"
        );
        let cuts = [
            n,
            marks[0].rows(cache).unwrap_or(0),
            marks[1].rows(cache).unwrap_or(0),
        ];
        for (mark, &n) in marks.iter().zip(&cuts[1..]) {
            ensure!(
                n == 0 || mark.bytes.len() == image::undo_bytes(plan, n),
                "invalid Qwen4 undo size"
            );
        }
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
            pages: Vec::with_capacity(full),
            tail: [0; 32],
        };
        let tail = index.tail_bytes(plan);
        let extra = full
            .checked_sub(self.pages.len())
            .context("stale Qwen4 disk lineage")?;
        // The first page is the smallest one.
        let size = extra * Part::page(plan, 1).bytes(plan);
        self.store
            .admit(&roots, (Index::bytes(n) + tail + size) as u64)?;
        index.pages.extend_from_slice(&self.pages);
        for i in self.pages.len()..full {
            let page = Part::page(plan, i);
            index
                .pages
                .push(self.store.page(page.bytes(plan), |dst| page.emit(cache, dst))?);
        }
        self.store.publish(slot, &mut index, tail, |dst| {
            Part::tail(plan, n).emit(cache, dst)?;
            for (mark, &rows) in marks.iter().zip(&cuts[1..]) {
                if rows != 0 {
                    dst.write_all(&mark.bytes)?;
                }
            }
            Ok(())
        })?;
        // The worker publishes synchronously. Only claim a fresh root after
        // success so a refused first save cannot pin an unrelated conversation.
        if self.slot.is_none() {
            assert!(self.store.try_hold(slot));
            self.slot = Some(slot);
        }
        self.pages = index.pages;
        Ok(())
    }
}

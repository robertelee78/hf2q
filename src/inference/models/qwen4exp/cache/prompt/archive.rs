//! Conversations on disk, for `--kv-persist`. A turn commits at one root
//! rename. Settled page hashes may only cross a rewind below the retained rows.
mod image;
mod store;

use mlx_native::MlxDevice;
use super::{whole, Cache, Mark};
use crate::inference::models::qwen4exp::cache::{Plan, Token};
use crate::serve::kv_persist::SaveWarning;
use anyhow::{ensure, Result};
use image::{Part, CUTS, PAGE};
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc::{channel, Receiver, Sender, TryRecvError},
        Arc, Mutex, MutexGuard, PoisonError,
    },
    thread::JoinHandle,
    time::Duration,
};
use store::{Hash, Index, Store};

static WARNING: SaveWarning = SaveWarning::new();

type Task = Box<dyn FnOnce() + Send>;

/// Pages and ends of conversations that wait for the disk, at most. A page is
/// about 20 MB, an end with its marks about 60 MB each.
const QUEUE: usize = 8;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Copies of what a turn added are written on a thread of their own, so the
/// next request does not wait for the disk. Tasks run in the order they came.
struct Writer {
    tasks: Option<Sender<Task>>,
    /// Every page that waits holds a clone.
    waiting: Arc<()>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Writer {
    /// A server that stops finishes what it has begun to save.
    fn drop(&mut self) {
        self.tasks = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Clone)]
pub(crate) struct Archive {
    store: Arc<Store>,
    writer: Rc<Writer>,
}

impl Archive {
    pub(crate) fn open(root: &Path, budget: u64) -> Result<Self> {
        let store = Arc::new(Store::open(root, budget)?);
        let (tasks, queue) = channel::<Task>();
        let thread = std::thread::Builder::new()
            .name("qwen4-archive".into())
            .spawn(move || queue.into_iter().for_each(|task| task()))?;
        let writer = Writer {
            tasks: Some(tasks),
            waiting: Arc::default(),
            thread: Some(thread),
        };
        Ok(Self {
            store,
            writer: Rc::new(writer),
        })
    }

    /// The token rows of every saved conversation of `plan`, the oldest first.
    pub(crate) fn conversations(&self, plan: &Plan, mut each: impl FnMut(&[Token])) -> Result<()> {
        let mut roots = self.store.roots()?;
        roots.retain(|root| root.index.plan == plan.fingerprint());
        roots.sort_by_key(|root| root.modified);
        for root in &mut roots {
            let rows = self.store.ledger(root).and_then(|rows| {
                let ids = image::prefixes(&rows, root.index.cuts)?;
                ensure!(ids == root.index.ids, "wrong Qwen4 archive prefix");
                rows.chunks_exact(Token::BYTES).map(Token::parse).collect::<Result<Vec<_>>>()
            });
            match rows {
                Ok(rows) => each(&rows),
                Err(error) => tracing::warn!("a saved Qwen4 conversation is damaged: {error:#}"),
            }
        }
        Ok(())
    }

    pub(crate) fn journal(&self) -> Journal {
        let pages = self.store.pages();
        let failed = Arc::<AtomicBool>::default();
        Journal {
            failed: failed.clone(),
            lineage: Arc::new(Mutex::new(Lineage {
                store: self.store.clone(),
                slot: None,
                pages,
                ahead: 0,
                failed,
            })),
            archive: self.clone(),
            sent: 0,
            saved: None,
            limit: 0,
        }
    }
}

/// What the writer knows of the conversation in one slot.
struct Lineage {
    store: Arc<Store>,
    slot: Option<usize>,
    /// Pages of this conversation on disk, whether a root names them yet.
    pages: Arc<Mutex<Vec<Hash>>>,
    /// Disk space promised to pages that are still to come.
    ahead: u64,
    /// Nothing more is written until the next request.
    failed: Arc<AtomicBool>,
}

/// The worker's side of a lineage. It copies and never waits for the disk,
/// except to read a conversation back.
pub(crate) struct Journal {
    archive: Archive,
    lineage: Arc<Mutex<Lineage>>,
    failed: Arc<AtomicBool>,
    /// Pages handed to the writer.
    sent: usize,
    /// Where the writer tells how many pages are on disk before this request.
    saved: Option<Receiver<usize>>,
    /// Pages that `reserve` asked room for.
    limit: usize,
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
        Part::tail(plan, self.cuts[0]).bytes(plan)
            + self.cuts[1..]
                .iter()
                .map(|&n| image::undo_bytes(plan, n))
                .sum::<usize>()
    }
}

impl Lineage {
    fn reset(&mut self) {
        self.promise(0);
        if let Some(slot) = self.slot.take() {
            self.store.release(slot);
        }
        lock(&self.pages).clear();
    }

    fn promise(&mut self, bytes: u64) {
        self.store.promise(self.ahead, bytes);
        self.ahead = bytes;
    }

    /// Take back the place on disk that this conversation had before it left
    /// its slot: the one whose last prompt is at the beginning of `known`.
    fn reclaim(&mut self, plan: Hash, known: &[u8]) -> Result<()> {
        let ours = |n: usize, id: Hash| {
            let rows = known.get(..n * Token::BYTES).filter(|rows| !rows.is_empty());
            rows.is_some_and(|rows| <Hash>::from(Sha256::digest(rows)) == id)
        };
        let mut best: Option<(usize, usize, Vec<Hash>)> = None;
        for root in self.store.roots()? {
            let Index { cuts, ids, .. } = root.index;
            if root.index.plan != plan {
                continue;
            }
            // The end first: it is the longest.
            let rows = [0, CUTS - 1].into_iter().find(|&i| ours(cuts[i], ids[i]));
            let rows = rows.map(|i| cuts[i]);
            if rows > best.as_ref().map(|&(n, ..)| n) && self.store.is_free(root.slot) {
                best = rows.map(|n| (n, root.slot, root.index.pages));
            }
        }
        if let Some((rows, slot, mut pages)) = best {
            if self.store.try_hold(slot) {
                self.slot = Some(slot);
                pages.truncate(rows / PAGE);
                let mut have = lock(&self.pages);
                if pages.len() > have.len() {
                    *have = pages;
                }
            }
        }
        Ok(())
    }

    /// Make room for the pages up to `full` and for `more` bytes.
    fn reserve(&mut self, full: usize, page: usize, more: usize) -> Result<()> {
        self.promise(0);
        let extra = full.saturating_sub(lock(&self.pages).len());
        let bytes = (extra * page + more) as u64;
        if bytes > 0 {
            self.store.admit(self.store.roots()?, self.slot, bytes)?;
            self.promise(bytes);
        }
        Ok(())
    }

    fn page(&mut self, i: usize, data: &[u8]) -> Result<()> {
        let have = lock(&self.pages).len();
        // Sent again after a failure that came to nothing.
        if i < have {
            return Ok(());
        }
        ensure!(i == have, "stale Qwen4 disk lineage");
        let hash = self.store.page(data)?;
        lock(&self.pages).push(hash);
        self.promise(self.ahead.saturating_sub(data.len() as u64));
        Ok(())
    }

    fn publish(&mut self, mut index: Index, parts: &[Arc<Vec<u8>>]) -> Result<()> {
        self.promise(0);
        index.pages.clone_from(&lock(&self.pages));
        ensure!(
            index.pages.len() == index.cuts[0] / PAGE,
            "stale Qwen4 disk lineage"
        );
        let slot = match self.slot {
            Some(i) => i,
            None => self.store.available(&self.store.roots()?)?,
        };
        self.store.publish(slot, &mut index, parts)?;
        WARNING.saved();
        // Only claim a fresh root after success, so a refused first save
        // cannot pin an unrelated conversation.
        if self.slot.is_none() {
            ensure!(self.store.try_hold(slot), "Qwen4 archive root taken");
            self.slot = Some(slot);
        }
        Ok(())
    }
}

impl Journal {
    fn task(&self, run: impl FnOnce(&mut Lineage) + Send + 'static) -> Task {
        let lineage = self.lineage.clone();
        Box::new(move || run(&mut lock(&lineage)))
    }

    /// Does nothing more for this conversation after a failure.
    fn attempt(&self, run: impl FnOnce(&mut Lineage) -> Result<()> + Send + 'static) -> Task {
        self.task(move |lineage| {
            if lineage.failed.load(Relaxed) {
                return;
            }
            if let Err(error) = run(lineage) {
                WARNING.failed(&format_args!("{error:#}"));
                lineage.promise(0);
                lineage.failed.store(true, Relaxed);
            }
        })
    }

    fn send(&self, task: Task) {
        if let Some(tasks) = &self.archive.writer.tasks {
            if tasks.send(task).is_err() {
                tracing::warn!("the Qwen4 archive has stopped");
            }
        }
    }

    pub(crate) fn reset(&mut self) {
        (self.sent, self.limit) = (0, 0);
        self.saved = None;
        self.send(self.task(Lineage::reset));
    }

    pub(crate) fn retain(&mut self, n: usize) {
        self.sent = self.sent.min(n / PAGE);
        self.saved = None;
        self.send(self.task(move |lineage| lock(&lineage.pages).truncate(n / PAGE)));
    }

    /// Rows of `want` to take from a saved conversation when `least` are at hand.
    pub(crate) fn longest(
        &self,
        plan: &Plan,
        capacity: usize,
        want: &[u8],
        least: usize,
    ) -> Result<Option<usize>> {
        let roots = self.archive.store.roots()?;
        let rows = |r: &store::Root| r.index.matching(plan, capacity, want, least);
        Ok(roots.iter().filter_map(rows).max())
    }

    /// This conversation parts from the saved one, which stays as it is. They
    /// share the pages of the first `n` rows.
    pub(crate) fn fork(&mut self, n: usize) {
        self.send(self.task(|lineage| {
            if let Some(slot) = lineage.slot.take() {
                lineage.store.release(slot);
            }
        }));
        self.retain(n);
    }

    /// Fill an empty cache with the saved conversation that `longest` found.
    pub(crate) fn restore(
        &mut self,
        cache: &mut Cache,
        device: &MlxDevice,
        context: usize,
        want: &[u8],
        least: usize,
    ) -> Result<Option<Vec<Mark>>> {
        self.reset();
        image::check_plan(&cache.plan)?;
        // After this the writer has nothing left to do.
        let (done, idle) = channel::<()>();
        self.send(Box::new(move || drop(done)));
        let _ = idle.recv();
        let store = &self.archive.store;
        let mut roots = store.roots()?;
        let best = roots
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                let rows = r.index.matching(&cache.plan, context, want, least)?;
                Some(((rows, r.modified), i))
            })
            .max();
        let Some((_, i)) = best else { return Ok(None) };
        let mut root = roots.swap_remove(i);
        let plan = cache.plan.clone();
        let rows = root.index.cuts[0];
        if rows > cache.capacity {
            cache.grow(device, rows.next_power_of_two().min(context), usize::MAX)?;
        }
        for (i, &hash) in root.index.pages.iter().enumerate() {
            let page = Part::page(&plan, i);
            store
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
        if store.try_hold(root.slot) {
            let mut lineage = lock(&self.lineage);
            lineage.slot = Some(root.slot);
            self.sent = root.index.pages.len();
            *lock(&lineage.pages) = root.index.pages;
        }
        Ok(Some(marks))
    }

    /// Make room for the prompt `want` before the rows after `cached` are read.
    pub(crate) fn reserve(&mut self, plan: &Plan, want: &[u8], cached: usize) -> Result<()> {
        image::check_plan(plan)?;
        // A new request tries again what failed before it.
        self.send(self.task(|lineage| lineage.failed.store(false, Relaxed)));
        self.limit = want.len() / Token::BYTES / PAGE;
        let (full, page) = (self.limit, Part::page(plan, 1).bytes(plan));
        let (plan, known) = (plan.fingerprint(), want[..cached * Token::BYTES].to_vec());
        let (tell, saved) = channel();
        self.saved = Some(saved);
        self.send(self.attempt(move |lineage| {
            if lineage.slot.is_none() {
                lineage.reclaim(plan, &known)?;
            }
            let _ = tell.send(lock(&lineage.pages).len());
            lineage.reserve(full, page, 0)
        }));
        Ok(())
    }

    fn page(&self, cache: &Cache, i: usize) -> Result<Task> {
        let data = Part::page(&cache.plan, i).copy(cache)?;
        let waiting = self.archive.writer.waiting.clone();
        Ok(self.attempt(move |lineage| {
            let _waiting = waiting;
            lineage.page(i, &data)
        }))
    }

    /// Go on from the pages that are on disk, once the writer has told. False
    /// before that, unless this may `wait`.
    fn sync(&mut self, wait: bool) -> bool {
        let Some(saved) = &self.saved else { return true };
        let told = match wait {
            true => saved.recv().map_err(|_| TryRecvError::Disconnected),
            false => saved.try_recv(),
        };
        match told {
            Ok(pages) => self.sent = pages,
            Err(TryRecvError::Empty) => return false,
            // The writer has given up on this conversation.
            Err(TryRecvError::Disconnected) => (),
        }
        self.saved = None;
        true
    }

    /// Hand over the pages a prompt has filled so far, as many as the disk
    /// keeps up with. A long prompt is so on disk when its turn ends.
    pub(crate) fn grow(&mut self, cache: &Cache) -> Result<()> {
        if !self.sync(false) {
            return Ok(());
        }
        let full = self.limit.min(cache.progress.target.physical / PAGE);
        while self.sent < full && !self.failed.load(Relaxed) && !self.busy() {
            self.send(self.page(cache, self.sent)?);
            self.sent += 1;
        }
        Ok(())
    }

    fn busy(&self) -> bool {
        Arc::strong_count(&self.archive.writer.waiting) > QUEUE
    }

    /// Memory for what the disk has not taken yet is limited. False when that
    /// much is waiting, unless this may `wait`.
    fn free(&self, wait: bool) -> bool {
        while wait && self.busy() {
            std::thread::sleep(Duration::from_millis(1));
        }
        !self.busy()
    }

    /// Save the rows added since the last time, the end and two marks. False
    /// when the disk is too far behind; the next call goes on from there. With
    /// `wait` it always finishes.
    pub(crate) fn save(
        &mut self,
        cache: &Cache,
        marks: [Option<&Mark>; 2],
        wait: bool,
    ) -> Result<bool> {
        let plan = &cache.plan;
        image::check_plan(plan)?;
        let n = cache.progress.target.physical;
        ensure!(
            n > 0 && cache.progress.target.valid == n,
            "invalid Qwen4 archive cursor"
        );
        if !self.sync(wait) || !self.free(wait) {
            return Ok(false);
        }
        if self.failed.load(Relaxed) {
            return Ok(true);
        }
        let [a, b] = marks.map(|m| m.map_or(0, Mark::rows));
        let cuts = [n, a, b];
        let index = Index {
            plan: plan.fingerprint(),
            cuts,
            ids: image::prefixes(image::ledger(cache)?, cuts)?,
            pages: Vec::new(),
            tail: [0; 32],
        };
        // The first page is the smallest one.
        let (full, page) = (n / PAGE, Part::page(plan, 1).bytes(plan));
        let more = Index::bytes(n) + index.tail_bytes(plan);
        self.send(self.attempt(move |lineage| lineage.reserve(full, page, more)));
        while self.sent < full {
            if !self.free(wait) {
                return Ok(false);
            }
            self.send(self.page(cache, self.sent)?);
            self.sent += 1;
        }
        if !self.free(wait) {
            return Ok(false);
        }
        let mut parts = vec![Arc::new(Part::tail(plan, n).copy(cache)?)];
        parts.extend(marks.into_iter().flatten().map(|m| m.bytes.clone()));
        let waiting = self.archive.writer.waiting.clone();
        self.send(self.attempt(move |lineage| {
            let _waiting = waiting;
            lineage.publish(index, &parts)
        }));
        Ok(true)
    }
}

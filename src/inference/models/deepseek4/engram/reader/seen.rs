//! The table file, and which of its pages this reader has already read. macOS
//! serves the small reads of one file one after another, however many threads
//! ask and even when the rows are in the file cache; a prompt needs more than
//! 100,000 rows. Rows on pages read before are copied from a map of the file
//! instead. New pages are still read: there a page fault is slower.
use super::*;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

const PAGE: u64 = 16384;
/// Pages looked at or loaded in one go: 64 MiB.
const STEP: usize = 4096;

pub(in crate::inference::models::deepseek4) struct Seen {
    file: File,
    map: memmap2::Mmap,
    /// The file offset where the map begins.
    start: u64,
    /// One bit per page that was read through the file cache.
    pages: Box<[AtomicU64]>,
    /// Reads go through the file cache; memory is not short.
    kept: AtomicBool,
    since: Instant,
    /// When a prompt or an answer read rows last, in ms after `since`.
    used: AtomicU64,
}

impl Seen {
    pub(super) fn new(file: File, table: Range<u64>, kept: bool) -> Result<Self> {
        let start = table.start / PAGE * PAGE;
        let len = table.end.min(file.metadata()?.len()).saturating_sub(start);
        // SAFETY: the file stays open, and a model file that is in use is not
        // written; the weights are mapped under the same rule.
        let map = unsafe {
            memmap2::MmapOptions::new()
                .offset(start)
                .len(len as usize)
                .map(&file)?
        };
        map.advise(memmap2::Advice::Random)?;
        let words = len.div_ceil(PAGE).div_ceil(64);
        Ok(Self {
            file,
            map,
            start,
            pages: (0..words).map(|_| AtomicU64::new(0)).collect(),
            kept: AtomicBool::new(kept),
            since: Instant::now(),
            used: AtomicU64::new(0),
        })
    }

    /// Pages that an earlier run left in the file cache count as read before.
    /// Asking for a whole table takes seconds, so it happens on the side.
    #[cfg(target_os = "macos")]
    pub(super) fn look(self: &Arc<Self>) -> Result<()> {
        let seen = Arc::downgrade(self);
        thread::Builder::new().spawn(move || {
            // The model may be unloaded meanwhile.
            for first in (0..).step_by(STEP) {
                let Some(seen) = seen.upgrade() else { return };
                if first * PAGE as usize >= seen.map.len() || !seen.kept.load(Ordering::Relaxed) {
                    return;
                }
                let Some(found) = seen.resident(first) else {
                    return;
                };
                seen.mark(first, &found);
            }
        })?;
        Ok(())
    }

    /// Load the beginning of the table into the file cache, as far as memory
    /// has ample room for it, so that new text does not wait for storage: that
    /// serves about 170,000 rows per second, fewer than a prompt can use. The
    /// first of the two tables comes first, the one that the GPU waits for.
    /// macOS takes the pages back when a program needs the memory.
    #[cfg(target_os = "macos")]
    pub(super) fn fill(self: &Arc<Self>) -> Result<()> {
        let room = crate::core::hardware::file_cache_room() as usize;
        let seen = Arc::downgrade(self);
        thread::Builder::new().spawn(move || {
            const PART: usize = 8 << 20;
            let page = PAGE as usize;
            let mut part = vec![0; PART];
            for first in (0..).step_by(STEP) {
                let Some(seen) = seen.upgrade() else { return };
                let from = first * page;
                let end = (from + STEP * page).min(seen.map.len());
                if from >= end || end > room || !seen.kept.load(Ordering::Relaxed) {
                    tracing::debug!(bytes = from, "Engram table kept in memory");
                    return;
                }
                let Some(mut found) = seen.resident(first) else {
                    return;
                };
                if found.iter().any(|found| found & 1 == 0) {
                    if crate::core::hardware::memory_is_short() {
                        return;
                    }
                    for at in (from..end).step_by(PART) {
                        // An answer reads rows for every token. Never slow it.
                        while seen.now() < seen.used.load(Ordering::Relaxed) + 200 {
                            thread::sleep(Duration::from_millis(50));
                        }
                        let part = &mut part[..PART.min(end - at)];
                        if seen
                            .file
                            .read_exact_at(part, seen.start + at as u64)
                            .is_err()
                        {
                            return;
                        }
                    }
                    found.fill(1);
                }
                seen.mark(first, &found);
            }
        })?;
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn fill(self: &Arc<Self>) -> Result<()> {
        Ok(())
    }

    /// Which of the pages from `first` on are in memory, up to `STEP`.
    #[cfg(target_os = "macos")]
    fn resident(&self, first: usize) -> Option<Vec<u8>> {
        let from = first * PAGE as usize;
        let len = self.map.len().checked_sub(from)?.min(STEP * PAGE as usize);
        let mut found = vec![0u8; len.div_ceil(PAGE as usize)];
        // SAFETY: the range lies in the map, and `found` has one byte for
        // each of its pages.
        let result = unsafe {
            libc::mincore(
                self.map.as_ptr().add(from).cast(),
                len,
                found.as_mut_ptr().cast(),
            )
        };
        (result == 0).then_some(found)
    }

    #[cfg(target_os = "macos")]
    fn mark(&self, first: usize, found: &[u8]) {
        for (i, bits) in found.chunks(64).enumerate() {
            let mut word = 0;
            for (bit, _) in bits
                .iter()
                .enumerate()
                .filter(|(_, found)| **found & 1 != 0)
            {
                word |= 1u64 << bit;
                // The first touch costs a page fault. Not in a prompt.
                std::hint::black_box(self.map[(first + i * 64 + bit) * PAGE as usize]);
            }
            self.pages[first / 64 + i].fetch_or(word, Ordering::Relaxed);
        }
    }

    /// Rows are read for a prompt or an answer.
    pub(super) fn used(&self) {
        self.used.store(self.now(), Ordering::Relaxed);
    }

    fn now(&self) -> u64 {
        self.since.elapsed().as_millis() as u64
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn look(self: &Arc<Self>) -> Result<()> {
        Ok(())
    }

    /// Asked again for every prompt. Pages may leave memory while it is short.
    pub(super) fn apply(&self, policy: EngramIoPolicy) -> Result<()> {
        let kept = apply_policy(&self.file, policy)?;
        if self.kept.swap(kept, Ordering::Relaxed) && !kept {
            for word in &self.pages {
                word.store(0, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// `read` copies these bytes from memory.
    pub(super) fn holds(&self, bytes: Range<u64>) -> bool {
        let pages = bytes.start.wrapping_sub(self.start) / PAGE
            ..=(bytes.end - 1).wrapping_sub(self.start) / PAGE;
        self.kept.load(Ordering::Relaxed)
            && pages.into_iter().all(|page| {
                let word = self.pages.get(page as usize / 64);
                word.is_some_and(|w| w.load(Ordering::Relaxed) >> (page % 64) & 1 != 0)
            })
    }

    pub(super) fn read(&self, bytes: &mut [u8], offset: u64) -> io::Result<()> {
        let from = offset.wrapping_sub(self.start) as usize;
        let mapped = from
            .checked_add(bytes.len())
            .and_then(|end| self.map.get(from..end));
        let Some(mapped) = mapped.filter(|m| !m.is_empty() && self.kept.load(Ordering::Relaxed))
        else {
            return self.file.read_exact_at(bytes, offset);
        };
        let pages = from / PAGE as usize..=(from + bytes.len() - 1) / PAGE as usize;
        let bit = |page: usize| (&self.pages[page / 64], 1u64 << (page % 64));
        if pages.clone().all(|page| {
            let (word, mask) = bit(page);
            word.load(Ordering::Relaxed) & mask != 0
        }) {
            bytes.copy_from_slice(mapped);
            return Ok(());
        }
        self.file.read_exact_at(bytes, offset)?;
        for page in pages {
            let (word, mask) = bit(page);
            word.fetch_or(mask, Ordering::Relaxed);
        }
        Ok(())
    }
}

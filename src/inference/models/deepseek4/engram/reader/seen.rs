//! The table file, and which of its pages this reader has already read. macOS
//! serves the small reads of one file one after another, however many threads
//! ask and even when the rows are in the file cache; a prompt needs more than
//! 100,000 rows. Rows on pages read before are copied from a map of the file
//! instead. New pages are still read: there a page fault is slower.
use super::*;
use std::sync::atomic::AtomicU64;
use std::sync::OnceLock;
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
    /// One bit per page that was read through the map. The first such read of
    /// a page is a page fault, also when the page is in memory.
    touched: Box<[AtomicU64]>,
    /// Set if memory has no room for both tables: where the second begins, and
    /// the same file, opened to read without leaving pages in the file cache.
    /// macOS drops the oldest pages first. In a long prompt the rows of the
    /// second table, most of them needed once, would drive out the first
    /// table, and then every written token waits for storage.
    second: OnceLock<(u64, File)>,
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
        let none = || (0..words).map(|_| AtomicU64::new(0)).collect();
        Ok(Self {
            file,
            map,
            start,
            pages: none(),
            touched: none(),
            second: OnceLock::new(),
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
    pub(super) fn fill(self: &Arc<Self>, second: u64) -> Result<()> {
        let room = crate::core::hardware::file_cache_room() as usize;
        let first = second.saturating_sub(self.start) as usize;
        // Without room for the first table alone, neither is preferred.
        let split = (first..self.map.len()).contains(&room);
        let until = if split { first } else { self.map.len() };
        let seen = Arc::downgrade(self);
        thread::Builder::new().spawn(move || {
            const PART: usize = 8 << 20;
            let page = PAGE as usize;
            let mut part = vec![0; PART];
            // Give back what earlier runs left of the second table.
            if split {
                let Some(seen) = seen.upgrade() else { return };
                if !seen.kept.load(Ordering::Relaxed) {
                    return;
                }
                match uncached(&seen.file) {
                    Ok(file) => drop(seen.second.set((second, file))),
                    Err(error) => {
                        tracing::warn!(%error, "Engram table stays on storage");
                        return;
                    }
                }
            }
            for from in (until..).step_by(STEP * page).take_while(|_| split) {
                let Some(seen) = seen.upgrade() else { return };
                if !seen.kept.load(Ordering::Relaxed) || !seen.drop_cached(from) {
                    break;
                }
            }
            for first in (0..).step_by(STEP) {
                let Some(seen) = seen.upgrade() else { return };
                let from = first * page;
                let end = (from + STEP * page).min(until);
                if from >= end || end > room || !seen.kept.load(Ordering::Relaxed) {
                    tracing::debug!(bytes = from, "Engram table kept in memory");
                    return;
                }
                let Some(mut found) = seen.resident(first) else {
                    return;
                };
                found.truncate((end - from).div_ceil(page));
                // Pages in memory are read again: that makes them the newest.
                if split || found.iter().any(|found| found & 1 == 0) {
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
    pub(super) fn fill(self: &Arc<Self>, _second: u64) -> Result<()> {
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
        // A touch would bring dropped pages of the second table back.
        let passing = |page: usize| {
            let second = self.second.get().map_or(u64::MAX, |second| second.0);
            self.start + (page as u64 + 1) * PAGE > second
        };
        for (i, bits) in found.chunks(64).enumerate() {
            if passing(first + i * 64 + bits.len() - 1) {
                return;
            }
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
            self.touched[first / 64 + i].fetch_or(word, Ordering::Relaxed);
        }
    }

    /// Take `STEP` pages from byte `from` on out of the file cache. False at
    /// the end of the table.
    #[cfg(target_os = "macos")]
    fn drop_cached(&self, from: usize) -> bool {
        let from = from.next_multiple_of(PAGE as usize);
        let Some(len) = self.map.len().checked_sub(from).filter(|len| *len > 0) else {
            return false;
        };
        // SAFETY: the range lies in the map. Its pages are clean: the map and
        // the file are read-only, so this loses no data.
        let at = unsafe { self.map.as_ptr().add(from) }.cast_mut().cast();
        unsafe { libc::msync(at, len.min(STEP * PAGE as usize), libc::MS_INVALIDATE) == 0 }
    }

    /// The row lies in the table that does not stay in memory.
    fn passing(&self, offset: u64) -> Option<&File> {
        let (second, file) = self.second.get()?;
        (offset >= *second).then_some(file)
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
            for word in self.pages.iter().chain(&self.touched) {
                word.store(0, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// `read` copies these bytes from memory, as a rule without a page fault,
    /// so that the thread that writes the answer may do it. (macOS may have
    /// taken a page back since; then the copy waits for storage.)
    pub(super) fn holds(&self, bytes: Range<u64>) -> bool {
        let pages = bytes.start.wrapping_sub(self.start) / PAGE
            ..=(bytes.end - 1).wrapping_sub(self.start) / PAGE;
        self.kept.load(Ordering::Relaxed)
            && self.passing(bytes.start).is_none()
            && pages.into_iter().all(|page| {
                [&self.pages, &self.touched].iter().all(|bits| {
                    let word = bits.get(page as usize / 64);
                    word.is_some_and(|w| w.load(Ordering::Relaxed) >> (page % 64) & 1 != 0)
                })
            })
    }

    pub(super) fn read(&self, bytes: &mut [u8], offset: u64) -> io::Result<()> {
        if let Some(file) = self.passing(offset) {
            return file.read_exact_at(bytes, offset);
        }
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
            for page in pages {
                let (word, mask) = (&self.touched[page / 64], 1u64 << (page % 64));
                if word.load(Ordering::Relaxed) & mask == 0 {
                    word.fetch_or(mask, Ordering::Relaxed);
                }
            }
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

/// The same file once more, for reads that leave nothing in the file cache. A
/// cloned descriptor would share that setting with the first.
#[cfg(target_os = "macos")]
fn uncached(file: &File) -> io::Result<File> {
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let mut path = [0u8; libc::PATH_MAX as usize];
    // SAFETY: F_GETPATH writes at most PATH_MAX bytes, with a final zero.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETPATH, path.as_mut_ptr()) } == -1 {
        return Err(io::Error::last_os_error());
    }
    let len = path.iter().position(|b| *b == 0).unwrap_or(path.len());
    // Never waits, whatever now has this name; the comparison below decides.
    let again = File::options()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(std::ffi::OsStr::from_bytes(&path[..len]))?;
    let (a, b) = (file.metadata()?, again.metadata()?);
    if (a.dev(), a.ino()) != (b.dev(), b.ino()) {
        return Err(io::Error::other(
            "the model file was replaced while loading",
        ));
    }
    // SAFETY: a plain flag of a descriptor that this function owns.
    if unsafe { libc::fcntl(again.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(again)
}

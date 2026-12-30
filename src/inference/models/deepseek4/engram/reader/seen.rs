//! The table file, and which of its pages this reader has already read. macOS
//! serves the small reads of one file one after another, however many threads
//! ask and even when the rows are in the file cache; a prompt needs more than
//! 100,000 rows. Rows on pages read before are copied from a map of the file
//! instead. New pages are still read: there a page fault is slower.
use super::*;
use std::sync::atomic::AtomicU64;

const PAGE: u64 = 16384;

pub(in crate::inference::models::deepseek4) struct Seen {
    file: File,
    map: memmap2::Mmap,
    /// The file offset where the map begins.
    start: u64,
    /// One bit per page that was read through the file cache.
    pages: Box<[AtomicU64]>,
    /// Reads go through the file cache; memory is not short.
    kept: AtomicBool,
}

impl Seen {
    pub(super) fn new(file: File, table: Range<u64>, kept: bool) -> Result<Self> {
        let start = table.start / PAGE * PAGE;
        let len = table.end.min(file.metadata()?.len()).saturating_sub(start);
        // SAFETY: the file stays open, and a model file that is in use is not
        // written; the weights are mapped under the same rule.
        let map = unsafe {
            memmap2::MmapOptions::new().offset(start).len(len as usize).map(&file)?
        };
        map.advise(memmap2::Advice::Random)?;
        let words = len.div_ceil(PAGE).div_ceil(64);
        Ok(Self {
            file,
            map,
            start,
            pages: (0..words).map(|_| AtomicU64::new(0)).collect(),
            kept: AtomicBool::new(kept),
        })
    }

    /// Pages that an earlier run left in the file cache count as read before.
    /// Asking for a whole table takes seconds, so it happens on the side.
    #[cfg(target_os = "macos")]
    pub(super) fn look(self: &Arc<Self>) -> Result<()> {
        const STEP: usize = 4096;
        let seen = Arc::downgrade(self);
        thread::Builder::new().spawn(move || {
            let mut found = [0u8; STEP];
            let page = PAGE as usize;
            for first in (0..).step_by(STEP) {
                // The model may be unloaded meanwhile.
                let Some(seen) = seen.upgrade() else { return };
                let left = seen.map.len().saturating_sub(first * page);
                if left == 0 || !seen.kept.load(Ordering::Relaxed) {
                    return;
                }
                let len = left.min(STEP * page);
                // SAFETY: the range lies in the map, and `found` has one byte
                // for each of its pages.
                let failed = unsafe {
                    let from = seen.map.as_ptr().add(first * page);
                    libc::mincore(from.cast(), len, found.as_mut_ptr().cast())
                } != 0;
                if failed {
                    return;
                }
                for (i, bits) in found[..len.div_ceil(page)].chunks(64).enumerate() {
                    let mut word = 0;
                    for (bit, _) in bits.iter().enumerate().filter(|(_, found)| **found & 1 != 0) {
                        word |= 1u64 << bit;
                        // The first touch costs a page fault. Not in a prompt.
                        std::hint::black_box(seen.map[(first + i * 64 + bit) * page]);
                    }
                    seen.pages[first / 64 + i].fetch_or(word, Ordering::Relaxed);
                }
            }
        })?;
        Ok(())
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

    pub(super) fn read(&self, bytes: &mut [u8], offset: u64) -> io::Result<()> {
        let from = offset.wrapping_sub(self.start) as usize;
        let mapped = from.checked_add(bytes.len()).and_then(|end| self.map.get(from..end));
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

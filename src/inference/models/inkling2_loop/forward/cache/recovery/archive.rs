//! Synchronous conversation images, not layer blocks (the deepseek4_anchor
//! persistence model). One writer, up to the four reclaimed entries of a
//! single slot. Count even the old destination and private pending file at
//! write peak. Neither a request nor the cache directory supplies the MAC key.
use super::*;
use crate::core::bounded_file::StableDirectory;
use rustix::fs::{openat, renameat, unlinkat, AtFlags, Mode, OFlags};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
    time::SystemTime,
};

const FILES: [&str; 4] = ["0.k1", "1.k1", "2.k1", "3.k1"];
const PENDING: &str = ".pending";
const MAGIC: &[u8; 8] = b"INKK1\0\x01\0";
const TAG: usize = 32;
const CHUNK: usize = 1 << 20;

/// RFC 2104 with a fixed-size independent 256-bit key, not a public hash of
/// the weights or of the file. The key never appears in a filename or receipt.
struct Mac {
    inner: Sha256,
    outer: Sha256,
}

impl Mac {
    fn new(key: &Hash) -> Self {
        let pad = |byte| {
            let mut block = [byte; 64];
            for (b, k) in block.iter_mut().zip(key) {
                *b ^= k;
            }
            Sha256::new().chain_update(block)
        };
        Self {
            inner: pad(0x36),
            outer: pad(0x5c),
        }
    }

    fn tag(self) -> Hash {
        self.outer
            .chain_update(self.inner.finalize())
            .finalize()
            .into()
    }

    fn write(&mut self, file: &mut File, bytes: &[u8]) -> Result<()> {
        for part in bytes.chunks(CHUNK) {
            self.inner.update(part);
            file.write_all(part)?;
        }
        Ok(())
    }

    fn read(&mut self, file: &mut File, bytes: &mut [u8]) -> Result<()> {
        for part in bytes.chunks_mut(CHUNK) {
            file.read_exact(part)?;
            self.inner.update(&*part);
        }
        Ok(())
    }

    fn expect(&mut self, file: &mut File, expected: &[u8]) -> Result<()> {
        let mut buf = [0; 4096];
        for part in expected.chunks(buf.len()) {
            self.read(file, &mut buf[..part.len()])?;
            ensure!(
                &buf[..part.len()] == part,
                "Inkling image identity or IDs differ"
            );
        }
        Ok(())
    }
}

struct Directory {
    root: File,
    budget: u64,
    key: Hash,
}

/// Clone handles to share one byte/count budget across a serial worker's lanes.
#[derive(Clone)]
pub struct Archive(Rc<Directory>);

struct Entry {
    name: &'static str,
    file: File,
    bytes: u64,
    modified: SystemTime,
}

fn uncached(_file: &File) -> Result<()> {
    // Streaming a second file-sized page cache would evade G2 admission.
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: F_NOCACHE takes an int and a live descriptor, not a pointer.
        if unsafe { libc::fcntl(_file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    Ok(())
}

impl Directory {
    fn entries(&self) -> Result<Vec<Entry>> {
        let mut entries = Vec::with_capacity(FILES.len());
        for name in FILES {
            let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC;
            let file = match openat(&self.root, name, flags, Mode::empty()) {
                Ok(fd) => File::from(fd),
                Err(rustix::io::Errno::NOENT) => continue,
                Err(err) => return Err(err.into()),
            };
            let meta = file.metadata()?;
            ensure!(meta.is_file(), "non-regular Inkling image");
            uncached(&file)?;
            entries.push(Entry {
                name,
                file,
                bytes: meta.len(),
                modified: meta.modified()?,
            });
        }
        Ok(entries)
    }

    fn clear_pending(&self) -> Result<()> {
        match unlinkat(&self.root, PENDING, AtFlags::empty()) {
            Ok(()) | Err(rustix::io::Errno::NOENT) => Ok(()),
            Err(err) => Err(err.into()),
        }
    }

    fn publish(
        &self,
        bytes: u64,
        same_prefix: impl Fn(&File) -> bool,
        emit: impl FnOnce(&mut File) -> Result<()>,
    ) -> Result<bool> {
        let entries = self.entries()?;
        let Some(peak) = entries
            .iter()
            .try_fold(bytes, |n, e| n.checked_add(e.bytes))
        else {
            return Ok(false);
        };
        if peak > self.budget {
            return Ok(false);
        }
        // Replaying the same prompt after reload must not evict an ancestor
        // to create a duplicate. This hint selects the file to REPLACE only;
        // it never permits reuse without writing or authenticating the body.
        let destination = entries
            .iter()
            .find(|e| e.bytes == bytes && same_prefix(&e.file))
            .map(|e| e.name)
            .or_else(|| {
                FILES
                    .into_iter()
                    .find(|&name| entries.iter().all(|e| e.name != name))
            })
            .or_else(|| entries.iter().min_by_key(|e| e.modified).map(|e| e.name))
            .context("missing Inkling spill destination")?;
        drop(entries);
        self.clear_pending()?;
        let flags =
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let mut file = File::from(openat(&self.root, PENDING, flags, Mode::RUSR | Mode::WUSR)?);
        let result = (|| {
            uncached(&file)?;
            emit(&mut file)?;
            ensure!(
                file.metadata()?.len() == bytes,
                "short Inkling persistence write"
            );
            file.sync_all()?;
            renameat(&self.root, PENDING, &self.root, destination)?;
            self.root.sync_all()?;
            Ok(true)
        })();
        if result.is_err() {
            self.clear_pending()?;
        }
        result
    }
}

/// Header and ledger are regenerated by the consumer. The only parsed field
/// is a bounded candidate length. The tag covers that length, every control,
/// every original ID, the independently computed chain key, 48*6 planes and
/// the last-logit journal. No image chooses a shape, dtype or allocation.
struct Frame<'a> {
    identity: &'a [u8],
    session: Hash,
    prefix: Hash,
    ids: &'a [u32],
    layout: Layout,
}

impl<'a> Frame<'a> {
    fn new(t: &Target<'_>, identity: &'a [u8], session: Hash, ids: &'a [u32]) -> Result<Self> {
        let layout = Layout::at(t, ids.len())?;
        Ok(Self {
            identity,
            session,
            prefix: key(t, ids),
            ids,
            layout,
        })
    }

    fn bytes(&self) -> Result<u64> {
        [
            MAGIC.len(),
            8,
            self.identity.len(),
            2 * TAG,
            size_of_val(self.ids),
            self.layout.bytes,
            self.layout.journal,
            TAG,
        ]
        .into_iter()
        .try_fold(0u64, |a, b| {
            a.checked_add(b as u64)
                .context("Inkling disk extent overflow")
        })
    }

    fn same_prefix(&self, file: &File) -> bool {
        use std::os::unix::fs::FileExt;
        let mut pair = [0; 2 * TAG];
        file.read_exact_at(&mut pair, (16 + self.identity.len()) as u64)
            .is_ok()
            && pair[..TAG] == self.session
            && pair[TAG..] == self.prefix
    }

    fn emit(&self, key: &Hash, file: &mut File, views: &[&[u16]]) -> Result<()> {
        let mut mac = Mac::new(key);
        mac.write(file, MAGIC)?;
        mac.write(file, &(self.ids.len() as u64).to_le_bytes())?;
        mac.write(file, self.identity)?;
        mac.write(file, &self.session)?;
        mac.write(file, &self.prefix)?;
        mac.write(file, bytemuck::cast_slice(self.ids))?;
        for view in views {
            mac.write(file, bytemuck::cast_slice(*view))?;
        }
        file.write_all(&mac.tag())?;
        Ok(())
    }

    fn load(
        &self,
        key: &Hash,
        file: &mut File,
        t: &mut Target<'_>,
        quota: usize,
    ) -> Result<Option<image::Storage>> {
        let mut mac = Mac::new(key);
        mac.inner.update(MAGIC);
        mac.inner.update((self.ids.len() as u64).to_le_bytes());
        mac.expect(file, self.identity)?;
        mac.expect(file, &self.session)?;
        mac.expect(file, &self.prefix)?;
        mac.expect(file, bytemuck::cast_slice(self.ids))?;
        let Some(mut image) = self.layout.stage(t, quota)? else {
            return Ok(None);
        };
        mac.read(file, &mut image.data)?;
        // G2's inactive rollback root has no readers at this settled boundary.
        // Verify before swapping it with the *valid* predecessor journal.
        t.state.staging.resize(self.layout.journal / 2, 0);
        mac.read(file, bytemuck::cast_slice_mut(&mut t.state.staging))?;
        let mut tag = [0; TAG];
        file.read_exact(&mut tag)?;
        ensure!(
            Sha256::digest(tag) == Sha256::digest(mac.tag()) && file.read(&mut [0])? == 0,
            "Inkling image authentication failed"
        );
        Ok(Some(image))
    }
}

impl Archive {
    /// The operator owns the cache root and supplies an independent random
    /// key from outside it. Reopen with that same key after restart.
    pub fn open(root: &Path, budget: u64, key: [u8; 32]) -> Result<Self> {
        ensure!(key != [0; 32], "missing Inkling recovery key");
        let path = root.join("inkling2-loop-g3-v1");
        if let Ok(meta) = path.symlink_metadata() {
            ensure!(meta.is_dir(), "invalid Inkling spill directory");
        }
        let dir = StableDirectory::create_and_open(&path)?;
        let root = dir.try_clone()?;
        root.try_lock().context("Inkling archive already in use")?;
        let disk = Directory { root, budget, key };
        disk.clear_pending()?;
        Ok(Self(Rc::new(disk)))
    }

    pub(super) fn save(
        &self,
        t: &Target<'_>,
        identity: &[u8],
        session: Hash,
        ids: &[u32],
        anchor: Option<&Anchor>,
    ) -> Result<bool> {
        let frame = Frame::new(t, identity, session, ids)?;
        let views = if let Some(anchor) = anchor {
            anchor.spill(t, ids)?
        } else {
            ensure!(
                t.position() == ids.len()
                    && t.prefix_key() == frame.prefix
                    && t.state.previous.is_some()
                    && t.state.undo.len() * 2 == frame.layout.journal,
                "stale Inkling live spill"
            );
            let mut views = frame.layout.planes(t)?;
            views.push(&t.state.undo);
            views
        };
        self.0.publish(
            frame.bytes()?,
            |file| frame.same_prefix(file),
            |file| frame.emit(&self.0.key, file, &views),
        )
    }

    /// I/O and incompatible or unauthenticated candidates are optional cache
    /// misses. Applying a validated image is a separate, fallible graph step;
    /// its errors must reach the worker, never be turned into a cache miss.
    pub(super) fn find(
        &self,
        t: &mut Target<'_>,
        identity: &[u8],
        session: Hash,
        ids: &[u32],
        quota: usize,
        minimum: usize,
    ) -> Result<Option<(Layout, image::Storage)>> {
        let mut candidates = Vec::new();
        let entries = self.0.entries()?;
        if entries
            .iter()
            .try_fold(self.0.budget, |n, e| n.checked_sub(e.bytes))
            .is_none()
        {
            return Ok(None);
        }
        for mut entry in entries {
            let mut header = [0; 16];
            if entry.file.read_exact(&mut header).is_err() || header[..8] != *MAGIC {
                continue;
            }
            let n = u64::from_le_bytes(header[8..].try_into()?) as usize;
            if n <= ids.len() && n.min(ids.len().saturating_sub(1)) > minimum {
                candidates.push((n, entry));
            }
        }
        candidates.sort_unstable_by_key(|(n, entry)| (*n, entry.modified));
        for (n, mut entry) in candidates.into_iter().rev() {
            let frame = Frame::new(t, identity, session, &ids[..n])?;
            if entry.bytes != frame.bytes()? {
                continue;
            }
            match frame.load(&self.0.key, &mut entry.file, t, quota) {
                Ok(Some(image)) => return Ok(Some((frame.layout, image))),
                Ok(None) => continue,
                Err(err) => tracing::debug!(%err, "rejected Inkling recovery image"),
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
pub(super) fn resign_fixture(bytes: &mut [u8], key: &Hash) {
    let (content, tag) = bytes.split_at_mut(bytes.len() - TAG);
    let mut mac = Mac::new(key);
    mac.inner.update(content);
    tag.copy_from_slice(&mac.tag());
}

#[cfg(test)]
mod tests;

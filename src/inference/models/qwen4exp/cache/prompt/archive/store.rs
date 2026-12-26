//! One worker and up to 32 independently replaceable roots, one conversation
//! each. Immutable pages are named by their digest.
use super::{
    image::{CUTS, PAGE},
    lock,
};
use crate::{core::bounded_file::StableDirectory, inference::models::qwen4exp::cache::Token};
use anyhow::{ensure, Context, Result};
use rustix::fs::{openat, renameat, unlinkat, AtFlags, Dir, Mode, OFlags};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    os::unix::fs::PermissionsExt,
    path::Path,
    sync::{Arc, Mutex},
    time::SystemTime,
};

pub(super) type Hash = [u8; 32];
const MAGIC: &[u8; 8] = b"Q4PAGES2";
const ROOTS: usize = 32;
const PENDING: &str = ".pending";
const FIXED: usize = 8 + 32 + CUTS * (4 + 32) + 32;
const TAG: usize = 32;

pub(super) struct Index {
    pub plan: Hash,
    pub cuts: [usize; CUTS],
    pub ids: [Hash; CUTS],
    pub pages: Vec<Hash>,
    pub tail: Hash,
}

impl Index {
    pub fn bytes(rows: usize) -> usize {
        FIXED + rows / PAGE * 32 + TAG
    }

    fn write(&self, file: &mut File) -> Result<()> {
        let mut buf = Vec::with_capacity(Self::bytes(self.cuts[0]));
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&self.plan);
        for n in self.cuts {
            buf.extend_from_slice(&u32::try_from(n)?.to_le_bytes());
        }
        buf.extend_from_slice(bytemuck::cast_slice(&self.ids));
        buf.extend_from_slice(&self.tail);
        buf.extend_from_slice(bytemuck::cast_slice(&self.pages));
        ensure!(
            buf.len() + TAG == Self::bytes(self.cuts[0]),
            "wrong Qwen4 page count"
        );
        file.rewind()?;
        file.write_all(&buf)?;
        file.write_all(&Sha256::digest(&buf))?;
        Ok(())
    }

    fn read(file: &mut File) -> Result<Self> {
        let mut buf = vec![0; FIXED];
        file.read_exact(&mut buf)?;
        ensure!(&buf[..8] == MAGIC, "unknown Qwen4 archive");
        let plan = buf[8..40].try_into()?;
        let mut cuts = [0; CUTS];
        for (n, b) in cuts.iter_mut().zip(buf[40..].chunks_exact(4)) {
            *n = u32::from_le_bytes(b.try_into()?) as usize;
        }
        ensure!(
            (1..=1_048_576).contains(&cuts[0]) && cuts[1..].iter().all(|&n| n <= cuts[0]),
            "invalid Qwen4 archive lengths"
        );
        buf.resize(Self::bytes(cuts[0]) - TAG, 0);
        file.read_exact(&mut buf[FIXED..])?;
        let mut tag = [0; TAG];
        file.read_exact(&mut tag)?;
        ensure!(tag == <Hash>::from(Sha256::digest(&buf)), "damaged Qwen4 archive root");
        let ids = bytemuck::cast_slice::<u8, Hash>(&buf[40 + 4 * CUTS..FIXED - 32]).try_into()?;
        let tail = buf[FIXED - 32..FIXED].try_into()?;
        let pages = bytemuck::cast_slice(&buf[FIXED..]).to_vec();
        Ok(Self {
            plan,
            cuts,
            ids,
            pages,
            tail,
        })
    }
}

pub(super) struct Stream<'a> {
    file: &'a mut File,
    hash: Sha256,
}
impl<'a> Stream<'a> {
    fn new(file: &'a mut File) -> Self {
        Self {
            file,
            hash: Sha256::new(),
        }
    }
    fn finish(self) -> Hash {
        self.hash.finalize().into()
    }
}
impl Read for Stream<'_> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        let size = dst.len().min(1 << 20);
        let n = self.file.read(&mut dst[..size])?;
        self.hash.update(&dst[..n]);
        Ok(n)
    }
}
fn uncached(_file: &File) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: F_NOCACHE takes an integer and a live descriptor.
        if unsafe { libc::fcntl(_file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
            return Err(io::Error::last_os_error().into());
        }
    }
    Ok(())
}
fn root(slot: usize) -> String {
    format!("{slot}.root")
}
fn name(hash: &Hash) -> String {
    format!("{}.page", hex::encode(hash))
}

pub(super) struct Root {
    pub slot: usize,
    pub index: Index,
    pub modified: SystemTime,
    file: File,
}
impl Root {
    pub fn load(
        &mut self,
        bytes: usize,
        consume: impl FnOnce(&mut Stream<'_>) -> Result<()>,
    ) -> Result<()> {
        let len = bytes + Index::bytes(self.index.cuts[0]);
        verify(&mut self.file, len, self.index.tail, consume)
    }
}
fn verify(
    file: &mut File,
    len: usize,
    expected: Hash,
    load: impl FnOnce(&mut Stream<'_>) -> Result<()>,
) -> Result<()> {
    ensure!(
        file.metadata()?.len() == len as u64,
        "wrong Qwen4 frame length"
    );
    let mut stream = Stream::new(file);
    load(&mut stream)?;
    ensure!(
        stream.finish() == expected && file.stream_position()? == len as u64,
        "wrong Qwen4 frame digest"
    );
    Ok(())
}

pub(super) struct Store {
    dir: File,
    budget: u64,
    held: Mutex<[bool; ROOTS]>,
    /// Bytes promised to prompts that are being read.
    ahead: Mutex<u64>,
    /// What each journal has written, named by a root or not yet.
    pages: Mutex<Vec<Arc<Mutex<Vec<Hash>>>>>,
}

impl Store {
    pub fn open(root: &Path, budget: u64) -> Result<Self> {
        ensure!(budget > 0, "Qwen4 archive requires a quota");
        let path = root.join("qwen4");
        let existing = path.symlink_metadata();
        if let Ok(meta) = &existing {
            ensure!(meta.is_dir(), "invalid Qwen4 archive directory");
        }
        let dir = StableDirectory::create_and_open(&path)?.try_clone()?;
        // Conversations are for their owner only, where the disk can say so.
        let was_open = dir.metadata()?.permissions().mode() & 0o077 != 0;
        let privacy = crate::core::mode_support::make_private(&dir, 0o700)
            .context("cannot make the saved conversations private")?;
        match privacy {
            crate::core::mode_support::Privacy::NotPossibleHere => eprintln!(
                "{}",
                crate::core::mode_support::not_private_notice(&path, "Saved prompts")
            ),
            crate::core::mode_support::Privacy::Private if was_open && existing.is_ok() => {
                eprintln!(
                    "{} is now closed to the other users of this Mac",
                    path.display()
                )
            }
            crate::core::mode_support::Privacy::Private => {}
        }
        dir.try_lock().context("Qwen4 archive already owned")?;
        let store = Self {
            dir,
            budget,
            held: Mutex::default(),
            ahead: Mutex::default(),
            pages: Mutex::default(),
        };
        // What a killed server had not finished.
        store.sweep(&store.roots()?, 0)?;
        Ok(store)
    }

    pub fn pages(&self) -> Arc<Mutex<Vec<Hash>>> {
        let pages = Arc::default();
        lock(&self.pages).push(Arc::clone(&pages));
        pages
    }

    fn open_entry(&self, name: &str) -> rustix::io::Result<File> {
        let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK;
        Ok(File::from(openat(&self.dir, name, flags, Mode::empty())?))
    }

    pub fn roots(&self) -> Result<Vec<Root>> {
        let mut roots = Vec::new();
        for slot in 0..ROOTS {
            let mut file = match self.open_entry(&root(slot)) {
                Ok(f) => f,
                Err(rustix::io::Errno::NOENT) => continue,
                Err(e) => return Err(e.into()),
            };
            let meta = file.metadata()?;
            ensure!(meta.is_file(), "invalid Qwen4 archive root");
            uncached(&file)?;
            let index = match Index::read(&mut file) {
                Ok(index) => index,
                Err(error) => {
                    tracing::warn!(slot, "ignoring a saved Qwen4 conversation: {error:#}");
                    continue;
                }
            };
            roots.push(Root {
                slot,
                index,
                modified: meta.modified()?,
                file,
            });
        }
        Ok(roots)
    }

    pub fn available(&self, roots: &[Root]) -> Result<usize> {
        let held = *lock(&self.held);
        (0..ROOTS)
            .filter(|&i| !held[i])
            .min_by_key(|&i| roots.iter().find(|r| r.slot == i).map(|r| r.modified))
            .context("all Qwen4 archive roots occupied")
    }

    pub fn is_free(&self, slot: usize) -> bool {
        !lock(&self.held)[slot]
    }

    pub fn try_hold(&self, slot: usize) -> bool {
        !std::mem::replace(&mut lock(&self.held)[slot], true)
    }

    pub fn release(&self, slot: usize) {
        lock(&self.held)[slot] = false;
    }

    /// Exchange what was promised to a prompt for a new promise.
    pub fn promise(&self, old: u64, new: u64) {
        let mut ahead = lock(&self.ahead);
        *ahead = *ahead - old + new;
    }

    /// Make room for `pending` bytes in place of the root `slot`, forgetting
    /// the oldest conversations that no slot holds.
    pub fn admit(&self, mut roots: Vec<Root>, slot: Option<usize>, pending: u64) -> Result<()> {
        let pending = pending + *lock(&self.ahead);
        let full = |bytes: u64| {
            format!(
                "with the conversations still open it needs {} MiB of disk and the limit is {} MiB; raise --kv-persist-budget",
                bytes.div_ceil(1 << 20),
                self.budget >> 20
            )
        };
        ensure!(pending <= self.budget, full(pending));
        loop {
            let bytes = self.sweep(&roots, pending)?;
            if bytes <= self.budget {
                return Ok(());
            }
            let held = *lock(&self.held);
            let oldest = roots
                .iter()
                .enumerate()
                .filter(|(_, r)| Some(r.slot) != slot && !held[r.slot])
                .min_by_key(|(_, r)| r.modified)
                .map(|(i, _)| i)
                .with_context(|| full(bytes))?;
            let old = roots.swap_remove(oldest);
            unlinkat(&self.dir, root(old.slot), AtFlags::empty())?;
        }
    }

    // Reclaim only private incomplete or unreferenced frames, never a page
    // reachable through any root or running conversation. Returns the bytes in use.
    fn sweep(&self, roots: &[Root], pending: u64) -> Result<u64> {
        let mut live: HashSet<_> = roots.iter().flat_map(|r| r.index.pages.clone()).collect();
        for pages in lock(&self.pages).iter() {
            live.extend(lock(pages).iter());
        }
        let mut bytes = pending;
        for root in roots {
            bytes = bytes
                .checked_add(root.file.metadata()?.len())
                .context("Qwen4 quota overflow")?;
        }
        for entry in Dir::read_from(&self.dir)? {
            let e = entry?;
            let Ok(path) = e.file_name().to_str() else {
                continue;
            };
            if path == PENDING {
                unlinkat(&self.dir, path, AtFlags::empty())?;
                continue;
            }
            let Some(value) = path.strip_suffix(".page").filter(|s| s.len() == 64) else {
                continue;
            };
            let mut hash = [0; 32];
            if hex::decode_to_slice(value, &mut hash).is_err() || path != name(&hash) {
                continue;
            }
            if !live.contains(&hash) {
                unlinkat(&self.dir, path, AtFlags::empty())?;
                continue;
            }
            let meta = self.open_entry(path)?.metadata()?;
            ensure!(meta.is_file(), "invalid Qwen4 archive page");
            bytes = bytes
                .checked_add(meta.len())
                .context("Qwen4 quota overflow")?;
        }
        Ok(bytes)
    }

    pub fn read_page(
        &self,
        hash: Hash,
        bytes: usize,
        load: impl FnOnce(&mut Stream<'_>) -> Result<()>,
    ) -> Result<()> {
        let mut file = self.open_entry(&name(&hash))?;
        ensure!(file.metadata()?.is_file(), "invalid Qwen4 page");
        uncached(&file)?;
        // A damaged page would otherwise be taken for a saved one forever.
        verify(&mut file, bytes, hash, load).inspect_err(|_| {
            let _ = unlinkat(&self.dir, name(&hash), AtFlags::empty());
        })
    }

    /// The token rows of a conversation. They are the first thing in every page
    /// and in the tail.
    pub fn ledger(&self, root: &mut Root) -> Result<Vec<u8>> {
        let mut rows = Vec::new();
        let mut take = |file: &mut File, n: usize| {
            let start = rows.len();
            rows.resize(start + n * Token::BYTES, 0);
            file.read_exact(&mut rows[start..])
        };
        for hash in &root.index.pages {
            take(&mut self.open_entry(&name(hash))?, PAGE)?;
        }
        take(&mut root.file, root.index.cuts[0] % PAGE)?;
        Ok(rows)
    }

    fn stage(&self, len: usize, emit: impl FnOnce(&mut File) -> Result<String>) -> Result<()> {
        let flags =
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let mut f = File::from(openat(&self.dir, PENDING, flags, Mode::RUSR | Mode::WUSR)?);
        (|| {
            uncached(&f)?;
            let dest = emit(&mut f)?;
            ensure!(f.metadata()?.len() == len as u64, "short Qwen4 publication");
            f.sync_all()?;
            renameat(&self.dir, PENDING, &self.dir, dest.as_str())?;
            Ok(())
        })()
        .inspect_err(|_| {
            let _ = unlinkat(&self.dir, PENDING, AtFlags::empty());
        })
    }

    /// Conversations share pages: a page that is already here is not written again.
    pub fn page(&self, data: &[u8]) -> Result<Hash> {
        let hash: Hash = Sha256::digest(data).into();
        let present = self
            .open_entry(&name(&hash))
            .is_ok_and(|file| file.metadata().is_ok_and(|m| m.len() == data.len() as u64));
        if !present {
            self.stage(data.len(), |file| {
                file.write_all(data)?;
                Ok(name(&hash))
            })?;
        }
        Ok(hash)
    }

    pub fn publish(&self, slot: usize, index: &mut Index, parts: &[Arc<Vec<u8>>]) -> Result<()> {
        self.dir.sync_all()?;
        let header = Index::bytes(index.cuts[0]);
        let len = parts.iter().map(|p| p.len()).sum::<usize>();
        self.stage(header + len, |file| {
            file.seek(SeekFrom::Start(header as u64))?;
            let mut hash = Sha256::new();
            for part in parts {
                file.write_all(part)?;
                hash.update(part.as_slice());
            }
            index.tail = hash.finalize().into();
            index.write(file)?;
            Ok(root(slot))
        })?;
        self.dir.sync_all()?;
        Ok(())
    }
}

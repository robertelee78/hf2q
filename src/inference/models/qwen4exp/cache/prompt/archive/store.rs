//! One worker and up to 32 independently replaceable roots, one conversation
//! each. Immutable pages are named by their digest.
use super::image::{CUTS, PAGE};
use crate::core::bounded_file::StableDirectory;
use anyhow::{ensure, Context, Result};
use rustix::fs::{fchmod, openat, renameat, unlinkat, AtFlags, Dir, Mode, OFlags};
use sha2::{Digest, Sha256};
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    os::unix::fs::PermissionsExt,
    path::Path,
    rc::Rc,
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
impl Write for Stream<'_> {
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        let n = self.file.write(&src[..src.len().min(1 << 20)])?;
        self.hash.update(&src[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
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
    held: Cell<[bool; ROOTS]>,
    /// Bytes promised to prompts that are being read.
    pub ahead: Cell<u64>,
    /// What each journal has written, named by a root or not yet.
    pages: RefCell<Vec<Rc<RefCell<Vec<Hash>>>>>,
}

impl Store {
    pub fn open(root: &Path, budget: u64) -> Result<Self> {
        ensure!(
            budget > 0, "Qwen4 archive requires a quota"
        );
        let path = root.join("qwen4");
        let existing = path.symlink_metadata();
        if let Ok(meta) = &existing {
            ensure!(meta.is_dir(), "invalid Qwen4 archive directory");
        }
        let dir = StableDirectory::create_and_open(&path)?.try_clone()?;
        // Conversations are for their owner only.
        let mode = dir.metadata()?.permissions().mode();
        if mode & 0o077 != 0 {
            fchmod(&dir, Mode::RWXU).context("cannot make the saved conversations private")?;
            if existing.is_ok() {
                eprintln!("{} is now readable by you only", path.display());
            }
        }
        dir.try_lock().context("Qwen4 archive already owned")?;
        let store = Self {
            dir,
            budget,
            held: Cell::default(),
            ahead: Cell::default(),
            pages: RefCell::default(),
        };
        // What a killed server had not finished.
        store.sweep(&store.roots()?, 0)?;
        Ok(store)
    }

    pub fn pages(&self) -> Rc<RefCell<Vec<Hash>>> {
        let pages = Rc::default();
        self.pages.borrow_mut().push(Rc::clone(&pages));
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
                    tracing::warn!(%error, slot, "ignoring a saved Qwen4 conversation");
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
        let held = self.held.get();
        (0..ROOTS)
            .filter(|&i| !held[i])
            .min_by_key(|&i| roots.iter().find(|r| r.slot == i).map(|r| r.modified))
            .context("all Qwen4 archive roots occupied")
    }

    pub fn is_free(&self, slot: usize) -> bool {
        !self.held.get()[slot]
    }

    pub fn try_hold(&self, slot: usize) -> bool {
        let mut held = self.held.get();
        if held[slot] {
            return false;
        }
        held[slot] = true;
        self.held.set(held);
        true
    }

    pub fn release(&self, slot: usize) {
        let mut held = self.held.get();
        held[slot] = false;
        self.held.set(held);
    }

    /// Make room for `pending` bytes in place of the root `slot`, forgetting
    /// the oldest conversations that no slot holds.
    pub fn admit(&self, mut roots: Vec<Root>, slot: Option<usize>, pending: u64) -> Result<()> {
        let pending = pending + self.ahead.get();
        let full = |bytes: u64| {
            format!(
                "it needs {bytes} bytes of disk and --kv-persist-budget is {}",
                self.budget
            )
        };
        ensure!(pending <= self.budget, full(pending));
        loop {
            let bytes = self.sweep(&roots, pending)?;
            if bytes <= self.budget {
                return Ok(());
            }
            let held = self.held.get();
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
        for pages in self.pages.borrow().iter() {
            live.extend(pages.borrow().iter());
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
    pub fn page(
        &self,
        len: usize,
        emit: impl Fn(&mut dyn Write) -> Result<()>,
    ) -> Result<Hash> {
        let mut digest = Sha256::new();
        emit(&mut digest)?;
        let hash: Hash = digest.finalize().into();
        let present = self
            .open_entry(&name(&hash))
            .is_ok_and(|file| file.metadata().is_ok_and(|m| m.len() == len as u64));
        if !present {
            self.stage(len, |file| {
                emit(file)?;
                Ok(name(&hash))
            })?;
        }
        Ok(hash)
    }

    pub fn publish(
        &self,
        slot: usize,
        index: &mut Index,
        len: usize,
        emit: impl FnOnce(&mut Stream<'_>) -> Result<()>,
    ) -> Result<()> {
        self.dir.sync_all()?;
        let header = Index::bytes(index.cuts[0]);
        self.stage(header + len, |file| {
            file.seek(SeekFrom::Start(header as u64))?;
            let mut out = Stream::new(file);
            emit(&mut out)?;
            index.tail = out.finish();
            index.write(file)?;
            Ok(root(slot))
        })?;
        self.dir.sync_all()?;
        Ok(())
    }
}

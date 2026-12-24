//! Conversations on disk, for `--kv-persist`: the files, not what is in them.
//!
//! A conversation is two files. `ID.rows` holds the K/V rows of its tokens in
//! chunks and only grows, because a row never changes once it is written.
//! `ID.end` holds everything else and is replaced by a rename: the tokens,
//! where an answer can start, what each chunk of rows must hash to, and one
//! opaque body with the state that is not rows.
//!
//! ```text
//! ID.end  = MAGIC, length of HEAD (u64, little endian), HEAD (JSON),
//!           SHA-256 of all before it, body
//! ID.rows = chunk, chunk, ...
//! ```
//!
//! Only rows that the end file names are ever read, and only if their hash is
//! right, so a torn write or a mixed pair is a conversation to read again.
//! Going back to an earlier message removes the end file before the rows it
//! named are overwritten.
use super::SaveWarning;
use crate::core::bounded_file::StableDirectory;
use anyhow::{bail, ensure, Context, Result};
use rustix::fs::{openat, renameat, unlinkat, AtFlags, Dir, Mode, OFlags};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    collections::{hash_map::Entry, HashMap, HashSet},
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    ops::Range,
    os::unix::fs::MetadataExt,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        mpsc::{channel, Sender},
        Arc, Mutex, MutexGuard, PoisonError,
    },
    thread::JoinHandle,
    time::SystemTime,
};

pub(crate) type Hash = [u8; 32];
/// Bytes that a worker hands over without copying them, if it can.
pub(crate) type Bytes = Box<dyn AsRef<[u8]> + Send>;

const MAGIC: &[u8; 8] = b"hf2qcnv1";
/// Of any version of this format.
const FORMAT: &[u8] = b"hf2qcnv";
const PENDING: &str = "pending";
/// A head is tokens and hashes: a million tokens take less than 8 MB.
const HEAD: u64 = 64 << 20;

static WARNING: SaveWarning = SaveWarning::new();
static UNSAVED: AtomicBool = AtomicBool::new(false);

/// Whether a server that stops now loses conversations it was saving.
pub(crate) fn unsaved() -> bool {
    UNSAVED.load(Relaxed)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A place where an answer can start: a state after `tokens` tokens.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Cut {
    pub tokens: usize,
    /// The drafter whose state is there too.
    pub drafter: Option<Hash>,
}

/// What a conversation is, without its state.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Ledger {
    /// Weights, steering and layout. Nothing else may load these files.
    pub key: Hash,
    pub tokens: Vec<u32>,
    /// Where each picture starts, and which one it is.
    pub pictures: Vec<(usize, Hash)>,
    pub cuts: Vec<Cut>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Chunk {
    /// The first row after this chunk.
    end: usize,
    bytes: u64,
    hash: Hash,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Head {
    ledger: Ledger,
    chunks: Vec<Chunk>,
    body: u64,
    body_hash: Hash,
}

struct Saved {
    head: Arc<Head>,
    /// Of both files.
    bytes: u64,
    modified: SystemTime,
    /// This server cannot take it; another setting may.
    refused: bool,
}

/// Rows for the disk, and the end that makes them count.
pub(crate) struct Job {
    pub id: u64,
    /// Chunks from earlier jobs that stay; later ones are overwritten.
    pub keep: usize,
    pub rows: Vec<(Range<usize>, Vec<u8>)>,
    pub end: Option<(Ledger, Vec<Bytes>)>,
}

/// What became of a conversation that can not be continued on disk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Stopped {
    /// It made room for another or could not be written. If it goes on, it is
    /// saved again from its first row, under another id.
    Gone,
    /// It alone is over the limit: leave it.
    TooLarge,
}

struct Store {
    dir: File,
    /// 0 is no limit.
    budget: u64,
    saved: Mutex<HashMap<u64, Saved>>,
    stopped: Mutex<HashMap<u64, Stopped>>,
}

pub(crate) struct Conversations {
    store: Arc<Store>,
    jobs: Option<Sender<Job>>,
    /// Bytes that wait for the disk.
    waiting: Arc<AtomicU64>,
    /// Jobs that wait, by conversation.
    queued: Arc<Mutex<HashMap<u64, usize>>>,
    writer: Option<JoinHandle<()>>,
}

impl Drop for Conversations {
    /// A server that stops finishes what it has begun to save.
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        UNSAVED.store(false, Relaxed);
    }
}

impl Conversations {
    pub(crate) fn open(root: &Path, family: &str, budget: u64) -> Result<Self> {
        let path = root.join(family);
        let dir = StableDirectory::create_and_open(&path)?.try_clone()?;
        if crate::core::mode_support::make_private(&dir, 0o700)
            .context("cannot make the saved conversations private")?
            == crate::core::mode_support::Privacy::NotPossibleHere
        {
            // A disk without permissions, such as exFAT, still works; the user
            // is told once what it means, and nothing is refused.
            eprintln!(
                "{}",
                crate::core::mode_support::not_private_notice(&path, "Saved conversations")
            );
        }
        dir.try_lock()
            .context("another server saves its conversations there")?;
        let store = Arc::new(Store {
            dir,
            budget,
            saved: Mutex::default(),
            stopped: Mutex::default(),
        });
        store.index()?;
        store.make_room(&mut Files::new(), None, 0, None)?;
        let (jobs, queue) = channel::<Job>();
        let waiting = Arc::<AtomicU64>::default();
        let queued = Arc::<Mutex<HashMap<u64, usize>>>::default();
        let writer = std::thread::Builder::new()
            .name("conversations".into())
            .spawn({
                let (store, waiting, queued) = (store.clone(), waiting.clone(), queued.clone());
                move || {
                    let mut files = HashMap::new();
                    for job in queue {
                        let (id, bytes) = (job.id, job.bytes());
                        match store.write(&mut files, job) {
                            Ok(true) => WARNING.saved(),
                            Ok(false) => {}
                            Err(error) => WARNING.failed(&format!("{error:#}")),
                        }
                        waiting.fetch_sub(bytes, Relaxed);
                        let mut queued = lock(&queued);
                        if let Entry::Occupied(mut jobs) = queued.entry(id) {
                            *jobs.get_mut() -= 1;
                            if *jobs.get() == 0 {
                                jobs.remove();
                            }
                        }
                    }
                }
            })?;
        UNSAVED.store(true, Relaxed);
        Ok(Self {
            store,
            jobs: Some(jobs),
            waiting,
            queued,
            writer: Some(writer),
        })
    }

    pub(crate) fn waiting(&self) -> u64 {
        self.waiting.load(Relaxed)
    }

    /// Whether something of this conversation is still to be written.
    pub(crate) fn queued(&self, id: u64) -> bool {
        lock(&self.queued).contains_key(&id)
    }

    /// Why this conversation can not be continued on disk, if it can not.
    pub(crate) fn stopped(&self, id: u64) -> Option<Stopped> {
        lock(&self.store.stopped).get(&id).copied()
    }

    pub(crate) fn save(&self, job: Job) {
        self.waiting.fetch_add(job.bytes(), Relaxed);
        *lock(&self.queued).entry(job.id).or_default() += 1;
        if let Some(jobs) = &self.jobs {
            let _ = jobs.send(job);
        }
    }

    /// The best of the saved conversations by `score`, which says how many
    /// tokens one would save, if any.
    pub(crate) fn find(&self, score: impl Fn(&Ledger) -> Option<usize>) -> Option<(u64, usize)> {
        let saved = lock(&self.store.saved);
        let scores = saved
            .iter()
            .filter(|(_, s)| !s.refused)
            .filter_map(|(&id, s)| Some((id, score(&s.head.ledger)?)));
        scores.max_by_key(|&(id, tokens)| (tokens, id))
    }

    /// Read a conversation: `start` gets the body, then `rows` each chunk of
    /// rows in turn. A damaged one is removed; one that these two refuse is
    /// left for a server with other settings.
    pub(crate) fn load<T>(
        &self,
        id: u64,
        start: impl FnOnce(&Ledger, &[u8]) -> Result<T>,
        mut rows: impl FnMut(&mut T, Range<usize>, &[u8]) -> Result<()>,
    ) -> Result<T> {
        let refused = Cell::new(false);
        let start =
            |ledger: &Ledger, body: &[u8]| start(ledger, body).inspect_err(|_| refused.set(true));
        let rows = |state: &mut T, range: Range<usize>, bytes: &[u8]| {
            rows(state, range, bytes).inspect_err(|_| refused.set(true))
        };
        let head = lock(&self.store.saved).get(&id).map(|s| s.head.clone());
        let head = head.context("no longer on disk")?;
        let result = self.store.read(id, &head, start, rows).and_then(|state| {
            // The caller goes on writing where this conversation ends.
            let now = lock(&self.store.saved).get(&id).map(|s| s.head.clone());
            ensure!(
                now.is_some_and(|now| Arc::ptr_eq(&now, &head)),
                "replaced while it was read"
            );
            Ok(state)
        });
        if refused.get() || result.as_ref().is_err_and(|error| !damaged(error)) {
            if let Some(saved) = lock(&self.store.saved).get_mut(&id) {
                saved.refused = true;
            }
        } else if result.is_err() {
            self.store.forget(id, Some(&head));
        }
        result
    }
}

impl Job {
    fn bytes(&self) -> u64 {
        let rows: usize = self.rows.iter().map(|(_, bytes)| bytes.len()).sum();
        let body = self.end.iter().flat_map(|(_, body)| body);
        (rows + body.map(|part| (**part).as_ref().len()).sum::<usize>()) as u64
    }
}

/// The chunks of rows that the writer has put on disk.
type Files = HashMap<u64, Vec<Chunk>>;

fn size(chunks: &[Chunk]) -> u64 {
    chunks.iter().map(|c| c.bytes).sum()
}

fn name(id: u64, part: &str) -> String {
    format!("{id:016x}.{part}")
}

/// Gigabytes of state must not push the model out of the page cache.
fn uncached(file: &File) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: F_NOCACHE takes an integer and a live descriptor.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    Ok(())
}

/// Not when the system could not open or read it now.
fn damaged(error: &anyhow::Error) -> bool {
    use std::io::{Error, ErrorKind};
    let open = error.downcast_ref::<rustix::io::Errno>().map(|e| e.kind());
    let kind = open.or_else(|| error.downcast_ref::<Error>().map(Error::kind));
    kind.is_none_or(|kind| matches!(kind, ErrorKind::NotFound | ErrorKind::UnexpectedEof))
}

fn read_exact(file: &mut File, bytes: u64, hash: &Hash) -> Result<Vec<u8>> {
    let mut data = vec![0; usize::try_from(bytes)?];
    file.read_exact(&mut data)?;
    ensure!(<Hash>::from(Sha256::digest(&data)) == *hash, "damaged");
    Ok(data)
}

impl Store {
    fn open(&self, name: &str, flags: OFlags) -> Result<File> {
        let flags = flags | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let file = File::from(openat(&self.dir, name, flags, Mode::RUSR | Mode::WUSR)?);
        ensure!(file.metadata()?.is_file(), "{name} is not a file");
        uncached(&file)?;
        Ok(file)
    }

    fn remove(&self, name: &str) {
        let _ = unlinkat(&self.dir, name, AtFlags::empty());
    }

    fn unlink(&self, id: u64) {
        self.remove(&name(id, "end"));
        self.remove(&name(id, "rows"));
    }

    /// Learn what is on disk, and remove what has no valid end.
    fn index(&self) -> Result<()> {
        self.remove(PENDING);
        let mut ids = HashSet::new();
        for entry in Dir::read_from(&self.dir)? {
            let entry = entry?;
            let file = entry.file_name().to_str().unwrap_or_default();
            let id = file
                .split_once('.')
                .and_then(|(id, _)| u64::from_str_radix(id, 16).ok());
            ids.extend(id.filter(|&id| [name(id, "rows"), name(id, "end")].contains(&file.into())));
        }
        for id in ids {
            match self.head(id) {
                Ok(Some(saved)) => drop(lock(&self.saved).insert(id, saved)),
                // Another hf2q wrote it and may want it back.
                Ok(None) => {}
                Err(error) if damaged(&error) => self.unlink(id),
                // It still takes room, so nothing can be saved within the limit.
                Err(error) => {
                    return Err(
                        error.context(format!("cannot read {id:016x} of the saved conversations"))
                    )
                }
            }
        }
        Ok(())
    }

    /// None if it has another version of the format.
    fn head(&self, id: u64) -> Result<Option<Saved>> {
        let mut file = self.open(&name(id, "end"), OFlags::RDONLY)?;
        let mut start = [0; 16];
        file.read_exact(&mut start)?;
        let (magic, len) = start.split_at(8);
        let len = u64::from_le_bytes(len.try_into()?);
        if magic.starts_with(FORMAT) && magic != MAGIC {
            return Ok(None);
        }
        ensure!(magic == MAGIC && len <= HEAD, "not a saved conversation");
        let mut json = vec![0; len as usize];
        file.read_exact(&mut json)?;
        let mut hash = Hash::default();
        file.read_exact(&mut hash)?;
        let digest = Sha256::new()
            .chain_update(start)
            .chain_update(&json)
            .finalize();
        ensure!(<Hash>::from(digest) == hash, "damaged");
        let head: Head = serde_json::from_slice(&json)?;
        let meta = file.metadata()?;
        ensure!(
            head.body > 0 && meta.len() == file.stream_position()? + head.body,
            "incomplete"
        );
        let file = self.open(&name(id, "rows"), OFlags::RDWR)?;
        let rows = size(&head.chunks);
        ensure!(file.metadata()?.len() >= rows, "incomplete");
        // Rows from after the last end.
        file.set_len(rows)?;
        Ok(Some(Saved {
            head: Arc::new(head),
            bytes: meta.len() + rows,
            modified: meta.modified()?,
            refused: false,
        }))
    }

    fn read<T>(
        &self,
        id: u64,
        head: &Head,
        begin: impl FnOnce(&Ledger, &[u8]) -> Result<T>,
        mut rows: impl FnMut(&mut T, Range<usize>, &[u8]) -> Result<()>,
    ) -> Result<T> {
        // The end file may have been replaced since; its hash tells.
        let mut end = self.open(&name(id, "end"), OFlags::RDONLY)?;
        let mut file = self.open(&name(id, "rows"), OFlags::RDONLY)?;
        let at = end
            .metadata()?
            .len()
            .checked_sub(head.body)
            .context("incomplete")?;
        end.seek(SeekFrom::Start(at))?;
        let mut state = begin(
            &head.ledger,
            &read_exact(&mut end, head.body, &head.body_hash)?,
        )?;
        let mut start = 0;
        for chunk in &head.chunks {
            ensure!(chunk.end > start, "damaged");
            rows(
                &mut state,
                start..chunk.end,
                &read_exact(&mut file, chunk.bytes, &chunk.hash)?,
            )?;
            start = chunk.end;
        }
        Ok(state)
    }

    /// Remove a conversation; if `head` is given, only while it is that one.
    fn forget(&self, id: u64, head: Option<&Arc<Head>>) {
        let mut saved = lock(&self.saved);
        let same = |s: &Saved| head.is_none_or(|head| Arc::ptr_eq(head, &s.head));
        if saved.get(&id).is_some_and(same) {
            saved.remove(&id);
            self.unlink(id);
        }
    }

    /// Whether the conversation is now saved. Rows alone save nothing.
    fn write(&self, files: &mut Files, job: Job) -> Result<bool> {
        let id = job.id;
        if lock(&self.stopped).contains_key(&id) {
            return Ok(false);
        }
        let result = self.append(files, job);
        if result.is_err() {
            files.remove(&id);
            lock(&self.stopped).entry(id).or_insert(Stopped::Gone);
            self.remove(PENDING);
            // What was saved before is still good.
            match lock(&self.saved).get(&id).map(|s| size(&s.head.chunks)) {
                Some(rows) => {
                    let _ = self
                        .open(&name(id, "rows"), OFlags::WRONLY)
                        .and_then(|file| Ok(file.set_len(rows)?));
                }
                None => self.unlink(id),
            }
        }
        result
    }

    fn append(&self, files: &mut Files, job: Job) -> Result<bool> {
        let id = job.id;
        let new: usize = job.rows.iter().map(|(_, bytes)| bytes.len()).sum();
        let mut chunks = files.remove(&id).unwrap_or_else(|| {
            lock(&self.saved)
                .get(&id)
                .map_or_else(Vec::new, |s| s.head.chunks.clone())
        });
        ensure!(job.keep <= chunks.len(), "rows are missing");
        if job.keep < chunks.len() {
            // The end file names rows that are about to go.
            lock(&self.saved).remove(&id);
            match unlinkat(&self.dir, name(id, "end").as_str(), AtFlags::empty()) {
                Err(error) if error != rustix::io::Errno::NOENT => return Err(error.into()),
                _ => {}
            }
            self.dir.sync_all()?;
            chunks.truncate(job.keep);
        }
        let mut at = size(&chunks);
        // It stays until the new end takes its place.
        let old_end = lock(&self.saved)
            .get(&id)
            .map_or(0, |s| s.bytes.saturating_sub(size(&s.head.chunks)));
        let ledger = job.end.as_ref().map(|(ledger, _)| ledger);
        self.make_room(files, Some(id), at + new as u64 + old_end, ledger)?;
        let mut file = self.open(&name(id, "rows"), OFlags::WRONLY | OFlags::CREATE)?;
        ensure!(file.metadata()?.len() >= at, "rows are missing");
        file.set_len(at)?;
        file.seek(SeekFrom::Start(at))?;
        for (rows, bytes) in job.rows {
            let start = chunks.last().map_or(0, |c| c.end);
            ensure!(rows.start == start && rows.end > start, "rows are missing");
            file.write_all(&bytes)?;
            let hash = Sha256::digest(&bytes).into();
            at += bytes.len() as u64;
            chunks.push(Chunk {
                end: rows.end,
                bytes: bytes.len() as u64,
                hash,
            });
        }
        let Some((ledger, body)) = job.end else {
            files.insert(id, chunks);
            return Ok(false);
        };
        file.sync_all()?;

        let mut hash = Sha256::new();
        body.iter().for_each(|part| hash.update((**part).as_ref()));
        let head = Head {
            ledger,
            chunks: chunks.clone(),
            body: body.iter().map(|part| (**part).as_ref().len() as u64).sum(),
            body_hash: hash.finalize().into(),
        };
        ensure!(head.body > 0, "it has no state");
        let json = serde_json::to_vec(&head)?;
        let mut start = [MAGIC.as_slice(), &(json.len() as u64).to_le_bytes(), &json].concat();
        start.extend(<Hash>::from(Sha256::digest(&start)));
        let bytes = at + start.len() as u64 + head.body;
        self.make_room(files, Some(id), bytes + old_end, Some(&head.ledger))?;
        let mut end = self.open(PENDING, OFlags::WRONLY | OFlags::CREATE | OFlags::TRUNC)?;
        end.write_all(&start)?;
        for part in &body {
            end.write_all((**part).as_ref())?;
        }
        end.sync_all()?;
        let older = self.older(id, &head.ledger);
        // One step for readers: the file and what is known of it.
        let mut saved = lock(&self.saved);
        ensure!(
            file.metadata()?.nlink() == 1,
            "removed while it was written"
        );
        renameat(&self.dir, PENDING, &self.dir, name(id, "end").as_str())?;
        saved.insert(
            id,
            Saved {
                head: Arc::new(head),
                bytes,
                modified: SystemTime::now(),
                refused: false,
            },
        );
        drop(saved);
        self.dir.sync_all()?;
        files.insert(id, chunks);
        older.into_iter().for_each(|id| self.evict(files, id));
        Ok(true)
    }

    /// The saved conversations that `new` continues.
    fn older(&self, id: u64, new: &Ledger) -> Vec<u64> {
        let continued = |old: &Ledger| {
            old.key == new.key
                && new.tokens.starts_with(&old.tokens)
                && new.pictures.starts_with(&old.pictures)
        };
        let saved = lock(&self.saved);
        let older = saved
            .iter()
            .filter(|&(&old, s)| old != id && !s.refused && continued(&s.head.ledger));
        older.map(|(&old, _)| old).collect()
    }

    fn evict(&self, files: &mut Files, id: u64) {
        files.remove(&id);
        lock(&self.stopped).insert(id, Stopped::Gone);
        self.forget(id, None);
        self.unlink(id);
    }

    /// Make room for `bytes` of conversation `id`: what it continues goes
    /// first, then the oldest.
    fn make_room(
        &self,
        files: &mut Files,
        id: Option<u64>,
        bytes: u64,
        new: Option<&Ledger>,
    ) -> Result<()> {
        if self.budget == 0 {
            return Ok(());
        }
        if bytes > self.budget {
            if let Some(id) = id {
                lock(&self.stopped).insert(id, Stopped::TooLarge);
            }
            bail!(
                "it needs {bytes} bytes and --kv-persist-budget is {}",
                self.budget
            );
        }
        let older = id
            .zip(new)
            .map_or_else(Vec::new, |(id, new)| self.older(id, new));
        loop {
            let next = {
                let saved = lock(&self.saved);
                let others = saved.iter().filter(|&(&other, _)| Some(other) != id);
                let ends: u64 = others.clone().map(|(_, s)| s.bytes).sum();
                // Rows that no end file names yet take room too.
                let begun = files.iter().filter(|&(&other, _)| Some(other) != id);
                let begun = begun.map(|(other, chunks)| {
                    size(chunks)
                        .saturating_sub(saved.get(other).map_or(0, |s| size(&s.head.chunks)))
                });
                if ends + begun.sum::<u64>() + bytes <= self.budget {
                    return Ok(());
                }
                let oldest = |(&other, s): &(&u64, &Saved)| (!older.contains(&other), s.modified);
                let oldest = others.min_by_key(oldest).map(|(&other, _)| other);
                // Then what was begun, of which some was perhaps given up.
                oldest.or_else(|| files.keys().copied().find(|&other| Some(other) != id))
            };
            self.evict(files, next.context("there is no room")?);
        }
    }
}

//! Flash prompt images are private to one server. The file name is an
//! index hint only: resume revalidates the complete image and token ledger.
use super::{Cache, Key, PrefixSource, Schedule, Turn};
use anyhow::{ensure, Context, Result};
use rustix::fs::{flock, FlockOperation};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub(crate) struct Store {
    root: PathBuf,
    _lease: File,
    budget: u64,
    entries: Vec<Entry>,
    /// False on a disk that stores no permissions, where a saved prompt cannot
    /// be made owner-only and its mode says nothing.
    private: bool,
}

struct Entry {
    path: PathBuf,
    namespace: [u8; 32],
    len: usize,
    digest: [u8; 32],
    bytes: u64,
    modified: SystemTime,
}

fn namespace(schedule: Schedule, key: &Key) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(schedule.scope(key));
    hash.update(key.fingerprint);
    hash.finalize().into()
}

impl Entry {
    /// `private` is false on a disk that stores no permissions, where every
    /// file reads as world-accessible however it was created; the caller has
    /// already told the user what that means for the whole directory.
    fn read(path: PathBuf, private: bool) -> Result<Option<Self>> {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            return Ok(None);
        };
        let mut parts = name.split('.');
        let (Some(ns), Some(len), Some(digest), Some("d41"), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Ok(None);
        };
        let (mut namespace, mut sha) = ([0; 32], [0; 32]);
        let Ok(len) = len.parse::<u32>() else {
            return Ok(None);
        };
        if len == 0
            || hex::decode_to_slice(ns, &mut namespace).is_err()
            || hex::decode_to_slice(digest, &mut sha).is_err()
        {
            return Ok(None);
        }
        let meta = fs::symlink_metadata(&path)?;
        ensure!(
            meta.is_file()
                && meta.nlink() == 1
                && (!private || meta.mode() & 0o077 == 0)
                && meta.uid() == rustix::process::geteuid().as_raw(),
            "unsafe Flash prompt image"
        );
        Ok(Some(Self {
            path,
            namespace,
            len: len as usize,
            digest: sha,
            bytes: meta.len(),
            modified: meta.modified()?,
        }))
    }
}

impl Store {
    pub(crate) fn open(parent: &Path, budget: u64) -> Result<Self> {
        let root = parent.join("flash41");
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&root)?;
        let dir = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY)
            .open(&root)?;
        ensure!(
            dir.metadata()?.uid() == rustix::process::geteuid().as_raw(),
            "Flash prompt directory must belong to the server user"
        );
        // A directory that others can open is refused where the disk keeps
        // permissions, as before: what is in it may not be hf2q's.
        ensure!(
            !crate::core::mode_support::others_can_read(&dir, dir.metadata()?.mode()),
            "Flash prompt directory must be private to the server user"
        );
        // exFAT and FAT32 store no permissions, so the mode cannot be made
        // private there. That is said once and does not stop serving.
        let privacy = crate::core::mode_support::make_private(&dir, 0o700)
            .context("cannot make the Flash prompt directory private")?;
        // Whether the images are checked for a private mode is a question about
        // the disk's bits, not about the warning: a mount hf2q could not read
        // warns, but its modes are still worth checking if it keeps them.
        let private = dir.metadata()?.mode() & 0o077 == 0;
        if privacy != crate::core::mode_support::Privacy::Private {
            eprintln!(
                "{}",
                crate::core::mode_support::not_private_notice(&root, "Saved prompts")
            );
        }
        flock(&dir, FlockOperation::NonBlockingLockExclusive)
            .context("Flash prompt directory is already in use")?;
        let mut entries = Vec::new();
        for file in fs::read_dir(&root)? {
            if let Some(entry) = Entry::read(file?.path(), private)? {
                entries.push(entry);
            }
        }
        entries.sort_unstable_by_key(|e| e.len);
        let mut store = Self {
            root,
            _lease: dir,
            budget,
            entries,
            private,
        };
        store.trim()?;
        Ok(store)
    }

    // One linear pass over the ledger, independent of the number of stored
    // conversations. A shared prefix is not a match for a divergent suffix.
    fn matching<'a>(&'a self, ns: [u8; 32], ids: &'a [u32]) -> impl Iterator<Item = usize> + 'a {
        let mut cursor = 0;
        let mut hash = Sha256::new();
        self.entries.iter().enumerate().filter_map(move |(i, e)| {
            if e.namespace != ns || e.len >= ids.len() {
                return None;
            }
            for id in &ids[cursor..e.len] {
                hash.update(id.to_le_bytes());
            }
            cursor = e.len;
            let digest: [u8; 32] = hash.clone().finalize().into();
            (e.digest == digest).then_some(i)
        })
    }

    /// Load the deepest saved state that reaches past `above` tokens.
    pub(in super::super) fn resume(
        &self,
        cache: &mut Cache,
        input: &[u32],
        key: &Key,
        schedule: Schedule,
        above: usize,
    ) -> Result<Option<PrefixSource>> {
        if !key.pictures.is_empty() {
            return Ok(None);
        }
        let ns = namespace(schedule, key);
        let mut candidates: Vec<_> =
            self.matching(ns, input).map(|i| (self.entries[i].len, i, None)).collect();
        // A changed prompt matches no whole file, but it may share a long
        // beginning with one.
        let points = cache.point_limit > 0;
        // Do not open files that cannot reach further than what is there.
        let best = candidates.iter().map(|c| c.0).max().unwrap_or(0).max(above);
        let same = |(_, e): &(usize, &Entry)| points && e.namespace == ns && e.len > best;
        candidates.extend(self.entries.iter().enumerate().filter(same).map(
            |(i, e)| {
                let depth = super::changed_depth(&e.path, input, key, schedule);
                (depth, i, Some(depth))
            },
        ));
        candidates.retain(|&(depth, ..)| depth > above);
        candidates.sort_unstable_by_key(|&(depth, _, at)| (depth, at.is_none()));
        for (_, i, at) in candidates.into_iter().rev() {
            if let Some(hit) = super::resume(cache, &self.entries[i].path, input, key, schedule, at)? {
                return Ok(Some(hit));
            }
        }
        Ok(None)
    }

    pub(in super::super) fn save(
        &mut self,
        cache: &Cache,
        turn: &Turn,
        schedule: Schedule,
    ) -> Result<()> {
        if !turn.key.pictures.is_empty() {
            return Ok(());
        }
        let tokens = cache
            .committed_tokens()
            .get(..turn.prompt.position)
            .context("prompt was superseded")?;
        let ns = namespace(schedule, &turn.key);
        let mut hash = Sha256::new();
        for id in tokens {
            hash.update(id.to_le_bytes());
        }
        let name = format!(
            "{}.{}.{}.d41",
            hex::encode(ns),
            tokens.len(),
            hex::encode(hash.finalize())
        );
        let path = self.root.join(name);
        super::persist(cache, &path, turn, schedule, self.budget)?;
        let entry = Entry::read(path, self.private)?.context("missing published Flash prompt")?;
        self.entries.retain(|e| e.path != entry.path);
        let at = self.entries.partition_point(|e| e.len < tokens.len());
        self.entries.insert(at, entry);
        let previous: Vec<_> = self.matching(ns, tokens).collect();
        for i in previous.into_iter().rev() {
            self.remove(i)?;
        }
        self.trim()
    }

    fn remove(&mut self, i: usize) -> Result<()> {
        match fs::remove_file(&self.entries[i].path) {
            Ok(()) => (),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
        self.entries.remove(i);
        Ok(())
    }

    fn trim(&mut self) -> Result<()> {
        if self.budget == 0 {
            return Ok(());
        }
        let mut bytes: u64 = self.entries.iter().map(|e| e.bytes).sum();
        while bytes > self.budget {
            let (i, oldest) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.modified)
                .context("missing Flash eviction candidate")?;
            bytes -= oldest.bytes;
            self.remove(i)?;
        }
        Ok(())
    }
}

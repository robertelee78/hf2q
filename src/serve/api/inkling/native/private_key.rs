//! Ordinary persistence owns a random private key, independently of the cache.
//! Serialize replacement of unusable keys; never derive a key from public data.
use super::archive_root;
use anyhow::{ensure, Context, Result};
use rand::RngCore;
use rustix::fs::{self, AtFlags, Mode, OFlags};
use std::{
    env,
    fs::{File, Metadata, Permissions},
    io::Write,
    os::unix::fs::{MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
};

const KEY: &str = "inkling-archive.key";
const LOCK: &str = ".inkling-archive-key.lock";
const PENDING: &str = ".inkling-archive-key.pending";
const READ: OFlags = OFlags::RDONLY
    .union(OFlags::NOFOLLOW)
    .union(OFlags::NONBLOCK)
    .union(OFlags::CLOEXEC);

struct State {
    path: PathBuf,
    directory: File,
}

impl State {
    fn open(archive: &Path, create: bool) -> Result<Option<Self>> {
        // Match setup's default state root. The global CLI --state-root is
        // not currently propagated into the ordinary native adapters.
        let home = env::var_os("HOME")
            .filter(|home| !home.is_empty())
            .context("HOME is unavailable for the persistence key")?;
        let home = Path::new(&home);
        ensure!(home.is_absolute(), "hf2q state root must be absolute");
        let parent = home.canonicalize()?;
        let path = parent.join(".hf2q");
        ensure!(
            !archive_root(&path)?
                .join(KEY)
                .starts_with(archive_root(archive)?),
            "keep Inkling recovery key outside the archive"
        );
        let parent = File::from(fs::open(&parent, READ | OFlags::DIRECTORY, Mode::empty())?);
        let created = if create {
            match fs::mkdirat(&parent, ".hf2q", Mode::from_raw_mode(0o700)) {
                Ok(()) => true,
                Err(rustix::io::Errno::EXIST) => false,
                Err(error) => return Err(error.into()),
            }
        } else {
            false
        };
        let directory = match fs::openat(&parent, ".hf2q", READ | OFlags::DIRECTORY, Mode::empty())
        {
            Ok(fd) => File::from(fd),
            Err(rustix::io::Errno::NOENT) if !create => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let state = Self { path, directory };
        state.check()?;
        if created {
            state
                .directory
                .set_permissions(Permissions::from_mode(0o700))?;
            state.directory.sync_all()?;
            parent.sync_all()?;
            state.check()?;
        }
        Ok(Some(state))
    }

    fn check(&self) -> Result<()> {
        let meta = self.directory.metadata()?;
        let named = self.path.symlink_metadata()?;
        ensure!(
            meta.is_dir()
                && meta.uid() == rustix::process::geteuid().as_raw()
                && meta.mode() & 0o022 == 0
                && named.is_dir()
                && same_inode(&meta, &named),
            "unsafe or changed hf2q state directory"
        );
        Ok(())
    }

    fn named(&self, name: &str, expected: &Metadata) -> Result<()> {
        self.check()?;
        let current = self.path.join(name).symlink_metadata()?;
        ensure!(
            private(&current) && same_inode(expected, &current),
            "private persistence file changed"
        );
        Ok(())
    }

    fn read(&self) -> Result<Option<[u8; 32]>> {
        self.check()?;
        let path = self.path.join(KEY);
        let before = match path.symlink_metadata() {
            Ok(meta) => meta,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        if !private(&before) || before.len() != 32 {
            return Ok(None);
        }
        let Some(bytes) = crate::core::bounded_file::read_bounded_regular_nofollow(&path, 32)?
        else {
            return Ok(None);
        };
        self.named(KEY, &before)?;
        let key: [u8; 32] = bytes
            .as_slice()
            .try_into()
            .context("invalid persistence key length")?;
        Ok((key != [0; 32]).then_some(key))
    }

    fn lock(&self) -> Result<File> {
        let file = match fs::openat(
            &self.directory,
            LOCK,
            OFlags::RDWR | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::from_raw_mode(0o600),
        ) {
            Ok(fd) => {
                let file = File::from(fd);
                file.set_permissions(Permissions::from_mode(0o600))?;
                file.sync_all()?;
                self.directory.sync_all()?;
                file
            }
            Err(rustix::io::Errno::EXIST) => File::from(fs::openat(
                &self.directory,
                LOCK,
                OFlags::RDWR | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            )?),
            Err(error) => return Err(error.into()),
        };
        let meta = file.metadata()?;
        ensure!(
            private(&meta) && meta.len() == 0,
            "unsafe persistence key lock"
        );
        file.try_lock().context("persistence key is in use")?;
        self.named(LOCK, &meta)?;
        Ok(file)
    }

    fn clear_pending(&self) -> Result<()> {
        match fs::unlinkat(&self.directory, PENDING, AtFlags::empty()) {
            Ok(()) | Err(rustix::io::Errno::NOENT) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }
}

fn same_inode(a: &Metadata, b: &Metadata) -> bool {
    a.dev() == b.dev() && a.ino() == b.ino()
}

fn private(meta: &Metadata) -> bool {
    meta.is_file()
        && meta.uid() == rustix::process::geteuid().as_raw()
        && meta.nlink() == 1
        && meta.mode() & 0o7777 == 0o600
}

pub(super) fn preview(archive: &Path) -> Result<()> {
    // Missing or unusable key bytes need no repair during info: serve can
    // replace them under the lock. Do not create even a directory or lock.
    State::open(archive, false)?;
    Ok(())
}

pub(super) fn prepare(archive: &Path) -> Result<[u8; 32]> {
    let state = State::open(archive, true)?.context("missing hf2q state directory")?;
    let lock = state.lock()?;
    if let Some(key) = state.read().ok().flatten() {
        return Ok(key);
    }
    // Missing, unreadable, malformed or non-private keys are replaceable cache
    // authority. Existing frames then authenticate as misses, not requests.
    state.clear_pending()?;
    let result = (|| -> Result<[u8; 32]> {
        let mut pending = File::from(fs::openat(
            &state.directory,
            PENDING,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::from_raw_mode(0o600),
        )?);
        pending.set_permissions(Permissions::from_mode(0o600))?;
        let mut key = [0; 32];
        rand::rngs::OsRng
            .try_fill_bytes(&mut key)
            .context("OS randomness unavailable")?;
        ensure!(key != [0; 32], "invalid random persistence key");
        pending.write_all(&key)?;
        pending.sync_all()?;
        state.named(LOCK, &lock.metadata()?)?;
        // Recheck after preparing the replacement, including writers that
        // created a usable key while this process was acquiring the lock.
        if let Some(active) = state.read().ok().flatten() {
            return Ok(active);
        }
        match state.path.join(KEY).symlink_metadata() {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                // First publication must never overwrite a concurrent key.
                fs::linkat(
                    &state.directory,
                    PENDING,
                    &state.directory,
                    KEY,
                    AtFlags::empty(),
                )?;
            }
            Ok(_) => fs::renameat(&state.directory, PENDING, &state.directory, KEY)?,
            Err(error) => return Err(error.into()),
        }
        Ok(key)
    })();
    state.clear_pending()?;
    state.directory.sync_all()?;
    let key = result?;
    state.named(LOCK, &lock.metadata()?)?;
    ensure!(
        state.read()? == Some(key),
        "persistence key publication changed"
    );
    Ok(key)
}

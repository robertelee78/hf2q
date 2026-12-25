//! Descriptor-relative, no-follow filesystem operations shared by resolver and publisher.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

use rustix::fs::{self as rfs, AtFlags, Mode, OFlags};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{invalid, io, validate_name, BundleFileRecord, SplitArtifactError};
use crate::core::no_replace::rename_no_replace;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Identity {
    pub device: u64,
    pub inode: u64,
    pub owner: u32,
    pub mode: u32,
    pub links: u64,
    pub bytes: u64,
    pub modified: (i64, i64),
    pub changed: (i64, i64),
}

impl Identity {
    pub(crate) fn of(metadata: &fs::Metadata) -> Self {
        Self {
            device: metadata.dev(),
            inode: metadata.ino(),
            owner: metadata.uid(),
            mode: metadata.mode(),
            links: metadata.nlink(),
            bytes: metadata.len(),
            modified: (metadata.mtime(), metadata.mtime_nsec()),
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        }
    }

    pub(crate) fn same_inode(&self, other: &Self) -> bool {
        self.device == other.device
            && self.inode == other.inode
            && self.owner == other.owner
            && self.mode == other.mode
    }
}

/// macOS writes `._NAME` beside `NAME` on a disk that cannot store extended
/// attributes. The file begins with the AppleDouble magic and is small.
pub(crate) const APPLE_DOUBLE_PREFIX: &str = "._";
pub(crate) const APPLE_DOUBLE_MAGIC: [u8; 4] = [0x00, 0x05, 0x16, 0x07];
pub(crate) const MAX_APPLE_DOUBLE_BYTES: u64 = 1 << 20;

pub(crate) struct Directory {
    pub(crate) file: File,
    pub(crate) path: PathBuf,
    pub(crate) identity: Identity,
}

impl Directory {
    /// Canonicalizes parent aliases; it does not claim to prohibit all aliases.
    pub(crate) fn open_root(path: &Path) -> Result<Self, SplitArtifactError> {
        let canonical = path.canonicalize().map_err(|e| io(path, e))?;
        let file = File::from(
            rfs::open(
                &canonical,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|e| io(&canonical, e.into()))?,
        );
        Self::from_file(file, canonical, None)
    }

    fn from_file(
        file: File,
        path: PathBuf,
        device: Option<u64>,
    ) -> Result<Self, SplitArtifactError> {
        let metadata = file.metadata().map_err(|e| io(&path, e))?;
        if !metadata.is_dir()
            || metadata.uid() != rustix::process::geteuid().as_raw()
            || device.is_some_and(|dev| dev != metadata.dev())
        {
            return Err(invalid(format!(
                "split directory is not owned and on the same filesystem: {}",
                path.display()
            )));
        }
        Ok(Self {
            file,
            path,
            identity: Identity::of(&metadata),
        })
    }

    pub(crate) fn child(&self, name: &str) -> Result<Self, SplitArtifactError> {
        validate_name(name)?;
        let path = self.path.join(name);
        let file = File::from(
            rfs::openat(
                &self.file,
                name,
                OFlags::RDONLY
                    | OFlags::DIRECTORY
                    | OFlags::NOFOLLOW
                    | OFlags::NONBLOCK
                    | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|e| io(&path, e.into()))?,
        );
        Self::from_file(file, path, Some(self.identity.device))
    }

    pub(crate) fn ensure_child(&self, name: &str) -> Result<Self, SplitArtifactError> {
        validate_name(name)?;
        let created = match rfs::mkdirat(&self.file, name, Mode::from_raw_mode(0o700)) {
            Ok(()) => {
                self.sync()?;
                true
            }
            Err(rustix::io::Errno::EXIST) => false,
            Err(e) => return Err(io(&self.path.join(name), e.into())),
        };
        let child = self.child(name)?;
        // `mkdirat`'s mode is filtered by the umask, and a disk with no
        // permission bits (the exFAT of many external drives) reports its
        // mount's own mode whatever was asked for. Ask through the descriptor we already hold,
        // which `from_file` has checked is ours and on this device; a failure
        // is a real fault, a mode the disk cannot store is not. What protects a
        // split set is those descriptor-relative opens, the device check and
        // the single reserved name, not this mode.
        if created && child.identity.mode & 0o7777 != 0o700 {
            crate::core::mode_support::make_private(&child.file, 0o700)
                .map_err(|e| io(&child.path, e))?;
            return self.child(name);
        }
        // A directory that was already there is checked, never changed: its
        // mode is its owner's choice, and on a disk that keeps no permissions
        // there is nothing to change anyway.
        if !created
            && crate::core::mode_support::others_can_read(&child.file, child.identity.mode)
        {
            return Err(SplitArtifactError::Invalid(format!(
                "reserved directory {} can be read by the other users of this Mac",
                child.path.display()
            )));
        }
        Ok(child)
    }

    pub(crate) fn create_child(&self, name: &str) -> Result<Self, SplitArtifactError> {
        validate_name(name)?;
        rfs::mkdirat(&self.file, name, Mode::from_raw_mode(0o700))
            .map_err(|e| io(&self.path.join(name), e.into()))?;
        self.child(name)
    }

    pub(crate) fn sync(&self) -> Result<(), SplitArtifactError> {
        self.file.sync_all().map_err(|e| io(&self.path, e))
    }

    pub(crate) fn validate_root(&self) -> Result<(), SplitArtifactError> {
        let current = Self::open_root(&self.path)?;
        if current.path != self.path || !self.identity.same_inode(&current.identity) {
            return Err(invalid("split parent directory was substituted"));
        }
        Ok(())
    }

    pub(crate) fn validate_child(&self, parent: &Self) -> Result<(), SplitArtifactError> {
        let name = self
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| invalid("invalid directory leaf"))?;
        let current = parent.child(name)?;
        if !self.identity.same_inode(&current.identity) {
            return Err(invalid("split directory inode was substituted"));
        }
        Ok(())
    }

    pub(crate) fn open_file(&self, name: &str) -> Result<OpenedFile, SplitArtifactError> {
        self.open_file_inner(name, false)
    }

    /// Public commit markers may be atomically detached after open. No model
    /// payload, manifest, or recovery authority uses this relaxed namespace rule.
    pub(crate) fn open_snapshot_file(&self, name: &str) -> Result<OpenedFile, SplitArtifactError> {
        self.open_file_inner(name, true)
    }

    fn open_file_inner(
        &self,
        name: &str,
        snapshot: bool,
    ) -> Result<OpenedFile, SplitArtifactError> {
        validate_name(name)?;
        let path = self.path.join(name);
        let file = File::from(
            rfs::openat(
                &self.file,
                name,
                OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|e| io(&path, e.into()))?,
        );
        let metadata = file.metadata().map_err(|e| io(&path, e))?;
        if !metadata.is_file()
            || metadata.uid() != self.identity.owner
            || metadata.dev() != self.identity.device
            || if snapshot {
                metadata.nlink() > 1
            } else {
                metadata.nlink() != 1
            }
        {
            return Err(invalid(format!(
                "split member is not one owned same-filesystem regular file: {}",
                path.display()
            )));
        }
        let opened = OpenedFile {
            file,
            path,
            identity: Identity::of(&metadata),
        };
        if !snapshot {
            opened.validate_at(self)?;
        }
        Ok(opened)
    }

    pub(crate) fn create_file(
        &self,
        name: &str,
        bytes: &[u8],
    ) -> Result<OpenedFile, SplitArtifactError> {
        validate_name(name)?;
        let path = self.path.join(name);
        let mut file = File::from(
            rfs::openat(
                &self.file,
                name,
                OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::from_raw_mode(0o600),
            )
            .map_err(|e| io(&path, e.into()))?,
        );
        file.write_all(bytes).map_err(|e| io(&path, e))?;
        file.sync_all().map_err(|e| io(&path, e))?;
        self.open_file(name)
    }

    pub(crate) fn names(&self) -> Result<Vec<String>, SplitArtifactError> {
        // Enumeration is pathname-based, but all use/removal is descriptor-relative.
        // Check the enumerated namespace on both sides before trusting its names.
        self.validate_root()?;
        let mut names = Vec::new();
        for entry in fs::read_dir(&self.path).map_err(|e| io(&self.path, e))? {
            let entry = entry.map_err(|e| io(&self.path, e))?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| invalid("non-UTF-8 split member"))?;
            validate_name(&name)?;
            names.push(name);
        }
        self.validate_root()?;
        Ok(names)
    }

    /// The names in this directory that macOS wrote itself beside an entry of
    /// ours, not members of anything hf2q made.
    ///
    /// A disk without extended attributes, such as the exFAT of many external
    /// drives, cannot store an attribute like `com.apple.provenance`, which
    /// macOS attaches to files as they are created. It puts the attribute in a
    /// companion file named `._NAME` instead, 4 KiB and beginning with the
    /// AppleDouble magic, beside files, directories and lock files alike, and
    /// it may appear at any moment after its partner. hf2q accepts such a name
    /// only when all of that holds: the partner `NAME` exists in this same
    /// directory, and the companion is a small regular file that begins with
    /// the magic. Anything else unlisted is still refused.
    pub(crate) fn apple_double_companions(
        &self,
        names: &[String],
    ) -> Result<HashSet<String>, SplitArtifactError> {
        let present: HashSet<&str> = names.iter().map(String::as_str).collect();
        let mut companions = HashSet::new();
        for name in names {
            let Some(partner) = name.strip_prefix(APPLE_DOUBLE_PREFIX) else {
                continue;
            };
            if partner.is_empty() || !present.contains(partner) {
                continue;
            }
            let Ok(mut file) = self.open_file(name) else {
                continue;
            };
            if file.identity.bytes > MAX_APPLE_DOUBLE_BYTES {
                continue;
            }
            let mut magic = [0_u8; 4];
            if std::io::Read::read_exact(&mut file.file, &mut magic).is_ok()
                && magic == APPLE_DOUBLE_MAGIC
            {
                companions.insert(name.clone());
            }
        }
        Ok(companions)
    }

    /// Remove the companion macOS wrote beside a name of ours, if one is still
    /// there. Called after the partner has been removed, so the partner test
    /// cannot apply any more; the magic and the bound size are what identify it,
    /// and the caller has just proved the partner was ours. macOS usually takes
    /// the companion away with its partner, so finding none is the normal case
    /// and not an error.
    pub(crate) fn unlink_apple_double(&self, partner: &str) -> Result<(), SplitArtifactError> {
        let name = format!("{APPLE_DOUBLE_PREFIX}{partner}");
        let Ok(mut file) = self.open_file(&name) else {
            return Ok(());
        };
        if file.identity.bytes > MAX_APPLE_DOUBLE_BYTES {
            return Ok(());
        }
        let mut magic = [0_u8; 4];
        if std::io::Read::read_exact(&mut file.file, &mut magic).is_err() || magic != APPLE_DOUBLE_MAGIC
        {
            return Ok(());
        }
        self.unlink_file(&file)
    }

    pub(crate) fn unlink_file(&self, file: &OpenedFile) -> Result<(), SplitArtifactError> {
        file.validate_at(self)?;
        let name = file
            .path
            .file_name()
            .ok_or_else(|| invalid("missing file leaf"))?;
        rfs::unlinkat(&self.file, name, AtFlags::empty()).map_err(|e| io(&file.path, e.into()))
    }

    pub(crate) fn remove_child(&self, child: &Self) -> Result<(), SplitArtifactError> {
        child.validate_child(self)?;
        let name = child
            .path
            .file_name()
            .ok_or_else(|| invalid("missing directory leaf"))?;
        rfs::unlinkat(&self.file, name, AtFlags::REMOVEDIR).map_err(|e| io(&child.path, e.into()))
    }

    pub(crate) fn rename(
        &self,
        name: &str,
        destination: &Self,
        new_name: &str,
        no_replace: bool,
    ) -> Result<(), SplitArtifactError> {
        validate_name(name)?;
        validate_name(new_name)?;
        if no_replace {
            rename_no_replace(
                &self.file,
                name.as_ref(),
                &destination.file,
                new_name.as_ref(),
            )
        } else {
            rfs::renameat(&self.file, name, &destination.file, new_name)
        }
        .map_err(|e| io(&destination.path.join(new_name), e.into()))
    }
}

pub(crate) struct OpenedFile {
    pub(crate) file: File,
    pub(crate) path: PathBuf,
    pub(crate) identity: Identity,
}

impl OpenedFile {
    pub(crate) fn validate(&self) -> Result<(), SplitArtifactError> {
        let now = self.file.metadata().map_err(|e| io(&self.path, e))?;
        if Identity::of(&now) != self.identity {
            return Err(invalid("split member changed while retained"));
        }
        Ok(())
    }

    pub(crate) fn validate_snapshot(&self) -> Result<(), SplitArtifactError> {
        let now = Identity::of(&self.file.metadata().map_err(|e| io(&self.path, e))?);
        if now == self.identity {
            return Ok(());
        }
        if self.identity.links == 1
            && now.links == 0
            && self.identity.same_inode(&now)
            && self.identity.bytes == now.bytes
            && self.identity.modified == now.modified
        {
            return Ok(());
        }
        Err(invalid(
            "public split descriptor content changed while retained",
        ))
    }

    pub(crate) fn validate_at(&self, parent: &Directory) -> Result<(), SplitArtifactError> {
        self.validate()?;
        let name = self
            .path
            .file_name()
            .ok_or_else(|| invalid("missing member leaf"))?;
        let stat = rfs::statat(&parent.file, name, AtFlags::SYMLINK_NOFOLLOW)
            .map_err(|e| io(&self.path, e.into()))?;
        if stat.st_dev as u64 != self.identity.device
            || stat.st_ino as u64 != self.identity.inode
            || stat.st_mode as u32 != self.identity.mode
            || stat.st_nlink as u64 != 1
        {
            return Err(invalid("split member pathname was substituted"));
        }
        Ok(())
    }

    pub(crate) fn read_bounded(&self, limit: u64) -> Result<Vec<u8>, SplitArtifactError> {
        self.read_bounded_inner(limit, false)
    }

    pub(crate) fn read_snapshot_bounded(&self, limit: u64) -> Result<Vec<u8>, SplitArtifactError> {
        self.read_bounded_inner(limit, true)
    }

    fn read_bounded_inner(
        &self,
        limit: u64,
        snapshot: bool,
    ) -> Result<Vec<u8>, SplitArtifactError> {
        if self.identity.bytes == 0 || self.identity.bytes > limit {
            return Err(invalid("split document exceeds its nonempty size bound"));
        }
        let mut bytes = vec![0; self.identity.bytes as usize];
        self.file
            .read_exact_at(&mut bytes, 0)
            .map_err(|e| io(&self.path, e))?;
        if snapshot {
            self.validate_snapshot()?;
        } else {
            self.validate()?;
        }
        Ok(bytes)
    }

    pub(crate) fn check_record(&self, record: &BundleFileRecord) -> Result<(), SplitArtifactError> {
        record.validate()?;
        if self.identity.bytes != record.bytes {
            return Err(invalid("split member size does not match its declaration"));
        }
        Ok(())
    }

    pub(crate) fn read_binding(
        &self,
        record: &BundleFileRecord,
        limit: u64,
    ) -> Result<Vec<u8>, SplitArtifactError> {
        self.check_record(record)?;
        let bytes = self.read_bounded(limit)?;
        if hex::encode(Sha256::digest(&bytes)) != record.sha256 {
            return Err(invalid("split document binding digest mismatch"));
        }
        Ok(bytes)
    }
}

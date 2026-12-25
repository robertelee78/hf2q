//! Giving a finished file its public name without replacing another one.
//!
//! APFS does this in one step (`renameat` with `NOREPLACE`). exFAT has no such
//! rename, no hard links and no clones, and answers `ENOTSUP`. There, look
//! first and then rename.
//!
//! Between the look and the rename another program could create the same name
//! and lose its file. A second hf2q that converts to that name waits for the
//! conversion lock, so it cannot. Steering files, importance matrices and shell
//! completions take no lock: there, two runs that write the same new name in
//! the same instant, on such a disk, leave the last.

use std::ffi::OsStr;
use std::os::fd::AsFd;
use std::path::Path;

use rustix::fs::{renameat, renameat_with, statat, AtFlags, RenameFlags, CWD};
use rustix::io::Errno;
use tempfile::{PathPersistError, TempPath};

/// Whether the disk lacks the operation, as opposed to refusing this one.
pub(crate) fn unsupported(error: &std::io::Error) -> bool {
    error.raw_os_error().is_some_and(|code| {
        [libc::ENOTSUP, libc::EOPNOTSUPP, libc::ENOSYS, libc::EINVAL].contains(&code)
    })
}

/// Rename `name` to `new_name`. A `new_name` that is there already, of any
/// kind and also as a dangling link, is refused with `EXIST` on every disk.
pub(crate) fn rename_no_replace<A: AsFd, B: AsFd>(
    from: A,
    name: &OsStr,
    to: B,
    new_name: &OsStr,
) -> Result<(), Errno> {
    match renameat_with(&from, name, &to, new_name, RenameFlags::NOREPLACE) {
        Err(error) if unsupported(&error.into()) => {}
        done => return done,
    }
    match statat(&to, new_name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(_) => Err(Errno::EXIST),
        Err(Errno::NOENT) => renameat(&from, name, &to, new_name),
        Err(error) => Err(error),
    }
}

/// `TempPath::persist_noclobber`, also on a disk where that cannot work.
pub(crate) fn persist_no_replace(
    temporary: TempPath,
    path: impl AsRef<Path>,
) -> Result<(), PathPersistError> {
    let new = path.as_ref();
    let failed = match temporary.persist_noclobber(new) {
        Err(failed) if unsupported(&failed.error) => failed,
        done => return done,
    };
    match rename_no_replace(CWD, failed.path.as_os_str(), CWD, new.as_os_str()) {
        Ok(()) => {
            // The name is gone; there is nothing left to delete.
            let _ = failed.path.keep();
            Ok(())
        }
        Err(error) => Err(PathPersistError {
            error: error.into(),
            path: failed.path,
        }),
    }
}

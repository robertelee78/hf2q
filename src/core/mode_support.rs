//! Making a directory or file private, on disks that have no permissions.
//!
//! Many external drives are exFAT or FAT32. Those filesystems store no owner
//! and no permission bits of their own: `chmod` succeeds and changes nothing,
//! and the mount reports a mode it chose. On the exFAT volume measured here
//! that mode is 0700 for files and folders alike, and the mount also carries
//! `MNT_IGNORE_OWNERSHIP`, which makes every file belong to whoever asks, so
//! an owner-only mode protects nothing between users there. Other mounts
//! report 0777, where the bits say the same thing outright. hf2q must work on
//! all of them, so every place that makes something private asks the same two
//! questions: did the change fail (a real error), and can another user of this
//! Mac read the result (if so, the disk keeps nothing private and the user is
//! told once). The exact mode is not the question.

use std::os::unix::io::AsFd;
use std::path::Path;

use std::os::unix::io::AsRawFd;

use rustix::fs::{fchmod, fstat, Mode};

/// What asking a disk to make something private achieved.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Privacy {
    /// Only this user can read it, now or already.
    Private,
    /// The disk cannot keep it from the other users of this Mac, either
    /// because the mode grants them access or because the mount ignores
    /// ownership, which makes every file belong to whoever asks.
    NotPossibleHere,
}

/// Whether the volume behind `file` enforces ownership at all. A volume
/// mounted with `MNT_IGNORE_OWNERSHIP`, which is how macOS mounts exFAT and
/// FAT32 drives, presents every file as the asking user's, so a mode that
/// grants only the owner still grants it to everyone. `None` when the mount
/// cannot be read; the caller then judges by the mode alone.
fn ownership_enforced<F: AsFd>(file: &F) -> Option<bool> {
    // SAFETY: `fstatfs` fills the zeroed struct for an open descriptor.
    let stat = unsafe {
        let mut stat = std::mem::zeroed::<libc::statfs>();
        let fd = file.as_fd().as_raw_fd();
        (libc::fstatfs(fd, &mut stat) == 0).then_some(stat)
    }?;
    Some(stat.f_flags & libc::MNT_IGNORE_OWNERSHIP as u32 == 0)
}

/// Set `mode` on an open directory or file and read it back. The descriptor is
/// the one the caller already holds, so no path is resolved a second time and
/// nothing else on the disk is touched. An error means the change itself
/// failed; that is a real fault and stays one. The answer is `Private` only
/// when the result grants nothing to group or other AND the volume enforces
/// ownership, which is what privacy between the users of one Mac means. The
/// exact mode asked for does not have to come back.
pub(crate) fn make_private<F: AsFd>(file: &F, mode: u32) -> std::io::Result<Privacy> {
    let current = fstat(file)?.st_mode as u32;
    if current & 0o7777 != mode {
        fchmod(file, Mode::from_raw_mode(mode as rustix::fs::RawMode))?;
    }
    let after = fstat(file)?.st_mode as u32;
    let owner_only = after & 0o077 == 0;
    // When the mount cannot be read, assume it does not enforce ownership, so
    // the user is told rather than reassured on a guess.
    let enforced = ownership_enforced(file).unwrap_or(false);
    Ok(match owner_only && enforced {
        true => Privacy::Private,
        false => Privacy::NotPossibleHere,
    })
}

/// The filesystem's own name for `path`, such as `exfat`, `msdos` or `apfs`.
/// `None` when it cannot be read; the caller then says nothing about it.
pub(crate) fn filesystem_name(path: &Path) -> Option<String> {
    let c_path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: `statfs` fills the zeroed struct, and `f_fstypename` is a C string.
    let stat = unsafe {
        let mut stat = std::mem::zeroed::<libc::statfs>();
        (libc::statfs(c_path.as_ptr(), &mut stat) == 0).then_some(stat)
    }?;
    let name = unsafe { std::ffi::CStr::from_ptr(stat.f_fstypename.as_ptr()) };
    Some(name.to_string_lossy().into_owned())
}

/// The one line a user gets when their disk cannot keep saved text private.
/// It names the disk format, because that is what they would have to change.
pub(crate) fn not_private_notice(path: &Path, what: &str) -> String {
    match filesystem_name(path) {
        Some(name) => format!(
            "{what} in {} can be read by the other users of this Mac: that disk, formatted \
             {name}, either keeps no file permissions or is mounted with ownership ignored. \
             Keep them on a disk that does, such as APFS or HFS+, to keep them to yourself.",
            path.display()
        ),
        None => format!(
            "{what} in {} can be read by the other users of this Mac: that disk either keeps \
             no file permissions or is mounted with ownership ignored. Keep them on a disk \
             that does, such as APFS or HFS+, to keep them to yourself.",
            path.display()
        ),
    }
}

/// The same question for a directory hf2q created itself, such as one of its
/// own transaction roots, where no descriptor is at hand. It opens the
/// directory once with `O_NOFOLLOW` and works through that descriptor, so a
/// name swapped in afterwards cannot redirect the change. Never use it on
/// something the user owns: setting a mode is a change, and hf2q only changes
/// its own.
pub(crate) fn make_private_path(path: &Path, mode: u32) -> std::io::Result<Privacy> {
    let directory = rustix::fs::open(
        path,
        rustix::fs::OFlags::DIRECTORY | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )?;
    make_private(&directory, mode)
}

/// Whether another user of this Mac could write to something with this mode,
/// given a disk that enforces ownership. On a mount that ignores ownership the
/// answer is no: every mode there is advisory, so refusing would stop hf2q
/// without protecting anything, and the notice above is what tells the user.
/// An unreadable mount is treated as enforcing, so the caller still refuses.
pub(crate) fn others_can_write<F: AsFd>(file: &F, mode: u32) -> bool {
    mode & 0o022 != 0 && ownership_enforced(file).unwrap_or(true)
}

/// Whether another user of this Mac could read something with this mode, on
/// the same terms as `others_can_write`. Used where hf2q only checks and does
/// not change a mode, because changing it would invalidate an identity the
/// caller already captured.
pub(crate) fn others_can_read<F: AsFd>(file: &F, mode: u32) -> bool {
    mode & 0o077 != 0 && ownership_enforced(file).unwrap_or(true)
}

//! The URL handed to AVFoundation is never a user URL. Reserve private local
//! backing first, then drop the only writable descriptor before either pass.
use super::{check, mp4, Cancel, Metadata, Refusal};
use base64::{engine::general_purpose::STANDARD, Engine};
use sha2::{Digest, Sha256};
use std::{
    fs::{OpenOptions, Permissions},
    io::Write,
    os::{
        fd::AsRawFd,
        unix::fs::{OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
};

pub(super) struct File {
    path: PathBuf,
    _directory: tempfile::TempDir,
}
impl File {
    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

pub(super) struct Pending {
    writer: std::fs::File,
    file: File,
    len: usize,
}

pub(super) fn reserve(len: usize) -> Result<Pending, Refusal> {
    let directory = tempfile::Builder::new()
        .permissions(Permissions::from_mode(0o700))
        .tempdir_in("/private/tmp")
        .map_err(|_| Refusal::Capacity)?;
    let path = directory.path().join("source.mp4");
    let writer = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&path)
        .map_err(|_| Refusal::Capacity)?;
    let mut store = libc::fstore_t {
        fst_flags: libc::F_ALLOCATEALL,
        fst_posmode: libc::F_PEOFPOSMODE,
        fst_offset: 0,
        fst_length: len as libc::off_t,
        fst_bytesalloc: 0,
    };
    // SAFETY: the new empty file is open and store is writable for the entire call.
    let rc = unsafe { libc::fcntl(writer.as_raw_fd(), libc::F_PREALLOCATE, &mut store) };
    if rc < 0 || store.fst_bytesalloc < len as libc::off_t {
        return Err(Refusal::Capacity);
    }
    Ok(Pending {
        writer,
        file: File {
            path,
            _directory: directory,
        },
        len,
    })
}
impl Pending {
    pub(super) fn write(
        mut self,
        encoded: &str,
        cancelled: Cancel<'_>,
    ) -> Result<(File, Metadata, [u8; 32]), Refusal> {
        check(cancelled)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(self.len)
            .map_err(|_| Refusal::Capacity)?;
        bytes.resize(self.len, 0);
        let mut filled = 0;
        let mut digest = Sha256::new();
        // Every chunk except the last ends on a complete, unpadded quartet.
        for chunk in encoded.as_bytes().chunks(64 * 1024) {
            check(cancelled)?;
            let n = STANDARD
                .decode_slice(chunk, &mut bytes[filled..])
                .map_err(|_| Refusal::Invalid)?;
            let decoded = &bytes[filled..filled + n];
            digest.update(decoded);
            check(cancelled)?;
            self.writer
                .write_all(decoded)
                .map_err(|_| Refusal::Capacity)?;
            filled += n;
        }
        drop(self.writer);
        check(cancelled)?;
        let meta = mp4::inspect(&bytes, cancelled)?;
        Ok((self.file, meta, digest.finalize().into()))
    }
}

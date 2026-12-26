//! Where `--imatrix-out` may write.
//!
//! The matrix is written before the model, so a path that is also an input or
//! an output of the same convert would destroy a file the user still needs.
//! Two rules prevent that, checked before the work starts: the path is no
//! other file of this convert, and an existing file is replaced only if it is
//! an imatrix itself. The new file is put in place whole, so an existing one
//! is never left empty or half written.

use std::ffi::OsString;
use std::io;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};

use anyhow::Context as _;

use crate::core::split_artifact::{SPLIT_GENERATIONS_DIR, SPLIT_TRANSACTIONS_DIR};
use crate::quantize::imatrix::gguf_writer::{KV_KEY_TYPE, KV_VALUE_TYPE};

/// The files of one convert that `--imatrix-out` must stay away from.
pub(crate) struct Others<'a> {
    /// The model and, if one is written beside it, the projector.
    pub(crate) outputs: Vec<PathBuf>,
    pub(crate) imatrix: Option<&'a Path>,
    pub(crate) corpus: Option<&'a str>,
    pub(crate) source: &'a Path,
}

/// Files that hf2q writes beside an output, by what follows the output's name.
const COMPANIONS: [&str; 6] = [
    ".receipt.json",
    ".tensor-conversion.json",
    ".pair.lock",
    ".conversion-operation.pair.lock",
    ".pair.txn.json",
    ".pair.intent.json",
];

/// Refuse a resolved path that is another file of this convert, however it was
/// spelled: relative, with `..`, in other case, or through a symbolic or hard
/// link.
pub(crate) fn refuse_overlap(path: &Path, others: &Others) -> anyhow::Result<()> {
    let refuse = |other: &Path, what: &str| -> anyhow::Result<()> {
        anyhow::ensure!(
            !same_file(path, &real_path(other)?),
            "--imatrix-out {} is the same file as {}, {what}; give --imatrix-out a path of its own",
            path.display(),
            other.display()
        );
        Ok(())
    };
    if let Some(imatrix) = others.imatrix {
        refuse(imatrix, "the --imatrix file")?;
    }
    if let Some(corpus) = others
        .corpus
        .and_then(|name| name.strip_prefix("user-file:"))
    {
        refuse(Path::new(corpus), "the --imatrix-corpus file")?;
    }
    for output in &others.outputs {
        refuse(output, "an output of this convert")?;
        for suffix in COMPANIONS {
            let mut name = OsString::from(output);
            name.push(suffix);
            refuse(Path::new(&name), "a file hf2q keeps beside its output")?;
        }
        for directory in [SPLIT_GENERATIONS_DIR, SPLIT_TRANSACTIONS_DIR] {
            let reserved = output.with_file_name(directory);
            anyhow::ensure!(
                !path.starts_with(real_path(&reserved)?),
                "--imatrix-out {} is inside {}, which hf2q keeps for its outputs; \
                 give --imatrix-out a path of its own",
                path.display(),
                reserved.display()
            );
        }
    }
    // Only an existing file is one of the source's; a new one may go there.
    anyhow::ensure!(
        may_replace(path)? || !path.starts_with(real_path(others.source)?),
        "--imatrix-out {} is a file of the source model in {}; give --imatrix-out a path of its own",
        path.display(),
        others.source.display()
    );
    Ok(())
}

/// Refuse an existing file that is no imatrix, and with `no_clobber` any.
/// Asked before the work starts and again before the file gets its name.
pub(crate) fn refuse_existing(path: &Path, no_clobber: bool) -> anyhow::Result<()> {
    anyhow::ensure!(
        !no_clobber || std::fs::symlink_metadata(path).is_err(),
        "--imatrix-out {} already exists and this convert replaces no files; \
         name a new file, or move the old one",
        path.display()
    );
    anyhow::ensure!(
        may_replace(path)?,
        "--imatrix-out {} already exists and is not an imatrix file; name a new file",
        path.display()
    );
    anyhow::ensure!(
        std::fs::metadata(path).is_err()
            || rustix::fs::access(path, rustix::fs::Access::WRITE_OK).is_ok(),
        "--imatrix-out {} already exists and you may not change it; name a new file",
        path.display()
    );
    Ok(())
}

/// Whether nothing would be lost at `path` but an earlier imatrix.
fn may_replace(path: &Path) -> anyhow::Result<bool> {
    let found = match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(true),
        Err(error) => anyhow::bail!("--imatrix-out {}: {error}", path.display()),
        Ok(found) => found,
    };
    let is_imatrix = || {
        mlx_native::gguf::GgufFile::open(path)
            .is_ok_and(|file| file.metadata_string(KV_KEY_TYPE) == Some(KV_VALUE_TYPE))
    };
    Ok(found.is_file() && is_imatrix())
}

/// Let `write` fill a new file and give it its name only when it is complete.
pub(crate) fn publish(
    path: &Path,
    no_clobber: bool,
    write: impl FnOnce(&Path) -> Result<(), super::ConvertError>,
) -> Result<(), super::ConvertError> {
    let parent = path.parent().unwrap_or(Path::new("/"));
    let old = std::fs::metadata(path).ok();
    // A new file gets the usual mode; a replaced one keeps its own.
    let mode = if old.is_some() { 0o600 } else { 0o666 };
    let temporary = tempfile::Builder::new()
        .prefix(".hf2q-imatrix-")
        .permissions(std::fs::Permissions::from_mode(mode))
        .tempfile_in(parent)?
        .into_temp_path();
    write(&temporary)?;
    std::fs::File::open(&temporary)?.sync_all()?;
    if let Some(old) = old {
        std::fs::set_permissions(&temporary, old.permissions())?;
    }
    // Computing the matrix can take an hour; the path may be in use by now.
    refuse_existing(path, no_clobber).map_err(io::Error::other)?;
    if no_clobber {
        crate::core::no_replace::persist_no_replace(temporary, path)
            .map_err(|error| error.error)?;
    } else {
        temporary.persist(path).map_err(|error| error.error)?;
    }
    Ok(())
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(a), Ok(b)) => (a.dev(), a.ino()) == (b.dev(), b.ino()),
        // macOS disks usually ignore case, so two new names that differ only
        // in case are one file.
        (Err(_), Err(_)) => {
            a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
        }
        _ => false,
    }
}

/// `path` without links and `..`, also when its last parts do not exist yet.
///
/// A `..` after a folder that does not exist is an error: where it leads is
/// only known once that folder is there, and the convert may create it.
pub(crate) fn real_path(path: &Path) -> anyhow::Result<PathBuf> {
    fn walk(path: &Path, links: u32) -> Option<PathBuf> {
        if let Ok(real) = path.canonicalize() {
            return Some(real);
        }
        let parent = path.parent()?;
        if let Ok(target) = std::fs::read_link(path) {
            return walk(&parent.join(target), links.checked_sub(1)?);
        }
        match path.components().next_back()? {
            Component::Normal(name) => Some(walk(parent, links)?.join(name)),
            _ => None,
        }
    }
    walk(&std::env::current_dir()?.join(path), 32).with_context(|| {
        format!(
            "{} goes through a folder that does not exist, or links in a circle",
            path.display()
        )
    })
}

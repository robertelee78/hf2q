//! Whole-file SHA-256 for large immutable members, remembered across launches.
//!
//! A receipt is reused only for the same device, inode, length, mode, mtime
//! and ctime, to the nanosecond. Any write, replacement or rename changes one
//! of them, so a changed member is always read again in full. Receipts are a
//! local optimization: a missing, malformed or unwritable one costs a read.
use super::{StableFileIdentity, StableRegularFile};
use sha2::{Digest, Sha256};
use std::io::{Error, Result, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DIRECTORY: &str = "digests-v1";
const READERS: usize = 8;
// A coarse filesystem clock can give a second write the same timestamp.
const SETTLED: u64 = 2;

fn key(id: &StableFileIdentity) -> String {
    format!(
        "{}:{}:{}:{}:{}.{:09}:{}.{:09}",
        id.device, id.inode, id.length, id.mode, id.mtime, id.mtime_nsec, id.ctime, id.ctime_nsec
    )
}

fn receipt(root: &Path, key: &str) -> PathBuf {
    root.join(DIRECTORY).join(hex::encode(Sha256::digest(key)))
}

fn recall(root: &Path, key: &str) -> Option<String> {
    // A damaged receipt is a miss, however large it is.
    let limit = key.len() as u64 + 67;
    let mut text = String::new();
    let file = std::fs::File::open(receipt(root, key)).ok()?;
    std::io::Read::read_to_string(&mut std::io::Read::take(file, limit), &mut text).ok()?;
    let digest = text
        .strip_prefix(key)?
        .strip_prefix('\n')?
        .strip_suffix('\n')?;
    let valid = digest.len() == 64
        && digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    valid.then(|| digest.to_owned())
}

fn remember(root: &Path, id: &StableFileIdentity, digest: &str) -> Result<()> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |t| t.as_secs());
    if id.ctime.max(id.mtime).max(0) as u64 + SETTLED > now {
        return Ok(());
    }
    let key = key(id);
    let path = receipt(root, &key);
    let parent = path.parent().expect("receipt directory");
    std::fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    write!(file, "{key}\n{digest}\n")?;
    file.persist(path).map_err(|e| e.error)?;
    Ok(())
}

/// Digest every member through its retained descriptor. `None` marks a member
/// that changed. Unremembered members are read concurrently; `progress` runs
/// on the calling thread with completed and total bytes that need reading.
pub(crate) fn sha256_members(
    files: &mut [StableRegularFile],
    root: Option<&Path>,
    mut progress: impl FnMut(u64, u64),
) -> Result<Vec<Option<String>>> {
    let mut digests = vec![None; files.len()];
    let mut work = Vec::new();
    for (index, file) in files.iter_mut().enumerate() {
        match root.and_then(|root| recall(root, &key(&file.identity))) {
            Some(digest) if file.descriptor_is_stable()? => digests[index] = Some(digest),
            _ => work.push((index, file)),
        }
    }
    if work.is_empty() {
        return Ok(digests);
    }
    let total: u64 = work.iter().map(|(_, file)| file.identity.length).sum();
    // Pop the longest first: one member can outweigh all the others.
    work.sort_by_key(|(_, file)| file.identity.length);
    let readers = READERS.min(work.len());
    let queue = std::sync::Mutex::new(work);
    let done = AtomicU64::new(0);
    let read = || {
        let mut results = Vec::new();
        loop {
            let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop();
            let Some((index, file)) = next else {
                return results;
            };
            let mut seen = 0;
            let result = file.sha256_with_stability(
                |bytes| {
                    done.fetch_add(bytes - seen, Ordering::Relaxed);
                    seen = bytes;
                },
                StableRegularFile::descriptor_is_stable,
            );
            if let (Some(root), Ok(Some(digest))) = (root, &result) {
                if let Err(error) = remember(root, &file.identity, digest) {
                    tracing::debug!(%error, "could not store a model file digest");
                }
            }
            results.push((index, result));
        }
    };
    progress(0, total);
    let results = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..readers).map(|_| scope.spawn(&read)).collect();
        // Notice completion quickly without printing a line per poll.
        for tick in 1u64.. {
            if handles.iter().all(|h| h.is_finished()) {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
            if tick % 10 == 0 {
                progress(done.load(Ordering::Relaxed).min(total), total);
            }
        }
        progress(done.load(Ordering::Relaxed).min(total), total);
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| Error::other("model file reader panicked"))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    for (index, result) in results.into_iter().flatten() {
        digests[index] = result?;
    }
    Ok(digests)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn open(path: &Path) -> StableRegularFile {
        let file = fs::File::open(path).unwrap();
        let len = file.metadata().unwrap().len();
        StableRegularFile::from_open_file(file, path, len)
            .unwrap()
            .unwrap()
    }

    #[test]
    fn unchanged_members_are_not_read_again_and_changed_ones_always_are() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("cache");
        let paths: Vec<_> = (0..3u8)
            .map(|i| {
                let path = dir.path().join(format!("m{i}"));
                fs::write(&path, vec![i; 3_000_000 + usize::from(i)]).unwrap();
                path
            })
            .collect();
        // ctime cannot be set, so wait out the settling window.
        std::thread::sleep(Duration::from_secs(SETTLED + 1));
        let expected: Vec<_> = paths
            .iter()
            .map(|p| Some(hex::encode(Sha256::digest(fs::read(p).unwrap()))))
            .collect();
        let run = |root: Option<&Path>| {
            let mut files: Vec<_> = paths.iter().map(|p| open(p)).collect();
            let mut last = None;
            let out = sha256_members(&mut files, root, |done, total| last = Some((done, total)));
            (out.unwrap(), last)
        };
        let (out, last) = run(Some(&root));
        assert_eq!((out, last.unwrap().1), (expected.clone(), 9_000_003));
        assert_eq!(run(Some(&root)), (expected.clone(), None));
        assert!(run(None).1.is_some(), "no cache directory must still read");

        // Same length and restored mtime: ctime still exposes the rewrite.
        let modified = fs::metadata(&paths[1]).unwrap().modified().unwrap();
        let changed = vec![9; 3_000_001];
        fs::write(&paths[1], &changed).unwrap();
        fs::File::options()
            .write(true)
            .open(&paths[1])
            .unwrap()
            .set_modified(modified)
            .unwrap();
        let (out, last) = run(Some(&root));
        assert_eq!(last.unwrap().1, 3_000_001);
        assert_eq!(out[1], Some(hex::encode(Sha256::digest(&changed))));

        // Damaged receipts are ignored rather than trusted.
        for entry in fs::read_dir(root.join(DIRECTORY)).unwrap() {
            fs::write(entry.unwrap().path(), "garbage").unwrap();
        }
        let (out, last) = run(Some(&root));
        assert_eq!(last.unwrap().1, 9_000_003);
        assert_eq!(out[0], expected[0]);
    }

    #[test]
    fn a_fresh_member_is_not_remembered_until_its_timestamp_settles() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m");
        fs::write(&path, b"new").unwrap();
        let mut reads = 0;
        sha256_members(&mut [open(&path)], Some(dir.path()), |_, _| reads += 1).unwrap();
        assert!(reads > 0 && !dir.path().join(DIRECTORY).exists());
    }
}

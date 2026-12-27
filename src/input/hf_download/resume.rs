//! Large Hub files over ordinary HTTPS ranges, resumable at any byte.
//!
//! The Hub client's Xet transfer buffers up to 16 GiB behind one stalled
//! connection, waits minutes for it, and starts an interrupted file again at
//! zero. Its `<blob>.incomplete` is written in order, so those bytes are kept
//! here and only the rest is requested.

use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use futures::StreamExt;

use super::{
    download_failed, hub_model_cache_folder, resolve_auth_token, resolve_url, DownloadError,
    HubTransferProgress, TransferEstimator,
};

/// An interrupted machine may not have flushed the newest bytes.
const REDO: u64 = 64 << 20;
/// Ask again from the last received byte after this long without data.
const SILENCE: Duration = Duration::from_secs(8);
/// Short outages are ordinary: keep trying one piece for about a minute.
const ATTEMPTS: u32 = 15;
const PIECE: u64 = 128 << 20;
const TOGETHER: usize = 6;

pub(super) struct Partial<'a> {
    pub(super) cache_dir: &'a Path,
    pub(super) repository: &'a str,
    pub(super) revision: &'a str,
    pub(super) filename: &'a str,
    pub(super) bytes: u64,
    pub(super) sha256: &'a str,
}

impl Partial<'_> {
    pub(super) fn blob(&self) -> PathBuf {
        self.cache_dir
            .join(hub_model_cache_folder(self.repository))
            .join("blobs")
            .join(self.sha256)
    }

    fn incomplete(&self) -> PathBuf {
        self.blob().with_extension("incomplete")
    }

    /// Bytes already on disk for this file.
    pub(super) fn written(&self) -> u64 {
        std::fs::metadata(self.blob())
            .or_else(|_| std::fs::metadata(self.incomplete()))
            .map_or(0, |file| file.len().min(self.bytes))
    }

    /// The Hub client's own lock, so that two processes never write one file.
    /// It ends with the process that holds it.
    fn lock(&self, progress: &mut dyn FnMut(HubTransferProgress)) -> std::io::Result<File> {
        let path = self
            .cache_dir
            .join(".locks")
            .join(hub_model_cache_folder(self.repository))
            .join(format!("{}.lock", self.sha256));
        std::fs::create_dir_all(path.parent().expect("lock directory"))?;
        let file = File::create(path)?;
        let started = Instant::now();
        let mut estimator = TransferEstimator::new();
        loop {
            match rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive) {
                Ok(()) => return Ok(file),
                Err(rustix::io::Errno::WOULDBLOCK) => {}
                Err(error) => return Err(error.into()),
            }
            // Another process is downloading this file: show how far it is.
            progress(self.report(self.written(), started.elapsed(), &mut estimator));
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    /// Complete the blob, keeping any partial file. The caller holds the
    /// returned lock until the snapshot points to it.
    pub(super) fn finish(
        &self,
        progress: &mut dyn FnMut(HubTransferProgress),
    ) -> Result<File, DownloadError> {
        let blob = self.blob();
        let lock = self.lock(progress).map_err(download_failed)?;
        if blob.exists() {
            return Ok(lock);
        }
        let path = self.incomplete();
        std::fs::create_dir_all(path.parent().expect("blob directory")).map_err(download_failed)?;
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path).map_err(download_failed)?;
        // The last part is written again in place: a start without a network
        // must not shorten the file.
        let written = self.written();
        file.set_len(written).map_err(download_failed)?;
        let kept = written.saturating_sub(REDO);
        tracing::info!(file = self.filename, kept, total = self.bytes, "downloading");
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(download_failed)?;
        runtime.block_on(self.append(&mut file, kept, progress))?;
        file.sync_all().map_err(download_failed)?;
        drop(file);
        // Callers check every finished file and discard a bad one. Bytes kept
        // from an earlier run are the likely ones to be bad: check them now,
        // while the file still has its temporary name.
        if written > 0 {
            let digest = crate::core::bounded_file::StableRegularFile::open_operator_path_exact(
                &path, self.bytes,
            )
            .map_err(download_failed)?
            .map(|mut file| file.sha256())
            .transpose()
            .map_err(download_failed)?
            .flatten();
            if digest.as_deref() != Some(self.sha256) {
                std::fs::remove_file(&path).map_err(download_failed)?;
                return Err(DownloadError::DownloadFailed {
                    reason: format!("resumed `{}` failed its checksum and was discarded", self.filename),
                });
            }
        }
        std::fs::rename(&path, &blob).map_err(download_failed)?;
        Ok(lock)
    }

    /// Fetch the rest as ordinary HTTPS ranges, a few at once, written in
    /// order. Each range has its own deadline and retries, so one dead
    /// connection costs seconds and never the bytes behind it.
    async fn append(
        &self,
        file: &mut File,
        mut at: u64,
        progress: &mut dyn FnMut(HubTransferProgress),
    ) -> Result<(), DownloadError> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(SILENCE)
            .user_agent(concat!("hf2q/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(download_failed)?;
        let url = resolve_url(self.repository, self.revision, self.filename)?;
        let token = resolve_auth_token();
        let received = AtomicU64::new(at);
        let started = Instant::now();
        let mut estimator = TransferEstimator::new();
        file.seek(SeekFrom::Start(at)).map_err(download_failed)?;
        let begin = at;
        let ranges = (0..(self.bytes - begin).div_ceil(PIECE)).map(|index| {
            let from = begin + index * PIECE;
            from..(from + PIECE).min(self.bytes)
        });
        let mut pieces = futures::stream::iter(ranges)
            .map(|range| self.piece(&client, url.as_str(), token.as_deref(), range, &received))
            .buffered(TOGETHER);
        let mut tick = tokio::time::interval(Duration::from_millis(500));
        loop {
            tokio::select! {
                piece = pieces.next() => match piece {
                    Some(piece) => {
                        let piece = piece?;
                        file.write_all(&piece).map_err(download_failed)?;
                        at += piece.len() as u64;
                    }
                    None => break,
                },
                _ = tick.tick() => {
                    let seen = received.load(Ordering::Relaxed);
                    progress(self.report(seen, started.elapsed(), &mut estimator));
                }
            }
        }
        progress(self.report(at, started.elapsed(), &mut estimator));
        Ok(())
    }

    async fn piece(
        &self,
        client: &reqwest::Client,
        url: &str,
        token: Option<&str>,
        range: std::ops::Range<u64>,
        received: &AtomicU64,
    ) -> Result<Vec<u8>, DownloadError> {
        let length = (range.end - range.start) as usize;
        let mut bytes = Vec::with_capacity(length);
        let mut failures = 0;
        while bytes.len() < length {
            let before = bytes.len();
            let from = range.start + before as u64;
            let attempt = async {
                let mut request = client
                    .get(url)
                    .header(reqwest::header::RANGE, format!("bytes={from}-{}", range.end - 1));
                if let Some(token) = token {
                    request = request.bearer_auth(token);
                }
                let mut response = request.send().await?.error_for_status()?;
                if response.status() != reqwest::StatusCode::PARTIAL_CONTENT {
                    return Ok(false);
                }
                while let Some(chunk) = response.chunk().await? {
                    let chunk = &chunk[..chunk.len().min(length - bytes.len())];
                    bytes.extend_from_slice(chunk);
                    received.fetch_add(chunk.len() as u64, Ordering::Relaxed);
                }
                Ok::<bool, reqwest::Error>(true)
            };
            let problem = match attempt.await {
                Ok(true) if bytes.len() == length => break,
                Ok(true) => "the connection closed early".to_owned(),
                Ok(false) => {
                    return Err(DownloadError::DownloadFailed {
                        reason: format!("the server cannot send part of `{}`", self.filename),
                    })
                }
                // Signed download addresses do not belong in messages.
                Err(error) => error.without_url().to_string(),
            };
            failures = if bytes.len() > before { 1 } else { failures + 1 };
            if failures > ATTEMPTS {
                return Err(DownloadError::DownloadFailed {
                    reason: format!("`{}` stopped at byte {from}: {problem}", self.filename),
                });
            }
            tracing::debug!(file = self.filename, from, "{problem}; asking again");
            tokio::time::sleep(Duration::from_secs(u64::from(failures.min(5)))).await;
        }
        Ok(bytes)
    }

    fn report(
        &self,
        at: u64,
        elapsed: Duration,
        estimator: &mut TransferEstimator,
    ) -> HubTransferProgress {
        HubTransferProgress {
            completed_bytes: at,
            total_bytes: self.bytes,
            elapsed_ms: elapsed.as_millis() as u64,
            complete: at == self.bytes,
            estimate: estimator.observe(elapsed, at, self.bytes, None),
        }
    }
}

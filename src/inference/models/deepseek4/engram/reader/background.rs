//! Read one prompt span from storage while the GPU serves other slots. The
//! read owns its staging, so decoders keep the shared reader to themselves.
use super::*;

pub(in crate::inference::models::deepseek4) struct BackgroundRead {
    cancellation: Arc<Cancellation>,
    thread: Option<JoinHandle<Result<EngramReader>>>,
}

impl EngramReader {
    pub(in crate::inference::models::deepseek4) fn read_in_background(
        &self,
        rows: Vec<u64>,
    ) -> Result<BackgroundRead> {
        let config = EngramReaderConfig {
            max_selected_rows: rows.len(),
            workers: self.config.workers.min(rows.len()),
            ..self.config
        };
        let cancellation = Arc::new(Cancellation {
            cancelled: AtomicBool::new(false),
            #[cfg(test)]
            hook: None,
            #[cfg(test)]
            completed_reads: std::sync::atomic::AtomicUsize::new(0),
        });
        let file = Arc::clone(&self.file);
        let (decoder, source) = (self.decoder, self.source_range.clone());
        let token = Arc::clone(&cancellation);
        let thread = thread::Builder::new().spawn(move || {
            let mut reader = Self::allocate(file, decoder, source, config)?;
            reader.cancellation = token;
            reader.gather(&rows)?;
            Ok(reader)
        })?;
        Ok(BackgroundRead {
            cancellation,
            thread: Some(thread),
        })
    }
}

impl BackgroundRead {
    pub(in crate::inference::models::deepseek4) fn ready(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// The returned reader holds the finished rows; see `prepared_rows`.
    pub(in crate::inference::models::deepseek4) fn wait(mut self) -> Result<EngramReader> {
        self.thread
            .take()
            .expect("owned background read")
            .join()
            .unwrap_or(Err(EngramReadError::WorkerPanicked))
    }
}

impl Drop for BackgroundRead {
    /// An abandoned read stops at its next row. Its staging must be free
    /// before another read may take its place in the admitted allowance.
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.cancellation.cancel();
            let _ = thread.join();
        }
    }
}

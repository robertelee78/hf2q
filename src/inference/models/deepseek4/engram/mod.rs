//! Owned off-GPU Engram inputs; this does not admit a V4.1 forward graph.
//!
//! Hash history advances only after all selected BF16 rows are available.
//! Cancellation/read failure leaves caller state unchanged. The future graph
//! still owns its larger forward/cache transaction and numerical qualification.

pub mod hash;
pub mod reader;

use anyhow::{ensure, Result};
use half::bf16;
use mlx_native::gguf::GgufFile;
use std::mem::size_of;

use hash::{EngramHashConfig, EngramHashState};
use reader::{EngramIoPolicy, EngramPrefetch, EngramReader, EngramReaderConfig};

/// One bounded prefill transaction, not a logical conversation/context limit.
pub const MAX_ENGRAM_CHUNK_TOKENS: usize = 2048;

/// Binds the serialized hash geometry to its exact, excluded CPU table owner.
/// Output is token, layer, n-gram/head, then 256 BF16 embedding values.
pub struct EngramInputs {
    hash: EngramHashConfig,
    reader: EngramReader,
    row_ids: Box<[u64]>,
    max_tokens: usize,
}

impl EngramInputs {
    pub fn new(
        gguf: &GgufFile,
        max_tokens: usize,
        workers: usize,
        io_policy: EngramIoPolicy,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_ENGRAM_CHUNK_TOKENS).contains(&max_tokens),
            "Engram: chunk capacity must be in 1..={MAX_ENGRAM_CHUNK_TOKENS}"
        );
        let hash = EngramHashConfig::from_gguf(gguf)?;
        Self::planned_staging(&hash, max_tokens, workers, io_policy)?;
        let row_capacity = hash.output_len(max_tokens)?;
        let table_rows = gguf
            .tensor_source(reader::ENGRAM_TABLE_NAME)?
            .row_decoder()?
            .row_count();
        ensure!(
            table_rows == hash.total_table_rows(),
            "Engram: table rows differ from serialized hash bucket geometry"
        );
        let reader = EngramReader::new(
            gguf,
            EngramReaderConfig {
                max_selected_rows: row_capacity,
                workers,
                io_policy,
            },
        )?;
        Ok(Self {
            hash,
            reader,
            row_ids: vec![0; row_capacity].into_boxed_slice(),
            max_tokens,
        })
    }

    pub fn hash_config(&self) -> &EngramHashConfig {
        &self.hash
    }

    pub fn new_sequence(&self) -> EngramHashState {
        self.hash.new_sequence()
    }

    /// Application-owned staging, metadata and worker stack reservations.
    /// Allocator/standard-library thread bookkeeping is not measured here.
    /// The table itself contributes zero resident/mapped bytes.
    pub fn staging_bytes(&self) -> usize {
        let config = self.reader.config();
        Self::planned_staging(&self.hash, self.max_tokens, config.workers, config.io_policy)
            .expect("constructed Engram inputs have a validated allocation plan")
    }

    /// The same fixed application-owned bound used by construction, including
    /// worker stack reservations but excluding allocator/thread bookkeeping.
    /// Does not read table payloads, allocate staging or start workers.
    pub fn planned_staging(
        hash: &EngramHashConfig,
        max_tokens: usize,
        workers: usize,
        io_policy: EngramIoPolicy,
    ) -> Result<usize> {
        ensure!(
            (1..=MAX_ENGRAM_CHUNK_TOKENS).contains(&max_tokens),
            "Engram: chunk capacity must be in 1..={MAX_ENGRAM_CHUNK_TOKENS}"
        );
        let row_capacity = hash.output_len(max_tokens)?;
        let reader = EngramReader::planned_staging(EngramReaderConfig {
            max_selected_rows: row_capacity,
            workers,
            io_policy,
        })?;
        reader.including_worker_stacks_bytes()
            .checked_add(row_capacity.checked_mul(size_of::<u64>())
                .ok_or_else(|| anyhow::anyhow!("Engram: row ID staging size overflow"))?)
            .and_then(|bytes| bytes.checked_add(hash.retained_metadata_bytes()))
            .and_then(|bytes| bytes.checked_add(size_of::<Self>() - size_of::<EngramReader>()))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| anyhow::anyhow!("Engram: input staging size exceeds address space"))
    }

    fn prepare(
        &mut self,
        state: &EngramHashState,
        start_position: u64,
        tokens: &[u32],
        live_mask: Option<&[bool]>,
    ) -> Result<(EngramHashState, usize)> {
        ensure!(
            tokens.len() <= self.max_tokens,
            "Engram: {} tokens exceed chunk capacity {}",
            tokens.len(),
            self.max_tokens
        );
        let count = self.hash.output_len(tokens.len())?;
        let mut next_state = state.clone();
        self.hash.hash_chunk(
            &mut next_state,
            start_position,
            tokens,
            live_mask,
            &mut self.row_ids[..count],
        )?;
        Ok((next_state, count))
    }

    pub fn gather(
        &mut self,
        state: &mut EngramHashState,
        start_position: u64,
        tokens: &[u32],
        live_mask: Option<&[bool]>,
    ) -> Result<&[bf16]> {
        let (next_state, count) = self.prepare(state, start_position, tokens, live_mask)?;
        let output = self.reader.gather(&self.row_ids[..count])?;
        *state = next_state;
        Ok(output)
    }

    /// Caller may execute an independent layer while this exclusive reader
    /// guard is live. Dropping/cancelling it joins all I/O without committing
    /// the prepared hash history.
    pub fn prefetch<'a>(
        &'a mut self,
        state: &'a mut EngramHashState,
        start_position: u64,
        tokens: &[u32],
        live_mask: Option<&[bool]>,
    ) -> Result<EngramInputPrefetch<'a>> {
        let (next_state, count) = self.prepare(state, start_position, tokens, live_mask)?;
        let pending = self.reader.prefetch(&self.row_ids[..count])?;
        Ok(EngramInputPrefetch {
            pending: Some(pending),
            state,
            next_state: Some(next_state),
        })
    }
}

/// Owns the reader's join-on-drop guard; only successful wait commits history.
#[must_use = "dropping the prefetch cancels and joins its readers"]
pub struct EngramInputPrefetch<'a> {
    pending: Option<EngramPrefetch<'a>>,
    state: &'a mut EngramHashState,
    next_state: Option<EngramHashState>,
}

impl<'a> EngramInputPrefetch<'a> {
    pub fn wait(mut self) -> Result<&'a [bf16]> {
        let output = self.pending.take().expect("owned Engram prefetch").wait()?;
        *self.state = self.next_state.take().expect("prepared Engram history");
        Ok(output)
    }

    pub fn cancel(mut self) -> Result<()> {
        self.pending
            .take()
            .expect("owned Engram prefetch")
            .cancel()?;
        Ok(())
    }
}

#[cfg(test)]
mod benchmark_tests;
#[cfg(test)]
mod tests;

//! File-backed source spans. No payload mapping survives a materialization.
use std::fs::File;
use std::ops::Deref;
use std::os::unix::fs::FileExt;

use super::{RawSourceTensorEvidence, SourceError};
use memmap2::{Mmap, MmapOptions};

#[derive(Debug, Clone, Copy)]
pub struct RawSourceBytes<'a> {
    pub(super) file: &'a File,
    pub(super) artifact_id: &'a str,
    pub(super) offset: u64,
    pub(super) len: usize,
}

impl RawSourceBytes<'_> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Read only the requested span into caller-owned, reusable storage.
    pub fn read_into(&self, offset: usize, out: &mut [u8]) -> Result<(), SourceError> {
        offset
            .checked_add(out.len())
            .filter(|&end| end <= self.len)
            .ok_or_else(|| {
                SourceError::Safetensors("source byte range exceeds tensor span".into())
            })?;
        let absolute = self
            .offset
            .checked_add(offset as u64)
            .ok_or_else(|| SourceError::Safetensors("source byte offset overflow".into()))?;
        self.file.read_exact_at(out, absolute)?;
        Ok(())
    }

    pub(crate) fn read_range(&self, range: std::ops::Range<usize>) -> Result<Vec<u8>, SourceError> {
        let len = range
            .end
            .checked_sub(range.start)
            .filter(|_| range.end <= self.len)
            .ok_or_else(|| SourceError::Safetensors("invalid source byte range".into()))?;
        let mut out = vec![0; len];
        self.read_into(range.start, &mut out)?;
        Ok(out)
    }

    pub(crate) fn evidence(&self, sha256: String) -> RawSourceTensorEvidence {
        RawSourceTensorEvidence {
            artifact_id: self.artifact_id.into(),
            absolute_byte_offset: self.offset,
            byte_len: self.len as u64,
            sha256,
        }
    }

    /// Legacy float consumers own this mapping only until their tensor has
    /// decoded. Dropping it unmaps touched pages instead of retaining all
    /// previously scanned shards in the process resident set.
    pub(super) fn map(&self) -> Result<TensorBytes, SourceError> {
        let mmap = if self.is_empty() {
            None
        } else {
            // Source shards are immutable for the duration of conversion.
            Some(unsafe {
                MmapOptions::new()
                    .offset(self.offset)
                    .len(self.len)
                    .map(self.file)
            }?)
        };
        Ok(TensorBytes(mmap))
    }
}

pub(super) struct TensorBytes(Option<Mmap>);
impl Deref for TensorBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.0.as_deref().unwrap_or(&[])
    }
}

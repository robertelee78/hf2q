//! Flash-1214 donors never enter the mutable history or the draft graph.
use super::*;
use crate::core::bounded_file::StableRegularFile;
use crate::inference::graft::reader::envelope::flash1214::{inspect, OWNERS};
use half::bf16;
use sha2::{Digest, Sha256};
use std::path::Path;

const DIM: usize = 512;
const LIMIT: u64 = 16 * 1024 * 1024;

/// Keep the authenticated snapshot, not a path to reopen after admission.
pub(crate) struct Bank {
    digest: [u8; 32],
    context: usize,
    regions: [Vec<bf16>; 4],
}

impl Bank {
    pub(crate) fn read(path: &Path, context: u32) -> Result<Self> {
        let len = std::fs::metadata(path).context("inspect Flash-1214 graft")?.len();
        ensure!(len <= LIMIT, "Flash-1214 graft exceeds 16 MiB");
        let bytes = StableRegularFile::open_operator_path_exact(path, len)?
            .context("Flash-1214 graft requires a regular file")?
            .read_bounded(LIMIT)?
            .context("Flash-1214 graft changed while reading")?;
        let regions = inspect(&bytes, context)?.map(|raw| {
            // F3 has already checked exact BF16 widening and finite F16 conversion.
            raw.chunks_exact(4)
                .map(|word| bf16::from_bits(u16::from_le_bytes([word[2], word[3]])))
                .collect()
        });
        Ok(Self {
            digest: Sha256::digest(&bytes).into(),
            context: context as usize,
            regions,
        })
    }

    pub(crate) fn digest(&self) -> [u8; 32] {
        self.digest
    }

    pub(crate) fn rows(&self) -> usize {
        self.regions.iter().map(|region| region.len() / DIM).sum()
    }

    pub(crate) fn bytes(&self) -> u64 {
        (self.rows() * DIM * size_of::<bf16>()) as u64
    }

    pub(super) fn bind(self, device: &MlxDevice, context: usize) -> Result<Bound> {
        ensure!(context == self.context, "Flash-1214 graft context mismatch");
        let upload = |values: &[bf16]| -> Result<MlxBuffer> {
            let mut buffer = alloc_persistent(
                device,
                DType::BF16,
                vec![1, values.len() / DIM, DIM],
                "Flash-1214 shared graft",
            )?;
            buffer.as_mut_slice::<bf16>()?.copy_from_slice(values);
            Ok(buffer)
        };
        let [a, b, c, d] = self.regions.each_ref().map(|values| upload(values));
        let bound = Bound([a?, b?, c?, d?]);
        tracing::info!(
            sha256 = %hex::encode(self.digest),
            owners = OWNERS.len(),
            rows = self.rows(),
            context,
            "bound Flash-1214 graft"
        );
        Ok(bound)
    }
}

pub(super) struct Bound([MlxBuffer; 4]);

impl Bound {
    pub(super) fn for_layer(&self, layer: usize) -> Option<&MlxBuffer> {
        // Includes index-only producers: their index ownership does not change KV.
        OWNERS
            .iter()
            .position(|&(first, end, _)| (first..end).contains(&layer))
            .map(|index| &self.0[index])
    }
}

//! A forward holds the slot exclusively but shares its committed prefix with
//! the PLE gather. Only the invisible part of append-only K/V is scratch.
//! Pools have a *visible* provisional row and must not take this path.
use super::{Cache, Component, Storage, Stream};
use anyhow::{ensure, Result};
use mlx_native::{
    ops::qsa::{QsaKernels, QsaPlan},
    CommandEncoder, DType, MlxBuffer, MlxDevice,
};
use std::{cell::Cell, marker::PhantomData, ops::Deref};

/// One synchronous writer. No device view escapes to a caller, and neither
/// the cache ticket nor any visible byte changes until normal G1 publication.
pub(in super::super) struct ReadWindow<'a> {
    cache: &'a Cache,
    _single_writer: PhantomData<Cell<()>>,
}

impl<'a> ReadWindow<'a> {
    pub(in super::super) fn new(slot: &'a mut Cache) -> Self {
        Self {
            cache: slot,
            _single_writer: PhantomData,
        }
    }
}

impl Deref for ReadWindow<'_> {
    type Target = Cache;
    fn deref(&self) -> &Cache {
        self.cache
    }
}

pub(in super::super) struct Attention<'a> {
    pub device: &'a MlxDevice,
    pub kernels: &'a QsaKernels,
    pub plan: &'a QsaPlan,
    pub scores: &'a MlxBuffer,
    pub query: &'a MlxBuffer,
    pub indices: &'a MlxBuffer,
    pub probabilities: &'a MlxBuffer,
    pub output: &'a MlxBuffer,
}

impl ReadWindow<'_> {
    fn bank(&self, device: &MlxDevice, key: Component, suffix: &[u8]) -> Result<MlxBuffer> {
        const ROW: usize = 2 * 256 * 2;
        let i = self.index(key)?;
        let plane = self.plan.planes[i];
        let prefix = self.progress.target.physical;
        ensure!(
            plane.stream == Stream::Target
                && plane.row_bytes == ROW
                && plane.rows(self.progress.target) == prefix
                && !suffix.is_empty()
                && suffix.len() % ROW == 0
                && suffix.len() / ROW <= self.capacity - prefix,
            "invalid Qwen4 KV suffix"
        );
        let total = prefix + suffix.len() / ROW;
        let shape = vec![total, 2, 256];
        let bank = match &self.storage[i] {
            Storage::Metal(buffer) => {
                ensure!(buffer.dtype() == DType::BF16, "invalid Qwen4 KV precision");
                buffer.slice_view(0, total * 512).with_shape(shape)?
            }
            Storage::Host(data) => {
                let mut bank = device.alloc_buffer(total * ROW, DType::BF16, shape)?;
                bank.as_logical_mut_slice::<u8>()?[..prefix * ROW]
                    .copy_from_slice(&data[..prefix * ROW]);
                bank
            }
        };
        // Mutably map ONLY the unpublished suffix. The prefix may already have
        // readers. An aborted window is overwritten in full before reuse.
        let mut tail = bank.slice_view((prefix * ROW) as u64, suffix.len() / 2);
        tail.as_logical_mut_slice::<u8>()?.copy_from_slice(suffix);
        Ok(bank)
    }

    pub(in super::super) fn attend(
        &self,
        layer: usize,
        k: &[u8],
        v: &[u8],
        mut enc: CommandEncoder,
        a: Attention<'_>,
    ) -> Result<()> {
        ensure!(k.len() == v.len(), "different Qwen4 KV suffix lengths");
        let keys = self.bank(a.device, Component::Keys(layer), k)?;
        let values = self.bank(a.device, Component::Values(layer), v)?;
        a.kernels.attention(
            &mut enc,
            a.plan,
            a.scores,
            a.query,
            &keys,
            &values,
            a.indices,
            a.probabilities,
            a.output,
        )?;
        enc.commit_and_wait()?;
        Ok(())
    }
}

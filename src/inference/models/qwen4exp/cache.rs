//! ADR-069 G1. One physical owner per logical slot. All device access here is
//! to settled shared storage; graph submission and fences belong to the caller.
//! A pending transaction holds an exclusive slot borrow but writes no live bytes.

mod image;
mod plan;
mod position;
mod prompt;
mod transaction;

pub use image::{Anchor, AnchorKey};
pub use plan::{
    Auxiliary, Bytes, Component, Extension, Fingerprint, Graft, Identity, Media, Plan, Plane,
    Precision, Steering, Stream,
};
pub use position::{Cursor, Progress, Token};
pub(crate) use prompt::{
    archive::{Archive, Journal},
    ledger, whole, Mark, Stash,
};
pub use transaction::{Payload, Prepared, Request, Transaction};

use anyhow::{bail, ensure, Context, Result};
use mlx_native::{DType, MlxBuffer, MlxDevice};
use uuid::Uuid;

#[derive(Clone, Copy)]
pub enum Backend<'a> {
    Host,
    Metal(&'a MlxDevice),
}

enum Storage {
    Host(Vec<u8>),
    Metal(MlxBuffer),
}

fn float_bytes(buffer: &MlxBuffer) -> Result<&[u8]> {
    match buffer.dtype() {
        DType::BF16 => Ok(bytemuck::cast_slice(buffer.as_slice::<u16>()?)),
        DType::F32 => Ok(bytemuck::cast_slice(buffer.as_slice::<f32>()?)),
        _ => bail!("unsupported Qwen4 device plane dtype"),
    }
}

fn float_bytes_mut(buffer: &mut MlxBuffer) -> Result<&mut [u8]> {
    match buffer.dtype() {
        DType::BF16 => Ok(bytemuck::cast_slice_mut(buffer.as_mut_slice::<u16>()?)),
        DType::F32 => Ok(bytemuck::cast_slice_mut(buffer.as_mut_slice::<f32>()?)),
        _ => bail!("unsupported Qwen4 device plane dtype"),
    }
}

impl Storage {
    fn new(backend: Backend<'_>, plane: Plane, rows: usize) -> Result<Self> {
        let bytes = plane.row_bytes * rows;
        if let (Backend::Metal(device), Some(precision)) = (backend, plane.precision) {
            let dtype = precision.dtype();
            let shape = vec![rows, plane.row_bytes / dtype.size_of()];
            let buffer = device.alloc_buffer(bytes, dtype, shape)?;
            ensure!(
                buffer.data_byte_len() == bytes && buffer.dtype() == dtype,
                "wrong Qwen4 device allocation"
            );
            Ok(Self::Metal(buffer))
        } else {
            let mut data = Vec::new();
            data.try_reserve_exact(bytes)?;
            data.resize(bytes, 0);
            Ok(Self::Host(data))
        }
    }

    fn read(&self) -> Result<&[u8]> {
        match self {
            Self::Host(data) => Ok(data),
            Self::Metal(buffer) => float_bytes(buffer),
        }
    }

    fn write(&mut self) -> Result<&mut [u8]> {
        match self {
            Self::Host(data) => Ok(data),
            Self::Metal(buffer) => float_bytes_mut(buffer),
        }
    }
}

/// Invalidated by a commit, restore, fork or lane transfer. Not serialized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    owner: Uuid,
    revision: u64,
    // Revision of the last non-append publication on this owner.
    branch: u64,
}

pub struct Cache {
    plan: Plan,
    capacity: usize,
    owned: Bytes,
    progress: Progress,
    ticket: Ticket,
    storage: Vec<Storage>,
}

pub(super) struct ScanRow<'a> {
    pub qkv: &'a MlxBuffer,
    pub log_decay: &'a MlxBuffer,
    pub beta: &'a MlxBuffer,
    pub state: &'a MlxBuffer,
    pub output: &'a MlxBuffer,
}

impl Cache {
    pub fn allocate(
        plan: Plan,
        capacity: usize,
        backend: Backend<'_>,
        limit: usize,
    ) -> Result<Self> {
        let owned = plan.bytes(capacity, matches!(backend, Backend::Metal(_)))?;
        ensure!(owned.total()? <= limit, "Qwen4 cache exceeds admission");
        let mut storage = Vec::new();
        storage.try_reserve_exact(plan.planes.len())?;
        for &plane in plan.planes() {
            storage.push(Storage::new(
                backend,
                plane,
                plane.capacity(capacity, plan.packed),
            )?);
        }
        Ok(Self::empty(plan, capacity, owned, storage))
    }

    fn empty(plan: Plan, capacity: usize, owned: Bytes, storage: Vec<Storage>) -> Self {
        Self {
            plan,
            capacity,
            owned,
            progress: Progress::default(),
            ticket: Ticket {
                owner: Uuid::new_v4(),
                revision: 0,
                branch: 0,
            },
            storage,
        }
    }

    /// Same worker and backends, different prompt. Construct a new owner:
    /// every plane, including fixed history, is empty at the zero cursor.
    pub(crate) fn reset_for(&mut self, plan: &Plan) -> bool {
        if self.plan.packed != plan.packed
            || self.plan.planes != plan.planes
            || self.plan.model_set() != plan.model_set()
        {
            return false;
        }
        let storage = std::mem::take(&mut self.storage);
        *self = Self::empty(plan.clone(), self.capacity, self.owned, storage);
        true
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn owned(&self) -> Bytes {
        self.owned
    }
    pub fn progress(&self) -> Progress {
        self.progress
    }
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }

    fn index(&self, key: Component) -> Result<usize> {
        self.plan
            .planes()
            .iter()
            .position(|p| p.component == key)
            .context("component absent from Qwen4 cache plan")
    }

    fn visible(&self, index: usize) -> Result<&[u8]> {
        let plane = self.plan.planes[index];
        let n = plane.rows(self.progress.cursor(plane.stream)) * plane.row_bytes;
        self.storage[index]
            .read()?
            .get(..n)
            .context("short Qwen4 state plane")
    }

    /// Only initialized bytes. Pools include the provisional row, if any;
    /// the cursor defines their smaller attention-visible range.
    pub fn read(&self, component: Component) -> Result<&[u8]> {
        self.visible(self.index(component)?)
    }

    pub(super) fn scan_row(
        &self,
        layer: usize,
        enc: &mut mlx_native::CommandEncoder,
        reg: &mut mlx_native::KernelRegistry,
        dev: &MlxDevice,
        scratch: &mut MlxBuffer,
        data: ScanRow<'_>,
    ) -> Result<()> {
        use mlx_native::ops::grouped_delta as gd;
        let index = self.index(Component::Recurrent(layer))?;
        let view;
        let initial = match &self.storage[index] {
            Storage::Metal(buffer) if self.progress.target.physical != 0 => {
                if buffer.shape() == [32, 128, 128] {
                    buffer
                } else {
                    view = buffer.with_shape(vec![32, 128, 128])?;
                    &view
                }
            }
            _ => {
                let target = float_bytes_mut(scratch)?;
                let committed = self.visible(index)?;
                if committed.is_empty() {
                    target.fill(0);
                } else {
                    ensure!(
                        target.len() == committed.len(),
                        "wrong Qwen4 recurrent extent"
                    );
                    target.copy_from_slice(committed);
                }
                &*scratch
            }
        };
        let rows = data.qkv.shape()[0];
        gd::dispatch_delta_grid(
            enc,
            reg,
            dev,
            gd::Rows::full(rows as u32),
            gd::DeltaScan {
                qkv: gd::Qkv::Packed(data.qkv),
                log_decay: data.log_decay,
                beta: data.beta,
                initial,
                state: data.state,
                output: data.output,
                capture: None,
            },
        )?;
        Ok(())
    }

    /// Lend the native selector the committed range, never writable handles.
    /// Host planes still require an upload; a fresh slot has no prefix.
    pub(super) fn qsa_prefix(
        &self,
        layer: usize,
        rows: usize,
    ) -> Result<Option<mlx_native::ops::qsa::QsaPrefix<'_>>> {
        if rows == 0 {
            return Ok(None);
        }
        let k = self.index(Component::Keys(layer))?;
        let v = self.index(Component::Values(layer))?;
        match (&self.storage[k], &self.storage[v]) {
            (Storage::Metal(keys), Storage::Metal(values)) => {
                ensure!(
                    self.visible(k)?.len() == rows * 1024 && self.visible(v)?.len() == rows * 1024,
                    "inconsistent Qwen4 KV cursor"
                );
                Ok(Some(mlx_native::ops::qsa::QsaPrefix::new(
                    keys, values, rows,
                )))
            }
            _ => Ok(None),
        }
    }

    /// Only the complete groups of this committed single sequence can be
    /// used directly. Packed sequences can reset the group phase mid-plane.
    pub(super) fn qsa_pool_prefix(
        &self,
        layer: usize,
        rows: usize,
    ) -> Result<Option<mlx_native::ops::qsa::QsaPoolPrefix<'_>>> {
        if rows < 4 || self.plan.packed {
            return Ok(None);
        }
        let index = self.index(Component::Pools(layer))?;
        let Storage::Metal(pools) = &self.storage[index] else {
            return Ok(None);
        };
        ensure!(
            self.visible(index)?.len() == rows.div_ceil(4) * 256,
            "inconsistent Qwen4 pool cursor"
        );
        Ok(Some(mlx_native::ops::qsa::QsaPoolPrefix::new(pools, rows)))
    }

    pub fn positions(
        &self,
        stream: Stream,
    ) -> Result<impl ExactSizeIterator<Item = Result<Token>> + '_> {
        Ok(self
            .read(Component::Positions(stream))?
            .chunks_exact(Token::BYTES)
            .map(Token::parse))
    }

    /// Copy committed rows into a settled graph input. No writable Metal view
    /// into the cache escapes, even across fork or cancellation.
    pub fn copy_to_device(&self, key: Component, output: &mut MlxBuffer) -> Result<()> {
        let i = self.index(key)?;
        let plane = self.plan.planes[i];
        let src = self.visible(i)?;
        let dtype = plane
            .precision
            .context("Qwen4 integer state is host-only")?
            .dtype();
        ensure!(
            output.dtype() == dtype && output.data_byte_len() == src.len(),
            "Qwen4 output buffer geometry mismatch"
        );
        let dst = float_bytes_mut(output)?;
        ensure!(src.len() == dst.len(), "Qwen4 output view mismatch");
        dst.copy_from_slice(src);
        Ok(())
    }

    /// Acquire every mutable mapping *before* the first live byte changes.
    fn destinations(&mut self) -> Result<Destinations<'_>> {
        Ok(self.destinations_exchanging(&mut [])?.0)
    }

    // The ordered exchange list comes only from the settled serial graph.
    // Hold both roots exclusively, but don't change the owner until publish.
    fn destinations_exchanging<'c, 's>(
        &'c mut self,
        rows: &'s mut [(usize, MlxBuffer)],
    ) -> Result<(Destinations<'c>, Vec<Exchange<'c, 's>>)> {
        ensure!(self.ticket.revision < u64::MAX, "Qwen4 ticket exhausted");
        let mut slices = Vec::new();
        slices.try_reserve_exact(self.storage.len())?;
        let mut exchanges = Vec::new();
        exchanges.try_reserve_exact(rows.len())?;
        let mut roots = rows.iter_mut().peekable();
        for (storage, &plane) in self.storage.iter_mut().zip(self.plan.planes()) {
            if roots
                .peek()
                .is_some_and(|(layer, _)| plane.component == Component::Recurrent(*layer))
            {
                let (_, next) = roots.next().unwrap();
                let Storage::Metal(old) = storage else {
                    bail!("expected Qwen4 Metal cache")
                };
                ensure!(
                    old.dtype() == DType::F32
                        && next.dtype() == DType::F32
                        && old.byte_offset() == 0
                        && next.byte_offset() == 0
                        && old.data_byte_len() == plane.row_bytes
                        && next.data_byte_len() == plane.row_bytes
                        && std::ptr::eq(old.metal_buffer().device(), next.metal_buffer().device())
                        && old.contents_ptr() != next.contents_ptr()
                        && float_bytes_mut(old)?.len() == plane.row_bytes
                        && float_bytes_mut(next)?.len() == plane.row_bytes,
                    "invalid Qwen4 recurrent destination"
                );
                exchanges.push(Exchange { old, next });
                // No slice update for an exchanged plane, but indices must align.
                slices.push(&mut [][..]);
                continue;
            }
            let dst = storage.write()?;
            ensure!(
                dst.len() == plane.capacity(self.capacity, self.plan.packed) * plane.row_bytes,
                "Qwen4 destination extent mismatch"
            );
            slices.push(dst);
        }
        ensure!(
            roots.next().is_none(),
            "unknown or unordered Qwen4 recurrent layer"
        );
        Ok((
            Destinations {
                slices,
                progress: &mut self.progress,
                ticket: &mut self.ticket,
            },
            exchanges,
        ))
    }

    /// Move committed history between independently allocated physical slots
    /// of the same conversation, including host-to-device and device-to-host.
    pub fn migrate_from(&mut self, source: &Self) -> Result<()> {
        ensure!(
            self.plan.fingerprint == source.plan.fingerprint,
            "Qwen4 lane identity mismatch"
        );
        ensure!(
            source.progress.target.physical <= self.capacity,
            "Qwen4 destination too small"
        );
        let sources = (0..source.storage.len())
            .map(|i| source.visible(i))
            .collect::<Result<Vec<_>>>()?;
        self.destinations()?.replace(sources, source.progress);
        Ok(())
    }

    /// `peak_limit` charges both live allocations, including overlap on grow.
    pub fn fork(&self, capacity: usize, backend: Backend<'_>, peak_limit: usize) -> Result<Self> {
        ensure!(
            capacity >= self.progress.target.physical,
            "Qwen4 fork truncates history"
        );
        let budget = peak_limit
            .checked_sub(self.owned.total()?)
            .context("Qwen4 fork exceeds admission")?;
        let mut branch = Self::allocate(self.plan.clone(), capacity, backend, budget)?;
        branch.migrate_from(self)?;
        Ok(branch)
    }

    pub fn grow(&mut self, capacity: usize, backend: Backend<'_>, peak_limit: usize) -> Result<()> {
        ensure!(
            capacity > self.capacity,
            "Qwen4 growth requires a larger context"
        );
        *self = self.fork(capacity, backend, peak_limit)?;
        Ok(())
    }
}

struct Exchange<'c, 's> {
    old: &'c mut MlxBuffer,
    next: &'s mut MlxBuffer,
}

struct Destinations<'a> {
    slices: Vec<&'a mut [u8]>,
    progress: &'a mut Progress,
    ticket: &'a mut Ticket,
}

impl Destinations<'_> {
    fn replace(mut self, sources: Vec<&[u8]>, progress: Progress) {
        for (dst, src) in self.slices.iter_mut().zip(sources) {
            dst[..src.len()].copy_from_slice(src);
        }
        self.rebranch(progress);
    }

    fn rebranch(self, progress: Progress) {
        self.ticket.branch = self.ticket.revision + 1;
        self.publish(progress);
    }

    fn publish(self, progress: Progress) {
        *self.progress = progress;
        self.ticket.revision += 1;
    }
}

#[cfg(test)]
pub(super) mod replay;
#[cfg(test)]
pub(crate) mod tests;

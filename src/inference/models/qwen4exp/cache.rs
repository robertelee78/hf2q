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
use rayon::prelude::*;
use std::thread::JoinHandle;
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
    ahead: Option<Ahead>,
}

/// Larger planes for `capacity` rows, made while the GPU reads a window.
struct Ahead {
    capacity: usize,
    planes: JoinHandle<Result<Vec<(usize, Storage)>>>,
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
            ahead: None,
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

    /// Only what this conversation has written.
    pub fn read(&self, component: Component) -> Result<&[u8]> {
        self.visible(self.index(component)?)
    }

    /// The whole buffer of a device plane. The graph writes only rows past
    /// the ones this cache holds; nothing sees them before a transaction
    /// that covers them is published.
    pub(super) fn plane(&self, component: Component) -> Result<&MlxBuffer> {
        match &self.storage[self.index(component)?] {
            Storage::Metal(buffer) => Ok(buffer),
            Storage::Host(_) => bail!("Qwen4 {component:?} is not on the device"),
        }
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
        Ok(self.destinations_exchanging(Vec::new())?.0)
    }

    // The ordered exchange list comes only from the settled serial graph.
    // Hold both roots exclusively, but don't change the owner until publish.
    fn destinations_exchanging<'c, 's>(
        &'c mut self,
        rows: Vec<Spare<'s>>,
    ) -> Result<(Destinations<'c>, Vec<Exchange<'c, 's>>)> {
        ensure!(self.ticket.revision < u64::MAX, "Qwen4 ticket exhausted");
        let mut slices = Vec::new();
        slices.try_reserve_exact(self.storage.len())?;
        let mut exchanges = Vec::new();
        exchanges.try_reserve_exact(rows.len())?;
        let mut roots = rows.into_iter().peekable();
        for (storage, &plane) in self.storage.iter_mut().zip(self.plan.planes()) {
            if roots
                .peek()
                .is_some_and(|(component, _)| plane.component == *component)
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
                    "invalid Qwen4 exchange destination"
                );
                exchanges.push(Exchange { old, next });
                // No slice update for an exchanged plane, but indices must align.
                slices.push(&mut [][..]);
                continue;
            }
            let dst = storage.write()?;
            ensure!(
                dst.len() >= plane.capacity(self.capacity, self.plan.packed) * plane.row_bytes,
                "Qwen4 destination extent mismatch"
            );
            slices.push(dst);
        }
        ensure!(
            roots.next().is_none(),
            "unknown or unordered Qwen4 exchange"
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

    /// Bytes of all planes, also of those that are larger than `capacity` needs.
    pub fn allocated(&self) -> Result<usize> {
        self.storage.iter().try_fold(0, |sum, plane| Ok(sum + plane.read()?.len()))
    }

    /// The planes that are too small for `capacity` rows, and their new rows.
    fn too_small(&self, capacity: usize) -> Result<Vec<(usize, usize)>> {
        let mut short = Vec::new();
        for (i, (plane, storage)) in self.plan.planes.iter().zip(&self.storage).enumerate() {
            let rows = plane.capacity(capacity, self.plan.packed);
            if storage.read()?.len() < rows * plane.row_bytes {
                short.push((i, rows));
            }
        }
        Ok(short)
    }

    /// Room for `capacity` rows, after enough calls: each one adds `planes`
    /// planes at most, and there is never a second copy of the whole
    /// conversation. New memory is zeroed, which takes most of the time.
    pub fn grow(&mut self, device: &MlxDevice, capacity: usize, planes: usize) -> Result<()> {
        self.install(device, capacity)?;
        let mut short = self.too_small(capacity)?;
        let rest = short.len() > planes;
        short.truncate(planes);
        let made = short.into_par_iter().map(|(i, rows)| {
            Ok((i, Storage::new(Backend::Metal(device), self.plan.planes[i], rows)?))
        });
        let made = made.collect::<Result<_>>()?;
        self.replace(device, made)?;
        if !rest {
            self.owned = self.plan.bytes(capacity, true)?;
            self.capacity = capacity;
        }
        Ok(())
    }

    /// The same without a wait: the planes are made while the next window is
    /// read, and the next call takes them. `share`: how many of those missing.
    pub fn grow_ahead(
        &mut self,
        device: &MlxDevice,
        capacity: usize,
        share: impl Fn(usize) -> usize,
    ) -> Result<()> {
        self.install(device, capacity)?;
        let mut short = self.too_small(capacity)?;
        if short.is_empty() {
            return self.grow(device, capacity, 0);
        }
        short.truncate(share(short.len()));
        let short: Vec<_> = short.into_iter().map(|(i, rows)| (i, self.plan.planes[i], rows)).collect();
        let device = device.clone();
        let make = move || {
            let made = short.into_iter().map(|(i, plane, rows)| {
                Ok((i, Storage::new(Backend::Metal(&device), plane, rows)?))
            });
            made.collect()
        };
        let planes = std::thread::Builder::new().name("qwen4-grow".into()).spawn(make)?;
        self.ahead = Some(Ahead { capacity, planes });
        Ok(())
    }

    /// Take what `grow_ahead` made, if it was for so many rows.
    fn install(&mut self, device: &MlxDevice, capacity: usize) -> Result<()> {
        let Some(ahead) = self.ahead.take() else {
            return Ok(());
        };
        let made = ahead.planes.join().map_err(|_| anyhow::anyhow!("Qwen4 memory thread stopped"))?;
        if ahead.capacity != capacity {
            return Ok(());
        }
        self.replace(device, made?)
    }

    fn replace(&mut self, device: &MlxDevice, mut made: Vec<(usize, Storage)>) -> Result<()> {
        made.par_iter_mut().try_for_each(|(i, next)| {
            let old = self.visible(*i)?;
            next.write()?[..old.len()].copy_from_slice(old);
            anyhow::Ok(())
        })?;
        for (i, next) in made {
            self.storage[i] = next;
            // Metal keeps the old plane until the change is committed.
            device.prepare_pending_residency();
        }
        Ok(())
    }
}

/// A buffer to swap with the one of a fixed plane, instead of a copy.
pub(super) type Spare<'s> = (Component, &'s mut MlxBuffer);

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


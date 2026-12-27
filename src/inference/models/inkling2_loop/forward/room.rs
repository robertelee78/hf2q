//! Keys and values that take memory as their conversation grows.
//!
//! macOS counts the whole of a buffer once the GPU has used any of it. So a
//! plane reserves only addresses for the full context, and the GPU gets a
//! buffer over the first rows of them. To grow is to make a longer buffer over
//! the same memory: no row moves, and there is no second copy.
use super::*;
use memmap2::{MmapMut, MmapRaw};
use mlx_native::{
    metal::{
        self,
        foreign_types::ForeignType,
        objc::{msg_send, sel, sel_impl},
        MTLResourceOptions,
    },
    MlxBufferPool,
};
use std::{ffi::c_void, sync::Arc};

pub(crate) const FULL: &str =
    "this Mac has no memory left for this conversation; try again when other programs have freed some";
/// Rows that a conversation grows by.
/// Whole blocks of wide attention: it moves a block back that would pass the
/// end, and that may only happen where the full length ends.
const STEP: usize = 32 << 10;
const KV: usize = 1024;
/// Bytes of a row of keys or values.
const ROW: usize = 2 * KV;

/// The keys and values of one attention that sees the whole conversation.
pub(super) struct Room {
    rows: usize,
    full: usize,
    shape: fn(usize) -> Vec<usize>,
    pub(super) views: [MlxBuffer; 2],
    /// Keeps the views resident between uses. It goes with them: a pool knows
    /// a buffer by its address, which a longer view shares.
    _resident: MlxBufferPool,
    memory: [Arc<MmapRaw>; 2],
}

/// Pages that nobody wrote are zero, and take no memory before the GPU sees them.
#[allow(unexpected_cfgs)] // from inside `msg_send`
fn view(d: &MlxDevice, memory: &Arc<MmapRaw>, bytes: usize) -> Result<MlxBuffer> {
    ensure!(bytes <= memory.len(), "wrong Inkling history");
    // Metal drops the block with the buffer, after the last command that uses
    // it. Only then can the memory go.
    let keep = Arc::clone(memory);
    let release = block::ConcreteBlock::new(move |_: *const c_void, _: metal::NSUInteger| {
        let _ = &keep;
    })
    .copy();
    // SAFETY: page-aligned memory of at least this length, which lives until
    // `release` runs. Sent by hand because `metal` cannot hold a nil answer.
    let buffer = unsafe {
        let raw: *mut metal::MTLBuffer = msg_send![d.metal_device(),
            newBufferWithBytesNoCopy: memory.as_mut_ptr().cast::<c_void>()
            length: bytes as metal::NSUInteger
            options: MTLResourceOptions::StorageModeShared
            deallocator: &*release];
        ensure!(!raw.is_null(), "no Metal buffer over a history");
        metal::Buffer::from_ptr(raw)
    };
    Ok(MlxBuffer::from_raw(buffer, DType::BF16, vec![bytes / 2]))
}

impl Room {
    pub(super) fn new(d: &MlxDevice, full: usize, shape: fn(usize) -> Vec<usize>) -> Result<Self> {
        let bytes = (full * ROW).next_multiple_of(admission::page_size()? as usize);
        let map = || Ok::<_, std::io::Error>(Arc::new(MmapRaw::from(MmapMut::map_anon(bytes)?)));
        Self::over(d, [map()?, map()?], STEP.min(full), full, shape)
    }

    fn over(
        d: &MlxDevice,
        memory: [Arc<MmapRaw>; 2],
        rows: usize,
        full: usize,
        shape: fn(usize) -> Vec<usize>,
    ) -> Result<Self> {
        let bytes = (rows * ROW).next_multiple_of(admission::page_size()? as usize);
        let mut resident = MlxBufferPool::new();
        let mut logical = |memory| -> Result<MlxBuffer> {
            let whole = view(d, memory, bytes)?;
            resident.register_existing(d, &whole)?;
            Ok(whole.slice_view(0, rows * KV).with_shape(shape(rows))?)
        };
        Ok(Self {
            views: [logical(&memory[0])?, logical(&memory[1])?],
            rows,
            full,
            shape,
            _resident: resident,
            memory,
        })
    }

    /// The first rows of another room, which no command still writes.
    fn copy(&self, from: &Self, rows: usize) {
        for (to, from) in self.memory.iter().zip(&from.memory) {
            // SAFETY: two mappings of the same length, longer than this.
            unsafe {
                from.as_ptr()
                    .copy_to_nonoverlapping(to.as_mut_ptr(), rows * ROW)
            };
        }
    }

    fn grow(&mut self, d: &MlxDevice, rows: usize) -> Result<()> {
        *self = Self::over(d, self.memory.clone(), rows, self.full, self.shape)?;
        Ok(())
    }
}

/// Whether this Mac can still give so much. Yes if it does not say.
fn fits(bytes: usize) -> bool {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    let free = crate::core::hardware::available_memory_bytes(&system);
    free == 0 || bytes as u64 <= free
}

impl Target<'_> {
    /// Change every growing history, and the slots' and drafter's hold on it.
    fn replant(&mut self, mut f: impl FnMut(&mut Room, &MlxDevice) -> Result<()>) -> Result<()> {
        let d = self.ops.device;
        for slot in &mut self.slots {
            if let Some(room) = &mut slot.room {
                f(room, d)?;
                [slot.keys, slot.values] = room.views.clone();
            }
        }
        if let Some(memory) = self.memory.as_mut().filter(|memory| memory.active) {
            f(&mut memory.long, d)?;
            memory.history.planes[1] = memory.long.views.clone();
        }
        Ok(())
    }

    /// Whether there is memory for a conversation of so many rows. Ask before
    /// a prompt changes the slot: a refusal then leaves it as it was.
    pub(crate) fn has_memory(&self, rows: usize) -> bool {
        let missing = self.missing(rows.min(self.capacity));
        missing == 0 || fits(missing)
    }

    /// Call before a tile or row, with the rows that this request still has
    /// for sure. False: this Mac has no memory for them, and no row changed.
    pub(crate) fn make_room(&mut self, more: usize) -> Result<bool> {
        let until = (self.cursor + more).min(self.capacity);
        let tile = self.widest_rows.max(self.prompt_rows);
        self.room(until.min(self.cursor + tile), until)
    }

    /// Room for `now` rows, if there is memory for `until` rows.
    pub(super) fn room(&mut self, now: usize, until: usize) -> Result<bool> {
        if self.missing(now) == 0 {
            return Ok(true);
        }
        if !fits(self.missing(until.max(now))) {
            return Ok(false);
        }
        let rows = self.steps(now);
        let grown = self.replant(|room, d| {
            if room.rows < now {
                room.grow(d, rows)?;
            }
            Ok(())
        });
        // Each history that did not grow still has its rows and its views.
        if let Err(error) = &grown {
            tracing::error!(%error, "no longer Inkling history");
        }
        Ok(grown.is_ok())
    }

    fn steps(&self, rows: usize) -> usize {
        rows.next_multiple_of(STEP).min(self.capacity)
    }

    /// Bytes to grow by before these rows fit.
    fn missing(&self, rows: usize) -> usize {
        let slots = self.slots.iter().filter_map(|slot| slot.room.as_ref());
        let memory = self.memory.as_ref().filter(|memory| memory.active);
        let room = slots.chain(memory.map(|memory| &memory.long));
        let short = room.filter(|room| room.rows < rows);
        let grow = |room: &Room| 2 * ROW * (self.steps(rows) - room.rows);
        short.map(grow).sum()
    }

    /// Give back all memory but one step, if the conversation left here fits
    /// in it: none after a reset, or one that began like a longer one.
    pub(super) fn give_back(&mut self) -> Result<()> {
        let held = self.cursor;
        if held > STEP {
            return Ok(());
        }
        self.replant(|room, d| {
            if room.rows > STEP {
                match Room::new(d, room.full, room.shape) {
                    Ok(new) => {
                        new.copy(room, held);
                        *room = new;
                    }
                    Err(error) => tracing::warn!(%error, "Inkling keeps a history's memory"),
                }
            }
            Ok(())
        })
    }
}

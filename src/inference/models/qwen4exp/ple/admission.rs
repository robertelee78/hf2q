use super::{Descriptor, HEADS, TAIL};
use anyhow::{ensure, Result};
use mlx_native::MlxDevice;
use serde::Serialize;

pub(super) const BLOCK: usize = 1 << 20;
pub(super) const STACK: usize = 512 << 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
pub enum Placement {
    Cpu,
    Gpu,
    SsdPrefetch,
}

impl Placement {
    pub const ALL: [Self; 3] = [Self::Cpu, Self::Gpu, Self::SsdPrefetch];
}

/// Remaining limits *after* unrelated commitments and reserve, not host RAM.
/// Metal allocations count against both limits, only once against unified RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Budget {
    pub(super) unified: usize,
    pub(super) metal: usize,
    pub(super) buffer: usize,
    pub(super) page: usize,
    pub(super) registry: Option<u64>,
}

/// One live sample for both L1 and the whole-model decision. The configured
/// reserve applies to host capacity, not to each individual allocation.
#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Capacity {
    pub physical_bytes: u64,
    pub available_bytes: u64,
    pub recommended_bytes: u64,
    pub allocated_bytes: u64,
    pub max_buffer_bytes: u64,
    pub page: usize,
    pub registry: Option<u64>,
}

impl Capacity {
    pub(crate) fn read(device: Option<&MlxDevice>) -> Result<Self> {
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        let page: usize = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.try_into()?;
        ensure!(page.is_power_of_two(), "invalid host page size");
        let (recommended_bytes, allocated_bytes, max_buffer_bytes) = if let Some(d) = device {
            let m = d.metal_device();
            (
                m.recommended_max_working_set_size(),
                m.current_allocated_size() as u64,
                m.max_buffer_length() as u64,
            )
        } else {
            (0, 0, 0)
        };
        Ok(Self {
            physical_bytes: system.total_memory(),
            available_bytes: crate::core::hardware::available_memory_bytes(&system),
            recommended_bytes,
            allocated_bytes,
            max_buffer_bytes,
            page,
            registry: device.map(MlxDevice::registry_id),
        })
    }

    pub(crate) fn budget(self, reserve: usize) -> Budget {
        Budget {
            unified: (self.available_bytes as usize).saturating_sub(reserve),
            metal: (self.recommended_bytes.saturating_sub(self.allocated_bytes) as usize)
                .saturating_sub(reserve),
            buffer: self.max_buffer_bytes as usize,
            page: self.page,
            registry: self.registry,
        }
    }
}

impl Budget {
    pub fn observe(device: Option<&MlxDevice>, reserve: usize) -> Result<Self> {
        Ok(Capacity::read(device)?.budget(reserve))
    }

    /// L2 can narrow, never widen, the observed host and device budgets.
    pub fn cap(self, unified: usize, metal: usize) -> Self {
        Self {
            unified: self.unified.min(unified),
            metal: self.metal.min(metal),
            ..self
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Envelope {
    pub budget: Budget,
    pub tokens: usize,
    pub boundaries: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Charge {
    pub model_set: [u8; 32],
    pub placement: Placement,
    pub envelope: Envelope,
    pub artifact_bytes: usize,
    pub resident_payload_bytes: usize,
    pub resident_pages_bytes: usize,
    pub staging_bytes: usize,
    pub staging_pages_bytes: usize,
    pub history_bytes: usize,
    pub pending_history_bytes: usize,
    pub worker_stack_and_guard_bytes: usize,
    pub file_window_bytes: usize,
    pub cached_file_pages_bytes: usize,
    pub metal_bytes: usize,
    pub max_buffer_bytes: usize,
    pub unified_bytes: usize,
}

impl Descriptor {
    /// Of a stored row; 0 without a table.
    fn row_bytes(&self) -> usize {
        self.table.as_ref().map_or(0, |table| table.row_bytes)
    }

    pub(super) fn read_lanes(&self, page: usize) -> usize {
        // A row spans 16 independent heads. Don't schedule extra readers for
        // a table with fewer physical pages than that.
        (self.rows * self.row_bytes()).div_ceil(page).min(HEADS)
    }

    /// Payload ledger for a single reader; no model mapping, body scratch, or
    /// implicit slot copies. Pending hash and tail bytes back G1 borrows, not
    /// additional allocations. Allocator/driver overhead belongs in reserve.
    pub fn charge(&self, placement: Placement, envelope: Envelope) -> Result<Charge> {
        let Envelope {
            tokens,
            boundaries,
            budget,
        } = envelope;
        ensure!(
            (1..=super::super::forward::LONG).contains(&tokens) && (1..=tokens).contains(&boundaries),
            "invalid Qwen4 PLE window or rollback boundary count"
        );
        let pages = |n: usize| n.next_multiple_of(budget.page);
        // Widened rows on the graph side, stored rows on the file side.
        let row = self.width * 2;
        let stored = self.row_bytes();
        let history_bytes = 4 * self.embedding_width() * TAIL * size_of::<f32>();
        let pending_history_bytes = history_bytes * boundaries;
        let hashes = tokens * HEADS * 8;
        let selected = tokens * HEADS * row;
        let mut staging_bytes = hashes + selected + pending_history_bytes;
        let mut staging_pages_bytes =
            pages(hashes) + pages(selected) + pages(pending_history_bytes);
        let mut resident_payload_bytes = 0;
        let mut resident_pages_bytes = 0;
        let mut metal_bytes = 0;
        let mut max_buffer_bytes = 0;
        let mut worker_stack_and_guard_bytes = 0;
        let mut cached_file_pages_bytes = 0;
        // Charge one unaligned I/O window per concurrent read, beyond its destination.
        let mut lanes = 1;
        let window = match placement {
            _ if self.table.is_none() => 0,
            Placement::Cpu => {
                resident_payload_bytes = self.hash.extent()? * stored;
                resident_pages_bytes = pages(resident_payload_bytes);
                BLOCK.min(resident_payload_bytes)
            }
            Placement::Gpu => {
                // Per-head Metal buffers keep every shader address within u32.
                let ids = tokens * 4;
                let outputs = tokens * self.width * 4;
                let scratch = HEADS * (pages(ids) + pages(outputs));
                staging_bytes += HEADS * (ids + outputs);
                staging_pages_bytes += scratch;
                max_buffer_bytes = ids.max(outputs);
                for n in self.hash.sizes {
                    ensure!(
                        n <= (u32::MAX as usize / self.width) as u64,
                        "Qwen4 PLE GPU address overflow"
                    );
                    let len = n as usize * row;
                    resident_payload_bytes += len;
                    resident_pages_bytes += pages(len);
                    max_buffer_bytes = max_buffer_bytes.max(len);
                }
                metal_bytes = resident_pages_bytes + scratch;
                BLOCK.min(max_buffer_bytes)
            }
            Placement::SsdPrefetch => {
                lanes = self.read_lanes(budget.page);
                // The submitting thread and the one that reads the table ahead
                // count alongside the workers.
                staging_bytes += BLOCK;
                staging_pages_bytes += pages(BLOCK);
                worker_stack_and_guard_bytes = (lanes + 2) * (pages(STACK) + budget.page);
                // Rows come from the mapped file, whose pages the system can
                // take back. A row is copied when it is read, so a longer window
                // needs no more pages at a time than `WINDOW` rows can touch.
                let offset = self.table.as_ref().map_or(0, |t| t.offset(0)) as usize % budget.page;
                let per_row = if offset % stored == 0 && budget.page % stored == 0 {
                    budget.page
                } else {
                    pages(stored + budget.page - 1)
                };
                cached_file_pages_bytes =
                    (tokens.min(super::super::forward::WINDOW) * HEADS * per_row)
                        .min(pages(offset + self.rows * stored));
                stored
            }
        };
        let file_window_bytes = lanes * pages(window + budget.page - 1);
        let unified_bytes = resident_pages_bytes
            + staging_pages_bytes
            + worker_stack_and_guard_bytes
            + cached_file_pages_bytes
            + file_window_bytes;
        Ok(Charge {
            model_set: self.identity,
            placement,
            envelope,
            artifact_bytes: self.rows * stored,
            resident_payload_bytes,
            resident_pages_bytes,
            staging_bytes,
            staging_pages_bytes,
            history_bytes,
            pending_history_bytes,
            worker_stack_and_guard_bytes,
            file_window_bytes,
            cached_file_pages_bytes,
            metal_bytes,
            max_buffer_bytes,
            unified_bytes,
        })
    }

    pub fn admit(&self, placement: Placement, envelope: Envelope) -> Result<Charge> {
        let charge = self.charge(placement, envelope)?;
        let b = envelope.budget;
        ensure!(charge.unified_bytes <= b.unified && charge.metal_bytes <= b.metal && charge.max_buffer_bytes <= b.buffer,
            "Qwen4 PLE {placement:?} exceeds admission: unified {}/{}, Metal {}/{}, largest buffer {}/{}",
            charge.unified_bytes, b.unified, charge.metal_bytes, b.metal, charge.max_buffer_bytes, b.buffer);
        Ok(charge)
    }
}

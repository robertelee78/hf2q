use super::super::cache::Precision;
use super::{Descriptor, Reader, HEADS, TAIL};
use anyhow::{ensure, Context, Result};
use mlx_native::{ops::grouped_delta::MAX_ROWS, MlxDevice};
use serde::Serialize;
use std::sync::atomic::AtomicBool;

pub(super) const BLOCK: usize = 1 << 20;
pub(super) const STACK: usize = 512 << 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
pub enum Placement {
    Cpu,
    Gpu,
    SsdPrefetch,
}

#[derive(Debug, thiserror::Error)]
#[error("Qwen4 Q8_0 PLE requires ssd-prefetch, not {0:?}")]
pub(crate) struct UnsupportedPlacement(pub Placement);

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
            available_bytes: system.available_memory(),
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
    pub precision: Precision,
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
            precision,
            budget,
        } = envelope;
        ensure!(
            (1..=MAX_ROWS as usize).contains(&tokens) && (1..=tokens).contains(&boundaries),
            "invalid Qwen4 PLE window or rollback boundary count"
        );
        let pages = |n: usize| n.next_multiple_of(budget.page);
        if self.codec == mlx_native::GgmlType::Q8_0 && placement != Placement::SsdPrefetch {
            return Err(UnsupportedPlacement(placement).into());
        }
        let row = self.row_bytes();
        let history_bytes = 4 * self.embedding_width() * TAIL * precision.dtype().size_of();
        let pending_history_bytes = history_bytes * boundaries;
        let hashes = tokens * HEADS * 8;
        // SSD reads packed bytes; the gathered activation always owns BF16.
        let selected = tokens * self.embedding_width() * 2;
        let mut staging_bytes = hashes + selected + pending_history_bytes;
        let mut staging_pages_bytes =
            pages(hashes) + pages(selected) + pages(pending_history_bytes);
        let mut resident_payload_bytes = 0;
        let mut resident_pages_bytes = 0;
        let mut metal_bytes = 0;
        let mut max_buffer_bytes = 0;
        let mut worker_stack_and_guard_bytes = 0;
        let mut cached_file_pages_bytes = 0;
        // F_NOCACHE is applied to the dedicated, retained table member. Charge
        // one unaligned I/O window per concurrent read, beyond its destination.
        let mut lanes = 1;
        let window = match placement {
            Placement::Cpu => {
                resident_payload_bytes = self.hash.extent()? * row;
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
                // Preserve the submitting thread allowance alongside the workers.
                worker_stack_and_guard_bytes = (lanes + 1) * (pages(STACK) + budget.page);
                // F_NOCACHE cannot evict pages warmed by verification. Budget
                // every possible page touched by one repeated window, even
                // when process disk counters suggest a partial cache miss.
                let offset = self.start as usize % budget.page;
                let per_row = if offset % row == 0 && budget.page % row == 0 {
                    budget.page
                } else {
                    pages(row + budget.page - 1)
                };
                cached_file_pages_bytes =
                    (tokens * HEADS * per_row).min(pages(offset + self.rows * row));
                row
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
            artifact_bytes: self.rows * row,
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

pub(super) const PAIRS: usize = 6;

/// Offline, already parity-checked warmed observations of one matched native
/// work cell. Do not time or choose among routes during generation.
#[derive(Clone, Debug, Serialize)]
pub struct Measurement {
    pub charge: Charge,
    pub workload: [u8; 32],
    pub calibration_ns: [[u64; PAIRS]; 2],
    pub combined_ns: [u64; PAIRS],
}

#[derive(Debug, Serialize)]
struct Effect {
    subject: Placement,
    reference: Placement,
    ratio: f64,
    lower: f64,
    upper: f64,
    half_width_pp: f64,
}

impl Effect {
    // ADR-069 B3, scripts/four_agent/q3_stats.py: paired log ratios,
    // two-sided 95%, exactly six whole blocks (five degrees of freedom).
    fn paired(
        subject: Placement,
        reference: Placement,
        b: &[u64; PAIRS],
        a: &[u64; PAIRS],
    ) -> Self {
        let logs: [f64; PAIRS] = std::array::from_fn(|i| (b[i] as f64).ln() - (a[i] as f64).ln());
        let mean = logs.iter().sum::<f64>() / PAIRS as f64;
        let ss = logs.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
        let h = 2.5706 * (ss / ((PAIRS - 1) * PAIRS) as f64).sqrt();
        Self {
            subject,
            reference,
            ratio: mean.exp(),
            lower: (mean - h).exp(),
            upper: (mean + h).exp(),
            half_width_pp: 100.0 * h.exp_m1(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Comparison {
    envelope: Envelope,
    model_set: [u8; 32],
    workload: [u8; 32],
    calibration: Vec<Effect>,
    contrasts: Vec<Effect>,
    adopted: Option<Placement>,
}

impl Comparison {
    /// Missing arms, incomparable controls and unresolved ties never establish
    /// a policy. Only routes that fit this exact resource envelope compete.
    pub fn measured(
        source: &Descriptor,
        envelope: Envelope,
        observations: &[Measurement],
    ) -> Result<Self> {
        let first = observations
            .first()
            .context("no Qwen4 PLE placement observations")?;
        let mut calibration = Vec::with_capacity(observations.len());
        for placement in Placement::ALL {
            let Ok(charge) = source.admit(placement, envelope) else {
                continue;
            };
            let arm = observations
                .iter()
                .find(|m| m.charge == charge)
                .with_context(|| format!("missing Qwen4 PLE {placement:?} arm"))?;
            ensure!(
                arm.workload == first.workload
                    && !arm.combined_ns.contains(&0)
                    && !arm.calibration_ns.iter().any(|run| run.contains(&0)),
                "unmatched Qwen4 PLE measurement"
            );
            let [a, b] = &arm.calibration_ns;
            calibration.push(Effect::paired(placement, placement, b, a));
        }
        ensure!(
            calibration.len() == observations.len(),
            "duplicate or inadmissible PLE measurement"
        );
        let quiet = calibration
            .iter()
            .all(|aa| aa.lower >= 0.975 && aa.upper <= 1.025 && aa.half_width_pp <= 2.5);
        let mut contrasts = Vec::new();
        let mut adopted = None;
        let mut count = 0;
        for b in observations {
            let mut matches_all = quiet;
            for a in observations {
                if a.charge.placement == b.charge.placement {
                    continue;
                }
                let ab = Effect::paired(
                    b.charge.placement,
                    a.charge.placement,
                    &b.combined_ns,
                    &a.combined_ns,
                );
                matches_all &= ab.upper <= 1.0 && ab.half_width_pp <= 2.5;
                contrasts.push(ab);
            }
            if matches_all {
                count += 1;
                adopted = Some(b.charge.placement);
            }
        }
        if count != 1 {
            adopted = None;
        }
        Ok(Self {
            envelope,
            model_set: source.identity,
            workload: first.workload,
            calibration,
            contrasts,
            adopted,
        })
    }

    pub fn winner(&self) -> Option<Placement> {
        self.adopted
    }

    pub fn load<'d>(
        &self,
        source: &'d Descriptor,
        envelope: Envelope,
        workload: [u8; 32],
        device: Option<&MlxDevice>,
        cancel: &AtomicBool,
    ) -> Result<Reader<'d>> {
        ensure!(
            source.identity == self.model_set
                && envelope == self.envelope
                && workload == self.workload,
            "unmatched Qwen4 PLE placement envelope"
        );
        let placement = self.winner().context("unresolved Qwen4 PLE placement")?;
        source.load(placement, envelope, device, cancel)
    }
}

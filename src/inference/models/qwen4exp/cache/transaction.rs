use super::{float_bytes, Cache, Component, Destinations, Plane, Progress, Stream, Ticket, Token};
use anyhow::{ensure, Context, Result};
use mlx_native::MlxBuffer;
use std::borrow::Cow;
use std::ops::Range;

/// Producer supplies just this span, not the historical prefix. For pools
/// first_row includes a previously open block that must be recomputed.
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub plane: Plane,
    pub first_row: usize,
    pub rows: usize,
}

/// Source stays borrowed through publication. The byte budget charges all
/// retained payload, not only the ledger bytes allocated by this module.
pub enum Payload<'a> {
    Host(&'a [u8]),
    Metal(&'a MlxBuffer),
    /// The device already wrote these rows to their place in the cache.
    Placed,
}

impl<'a> Payload<'a> {
    fn bytes(self, request: Request) -> Result<&'a [u8]> {
        let bytes = match self {
            Self::Host(src) => src,
            Self::Placed => &[],
            Self::Metal(src) => {
                let dtype = request
                    .plane
                    .precision
                    .context("host-only Qwen4 component")?
                    .dtype();
                ensure!(
                    src.dtype() == dtype
                        && src.shape() == [request.rows, request.plane.row_bytes / dtype.size_of()],
                    "wrong Qwen4 device update shape or precision"
                );
                float_bytes(src)?
            }
        };
        ensure!(
            bytes.len() == request.rows * request.plane.row_bytes,
            "wrong Qwen4 {:?} update length",
            request.plane.component
        );
        Ok(bytes)
    }
}

pub(super) fn validate(plane: Plane, progress: Progress, bytes: &[u8]) -> Result<()> {
    if matches!(plane.component, Component::RawTail(_)) && !bytes.is_empty() {
        let used = progress.cursor(plane.stream).phase() * (plane.row_bytes / 4);
        ensure!(
            bytes[used..].iter().all(|&b| b == 0),
            "Qwen4 open block contains inactive data"
        );
    }
    if plane.component == Component::PleHashes {
        for value in bytes.chunks_exact(8) {
            ensure!(
                u64::from_le_bytes(value.try_into()?)
                    < (crate::input::config_parser::qwen4::TABLE_PARTS
                        * crate::input::config_parser::qwen4::PART_ROWS)
                        as u64,
                "Qwen4 PLE row outside table"
            );
        }
    }
    Ok(())
}

struct Update<'a> {
    index: usize,
    range: Range<usize>,
    bytes: Cow<'a, [u8]>,
}

struct Step<'a> {
    progress: Progress,
    updates: Vec<Update<'a>>,
}

/// Each stage ends at an exact rollback boundary. Stage one row per candidate
/// for verification, or a whole indivisible chunk for prefill. Dropping a
/// transaction (including after a producer failure) cancels every staged row.
pub struct Transaction<'cache, 'source> {
    cache: &'cache mut Cache,
    steps: Vec<Step<'source>>,
    limit: usize,
    pending: usize,
    recurrent: &'source mut [(usize, MlxBuffer)],
}

impl Cache {
    pub fn transaction<'cache, 'source>(
        &'cache mut self,
        ticket: Ticket,
        pending_limit: usize,
    ) -> Result<Transaction<'cache, 'source>> {
        ensure!(ticket == self.ticket, "stale or foreign Qwen4 lane ticket");
        Ok(Transaction {
            cache: self,
            steps: Vec::new(),
            limit: pending_limit,
            pending: 0,
            recurrent: &mut [],
        })
    }
}

impl<'cache, 'source> Transaction<'cache, 'source> {
    pub(in super::super) fn exchange(
        mut self,
        rows: &'source mut [(usize, MlxBuffer)],
    ) -> Result<Self> {
        ensure!(self.steps.is_empty(), "recurrent exchange after staging");
        self.recurrent = rows;
        Ok(self)
    }

    pub fn pending_bytes(&self) -> usize {
        self.pending
    }
    pub fn committed(&self) -> &Cache {
        self.cache
    }
    pub fn progress(&self) -> Progress {
        self.steps
            .last()
            .map_or(self.cache.progress, |s| s.progress)
    }

    pub fn stage(
        &mut self,
        target: &[Token],
        mtp: &[Token],
        mut provide: impl FnMut(Request) -> Result<Payload<'source>>,
    ) -> Result<()> {
        let from = self.progress();
        ensure!(
            !target.is_empty() && target.len() <= self.cache.capacity - from.target.physical,
            "empty or excessive Qwen4 append"
        );
        ensure!(
            self.cache.plan.mtp || mtp.is_empty(),
            "MTP rows on target-only Qwen4 slot"
        );
        ensure!(
            mtp.len() <= from.target.physical + target.len() - from.mtp.physical,
            "MTP ahead of committed target"
        );
        let mut next = from;
        for &token in target {
            next.target.push(token, self.cache.plan.packed)?;
        }
        for &token in mtp {
            next.mtp.push(token, self.cache.plan.packed)?;
        }
        let planes = self.cache.plan.planes();
        let mut pending = self.pending;
        for plane in planes {
            pending = pending
                .checked_add(plane.change(from, next).len())
                .context("Qwen4 pending payload overflow")?;
        }
        // A single settled state covers the entire chunk, not its interior.
        // prepare() accepts only zero or the exact staged boundary.
        ensure!(
            self.recurrent.is_empty() || self.steps.is_empty(),
            "exchange requires a single boundary"
        );
        ensure!(
            pending <= self.limit,
            "Qwen4 pending payload exceeds admission"
        );
        let mut updates = Vec::new();
        updates.try_reserve_exact(planes.len())?;
        let mut roots = self.recurrent.iter().peekable();
        for (index, &plane) in planes.iter().enumerate() {
            let range = plane.change(from, next);
            if range.is_empty() {
                continue;
            }
            // Skip only an ordered exchange. The complete pending charge still
            // applies, and prepare validates both roots before publication.
            if roots
                .peek()
                .is_some_and(|(layer, _)| plane.component == Component::Recurrent(*layer))
            {
                roots.next();
                continue;
            }
            let bytes = if let Component::Positions(stream) = plane.component {
                let mut ledger = Vec::new();
                ledger.try_reserve_exact(range.len())?;
                for &row in match stream {
                    Stream::Target => target,
                    Stream::Mtp => mtp,
                } {
                    row.append(&mut ledger);
                }
                Cow::Owned(ledger)
            } else {
                let request = Request {
                    plane,
                    first_row: range.start / plane.row_bytes,
                    rows: range.len() / plane.row_bytes,
                };
                let payload = provide(request)?;
                if matches!(payload, Payload::Placed) {
                    self.cache.plane(plane.component)?;
                    continue;
                }
                Cow::Borrowed(payload.bytes(request)?)
            };
            validate(plane, next, &bytes)?;
            updates.push(Update {
                index,
                range,
                bytes,
            });
        }
        self.steps.try_reserve(1)?;
        self.steps.push(Step {
            progress: next,
            updates,
        });
        self.pending = pending;
        Ok(())
    }

    /// `retain` counts consumed target input rows, not accepted predictions.
    /// Zero is rollback. Reject interior cuts lacking a recorded recurrent state.
    pub fn prepare(mut self, retain: usize) -> Result<Prepared<'cache, 'source>> {
        let start = self.cache.progress.target.physical;
        let count = if retain == 0 {
            0
        } else {
            self.steps
                .iter()
                .position(|s| s.progress.target.physical - start == retain)
                .context("missing exact Qwen4 rollback boundary")?
                + 1
        };
        self.steps.truncate(count);
        let progress = self.progress();
        let retained = if count == 0 {
            &mut [][..]
        } else {
            self.recurrent
        };
        let (destinations, exchanges) = self.cache.destinations_exchanging(retained)?;
        Ok(Prepared {
            destinations,
            exchanges,
            steps: self.steps,
            progress,
        })
    }
}

/// Four-lane callers prepare every lane first, then publish without any
/// fallible operation, device mapping, or allocation between lanes.
pub struct Prepared<'cache, 'source> {
    destinations: Destinations<'cache>,
    exchanges: Vec<super::Exchange<'cache, 'source>>,
    steps: Vec<Step<'source>>,
    progress: Progress,
}

impl Prepared<'_, '_> {
    pub fn publish(mut self) {
        if self.steps.is_empty() {
            return;
        }
        for step in self.steps {
            for update in step.updates {
                self.destinations.slices[update.index][update.range].copy_from_slice(&update.bytes);
            }
        }
        for pair in self.exchanges {
            std::mem::swap(pair.old, pair.next);
        }
        self.destinations.publish(self.progress);
    }
}

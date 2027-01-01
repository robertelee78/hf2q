//! Short verification only. The first layer of every group reads no Engram
//! rows. It runs while storage reads them for all layers of all groups.
use super::*;

// Try each of at most four lanes first, packing the rest in physical
// order. Keep the original order unless it saves a whole command.
pub(super) fn first_lane(widths: &[usize], most: usize) -> usize {
    (0..widths.len())
        .min_by_key(|&first| {
            let mut groups = 1;
            let mut rows = widths[first];
            for (i, &width) in widths.iter().enumerate() {
                if i == first {
                    continue;
                }
                if rows + width > most {
                    groups += 1;
                    rows = 0;
                }
                rows += width;
            }
            groups
        })
        .unwrap()
}

enum Residual {
    Single(MlxBuffer),
    Shared(packed::Batch),
}

struct Tail {
    invalid: MlxBuffer,
    scratch: MlxBufferPool,
}

/// Lanes that share a graph, and their residual streams.
struct Part {
    lanes: std::ops::Range<usize>,
    input: Residual,
}

impl Part {
    #[allow(clippy::too_many_arguments)]
    fn layer<'a>(
        &mut self,
        graph: &mut Encode<'a, '_>,
        layer: usize,
        lanes: &mut [Lane<'_>],
        phases: &'a [Option<Rotary>; MAX_SLOTS],
        seeds: &[Option<draft::Seed>; MAX_SLOTS],
        scratch: &mut MlxBufferPool,
        rows: LayerRows<'_>,
        width: usize,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<()> {
        graph.select_lane(&lanes[0], phases);
        match &mut self.input {
            Residual::Single(state) => {
                let lane = &mut lanes[0];
                let seed = seeds[lane.slot].as_ref().context("missing DSpark seed")?;
                *state = graph.layer(
                    layer,
                    scratch,
                    lane.append.storage(),
                    &mut lane.pass,
                    state.clone(),
                    rows,
                    width,
                    true,
                    glp,
                    Some(seed.taps()),
                    None,
                    false,
                )?;
                Ok(())
            }
            Residual::Shared(batch) => {
                let _layer = LayerScratch::enter(scratch);
                let capture = packed::Capture::Verify(seeds);
                graph.packed_layer(layer, lanes, phases, batch, rows, width, capture, glp)
            }
        }
    }

    fn publish<'a>(
        &self,
        graph: &mut Encode<'a, '_>,
        lanes: &[Lane<'_>],
        phases: &'a [Option<Rotary>; MAX_SLOTS],
        draft: &Draft,
        seeds: &mut [Option<draft::Seed>; MAX_SLOTS],
        states: &mut [Option<MlxBuffer>; MAX_SLOTS],
    ) -> Result<()> {
        if let Residual::Shared(batch) = &self.input {
            graph.publish_rows(lanes, batch, states)?;
        }
        for lane in lanes {
            graph.select_lane(lane, phases);
            let seed = seeds[lane.slot].as_mut().context("missing DSpark seed")?;
            seed.encode(draft, lane.slot, graph, true)?;
            if let Residual::Single(state) = &self.input {
                states[lane.order] = Some(graph.logits(state, &lane.pass, lane.step)?);
            }
        }
        Ok(())
    }
}

/// Give every group of lanes its rows of one table.
fn fill(
    bindings: &mut [gather::TailRows; MAX_SLOTS],
    lanes: &[Lane<'_>],
    ends: &[usize; MAX_SLOTS],
    slot: usize,
    selected: &[half::bf16],
    width: usize,
) -> Result<()> {
    for (first, &end) in ends.iter().enumerate().filter(|(_, &end)| end != 0) {
        // A lane's range counts both tables, which are equally large.
        let range = lanes[first].selected.start / 2..lanes[end - 1].selected.end / 2;
        bindings[first].fill(slot, &selected[range], width)?;
    }
    Ok(())
}

pub(super) struct Tails {
    groups: Vec<Tail>,
    pools: Vec<MlxBufferPool>,
    submitted: Vec<mlx_native::CommandEncoder>,
}

impl Tails {
    /// `pools` keeps the buffers of the rounds before, one for each group.
    pub(super) fn new(pools: Vec<MlxBufferPool>) -> Self {
        Self {
            groups: Vec::new(),
            pools,
            submitted: Vec::new(),
        }
    }

    // Lane order matches the contiguous ranges in the Engram gather.
    // Never split a causal verification span to fill the last few rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode<'a>(
        &mut self,
        target: &mut Encode<'a, '_>,
        lanes: &mut [Lane<'_>],
        phases: &'a [Option<Rotary>; MAX_SLOTS],
        draft: &Draft,
        seeds: &mut [Option<draft::Seed>; MAX_SLOTS],
        states: &mut [Option<MlxBuffer>; MAX_SLOTS],
        bindings: &mut [gather::TailRows; MAX_SLOTS],
        width: usize,
        most: usize,
        (read, second, later): (EngramPrefetch<'_>, &[u64], usize),
        prefix: &mut Option<mlx_native::CommandEncoder>,
        scratch: &mut MlxBufferPool,
        glp: Option<steering::Hook<'_>>,
    ) -> Result<()> {
        let mut inputs = [const { None }; MAX_SLOTS];
        let mut ends = [0; MAX_SLOTS];
        let mut first = 0;
        while first < lanes.len() {
            let mut end = first + 1;
            let mut rows = lanes[first].tokens.len();
            while end < lanes.len() && rows + lanes[end].tokens.len() <= most {
                rows += lanes[end].tokens.len();
                end += 1;
            }
            let group = &mut lanes[first..end];
            target.select_lane(&group[0], phases);
            let binding = LayerRows::Deferred(&mut bindings[first]);
            let input = if let [lane] = group {
                let state = target.embed(lane.tokens)?;
                let seed = seeds[lane.slot].as_ref().context("missing DSpark seed")?;
                Residual::Single(target.layer(
                    0,
                    scratch,
                    lane.append.storage(),
                    &mut lane.pass,
                    state,
                    binding,
                    width,
                    true,
                    glp,
                    Some(seed.taps()),
                    None,
                    false,
                )?)
            } else {
                // The residual and both mixes outlive every layer scratch scope.
                let batch = target.pack_lanes(group)?;
                let _layer = LayerScratch::enter(scratch);
                target.packed_layer(
                    0,
                    group,
                    phases,
                    &batch,
                    binding,
                    width,
                    packed::Capture::Verify(seeds),
                    glp,
                )?;
                Residual::Shared(batch)
            };
            inputs[first] = Some(input);
            ends[first] = end;
            first = end;
        }
        *prefix = target.submit_layer_prefix()?;
        // Nothing can go on before the rows of the first table. Storage reads
        // the second while the GPU computes the layers before that one.
        for (first, &end) in ends.iter().enumerate().filter(|(_, &end)| end != 0) {
            let rows = lanes[first..end].iter().map(|lane| lane.tokens.len()).sum();
            bindings[first].reserve(target.device, rows, width)?;
        }
        let ((), reader) = read.hand_over(|rows| fill(bindings, lanes, &ends, 0, rows, width))?;
        let (mut reader, mut read) = (Some(reader), None);
        let mut parts: Vec<Part> = inputs
            .into_iter()
            .enumerate()
            .filter_map(|(first, input)| Some((first, input?)))
            .map(|(first, input)| {
                self.groups.push(Tail {
                    invalid: target.device.alloc_buffer(4, DType::U32, vec![1])?,
                    scratch: self.pools.pop().unwrap_or_default(),
                });
                Ok(Part { lanes: first..ends[first], input })
            })
            .collect::<Result<_>>()?;
        for layer in 1..=target.cfg.layer_plans.len() {
            if layer == later {
                let read: EngramPrefetch<'_> = read.take().context("missing second table")?;
                fill(bindings, lanes, &ends, 1, read.wait()?, width)?;
            }
            for (part, tail) in parts.iter_mut().zip(&mut self.groups) {
                let mut graph = Encode {
                    session: &mut *target.session,
                    split_router: false,
                    joint: false,
                    registry: &mut *target.registry,
                    invalid: &tail.invalid,
                    ..*target
                };
                let binding = LayerRows::Prepared(&bindings[part.lanes.start]);
                let lanes = &mut lanes[part.lanes.clone()];
                if layer < graph.cfg.layer_plans.len() {
                    part.layer(&mut graph, layer, lanes, phases, seeds, &mut tail.scratch, binding, width, glp)?;
                } else {
                    part.publish(&mut graph, lanes, phases, draft, seeds, states)?;
                }
            }
            if decode_cut(layer + 1) {
                self.submitted.extend(target.submit_layer_prefix()?);
                if let Some(reader) = reader.take() {
                    read = Some(reader.prefetch_decode(second)?);
                }
            }
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        session: GraphSession<'_>,
        prefix: Option<mlx_native::CommandEncoder>,
        encoded: Result<()>,
    ) -> Result<Vec<MlxBufferPool>> {
        let mut status = if encoded.is_ok() {
            finish_layers(session, prefix, true)
        } else {
            // Never submit an incomplete command. Its predecessors are
            // already in flight and must end before their buffers go.
            drop(session);
            drain_prefix(prefix)
        };
        // Keep every pool and flag alive until *all* waits have run, even
        // when a prior command failed.
        status = status.and(drain_prefix(self.submitted));
        status?;
        encoded?;
        let mut pools = self.pools;
        for tail in self.groups.into_iter().rev() {
            ensure!(
                tail.invalid.as_slice::<u32>()?[0] == 0,
                "invalid Flash-1214 verification tail"
            );
            pools.push(tail.scratch);
        }
        Ok(pools)
    }
}

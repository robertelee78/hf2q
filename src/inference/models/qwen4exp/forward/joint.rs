//! One physical row matrix in request order. GR, shared/routed MoE and the
//! final head operate on that matrix. Only the stateful branches split at
//! sequence boundaries; none of them see the preceding lane's last row.
use super::*;

pub struct Lane<'a> {
    pub slot: &'a mut Cache,
    pub window: Window<'a>,
}

/// Counts are from settled operations, not the admission queue. A routed
/// expert can be narrower than the full router and shared expert matrices.
#[derive(Default, Debug, serde::Serialize)]
pub struct Width {
    pub rows: usize,
    pub router_layers: usize,
    pub head_rows: usize,
    pub ple_selected_bytes: usize,
    pub staged_bytes: usize,
}

pub struct Joint {
    /// One next-token distribution per lane, in input order, not per prompt row.
    pub logits: Vec<f32>,
    /// All four-stream rows, including intermediate prefill rows.
    pub pre_mixer: Vec<f32>,
    pub width: Width,
}

#[derive(Debug, thiserror::Error)]
#[error("Qwen4 cohort cancelled before publication")]
pub struct Cancelled;

fn check(flags: &[&AtomicBool]) -> Result<()> {
    ensure!(!flags.iter().any(|f| f.load(Ordering::Acquire)), Cancelled);
    Ok(())
}

#[derive(Default)]
struct State {
    updates: Updates,
    normalized: Option<MlxBuffer>,
    end: usize,
}

impl Graph<'_> {
    fn block<S>(&mut self, layer: usize, history: S) -> Block<'_, S> {
        Block {
            device: self.dense.device,
            dense: &self.dense,
            registry: &mut self.registry,
            weights: Weights(&self.banks[layer]),
            layer,
            h: self.descriptor.hidden,
            dtype: self.dtype,
            history,
            observer: None,
            qsa_probe: false,
        }
    }

    fn packed_layer(
        &mut self,
        layer: usize,
        kind: Layer,
        x: &mut Vec<f32>,
        lanes: &[(ReadWindow<'_>, &[Token])],
        states: &mut [State],
        width: &mut Width,
    ) -> Result<()> {
        let h = self.descriptor.hidden;
        let (mixed, inject) = mixer::read(&mut self.block(layer, ()), "attn", x)?;
        let mut branch = Vec::with_capacity(mixed.len());
        for ((cache, tokens), state) in lanes.iter().zip(states) {
            let mut block = self.block(
                layer,
                History {
                    cache,
                    tokens,
                    updates: &mut state.updates,
                },
            );
            let start = branch.len();
            let slice = &mixed[start..start + tokens.len() * h];
            let y = match kind {
                Layer::Qsa => attention::apply(&mut block, slice)?,
                Layer::DeltaNet => gdn::apply(&mut block, slice)?,
            };
            ensure!(y.len() == slice.len(), Refusal::History);
            branch.extend_from_slice(&y);
        }
        let mut block = self.block(layer, ());
        let residual = mixer::write(&mut block, x, &branch, &inject)?;
        let (ffn, inject) = mixer::read(&mut block, "ffn", &residual)?;
        let writer = moe::apply(&mut block, &ffn)?;
        ensure!(
            writer.len() == ffn.len() && ffn.len() == width.rows * h,
            Refusal::History
        );
        width.router_layers += 1;
        *x = mixer::write(&mut block, &residual, &writer, &inject)?;
        Ok(())
    }

    fn add_ple(
        &mut self,
        x: &mut [f32],
        lanes: &[(ReadWindow<'_>, &[Token])],
        states: &mut [State],
        batches: &[ple::Batch<'_>],
    ) -> Result<()> {
        let mut start = 0;
        for (((cache, tokens), state), batch) in lanes.iter().zip(states).zip(batches) {
            let end = start + tokens.len() * 4 * self.descriptor.hidden;
            let rows = &mut x[start..end];
            let mut block = self.block(
                PLE_LAYER,
                History {
                    tokens,
                    cache,
                    updates: &mut state.updates,
                },
            );
            let ngrams = decode(DType::BF16, bytemuck::cast_slice(batch.bf16_bits()))?;
            let (delta, normalized) = mixer::ple(&mut block, rows, &ngrams)?;
            ensure!(delta.len() == rows.len(), Refusal::History);
            for (v, d) in rows.iter_mut().zip(delta) {
                *v = round(self.dtype, *v + d);
            }
            state.normalized = Some(normalized);
            start = end;
        }
        Ok(())
    }

    /// All-or-none across this membership. `stop` belongs to the worker, not
    /// a particular client. A lane cancellation drops the uncommitted matrix;
    /// a scheduler can reissue the surviving windows from their old tickets.
    pub fn joint(
        &mut self,
        lanes: &mut [Lane<'_>],
        table: &mut ple::Reader<'_>,
        stop: &AtomicBool,
    ) -> Result<Joint> {
        let envelope = table.charge().envelope;
        ensure!(
            (1..=4).contains(&lanes.len())
                && lanes.len() <= envelope.boundaries
                && envelope.precision.dtype() == self.dtype,
            Refusal::History
        );
        let mut flags = Vec::with_capacity(lanes.len() + 1);
        flags.push(stop);
        let mut states = Vec::with_capacity(lanes.len());
        let mut width = Width::default();
        for lane in lanes.iter() {
            let tokens = lane.window.tokens;
            self.validate_window(lane.slot, tokens)?;
            width.rows += tokens.len();
            ensure!(width.rows <= envelope.tokens, Refusal::History);
            flags.push(lane.window.cancel);
            states.push(State {
                end: tokens.len(),
                ..State::default()
            });
        }
        check(&flags)?;
        let stride = 4 * self.descriptor.hidden;
        let mut x = Vec::with_capacity(width.rows * stride);
        for lane in lanes.iter() {
            self.append_input(&mut x, lane.window.tokens, &lane.window.media)?;
        }
        let plan = qwen4::plan();
        let windows: Vec<_> = lanes
            .iter_mut()
            .map(|lane| (ReadWindow::new(lane.slot), lane.window.tokens))
            .collect();
        let inputs: Vec<_> = windows
            .iter()
            .map(|(cache, tokens)| (&**cache, *tokens))
            .collect();
        let batches = table.gather_lanes(&inputs, stop, || {
            self.packed_layer(0, plan[0], &mut x, &windows, &mut states, &mut width)
        })?;
        width.ple_selected_bytes = batches[0].timing().selected_bytes;
        for (layer, &kind) in plan.iter().enumerate().take(self.descriptor.block).skip(1) {
            check(&flags)?;
            if layer == PLE_LAYER {
                self.add_ple(&mut x, &windows, &mut states, &batches)?;
            }
            self.packed_layer(layer, kind, &mut x, &windows, &mut states, &mut width)?;
        }
        check(&flags)?;
        let mut compact;
        let last = if lanes.len() == width.rows {
            &x[..]
        } else {
            compact = Vec::with_capacity(lanes.len() * stride);
            let mut offset = 0;
            for state in &states {
                offset += state.end * stride;
                compact.extend_from_slice(&x[offset - stride..offset]);
            }
            &compact[..]
        };
        let mut head = self.block(self.descriptor.block, ());
        let (mixed, _) = mixer::read(&mut head, "output", last)?;
        let logits = head.linear("output.weight", &mixed)?;
        width.head_rows = mixed.len() / head.h;
        ensure!(
            width.head_rows == lanes.len()
                && logits.len() == lanes.len() * crate::core::qwen4_encoding::VOCAB as usize
                && logits.iter().all(|v| v.is_finite()),
            "invalid Qwen4 joint head"
        );
        let mut ready = Vec::with_capacity(lanes.len());
        for ((lane, state), batch) in lanes.iter_mut().zip(&states).zip(batches) {
            let norm = state.normalized.as_ref().context(Refusal::History)?;
            let pending = batch.roll(lane.slot, bytes(norm)?, std::slice::from_ref(&state.end))?;
            let updates = &state.updates;
            width.staged_bytes += updates.iter().map(|(_, raw)| raw.len()).sum::<usize>();
            ready.push(pending.prepare(
                lane.slot,
                &[],
                lane.window.pending_limit,
                state.end,
                |_, request| {
                    let (_, data) = updates
                        .iter()
                        .find(|(c, _)| *c == request.plane.component)
                        .context(Refusal::History)?;
                    Ok(Payload::Host(data))
                },
            )?);
        }
        check(&flags)?;
        for lane in ready {
            lane.publish();
        }
        Ok(Joint {
            logits,
            pre_mixer: x,
            width,
        })
    }
}

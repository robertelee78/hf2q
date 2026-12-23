//! Submit the target row in order and replay only a disputed suffix.
use super::*;

/// First producer only. Its scratch remains in the serial workspace. The
/// same tracked queue orders the PLE residual read in the rest of the chain.
pub(in super::super) fn start_zero(
    b: &mut Block<'_>,
    kind: Layer,
    x: &[f32],
    layers: usize,
) -> Result<CommandEncoder> {
    ensure!(
        b.layer == 0 && matches!(kind, Layer::DeltaNet),
        "invalid Qwen4 lead command"
    );
    let mut w = workspace(b, layers)?;
    let state = &mut w[0];
    // Unlike an encoder barrier, the tracked shared residual orders a
    // producer and consumer in *different* command buffers on this queue.
    ensure!(
        state.ffn.output.metal_buffer().hazard_tracking_mode()
            == mlx_native::metal::MTLHazardTrackingMode::Tracked,
        "untracked Qwen4 residual"
    );
    put(&mut state.input, x)?;
    let enc = b.device.command_encoder()?;
    let mut enc = state.encode(b, kind, enc, None, false)?;
    enc.commit();
    Ok(enc)
}
// With on-device QSA preparation every layer may be chained. Retain each
// layer's independent outputs until left-to-right route confirmation.
pub(in super::super) fn chain<'g>(
    b: &mut Block<'g>,
    banks: &'g [Bank],
    kinds: &[Layer],
    mut hidden: Vec<f32>,
    cancel: &AtomicBool,
    mut staged: Option<&mut Staged<'_>>,
    values: &[u16],
    normalized: &mut Option<B>,
    early: &mut Option<CommandEncoder>,
    head: Option<(Weights<'g>, &mut Option<B>)>,
    #[cfg(test)] mut after_command: Option<&mut dyn FnMut(&mut [Single]) -> Result<()>>,
) -> Result<Vec<f32>> {
    let start = b.layer;
    let mut states = workspace(b, banks.len())?;
    let states = &mut states[..banks.len()];
    let mut logits = head
        .as_ref()
        .map(|_| empty(b.device, BF16, &[1, 248320]))
        .transpose()?;
    let mut first = 0;
    while first < banks.len() {
        if early.is_none() {
            put(&mut states[first].input, &hidden)?;
        }
        // Transfer ownership only after every fallible setup operation.
        // Replay starts at a corrected residual, never a second layer zero.
        let zero = early.take();
        let begin = first + usize::from(zero.is_some());
        // Give body encoding enough independent GPU work even when the
        // first layer is already in flight during the SSD read.
        const PREFIX: usize = 5;
        let pipeline = banks.len() - first > PREFIX;
        // Bridge only the original layer-zero handoff. Keep the five-layer
        // runway for encoding the body, including on a corrected suffix.
        let bridge = zero.is_some() && pipeline;
        let mut middle = None;
        let mut submitted = None;
        let mut classifying = None;
        let suffix = (|| -> Result<()> {
            let mut enc = b.device.command_encoder()?;
            for index in begin..banks.len() {
                ensure!(!cancel.load(Ordering::Relaxed), "cancelled Qwen4 forward");
                let handoff = bridge && index == first + 3;
                if handoff || (pipeline && index == first + PREFIX) {
                    let next = b.device.command_encoder()?;
                    enc.commit();
                    if handoff {
                        middle = Some(enc);
                    } else {
                        submitted = Some(enc);
                    }
                    enc = next;
                }
                b.layer = start + index;
                b.weights = Weights(&banks[index]);
                let (prev, slot) = states.split_at_mut(index);
                let source = if index == first {
                    None
                } else {
                    enc.memory_barrier();
                    Some(&prev[index - 1])
                };
                if b.layer == PLE_LAYER {
                    // A corrected layer zero invalidates both PLE outputs. If
                    // replay starts later, retain the already verified history.
                    let state = &mut slot[0];
                    if state.ple.is_none() {
                        state.ple = Some(mixer::PleRow::new(b.device)?);
                    }
                    let x = source.map_or(&state.input, |prev| &prev.ffn.output);
                    *normalized = Some(state.ple.as_mut().context(Refusal::History)?.encode(
                        b,
                        &mut enc,
                        &state.kernels,
                        x,
                        values,
                    )?);
                }
                // PLE consumes an already-rounded residual, not a deferred writer.
                let defer = index + 1 < banks.len() && b.layer + 1 != PLE_LAYER;
                enc = slot[0].encode(b, kinds[index], enc, source, defer)?;
            }
            if let (Some((w, _)), Some(dst)) = (&head, &logits) {
                // Same input and tracked queue. Only the final slot and
                // classifier output remain live on the GPU during checks.
                let mut classifier = b.device.command_encoder()?;
                enc.commit();
                let encoded = states[banks.len() - 1].classify(b, &mut classifier, *w, dst);
                if encoded.is_ok() {
                    classifier.commit();
                    classifying = Some(classifier);
                }
                return join(Some(enc), encoded);
            }
            enc.commit_and_wait()?;
            Ok(())
        })();
        // A suffix error/cancellation cannot retire resources used by the
        // prefix. Nor can a successful suffix attest the first GPU status.
        let confirmed = (|| -> Result<()> {
            join(zero, join(middle, join(submitted, suffix)))?;
            #[cfg(test)]
            if let Some(inject) = after_command.as_mut() {
                // Fault injection can overwrite even the classifier input.
                settle(classifying.take())?;
                inject(&mut states[first..])?;
            }
            // Validate from left to right. Never examine a later route until all
            // inputs to it have passed. On a mismatch, the current mixer's state
            // is valid (it precedes the router), but all later outputs are stale.
            for index in first..banks.len() {
                ensure!(!cancel.load(Ordering::Relaxed), "cancelled Qwen4 forward");
                if index + 1 == banks.len() && classifying.is_some() {
                    settle(classifying.take())?;
                }
                b.layer = start + index;
                b.weights = Weights(&banks[index]);
                first = index + 1;
                if let Some(corrected) =
                    states[index].complete(b, kinds[index], staged.as_deref_mut())?
                {
                    hidden = corrected;
                    // The next pass overwrites the classifier if any suffix
                    // remains. A final-layer correction needs the ordinary head.
                    if first == banks.len() {
                        logits = None;
                    }
                    break;
                }
                if first == banks.len() {
                    states[index].copy_result(&mut hidden)?;
                }
            }
            Ok(())
        })();
        // Early rejection or an error must not release scratch or launch a
        // replay until the unconfirmed classification also stops using it.
        join(classifying, confirmed)?;
    }
    if let Some((_, dst)) = head {
        *dst = logits;
    }
    Ok(hidden)
}

// Keep device and host errors when cancellation races a GPU failure.
pub(in super::super) fn join<T>(command: Option<CommandEncoder>, result: Result<T>) -> Result<T> {
    match (settle(command), result) {
        (Ok(()), r) => r,
        (Err(gpu), Ok(_)) => Err(gpu),
        (Err(gpu), Err(host)) => {
            Err(gpu.context(format!("Qwen4 prefix failed alongside {host:#}")))
        }
    }
}

fn settle(command: Option<CommandEncoder>) -> Result<()> {
    if let Some(cmd) = command {
        cmd.wait_until_completed()?;
    }
    Ok(())
}

#[cfg(test)]
pub(in super::super) fn poison_route(states: &mut [Single], index: usize) -> Result<()> {
    states[index].experts.ids.as_logical_mut_slice::<i32>()?[0] = -1;
    for (offset, slot) in states[index..].iter_mut().enumerate() {
        slot.ffn
            .output
            .as_logical_mut_slice::<bf16>()?
            .fill(bf16::NAN);
        if offset > 0 {
            slot.experts
                .logits
                .as_logical_mut_slice::<bf16>()?
                .fill(bf16::NAN);
            slot.delta
                .state
                .as_logical_mut_slice::<f32>()?
                .fill(f32::NAN);
            slot.delta
                .next
                .as_logical_mut_slice::<bf16>()?
                .fill(bf16::NAN);
        }
    }
    Ok(())
}

//! DSpark target-draw matching, serial and joint slots. The drafter never draws
//! from the target sampler. A mismatch *is* the next canonical target token;
//! neither the discarded tail nor the selector can advance its RNG/grammar.
use super::*;
use crate::inference::models::deepseek4::flash1017::{Draft, Flash1017};

pub(super) mod joint;
#[cfg(test)]
mod law;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Verified {
    pub(super) accepted: usize,
    pub(super) consumed: usize,
    pub(super) next: Option<u32>,
}

pub(super) fn verify_prefix(
    proposals: &[u32],
    mut draw: impl FnMut(usize) -> Result<(u32, bool)>,
) -> Result<Verified> {
    ensure!(
        proposals.len() <= 5,
        "DSpark supports at most five proposals"
    );
    for row in 0..=proposals.len() {
        let (target, terminal) = draw(row)?;
        let matched = proposals.get(row) == Some(&target);
        if terminal || !matched {
            return Ok(Verified {
                accepted: row + usize::from(matched),
                consumed: row + 1,
                next: (!terminal).then_some(target),
            });
        }
    }
    unreachable!("bonus row has no proposal")
}

/// Counts and times only, never token IDs or text. Copied rounds are separate.
#[derive(Default)]
struct Rounds {
    /// Rounds by number of guesses sent to the target.
    lengths: [usize; 6],
    /// Guesses proposed and accepted at each position after the seed.
    proposed_at: [usize; 5],
    accepted_at: [usize; 5],
    draft: std::time::Duration,
    verify: std::time::Duration,
}

impl Rounds {
    fn record(&mut self, depth: usize, accepted: usize) {
        self.lengths[depth] += 1;
        self.proposed_at[..depth].iter_mut().for_each(|n| *n += 1);
        self.accepted_at[..accepted].iter_mut().for_each(|n| *n += 1);
    }
}

#[derive(Default)]
struct Receipt {
    rounds: Rounds,
    commit: std::time::Duration,
    rollback: std::time::Duration,
}

/// Retain E5's prompt and recovery anchors. This short-lived third snapshot
/// owns only overwriteable windows and incomplete compressor groups. The
/// suffix of append-only caches stays hidden on restore.
fn cycle(
    model: &mut Flash1017,
    draft: &Draft,
    inputs: &[u32],
    predicted: bool,
    receipt: &mut Receipt,
    mut draw: impl FnMut(&mut [f32]) -> Result<(u32, bool)>,
) -> Result<Verified> {
    let anchor = model.cache().snapshot()?;
    let result: Result<Verified> = (|| {
        let start = Instant::now();
        let (mut logits, taps, pools) = model.verify_block(inputs, predicted, Some(draft))?;
        receipt.rounds.verify += start.elapsed();
        let [rows, width] = *logits.shape() else {
            anyhow::bail!("invalid DSpark verification logits")
        };
        ensure!(
            rows == inputs.len() && width > 0,
            "DSpark target row count changed"
        );
        let mut rows = logits
            .as_logical_mut_slice::<f32>()?
            .chunks_exact_mut(width);
        let verified = verify_prefix(&inputs[1..], |_| {
            draw(rows.next().context("missing verification row")?)
        })?;
        let keep = verified.consumed;
        if keep < inputs.len() {
            let start = Instant::now();
            model.cache().retain_verified(&anchor, keep, pools)?;
            receipt.rollback += start.elapsed();
        }
        let start = Instant::now();
        draft.capture(model, &taps, 0..keep)?;
        receipt.commit += start.elapsed();
        Ok(verified)
    })();
    if result
        .as_ref()
        .is_err_and(|error| !is_fatal_command_buffer_error(error))
    {
        model
            .cache()
            .restore(&anchor)
            .context("rollback failed DSpark cycle")?;
    }
    result
}

// The pending token is not in the committed ledger yet. Match it and
// the preceding 23 IDs, requiring all five successors to be committed.
fn copy_proposals(history: &[u32], seed: u32) -> Option<&[u32]> {
    let history = &history[history.len().saturating_sub(65_536)..];
    let suffix = history.last_chunk::<23>()?;
    let mut end = history.len() - 5;
    while end >= 23 + 16 {
        // Check the last two IDs in parallel before comparing whole suffixes.
        let last = history[..end].last_chunk::<16>()?;
        let prev = history[..end - 1].last_chunk::<16>()?;
        let mut hit = false;
        for i in 0..16 {
            hit |= (last[i] == seed) & (prev[i] == suffix[22]);
        }
        if hit {
            for i in (end - 16..end).rev() {
                if history[i] == seed && &history[i - 23..i] == suffix {
                    return Some(&history[i + 1..i + 6]);
                }
            }
        }
        end -= 16;
    }
    let start = history[..end]
        .windows(24)
        .rposition(|w| w[23] == seed && &w[..23] == suffix)?;
    Some(&history[start + 24..start + 29])
}

#[test]
fn copies_use_the_newest_complete_match_in_the_retained_prefix() {
    let first: Vec<u32> = (1..=29).collect();
    let mut later = first.clone();
    later[28] = 0;
    let suffix = &first[..23];
    let mut history = [first.as_slice(), later.as_slice(), suffix].concat();
    assert_eq!(copy_proposals(&history, 24), Some(&later[24..]));
    assert_eq!(copy_proposals(&history, 25), None);
    history.truncate(first.len());
    history.extend_from_slice(suffix);
    assert_eq!(copy_proposals(&history, 24), Some(&first[24..]));
    history[29] = 0;
    assert_eq!(copy_proposals(&history, 24), None);
    assert_eq!(copy_proposals(&[1; 28], 1), None);
    assert_eq!(copy_proposals(&[1; 29], 1), Some(&[1; 5][..]));
    assert_eq!(copy_proposals(&[], 1), None);
}

#[test]
fn copy_search_respects_vector_edges_and_history_limit() {
    let run: Vec<u32> = (1..=29).collect();
    // The first four candidates are the scalar tail of a 65,536-token search.
    for start in [0, 3, 4, 19, 20] {
        let mut history = vec![0; 65_536];
        history[start..start + 29].copy_from_slice(&run);
        history[65_513..].copy_from_slice(&run[..23]);
        // A newer two-ID hit is not sufficient to accept this proposal.
        history[401..403].copy_from_slice(&[23, 24]);
        assert_eq!(copy_proposals(&history, 24), Some(&run[24..]));
        history.extend_from_slice(&run[..23]);
        assert_eq!(copy_proposals(&history, 24), None);
    }
}

/// Noise for a lone agent's guesses. The target always draws at full noise.
pub(in crate::serve::api) fn solo_dice(mut dice: Dice) -> Dice {
    dice.temperature *= super::super::policy::SOLO_NOISE;
    dice
}

// A prediction always runs the full drafter, even when fewer guesses fit
// the target's remaining completion or per-lane row budget.
fn proposal_depth(k: usize, remaining: usize, available: usize, lane_rows: usize) -> Result<usize> {
    ensure!(
        remaining > 0 && available > 0 && lane_rows > 0,
        "DSpark decode exceeded its token budget"
    );
    Ok(if available >= k {
        k.min(remaining - 1).min(available - 1).min(lane_rows - 1)
    } else {
        0
    })
}

#[test]
fn verification_never_borrows_another_slots_row_or_draws_past_the_budget() {
    for (remaining, available, rows, want) in [
        (50, 50, 1, 0),
        (50, 50, 3, 2),
        (3, 50, 6, 2),
        (1, 50, 6, 0),
        (50, 4, 6, 0),
        (50, 5, 6, 4),
        (50, 6, 512, 5),
    ] {
        assert_eq!(proposal_depth(5, remaining, available, rows).unwrap(), want);
    }
    assert!(proposal_depth(5, 0, 100, 6).is_err());
    assert!(proposal_depth(5, 1, 0, 6).is_err());
}

pub(super) fn run(
    loaded: &mut Deepseek41LoadedModel,
    decode: &mut Decode,
    params: &SamplingParams,
    client: Client<'_>,
    supervisor: &EngineSupervisor,
    mut token: u32,
    cached_tokens: usize,
) -> Result<()> {
    let draft = loaded.draft.as_ref().context("DSpark is not bound")?;
    let model = loaded.session.decode_model()?;
    let mut receipt = Receipt::default();
    let mut policy = super::super::policy::Policy::default();
    let adaptive = loaded.plain_cost.is_some();
    let k = draft.block_size().min(5);
    let lookup =
        adaptive && params.v41_images.is_none() && loaded.device.name() == "Apple M5 Ultra";
    let mut copy_histogram = [0usize; 6];
    let mut inputs = [0; 6];
    loop {
        client.check()?;
        let remaining = decode.max_tokens - decode.generated.len();
        let available = model.cache().plan().context() - model.cache().position();
        let mut depth = proposal_depth(k, remaining, available, inputs.len())?;
        let start_round = Instant::now();
        inputs[0] = token;
        let propose = depth > 0 && (!adaptive || policy.pause.draft());
        let copy = if propose && lookup && depth == 5 {
            copy_proposals(model.cache().committed_tokens(), token)
        } else {
            None
        };
        // Only predict primes the Engram seed and selects calibration bins.
        let predicted = propose && copy.is_none();
        if let Some(ids) = copy {
            inputs[1..].copy_from_slice(ids);
        } else if predicted {
            let start = Instant::now();
            let dice = decode.dice(params).map(|dice| if adaptive { solo_dice(dice) } else { dice });
            let (ids, confidence, leads) = supervised_gpu_call(supervisor, "deepseek41_draft", || {
                draft.predict(model, token, dice)
            })?;
            let ids = ids.as_logical_slice::<i32>()?;
            ensure!(
                ids.len() == k + 1 && ids[0] == token as i32,
                "DSpark proposal block changed"
            );
            if adaptive {
                let confidence = confidence.as_logical_slice::<f32>()?;
                ensure!(confidence.len() == k, "DSpark confidence block changed");
                depth = super::super::policy::solo(&confidence[..depth], &leads);
            }
            for (dst, &id) in inputs[1..][..depth].iter_mut().zip(&ids[1..]) {
                *dst = id.try_into()?;
            }
            receipt.rounds.draft += start.elapsed();
        } else {
            depth = 0;
        }
        client.check()?;
        let start_verify = Instant::now();
        let verified = supervised_gpu_call(supervisor, "deepseek41_verify", || {
            cycle(
                model,
                draft,
                &inputs[..=depth],
                predicted,
                &mut receipt,
                |row| {
                    client.check()?;
                    // Stage stream bytes in Output.raw until the target, compressed
                    // pools and all three draft windows agree on the new cursor.
                    decode.draw(params, None, &loaded.tokenizer, &loaded.eos_token_ids, row)
                },
            )
        })?;
        decode.activity.record(predicted, depth, verified.accepted);
        if let Some(plain) = &mut loaded.plain_cost {
            if depth == 0 {
                plain.sample(start_verify.elapsed());
            }
            if predicted {
                policy.record(
                    plain,
                    depth,
                    verified.accepted,
                    verified.consumed,
                    start_round.elapsed(),
                );
            }
        }
        if predicted {
            receipt.rounds.record(depth, verified.accepted);
        } else if propose {
            copy_histogram[verified.accepted] += 1;
        }
        // Verification has committed (or rolled back) before publishing counts.
        decode.report_ui();
        decode.output.publish(client.events())?;
        let Some(next) = verified.next else { break };
        token = next;
    }
    let rounds = &receipt.rounds;
    tracing::info!(prompt = decode.prompt_tokens, cached_tokens, adaptive, skipped=policy.pause.skipped,
        proposed = decode.activity.proposed, accepted = decode.activity.accepted,
        lengths = ?rounds.lengths, proposed_at = ?rounds.proposed_at, accepted_at = ?rounds.accepted_at,
        copy_histogram = ?copy_histogram, delivered = decode.generated.len(),
        draft_us = rounds.draft.as_micros() as u64, verify_us = rounds.verify.as_micros() as u64,
        commit_us = receipt.commit.as_micros() as u64, rollback_us = receipt.rollback.as_micros() as u64,
        "Flash-1017 DSpark target-draw matching");
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "Metal and converted B3 DSpark fixture"]
fn converted_dspark_transactions() -> Result<()> {
    use crate::inference::models::deepseek4::flash1017::draft_tests::fixture;
    let root =
        std::path::PathBuf::from(std::env::var_os("HF2Q_D2_REPLAY").context("set HF2Q_D2_REPLAY")?);
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut model, weights, tokens) = fixture(&root, true)?;
    let draft = Draft::new(&model, weights)?;
    let image = |model: &mut Flash1017| -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        model.cache().write_image(&mut bytes)?;
        Ok(bytes)
    };
    let empty = model.cache().snapshot()?;
    let (_, taps) = model.forward_with_taps(&tokens[..3])?;
    assert!(draft.propose(&mut model, tokens[3]).is_err());
    draft.capture(&mut model, &taps, 0..3)?;
    assert!(draft.capture(&mut model, &taps, 0..3).is_err());
    let seed = image(&mut model)?;
    let block = draft.propose(&mut model, tokens[3])?;
    let ids = block.ids.as_logical_slice::<i32>()?;
    let inputs = ids
        .iter()
        .map(|&id| u32::try_from(id))
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(inputs.len(), 3);
    assert_eq!(inputs[0], tokens[3]);
    assert_eq!(image(&mut model)?, seed);
    let anchor = model.cache().snapshot()?;
    let mut receipt = Receipt::default();
    // Start inside a ratio-two group. Force rejection at every legal offset,
    // including a bonus. Compare the complete surviving cache to serial.
    for accepted in 0..inputs.len() {
        let mut row = 0;
        let result = cycle(&mut model, &draft, &inputs, false, &mut receipt, |_| {
            let proposed = inputs.get(row + 1).copied().unwrap_or(0);
            let target = if row < accepted {
                proposed
            } else {
                (proposed + 1) % 64
            };
            row += 1;
            Ok((target, false))
        })?;
        assert_eq!(
            (result.accepted, result.consumed, row),
            (accepted, accepted + 1, accepted + 1)
        );
        let actual = image(&mut model)?;
        model.cache().restore(&anchor)?;
        for &id in &inputs[..=accepted] {
            let (_, taps) = model.forward_with_taps(&[id])?;
            draft.capture(&mut model, &taps, 0..1)?;
        }
        ensure!(
            image(&mut model)? == actual,
            "rollback differs from serial at {accepted}"
        );
        model.cache().restore(&anchor)?;
    }
    let mut calls = 0;
    let err = cycle(&mut model, &draft, &inputs, false, &mut receipt, |_| {
        calls += 1;
        ensure!(calls == 1, "cancelled");
        Ok((inputs[1], false))
    })
    .unwrap_err();
    assert_eq!(err.to_string(), "cancelled");
    assert_eq!(calls, 2);
    ensure!(
        image(&mut model)? == seed,
        "cancellation retained speculative rows"
    );
    let greedy = |row: &[f32]| {
        row.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .unwrap()
            .0 as u32
    };
    let mut verified = Vec::new();
    cycle(&mut model, &draft, &inputs, false, &mut receipt, |row| {
        let id = greedy(row);
        verified.push(id);
        Ok((id, false))
    })?;
    let (mut control, _, _) = fixture(&root, false)?;
    control.forward(&tokens[..3])?;
    let mut next = inputs[0];
    for expected in verified {
        let logits = control.forward(&[next])?;
        next = greedy(logits.as_logical_slice::<f32>()?);
        assert_eq!(next, expected);
    }
    model.cache().restore(&empty)?;
    for id in &tokens[..3] {
        let (_, taps) = model.forward_with_taps(&[*id])?;
        draft.capture(&mut model, &taps, 0..1)?;
    }
    ensure!(
        image(&mut model)? == seed,
        "serial and matrix draft capture differ"
    );
    let retry = draft.propose(&mut model, tokens[3])?;
    assert_eq!(retry.ids.as_logical_slice::<i32>()?, ids);
    Ok(())
}

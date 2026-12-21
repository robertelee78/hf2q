//! D3: exercise the verifier with real request-local sampling and grammar state.

use std::time::Instant;

use anyhow::Result;
use tokio::sync::mpsc;

use super::super::{check_client, Flash1017Sampler, Output, SamplingParams};
use super::verify_prefix;
use crate::serve::api::{engine::GrammarKind, grammar};

fn constrained(rule: &str, pieces: &[&str]) -> SamplingParams {
    SamplingParams {
        grammar: Some(grammar::parse(rule).expect("fixture grammar")),
        grammar_kind: GrammarKind::ResponseFormat,
        token_bytes: Some(
            pieces
                .iter()
                .map(|s| s.as_bytes().to_vec())
                .collect::<Vec<_>>()
                .into(),
        ),
        logprobs: true,
        top_logprobs: 5,
        ..Default::default()
    }
}

#[test]
fn masked_greedy_tie_and_terminal_match_or_replacement() -> Result<()> {
    for logprobs in [false, true] {
        let mut params = constrained("root ::= [ab] [ab]\n", &["x", "a", "b", "eos"]);
        params.logprobs = logprobs;
        for last in [2, 3] {
            let mut sampler = Flash1017Sampler::new(&params, &[3])?;
            let mut generated = Vec::new();
            let result = verify_prefix(&[1, 1, last, 1, 1], |row| {
                assert_eq!(row, generated.len());
                let (id, record) = sampler.sample(&mut [90., 1., 1., 80.], &generated)?;
                if logprobs {
                    let record = record.unwrap();
                    assert_eq!(record.token_id, id);
                    if row < 2 {
                        let lp = -std::f32::consts::LN_2;
                        assert!((record.logprob - lp).abs() < 1e-6);
                        assert_eq!(record.top, [(1, record.logprob), (2, record.logprob)]);
                    } else {
                        assert_eq!(record.top, [(3, 0.)]);
                    }
                } else {
                    assert!(record.is_none());
                }
                generated.push(id);
                Ok((id, id == 3))
            })?;
            assert_eq!(generated, [1, 1, 3]);
            assert_eq!(result.accepted, if last == 3 { 3 } else { 2 });
            assert_eq!((result.consumed, result.next), (3, None));
            sampler.finish("stop")?;
            assert_eq!(sampler.into_state().masked_draws(), 3);
        }
    }
    Ok(())
}

#[test]
fn split_stop_ends_block_before_tail_delivery() -> Result<()> {
    let params = SamplingParams {
        stop_strings: vec!["END".into()],
        ..Default::default()
    };
    let mut output = Output::new(&params, None, None, Instant::now());
    let pieces = ["answer E", "NDsuffix"];
    let result = verify_prefix(&[0, 1, 2, 3, 4], |row| {
        Ok((
            row as u32,
            output.push(pieces[row], &params.stop_strings, None)?,
        ))
    })?;
    assert_eq!(
        (result.accepted, result.consumed, result.next),
        (2, 2, None)
    );
    assert_eq!(output.finish("stop", None)?.text, "answer ");
    Ok(())
}

#[test]
fn unary_disconnect_stops_speculation_before_another_target_draw() {
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    let client = super::super::Client::Unary(&tx);
    let mut drawn = Vec::new();
    let result = verify_prefix(&[0; 5], |row| {
        if row == 2 {
            rx.close();
        }
        client.check()?;
        drawn.push(row);
        Ok((0, false))
    });
    assert!(result.unwrap_err().to_string().contains("disconnected"));
    assert_eq!(drawn, [0, 1]);
}

#[test]
fn cancellation_and_sampling_error_abort_before_later_rows() -> Result<()> {
    let params = SamplingParams::default();
    for cancel in [true, false] {
        let (tx, mut rx) = mpsc::channel(1);
        let mut sampler = Flash1017Sampler::new(&params, &[])?;
        let mut generated = Vec::new();
        let mut attempts = Vec::new();
        let result = verify_prefix(&[0; 5], |row| {
            attempts.push(row);
            if cancel && row == 2 {
                rx.close();
            }
            check_client(Some(&tx))?;
            let logit = if row == 2 { f32::NEG_INFINITY } else { 1. };
            let (id, _) = sampler.sample(&mut [logit], &generated)?;
            generated.push(id);
            Ok((id, false))
        });
        let error = result.err().expect("failed row must abort verification");
        let reason = if cancel { "disconnected" } else { "no finite" };
        assert!(format!("{error:#}").contains(reason));
        assert_eq!(attempts, [0, 1, 2]);
        assert_eq!(generated, [0, 0]);
    }
    Ok(())
}

#[test]
fn forced_close_crosses_rejection_then_arms_answer_mask() -> Result<()> {
    let params = SamplingParams {
        reasoning_forced_open: true,
        thinking_token_budget: Some(1),
        reasoning_end_tokens: Some(vec![1, 2].into()),
        temperature: 0.8,
        seed: Some(0),
        ..constrained("root ::= [ab]\n", &["why", "</thi", "nk>", "a", "b", "eos"])
    };
    let mut sampler = Flash1017Sampler::new(&params, &[5])?;
    let mut generated = Vec::new();
    // The answer uses generated position three (not draw number one). The
    // close pieces are forced, not sampled, even though 'why' outranks them.
    let answer = if word(0, 3) < 1 << 31 { 3 } else { 4 };
    let mut draw = |_: usize| {
        let (id, record) = sampler.sample(&mut [80., 0., 0., 2., 2., 90.], &generated)?;
        let record = record.unwrap();
        assert_eq!(record.token_id, id);
        if matches!(generated.len(), 1 | 2) {
            assert_eq!(record.logprob, 0.);
            assert!(record.top.is_empty());
        }
        generated.push(id);
        Ok((id, id == 5))
    };
    let first = verify_prefix(&[0, 1, 0, 0, 0], &mut draw)?;
    assert_eq!(
        (first.accepted, first.consumed, first.next),
        (2, 3, Some(2))
    );
    let second = verify_prefix(&[answer, 5, 0], draw)?;
    assert_eq!(
        (second.accepted, second.consumed, second.next),
        (2, 2, None)
    );
    assert_eq!(generated, [0, 1, 2, answer, 5]);
    sampler.finish("stop")?;
    // Initial reasoning is boundary-masked, two forced close pieces are not
    // draws, and the answer plus EOS use the active answer grammar.
    assert_eq!(sampler.into_state().masked_draws(), 3);
    Ok(())
}

// Independent SplitMix64 counter oracle. Invert the permutation to put the
// real sampler exactly on either side of each discrete probability boundary.
const STEP: u64 = 0x9e3779b97f4a7c15;
const SPACE: u64 = 1 << 32;

fn word(seed: u64, position: usize) -> u32 {
    let mut x = seed;
    for _ in 0..=position {
        x = x.wrapping_add(STEP);
    }
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((x ^ (x >> 31)) >> 32) as u32
}

fn seed_for(draw: u32, position: usize) -> u64 {
    let mut x = u64::from(draw) << 32;
    x = (x ^ (x >> 31) ^ (x >> 62)).wrapping_mul(0x319642b2d24d8ec3);
    x = (x ^ (x >> 27) ^ (x >> 54)).wrapping_mul(0x96de1b173f119089);
    x ^= (x >> 30) ^ (x >> 60);
    x.wrapping_sub(STEP.wrapping_mul(position as u64 + 1))
}

// ADR-066 B6. Grammar forces two repeated IDs, then admits a..d. The
// highest raw logit is illegal; d is legal but outside the nucleus.
const RAW: [f32; 5] = [20., 2., 1., 0.625, -6.];

fn sampled(seed: u64) -> SamplingParams {
    SamplingParams {
        seed: Some(seed),
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.,
        repetition_penalty: 1.,
        presence_penalty: 0.5,
        frequency_penalty: 0.25,
        ..constrained("root ::= \"aa\" [a-d]+\n", &["x", "a", "b", "c", "d"])
    }
}

fn softmax(scores: &mut [(u32, f32)]) {
    let max = scores[0].1;
    let mut z = 0.;
    for (_, value) in scores.iter_mut() {
        *value = (*value - max).exp();
        z += *value;
    }
    for (_, value) in scores {
        *value *= z.recip();
    }
}

// Upper exclusive endpoints in the original 2^32-word space. The sampler
// subtracts rounded f32 masses, so rounding a cumulative CDF is not exact.
fn intervals(previous: &[u32]) -> Vec<(u32, u64)> {
    if previous.len() < 2 {
        return vec![(1, SPACE)];
    }
    let mut scores = [1, 2, 3, 4].map(|id| {
        let n = previous.iter().filter(|&&token| token == id).count();
        let penalty = if n == 0 { 0. } else { 0.5 + 0.25 * n as f32 };
        (id, RAW[id as usize] - penalty)
    });
    // Stable ID order; top-k 40 covers the vocabulary, min-p is disabled.
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut nucleus = scores;
    softmax(&mut nucleus);
    let mut mass = 0.;
    let keep = nucleus
        .iter()
        .position(|&(_, p)| {
            mass += p;
            mass >= 0.95
        })
        .unwrap()
        + 1;
    let support = &mut scores[..keep];
    for (_, score) in support.iter_mut() {
        *score *= 1.25;
    }
    softmax(support);
    let z: f32 = support.iter().map(|&(_, p)| p).sum();
    let mut ranges = Vec::with_capacity(keep);
    for (i, &(id, _)) in support.iter().enumerate() {
        let mut low = 0;
        let mut high = SPACE;
        if i + 1 < keep {
            while low < high {
                let mid = (low + high) / 2;
                let mut residual = mid as f32 / SPACE as f32;
                for &(_, p) in &support[..=i] {
                    residual -= p / z;
                }
                if residual < 0. {
                    low = mid + 1;
                } else {
                    high = mid;
                }
            }
        } else {
            // The final candidate also owns the rounded draw at 1.0.
            low = SPACE;
        }
        ranges.push((id, low));
    }
    ranges
}

fn expected(previous: &[u32], seed: u64) -> u32 {
    let draw = u64::from(word(seed, previous.len()));
    intervals(previous)
        .into_iter()
        .find(|&(_, end)| draw < end)
        .unwrap()
        .0
}

#[test]
fn seeded_rejection_at_every_offset_and_bonus_keep_target_counter() -> Result<()> {
    let params = sampled(0);
    let mut serial = Vec::new();
    for _ in 0..9 {
        serial.push(expected(&serial, 0));
    }
    for offset in 0..=5 {
        let mut proposals = [0; 5];
        proposals[..offset].copy_from_slice(&serial[2..2 + offset]);
        let mut sampler = Flash1017Sampler::new(&params, &[])?;
        let mut generated = Vec::new();
        for _ in 0..2 {
            generated.push(sampler.sample(&mut { RAW }, &generated)?.0);
        }
        let result = verify_prefix(&proposals, |row| {
            assert_eq!(row + 2, generated.len());
            let (id, record) = sampler.sample(&mut { RAW }, &generated)?;
            assert_eq!(record.unwrap().token_id, serial[row + 2]);
            generated.push(id);
            Ok((id, false))
        })?;
        assert_eq!(result.accepted, offset);
        assert_eq!(result.consumed, offset + 1);
        assert_eq!(result.next, Some(serial[offset + 2]));
        assert_eq!(generated, serial[..offset + 3]);
        // Resume on the same live state, never counting rejected draft rows.
        while generated.len() < serial.len() {
            generated.push(sampler.sample(&mut { RAW }, &generated)?.0);
        }
        assert_eq!(generated, serial);
    }
    Ok(())
}

#[test]
fn exact_discrete_mass_for_every_proposal_at_each_seeded_prefix() -> Result<()> {
    let mut probe = sampled(0);
    let mut prefix = vec![1, 1];
    for _ in 0..6 {
        let ranges = intervals(&prefix);
        assert!(ranges.len() >= 2);
        let mut start = 0;
        for (target, end) in ranges {
            assert!(end > start && (1..=3).contains(&target));
            // Monotone inverse sampling: endpoints pin every integer interval,
            // including adjacent words rounding to the same float. Replay the
            // seed-zero history as singleton rows under the probe seed so
            // counts, grammar and the generated-position counter all agree.
            for draw in [start, end - 1] {
                let seed = seed_for(draw as u32, prefix.len());
                assert_eq!(u64::from(word(seed, prefix.len())), draw);
                probe.seed = Some(seed);
                for proposal in 0..=4 {
                    let mut sampler = Flash1017Sampler::new(&probe, &[])?;
                    for (i, &id) in prefix.iter().enumerate() {
                        let mut forced = [f32::NEG_INFINITY; 5];
                        forced[id as usize] = 0.;
                        assert_eq!(sampler.sample(&mut forced, &prefix[..i])?.0, id);
                    }
                    let mut history = prefix.clone();
                    let result = verify_prefix(&[proposal], |row| {
                        assert_eq!(row, history.len() - prefix.len());
                        let (id, _) = sampler.sample(&mut { RAW }, &history)?;
                        history.push(id);
                        Ok((id, false))
                    })?;
                    let matched = usize::from(proposal == target);
                    assert_eq!((result.accepted, result.consumed), (matched, matched + 1));
                    assert_eq!(history.len(), prefix.len() + matched + 1);
                    assert_eq!(history[prefix.len()], target);
                    let next = expected(&history[..prefix.len() + matched], seed);
                    assert_eq!(result.next, Some(next));
                    assert_eq!(history.last(), Some(&next));
                }
            }
            start = end;
        }
        assert_eq!(start, SPACE);
        prefix.push(expected(&prefix, 0));
    }
    Ok(())
}

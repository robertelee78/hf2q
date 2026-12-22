use super::*;
use crate::serve::api::engine::{GrammarKind, ToolCallPolicy};
use crate::serve::api::grammar;
use std::cell::Cell;

fn tokenizer() -> Tokenizer {
    Tokenizer::new(
        tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(
                [
                    ("x".to_owned(), 0),
                    ("STOP".to_owned(), 1),
                    ("eos".to_owned(), 2),
                ]
                .into_iter()
                .collect(),
            )
            .unk_token("x".into())
            .build()
            .unwrap(),
    )
}

fn decode(params: &SamplingParams) -> Result<Decode> {
    let mut decode = Decode::new(params, None, None, 3, 32, &[2])?;
    decode.prefill = Some((Instant::now(), 0));
    Ok(decode)
}

#[test]
fn response_evidence_distinguishes_eos_cap_stop_and_tool_completion() -> Result<()> {
    let tokenizer = tokenizer();
    for (kind, selected, expected, eos, ids) in [
        ("eos", 2, "stop", true, vec![]),
        ("cap", 0, "length", false, vec![0]),
        ("stop", 1, "stop", false, vec![1]),
        ("tool", 0, "tool_calls", false, vec![0]),
    ] {
        let mut params = SamplingParams {
            max_tokens: 1,
            ..Default::default()
        };
        if kind == "stop" {
            params.stop_strings = vec!["STOP".into()];
        }
        if kind == "tool" {
            params.grammar = Some(grammar::parse("root ::= \"x\"\n").expect("tool fixture"));
            params.grammar_kind = GrammarKind::ToolCallBodyRequired;
            params.tool_call_policy = ToolCallPolicy::Constrained;
            params.token_bytes =
                Some(vec![b"x".to_vec(), b"STOP".to_vec(), b"eos".to_vec()].into());
        }
        let mut decode = decode(&params)?;
        let mut row = [-10.; 3];
        row[selected] = 10.;
        let (_, terminal) = decode.draw(&params, None, &tokenizer, &[2], &mut row)?;
        assert!(terminal);
        let result = decode.finish(&params, None, &tokenizer, |response| {
            assert_eq!(response.generated_token_ids, ids);
            assert_eq!(response.eos, eos, "{kind}");
            assert_eq!(response.finish_reason, expected);
            assert_eq!(
                response.counters.plain, 0,
                "prompt draw is not a committed decode round"
            );
            assert_eq!(response.masked_draws, usize::from(kind == "tool"));
            Ok(())
        })?;
        assert_eq!(result.finish_reason, expected);
        assert_eq!(result.completion_tokens, ids.len());
    }
    Ok(())
}

#[test]
fn off_eos_keeps_the_previous_committed_token_without_counting_prompt_draw() -> Result<()> {
    let tokenizer = tokenizer();
    let params = SamplingParams {
        max_tokens: 4,
        ..Default::default()
    };
    let mut state = decode(&params)?;
    assert!(
        !state
            .draw(&params, None, &tokenizer, &[2], &mut [10., 0., 0.])?
            .1
    );
    state.record_plain();
    assert!(
        state
            .draw(&params, None, &tokenizer, &[2], &mut [0., 0., 10.])?
            .1
    );
    state.finish(&params, None, &tokenizer, |response| {
        assert_eq!(response.generated_token_ids, [0]);
        assert!(response.eos);
        assert_eq!(response.counters.plain, response.generated_token_ids.len());
        assert_eq!(response.counters.predicted, 0);
        assert_eq!(response.masked_draws, 0);
        Ok(())
    })?;
    Ok(())
}
#[test]
fn failed_grammar_or_stream_finalization_never_emits_completion() -> Result<()> {
    let tokenizer = tokenizer();
    let params = SamplingParams {
        grammar: Some(grammar::parse("root ::= \"xx\"\n").expect("incomplete answer fixture")),
        token_bytes: Some(vec![b"x".to_vec(), b"STOP".to_vec(), b"eos".to_vec()].into()),
        stop_strings: vec!["x".into()],
        max_tokens: 4,
        ..Default::default()
    };
    let mut state = decode(&params)?;
    assert!(
        state
            .draw(&params, None, &tokenizer, &[2], &mut [10., 0., 0.])?
            .1
    );
    let completed = Cell::new(false);
    assert!(state
        .finish(&params, None, &tokenizer, |_| {
            completed.set(true);
            Ok(())
        })
        .is_err());
    assert!(!completed.get());

    let params = SamplingParams {
        max_tokens: 1,
        ..Default::default()
    };
    let (tx, rx) = mpsc::channel(8);
    let mut state = Decode::new(&params, None, Some(&tx), 3, 32, &[2])?;
    state.prefill = Some((Instant::now(), 0));
    state.draw(&params, None, &tokenizer, &[2], &mut [10., 0., 0.])?;
    drop(rx);
    let result = state.finish(&params, Some(&tx), &tokenizer, |_| {
        completed.set(true);
        Ok(())
    });
    let cancellations = AtomicU64::new(0);
    assert!(cancelled_result(&result, tx.is_closed(), true));
    assert!(!cancelled_result(&result, tx.is_closed(), false));
    assert_eq!(
        classify_stream_result(result, tx.is_closed(), true, Some(&cancellations))?,
        SerialStreamEnd::ClientClosed
    );
    assert_eq!(cancellations.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert!(!completed.get());
    Ok(())
}

#[test]
fn normal_terminal_receiver_closure_still_completes_evidence() -> Result<()> {
    let tokenizer = tokenizer();
    let params = SamplingParams {
        max_tokens: 1,
        ..Default::default()
    };
    let (tx, mut rx) = mpsc::channel(8);
    let mut state = Decode::new(&params, None, Some(&tx), 3, 32, &[2])?;
    state.prefill = Some((Instant::now(), 0));
    state.draw(&params, Some(&tx), &tokenizer, &[2], &mut [10., 0., 0.])?;
    let receiver = std::thread::spawn(move || {
        while let Some(event) = rx.blocking_recv() {
            if matches!(event, GenerationEvent::Done { .. }) {
                return;
            }
        }
        panic!("stream closed without a terminal event");
    });
    let completed = Cell::new(false);
    let result = state.finish(&params, Some(&tx), &tokenizer, |response| {
        receiver.join().expect("normal terminal consumer");
        // Receiver closure after Done is acknowledgement, not cancellation.
        assert!(tx.is_closed());
        assert_eq!(response.generated_token_ids, [0]);
        assert_eq!(response.finish_reason, "length");
        completed.set(true);
        Ok(())
    });
    assert!(!cancelled_result(&result, tx.is_closed(), true));
    assert!(completed.get());
    assert_eq!(result?.completion_tokens, 1);
    Ok(())
}

#[test]
fn serial_trace_failure_after_done_is_not_counted_as_disconnect() -> Result<()> {
    let tokenizer = tokenizer();
    let params = SamplingParams { max_tokens: 1, ..Default::default() };
    let (tx, mut rx) = mpsc::channel(8);
    let mut state = Decode::new(&params, None, Some(&tx), 3, 32, &[2])?;
    state.prefill = Some((Instant::now(), 0));
    state.draw(&params, Some(&tx), &tokenizer, &[2], &mut [10., 0., 0.])?;
    let receiver = std::thread::spawn(move || {
        while let Some(event) = rx.blocking_recv() {
            if matches!(event, GenerationEvent::Done { .. }) { return; }
        }
        panic!("missing normal terminal event");
    });
    let result = state.finish(&params, Some(&tx), &tokenizer, |_| {
        receiver.join().expect("normal terminal consumer");
        Err(anyhow::anyhow!("trace output unavailable"))
    });
    let cancellations = AtomicU64::new(0);
    assert!(!cancelled_result(&result, tx.is_closed(), true));
    let error = classify_stream_result(result, tx.is_closed(), true, Some(&cancellations))
        .expect_err("post-terminal evidence failure must propagate");
    assert!(error.is::<crate::serve::api::omp_trace::CompletionFailure>());
    assert!(format!("{error:#}").contains("trace output unavailable"));
    assert_eq!(cancellations.load(std::sync::atomic::Ordering::Relaxed), 0);
    Ok(())
}

#[test]
fn unary_receiver_closure_is_cancelled_unless_the_engine_has_failed() {
    let (reply, receiver) = oneshot::channel::<Result<GenerationResult>>();
    let unary = Client::Unary(&reply);
    assert!(unary.check().is_ok());
    drop(receiver);
    let disconnected = Err(unary.check().expect_err("closed unary client"));
    assert!(cancelled_result(&disconnected, reply.is_closed(), true));
    assert!(!cancelled_result(&disconnected, reply.is_closed(), false));
}

#[test]
fn response_rounds_count_neural_and_copy_acceptance_including_terminal_matches() -> Result<()> {
    let mut counts = F5Counters::default();
    for (predicted, proposals, targets, terminal) in [
        (true, vec![1, 2, 3], vec![9], false),
        (true, vec![1, 2, 3], vec![1, 9], false),
        (true, vec![1, 2], vec![1, 2], true),
        (false, vec![3, 4], vec![3, 9], false),
        (false, vec![], vec![5], false),
    ] {
        let result = spec::verify_prefix(&proposals, |row| {
            Ok((targets[row], terminal && row + 1 == targets.len()))
        })?;
        counts.record(predicted, proposals.len(), result.accepted);
    }
    assert_eq!(
        (counts.predicted, counts.proposed, counts.accepted),
        (3, 8, 3)
    );
    assert_eq!((counts.copied, counts.copy_hits, counts.plain), (1, 1, 1));
    Ok(())
}

//! E5 uses the E8 long-context copy of B3 main; the original 16-position
//! checkpoint cannot hold a native tool call and its result. This test is
//! teacher-forced cache parity, not a grammar or text-quality claim.

use std::{collections::BTreeMap, path::PathBuf};

use super::*;
use crate::core::split_artifact::resolve_split_bundle;

fn agentic_turns(options: &EncodeOptions) -> Result<[Vec<u32>; 3]> {
    let tokenizer = official_tokenizer()?;
    let messages = messages_from_json(
        r#"[
        {"role":"user","content":"Read lib.rs before editing it."},
        {"role":"assistant","tool_calls":[{"id":"read1","function":{"name":"read","arguments":{"path":"lib.rs"}}}]},
        {"role":"tool","tool_call_id":"read1","content":"fn add() {}"},
        {"role":"assistant","content":"The body is empty."},
        {"role":"user","content":"Add a test."}
    ]"#,
    )?;
    // B3 has only 64 embedding rows. Give each encountered official ID one
    // distinct synthetic ID across *all* turns. No truncation, modulo folding,
    // message-count prefix, or substitution of mock graph layers.
    let mut vocabulary = BTreeMap::new();
    let mut render = |end| -> Result<Vec<u32>> {
        let (prompt, mut ids) =
            tokenizer.encode_messages(&messages[..end], &[], options.clone())?;
        if end >= 3 {
            assert!(prompt.as_str().contains("<｜DSML｜ invoke name=\"read\">"));
            assert!(prompt
                .as_str()
                .contains("<tool_result>fn add() {}</tool_result>"));
        }
        for id in &mut ids {
            let next = vocabulary.len() as u32;
            *id = *vocabulary.entry(*id).or_insert(next);
            ensure!(*id < 64, "agentic fixture exceeds the B3 vocabulary");
        }
        Ok(ids)
    };
    let turns = [render(1)?, render(3)?, render(5)?];
    assert!(turns[1].starts_with(&turns[0]) && turns[2].starts_with(&turns[1]));
    Ok(turns)
}

fn assert_bound(result: &Prefill, previous: &[u32], committed: &[u32], input: &[u32]) {
    let lcp = committed
        .iter()
        .zip(input)
        .take_while(|(a, b)| a == b)
        .count();
    assert!(result.cached_tokens >= previous.len()); // B6 agentic slack: 0
    assert!(result.cached_tokens <= lcp);
    eprintln!(
        "1017 {:?}: P={} L={lcp} C={} next={}",
        result.source,
        previous.len(),
        result.cached_tokens,
        input.len()
    );
}

fn logits(result: Prefill) -> Result<Vec<f32>> {
    let values = result.logits.as_slice::<f32>()?;
    assert_eq!(values.len(), 64);
    assert!(values.iter().all(|v| v.is_finite()));
    Ok(values.to_vec())
}

#[test]
#[ignore = "Metal and converted 128-position B3 main; run scripts/adr066_replay/prepare_gcd.py first"]
fn converted_agentic_live_recovery_and_restart() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF2Q_E8_REPLAY").context("set HF2Q_E8_REPLAY")?);
    let bundle =
        resolve_split_bundle(&root.join("model.hf2q.json"))?.context("missing B3 publication")?;
    let options = EncodeOptions::new(ThinkingMode::Chat);
    let [first, second, third] = agentic_turns(&options)?;
    let store = tempfile::tempdir()?;
    let path = store.path().join("coding.anchor");
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    // Serial rows make the cold comparison bitwise, independent of where
    // the live, prompt and recovery suffixes begin.
    let load = || -> Result<PrefixSession> {
        let gguf = GgufFile::open(bundle.first_shard_path())?;
        let table = gguf
            .tensor_info(ENGRAM_TABLE_NAME)
            .context("missing Engram")?
            .shard_index;
        let (mut session, _) = PrefixSession::load(
            gguf,
            GpuContext::new()?,
            128,
            1,
            Execution::Diagnostic { flash: false },
            Some(bundle.manifest().text.identity_sha256.as_str()),
            Default::default(),
            None,
        )?;
        let identity = session.model.cache().identity;
        let text = &bundle.manifest().text;
        assert_eq!(hex::encode(identity.model_sha256), text.identity_sha256);
        assert_eq!(
            hex::encode(identity.engram_sha256),
            text.shards[table].sha256
        );
        Ok(session)
    };
    let mut session = load()?;
    let cold = session.prefill(&first, &options, None)?;
    assert_eq!((cold.source, cold.cached_tokens), (PrefixSource::Cold, 0));
    let prior = first.len() + 2;
    let mut scratch = Default::default();
    for &id in &second[first.len()..prior] {
        session.commit_token(id, &mut scratch)?;
    }
    let live = session.prefill(&second, &options, None)?;
    assert_eq!(
        (live.source, live.cached_tokens),
        (PrefixSource::Live, prior)
    );
    assert_bound(&live, &first, &second[..prior], &second);
    let second_logits = logits(live)?;
    let second_image = image(session.model.cache())?;
    // Client rewrites the first output ID. The complete previous prompt,
    // not the older header-tail checkpoint, remains exactly reusable.
    let mut committed = second.clone();
    let output = third[second.len()] ^ 1;
    session.commit_token(output, &mut Default::default())?;
    committed.push(output);
    session.persist(&path)?;
    // Interrupt a cached follow-up after it has overwritten live windows.
    // The next attempt must restore the last prompt, not the partial suffix.
    let mut advanced = false;
    let cancelled = session.prefill_with(&third, &options, None, None, |model, chunk, remaining, scratch| {
        ensure!(!advanced, "client disconnected");
        advanced = true;
        model.prompt_chunk(chunk, &[], remaining, None, scratch)
    });
    assert_eq!(cancelled.err().unwrap().to_string(), "client disconnected");
    assert!(session.commit_token(0, &mut Default::default()).is_err());
    assert!(session.persist(&path).is_err());
    let prompt = session.prefill(&third, &options, None)?;
    assert_eq!(prompt.source, PrefixSource::Prompt);
    assert_eq!(prompt.cached_tokens, second.len());
    assert_bound(&prompt, &second, &committed, &third);
    let third_logits = logits(prompt)?;
    let third_image = image(session.model.cache())?;
    drop(session);

    let mut restarted = load()?;
    let disk = restarted.prefill(&third, &options, Some(&path))?;
    assert_eq!(disk.source, PrefixSource::Disk);
    assert_bound(&disk, &second, &committed, &third);
    assert_eq!(logits(disk)?, third_logits);
    assert_eq!(image(restarted.model.cache())?, third_image);
    let mut edited = third.clone();
    let first_change = third.len() - 3;
    edited[first_change] ^= 1;
    let recovery = restarted.prefill(&edited, &options, None)?;
    assert_eq!(recovery.source, PrefixSource::Recovery);
    assert!((first_change - 1..=first_change).contains(&recovery.cached_tokens));
    let edited_logits = logits(recovery)?;
    let changed = EncodeOptions {
        reasoning_effort: ReasoningEffort::new(100)?,
        ..options.clone()
    };
    // Even a byte-identical ledger is a full miss after a policy change.
    for (input, policy, expected) in [
        (&edited, &changed, &edited_logits),
        (&third, &options, &third_logits),
        (&second, &changed, &second_logits),
    ] {
        let clean = restarted.prefill(input, policy, Some(&path))?;
        assert_eq!((clean.source, clean.cached_tokens), (PrefixSource::Cold, 0));
        assert_eq!(&logits(clean)?, expected);
    }
    assert_eq!(image(restarted.model.cache())?, second_image);
    let thinking = EncodeOptions {
        thinking_mode: ThinkingMode::Thinking,
        ..changed
    };
    let reset = restarted.prefill(&third, &thinking, Some(&path))?;
    assert_eq!((reset.source, reset.cached_tokens), (PrefixSource::Cold, 0));
    assert_eq!(logits(reset)?, third_logits);
    assert_eq!(image(restarted.model.cache())?, third_image);
    Ok(())
}

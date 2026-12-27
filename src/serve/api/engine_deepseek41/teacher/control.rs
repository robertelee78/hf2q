use super::*;

#[test]
fn manifest_keeps_legacy_c9a_and_requires_explicit_target_only() -> Result<()> {
    let case = serde_json::json!({
        "name": "manifest", "session": 0, "prompt": 1, "count": 1, "ids": [31],
        "records": [{"mode": "last", "at": 0, "ids": [31], "tail": 0}],
        "forwarded": [], "cached": 0, "targets": [[0, 0]], "draft_blocks": []
    });
    let parse = |value: &serde_json::Value| Manifest::parse(&serde_json::to_vec(value)?);
    let legacy = parse(&serde_json::json!([case.clone()]))?;
    assert_eq!((legacy.0, legacy.1), (Profile::C9a, 8192));
    let mut explicit = serde_json::json!({
        "schema": "hf2q/adr066-teacher-v2",
        "profile": "m2-ista-target-only", "context": 16384, "cases": [case]
    });
    let target = parse(&explicit)?;
    assert_eq!((target.0, target.1), (Profile::M2IstaTargetOnly, 16384));
    explicit["cases"][0]["draft_blocks"] = serde_json::json!([0]);
    assert!(parse(&explicit).is_err());
    explicit["cases"][0]["draft_blocks"] = serde_json::json!([]);
    explicit["cases"][0]["records"][0]["mode"] = serde_json::json!("draft");
    assert!(parse(&explicit).is_err());
    explicit["profile"] = serde_json::json!("c9a");
    assert_eq!(parse(&explicit)?.0, Profile::C9a);
    for (field, invalid) in [
        ("schema", serde_json::json!("hf2q/adr066-teacher-v3")),
        ("profile", serde_json::json!("target-only")),
        ("context", serde_json::json!(0)),
        ("context", serde_json::json!(-1)),
        ("context", serde_json::json!(1.5)),
        ("context", serde_json::json!(4294967296_u64)),
        ("cases", serde_json::json!([])),
    ] {
        let mut changed = explicit.clone();
        changed[field] = invalid;
        assert!(parse(&changed).is_err(), "accepted invalid {field}");
    }
    for field in ["schema", "profile", "context", "cases"] {
        let mut missing = explicit.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(parse(&missing).is_err(), "accepted missing {field}");
    }
    Ok(())
}

// This module and the capture entry point are compiled only by cfg(test).
// Neither a normal serve process nor a normal test run enables this model load.
#[test]
#[ignore = "requires the actual M2 ISTA model and an exclusive GPU reservation"]
fn m2_capture_preserves_greedy() -> Result<()> {
    let path = |name: &str| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .with_context(|| format!("set {name}"))
    };
    let output = path("HF2Q_G7_OUTPUT")?;
    fs::create_dir(&output)?;
    let options = LoadOptions {
        model_path: path("MODEL")?,
        tokenizer_path: None,
        config_path: None,
        dwq_overlay_path: None,
        kv_persist_dir: None,
        kv_persist_budget_bytes: 0,
        glp_path: None,
        glp_alpha: None,
        kv_graft_path: None,
        mmproj_path: None,
        lcp_resume_budget: LcpResumeBudget::DEFAULT,
    };
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut loaded = Deepseek41LoadedModel::load_with_context(&options, Some(512), None)?;
    ensure!(loaded.draft.is_none(), "M2 control must not load a drafter");
    let prompt = loaded
        .tokenizer
        .encode(
            "Complete this Rust function: fn add(a: i32, b: i32) -> i32 { a",
            false,
        )
        .map_err(|error| anyhow::anyhow!("encode control: {error}"))?
        .get_ids()
        .to_vec();
    let params = crate::serve::api::engine::SamplingParams {
        temperature: 0.0,
        max_tokens: 16,
        ..Default::default()
    };
    let encoding = EncodeOptions::new(ThinkingMode::Chat);
    let mut observations = Vec::new();
    for capture in [false, true] {
        loaded.session.reset()?;
        let prefill = loaded.session.prefill_with(
            &prompt,
            &encoding,
            None,
            &Default::default(),
            |model, chunk, remaining, scratch| {
                model.prompt_chunk(chunk, &[], remaining, None, scratch)
            },
        )?;
        ensure!(prefill.cached_tokens == 0, "control must start cold");
        let mut decode = Decode::new(
            &params,
            None,
            None,
            prompt.len(),
            loaded.context_limit(),
            &loaded.eos_token_ids,
        )?;
        let mut scores = if capture {
            Some(fs::File::create_new(output.join("control.f32"))?)
        } else {
            None
        };
        let mut logits = prefill.logits;
        let mut scratch = PromptScratch::default();
        loop {
            if let Some(file) = &mut scores {
                let n = logits.shape()[0];
                write_scores(file, &logits, n - 1..n)?;
            }
            let token = decode.sample(
                &params,
                None,
                &loaded.tokenizer,
                &loaded.eos_token_ids,
                loaded.cfg.vocab_size as usize,
                logits,
                0,
            )?;
            let Some(token) = token else { break };
            decode.record_plain();
            logits = loaded.session.commit_token(token, &mut scratch)?;
        }
        let mut ids = Vec::new();
        let result = decode.finish(&params, None, &loaded.tokenizer, |response| {
            ids = response.generated_token_ids.to_vec();
            Ok(())
        })?;
        observations.push(serde_json::json!({
            "capture": capture, "ids": ids, "text": result.text,
            "reasoning": result.reasoning_text, "finish_reason": result.finish_reason,
            "completion_tokens": result.completion_tokens,
        }));
    }
    let equal = [
        "ids",
        "text",
        "reasoning",
        "finish_reason",
        "completion_tokens",
    ]
    .iter()
    .all(|key| observations[0][key] == observations[1][key]);
    fs::write(
        output.join("control.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "input_ids": prompt, "execution_served": loaded.adaptive_draft(),
            "observations": observations, "equal": equal,
        }))?,
    )?;
    ensure!(equal, "score capture changed the greedy answer");
    ensure!(
        observations[0]["completion_tokens"].as_u64().unwrap_or(0) > 0,
        "empty control answer"
    );
    Ok(())
}

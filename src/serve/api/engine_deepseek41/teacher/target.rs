//! Target-only capture uses ordinary prompt scheduling and prefix reuse.
//! The B2 records supply fixed tokens, not a forced C9a replay/cache schedule.
use super::*;

pub(super) fn collect(
    loaded: &mut Deepseek41LoadedModel,
    cases: &[Case],
    output: &Path,
) -> Result<()> {
    let mut audit = fs::File::create_new(output.join("target-cases.jsonl"))?;
    let encoding = EncodeOptions::new(ThinkingMode::Chat);
    let mut session = None;
    for (index, case) in cases.iter().enumerate() {
        ensure!(
            case.prompt > 0
                && case.count > 0
                && case.ids.len() == case.prompt + case.count - 1
                && case.targets.len() == case.count,
            "incomplete target case {}",
            case.name
        );
        if session != Some(case.session) {
            loaded.session.reset()?;
            session = Some(case.session);
        }
        let images = case.images(&mut loaded.vision)?;
        let mode = if images.is_some() { "vision" } else { "main" };
        let filename = format!("{index:03}.{mode}.f32");
        let mut scores = fs::File::create_new(output.join(&filename))?;
        serde_json::to_writer(
            &mut audit,
            &serde_json::json!({
                "event": "start", "index": index, "name": case.name,
                "session": case.session, "file": filename, "mode": mode,
                "prompt_tokens": case.prompt, "rows": case.count,
            }),
        )?;
        audit.write_all(b"\n")?;
        audit.flush()?;
        let prefill = loaded.session.prefill_with(
            &case.ids[..case.prompt],
            &encoding,
            None,
            &images.as_ref().map(|x| x.0.clone()).unwrap_or_default(),
            |model, chunk, remaining, scratch| {
                model.prompt_chunk(
                    chunk,
                    images.as_ref().map_or(&[], |x| x.1.as_slice()),
                    remaining,
                    None,
                    scratch,
                )
            },
        )?;
        let n = prefill.logits.shape()[0];
        write_scores(&mut scores, &prefill.logits, n - 1..n)?;
        let mut scratch = PromptScratch::default();
        for &token in &case.ids[case.prompt..] {
            let logits = loaded.session.commit_token(token, &mut scratch)?;
            write_scores(&mut scores, &logits, 0..1)?;
        }
        ensure!(
            loaded.session.decode_model()?.cache().committed_tokens() == case.ids,
            "target changed committed tokens at {}",
            case.name
        );
        scores.flush()?;
        ensure!(
            scores.metadata()?.len() == case.count as u64 * 129280 * 4,
            "target score row count at {}",
            case.name
        );
        serde_json::to_writer(
            &mut audit,
            &serde_json::json!({
                "event": "complete", "index": index, "name": case.name,
                "file": filename, "mode": mode, "rows": case.count,
                "cached_tokens": prefill.cached_tokens,
                "execution_served": loaded.adaptive_draft(),
            }),
        )?;
        audit.write_all(b"\n")?;
        audit.flush()?;
        eprintln!(
            "{} prompt={} cached={} rows={}",
            case.name, case.prompt, prefill.cached_tokens, case.count,
        );
    }
    Ok(())
}

//! Isolated proof worktree only. No device faults or target-path changes.
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

pub(crate) fn enabled() -> bool {
    std::env::var_os("INK_OPTIONAL_PROOF").is_some()
}

pub(crate) fn detailed() -> bool {
    enabled() && std::env::var("INK_OPTIONAL_PROOF_DETAIL").as_deref() != Ok("0")
}

pub(crate) fn event(value: serde_json::Value) {
    if enabled() {
        eprintln!("INK_PROOF {value}");
    }
}

/// Exercise the last FFN boundary before an emitting prompt tile is published.
pub(crate) fn conditioned_cancel(
    target: &mut super::super::Target<'_>,
    cold: &mut super::super::Target<'_>,
) -> anyhow::Result<()> {
    use std::{task::Poll, time::{Duration, Instant}};
    let tokens = [1000; 64];
    let until = Instant::now() + Duration::from_secs(30);
    let mut before = Vec::new();
    target.proof_state(&mut before)?;
    target.begin_prefill(&tokens, true)?;
    let mut reached = false;
    for _ in 0..128 {
        let slice = target.resume_row(1, until)?;
        anyhow::ensure!(slice.result.is_pending(), "head ran before conditioned cancel");
        if target.proof_conditioned_tile() {
            reached = true;
            break;
        }
    }
    anyhow::ensure!(reached && target.position() == 0, "missing pending final tile");
    anyhow::ensure!(
        target.optional_proof_state()["history_end"].as_u64() == Some(64),
        "private conditioning did not advance before publication"
    );
    target.cancel_row()?;
    anyhow::ensure!(
        target.optional_proof_state()["history_end"].as_u64() == Some(0),
        "cancel retained an uncommitted private prefix"
    );
    let mut restored = Vec::new();
    target.proof_state(&mut restored)?;
    anyhow::ensure!(before == restored, "cancel changed committed target cells");
    let finish = |target: &mut super::super::Target<'_>| -> anyhow::Result<super::super::Row> {
        target.begin_prefill(&tokens, true)?;
        for _ in 0..128 {
            if let Poll::Ready(Some(row)) = target.resume_row(1, until)?.result {
                return Ok(row);
            }
        }
        anyhow::bail!("prompt replay did not finish")
    };
    let replay = finish(target)?;
    let control = finish(cold)?;
    anyhow::ensure!(
        replay.logits.len() == control.logits.len()
            && replay.logits.iter().zip(&control.logits).all(|(a, b)| a.to_bits() == b.to_bits()),
        "cancelled tile replay scores differ from cold"
    );
    let (mut a, mut b) = (Vec::new(), Vec::new());
    target.proof_state(&mut a)?;
    cold.proof_state(&mut b)?;
    anyhow::ensure!(a == b, "cancelled tile replay state differs from cold");
    event(serde_json::json!({"event":"conditioned_cancel","rows":64,
        "restored_state_bytes":before.len(),"replayed_state_bytes":a.len(),
        "score_values":replay.logits.len(),"private_end_after_cancel":0,"exact":true}));
    target.reset()?;
    cold.reset()
}

/// File: unique nonce, stage, positive matching occurrence. Each nonce fires
/// once per process, even if the file is replaced/revisited later.
pub(super) fn fault(stage: &str) -> anyhow::Result<()> {
    if !detailed() { return Ok(()); }
    let Some(path) = std::env::var_os("INK_OPTIONAL_PROOF") else { return Ok(()); };
    let Ok(command) = std::fs::read_to_string(path) else { return Ok(()); };
    let fields: Vec<_> = command.split_whitespace().collect();
    if fields.len() != 3 || fields[1] != stage { return Ok(()); }
    let Ok(nth) = fields[2].parse::<usize>() else { return Ok(()); };
    if nth == 0 { return Ok(()); }
    static SEEN: LazyLock<Mutex<HashMap<String, (usize, bool)>>> =
        LazyLock::new(Default::default);
    let mut seen = SEEN.lock().unwrap();
    let (count, fired) = seen.entry(fields[0].to_owned()).or_default();
    if *fired { return Ok(()); }
    *count += 1;
    if *count != nth { return Ok(()); }
    *fired = true;
    event(serde_json::json!({"event":"fault","nonce":fields[0],"stage":stage,"occurrence":nth}));
    anyhow::bail!("proof-only optional host failure: {} {stage}", fields[0])
}

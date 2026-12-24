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

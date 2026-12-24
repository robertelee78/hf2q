//! Isolated proof-tree instrumentation; never a production feature.
use super::*;
use std::{collections::BTreeMap, fs::OpenOptions, io::BufWriter, path::PathBuf, sync::Mutex};
static ANSWERS: Mutex<Option<BTreeMap<Vec<u32>, Vec<u32>>>> = Mutex::new(None);
static WINDOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) fn window() -> u64 {
    WINDOW.fetch_add(1, Relaxed) + 1
}
pub(super) fn current_window() -> u64 {
    WINDOW.load(Relaxed)
}
fn path(id: &str, suffix: &str) -> Result<Option<PathBuf>> {
    let Some(root) = std::env::var_os("INK_PROOF_CAPTURE") else { return Ok(None); };
    ensure!(id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'), "unsafe proof id");
    Ok(Some(PathBuf::from(root).join(format!("{id}.{suffix}"))))
}
pub(super) fn scores(id: &str, position: usize, scores: &[f32]) -> Result<()> {
    let Some(path) = path(id, "scores")? else { return Ok(()); };
    ensure!(position < 4096, "proof score record bound exceeded");
    let mut out = BufWriter::new(OpenOptions::new().create(true).append(true).open(path)?);
    out.write_all(&(position as u64).to_le_bytes())?;
    out.write_all(&(scores.len() as u64).to_le_bytes())?;
    for value in scores { out.write_all(&value.to_bits().to_le_bytes())?; }
    out.flush()?;
    Ok(())
}
pub(super) fn anchor(id: &str, target: &Target<'_>) -> Result<()> {
    let Some(path) = path(id, "anchor")? else { return Ok(()); };
    let mut out = BufWriter::new(File::create(path)?);
    target.proof_state(&mut out)?;
    out.flush()?;
    Ok(())
}
pub(super) fn token(id: &str, token: u32) -> Result<()> {
    let Some(path) = path(id, "tokens")? else { return Ok(()); };
    OpenOptions::new().create(true).append(true).open(path)?.write_all(&token.to_le_bytes())?;
    Ok(())
}
pub(super) fn finish(id: &str, prompt: &[u32], generated: &[u32], target: &Target<'_>) -> Result<()> {
    if let Some(path) = path(id, "state")? {
        let mut out = BufWriter::new(File::create(path)?);
        target.proof_state(&mut out)?;
        out.flush()?;
    }
    if let Some(mode) = std::env::var_os("INK_PROOF_ORACLE") {
        if std::fs::read_to_string(mode)?.trim() == "0" {
            let mut answers = ANSWERS.lock().unwrap();
            let answers = answers.get_or_insert_with(BTreeMap::new);
            ensure!(answers.len() < 64 || answers.contains_key(prompt), "proof oracle case bound exceeded");
            answers.insert(prompt.to_vec(), generated.to_vec());
        }
    }
    Ok(())
}
pub(super) fn oracle_enabled() -> Result<bool> {
    match std::env::var_os("INK_PROOF_ORACLE") {
        Some(path) => Ok(std::fs::read_to_string(path)?.trim() != "native"),
        None => Ok(false),
    }
}
pub(super) fn oracle(id: &str, prompt: &[u32], position: usize, limit: usize) -> Result<Option<Vec<u32>>> {
    let Some(path) = std::env::var_os("INK_PROOF_ORACLE") else { return Ok(None); };
    let mode = std::fs::read_to_string(path)?;
    if mode.trim() == "native" { return Ok(None); }
    let mut fields = mode.split_whitespace();
    let count: usize = fields.next().context("missing oracle width")?.parse()?;
    let wrong = fields.next().unwrap_or("none");
    ensure!(count <= 2 && matches!(wrong, "none" | "half" | "refuse"), "invalid oracle mode");
    if count == 0 || limit == 0 { return Ok(Some(Vec::new())); }
    let answers = ANSWERS.lock().unwrap();
    let tokens = answers.as_ref().and_then(|a| a.get(prompt)).context("oracle needs matching completed off control")?;
    let mut ahead = tokens.iter().skip(position).take(count.min(limit)).copied().collect::<Vec<_>>();
    for (i, token) in ahead.iter_mut().enumerate() {
        if wrong == "refuse" || (wrong == "half" && i == 1) { *token = (*token + 1) % 1000; }
    }
    eprintln!("PROOF_ORACLE {id} {position} {} {wrong} {}", ahead.len(), current_window());
    Ok(Some(ahead))
}

//! ADR-066 C7b. Fixed corpus, audited target and cold whole-layer observations.
use super::{deepseek41::cold, sidecar_path};
use crate::core::{
    bounded_file::{digests::sha256_members, StableRegularFile},
    sha256::compute_file_sha256,
    split_artifact::{text_set_identity, BundleFileRecord},
};
use crate::inference::glp::flash1017::AUDITED_TEXT;
use crate::inference::models::deepseek4::flash1017::{
    imatrix::{Sums, Tap},
    steering::Hook,
};
use crate::quantize::imatrix::{
    write_imatrix, AccumulatorRegistry, CorpusBytes, CorpusSource, LoadedImatrix,
};
use crate::serve::api::engine_deepseek41::Deepseek41LoadedModel;
use anyhow::{ensure, Context, Result};
use mlx_native::gguf::GgufFile;
use sha2::{Digest, Sha256};
use std::path::Path;

const CORPUS: &str = "200e109bcd2b599fabcceaada7f52bbd1e7c8f9ae030b8dc59c011de039a8026";
const WIDTH: usize = 256;

// Rebalance the final two chunks so every row takes the compact BF16
// path. Smaller widths use a different representation or fuse away down.
const MIN_ROWS: usize = 128;
fn next_rows(remaining: usize) -> usize {
    if remaining <= WIDTH {
        remaining
    } else {
        WIDTH.min(remaining - MIN_ROWS)
    }
}

/// The digest of the whole shard set, as the converter records it.
fn content(gguf: &GgufFile) -> Result<String> {
    let mut files = Vec::new();
    let mut shards = Vec::new();
    for index in 0..gguf.shard_count() {
        let info = gguf.shard_info(index).context("missing shard")?;
        let path = info.path.as_deref().context("shard without a file")?;
        let file = gguf.try_clone_shard_file(index)?;
        files.push(
            StableRegularFile::from_open_file(file, path, info.file_len)?
                .context("shard changed")?,
        );
        shards.push(BundleFileRecord {
            name: path.file_name().and_then(|s| s.to_str()).context("invalid shard name")?.to_owned(),
            bytes: info.file_len,
            sha256: String::new(),
        });
    }
    let cache = crate::serve::api::state::default_cache_dir();
    for (shard, digest) in
        shards.iter_mut().zip(sha256_members(&mut files, cache.as_deref(), |_, _| {})?)
    {
        shard.sha256 = digest.context("shard changed while hashing")?;
    }
    Ok(text_set_identity(&shards)?)
}

pub(crate) fn collect(path: &Path, out: &Path) -> Result<()> {
    let report = sidecar_path(out);
    ensure!(
        out.extension().is_some_and(|s| s == "gguf"),
        "choose a .gguf imatrix output"
    );
    ensure!(
        !out.try_exists()? && !report.try_exists()?,
        "choose a new imatrix and report path"
    );
    let dir = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut staged = tempfile::NamedTempFile::new_in(dir)?;
    let mut receipt = tempfile::NamedTempFile::new_in(dir)?;
    let corpus = CorpusBytes::load(&CorpusSource::Cdv3)?;
    ensure!(
        hex::encode(Sha256::digest(corpus.text.as_bytes())) == CORPUS,
        "cdv3 corpus digest changed"
    );
    let gguf = crate::inference::gguf_storage::open(path)?;
    ensure!(content(&gguf)? == AUDITED_TEXT, "Flash calibration needs hf2q's own lossless conversion of the unpruned DeepSeek-V4.1-Flash-1214 (384 experts); this is another file");
    let mut model = Deepseek41LoadedModel::for_calibration(path, gguf)?;
    let encoding = model
        .tokenizer
        .encode(corpus.text.as_str(), false)
        .map_err(|error| anyhow::anyhow!("tokenize cdv3: {error}"))?;
    let ids = encoding.get_ids();
    ensure!(
        (MIN_ROWS..1 << 24).contains(&ids.len()),
        "invalid cdv3 token count"
    );
    let mut digest = Sha256::new();
    for id in ids {
        digest.update(id.to_le_bytes());
    }
    let eos = *model
        .eos_token_ids
        .first()
        .context("missing recovery EOS")?;
    let mut sums = Sums::new();
    let mut tap = Tap::default();
    let mut windows = Vec::with_capacity(ids.len().div_ceil(WIDTH));
    let mut chunk = Vec::with_capacity(WIDTH + 1);
    let mut remaining = ids;
    while !remaining.is_empty() {
        let rows = next_rows(remaining.len());
        chunk.clear();
        chunk.extend_from_slice(&remaining[..rows]);
        // The served recovery split always saves the final ID for decode.
        // Append one excluded EOS rather than losing a corpus observation.
        chunk.push(eos);
        cold(&mut model.session, &chunk, Some(Hook::Imatrix(&tap)))?;
        tap.reduce(&mut sums, rows)?;
        windows.push(rows);
        remaining = &remaining[rows..];
        if windows.len() % 32 == 0 || remaining.is_empty() {
            eprintln!(
                "[imatrix] {} / {} cdv3 rows",
                ids.len() - remaining.len(),
                ids.len()
            );
        }
    }
    drop(tap);
    drop(model);
    let banks = sums.finish(ids.len())?;
    let chunks = u32::try_from(windows.len())?;
    write_imatrix(
        staged.as_file_mut(),
        &banks,
        std::slice::from_ref(&corpus.label),
        chunks,
        WIDTH as u32,
    )?;
    staged.as_file().sync_all()?;
    verify(staged.path(), &banks, chunks)?;
    let zero: Vec<_> = banks
        .iter()
        .filter(|(name, _)| name.ends_with(".ffn_gate_exps.weight"))
        .flat_map(|(name, bank)| {
            bank.counts
                .iter()
                .enumerate()
                .filter(|(_, n)| **n == 0)
                .map(move |(expert, _)| (name, expert))
        })
        .collect();
    let sha = compute_file_sha256(staged.path())?;
    serde_json::to_writer_pretty(
        receipt.as_file_mut(),
        &serde_json::json!({
            "schema":"hf2q.flash1214.imatrix.v1", "hf2q":env!("CARGO_PKG_VERSION"),
            "executable_sha256":compute_file_sha256(&std::env::current_exe()?)?,
            "profile":"deepseek41-mxfp4-lossless", "text_identity_sha256":AUDITED_TEXT,
            "execution":"served", "speculation":false, "vision":false,
            "dataset":corpus.label, "corpus_sha256":CORPUS, "added_special_tokens":false,
            "token_ids_le_u32_sha256":hex::encode(digest.finalize()), "rows":ids.len(),
            "chunk_size":WIDTH, "chunk_count":chunks, "cold_windows":windows,
            "excluded_recovery_id":eos, "excluded_rows":chunks,
            "banks":banks.len(), "assignments_per_bank":ids.len()*6,
            "zero_count_gate_experts":zero, "imatrix_sha256":sha
        }),
    )?;
    receipt.as_file().sync_all()?;
    crate::core::no_replace::persist_no_replace(receipt.into_temp_path(), &report)
        .with_context(|| format!("publish {}", report.display()))?;
    crate::core::no_replace::persist_no_replace(staged.into_temp_path(), out)
        .with_context(|| format!("publish {}", out.display()))?;
    eprintln!("[imatrix] {} sha256={sha}", out.display());
    Ok(())
}

fn verify(path: &Path, banks: &AccumulatorRegistry, chunks: u32) -> Result<()> {
    let loaded = LoadedImatrix::load_from_path(path)?;
    ensure!(
        loaded.datasets == ["cdv3"]
            && loaded.chunk_size == WIDTH as u32
            && loaded.chunk_count == chunks
            && loaded.registry.len() == banks.len(),
        "imatrix inventory changed on reload"
    );
    for (name, expected) in banks.iter() {
        let actual = loaded
            .registry
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            actual.n_per_row == expected.n_per_row
                && actual.n_mat == expected.n_mat
                && actual.counts == expected.counts
                && actual.values == expected.values,
            "imatrix data changed on reload: {name}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imatrix_windows_never_lose_a_short_tail() {
        for count in MIN_ROWS..=3 * WIDTH {
            let mut left = count;
            for _ in 0..count.div_ceil(WIDTH) {
                let rows = next_rows(left);
                assert!((MIN_ROWS..=WIDTH).contains(&rows));
                left -= rows;
            }
            assert_eq!(left, 0);
        }
    }

    #[test]
    fn imatrix_reopen_detects_changed_counts_and_values() -> Result<()> {
        let mut banks = AccumulatorRegistry::new();
        let name = "blk.0.ffn_gate_exps.weight";
        let bank = banks.register(name, 2, 3)?;
        bank.absorb_moe(1, &[3., -2.])?;
        bank.absorb_moe(1, &[1., -1.])?;
        let mut f = tempfile::NamedTempFile::new()?;
        write_imatrix(f.as_file_mut(), &banks, &["cdv3".into()], 1, WIDTH as u32)?;
        verify(f.path(), &banks, 1)?;
        banks.get_mut(name).unwrap().counts[1] = 1;
        assert!(verify(f.path(), &banks, 1).is_err());
        let bank = banks.get_mut(name).unwrap();
        bank.counts[1] = 2;
        bank.values[2] = 5.;
        assert!(verify(f.path(), &banks, 1).is_err());
        Ok(())
    }

    #[test]
    fn imatrix_never_overwrites_either_publication() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("test.gguf");
        for existing in [sidecar_path(&out), out.clone()] {
            std::fs::write(&existing, b"kept")?;
            let error = collect(Path::new("missing"), &out).unwrap_err();
            assert!(error.to_string().contains("choose a new imatrix"));
            assert_eq!(std::fs::read(&existing)?, b"kept");
            std::fs::remove_file(existing)?;
        }
        Ok(())
    }
}

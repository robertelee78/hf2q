//! Arch-generic conformance helpers — ADR-012 Decision 20.
//!
//! These helpers are consumed by:
//!   - `smoke.rs` (Decision 16) to assert tensor count, scan stderr
//!   - `hf2q smoke --quant dwq-*` (Decision 17) to measure PPL + KL
//!   - Integration tests for P11 MTP round-trip
//!
//! All helpers take `&ArchEntry` rather than hard-coded qwen paths
//! so Ministral (ADR-015) and DeepSeek-V3 (ADR-016) reuse them.

use std::path::{Path, PathBuf};

use super::catalog::CatalogExpansion;
use super::registry::{ArchEntry, QualityThresholds};

/// Exit codes used by `hf2q smoke` per ADR-012 Decision 16.
pub const EXIT_OK: u8 = 0;
pub const EXIT_HF_TOKEN_MISSING: u8 = 2;
pub const EXIT_INSUFFICIENT_DISK: u8 = 3;
pub const EXIT_LLAMA_CLI_MISSING: u8 = 4;
pub const EXIT_HF2Q_BINARY_NOT_RELEASE: u8 = 5;
pub const EXIT_HF_REPO_UNRESOLVABLE: u8 = 6;
pub const EXIT_UNKNOWN_ARCH: u8 = 7;
pub const EXIT_SMOKE_ASSERTION_FAILED: u8 = 8;

/// Result of a PPL + KL quality pass. Populated by P9 once `RealActivationCapture`
/// and the F16 reference forward are landed. Pre-P9 callers emit a `None`
/// measurement with a `skipped_reason`.
#[derive(Debug, Clone)]
pub struct QualityReport {
    pub arch: &'static str,
    pub quant_label: String,
    pub f16_perplexity: Option<f64>,
    pub dwq_perplexity: Option<f64>,
    pub median_kl_nats: Option<f64>,
    pub skipped_reason: Option<String>,
}

impl QualityReport {
    /// Apply the per-arch thresholds. Returns `Ok(())` on pass,
    /// `Err(reason)` on fail. A `skipped_reason` report is treated as
    /// pass for P8 smoke at Q4_0 (quality ACs land with P9).
    pub fn check(&self, thresholds: QualityThresholds) -> Result<(), String> {
        if self.skipped_reason.is_some() {
            return Ok(());
        }
        let Some(f16) = self.f16_perplexity else {
            return Err("f16_perplexity missing on non-skipped report".into());
        };
        let Some(dwq) = self.dwq_perplexity else {
            return Err("dwq_perplexity missing on non-skipped report".into());
        };
        let ratio = dwq / f16;
        let max_ratio = if self.quant_label.contains("4-6") || self.quant_label.contains("46") {
            thresholds.ppl_ratio_dwq46
        } else if self.quant_label.contains("4-8") || self.quant_label.contains("48") {
            thresholds.ppl_ratio_dwq48
        } else {
            // Q4_0 baseline — no PPL threshold in P8, treat as pass.
            return Ok(());
        };
        if ratio > max_ratio {
            return Err(format!(
                "{} PPL ratio {:.4} > {:.4} threshold (F16={:.4}, DWQ={:.4})",
                self.quant_label, ratio, max_ratio, f16, dwq
            ));
        }
        if let Some(kl) = self.median_kl_nats {
            if kl > thresholds.max_median_kl {
                return Err(format!(
                    "median KL {:.4} nats > {:.4} threshold",
                    kl, thresholds.max_median_kl
                ));
            }
        }
        Ok(())
    }
}

/// Smoke transcript output path — `tests/fixtures/smoke-transcripts/{arch}-{quant}.txt`
pub fn smoke_transcript_path(fixtures_root: &Path, arch: &str, quant: &str) -> PathBuf {
    fixtures_root
        .join("smoke-transcripts")
        .join(format!("{}-{}.txt", arch, quant))
}

/// Scan llama-cli stderr for regression patterns per Decision 16 §4.
///
/// Returns `Ok(())` if no pattern matched, `Err(reason)` on match.
pub fn scan_llama_cli_stderr(stderr: &str) -> Result<(), String> {
    const PATTERNS: &[&str] = &["error", "ERROR", "panic", "assertion", "segfault"];
    for line in stderr.lines() {
        for pat in PATTERNS {
            if line.contains(pat) {
                return Err(format!(
                    "llama-cli stderr matched regression pattern {:?}: {}",
                    pat, line
                ));
            }
        }
    }
    Ok(())
}

/// Extract `n_eval` (number of generated tokens) from llama-cli's timing
/// block. Returns `None` if no recognised line is present.
///
/// Accepts two formats:
/// 1. **Real llama-cli** (`llama_print_timings:        eval time =
///    XX.XX ms /     N runs ...`). Distinguished from `prompt eval time`
///    by skipping lines containing `prompt`.
/// 2. **Synthetic test fixture** (`n_eval = N`) — used by the mock
///    llama-cli stub in tests/smoke_conformance.rs to keep the harness
///    CI-safe. Scanning the older format last preserves precedence
///    when both happen to appear.
pub fn extract_n_eval(stderr: &str) -> Option<u32> {
    // Real format: `eval time = X ms / N runs` (NOT `prompt eval time`).
    for line in stderr.lines() {
        if line.contains("prompt eval time") {
            continue;
        }
        if let Some((_, rest)) = line.split_once("eval time =") {
            // Find the `/ N runs` token after the time.
            if let Some((_, after_slash)) = rest.split_once('/') {
                let num: String = after_slash
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if let Ok(n) = num.parse() {
                    return Some(n);
                }
            }
        }
    }
    // Synthetic-fixture format: `n_eval = N` (mock llama-cli).
    for line in stderr.lines() {
        if let Some(rest) = line.split_once("n_eval = ") {
            let num: String = rest.1.chars().take_while(|c| c.is_ascii_digit()).collect();
            return num.parse().ok();
        }
    }
    None
}

/// Extract loaded-tensor count from llama-cli stderr.
///
/// Accepts two formats:
/// 1. **Real llama-cli**:
///    `llama_model_loader: loaded meta data with N key-value pairs
///    and X tensors from ...`.
/// 2. **Synthetic test fixture**: `llama_model_load: loaded tensor 0xN`
///    (decimal or hex) — emitted by the mock stub in
///    tests/smoke_conformance.rs.
pub fn extract_loaded_tensor_count(stderr: &str) -> Option<u64> {
    // Real format: `... and X tensors from ...`.
    for line in stderr.lines() {
        if !line.contains("loaded meta data") {
            continue;
        }
        if let Some((_, rest)) = line.split_once(" and ") {
            let num: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = num.parse() {
                return Some(n);
            }
        }
    }
    // Synthetic-fixture format: `loaded tensor 0xN` (decimal or hex).
    for line in stderr.lines() {
        if let Some(rest) = line.split_once("loaded tensor ") {
            let token = rest.1.split_whitespace().next()?;
            if let Some(hex) = token
                .strip_prefix("0x")
                .or_else(|| token.strip_prefix("0X"))
            {
                return u64::from_str_radix(hex, 16).ok();
            }
            return token.parse().ok();
        }
    }
    None
}

/// Assert a smoke transcript against a catalog.
///
/// Given a model's concrete parameters, verify (a) the number of
/// generated tokens is exactly `expected_n_gen`, (b) no regression
/// pattern in stderr, (c) the loaded-tensor count matches the
/// catalog expansion.
pub fn assert_smoke_transcript(
    entry: &ArchEntry,
    exp: CatalogExpansion,
    stderr: &str,
    expected_n_gen: u32,
) -> Result<(), String> {
    scan_llama_cli_stderr(stderr)?;
    let n_eval = extract_n_eval(stderr)
        .ok_or("missing `eval time =` (real llama-cli) or `n_eval =` (mock) line in stderr")?;
    if n_eval != expected_n_gen {
        return Err(format!(
            "generated tokens: expected {}, got {}",
            expected_n_gen, n_eval
        ));
    }
    let expected = entry.expected_tensor_count(exp);
    let Some(actual) = extract_loaded_tensor_count(stderr) else {
        return Err(
            "missing `loaded meta data with N tensors` (real llama-cli) or \
             `loaded tensor 0xN` (mock) line in stderr"
                .into(),
        );
    };
    if actual != expected {
        return Err(format!(
            "{}: loaded {} tensors, catalog expects {} (arch={}, num_layers={}, experts={}, mtp={})",
            entry.arch,
            actual,
            expected,
            entry.arch,
            exp.num_hidden_layers,
            exp.num_experts,
            exp.mtp_num_hidden_layers
        ));
    }
    Ok(())
}

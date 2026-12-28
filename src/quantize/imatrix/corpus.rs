//! Calibration corpus loader for the imatrix subsystem.
//!
//! Per ADR-033 §Pi: three corpus sources are surface-level supported.
//!
//! * [`CorpusSource::Cdv3`] — bartowski's `calibration_datav3.txt`. Baked
//!   into the binary via `include_str!` so the binary is self-contained.
//!   SHA-256 of the baked content:
//!   `200e109bcd2b599fabcceaada7f52bbd1e7c8f9ae030b8dc59c011de039a8026`
//!   (~273 KB of mixed-domain prose; default for I-tier APEX).
//!
//! * [`CorpusSource::Mudler`] — mudler/apex-quant's published calibration
//!   set. Per ADR-033 §Pi, this is "sampled from openassistant +
//!   the-stack-smol + math-instruct + ToolBench, version-pinned in
//!   `data/calibration/mudler_v1.README.md` with sampling seed +
//!   per-source token counts". In Phase A v1 the canonical mudler corpus
//!   has NOT been collected (it requires multi-source sampling beyond
//!   the scope of a single iter). The variant resolves to
//!   [`ImatrixError::UnknownBakedCorpus`] with a pointer to ADR-033 §Pi
//!   for the operator to assemble it manually.
//!
//! * [`CorpusSource::UserFile`] — operator-supplied `.txt` path. Loaded
//!   from disk at runtime.
//!
//! ## Tokenization
//!
//! Per ADR-033 §Pi the chunk size is `n_ctx / n_parallel` (default
//! `n_parallel=1` so `chunk_size == n_ctx`). Tokenization itself is
//! Phase B work (it requires the per-arch tokenizer loaded from the HF
//! directory — same code path as `src/convert/tokenizer.rs` but at
//! token-id resolution time, not metadata-emission time). Phase A
//! exposes the raw UTF-8 [`CorpusBytes`] payload; the Phase B driver
//! consumes it.
//!
//! Per [[feedback-no-loop-suppression-2026-05-17]]: every read failure
//! surfaces as a typed [`ImatrixError`] — no silent skip.

use std::path::{Path, PathBuf};

use super::error::ImatrixError;

/// Baked `cdv3.txt` corpus (bartowski's `calibration_datav3.txt`).
///
/// Source: <https://gist.github.com/bartowski1182/eb213dccb3571f863da82e99418f81e8>
/// SHA-256 (verified at vendor time):
///   `200e109bcd2b599fabcceaada7f52bbd1e7c8f9ae030b8dc59c011de039a8026`
const CDV3_CORPUS: &str = include_str!("../../../data/calibration/cdv3.txt");

/// The set of baked-corpus CLI names. Used in [`ImatrixError::UnknownBakedCorpus`].
pub const BAKED_CORPUS_NAMES: &[&str] = &["cdv3", "mudler", "user-file"];

/// Operator-facing corpus source selector.
///
/// Mirrors the `--imatrix-corpus {cdv3,mudler,user-file}` CLI surface.
#[derive(Debug, Clone)]
pub enum CorpusSource {
    /// Default — bartowski's `calibration_datav3.txt` baked at build time.
    Cdv3,
    /// mudler-style sampled corpus. NOT BUNDLED in Phase A (see module
    /// doc). Asking for this variant returns an error until the corpus
    /// has been collected and added to `data/calibration/mudler.txt`.
    Mudler,
    /// Operator-supplied `.txt` file path. Read at runtime.
    UserFile(PathBuf),
}

impl CorpusSource {
    /// Parse a CLI selector string into a [`CorpusSource`].
    ///
    /// `cdv3` / `mudler` are the two baked-corpus selectors.
    /// `user-file:<path>` is the operator-supplied form. Anything else
    /// is [`ImatrixError::UnknownBakedCorpus`].
    pub fn from_cli(s: &str) -> Result<Self, ImatrixError> {
        match s {
            "cdv3" => Ok(CorpusSource::Cdv3),
            "mudler" => Ok(CorpusSource::Mudler),
            other => {
                if let Some(path) = other.strip_prefix("user-file:") {
                    return Ok(CorpusSource::UserFile(PathBuf::from(path)));
                }
                Err(ImatrixError::UnknownBakedCorpus {
                    name: s.to_string(),
                    supported: BAKED_CORPUS_NAMES,
                })
            }
        }
    }

    /// Operator-visible name for diagnostics / `imatrix.datasets`
    /// metadata. For baked corpora returns the canonical CLI name
    /// (`"cdv3"`, `"mudler"`). For [`CorpusSource::UserFile`] returns the
    /// file-stem (or the full path if the stem is unavailable).
    pub fn dataset_label(&self) -> String {
        match self {
            CorpusSource::Cdv3 => "cdv3".to_string(),
            CorpusSource::Mudler => "mudler".to_string(),
            CorpusSource::UserFile(p) => p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_else(|| p.to_str().unwrap_or("user-file"))
                .to_string(),
        }
    }
}

/// Owned UTF-8 corpus payload.
///
/// `'static` for the baked variants, `'a` for user-file variants.
/// In v1 we collapse to `String` regardless — the baked corpora are
/// small enough that the extra allocation is negligible.
#[derive(Debug, Clone)]
pub struct CorpusBytes {
    /// The UTF-8 text content of the corpus.
    pub text: String,
    /// Operator-visible label propagated into `imatrix.datasets`
    /// metadata. See [`CorpusSource::dataset_label`].
    pub label: String,
}

impl CorpusBytes {
    /// Load a corpus from its [`CorpusSource`] selector.
    ///
    /// * `Cdv3`: returns the baked text immediately, no I/O.
    /// * `Mudler`: returns [`ImatrixError::UnknownBakedCorpus`] in Phase A
    ///   (the corpus has not been collected; see module doc).
    /// * `UserFile(path)`: reads the file and returns its UTF-8 text.
    ///   Per [[feedback-no-loop-suppression-2026-05-17]] any read /
    ///   utf-8 failure surfaces as [`ImatrixError::CorpusRead`].
    pub fn load(source: &CorpusSource) -> Result<Self, ImatrixError> {
        match source {
            CorpusSource::Cdv3 => Ok(CorpusBytes {
                text: CDV3_CORPUS.to_string(),
                label: "cdv3".to_string(),
            }),
            CorpusSource::Mudler => {
                // The CLI parser accepts `mudler` as a known name (so the
                // operator doesn't see "unknown corpus") but the corpus
                // itself isn't bundled in Phase A — assembling it requires
                // multi-source sampling per ADR-033 §Pi. Surface a
                // specific error pointing at the workaround.
                Err(ImatrixError::CorpusRead {
                    path: "<baked:mudler>".to_string(),
                    detail: "mudler corpus is not bundled in Phase A. \
                         Either use `cdv3` (default) or supply your own via \
                         `user-file:<path>`. See ADR-033 §Pi for the mudler-style \
                         sampling recipe."
                        .to_string(),
                })
            }
            CorpusSource::UserFile(path) => load_user_file(path),
        }
    }

    /// Returns the corpus text as a `&str`. Cheap.
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Approximate token count via whitespace splitting. ONLY used for
    /// pre-run sanity messages — real tokenization is per-arch and
    /// happens in the Phase B driver against the model's tokenizer.
    pub fn approx_word_count(&self) -> usize {
        self.text.split_whitespace().count()
    }

    /// Approximate byte count.
    pub fn byte_count(&self) -> usize {
        self.text.len()
    }
}

fn load_user_file(path: &Path) -> Result<CorpusBytes, ImatrixError> {
    let text = std::fs::read_to_string(path).map_err(|e| ImatrixError::CorpusRead {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let label = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("user-file")
        .to_string();
    Ok(CorpusBytes { text, label })
}

/// Chunk a tokenized corpus into `n_token`-sized chunks per ADR-033 §Pi.
///
/// Mirrors `llama-imatrix`'s chunking: `chunk_size = n_ctx / n_parallel`
/// (with default `n_parallel=1` ⇒ `chunk_size == n_ctx`). Partial trailing
/// chunks are dropped.
///
/// Phase B uses this for the per-arch tokenized corpus; Phase A exposes it
/// pre-built for unit tests + future wiring.
pub fn chunk_tokens(tokens: &[u32], chunk_size: usize) -> Vec<&[u32]> {
    if chunk_size == 0 {
        return vec![];
    }
    tokens.chunks_exact(chunk_size).collect()
}

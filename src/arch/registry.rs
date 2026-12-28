//! ArchRegistry + ArchEntry — single source of truth per ADR-012
//! Decision 20.
//!
//! The registry is a `const` lookup keyed on the GGUF arch string
//! (`qwen35`, `qwen35moe`, ...). `ArchRegistry::get` is the only
//! dispatch surface. Unknown arches return `ArchError::UnknownArch`
//! with the list of known entries — never a `todo!()` branch.
//!
//! P8 ships exactly two entries: `qwen35` and `qwen35moe`. Gemma4,
//! Ministral (ADR-015), and DeepSeek-V3 (ADR-016) each add their
//! own entry file in their own ADR when opened. Per mantra:
//! populated-stub is still a stub — no placeholder entries.

use std::fmt;
use std::path::Path;

use super::catalog::{CatalogExpansion, TensorCatalog};

/// Quality thresholds enforced by P9's PPL/KL eval.
///
/// Values are the party-mode-confirmed numbers from ADR-012 Decision 17
/// (2026-04-24). Any drift is caught by `tests/quality_thresholds.rs`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QualityThresholds {
    /// Max PPL ratio (DWQ / F16) for dwq-mixed-4-6.
    pub ppl_ratio_dwq46: f64,
    /// Max PPL ratio (DWQ / F16) for dwq-mixed-4-8.
    pub ppl_ratio_dwq48: f64,
    /// Max median per-token KL divergence, in nats.
    pub max_median_kl: f64,
}

impl QualityThresholds {
    /// Default for qwen35 / qwen35moe per ADR-012 Decision 17
    /// (party-mode 2026-04-24).
    pub const ADR_012_DEFAULT: QualityThresholds = QualityThresholds {
        ppl_ratio_dwq46: 1.10,
        ppl_ratio_dwq48: 1.05,
        max_median_kl: 0.02,
    };
}

/// Evaluation corpus pointer. The bytes live under
/// `tests/fixtures/ppl-corpus/{id}.tokens` with a `.sha256` sidecar.
#[derive(Debug, Clone, Copy)]
pub struct EvalCorpus {
    /// Stable identifier (e.g. `"wikitext2"`).
    pub id: &'static str,
    /// Token count asserted at load time.
    pub token_count: u32,
    /// Expected SHA-256 of the token-bytes file, lowercased hex.
    pub sha256_hex: &'static str,
}

/// One arch's conformance surface.
#[derive(Debug, Clone, Copy)]
pub struct ArchEntry {
    /// GGUF arch string (`"qwen35"`, `"qwen35moe"`).
    pub arch: &'static str,
    /// HF `config.json::architectures[0]` strings that map to this arch.
    pub hf_architectures: &'static [&'static str],
    /// Hand-transcribed tensor catalog (P4 tensor mapping rendered as templates).
    pub tensor_catalog: &'static TensorCatalog,
    /// Whether the arch emits `blk.{L}.nextn.*` MTP tensors.
    pub has_mtp: bool,
    /// Whether the arch has an `--emit-vision-tower` path.
    pub has_vision: bool,
    /// Smoke prompts — deterministic inputs for `hf2q smoke`.
    pub smoke_prompts: &'static [&'static str],
    /// PPL eval corpus (Decision 17 quality gate).
    pub ppl_corpus: EvalCorpus,
    /// Per-arch quality bounds.
    pub quality_thresholds: QualityThresholds,
    /// Disk floor in GB required to convert this arch; smoke preflight
    /// exit code 3 fires when free space is below `disk_floor_gb + 10`.
    pub disk_floor_gb: u32,
    /// HF repos this arch's smoke path expects to resolve.
    pub hf_repos: &'static [&'static str],
    /// ADR-014 P8 Decision 18 — per-arch override for AutoResolver.
    /// When `Some(s)`, AutoResolver uses `s` as the auto-quant variant
    /// instead of consulting the Decision-18 routing table. Used for
    /// arches that have empirically validated a non-default cell.
    /// `None` (default) → fall through to the Decision-18 table.
    pub auto_override: Option<&'static str>,
}

impl ArchEntry {
    /// Compute the expected loaded-tensor count for a concrete model
    /// matching this arch. Smoke harness asserts
    /// `llama_model_load: loaded tensor 0x%x == this value`.
    pub fn expected_tensor_count(&self, exp: CatalogExpansion) -> u64 {
        self.tensor_catalog.expected_tensor_count(exp)
    }
}

/// Errors raised by the registry dispatcher. Uniform for every
/// unregistered arch — no per-arch placeholder branches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchError {
    /// The requested arch is not registered in this build.
    /// The `known` list is sorted alphabetically for stable output.
    UnknownArch {
        requested: String,
        known: Vec<&'static str>,
    },
}

impl fmt::Display for ArchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArchError::UnknownArch { requested, known } => {
                write!(
                    f,
                    "unknown arch: {:?}; known arches: {}",
                    requested,
                    known.join(", ")
                )
            }
        }
    }
}

impl std::error::Error for ArchError {}

/// A complete, experimental header inspector, not a smoke/quality or
/// auto-quant registration. Only explicit catalog requests can invoke it.
#[derive(Debug)]
pub(crate) struct CatalogEntry {
    pub arch: &'static str,
    pub hf_architecture: &'static str,
    pub model_type: &'static str,
    pub inspect: fn(&Path, Option<&Path>) -> anyhow::Result<String>,
}

/// The arch registry. `const`-constructed at compile time; lookups are
/// `O(N)` over a tiny slice — cheaper than hashing for N ≤ 16.
#[derive(Debug)]
pub struct ArchRegistry {
    entries: &'static [&'static ArchEntry],
    catalogs: &'static [&'static CatalogEntry],
}

impl ArchRegistry {
    /// Return the process-global registry.
    pub fn global() -> &'static ArchRegistry {
        &GLOBAL_REGISTRY
    }

    pub(crate) fn catalog(&self, arch: &str) -> Option<&'static CatalogEntry> {
        self.catalogs.iter().copied().find(|e| e.arch == arch)
    }

    pub(crate) fn catalog_by_hf(
        &self,
        architecture: &str,
        model_type: &str,
    ) -> Option<&'static CatalogEntry> {
        self.catalogs
            .iter()
            .copied()
            .find(|e| e.hf_architecture == architecture && e.model_type == model_type)
    }

    pub(crate) fn inspect_catalog(
        &self,
        arch: &str,
        path: &Path,
        projector: Option<&Path>,
    ) -> anyhow::Result<String> {
        anyhow::ensure!(
            arch != super::entries::inkling2_loop::ENTRY.arch
                || std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
            "--experimental-catalog {arch} requires HF2Q_UNSAFE_EXPERIMENTS=1"
        );
        let entry = self
            .catalog(arch)
            .ok_or_else(|| anyhow::anyhow!("unknown experimental catalog {arch:?}"))?;
        (entry.inspect)(path, projector)
    }

    /// Lookup by GGUF arch string. Returns a uniform structured error
    /// for any unknown key (including `gemma4`, `ministral`,
    /// `deepseekv3`, `bogus` — no special cases, no `todo!()`).
    pub fn get(&self, arch: &str) -> Result<&'static ArchEntry, ArchError> {
        for entry in self.entries {
            if entry.arch == arch {
                return Ok(entry);
            }
        }
        Err(ArchError::UnknownArch {
            requested: arch.to_string(),
            known: self.known_arches(),
        })
    }

    /// Sorted alphabetically for stable stderr output.
    pub fn known_arches(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self.entries.iter().map(|e| e.arch).collect();
        v.sort_unstable();
        v
    }

    /// Lookup by HF `architectures[0]` string (for config-driven dispatch).
    pub fn get_by_hf_architecture(&self, hf_arch: &str) -> Result<&'static ArchEntry, ArchError> {
        for entry in self.entries {
            if entry.hf_architectures.contains(&hf_arch) {
                return Ok(entry);
            }
        }
        Err(ArchError::UnknownArch {
            requested: hf_arch.to_string(),
            known: self.known_arches(),
        })
    }

    /// Iterate over all registered entries (used by `hf2q smoke --help`
    /// for listing and by conformance sweeps in CI).
    pub fn iter(&self) -> impl Iterator<Item = &&'static ArchEntry> {
        self.entries.iter()
    }
}

/// Look up the [`ArchEntry::auto_override`] for an HF architecture
/// string (ADR-014 P8 Decision 18 — per-arch AutoResolver override).
///
/// Returns `Some(variant_name)` when the registry carries an
/// `auto_override`, `None` otherwise (including unknown arches —
/// AutoResolver falls through to the Decision-18 table).
///
/// This is the public entry point used by
/// [`crate::intelligence::auto_quant::plan_to_quant_method`].
pub fn lookup_auto_override(hf_architecture: &str) -> Option<String> {
    ArchRegistry::global()
        .get_by_hf_architecture(hf_architecture)
        .ok()
        .and_then(|e| e.auto_override.map(|s| s.to_string()))
}

/// Catalog-only entries must not enter smoke, auto-quant or serving dispatch.
const GLOBAL_REGISTRY: ArchRegistry = ArchRegistry {
    entries: &[
        &super::entries::qwen35::ENTRY,
        &super::entries::qwen35moe::ENTRY,
    ],
    catalogs: &[
        &super::entries::qwen4exp::ENTRY,
        &super::entries::inkling2_loop::ENTRY,
    ],
};

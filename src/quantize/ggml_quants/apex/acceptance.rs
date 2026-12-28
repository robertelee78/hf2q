//! ADR-033 §Pa exhaustive acceptance gate.
//!
//! For every entry in `data/apex-references/manifest.json` (21 entries
//! covering 6 model families × 3-6 tiers each), the test walks every
//! `(tensor_name, GgmlType)` line in the vendored mudler config and
//! asserts the algorithmic `ApexPolicy::target_for(tensor_name +
//! ".weight")` returns the same `GgmlType`.
//!
//! Per ADR-033 §Pa:
//!   > "For each supported MoE arch and each algorithmic tier:
//!   >  hf2q's `target_for` output ... matches `vendor/apex-quant/
//!   >  scripts/generate_config.sh --profile <tier> --layers <N>`
//!   >  output line-for-line."
//!
//! Equivalence: the vendored files ARE the canonical output of
//! `generate_config.sh` at the pinned mudler SHA
//! `63c5048b7dc9ff230f2397d7bc445ca28894b769`. A divergence means
//! either:
//!   (a) the Rust port at `rules.rs` drifted from mudler's bash, OR
//!   (b) the vendored config was hand-edited away from algorithmic.
//!
//! Either way the divergence is surfaced as a structured
//! `(entry, tensor_name, expected, actual)` diagnostic.
//!
//! Lives inside the apex module (not `tests/apex_rules.rs`) because
//! the full ggml_quants module tree isn't on the lib facade — the
//! mantra ("no shortcuts") favors running this test against the
//! production source directly rather than wiring 11 sibling modules
//! through `#[path = ...]` for narrow test-only visibility.

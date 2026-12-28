//! GGUF provenance reader — detect whether an opened GGUF was produced
//! by hf2q itself, and classify by metadata key contents.
//!
//! Migrated 2026-05-16 from `src/serve/provenance.rs` as part of the
//! v0.1.0 workspace split (B1.2).  Source-bundle sha256 computation
//! (lives next to `SourceShard` in the [`source_shard`] submodule)
//! moved here at B1.3b once `ShardIntegrity` had migrated to
//! [`crate::core::integrity`].
//!
//! ## Schema (three keys)
//!
//! ```text
//! hf2q.producer_version  String  REQUIRED  e.g. "hf2q 0.1.0" — `env!("CARGO_PKG_VERSION")` prefixed.
//! hf2q.source_sha256     String  REQUIRED  lowercase-hex SHA-256 of the canonical source-shard manifest
//!                                          (algo: `compute_source_bundle_sha256` in `src/serve/cache.rs`).
//! hf2q.mmproj_sha256     String  OPTIONAL  lowercase-hex SHA-256 of the paired vision projector GGUF, if any.
//! ```
//!
//! Both required keys must be present + non-empty for the reader to
//! return `Provenance::Hf2q`; any other shape (one missing, both missing,
//! either empty) is treated as `External`.  This is intentionally
//! conservative — a half-stamped GGUF is treated like an external one,
//! never short-circuiting based on incomplete provenance.
//!
//! ## Hex normalization
//!
//! SHA-256 strings are accepted in either case and lowercased before
//! comparison so a writer that emits uppercase hex (or mixed case) will
//! still match the cache's lowercase-hex bundle SHA.  This guards
//! against a class of cross-version regressions where the writer is
//! upgraded independently of the reader.

use mlx_native::gguf::GgufFile;

pub mod tensor_execution;
pub(crate) mod artifact_identity;

// ---------------------------------------------------------------------
// Public schema
// ---------------------------------------------------------------------

/// Canonical GGUF metadata key for the producer version stamp.  Mirrors
/// `hf2q.producer_version` on disk.  Public so writer-side code (once
/// the ADR-014 P7 fence releases) can use the same constant.
pub const KEY_PRODUCER_VERSION: &str = "hf2q.producer_version";

/// Canonical GGUF metadata key for the source-bundle SHA-256.  Value is
/// the hex digest computed by `compute_source_bundle_sha256` (currently
/// in `src/serve/cache.rs`; moves to this module at B1.3).
pub const KEY_SOURCE_SHA256: &str = "hf2q.source_sha256";

/// Canonical GGUF metadata key for the paired mmproj SHA-256.  Optional;
/// only emitted by the writer for vision-paired models.
pub const KEY_MMPROJ_SHA256: &str = "hf2q.mmproj_sha256";

/// Result of inspecting a GGUF's metadata for hf2q-origin provenance.
///
/// A GGUF is classified `Hf2q` only when both required keys are present
/// and non-empty; everything else is `External`.  Down-stream short-
/// circuit logic must additionally cross-verify
/// [`Hf2q::source_sha256`] against the cache's source-bundle SHA before
/// trusting the provenance — a hf2q-stamped GGUF whose claimed source
/// SHA does NOT match the cache's recorded shards is treated as an
/// integrity error, not a short-circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Provenance {
    /// Both required keys read successfully.
    Hf2q {
        /// Verbatim contents of `hf2q.producer_version`.  Free-form
        /// string — the canonical writer emits `"hf2q <semver>"` but
        /// other formats are accepted (the reader does no parsing
        /// beyond presence + non-empty).
        producer_version: String,
        /// Lowercase-hex SHA-256 of the source bundle (normalized from
        /// the on-disk value, which may be upper / mixed case).
        source_sha256: String,
        /// `Some(_)` iff `hf2q.mmproj_sha256` was present and non-empty;
        /// `None` for non-vision models or vision models that omit the
        /// pairing.  Lowercase-hex.
        mmproj_sha256: Option<String>,
    },
    /// At least one required key is missing or empty — treat as a
    /// non-hf2q GGUF and run the full integrity check.
    External,
}

impl Provenance {
    /// Convenience: returns `true` only for the `Hf2q` variant.
    pub fn is_hf2q(&self) -> bool {
        matches!(self, Provenance::Hf2q { .. })
    }
}

// ---------------------------------------------------------------------
// Trait abstraction over the metadata read API
// ---------------------------------------------------------------------

/// Minimal lookup surface needed by [`detect`].
///
/// Production code passes a [`GgufFile`] (whose
/// [`metadata_string`](GgufFile::metadata_string) implements this); unit
/// tests pass a `HashMap<String, String>` so the provenance schema can
/// be exercised without standing up a full GGUF parser fixture.
///
/// Restricted to string keys on purpose — every key in the provenance
/// schema is a string, and the trait deliberately won't grow into a
/// full metadata-introspection surface (that's `GgufFile`'s job).
pub trait MetadataLookup {
    fn get_string(&self, key: &str) -> Option<&str>;
}

impl MetadataLookup for GgufFile {
    fn get_string(&self, key: &str) -> Option<&str> {
        self.metadata_string(key)
    }
}

// `HashMap<String, String>` blanket impl — used by unit tests below to
// build fixture metadata without touching GGUF parsing.  Generic over
// the hasher so callers can use either `std::collections::HashMap` or
// hashbrown's variant transparently.
impl<S: std::hash::BuildHasher> MetadataLookup for std::collections::HashMap<String, String, S> {
    fn get_string(&self, key: &str) -> Option<&str> {
        self.get(key).map(|s| s.as_str())
    }
}

// ---------------------------------------------------------------------
// Detector
// ---------------------------------------------------------------------

/// Read the three provenance keys from `metadata` and classify.
///
/// Returns:
/// - [`Provenance::Hf2q`] when both [`KEY_PRODUCER_VERSION`] and
///   [`KEY_SOURCE_SHA256`] are present and non-empty.
/// - [`Provenance::External`] in every other case (either missing, empty
///   string, partial schema, or wrong type).
///
/// SHA-256 strings are lowercased before being stored in the returned
/// [`Provenance::Hf2q`] so downstream comparison against the cache's
/// `compute_source_bundle_sha256` (also lowercase) is byte-equal.
pub fn detect<M: MetadataLookup + ?Sized>(metadata: &M) -> Provenance {
    let producer_version = match metadata.get_string(KEY_PRODUCER_VERSION) {
        Some(v) if !v.is_empty() => v.to_string(),
        _ => return Provenance::External,
    };
    let source_sha256 = match metadata.get_string(KEY_SOURCE_SHA256) {
        Some(v) if !v.is_empty() => v.to_ascii_lowercase(),
        _ => return Provenance::External,
    };
    // Optional: present-and-non-empty → Some(lowercase); absent or
    // empty → None.  An empty string is treated as "not present" so a
    // writer that emits `""` for non-vision models doesn't fool the
    // reader into thinking there's a paired projector.
    let mmproj_sha256 = metadata
        .get_string(KEY_MMPROJ_SHA256)
        .filter(|v| !v.is_empty())
        .map(|v| v.to_ascii_lowercase());

    Provenance::Hf2q {
        producer_version,
        source_sha256,
        mmproj_sha256,
    }
}

/// Read the text GGUF's projector binding independently of provenance.
///
/// Local and externally-copied artifacts may intentionally omit the source
/// receipt keys used by [`detect`], but a present projector digest is still a
/// serving-time integrity contract and must never be discarded with the
/// provenance classification.
pub fn projector_sha256<M: MetadataLookup + ?Sized>(
    metadata: &M,
) -> Result<Option<String>, String> {
    let Some(value) = metadata
        .get_string(KEY_MMPROJ_SHA256)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!(
            "{KEY_MMPROJ_SHA256} must be exactly 64 hexadecimal characters"
        ));
    }
    Ok(Some(value.to_ascii_lowercase()))
}

// ---------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------

pub mod source_shard;
pub use source_shard::{compute_source_bundle_sha256, SourceShard};

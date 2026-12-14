//! Local split-GGUF membership, not payload authentication or serving admission.
//!
//! Declared digests are unverified-local metadata. Discovery checks the small
//! documents and stable member identities, never hashes model weights.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub(crate) mod filesystem;
mod resolver;
#[cfg(test)]
mod tests;

pub(crate) use resolver::{resolve_split_bundle, ResolvedSplitBundle};

pub(crate) const SPLIT_GENERATIONS_DIR: &str = ".hf2q-split-generations";
pub(crate) const SPLIT_TRANSACTIONS_DIR: &str = ".hf2q-split-transactions";
pub(crate) const SPLIT_MANIFEST_FILE: &str = "manifest.hf2q.json";
pub(crate) const SPLIT_CONVERSION_RECEIPT_FILE: &str = "manifest.hf2q.json.receipt.json";
pub(crate) const MANIFEST_KIND: &str = "hf2q.split-gguf.manifest";
pub(crate) const PUBLICATION_KIND: &str = "hf2q.split-gguf.publication";
pub(crate) const MAX_MANIFEST_BYTES: u64 = 32 * 1024 * 1024;
pub(crate) const MAX_PUBLICATION_BYTES: u64 = 64 * 1024;
pub(crate) const MAX_GGUF_MEMBERS: usize = 65_535;

// Wire 40 cannot carry split.* metadata. The generation still binds three
// independent GGUFs, with exactly one unsplit text member.
pub(crate) const INKLING_PROFILE: &str = "inkling2-source-preserved";
pub(crate) const INKLING_TEXT: &str = "inkling2.gguf";
pub(crate) const INKLING_RECEIPT: &str = "conversion.tensor-receipt.json";

#[derive(Debug, thiserror::Error)]
pub(crate) enum SplitArtifactError {
    #[error("split artifact I/O at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid split artifact: {0}")]
    Invalid(String),
    #[error("split artifact JSON: {0}")]
    Json(#[from] serde_json::Error),
}

pub(crate) fn io(path: &Path, source: std::io::Error) -> SplitArtifactError {
    SplitArtifactError::Io {
        path: path.into(),
        source,
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> SplitArtifactError {
    SplitArtifactError::Invalid(message.into())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct BundleFileRecord {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct SplitTextSetRecord {
    pub architecture: String,
    pub embedding_length: u64,
    pub identity_sha256: String,
    pub shards: Vec<BundleFileRecord>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) enum SplitCompanionRole {
    #[serde(rename = "vision-projector")]
    VisionProjector,
    #[serde(rename = "dspark-drafter")]
    DsparkDrafter,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct SplitCompanionRecord {
    pub role: SplitCompanionRole,
    pub architecture: String,
    pub embedding_length: u64,
    pub file: BundleFileRecord,
    pub target_identity_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct SplitBundleManifest {
    pub schema_version: u32,
    pub kind: String,
    pub generation: String,
    pub profile: String,
    pub text: SplitTextSetRecord,
    pub companions: Vec<SplitCompanionRecord>,
    pub evidence: Vec<BundleFileRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct SplitBundlePublication {
    pub schema_version: u32,
    pub kind: String,
    pub generation: String,
    pub manifest: BundleFileRecord,
    pub conversion_receipt: Option<BundleFileRecord>,
}

pub(crate) fn validate_name(name: &str) -> Result<(), SplitArtifactError> {
    if name.is_empty()
        || name.len() > 255
        || name == "."
        || name == ".."
        || name.contains(['/', '\\', '\0'])
        || name.chars().any(char::is_control)
    {
        return Err(invalid(
            "member name must be one bounded normal UTF-8 component",
        ));
    }
    Ok(())
}

pub(crate) fn validate_generation(generation: &str) -> Result<(), SplitArtifactError> {
    if uuid::Uuid::parse_str(generation)
        .ok()
        .map(|id| id.to_string())
        .as_deref()
        != Some(generation)
    {
        return Err(invalid("generation must be a canonical lowercase UUID"));
    }
    Ok(())
}

fn validate_sha256(value: &str) -> Result<(), SplitArtifactError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(invalid(
            "SHA-256 must be 64 lowercase hexadecimal characters",
        ));
    }
    Ok(())
}

fn validate_label(label: &str) -> Result<(), SplitArtifactError> {
    if label.is_empty()
        || label.len() > 128
        || !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Err(invalid(
            "architecture/profile must be a bounded nonempty identifier",
        ));
    }
    Ok(())
}

fn validate_embedding(length: u64) -> Result<(), SplitArtifactError> {
    if length == 0 || length > u32::MAX as u64 {
        return Err(invalid("embedding length must be within 1..=u32::MAX"));
    }
    Ok(())
}

impl BundleFileRecord {
    pub(crate) fn validate(&self) -> Result<(), SplitArtifactError> {
        validate_name(&self.name)?;
        validate_sha256(&self.sha256)?;
        if self.bytes == 0 || self.bytes > i64::MAX as u64 {
            return Err(invalid("member size must be within 1..=i64::MAX"));
        }
        Ok(())
    }
}

/// Ordered, domain-framed identity of the *declared* whole text set. This is
/// not an authenticated content fingerprint until the writer verifies seals.
pub(crate) fn text_set_identity(shards: &[BundleFileRecord]) -> Result<String, SplitArtifactError> {
    if shards.is_empty() || shards.len() > MAX_GGUF_MEMBERS {
        return Err(invalid("text shard count is outside 1..=65535"));
    }
    let mut hash = Sha256::new();
    hash.update(b"hf2q\0split-gguf-set\0v1\0");
    hash.update((shards.len() as u64).to_le_bytes());
    for (ordinal, shard) in shards.iter().enumerate() {
        shard.validate()?;
        hash.update((ordinal as u64).to_le_bytes());
        hash.update(shard.bytes.to_le_bytes());
        let mut digest = [0u8; 32];
        hex::decode_to_slice(&shard.sha256, &mut digest)
            .map_err(|_| invalid("invalid shard digest"))?;
        hash.update(digest);
    }
    Ok(hex::encode(hash.finalize()))
}

impl SplitBundleManifest {
    pub(crate) fn validate(&self) -> Result<(), SplitArtifactError> {
        if self.schema_version != 1 || self.kind != MANIFEST_KIND {
            return Err(invalid("unsupported split manifest kind/schema"));
        }
        validate_generation(&self.generation)?;
        validate_label(&self.profile)?;
        validate_label(&self.text.architecture)?;
        validate_embedding(self.text.embedding_length)?;
        let inkling = self.text.architecture == "inkling2_loop";
        if inkling != (self.profile == INKLING_PROFILE) {
            return Err(invalid("Inkling architecture/profile mismatch"));
        }
        if inkling
            && (self.text.embedding_length != 2304
                || self.text.shards.len() != 1
                || self.text.shards[0].name != INKLING_TEXT
                || self.companions.len() != 2
                || self.evidence.len() != 1
                || self.evidence[0].name != INKLING_RECEIPT)
        {
            return Err(invalid("expected complete Inkling text, vision, MTP and receipt bundle"));
        }
        if (!inkling && self.text.shards.len() < 2)
            || self.text.shards.len() > MAX_GGUF_MEMBERS
            || self.companions.len() > 2
            || self.evidence.len() > 64
            || self
                .text
                .shards
                .len()
                .checked_add(self.companions.len())
                .is_none_or(|n| n > MAX_GGUF_MEMBERS)
        {
            return Err(invalid(
                "manifest member count exceeds bounds (split text requires at least two shards)",
            ));
        }
        if text_set_identity(&self.text.shards)? != self.text.identity_sha256 {
            return Err(invalid(
                "declared text-set identity does not bind every ordered shard",
            ));
        }
        if !inkling {
            self.validate_split_names()?;
        }
        let mut roles = HashSet::new();
        for companion in &self.companions {
            validate_label(&companion.architecture)?;
            validate_embedding(companion.embedding_length)?;
            let (role, name, valid_arch) = match companion.role {
                SplitCompanionRole::VisionProjector => (
                    0, "mmproj.gguf", !inkling || companion.architecture == "inkling2_vision",
                ),
                SplitCompanionRole::DsparkDrafter => (
                    1, "dspark.gguf",
                    matches!((self.text.architecture.as_str(), companion.architecture.as_str()),
                        ("deepseek41", "dflash") | ("inkling2_loop", "inkling2_mtp")),
                ),
            };
            if !valid_arch || !roles.insert(role)
                || companion.embedding_length != self.text.embedding_length
                || companion.target_identity_sha256 != self.text.identity_sha256
                || companion.file.name != name
            {
                return Err(invalid("companion role/name/geometry must uniquely bind the whole text set"));
            }
        }
        let mut names = HashSet::with_capacity(self.text.shards.len() + self.evidence.len() + 4);
        names.insert(SPLIT_MANIFEST_FILE);
        names.insert(SPLIT_CONVERSION_RECEIPT_FILE);
        for file in self.files() {
            file.validate()?;
            if !names.insert(file.name.as_str()) {
                return Err(invalid("duplicate or reserved split member name"));
            }
        }
        Ok(())
    }

    fn validate_split_names(&self) -> Result<(), SplitArtifactError> {
        let first = &self.text.shards[0].name;
        let suffix = format!("-00001-of-{:05}.gguf", self.text.shards.len());
        let stem = first
            .strip_suffix(&suffix)
            .filter(|stem| !stem.is_empty())
            .ok_or_else(|| invalid("first shard is not a canonical split GGUF filename"))?;
        for (ordinal, shard) in self.text.shards.iter().enumerate() {
            if shard.name
                != format!(
                    "{stem}-{:05}-of-{:05}.gguf",
                    ordinal + 1,
                    self.text.shards.len()
                )
            {
                return Err(invalid(
                    "shard names/order/count are not one canonical split set",
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn files(&self) -> impl Iterator<Item = &BundleFileRecord> {
        self.text
            .shards
            .iter()
            .chain(self.companions.iter().map(|companion| &companion.file))
            .chain(self.evidence.iter())
    }
}

impl SplitBundlePublication {
    pub(crate) fn validate(&self) -> Result<(), SplitArtifactError> {
        if self.schema_version != 1 || self.kind != PUBLICATION_KIND {
            return Err(invalid("unsupported split publication kind/schema"));
        }
        validate_generation(&self.generation)?;
        self.manifest.validate()?;
        if self.manifest.name != SPLIT_MANIFEST_FILE || self.manifest.bytes > MAX_MANIFEST_BYTES {
            return Err(invalid(
                "publication must bind the bounded canonical portable manifest",
            ));
        }
        if let Some(receipt) = &self.conversion_receipt {
            receipt.validate()?;
            if receipt.name != SPLIT_CONVERSION_RECEIPT_FILE || receipt.bytes > MAX_MANIFEST_BYTES {
                return Err(invalid("invalid canonical conversion receipt binding"));
            }
        }
        Ok(())
    }
}

pub(crate) fn is_split_document_path(path: &Path) -> bool {
    path.file_name()
        .and_then(OsStr::to_str)
        .is_some_and(|name| name.ends_with(".hf2q.json"))
}

pub(crate) fn is_private_split_directory(name: &OsStr) -> bool {
    name == OsStr::new(SPLIT_GENERATIONS_DIR) || name == OsStr::new(SPLIT_TRANSACTIONS_DIR)
}

/// Domain-framed key of the logical descriptor leaf, never of its parent alias.
pub(crate) fn logical_key(name: &str) -> Result<String, SplitArtifactError> {
    validate_name(name)?;
    let mut hash = Sha256::new();
    hash.update(b"hf2q\0split-gguf-publication\0v1\0");
    hash.update((name.len() as u64).to_le_bytes());
    hash.update(name.as_bytes());
    Ok(hex::encode(hash.finalize()))
}

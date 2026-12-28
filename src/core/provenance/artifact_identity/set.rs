//! Whole-set identities never inherit legacy single-file SHA authority.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct SetMember {
    pub(crate) filename: String,
    pub(crate) bytes: u64,
    pub(crate) sha256: String,
}

impl SetMember {
    /// Name, bytes and SHA-256.
    pub(crate) fn parts(&self) -> (&str, u64, &str) {
        (&self.filename, self.bytes, &self.sha256)
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum MemberIdentityError {
    #[error("invalid set member size")]
    InvalidSize,
    #[error("invalid set member SHA-256")]
    InvalidDigest,
    #[error("unsafe set member filename")]
    UnsafeFilename,
}

impl SetMember {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.bytes > 0 && self.bytes <= i64::MAX as u64,
            MemberIdentityError::InvalidSize
        );
        ensure!(
            self.sha256.len() == 64
                && self
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            MemberIdentityError::InvalidDigest
        );
        ensure!(
            !self.filename.is_empty()
                && self.filename.len() <= 1024
                && !self.filename.contains('\\')
                && self
                    .filename
                    .split('/')
                    .all(|p| !p.is_empty() && p != "." && p != "..")
                && !self.filename.chars().any(char::is_control),
            MemberIdentityError::UnsafeFilename
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) enum SetIdentity {
    AuthenticatedHub { sha256: String },
    UnverifiedLocal { sha256: String },
}

impl SetIdentity {
    pub(crate) fn digest(&self) -> &str {
        match self {
            Self::AuthenticatedHub { sha256 } | Self::UnverifiedLocal { sha256 } => sha256,
        }
    }

    pub(crate) fn domain(&self) -> &'static str {
        match self {
            Self::AuthenticatedHub { .. } => "authenticated-hub-set-v1",
            Self::UnverifiedLocal { .. } => "unverified-local-set-v1",
        }
    }

    /// The selector is independently framed, never collapsed to general.file_type.
    pub(crate) fn key(&self, selector: &str) -> String {
        let mut hash = Sha256::new();
        hash.update(b"hf2q\0artifact-selector\0v1\0");
        for part in [self.domain(), selector, self.digest()] {
            hash.update((part.len() as u64).to_le_bytes());
            hash.update(part.as_bytes());
        }
        format!("{}:{}", self.domain(), hex::encode(hash.finalize()))
    }

    pub(crate) fn request_model(&self, repository: &str, revision: &str, selector: &str) -> String {
        format!("set://{repository}@{revision}#{}", self.key(selector))
    }
}

/// Ordered (repository-relative filename, byte length, LFS SHA-256) identity.
/// This computes a catalog commitment, not proof that local payloads match it.
pub(crate) fn hub_set_digest(members: &[SetMember]) -> Result<String> {
    ensure!(
        (2..=65_535).contains(&members.len()),
        "invalid complete set member count"
    );
    let mut hash = Sha256::new();
    hash.update(b"hf2q\0authenticated-hub\0gguf-set\0v1\0");
    hash.update((members.len() as u64).to_le_bytes());
    for member in members {
        member.validate()?;
        hash.update((member.filename.len() as u64).to_le_bytes());
        hash.update(member.filename.as_bytes());
        hash.update(member.bytes.to_le_bytes());
        let mut digest = [0; 32];
        hex::decode_to_slice(&member.sha256, &mut digest)?;
        hash.update(digest);
    }
    Ok(hex::encode(hash.finalize()))
}

/// Same content domain as the native retained local fingerprint, after the
/// caller has checked each complete digest against its retained member.
pub(crate) fn local_set_digest(members: &[SetMember]) -> Result<String> {
    ensure!(
        (2..=65_535).contains(&members.len()),
        "invalid local set member count"
    );
    let mut hash = Sha256::new();
    hash.update(b"hf2q\0unverified-local\0gguf-split-content\0v1\0");
    hash.update((members.len() as u64).to_le_bytes());
    for (index, member) in members.iter().enumerate() {
        member.validate()?;
        hash.update((index as u64).to_le_bytes());
        hash.update(member.bytes.to_le_bytes());
        hash.update(member.sha256.as_bytes());
    }
    Ok(hex::encode(hash.finalize()))
}

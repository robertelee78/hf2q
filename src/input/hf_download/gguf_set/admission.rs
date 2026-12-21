//! Preflight an immutable catalog before any bulk transfer. Sparse files give
//! native the real per-shard EOFs (notably wire type 43), never tensor data.

use std::os::unix::fs::FileExt;

use super::super::{
    cached_pinned_file, ensure_sparse_planning_file, fetch_authenticated_file_range,
    gguf_probe::split, AuthenticatedHubFile, DownloadError,
};
use super::{HubGgufSet, SetError, SetMember, StableRegularFile, B2_REPOSITORY};
use crate::inference::{gguf_contract, gguf_storage};
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

const METADATA_LIMIT: u64 = 8 * 1024 * 1024;
// 1,043 descriptors of at most 176 bytes, three split keys and up to 4 KiB of reflink padding.
const DIRECTORY_LIMIT: u64 = 192 * 1024;

/// Keep a commitment to what was actually admitted, including when reading a
/// partial local Hub cache. L5 still authenticates every complete payload.
pub(in crate::input::hf_download) struct Prefix {
    bytes: usize,
    digest: [u8; 32],
}

impl Prefix {
    fn new(bytes: &[u8]) -> Self {
        Self {
            bytes: bytes.len(),
            digest: Sha256::digest(bytes).into(),
        }
    }

    pub(in crate::input::hf_download) fn verify(&self, retained: &StableRegularFile) -> Result<()> {
        let file = retained.try_clone()?;
        let mut digest = Sha256::new();
        let mut buffer = [0; 16 * 1024];
        let mut offset = 0;
        while offset < self.bytes {
            let count = buffer.len().min(self.bytes - offset);
            file.read_exact_at(&mut buffer[..count], offset as u64)?;
            digest.update(&buffer[..count]);
            offset += count;
        }
        ensure!(
            <[u8; 32]>::from(digest.finalize()) == self.digest && retained.is_stable()?,
            "downloaded GGUF differs from the admitted header"
        );
        Ok(())
    }
}

fn fetch(file: &AuthenticatedHubFile<'_>, start: u64, end: u64) -> Result<Vec<u8>> {
    if let Some(path) = cached_pinned_file(file.repository, file.revision, file.filename) {
        let retained = StableRegularFile::open_operator_path_exact(&path, file.bytes)?
            .ok_or_else(|| SetError::Payload(file.filename.to_owned()))?;
        let mut bytes = vec![0; usize::try_from(end - start)?];
        retained.try_clone()?.read_exact_at(&mut bytes, start)?;
        ensure!(
            retained.is_stable()?,
            SetError::Payload(file.filename.to_owned())
        );
        Ok(bytes)
    } else {
        Ok(fetch_authenticated_file_range(file, start, end - 1)?)
    }
}

/// Non-B2 transfers may still retrieve unrelated split artifacts. A mirror,
/// renamed set or monolithic file cannot substitute for a locked profile.
fn unlocked(file: &AuthenticatedHubFile<'_>) -> Result<Prefix> {
    let limit = file.bytes.min(64 * 1024 * 1024);
    let mut end = limit.min(1024 * 1024);
    let mut bytes = fetch(file, 0, end)?;
    loop {
        match split::architecture(&bytes) {
            Ok(arch) => {
                if let Some(contract) = gguf_contract::runtime_contract(arch) {
                    ensure!(
                        contract.supports_hosted(),
                        "no hosted admission contract for {arch}"
                    );
                    ensure!(
                        !contract.requires_hosted_set(),
                        "{arch} requires the complete B2-locked hosted set"
                    );
                }
                return Ok(Prefix::new(&bytes));
            }
            Err(error) if end == limit || error != super::super::gguf_probe::INCOMPLETE => {
                anyhow::bail!("invalid bounded GGUF metadata: {error}");
            }
            Err(_) => {
                let next = (end * 2).min(limit);
                bytes.extend_from_slice(&fetch(file, end, next)?);
                end = next;
            }
        }
    }
}

pub(in crate::input::hf_download) fn check_single(
    file: &AuthenticatedHubFile<'_>,
) -> Result<Prefix, DownloadError> {
    unlocked(file).map_err(|error| {
        error.downcast::<DownloadError>().unwrap_or_else(|error| {
            DownloadError::IncompatibleHostedGguf {
                reason: format!("{error:#}"),
            }
        })
    })
}

fn source<'a>(set: &'a HubGgufSet, member: &'a SetMember) -> AuthenticatedHubFile<'a> {
    AuthenticatedHubFile {
        repository: &set.repository,
        revision: &set.revision,
        filename: &member.filename,
        bytes: member.bytes,
        sha256: &member.sha256,
        kind: "split GGUF",
    }
}

pub(super) fn preflight(set: &HubGgufSet) -> Result<Vec<Prefix>> {
    set.validate()?;
    if set.repository != B2_REPOSITORY {
        return Ok(vec![unlocked(&source(set, &set.members[0]))?]);
    }
    ensure!(
        set.selector != "UD-IQ1_M",
        "UD-IQ1_M is excluded from hosted admission"
    );
    let count = set.members.len();
    ensure!(count <= 9, "unexpected B2 shard count");
    let directory = tempfile::tempdir()?;
    let mut prefixes = Vec::with_capacity(count);
    let mut tensors = 0;
    for (index, member) in set.members.iter().enumerate() {
        let read = if index == 0 {
            ensure!(
                member.bytes <= METADATA_LIMIT,
                "B2 metadata exceeds preflight limit"
            );
            member.bytes
        } else {
            member.bytes.min(DIRECTORY_LIMIT)
        };
        let bytes = fetch(&source(set, member), 0, read)
            .with_context(|| format!("fetch bounded header for {}", member.filename))?;
        let (entries, length) = split::b2_header(&bytes, member.bytes, index, count)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("invalid hosted directory for {}", member.filename))?;
        tensors += entries;
        ensure!(
            tensors <= split::B2_TENSORS,
            "too many B2 tensor descriptors"
        );
        let header = &bytes[..length];
        let prefix = Prefix::new(header);
        if index == 0 {
            // This shard is *all* metadata. Bind every key, including tokenizer
            // arrays and any unknown producer extensions, to the reviewed bytes.
            ensure!(
                hex::encode(prefix.digest) == member.sha256,
                SetError::Payload(member.filename.clone())
            );
        }
        let path = directory.path().join(leaf(member));
        let mut file = std::fs::File::create_new(&path)?;
        std::io::Write::write_all(&mut file, header)?;
        file.set_len(member.bytes)?;
        ensure_sparse_planning_file(&path, length as u64, member.bytes)?;
        prefixes.push(prefix);
    }
    ensure!(
        tensors == split::B2_TENSORS,
        "incomplete B2 tensor directory"
    );
    let merged = gguf_storage::open(&directory.path().join(leaf(&set.members[0])))?;
    gguf_contract::validate_hosted_set(&merged, set)?;
    Ok(prefixes)
}

fn leaf(member: &SetMember) -> &str {
    member
        .filename
        .rsplit('/')
        .next()
        .expect("validated split name")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosted_b2_checks_every_split_key_type_ordinal_and_tensor_extent() {
        // The B2 standalone table uses (0, 1). Restamp just those two
        // values as in the publisher's UD-Q8_K_XL set: eighth, not last.
        let lock: serde_json::Value = serde_json::from_str(super::super::B2_LOCK).unwrap();
        let geometry = &lock["type43_geometry"];
        let mut bytes = hex::decode(geometry["header_hex"].as_str().unwrap()).unwrap();
        let logical = geometry["file_bytes"].as_u64().unwrap();
        let value = |name: &[u8]| {
            bytes.windows(name.len()).position(|v| v == name).unwrap() + name.len() + 4
        };
        let ordinal = value(b"split.no");
        let count = value(b"split.count");
        let total = value(b"split.tensors.count");
        let wire = value(b"per_layer_token_embd.weight") + 2 * 8; // rank followed by two u64s
        bytes[ordinal] = 7;
        bytes[count] = 9;
        assert_eq!(split::b2_header(&bytes, logical, 7, 9).unwrap(), (1, 192));
        assert!(split::b2_header(&bytes, logical - 1, 7, 9).is_err());
        assert!(split::b2_header(&bytes[..191], logical, 7, 9).is_err());
        for offset in [ordinal, count, total, ordinal - 4, count - 4, total - 4] {
            bytes[offset] ^= 1;
            assert!(split::b2_header(&bytes, logical, 7, 9).is_err());
            bytes[offset] ^= 1;
        }
        // In 1214, UD-Q4_K_XL instead shares Q8_0's eighth shard. Model
        // that directory with the same dimensions but the Q8_0 wire type.
        let q8 = crate::quantize::ggml_quants::GgmlType::Q8_0 as u32;
        bytes[wire..wire + 4].copy_from_slice(&q8.to_le_bytes());
        let q4 = &lock["hub"]["unsloth"]["files"]
            ["UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00008-of-00009.gguf"];
        let extent = q4["size"].as_u64().unwrap();
        assert_eq!(split::b2_header(&bytes, extent, 7, 9).unwrap(), (1, 192));
        assert!(split::b2_header(&bytes, extent - 1, 7, 9).is_err());
        bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(split::b2_header(&bytes, extent, 7, 9).is_err());
    }

    #[test]
    fn hosted_b2_accepts_only_bounded_space_padding_on_body_members() {
        let lock: serde_json::Value = serde_json::from_str(super::super::B2_LOCK).unwrap();
        let geometry = &lock["type43_geometry"];
        let header = hex::decode(geometry["header_hex"].as_str().unwrap()).unwrap();
        let logical = geometry["file_bytes"].as_u64().unwrap();
        let probe = |key: &[u8], kind: u32, pad: &[u8]| {
            let mut bytes = header[..24].to_vec();
            bytes[16..24].copy_from_slice(&4u64.to_le_bytes());
            bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
            bytes.extend_from_slice(key);
            bytes.extend_from_slice(&kind.to_le_bytes());
            bytes.extend_from_slice(&(pad.len() as u64).to_le_bytes());
            bytes.extend_from_slice(pad);
            let added = bytes.len() - 24;
            bytes.extend_from_slice(&header[24..]);
            bytes.resize(bytes.len().next_multiple_of(32), 0);
            let value = |name: &[u8]| {
                header.windows(name.len()).position(|v| v == name).unwrap() + name.len() + 4 + added
            };
            bytes[value(b"split.no")] = 1;
            bytes[value(b"split.count")] = 2;
            split::b2_header(&bytes, logical + 8192, 1, 2)
        };
        let key = b"unsloth.reflink_pad";
        assert!(probe(key, 8, b"").is_ok());
        assert!(probe(key, 8, &[b' '; 2402]).is_ok());
        assert!(probe(key, 8, &[b' '; 4096]).is_err());
        assert!(probe(key, 8, b" \0").is_err());
        assert!(probe(key, 4, b"").is_err());
        assert!(probe(b"general.name", 8, b" ").is_err());
    }

    #[test]
    fn hosted_b2_detects_prefix_replacement_even_with_matching_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("member");
        std::fs::write(&path, b"GGUFdifferent").unwrap();
        let retained = StableRegularFile::open_operator_path_exact(&path, 13)
            .unwrap()
            .unwrap();
        Prefix::new(b"GGUFdiff").verify(&retained).unwrap();
        assert!(Prefix::new(b"GGUFsame").verify(&retained).is_err());
    }
}

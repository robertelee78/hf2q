//! Exact-input provenance and atomic success receipts for remote conversion.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::convert::orchestrator::TensorChunkStats;
use crate::core::provenance::source_shard::{compute_source_bundle_sha256, SourceShard};
use crate::core::sha256::compute_file_sha256;
use crate::input::hf_reference::ResolvedHfModelReference;
use crate::input::integrity::VerifiedSourceManifest;

pub const CONVERSION_RECEIPT_SCHEMA_VERSION: u32 = 3;

/// Hash of one finalized, retained conversion inode. Only the conversion
/// verifier can construct this; callers cannot supply a digest echo.
pub struct SealedConversionOutput {
    size: u64,
    sha256: String,
    device: u64,
    inode: u64,
    modified: std::time::SystemTime,
    changed: (i64, i64),
}

impl SealedConversionOutput {
    pub(crate) fn sha256(&self) -> &str { &self.sha256 }

    pub(crate) fn size(&self) -> u64 { self.size }

    pub(crate) fn verify_metadata(&self, metadata: &fs::Metadata) -> Result<(), ReceiptError> {
        use std::os::unix::fs::MetadataExt;
        if metadata.len() != self.size || metadata.dev() != self.device || metadata.ino() != self.inode
            || metadata.modified()? != self.modified
            || (metadata.ctime(), metadata.ctime_nsec()) != self.changed
        {
            return Err(std::io::Error::other("sealed conversion output inode changed").into());
        }
        Ok(())
    }
}

pub(crate) fn seal_conversion_output(file: &fs::File, before: &fs::Metadata) -> Result<SealedConversionOutput, ReceiptError> {
    use std::os::unix::fs::{FileExt, MetadataExt};
    use sha2::{Digest, Sha256};
    let metadata = before;
    let mut hash = Sha256::new();
    let mut scratch = vec![0; 1024 * 1024];
    let mut position = 0;
    while position < metadata.len() {
        let count = (metadata.len() - position).min(scratch.len() as u64) as usize;
        file.read_exact_at(&mut scratch[..count], position)?;
        hash.update(&scratch[..count]);
        position += count as u64;
    }
    let after = file.metadata()?;
    if after.len() != metadata.len()
        || after.dev() != metadata.dev() || after.ino() != metadata.ino()
        || after.modified()? != metadata.modified()?
        || (after.ctime(), after.ctime_nsec()) != (metadata.ctime(), metadata.ctime_nsec()) {
        return Err(std::io::Error::other("conversion output changed while sealing").into());
    }
    Ok(SealedConversionOutput {
        size: metadata.len(), sha256: hex::encode(hash.finalize()),
        device: metadata.dev(), inode: metadata.ino(),
        modified: metadata.modified()?,
        changed: (metadata.ctime(), metadata.ctime_nsec()),
    })
}

#[derive(Debug, thiserror::Error)]
pub enum ReceiptError {
    #[error("receipt I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("receipt JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("verified source manifest has no canonical LFS bundle SHA-256")]
    SourceBundleUnavailable,
    #[error("conversion receipt destination must differ from the artifact output")]
    InvalidDestination,
    #[error(
        "remote conversion requires an exact 40-hex converter commit; use the crates.io package or rebuild hf2q with GIT_COMMIT_SHA set"
    )]
    ConverterCommitUnavailable,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SourceFileReceipt {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_lfs_sha256: Option<String>,
}

/// Remote source identity passed into conversion only after verification.
#[derive(Debug, Clone)]
pub struct RemoteConversionSource {
    reference: ResolvedHfModelReference,
    source_sha256: String,
    files: Vec<SourceFileReceipt>,
}

impl RemoteConversionSource {
    pub fn reference(&self) -> &ResolvedHfModelReference {
        &self.reference
    }

    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }

    pub fn from_verified(
        reference: ResolvedHfModelReference,
        local_dir: &Path,
        verified: &VerifiedSourceManifest,
    ) -> Result<Self, ReceiptError> {
        let source_shards: Vec<_> = verified
            .records()
            .iter()
            .map(SourceShard::from_integrity)
            .collect();
        let source_sha256 = compute_source_bundle_sha256(&source_shards)
            .ok_or(ReceiptError::SourceBundleUnavailable)?;
        let mut files = Vec::with_capacity(verified.records().len());
        for record in verified.records() {
            let sha256 = match &record.sha256 {
                Some(verified_lfs_sha) => verified_lfs_sha.to_ascii_lowercase(),
                None => compute_file_sha256(&local_dir.join(&record.filename))?,
            };
            files.push(SourceFileReceipt {
                path: record.filename.clone(),
                size: record.bytes,
                sha256,
                hf_lfs_sha256: record.sha256.as_ref().map(|sha| sha.to_ascii_lowercase()),
            });
        }
        files.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(Self {
            reference,
            source_sha256,
            files,
        })
    }

    pub(crate) fn from_planning_identity(
        reference: ResolvedHfModelReference,
        source_sha256: String,
    ) -> Result<Self, ReceiptError> {
        if source_sha256.len() != 64 || !source_sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(ReceiptError::SourceBundleUnavailable);
        }
        Ok(Self {
            reference,
            source_sha256: source_sha256.to_ascii_lowercase(),
            files: Vec::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test(reference: ResolvedHfModelReference, source_sha256: String) -> Self {
        Self {
            reference,
            source_sha256,
            files: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PeakChunkBoundReceipt {
    pub strategy: String,
    pub scope: String,
    pub max_chunk_elements: usize,
    pub max_input_f32_bytes: usize,
    pub max_f16_roundtrip_f32_bytes: usize,
    pub max_quantized_payload_bytes: usize,
    pub max_working_vec_bytes: usize,
}

impl Default for PeakChunkBoundReceipt {
    fn default() -> Self {
        Self {
            strategy: "row_aligned_tensor_chunks".into(),
            scope: "all_streamed_tensors".into(),
            max_chunk_elements: 0,
            max_input_f32_bytes: 0,
            max_f16_roundtrip_f32_bytes: 0,
            max_quantized_payload_bytes: 0,
            max_working_vec_bytes: 0,
        }
    }
}

impl PeakChunkBoundReceipt {
    pub fn observe(&mut self, stats: TensorChunkStats) {
        self.max_chunk_elements = self.max_chunk_elements.max(stats.max_chunk_elements);
        self.max_input_f32_bytes = self.max_input_f32_bytes.max(stats.max_input_f32_bytes);
        self.max_f16_roundtrip_f32_bytes = self
            .max_f16_roundtrip_f32_bytes
            .max(stats.max_f16_roundtrip_f32_bytes);
        self.max_quantized_payload_bytes = self
            .max_quantized_payload_bytes
            .max(stats.max_quantized_payload_bytes);
        self.max_working_vec_bytes = self.max_working_vec_bytes.max(stats.max_working_vec_bytes);
    }
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ConversionReceipt {
    pub schema_version: u32,
    pub source: SourceReceipt,
    pub converter: ConverterReceipt,
    pub quant_selector: String,
    pub output: OutputReceipt,
    pub excluded_dspark: ExcludedDsparkReceipt,
    #[serde(default)]
    pub excluded_vision: ExcludedDsparkReceipt,
    pub peak_chunk_bound: PeakChunkBoundReceipt,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SourceReceipt {
    pub original_reference: String,
    pub repository_id: String,
    pub repository_type: String,
    pub canonical_url: String,
    pub revision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    pub bundle_sha256: String,
    pub files: Vec<SourceFileReceipt>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ConverterReceipt {
    pub package: String,
    pub version: String,
    pub git_commit: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OutputReceipt {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ExcludedDsparkReceipt {
    pub tensor_count: usize,
    pub status: String,
}

impl Default for ExcludedDsparkReceipt {
    fn default() -> Self {
        // Legacy receipts did not observe this namespace. Zero is the schema
        // default, not newly measured evidence of its absence.
        Self { tensor_count: 0, status: "not_recorded".into() }
    }
}

pub fn receipt_path(output: &Path) -> PathBuf {
    let mut name = output.as_os_str().to_os_string();
    name.push(".receipt.json");
    PathBuf::from(name)
}

pub fn clear_stale_receipt(output: &Path) -> Result<(), ReceiptError> {
    clear_stale_receipt_at(&receipt_path(output))
}

fn clear_stale_receipt_at(path: &Path) -> Result<(), ReceiptError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub struct PreparedSuccessReceipt {
    temporary: tempfile::NamedTempFile,
    path: PathBuf,
}

pub fn require_converter_git_commit() -> Result<String, ReceiptError> {
    build_git_commit().ok_or(ReceiptError::ConverterCommitUnavailable)
}

pub fn prepare_success_receipt(
    artifact: &Path,
    output: &Path,
    remote: &RemoteConversionSource,
    converter_git_commit: &str,
    quant_selector: &str,
    excluded_dspark_count: usize,
    excluded_vision_count: usize,
    peak_chunk_bound: PeakChunkBoundReceipt,
    sealed_output: Option<&SealedConversionOutput>,
) -> Result<PreparedSuccessReceipt, ReceiptError> {
    prepare_success_receipt_at(
        artifact,
        output,
        &receipt_path(output),
        remote,
        converter_git_commit,
        quant_selector,
        excluded_dspark_count,
        excluded_vision_count,
        peak_chunk_bound,
        sealed_output,
    )
}

pub(crate) fn prepare_success_receipt_at(
    artifact: &Path,
    output: &Path,
    destination: &Path,
    remote: &RemoteConversionSource,
    converter_git_commit: &str,
    quant_selector: &str,
    excluded_dspark_count: usize,
    excluded_vision_count: usize,
    peak_chunk_bound: PeakChunkBoundReceipt,
    sealed_output: Option<&SealedConversionOutput>,
) -> Result<PreparedSuccessReceipt, ReceiptError> {
    if destination == output || destination == artifact {
        return Err(ReceiptError::InvalidDestination);
    }
    if converter_git_commit.len() != 40
        || !converter_git_commit
            .chars()
            .all(|character| character.is_ascii_hexdigit())
    {
        return Err(ReceiptError::ConverterCommitUnavailable);
    }
    let output_meta = fs::metadata(artifact)?;
    let output_sha256 = if let Some(sealed) = sealed_output {
        sealed.verify_metadata(&output_meta)?;
        sealed.sha256.clone()
    } else {
        compute_file_sha256(artifact)?
    };
    let receipt = ConversionReceipt {
        schema_version: CONVERSION_RECEIPT_SCHEMA_VERSION,
        source: SourceReceipt {
            original_reference: remote.reference.original().to_owned(),
            repository_id: remote.reference.repo_id().to_owned(),
            repository_type: remote.reference.repository_type().as_str().to_owned(),
            canonical_url: remote.reference.canonical_url().to_owned(),
            revision: remote.reference.revision().to_owned(),
            filename: remote.reference.filename().map(str::to_owned),
            bundle_sha256: remote.source_sha256.clone(),
            files: remote.files.clone(),
        },
        converter: ConverterReceipt {
            package: env!("CARGO_PKG_NAME").to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            git_commit: converter_git_commit.to_ascii_lowercase(),
        },
        quant_selector: quant_selector.to_string(),
        output: OutputReceipt {
            path: output.display().to_string(),
            size: output_meta.len(),
            sha256: output_sha256,
        },
        excluded_dspark: ExcludedDsparkReceipt {
            tensor_count: excluded_dspark_count,
            status: if excluded_dspark_count == 0 {
                "none_detected".into()
            } else {
                "excluded_from_base_gguf".into()
            },
        },
        excluded_vision: ExcludedDsparkReceipt {
            tensor_count: excluded_vision_count,
            status: if excluded_vision_count == 0 { "none_detected" } else { "excluded_from_base_gguf" }.into(),
        },
        peak_chunk_bound,
    };

    let path = destination.to_path_buf();
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer_pretty(&mut tmp, &receipt)?;
    tmp.write_all(b"\n")?;
    tmp.as_file().sync_all()?;
    Ok(PreparedSuccessReceipt {
        temporary: tmp,
        path,
    })
}

pub fn promote_success_receipt(
    prepared: PreparedSuccessReceipt,
    no_clobber: bool,
) -> Result<PathBuf, ReceiptError> {
    if no_clobber {
        prepared
            .temporary
            .persist_noclobber(&prepared.path)
            .map_err(|error| error.error)?;
    } else {
        prepared
            .temporary
            .persist(&prepared.path)
            .map_err(|error| error.error)?;
    }
    Ok(prepared.path)
}

pub(crate) fn stage_success_receipt(
    prepared: PreparedSuccessReceipt,
    staging: &Path,
) -> Result<(), ReceiptError> {
    prepared
        .temporary
        .persist_noclobber(staging)
        .map_err(|error| error.error)?;
    Ok(())
}

fn build_git_commit() -> Option<String> {
    [
        option_env!("HF2Q_BUILD_GIT_SHA"),
        option_env!("GIT_COMMIT_SHA"),
        option_env!("VERGEN_GIT_SHA"),
        option_env!("GITHUB_SHA"),
    ]
    .into_iter()
    .flatten()
    .find(|sha| sha.len() == 40 && sha.chars().all(|c| c.is_ascii_hexdigit()))
    .map(|sha| sha.to_ascii_lowercase())
    .or_else(|| cfg!(test).then(|| "0".repeat(40)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remote() -> RemoteConversionSource {
        let reference = crate::input::hf_reference::HfModelReference::parse(
            "https://huggingface.co/org/model/tree/main",
            Some("main"),
        )
        .unwrap()
        .resolve(&"a".repeat(40))
        .unwrap();
        RemoteConversionSource {
            reference,
            source_sha256: "b".repeat(64),
            files: vec![SourceFileReceipt {
                path: "model.safetensors".into(),
                size: 7,
                sha256: "c".repeat(64),
                hf_lfs_sha256: Some("c".repeat(64)),
            }],
        }
    }

    #[test]
    fn verified_manifest_builds_sorted_full_source_receipt() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("config.json"), b"{}").unwrap();
        fs::write(dir.path().join("model.safetensors"), b"weights").unwrap();
        let weight_sha = compute_file_sha256(&dir.path().join("model.safetensors")).unwrap();
        let config_git_sha =
            crate::core::integrity::compute_git_blob_sha1(&dir.path().join("config.json"), 2)
                .unwrap();
        let verified = crate::input::integrity::verify_conversion_manifest(
            "org/model",
            &"a".repeat(40),
            dir.path(),
            vec![
                crate::core::integrity::ShardIntegrity {
                    filename: "model.safetensors".into(),
                    bytes: 7,
                    sha256: Some(weight_sha.clone()),
                    hf_etag: weight_sha.clone(),
                    is_lfs: true,
                },
                crate::core::integrity::ShardIntegrity {
                    filename: "config.json".into(),
                    bytes: 2,
                    sha256: None,
                    hf_etag: config_git_sha,
                    is_lfs: false,
                },
            ],
        )
        .unwrap();
        let source = RemoteConversionSource::from_verified(
            crate::input::hf_reference::HfModelReference::parse("org/model", None)
                .unwrap()
                .resolve(&"a".repeat(40))
                .unwrap(),
            dir.path(),
            &verified,
        )
        .unwrap();
        assert_eq!(source.files[0].path, "config.json");
        assert_eq!(
            source.files[0].sha256,
            compute_file_sha256(&dir.path().join("config.json")).unwrap()
        );
        assert_eq!(source.files[1].hf_lfs_sha256, Some(weight_sha));
        assert_eq!(source.source_sha256.len(), 64);
    }

    /// #337: a `--source-ref` local conversion must produce a receipt that is
    /// shape-equivalent to a remote conversion's receipt for the same source,
    /// so GLP and graft binder verification consumes it unchanged. The Hub
    /// metadata fetch (`fetch_repo_shard_metadata`) is mocked by a fixture
    /// listing — the same offline seam hermetic receipt tests use.
    #[test]
    fn local_source_ref_receipt_is_shape_equivalent_to_remote_conversion_receipt() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("config.json"), b"{}").unwrap();
        fs::write(dir.path().join("model.safetensors"), b"weights").unwrap();
        let weight_sha = compute_file_sha256(&dir.path().join("model.safetensors")).unwrap();
        let config_git_sha =
            crate::core::integrity::compute_git_blob_sha1(&dir.path().join("config.json"), 2)
                .unwrap();
        let revision = "a".repeat(40);
        let hub_listing = || {
            vec![
                crate::core::integrity::ShardIntegrity {
                    filename: "config.json".into(),
                    bytes: 2,
                    sha256: None,
                    hf_etag: config_git_sha.clone(),
                    is_lfs: false,
                },
                crate::core::integrity::ShardIntegrity {
                    filename: "model.safetensors".into(),
                    bytes: 7,
                    sha256: Some(weight_sha.clone()),
                    hf_etag: weight_sha.clone(),
                    is_lfs: true,
                },
            ]
        };

        // Remote flow (main.rs after download): the downloader's manifest for
        // the same source feeds verify_conversion_manifest, then the shared
        // RemoteConversionSource constructor.
        let remote_resolved =
            crate::input::hf_reference::HfModelReference::parse("org/model", Some(&revision))
                .unwrap()
                .resolve(&revision)
                .unwrap();
        let remote_verified = crate::input::integrity::verify_conversion_manifest(
            remote_resolved.repo_id(),
            remote_resolved.revision(),
            dir.path(),
            hub_listing(),
        )
        .unwrap();
        let remote_source = RemoteConversionSource::from_verified(
            remote_resolved.clone(),
            dir.path(),
            &remote_verified,
        )
        .unwrap();

        // Local `--source-ref` flow: the flag spelling resolves offline to
        // the same immutable commit, and the verification half of
        // verify_remote_conversion_source (verify_conversion_manifest) checks
        // the local bytes against the same mocked Hub listing.
        let local_resolved = crate::resolve_source_ref_reference(
            crate::input::hf_reference::parse_source_ref(&format!("org/model@{revision}")).unwrap(),
        )
        .unwrap();
        assert_eq!(local_resolved.repo_id(), remote_resolved.repo_id());
        assert_eq!(local_resolved.revision(), remote_resolved.revision());
        assert_eq!(
            local_resolved.canonical_url(),
            remote_resolved.canonical_url()
        );
        let local_verified = crate::input::integrity::verify_conversion_manifest(
            local_resolved.repo_id(),
            local_resolved.revision(),
            dir.path(),
            hub_listing(),
        )
        .unwrap();
        let local_source =
            RemoteConversionSource::from_verified(local_resolved, dir.path(), &local_verified)
                .unwrap();

        // Both identities feed the standard receipt path unchanged.
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        let mut receipts = Vec::new();
        for (root, source) in [
            (first.path(), &remote_source),
            (second.path(), &local_source),
        ] {
            let output = root.join("model.gguf");
            fs::write(&output, b"GGUFfixture").unwrap();
            let prepared = prepare_success_receipt(
                &output,
                &output,
                source,
                &"d".repeat(40),
                "q4_k_m",
                0,
                0,
                PeakChunkBoundReceipt::default(),
                None,
            )
            .unwrap();
            let path = promote_success_receipt(prepared, false).unwrap();
            receipts.push(
                serde_json::from_slice::<ConversionReceipt>(&fs::read(path).unwrap()).unwrap(),
            );
        }
        let remote_receipt = &receipts[0];
        let local_receipt = &receipts[1];
        assert_eq!(
            remote_receipt.schema_version,
            CONVERSION_RECEIPT_SCHEMA_VERSION
        );
        assert_eq!(
            local_receipt.schema_version,
            CONVERSION_RECEIPT_SCHEMA_VERSION
        );
        assert_eq!(local_receipt.source.repository_id, "org/model");
        assert_eq!(local_receipt.source.revision, revision);
        assert_eq!(remote_receipt.source.files, local_receipt.source.files);
        assert_eq!(
            remote_receipt.source.bundle_sha256,
            local_receipt.source.bundle_sha256
        );

        // Byte-equivalent shape: the two JSON documents are identical after
        // normalizing the one field that legitimately differs between any two
        // conversions of the same source — the destination output path. Same
        // keys, same schema version, and the same original reference (both
        // flows record the repository spelling), identity, bundle, files,
        // converter, and output evidence.
        let mut remote_value = serde_json::to_value(remote_receipt).unwrap();
        let local_value = serde_json::to_value(local_receipt).unwrap();
        assert_eq!(
            remote_value.as_object().unwrap().keys().collect::<Vec<_>>(),
            local_value.as_object().unwrap().keys().collect::<Vec<_>>()
        );
        assert_eq!(
            remote_value["source"]["original_reference"],
            local_value["source"]["original_reference"]
        );
        assert_ne!(
            remote_value["output"]["path"],
            local_value["output"]["path"]
        );
        remote_value["output"]["path"] = local_value["output"]["path"].clone();
        assert_eq!(remote_value, local_value);
    }

    /// #337: a local source file whose bytes do not match the Hub-declared
    /// identity is a typed refusal — no partial identity, no receipt.
    #[test]
    fn local_source_ref_verification_refuses_mismatched_bytes_without_partial_identity() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("config.json"), b"{}").unwrap();
        fs::write(dir.path().join("model.safetensors"), b"weights").unwrap();
        let config_git_sha =
            crate::core::integrity::compute_git_blob_sha1(&dir.path().join("config.json"), 2)
                .unwrap();
        let hostile_listing = vec![
            crate::core::integrity::ShardIntegrity {
                filename: "config.json".into(),
                bytes: 2,
                sha256: None,
                hf_etag: config_git_sha,
                is_lfs: false,
            },
            crate::core::integrity::ShardIntegrity {
                filename: "model.safetensors".into(),
                bytes: 7,
                sha256: Some("f".repeat(64)),
                hf_etag: "f".repeat(64),
                is_lfs: true,
            },
        ];
        let error = crate::input::integrity::verify_conversion_manifest(
            "org/model",
            &"a".repeat(40),
            dir.path(),
            hostile_listing,
        )
        .err()
        .expect("mismatched local bytes must fail closed");
        assert!(
            matches!(
                error,
                crate::core::integrity::IntegrityError::ShardMismatch { .. }
            ),
            "unexpected refusal: {error}"
        );
    }

    #[test]
    fn receipt_path_appends_suffix() {
        assert_eq!(
            receipt_path(Path::new("model.gguf")),
            PathBuf::from("model.gguf.receipt.json")
        );
    }

    #[test]
    fn prepared_success_receipt_binds_output_and_replaces_stale_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("model.gguf");
        fs::write(&output, b"GGUFfixture").unwrap();
        fs::write(receipt_path(&output), b"stale").unwrap();
        let prepared = prepare_success_receipt(
            &output,
            &output,
            &remote(),
            &"d".repeat(40),
            "q4_k_m",
            3,
            0,
            PeakChunkBoundReceipt {
                strategy: "row_aligned_tensor_chunks".into(),
                scope: "all_streamed_tensors".into(),
                max_chunk_elements: 8,
                max_input_f32_bytes: 32,
                max_f16_roundtrip_f32_bytes: 32,
                max_quantized_payload_bytes: 16,
                max_working_vec_bytes: 80,
            },
            None,
        )
        .unwrap();
        let path = promote_success_receipt(prepared, false).unwrap();
        let parsed: ConversionReceipt = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        assert_eq!(parsed.quant_selector, "q4_k_m");
        assert_eq!(parsed.schema_version, CONVERSION_RECEIPT_SCHEMA_VERSION);
        assert_eq!(parsed.output.size, 11);
        assert_eq!(parsed.output.sha256, compute_file_sha256(&output).unwrap());
        assert_eq!(parsed.excluded_dspark.tensor_count, 3);
        assert_eq!(parsed.source.revision, "a".repeat(40));
        assert_eq!(
            parsed.source.original_reference,
            "https://huggingface.co/org/model/tree/main"
        );
        assert_eq!(parsed.source.repository_id, "org/model");
        assert_eq!(parsed.source.repository_type, "model");
        assert_eq!(
            parsed.source.canonical_url,
            "https://huggingface.co/org/model"
        );
        assert_eq!(parsed.source.filename, None);
        assert_eq!(parsed.converter.git_commit, "d".repeat(40));
        assert_eq!(parsed.peak_chunk_bound.max_working_vec_bytes, 80);
        let mut legacy_0731 = serde_json::to_value(&parsed).unwrap();
        legacy_0731.as_object_mut().unwrap().remove("excluded_vision");
        let legacy_0731: ConversionReceipt = serde_json::from_value(legacy_0731).unwrap();
        assert_eq!(legacy_0731.excluded_dspark.tensor_count, 3);
        assert_eq!(legacy_0731.excluded_vision.tensor_count, 0);
        assert_eq!(legacy_0731.excluded_vision.status, "not_recorded");
    }

    #[test]
    fn receipt_preparation_rejects_missing_or_malformed_converter_commit() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("model.gguf");
        fs::write(&output, b"GGUFfixture").unwrap();
        let error = prepare_success_receipt(
            &output,
            &output,
            &remote(),
            "not-a-commit",
            "q4_k_m",
            0,
            0,
            PeakChunkBoundReceipt::default(),
            None,
        )
        .err()
        .expect("malformed converter commit must fail closed");
        assert!(matches!(error, ReceiptError::ConverterCommitUnavailable));
    }

    #[test]
    fn explicit_receipt_destination_cannot_replace_the_artifact() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("model.gguf");
        fs::write(&output, b"GGUFfixture").unwrap();
        let error = prepare_success_receipt_at(
            &output,
            &output,
            &output,
            &remote(),
            &"d".repeat(40),
            "q4_k_m",
            0,
            0,
            PeakChunkBoundReceipt::default(),
            None,
        )
        .err()
        .expect("artifact path must not be accepted as a receipt destination");
        assert!(matches!(error, ReceiptError::InvalidDestination));
        assert_eq!(fs::read(output).unwrap(), b"GGUFfixture");
    }

    #[test]
    fn receipt_schema_v3_rejects_v2_identity_and_unknown_fields() {
        let mut value = serde_json::json!({
            "schema_version": CONVERSION_RECEIPT_SCHEMA_VERSION,
            "source": {
                "repo": "org/model",
                "revision": "a".repeat(40),
                "bundle_sha256": "b".repeat(64),
                "files": []
            },
            "converter": { "package": "hf2q", "version": "0.1.0" },
            "quant_selector": "q4_k_m",
            "output": { "path": "model.gguf", "size": 1, "sha256": "c".repeat(64) },
            "excluded_dspark": { "tensor_count": 0, "status": "none_detected" },
            "peak_chunk_bound": PeakChunkBoundReceipt::default()
        });
        assert!(serde_json::from_value::<ConversionReceipt>(value.take()).is_err());

        let mut valid = serde_json::to_value(ConversionReceipt {
            schema_version: CONVERSION_RECEIPT_SCHEMA_VERSION,
            source: SourceReceipt {
                original_reference: "org/model".into(),
                repository_id: "org/model".into(),
                repository_type: "model".into(),
                canonical_url: "https://huggingface.co/org/model".into(),
                revision: "a".repeat(40),
                filename: None,
                bundle_sha256: "b".repeat(64),
                files: vec![],
            },
            converter: ConverterReceipt {
                package: "hf2q".into(),
                version: "0.1.0".into(),
                git_commit: "c".repeat(40),
            },
            quant_selector: "q4_k_m".into(),
            output: OutputReceipt {
                path: "model.gguf".into(),
                size: 1,
                sha256: "d".repeat(64),
            },
            excluded_dspark: ExcludedDsparkReceipt {
                tensor_count: 0,
                status: "none_detected".into(),
            },
            excluded_vision: ExcludedDsparkReceipt { tensor_count: 0, status: "none_detected".into() },
            peak_chunk_bound: PeakChunkBoundReceipt::default(),
        })
        .unwrap();
        valid
            .as_object_mut()
            .unwrap()
            .insert("unexpected".into(), serde_json::Value::Bool(true));
        assert!(serde_json::from_value::<ConversionReceipt>(valid).is_err());
    }

    #[test]
    fn clearing_missing_or_stale_receipt_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("model.gguf");
        clear_stale_receipt(&output).unwrap();
        fs::write(receipt_path(&output), b"stale").unwrap();
        clear_stale_receipt(&output).unwrap();
        assert!(!receipt_path(&output).exists());
    }
}

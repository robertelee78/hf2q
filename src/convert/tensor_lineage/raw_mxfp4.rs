//! Raw MXFP4 scope for the canonical tensor-conversion receipt boundary.
//! This is observed-byte lineage, not authenticated source/runtime authority.
use super::*;
use crate::convert::orchestrator::EngramTableEvidence;
use crate::convert::orchestrator::RawMxfp4ExpertEvidence;
use crate::convert::receipt::{
    seal_conversion_output, RemoteConversionSource, SealedConversionOutput,
};
use crate::quantize::ggml_quants::GgmlType;
use std::os::unix::fs::FileExt;

mod split;
mod validation;
pub(crate) use split::prepare_split_raw_mxfp4_receipt;

pub(crate) const RAW_MXFP4_SCOPE: &str = "raw_mxfp4_original_bytes_to_stored_v1";
pub(crate) const ENGRAM_SCOPE: &str = "original_source_engram_and_raw_mxfp4_to_stored_v1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct StoredEngramTable {
    pub(crate) original: EngramTableEvidence,
    pub(crate) absolute_payload_offset: u64,
}
const MAX_RAW_RECEIPT_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum RawMxfp4SourceIdentity {
    UnverifiedLocal,
    /// A declared remote identity is not a new authenticated capability.
    DeclaredRemote {
        repository: String,
        revision: String,
        bundle_sha256: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawMxfp4StoredExpert {
    pub(crate) original: RawMxfp4ExpertEvidence,
    pub(crate) tensor_shape_outermost_first: Vec<usize>,
    pub(crate) absolute_payload_offset: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawMxfp4ConversionReceipt {
    pub(crate) schema_version: u32,
    pub(crate) scope: String,
    pub(crate) source_identity: RawMxfp4SourceIdentity,
    pub(crate) output_bytes: u64,
    pub(crate) output_sha256: String,
    /// Only these experts are claimed; other artifact tensors and non-tensor
    /// metadata do not inherit source-value or authentication claims.
    pub(crate) experts: Vec<RawMxfp4StoredExpert>,
    /// Observed source/encoded-byte lineage, not a claim that reduced
    /// encodings preserve source values or that other tensors are lossless.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) engram: Vec<StoredEngramTable>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) quant_selector: Option<String>,
}

fn hash_region(file: &File, start: u64, len: u64) -> Result<String> {
    let mut scratch = [0u8; 64 * 1024];
    let mut hash = Sha256::new();
    let mut read = 0;
    while read < len {
        let count = (len - read).min(scratch.len() as u64) as usize;
        file.read_exact_at(
            &mut scratch[..count],
            start.checked_add(read).context("raw region overflow")?,
        )?;
        hash.update(&scratch[..count]);
        read += count as u64;
    }
    Ok(hex::encode(hash.finalize()))
}

pub(crate) fn prepare_raw_mxfp4_receipt(
    output: &Path,
    artifact: &File,
    original: &[RawMxfp4ExpertEvidence],
    tables: &[EngramTableEvidence],
    quant_selector: &str,
    remote: Option<&RemoteConversionSource>,
) -> Result<(PreparedTensorConversionReceipt, SealedConversionOutput)> {
    let artifact_metadata = artifact.metadata()?;
    let output_bytes = artifact_metadata.len();
    let gguf = GgufFile::from_file(artifact.try_clone()?)
        .map_err(|error| anyhow::anyhow!("parse raw MXFP4 output: {error}"))?;
    let (experts, engram) =
        validation::verify_raw_evidence(&gguf, original, tables, quant_selector, false, |name| {
            let info = gguf
                .tensor_info(name)
                .context("raw destination tensor missing")?;
            let tensor_start = gguf
                .tensor_data_offset()
                .checked_add(info.offset)
                .context("raw destination offset overflow")?;
            Ok(validation::Destination {
                file: artifact,
                tensor_start,
                file_bytes: output_bytes,
            })
        })?;
    drop(gguf);
    let sealed_output = seal_conversion_output(artifact, &artifact_metadata)?;
    let receipt = RawMxfp4ConversionReceipt {
        schema_version: if tables.is_empty() { 1 } else { 2 },
        scope: if tables.is_empty() {
            RAW_MXFP4_SCOPE
        } else {
            ENGRAM_SCOPE
        }
        .into(),
        source_identity: source_identity(remote),
        output_bytes,
        output_sha256: sealed_output.sha256().into(),
        experts,
        engram,
        quant_selector: (!tables.is_empty()).then(|| quant_selector.to_owned()),
    };
    if artifact.metadata()?.len() != output_bytes {
        bail!("raw output length changed during verification");
    }
    let prepared =
        super::receipt::prepare_tensor_receipt_payload(output, &receipt, MAX_RAW_RECEIPT_BYTES)?;
    Ok((prepared, sealed_output))
}

fn source_identity(remote: Option<&RemoteConversionSource>) -> RawMxfp4SourceIdentity {
    match remote {
        Some(remote) => RawMxfp4SourceIdentity::DeclaredRemote {
            repository: remote.reference().repo_id().into(),
            revision: remote.reference().revision().into(),
            bundle_sha256: remote.source_sha256().into(),
        },
        None => RawMxfp4SourceIdentity::UnverifiedLocal,
    }
}

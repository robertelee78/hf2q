//! Raw MXFP4 scope for the canonical tensor-conversion receipt boundary.
//! This is observed-byte lineage, not authenticated source/runtime authority.
use super::*;
use crate::convert::orchestrator::RawMxfp4ExpertEvidence;
use crate::convert::receipt::{
    seal_conversion_output, RemoteConversionSource, SealedConversionOutput,
};
use crate::quantize::ggml_quants::GgmlType;
use std::os::unix::fs::FileExt;

pub(crate) const RAW_MXFP4_SCOPE: &str = "raw_mxfp4_original_bytes_to_stored_v1";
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
    remote: Option<&RemoteConversionSource>,
) -> Result<(PreparedTensorConversionReceipt, SealedConversionOutput)> {
    if original.is_empty() {
        bail!("raw MXFP4 evidence is empty");
    }
    let artifact_metadata = artifact.metadata()?;
    let output_bytes = artifact_metadata.len();
    let gguf = GgufFile::from_file(artifact.try_clone()?)
        .map_err(|error| anyhow::anyhow!("parse raw MXFP4 output: {error}"))?;
    let mut experts = Vec::with_capacity(original.len());
    let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
    for evidence in original {
        let info = gguf
            .tensor_info(&evidence.tensor_name)
            .context("raw MXFP4 destination tensor missing")?;
        let shape: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
        if shape.len() != 3
            || shape.contains(&0)
            || format!("{:?}", info.ggml_type).to_ascii_lowercase() != GgmlType::MXFP4.name()
            || evidence.wire_type != GgmlType::MXFP4 as u32
            || evidence.logical_shape != shape[1..]
        {
            bail!("raw MXFP4 destination geometry/type mismatch");
        }
        let elements = shape[1]
            .checked_mul(shape[2])
            .context("raw expert size overflow")?;
        let bytes = elements
            .checked_div(GgmlType::MXFP4.block_size())
            .and_then(|blocks| blocks.checked_mul(GgmlType::MXFP4.type_size()))
            .context("raw expert payload size overflow")?;
        let next_expert = groups.entry(&evidence.tensor_name).or_default();
        if evidence.expert_index != *next_expert
            || *next_expert >= shape[0]
            || evidence.element_offset
                != elements
                    .checked_mul(*next_expert)
                    .context("expert offset overflow")?
            || evidence.output_payload_bytes != bytes
            || evidence.source_payload.byte_len != (elements / 2) as u64
            || evidence.source_scales.byte_len != (elements / 32) as u64
        {
            bail!("raw MXFP4 expert coverage/length mismatch");
        }
        let relative = bytes
            .checked_mul(*next_expert)
            .context("raw payload offset overflow")? as u64;
        let absolute = gguf
            .tensor_data_offset()
            .checked_add(info.offset)
            .and_then(|offset| offset.checked_add(relative))
            .context("raw destination offset overflow")?;
        if absolute
            .checked_add(bytes as u64)
            .is_none_or(|end| end > output_bytes)
            || hash_region(artifact, absolute, bytes as u64)? != evidence.output_payload_sha256
        {
            bail!("raw MXFP4 stored payload does not reproduce captured bytes");
        }
        experts.push(RawMxfp4StoredExpert {
            original: evidence.clone(),
            tensor_shape_outermost_first: shape,
            absolute_payload_offset: absolute,
        });
        *next_expert += 1;
    }
    for (name, count) in groups {
        let info = gguf.tensor_info(name).context("raw tensor disappeared")?;
        let elements = info
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d as usize))
            .context("fused raw tensor size overflow")?;
        if count != info.shape[0] as usize
            || info.byte_len as usize
                != elements / GgmlType::MXFP4.block_size() * GgmlType::MXFP4.type_size()
        {
            bail!("raw MXFP4 receipt does not cover the complete fused tensor");
        }
    }
    drop(gguf);
    let sealed_output = seal_conversion_output(artifact, &artifact_metadata)?;
    let receipt = RawMxfp4ConversionReceipt {
        schema_version: 1,
        scope: RAW_MXFP4_SCOPE.into(),
        source_identity: match remote {
            Some(remote) => RawMxfp4SourceIdentity::DeclaredRemote {
                repository: remote.reference().repo_id().into(),
                revision: remote.reference().revision().into(),
                bundle_sha256: remote.source_sha256().into(),
            },
            None => RawMxfp4SourceIdentity::UnverifiedLocal,
        },
        output_bytes,
        output_sha256: sealed_output.sha256().into(),
        experts,
    };
    if artifact.metadata()?.len() != output_bytes {
        bail!("raw output length changed during verification");
    }
    let prepared =
        super::receipt::prepare_tensor_receipt_payload(output, &receipt, MAX_RAW_RECEIPT_BYTES)?;
    Ok((prepared, sealed_output))
}

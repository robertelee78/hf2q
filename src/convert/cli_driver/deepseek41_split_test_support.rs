//! Read actual published snapshots and member-local stored-byte evidence.
use super::{GgufFile, Path};
use crate::convert::orchestrator::{EngramTableEvidence, RawMxfp4ExpertEvidence};
use crate::convert::tensor_lineage::RawMxfp4SourceIdentity;
use crate::core::split_artifact::{resolve_split_bundle, BundleFileRecord, ResolvedSplitBundle};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredDestination {
    pub member_index: usize,
    pub member_name: String,
    pub tensor_offset: u64,
    pub absolute_payload_offset: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredExpert {
    pub original: RawMxfp4ExpertEvidence,
    pub tensor_shape_outermost_first: Vec<usize>,
    pub destination: StoredDestination,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredTable {
    pub original: EngramTableEvidence,
    pub destination: StoredDestination,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredEvidence {
    pub schema_version: u32,
    pub kind: String,
    pub scope: String,
    pub source_identity: RawMxfp4SourceIdentity,
    pub quant_selector: String,
    pub shards: Vec<BundleFileRecord>,
    pub experts: Vec<StoredExpert>,
    pub engram: Vec<StoredTable>,
}

pub(super) fn assert_file_record(path: &Path, record: &BundleFileRecord) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(record.bytes, bytes.len() as u64);
    assert_eq!(record.sha256, hex::encode(Sha256::digest(&bytes)));
}

pub(super) fn open_split(output: &Path) -> (ResolvedSplitBundle, GgufFile) {
    let bundle = resolve_split_bundle(output).unwrap().unwrap();
    let gguf = GgufFile::open(bundle.first_shard_path()).unwrap();
    assert_eq!(gguf.shard_count(), bundle.manifest().text.shards.len());
    assert!(gguf.shard_count() >= 2);
    for name in gguf.tensor_names() {
        let info = gguf.tensor_info(name).unwrap();
        assert_ne!(
            info.shard_index, 0,
            "first shard must contain metadata only"
        );
        if name == "per_layer_token_embd.weight" {
            assert_eq!(info.shard_index, gguf.shard_count() - 1);
            assert_eq!(
                gguf.tensor_names()
                    .into_iter()
                    .filter(|other| {
                        gguf.tensor_info(other).unwrap().shard_index == info.shard_index
                    })
                    .collect::<Vec<_>>(),
                ["per_layer_token_embd.weight"]
            );
        }
    }
    for (index, shard) in bundle.manifest().text.shards.iter().enumerate() {
        assert_file_record(&bundle.generation_dir().join(&shard.name), shard);
        let is_engram = gguf
            .tensor_info("per_layer_token_embd.weight")
            .is_some_and(|info| info.shard_index == index);
        if !is_engram {
            assert!(shard.bytes <= 50_000_000_000);
        }
    }
    assert!(bundle.projector_path().is_none(), "text-only conversion");
    (bundle, gguf)
}

pub(super) fn evidence_path(bundle: &ResolvedSplitBundle) -> PathBuf {
    let record = bundle
        .manifest()
        .evidence
        .iter()
        .find(|record| record.name == "conversion.tensor-receipt.json")
        .unwrap();
    let path = bundle.generation_dir().join(&record.name);
    assert_file_record(&path, record);
    path
}

pub(super) fn stored_evidence(bundle: &ResolvedSplitBundle) -> StoredEvidence {
    let receipt: StoredEvidence =
        serde_json::from_slice(&std::fs::read(evidence_path(bundle)).unwrap()).unwrap();
    assert_eq!(receipt.schema_version, 1);
    assert_eq!(receipt.kind, "hf2q.split-gguf.stored-evidence");
    assert_eq!(
        receipt.scope,
        "observed_source_bytes_to_split_stored_bytes_v1"
    );
    assert_eq!(receipt.quant_selector, bundle.manifest().profile);
    assert_eq!(receipt.shards.len(), bundle.manifest().text.shards.len());
    for (stored, declared) in receipt.shards.iter().zip(&bundle.manifest().text.shards) {
        assert_eq!(stored.name, declared.name);
        assert_eq!(stored.bytes, declared.bytes);
        assert_eq!(stored.sha256, declared.sha256);
        assert_file_record(&bundle.generation_dir().join(&stored.name), stored);
    }
    receipt
}

pub(super) fn destination_file(
    bundle: &ResolvedSplitBundle,
    gguf: &GgufFile,
    name: &str,
    destination: &StoredDestination,
) -> File {
    let info = gguf.tensor_info(name).unwrap();
    assert_eq!(destination.member_index, info.shard_index);
    assert_eq!(
        destination.member_name,
        bundle.manifest().text.shards[info.shard_index].name
    );
    assert_eq!(destination.tensor_offset, info.offset);
    let member = gguf.shard_info(info.shard_index).unwrap();
    let start = member.tensor_data_offset + info.offset;
    assert!(destination.absolute_payload_offset >= start);
    assert!(destination.absolute_payload_offset < start + info.byte_len as u64);
    File::open(bundle.generation_dir().join(&destination.member_name)).unwrap()
}

pub(super) fn stored_payload(
    bundle: &ResolvedSplitBundle,
    gguf: &GgufFile,
    name: &str,
    destination: &StoredDestination,
    len: usize,
    expected_sha256: &str,
) -> Vec<u8> {
    let file = destination_file(bundle, gguf, name, destination);
    let info = gguf.tensor_info(name).unwrap();
    let member = gguf.shard_info(info.shard_index).unwrap();
    assert!(
        destination.absolute_payload_offset + len as u64
            <= member.tensor_data_offset + info.offset + info.byte_len as u64
    );
    let mut bytes = vec![0; len];
    file.read_exact_at(&mut bytes, destination.absolute_payload_offset)
        .unwrap();
    assert_eq!(hex::encode(Sha256::digest(&bytes)), expected_sha256);
    bytes
}

pub(in super::super) fn single_stored_engram(
    bundle: &ResolvedSplitBundle,
    gguf: &GgufFile,
) -> (EngramTableEvidence, Vec<u8>) {
    let mut receipt = stored_evidence(bundle);
    assert_eq!(receipt.engram.len(), 1);
    let table = receipt.engram.pop().unwrap();
    let original = table.original;
    let name = "per_layer_token_embd.weight";
    let info = gguf.tensor_info(name).unwrap();
    let shard = gguf.shard_info(info.shard_index).unwrap();
    assert_eq!(original.row_offset, 0);
    assert_eq!(original.output_payload_bytes, info.byte_len);
    assert_eq!(
        table.destination.absolute_payload_offset,
        shard.tensor_data_offset + info.offset
    );
    let bytes = stored_payload(
        bundle,
        gguf,
        name,
        &table.destination,
        info.byte_len,
        &original.output_payload_sha256,
    );
    (original, bytes)
}

pub(super) fn canonical_receipt(
    bundle: &ResolvedSplitBundle,
) -> crate::convert::receipt::ConversionReceipt {
    let receipt = serde_json::from_slice::<crate::convert::receipt::ConversionReceipt>(
        &std::fs::read(bundle.conversion_receipt_path().unwrap()).unwrap(),
    )
    .unwrap();
    let bytes = std::fs::read(bundle.manifest_path()).unwrap();
    assert_eq!(Path::new(&receipt.output.path), bundle.manifest_path());
    assert_eq!(receipt.output.size, bytes.len() as u64);
    assert_eq!(receipt.output.sha256, hex::encode(Sha256::digest(&bytes)));
    receipt
}

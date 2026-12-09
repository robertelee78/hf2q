use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::convert::source_dtype::{fp8, mxfp4};
use crate::convert::tensor_lineage::{
    promote_tensor_conversion_receipt, stage_tensor_conversion_receipt,
};
use crate::quantize::ggml_quants::{quantizer_for, Quantizer};

const RAW_A: &str = "blk.0.ffn_gate_exps.weight";
const RAW_B: &str = "blk.1.ffn_up_exps.weight";
const ENGRAM: &str = "per_layer_token_embd.weight";
const SELECTOR: &str = "split-test-profile";

#[derive(Clone, Copy)]
enum SourceKind {
    F32,
    F16,
    ScaledFp8,
}

struct Fixture {
    directory: tempfile::TempDir,
    members: Vec<PathBuf>,
    original: Vec<RawMxfp4ExpertEvidence>,
    tables: Vec<EngramTableEvidence>,
}

fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
fn region(bytes: &[u8], offset: u64) -> RawSourceTensorEvidence {
    RawSourceTensorEvidence {
        artifact_id: "observed.safetensors".into(),
        absolute_byte_offset: offset,
        byte_len: bytes.len() as u64,
        sha256: hash(bytes),
    }
}

fn raw(name: &str, seed: u8) -> (Vec<u8>, Vec<RawMxfp4ExpertEvidence>) {
    let mut bytes = Vec::new();
    let mut evidence = Vec::new();
    for expert_index in 0..2 {
        let codes: Vec<_> = (0..16)
            .map(|i| seed.wrapping_add(i * 7 + expert_index as u8))
            .collect();
        let scales = [126 + expert_index as u8];
        let mut output = [0u8; 17];
        mxfp4::repack_blocks(&codes, &scales, &mut output).unwrap();
        evidence.push(RawMxfp4ExpertEvidence {
            tensor_name: name.into(),
            source_tensor_name: format!("{name}.expert{expert_index}"),
            logical_shape: vec![1, 32],
            expert_index,
            element_offset: expert_index * 32,
            wire_type: GgmlType::MXFP4 as u32,
            source_payload: region(&codes, 128 + expert_index as u64 * 16),
            source_scales: region(&scales, 256 + expert_index as u64),
            output_payload_bytes: output.len(),
            output_payload_sha256: hash(&output),
        });
        bytes.extend_from_slice(&output);
    }
    (bytes, evidence)
}

fn table(ty: GgmlType, source_kind: SourceKind) -> (Vec<u8>, Vec<EngramTableEvidence>) {
    let mut bytes = Vec::new();
    let mut tables = Vec::new();
    for index in 0..2 {
        let (source, scales, values) = match source_kind {
            SourceKind::ScaledFp8 => {
                let source: Vec<_> = (0..512).map(|i| (i % 100 + index) as u8).collect();
                let scales = vec![127; 16];
                let values = source
                    .iter()
                    .map(|&code| fp8::decode_e4m3fn(code))
                    .collect::<Vec<_>>();
                (source, Some(scales), values)
            }
            SourceKind::F32 => {
                let values: Vec<f32> = (0..512)
                    .map(|i| (i as f32 - 128.0) / 64.0 + index as f32)
                    .collect();
                let source = values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                (source, None, values)
            }
            SourceKind::F16 => {
                let halves: Vec<_> = (0..512)
                    .map(|i| half::f16::from_f32((i as f32 - 128.0) / 64.0 + index as f32))
                    .collect();
                let source = halves
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                let values = halves.into_iter().map(|value| value.to_f32()).collect();
                (source, None, values)
            }
        };
        let (encoding, output) = if ty == GgmlType::MXFP8 {
            let mut output = Vec::new();
            for (block, scale) in source.chunks_exact(32).zip(scales.as_ref().unwrap()) {
                output.push(*scale);
                output.extend_from_slice(block);
            }
            ("mxfp8_e4m3_e8m0_32".into(), output)
        } else {
            (
                ty.name().into(),
                quantizer_for(ty)
                    .unwrap()
                    .quantize(&values, 256, None)
                    .unwrap(),
            )
        };
        tables.push(EngramTableEvidence {
            source_tensor_name: format!("language_model.layers.{index}.engram.weight"),
            logical_shape: vec![2, 256],
            row_offset: index * 2,
            encoding,
            wire_type: ty as u32,
            source_payload: region(&source, 1024 + index as u64 * 4096),
            source_scales: scales
                .as_ref()
                .map(|bytes| region(bytes, 16384 + index as u64 * 16)),
            output_payload_bytes: output.len(),
            output_payload_sha256: hash(&output),
        });
        bytes.extend_from_slice(&output);
    }
    (bytes, tables)
}

fn member(path: &Path, index: usize, tensors: &[(&str, &[u64], GgmlType, &[u8])], marker: &str) {
    let mut writer = GgufWriter::new(File::create(path).unwrap());
    let metadata = if index == 0 {
        vec![
            ("split.no", MetaValue::U16(0)),
            ("split.count", MetaValue::U16(4)),
            ("split.tensors.count", MetaValue::U64(4)),
            (
                "general.architecture",
                MetaValue::String("deepseek41".into()),
            ),
            (
                "deepseek41.engram.encoding",
                MetaValue::String(marker.into()),
            ),
            (
                "hf2q.quantization.profile",
                MetaValue::String(SELECTOR.into()),
            ),
            (
                "test.authoritative_metadata",
                MetaValue::String("metadata-only-".repeat(29)),
            ),
        ]
    } else {
        vec![
            ("split.no", MetaValue::U16(index as u16)),
            ("split.count", MetaValue::U16(4)),
            ("split.tensors.count", MetaValue::U64(4)),
        ]
    };
    writer
        .write_header(tensors.len() as u64, metadata.len() as u64)
        .unwrap();
    for (key, value) in metadata {
        writer.write_metadata_kv(key, &value).unwrap();
    }
    for (name, dims, ty, _) in tensors {
        writer.reserve_tensor_info(name, dims, *ty).unwrap();
    }
    writer.pad_to_alignment().unwrap();
    for (tensor_index, (_, _, _, payload)) in tensors.iter().enumerate() {
        writer.stream_tensor_payload(tensor_index, payload).unwrap();
    }
    writer.finalize().unwrap();
    writer.into_inner().sync_all().unwrap();
}

impl Fixture {
    fn new(ty: GgmlType, source_kind: SourceKind) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let members: Vec<_> = (1..=4)
            .map(|i| directory.path().join(format!("model-{i:05}-of-00004.gguf")))
            .collect();
        let (a_bytes, mut original) = raw(RAW_A, 13);
        let (b_bytes, b_evidence) = raw(RAW_B, 69);
        original.extend(b_evidence);
        let (table_bytes, tables) = table(ty, source_kind);
        let marker = &tables[0].encoding;
        member(&members[0], 0, &[], marker);
        member(
            &members[1],
            1,
            &[
                ("probe.weight", &[3], GgmlType::F32, &[0; 12]),
                (RAW_A, &[32, 1, 2], GgmlType::MXFP4, &a_bytes),
            ],
            marker,
        );
        member(
            &members[2],
            2,
            &[(RAW_B, &[32, 1, 2], GgmlType::MXFP4, &b_bytes)],
            marker,
        );
        member(
            &members[3],
            3,
            &[(ENGRAM, &[256, 4], ty, &table_bytes)],
            marker,
        );
        Self {
            directory,
            members,
            original,
            tables,
        }
    }
    fn output(&self) -> PathBuf {
        self.directory.path().join("conversion")
    }
    fn prepare(&self) -> Result<(PreparedTensorConversionReceipt, Vec<SealedConversionOutput>)> {
        prepare_split_raw_mxfp4_receipt(
            &self.output(),
            &self.members[0],
            &self.original,
            &self.tables,
            SELECTOR,
            None,
        )
    }
    fn receipt(&self) -> (SplitStoredEvidenceReceipt, Vec<SealedConversionOutput>) {
        let (prepared, seals) = self.prepare().unwrap();
        let path = self.directory.path().join("conversion.tensor-receipt.json");
        stage_tensor_conversion_receipt(prepared, &path).unwrap();
        (
            serde_json::from_slice(&fs::read(path).unwrap()).unwrap(),
            seals,
        )
    }
    fn verify_snapshot(&self, snapshot: &SplitSnapshot) {
        verify_raw_evidence(
            &snapshot.gguf,
            &self.original,
            &self.tables,
            SELECTOR,
            true,
            |name| snapshot.destination(name),
        )
        .unwrap();
    }
}

#[test]
fn split_receipt_binds_metadata_only_and_member_local_destinations() {
    let fixture = Fixture::new(GgmlType::MXFP8, SourceKind::ScaledFp8);
    let native = GgufFile::open(&fixture.members[0]).unwrap();
    let (receipt, seals) = fixture.receipt();
    assert_eq!(receipt.kind, KIND);
    assert_eq!(receipt.scope, SCOPE);
    assert_eq!(receipt.schema_version, 1);
    assert!(matches!(
        receipt.source_identity,
        RawMxfp4SourceIdentity::UnverifiedLocal
    ));
    for (index, shard) in receipt.shards.iter().enumerate() {
        let bytes = fs::read(&fixture.members[index]).unwrap();
        assert_eq!(
            shard.name,
            fixture.members[index]
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
        );
        assert_eq!(shard.bytes, bytes.len() as u64);
        assert_eq!(shard.sha256, hash(&bytes));
        assert_eq!(seals[index].sha256(), shard.sha256);
        assert_eq!(seals[index].size(), shard.bytes);
    }
    assert_eq!(receipt.shards.len(), 4);
    assert_eq!(receipt.experts.len(), 4);
    assert_eq!(receipt.engram.len(), 2);
    assert_ne!(
        native.shard_info(0).unwrap().tensor_data_offset,
        native.shard_info(1).unwrap().tensor_data_offset
    );
    for expert in &receipt.experts {
        let info = native.tensor_info(&expert.original.tensor_name).unwrap();
        let destination = &expert.destination;
        let member = native.shard_info(destination.member_index).unwrap();
        assert_eq!(destination.member_index, info.shard_index);
        assert_eq!(
            destination.member_name,
            receipt.shards[info.shard_index].name
        );
        assert_eq!(destination.tensor_offset, info.offset);
        assert_eq!(
            destination.absolute_payload_offset,
            member.tensor_data_offset + info.offset + expert.original.expert_index as u64 * 17
        );
        assert_ne!(
            destination.absolute_payload_offset,
            native.shard_info(0).unwrap().tensor_data_offset
                + info.offset
                + expert.original.expert_index as u64 * 17
        );
    }
    assert_eq!(receipt.experts[0].destination.tensor_offset, 32);
    assert_eq!(receipt.experts[2].destination.tensor_offset, 0);
    for (index, table) in receipt.engram.iter().enumerate() {
        assert_eq!(table.destination.member_index, 3);
        assert_eq!(
            table.destination.absolute_payload_offset,
            native.shard_info(3).unwrap().tensor_data_offset + index as u64 * 2 * 264
        );
    }
    let mut encoded = serde_json::to_value(&receipt).unwrap();
    encoded["experts"][0]["original"]["source_payload"]["authenticated"] = true.into();
    assert!(serde_json::from_value::<SplitStoredEvidenceReceipt>(encoded).is_err());
}

#[test]
fn split_receipt_accepts_real_reduced_engram_encodings_and_observed_source_forms() {
    for ty in [GgmlType::Q8_0, GgmlType::Q6_K, GgmlType::Q5_K] {
        for source_kind in [SourceKind::F32, SourceKind::F16, SourceKind::ScaledFp8] {
            let fixture = Fixture::new(ty, source_kind);
            let (receipt, _) = fixture.receipt();
            for (index, table) in receipt.engram.iter().enumerate() {
                assert_eq!(table.original.encoding, ty.name());
                assert_eq!(table.original.output_payload_bytes, 2 * ty.row_size(256));
                assert_eq!(
                    table.original.source_payload.sha256,
                    fixture.tables[index].source_payload.sha256
                );
                assert_eq!(
                    table.original.source_scales.as_ref().map(|s| &s.sha256),
                    fixture.tables[index]
                        .source_scales
                        .as_ref()
                        .map(|s| &s.sha256)
                );
            }
        }
    }
}

#[test]
fn corrupt_nonfirst_payload_cannot_replace_stored_evidence() {
    for (name, member_index) in [(RAW_B, 2), (ENGRAM, 3)] {
        let fixture = Fixture::new(GgmlType::MXFP8, SourceKind::ScaledFp8);
        let prior = fixture
            .directory
            .path()
            .join("conversion.tensor-receipt.json");
        fs::write(&prior, b"prior evidence").unwrap();
        let native = GgufFile::open(&fixture.members[0]).unwrap();
        let offset = native.shard_info(member_index).unwrap().tensor_data_offset
            + native.tensor_info(name).unwrap().offset
            + 1;
        let file = OpenOptions::new()
            .write(true)
            .open(&fixture.members[member_index])
            .unwrap();
        file.write_all_at(&[0xfe], offset).unwrap();
        assert!(fixture.prepare().is_err());
        assert_eq!(fs::read(&prior).unwrap(), b"prior evidence");
    }
}

#[test]
fn split_receipt_checks_original_byte_planes_not_only_output_digest() {
    for corrupt_scales in [false, true] {
        let mut fixture = Fixture::new(GgmlType::MXFP8, SourceKind::ScaledFp8);
        if corrupt_scales {
            fixture.original[0].source_scales.sha256 = "0".repeat(64);
        } else {
            fixture.original[0].source_payload.sha256 = "0".repeat(64);
        }
        assert!(fixture.prepare().is_err());
        let mut fixture = Fixture::new(GgmlType::MXFP8, SourceKind::ScaledFp8);
        if corrupt_scales {
            fixture.tables[0].source_scales.as_mut().unwrap().sha256 = "0".repeat(64);
        } else {
            fixture.tables[0].source_payload.sha256 = "0".repeat(64);
        }
        assert!(fixture.prepare().is_err());
    }
}

#[test]
fn split_receipt_refuses_incomplete_or_malformed_coverage() {
    for case in 0..12 {
        let mut fixture = Fixture::new(GgmlType::MXFP8, SourceKind::ScaledFp8);
        match case {
            0 => {
                fixture.original.pop();
            }
            1 => fixture.original.retain(|e| e.tensor_name != RAW_B),
            2 => fixture.original[1].expert_index = 0,
            3 => {
                fixture.tables.pop();
            }
            4 => fixture.tables.clear(),
            5 => fixture.tables[1].row_offset = 1,
            6 => fixture.tables[0].source_scales.as_mut().unwrap().byte_len -= 1,
            7 => fixture.tables[0].encoding = "q8_0".into(),
            8 => fixture.tables[0].output_payload_bytes -= 1,
            9 => fixture.original[0].element_offset = usize::MAX,
            10 => fixture.original[0].source_payload.absolute_byte_offset = u64::MAX,
            11 => fixture.original[0].source_payload.sha256.clear(),
            _ => unreachable!(),
        }
        assert!(fixture.prepare().is_err(), "coverage case {case}");
    }
    let fixture = Fixture::new(GgmlType::Q8_0, SourceKind::F32);
    assert!(prepare_split_raw_mxfp4_receipt(
        &fixture.output(),
        &fixture.members[0],
        &fixture.original,
        &fixture.tables,
        "other-profile",
        None
    )
    .is_err());
}

#[test]
fn native_complete_set_refuses_wrong_order_missing_extra_and_truncated_members() {
    for case in 0..5 {
        let fixture = Fixture::new(GgmlType::MXFP8, SourceKind::ScaledFp8);
        match case {
            0 => {
                fs::remove_file(&fixture.members[2]).unwrap();
            }
            1 => {
                let temporary = fixture.directory.path().join("swap");
                fs::rename(&fixture.members[1], &temporary).unwrap();
                fs::rename(&fixture.members[2], &fixture.members[1]).unwrap();
                fs::rename(&temporary, &fixture.members[2]).unwrap();
            }
            2 => {
                fs::copy(
                    &fixture.members[2],
                    fixture.directory.path().join("model-00005-of-00005.gguf"),
                )
                .unwrap();
            }
            3 => {
                OpenOptions::new()
                    .write(true)
                    .open(&fixture.members[2])
                    .unwrap()
                    .set_len(48)
                    .unwrap();
            }
            4 => {
                let path = &fixture.members[2];
                let bytes = fs::read(path).unwrap();
                fs::remove_file(path).unwrap();
                let target = fixture.directory.path().join("linked-member.gguf");
                fs::write(&target, bytes).unwrap();
                std::os::unix::fs::symlink(&target, path).unwrap();
            }
            _ => unreachable!(),
        }
        assert!(fixture.prepare().is_err(), "member case {case}");
    }
    let fixture = Fixture::new(GgmlType::MXFP8, SourceKind::ScaledFp8);
    assert!(prepare_split_raw_mxfp4_receipt(
        &fixture.output(),
        &fixture.members[1],
        &fixture.original,
        &fixture.tables,
        SELECTOR,
        None
    )
    .is_err());
}

#[test]
fn retained_member_mutation_and_same_byte_path_replacement_refuse_sealing() {
    for case in 0..4 {
        let fixture = Fixture::new(GgmlType::MXFP8, SourceKind::ScaledFp8);
        let snapshot = SplitSnapshot::open(&fixture.members[0]).unwrap();
        fixture.verify_snapshot(&snapshot);
        match case {
            0 => {
                let replacement = fixture.directory.path().join("replacement");
                fs::write(&replacement, fs::read(&fixture.members[2]).unwrap()).unwrap();
                fs::rename(replacement, &fixture.members[2]).unwrap();
            }
            1 => {
                OpenOptions::new()
                    .write(true)
                    .open(&fixture.members[2])
                    .unwrap()
                    .set_len(48)
                    .unwrap();
            }
            2 => {
                let file = OpenOptions::new()
                    .write(true)
                    .open(&fixture.members[0])
                    .unwrap();
                file.write_all_at(b"X", 24).unwrap();
            }
            3 => {
                let temporary = fixture.directory.path().join("swap");
                fs::rename(&fixture.members[1], &temporary).unwrap();
                fs::rename(&fixture.members[2], &fixture.members[1]).unwrap();
                fs::rename(&temporary, &fixture.members[2]).unwrap();
            }
            _ => unreachable!(),
        }
        assert!(snapshot.seal().is_err(), "mutation case {case}");
    }
}

#[test]
fn mutation_after_an_earlier_member_seal_is_detected_before_return() {
    let fixture = Fixture::new(GgmlType::MXFP8, SourceKind::ScaledFp8);
    let snapshot = SplitSnapshot::open(&fixture.members[0]).unwrap();
    fixture.verify_snapshot(&snapshot);
    let seals = snapshot.seal().unwrap();
    let file = OpenOptions::new()
        .write(true)
        .open(&fixture.members[0])
        .unwrap();
    file.write_all_at(b"X", 24).unwrap();
    assert!(snapshot.verify_seals(&seals).is_err());
}

#[test]
fn legacy_raw_and_engram_receipt_schema_and_file_seal_remain_unchanged() {
    for engram in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let artifact = directory.path().join("single.gguf");
        let (raw_bytes, original) = raw(RAW_A, 13);
        let (table_bytes, tables) = table(GgmlType::Q8_0, SourceKind::F32);
        let mut writer = GgufWriter::new(File::create(&artifact).unwrap());
        writer
            .write_header(if engram { 2 } else { 1 }, if engram { 2 } else { 0 })
            .unwrap();
        if engram {
            writer
                .write_metadata_kv(
                    "deepseek41.engram.encoding",
                    &MetaValue::String("q8_0".into()),
                )
                .unwrap();
            writer
                .write_metadata_kv(
                    "hf2q.quantization.profile",
                    &MetaValue::String(SELECTOR.into()),
                )
                .unwrap();
        }
        writer
            .reserve_tensor_info(RAW_A, &[32, 1, 2], GgmlType::MXFP4)
            .unwrap();
        if engram {
            writer
                .reserve_tensor_info(ENGRAM, &[256, 4], GgmlType::Q8_0)
                .unwrap();
        }
        writer.pad_to_alignment().unwrap();
        writer.stream_tensor_payload(0, &raw_bytes).unwrap();
        if engram {
            writer.stream_tensor_payload(1, &table_bytes).unwrap();
        }
        writer.finalize().unwrap();
        drop(writer);
        let file = File::open(&artifact).unwrap();
        let (prepared, seal) = prepare_raw_mxfp4_receipt(
            &artifact,
            &file,
            &original,
            if engram { &tables } else { &[] },
            SELECTOR,
            None,
        )
        .unwrap();
        let proof = promote_tensor_conversion_receipt(prepared, false).unwrap();
        let bytes = fs::read(&artifact).unwrap();
        let receipt: RawMxfp4ConversionReceipt =
            serde_json::from_slice(&fs::read(proof).unwrap()).unwrap();
        assert_eq!(receipt.schema_version, if engram { 2 } else { 1 });
        assert_eq!(
            receipt.scope,
            if engram {
                ENGRAM_SCOPE
            } else {
                RAW_MXFP4_SCOPE
            }
        );
        assert_eq!(receipt.output_sha256, hash(&bytes));
        assert_eq!(receipt.output_bytes, bytes.len() as u64);
        assert_eq!(seal.sha256(), receipt.output_sha256);
        assert_eq!(
            receipt
                .experts
                .iter()
                .map(|e| e.original.clone())
                .collect::<Vec<_>>(),
            original
        );
        assert_eq!(
            receipt.quant_selector.as_deref(),
            engram.then_some(SELECTOR)
        );
        if engram {
            assert_eq!(
                receipt
                    .engram
                    .iter()
                    .map(|e| e.original.clone())
                    .collect::<Vec<_>>(),
                tables
            );
        }
    }
}

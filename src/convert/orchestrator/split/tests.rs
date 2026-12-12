use super::*;
use crate::convert::quant_selector::EngramEncoding;
use mlx_native::gguf::GgufFile;
use std::io::{Read, SeekFrom};

fn hparams() -> HParams {
    HParams {
        n_expert: 2,
        n_head: 2,
        n_head_kv: 1,
        n_layer: 2,
        n_mtp_layers: 0,
    }
}
fn entry(name: &str, shape: &[usize], dtype: SourceDtype) -> PlanEntry {
    PlanEntry {
        name: name.into(),
        shape: shape.into(),
        source_dtype: dtype,
        layer_index: None,
    }
}
fn floats(count: usize) -> ConvertOrchestrator {
    let mut orchestrator =
        ConvertOrchestrator::new(GgufFtype::AllF32, ArchName::Deepseek41, hparams());
    orchestrator.add_metadata(
        "general.architecture".into(),
        MetaValue::String("deepseek41".into()),
    );
    orchestrator
        .plan_tensors(
            (0..count)
                .map(|i| entry(&format!("x{i}"), &[3, 1], SourceDtype::F32))
                .collect(),
        )
        .unwrap();
    orchestrator
}
fn payload(gguf: &GgufFile, directory: &Path, members: &[SplitMemberPlan], name: &str) -> Vec<u8> {
    let tensor = gguf.tensor_info(name).unwrap();
    let shard = gguf.shard_info(tensor.shard_index).unwrap();
    let mut file = File::open(directory.join(members[tensor.shard_index].name())).unwrap();
    file.seek(SeekFrom::Start(shard.tensor_data_offset + tensor.offset))
        .unwrap();
    let mut bytes = vec![0; tensor.byte_len];
    file.read_exact(&mut bytes).unwrap();
    bytes
}
fn exact_lengths(directory: &Path, members: &[SplitMemberPlan]) {
    for member in members {
        assert_eq!(
            std::fs::metadata(directory.join(member.name()))
                .unwrap()
                .len(),
            member.expected_bytes()
        );
    }
}

#[test]
fn greedy_complete_set_uses_metadata_only_first_and_exact_inclusive_boundary() {
    let all = floats(5)
        .prepare_split_write("model", MAX_NON_ENGRAM_BYTES)
        .unwrap();
    assert_eq!(all.members()[1].tensor_indices(), &[0, 1, 2, 3, 4]);
    // Derive a complete two-tensor member's real serialized boundary. The
    // metadata-only member is smaller; a third tensor cannot fit this cap.
    let two = floats(2)
        .prepare_split_write("model", MAX_NON_ENGRAM_BYTES)
        .unwrap();
    let cap = two.members()[1].expected_bytes();
    let prepared = floats(5).prepare_split_write("model", cap).unwrap();
    assert!(prepared.members()[0].tensor_indices().is_empty());
    assert_eq!(prepared.members()[1].tensor_indices(), &[0, 1]);
    assert_eq!(prepared.members()[2].tensor_indices(), &[2, 3]);
    assert_eq!(prepared.members()[3].tensor_indices(), &[4]);
    assert_eq!(prepared.members()[1].expected_bytes(), cap);
    let members = prepared.members().to_vec();
    let total = prepared.total_output_bytes();
    let dir = tempfile::tempdir().unwrap();
    let mut writer = prepared.begin_write(dir.path()).unwrap();
    for i in 0..5 {
        writer.stream_tensor(i, &[i as f32, 0.5, -2.0]).unwrap();
    }
    writer.finalize().unwrap();
    exact_lengths(dir.path(), &members);
    assert_eq!(
        members
            .iter()
            .map(SplitMemberPlan::expected_bytes)
            .sum::<u64>(),
        total
    );
    let gguf = GgufFile::open(&dir.path().join(members[0].name())).unwrap();
    assert_eq!(gguf.shard_count(), 4);
    assert_eq!(gguf.tensor_count(), 5);
    assert!(matches!(
        gguf.metadata("split.tensors.count"),
        Some(mlx_native::gguf::MetadataValue::Int32(5))
    ));
    assert_eq!(
        gguf.metadata_string("general.architecture"),
        Some("deepseek41")
    );
    for i in 0..5 {
        let bytes: Vec<_> = [i as f32, 0.5, -2.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            payload(&gguf, dir.path(), &members, &format!("x{i}")),
            bytes
        );
    }
    // Payload headers carry exactly the three native split keys, not tokenizer
    // or architecture copies. The full authoritative header is only shard0.
    for member in &members {
        let bytes = std::fs::read(dir.path().join(member.name())).unwrap();
        assert_eq!(
            u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            member.tensor_indices().len() as u64
        );
        assert_eq!(
            u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            if member.ordinal() == 0 { 4 } else { 3 }
        );
    }
    // Losing even the final member makes the logical set unloadable.
    std::fs::remove_file(dir.path().join(members.last().unwrap().name())).unwrap();
    assert!(GgufFile::open(&dir.path().join(members[0].name())).is_err());
}

#[test]
fn preflight_rejects_payload_only_cap_and_arithmetic_overflow_without_output() {
    let dir = tempfile::tempdir().unwrap();
    // Metadata fits; tensor bytes fit; their complete aligned member does not.
    let first = floats(1)
        .prepare_split_write("model", MAX_NON_ENGRAM_BYTES)
        .unwrap();
    let cap = first.members()[1].expected_bytes() - 1;
    assert!(matches!(
        floats(1).prepare_split_write("model", cap),
        Err(OrchestratorError::SplitPlan(
            SplitPlanError::TensorTooLarge { .. }
        ))
    ));
    let mut overflowing = floats(0);
    assert!(matches!(
        overflowing.plan_tensors(vec![entry("overflow", &[usize::MAX, 2], SourceDtype::F32)]),
        Err(OrchestratorError::SplitPlan(SplitPlanError::SizeOverflow))
    ));
    let mut payload_overflow = floats(0);
    payload_overflow
        .plan_tensors(vec![entry("overflow", &[usize::MAX / 2], SourceDtype::F32)])
        .unwrap();
    assert!(matches!(
        payload_overflow.prepare_split_write("model", MAX_NON_ENGRAM_BYTES),
        Err(OrchestratorError::SplitPlan(SplitPlanError::SizeOverflow))
    ));
    assert!(matches!(
        floats(1).prepare_split_write("model", MAX_NON_ENGRAM_BYTES + 1),
        Err(OrchestratorError::SplitPlan(
            SplitPlanError::InvalidLimit { .. }
        ))
    ));
    assert!(matches!(
        floats(1).prepare_split_write("../escape", MAX_NON_ENGRAM_BYTES),
        Err(OrchestratorError::SplitPlan(SplitPlanError::InvalidStem))
    ));
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

#[test]
fn conflicting_split_or_alignment_or_engram_metadata_refuses_preflight() {
    for (key, value) in [
        ("split.no", MetaValue::U16(0)),
        ("general.alignment", MetaValue::U32(64)),
        ("general.architecture", MetaValue::String("other".into())),
    ] {
        let mut orchestrator = floats(1);
        orchestrator.add_metadata(key.into(), value);
        assert!(matches!(
            orchestrator.prepare_split_write("model", MAX_NON_ENGRAM_BYTES),
            Err(OrchestratorError::SplitPlan(
                SplitPlanError::InvalidMetadata { .. }
            ))
        ));
    }
    let mut large_header = floats(0);
    large_header.add_metadata(
        "tokenizer.ggml.tokens".into(),
        MetaValue::ArrayString(vec!["large token".repeat(100)]),
    );
    assert!(matches!(
        large_header.prepare_split_write("model", 512),
        Err(OrchestratorError::SplitPlan(
            SplitPlanError::MetadataTooLarge { .. }
        ))
    ));
}

#[test]
fn chunk_order_and_coverage_errors_remain_fail_closed_across_members() {
    let prepared = floats(2)
        .prepare_split_write("model", MAX_NON_ENGRAM_BYTES)
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let mut writer = prepared.begin_write(dir.path()).unwrap();
    assert!(writer.begin_tensor_chunks(1).is_err());
    writer.begin_tensor_chunks(0).unwrap();
    assert!(writer.stream_tensor_chunk(1, &[1.0; 3]).is_err());
    assert!(writer.stream_tensor_chunk(0, &[1.0; 2]).is_err());
    assert!(writer.stream_tensor_chunk(0, &[]).is_err());
    assert!(writer.finish_tensor_chunks(0).is_err());
    writer.stream_tensor_chunk(0, &[1.0; 3]).unwrap();
    assert!(writer.stream_tensor_chunk(0, &[1.0; 3]).is_err());
    writer.finish_tensor_chunks(0).unwrap();
    assert!(writer.stream_tensor(0, &[1.0; 3]).is_err());
    assert!(writer.finalize().is_err());
}

#[test]
fn legacy_single_container_bytes_and_evidence_are_unchanged() {
    let mut orchestrator = ConvertOrchestrator::new(GgufFtype::AllF32, ArchName::Llama3, hparams());
    orchestrator
        .plan_tensors(vec![entry("x", &[1], SourceDtype::F32)])
        .unwrap();
    let mut bytes = std::io::Cursor::new(Vec::new());
    let mut writer = orchestrator.begin_write_with_evidence(&mut bytes).unwrap();
    writer.stream_tensor(0, &[1.0]).unwrap();
    let evidence = writer.finalize_with_evidence().unwrap();
    // Frozen v3 bytes: one F32 tensor at offset zero, header/data padded to32.
    let mut expected = hex::decode(concat!(
        "47475546",
        "03000000",
        "0100000000000000",
        "0000000000000000",
        "0100000000000000",
        "78",
        "01000000",
        "0100000000000000",
        "00000000",
        "0000000000000000"
    ))
    .unwrap();
    expected.resize(64, 0);
    expected.extend_from_slice(&1.0f32.to_le_bytes());
    expected.resize(96, 0);
    assert_eq!(bytes.into_inner(), expected);
    assert_eq!(evidence[0].relative_payload_offset, 0);
    assert_eq!(evidence[0].payload_bytes, 4);
    assert_eq!(
        evidence[0].payload_sha256,
        hex::encode(Sha256::digest(1.0f32.to_le_bytes()))
    );
}

fn original_source(
    directory: &Path,
    width: usize,
    rows: usize,
    raw: bool,
) -> crate::convert::source_reader::HfModelSource {
    use safetensors::tensor::{Dtype, TensorView};
    use serde_json::json;
    let mut config: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/deepseek41/config.json"
    ))
    .unwrap();
    for (key, value) in [
        ("hidden_size", json!(32)),
        ("vocab_size", json!(8)),
        ("num_hidden_layers", json!(2)),
        ("num_attention_heads", json!(2)),
        ("head_dim", json!(32)),
        ("moe_intermediate_size", json!(32)),
        ("n_routed_experts", json!(2)),
        ("num_experts_per_tok", json!(1)),
        ("compress_ratios", json!([0, 1, 0, 0, 0])),
        ("kv_source_layer_ids", json!([1])),
        ("index_source_layer_ids", json!([1])),
        ("candidate_source_layer_id", json!(1)),
        ("engram_layer_ids", json!([1])),
        ("engram_num_embeddings", json!([rows])),
        ("engram_max_ngram_size", json!(2)),
        ("engram_vocab_size", json!(rows)),
        ("engram_n_heads", json!(1)),
        ("engram_head_dim", json!(width)),
        ("engram_compressed_vocab_size", json!(rows * 2)),
    ] {
        config["text_config"][key] = value;
    }
    let tensors = [
        (
            "layers.1.engram.embed.weight",
            Dtype::F8_E4M3,
            vec![rows, width],
            vec![0x38; rows * width],
        ),
        (
            "layers.1.engram.embed.scale",
            Dtype::F8_E8M0,
            vec![rows, width / 32],
            (0..rows * width / 32)
                .map(|i| if raw { [0, 127, 254][i % 3] } else { 127 })
                .collect(),
        ),
        (
            "layers.1.ffn.experts.0.w1.weight",
            Dtype::I8,
            vec![2, 16],
            vec![0x21; 32],
        ),
        (
            "layers.1.ffn.experts.0.w1.scale",
            Dtype::U8,
            vec![2, 1],
            vec![127; 2],
        ),
        (
            "layers.1.ffn.experts.1.w1.weight",
            Dtype::I8,
            vec![2, 16],
            vec![0x43; 32],
        ),
        (
            "layers.1.ffn.experts.1.w1.scale",
            Dtype::U8,
            vec![2, 1],
            vec![127; 2],
        ),
    ];
    let views: Vec<_> = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            (
                *name,
                TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();
    std::fs::write(
        directory.join("model.safetensors"),
        safetensors::tensor::serialize(views.iter().map(|(name, view)| (*name, view)), None)
            .unwrap(),
    )
    .unwrap();
    std::fs::write(
        directory.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    crate::convert::source_reader::HfModelSource::open_with_experiments(directory, true).unwrap()
}

fn source_plan(encoding: EngramEncoding, rows: usize) -> ConvertOrchestrator {
    let mut orchestrator =
        ConvertOrchestrator::new(GgufFtype::MostlyMXFP4_MOE, ArchName::Deepseek41, hparams())
            .with_engram_encoding(encoding);
    orchestrator.add_metadata(
        "general.architecture".into(),
        MetaValue::String("deepseek41".into()),
    );
    // Engram occurs before ordinary/expert payloads but owns the FINAL member.
    // This forces routing back to a normal member after finishing Engram.
    orchestrator
        .plan_tensors(vec![
            entry("before", &[1], SourceDtype::F32),
            entry(
                "per_layer_token_embd.weight",
                &[256, rows],
                SourceDtype::Fp8E4M3,
            ),
            entry(
                "blk.1.ffn_gate_exps.weight",
                &[32, 2, 2],
                SourceDtype::Mxfp4E2M1,
            ),
            entry("after", &[1], SourceDtype::F32),
        ])
        .unwrap();
    orchestrator
}

#[test]
fn raw_engram_native_type43_has_264_byte_rows_final_member_and_unchanged_source_evidence() {
    original_round_trip(EngramEncoding::Mxfp8, 521);
}
#[test]
fn reduced_engram_and_original_mxfp4_keep_single_writer_evidence_and_bytes() {
    for encoding in [
        EngramEncoding::Q8_0,
        EngramEncoding::Q6_K,
        EngramEncoding::Q5_K,
    ] {
        original_round_trip(encoding, 5);
    }
}
fn original_round_trip(encoding: EngramEncoding, rows: usize) {
    let source_dir = tempfile::tempdir().unwrap();
    let source = original_source(
        source_dir.path(),
        256,
        rows,
        encoding == EngramEncoding::Mxfp8,
    );
    let prepared = source_plan(encoding, rows)
        .prepare_split_write("model", 1024)
        .unwrap();
    let members = prepared.members().to_vec();
    let engram = members.last().unwrap();
    assert!(engram.is_engram());
    assert_eq!(engram.tensor_indices(), &[1]);
    assert!(engram.expected_bytes() > 1024); // only Engram is cap-exempt
    assert_eq!(members[1].tensor_indices(), &[0, 2, 3]);
    let directory = tempfile::tempdir().unwrap();
    let mut split = prepared.begin_write(directory.path()).unwrap();
    let single_file = tempfile::NamedTempFile::new().unwrap();
    let mut single = source_plan(encoding, rows)
        .begin_write(File::create(single_file.path()).unwrap())
        .unwrap();
    for writer in [&mut split, &mut single] {
        writer.stream_tensor(0, &[1.0]).unwrap();
        writer.begin_engram_chunks(1).unwrap();
    }
    let table_name = "layers.1.engram.embed.weight";
    let split_table = split
        .stream_engram_table(1, table_name, source.raw_source_tensor(table_name).unwrap())
        .unwrap();
    let single_table = single
        .stream_engram_table(1, table_name, source.raw_source_tensor(table_name).unwrap())
        .unwrap();
    assert_eq!(split_table, single_table);
    let split_stats = split.finish_tensor_chunks(1).unwrap();
    assert_eq!(split_stats, single.finish_tensor_chunks(1).unwrap());
    assert!(split_stats.max_chunk_elements <= 4096 * 32);
    assert_eq!(split_stats.max_f16_roundtrip_f32_bytes, 0);
    if encoding == EngramEncoding::Mxfp8 {
        assert_eq!(split_stats.max_input_f32_bytes, 0);
        assert_eq!(split_stats.chunk_count, 2);
    }
    split.begin_mxfp4_chunks(2).unwrap();
    single.begin_mxfp4_chunks(2).unwrap();
    for expert in 0..2 {
        let name = format!("layers.1.ffn.experts.{expert}.w1.weight");
        let a = split
            .stream_mxfp4_expert(2, &name, source.raw_source_tensor(&name).unwrap())
            .unwrap();
        let b = single
            .stream_mxfp4_expert(2, &name, source.raw_source_tensor(&name).unwrap())
            .unwrap();
        assert_eq!(a, b);
    }
    assert_eq!(
        split.finish_tensor_chunks(2).unwrap(),
        single.finish_tensor_chunks(2).unwrap()
    );
    split.stream_tensor(3, &[-2.0]).unwrap();
    single.stream_tensor(3, &[-2.0]).unwrap();
    split.finalize().unwrap();
    single.finalize().unwrap();
    exact_lengths(directory.path(), &members);
    let gguf = GgufFile::open(&directory.path().join(members[0].name())).unwrap();
    let ordinary = GgufFile::open(single_file.path()).unwrap();
    assert_eq!(gguf.tensor_count(), 4);
    let table = gguf.tensor_info("per_layer_token_embd.weight").unwrap();
    assert_eq!(table.shard_index, members.len() - 1);
    assert_eq!(table.shape, [rows, 256]);
    let expected_row_bytes =
        256 / encoding.ggml_type().block_size() * encoding.ggml_type().type_size();
    assert_eq!(table.byte_len, rows * expected_row_bytes);
    if encoding == EngramEncoding::Mxfp8 {
        assert_eq!(expected_row_bytes, 264);
        assert_eq!(split_table.wire_type, 43);
    }
    let table_bytes = payload(
        &gguf,
        directory.path(),
        &members,
        "per_layer_token_embd.weight",
    );
    assert_eq!(
        hex::encode(Sha256::digest(&table_bytes)),
        split_table.output_payload_sha256
    );
    for name in [
        "before",
        "per_layer_token_embd.weight",
        "blk.1.ffn_gate_exps.weight",
        "after",
    ] {
        let info = ordinary.tensor_info(name).unwrap();
        let mut file = File::open(single_file.path()).unwrap();
        file.seek(SeekFrom::Start(ordinary.tensor_data_offset() + info.offset))
            .unwrap();
        let mut expected = vec![0; info.byte_len];
        file.read_exact(&mut expected).unwrap();
        assert_eq!(payload(&gguf, directory.path(), &members, name), expected);
    }
    if encoding == EngramEncoding::Mxfp8 {
        for (i, block) in table_bytes.chunks_exact(33).enumerate() {
            assert_eq!(block[0], [0, 127, 254][i % 3]);
            assert_eq!(&block[1..], &[0x38; 32]);
        }
    }
    let shard = gguf.shard_info(table.shard_index).unwrap();
    assert_eq!(
        shard.file_len,
        (shard.tensor_data_offset + table.byte_len as u64 + 31) & !31
    );
}

#[test]
fn engram_only_set_has_just_authoritative_header_and_final_table_member() {
    let source_directory = tempfile::tempdir().unwrap();
    let source = original_source(source_directory.path(), 256, 3, true);
    let mut orchestrator =
        ConvertOrchestrator::new(GgufFtype::MostlyMXFP4_MOE, ArchName::Deepseek41, hparams())
            .with_engram_encoding(EngramEncoding::Mxfp8);
    orchestrator.add_metadata(
        "general.architecture".into(),
        MetaValue::String("deepseek41".into()),
    );
    orchestrator
        .plan_tensors(vec![entry(
            "per_layer_token_embd.weight",
            &[256, 3],
            SourceDtype::Fp8E4M3,
        )])
        .unwrap();
    let prepared = orchestrator.prepare_split_write("model", 512).unwrap();
    let members = prepared.members().to_vec();
    assert_eq!(members.len(), 2);
    assert!(members[0].tensor_indices().is_empty());
    assert_eq!(members[1].tensor_indices(), &[0]);
    assert!(members[1].is_engram());
    let directory = tempfile::tempdir().unwrap();
    let mut writer = prepared.begin_write(directory.path()).unwrap();
    writer.begin_engram_chunks(0).unwrap();
    let name = "layers.1.engram.embed.weight";
    writer
        .stream_engram_table(0, name, source.raw_source_tensor(name).unwrap())
        .unwrap();
    writer.finish_tensor_chunks(0).unwrap();
    writer.finalize().unwrap();
    exact_lengths(directory.path(), &members);
    let native = GgufFile::open(&directory.path().join(members[0].name())).unwrap();
    assert_eq!(
        native
            .tensor_info("per_layer_token_embd.weight")
            .unwrap()
            .byte_len,
        3 * 264
    );
}

#[test]
fn empty_split_set_is_a_native_metadata_only_member() {
    let prepared = floats(0)
        .prepare_split_write("model", MAX_NON_ENGRAM_BYTES)
        .unwrap();
    let members = prepared.members().to_vec();
    let directory = tempfile::tempdir().unwrap();
    prepared
        .begin_write(directory.path())
        .unwrap()
        .finalize()
        .unwrap();
    exact_lengths(directory.path(), &members);
    let native = GgufFile::open(&directory.path().join(members[0].name())).unwrap();
    assert_eq!(native.tensor_count(), 0);
    assert_eq!(
        native.metadata_string("general.architecture"),
        Some("deepseek41")
    );
}

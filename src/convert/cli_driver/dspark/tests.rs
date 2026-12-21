//! Owned conversion proofs. No external artifact is treated as an owned output.
use super::*;
use crate::backends::gguf::writer::GgufWriter;
use crate::core::split_artifact::{resolve_split_bundle, ResolvedSplitBundle, SplitCompanionRole};
use crate::inference::models::deepseek4::dspark::{
    load_converted_b3, DsparkStorage, TokenMapIdentity,
};
use crate::quantize::ggml_quants::quantizer::Quantizer;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;

#[derive(Clone)]
struct Record {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    pattern: Vec<u8>,
}
impl Record {
    fn bytes(&self) -> usize {
        self.shape.iter().product::<usize>()
            * match self.dtype {
                "F32" => 4,
                "BF16" => 2,
                _ => 1,
            }
    }
}
fn record(name: impl Into<String>, dtype: &'static str, shape: Vec<usize>) -> Record {
    let pattern = match dtype {
        "F32" => 70001.0_f32.to_le_bytes().to_vec(),
        "BF16" => half::bf16::from_f32(2.0_f32.powi(-40))
            .to_le_bytes()
            .to_vec(),
        "F8_E4M3" => vec![0x38],
        "I8" => vec![0x21],
        _ => vec![127],
    };
    Record {
        name: name.into(),
        dtype,
        shape,
        pattern,
    }
}

fn b3_config() -> Value {
    let mut v: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/deepseek41/config.json"
    ))
    .unwrap();
    let c = v["text_config"].as_object_mut().unwrap();
    for (key, value) in [
        ("hidden_size", json!(1024)),
        ("vocab_size", json!(64)),
        ("num_hidden_layers", json!(8)),
        ("moe_intermediate_size", json!(512)),
        ("num_attention_heads", json!(64)),
        ("num_key_value_heads", json!(1)),
        ("head_dim", json!(512)),
        ("qk_rope_head_dim", json!(64)),
        ("q_lora_rank", json!(128)),
        ("o_lora_rank", json!(64)),
        ("o_groups", json!(8)),
        ("max_position_embeddings", json!(16)),
        ("n_routed_experts", json!(16)),
        ("num_experts_per_tok", json!(6)),
        ("n_shared_experts", json!(1)),
        ("compress_ratios", json!([0, 0, 2, 2, 2, 1, 1, 1, 0, 0, 0])),
        ("kv_source_layer_ids", json!([2, 5])),
        ("index_source_layer_ids", json!([2, 4, 5, 6, 7])),
        ("candidate_source_layer_id", json!(5)),
        ("candidate_topk_blocks", json!(1)),
        ("candidate_block_size", json!(2)),
        ("compress_rope_theta", json!(40000)),
        ("engram_layer_ids", json!([1, 5])),
        ("engram_num_embeddings", json!([256, 256])),
        ("engram_max_ngram_size", json!(3)),
        ("engram_n_heads", json!(2)),
        ("engram_head_dim", json!(32)),
        ("engram_vocab_size", json!(17)),
        ("engram_compressed_vocab_size", json!(32)),
        ("engram_pad_token_id", json!(2)),
        ("dspark_n_routed_experts", json!(8)),
        ("dspark_num_experts_per_tok", json!(3)),
        ("dspark_markov_rank", json!(32)),
        ("dspark_block_size", json!(2)),
        ("dspark_noise_token_id", json!(0)),
        ("dspark_target_layer_ids", json!([5, 6, 7])),
        ("num_nextn_predict_layers", json!(3)),
    ] {
        c.insert(key.into(), value);
    }
    v["quantization_config"]["weight_block_size"] = json!([32, 32]);
    v
}

fn tokens() -> Vec<String> {
    (0..31)
        .flat_map(|i| [format!("t{i}"), format!("T{i}")])
        .chain(["t0T0".into(), "T0t0".into()])
        .collect()
}
fn write_tokenizer(dir: &Path) {
    let vocab: BTreeMap<_, _> = tokens()
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s, i))
        .collect();
    std::fs::write(dir.join("tokenizer.json"),serde_json::to_vec(&json!({
        "version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
        "pre_tokenizer":null,"post_processor":null,"decoder":null,
        "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,
        "end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":vocab,"merges":[["t0","T0"]]}
    })).unwrap()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"),serde_json::to_vec(&json!({
        "bos_token":"t0","eos_token":"T0","pad_token":"T0","add_bos_token":false,"add_eos_token":false
    })).unwrap()).unwrap();
}
fn token_identity() -> TokenMapIdentity {
    let digest = |v: Value| hex::encode(Sha256::digest(serde_json::to_vec(&v).unwrap()));
    TokenMapIdentity {
        tokens_sha256: digest(json!(tokens())),
        token_types_sha256: digest(json!(vec![1; 64])),
        merges_sha256: digest(json!(["t0 T0"])),
    }
}
fn add_tensor(records: &mut Vec<Record>, tensor: &arch::Tensor) {
    for name in &tensor.sources {
        if tensor.dtype == GgmlType::MXFP4 {
            let mut shape = tensor.shape[1..].to_vec();
            shape[1] /= 2;
            records.push(record(name, "I8", shape));
            records.push(record(
                name.replace(".weight", ".scale"),
                "U8",
                vec![tensor.shape[1], tensor.shape[2] / 32],
            ));
        } else if tensor.dtype == GgmlType::BF16 && !name.contains("markov_head") {
            records.push(record(name, "F8_E4M3", tensor.shape.clone()));
            records.push(record(
                name.replace(".weight", ".scale"),
                "F8_E8M0",
                vec![tensor.shape[0].div_ceil(32), tensor.shape[1].div_ceil(32)],
            ));
        } else {
            // F32 checkpoint hyperconnections/sinks; BF16 norms/router/confidence
            // are promoted exactly, rather than routed through F16.
            let dtype =
                if name.contains("hc_") || name.ends_with("attn_sink") || name.ends_with(".bias") {
                    "F32"
                } else {
                    "BF16"
                };
            records.push(record(name, dtype, tensor.shape.clone()));
        }
    }
}
fn b3_records() -> Vec<Record> {
    let c = arch::config(&b3_config()).unwrap();
    let mut records = Vec::new();
    for t in arch::tensors(&c) {
        add_tensor(&mut records, &t);
    }
    for layer in 0..3 {
        records.push(record(
            format!("mtp.{layer}.ffn.gate.bias_vl"),
            "F32",
            vec![8],
        ));
    }
    let mut main = c.clone();
    main.experts = 16;
    for layer in 0..8 {
        for mut t in arch::tensors(&main)
            .into_iter()
            .filter(|t| t.name.starts_with("blk.0."))
        {
            t.sources = t
                .sources
                .into_iter()
                .map(|s| s.replacen("mtp.0.", &format!("layers.{layer}."), 1))
                .collect();
            add_tensor(&mut records, &t);
        }
        records.push(record(
            format!("layers.{layer}.ffn.gate.bias_vl"),
            "F32",
            vec![16],
        ));
    }
    for name in ["embed.weight", "head.weight"] {
        records.push(record(name, "BF16", vec![64, 1024]));
    }
    records.push(record("norm.weight", "BF16", vec![1024]));
    for layer in [2, 5] {
        records.push(record(
            format!("layers.{layer}.attn.compressor.wkv.weight"),
            "F32",
            vec![512, 1024],
        ));
        records.push(record(
            format!("layers.{layer}.attn.compressor.norm.weight"),
            "BF16",
            vec![512],
        ));
        if layer == 2 {
            records.push(record(
                "layers.2.attn.compressor.wgate.weight",
                "F32",
                vec![512, 1024],
            ));
        }
        records.push(record(
            format!("layers.{layer}.attn.indexer.wk.weight"),
            "BF16",
            vec![128, 512],
        ));
        records.push(record(
            format!("layers.{layer}.attn.indexer.k_norm.weight"),
            "BF16",
            vec![128],
        ));
    }
    for layer in [2, 4, 5, 6, 7] {
        records.push(record(
            format!("layers.{layer}.attn.indexer.wq_b.weight"),
            "BF16",
            vec![4096, 128],
        ));
        records.push(record(
            format!("layers.{layer}.attn.indexer.weights_proj.weight"),
            "BF16",
            vec![32, 1024],
        ));
    }
    for layer in [1, 5] {
        let mut table = record(
            format!("layers.{layer}.engram.embed.weight"),
            "BF16",
            vec![256, 32],
        );
        table.pattern = [
            half::bf16::from_f32(1.0).to_le_bytes(),
            half::bf16::from_f32(2.0).to_le_bytes(),
        ]
        .concat();
        records.push(table);
        records.push(record(
            format!("layers.{layer}.engram.wkv.weight"),
            "BF16",
            vec![5120, 128],
        ));
        for factor in ["q_weight", "k_weight"] {
            records.push(record(
                format!("layers.{layer}.engram.{factor}"),
                "BF16",
                vec![4, 1024],
            ));
        }
    }
    records
}

// D1a's independent B3 loader requires hidden width 1024 (V1a requires
// 5120). Exercise the full eight-layer verifier catalog alongside the draft.
fn profile_records() -> Vec<Record> {
    let mut records = b3_records();
    records.retain(|r| {
        !matches!(r.name.as_str(), "embed.weight" | "head.weight")
            && !r.name.ends_with(".engram.embed.weight")
    });
    for (name, bits) in [("embed.weight", 0x3f80_u16), ("head.weight", 0xc000)] {
        let mut matrix = record(name, "BF16", vec![64, 1024]);
        matrix.pattern = bits.to_le_bytes().to_vec();
        records.push(matrix);
    }
    for layer in [1, 5] {
        let base = format!("layers.{layer}.engram.embed");
        records.push(record(format!("{base}.weight"), "F8_E4M3", vec![256, 32]));
        records.push(record(format!("{base}.scale"), "F8_E8M0", vec![256, 1]));
    }
    for r in records.iter_mut().filter(|r| r.name.starts_with("mtp.")) {
        r.pattern = match r.dtype {
            "F32" => [70001.0_f32, -0.0, -70001.0, 1.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            "BF16" => [0x4781_u16, 0xc800, 0x8000, 0x2b80]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
            "F8_E4M3" => vec![0x38, 0xc0, 0x30, 0x3c],
            "F8_E8M0" => vec![127, 144],
            // Adjacent nibbles in the source, including both zero codes.
            "I8" => vec![
                0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
                0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67,
            ],
            "U8" => {
                let (_, suffix) = r.name.split_once(".experts.").unwrap();
                let expert = suffix.split('.').next().unwrap().parse::<u8>().unwrap();
                vec![126 + expert, 127 + expert]
            }
            other => panic!("unsupported B3 fixture source {other}"),
        };
    }
    records
}

// Two real safetensors shards, with every scale pair split across descriptors.
// Payload construction itself is bounded and never materializes the model.
fn write_source(
    dir: &Path,
    config: &Value,
    records: &[Record],
    sparse: bool,
) -> BTreeMap<String, (PathBuf, u64)> {
    std::fs::write(dir.join("config.json"), serde_json::to_vec(config).unwrap()).unwrap();
    write_tokenizer(dir);
    let mut locations = BTreeMap::new();
    let mut weight_map = BTreeMap::new();
    for shard in 0..2 {
        let filename = format!("model-{:05}-of-00002.safetensors", shard + 1);
        let path = dir.join(&filename);
        let selected: Vec<_> = records
            .iter()
            .filter(|r| usize::from(r.name.ends_with(".scale")) == shard)
            .collect();
        let mut header = BTreeMap::new();
        let mut offset = 0usize;
        for r in &selected {
            header.insert(
                r.name.clone(),
                json!({"dtype":r.dtype,"shape":r.shape,"data_offsets":[offset,offset+r.bytes()]}),
            );
            weight_map.insert(r.name.clone(), filename.clone());
            offset += r.bytes();
        }
        let mut bytes = serde_json::to_vec(&header).unwrap();
        while bytes.len() % 8 != 0 {
            bytes.push(b' ');
        }
        let base = 8 + bytes.len() as u64;
        let mut file = File::create(&path).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        let mut offset = 0;
        for r in selected {
            locations.insert(r.name.clone(), (path.clone(), base + offset as u64));
            if !sparse {
                let buffer: Vec<_> = r.pattern.iter().copied().cycle().take(64 * 1024).collect();
                for start in (0..r.bytes()).step_by(buffer.len()) {
                    file.write_all(&buffer[..buffer.len().min(r.bytes() - start)])
                        .unwrap();
                }
            }
            offset += r.bytes();
        }
        if sparse {
            file.set_len(base + offset as u64).unwrap();
        }
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"metadata":{},"weight_map":weight_map})).unwrap(),
    )
    .unwrap();
    locations
}
fn args(dir: &Path) -> ConvertArgs {
    ConvertArgs {
        hf_dir: dir.into(),
        selector: QuantSelector::from_name("mxfp4_moe").unwrap(),
        output: dir.join("b3.hf2q.json"),
        no_clobber: false,
        dry_run: false,
        imatrix: None,
        imatrix_corpus: None,
        imatrix_out: None,
        imatrix_n_ctx: None,
        mode: ConvertMode::TextOnly,
        remote_source: Some(RemoteConversionSource::for_test(
            crate::input::hf_reference::HfModelReference::parse("fixture/owned-b3", None)
                .unwrap()
                .resolve(&"a".repeat(40))
                .unwrap(),
            "b".repeat(64),
        )),
    }
}
fn digest(path: &Path) -> String {
    span_file_digest(&File::open(path).unwrap())
}
fn span_file_digest(file: &File) -> String {
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    let len = file.metadata().unwrap().len();
    for offset in (0..len).step_by(buf.len()) {
        let n = buf.len().min((len - offset) as usize);
        file.read_exact_at(&mut buf[..n], offset).unwrap();
        h.update(&buf[..n]);
    }
    hex::encode(h.finalize())
}

#[test]
fn owned_b3_cli_bundle_preserves_every_payload_receipt_and_loads_through_d1a() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let dir = tempfile::tempdir().unwrap();
    let config = b3_config();
    let records = b3_records();
    let locations = write_source(dir.path(), &config, &records, false);
    let a = args(dir.path());
    run_convert(a.clone()).unwrap();
    let bundle = resolve_split_bundle(&a.output).unwrap().unwrap();
    let target = crate::inference::gguf_storage::open(&a.output).unwrap();
    let hash =
        crate::inference::models::deepseek4::engram::hash::EngramHashConfig::from_gguf(&target)
            .unwrap();
    assert_eq!(hash.total_table_rows(), 512);
    let mut ids = vec![0; hash.output_len(1).unwrap()];
    hash.hash_chunk(&mut hash.new_sequence(), 0, &[0], None, &mut ids)
        .unwrap();
    assert!(ids[..4].iter().all(|&id| id < 88));
    assert!(ids[4..].iter().all(|&id| (256..408).contains(&id)));
    assert_eq!(
        target
            .tensor_info("per_layer_token_embd.weight")
            .unwrap()
            .shape,
        [512, 32]
    );
    let decoded = target
        .read_tensor_f32_host("per_layer_token_embd.weight")
        .unwrap();
    // Existing base selector is explicitly Q8_0, not the lossless drafter
    // profile. Reference Q8 encoding: d=f16(max/127), q=round(x*127/max).
    let scale = half::f16::from_f32(2.0 / 127.0).to_f32();
    assert_eq!(decoded.len(), 512 * 32);
    assert!(decoded
        .iter()
        .enumerate()
        .all(|(i, &v)| v.to_bits() == ((if i % 2 == 0 { 64.0 } else { 127.0 }) * scale).to_bits()));
    let (drafter_path, receipt, gguf) = assert_drafter_identity(&bundle);
    let drafter = drafter_path.as_path();
    let c = arch::config(&config).unwrap();
    for t in arch::tensors(&c) {
        let info = gguf.tensor_info(&t.name).unwrap();
        assert_eq!(info.shape, t.shape);
        let decoded = gguf.read_tensor_f32_host(&t.name).unwrap();
        if t.dtype == GgmlType::MXFP4 {
            for (i, v) in decoded.iter().enumerate() {
                assert_eq!(*v, if i % 2 == 0 { 0.5 } else { 1.0 }, "{} at {i}", t.name);
            }
        } else {
            let source = records.iter().find(|r| r.name == t.sources[0]).unwrap();
            let expected = match source.dtype {
                "F32" => 70001.0,
                "F8_E4M3" => 1.0,
                _ => 2.0_f32.powi(-40),
            };
            assert!(
                decoded.iter().all(|v| v.to_bits() == expected.to_bits()),
                "{}",
                t.name
            );
            let lineage = receipt
                .tensors
                .iter()
                .find(|r| r.tensor_name == t.name)
                .unwrap();
            assert_eq!(lineage.decoded_f32_sha256, hash_f32(&decoded));
        }
    }
    let device = mlx_native::MlxDevice::new().unwrap();
    let weights = load_converted_b3(&a.output, drafter, device, token_identity(), 1, 1).unwrap();
    assert_eq!(weights.storage(), DsparkStorage::Bf16);
    assert_eq!(weights.config().hidden_size, 1024);
    assert_eq!(weights.config().experts, 8);
    assert_eq!(weights.config().attention_heads, 64);
    assert_eq!(weights.config().head_dim, 512);
    let reduced = dir.path().join("reduced.gguf");
    write_reduced(&gguf, &c, &reduced, dir.path());
    assert_ne!(digest(&reduced), digest(drafter));
    assert_eq!(
        mlx_native::gguf::GgufFile::open(&reduced)
            .unwrap()
            .metadata_u32("general.file_type"),
        Some(7)
    );
    let reduced_weights = load_converted_b3(
        &a.output,
        &reduced,
        mlx_native::MlxDevice::new().unwrap(),
        token_identity(),
        1,
        1,
    )
    .unwrap();
    assert_eq!(reduced_weights.storage(), DsparkStorage::Q8_0);
    // Late payload failure must not replace an already committed generation.
    let committed = std::fs::read(&a.output).unwrap();
    let (file, offset) = &locations["mtp.1.ffn.gate.bias_vl"];
    let file = std::fs::OpenOptions::new().write(true).open(file).unwrap();
    file.write_all_at(&2.0_f32.to_le_bytes(), *offset).unwrap();
    assert!(run_convert(a.clone())
        .unwrap_err()
        .to_string()
        .contains("differs from text bias"));
    assert_eq!(std::fs::read(&a.output).unwrap(), committed);
    assert_eq!(digest(drafter), receipt.drafter_sha256);
}

fn assert_drafter_identity(
    bundle: &ResolvedSplitBundle,
) -> (PathBuf, Lineage, mlx_native::gguf::GgufFile) {
    assert!(bundle.projector_path().is_none());
    let companion = bundle
        .manifest()
        .companions
        .iter()
        .find(|c| c.role == SplitCompanionRole::DsparkDrafter)
        .unwrap();
    assert_eq!(
        companion.target_identity_sha256,
        bundle.manifest().text.identity_sha256
    );
    let drafter_path = bundle.generation_dir().join(&companion.file.name);
    let drafter = drafter_path.as_path();
    assert_eq!(digest(drafter), companion.file.sha256);
    let receipt: Lineage =
        serde_json::from_slice(&std::fs::read(bundle.generation_dir().join(LINEAGE)).unwrap())
            .unwrap();
    assert_eq!(receipt.drafter_sha256, companion.file.sha256);
    assert_eq!(
        receipt.target_text_identity_sha256,
        bundle.manifest().text.identity_sha256
    );
    assert_eq!(receipt.tensors.len(), 69);
    assert_eq!(receipt.text_only_biases.len(), 3);
    assert_eq!(receipt.peak_chunk_bound.max_f16_roundtrip_f32_bytes, 0);
    assert!(receipt.peak_chunk_bound.max_input_f32_bytes <= 4 * 64 * 1024);
    assert!(receipt.peak_chunk_bound.max_working_vec_bytes <= 2 * 1024 * 1024);
    let gguf = mlx_native::gguf::GgufFile::open(drafter).unwrap();
    assert_eq!(companion.file.bytes, std::fs::metadata(drafter).unwrap().len());
    assert_eq!(receipt.drafter_bytes, companion.file.bytes);
    assert_eq!(receipt.profile, "dspark-bf16-mxfp4-lossless");
    assert_eq!(gguf.metadata_string("general.version"), Some("1214"));
    assert_eq!(
        gguf.metadata_string("hf2q.quantization.profile"),
        Some(receipt.profile.as_str())
    );
    assert_eq!(
        gguf.metadata_string(KEY_PAIR_GENERATION),
        Some(bundle.manifest().generation.as_str())
    );
    assert_eq!(
        gguf.metadata_string(KEY_SOURCE_SHA256),
        receipt.source_identity["bundle_sha256"].as_str()
    );
    for name in [LINEAGE, RAW_RECEIPT] {
        let member = bundle.manifest().evidence.iter().find(|r| r.name == name).unwrap();
        let path = bundle.generation_dir().join(name);
        assert_eq!(member.bytes, std::fs::metadata(&path).unwrap().len());
        assert_eq!(member.sha256, digest(&path));
        if name == RAW_RECEIPT {
            assert_eq!(receipt.expert_receipt_sha256, member.sha256);
        }
    }
    let raw: Value = serde_json::from_slice(
        &std::fs::read(bundle.generation_dir().join(RAW_RECEIPT)).unwrap(),
    )
    .unwrap();
    assert_eq!(raw["output_sha256"], companion.file.sha256);
    assert_eq!(raw["output_bytes"], companion.file.bytes);
    assert_eq!(raw["experts"].as_array().unwrap().len(), 3 * 3 * 8);
    (drafter_path, receipt, gguf)
}

fn assert_expert_values(gguf: &mlx_native::gguf::GgufFile, name: &str) {
    // Independent wire oracle: GGML pairs columns i and i+16. The
    // negative zero code survives repacking even though it decodes to 0.
    const WIRE: [u8; 16] = [
        0x90, 0x81, 0xb2, 0xa3, 0xd4, 0xc5, 0xf6, 0xe7,
        0x18, 0x09, 0x3a, 0x2b, 0x5c, 0x4d, 0x7e, 0x6f,
    ];
    const VALUES: [f32; 32] = [
        0., 0.5, 1., 1.5, 2., 3., 4., 6., 0., -0.5, -1., -1.5, -2., -3., -4., -6.,
        -0.5, 0., -1.5, -1., -3., -2., -6., -4., 0.5, 0., 1.5, 1., 3., 2., 6., 4.,
    ];
    let packed = gguf.read_tensor_bytes_host(name).unwrap();
    let decoded = gguf.read_tensor_f32_host(name).unwrap();
    let blocks_per_expert = 1024 * 512 / 32;
    assert_eq!(packed.len(), 8 * blocks_per_expert * 17);
    assert_eq!(decoded.len(), 8 * blocks_per_expert * 32);
    for (i, block) in packed.chunks_exact(17).enumerate() {
        let exponent = (i / blocks_per_expert + i % 2) as i32 - 1;
        assert_eq!(block[0], (127 + exponent) as u8, "{name} scale {i}");
        assert_eq!(block[1..], WIRE, "{name} codes {i}");
        let scale = 2.0_f32.powi(exponent);
        let values = &decoded[i * 32..][..32];
        assert!(
            values.iter().zip(VALUES).all(|(&v, x)| v == x * scale),
            "{name} decoded block {i}"
        );
    }
}

#[test]
fn deepseek41_mxfp4_profiles_load_original_dspark_values_with_native_target() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let source = tempfile::tempdir().unwrap();
    let records = profile_records();
    write_source(source.path(), &b3_config(), &records, false);
    for (profile, target_type) in [
        ("deepseek41-mxfp4-lossless", mlx_native::GgmlType::BF16),
        ("deepseek41-mxfp4", mlx_native::GgmlType::Q8_0),
    ] {
        let dest = tempfile::tempdir().unwrap();
        let mut a = args(source.path());
        a.output = dest.path().join("model.hf2q.json");
        a.selector = QuantSelector::from_name(profile).unwrap();
        let reference = crate::input::hf_reference::HfModelReference::parse("fixture/owned-b3", None)
            .unwrap().resolve(&"a".repeat(40)).unwrap();
        let planned = crate::plan_remote_native_product_bytes(
            source.path(), &a.selector, reference, &"b".repeat(64), false, true, false,
            a.imatrix.as_deref(),
        ).unwrap().unwrap();
        run_convert(a.clone()).unwrap();
        let bundle = resolve_split_bundle(&a.output).unwrap().unwrap();
        let manifest = bundle.manifest();
        let text_bytes: u64 = manifest.text.shards.iter().map(|file| file.bytes).sum();
        assert_eq!(planned, text_bytes + manifest.companions[0].file.bytes);
        assert_eq!(bundle.manifest().profile, profile);
        let target = crate::inference::gguf_storage::open(&a.output).unwrap();
        let config = crate::inference::models::deepseek4::Deepseek4Model::load_config_only(&target)
            .unwrap();
        crate::inference::models::deepseek4::weights::validate_tensor_catalog(&target, &config)
            .unwrap();
        let (path, receipt, gguf) = assert_drafter_identity(&bundle);
        let weights = load_converted_b3(
            &a.output,
            &path,
            mlx_native::MlxDevice::new().unwrap(),
            token_identity(),
            1,
            1,
        )
        .unwrap();
        assert_eq!(weights.storage(), DsparkStorage::Bf16);
        assert_eq!(weights.target_embedding().ggml_type, target_type);
        assert_eq!(weights.target_head().ggml_type, target_type);
        for layer in 0..3 {
            for role in ["gate", "down", "up"] {
                assert_expert_values(&gguf, &format!("blk.{layer}.ffn_{role}_exps.weight"));
            }
        }
        let mut checked = BTreeSet::new();
        for entry in &receipt.tensors {
            let name = &entry.tensor_name;
            assert!(checked.insert(name));
            let original = records.iter().find(|r| r.name == entry.source_name).unwrap();
            let view = weights.tensor(name).unwrap();
            assert_eq!(view.shape, original.shape);
            let values = gguf.read_tensor_f32_host(name).unwrap();
            // Expected values are constants from the source patterns, not
            // the conversion decoder, quantizer, or lineage hashes.
            let expected = match original.dtype {
                "F32" => [70001.0_f32, -0.0, -70001.0, 1.0],
                "BF16" => [66048.0, -131072.0, -0.0, 2.0_f32.powi(-40)],
                "F8_E4M3" => [1.0, -2.0, 0.5, 1.5],
                other => panic!("unexpected dense source {other}"),
            };
            let scaled = original.dtype == "F8_E4M3";
            if scaled {
                // Even tile counts on every B3 row: each row starts with 2^0.
                assert_eq!(original.shape[1] % 64, 0);
            }
            assert!(
                values.iter().enumerate().all(|(i, v)| {
                    let scale = if scaled && i / 32 % 2 == 1 { 131072.0 } else { 1.0 };
                    v.to_bits() == (expected[i % 4] * scale).to_bits()
                }),
                "{name}: {} decoded source mismatch",
                entry.source_name
            );
            assert_eq!(entry.decoded_f32_sha256, hash_f32(&values));
        }
    }
}

#[test]
fn deepseek41_mxfp4_profiles_refuse_inexact_dspark_narrowing_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let mut records = profile_records();
    records.retain(|r| r.name != "mtp.0.attn.wkv.scale");
    let matrix = records.iter_mut().find(|r| r.name == "mtp.0.attn.wkv.weight").unwrap();
    matrix.dtype = "F32";
    matrix.pattern = 70001.0_f32.to_le_bytes().to_vec();
    write_source(dir.path(), &b3_config(), &records, false);
    for profile in ["deepseek41-mxfp4-lossless", "deepseek41-mxfp4"] {
        // A failed pre-seal transaction intentionally retains its recovery stage.
        let dest = tempfile::tempdir().unwrap();
        let mut a = args(dir.path());
        a.output = dest.path().join("model.hf2q.json");
        a.selector = QuantSelector::from_name(profile).unwrap();
        let error = run_convert(a.clone()).unwrap_err().to_string();
        assert!(error.contains("mtp.0.attn.wkv.weight"), "{error}");
        assert!(error.contains("not exactly BF16 representable"), "{error}");
        assert!(!a.output.exists());
    }
}

fn write_reduced(
    gguf: &mlx_native::gguf::GgufFile,
    c: &crate::inference::models::deepseek4::dspark::DsparkConfig,
    path: &Path,
    source: &Path,
) {
    let specs = arch::tensors(c);
    let mut metadata = arch::metadata(c);
    for (key, value) in build_tokenizer_metadata(source, ArchName::Deepseek41).unwrap() {
        if key != "tokenizer.ggml.mask_token_id" {
            metadata.push((key, value));
        }
    }
    for (k, v) in &mut metadata {
        if k == "general.file_type" {
            *v = MetaValue::U32(7);
        }
        if k == "hf2q.quantization.profile" {
            *v = MetaValue::String("synthetic-reduced-q8_0-mxfp4".into());
        }
    }
    let mut w = GgufWriter::new(File::create(path).unwrap());
    w.write_header(78, metadata.len() as u64).unwrap();
    for (k, v) in &metadata {
        w.write_metadata_kv(k, v).unwrap();
    }
    let dtype = |t: &arch::Tensor| {
        if t.dtype == GgmlType::BF16 && !t.name.starts_with("markov_") {
            GgmlType::Q8_0
        } else {
            t.dtype
        }
    };
    for t in &specs {
        w.reserve_tensor_info(
            &t.name,
            &t.shape.iter().rev().map(|&x| x as u64).collect::<Vec<_>>(),
            dtype(t),
        )
        .unwrap();
    }
    w.pad_to_alignment().unwrap();
    for (idx, t) in specs.iter().enumerate() {
        if dtype(t) == GgmlType::Q8_0 {
            let values = gguf.read_tensor_f32_host(&t.name).unwrap();
            let q = crate::quantize::ggml_quants::quantizer_for(GgmlType::Q8_0).unwrap();
            w.stream_tensor_payload(
                idx,
                &q.quantize(&values, *t.shape.last().unwrap(), None).unwrap(),
            )
            .unwrap();
        } else {
            w.stream_tensor_payload(idx, &gguf.read_tensor_bytes_host(&t.name).unwrap())
                .unwrap();
        }
    }
    w.finalize().unwrap();
}

#[test]
fn partial_unknown_or_orphan_mtp_refuses_before_publication_or_payload_read() {
    for fault in [
        "partial",
        "unknown",
        "orphan",
        "wrong_shape",
        "hidden_scale",
        "engram_shape",
        "underallocated_engram",
        "overflow",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut records = b3_records();
        let mut config = b3_config();
        match fault {
            "partial" => records.retain(|r| r.name != "mtp.2.markov_head.head.weight"),
            "unknown" => records.push(record("mtp.1.unknown.weight", "BF16", vec![32])),
            "orphan" => records.push(record("mtp.0.orphan.scale", "U8", vec![1, 1])),
            "wrong_shape" => {
                records
                    .iter_mut()
                    .find(|r| r.name == "mtp.2.markov_head.head.weight")
                    .unwrap()
                    .shape = vec![32, 64]
            }
            "hidden_scale" => {
                records.push(record("mtp.0.unknown.weight_scale_inv", "F32", vec![1]))
            }
            "engram_shape" => {
                records
                    .iter_mut()
                    .find(|r| r.name == "layers.1.engram.embed.weight")
                    .unwrap()
                    .shape = vec![255, 32]
            }
            "underallocated_engram" => {
                config["text_config"]["engram_num_embeddings"] = json!([87, 256])
            }
            _ => config["text_config"]["hidden_size"] = json!(4294967296_u64),
        }
        write_source(dir.path(), &config, &records, true);
        let a = args(dir.path());
        assert!(run_convert(a.clone()).is_err(), "{fault}");
        assert!(!a.output.exists());
    }
}

#[test]
fn drafter_source_storage_and_destination_failures_preserve_unknown_recovery_files() {
    let dir = tempfile::tempdir().unwrap();
    let records = b3_records();
    let locations = write_source(dir.path(), &b3_config(), &records, true);
    let a = args(dir.path());
    // A source scale/payload mutation is not recoverable as a different dtype.
    let (path, offset) = &locations["mtp.0.attn.wkv.scale"];
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.write_all_at(&[255], *offset).unwrap();
    let source = HfModelSource::open_dspark(
        dir.path(), &QuantSelector::from_name("deepseek41-mxfp4-lossless").unwrap(),
    ).unwrap();
    assert!(source
        .decode_dspark_rows("mtp.0.attn.wkv.weight", 0..32)
        .is_err());
    // Refuse a pre-existing output without touching unknown recovery material.
    std::fs::write(&a.output, b"operator-owned").unwrap();
    let unknown = dir.path().join(".hf2q-split-transactions");
    std::fs::create_dir_all(&unknown).unwrap();
    let retained = unknown.join("unknown-recovery");
    std::fs::write(&retained, b"retain").unwrap();
    let mut a = a;
    a.no_clobber = true;
    assert!(run_convert(a.clone()).is_err());
    assert_eq!(std::fs::read(&a.output).unwrap(), b"operator-owned");
    assert_eq!(std::fs::read(retained).unwrap(), b"retain");
    let obstruction = dir.path().join("obstruction");
    std::fs::write(&obstruction, b"retain-parent").unwrap();
    a.output = obstruction.join("model.hf2q.json");
    a.no_clobber = false;
    assert!(run_convert(a).is_err());
    assert_eq!(std::fs::read(obstruction).unwrap(), b"retain-parent");
}

#[test]
fn bounded_fp8_rows_preserve_global_scale_tiles_across_unaligned_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let name = "mtp.0.attn.wkv.weight";
    let mut scales = record("mtp.0.attn.wkv.scale", "F8_E8M0", vec![3, 2]);
    scales.pattern = vec![127, 128, 129, 130, 131, 132];
    write_source(
        dir.path(),
        &b3_config(),
        &[record(name, "F8_E4M3", vec![65, 64]), scales],
        false,
    );
    let source = HfModelSource::open_dspark(
        dir.path(), &QuantSelector::from_name("deepseek41-mxfp4-lossless").unwrap(),
    ).unwrap();
    let mut decoded = Vec::new();
    for rows in [0..2, 2..31, 31..33, 33..64, 64..65] {
        decoded.extend(source.decode_dspark_rows(name, rows).unwrap());
    }
    assert_eq!(decoded, source.decode_dspark_rows(name, 0..65).unwrap());
    for (index, value) in decoded.iter().enumerate() {
        let row = index / 64;
        let column = index % 64;
        assert_eq!(*value, 2.0_f32.powi((row / 32 * 2 + column / 32) as i32));
    }
}

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use mlx_native::{DType, MlxDevice};

use crate::backends::gguf::types::MetaValue;
use crate::backends::gguf::writer::GgufWriter;
use crate::quantize::ggml_quants::GgmlType as WireType;

use super::catalog::{tensor_specs, TensorSpec};
use super::metadata::{Contract, TargetGeometry};
use super::*;

// Explicit PRIVATE converted-fixture geometry. The production entrypoints have
// no geometry override, env switch, or unsupported-geometry fallback.
fn synthetic_contract() -> Contract {
    let mut c = DsparkConfig::reference();
    c.hidden_size = 32;
    c.vocab_size = 8;
    c.feed_forward_size = 32;
    c.attention_heads = 2;
    c.head_dim = 32;
    c.rope_dim = 8;
    c.q_lora_rank = 32;
    c.output_lora_rank = 32;
    c.output_groups = 2;
    c.experts = 4;
    c.experts_per_token = 2;
    c.markov_rank = 32;
    c.noise_token_id = 7;
    Contract {
        config: c,
        merge_count: 2,
        padding_token_id: 1,
        target: TargetGeometry {
            layers: 40,
            experts: 384,
            experts_per_token: 6,
        },
        token_map: TokenMapIdentity {
            tokens_sha256: "fd847a908da45dd215dfad2750d1434a20596a2642efc0db2ef926a4f273dfbe"
                .into(),
            token_types_sha256: "8b324635e123eed95e54ad9be0ea0a6fc2baa601b6e6ab29a6161ccc7ea47942"
                .into(),
            merges_sha256: "0dab3a8c99f737ef3ac29e3f5f40dfd00dae8d6283f87d4881ca82c4564498e3"
                .into(),
        },
    }
}

fn token_metadata(target: bool) -> Vec<(String, MetaValue)> {
    vec![
        (
            "tokenizer.ggml.model".into(),
            MetaValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            MetaValue::String(if target { "deepseek-v3" } else { "joyai-llm" }.into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            MetaValue::ArrayString(
                ["<s>", "</s>", "a", "b", "é", "汉", "\n", "<mask>"]
                    .map(String::from)
                    .into(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            MetaValue::ArrayI32(vec![3, 3, 1, 1, 1, 1, 1, 3]),
        ),
        (
            "tokenizer.ggml.merges".into(),
            MetaValue::ArrayString(vec!["a b".into(), "é 汉".into()]),
        ),
        ("tokenizer.ggml.bos_token_id".into(), MetaValue::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), MetaValue::U32(1)),
        ("tokenizer.ggml.padding_token_id".into(), MetaValue::U32(1)),
        (
            "tokenizer.ggml.add_bos_token".into(),
            MetaValue::Bool(false),
        ),
        (
            "tokenizer.ggml.add_eos_token".into(),
            MetaValue::Bool(false),
        ),
    ]
}

fn drafter_metadata(contract: &Contract, storage: DsparkStorage) -> Vec<(String, MetaValue)> {
    let c = &contract.config;
    let mut m = token_metadata(false);
    for (key, value) in [
        ("general.architecture", "dflash"),
        ("general.type", "model"),
        ("general.name", "DeepSeek V4.1 Flash 1214"),
        ("general.version", "1214"),
        ("general.basename", "DeepSeek-V4.1-Flash"),
        ("general.size_label", "128x742M"),
        ("general.license", "mit"),
        ("general.quantized_by", "Unsloth"),
        ("general.repo_url", "https://huggingface.co/unsloth"),
        ("tokenizer.chat_template", "synthetic DSpark contract"),
    ] {
        m.push((key.into(), MetaValue::String(value.into())));
    }
    m.push((
        "general.file_type".into(),
        MetaValue::U32(if storage == DsparkStorage::Bf16 {
            38
        } else {
            7
        }),
    ));
    m.push(("general.quantization_version".into(), MetaValue::U32(2)));
    m.push((
        "general.tags".into(),
        MetaValue::ArrayString(vec!["unsloth".into()]),
    ));
    m.push((
        "tokenizer.ggml.mask_token_id".into(),
        MetaValue::U32(c.noise_token_id),
    ));
    for (key, value) in [
        ("block_count", c.stages),
        ("context_length", c.context_length),
        ("embedding_length", c.hidden_size),
        ("feed_forward_length", c.feed_forward_size),
        ("attention.head_count", c.attention_heads),
        ("attention.head_count_kv", c.kv_heads),
        ("attention.key_length", c.head_dim),
        ("attention.value_length", c.head_dim),
        ("rope.dimension_count", c.rope_dim),
        ("attention.q_lora_rank", c.q_lora_rank),
        ("attention.sliding_window", c.sliding_window),
        ("expert_count", c.experts),
        ("expert_used_count", c.experts_per_token),
        ("expert_feed_forward_length", c.feed_forward_size),
        ("expert_shared_count", c.shared_experts),
        ("expert_gating_func", 4),
        ("attention.output_group_count", c.output_groups),
        ("attention.output_lora_rank", c.output_lora_rank),
        ("hyper_connection.count", c.hyper_connections),
        (
            "hyper_connection.sinkhorn_iterations",
            c.sinkhorn_iterations,
        ),
        ("block_size", c.block_size),
    ] {
        m.push((format!("dflash.{key}"), MetaValue::U32(value as u32)));
    }
    for (key, value) in [
        ("rope.freq_base", 10000.0),
        ("attention.layer_norm_rms_epsilon", 1e-20),
        ("expert_weights_scale", 1.5),
        ("hyper_connection.epsilon", 1e-6),
    ] {
        m.push((format!("dflash.{key}"), MetaValue::F32(value)));
    }
    for key in [
        "expert_weights_norm",
        "hyper_connection.single_pass",
        "sample_from_anchor",
        "has_confidence_head",
    ] {
        m.push((format!("dflash.{key}"), MetaValue::Bool(true)));
    }
    m.push((
        "dflash.attention.compress_ratios".into(),
        MetaValue::ArrayU32(vec![0, 0, 0]),
    ));
    m.push((
        "dflash.target_layers".into(),
        MetaValue::ArrayU32(c.target_layers.into()),
    ));
    for key in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
        m.push((format!("dflash.{key}"), MetaValue::ArrayF32(vec![10.0; 3])));
    }
    m
}

fn target_metadata(contract: &Contract) -> Vec<(String, MetaValue)> {
    let c = &contract.config;
    let mut m = token_metadata(true);
    m.push((
        "general.architecture".into(),
        MetaValue::String("deepseek41".into()),
    ));
    m.push(("general.version".into(), MetaValue::String("1214".into())));
    for (key, value) in [
        ("block_count", contract.target.layers),
        ("context_length", c.context_length),
        ("embedding_length", c.hidden_size),
        ("attention.head_count", c.attention_heads),
        ("attention.head_count_kv", c.kv_heads),
        ("attention.key_length", c.head_dim),
        ("attention.value_length", c.head_dim),
        ("rope.dimension_count", c.rope_dim),
        ("attention.q_lora_rank", c.q_lora_rank),
        ("attention.sliding_window", c.sliding_window),
        ("attention.output_group_count", c.output_groups),
        ("attention.output_lora_rank", c.output_lora_rank),
        ("hyper_connection.count", c.hyper_connections),
        (
            "hyper_connection.sinkhorn_iterations",
            c.sinkhorn_iterations,
        ),
        ("expert_count", contract.target.experts),
        ("expert_used_count", contract.target.experts_per_token),
        ("expert_shared_count", c.shared_experts),
        ("expert_feed_forward_length", c.feed_forward_size),
        ("expert_gating_func", 4),
        ("hash_layer_count", 0),
    ] {
        m.push((format!("deepseek41.{key}"), MetaValue::U32(value as u32)));
    }
    for (key, value) in [
        ("rope.freq_base", 10000.0),
        ("attention.layer_norm_rms_epsilon", 1e-20),
        ("hyper_connection.epsilon", 1e-6),
        ("expert_weights_scale", 1.5),
    ] {
        m.push((format!("deepseek41.{key}"), MetaValue::F32(value)));
    }
    m.push((
        "deepseek41.expert_weights_norm".into(),
        MetaValue::Bool(true),
    ));
    m
}

fn set_metadata(metadata: &mut [(String, MetaValue)], key: &str, value: MetaValue) {
    metadata.iter_mut().find(|(k, _)| k == key).unwrap().1 = value;
}

fn target_specs(contract: &Contract) -> Vec<TensorSpec> {
    ["token_embd.weight", "output.weight"]
        .map(|name| TensorSpec {
            name: name.into(),
            shape: vec![contract.config.vocab_size, contract.config.hidden_size],
            ggml_type: GgmlType::Q8_0,
        })
        .into()
}

fn wire_type(kind: GgmlType) -> WireType {
    match kind {
        GgmlType::F32 => WireType::F32,
        GgmlType::BF16 => WireType::BF16,
        GgmlType::Q8_0 => WireType::Q8_0,
        GgmlType::MXFP4 => WireType::MXFP4,
        GgmlType::I32 => WireType::I32,
        _ => panic!("fixture kind {kind:?}"),
    }
}

fn payload(spec: &TensorSpec) -> Vec<u8> {
    let elements = spec.shape.iter().product::<usize>();
    match spec.ggml_type {
        GgmlType::F32 => (0..elements)
            .flat_map(|i| ((i as i32 % 17 - 8) as f32 / 16.0).to_le_bytes())
            .collect(),
        GgmlType::BF16 => (0..elements)
            .flat_map(|i| (0x3f80u16 + (i % 64) as u16).to_le_bytes())
            .collect(),
        GgmlType::I32 => (0..elements)
            .flat_map(|i| (i as i32).to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => (0..elements / 32)
            .flat_map(|_| {
                let mut block = vec![
                    0,
                    if spec.name == "output.weight" {
                        0x2c
                    } else {
                        0x28
                    },
                ]; // Distinct native head/embedding scales.
                block.extend((0..32).map(|i| (i as i8 - 16) as u8));
                block
            })
            .collect(),
        GgmlType::MXFP4 => (0..elements / 32)
            .flat_map(|_| {
                let mut block = vec![127]; // E8M0 scale = 1.
                block.extend_from_slice(&[0x21; 16]);
                block
            })
            .collect(),
        _ => panic!("unsupported fixture payload"),
    }
}

fn write_fixture(path: &Path, metadata: &[(String, MetaValue)], specs: &[TensorSpec]) {
    let mut writer = GgufWriter::new(File::create(path).unwrap());
    writer
        .write_header(specs.len() as u64, metadata.len() as u64)
        .unwrap();
    for (key, value) in metadata {
        writer.write_metadata_kv(key, value).unwrap();
    }
    for spec in specs {
        let dims: Vec<u64> = spec.shape.iter().rev().map(|n| *n as u64).collect();
        writer
            .reserve_tensor_info(&spec.name, &dims, wire_type(spec.ggml_type))
            .unwrap();
    }
    writer.pad_to_alignment().unwrap();
    for (i, spec) in specs.iter().enumerate() {
        writer.stream_tensor_payload(i, &payload(spec)).unwrap();
    }
    writer.finalize().unwrap();
}

fn open_synthetic(path: &Path) -> GgufFile {
    open_header(path, ArtifactRole::Drafter).unwrap()
}

#[test]
fn native_both_catalogues_preserve_every_payload_and_borrow_target_through_drop() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new().unwrap();
    let contract = synthetic_contract();
    let dir = tempfile::tempdir().unwrap();
    let target_path = dir.path().join("target.gguf");
    let selected = target_specs(&contract);
    // An unrelated large target tensor between the selected weights must not
    // become a whole-target resource (boundary pages may still contain padding
    // or neighbouring bytes, as with any page-rounded native mapping).
    let mut with_body = target_specs(&contract);
    with_body.insert(
        1,
        TensorSpec {
            name: "unselected.body.weight".into(),
            shape: vec![16_384, 32],
            ggml_type: GgmlType::F32,
        },
    );
    write_fixture(&target_path, &target_metadata(&contract), &with_body);
    let target_gguf = open_synthetic(&target_path);
    let target = Arc::new(
        DsparkTargetWeights::load_synthetic(&target_gguf, device.clone(), &contract).unwrap(),
    );
    drop(target_gguf);
    fs::remove_file(&target_path).unwrap();
    assert_eq!(
        target.logical_bytes(),
        selected.iter().map(|s| payload(s).len()).sum::<usize>()
    );
    assert!(target.embedding().buffer.byte_len() < 16_384 * 32 * 4);
    assert!(target.head().buffer.byte_len() < 16_384 * 32 * 4);
    let embedding_bytes = target.embedding().buffer.as_slice::<u8>().unwrap().to_vec();
    let head_bytes = target.head().buffer.as_slice::<u8>().unwrap().to_vec();
    for storage in [DsparkStorage::Bf16, DsparkStorage::Q8_0] {
        let path = dir.path().join(format!("{storage:?}.gguf"));
        let specs = tensor_specs(&contract.config, storage);
        write_fixture(&path, &drafter_metadata(&contract, storage), &specs);
        let gguf = open_synthetic(&path);
        let draft = DsparkWeights::load_with_contract(
            &gguf,
            Arc::clone(&target),
            device.clone(),
            &contract,
        )
        .unwrap();
        drop(gguf);
        fs::remove_file(&path).unwrap();
        assert!(std::ptr::eq(
            draft.target_embedding().buffer,
            target.embedding().buffer
        ));
        assert!(std::ptr::eq(
            draft.target_head().buffer,
            target.head().buffer
        ));
        assert_eq!(draft.token_map_identity(), target.token_map_identity());
        for spec in &specs {
            let view = draft.tensor(&spec.name).unwrap();
            assert_eq!(view.shape, spec.shape);
            assert_eq!(view.ggml_type, spec.ggml_type);
            assert!(view.buffer.is_file_backed());
            assert!(!view.buffer.is_cpu_writable());
            let bytes = match view.buffer.dtype() {
                DType::F32 => bytemuck::cast_slice(view.buffer.as_slice::<f32>().unwrap()),
                DType::BF16 => bytemuck::cast_slice(view.buffer.as_slice::<u16>().unwrap()),
                DType::U8 => view.buffer.as_slice::<u8>().unwrap(),
                dtype => panic!("unexpected native DSpark dtype {dtype:?}"),
            };
            assert_eq!(bytes, payload(spec), "{}", spec.name);
        }
        assert_eq!(
            draft.tensor("conf_proj.weight").unwrap().buffer.dtype(),
            DType::F32
        );
        assert_eq!(
            draft.tensor("markov_w1.weight").unwrap().buffer.dtype(),
            DType::BF16
        );
        assert_eq!(
            draft.target_embedding().buffer.as_slice::<u8>().unwrap(),
            embedding_bytes
        );
        assert_eq!(
            draft.target_head().buffer.as_slice::<u8>().unwrap(),
            head_bytes
        );
        drop(draft);
        assert_eq!(
            target.embedding().buffer.as_slice::<u8>().unwrap(),
            embedding_bytes
        );
        assert_eq!(target.head().buffer.as_slice::<u8>().unwrap(), head_bytes);
    }
    // Both parsed files and all pathnames are gone; the target still owns its
    // unchanged native views, independently of either drafter's lifetime.
    assert!(target.embedding().buffer.is_file_backed());
    assert!(!target.embedding().buffer.is_cpu_writable());
}

#[test]
fn target_mismatches_are_typed_before_selected_weight_mapping() {
    let contract = synthetic_contract();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mismatch.gguf");
    for (key, value) in [
        (
            "general.architecture",
            MetaValue::String("deepseek4".into()),
        ),
        ("deepseek41.block_count", MetaValue::U32(39)),
        ("deepseek41.embedding_length", MetaValue::U32(64)),
        ("tokenizer.ggml.pre", MetaValue::String("unrelated".into())),
        (
            "tokenizer.ggml.tokens",
            MetaValue::ArrayString(
                ["<s>", "</s>", "b", "a", "é", "汉", "\n", "<mask>"]
                    .map(String::from)
                    .into(),
            ),
        ),
        (
            "tokenizer.ggml.token_type",
            MetaValue::ArrayI32(vec![3, 3, 1, 1, 1, 1, 1, 1]),
        ),
        (
            "tokenizer.ggml.merges",
            MetaValue::ArrayString(vec!["b a".into(), "é 汉".into()]),
        ),
    ] {
        let mut metadata = target_metadata(&contract);
        set_metadata(&mut metadata, key, value);
        write_fixture(&path, &metadata, &target_specs(&contract));
        let gguf = open_synthetic(&path);
        assert!(
            matches!(target::validate_target(&gguf, &contract), Err(DsparkLoadError::TargetMismatch { field, .. }) if field == key),
            "{key}"
        );
    }
    let mut specs = target_specs(&contract);
    specs[0].shape[0] -= 1;
    write_fixture(&path, &target_metadata(&contract), &specs);
    assert!(
        matches!(target::validate_target(&open_synthetic(&path), &contract), Err(DsparkLoadError::TargetMismatch { field, .. }) if field == "token_embd.weight.shape")
    );
    let mut specs = target_specs(&contract);
    specs[1].ggml_type = GgmlType::I32;
    write_fixture(&path, &target_metadata(&contract), &specs);
    assert!(
        matches!(target::validate_target(&open_synthetic(&path), &contract), Err(DsparkLoadError::TargetMismatch { field, .. }) if field == "output.weight.storage")
    );
    write_fixture(&path, &target_metadata(&contract), &target_specs(&contract));
    let excluded = open_synthetic(&path)
        .with_tensor_exclusions(&["token_embd.weight"])
        .unwrap();
    assert!(
        matches!(target::validate_target(&excluded, &contract), Err(DsparkLoadError::TargetMismatch { field, .. }) if field == "token_embd.weight")
    );
    drop(excluded);
    let mut specs = target_specs(&contract);
    specs.retain(|spec| spec.name != "output.weight");
    write_fixture(&path, &target_metadata(&contract), &specs);
    assert!(
        matches!(target::validate_target(&open_synthetic(&path), &contract), Err(DsparkLoadError::TargetMismatch { field, .. }) if field == "output.weight")
    );
}

#[test]
fn consumer_refuses_catalogue_metadata_token_map_and_storage_corruption() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new().unwrap();
    let contract = synthetic_contract();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corrupt.gguf");
    let target_path = dir.path().join("target.gguf");
    write_fixture(
        &target_path,
        &target_metadata(&contract),
        &target_specs(&contract),
    );
    let target = Arc::new(
        DsparkTargetWeights::load_synthetic(
            &open_synthetic(&target_path),
            device.clone(),
            &contract,
        )
        .unwrap(),
    );
    let metadata = drafter_metadata(&contract, DsparkStorage::Q8_0);
    let load = |gguf: &GgufFile| {
        DsparkWeights::load_with_contract(gguf, Arc::clone(&target), device.clone(), &contract)
    };
    let mut missing = tensor_specs(&contract.config, DsparkStorage::Q8_0);
    missing.retain(|s| s.name != "conf_proj.weight");
    write_fixture(&path, &metadata, &missing);
    assert!(
        matches!(load(&open_synthetic(&path)), Err(DsparkLoadError::MissingTensor { name }) if name == "conf_proj.weight")
    );
    let mut extra = tensor_specs(&contract.config, DsparkStorage::Q8_0);
    extra.push(TensorSpec {
        name: "blk.0.exp_probs_b_vl.bias".into(),
        shape: vec![4],
        ggml_type: GgmlType::F32,
    });
    write_fixture(&path, &metadata, &extra);
    assert!(
        matches!(load(&open_synthetic(&path)), Err(DsparkLoadError::UnexpectedTensor { name }) if name.ends_with("_vl.bias"))
    );
    let mut wrong_shape = tensor_specs(&contract.config, DsparkStorage::Q8_0);
    wrong_shape
        .iter_mut()
        .find(|s| s.name == "fc.weight")
        .unwrap()
        .shape[1] += 32;
    write_fixture(&path, &metadata, &wrong_shape);
    assert!(
        matches!(load(&open_synthetic(&path)), Err(DsparkLoadError::TensorShape { name, .. }) if name == "fc.weight")
    );
    let mut wrong_type = tensor_specs(&contract.config, DsparkStorage::Q8_0);
    wrong_type
        .iter_mut()
        .find(|s| s.name == "markov_w1.weight")
        .unwrap()
        .ggml_type = GgmlType::Q8_0;
    write_fixture(&path, &metadata, &wrong_type);
    assert!(
        matches!(load(&open_synthetic(&path)), Err(DsparkLoadError::TensorType { name, .. }) if name == "markov_w1.weight")
    );
    let specs = tensor_specs(&contract.config, DsparkStorage::Q8_0);
    for (key, value) in [
        (
            "dflash.target_layers",
            MetaValue::ArrayU32(vec![36, 38, 39]),
        ),
        (
            "dflash.hyper_connection.single_pass",
            MetaValue::Bool(false),
        ),
        ("general.version", MetaValue::String("1017".into())),
        ("dflash.has_confidence_head", MetaValue::Bool(false)),
        ("dflash.block_size", MetaValue::U32(6)),
        ("tokenizer.ggml.mask_token_id", MetaValue::U32(6)),
        ("tokenizer.ggml.pre", MetaValue::String("unrelated".into())),
    ] {
        let mut changed = metadata.clone();
        set_metadata(&mut changed, key, value);
        write_fixture(&path, &changed, &specs);
        assert!(
            matches!(
                load(&open_synthetic(&path)),
                Err(DsparkLoadError::Metadata { .. })
            ),
            "{key}"
        );
    }
    for key in [
        "dflash.has_confidence_head",
        "dflash.attention.head_count",
        "tokenizer.ggml.mask_token_id",
    ] {
        let mut missing = metadata.clone();
        missing.retain(|(name, _)| name != key);
        write_fixture(&path, &missing, &specs);
        assert!(
            matches!(load(&open_synthetic(&path)), Err(DsparkLoadError::Metadata { field, .. }) if field == key),
            "{key}"
        );
    }
    for (key, value) in [
        (
            "tokenizer.ggml.tokens",
            MetaValue::ArrayString(
                ["<s>", "</s>", "b", "a", "é", "汉", "\n", "<mask>"]
                    .map(String::from)
                    .into(),
            ),
        ),
        (
            "tokenizer.ggml.token_type",
            MetaValue::ArrayI32(vec![3, 3, 1, 1, 1, 1, 1, 1]),
        ),
        (
            "tokenizer.ggml.merges",
            MetaValue::ArrayString(vec!["b a".into(), "é 汉".into()]),
        ),
    ] {
        let mut changed = metadata.clone();
        set_metadata(&mut changed, key, value);
        write_fixture(&path, &changed, &specs);
        assert!(
            matches!(load(&open_synthetic(&path)), Err(DsparkLoadError::TokenMap { field, .. }) if field == key)
        );
    }
    write_fixture(&path, &metadata, &specs);
    let gguf = open_synthetic(&path)
        .with_tensor_exclusions(&["fc.weight"])
        .unwrap();
    assert!(matches!(load(&gguf), Err(DsparkLoadError::Storage { .. })));
    drop(gguf);
    // Same native directory and inode, truncated AFTER parsing: validate current
    // retained-FD EOF before creating a Metal resource.
    write_fixture(&path, &metadata, &specs);
    let gguf = open_synthetic(&path);
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(gguf.tensor_data_offset() + 32)
        .unwrap();
    assert!(matches!(load(&gguf), Err(DsparkLoadError::Storage { .. })));
    drop(gguf);
    for offset in [0, 1] {
        write_fixture(&path, &metadata, &specs);
        patch_offset(&path, &specs[1].name, offset);
        assert!(matches!(
            load(&open_synthetic(&path)),
            Err(DsparkLoadError::Storage { .. })
        ));
    }
}

fn patch_offset(path: &Path, name: &str, offset: u64) {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).unwrap();
    let mut needle = (name.len() as u64).to_le_bytes().to_vec();
    needle.extend_from_slice(name.as_bytes());
    let start = bytes
        .windows(needle.len())
        .position(|b| b == needle)
        .unwrap()
        + needle.len();
    let rank = u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()) as usize;
    let position = start + 4 + rank * 8 + 4;
    file.seek(SeekFrom::Start(position as u64)).unwrap();
    file.write_all(&offset.to_le_bytes()).unwrap();
}

#[test]
fn synthetic_geometry_cannot_enter_production_contract() {
    let contract = synthetic_contract();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("converted.gguf");
    write_fixture(
        &path,
        &drafter_metadata(&contract, DsparkStorage::Bf16),
        &tensor_specs(&contract.config, DsparkStorage::Bf16),
    );
    assert!(
        matches!(inspect_drafter(&open_synthetic(&path)), Err(DsparkLoadError::Metadata { field, .. }) if field == "dflash.embedding_length")
    );
    write_fixture(&path, &target_metadata(&contract), &target_specs(&contract));
    assert!(
        matches!(target::inspect_target(&open_synthetic(&path)), Err(DsparkLoadError::TargetMismatch { field, .. }) if field == "deepseek41.embedding_length")
    );
}

#[test]
fn consumer_rejects_a_valid_but_nonmatching_target_owner_before_drafter_mapping() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new().unwrap();
    let contract = synthetic_contract();
    let dir = tempfile::tempdir().unwrap();
    let draft_path = dir.path().join("draft.gguf");
    write_fixture(
        &draft_path,
        &drafter_metadata(&contract, DsparkStorage::Bf16),
        &tensor_specs(&contract.config, DsparkStorage::Bf16),
    );
    let draft_header = open_synthetic(&draft_path);
    let other_path = dir.path().join("different-geometry.gguf");
    let mut other = synthetic_contract();
    other.config.hidden_size = 64;
    write_fixture(&other_path, &target_metadata(&other), &target_specs(&other));
    let target = Arc::new(
        DsparkTargetWeights::load_synthetic(&open_synthetic(&other_path), device.clone(), &other)
            .unwrap(),
    );
    assert!(matches!(
        DsparkWeights::load_with_contract(&draft_header, Arc::clone(&target), device.clone(), &contract),
        Err(DsparkLoadError::TargetMismatch { field, .. }) if field == "drafter contract"
    ));
    let mut other = synthetic_contract();
    other.token_map.tokens_sha256 =
        "67b3db1ef38a62e94aa13497d88cbeeda938eccfd10d4c8f12909edf6be412ef".into();
    let mut metadata = target_metadata(&other);
    set_metadata(
        &mut metadata,
        "tokenizer.ggml.tokens",
        MetaValue::ArrayString(
            ["<s>", "</s>", "b", "a", "é", "汉", "\n", "<mask>"]
                .map(String::from)
                .into(),
        ),
    );
    let other_path = dir.path().join("different-token-map.gguf");
    write_fixture(&other_path, &metadata, &target_specs(&other));
    let target = Arc::new(
        DsparkTargetWeights::load_synthetic(&open_synthetic(&other_path), device.clone(), &other)
            .unwrap(),
    );
    assert!(matches!(
        DsparkWeights::load_with_contract(&draft_header, Arc::clone(&target), device, &contract),
        Err(DsparkLoadError::TargetMismatch { field, .. }) if field == "token-map identity"
    ));
}

fn split_target_publication(
    root: &Path,
    contract: &Contract,
    metadata: Vec<(String, MetaValue)>,
) -> (PathBuf, PathBuf, Vec<PathBuf>) {
    use crate::core::split_artifact::{
        logical_key, text_set_identity, BundleFileRecord, SplitBundleManifest,
        SplitBundlePublication, SplitTextSetRecord, MANIFEST_KIND, PUBLICATION_KIND,
        SPLIT_GENERATIONS_DIR, SPLIT_MANIFEST_FILE,
    };
    fn record(path: &Path) -> BundleFileRecord {
        use sha2::{Digest, Sha256};
        let bytes = fs::read(path).unwrap();
        BundleFileRecord {
            name: path.file_name().unwrap().to_str().unwrap().into(),
            bytes: bytes.len() as u64,
            sha256: format!("{:x}", Sha256::digest(&bytes)),
        }
    }
    let descriptor = root.join("target.hf2q.json");
    let generation = uuid::Uuid::new_v4().to_string();
    let directory = root
        .join(SPLIT_GENERATIONS_DIR)
        .join(logical_key("target.hf2q.json").unwrap())
        .join(&generation);
    fs::create_dir_all(&directory).unwrap();
    let members: Vec<_> = (1..=4)
        .map(|n| directory.join(format!("target-{n:05}-of-00004.gguf")))
        .collect();
    let selected = target_specs(contract);
    for (index, path) in members.iter().enumerate() {
        // Only shard zero owns semantic metadata, and it has NO tensors.
        // The selected embedding/head live in different physical members.
        let mut values = if index == 0 {
            metadata.clone()
        } else {
            Vec::new()
        };
        values.extend([
            ("split.no".into(), MetaValue::U32(index as u32)),
            ("split.count".into(), MetaValue::U32(4)),
            ("split.tensors.count".into(), MetaValue::U64(3)),
        ]);
        let specs = match index {
            0 => Vec::new(),
            1 => vec![TensorSpec {
                name: selected[0].name.clone(),
                shape: selected[0].shape.clone(),
                ggml_type: selected[0].ggml_type,
            }],
            2 => vec![TensorSpec {
                name: "per_layer_token_embd.weight".into(),
                shape: vec![2048, 256],
                ggml_type: GgmlType::F32,
            }],
            3 => vec![TensorSpec {
                name: selected[1].name.clone(),
                shape: selected[1].shape.clone(),
                ggml_type: selected[1].ggml_type,
            }],
            _ => unreachable!(),
        };
        write_fixture(path, &values, &specs);
    }
    let shards: Vec<_> = members.iter().map(|path| record(path)).collect();
    let manifest = SplitBundleManifest {
        schema_version: 1,
        kind: MANIFEST_KIND.into(),
        generation: generation.clone(),
        profile: "synthetic-consumer".into(),
        text: SplitTextSetRecord {
            architecture: "deepseek41".into(),
            embedding_length: contract.config.hidden_size as u64,
            identity_sha256: text_set_identity(&shards).unwrap(),
            shards,
        },
        companions: Vec::new(),
        evidence: Vec::new(),
    };
    let portable = directory.join(SPLIT_MANIFEST_FILE);
    fs::write(&portable, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    let publication = SplitBundlePublication {
        schema_version: 1,
        kind: PUBLICATION_KIND.into(),
        generation,
        manifest: record(&portable),
        conversion_receipt: None,
    };
    fs::write(
        &descriptor,
        serde_json::to_vec_pretty(&publication).unwrap(),
    )
    .unwrap();
    (descriptor, portable, members)
}

#[test]
fn target_path_consumer_resolves_metadata_only_split_and_c5_documents_without_copies() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new().unwrap();
    let contract = synthetic_contract();
    let root = tempfile::tempdir().unwrap();
    // Actual Unsloth target metadata uses the other evidenced alias while
    // keeping the exact same three token arrays as the owned target/drafter.
    let mut unsloth_metadata = target_metadata(&contract);
    set_metadata(
        &mut unsloth_metadata,
        "tokenizer.ggml.pre",
        MetaValue::String("joyai-llm".into()),
    );
    let (descriptor, portable, members) =
        split_target_publication(root.path(), &contract, unsloth_metadata);
    let draft_path = root.path().join("draft.gguf");
    let specs = tensor_specs(&contract.config, DsparkStorage::Q8_0);
    write_fixture(
        &draft_path,
        &drafter_metadata(&contract, DsparkStorage::Q8_0),
        &specs,
    );
    let draft_header = open_synthetic(&draft_path);
    let selected = target_specs(&contract);
    let embedding = payload(&selected[0]);
    let head = payload(&selected[1]);
    assert_ne!(embedding, head);
    for path in [&members[0], &portable, &descriptor] {
        let target = Arc::new(
            DsparkTargetWeights::load_synthetic_path(path, device.clone(), &contract).unwrap(),
        );
        assert_eq!(target.logical_bytes(), embedding.len() + head.len());
        for (view, expected) in [(target.embedding(), &embedding), (target.head(), &head)] {
            assert_eq!(view.buffer.as_slice::<u8>().unwrap(), expected);
            assert!(view.buffer.is_file_backed());
            assert!(!view.buffer.is_cpu_writable());
            // No root resource may retain the two-megabyte unselected Engram.
            assert!(view.buffer.byte_len() < 2048 * 256 * 4);
        }
        let draft = DsparkWeights::load_with_contract(
            &draft_header,
            Arc::clone(&target),
            device.clone(),
            &contract,
        )
        .unwrap();
        assert!(std::ptr::eq(
            draft.target_embedding().buffer,
            target.embedding().buffer
        ));
        assert!(std::ptr::eq(
            draft.target_head().buffer,
            target.head().buffer
        ));
        for spec in &specs {
            let view = draft.tensor(&spec.name).unwrap();
            assert!(view.buffer.is_file_backed());
            assert!(!view.buffer.is_cpu_writable());
            assert_eq!(view.buffer.as_slice::<u8>().unwrap(), payload(spec));
        }
        drop(draft);
        assert_eq!(
            target.embedding().buffer.as_slice::<u8>().unwrap(),
            embedding
        );
        assert_eq!(target.head().buffer.as_slice::<u8>().unwrap(), head);
        // The public route shares resolution but must NEVER admit this private
        // converted geometry through the production 1017 contract.
        assert!(
            matches!(DsparkTargetWeights::load_path(path, device.clone()),
            Err(DsparkLoadError::TargetMismatch { field, .. }) if field == "deepseek41.embedding_length")
        );
    }
    match DsparkTargetWeights::load_synthetic_path(&members[1], device.clone(), &contract) {
        Err(DsparkLoadError::TargetResolution { source, .. }) => {
            assert!(source.downcast_ref::<MlxError>().is_some())
        }
        _ => panic!("native non-first split refusal must preserve its typed cause"),
    }
    let invalid = root.path().join("invalid.hf2q.json");
    fs::write(&invalid, b"{").unwrap();
    match DsparkTargetWeights::load_synthetic_path(&invalid, device.clone(), &contract) {
        Err(DsparkLoadError::TargetResolution { source, .. }) => {
            assert!(source
                .downcast_ref::<crate::core::split_artifact::SplitArtifactError>()
                .is_some());
        }
        _ => panic!("C5 resolution refusal must preserve its typed cause"),
    }
    // Display-name version parsing is not target compatibility authority.
    // Local opaque directories legitimately produce no general.version.
    for version in [None, Some("0731")] {
        let mut metadata = target_metadata(&contract);
        if let Some(version) = version {
            set_metadata(
                &mut metadata,
                "general.version",
                MetaValue::String(version.into()),
            );
        } else {
            metadata.retain(|(key, _)| key != "general.version");
        }
        let (descriptor, _, _) = split_target_publication(
            &root.path().join(version.unwrap_or("unlabelled")),
            &contract,
            metadata,
        );
        let target = Arc::new(
            DsparkTargetWeights::load_synthetic_path(&descriptor, device.clone(), &contract).unwrap(),
        );
        assert_eq!(target.embedding().buffer.as_slice::<u8>().unwrap(), embedding);
        assert_eq!(target.head().buffer.as_slice::<u8>().unwrap(), head);
        let draft = DsparkWeights::load_with_contract(
            &draft_header,
            Arc::clone(&target),
            device.clone(),
            &contract,
        )
        .unwrap();
        assert!(std::ptr::eq(
            draft.target_embedding().buffer,
            target.embedding().buffer
        ));
        assert!(std::ptr::eq(
            draft.target_head().buffer,
            target.head().buffer
        ));
        assert!(
            matches!(DsparkTargetWeights::load_path(&descriptor, device.clone()),
            Err(DsparkLoadError::TargetMismatch { field, .. }) if field == "deepseek41.embedding_length")
        );
    }
}

#[test]
fn private_resized_geometry_loads_eight_layer_sixteen_expert_target_and_drafter() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new().unwrap();
    let mut contract = synthetic_contract();
    contract.config.hidden_size = 1024;
    contract.config.experts = 16;
    contract.config.target_layers = [5, 6, 7];
    contract.target = TargetGeometry {
        layers: 8,
        experts: 16,
        experts_per_token: 2,
    };
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("target.gguf");
    write_fixture(&path, &target_metadata(&contract), &target_specs(&contract));
    let target = Arc::new(
        DsparkTargetWeights::load_synthetic_path(&path, device.clone(), &contract).unwrap(),
    );
    assert_eq!(target.embedding().shape, &[8, 1024]);
    let path = root.path().join("draft.gguf");
    let specs = tensor_specs(&contract.config, DsparkStorage::Q8_0);
    write_fixture(
        &path,
        &drafter_metadata(&contract, DsparkStorage::Q8_0),
        &specs,
    );
    let draft = DsparkWeights::load_with_contract(
        &open_synthetic(&path),
        Arc::clone(&target),
        device.clone(),
        &contract,
    )
    .unwrap();
    assert_eq!(
        draft.tensor("blk.0.ffn_gate_exps.weight").unwrap().shape,
        &[16, 32, 1024]
    );
    assert!(std::ptr::eq(
        draft.target_head().buffer,
        target.head().buffer
    ));
    // The same loaded target must not be borrowed under a different private
    // target geometry even if every drafter dimension/token-map still agrees.
    let mut other = synthetic_contract();
    other.config = contract.config.clone();
    other.target = TargetGeometry {
        layers: 9,
        experts: 16,
        experts_per_token: 2,
    };
    assert!(
        matches!(DsparkWeights::load_with_contract(&open_synthetic(&path), Arc::clone(&target), device, &other),
        Err(DsparkLoadError::TargetMismatch { field, .. }) if field == "target geometry")
    );
}

#[test]
fn owned_target_and_drafter_move_into_worker_without_self_reference_or_leaks() {
    struct Loaded {
        target: Arc<DsparkTargetWeights>,
        draft: DsparkWeights,
    }
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new().unwrap();
    let contract = synthetic_contract();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("target.gguf");
    let selected = target_specs(&contract);
    write_fixture(&path, &target_metadata(&contract), &selected);
    let header = open_synthetic(&path);
    let target =
        Arc::new(DsparkTargetWeights::load_synthetic(&header, device.clone(), &contract).unwrap());
    let weak_target = Arc::downgrade(&target);
    drop(header);
    fs::remove_file(&path).unwrap();
    let path = dir.path().join("draft.gguf");
    write_fixture(
        &path,
        &drafter_metadata(&contract, DsparkStorage::Bf16),
        &tensor_specs(&contract.config, DsparkStorage::Bf16),
    );
    let header = open_synthetic(&path);
    let draft =
        DsparkWeights::load_with_contract(&header, Arc::clone(&target), device, &contract).unwrap();
    drop(header);
    fs::remove_file(&path).unwrap();
    let loaded = Loaded {
        target: Arc::clone(&target),
        draft,
    };
    // Drop the original external owner before the owned assembly moves.
    drop(target);
    let embedding = payload(&selected[0]);
    let head = payload(&selected[1]);
    let worker = std::thread::spawn(move || {
        assert!(std::ptr::eq(
            loaded.draft.target_embedding().buffer,
            loaded.target.embedding().buffer
        ));
        assert!(std::ptr::eq(
            loaded.draft.target_head().buffer,
            loaded.target.head().buffer
        ));
        let Loaded { target, draft } = loaded;
        // Dropping the main model's handle must not invalidate the drafter.
        drop(target);
        assert_eq!(
            draft.target_embedding().buffer.as_slice::<u8>().unwrap(),
            embedding
        );
        assert_eq!(draft.target_head().buffer.as_slice::<u8>().unwrap(), head);
        assert!(draft.target_embedding().buffer.is_file_backed());
        assert!(!draft.target_head().buffer.is_cpu_writable());
        (draft, embedding, head)
    });
    let (draft, embedding, head) = worker.join().unwrap();
    assert!(weak_target.upgrade().is_some());
    assert_eq!(
        draft.target_embedding().buffer.as_slice::<u8>().unwrap(),
        embedding
    );
    assert_eq!(draft.target_head().buffer.as_slice::<u8>().unwrap(), head);
    drop(draft);
    // No self-reference, leaked Arc, or hidden target owner remains.
    assert!(weak_target.upgrade().is_none());
}

#[test]
fn consumer_loads_honest_owned_producer_metadata_without_presentation_pins() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new().unwrap();
    let contract = synthetic_contract();
    let dir = tempfile::tempdir().unwrap();
    let target_path = dir.path().join("target.gguf");
    let mut target_values = target_metadata(&contract);
    set_metadata(
        &mut target_values,
        "tokenizer.ggml.pre",
        MetaValue::String("joyai-llm".into()),
    );
    write_fixture(&target_path, &target_values, &target_specs(&contract));
    let target = Arc::new(
        DsparkTargetWeights::load_synthetic_path(&target_path, device.clone(), &contract).unwrap(),
    );
    for storage in [DsparkStorage::Bf16, DsparkStorage::Q8_0] {
        let path = dir.path().join(format!("owned-{storage:?}.gguf"));
        let specs = tensor_specs(&contract.config, storage);
        let mut values = drafter_metadata(&contract, storage);
        values.retain(|(key, _)| {
            !matches!(
                key.as_str(),
                "general.basename"
                    | "general.size_label"
                    | "general.license"
                    | "tokenizer.chat_template"
            )
        });
        set_metadata(
            &mut values,
            "general.name",
            MetaValue::String("Owned DSpark fixture".into()),
        );
        set_metadata(
            &mut values,
            "general.quantized_by",
            MetaValue::String("hf2q".into()),
        );
        set_metadata(
            &mut values,
            "general.repo_url",
            MetaValue::String("https://github.com/robertelee78/hf2q".into()),
        );
        set_metadata(
            &mut values,
            "general.tags",
            MetaValue::ArrayString(vec!["hf2q".into(), "synthetic".into()]),
        );
        set_metadata(
            &mut values,
            "tokenizer.ggml.pre",
            MetaValue::String("deepseek-v3".into()),
        );
        values.push((
            "hf2q.source.profile".into(),
            MetaValue::String("synthetic-consumer".into()),
        ));
        values.push((
            "hf2q.source.description".into(),
            MetaValue::String("informational, not payload authentication".into()),
        ));
        // Neither an absent template nor a different unused template changes
        // loading: only the target's encoder renders conversation messages.
        for template in [None, Some("unused owned presentation template")] {
            let mut metadata = values.clone();
            if let Some(template) = template {
                metadata.push((
                    "tokenizer.chat_template".into(),
                    MetaValue::String(template.into()),
                ));
            }
            write_fixture(&path, &metadata, &specs);
            let draft = DsparkWeights::load_with_contract(
                &open_synthetic(&path),
                Arc::clone(&target),
                device.clone(),
                &contract,
            )
            .unwrap();
            assert!(std::ptr::eq(
                draft.target_embedding().buffer,
                target.embedding().buffer
            ));
            assert!(std::ptr::eq(
                draft.target_head().buffer,
                target.head().buffer
            ));
            for spec in &specs {
                let view = draft.tensor(&spec.name).unwrap();
                assert_eq!(view.buffer.as_slice::<u8>().unwrap(), payload(spec));
                assert!(view.buffer.is_file_backed());
                assert!(!view.buffer.is_cpu_writable());
            }
            // Drop every mapped view before rewriting this fixture inode.
            drop(draft);
        }
    }
}

#[test]
fn drafter_consumer_refuses_claimed_and_canonical_split_members_before_mapping() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new().unwrap();
    let contract = synthetic_contract();
    let dir = tempfile::tempdir().unwrap();
    let target_path = dir.path().join("target.gguf");
    write_fixture(
        &target_path,
        &target_metadata(&contract),
        &target_specs(&contract),
    );
    let target = Arc::new(
        DsparkTargetWeights::load_synthetic_path(&target_path, device.clone(), &contract).unwrap(),
    );
    let specs = tensor_specs(&contract.config, DsparkStorage::Q8_0);
    let metadata = drafter_metadata(&contract, DsparkStorage::Q8_0);
    let plain_path = dir.path().join("draft.gguf");
    for (key, value) in [
        ("split.no", MetaValue::U32(0)),
        ("split.no", MetaValue::U32(1)),
        ("split.count", MetaValue::U32(2)),
        ("split.tensors.count", MetaValue::U64(specs.len() as u64)),
    ] {
        let mut claimed = metadata.clone();
        claimed.push((key.into(), value));
        write_fixture(&plain_path, &claimed, &specs);
        assert!(
            matches!(DsparkWeights::load_path(&plain_path, Arc::clone(&target), device.clone()),
            Err(DsparkLoadError::Metadata { field, .. }) if field == key)
        );
        // An already-parsed, pathless native header cannot bypass the check.
        let pathless = GgufFile::from_file(File::open(&plain_path).unwrap()).unwrap();
        assert!(
            matches!(DsparkWeights::load_with_contract(&pathless, Arc::clone(&target), device.clone(), &contract),
            Err(DsparkLoadError::Metadata { field, .. }) if field == key)
        );
    }
    let first = dir.path().join("draft-00001-of-00002.gguf");
    let second = dir.path().join("draft-00002-of-00002.gguf");
    // Even a misleading canonical member with a complete local directory and
    // no split metadata is not accepted through the single-file path loader.
    for path in [&first, &second] {
        write_fixture(path, &metadata, &specs);
        assert!(
            matches!(DsparkWeights::load_path(path, Arc::clone(&target), device.clone()),
            Err(DsparkLoadError::Metadata { field, .. }) if field == "drafter.storage")
        );
    }
    // A genuine complete native-valid split set is also unsupported; callers
    // cannot bypass admission by passing its already-merged native directory.
    let middle = specs.len() / 2;
    for (index, (path, members)) in [(&first, &specs[..middle]), (&second, &specs[middle..])]
        .into_iter()
        .enumerate()
    {
        let mut values = if index == 0 {
            metadata.clone()
        } else {
            Vec::new()
        };
        values.extend([
            ("split.no".into(), MetaValue::U32(index as u32)),
            ("split.count".into(), MetaValue::U32(2)),
            (
                "split.tensors.count".into(),
                MetaValue::U64(specs.len() as u64),
            ),
        ]);
        write_fixture(path, &values, members);
    }
    let merged = GgufFile::open(&first).unwrap();
    assert!(
        matches!(DsparkWeights::load_from_gguf(&merged, Arc::clone(&target), device.clone()),
        Err(DsparkLoadError::Metadata { field, .. }) if field == "drafter.shard_count")
    );
    fs::remove_file(&second).unwrap();
    assert!(matches!(DsparkWeights::load_path(&first, target, device),
        Err(DsparkLoadError::Metadata { field, .. }) if field == "drafter.storage"));
}

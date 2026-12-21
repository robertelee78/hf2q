//! Consumer-visible C1 boundaries. Run with HF2Q_UNSAFE_EXPERIMENTS=1.
//! Tensor names and metadata are from conversion/deepseek41.py at
//! 3c809f44383bcebc318b8cddd8c6d11aaa861e9b; prompt fixtures are locked
//! to official checkpoint 1589ebaad349c28fa53ee02584ff0b48c1728522.
use super::*;
use crate::convert::arch::deepseek41 as arch;
use crate::quantize::ggml_quants::{GgmlType, GgufFtype};
use mlx_native::gguf::{GgufFile, MetadataValue};
use safetensors::tensor::{Dtype, TensorView};
use serde_json::{json, Value};

#[path = "deepseek41_mxfp4_tests.rs"]
mod mxfp4_tests;
#[path = "deepseek41_engram_tests.rs"]
mod engram_tests;
#[path = "deepseek41_imatrix_tests.rs"]
mod imatrix_tests;
#[path = "deepseek41_profile_tests.rs"]
mod profile_tests;
#[path = "deepseek41_split_test_support.rs"]
mod split_test_support;
use split_test_support::{canonical_receipt, open_split};
pub(super) use split_test_support::single_stored_engram;

fn fixture_config() -> Value {
    let mut config: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/deepseek41/config.json"
    ))
    .unwrap();
    let text = config["text_config"].as_object_mut().unwrap();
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
        ("engram_num_embeddings", json!([3])),
        ("engram_max_ngram_size", json!(2)),
        ("engram_vocab_size", json!(3)),
        ("engram_n_heads", json!(1)),
        ("engram_head_dim", json!(32)),
        ("engram_compressed_vocab_size", json!(6)),
    ] {
        text.insert(key.into(), value);
    }
    config
}

type SourceTensor = (String, Dtype, Vec<usize>, Vec<u8>);

fn write_source(dir: &Path, config: &Value, tensors: &[SourceTensor]) {
    let views: Vec<_> = tensors
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                name.clone(),
                TensorView::new(*dtype, shape.clone(), data).unwrap(),
            )
        })
        .collect();
    let refs: Vec<_> = views
        .iter()
        .map(|(name, view)| (name.clone(), view))
        .collect();
    std::fs::write(
        dir.join("model.safetensors"),
        safetensors::tensor::serialize(refs, None).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(config).unwrap()).unwrap();
}

fn bf16_data(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|value| half::bf16::from_f32(value).to_le_bytes())
        .collect()
}

fn write_tokenizer(dir: &Path) {
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&json!({
        "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
        "normalizer":null, "pre_tokenizer":null, "post_processor":null, "decoder":null,
        "model":{"type":"BPE", "dropout":null,"unk_token":null,"continuing_subword_prefix":null,
            "end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
            "vocab":{"a":0,"A":1," ":2,"é":3,"e":4,"<bos>":5,"<eos>":6,"<pad>":7},"merges":[]}
    })).unwrap()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), serde_json::to_vec(&json!({
        "bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>","add_bos_token":true,"add_eos_token":false
    })).unwrap()).unwrap();
}

fn synthetic_source() -> Vec<SourceTensor> {
    let mut tensors = vec![
        (
            "embed.weight".into(),
            Dtype::BF16,
            vec![8, 32],
            bf16_data(vec![1.0; 256]),
        ),
        (
            "head.weight".into(),
            Dtype::BF16,
            vec![8, 32],
            bf16_data(vec![1.0; 256]),
        ),
        ("norm.weight".into(), Dtype::F32, vec![32], vec![0; 128]),
    ];
    // Every non-expert/non-Engram text namespace in the locked checkpoint.
    for (suffix, shape) in [
        ("hc_attn_fn", vec![4, 32]),
        ("hc_attn_base", vec![4]),
        ("hc_attn_scale", vec![1]),
        ("hc_ffn_fn", vec![4, 32]),
        ("hc_ffn_base", vec![4]),
        ("hc_ffn_scale", vec![1]),
        ("attn.attn_sink", vec![2]),
        ("attn.wq_a.weight", vec![32, 32]),
        ("attn.wq_b.weight", vec![32, 32]),
        ("attn.q_norm.weight", vec![32]),
        ("attn.wkv.weight", vec![32, 32]),
        ("attn.kv_norm.weight", vec![32]),
        ("attn.wo_a.weight", vec![32, 32]),
        ("attn.wo_b.weight", vec![32, 32]),
        ("attn.compressor.wkv.weight", vec![32, 32]),
        ("attn.compressor.wgate.weight", vec![32, 32]),
        ("attn.compressor.norm.weight", vec![32]),
        ("attn.indexer.wq_b.weight", vec![32, 32]),
        ("attn.indexer.weights_proj.weight", vec![32, 32]),
        ("attn.indexer.wk.weight", vec![32, 32]),
        ("attn.indexer.k_norm.weight", vec![32]),
        ("attn_norm.weight", vec![32]),
        ("ffn_norm.weight", vec![32]),
        ("ffn.gate.weight", vec![2, 32]),
        ("ffn.gate.bias", vec![2]),
        ("ffn.gate.bias_vl", vec![2]),
        ("ffn.shared_experts.w1.weight", vec![32, 32]),
        ("ffn.shared_experts.w2.weight", vec![32, 32]),
        ("ffn.shared_experts.w3.weight", vec![32, 32]),
    ] {
        let count = shape.iter().product();
        tensors.push((
            format!("layers.1.{suffix}"),
            Dtype::BF16,
            shape,
            bf16_data(vec![1.0; count]),
        ));
    }
    // Exercise source FP8+UE8M0, not merely already-dequantized float inputs.
    tensors.retain(|(name, ..)| name != "layers.1.attn.wq_a.weight");
    tensors.push((
        "layers.1.attn.wq_a.weight".into(),
        Dtype::F8_E4M3,
        vec![32, 32],
        vec![0x38; 1024],
    ));
    tensors.push((
        "layers.1.attn.wq_a.scale".into(),
        Dtype::F8_E8M0,
        vec![1, 1],
        vec![150],
    ));
    for expert in 0..2 {
        for projection in ["w1", "w2", "w3"] {
            tensors.push((
                format!("layers.1.ffn.experts.{expert}.{projection}.weight"),
                Dtype::I8,
                vec![32, 16],
                vec![0x21; 512],
            ));
            tensors.push((
                format!("layers.1.ffn.experts.{expert}.{projection}.scale"),
                Dtype::U8,
                vec![32, 1],
                vec![127; 32],
            ));
        }
    }
    tensors.extend([
        (
            "layers.1.engram.q_weight".into(),
            Dtype::BF16,
            vec![4, 32],
            bf16_data((0..128).map(|i| {
                if i % 2 == 0 {
                    131072.0
                } else {
                    2.0_f32.powi(-40)
                }
            })),
        ),
        (
            "layers.1.engram.k_weight".into(),
            Dtype::BF16,
            vec![4, 32],
            bf16_data(vec![2.0; 128]),
        ),
        (
            "layers.1.engram.wkv.weight".into(),
            Dtype::BF16,
            vec![160, 32],
            bf16_data(vec![1.0; 5120]),
        ),
        (
            "layers.1.engram.embed.weight".into(),
            Dtype::F8_E4M3,
            vec![3, 32],
            vec![1; 96],
        ),
        (
            "layers.1.engram.embed.scale".into(),
            Dtype::F8_E8M0,
            vec![3, 1],
            vec![3, 127, 246],
        ),
        (
            "vision.patch_embed.proj.weight".into(),
            Dtype::BF16,
            vec![1],
            vec![0; 2],
        ),
        ("aligner.w1.weight".into(), Dtype::BF16, vec![1], vec![0; 2]),
        ("image_start".into(), Dtype::BF16, vec![1], vec![0; 2]),
    ]);
    tensors
}

#[test]
fn deepseek41_owned_synthetic_conversion_matches_upstream_directory_metadata_and_values() {
    assert_eq!(
        std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref(),
        Ok("1"),
        "run this focused converter test with HF2Q_UNSAFE_EXPERIMENTS=1"
    );
    let dir = tempfile::tempdir().unwrap();
    let config = fixture_config();
    write_source(dir.path(), &config, &synthetic_source());
    write_tokenizer(dir.path());
    let output = dir.path().join("deepseek41-f32.hf2q.json");
    run_convert(ConvertArgs {
        hf_dir: dir.path().into(),
        selector: QuantSelector::Standard(GgufFtype::AllF32),
        output: output.clone(),
        no_clobber: false,
        dry_run: false,
        imatrix: None,
        imatrix_corpus: None,
        imatrix_out: None,
        imatrix_n_ctx: None,
        mode: ConvertMode::TextOnly,
        remote_source: Some(RemoteConversionSource::for_test(
            crate::input::hf_reference::HfModelReference::parse("fixture/deepseek41", None)
                .unwrap()
                .resolve(&"a".repeat(40))
                .unwrap(),
            "b".repeat(64),
        )),
    })
    .unwrap();
    let (bundle, gguf) = open_split(&output);
    let mut expected = vec![
        ("token_embd.weight", vec![32, 8]),
        ("output.weight", vec![32, 8]),
        ("output_norm.weight", vec![32]),
        ("blk.1.hc_attn_fn.weight", vec![32, 4]),
        ("blk.1.hc_attn_base.weight", vec![4]),
        ("blk.1.hc_attn_scale.weight", vec![1]),
        ("blk.1.hc_ffn_fn.weight", vec![32, 4]),
        ("blk.1.hc_ffn_base.weight", vec![4]),
        ("blk.1.hc_ffn_scale.weight", vec![1]),
        ("blk.1.attn_sinks.weight", vec![2]),
        ("blk.1.attn_q_a.weight", vec![32, 32]),
        ("blk.1.attn_q_b.weight", vec![32, 32]),
        ("blk.1.attn_q_a_norm.weight", vec![32]),
        ("blk.1.attn_kv.weight", vec![32, 32]),
        ("blk.1.attn_kv_a_norm.weight", vec![32]),
        ("blk.1.attn_output_a.weight", vec![32, 32]),
        ("blk.1.attn_output_b.weight", vec![32, 32]),
        ("blk.1.attn_compressor_kv.weight", vec![32, 32]),
        ("blk.1.attn_compressor_gate.weight", vec![32, 32]),
        ("blk.1.attn_compressor_norm.weight", vec![32]),
        ("blk.1.indexer.attn_q_b.weight", vec![32, 32]),
        ("blk.1.indexer.proj.weight", vec![32, 32]),
        ("blk.1.indexer.attn_k.weight", vec![32, 32]),
        ("blk.1.indexer.k_norm.weight", vec![32]),
        ("blk.1.attn_norm.weight", vec![32]),
        ("blk.1.ffn_norm.weight", vec![32]),
        ("blk.1.ffn_gate_inp.weight", vec![32, 2]),
        ("blk.1.exp_probs_b.bias", vec![2]),
        ("blk.1.exp_probs_b_vl.bias", vec![2]),
        ("blk.1.ffn_gate_shexp.weight", vec![32, 32]),
        ("blk.1.ffn_down_shexp.weight", vec![32, 32]),
        ("blk.1.ffn_up_shexp.weight", vec![32, 32]),
        ("blk.1.ffn_gate_exps.weight", vec![32, 32, 2]),
        ("blk.1.ffn_down_exps.weight", vec![32, 32, 2]),
        ("blk.1.ffn_up_exps.weight", vec![32, 32, 2]),
        ("blk.1.engram_gate.weight", vec![32, 4]),
        ("blk.1.engram_kv.weight", vec![32, 160]),
        ("per_layer_token_embd.weight", vec![32, 3]),
    ];
    expected.sort_by_key(|entry| entry.0);
    let mut names = gguf.tensor_names();
    names.sort();
    assert_eq!(
        names,
        expected.iter().map(|entry| entry.0).collect::<Vec<_>>()
    );
    for (name, shape) in expected {
        let tensor = gguf.tensor_info(name).unwrap();
        assert_eq!(
            tensor.shape.iter().rev().copied().collect::<Vec<_>>(),
            shape,
            "{name}"
        );
        assert_eq!(tensor.ggml_type as u32, GgmlType::F32 as u32, "{name}");
    }
    assert_eq!(
        gguf.metadata_string("general.architecture"),
        Some("deepseek41")
    );
    assert_eq!(gguf.metadata_u32("deepseek41.block_count"), Some(2));
    assert_eq!(gguf.metadata_u32("deepseek41.hash_layer_count"), Some(0));
    assert!(gguf.metadata("deepseek41.embedding_length_out").is_none());
    assert!(gguf.metadata("deepseek41.engram.encoding").is_none());
    for (key, values) in [
        ("attention.compress_ratios", vec![0, 1, 0, 0, 0]),
        ("attention.kv_source_layers", vec![1]),
        ("attention.indexer.source_layers", vec![1]),
        ("ple.layers", vec![1]),
        ("engram.token_map", vec![0, 0, 1, 2, 2, 3, 4, 5]),
    ] {
        let MetadataValue::Array(actual) = gguf.metadata(&format!("deepseek41.{key}")).unwrap()
        else {
            panic!("{key} must be an array");
        };
        assert_eq!(
            actual
                .iter()
                .map(|v| v.as_u32().unwrap())
                .collect::<Vec<_>>(),
            values,
            "{key}"
        );
    }
    assert!(matches!(
        gguf.metadata("deepseek41.attention.indexer.candidate_source_layer"),
        Some(MetadataValue::Int32(1))
    ));
    assert_eq!(
        gguf.metadata_string("tokenizer.chat_template"),
        Some(arch::CHAT_TEMPLATE)
    );
    for (key, expected) in [
        ("context_length", 1048576),
        ("embedding_length", 32),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 32),
        ("attention.value_length", 32),
        ("expert_count", 2),
        ("expert_used_count", 1),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", 32),
        ("expert_gating_func", 4),
        ("rope.dimension_count", 64),
        ("attention.q_lora_rank", 1280),
        ("attention.sliding_window", 128),
        ("attention.indexer.head_count", 32),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 512),
        ("attention.output_group_count", 8),
        ("attention.output_lora_rank", 1024),
        ("hyper_connection.count", 4),
        ("hyper_connection.sinkhorn_iterations", 20),
        ("attention.indexer.candidate_top_k_blocks", 2048),
        ("attention.indexer.candidate_block_size", 8),
        ("ple.ngram_size", 2),
        ("ple.heads_per_ngram", 1),
        ("embedding_length_per_layer_input", 32),
        ("engram.pad_token_id", 2),
        ("rope.scaling.original_context_length", 65536),
    ] {
        assert_eq!(
            gguf.metadata_u32(&format!("deepseek41.{key}")),
            Some(expected),
            "{key}"
        );
    }
    for (key, expected) in [
        ("attention.layer_norm_rms_epsilon", 1e-20),
        ("expert_weights_scale", 1.5),
        ("attention.compress_rope_freq_base", 160000.0),
        ("hyper_connection.epsilon", 1e-6),
        ("rope.freq_base", 10000.0),
        ("rope.scaling.factor", 16.0),
        ("rope.scaling.yarn_beta_fast", 32.0),
        ("rope.scaling.yarn_beta_slow", 1.0),
    ] {
        assert_eq!(
            gguf.metadata_f32(&format!("deepseek41.{key}")),
            Some(expected),
            "{key}"
        );
    }
    for (key, expected) in [
        (
            "ple.layer_multipliers",
            vec![1265604610235772205_u64, 79932166973103877],
        ),
        ("ple.head_offsets", vec![0]),
        ("ple.head_vocab_sizes", vec![3]),
    ] {
        let MetadataValue::Array(values) = gguf.metadata(&format!("deepseek41.{key}")).unwrap()
        else {
            panic!("{key} must be an array");
        };
        assert_eq!(
            values
                .iter()
                .map(|value| match value {
                    MetadataValue::Uint64(v) => *v,
                    _ => panic!("{key} must store UINT64 entries"),
                })
                .collect::<Vec<_>>(),
            expected
        );
    }
    let gate = gguf
        .read_tensor_f32_host("blk.1.engram_gate.weight")
        .unwrap();
    let expected_gate: Vec<_> = (0..128)
        .map(|i| {
            if i % 2 == 0 {
                262144.0
            } else {
                2.0_f32.powi(-39)
            }
        })
        .collect();
    assert_eq!(gate, expected_gate);
    let table = gguf
        .read_tensor_f32_host("per_layer_token_embd.weight")
        .unwrap();
    let expected_table: Vec<_> = [
        f32::from_bits(1 << 16),
        1.0 / 512.0,
        f32::from_bits(237 << 23),
    ]
    .into_iter()
    .flat_map(|value| vec![value; 32])
    .collect();
    assert_eq!(table, expected_table);
    assert_eq!(
        table
            .iter()
            .zip(&expected_table)
            .filter(|(actual, expected)| !actual.is_finite() && expected.is_finite())
            .count(),
        0
    );
    assert_eq!(
        table
            .iter()
            .zip(&expected_table)
            .filter(|(actual, expected)| **actual == 0.0 && **expected != 0.0)
            .count(),
        0
    );
    let receipt = canonical_receipt(&bundle);
    assert_eq!(receipt.excluded_dspark.tensor_count, 0);
    assert_eq!(receipt.excluded_vision.tensor_count, 3);
    assert_eq!(receipt.peak_chunk_bound.max_f16_roundtrip_f32_bytes, 0);
}

#[test]
fn deepseek41_rejects_draft_and_mixed_architectures_before_opening_shards() {
    use crate::core::model_arch::detect_model_arch;
    use crate::input::config_parser::{parse_config, ConfigParseError};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.json");
    let target = "DeepseekV41ForCausalLM";
    let draft = "DFlyDeepseekV41DraftModel";
    let mut config = fixture_config();
    for labels in [
        json!([draft]),
        json!([draft, target]),
        json!([target, draft]),
        json!([target, 1]),
        json!([target, target]),
        json!([]),
        json!(target),
    ] {
        config["architectures"] = labels;
        std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
        assert!(detect_model_arch(&config).is_err());
        assert!(matches!(
            parse_config(&path),
            Err(ConfigParseError::InvalidFieldValue { .. })
        ));
        assert!(
            matches!(HfModelSource::open_with_experiments(dir.path(), true),
                Err(SourceError::InvalidDeepseek41(message)) if message.contains("DeepseekV41ForCausalLM"))
        );
    }
    config["architectures"] = json!([target]);
    config["text_config"]["model_type"] = json!("deepseek_v41_vision");
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    assert!(detect_model_arch(&config).is_err());
    assert!(matches!(
        parse_config(&path),
        Err(ConfigParseError::InvalidFieldValue { .. })
    ));
    assert!(
        matches!(HfModelSource::open_with_experiments(dir.path(), true),
            Err(SourceError::InvalidDeepseek41(message)) if message.contains("text_config.model_type"))
    );
}

#[test]
fn deepseek41_gate_refusal_and_v4_only_names_fail_before_output() {
    let dir = tempfile::tempdir().unwrap();
    let config = fixture_config();
    write_source(
        dir.path(),
        &config,
        &[("norm.weight".into(), Dtype::F32, vec![1], vec![0; 4])],
    );
    assert!(matches!(
        HfModelSource::open_with_experiments(dir.path(), false),
        Err(SourceError::UnsafeExperimentsRequired {
            architecture: "deepseek_v41"
        })
    ));
    for name in [
        "hc_head_fn",
        "layers.0.ffn.gate.tid2eid",
        "layers.0.attn.compressor.ape",
        "layers.0.attn.indexer.compressor.wkv.weight",
    ] {
        write_source(
            dir.path(),
            &config,
            &[(name.into(), Dtype::F32, vec![1], vec![0; 4])],
        );
        assert!(
            matches!(
                HfModelSource::open_with_experiments(dir.path(), true),
                Err(SourceError::InvalidDeepseek41(_))
            ),
            "{name}"
        );
    }
}

#[test]
fn deepseek41_real_shape_gate_has_zero_intermediate_range_loss_and_is_elementwise() {
    let dir = tempfile::tempdir().unwrap();
    let config: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/deepseek41/config.json"
    ))
    .unwrap();
    let values: Vec<_> = (0..4 * 5120)
        .map(|i| {
            if i % 2 == 0 {
                131072.0
            } else {
                2.0_f32.powi(-40)
            }
        })
        .collect();
    write_source(
        dir.path(),
        &config,
        &[
            (
                "layers.1.engram.q_weight".into(),
                Dtype::BF16,
                vec![4, 5120],
                bf16_data(values.clone()),
            ),
            (
                "layers.1.engram.k_weight".into(),
                Dtype::BF16,
                vec![4, 5120],
                bf16_data(vec![2.0; 4 * 5120]),
            ),
        ],
    );
    let source = HfModelSource::open_with_experiments(dir.path(), true).unwrap();
    let gate = source
        .materialize_tensor("layers.1.engram.q_weight")
        .unwrap();
    assert_eq!(gate.shape, [4, 5120]);
    let expected: Vec<_> = values.iter().map(|value| value * 2.0).collect();
    assert_eq!(gate.data, expected);
    let overflows = gate.data.iter().filter(|value| !value.is_finite()).count();
    let underflows = gate
        .data
        .iter()
        .zip(expected)
        .filter(|(value, expected)| **value == 0.0 && *expected != 0.0)
        .count();
    assert_eq!((overflows, underflows), (0, 0));
}

#[test]
fn deepseek41_packed_metadata_and_bounded_table_rows_preserve_source_bytes() {
    let dir = tempfile::tempdir().unwrap();
    write_source(dir.path(), &fixture_config(), &synthetic_source());
    let source = HfModelSource::open_with_experiments(dir.path(), true).unwrap();
    let expert = source
        .raw_source_tensor("layers.1.ffn.experts.0.w1.weight")
        .unwrap();
    assert_eq!(expert.source_dtype, SourceDtype::Mxfp4E2M1);
    assert_eq!(expert.logical_shape, [32, 32]);
    assert_eq!(expert.bytes.read_range(0..expert.bytes.len()).unwrap(), vec![0x21; 512]);
    assert_eq!(expert.scales.unwrap().shape, [32, 1]);
    let scales = expert.scales.unwrap().bytes;
    assert_eq!(scales.read_range(0..scales.len()).unwrap(), vec![127; 32]);
    assert_eq!(expert.scale_block, Some((1, 32)));
    for (row, value) in [
        f32::from_bits(1 << 16),
        1.0 / 512.0,
        f32::from_bits(237 << 23),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            source
                .materialize_tensor_rows("layers.1.engram.embed.weight", row..row + 1)
                .unwrap(),
            vec![value; 32]
        );
    }
}

#[test]
fn deepseek41_rejects_unpaired_gate_and_unsafe_fp8_scale_range() {
    let dir = tempfile::tempdir().unwrap();
    write_source(
        dir.path(),
        &fixture_config(),
        &[(
            "layers.1.engram.q_weight".into(),
            Dtype::BF16,
            vec![4, 32],
            bf16_data(vec![1.0; 128]),
        )],
    );
    assert!(matches!(
        HfModelSource::open_with_experiments(dir.path(), true),
        Err(SourceError::InvalidDeepseek41(_))
    ));
    for exponent in [2, 247, 255] {
        write_source(
            dir.path(),
            &fixture_config(),
            &[
                (
                    "layers.1.engram.embed.weight".into(),
                    Dtype::F8_E4M3,
                    vec![1, 32],
                    vec![1; 32],
                ),
                (
                    "layers.1.engram.embed.scale".into(),
                    Dtype::F8_E8M0,
                    vec![1, 1],
                    vec![exponent],
                ),
            ],
        );
        let source = HfModelSource::open_with_experiments(dir.path(), true).unwrap();
        assert!(matches!(
            source.materialize_tensor_rows("layers.1.engram.embed.weight", 0..1),
            Err(SourceError::InvalidDeepseek41(_))
        ));
    }
}

#[test]
fn deepseek41_embedded_jinja_reproduces_five_official_goldens_with_preparsed_arguments() {
    use sha1::{Digest, Sha1};

    // Flash-1214 and the previous template produce identical text for all five cases.
    let mut hash = Sha1::new();
    hash.update(format!("blob {}\0", arch::CHAT_TEMPLATE.len()));
    hash.update(arch::CHAT_TEMPLATE.as_bytes());
    assert_eq!(
        hex::encode(hash.finalize()),
        "5498381d08fde2c6fcec130b64e887be3643e99d"
    );

    // Rendering is a test-only interoperability oracle. No conversion or
    // hf2q inference path evaluates the embedded template.
    let mut env = crate::serve::build_chat_template_env(crate::serve::RaisePolicy::Strict);
    env.add_template("deepseek41", arch::CHAT_TEMPLATE).unwrap();
    let template = env.get_template("deepseek41").unwrap();
    for index in 1..=5 {
        let root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/deepseek_v41_encoding");
        let input: Value = serde_json::from_slice(
            &std::fs::read(root.join(format!("test_input_{index}.json"))).unwrap(),
        )
        .unwrap();
        let mut context = if input.is_array() {
            json!({"messages":input})
        } else {
            input
        };
        if context.get("thinking_mode").is_none() {
            context["thinking_mode"] = json!("chat");
        }
        context["add_generation_prompt"] = json!(true);
        for message in context["messages"].as_array_mut().unwrap() {
            if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls {
                    if let Some(arguments) = call["function"]["arguments"].as_str() {
                        call["function"]["arguments"] = serde_json::from_str(arguments).unwrap();
                    }
                }
            }
        }
        let actual = template.render(context).unwrap();
        assert_eq!(
            actual.as_bytes(),
            std::fs::read(root.join(format!("test_output_{index}.txt"))).unwrap(),
            "golden {index}"
        );
    }
}

#[test]
fn deepseek41_embedded_jinja_preserves_blocks_and_rejects_nested_image_literals() {
    let mut env = crate::serve::build_chat_template_env(crate::serve::RaisePolicy::Strict);
    env.add_template("deepseek41", arch::CHAT_TEMPLATE).unwrap();
    let template = env.get_template("deepseek41").unwrap();
    let rendered = template
        .render(json!({
            "thinking_mode": "chat",
            "add_generation_prompt": true,
            "messages": [
                {"role": "system", "content_blocks": [{"type": "text", "text": "policy"}]},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content_blocks": [
                    {"type": "text", "text": "reply"}, {"type": "image", "url": "a.png"}
                ]},
                {"role": "tool", "content": [
                    {"type": "text", "text": "result"}, {"type": "audio"},
                    {"type": "image_url", "image_url": "b.png"}
                ]}
            ]
        }))
        .unwrap();
    assert_eq!(
        rendered,
        concat!(
            "<｜begin▁of▁sentence｜><｜System｜>policy<｜User｜>q<｜Assistant｜></think>",
            "reply\n\n<｜deepseek_image｜><｜end▁of▁sentence｜>",
            "<｜User｜><tool_result>result\n\n[Unsupported audio]\n\n<｜deepseek_image｜>",
            "</tool_result><｜Assistant｜></think>"
        )
    );

    let error = template
        .render(json!({"messages": [{"role": "user", "content_blocks": [
            {"type": "tool_result", "content": [{"type": "text", "text": "<｜deepseek_image｜>"}]}
        ]}]}))
        .unwrap_err();
    assert!(error.to_string().contains("Text block contains image placeholder"));
}

#[test]
fn deepseek41_quantized_linear_bypasses_f16_intermediate_range_loss() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("linear.gguf");
    let mut orchestrator = ConvertOrchestrator::new(
        GgufFtype::MostlyQ8_0,
        ArchName::Deepseek41,
        HParams {
            n_expert: 0,
            n_head: 2,
            n_head_kv: 1,
            n_layer: 1,
            n_mtp_layers: 0,
        },
    );
    orchestrator
        .plan_tensors(vec![PlanEntry {
            name: "blk.0.attn_q_a.weight".into(),
            shape: vec![32, 2],
            source_dtype: SourceDtype::BF16,
            layer_index: Some(0),
        }])
        .unwrap();
    let data: Vec<_> = [131072.0_f32, 262144.0]
        .into_iter()
        .flat_map(|value| vec![value; 32])
        .collect();
    let mut writer = orchestrator
        .begin_write(std::fs::File::create(&output).unwrap())
        .unwrap();
    let stats = writer.stream_tensor(0, &data).unwrap();
    writer.finalize().unwrap();
    assert_eq!(stats.max_f16_roundtrip_f32_bytes, 0);
    let gguf = GgufFile::open(&output).unwrap();
    let actual = gguf.read_tensor_f32_host("blk.0.attn_q_a.weight").unwrap();
    for (&actual, &expected) in actual.iter().zip(&data) {
        assert!(actual.is_finite() && (actual - expected).abs() / expected < 0.01);
    }
}

#[test]
fn deepseek41_official_metadata_preserves_43_ratios_with_40_base_blocks() {
    let mut config: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/deepseek41/config.json"
    ))
    .unwrap();
    config["text_config"]["engram_layer_ids"] = json!([]);
    let metadata = arch::metadata::build_metadata(
        &config,
        Path::new("."),
        0,
        None,
        None,
        Some("DeepSeek-V4.1-Flash-1214"),
    )
    .unwrap();
    let map: std::collections::HashMap<_, _> = metadata.into_iter().collect();
    assert_eq!(map.get("deepseek41.block_count"), Some(&MetaValue::U32(40)));
    let MetaValue::ArrayU32(ratios) = &map["deepseek41.attention.compress_ratios"] else {
        panic!("ratios must be UINT32 array");
    };
    assert_eq!(
        ratios,
        &vec![
            0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0
        ]
    );
    assert_eq!(
        map.get("deepseek41.hash_layer_count"),
        Some(&MetaValue::U32(0))
    );
    assert!(!map.contains_key("deepseek41.embedding_length_out"));
    assert!(!map.contains_key("deepseek41.ple.layers"));
}

#[test]
fn deepseek41_dense_fp8_partial_blocks_use_exact_32_by_32_scale_geometry() {
    let dir = tempfile::tempdir().unwrap();
    let name = "layers.1.attn.wq_a.weight";
    let mut tensors = vec![
        (
            name.into(),
            Dtype::F8_E4M3,
            vec![33, 65],
            vec![0x38; 33 * 65],
        ),
        (
            "layers.1.attn.wq_a.scale".into(),
            Dtype::F8_E8M0,
            vec![2, 3],
            vec![127, 128, 129, 130, 131, 132],
        ),
    ];
    write_source(dir.path(), &fixture_config(), &tensors);
    let source = HfModelSource::open_with_experiments(dir.path(), true).unwrap();
    let decoded = source.materialize_tensor(name).unwrap();
    for row in 0..33 {
        for col in 0..65 {
            assert_eq!(
                decoded.data[row * 65 + col],
                2.0_f32.powi((row / 32 * 3 + col / 32) as i32)
            );
        }
    }
    tensors[1].2 = vec![1, 6];
    write_source(dir.path(), &fixture_config(), &tensors);
    assert!(matches!(
        HfModelSource::open_with_experiments(dir.path(), true),
        Err(SourceError::InvalidDeepseek41(_))
    ));
}

#[test]
fn deepseek41_input_metadata_uses_text_config_not_wrapper_geometry() {
    let dir = tempfile::tempdir().unwrap();
    let mut config: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/deepseek41/config.json"
    ))
    .unwrap();
    config["hidden_size"] = json!(7);
    config["num_hidden_layers"] = json!(9);
    write_source(
        dir.path(),
        &config,
        &[("norm.weight".into(), Dtype::F32, vec![1], vec![0; 4])],
    );
    let parsed =
        crate::input::config_parser::parse_config(&dir.path().join("config.json")).unwrap();
    assert_eq!(parsed.model_type, "deepseek_v41");
    assert_eq!(parsed.hidden_size, 5120);
    assert_eq!(parsed.num_layers, 40);
    assert_eq!(parsed.num_experts, Some(384));
    assert_eq!(parsed.dtype, "bfloat16");
    config.as_object_mut().unwrap().remove("text_config");
    write_source(
        dir.path(),
        &config,
        &[("norm.weight".into(), Dtype::F32, vec![1], vec![0; 4])],
    );
    assert!(matches!(
        crate::input::config_parser::parse_config(&dir.path().join("config.json")),
        Err(crate::input::config_parser::ConfigParseError::MissingField{field}) if field=="text_config"
    ));
}

#[test]
fn deepseek41_engram_table_plan_concatenates_distinct_layer_extents_and_refuses_missing_tables() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = fixture_config();
    config["text_config"]["engram_layer_ids"] = json!([0, 1]);
    config["text_config"]["engram_num_embeddings"] = json!([3, 5]);
    let tensors = vec![
        (
            "layers.1.engram.embed.weight".into(),
            Dtype::F8_E4M3,
            vec![5, 32],
            vec![1; 160],
        ),
        (
            "layers.1.engram.embed.scale".into(),
            Dtype::F8_E8M0,
            vec![5, 1],
            vec![127; 5],
        ),
        (
            "layers.0.engram.embed.weight".into(),
            Dtype::F8_E4M3,
            vec![3, 32],
            vec![0x38; 96],
        ),
        (
            "layers.0.engram.embed.scale".into(),
            Dtype::F8_E8M0,
            vec![3, 1],
            vec![127; 3],
        ),
    ];
    write_source(dir.path(), &config, &tensors);
    let source = HfModelSource::open_with_experiments(dir.path(), true).unwrap();
    let mut metas: Vec<_> = source.tensor_metas().collect();
    metas.sort_by(|left, right| right.name.cmp(&left.name));
    let plan = build_convert_plan(ArchName::Deepseek41, &config, metas, &[]).unwrap();
    let [PlanStep::Concatenated {
        gguf_shape,
        member_hf_names,
        ..
    }] = plan.steps.as_slice()
    else {
        panic!("expected one concatenated table");
    };
    assert_eq!(gguf_shape, &[32, 8]);
    assert_eq!(
        member_hf_names,
        &[
            "layers.0.engram.embed.weight",
            "layers.1.engram.embed.weight"
        ]
    );
    // Keep the explicit one-row streaming boundary independently of the
    // production caller, but exercise the real split sink rather than a
    // V4.1 single-file writer.
    let streamed = tempfile::tempdir().unwrap();
    let mut orchestrator = ConvertOrchestrator::new(
        GgufFtype::AllF32,
        ArchName::Deepseek41,
        HParams {
            n_expert: 0,
            n_head: 2,
            n_head_kv: 1,
            n_layer: 2,
            n_mtp_layers: 0,
        },
    );
    orchestrator
        .plan_tensors(plan.steps.iter().map(PlanStep::plan_entry).collect())
        .unwrap();
    let prepared = orchestrator
        .prepare_split_write("table-rows", 50_000_000_000)
        .unwrap();
    let first_shard = streamed.path().join(prepared.members()[0].name());
    let mut writer = prepared.begin_write(streamed.path()).unwrap();
    writer.begin_tensor_chunks(0).unwrap();
    for name in member_hf_names {
        let rows = source.raw_source_tensor(name).unwrap().logical_shape[0];
        for row in 0..rows {
            writer
                .stream_tensor_chunk(
                    0,
                    &source.materialize_tensor_rows(name, row..row + 1).unwrap(),
                )
                .unwrap();
        }
    }
    let stats = writer.finish_tensor_chunks(0).unwrap();
    writer.finalize().unwrap();
    assert_eq!(stats.max_chunk_elements, 32);
    let streamed_values = GgufFile::open(&first_shard).unwrap()
        .read_tensor_f32_host("per_layer_token_embd.weight").unwrap();
    assert_eq!(&streamed_values[..96], vec![1.0; 96]);
    assert_eq!(&streamed_values[96..], vec![1.0 / 512.0; 160]);
    write_tokenizer(dir.path());
    let output = dir.path().join("tables.hf2q.json");
    run_convert(ConvertArgs {
        hf_dir: dir.path().into(),
        selector: QuantSelector::Standard(GgufFtype::AllF32),
        output: output.clone(),
        no_clobber: false,
        dry_run: false,
        imatrix: None,
        imatrix_corpus: None,
        imatrix_out: None,
        imatrix_n_ctx: None,
        mode: ConvertMode::TextOnly,
        remote_source: None,
    })
    .unwrap();
    let (_, gguf) = open_split(&output);
    let values = gguf
        .read_tensor_f32_host("per_layer_token_embd.weight")
        .unwrap();
    assert_eq!(&values[..96], vec![1.0; 96]);
    assert_eq!(&values[96..], vec![1.0 / 512.0; 160]);
    let missing: Vec<_> = source
        .tensor_metas()
        .filter(|meta| meta.name.starts_with("layers.1."))
        .collect();
    assert!(matches!(
        build_convert_plan(ArchName::Deepseek41, &config, missing, &[]),
        Err(ConvertError::Source(SourceError::InvalidDeepseek41(_)))
    ));
}

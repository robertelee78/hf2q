use std::fs::File;

use mlx_native::gguf::GgufFile;
use sha2::{Digest, Sha256};

use super::super::tests::open_fixture;
use crate::backends::gguf::{types::MetaValue as M, writer::GgufWriter};
use crate::inference::models::deepseek4::{
    residency_tests::{metadata, tiny_config},
    tokenizer::build_tokenizer_from_gguf,
    weights::{required_tensor_specs, validate_tensor_catalog, TensorRole, WeightCatalogError},
    Deepseek4Config, Deepseek4Model, Deepseek4Variant,
};
use crate::quantize::ggml_quants::GgmlType;

// Production cache geometry with a small, many-to-one token map. Build it
// through the regular metadata parser so layer ownership is not hand-wired.
pub(crate) fn cache_config() -> Deepseek4Config {
    let mut kv = fixture();
    let mut ratios = vec![0; 43];
    ratios[2..20].fill(2);
    ratios[20..40].fill(1);
    for (suffix, value) in [
        ("block_count", M::U32(40)),
        ("embedding_length", M::U32(5120)),
        ("context_length", M::U32(1 << 20)),
        ("swiglu_clamp_exp", M::ArrayF32(vec![10.0; 40])),
        ("swiglu_clamp_shexp", M::ArrayF32(vec![10.0; 40])),
        ("attention.key_length", M::U32(512)),
        ("attention.value_length", M::U32(512)),
        ("attention.indexer.head_count", M::U32(32)),
        ("attention.indexer.key_length", M::U32(128)),
        ("attention.indexer.top_k", M::U32(512)),
        ("attention.compress_ratios", M::ArrayU32(ratios)),
        ("attention.kv_source_layers", M::ArrayU32(vec![2, 8, 14, 20])),
        ("attention.indexer.source_layers", M::ArrayU32(vec![2, 8, 14, 20, 24, 28, 32, 36])),
        ("attention.indexer.candidate_source_layer", M::U32(20)),
        ("attention.indexer.candidate_block_size", M::U32(8)),
        ("attention.indexer.candidate_top_k_blocks", M::U32(2048)),
        ("ple.layers", M::ArrayU32(vec![1, 14])),
        ("ple.ngram_size", M::U32(4)),
        ("ple.layer_multipliers", M::ArrayU64(vec![1, 3, 5, 7, 9, 11, 13, 15])),
        ("ple.head_offsets", M::ArrayU64(vec![0, 5, 10, 15, 20, 25])),
        ("ple.head_vocab_sizes", M::ArrayU64(vec![5; 6])),
    ] {
        let key = format!("deepseek41.{suffix}");
        kv.retain(|(k, _)| *k != key);
        kv.push((key, value));
    }
    let (_dir, gguf) = open_fixture(&kv);
    Deepseek4Model::load_config_only(&gguf).unwrap()
}

// B3's eight-layer schedule with a reduced matrix width for real GGUF I/O.
fn fixture() -> Vec<(String, M)> {
    let mut cfg = tiny_config();
    cfg.num_hidden_layers = 8;
    cfg.hidden_size = 32;
    cfg.index_head_dim = 32;
    cfg.hash_layer_count = 0;
    cfg.swiglu_clamp_experts = vec![10.0; 8];
    cfg.swiglu_clamp_shared = vec![10.0; 8];
    let mut kv = metadata(&cfg);
    kv.retain(|(k, _)| k != "deepseek4.embedding_length_out");
    for (key, value) in &mut kv {
        if key == "general.architecture" {
            *value = M::String("deepseek41".into());
        } else if key == "deepseek4.attention.compress_ratios" {
            *key = "deepseek41.attention.compress_ratios".into();
            *value = M::ArrayU32(vec![0, 0, 2, 2, 2, 1, 1, 1, 0, 0, 0]);
        } else {
            *key = key.replacen("deepseek4.", "deepseek41.", 1);
        }
    }
    kv.extend(
        [
            ("attention.kv_source_layers", M::ArrayU32(vec![2, 5])),
            (
                "attention.indexer.source_layers",
                M::ArrayU32(vec![2, 4, 5, 6, 7]),
            ),
            ("attention.indexer.candidate_source_layer", M::I32(5)),
            ("attention.indexer.candidate_block_size", M::U32(2)),
            ("attention.indexer.candidate_top_k_blocks", M::U32(1)),
            ("ple.layers", M::ArrayU32(vec![1, 5])),
            ("ple.ngram_size", M::U32(2)),
            ("ple.heads_per_ngram", M::U32(1)),
            ("ple.layer_multipliers", M::ArrayU64(vec![1, 3, 5, 7])),
            ("ple.head_offsets", M::ArrayU64(vec![0, 5])),
            ("ple.head_vocab_sizes", M::ArrayU64(vec![5, 7])),
            ("embedding_length_per_layer_input", M::U32(32)),
            ("engram.pad_token_id", M::U32(2)),
            ("engram.compressed_vocab_size", M::U32(16)),
            (
                "engram.token_map",
                M::ArrayI32((0..32).map(|i| i % 16).collect()),
            ),
        ]
        .map(|(suffix, value)| (format!("deepseek41.{suffix}"), value)),
    );
    kv
}

#[test]
fn refuses_inconsistent_sources_drafts_and_engram_before_loading() {
    for (suffix, bad) in [
        ("hash_layer_count", M::U32(1)),
        (
            "attention.compress_ratios",
            M::ArrayU32(vec![0, 0, 2, 2, 2, 1, 1, 1]),
        ),
        (
            "attention.compress_ratios",
            M::ArrayU32(vec![0, 0, 4, 2, 2, 1, 1, 1, 0, 0, 0]),
        ),
        (
            "attention.compress_ratios",
            M::ArrayU32(vec![0, 0, 2, 2, 2, 1, 1, 1, 0, 1, 0]),
        ),
        ("attention.kv_source_layers", M::ArrayU32(vec![2, 2, 5])),
        ("attention.kv_source_layers", M::ArrayU32(vec![2, 5, 6])),
        (
            "attention.indexer.source_layers",
            M::ArrayU32(vec![2, 4, 6]),
        ),
        (
            "attention.indexer.source_layers",
            M::ArrayU32(vec![1, 2, 5]),
        ),
        (
            "attention.indexer.source_layers",
            M::ArrayU32(vec![2, 5, 8]),
        ),
        ("attention.indexer.candidate_source_layer", M::I32(4)),
        ("attention.indexer.candidate_source_layer", M::I32(-1)),
        ("attention.indexer.candidate_block_size", M::U32(0)),
        ("attention.indexer.candidate_top_k_blocks", M::U32(u32::MAX)),
        ("ple.layers", M::ArrayU32(vec![1, 8])),
        ("ple.head_offsets", M::ArrayU64(vec![0, 4])),
        ("embedding_length_per_layer_input", M::U32(0)),
        ("engram.token_map", M::ArrayI32(vec![0; 31])),
        ("engram.token_map", M::ArrayI32(vec![16; 32])),
    ] {
        let mut kv = fixture();
        let key = format!("deepseek41.{suffix}");
        kv.iter_mut().find(|(k, _)| k == &key).unwrap().1 = bad;
        let (_dir, gguf) = open_fixture(&kv);
        assert!(
            Deepseek4Model::load_config_only(&gguf).is_err(),
            "accepted {key}"
        );
    }
}

#[test]
fn shared_indices_and_kv_have_distinct_publishers() {
    use crate::inference::models::deepseek4::layer_plan::{
        ActivationQuant::*, Compressor1017::*, LayerPlan, PreMix, SharedAttention, Source::*,
    };
    let (_dir, gguf) = open_fixture(&fixture());
    let cfg = Deepseek4Model::load_config_only(&gguf).unwrap();
    let expected = [
        None,
        None,
        Some((Gated, Produce, Produce, None)),
        Some((Gated, Reuse(2), Reuse(2), None)),
        Some((Gated, Reuse(2), Produce, None)),
        Some((Projection, Produce, Produce, Some(Produce))),
        Some((Projection, Reuse(5), Produce, Some(Reuse(5)))),
        Some((Projection, Reuse(5), Produce, Some(Reuse(5)))),
    ];
    assert_eq!(cfg.layer_plans.len(), expected.len());
    for (layer, row) in expected.into_iter().enumerate() {
        let plan = cfg.layer_plans[layer];
        assert!(cfg.route0731(layer).is_err());
        let attention = row.map(|(compressor, kv, index, candidates)| SharedAttention {
            compressor,
            kv,
            index,
            candidates,
        });
        assert_eq!(
            plan,
            LayerPlan::Flash1017 {
                attention,
                engram_slot: [1, 5].iter().position(|&id| id == layer),
            }
        );
        let quant = plan.numerics();
        assert!(!quant.per_head_q_norm);
        assert_eq!(quant.pre_mix, PreMix::Carried);
        assert_eq!(quant.window_kv, Fp8Block32);
        assert_eq!(quant.before_wo_a, Some(Fp8Block32));
        assert_eq!(quant.low_precision_linear_input, Some(Fp8Block32));
        let owns = matches!(layer, 2 | 5);
        assert_eq!(quant.compressed_kv, owns.then_some(Fp4Block16E4m3Scale));
        assert_eq!(quant.index_key, owns.then_some(Mxfp4Block32));
        assert_eq!(
            quant.index_query,
            matches!(layer, 2 | 4..=7).then_some(Mxfp4Block32)
        );
    }
}

#[test]
fn architecture_not_a_similar_name_or_a_legacy_key_selects_the_variant() {
    let mut kv = fixture();
    let (_dir, gguf) = open_fixture(&kv);
    let cfg = Deepseek4Model::load_config_only(&gguf).unwrap();
    assert_eq!(
        cfg.layer_plans
            .iter()
            .map(|plan| plan.ratio())
            .collect::<Vec<_>>(),
        [0, 0, 2, 2, 2, 1, 1, 1]
    );
    assert!(matches!(cfg.variant, Deepseek4Variant::V41Flash1017(_)));
    let error = Deepseek4Model::load_from_gguf(&gguf).err().unwrap();
    assert!(error.to_string().contains("0731 execution path"));
    for arch in ["deepseek4", "deepseek41-extra", "deepseek_v41"] {
        kv.iter_mut()
            .find(|(k, _)| k == "general.architecture")
            .unwrap()
            .1 = M::String(arch.into());
        let (_dir, wrong) = open_fixture(&kv);
        assert!(Deepseek4Model::load_config_only(&wrong).is_err());
    }
}

#[test]
fn exact_source_owners_and_projection_storage() {
    let kv = fixture();
    let (_dir, header) = open_fixture(&kv);
    let cfg = Deepseek4Config::from_gguf(&header).unwrap();
    let specs = required_tensor_specs(&cfg);
    for (suffix, owners) in [
        ("attn_compressor_gate.weight", &[2][..]),
        ("attn_compressor_kv.weight", &[2, 5]),
        ("attn_compressor_norm.weight", &[2, 5]),
        ("indexer.attn_k.weight", &[2, 5]),
        ("indexer.k_norm.weight", &[2, 5]),
        ("indexer.attn_q_b.weight", &[2, 4, 5, 6, 7]),
        ("indexer.proj.weight", &[2, 4, 5, 6, 7]),
        ("engram_kv.weight", &[1, 5]),
        ("engram_gate.weight", &[1, 5]),
        ("exp_probs_b_vl.bias", &[0, 1, 2, 3, 4, 5, 6, 7]),
    ] {
        let names: Vec<_> = specs
            .iter()
            .filter(|s| s.name.ends_with(suffix))
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(
            names,
            owners
                .iter()
                .map(|i| format!("blk.{i}.{suffix}"))
                .collect::<Vec<_>>()
        );
    }
    for forbidden in ["output_hc_", "tid2eid", "_ape.", "indexer_compressor"] {
        assert!(!specs.iter().any(|s| s.name.contains(forbidden)));
    }
    for (storage, lossless) in [
        (GgmlType::Q8_0, false),
        (GgmlType::BF16, false),
        (GgmlType::F16, false),
        (GgmlType::F32, false),
        (GgmlType::F32, true),
    ] {
        let mut kv = kv.clone();
        if lossless {
            kv.push(("hf2q.quantization.profile".into(), M::String("deepseek41-mxfp4-lossless".into())));
        }
        let mut file = tempfile::tempfile().unwrap();
        let mut writer = GgufWriter::new(&mut file);
        writer
            .write_header(specs.len() as u64, kv.len() as u64)
            .unwrap();
        for (key, value) in &kv {
            writer.write_metadata_kv(key, value).unwrap();
        }
        let mut sizes = Vec::new();
        for spec in &specs {
            let dims: Vec<_> = spec.shape.iter().rev().map(|&n| n as u64).collect();
            let ty = match spec.role {
                TensorRole::RawMatrix => storage,
                TensorRole::ElementwiseF32 => GgmlType::F32,
                TensorRole::IntegerLookupI32 => panic!("unexpected hash routing"),
            };
            writer.reserve_tensor_info(&spec.name, &dims, ty).unwrap();
            sizes.push(
                ty.row_size(dims[0] as usize)
                    * spec.shape[..spec.shape.len() - 1].iter().product::<usize>(),
            );
        }
        writer.pad_to_alignment().unwrap();
        for (index, size) in sizes.into_iter().enumerate() {
            writer.stream_tensor_payload(index, &vec![0; size]).unwrap();
        }
        writer.finalize().unwrap();
        let gguf = GgufFile::from_file(file).unwrap();
        let result = validate_tensor_catalog(&gguf, &cfg);
        if lossless {
            // A label alone cannot turn all-F32 matrices into an MXFP4 artifact.
            assert!(matches!(result, Err(WeightCatalogError::ProfileStorage { .. })));
        } else if matches!(storage, GgmlType::F16 | GgmlType::F32) {
            assert!(matches!(
                result,
                Err(WeightCatalogError::ProjectionStorage { .. })
            ));
        } else {
            assert_eq!(result.unwrap().len(), 227);
        }
    }
}

#[test]
fn tokenizer_requires_both_atoms_even_when_the_literal_is_in_the_vocabulary() {
    let mut tokens = vec![String::new(); 129_280];
    tokens[128_799] = "<｜System｜>".into();
    tokens[129_264] = "<｜deepseek_image｜>".into();
    let mut types = vec![1; tokens.len()];
    types[128_799] = 3;
    let kv = [
        (
            "general.architecture".into(),
            M::String("deepseek41".into()),
        ),
        ("tokenizer.ggml.pre".into(), M::String("joyai-llm".into())),
        ("tokenizer.ggml.model".into(), M::String("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), M::ArrayString(tokens)),
        ("tokenizer.ggml.token_type".into(), M::ArrayI32(types)),
        ("tokenizer.ggml.merges".into(), M::ArrayString(vec![])),
    ];
    let (_dir, gguf) = open_fixture(&kv);
    let error = build_tokenizer_from_gguf(&gguf).unwrap_err().to_string();
    assert!(error.contains("129264"), "{error}");
}

#[test]
#[ignore = "pinned Unsloth metadata member and independently verified C3 target; headers only"]
fn real_v41_metadata_and_directory() {
    let path = std::env::var_os("HF2Q_V41_METADATA_GGUF").unwrap();
    let mut source = File::open(path).unwrap();
    let mut hash = Sha256::new();
    assert_eq!(std::io::copy(&mut source, &mut hash).unwrap(), 5_780_868);
    assert_eq!(
        hex::encode(hash.finalize()),
        "5197c309479c7be06e3612dc696d7f18e13e5942cfe52e70c3c586b7e585a5ac"
    );
    let foreign = GgufFile::from_file(source).unwrap();
    let owned = GgufFile::from_file(
        File::open(std::env::var_os("HF2Q_DSPARK_TARGET_GGUF").unwrap()).unwrap(),
    )
    .unwrap();
    let cfg = Deepseek4Model::load_config_only(&foreign).unwrap();
    assert_eq!(cfg, Deepseek4Model::load_config_only(&owned).unwrap());
    let mut specs = validate_tensor_catalog(&owned, &cfg).unwrap();
    assert_eq!(specs.len(), 1043);
    // Independent sorted name:outer,shape LF from the four body directories
    // at unsloth/DeepSeek-V4.1-Flash-1017-GGUF 8a6ec9cf118e785a362ea94ee123c61c70553be6.
    specs.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    let mut hash = Sha256::new();
    for spec in specs {
        let shape = spec
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        hash.update(format!("{}:{shape}\n", spec.name));
    }
    assert_eq!(
        hex::encode(hash.finalize()),
        "87e96bf6ff8306581c5b77eecea771d24b54dde3aba503bfc151fb60d9e9bb61"
    );
    for gguf in [&owned, &foreign] {
        let tokenizer = build_tokenizer_from_gguf(gguf).unwrap();
        let pair = tokenizer
            .encode("<｜System｜><｜deepseek_image｜>", false)
            .unwrap();
        assert_eq!(pair.get_ids(), [128_799, 129_264]);
    }
}

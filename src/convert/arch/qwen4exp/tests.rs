mod source;

use std::collections::BTreeSet;

use clap::Parser;
use serde_json::json;

use super::*;
use super::catalog::Catalog;
use crate::input::config_parser::qwen4::plan;
use crate::arch::ArchRegistry;
use crate::cli::Cli;
use crate::core::model_arch::detect_model_arch;

#[test]
fn exact_hf_pair_cannot_fall_back_to_payload_or_smoke() {
    let registry = ArchRegistry::global();
    let hf = "Qwen4MoeForConditionalGeneration";
    assert_eq!(registry.catalog_by_hf(hf, "qwen4_moe").unwrap().arch, "qwen4exp");
    assert!(registry.get("qwen4exp").is_err());
    assert!(registry.get_by_hf_architecture(hf).is_err());
    for (name, kind) in [
        ("Qwen4ForConditionalGeneration", "qwen4"),
        ("Qwen4ExpForConditionalGeneration", "qwen4_exp"),
        ("Qwen4MoeForCausalLM", "qwen4_moe"),
        ("Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe"),
    ] {
        assert!(registry.catalog_by_hf(name, kind).is_none());
        for config in [
            json!({"architectures": [hf], "model_type": kind}),
            json!({"architectures": [name], "model_type": "qwen4_moe"}),
        ] {
            assert!(detect_model_arch(&config).unwrap_err().observed.contains("catalog-only"));
            assert!(crate::input::config_parser::qwen4::parse(&serde_json::to_vec(&config).unwrap()).is_err());
        }
    }
}

#[test]
fn catalog_mode_refuses_conversion_and_serving_options() {
    for argv in [
        vec!["hf2q", "convert", "./source", "--experimental-catalog", "qwen4exp", "-o", "out.gguf"],
        vec!["hf2q", "convert", "--repo", REPOSITORY, "--experimental-catalog", "qwen4exp"],
        vec!["hf2q", "info", "--model", "./source", "--experimental-catalog", "qwen4exp", "--ctx", "1024"],
    ] {
        assert!(Cli::try_parse_from(argv).is_err());
    }
}

#[test]
fn b1_inventory_and_numeric_partitions() {
    let catalog = Catalog::new(&plan()).unwrap();
    let sources = catalog.sources().unwrap();
    assert_eq!(sources.len(), 1466);
    assert_eq!(sources.keys().filter(|s| s.starts_with("mtp.")).count(), 31);
    assert_eq!(sources.keys().filter(|s| s.starts_with("model.visual.")).count(), 333);
    let mut bytes = 0;
    let mut controls = 0;
    for (name, (shape, dtype)) in sources {
        let width = match dtype {
            "I64" => {
                assert!(name.starts_with("model.language_model.layers.1.ple.ple_embedding."));
                controls += 1;
                8
            }
            "BF16" => 2,
            _ => panic!("unexpected dtype {dtype}"),
        };
        bytes += shape.iter().product::<usize>() * width;
    }
    assert_eq!(bytes, 113_646_523_896);
    assert_eq!(controls, 3);
    let mut outputs = BTreeSet::new();
    for mapping in catalog.text.iter().chain(&catalog.vision) {
        for tensor in mapping.outputs() {
            assert!(outputs.insert(tensor.name.as_str()), "duplicate {}", tensor.name);
        }
        if let Mapping::Join { sources, output, .. } = mapping {
            if output.name == "per_layer_token_embd.weight" {
                assert_eq!(output.shape, [160003584, 128]);
                assert_eq!(sources.len(), 128);
                for (i, part) in sources.iter().enumerate() {
                    assert!(part.name.ends_with(&format!(".shard_{i}.weight")));
                }
            } else {
                assert_eq!(output.name, "blk.40.nextn.eh_proj.weight");
                assert_eq!(sources[0].name, "mtp.fc_embedding.weight");
                assert_eq!(sources[1].name, "mtp.fc_hidden.weight");
            }
        }
    }
    assert!(outputs.contains("blk.1.ple_norm_key.weight"));
    assert!(!outputs.contains("blk.2.ple_norm_key.weight"));
    assert!(outputs.contains("blk.40.indexer.k_proj.weight"));
    assert!(!outputs.contains("blk.40.ssm_a"));
    assert_eq!(outputs.len(), 912 + 334);
}

#[test]
fn integer_controls_reproduce_b2_media_rows() {
    // scripts/fixtures/adr069-oracle{,-review}.json: first image/video,
    // most recent token first; neither uses the substituted visual embedding.
    for (ids, expected) in [
        ([248056u64, 248053, 13], [2433580, 11376343, 26914930, 32304218, 47323920,
            54031752, 60423762, 70685050, 87230083, 93744912, 109709590, 110504452,
            123229065, 139309936, 148741475, 159482638]),
        ([248057, 248053, 71], [3908742, 12654259, 24114780, 31445894, 48407710,
            56442477, 61411659, 74942848, 89090637, 96059160, 103386977, 114637316,
            121302659, 134810523, 140015684, 153515431]),
    ] {
        let mut offset = 0;
        for (i, size) in gguf::VOCAB.into_iter().enumerate() {
            let hash = ids.iter().zip(gguf::MULTIPLIERS).take(2 + i / 8)
                .fold(0, |acc, (id, multiplier)| acc ^ (id * multiplier));
            assert_eq!(offset + hash % size, expected[i]);
            offset += size;
        }
    }
}

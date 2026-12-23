mod publication;
mod source;

use std::collections::BTreeSet;
use std::io::Write;

use clap::Parser;
use serde_json::json;
use tempfile::NamedTempFile;

use super::*;
use crate::arch::ArchRegistry;
use crate::backends::gguf::types::{write_gguf_string, write_metadata_kv, MetaValue as M};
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
    assert_eq!(outputs.len(), 1013 + 334);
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

// Only the header occupies disk blocks. The logical extent is real so the
// same production range checks run without allocating or reading weights.
fn fixture(vision: bool, change: impl FnOnce(&mut Vec<(&'static str, M)>, &mut Vec<catalog::Tensor>)) -> NamedTempFile {
    let catalog = Catalog::new(&plan()).unwrap();
    let mut metadata = gguf::metadata(&catalog, vision);
    let mappings = if vision { &catalog.vision } else { &catalog.text };
    let mut tensors = mappings.iter().flat_map(Mapping::outputs).map(|tensor| catalog::Tensor {
        name: tensor.name.clone(), shape: tensor.shape,
    }).collect::<Vec<_>>();
    change(&mut metadata, &mut tensors);
    let mut bytes = b"GGUF\x03\0\0\0".to_vec();
    bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend((metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        write_metadata_kv(&mut bytes, key, &value).unwrap();
    }
    let mut offset = 0u64;
    for tensor in tensors {
        write_gguf_string(&mut bytes, &tensor.name).unwrap();
        bytes.extend((tensor.shape.len() as u32).to_le_bytes());
        for dim in tensor.shape.iter().rev() {
            bytes.extend((*dim as u64).to_le_bytes());
        }
        bytes.extend(30u32.to_le_bytes()); // BF16
        bytes.extend(offset.to_le_bytes());
        offset += (tensor.shape.iter().product::<usize>() as u64 * 2).next_multiple_of(32);
    }
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(&bytes).unwrap();
    file.as_file().set_len((bytes.len() as u64).next_multiple_of(32) + offset).unwrap();
    file
}

#[test]
fn complete_gguf_and_projector_require_exact_directories() {
    let text = fixture(false, |_, _| {});
    let projector = fixture(true, |_, _| {});
    let report = inspect(text.path(), Some(projector.path())).unwrap();
    assert!(report.contains("1013 text/MTP tensors, 334 projector tensors"));
    let bad_projector = fixture(true, |_, tensors| {
        tensors.retain(|t| t.name != "v.patch_embd.weight.1");
    });
    let error = inspect(text.path(), Some(bad_projector.path())).unwrap_err();
    assert!(format!("{error:#}").contains("v.patch_embd.weight.1"));
    let bad = fixture(false, |_, tensors| {
        tensors.iter_mut().find(|t| t.name == "blk.40.nextn.hnorm.weight").unwrap().shape = &[2048];
    });
    let error = inspect(bad.path(), None).unwrap_err();
    assert!(format!("{error:#}").contains("blk.40.nextn.hnorm.weight"));
    let extra = fixture(false, |_, tensors| {
        tensors.push(catalog::Tensor { name: "output_norm.weight".into(), shape: &[2048] });
    });
    let error = inspect(extra.path(), None).unwrap_err();
    assert!(format!("{error:#}").contains("unexpected Qwen4 GGUF tensor"));
}

#[test]
fn reject_arch_aliases_wrong_geometry_and_rounded_ple_metadata() {
    for (key, value) in [
        ("general.architecture", M::String("qwen35moe".into())),
        ("qwen4exp.expert_count", M::U32(512)),
        ("qwen4exp.rope.dimension_count", M::U32(32)),
        ("qwen4exp.ple.layers", M::ArrayI32(vec![2])),
        ("qwen4exp.attention.compress_ratios", M::ArrayI32(vec![4; 41])),
        ("qwen4exp.ple.layer_multipliers", M::ArrayF32(gguf::MULTIPLIERS.map(|x| x as f32).to_vec())),
        ("qwen4exp.ple.head_offsets", M::ArrayU64(vec![0; 16])),
        ("qwen4exp.ple.video_token_id", M::U32(248056)),
    ] {
        let file = fixture(false, |meta, _| {
            meta.iter_mut().find(|(k, _)| *k == key).unwrap().1 = value;
        });
        let error = inspect(file.path(), None).unwrap_err();
        assert!(format!("{error:#}").contains(key), "{error:#}");
    }
}

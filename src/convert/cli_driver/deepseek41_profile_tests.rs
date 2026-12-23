//! C8a: compare the published text members with the original checkpoint, not
//! the converter's intermediate tensors, quantizer or claimed payload hashes.
use super::mxfp4_tests::{args, source_value};
use super::split_test_support::{evidence_path, stored_evidence};
use super::*;
use crate::core::split_artifact::ResolvedSplitBundle;
use crate::inference::models::deepseek4::{weights, Deepseek4Model};
use mlx_native::GgmlType as NativeType;
use std::os::unix::fs::FileExt;

const LOSSLESS: &str = "deepseek41-mxfp4-lossless";
const REDUCED: &str = "deepseek41-mxfp4";
const TABLE: &str = "per_layer_token_embd.weight";

fn profile_config() -> Value {
    let mut config = fixture_config();
    let text = &mut config["text_config"];
    text["compress_ratios"] = json!([2, 1, 0, 0, 0]);
    text["kv_source_layer_ids"] = json!([0, 1]);
    text["index_source_layer_ids"] = json!([0, 1]);
    text["qk_rope_head_dim"] = json!(16);
    text["q_lora_rank"] = json!(32);
    text["o_lora_rank"] = json!(32);
    text["o_groups"] = json!(1);
    text["index_n_heads"] = json!(2);
    text["index_head_dim"] = json!(32);
    config
}

// Two independent KV/index producers: gated, then projection with Engram.
// Keep the source shapes and consumer names independent of the G1 generator.
fn ordinary_tensors(mut add: impl FnMut(String, String, Vec<usize>)) {
    add(
        "embed.weight".into(),
        "token_embd.weight".into(),
        vec![8, 32],
    );
    add("head.weight".into(), "output.weight".into(), vec![8, 32]);
    add("norm.weight".into(), "output_norm.weight".into(), vec![32]);
    for layer in 0..2 {
        let mut weight = |input: &str, output: &str, shape| {
            add(
                format!("layers.{layer}.{input}"),
                format!("blk.{layer}.{output}.weight"),
                shape,
            );
        };
        for sub in ["attn", "ffn"] {
            for (suffix, shape) in [
                ("fn", vec![24, 128]),
                ("base", vec![24]),
                ("scale", vec![3]),
            ] {
                let name = format!("hc_{sub}_{suffix}");
                weight(&name, &name, shape);
            }
        }
        weight("attn.attn_sink", "attn_sinks", vec![2]);
        weight("attn.q_norm.weight", "attn_q_a_norm", vec![32]);
        weight("attn.wq_b.weight", "attn_q_b", vec![64, 32]);
        weight("attn.wkv.weight", "attn_kv", vec![32, 32]);
        weight("attn.kv_norm.weight", "attn_kv_a_norm", vec![32]);
        weight("attn.wo_a.weight", "attn_output_a", vec![32, 64]);
        weight("attn.wo_b.weight", "attn_output_b", vec![32, 32]);
        weight(
            "attn.compressor.wkv.weight",
            "attn_compressor_kv",
            vec![32, 32],
        );
        weight(
            "attn.compressor.norm.weight",
            "attn_compressor_norm",
            vec![32],
        );
        if layer == 0 {
            weight(
                "attn.compressor.wgate.weight",
                "attn_compressor_gate",
                vec![32, 32],
            );
        } else {
            weight("engram.wkv.weight", "engram_kv", vec![160, 32]);
        }
        weight("attn.indexer.wq_b.weight", "indexer.attn_q_b", vec![64, 32]);
        weight(
            "attn.indexer.weights_proj.weight",
            "indexer.proj",
            vec![2, 32],
        );
        weight("attn.indexer.wk.weight", "indexer.attn_k", vec![32, 32]);
        weight("attn.indexer.k_norm.weight", "indexer.k_norm", vec![32]);
        weight("attn_norm.weight", "attn_norm", vec![32]);
        weight("ffn_norm.weight", "ffn_norm", vec![32]);
        weight("ffn.gate.weight", "ffn_gate_inp", vec![2, 32]);
        weight(
            "ffn.shared_experts.w1.weight",
            "ffn_gate_shexp",
            vec![32, 32],
        );
        weight(
            "ffn.shared_experts.w2.weight",
            "ffn_down_shexp",
            vec![32, 32],
        );
        weight("ffn.shared_experts.w3.weight", "ffn_up_shexp", vec![32, 32]);
        for suffix in ["", "_vl"] {
            add(
                format!("layers.{layer}.ffn.gate.bias{suffix}"),
                format!("blk.{layer}.exp_probs_b{suffix}.bias"),
                vec![2],
            );
        }
    }
}

fn profile_source() -> Vec<SourceTensor> {
    let mut tensors = Vec::new();
    ordinary_tensors(|name, _, shape| {
        let seed = tensors.len();
        let values = (0..shape.iter().product::<usize>()).map(|i| match i {
            0 => 131072.0,
            1 => -2.0_f32.powi(-40),
            _ => ((seed * 7 + i) % 251) as f32 - 125.0,
        });
        let (dtype, data) = if name == "norm.weight" || name.ends_with(".attn.wq_b.weight") {
            // Neither BF16 nor F16 can represent the F32 matrix and norm.
            (
                Dtype::F32,
                values.flat_map(|v| (v + 0.015625).to_le_bytes()).collect(),
            )
        } else {
            (Dtype::BF16, bf16_data(values))
        };
        tensors.push((name, dtype, shape, data));
    });
    for layer in 0..2 {
        for expert in 0..2 {
            for role in 1..=3 {
                let name = format!("layers.{layer}.ffn.experts.{expert}.w{role}");
                let seed = layer * 6 + expert * 3 + role;
                tensors.push((
                    format!("{name}.weight"),
                    Dtype::I8,
                    vec![32, 16],
                    (0..512).map(|i| (i + seed * 37) as u8).collect(),
                ));
                tensors.push((
                    format!("{name}.scale"),
                    Dtype::U8,
                    vec![32, 1],
                    (0..32).map(|i| 124 + ((seed + i) % 21) as u8).collect(),
                ));
            }
        }
    }
    for (name, rows, scales) in [
        ("layers.0.attn.wq_a", 32, vec![143]),
        ("layers.1.attn.wq_a", 32, vec![144]),
        ("layers.1.engram.embed", 3, vec![144, 127, 126]),
    ] {
        tensors.push((
            format!("{name}.weight"),
            Dtype::F8_E4M3,
            vec![rows, 32],
            (0..rows * 32)
                .map(|i| [0x38, 0xbc, 0x01, 0x30][(i + i / 32) % 4])
                .collect(),
        ));
        tensors.push((
            format!("{name}.scale"),
            Dtype::F8_E8M0,
            vec![scales.len(), 1],
            scales,
        ));
    }
    for (part, values) in [("q", [131072.0, 2.0_f32.powi(-40)]), ("k", [2.0, -2.0])] {
        tensors.push((
            format!("layers.1.engram.{part}_weight"),
            Dtype::BF16,
            vec![4, 32],
            bf16_data(values.into_iter().cycle().take(128)),
        ));
    }
    tensors
}

fn source<'a>(tensors: &'a [SourceTensor], name: &str) -> &'a SourceTensor {
    tensors.iter().find(|t| t.0 == name).unwrap()
}

fn payload(bundle: &ResolvedSplitBundle, file: &GgufFile, name: &str) -> Vec<u8> {
    let info = file.tensor_info(name).unwrap();
    let member = file.shard_info(info.shard_index).unwrap();
    let shard = &bundle.manifest().text.shards[info.shard_index];
    let mut bytes = vec![0; info.byte_len];
    std::fs::File::open(bundle.generation_dir().join(&shard.name))
        .unwrap()
        .read_exact_at(&mut bytes, member.tensor_data_offset + info.offset)
        .unwrap();
    bytes
}

fn check_values(file: &GgufFile, name: &str, expected: &[f32], q8: bool) {
    let actual = file.read_tensor_f32_host(name).unwrap();
    assert_eq!(actual.len(), expected.len(), "{name}");
    if q8 {
        assert_eq!(
            file.tensor_info(name).unwrap().ggml_type,
            NativeType::Q8_0,
            "{name}"
        );
        // One quantization step per block also covers F16 scale rounding.
        for (got, want) in actual.chunks(32).zip(expected.chunks(32)) {
            let step = want.iter().map(|x| x.abs()).fold(0.0, f32::max) / 127.0;
            for (&a, &b) in got.iter().zip(want) {
                assert!((a - b).abs() <= step, "{name}: {a} vs {b} (step {step})");
            }
        }
    } else {
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{name}[{i}]: {a} vs {b}");
        }
    }
}

fn check_body(file: &GgufFile, tensors: &[SourceTensor], reduced: bool) {
    ordinary_tensors(|input, output, shape| {
        let (_, dtype, _, bytes) = source(tensors, &input);
        let info = file.tensor_info(&output).unwrap();
        assert_eq!(info.shape, shape, "{output}");
        let values: Vec<f32> = match dtype {
            Dtype::BF16 => bytes
                .chunks_exact(2)
                .map(|v| f32::from_bits(u32::from(u16::from_le_bytes([v[0], v[1]])) << 16))
                .collect(),
            Dtype::F32 => bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect(),
            _ => unreachable!(),
        };
        let matrix = shape.len() == 2;
        let ty = info.ggml_type;
        if !matrix || (!reduced && *dtype == Dtype::F32) {
            assert_eq!(ty, NativeType::F32, "{output}");
        } else if !reduced {
            assert!(matches!(ty, NativeType::F32 | NativeType::BF16), "{output}");
        }
        check_values(file, &output, &values, matrix && reduced);
    });
    let gate = "blk.1.engram_gate.weight";
    assert_eq!(file.tensor_info(gate).unwrap().ggml_type, NativeType::F32);
    let expected = [262144.0, -2.0_f32.powi(-39)].repeat(64);
    check_values(file, gate, &expected, false);
}

fn check_fp8(
    bundle: &ResolvedSplitBundle,
    file: &GgufFile,
    tensors: &[SourceTensor],
    reduced: bool,
) {
    for (input, output) in [
        ("layers.0.attn.wq_a", "blk.0.attn_q_a.weight"),
        ("layers.1.attn.wq_a", "blk.1.attn_q_a.weight"),
        ("layers.1.engram.embed", TABLE),
    ] {
        let (_, _, shape, codes) = source(tensors, &format!("{input}.weight"));
        let scales = &source(tensors, &format!("{input}.scale")).3;
        let info = file.tensor_info(output).unwrap();
        assert_eq!(&info.shape, shape);
        if !reduced && output == TABLE {
            assert_eq!(info.ggml_type, NativeType::MXFP8);
            let wire = payload(bundle, file, output);
            assert_eq!(wire.len(), 33 * scales.len());
            for (row, block) in wire.chunks_exact(33).enumerate() {
                assert_eq!(block[0], scales[row]);
                assert_eq!(&block[1..], &codes[row * 32..(row + 1) * 32]);
            }
        } else if !reduced {
            assert!(matches!(info.ggml_type, NativeType::F32 | NativeType::BF16));
        }
        let values: Vec<_> = codes
            .iter()
            .enumerate()
            .map(|(i, code)| {
                // E4M3 normal, signed, subnormal and fractional samples. Dense
                // scales cover 32x32; table scales cover one 32-column row.
                let value = match code {
                    0x38 => 1.0,
                    0xbc => -1.5,
                    0x01 => 1.0 / 512.0,
                    0x30 => 0.5,
                    _ => unreachable!(),
                };
                let scale = scales[if output == TABLE { i / 32 } else { 0 }];
                value * 2.0_f32.powi(i32::from(scale) - 127)
            })
            .collect();
        check_values(file, output, &values, reduced);
    }
}

fn check_experts(
    bundle: &ResolvedSplitBundle,
    file: &GgufFile,
    tensors: &[SourceTensor],
    layer: usize,
) {
    for (projection, role) in [("w1", "gate"), ("w2", "down"), ("w3", "up")] {
        let name = format!("blk.{layer}.ffn_{role}_exps.weight");
        let info = file.tensor_info(&name).unwrap();
        assert_eq!(info.shape, [2, 32, 32]);
        assert_eq!(info.ggml_type, NativeType::MXFP4);
        let wire = payload(bundle, file, &name);
        assert_eq!(wire.len(), 2 * 32 * 17);
        let mut values = Vec::with_capacity(2 * 32 * 32);
        for expert in 0..2 {
            let input = format!("layers.{layer}.ffn.experts.{expert}.{projection}");
            let codes = &source(tensors, &format!("{input}.weight")).3;
            let scales = &source(tensors, &format!("{input}.scale")).3;
            for (row, &scale) in scales.iter().enumerate() {
                let offset = (expert * 32 + row) * 17;
                assert_eq!(wire[offset], scale);
                for col in 0..32 {
                    let code = (codes[row * 16 + col / 2] >> (4 * (col % 2))) & 15;
                    let stored = (wire[offset + 1 + col % 16] >> (4 * (col / 16))) & 15;
                    assert_eq!(stored, code, "{input}[{row},{col}]");
                    values.push(source_value(code, scale));
                }
            }
        }
        check_values(file, &name, &values, false);
    }
}

#[test]
fn deepseek41_lossless_conversion_uses_normal_profile_admission() {
    let dir = tempfile::tempdir().unwrap();
    let tensors = profile_source();
    write_source(dir.path(), &profile_config(), &tensors);
    write_tokenizer(dir.path());
    let args = args(dir.path(), LOSSLESS, true);
    let output = args.output.clone();
    run_convert(args).unwrap();
    let (bundle, file) = open_split(&output);
    let cfg = Deepseek4Model::load_config_only(&file).unwrap();
    let specs = weights::validate_tensor_catalog(&file, &cfg).unwrap();
    weights::validate_profile_storage(&file, &cfg, &specs).unwrap();
    assert_eq!(file.metadata_string("hf2q.quantization.profile"), Some(LOSSLESS));
    assert_eq!(canonical_receipt(&bundle).quant_selector, LOSSLESS);
    check_body(&file, &tensors, false);
    check_fp8(&bundle, &file, &tensors, false);
    for layer in 0..2 {
        check_experts(&bundle, &file, &tensors, layer);
    }
}

#[test]
fn deepseek41_profiles_reopen_with_declared_storage_and_source_values() {
    let dir = tempfile::tempdir().unwrap();
    let tensors = profile_source();
    write_source(dir.path(), &profile_config(), &tensors);
    write_tokenizer(dir.path());
    for (selector, encoding) in [(LOSSLESS, "mxfp8_e4m3_e8m0_32"), (REDUCED, "q8_0")] {
        let args = args(dir.path(), selector, true);
        let output = args.output.clone();
        run_convert(args).unwrap();
        let (bundle, file) = open_split(&output);
        let cfg = Deepseek4Model::load_config_only(&file).unwrap();
        let specs = weights::validate_tensor_catalog(&file, &cfg).unwrap();
        weights::validate_profile_storage(&file, &cfg, &specs).unwrap();
        assert_eq!(
            file.metadata_string("hf2q.quantization.profile"),
            Some(selector)
        );
        assert_eq!(
            file.metadata_string("deepseek41.engram.encoding"),
            Some(encoding)
        );
        assert_eq!(stored_evidence(&bundle).quant_selector, selector);
        let receipt = canonical_receipt(&bundle);
        assert_eq!(receipt.quant_selector, selector);
        assert_eq!(receipt.peak_chunk_bound.max_f16_roundtrip_f32_bytes, 0);
        check_body(&file, &tensors, selector == REDUCED);
        check_fp8(&bundle, &file, &tensors, selector == REDUCED);
        for layer in 0..2 {
            check_experts(&bundle, &file, &tensors, layer);
        }
    }
}

fn change<'a>(tensors: &'a mut [SourceTensor], name: &str) -> &'a mut SourceTensor {
    tensors.iter_mut().find(|t| t.0 == name).unwrap()
}

#[test]
fn deepseek41_profiles_require_full_verifier_and_original_payloads_before_replacement() {
    for selector in [LOSSLESS, REDUCED] {
        let dir = tempfile::tempdir().unwrap();
        let config = profile_config();
        write_source(dir.path(), &config, &profile_source());
        write_tokenizer(dir.path());
        let args = args(dir.path(), selector, false);
        run_convert(args.clone()).unwrap();
        let (bundle, _) = open_split(&args.output);
        let descriptor = std::fs::read(&args.output).unwrap();
        let proof = std::fs::read(evidence_path(&bundle)).unwrap();
        for case in [
            "missing-experts",
            "missing-down",
            "missing-layer-experts",
            "missing-head",
            "wrong-shape",
            "missing-table",
            "float-table",
            "reserved-scale",
            "q8-body-overflow",
            "q8-table-overflow",
        ] {
            let mut tensors = profile_source();
            match case {
                "missing-experts" => tensors.retain(|t| !t.0.contains(".experts.")),
                "missing-down" => {
                    tensors.retain(|t| !(t.0.contains(".experts.") && t.0.contains(".w2.")))
                }
                "missing-layer-experts" => {
                    tensors.retain(|t| !t.0.starts_with("layers.0.ffn.experts."))
                }
                "missing-head" => tensors.retain(|t| t.0 != "head.weight"),
                "wrong-shape" => {
                    // Transposed but still Q8-aligned, with the same byte count.
                    change(&mut tensors, "layers.0.attn.wo_a.weight")
                        .2
                        .swap(0, 1);
                }
                "missing-table" => tensors.retain(|t| !t.0.contains(".engram.embed.")),
                "float-table" => {
                    tensors.retain(|t| !t.0.ends_with("engram.embed.scale"));
                    let t = change(&mut tensors, "layers.1.engram.embed.weight");
                    t.1 = Dtype::BF16;
                    t.3 = bf16_data([1.0; 96]);
                }
                "reserved-scale" => {
                    change(&mut tensors, "layers.1.ffn.experts.1.w3.scale").3[31] = 0xff
                }
                "q8-body-overflow" => {
                    change(&mut tensors, "layers.1.attn.wq_b.weight").3[..4]
                        .copy_from_slice(&16777216.0_f32.to_le_bytes());
                }
                "q8-table-overflow" => {
                    change(&mut tensors, "layers.1.engram.embed.scale").3[2] = 151
                }
                _ => unreachable!(),
            }
            write_source(dir.path(), &config, &tensors);
            if selector == LOSSLESS && case.starts_with("q8-") {
                // Both sources remain finite. Only Q8_0's half scale overflows.
                let mut exact = args.clone();
                exact.output = dir.path().join("wide.hf2q.json");
                run_convert(exact.clone()).unwrap();
                let (wide, file) = open_split(&exact.output);
                check_body(&file, &tensors, false);
                check_fp8(&wide, &file, &tensors, false);
            } else {
                assert!(run_convert(args.clone()).is_err(), "{selector}: {case}");
            }
            assert_eq!(std::fs::read(&args.output).unwrap(), descriptor);
            let (current, _) = open_split(&args.output);
            assert_eq!(current.generation_dir(), bundle.generation_dir());
            assert_eq!(std::fs::read(evidence_path(&current)).unwrap(), proof);
        }
    }
}

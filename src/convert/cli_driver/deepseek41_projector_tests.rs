//! Independent official-shaped source fixtures. No production conversion helper
//! generates the oracle inventory, source bytes, or expected output mapping.
use super::*;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::os::unix::fs::FileExt;

// Frozen before implementation: source bytes include signed zero, subnormals,
// and finite values beyond F16. These hashes are independent byte oracles.
const BF16_BITS: [u16; 8] = [0x8000, 0x0001, 0x3f81, 0xbf7f, 0x7f7f, 0xff7f, 0, 0x0080];
const F32_BITS: [u32; 8] = [
    0x80000000, 1, 0x3f800001, 0xbf7fffff, 0x7f7fffff, 0xff7fffff, 0, 0x00800000,
];
const F16_BITS: [u16; 8] = [0x8000, 1, 0x3c01, 0xbbff, 0x7bff, 0xfbff, 0, 0x0400];

#[derive(Clone)]
struct Input {
    name: String,
    shape: Vec<usize>,
    dtype: &'static str,
    outputs: Vec<&'static str>,
}

fn config() -> Value {
    let mut value: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/deepseek41/config.json"
    ))
    .unwrap();
    value["text_config"]["vocab_size"] = json!(8);
    value["text_config"]["engram_layer_ids"] = json!([]);
    value["text_config"]["engram_num_embeddings"] = json!([]);
    value
}

fn official_inputs(dense: &'static str) -> Vec<Input> {
    let mut inputs = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, dtype, outputs| {
        inputs.push(Input {
            name,
            shape,
            dtype,
            outputs,
        })
    };
    for (name, shape, dtype, output) in [
        ("aligner.w1.weight", vec![5120, 9216], dense, "mm.1.weight"),
        ("aligner.w1.bias", vec![5120], "BF16", "mm.1.bias"),
        ("aligner.w2.weight", vec![5120, 5120], dense, "mm.2.weight"),
        ("aligner.w2.bias", vec![5120], "F32", "mm.2.bias"),
        (
            "vision.patch_embed.proj.weight",
            vec![1024, 588],
            if dense == "BF16" { "F32" } else { "F16" },
            "v.patch_embd.weight",
        ),
        (
            "vision.patch_embed.proj.bias",
            vec![1024],
            "BF16",
            "v.patch_embd.bias",
        ),
        ("vision.norm.weight", vec![1024], "F32", "v.post_ln.weight"),
        ("image_start", vec![5120], "BF16", "v.token_embd.img_start"),
        ("image_end", vec![5120], "F32", "v.token_embd.img_end"),
        ("image_newline", vec![5120], "BF16", "v.image_newline"),
    ] {
        add(name.into(), shape, dtype, vec![output]);
    }
    for layer in 0..32 {
        for (suffix, shape, dtype, outputs) in [
            (
                "attn.wqkv.weight",
                vec![3072, 1024],
                dense,
                vec!["attn_qkv.weight"],
            ),
            ("attn.wqkv.bias", vec![3072], "BF16", vec!["attn_qkv.bias"]),
            (
                "attn.wo.weight",
                vec![1024, 1024],
                dense,
                vec!["attn_out.weight"],
            ),
            ("attn.wo.bias", vec![1024], "F32", vec!["attn_out.bias"]),
            (
                "mlp.w1.weight",
                vec![5632, 1024],
                dense,
                vec!["ffn_gate.weight", "ffn_up.weight"],
            ),
            (
                "mlp.w2.weight",
                vec![1024, 2816],
                dense,
                vec!["ffn_down.weight"],
            ),
            ("norm1.weight", vec![1024], "F32", vec!["ln1.weight"]),
            ("norm2.weight", vec![1024], "BF16", vec!["ln2.weight"]),
        ] {
            add(
                format!("vision.blocks.{layer}.{suffix}"),
                shape,
                dtype,
                outputs,
            );
        }
    }
    inputs
}

fn width(dtype: &str) -> usize {
    match dtype {
        "F32" => 4,
        "F16" | "BF16" | "I16" => 2,
        "I8" | "U8" | "F8_E4M3" | "F8_E8M0" => 1,
        other => panic!("unknown fixture dtype {other}"),
    }
}

fn pattern(dtype: &str, up: bool) -> Vec<u8> {
    let mut bytes = match dtype {
        "F32" => F32_BITS
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
        "F16" => F16_BITS
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        _ => BF16_BITS
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    };
    if up {
        let elements: Vec<_> = bytes
            .chunks_exact(width(dtype))
            .rev()
            .flatten()
            .copied()
            .collect();
        bytes = elements;
    }
    bytes
}

// Source name, safetensors dtype, outer-first shape and repeating source bytes.
type TextInput = (String, &'static str, Vec<usize>, &'static [u8]);

fn write_source(dir: &Path, value: &Value, inputs: &[Input], text: bool) {
    if !text {
        return write_checkpoint(dir, value, inputs, &[]);
    }
    write_checkpoint(
        dir,
        value,
        inputs,
        &[
            ("embed.weight".into(), "F32", vec![8, 5120], &[0; 4]),
            ("head.weight".into(), "F32", vec![8, 5120], &[0; 4]),
            ("norm.weight".into(), "F32", vec![5120], &[0; 4]),
        ],
    );
}

fn write_checkpoint(dir: &Path, value: &Value, inputs: &[Input], text: &[TextInput]) {
    let mut header = serde_json::Map::new();
    let mut positions = Vec::new();
    let mut offset = 0u64;
    for (ordinal, input) in inputs.iter().enumerate() {
        let bytes = (input.shape.iter().product::<usize>() * width(input.dtype)) as u64;
        header.insert(
            input.name.clone(),
            json!({"dtype":input.dtype,"shape":input.shape,"data_offsets":[offset,offset+bytes]}),
        );
        positions.push((offset, bytes, ordinal));
        offset += bytes;
    }
    let text_start = offset;
    for (name, dtype, shape, _) in text {
        let bytes = (shape.iter().product::<usize>() * width(dtype)) as u64;
        header.insert(
            name.clone(),
            json!({"dtype":dtype,"shape":shape,"data_offsets":[offset,offset+bytes]}),
        );
        offset += bytes;
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let mut file = File::create(dir.join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    let start = 8 + header.len() as u64;
    file.set_len(start + offset).unwrap();
    let mut position = start + text_start;
    for (_, dtype, shape, pattern) in text {
        let bytes = shape.iter().product::<usize>() * width(dtype);
        assert_eq!(bytes % pattern.len(), 0);
        let chunk = pattern.repeat(bytes.min(CHUNK_BYTES) / pattern.len());
        for offset in (0..bytes).step_by(chunk.len()) {
            let n = chunk.len().min(bytes - offset);
            file.write_all_at(&chunk[..n], position).unwrap();
            position += n as u64;
        }
    }
    for (offset, len, ordinal) in positions {
        let input = &inputs[ordinal];
        let bytes = pattern(input.dtype, false);
        file.write_all_at(&bytes, start + offset).unwrap();
        if input.outputs.len() == 2 {
            file.write_all_at(&pattern(input.dtype, true), start + offset + len / 2)
                .unwrap();
            // Distinct markers at the ends of both halves detect off-by-half
            // slicing, accidental interleaving, and wrong-layer reads.
            file.write_all_at(
                &marker(input.dtype, ordinal * 2),
                start + offset + len / 2 - width(input.dtype) as u64,
            )
            .unwrap();
        }
        let part_len = len / input.outputs.len().max(1) as u64;
        if part_len > CHUNK_BYTES as u64 + width(input.dtype) as u64 {
            for half in 0..input.outputs.len() {
                file.write_all_at(
                    &marker(input.dtype, ordinal * 2 + half + 1024),
                    start + offset + half as u64 * part_len + CHUNK_BYTES as u64,
                )
                .unwrap();
            }
        }
        file.write_all_at(
            &marker(input.dtype, ordinal * 2 + 1),
            start + offset + len - width(input.dtype) as u64,
        )
        .unwrap();
    }
    fs::write(dir.join("config.json"), serde_json::to_vec(value).unwrap()).unwrap();
}

fn marker(dtype: &str, ordinal: usize) -> Vec<u8> {
    let value = (ordinal + 1) as f32;
    match dtype {
        "F32" => value.to_le_bytes().to_vec(),
        "F16" => half::f16::from_f32(value).to_le_bytes().to_vec(),
        _ => half::bf16::from_f32(value).to_le_bytes().to_vec(),
    }
}

#[test]
fn deepseek41_projector_source_oracles_are_frozen_and_experimental_gate_is_not_bypassed() {
    use sha2::{Digest, Sha256};
    assert_eq!(
        hex::encode(Sha256::digest(pattern("BF16", false))),
        "4b9ad3247a8f72b829cadd9653a1ff28e804a59a3164a1dfb04fabaeb42ab576"
    );
    assert_eq!(
        hex::encode(Sha256::digest(pattern("F32", false))),
        "b4806bad4a1487c8cc91dea36c032521c0030a6c3db0be699a6a4b6d82fe1213"
    );
    let dir = tempfile::tempdir().unwrap();
    write_source(dir.path(), &config(), &official_inputs("BF16"), false);
    assert!(matches!(
        HfModelSource::open_with_experiments(dir.path(), false),
        Err(SourceError::UnsafeExperimentsRequired { .. })
    ));
}

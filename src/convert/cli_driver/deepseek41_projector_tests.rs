//! Independent official-shaped source fixtures. No production conversion helper
//! generates the oracle inventory, source bytes, or expected output mapping.
use super::*;
use crate::core::split_artifact::{
    resolve_split_bundle, ResolvedSplitBundle, SplitBundlePublication, SplitCompanionRole,
};
use crate::convert::receipt::{receipt_path, ConversionReceipt};
use crate::convert::tensor_lineage::tensor_conversion_receipt_path;
use mlx_native::gguf::GgufFile;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::PathBuf;

#[path = "deepseek41_iq_tests.rs"]
mod deepseek41_iq_tests;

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
    // 41 layers: these text tensors are a stub, not a complete Flash-1214 model.
    value["text_config"]["num_hidden_layers"] = json!(41);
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

fn output_pattern(input: &Input, output_type: NativeType, up: bool) -> Vec<u8> {
    stored_values(input, output_type, pattern(input.dtype, up))
}

fn stored_values(input: &Input, output_type: NativeType, bytes: Vec<u8>) -> Vec<u8> {
    if output_type != NativeType::F32 || input.dtype == "F32" {
        return bytes;
    }
    bytes
        .chunks_exact(2)
        .flat_map(|bytes| {
            let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
            let value = if input.dtype == "BF16" {
                half::bf16::from_bits(bits).to_f32()
            } else {
                half::f16::from_bits(bits).to_f32()
            };
            value.to_le_bytes()
        })
        .collect()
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

fn tokenizer(dir: &Path) {
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,
            "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,
            "end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
            "vocab":{"a":0,"A":1,"aa":2,"é":3,"e":4,"<bos>":5,"<eos>":6,"<pad>":7},"merges":["a a"]}
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(dir.join("tokenizer_config.json"), br#"{"bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>","add_bos_token":true,"add_eos_token":false}"#).unwrap();
}

fn args(dir: &Path, output: &Path, mode: ConvertMode) -> ConvertArgs {
    ConvertArgs {
        hf_dir: dir.into(),
        selector: QuantSelector::Standard(GgufFtype::AllF32),
        output: output.into(),
        mode,
        no_clobber: false,
        dry_run: false,
        imatrix: None,
        imatrix_corpus: None,
        imatrix_out: None,
        imatrix_n_ctx: None,
        remote_source: Some(RemoteConversionSource::for_test(
            crate::input::hf_reference::HfModelReference::parse("fixture/deepseek41-vision", None)
                .unwrap()
                .resolve(&"a".repeat(40))
                .unwrap(),
            "b".repeat(64),
        )),
    }
}

fn assert_manifest_receipt(output: &Path, snapshot: &ResolvedSplitBundle) -> ConversionReceipt {
    let publication: SplitBundlePublication =
        serde_json::from_slice(&fs::read(output).unwrap()).unwrap();
    assert_eq!(publication.generation, snapshot.manifest().generation);
    let receipt_path = snapshot.conversion_receipt_path().unwrap();
    for (record, path) in [
        (&publication.manifest, snapshot.manifest_path()),
        (publication.conversion_receipt.as_ref().unwrap(), receipt_path),
    ] {
        assert_eq!(path.file_name().unwrap().to_str().unwrap(), record.name);
        assert_eq!(fs::metadata(path).unwrap().len(), record.bytes);
        assert_eq!(
            crate::core::sha256::compute_file_sha256(path).unwrap(),
            record.sha256
        );
    }
    let receipt: ConversionReceipt =
        serde_json::from_slice(&fs::read(receipt_path).unwrap()).unwrap();
    assert_eq!(
        receipt.output.path,
        snapshot.manifest_path().display().to_string()
    );
    assert_eq!(receipt.output.size, publication.manifest.bytes);
    assert_eq!(receipt.output.sha256, publication.manifest.sha256);
    receipt
}

fn committed_files(snapshot: &ResolvedSplitBundle) -> Vec<(PathBuf, fs::Metadata)> {
    let manifest = snapshot.manifest();
    manifest
        .text
        .shards
        .iter()
        .chain(manifest.companions.iter().map(|companion| &companion.file))
        .chain(&manifest.evidence)
        .map(|record| snapshot.generation_dir().join(&record.name))
        .chain(std::iter::once(snapshot.manifest_path().to_path_buf()))
        .chain(snapshot.conversion_receipt_path().map(Path::to_path_buf))
        .map(|path| {
            let metadata = fs::metadata(&path).unwrap();
            (path, metadata)
        })
        .collect()
}

fn assert_publication_unchanged(
    output: &Path,
    descriptor: &[u8],
    snapshot: &ResolvedSplitBundle,
    files: &[(PathBuf, fs::Metadata)],
) {
    assert_eq!(fs::read(output).unwrap(), descriptor);
    let current = resolve_split_bundle(output).unwrap().unwrap();
    assert_eq!(current.manifest(), snapshot.manifest());
    assert_eq!(current.generation_dir(), snapshot.generation_dir());
    for (path, before) in files {
        let after = fs::metadata(path).unwrap();
        // Preserve the retained inodes and their exact content-change identity
        // without repeatedly hashing the full projector for every refusal.
        let identity = |metadata: &fs::Metadata| {
            (
                metadata.dev(),
                metadata.ino(),
                metadata.len(),
                metadata.mtime(),
                metadata.mtime_nsec(),
                metadata.ctime(),
                metadata.ctime_nsec(),
            )
        };
        assert_eq!(identity(&after), identity(before), "{}", path.display());
    }
}

fn assert_values(output: &Path, inputs: &[Input], dense: &str) {
    let gguf = GgufFile::open(output).unwrap();
    let validated = ValidatedProjector::new(&gguf).unwrap();
    assert_eq!(
        validated.dense_type(),
        if dense == "BF16" {
            NativeType::BF16
        } else {
            NativeType::F16
        }
    );
    let fixture: Value = serde_json::from_str(include_str!(
        "../../inference/vision/fixtures/deepseek41v_headers.json"
    ))
    .unwrap();
    for expected in fixture["artifacts"][dense]["tensors"].as_array().unwrap() {
        let info = gguf
            .tensor_info(expected["name"].as_str().unwrap())
            .unwrap();
        let expected_shape: Vec<_> = expected["dimensions"]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .map(|dim| dim.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(info.shape, expected_shape);
        let expected_type = match expected["type"].as_u64().unwrap() {
            0 => NativeType::F32,
            1 => NativeType::F16,
            30 => NativeType::BF16,
            other => panic!("unexpected frozen projector wire type {other}"),
        };
        assert_eq!(info.ggml_type, expected_type);
    }
    let file = File::open(output).unwrap();
    let mut actual = vec![0; CHUNK_BYTES];
    let mut expected = vec![0; CHUNK_BYTES];
    for (ordinal, input) in inputs.iter().enumerate() {
        for (half, suffix) in input.outputs.iter().enumerate() {
            let output_name = if let Some(rest) = input.name.strip_prefix("vision.blocks.") {
                format!("v.blk.{}.{}", rest.split('.').next().unwrap(), suffix)
            } else {
                suffix.to_string()
            };
            let info = gguf.tensor_info(&output_name).unwrap();
            let prefix = output_pattern(input, info.ggml_type, half == 1);
            let source_marker = ordinal * 2
                + if input.outputs.len() == 2 && half == 0 {
                    0
                } else {
                    1
                };
            let end = stored_values(input, info.ggml_type, marker(input.dtype, source_marker));
            let source_part_bytes =
                input.shape.iter().product::<usize>() * width(input.dtype) / input.outputs.len();
            let middle = stored_values(
                input,
                info.ggml_type,
                marker(input.dtype, ordinal * 2 + half + 1024),
            );
            let boundary = CHUNK_BYTES / width(input.dtype) * middle.len();
            // Compare every element, including the sparse zero runs. Exact
            // wire bytes plus the frozen native types also preserve -0.
            let start = gguf.tensor_data_offset() + info.offset;
            for offset in (0..info.byte_len).step_by(CHUNK_BYTES) {
                let n = CHUNK_BYTES.min(info.byte_len - offset);
                expected[..n].fill(0);
                if offset == 0 {
                    expected[..prefix.len()].copy_from_slice(&prefix);
                }
                if source_part_bytes > CHUNK_BYTES + width(input.dtype) && offset == boundary {
                    expected[..middle.len()].copy_from_slice(&middle);
                }
                if offset + n == info.byte_len {
                    expected[n - end.len()..n].copy_from_slice(&end);
                }
                file.read_exact_at(&mut actual[..n], start + offset as u64)
                    .unwrap();
                assert!(
                    actual[..n] == expected[..n],
                    "{output_name} source values at byte offset {offset}"
                );
            }
        }
    }
    // Actual consumer decoding, not just header or renamed byte assertions.
    for name in ["v.post_ln.weight", "v.token_embd.img_end"] {
        let decoded = gguf.read_tensor_f32_host(name).unwrap();
        assert_eq!(
            decoded[..8]
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            F32_BITS
        );
    }
    let decoded = gguf.read_tensor_f32_host("v.token_embd.img_start").unwrap();
    assert_eq!(
        decoded[..8]
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        BF16_BITS
            .iter()
            .map(|&bits| (bits as u32) << 16)
            .collect::<Vec<_>>()
    );
    assert!(decoded[4].is_finite() && decoded[4] > 65504.0);
    if dense == "BF16" {
        let matrix = gguf.read_tensor_f32_host("v.blk.0.attn_out.weight").unwrap();
        for (&v, bits) in matrix.iter().zip(BF16_BITS) {
            assert_eq!(v.to_bits(), (bits as u32) << 16);
        }
    }
}

fn assert_paired_output(
    args: &ConvertArgs,
    inputs: &[Input],
) -> (ResolvedSplitBundle, GgufFile, ConversionReceipt) {
    let output = &args.output;
    let snapshot = resolve_split_bundle(output).unwrap().unwrap();
    let projector = snapshot.projector_path().unwrap();
    assert_eq!(projector, snapshot.generation_dir().join("mmproj.gguf"));
    assert_eq!(inputs.len(), 266);
    assert_eq!(inputs.iter().map(|input| input.outputs.len()).sum::<usize>(), 298);
    assert_values(projector, inputs, "BF16");
    let text = crate::inference::gguf_storage::open(output).unwrap();
    assert_eq!(text.shard_count(), snapshot.manifest().text.shards.len());
    assert!(text.shard_count() > 1);
    let mut first_tensor_count = [0; 8];
    File::open(snapshot.first_shard_path())
        .unwrap()
        .read_exact_at(&mut first_tensor_count, 8)
        .unwrap();
    assert_eq!(u64::from_le_bytes(first_tensor_count), 0);
    for name in ["token_embd.weight", "output.weight", "output_norm.weight"] {
        assert!(text.tensor_info(name).is_some(), "native complete-set tensor {name}");
    }
    for record in &snapshot.manifest().text.shards {
        let path = snapshot.generation_dir().join(&record.name);
        assert_eq!(fs::metadata(&path).unwrap().len(), record.bytes);
        assert_eq!(
            crate::core::sha256::compute_file_sha256(&path).unwrap(),
            record.sha256
        );
    }
    let projected = GgufFile::open(projector).unwrap();
    catalog::validate_text_pair(&text, &projected).unwrap();
    let original = HfModelSource::open_projector(&args.hf_dir, &args.selector).unwrap();
    for (source_name, stored_name) in [
        ("vision.norm.weight", "v.post_ln.weight"),
        ("image_start", "v.token_embd.img_start"),
    ] {
        let decoded_source = original.materialize_tensor(source_name).unwrap();
        let decoded_output = projected.read_tensor_f32_host(stored_name).unwrap();
        assert_eq!(
            decoded_source
                .data
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            decoded_output
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }
    drop(original);
    let hash = crate::core::sha256::compute_file_sha256(projector).unwrap();
    let companion = &snapshot.manifest().companions[0];
    assert_eq!(snapshot.manifest().companions.len(), 1);
    assert_eq!(companion.role, SplitCompanionRole::VisionProjector);
    assert_eq!(companion.architecture, "deepseek41v");
    assert_eq!(companion.embedding_length, 5120);
    assert_eq!(companion.file.sha256, hash);
    assert_eq!(companion.file.bytes, fs::metadata(projector).unwrap().len());
    assert_eq!(
        companion.target_identity_sha256,
        snapshot.manifest().text.identity_sha256
    );
    assert_eq!(text.metadata_string(KEY_MMPROJ_SHA256), Some(hash.as_str()));
    assert_eq!(
        text.metadata_string(KEY_PAIR_GENERATION),
        projected.metadata_string(KEY_PAIR_GENERATION)
    );
    assert_eq!(
        text.metadata_string(KEY_PAIR_GENERATION),
        Some(snapshot.manifest().generation.as_str())
    );
    assert_eq!(
        text.metadata_string(KEY_SOURCE_SHA256),
        projected.metadata_string(KEY_SOURCE_SHA256)
    );
    let receipt = assert_manifest_receipt(output, &snapshot);
    let remote = receipt.source.as_remote();
    assert_eq!(remote.is_some(), args.remote_source.is_some());
    assert_eq!(
        text.metadata_string(KEY_SOURCE_SHA256),
        remote.map(|source| source.bundle_sha256.as_str())
    );
    assert_eq!(receipt.quant_selector, args.selector.receipt_name());
    assert_eq!(receipt.peak_chunk_bound.max_f16_roundtrip_f32_bytes, 0);
    (snapshot, text, receipt)
}

// Keep V1a's 5120-wide interface, but use just one gated and one projection
// layer. Both publish KV and indices; only layer 1 owns candidates and Engram.
fn write_paired_profile_source(dir: &Path, inputs: &[Input], block_width: usize) {
    let mut value = config();
    let text = &mut value["text_config"];
    text["num_hidden_layers"] = json!(2);
    text["compress_ratios"] = json!([2, 1, 0, 0, 0]);
    text["kv_source_layer_ids"] = json!([0, 1]);
    text["index_source_layer_ids"] = json!([0, 1]);
    text["candidate_source_layer_id"] = json!(1);
    text["candidate_topk_blocks"] = json!(1);
    text["candidate_block_size"] = json!(2);
    text["num_attention_heads"] = json!(2);
    text["head_dim"] = json!(32);
    text["qk_rope_head_dim"] = json!(8);
    text["q_lora_rank"] = json!(32);
    text["o_lora_rank"] = json!(32);
    text["o_groups"] = json!(2);
    text["index_n_heads"] = json!(2);
    text["index_head_dim"] = json!(32);
    text["index_topk"] = json!(4);
    text["n_routed_experts"] = json!(2);
    text["num_experts_per_tok"] = json!(1);
    text["moe_intermediate_size"] = json!(block_width);
    text["engram_layer_ids"] = json!([1]);
    text["engram_num_embeddings"] = json!([3]);
    text["engram_max_ngram_size"] = json!(2);
    text["engram_vocab_size"] = json!(3);
    text["engram_n_heads"] = json!(1);
    text["engram_head_dim"] = json!(block_width);
    text["engram_compressed_vocab_size"] = json!(6);
    const ONE: &[u8] = &0x3f80_u16.to_le_bytes();
    let mut tensors: Vec<TextInput> = vec![
        ("embed.weight".into(), "BF16", vec![8, 5120], ONE),
        ("head.weight".into(), "BF16", vec![8, 5120], ONE),
        ("norm.weight".into(), "BF16", vec![5120], ONE),
        ("layers.0.attn.compressor.wgate.weight".into(), "BF16", vec![32, 5120], ONE),
        (
            "layers.1.engram.embed.weight".into(),
            "F8_E4M3",
            vec![3, block_width],
            &[0x38, 0xbc, 0x2f, 0x42, 0x45, 0xba, 0x35, 0xae],
        ),
        (
            "layers.1.engram.embed.scale".into(),
            "F8_E8M0",
            vec![3, block_width / 32],
            &[127, 126, 128],
        ),
        (
            "layers.1.engram.wkv.weight".into(),
            "BF16",
            vec![5 * 5120, block_width],
            ONE,
        ),
        // Two distinct BF16 factors: 1.0078125 * -1.0078125 is exact
        // in F32 but not BF16. The catalog contains only their product.
        ("layers.1.engram.q_weight".into(), "BF16", vec![4, 5120], &[0x81, 0x3f]),
        ("layers.1.engram.k_weight".into(), "BF16", vec![4, 5120], &[0x81, 0xbf]),
    ];
    for layer in 0..2 {
        for (suffix, shape) in [
            ("hc_attn_fn", vec![24, 4 * 5120]),
            ("hc_attn_base", vec![24]),
            ("hc_attn_scale", vec![3]),
            ("hc_ffn_fn", vec![24, 4 * 5120]),
            ("hc_ffn_base", vec![24]),
            ("hc_ffn_scale", vec![3]),
            ("attn.attn_sink", vec![2]),
            ("attn.wq_a.weight", vec![32, 5120]),
            ("attn.q_norm.weight", vec![32]),
            ("attn.wq_b.weight", vec![64, 32]),
            ("attn.wkv.weight", vec![32, 5120]),
            ("attn.kv_norm.weight", vec![32]),
            ("attn.wo_a.weight", vec![64, 32]),
            ("attn.wo_b.weight", vec![5120, 64]),
            ("attn.compressor.wkv.weight", vec![32, 5120]),
            ("attn.compressor.norm.weight", vec![32]),
            ("attn.indexer.wk.weight", vec![32, 32]),
            ("attn.indexer.k_norm.weight", vec![32]),
            ("attn.indexer.wq_b.weight", vec![64, 32]),
            ("attn.indexer.weights_proj.weight", vec![2, 5120]),
            ("attn_norm.weight", vec![5120]),
            ("ffn_norm.weight", vec![5120]),
            ("ffn.gate.weight", vec![2, 5120]),
            ("ffn.gate.bias", vec![2]),
            ("ffn.gate.bias_vl", vec![2]),
        ] {
            tensors.push((format!("layers.{layer}.{suffix}"), "BF16", shape, ONE));
        }
        for (role, rows, cols) in [
            ("w1", block_width, 5120),
            ("w2", 5120, block_width),
            ("w3", block_width, 5120),
        ] {
            tensors.push((
                format!("layers.{layer}.ffn.shared_experts.{role}.weight"),
                "BF16",
                vec![rows, cols],
                ONE,
            ));
            for expert in 0..2 {
                let base = format!("layers.{layer}.ffn.experts.{expert}.{role}");
                // Identical experts make the effect of distinct IQ calibration observable.
                tensors.push((
                    format!("{base}.weight"),
                    "I8",
                    vec![rows, cols / 2],
                    &[0x21, 0x6d, 0x73, 0xc4, 0x5e, 0x39, 0xb2, 0xf1],
                ));
                tensors.push((format!("{base}.scale"), "U8", vec![rows, cols / 32], &[127]));
            }
        }
    }
    write_checkpoint(dir, &value, inputs, &tensors);
    tokenizer(dir);
}

#[test]
fn deepseek41_mxfp4_profiles_pair_native_projector_with_exact_source_values() {
    use crate::inference::models::deepseek4::{weights, Deepseek4Model};

    let source = tempfile::tempdir().unwrap();
    let inputs = official_inputs("BF16");
    write_paired_profile_source(source.path(), &inputs, 32);
    for (profile, table_type) in [
        ("deepseek41-mxfp4-lossless", NativeType::MXFP8),
        ("deepseek41-mxfp4", NativeType::Q8_0),
    ] {
        let dest = tempfile::tempdir().unwrap();
        let mut a = args(
            source.path(),
            &dest.path().join("model.hf2q.json"),
            ConvertMode::Paired {
                projector_output: None,
            },
        );
        a.selector = QuantSelector::from_name(profile).unwrap();
        let reference = crate::input::hf_reference::HfModelReference::parse(
            "fixture/deepseek41-vision", None,
        ).unwrap().resolve(&"a".repeat(40)).unwrap();
        let planned = crate::plan_remote_native_product_bytes(
            source.path(), &a.selector, reference, &"b".repeat(64), true, false, false,
            a.imatrix.as_deref(),
        ).unwrap().unwrap();
        run_convert(a.clone()).unwrap();
        let (snapshot, target, _) = assert_paired_output(&a, &inputs);
        let manifest = snapshot.manifest();
        let text_bytes: u64 = manifest.text.shards.iter().map(|file| file.bytes).sum();
        assert_eq!(planned, text_bytes + manifest.companions[0].file.bytes);
        assert_eq!(snapshot.manifest().profile, profile);
        let config = Deepseek4Model::load_config_only(&target).unwrap();
        weights::validate_tensor_catalog(&target, &config).unwrap();
        let gate = target.read_tensor_f32_host("blk.1.engram_gate.weight").unwrap();
        assert!(gate.iter().all(|&v| v == -16641.0 / 16384.0));
        assert_eq!(target.metadata_string("hf2q.quantization.profile"), Some(profile));
        assert_eq!(
            target.tensor_info("per_layer_token_embd.weight").unwrap().ggml_type,
            table_type
        );
        assert_eq!(
            target.tensor_info("blk.1.ffn_gate_exps.weight").unwrap().ggml_type,
            NativeType::MXFP4
        );
    }
}

#[test]
fn deepseek41_projector_actual_paired_consumer_preserves_catalog_values_identity_and_no_clobber() {
    assert_eq!(std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref(), Ok("1"));
    let source = tempfile::tempdir().unwrap();
    let dest = tempfile::tempdir().unwrap();
    let inputs = official_inputs("BF16");
    write_source(source.path(), &config(), &inputs, true);
    tokenizer(source.path());
    let output = dest.path().join("model.hf2q.json");
    let args = args(
        source.path(),
        &output,
        ConvertMode::Paired {
            projector_output: None,
        },
    );
    run_convert(args.clone()).unwrap();
    let (snapshot, _, _) = assert_paired_output(&args, &inputs);
    let descriptor = fs::read(&output).unwrap();
    let files = committed_files(&snapshot);
    let mut no_clobber = args.clone();
    no_clobber.no_clobber = true;
    assert!(run_convert(no_clobber).is_err());
    assert_publication_unchanged(&output, &descriptor, &snapshot, &files);
    // A source mismatch cannot replace the committed generation or its proof.
    let mut broken = inputs.clone();
    broken.retain(|input| input.name != "image_end");
    write_source(source.path(), &config(), &broken, true);
    assert!(run_convert(args).is_err());
    assert_publication_unchanged(&output, &descriptor, &snapshot, &files);
}

#[test]
fn deepseek41_projector_external_paired_override_is_refused_before_output_side_effects() {
    assert_eq!(std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref(), Ok("1"));
    let source = tempfile::tempdir().unwrap();
    let dest = tempfile::tempdir().unwrap();
    write_source(source.path(), &config(), &official_inputs("BF16"), true);
    tokenizer(source.path());
    let output = dest.path().join("bundle/model.hf2q.json");
    let external = dest.path().join("external/projector.gguf");
    let error = run_convert(args(
        source.path(),
        &output,
        ConvertMode::Paired {
            projector_output: Some(external),
        },
    ))
    .unwrap_err()
    .to_string();
    assert!(error.contains("--mmproj-output"), "{error}");
    assert!(error.contains("immutable split generations"), "{error}");
    assert!(fs::read_dir(dest.path()).unwrap().next().is_none());
}

#[test]
fn deepseek41_projector_actual_f16_source_uses_exact_native_catalog_without_dense_casts() {
    assert_eq!(std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref(), Ok("1"));
    let dir = tempfile::tempdir().unwrap();
    let inputs = official_inputs("F16");
    write_source(dir.path(), &config(), &inputs, false);
    let output = dir.path().join("projector.gguf");
    run_convert(args(dir.path(), &output, ConvertMode::ProjectorOnly)).unwrap();
    assert_values(&output, &inputs, "F16");
    let receipt: ConversionReceipt =
        serde_json::from_slice(&fs::read(receipt_path(&output)).unwrap()).unwrap();
    assert_eq!(receipt.quant_selector, "f16-mmproj");
}

#[test]
fn deepseek41_projector_malformed_missing_cross_family_and_mixed_dtypes_never_publish() {
    assert_eq!(std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref(), Ok("1"));
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("refused.gguf");
    let dest = tempfile::tempdir().unwrap();
    let paired_output = dest.path().join("committed.hf2q.json");
    write_source(dir.path(), &config(), &official_inputs("BF16"), true);
    tokenizer(dir.path());
    let paired_args = args(
        dir.path(),
        &paired_output,
        ConvertMode::Paired {
            projector_output: None,
        },
    );
    run_convert(paired_args.clone()).unwrap();
    let snapshot = resolve_split_bundle(&paired_output).unwrap().unwrap();
    let descriptor = fs::read(&paired_output).unwrap();
    let files = committed_files(&snapshot);
    for case in 0..14 {
        let mut inputs = official_inputs("BF16");
        let mut config = config();
        match case {
            0 => {
                inputs.remove(8);
            }
            1 => inputs.push(Input {
                name: "image_pad".into(),
                shape: vec![5120],
                dtype: "F32",
                outputs: vec![],
            }),
            2 => inputs[4].shape = vec![588, 1024],
            3 => inputs[2].dtype = "F16",
            4 => inputs[0].dtype = "F32",
            5 => inputs[1].dtype = "I16",
            6 => config["vision_config"]["rope_theta"] = json!(20000),
            7 => config["vision_config"]["max_wh_ratio"] = json!(8),
            8 => inputs[10].name = "vision.blocks.01.attn.wqkv.weight".into(),
            9 => inputs.push(Input {
                name: "vision.unexpected.scale".into(),
                shape: vec![8],
                dtype: "F32",
                outputs: vec![],
            }),
            10 => inputs.push(Input {
                name: "vision.unexpected.engram.k_weight".into(),
                shape: vec![8],
                dtype: "BF16",
                outputs: vec![],
            }),
            11 => config["text_config"]["hidden_size"] = json!(4096),
            12 => config["architectures"] = json!(["Qwen3VLForConditionalGeneration"]),
            _ => config["text_config"]["model_type"] = json!("deepseek_v4_text"),
        }
        write_source(dir.path(), &config, &inputs, false);
        let result = run_convert(args(dir.path(), &output, ConvertMode::ProjectorOnly));
        assert!(result.is_err(), "malformed case {case}");
        assert!(!output.exists());
        assert!(!receipt_path(&output).exists());
        assert!(!tensor_conversion_receipt_path(&output).exists());
        write_source(dir.path(), &config, &inputs, true);
        assert!(
            run_convert(paired_args.clone()).is_err(),
            "malformed paired case {case}"
        );
        assert_publication_unchanged(&paired_output, &descriptor, &snapshot, &files);
    }
    let mut config = config();
    config["model_type"] = json!("deepseek_v4");
    config["architectures"] = json!(["DeepseekV4ForCausalLM"]);
    write_source(dir.path(), &config, &official_inputs("BF16"), false);
    assert!(HfModelSource::open_projector(
        dir.path(), &QuantSelector::from_name("deepseek41-mxfp4-lossless").unwrap(),
    ).is_err());
}

#[test]
fn deepseek41_projector_text_only_keeps_explicit_exclusion_and_dry_run_writes_nothing() {
    assert_eq!(std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref(), Ok("1"));
    let dir = tempfile::tempdir().unwrap();
    let inputs = official_inputs("BF16");
    write_source(dir.path(), &config(), &inputs, true);
    tokenizer(dir.path());
    let source = HfModelSource::open(dir.path()).unwrap();
    assert_eq!(source.excluded_vision_tensor_count(), 266);
    assert!(source
        .tensor_metas()
        .all(|meta| !crate::convert::arch::deepseek41::is_vision_tensor(&meta.name)));
    let output = dir.path().join("text.hf2q.json");
    run_convert(args(dir.path(), &output, ConvertMode::TextOnly)).unwrap();
    let snapshot = resolve_split_bundle(&output).unwrap().unwrap();
    let gguf = GgufFile::open(snapshot.first_shard_path()).unwrap();
    assert_eq!(
        gguf.metadata_string("general.architecture"),
        Some("deepseek41")
    );
    assert!(gguf.metadata(KEY_MMPROJ_SHA256).is_none());
    assert!(snapshot.projector_path().is_none());
    assert!(snapshot.manifest().companions.is_empty());
    assert!(!snapshot.generation_dir().join("mmproj.gguf").exists());
    let receipt = assert_manifest_receipt(&output, &snapshot);
    assert_eq!(receipt.excluded_vision.tensor_count, 266);
    let dry_dest = tempfile::tempdir().unwrap();
    let dry = dry_dest.path().join("dry.hf2q.json");
    let mut dry_args = args(
        dir.path(),
        &dry,
        ConvertMode::Paired {
            projector_output: None,
        },
    );
    dry_args.dry_run = true;
    run_convert(dry_args).unwrap();
    assert!(fs::read_dir(dry_dest.path()).unwrap().next().is_none());
    drop(source);
    let mut malformed_vision = inputs;
    malformed_vision[0].dtype = "I16";
    write_source(dir.path(), &config(), &malformed_vision, true);
    let explicit_text = dir.path().join("explicit-text.hf2q.json");
    run_convert(args(dir.path(), &explicit_text, ConvertMode::TextOnly)).unwrap();
    let explicit_snapshot = resolve_split_bundle(&explicit_text).unwrap().unwrap();
    assert!(GgufFile::open(explicit_snapshot.first_shard_path())
        .unwrap()
        .metadata(KEY_MMPROJ_SHA256)
        .is_none());
    assert!(explicit_snapshot.projector_path().is_none());
    assert!(explicit_snapshot.manifest().companions.is_empty());
    assert!(!explicit_snapshot.generation_dir().join("mmproj.gguf").exists());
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

//! Owned conversion proofs. No external artifact is treated as an owned output.
use super::*;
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

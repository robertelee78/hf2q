//! Reconstruct the exact publisher headers from the family catalog. The
//! independent B1 digests in the inspector cover every name, type, dimension,
//! offset, shard assignment and config field. No weights or network needed.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;

use serde_json::json;
use tempfile::TempDir;

use super::{inspect, Catalog};
use crate::input::config_parser::qwen4::{self, plan};

fn synthetic() -> TempDir {
    let root = tempfile::tempdir().unwrap();
    let mut config = qwen4::contract();
    config.sort_all_objects();
    // Match the exponent padding in the publisher's config.json.
    let config = serde_json::to_string_pretty(&config).unwrap().replace("1e-6", "1e-06");
    fs::write(root.path().join("config.json"), config).unwrap();

    let catalog = Catalog::new(&plan()).unwrap();
    let mut shards = vec![Vec::new(); 33];
    let mut weights = BTreeMap::new();
    // One base-36 shard ordinal per lexically sorted B1 weight_map key.
    // This retains the actual partition without embedding 150 KiB of names.
    let mut ordinals = include_str!("shards.txt").chars().filter_map(|c| c.to_digit(36));
    for (key, (shape, dtype)) in catalog.sources().unwrap() {
        let number = ordinals.next().unwrap() as usize;
        weights.insert(key, format!("model-{number:05}-of-00033.safetensors"));
        shards[number - 1].push((key, shape, dtype));
    }
    assert!(ordinals.next().is_none());
    let index = json!({"metadata": {"total_size": 113646523896.0}, "weight_map": weights});
    fs::write(root.path().join("model.safetensors.index.json"),
        format!("{}\n", serde_json::to_string_pretty(&index).unwrap())).unwrap();

    for (i, mut shard) in shards.into_iter().enumerate() {
        let mut header = json!({"__metadata__": {"format": "pt"}});
        let mut offset = 0u64;
        shard.sort_by_key(|(_, _, dtype)| *dtype != "I64");
        for (key, shape, dtype) in shard {
            let width = if dtype == "I64" { 8 } else { 2 };
            let end = offset + width * shape.iter().product::<usize>() as u64;
            header[key] = json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, end]});
            offset = end;
        }
        let mut bytes = serde_json::to_vec(&header).unwrap();
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        let path = root.path().join(format!("model-{:05}-of-00033.safetensors", i + 1));
        let mut file = File::create(path).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        file.set_len(8 + bytes.len() as u64 + offset).unwrap();
    }
    root
}

#[test]
fn full_hf_preflight_rejects_extra_members_and_altered_last_header() {
    let dir = synthetic();
    let report = inspect(dir.path(), None).unwrap();
    assert!(report.contains("1466 tensors: 1102 text, 31 MTP, 333 vision"));
    let extra = dir.path().join("weights.safetensors");
    fs::write(&extra, []).unwrap();
    let error = inspect(dir.path(), None).unwrap_err();
    assert!(error.to_string().contains("unexpected Qwen4 shard"));
    fs::remove_file(extra).unwrap();

    let last = dir.path().join("model-00033-of-00033.safetensors");
    let mut file = File::options().write(true).open(&last).unwrap();
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(8)).unwrap();
    file.write_all(b"[").unwrap();
    let error = inspect(dir.path(), None).unwrap_err();
    assert!(error.to_string().contains("model-00033-of-00033.safetensors: ADR-069 B1 SHA-256 mismatch"));
    fs::remove_file(last).unwrap();
    let error = inspect(dir.path(), None).unwrap_err();
    assert!(error.to_string().contains("model-00033-of-00033.safetensors: missing"));
}

#[test]
fn config_refusals_precede_index_and_shard_access() {
    let dir = tempfile::tempdir().unwrap();
    for (field, replacement) in [
        ("/text_config/rope_parameters/partial_rotary_factor", json!(0.5)),
        ("/text_config/ple_layer_ids", json!([1])),
        ("/text_config/layer_types/3", json!("linear_attention")),
        ("/text_config/mtp/layer_types/0", json!("linear_attention")),
        ("/text_config/indexer_kv_heads", json!(2)),
        ("/text_config/num_experts", json!(512)),
        ("/vision_config/deepstack_visual_indexes", json!([3])),
        ("/architectures", json!(["Qwen3_5MoeForConditionalGeneration"])),
        ("/architectures", json!(["Qwen4ExpForConditionalGeneration"])),
        ("/model_type", json!("qwen4")),
    ] {
        let mut config = qwen4::contract();
        *config.pointer_mut(field).unwrap() = replacement;
        fs::write(dir.path().join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        let error = inspect(dir.path(), None).unwrap_err().to_string();
        assert!(error.contains("invalid config.") || error.contains("expected Qwen4Moe"), "{error}");
    }
}

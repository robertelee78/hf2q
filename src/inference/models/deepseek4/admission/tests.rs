//! Real B2 model metadata and tensor geometry. Only the directories exist on
//! disk; no weights, network, Metal context or device mappings are involved.

use std::io::Write;

use super::super::weights::required_tensor_specs;
use super::*;
use crate::quantize::ggml_quants::GgmlType as Wire;

const FIRST: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/deepseek41/engram-shard1.gguf-prefix"
));

fn string(bytes: &mut Vec<u8>, name: &str) {
    bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
    bytes.extend_from_slice(name.as_bytes());
}

fn inspect(mut bytes: Vec<u8>) -> Result<Deepseek4Config> {
    // The bounded fixture has the first 63 keys. Fill in the vocabulary
    // normally derived from the token embeddings on a later shard.
    bytes[16..24].copy_from_slice(&64_u64.to_le_bytes());
    string(&mut bytes, "deepseek41.vocab_size");
    bytes.extend_from_slice(&4_u32.to_le_bytes());
    bytes.extend_from_slice(&129_280_u32.to_le_bytes());
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    let mut file = tempfile::tempfile()?;
    file.write_all(&bytes)?;
    config(&GgufFile::from_file(file)?)
}

#[test]
fn hosted_b2_refuses_plausible_but_unpinned_metadata() {
    inspect(FIRST.to_vec()).unwrap();
    for (key, skip, replacement) in [
        ("deepseek41.rope.scaling.factor", 0, 8_f32.to_bits()),
        ("deepseek41.embedding_length_out", 0, 5120),
        ("deepseek41.attention.indexer.source_layers", 12 + 7 * 4, 37),
        ("deepseek41.engram.token_map", 12 + 3 * 4, 4),
    ] {
        let mut bytes = FIRST.to_vec();
        let start = bytes
            .windows(key.len())
            .position(|v| v == key.as_bytes())
            .unwrap();
        let value = start + key.len() + 4 + skip;
        bytes[value..value + 4].copy_from_slice(&replacement.to_le_bytes());
        assert!(inspect(bytes).is_err(), "accepted {key} drift");
    }
}

fn split_keys(header: &mut Vec<u8>, index: u16) {
    for (name, value) in [("split.no", index), ("split.count", 3)] {
        string(header, name);
        header.extend_from_slice(&2_u32.to_le_bytes());
        header.extend_from_slice(&value.to_le_bytes());
    }
    string(header, "split.tensors.count");
    header.extend_from_slice(&5_u32.to_le_bytes());
    header.extend_from_slice(&1043_i32.to_le_bytes());
}

fn sparse_set(dir: &std::path::Path, expert_type: Wire) -> GgufFile {
    let member = |i| dir.join(format!("model-{i:05}-of-00003.gguf"));
    let cfg = inspect(FIRST.to_vec()).unwrap();
    let specs = required_tensor_specs(&cfg);
    let mut first = FIRST.to_vec();
    first[16..24].copy_from_slice(&66_u64.to_le_bytes());
    split_keys(&mut first, 0);
    std::fs::write(member(1), first).unwrap();
    for index in [1, 2] {
        let table = index == 1;
        let count = if table { 1 } else { specs.len() - 1 };
        let mut header = b"GGUF".to_vec();
        header.extend_from_slice(&3_u32.to_le_bytes());
        header.extend_from_slice(&(count as u64).to_le_bytes());
        header.extend_from_slice(&3_u64.to_le_bytes());
        split_keys(&mut header, index);
        let mut end = 0_usize;
        for spec in &specs {
            if (spec.name == ENGRAM_TABLE_NAME) != table {
                continue;
            }
            let ty = if table {
                Wire::Q8_0
            } else if spec.name == "blk.39.ffn_down_exps.weight" {
                expert_type
            } else if spec.name.ends_with("_exps.weight") {
                Wire::MXFP4
            } else if spec.role == TensorRole::ElementwiseF32 {
                Wire::F32
            } else {
                Wire::Q8_0
            };
            string(&mut header, &spec.name);
            header.extend_from_slice(&(spec.shape.len() as u32).to_le_bytes());
            for &dim in spec.shape.iter().rev() {
                header.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            header.extend_from_slice(&(ty as u32).to_le_bytes());
            end = end.next_multiple_of(32);
            header.extend_from_slice(&(end as u64).to_le_bytes());
            let (width, outer) = spec.shape.split_last().unwrap();
            end += ty.row_size(*width) * outer.iter().product::<usize>();
        }
        header.resize(header.len().next_multiple_of(32), 0);
        let mut file = std::fs::File::create_new(member(index + 1)).unwrap();
        file.write_all(&header).unwrap();
        file.set_len((header.len() + end) as u64).unwrap();
    }
    crate::inference::gguf_storage::open(&member(1)).unwrap()
}

#[test]
fn hosted_b2_merged_catalog_includes_late_experts_but_excludes_table_from_ram() {
    let dir = tempfile::tempdir().unwrap();
    let gguf = sparse_set(dir.path(), Wire::MXFP4);
    let cfg = config(&gguf).unwrap();
    let plan = load_resource_admission::plan(
        &gguf,
        cfg.max_position_embeddings,
        EngineMode::SlotAware { max_slots: 4 },
        load_resource_admission::AllocationProfile::default(),
        512 << 30,
    )
    .unwrap();
    validate_catalog(
        &gguf,
        &cfg,
        "UD-Q4_K_XL",
        plan.envelope.prefill_rows.try_into().unwrap(),
    )
    .unwrap();
    assert_eq!(plan.excluded_engram_bytes, 208_902_215_200);
    assert_eq!(plan.planned_kv_bytes, 4 * 3_360_710_656);
    assert!(plan
        .require_admission(&CapacitySnapshot::for_info())
        .is_err());
    let old_table = validate_catalog(&gguf, &cfg, "UD-Q8_K_XL", 32).unwrap_err();
    assert!(old_table.to_string().contains("MXFP8"));
    let wrong_table = validate_catalog(&gguf, &cfg, "UD-IQ3_S", 32).unwrap_err();
    assert!(wrong_table.to_string().contains("Q6_K"));
}

#[test]
#[ignore = "opt-in: actual Metal capacity for the short-context four-slot profile"]
fn hosted_b2_short_context_fits_on_studio() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let dir = tempfile::tempdir()?;
    let gguf = sparse_set(dir.path(), Wire::MXFP4);
    let cfg = config(&gguf)?;
    let device = MlxDevice::new()?;
    let capacity = CapacitySnapshot::for_device(&device)?;
    let plan = load_resource_admission::plan(
        &gguf,
        8192,
        EngineMode::SlotAware { max_slots: 4 },
        load_resource_admission::AllocationProfile::default(),
        capacity.physical_memory_bytes()?,
    )?;
    validate_catalog(&gguf, &cfg, "UD-Q4_K_XL", plan.envelope.prefill_rows.try_into()?)?;
    eprintln!("{}", plan.report(&capacity, None)?);
    plan.require_admission(&capacity)
}

#[test]
fn hosted_b2_rejects_one_incompatible_routed_matrix_after_the_table() {
    let dir = tempfile::tempdir().unwrap();
    let gguf = sparse_set(dir.path(), Wire::BF16);
    let error = validate_catalog(&gguf, &config(&gguf).unwrap(), "UD-Q4_K_XL", 32).unwrap_err();
    assert!(error.to_string().contains("blk.39.ffn_down_exps.weight"));
}

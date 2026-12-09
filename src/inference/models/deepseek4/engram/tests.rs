use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::quantize::ggml_quants::GgmlType;
use std::fs::File;

fn fixture(rows: u64) -> (tempfile::TempDir, std::path::PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("inputs.gguf");
    let metadata = [
        ("deepseek41.ple.layers", MetaValue::ArrayU32(vec![1])),
        ("deepseek41.ple.ngram_size", MetaValue::U32(2)),
        ("deepseek41.ple.heads_per_ngram", MetaValue::U32(1)),
        (
            "deepseek41.ple.layer_multipliers",
            MetaValue::ArrayU64(vec![1, 3]),
        ),
        ("deepseek41.ple.head_offsets", MetaValue::ArrayU64(vec![0])),
        (
            "deepseek41.ple.head_vocab_sizes",
            MetaValue::ArrayU64(vec![5]),
        ),
        ("deepseek41.engram.pad_token_id", MetaValue::U32(0)),
        (
            "deepseek41.engram.token_map",
            MetaValue::ArrayI32(vec![0, 1, 2, 3, 4]),
        ),
    ];
    let mut writer = GgufWriter::new(File::create(&path).unwrap());
    writer.write_header(1, metadata.len() as u64).unwrap();
    for (name, value) in &metadata {
        writer.write_metadata_kv(name, value).unwrap();
    }
    let index = writer
        .reserve_tensor_info(reader::ENGRAM_TABLE_NAME, &[256, rows], GgmlType::BF16)
        .unwrap();
    writer.pad_to_alignment().unwrap();
    let bytes: Vec<u8> = (0..rows)
        .flat_map(|row| {
            (0..256).flat_map(move |column| (0x3c00_u16 + row as u16 * 256 + column).to_le_bytes())
        })
        .collect();
    writer.stream_tensor_payload(index, &bytes).unwrap();
    writer.finalize().unwrap();
    (directory, path)
}

fn open(path: &std::path::Path) -> GgufFile {
    GgufFile::open(path)
        .unwrap()
        .with_tensor_exclusions(&[reader::ENGRAM_TABLE_NAME])
        .unwrap()
}

fn expected(rows: &[u16]) -> Vec<u16> {
    rows.iter()
        .flat_map(|&row| (0..256).map(move |column| 0x3c00 + row * 256 + column))
        .collect()
}

fn bits(values: &[bf16]) -> Vec<u16> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn hash_to_retained_rows_commits_only_completed_gathers() {
    let (_directory, path) = fixture(5);
    let gguf = open(&path);
    let mut inputs = EngramInputs::new(&gguf, 3, 2, EngramIoPolicy::Buffered).unwrap();
    drop(gguf);
    // [1,0] => 1; [2,1] => (2 XOR 3) mod 5 = 1.
    let mut state = inputs.new_sequence();
    assert_eq!(
        bits(inputs.gather(&mut state, 0, &[1, 2], None).unwrap()),
        expected(&[1, 1])
    );
    assert_eq!(state.next_position(), 2);
    // [3,2] => (3 XOR 6) mod 5 = 0. Cancel/drop never publish history,
    // even if the disk work happens to finish before cancellation.
    inputs
        .prefetch(&mut state, 2, &[3], None)
        .unwrap()
        .cancel()
        .unwrap();
    assert_eq!(state.next_position(), 2);
    drop(inputs.prefetch(&mut state, 2, &[3], None).unwrap());
    assert_eq!(state.next_position(), 2);
    assert_eq!(
        bits(
            inputs
                .prefetch(&mut state, 2, &[3], None)
                .unwrap()
                .wait()
                .unwrap()
        ),
        expected(&[0])
    );
    assert_eq!(state.next_position(), 3);
    // The retained owner remains usable after the parser and pathname vanish.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        bits(inputs.gather(&mut state, 3, &[4], Some(&[false])).unwrap()),
        expected(&[0])
    );
    assert_eq!(state.next_position(), 4);
}

#[test]
fn invalid_chunks_and_failed_disk_reads_preserve_caller_hash_history() {
    let (_directory, path) = fixture(5);
    let mut inputs = EngramInputs::new(&open(&path), 3, 2, EngramIoPolicy::Buffered).unwrap();
    let mut state = inputs.new_sequence();
    assert!(inputs.gather(&mut state, 0, &[1, u32::MAX], None).is_err());
    assert!(inputs.gather(&mut state, 0, &[1, 2, 3, 4], None).is_err());
    assert!(inputs.gather(&mut state, 1, &[1], None).is_err());
    assert_eq!(state.next_position(), 0);
    let end = inputs.reader.source_range().end;
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(end - 512)
        .unwrap();
    // Same-inode mutation is unsupported; its actual short read must still
    // join all readers and must not turn a partial gather into committed state.
    assert!(inputs.gather(&mut state, 0, &[4], None).is_err());
    assert_eq!(state.next_position(), 0);
    assert_eq!(
        bits(inputs.gather(&mut state, 0, &[1], None).unwrap()),
        expected(&[1])
    );
    assert_eq!(state.next_position(), 1);
}

#[test]
fn table_geometry_exclusion_and_chunk_capacity_fail_before_admission() {
    let (_directory, path) = fixture(6);
    assert!(EngramInputs::new(&open(&path), 3, 2, EngramIoPolicy::Buffered).is_err());
    let (_directory, path) = fixture(5);
    assert!(EngramInputs::new(
        &GgufFile::open(&path).unwrap(),
        3,
        2,
        EngramIoPolicy::Buffered
    )
    .is_err());
    assert!(EngramInputs::new(&open(&path), 0, 1, EngramIoPolicy::Buffered).is_err());
    assert!(EngramInputs::new(
        &open(&path),
        MAX_ENGRAM_CHUNK_TOKENS + 1,
        1,
        EngramIoPolicy::Buffered
    )
    .is_err());
}

#[test]
fn exact_official_hashes_survive_prefill_decode_boundaries_and_image_stops() {
    use sha2::{Digest, Sha256};
    let oracle: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/scripts/fixtures/adr066-engram-hash-oracle.json"
    )))
    .unwrap();
    let prefix = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/deepseek41/engram-shard1.gguf-prefix"
    ));
    assert_eq!(
        hex::encode(Sha256::digest(prefix)),
        "f0be22d11dbde5b6f92624dc1c1ef61e60236697df82715f5911ac494b190ee1"
    );
    let mut inspection = prefix.to_vec();
    inspection[16..24].copy_from_slice(&63_u64.to_le_bytes());
    inspection.resize(inspection.len().div_ceil(32) * 32, 0);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("metadata.gguf");
    std::fs::write(&path, inspection).unwrap();
    let config = EngramHashConfig::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    let chunks: Vec<usize> = oracle["chunk_lengths"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    for sequence in 0..oracle["tokens"].as_array().unwrap().len() {
        let tokens: Vec<u32> = oracle["tokens"][sequence]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let mask: Vec<bool> = oracle["live_mask"][sequence]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let expected: Vec<u64> = oracle["expected_global_row_ids"][sequence]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|token| token.as_array().unwrap().iter())
            .flat_map(|layer| {
                layer
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
            })
            .collect();
        let mut whole = vec![u64::MAX; config.output_len(tokens.len()).unwrap()];
        config
            .hash_chunk(
                &mut config.new_sequence(),
                0,
                &tokens,
                Some(&mask),
                &mut whole,
            )
            .unwrap();
        assert_eq!(
            whole, expected,
            "sequence {sequence}: pinned official Torch forward"
        );
        let mut state = config.new_sequence();
        let mut chunked = vec![u64::MAX; whole.len()];
        let mut start = 0;
        for &count in &chunks {
            let end = start + count;
            let columns = config.output_columns();
            config
                .hash_chunk(
                    &mut state,
                    start as u64,
                    &tokens[start..end],
                    Some(&mask[start..end]),
                    &mut chunked[start * columns..end * columns],
                )
                .unwrap();
            start = end;
        }
        assert_eq!(
            chunked, expected,
            "sequence {sequence}: chunked prefill/decode"
        );
        assert_eq!(state.next_position(), tokens.len() as u64);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn default_reader_gathers_exact_retained_rows_with_no_table_mapping() {
    let (_directory, path) = fixture(5);
    let gguf = open(&path);
    let mut reader = EngramReader::new(&gguf, EngramReaderConfig::default()).unwrap();
    drop(gguf);
    std::fs::remove_file(path).unwrap();
    assert_eq!(
        bits(reader.gather(&[4, 1, 4]).unwrap()),
        expected(&[4, 1, 4])
    );
}

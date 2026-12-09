use std::fs::File;
use std::sync::Arc;

use mlx_native::gguf::GgufFile;

use crate::backends::gguf::types::MetaValue;
use crate::backends::gguf::writer::GgufWriter;

use super::{EngramHashConfig, EngramHashState};

// Hand-worked fixture: raw 0 is pad, compressed to 2; raw 0 and raw 3
// intentionally collide. None of these values comes from converter helpers.
fn tiny_metadata() -> Vec<(String, MetaValue)> {
    vec![
        (
            "deepseek41.ple.layers".into(),
            MetaValue::ArrayU32(vec![1, 14]),
        ),
        ("deepseek41.ple.ngram_size".into(), MetaValue::U32(4)),
        ("deepseek41.ple.heads_per_ngram".into(), MetaValue::U32(2)),
        (
            "deepseek41.ple.layer_multipliers".into(),
            MetaValue::ArrayU64(vec![1, 3, 5, 7, 3, 1, 7, 5]),
        ),
        (
            "deepseek41.ple.head_offsets".into(),
            MetaValue::ArrayU64(vec![0, 5, 12, 23, 36, 53, 72, 95, 124, 155, 192, 233]),
        ),
        (
            "deepseek41.ple.head_vocab_sizes".into(),
            MetaValue::ArrayU64(vec![5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]),
        ),
        ("deepseek41.engram.pad_token_id".into(), MetaValue::U32(0)),
        (
            "deepseek41.engram.token_map".into(),
            MetaValue::ArrayI32(vec![2, 0, 1, 2, 3, 4]),
        ),
    ]
}

fn replace(metadata: &mut [(String, MetaValue)], key: &str, value: MetaValue) {
    metadata.iter_mut().find(|(name, _)| name == key).unwrap().1 = value;
}

fn parse(metadata: &[(String, MetaValue)]) -> anyhow::Result<EngramHashConfig> {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("hash.gguf");
    let mut writer = GgufWriter::new(File::create(&path).unwrap());
    writer.write_header(0, metadata.len() as u64).unwrap();
    for (key, value) in metadata {
        writer.write_metadata_kv(key, value).unwrap();
    }
    writer.pad_to_alignment().unwrap();
    writer.finalize().unwrap();
    EngramHashConfig::from_gguf(&GgufFile::open(&path).unwrap())
}

fn parse_padded(metadata: &[(String, MetaValue)], rows: usize) -> anyhow::Result<EngramHashConfig> {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("padded.gguf");
    let mut writer = GgufWriter::new(File::create(&path).unwrap());
    writer.write_header(1, metadata.len() as u64).unwrap();
    for (key, value) in metadata {
        writer.write_metadata_kv(key, value).unwrap();
    }
    writer.reserve_tensor_info("per_layer_token_embd.weight", &[32, rows as u64],
        crate::quantize::ggml_quants::GgmlType::BF16).unwrap();
    writer.pad_to_alignment().unwrap();
    writer.stream_tensor_payload(0, &vec![0; rows * 32 * 2]).unwrap();
    writer.finalize().unwrap();
    EngramHashConfig::from_gguf(&GgufFile::open(&path).unwrap())
}

#[test]
fn padded_tables_shift_only_later_layer_ids_and_bind_actual_capacity() {
    let mut metadata = tiny_metadata();
    let offsets = [0, 5, 12, 23, 36, 53, 128, 151, 180, 211, 248, 289];
    replace(&mut metadata, "deepseek41.ple.head_offsets", MetaValue::ArrayU64(offsets.into()));
    metadata.push(("deepseek41.engram.table_rows_per_layer".into(), MetaValue::ArrayU32(vec![128, 256])));
    let config = parse_padded(&metadata, 384).unwrap();
    assert_eq!(config.total_table_rows(), 384);
    let ids = hash(&config, &mut config.new_sequence(), &[4, 2, 5, 3], Some(&[true, true, false, true]));
    for (actual, original) in ids.chunks_exact(12).zip(MASKED_IDS.chunks_exact(12)) {
        assert_eq!(&actual[..6], &original[..6]);
        assert!(actual[6..].iter().zip(&original[6..]).all(|(&a, &b)| a == b + 56));
    }
    assert!(parse_padded(&metadata, 383).is_err());
    assert!(parse(&metadata).is_err()); // No actual table: no capacity authority.
    for capacities in [
        MetaValue::ArrayU32(vec![71, 256]), // First layer's buckets need 72 rows.
        MetaValue::ArrayU32(vec![128, 203]), // Second layer needs 204 rows.
        MetaValue::ArrayU32(vec![128]),
        MetaValue::ArrayU32(vec![128, 0]),
        MetaValue::ArrayU64(vec![128, u64::MAX]), // Unsupported width cannot truncate.
        MetaValue::ArrayI32(vec![128, -1]),
    ] {
        let mut malformed = metadata.clone();
        replace(&mut malformed, "deepseek41.engram.table_rows_per_layer", capacities);
        assert!(parse_padded(&malformed, 384).is_err());
    }
    for index in [0, 1, 6, 7] {
        let mut malformed = metadata.clone();
        let mut bad = offsets.to_vec();
        bad[index] += 1;
        replace(&mut malformed, "deepseek41.ple.head_offsets", MetaValue::ArrayU64(bad));
        assert!(parse_padded(&malformed, 384).is_err());
    }
    let mut overflow = metadata;
    let mut sizes = vec![5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43];
    sizes[0] = u64::MAX;
    replace(&mut overflow, "deepseek41.ple.head_vocab_sizes", MetaValue::ArrayU64(sizes));
    assert!(parse_padded(&overflow, 384).is_err());
}

fn tiny_config() -> EngramHashConfig {
    parse(&tiny_metadata()).unwrap()
}

fn hash(
    config: &EngramHashConfig,
    state: &mut EngramHashState,
    tokens: &[u32],
    mask: Option<&[bool]>,
) -> Vec<u64> {
    let mut output = vec![u64::MAX; config.output_len(tokens.len()).unwrap()];
    let start = state.next_position();
    config
        .hash_chunk(state, start, tokens, mask, &mut output)
        .unwrap();
    output
}

fn assert_same_state(actual: &EngramHashState, expected: &EngramHashState) {
    assert!(Arc::ptr_eq(&actual.metadata, &expected.metadata));
    assert_eq!(actual.next_position, expected.next_position);
    assert_eq!(actual.history, expected.history);
    assert_eq!(actual.history_len, expected.history_len);
}

// Tokens [4, 2, 5, 3], mask [true, true, false, true], compressed to
// [3, 1, DEAD, 2]. At start the lookback is [3,2,2,2], so layer 0's
// rolling XOR values are 5,15,1 and layer 1's are 11,5,15. DEAD and
// the immediately following compressed-pad token both see [2,2,2,2].
const MASKED_IDS: [u64; 48] = [
    0, 10, 16, 25, 37, 54, 83, 106, 129, 160, 207, 248, 3, 6, 14, 25, 48, 65, 72, 95, 138, 169,
    196, 237, 4, 9, 15, 24, 36, 53, 76, 99, 134, 165, 192, 233, 4, 9, 15, 24, 36, 53, 76, 99, 134,
    165, 192, 233,
];

#[test]
fn hand_worked_ids_cover_compression_start_dead_and_global_layer_offsets() {
    let config = tiny_config();
    assert_eq!(config.layers(), &[1, 14]);
    assert_eq!(config.ngram_size(), 4);
    assert_eq!(config.heads_per_ngram(), 2);
    assert_eq!(config.columns_per_layer(), 6);
    assert_eq!(config.output_columns(), 12);
    assert_eq!(config.total_table_rows(), 276);
    let mut state = config.new_sequence();
    let output = hash(
        &config,
        &mut state,
        &[4, 2, 5, 3],
        Some(&[true, true, false, true]),
    );
    assert_eq!(output, MASKED_IDS);
    assert_eq!(state.next_position(), 4);
    assert_eq!(state.history, [2, -1, 1]);
    assert_eq!(state.history_len, 3);
    // The barrier remains effective two positions after DEAD, then naturally
    // leaves the bounded history. These decode calls must not see older IDs.
    assert_eq!(hash(&config, &mut state, &[4], None), &MASKED_IDS[..12]);
    assert_eq!(hash(&config, &mut state, &[2], None), &MASKED_IDS[12..24]);
    assert_eq!(
        hash(&config, &mut state, &[5], None),
        [2, 5, 20, 31, 42, 59, 85, 108, 148, 179, 210, 251]
    );
}

#[test]
fn every_chunk_boundary_preserves_exact_dead_barrier_ids() {
    let config = tiny_config();
    let tokens = [4, 2, 5, 3];
    let mask = [true, true, false, true];
    // Enumerate all partitions, including a split directly before/after DEAD.
    for boundaries in 0_u8..8 {
        let mut state = config.new_sequence();
        let mut output = Vec::new();
        let mut start = 0;
        for end in 1..=tokens.len() {
            if end == tokens.len() || boundaries & (1 << (end - 1)) != 0 {
                output.extend(hash(
                    &config,
                    &mut state,
                    &tokens[start..end],
                    Some(&mask[start..end]),
                ));
                start = end;
            }
        }
        assert_eq!(output, MASKED_IDS, "partition {boundaries}");
    }
}

#[test]
fn repeated_tokens_fill_then_roll_only_bounded_history() {
    let config = tiny_config();
    let expected = [
        0, 10, 16, 25, 37, 54, 83, 106, 129, 160, 207, 248, 0, 8, 12, 23, 50, 67, 82, 105, 128,
        159, 206, 247, 0, 8, 17, 28, 47, 64, 82, 105, 124, 186, 213, 254, 0, 8, 17, 28, 52, 69, 82,
        105, 124, 186, 208, 249, 0, 8, 17, 28, 52, 69, 82, 105, 124, 186, 208, 249,
    ];
    let mut state = config.new_sequence();
    assert_eq!(hash(&config, &mut state, &[4; 5], None), expected);
    assert_eq!(state.history, [3; 3]);
    assert_eq!(state.history_len, 3);
    assert_eq!(state.next_position(), 5);
}

#[test]
fn dead_current_consecutive_dead_and_older_dead_stop_all_lookback() {
    let config = tiny_config();
    let padded = &MASKED_IDS[24..36];
    let mut state = config.new_sequence();
    assert_eq!(hash(&config, &mut state, &[4], Some(&[false])), padded);
    assert_eq!(hash(&config, &mut state, &[5], Some(&[false])), padded);
    assert_eq!(hash(&config, &mut state, &[4], None), &MASKED_IDS[..12]);
    assert_eq!(hash(&config, &mut state, &[2], None), &MASKED_IDS[12..24]);
    // DEAD is now two positions behind: it must hide the pre-DEAD history,
    // even after a chunk boundary. Compare against a brand-new sequence.
    let mut fresh = config.new_sequence();
    hash(&config, &mut fresh, &[4, 2], None);
    assert_eq!(
        hash(&config, &mut state, &[5], None),
        hash(&config, &mut fresh, &[5], None)
    );
}

#[test]
fn sequence_interleaving_config_clones_and_rollback_are_independent() {
    let config = tiny_config();
    let mut first = config.new_sequence();
    let mut second = config.new_sequence();
    assert_eq!(hash(&config, &mut first, &[4, 2], None), &MASKED_IDS[..24]);
    assert_eq!(hash(&config, &mut second, &[4], None), &MASKED_IDS[..12]);
    let snapshot = first.clone();
    assert_eq!(
        hash(&config.clone(), &mut first, &[5, 3], Some(&[false, true])),
        &MASKED_IDS[24..]
    );
    assert_eq!(hash(&config, &mut second, &[2], None), &MASKED_IDS[12..24]);
    let mut rolled_back = snapshot.clone();
    assert_eq!(
        hash(&config, &mut rolled_back, &[5, 3], Some(&[false, true])),
        &MASKED_IDS[24..]
    );
    assert_same_state(&first, &rolled_back);
    assert_eq!(snapshot.next_position(), 2);
    assert_eq!(second.next_position(), 2);
}

#[test]
fn all_supported_ngram_and_head_geometries_have_independent_start_hashes() {
    let primes = [
        5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
        101,
    ];
    // For compressed token 3 and pad 2, multipliers [1,3,5,7] give
    // these three running hashes, independently of geometry/head count.
    let rolling = [5_u64, 15, 1];
    for ngram in 2..=4 {
        for heads in 1..=8 {
            let columns = (ngram - 1) * heads;
            let sizes = primes[..columns].to_vec();
            let mut offsets = Vec::new();
            let mut total = 0;
            let mut expected = Vec::new();
            for (column, &size) in sizes.iter().enumerate() {
                offsets.push(total);
                expected.push(total + rolling[column / heads] % size);
                total += size;
            }
            let mut metadata = tiny_metadata();
            replace(
                &mut metadata,
                "deepseek41.ple.layers",
                MetaValue::ArrayU32(vec![9]),
            );
            replace(
                &mut metadata,
                "deepseek41.ple.ngram_size",
                MetaValue::U32(ngram as u32),
            );
            replace(
                &mut metadata,
                "deepseek41.ple.heads_per_ngram",
                MetaValue::U32(heads as u32),
            );
            replace(
                &mut metadata,
                "deepseek41.ple.layer_multipliers",
                MetaValue::ArrayU64(vec![1, 3, 5, 7][..ngram].to_vec()),
            );
            replace(
                &mut metadata,
                "deepseek41.ple.head_offsets",
                MetaValue::ArrayU64(offsets),
            );
            replace(
                &mut metadata,
                "deepseek41.ple.head_vocab_sizes",
                MetaValue::ArrayU64(sizes),
            );
            let config = parse(&metadata).unwrap();
            assert_eq!(
                hash(&config, &mut config.new_sequence(), &[4], None),
                expected
            );
        }
    }
}

fn assert_rejected_without_mutation(
    config: &EngramHashConfig,
    state: &mut EngramHashState,
    start: u64,
    tokens: &[u32],
    mask: Option<&[bool]>,
    output_len: usize,
) {
    let snapshot = state.clone();
    let mut output = vec![0xdead_beef; output_len];
    assert!(config
        .hash_chunk(state, start, tokens, mask, &mut output)
        .is_err());
    assert!(output.iter().all(|&row| row == 0xdead_beef));
    assert_same_state(state, &snapshot);
}

#[test]
fn malformed_chunks_fail_atomically_before_even_the_first_token() {
    let config = tiny_config();
    let mut state = config.new_sequence();
    hash(&config, &mut state, &[4, 2], None);
    let columns = config.output_columns();
    assert_rejected_without_mutation(&config, &mut state, 1, &[3], None, columns);
    assert_rejected_without_mutation(&config, &mut state, 3, &[3], None, columns);
    assert_rejected_without_mutation(&config, &mut state, 2, &[3], None, columns - 1);
    assert_rejected_without_mutation(&config, &mut state, 2, &[3], None, columns + 1);
    assert_rejected_without_mutation(&config, &mut state, 2, &[3], Some(&[]), columns);
    assert_rejected_without_mutation(&config, &mut state, 2, &[3], Some(&[true, true]), columns);
    assert_rejected_without_mutation(&config, &mut state, 2, &[3, 5, 6], None, 3 * columns);
    assert_rejected_without_mutation(
        &config,
        &mut state,
        2,
        &[3, 6],
        Some(&[true, false]),
        2 * columns,
    );
    assert_rejected_without_mutation(&config, &mut state, 2, &[u32::MAX], None, columns);
    let other_config = tiny_config();
    assert_rejected_without_mutation(&other_config, &mut state, 2, &[3], None, columns);
    assert!(config.output_len(usize::MAX).is_err());
    state.next_position = i64::MAX as u64;
    assert_rejected_without_mutation(&config, &mut state, i64::MAX as u64, &[3], None, columns);
}

#[test]
fn empty_chunk_is_a_contiguous_noop_and_still_checks_mask_and_output_lengths() {
    let config = tiny_config();
    let mut state = config.new_sequence();
    hash(&config, &mut state, &[4], None);
    let snapshot = state.clone();
    config
        .hash_chunk(&mut state, 1, &[], Some(&[]), &mut [])
        .unwrap();
    assert_same_state(&state, &snapshot);
    assert_rejected_without_mutation(&config, &mut state, 1, &[], Some(&[true]), 0);
    assert_rejected_without_mutation(&config, &mut state, 1, &[], None, 1);
}

#[test]
fn largest_safe_odd_multiplier_keeps_full_int64_product_bits() {
    let mut metadata = tiny_metadata();
    replace(
        &mut metadata,
        "deepseek41.ple.layers",
        MetaValue::ArrayU32(vec![1]),
    );
    replace(
        &mut metadata,
        "deepseek41.ple.ngram_size",
        MetaValue::U32(2),
    );
    replace(
        &mut metadata,
        "deepseek41.ple.heads_per_ngram",
        MetaValue::U32(1),
    );
    replace(
        &mut metadata,
        "deepseek41.ple.layer_multipliers",
        MetaValue::ArrayU64(vec![2_305_843_009_213_693_951, 1]),
    );
    replace(
        &mut metadata,
        "deepseek41.ple.head_offsets",
        MetaValue::ArrayU64(vec![0]),
    );
    replace(
        &mut metadata,
        "deepseek41.ple.head_vocab_sizes",
        MetaValue::ArrayU64(vec![5]),
    );
    replace(
        &mut metadata,
        "deepseek41.engram.token_map",
        MetaValue::ArrayI32(vec![0, 4]),
    );
    let config = parse(&metadata).unwrap();
    let mut state = config.new_sequence();
    // 4*m = 0x7fff_ffff_ffff_fffc; XOR with the next lookback's 4
    // gives 0x7fff_ffff_ffff_fff8. Their mod-5 residues are 4 and 0.
    assert_eq!(hash(&config, &mut state, &[1, 1], None), [4, 0]);
}

#[test]
fn malformed_metadata_rejects_geometry_types_ranges_and_products() {
    let cases = vec![
        ("deepseek41.ple.layers", MetaValue::ArrayU32(vec![])),
        ("deepseek41.ple.layers", MetaValue::ArrayU32(vec![1, 1])),
        ("deepseek41.ple.layers", MetaValue::ArrayU32(vec![14, 1])),
        (
            "deepseek41.ple.layers",
            MetaValue::ArrayU32((0..65).collect()),
        ),
        ("deepseek41.ple.layers", MetaValue::ArrayI32(vec![-1, 14])),
        ("deepseek41.ple.ngram_size", MetaValue::U32(1)),
        ("deepseek41.ple.ngram_size", MetaValue::U32(5)),
        ("deepseek41.ple.heads_per_ngram", MetaValue::U32(0)),
        ("deepseek41.ple.heads_per_ngram", MetaValue::U32(9)),
        ("deepseek41.ple.ngram_size", MetaValue::String("4".into())),
        (
            "deepseek41.ple.layer_multipliers",
            MetaValue::ArrayU64(vec![1; 7]),
        ),
        (
            "deepseek41.ple.layer_multipliers",
            MetaValue::ArrayU32(vec![1; 8]),
        ),
        (
            "deepseek41.ple.layer_multipliers",
            MetaValue::ArrayU64(vec![0; 8]),
        ),
        (
            "deepseek41.ple.layer_multipliers",
            MetaValue::ArrayU64(vec![2; 8]),
        ),
        (
            "deepseek41.ple.layer_multipliers",
            MetaValue::ArrayU64(vec![u64::MAX; 8]),
        ),
        (
            "deepseek41.ple.layer_multipliers",
            MetaValue::ArrayU64(vec![i64::MAX as u64; 8]),
        ),
        (
            "deepseek41.ple.head_offsets",
            MetaValue::ArrayU64(vec![0; 11]),
        ),
        (
            "deepseek41.ple.head_offsets",
            MetaValue::ArrayU64(vec![1; 12]),
        ),
        (
            "deepseek41.ple.head_offsets",
            MetaValue::ArrayU64(vec![0; 12]),
        ),
        (
            "deepseek41.ple.head_vocab_sizes",
            MetaValue::ArrayU64(vec![0; 12]),
        ),
        (
            "deepseek41.ple.head_vocab_sizes",
            MetaValue::ArrayU64(vec![1; 12]),
        ),
        (
            "deepseek41.ple.head_vocab_sizes",
            MetaValue::ArrayU64(vec![u64::MAX; 12]),
        ),
        ("deepseek41.engram.pad_token_id", MetaValue::U32(6)),
        ("deepseek41.engram.token_map", MetaValue::ArrayI32(vec![])),
        (
            "deepseek41.engram.token_map",
            MetaValue::ArrayI32(vec![0; 131_073]),
        ),
        (
            "deepseek41.engram.token_map",
            MetaValue::ArrayI32(vec![0, -1]),
        ),
        (
            "deepseek41.engram.token_map",
            MetaValue::ArrayU32(vec![0, 1]),
        ),
    ];
    for (key, value) in cases {
        let mut metadata = tiny_metadata();
        replace(&mut metadata, key, value);
        assert!(parse(&metadata).is_err(), "accepted malformed {key}");
    }
    // All metadata keys are required, not silently derived or defaulted.
    for omitted in 0..tiny_metadata().len() {
        let mut metadata = tiny_metadata();
        metadata.remove(omitted);
        assert!(parse(&metadata).is_err());
    }
    // The second layer cannot reset its offsets to a layer-local zero.
    let mut metadata = tiny_metadata();
    replace(
        &mut metadata,
        "deepseek41.ple.head_offsets",
        MetaValue::ArrayU64(vec![0, 5, 12, 23, 36, 53, 0, 23, 52, 83, 120, 161]),
    );
    assert!(parse(&metadata).is_err());
}

#[test]
fn pinned_real_gguf_metadata_is_accepted_without_converter_derivation() {
    let prefix = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/deepseek41/engram-shard1.gguf-prefix"
    ));
    // The immutable fixture is an incomplete GGUF prefix. Only the temporary
    // inspection copy's record count and trailing alignment are adjusted.
    let mut inspection = prefix.to_vec();
    inspection[16..24].copy_from_slice(&63_u64.to_le_bytes());
    inspection.resize(inspection.len().div_ceil(32) * 32, 0);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("reference-inspection.gguf");
    std::fs::write(&path, inspection).unwrap();
    let config = EngramHashConfig::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    assert_eq!(config.layers(), &[1, 14]);
    assert_eq!(config.columns_per_layer(), 24);
    assert_eq!(config.output_columns(), 48);
    assert_eq!(config.metadata.token_map.len(), 129_280);
    assert_eq!(config.metadata.pad_id, 2);
    assert_eq!(config.total_table_rows(), 768_022_850);
}

//! C2: exact production Engram derivation versus every vector parsed by the
//! real GGUF consumer from the immutable Unsloth shard-1 header prefix.
//! Repository-only: no network, weights, subprocesses, environment changes or
//! reference converter. The compressed tokenizer contains official bytes.

#[path = "../src/convert/arch/deepseek41/engram.rs"]
mod engram;
use flate2::read::GzDecoder;
use mlx_native::gguf::{GgufFile, MetadataValue};
use serde_json::Value;
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::io::Read;

const PREFIX: &[u8] = include_bytes!("fixtures/deepseek41/engram-shard1.gguf-prefix");
const TOKENIZER_GZIP: &[u8] = include_bytes!("fixtures/deepseek41/tokenizer.json.gz");

#[derive(Clone, Copy)]
enum IntegerType {
    U32,
    U64,
    I32,
}

fn integer(value: &MetadataValue, kind: IntegerType, key: &str, index: usize) -> i128 {
    match (kind, value) {
        (IntegerType::U32, MetadataValue::Uint32(value)) => i128::from(*value),
        (IntegerType::U64, MetadataValue::Uint64(value)) => i128::from(*value),
        (IntegerType::I32, MetadataValue::Int32(value)) => i128::from(*value),
        _ => panic!("{key}[{index}] has the wrong GGUF integer type: {value:?}"),
    }
}

fn array<'a>(file: &'a GgufFile, key: &str) -> &'a [MetadataValue] {
    match file.metadata(key) {
        Some(MetadataValue::Array(values)) => values,
        value => panic!("{key} must be a GGUF array, got {value:?}"),
    }
}

fn assert_vector(
    actual: impl ExactSizeIterator<Item = i128>,
    reference: &GgufFile,
    key: &str,
    count: usize,
    kind: IntegerType,
) {
    let expected = array(reference, key);
    assert_eq!(actual.len(), count, "derived {key} length");
    assert_eq!(expected.len(), count, "reference {key} length");
    for (index, (actual, expected)) in actual.zip(expected).enumerate() {
        assert_eq!(
            actual,
            integer(expected, kind, key, index),
            "{key}[{index}]"
        );
    }
}

#[test]
fn deepseek41_engram_metadata_matches_pinned_unsloth_full_vectors() {
    let receipt: Value =
        serde_json::from_str(include_str!("fixtures/deepseek41/engram-reference.json")).unwrap();
    assert_eq!(
        receipt["source"]["revision"],
        "8a6ec9cf118e785a362ea94ee123c61c70553be6"
    );
    assert_eq!(
        receipt["source"]["member"],
        "UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf"
    );
    assert_eq!(PREFIX.len(), 521_697);
    assert_eq!(
        hex::encode(Sha256::digest(PREFIX)),
        "f0be22d11dbde5b6f92624dc1c1ef61e60236697df82715f5911ac494b190ee1"
    );
    assert_eq!(
        hex::encode(Sha256::digest(TOKENIZER_GZIP)),
        receipt["tokenizer"]["gzip_sha256"].as_str().unwrap()
    );
    assert_eq!(
        TOKENIZER_GZIP.len() as u64,
        receipt["tokenizer"]["gzip_size"].as_u64().unwrap()
    );
    let mut tokenizer = Vec::with_capacity(6_367_257);
    GzDecoder::new(TOKENIZER_GZIP)
        .read_to_end(&mut tokenizer)
        .unwrap();
    assert_eq!(tokenizer.len(), 6_367_257);
    let mut blob = Sha1::new();
    blob.update(b"blob 6367257\0");
    blob.update(&tokenizer);
    assert_eq!(
        hex::encode(blob.finalize()),
        "6a15814dd25c934028034531da744c689f87ff21"
    );
    assert_eq!(
        hex::encode(Sha256::digest(&tokenizer)),
        "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
    );

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), &tokenizer).unwrap();
    drop(tokenizer);
    let config_bytes = include_bytes!("fixtures/deepseek41/config.json");
    let mut blob = Sha1::new();
    blob.update(format!("blob {}\0", config_bytes.len()).as_bytes());
    blob.update(config_bytes);
    assert_eq!(
        hex::encode(blob.finalize()),
        "09917a9139b22d5bf8be52132787f435147b1020"
    );
    let config: Value = serde_json::from_slice(config_bytes).unwrap();
    let text = &config["text_config"];
    let number = |key: &str| u32::try_from(text[key].as_u64().unwrap()).unwrap();
    let layer_ids: Vec<_> = text["engram_layer_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| u32::try_from(value.as_u64().unwrap()).unwrap())
        .collect();
    // These are the exact production functions used by build_metadata, not
    // copied prime, random-number, decoder or normalization implementations.
    let (offsets, sizes) = engram::buckets(
        layer_ids.len(),
        number("engram_max_ngram_size"),
        number("engram_n_heads"),
        number("engram_vocab_size"),
    )
    .unwrap();
    let multipliers = engram::multipliers(
        &layer_ids,
        number("engram_max_ngram_size") as usize,
        number("engram_compressed_vocab_size"),
    );
    let token_map = engram::compressed_token_map(
        &dir.path().join("tokenizer.json"),
        number("vocab_size"),
        number("engram_compressed_vocab_size"),
    )
    .unwrap();

    // The fixture is an unchanged prefix, NOT a whole GGUF or payload proof.
    // Only this temporary inspection copy gets a 63-record header and padding;
    // every source metadata byte remains untouched. Never used by conversion.
    assert_eq!(&PREFIX[..4], b"GGUF");
    assert_eq!(u32::from_le_bytes(PREFIX[4..8].try_into().unwrap()), 3);
    assert_eq!(u64::from_le_bytes(PREFIX[8..16].try_into().unwrap()), 0);
    assert_eq!(u64::from_le_bytes(PREFIX[16..24].try_into().unwrap()), 92);
    let mut inspection = PREFIX.to_vec();
    inspection[16..24].copy_from_slice(&63_u64.to_le_bytes());
    inspection.resize(inspection.len().div_ceil(32) * 32, 0);
    let reference_path = dir.path().join("reference-inspection.gguf");
    std::fs::write(&reference_path, inspection).unwrap();
    let reference = GgufFile::open(&reference_path).unwrap();
    assert_eq!(reference.metadata_count(), 63);

    assert_vector(
        sizes.iter().map(|&value| i128::from(value)),
        &reference,
        "deepseek41.ple.head_vocab_sizes",
        48,
        IntegerType::U64,
    );
    assert_vector(
        offsets.iter().map(|&value| i128::from(value)),
        &reference,
        "deepseek41.ple.head_offsets",
        48,
        IntegerType::U64,
    );
    assert_vector(
        multipliers.iter().map(|&value| i128::from(value)),
        &reference,
        "deepseek41.ple.layer_multipliers",
        8,
        IntegerType::U64,
    );
    assert_vector(
        token_map.iter().map(|&value| i128::from(value)),
        &reference,
        "deepseek41.engram.token_map",
        129_280,
        IntegerType::I32,
    );
    assert_vector(
        layer_ids.iter().map(|&value| i128::from(value)),
        &reference,
        "deepseek41.ple.layers",
        2,
        IntegerType::U32,
    );
    for (key, config_key) in [
        ("deepseek41.ple.ngram_size", "engram_max_ngram_size"),
        ("deepseek41.ple.heads_per_ngram", "engram_n_heads"),
        (
            "deepseek41.embedding_length_per_layer_input",
            "engram_head_dim",
        ),
        ("deepseek41.engram.pad_token_id", "engram_pad_token_id"),
    ] {
        assert_eq!(
            i128::from(number(config_key)),
            integer(reference.metadata(key).unwrap(), IntegerType::U32, key, 0),
            "{key}"
        );
    }
    let classes = 99_092;
    assert_eq!(
        reference
            .metadata("deepseek41.engram.compressed_vocab_size")
            .and_then(MetadataValue::as_u32),
        Some(classes as u32)
    );
    let mut seen = vec![false; classes];
    for &class in &token_map {
        let class = class as usize;
        *seen.get_mut(class).expect("compressed class out of range") = true;
    }
    assert!(
        seen.into_iter().all(|present| present),
        "all 99,092 classes must occur"
    );
}

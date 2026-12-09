//! Portable conversion-only Engram layout and hash metadata.
//!
//! Engram contract: conversion/deepseek41.py at 3c809f44383bcebc318b8cddd8c6d11aaa861e9b.
//! NumPy SeedSequence/PCG64/Lemire port: numpy c3d60fc8393f3ca3306b8ce8b6453d43737e3d90
//! (v2.3.5), random/bit_generator.pyx and random/src/{pcg64,distributions}.
//! SeedSequence and PCG64 are MIT licensed; see NOTICE for attribution.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

fn hashmix(mut value: u32, constant: &mut u32) -> u32 {
    value ^= *constant;
    *constant = constant.wrapping_mul(0x931e8875);
    value = value.wrapping_mul(*constant);
    value ^ (value >> 16)
}

fn mix(x: u32, y: u32) -> u32 {
    let value = 0xca01f9dd_u32
        .wrapping_mul(x)
        .wrapping_sub(0x4973f715_u32.wrapping_mul(y));
    value ^ (value >> 16)
}

/// NumPy's unspawned four-word SeedSequence, generating four u64 words.
fn seed_sequence(seed: u64) -> [u64; 4] {
    let entropy = [seed as u32, (seed >> 32) as u32];
    let count = if entropy[1] == 0 { 1 } else { 2 };
    let mut pool = [0_u32; 4];
    let mut constant = 0x43b0d7e5;
    for (i, word) in pool.iter_mut().enumerate() {
        *word = hashmix(if i < count { entropy[i] } else { 0 }, &mut constant);
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                pool[dst] = mix(pool[dst], hashmix(pool[src], &mut constant));
            }
        }
    }
    constant = 0x8b51f9dd;
    let mut words = [0_u32; 8];
    for (i, word) in words.iter_mut().enumerate() {
        let value = pool[i % 4] ^ constant;
        constant = constant.wrapping_mul(0x58f38ded);
        let value = value.wrapping_mul(constant);
        *word = value ^ (value >> 16);
    }
    std::array::from_fn(|i| words[2 * i] as u64 | ((words[2 * i + 1] as u64) << 32))
}

struct Pcg64 {
    state: u128,
    increment: u128,
    next32: Option<u32>,
}

impl Pcg64 {
    const MULTIPLIER: u128 = (2549297995355413924_u128 << 64) | 4865540595714422341;

    fn new(seed: u64) -> Self {
        let words = seed_sequence(seed);
        let initial = ((words[0] as u128) << 64) | words[1] as u128;
        let sequence = ((words[2] as u128) << 64) | words[3] as u128;
        let increment = (sequence << 1) | 1;
        let state = increment
            .wrapping_add(initial)
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(increment);
        Self {
            state,
            increment,
            next32: None,
        }
    }

    fn next64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(self.increment);
        ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }

    fn next32(&mut self) -> u32 {
        if let Some(value) = self.next32.take() {
            return value;
        }
        let value = self.next64();
        self.next32 = Some((value >> 32) as u32);
        value as u32
    }

    /// NumPy integers(low=0, high=bound, dtype=int64), endpoint excluded.
    fn bounded(&mut self, bound: u64) -> u64 {
        if bound == 1 {
            return 0;
        }
        if bound <= u32::MAX as u64 {
            let bound = bound as u32;
            let threshold = bound.wrapping_neg() % bound;
            loop {
                let product = self.next32() as u64 * bound as u64;
                if product as u32 >= threshold {
                    return product >> 32;
                }
            }
        }
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let product = self.next64() as u128 * bound as u128;
            if product as u64 >= threshold {
                return (product >> 64) as u64;
            }
        }
    }
}

pub fn multipliers(layer_ids: &[u32], ngram: usize, compressed_vocab: u32) -> Vec<u64> {
    let bound = ((i64::MAX as u64 / compressed_vocab as u64) / 2).max(1);
    let mut output = Vec::with_capacity(layer_ids.len() * ngram);
    for &layer in layer_ids {
        let mut rng = Pcg64::new(10007 * layer as u64);
        output.extend((0..ngram).map(|_| rng.bounded(bound) * 2 + 1));
    }
    output
}

fn is_prime(value: u32) -> bool {
    if value < 2 || value % 2 == 0 {
        return value == 2;
    }
    let mut divisor = 3;
    while divisor <= value / divisor {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

pub fn buckets(
    layers: usize,
    ngram: u32,
    heads: u32,
    vocab: u32,
) -> Result<(Vec<u64>, Vec<u32>), String> {
    if ngram < 2 || heads == 0 || vocab < 2 {
        return Err("invalid Engram ngram/head/vocabulary dimensions".into());
    }
    let mut seen = HashSet::new();
    let mut sizes = Vec::new();
    let mut offsets = Vec::new();
    let mut offset = 0_u64;
    for _ in 0..layers {
        for _ in 1..ngram {
            let mut current = vocab - 1;
            for _ in 0..heads {
                loop {
                    current = current
                        .checked_add(1)
                        .ok_or("Engram bucket prime overflow")?;
                    if is_prime(current) && seen.insert(current) {
                        break;
                    }
                }
                offsets.push(offset);
                sizes.push(current);
                offset = offset
                    .checked_add(current as u64)
                    .ok_or("Engram table offset overflow")?;
            }
        }
    }
    Ok((offsets, sizes))
}

/// Concatenated storage advances by the declared table capacity, whereas each
/// layer's hash ranges advance only by its prime bucket sizes.
pub(crate) fn table_offsets(
    capacities: &[u64], sizes: &[u32], heads_per_layer: usize,
) -> Result<(Vec<u64>, bool), String> {
    if heads_per_layer == 0 || capacities.len().checked_mul(heads_per_layer) != Some(sizes.len()) {
        return Err("Engram capacity/bucket count mismatch".into());
    }
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut base = 0_u64;
    let mut padded = false;
    for (&capacity, buckets) in capacities.iter().zip(sizes.chunks_exact(heads_per_layer)) {
        let end = base.checked_add(capacity).filter(|&n| n <= i64::MAX as u64)
            .ok_or("Engram concatenated capacity exceeds signed int64")?;
        let mut cursor = base;
        for &size in buckets {
            if size < 2 {
                return Err("Engram bucket size must be at least two".into());
            }
            offsets.push(cursor);
            cursor = cursor.checked_add(size as u64).filter(|&n| n <= end)
                .ok_or("Engram bucket range exceeds declared table capacity")?;
        }
        padded |= cursor != end;
        base = end;
    }
    Ok((offsets, padded))
}

pub fn compressed_token_map(
    path: &Path,
    vocab: u32,
    expected_compressed: u32,
) -> Result<Vec<u32>, String> {
    let tokenizer =
        Tokenizer::from_file(path).map_err(|error| format!("Engram tokenizer: {error}"))?;
    if tokenizer.get_vocab_size(true) != vocab as usize {
        return Err("Engram tokenizer vocabulary differs from config".into());
    }
    // Deserialize the same native tokenizer normalizers used by the upstream
    // Python bindings. No approximate Unicode or whitespace substitution.
    let normalizer: NormalizerWrapper = serde_json::from_value(serde_json::json!({
        "type":"Sequence", "normalizers":[
            {"type":"NFKC"}, {"type":"NFD"}, {"type":"StripAccents"}, {"type":"Lowercase"},
            {"type":"Replace", "pattern":{"Regex":"[ \\t\\r\\n]+"}, "content":" "},
            {"type":"Replace", "pattern":{"Regex":"^ $"}, "content":"\u{e000}"},
            {"type":"Strip", "strip_left":true, "strip_right":true},
            {"type":"Replace", "pattern":{"String":"\u{e000}"}, "content":" "}
        ]
    }))
    .map_err(|error| format!("Engram normalizer: {error}"))?;
    let mut keys: HashMap<String, u32> = HashMap::new();
    let mut output = Vec::with_capacity(vocab as usize);
    for token in 0..vocab {
        let text = tokenizer
            .decode(&[token], false)
            .map_err(|error| format!("Engram token {token}: {error}"))?;
        let key = if text.contains('\u{fffd}') {
            tokenizer
                .id_to_token(token)
                .ok_or_else(|| format!("Engram tokenizer missing id {token}"))?
        } else {
            let mut normalized = NormalizedString::from(text.as_str());
            normalizer
                .normalize(&mut normalized)
                .map_err(|error| format!("Engram normalization: {error}"))?;
            if normalized.get().is_empty() {
                text
            } else {
                normalized.get().to_owned()
            }
        };
        let next = keys.len() as u32;
        output.push(*keys.entry(key).or_insert(next));
    }
    if keys.len() != expected_compressed as usize {
        return Err(format!(
            "Engram compressed vocabulary {} != {expected_compressed}",
            keys.len()
        ));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_sequence_matches_numpy_published_seed_zero_state() {
        assert_eq!(
            seed_sequence(0),
            [
                15793235383387715774,
                12390638538380655177,
                2361836109651742017,
                3188717715514472916
            ]
        );
    }

    #[test]
    fn bucket_offsets_are_absolute_and_primes_not_reused() {
        let (offsets, sizes) = buckets(2, 3, 2, 5).unwrap();
        assert_eq!(sizes, [5, 7, 11, 13, 17, 19, 23, 29]);
        assert_eq!(offsets, [0, 5, 12, 23, 36, 53, 72, 95]);
    }

    #[test]
    fn padded_capacity_shifts_only_next_layer_and_refuses_bad_ranges() {
        let (canonical, sizes) = buckets(2, 3, 2, 17).unwrap();
        let (offsets, padded) = table_offsets(&[256, 256], &sizes, 4).unwrap();
        assert!(padded);
        assert_eq!(offsets, [0, 17, 36, 59, 256, 287, 324, 365]);
        assert_eq!(table_offsets(&[88, 152], &sizes, 4).unwrap(), (canonical, false));
        assert!(table_offsets(&[87, 256], &sizes, 4).is_err());
        assert!(table_offsets(&[256, 151], &sizes, 4).is_err());
        assert!(table_offsets(&[256], &sizes, 4).is_err());
        assert!(table_offsets(&[u64::MAX, 256], &sizes, 4).is_err());
        assert!(table_offsets(&[i64::MAX as u64, 256], &sizes, 4).is_err());
    }

    #[test]
    fn hash_multipliers_match_numpy_235_for_official_and_boundary_vocabularies() {
        assert_eq!(
            multipliers(&[1, 14], 4, 99092),
            [
                76632096046245,
                4839876093313,
                35959672319349,
                73987337458391,
                67716810739261,
                51510806800915,
                30921347202721,
                82619226485591,
            ]
        );
        assert_eq!(
            multipliers(&[1], 2, 6),
            [1265604610235772205, 79932166973103877]
        );
        assert_eq!(
            multipliers(&[0], 4, u32::MAX),
            [1826701615, 1367864807, 1097657233, 579362557]
        );
    }
}

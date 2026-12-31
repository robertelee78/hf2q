//! Metadata-driven Engram hashes, with bounded, independent sequence histories.

use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use mlx_native::gguf::{GgufFile, MetadataValue};
use sha2::{Digest, Sha256};

const MAX_NGRAM_SIZE: usize = 4;
const MAX_HEADS_PER_NGRAM: usize = 8;
const MAX_LAYERS: usize = 64;
const MAX_TOKEN_MAP_ENTRIES: usize = 131_072;
const DEAD: i32 = -1;

#[derive(Debug, PartialEq)]
struct HashMetadata {
    layers: Vec<u32>,
    ngram_size: usize,
    heads_per_ngram: usize,
    columns_per_layer: usize,
    output_columns: usize,
    total_table_rows: u64,
    multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    token_map: Vec<i32>,
    pad_id: u64,
    layout_fingerprint: [u8; 32],
}

/// Immutable hash geometry and compressed-token map read from the actual GGUF.
///
/// Supports 1..=64 layers, 2..=4-grams, and 1..=8 heads per n-gram. Clones
/// share metadata; they never copy the vocabulary map or sequence history.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramHashConfig {
    metadata: Arc<HashMetadata>,
}

/// One sequence's next position and at most three compressed lookback tokens.
///
/// Clone this state for rollback/branching; start a separate state for each
/// independent sequence. A state belongs to the config that created it (or a
/// clone of that config), preventing accidental reuse with another token map.
#[derive(Clone, Debug)]
pub struct EngramHashState {
    metadata: Arc<HashMetadata>,
    next_position: u64,
    history: [i32; MAX_NGRAM_SIZE - 1],
    history_len: usize,
}

impl EngramHashConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let layers = required_array(gguf, "deepseek41.ple.layers")?;
        if layers.is_empty() || layers.len() > MAX_LAYERS {
            bail!("Engram: layer count must be in 1..={MAX_LAYERS}");
        }
        let layers = layers
            .iter()
            .enumerate()
            .map(|(index, value)| {
                value.as_u32().ok_or_else(|| {
                    anyhow!("Engram: deepseek41.ple.layers[{index}] is not a non-negative u32")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if layers.windows(2).any(|pair| pair[0] >= pair[1]) {
            bail!("Engram: layer IDs must be strictly increasing");
        }
        let ngram_size = required_u32(gguf, "deepseek41.ple.ngram_size")? as usize;
        let heads_per_ngram = required_u32(gguf, "deepseek41.ple.heads_per_ngram")? as usize;
        if !(2..=MAX_NGRAM_SIZE).contains(&ngram_size) {
            bail!("Engram: ngram_size must be in 2..={MAX_NGRAM_SIZE}");
        }
        if !(1..=MAX_HEADS_PER_NGRAM).contains(&heads_per_ngram) {
            bail!("Engram: heads_per_ngram must be in 1..={MAX_HEADS_PER_NGRAM}");
        }
        let columns_per_layer = (ngram_size - 1)
            .checked_mul(heads_per_ngram)
            .ok_or_else(|| anyhow!("Engram: columns per layer overflow"))?;
        let output_columns = layers
            .len()
            .checked_mul(columns_per_layer)
            .ok_or_else(|| anyhow!("Engram: output column count overflow"))?;
        let multiplier_count = layers
            .len()
            .checked_mul(ngram_size)
            .ok_or_else(|| anyhow!("Engram: multiplier count overflow"))?;
        let multipliers =
            required_u64_array(gguf, "deepseek41.ple.layer_multipliers", multiplier_count)?;
        let head_offsets = required_u64_array(gguf, "deepseek41.ple.head_offsets", output_columns)?;
        let head_vocab_sizes =
            required_u64_array(gguf, "deepseek41.ple.head_vocab_sizes", output_columns)?;
        let mut total_table_rows = 0_u64;
        let capacity_key = "deepseek41.engram.table_rows_per_layer";
        if gguf.metadata(capacity_key).is_some() {
            let capacities = required_array(gguf, capacity_key)?;
            if capacities.len() != layers.len() {
                bail!("Engram: table capacities must cover every layer");
            }
            for (layer, capacity) in capacities.iter().enumerate() {
                let capacity = match capacity.as_u32() {
                    Some(value) if value > 0 => u64::from(value),
                    _ => bail!("Engram: table capacity must be a positive uint32"),
                };
                let end = total_table_rows.checked_add(capacity)
                    .filter(|&end| end <= i64::MAX as u64)
                    .ok_or_else(|| anyhow!("Engram: table capacity exceeds signed int64"))?;
                let mut cursor = total_table_rows;
                for index in layer * columns_per_layer..(layer + 1) * columns_per_layer {
                    if head_offsets[index] != cursor || head_vocab_sizes[index] < 2 {
                        bail!("Engram: buckets must be contiguous within their declared layer table");
                    }
                    cursor = cursor.checked_add(head_vocab_sizes[index])
                        .filter(|&range_end| range_end <= end)
                        .ok_or_else(|| anyhow!("Engram: bucket range exceeds layer table capacity"))?;
                }
                total_table_rows = end;
            }
            // Capacity declarations must describe actual retained storage, not
            // create an arbitrary gap-acceptance route for hash-only headers.
            let table = gguf.tensor_info("per_layer_token_embd.weight")
                .ok_or_else(|| anyhow!("Engram: padded capacities require the actual table tensor"))?;
            if table.shape.len() != 2 || u64::try_from(table.shape[0])? != total_table_rows
                || table.shape[1] == 0 {
                bail!("Engram: declared padded capacities differ from actual table shape");
            }
        } else {
            for (index, (&offset, &size)) in head_offsets.iter().zip(&head_vocab_sizes).enumerate() {
                if offset != total_table_rows || size < 2 {
                    bail!("Engram: head {index} must have a contiguous global offset and size >= 2");
                }
                total_table_rows = offset
                    .checked_add(size)
                    .filter(|&end| end <= i64::MAX as u64)
                    .ok_or_else(|| anyhow!("Engram: head {index} range exceeds signed int64"))?;
            }
        }
        let token_map = required_array(gguf, "deepseek41.engram.token_map")?;
        if token_map.is_empty() || token_map.len() > MAX_TOKEN_MAP_ENTRIES {
            bail!("Engram: token_map must have 1..={MAX_TOKEN_MAP_ENTRIES} entries");
        }
        let token_map = token_map
            .iter()
            .enumerate()
            .map(|(index, value)| {
                value.as_u32().and_then(|id| i32::try_from(id).ok()).ok_or_else(|| {
                    anyhow!("Engram: token_map[{index}] must be a non-negative int32")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let pad_token_id = required_u32(gguf, "deepseek41.engram.pad_token_id")?;
        let pad_id = *token_map
            .get(pad_token_id as usize)
            .ok_or_else(|| anyhow!("Engram: pad_token_id is outside token_map"))?
            as u64;
        let max_compressed_id = *token_map.iter().max().expect("nonempty token_map") as u64;
        for (index, &multiplier) in multipliers.iter().enumerate() {
            if multiplier == 0
                || multiplier & 1 == 0
                || multiplier > i64::MAX as u64
                || max_compressed_id
                    .checked_mul(multiplier)
                    .is_none_or(|product| product > i64::MAX as u64)
            {
                bail!("Engram: multiplier {index} must be positive, odd, and int64-product safe");
            }
        }
        // Compute this once per immutable map, not once per prefix lookup.
        // Counts below determine every vector length (one multiplier per
        // layer/shift and one offset and size per output column).
        let mut hash = Sha256::new();
        hash.update(b"hf2q\0deepseek41\0engram-layout\0v1\0");
        for word in [
            layers.len() as u64,
            ngram_size as u64,
            heads_per_ngram as u64,
            total_table_rows,
            pad_id,
            token_map.len() as u64,
        ] {
            hash.update(word.to_le_bytes());
        }
        for layer in &layers {
            hash.update(layer.to_le_bytes());
        }
        for word in multipliers.iter().chain(&head_offsets).chain(&head_vocab_sizes) {
            hash.update(word.to_le_bytes());
        }
        if cfg!(target_endian = "little") {
            hash.update(bytemuck::cast_slice::<i32, u8>(&token_map));
        } else {
            for id in &token_map {
                hash.update(id.to_le_bytes());
            }
        }
        Ok(Self {
            metadata: Arc::new(HashMetadata {
                layers,
                ngram_size,
                heads_per_ngram,
                columns_per_layer,
                output_columns,
                total_table_rows,
                multipliers,
                head_offsets,
                head_vocab_sizes,
                token_map,
                pad_id,
                layout_fingerprint: hash.finalize().into(),
            }),
        })
    }

    /// Hash geometry and mapped IDs, independent of the table payload.
    pub(in crate::inference::models::deepseek4) fn layout_fingerprint(&self) -> [u8; 32] {
        self.metadata.layout_fingerprint
    }

    pub fn layers(&self) -> &[u32] {
        &self.metadata.layers
    }

    pub fn ngram_size(&self) -> usize {
        self.metadata.ngram_size
    }

    pub fn heads_per_ngram(&self) -> usize {
        self.metadata.heads_per_ngram
    }

    pub fn columns_per_layer(&self) -> usize {
        self.metadata.columns_per_layer
    }

    pub fn output_columns(&self) -> usize {
        self.metadata.output_columns
    }

    /// How many rows, from the beginning, belong to the first layer's table.
    pub(in crate::inference::models::deepseek4) fn first_table_rows(&self) -> u64 {
        let second = self.metadata.head_offsets.get(self.columns_per_layer());
        second.copied().unwrap_or(self.total_table_rows())
    }

    pub fn total_table_rows(&self) -> u64 {
        self.metadata.total_table_rows
    }

    pub(in crate::inference::models::deepseek4) fn token_map(&self) -> &[i32] {
        &self.metadata.token_map
    }

    /// Retained metadata storage, shared by config/state clones. Allocator
    /// bookkeeping is outside this application-owned allocation count.
    pub fn retained_metadata_bytes(&self) -> usize {
        use std::mem::size_of;
        let metadata = &self.metadata;
        size_of::<HashMetadata>()
            + 2 * size_of::<usize>()
            + metadata.layers.capacity() * size_of::<u32>()
            + metadata.multipliers.capacity() * size_of::<u64>()
            + metadata.head_offsets.capacity() * size_of::<u64>()
            + metadata.head_vocab_sizes.capacity() * size_of::<u64>()
            + metadata.token_map.capacity() * size_of::<i32>()
    }

    pub fn output_len(&self, token_count: usize) -> Result<usize> {
        token_count
            .checked_mul(self.output_columns())
            .ok_or_else(|| anyhow!("Engram: output length overflow"))
    }

    /// Start an independent sequence at position zero without copying metadata.
    pub fn new_sequence(&self) -> EngramHashState {
        EngramHashState {
            metadata: Arc::clone(&self.metadata),
            next_position: 0,
            history: [DEAD; MAX_NGRAM_SIZE - 1],
            history_len: 0,
        }
    }

    /// Restore a validated prefix ledger. Unlike `hash_chunk`'s token mask,
    /// `true` marks an image. Only the bounded lookback is read and checked;
    /// full ledger validation belongs to the caller at ingestion.
    pub fn restore_sequence(
        &self,
        tokens: &[u32],
        image_mask: &[bool],
    ) -> Result<EngramHashState> {
        if tokens.len() != image_mask.len() {
            bail!("Engram: image mask length does not match input IDs");
        }
        let mut state = self.new_sequence();
        state.next_position = u64::try_from(tokens.len())?;
        state.history_len = tokens.len().min(self.ngram_size() - 1);
        for offset in 0..state.history_len {
            let index = tokens.len() - 1 - offset;
            let token = tokens[index];
            let mapped = self.metadata.token_map.get(token as usize).ok_or_else(|| {
                anyhow!("Engram: input token {index} ({token}) is outside token_map")
            })?;
            state.history[offset] = if image_mask[index] { DEAD } else { *mapped };
        }
        Ok(state)
    }

    /// Append a contiguous chunk into caller-owned global fused-table row IDs.
    ///
    /// Output order is token, layer, n-gram size (2..=max), head. A false mask
    /// entry is DEAD, padding both itself and all lookbacks through it. Raw
    /// input IDs are validated even for masked positions, as in the reference's
    /// compression-before-masking operation. Every error is detected before
    /// modifying either state or output. Successful hashing allocates nothing.
    pub fn hash_chunk(
        &self,
        state: &mut EngramHashState,
        start_position: u64,
        input_ids: &[u32],
        token_mask: Option<&[bool]>,
        output: &mut [u64],
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.metadata, &state.metadata) {
            bail!("Engram: sequence state belongs to another hash config");
        }
        if start_position != state.next_position {
            bail!(
                "Engram: noncontiguous chunk starts at {start_position}, expected {}",
                state.next_position
            );
        }
        let token_count = u64::try_from(input_ids.len())
            .map_err(|_| anyhow!("Engram: token count exceeds u64"))?;
        let next_position = start_position
            .checked_add(token_count)
            .filter(|&end| end <= i64::MAX as u64)
            .ok_or_else(|| anyhow!("Engram: sequence position exceeds signed int64"))?;
        if output.len() != self.output_len(input_ids.len())? {
            bail!("Engram: output length does not match chunk geometry");
        }
        if token_mask.is_some_and(|mask| mask.len() != input_ids.len()) {
            bail!("Engram: token mask length does not match input IDs");
        }
        let metadata = &self.metadata;
        for (index, &token) in input_ids.iter().enumerate() {
            if token as usize >= metadata.token_map.len() {
                bail!("Engram: input token {index} ({token}) is outside token_map");
            }
        }

        let history_capacity = metadata.ngram_size - 1;
        for (index, (&token, token_output)) in input_ids
            .iter()
            .zip(output.chunks_exact_mut(metadata.output_columns))
            .enumerate()
        {
            let current = if token_mask.is_none_or(|mask| mask[index]) {
                metadata.token_map[token as usize]
            } else {
                DEAD
            };
            let mut lookback = [metadata.pad_id; MAX_NGRAM_SIZE];
            let mut blocked = current == DEAD;
            if !blocked {
                lookback[0] = current as u64;
            }
            for shift in 1..metadata.ngram_size {
                let source = if shift <= state.history_len {
                    state.history[shift - 1]
                } else {
                    DEAD
                };
                blocked |= source == DEAD;
                if !blocked {
                    lookback[shift] = source as u64;
                }
            }
            for (layer_index, layer_output) in token_output
                .chunks_exact_mut(metadata.columns_per_layer)
                .enumerate()
            {
                let multipliers = &metadata.multipliers
                    [layer_index * metadata.ngram_size..(layer_index + 1) * metadata.ngram_size];
                let mut rolling = lookback[0] * multipliers[0];
                for shift in 1..metadata.ngram_size {
                    rolling ^= lookback[shift] * multipliers[shift];
                    for head in 0..metadata.heads_per_ngram {
                        let column = (shift - 1) * metadata.heads_per_ngram + head;
                        let global_column = layer_index * metadata.columns_per_layer + column;
                        layer_output[column] = metadata.head_offsets[global_column]
                            + rolling % metadata.head_vocab_sizes[global_column];
                    }
                }
            }
            state.history.copy_within(..history_capacity - 1, 1);
            state.history[0] = current;
            state.history_len = (state.history_len + 1).min(history_capacity);
        }
        state.next_position = next_position;
        Ok(())
    }
}

impl EngramHashState {
    pub fn next_position(&self) -> u64 {
        self.next_position
    }

    /// Compressed lookback, newest first, retaining image barriers as -1.
    pub fn mapped_history(&self) -> &[i32] {
        &self.history[..self.history_len]
    }
}

fn required_u32(gguf: &GgufFile, key: &str) -> Result<u32> {
    gguf.metadata_u32(key)
        .ok_or_else(|| anyhow!("Engram: missing or invalid u32 metadata {key:?}"))
}

fn required_array<'a>(gguf: &'a GgufFile, key: &str) -> Result<&'a [MetadataValue]> {
    match gguf.metadata(key) {
        Some(MetadataValue::Array(values)) => Ok(values),
        _ => bail!("Engram: missing or invalid array metadata {key:?}"),
    }
}

fn required_u64_array(gguf: &GgufFile, key: &str, count: usize) -> Result<Vec<u64>> {
    let values = required_array(gguf, key)?;
    if values.len() != count {
        bail!(
            "Engram: {key:?} has {} entries, expected {count}",
            values.len()
        );
    }
    values
        .iter()
        .enumerate()
        .map(|(index, value)| match value {
            MetadataValue::Uint64(value) => Ok(*value),
            MetadataValue::Int64(value) if *value >= 0 => Ok(*value as u64),
            value => value.as_u32().map(u64::from).ok_or_else(|| {
                anyhow!("Engram: {key:?}[{index}] must be a non-negative integer")
            }),
        })
        .collect()
}

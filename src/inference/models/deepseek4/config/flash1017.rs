//! Header-only V4.1 verifier topology. Draft stages have no verifier tensors.

use anyhow::{bail, ensure, Result};
use mlx_native::gguf::{GgufFile, MetadataValue};

use super::super::layer_plan::{resolve1017, LayerPlan};
use super::{required_u32, required_u32_array, required_vocab_size};
use crate::inference::models::deepseek4::engram::hash::EngramHashConfig;

#[derive(Debug, PartialEq)]
pub struct Flash1017Config {
    pub candidate_block_size: u32,
    pub candidate_top_k_blocks: u32,
    pub engram: EngramHashConfig,
    pub engram_head_dim: u32,
}

/// The first member of a split set carries the vocabulary but no tensors.
/// Do not infer the vocabulary from the Engram map it must independently check.
pub(super) fn vocab_size(gguf: &GgufFile) -> Result<u32> {
    let key = "deepseek41.vocab_size";
    let tokens = match gguf.metadata("tokenizer.ggml.tokens") {
        Some(MetadataValue::Array(tokens)) => Some(u32::try_from(tokens.len())?),
        Some(_) => bail!("DeepSeek-V4.1: tokenizer.ggml.tokens is not an array"),
        None => None,
    };
    let size = if gguf.metadata(key).is_some() {
        required_u32(gguf, key)?
    } else if let Some(size) = tokens {
        size
    } else {
        required_vocab_size(gguf, key)?
    };
    ensure!(
        tokens.is_none_or(|n| n == size)
            && gguf
                .tensor_info("token_embd.weight")
                .is_none_or(|tensor| { tensor.shape.first().copied() == Some(size as usize) }),
        "DeepSeek-V4.1: inconsistent vocabulary dimensions"
    );
    Ok(size)
}

fn sources(gguf: &GgufFile, key: &str, first: u32, layers: u32) -> Result<Vec<u32>> {
    let ids = required_u32_array(gguf, key)?;
    ensure!(
        ids.first() == Some(&first)
            && ids.windows(2).all(|pair| pair[0] < pair[1])
            && ids.last().is_some_and(|&last| last < layers),
        "DeepSeek-V4.1: {key} must start at the first compressed layer and increase within block_count"
    );
    Ok(ids)
}

impl Flash1017Config {
    pub(super) fn parse(
        gguf: &GgufFile,
        layers: u32,
        vocab: u32,
        ratios: &[u32],
    ) -> Result<(Self, Vec<LayerPlan>)> {
        ensure!(
            gguf.metadata("deepseek41.ple.layers").is_some()
                || gguf.metadata("deepseek41.engram.primes").is_none(),
            "this DeepSeek-V4.1 file uses an older layout of the Engram table (deepseek41.engram.* instead of deepseek41.ple.*), which hf2q cannot read yet; use a newer file of this model"
        );
        // The official list ends with a zero for each optional DSpark layer. A
        // model without them may drop those; the shared parser checks the rest.
        let base = super::verifier_ratios(ratios, layers)?;
        let first = base.iter().take_while(|&&ratio| ratio == 0).count() as u32;
        let candidate_source =
            required_u32(gguf, "deepseek41.attention.indexer.candidate_source_layer")?;
        ensure!(
            first < candidate_source && candidate_source < layers
                && base[first as usize..candidate_source as usize].iter().all(|&r| r == 2)
                && base[candidate_source as usize..].iter().all(|&r| r == 1),
            "DeepSeek-V4.1: compress_ratios must transition from window to gated (2) to projection (1) at the candidate source"
        );
        let kv_sources = sources(gguf, "deepseek41.attention.kv_source_layers", first, layers)?;
        let index_sources = sources(
            gguf,
            "deepseek41.attention.indexer.source_layers",
            first,
            layers,
        )?;
        ensure!(
            kv_sources.last() == Some(&candidate_source)
                && kv_sources
                    .iter()
                    .all(|id| index_sources.binary_search(id).is_ok()),
            "DeepSeek-V4.1: every KV source must publish indices and the last must own candidates"
        );
        let candidate_block_size =
            required_u32(gguf, "deepseek41.attention.indexer.candidate_block_size")?;
        let candidate_top_k_blocks =
            required_u32(gguf, "deepseek41.attention.indexer.candidate_top_k_blocks")?;
        ensure!(
            candidate_block_size
                .checked_mul(candidate_top_k_blocks)
                .is_some_and(|n| n > 0),
            "DeepSeek-V4.1: invalid candidate block geometry"
        );
        let engram = EngramHashConfig::from_gguf(gguf)?;
        let engram_head_dim = required_u32(gguf, "deepseek41.embedding_length_per_layer_input")?;
        ensure!(
            engram.layers().iter().all(|&id| id < layers)
                && engram_head_dim > 0
                && engram_head_dim % 32 == 0,
            "DeepSeek-V4.1: invalid Engram layer or head dimension"
        );
        let key = "deepseek41.engram.compressed_vocab_size";
        let compressed = if gguf.metadata(key).is_some() {
            required_u32(gguf, key)?
        } else {
            vocab
        };
        ensure!(
            compressed <= vocab && engram.token_map().len() == vocab as usize
                && engram.token_map().iter().all(|&id| (id as u32) < compressed),
            "DeepSeek-V4.1: Engram token_map must map the full vocabulary into the compressed vocabulary"
        );
        let plans = resolve1017(
            layers,
            &kv_sources,
            &index_sources,
            candidate_source,
            engram.layers(),
        );
        Ok((
            Self {
                candidate_block_size,
                candidate_top_k_blocks,
                engram,
                engram_head_dim,
            },
            plans,
        ))
    }
}

#[cfg(test)]
pub(super) mod tests;

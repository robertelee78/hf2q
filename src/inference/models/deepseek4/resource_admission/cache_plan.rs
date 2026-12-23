//! Header-only V4.1 shared-source cache geometry; never allocates model buffers.

use anyhow::{bail, ensure, Context, Result};
use mlx_native::gguf::{GgufFile, MetadataValue};

use super::{add, product};

#[derive(Clone, Debug)]
pub(super) struct V41Geometry {
    pub context_bound: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub window: u64,
    pub index_heads: u64,
    pub index_dim: u64,
    pub index_top_k: u64,
    pub q_rank: u64,
    pub output_rank: u64,
    pub output_groups: u64,
    pub experts: u64,
    pub active_experts: u64,
    pub shared_experts: u64,
    pub expert_hidden: u64,
    pub hyper_connections: u64,
    pub ratios: Vec<u32>,
    pub kv_sources: Vec<u32>,
    pub index_sources: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SharedKvPlan {
    pub window_bytes: u64,
    pub compressed_bytes: u64,
    pub index_key_bytes: u64,
    pub compressor_state_bytes: u64,
    pub bytes_per_token: u64,
    pub resident_bytes_per_slot: u64,
}

fn required(gguf: &GgufFile, suffix: &str) -> Result<u64> {
    let key = format!("deepseek41.{suffix}");
    let value = gguf
        .metadata_u32(&key)
        .with_context(|| format!("missing u32 {key}"))?;
    ensure!(value > 0, "{key} must be positive");
    Ok(u64::from(value))
}

fn array(gguf: &GgufFile, suffix: &str) -> Result<Vec<u32>> {
    let key = format!("deepseek41.{suffix}");
    let Some(MetadataValue::Array(values)) = gguf.metadata(&key) else {
        bail!("missing u32 array {key}");
    };
    values
        .iter()
        .map(|value| {
            value
                .as_u32()
                .with_context(|| format!("invalid u32 in {key}"))
        })
        .collect()
}

impl V41Geometry {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        ensure!(
            gguf.metadata_string("general.architecture") == Some("deepseek41"),
            "V4.1 resource geometry requires exact deepseek41 architecture"
        );
        let layers = required(gguf, "block_count")? as usize;
        let mut ratios = array(gguf, "attention.compress_ratios")?;
        ensure!(
            ratios.len() >= layers && ratios[layers..].iter().all(|&ratio| ratio == 0),
            "V4.1 compression schedule must cover every layer with only zero draft tail entries"
        );
        ratios.truncate(layers);
        let hidden = required(gguf, "embedding_length")?;
        let embedding = gguf
            .tensor_info("token_embd.weight")
            .context("V4.1 resource plan requires token_embd.weight")?;
        ensure!(
            embedding.shape.len() == 2
                && embedding.shape[0] > 0
                && u64::try_from(embedding.shape[1])? == hidden,
            "V4.1 embedding shape disagrees with hidden dimension"
        );
        let geometry = Self {
            context_bound: required(gguf, "context_length")?,
            vocab: u64::try_from(embedding.shape[0])?,
            hidden,
            heads: required(gguf, "attention.head_count")?,
            head_dim: required(gguf, "attention.key_length")?,
            window: required(gguf, "attention.sliding_window")?,
            index_heads: required(gguf, "attention.indexer.head_count")?,
            index_dim: required(gguf, "attention.indexer.key_length")?,
            index_top_k: required(gguf, "attention.indexer.top_k")?,
            q_rank: required(gguf, "attention.q_lora_rank")?,
            output_rank: required(gguf, "attention.output_lora_rank")?,
            output_groups: required(gguf, "attention.output_group_count")?,
            experts: required(gguf, "expert_count")?,
            active_experts: required(gguf, "expert_used_count")?,
            shared_experts: required(gguf, "expert_shared_count")?,
            expert_hidden: required(gguf, "expert_feed_forward_length")?,
            hyper_connections: required(gguf, "hyper_connection.count")?,
            ratios,
            kv_sources: array(gguf, "attention.kv_source_layers")?,
            index_sources: array(gguf, "attention.indexer.source_layers")?,
        };
        geometry.validate_sources()?;
        ensure!(
            geometry.active_experts <= geometry.experts,
            "V4.1 active expert count exceeds total"
        );
        ensure!(
            required(gguf, "attention.head_count_kv")? == 1,
            "V4.1 shared-source cache requires one KV head"
        );
        ensure!(
            required(gguf, "attention.value_length")? == geometry.head_dim,
            "V4.1 key/value dimensions disagree"
        );
        Ok(geometry)
    }

    fn validate_sources(&self) -> Result<()> {
        for (label, sources) in [("KV", &self.kv_sources), ("index", &self.index_sources)] {
            ensure!(
                !sources.is_empty() && sources.windows(2).all(|pair| pair[0] < pair[1]),
                "V4.1 {label} sources must be nonempty and strictly increasing"
            );
            for &source in sources {
                ensure!(
                    (source as usize) < self.ratios.len() && self.ratios[source as usize] > 0,
                    "V4.1 {label} source {source} must be a compressed backbone layer"
                );
            }
        }
        ensure!(
            self.kv_sources
                .iter()
                .all(|source| self.index_sources.binary_search(source).is_ok()),
            "each V4.1 KV source must also produce its shared index keys"
        );
        let mut active = None;
        for (layer, &ratio) in self.ratios.iter().enumerate() {
            ensure!(
                matches!(ratio, 0 | 1 | 2),
                "V4.1 layer {layer} has invalid compression ratio {ratio}"
            );
            if self.kv_sources.binary_search(&(layer as u32)).is_ok() {
                active = Some(ratio);
            }
            if ratio > 0 {
                ensure!(
                    active == Some(ratio),
                    "V4.1 layer {layer} has no preceding shared KV source with matching ratio"
                );
            }
        }
        Ok(())
    }

    pub fn cache_plan(&self, context: u64) -> Result<SharedKvPlan> {
        self.validate_sources()?;
        ensure!(
            context > 0 && context <= self.context_bound,
            "V4.1 requested context {context} exceeds 1..={}",
            self.context_bound
        );
        // Reference Attention always reserves the complete circular window,
        // even when the configured logical context is shorter than it.
        let window_bytes = product(
            &[self.ratios.len() as u64, self.window, self.head_dim, 2],
            "V4.1 window KV",
        )?;
        let mut compressed_bytes = 0;
        let mut index_key_bytes = 0;
        let mut compressor_state_bytes = 0;
        let mut bytes_per_token = 0;
        // Only KV sources own compressed values AND index keys. The additional
        // index sources compute queries/top-k, not another key allocation.
        for &source in &self.kv_sources {
            let ratio = u64::from(self.ratios[source as usize]);
            compressed_bytes = add(
                compressed_bytes,
                product(&[context / ratio, self.head_dim, 2], "V4.1 compressed KV")?,
                "V4.1 compressed KV total",
            )?;
            index_key_bytes = add(
                index_key_bytes,
                product(&[context / ratio, self.index_dim, 2], "V4.1 index keys")?,
                "V4.1 index key total",
            )?;
            let row = product(
                &[
                    add(self.head_dim, self.index_dim, "V4.1 KV row dimensions")?,
                    2,
                ],
                "V4.1 KV row",
            )?;
            bytes_per_token = add(bytes_per_token, row / ratio, "V4.1 shared KV rate")?;
            if ratio > 1 {
                // Compressor kv_state and score_state are F32. V4.1 derives
                // index keys from the latent: there is no index compressor.
                compressor_state_bytes = add(
                    compressor_state_bytes,
                    product(&[2, ratio, self.head_dim, 4], "V4.1 compressor states")?,
                    "V4.1 state total",
                )?;
            }
        }
        let resident_bytes_per_slot = [compressed_bytes, index_key_bytes, compressor_state_bytes]
            .into_iter()
            .try_fold(window_bytes, |total, bytes| {
                add(total, bytes, "V4.1 slot KV")
            })?;
        Ok(SharedKvPlan {
            window_bytes,
            compressed_bytes,
            index_key_bytes,
            compressor_state_bytes,
            bytes_per_token,
            resident_bytes_per_slot,
        })
    }

    /// What the plain graph allocates while it runs. Each layer hands its
    /// buffers to the next through one pool, which rounds every buffer up to a
    /// power of two. All prompts of one step together hold at most `rows`.
    pub fn plain_scratch(
        &self,
        context: u64,
        rows: u64,
        slots: u64,
        cache: SharedKvPlan,
    ) -> Result<u64> {
        let rows = rows.min(product(&[context, slots], "V4.1 active rows")?);
        let stream = product(&[self.hidden, self.hyper_connections], "V4.1 HC stream")?;
        let query = product(&[self.heads, self.head_dim], "V4.1 queries")?;
        let expert_out = product(&[self.active_experts, self.hidden], "V4.1 expert outputs")?;
        let expert_in = product(&[self.active_experts, self.expert_hidden], "V4.1 expert planes")?;
        // Width, then how many F32 and BF16 buffers of it the layer holds.
        let layer = [
            (query, 5, 5),               // Q-B, rotation, attention output, its casts
            (expert_out, 2, 1),          // down projections
            (expert_in, 6, 3),           // gate, up, SwiGLU and their casts
            (stream, 3, 2),              // HC expansions, Engram stream
            (stream + self.hidden, 1, 1), // Engram projection
            (self.output_groups * self.output_rank, 6, 3), // output A, Engram rows
            (self.hidden, 13, 9),        // norms, collapse, shared and routed sums
            (self.expert_hidden * self.shared_experts, 4, 3),
            (self.index_heads * self.index_dim, 1, 2),
            (self.q_rank, 4, 4),
            (self.head_dim, 6, 6), // KV, compressor, router, HC mixes, route IDs
        ];
        let mut total = 0;
        for (width, floats, halves) in layer {
            for (count, bytes) in [(floats, 4), (halves, 2)] {
                let buffer = product(&[rows, width, bytes], "V4.1 layer buffer")?;
                total = add(
                    total,
                    product(&[buffer.next_power_of_two(), count], "V4.1 layer buffers")?,
                    "V4.1 scratch total",
                )?;
            }
        }
        let max_positions = self
            .index_sources
            .iter()
            .map(|&source| context / u64::from(self.ratios[source as usize]))
            .max()
            .unwrap_or(0);
        for dimensions in [
            // Rows are scored 256 at a time: F32 scores and as many I32 merge
            // words. Shorter histories leave smaller tiles in the pool, which
            // add up to less than the largest.
            [rows.min(256), max_positions.next_power_of_two(), 8, 2],
            // Outside the layers: embeddings, the head's three hidden-width
            // buffers, and logits for every row.
            [rows, stream + 4 * self.hidden + self.vocab, 4, 1],
            // Expert weights that the CPU writes, one buffer per layer.
            [rows, self.active_experts, self.ratios.len() as u64, 4],
            // Each slot's shared mixes, compressed rows, keys, picks and blocks.
            [rows, 32 + 2 * (self.head_dim + self.index_dim) + 4 * (self.index_top_k + 2048), slots, 1],
            // Each slot's checkpoints: prompt, recovery, two older ones and the
            // one being taken. Compressed rows are never copied.
            [cache.window_bytes + cache.compressor_state_bytes, 5, slots, 1],
        ] {
            total = add(
                total,
                product(&dimensions, "V4.1 scratch")?,
                "V4.1 scratch total",
            )?;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn official() -> V41Geometry {
        V41Geometry {
            context_bound: 1_048_576,
            vocab: 129_280,
            hidden: 5120,
            heads: 64,
            head_dim: 512,
            window: 128,
            index_heads: 32,
            index_dim: 128,
            index_top_k: 512,
            q_rank: 1280,
            output_rank: 1024,
            output_groups: 8,
            experts: 384,
            active_experts: 6,
            shared_experts: 1,
            expert_hidden: 2304,
            hyper_connections: 4,
            ratios: (0..40)
                .map(|layer| {
                    if layer < 2 {
                        0
                    } else if layer < 20 {
                        2
                    } else {
                        1
                    }
                })
                .collect(),
            kv_sources: vec![2, 8, 14, 20],
            index_sources: vec![2, 8, 14, 20, 24, 28, 32, 36],
        }
    }

    #[test]
    fn shared_sources_charge_keys_once_not_per_index_consumer() {
        let cfg = official();
        let plan = cfg.cache_plan(1_048_576).unwrap();
        assert_eq!(plan.bytes_per_token, 3200);
        assert_eq!(plan.compressed_bytes, 2_684_354_560);
        assert_eq!(plan.index_key_bytes, 671_088_640);
        assert_eq!(plan.compressor_state_bytes, 24_576);
        assert_eq!(plan.window_bytes, 5_242_880);
        assert_eq!(cfg.cache_plan(1).unwrap().window_bytes, plan.window_bytes);
        assert_eq!(plan.resident_bytes_per_slot, 3_360_710_656);
        let mut fewer_queries = cfg.clone();
        fewer_queries.index_sources = fewer_queries.kv_sources.clone();
        assert_eq!(plan, fewer_queries.cache_plan(1_048_576).unwrap());
        assert_eq!(
            cfg.cache_plan(129).unwrap().compressed_bytes,
            (3 * 64 + 129) * 512 * 2
        );
    }

    #[test]
    fn invalid_sources_context_and_overflow_fail_closed() {
        let mut cfg = official();
        assert!(cfg.cache_plan(0).is_err());
        assert!(cfg.cache_plan(1_048_577).is_err());
        cfg.kv_sources.push(20);
        assert!(cfg.cache_plan(1024).is_err());
        cfg = official();
        cfg.kv_sources.remove(3);
        assert!(cfg.cache_plan(1024).is_err());
        cfg = official();
        cfg.index_sources.remove(0);
        assert!(cfg.cache_plan(1024).is_err());
        cfg = official();
        cfg.head_dim = u64::MAX;
        assert!(cfg.cache_plan(1024).is_err());
        let cfg = official();
        let plan = cfg.cache_plan(1024).unwrap();
        assert!(cfg.plain_scratch(1024, 2048, u64::MAX, plan).is_err());
    }
}

//! Additional pool roots retained by DFlash's step-pooled layer outputs.
//!
//! This is an allocation-capacity bound, not physical residency. It is added
//! to the existing prefill/MTP envelope: these roots can survive into the next
//! transaction. Unchanged internal scratch and durable hidden/capture/replay
//! owners remain in their existing accounting domains.

use super::{Qwen35Config, Qwen35LayerKind};

/// Conservative union of retained power-of-two bucket populations over every
/// legal DFlash packing width. Unknown geometry or arithmetic returns the
/// admission sentinel, never a zero-byte promise.
pub(crate) fn retained_bytes(config: &Qwen35Config) -> u64 {
    checked_retained_bytes(config).unwrap_or(u64::MAX)
}

fn checked_retained_bytes(config: &Qwen35Config) -> Option<u64> {
    if config.layer_types.len() != usize::try_from(config.num_hidden_layers).ok()? {
        return None;
    }
    let layers = u64::from(config.num_hidden_layers);
    if layers == 0 {
        return Some(0);
    }
    let hidden = u64::from(config.hidden_size);
    if hidden == 0 {
        return None;
    }
    let full = u64::try_from(
        config
            .layer_types
            .iter()
            .filter(|&&kind| kind == Qwen35LayerKind::FullAttention)
            .count(),
    )
    .ok()?;
    let (query, key_value) = if full == 0 {
        (0, 0)
    } else {
        let query =
            u64::from(config.num_attention_heads).checked_mul(u64::from(config.head_dim))?;
        let key_value =
            u64::from(config.num_key_value_heads).checked_mul(u64::from(config.head_dim))?;
        if query == 0 || key_value == 0 {
            return None;
        }
        (query, key_value)
    };
    // DFlash uses dense width 32 or MoE widths 4/8/16/32. Include every
    // packed width through 32 conservatively: the existing explicit-on
    // override can also select ordinary joint/MTP layer chains on this pool.
    // One-row outputs already pool without this switch and add no new owner.
    let mut union = [0_u64; 64];
    for rows in 2..=32 {
        let mut population = [0_u64; 64];
        // gpu_ffn's ordinary/prepared dense down_out and residual sum. Two
        // per layer also conservatively cover a shared dense FFN on MoE;
        // a layer without that helper needs fewer roots, never more.
        add(&mut population, rows, hidden, layers.checked_mul(2)?)?;
        if full != 0 {
            // joint_decode_core full-attention stock projections, via
            // gpu_full_attn's conditional output allocation:
            // fused Q/gate + its two deinterleaved outputs, K, V and O.
            // This also bounds separate Q/gate or ungated representations.
            add(&mut population, rows, query.checked_mul(2)?, full)?;
            add(&mut population, rows, query, full.checked_mul(2)?)?;
            add(&mut population, rows, key_value, full.checked_mul(2)?)?;
            add(&mut population, rows, hidden, full)?;
        }
        // No reset occurs inside the layer chain. At reset the pool moves
        // issued roots to its free lists. A later width can require more
        // roots of an existing bucket, but not the sum of every width's
        // simultaneous populations. Different buckets coexist and are summed.
        for (retained, count) in union.iter_mut().zip(population) {
            *retained = (*retained).max(count);
        }
    }
    union
        .iter()
        .enumerate()
        .try_fold(0_u64, |bytes, (power, &count)| {
            bytes.checked_add((1_u64 << power).checked_mul(count)?)
        })
}

fn add(population: &mut [u64; 64], rows: u64, columns: u64, roots: u64) -> Option<()> {
    let bytes = rows.checked_mul(columns)?.checked_mul(4)?;
    let bucket = bytes.checked_next_power_of_two()?;
    let count = &mut population[bucket.trailing_zeros() as usize];
    *count = count.checked_add(roots)?;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::models::qwen35::{Qwen35MoeConfig, Qwen35Variant};

    fn config(layer_types: Vec<Qwen35LayerKind>) -> Qwen35Config {
        Qwen35Config {
            variant: Qwen35Variant::Dense,
            hidden_size: 8,
            num_hidden_layers: layer_types.len() as u32,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 8,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            layer_types,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            rotary_dim: 2,
            mrope_section: [1, 0, 0, 0],
            mrope_interleaved: true,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 128,
            vocab_size: 32,
            attn_output_gate: true,
            mtp_num_hidden_layers: 0,
            mtp_use_dedicated_embeddings: false,
            intermediate_size: Some(16),
            moe: None,
        }
    }

    #[test]
    fn dense_bound_counts_only_new_layer_outputs_and_full_attention() {
        let full = config(vec![Qwen35LayerKind::FullAttention]);
        // Seven same-sized outputs and one double-sized fused Q/gate.
        assert_eq!(
            retained_bytes(&full),
            7 * (64 + 128 + 256 + 512 + 1024) + 2048
        );
        let linear = config(vec![Qwen35LayerKind::LinearAttention]);
        // DeltaNet projections already pool; only two FFN outputs are new.
        assert_eq!(retained_bytes(&linear), 2 * (64 + 128 + 256 + 512 + 1024));
        let mixed = config(vec![
            Qwen35LayerKind::FullAttention,
            Qwen35LayerKind::LinearAttention,
        ]);
        assert_eq!(
            retained_bytes(&mixed),
            9 * (64 + 128 + 256 + 512 + 1024) + 2048
        );
    }

    #[test]
    fn moe_bound_unions_bucket_populations_across_legal_widths() {
        let mut model = config(vec![Qwen35LayerKind::FullAttention]);
        model.variant = Qwen35Variant::Moe;
        model.intermediate_size = None;
        model.moe = Some(Qwen35MoeConfig {
            moe_intermediate_size: 16,
            num_experts: 8,
            num_experts_per_tok: 2,
            shared_expert_intermediate_size: 16,
        });
        // Shared buckets need max population, not a sum over past widths.
        // The conservative union also includes non-DFlash packed widths.
        assert_eq!(
            retained_bytes(&model),
            7 * (64 + 128 + 256 + 512 + 1024) + 2048
        );
        assert!(retained_bytes(&model) > 7 * 1024 + 2048);
    }

    #[test]
    fn missing_or_overflowing_geometry_stays_unrepresentable() {
        let mut model = config(vec![Qwen35LayerKind::FullAttention]);
        model.layer_types.clear();
        assert_eq!(retained_bytes(&model), u64::MAX);
        model = config(vec![Qwen35LayerKind::FullAttention]);
        model.hidden_size = 0;
        assert_eq!(retained_bytes(&model), u64::MAX);
        model = config(vec![Qwen35LayerKind::FullAttention]);
        model.num_attention_heads = u32::MAX;
        model.head_dim = u32::MAX;
        assert_eq!(retained_bytes(&model), u64::MAX);
        assert_eq!(retained_bytes(&config(Vec::new())), 0);
    }

    #[test]
    fn non_power_of_two_output_widths_charge_bucket_capacity() {
        let mut model = config(vec![Qwen35LayerKind::FullAttention]);
        model.hidden_size = 96;
        model.head_dim = 96;
        // Seven buckets at each size reached by ordinary outputs, plus the
        // largest fused-Q/gate bucket. Logical bytes alone would undercharge.
        assert_eq!(
            retained_bytes(&model),
            7 * (1024 + 2048 + 4096 + 8192 + 16384) + 32768
        );
    }
}

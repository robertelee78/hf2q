use mlx_native::gguf::{GgufFile, TensorInfo};
use mlx_native::ops::quantized_matmul_ggml::GgmlType;

use super::{ArtifactRole, DsparkConfig, DsparkLoadError, DsparkStorage};

pub(super) struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub ggml_type: GgmlType,
}

/// The actual two 78-tensor reference catalogues. In particular, the router
/// matrices/confidence head are F32, the Markov pair stays BF16 in BOTH files,
/// and all nine experts remain packed MXFP4. The architecture label alone is
/// not sufficient to select any of these contracts.
pub(super) fn tensor_specs(c: &DsparkConfig, storage: DsparkStorage) -> Vec<TensorSpec> {
    let projection = match storage {
        DsparkStorage::Bf16 => GgmlType::BF16,
        DsparkStorage::Q8_0 => GgmlType::Q8_0,
    };
    let h = c.hidden_size;
    let f = c.feed_forward_size;
    let hc_mix = 2 * c.hyper_connections + c.hyper_connections * c.hyper_connections;
    let mut specs = Vec::with_capacity(78);
    let mut add = |name: String, shape: Vec<usize>, ggml_type| {
        specs.push(TensorSpec {
            name,
            shape,
            ggml_type,
        })
    };
    for layer in 0..c.stages {
        let prefix = format!("blk.{layer}");
        for (suffix, shape) in [
            ("ffn_gate_exps.weight", vec![c.experts, f, h]),
            ("ffn_down_exps.weight", vec![c.experts, h, f]),
            ("ffn_up_exps.weight", vec![c.experts, f, h]),
        ] {
            add(format!("{prefix}.{suffix}"), shape, GgmlType::MXFP4);
        }
        for (suffix, shape) in [
            ("attn_kv.weight", vec![c.head_dim, h]),
            (
                "attn_output_a.weight",
                vec![
                    c.output_groups * c.output_lora_rank,
                    c.attention_heads * c.head_dim / c.output_groups,
                ],
            ),
            (
                "attn_output_b.weight",
                vec![h, c.output_groups * c.output_lora_rank],
            ),
            ("attn_q_a.weight", vec![c.q_lora_rank, h]),
            (
                "attn_q_b.weight",
                vec![c.attention_heads * c.head_dim, c.q_lora_rank],
            ),
            ("ffn_gate_shexp.weight", vec![f, h]),
            ("ffn_down_shexp.weight", vec![h, f]),
            ("ffn_up_shexp.weight", vec![f, h]),
        ] {
            add(format!("{prefix}.{suffix}"), shape, projection);
        }
        for (suffix, shape) in [
            ("attn_sinks.weight", vec![c.attention_heads]),
            ("attn_kv_a_norm.weight", vec![c.head_dim]),
            ("attn_q_a_norm.weight", vec![c.q_lora_rank]),
            ("attn_norm.weight", vec![h]),
            ("exp_probs_b.bias", vec![c.experts]),
            ("ffn_gate_inp.weight", vec![c.experts, h]),
            ("ffn_norm.weight", vec![h]),
            ("hc_attn_base.weight", vec![hc_mix]),
            ("hc_attn_fn.weight", vec![hc_mix, c.hyper_connections * h]),
            ("hc_attn_scale.weight", vec![3]),
            ("hc_ffn_base.weight", vec![hc_mix]),
            ("hc_ffn_fn.weight", vec![hc_mix, c.hyper_connections * h]),
            ("hc_ffn_scale.weight", vec![3]),
        ] {
            add(format!("{prefix}.{suffix}"), shape, GgmlType::F32);
        }
    }
    add("enc.output_norm.weight".into(), vec![h], GgmlType::F32);
    add(
        "fc.weight".into(),
        vec![h, c.target_layers.len() * h],
        projection,
    );
    add(
        "conf_proj.weight".into(),
        vec![1, h + c.markov_rank],
        GgmlType::F32,
    );
    add(
        "markov_w1.weight".into(),
        vec![c.vocab_size, c.markov_rank],
        GgmlType::BF16,
    );
    add(
        "markov_w2.weight".into(),
        vec![c.vocab_size, c.markov_rank],
        GgmlType::BF16,
    );
    add("output_norm.weight".into(), vec![h], GgmlType::F32);
    specs
}

pub(super) fn validate_catalog(
    gguf: &GgufFile,
    specs: &[TensorSpec],
) -> Result<(), DsparkLoadError> {
    for spec in specs {
        let info = gguf
            .tensor_info(&spec.name)
            .ok_or_else(|| DsparkLoadError::MissingTensor {
                name: spec.name.clone(),
            })?;
        // llama.cpp's quantizer writes a one-row matrix as a vector.
        let one_row = spec.shape.first() == Some(&1) && info.shape == spec.shape[1..];
        if info.shape != spec.shape && !one_row {
            return Err(DsparkLoadError::TensorShape {
                name: spec.name.clone(),
                expected: spec.shape.clone(),
                actual: info.shape.clone(),
            });
        }
        if info.ggml_type != spec.ggml_type {
            return Err(DsparkLoadError::TensorType {
                name: spec.name.clone(),
                expected: spec.ggml_type,
                actual: info.ggml_type,
            });
        }
        if gguf.is_tensor_excluded(&spec.name) {
            return Err(storage_error(
                ArtifactRole::Drafter,
                &spec.name,
                "required tensor is excluded",
            ));
        }
    }
    // Only 78 names; avoid an additional owned name table. Deterministic errors
    // matter more here than a randomized hash-map iteration order.
    if let Some(name) = gguf
        .tensor_names()
        .into_iter()
        .filter(|name| !specs.iter().any(|spec| spec.name == *name))
        .min()
    {
        // This also refuses VL biases. The official text-only drafter has no
        // VL-bias branch; an arbitrary additional value must never be dropped.
        return Err(DsparkLoadError::UnexpectedTensor { name: name.into() });
    }
    Ok(())
}

pub(super) fn storage_error(
    role: ArtifactRole,
    name: &str,
    reason: impl Into<String>,
) -> DsparkLoadError {
    DsparkLoadError::Storage {
        role,
        name: name.into(),
        reason: reason.into(),
    }
}

/// The native parser checks sizes/types, but non-wire43 directories can still
/// describe overlapping or unaligned extents. Refuse those before any mapping.
pub(crate) fn validate_ranges(gguf: &GgufFile, role: ArtifactRole) -> Result<(), DsparkLoadError> {
    let mut infos: Vec<&TensorInfo> = gguf
        .tensor_names()
        .into_iter()
        .map(|name| {
            gguf.tensor_info(name)
                .expect("name belongs to immutable native directory")
        })
        .collect();
    infos.sort_unstable_by_key(|info| (info.shard_index, info.offset));
    let mut previous: Option<(usize, u64)> = None;
    for info in infos {
        let shard = gguf
            .shard_info(info.shard_index)
            .expect("native tensor owns a shard");
        if info.offset % shard.alignment != 0 {
            return Err(storage_error(
                role,
                &info.name,
                "offset is not GGUF-aligned",
            ));
        }
        let end = info
            .offset
            .checked_add(info.byte_len as u64)
            .ok_or_else(|| storage_error(role, &info.name, "relative extent overflow"))?;
        if previous.is_some_and(|(shard, previous_end)| {
            shard == info.shard_index && info.offset < previous_end
        }) {
            return Err(storage_error(
                role,
                &info.name,
                "payload overlaps the preceding tensor",
            ));
        }
        // Uses retained source descriptors, checks both parsed and current EOF,
        // and never reads payload data or reopens a mutable pathname.
        gguf.tensor_source(&info.name)
            .map_err(|error| storage_error(role, &info.name, error.to_string()))?;
        previous = Some((info.shard_index, end));
    }
    Ok(())
}

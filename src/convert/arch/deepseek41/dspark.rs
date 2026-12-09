//! Official text-only DSpark conversion contract, independent of base quantization.
use crate::backends::gguf::types::MetaValue;
use crate::inference::models::deepseek4::dspark::DsparkConfig;
use crate::quantize::ggml_quants::GgmlType;

pub(crate) struct Tensor {
    pub name: String,
    pub sources: Vec<String>,
    pub shape: Vec<usize>,
    pub dtype: GgmlType,
}

pub(crate) fn config(wrapper: &serde_json::Value) -> Result<DsparkConfig, String> {
    let v = super::metadata::text_config(wrapper)?;
    let n = |key: &str| -> Result<usize, String> {
        v[key]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
            .map(|n| n as usize)
            .ok_or_else(|| format!("DSpark requires positive {key}"))
    };
    let layers = super::metadata::u32_array(v, "dspark_target_layer_ids")?;
    let target_layers: [u32; 3] = layers
        .try_into()
        .map_err(|_| "DSpark requires three target layers")?;
    if target_layers.windows(2).any(|pair| pair[0] >= pair[1])
        || target_layers
            .iter()
            .any(|&layer| layer as usize >= n("num_hidden_layers").unwrap_or(0))
        || n("num_nextn_predict_layers")? != 3
    {
        return Err("invalid DSpark stages/target input layers".into());
    }
    for (key, expected) in [
        ("rms_norm_eps", 1e-20_f32),
        ("rope_theta", 10000.0),
        ("routed_scaling_factor", 1.5),
        ("hc_eps", 1e-6),
        ("swiglu_limit", 10.0),
    ] {
        if v[key].as_f64().map(|x| (x as f32).to_bits()) != Some(expected.to_bits()) {
            return Err(format!("unsupported DSpark {key}"));
        }
    }
    if v["scoring_func"].as_str() != Some("sqrtsoftplus")
        || v["norm_topk_prob"].as_bool() != Some(true)
    {
        return Err("unsupported DSpark routing semantics".into());
    }
    let c = DsparkConfig {
        stages: 3,
        context_length: n("max_position_embeddings")?,
        hidden_size: n("hidden_size")?,
        vocab_size: n("vocab_size")?,
        feed_forward_size: n("moe_intermediate_size")?,
        attention_heads: n("num_attention_heads")?,
        kv_heads: n("num_key_value_heads")?,
        head_dim: n("head_dim")?,
        rope_dim: n("qk_rope_head_dim")?,
        q_lora_rank: n("q_lora_rank")?,
        output_lora_rank: n("o_lora_rank")?,
        output_groups: n("o_groups")?,
        sliding_window: n("sliding_window")?,
        experts: n("dspark_n_routed_experts")?,
        experts_per_token: n("dspark_num_experts_per_tok")?,
        shared_experts: n("n_shared_experts")?,
        hyper_connections: n("hc_mult")?,
        sinkhorn_iterations: n("hc_sinkhorn_iters")?,
        block_size: n("dspark_block_size")?,
        target_layers,
        noise_token_id: v["dspark_noise_token_id"]
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .ok_or("invalid DSpark noise token")?,
        markov_rank: n("dspark_markov_rank")?,
    };
    if c.kv_heads != 1
        || c.shared_experts != 1
        || c.experts_per_token > c.experts
        || c.noise_token_id as usize >= c.vocab_size
        || c.rope_dim > c.head_dim
        || c.attention_heads % c.output_groups != 0
    {
        return Err("invalid DSpark geometry".into());
    }
    // Reject products that cannot be represented before catalogue allocation or payload I/O.
    for factors in [
        [c.attention_heads, c.head_dim, c.q_lora_rank],
        [c.output_groups, c.output_lora_rank, c.hidden_size],
        [c.hyper_connections, c.hyper_connections, c.hidden_size],
        [c.experts, c.feed_forward_size, c.hidden_size],
        [3, c.hidden_size, c.hidden_size],
    ] {
        factors
            .into_iter()
            .try_fold(1usize, |a, b| a.checked_mul(b))
            .ok_or("DSpark shape overflow")?;
    }
    Ok(c)
}

pub(crate) fn tensors(c: &DsparkConfig) -> Vec<Tensor> {
    let h = c.hidden_size;
    let f = c.feed_forward_size;
    let mix = 2 * c.hyper_connections + c.hyper_connections * c.hyper_connections;
    let mut out = Vec::with_capacity(78);
    for layer in 0..3 {
        for (role, suffix, shape) in [
            ("w1", "gate", vec![c.experts, f, h]),
            ("w2", "down", vec![c.experts, h, f]),
            ("w3", "up", vec![c.experts, f, h]),
        ] {
            out.push(Tensor {
                name: format!("blk.{layer}.ffn_{suffix}_exps.weight"),
                shape,
                dtype: GgmlType::MXFP4,
                sources: (0..c.experts)
                    .map(|expert| format!("mtp.{layer}.ffn.experts.{expert}.{role}.weight"))
                    .collect(),
            });
        }
        for (source, dest, shape, dtype) in [
            (
                "attn.attn_sink",
                "attn_sinks.weight",
                vec![c.attention_heads],
                GgmlType::F32,
            ),
            (
                "attn.kv_norm.weight",
                "attn_kv_a_norm.weight",
                vec![c.head_dim],
                GgmlType::F32,
            ),
            (
                "attn.q_norm.weight",
                "attn_q_a_norm.weight",
                vec![c.q_lora_rank],
                GgmlType::F32,
            ),
            (
                "attn.wkv.weight",
                "attn_kv.weight",
                vec![c.head_dim, h],
                GgmlType::BF16,
            ),
            (
                "attn.wo_a.weight",
                "attn_output_a.weight",
                vec![
                    c.output_groups * c.output_lora_rank,
                    c.attention_heads * c.head_dim / c.output_groups,
                ],
                GgmlType::BF16,
            ),
            (
                "attn.wo_b.weight",
                "attn_output_b.weight",
                vec![h, c.output_groups * c.output_lora_rank],
                GgmlType::BF16,
            ),
            (
                "attn.wq_a.weight",
                "attn_q_a.weight",
                vec![c.q_lora_rank, h],
                GgmlType::BF16,
            ),
            (
                "attn.wq_b.weight",
                "attn_q_b.weight",
                vec![c.attention_heads * c.head_dim, c.q_lora_rank],
                GgmlType::BF16,
            ),
            (
                "attn_norm.weight",
                "attn_norm.weight",
                vec![h],
                GgmlType::F32,
            ),
            (
                "ffn.gate.bias",
                "exp_probs_b.bias",
                vec![c.experts],
                GgmlType::F32,
            ),
            (
                "ffn.gate.weight",
                "ffn_gate_inp.weight",
                vec![c.experts, h],
                GgmlType::F32,
            ),
            (
                "ffn.shared_experts.w1.weight",
                "ffn_gate_shexp.weight",
                vec![f, h],
                GgmlType::BF16,
            ),
            (
                "ffn.shared_experts.w2.weight",
                "ffn_down_shexp.weight",
                vec![h, f],
                GgmlType::BF16,
            ),
            (
                "ffn.shared_experts.w3.weight",
                "ffn_up_shexp.weight",
                vec![f, h],
                GgmlType::BF16,
            ),
            ("ffn_norm.weight", "ffn_norm.weight", vec![h], GgmlType::F32),
            (
                "hc_attn_base",
                "hc_attn_base.weight",
                vec![mix],
                GgmlType::F32,
            ),
            (
                "hc_attn_fn",
                "hc_attn_fn.weight",
                vec![mix, c.hyper_connections * h],
                GgmlType::F32,
            ),
            (
                "hc_attn_scale",
                "hc_attn_scale.weight",
                vec![3],
                GgmlType::F32,
            ),
            (
                "hc_ffn_base",
                "hc_ffn_base.weight",
                vec![mix],
                GgmlType::F32,
            ),
            (
                "hc_ffn_fn",
                "hc_ffn_fn.weight",
                vec![mix, c.hyper_connections * h],
                GgmlType::F32,
            ),
            (
                "hc_ffn_scale",
                "hc_ffn_scale.weight",
                vec![3],
                GgmlType::F32,
            ),
        ] {
            out.push(Tensor {
                name: format!("blk.{layer}.{dest}"),
                sources: vec![format!("mtp.{layer}.{source}")],
                shape,
                dtype,
            });
        }
    }
    for (source, name, shape, dtype) in [
        (
            "mtp.0.main_norm.weight",
            "enc.output_norm.weight",
            vec![h],
            GgmlType::F32,
        ),
        (
            "mtp.0.main_proj.weight",
            "fc.weight",
            vec![h, 3 * h],
            GgmlType::BF16,
        ),
        (
            "mtp.2.confidence_head.proj.weight",
            "conf_proj.weight",
            vec![1, h + c.markov_rank],
            GgmlType::F32,
        ),
        (
            "mtp.2.markov_head.embed.weight",
            "markov_w1.weight",
            vec![c.vocab_size, c.markov_rank],
            GgmlType::BF16,
        ),
        (
            "mtp.2.markov_head.head.weight",
            "markov_w2.weight",
            vec![c.vocab_size, c.markov_rank],
            GgmlType::BF16,
        ),
        (
            "mtp.2.norm.weight",
            "output_norm.weight",
            vec![h],
            GgmlType::F32,
        ),
    ] {
        out.push(Tensor {
            name: name.into(),
            sources: vec![source.into()],
            shape,
            dtype,
        });
    }
    out
}

pub(crate) fn metadata(c: &DsparkConfig) -> Vec<(String, MetaValue)> {
    let mut m = Vec::new();
    for (key, value) in [
        ("general.architecture", "dflash"),
        ("general.type", "model"),
        ("general.version", "1017"),
        ("general.name", "DeepSeek V4.1 Flash 1017 DSpark"),
        ("hf2q.quantization.profile", "dspark-bf16-mxfp4-lossless"),
        (
            "hf2q.dspark.vl_bias_disposition",
            "text-only-equal-to-text-bias",
        ),
    ] {
        m.push((key.into(), MetaValue::String(value.into())));
    }
    m.push(("general.file_type".into(), MetaValue::U32(38)));
    m.push(("general.quantization_version".into(), MetaValue::U32(2)));
    for (key, value) in [
        ("block_count", 3),
        ("context_length", c.context_length),
        ("embedding_length", c.hidden_size),
        ("feed_forward_length", c.feed_forward_size),
        ("attention.head_count", c.attention_heads),
        ("attention.head_count_kv", c.kv_heads),
        ("attention.key_length", c.head_dim),
        ("attention.value_length", c.head_dim),
        ("rope.dimension_count", c.rope_dim),
        ("attention.q_lora_rank", c.q_lora_rank),
        ("attention.sliding_window", c.sliding_window),
        ("expert_count", c.experts),
        ("expert_used_count", c.experts_per_token),
        ("expert_feed_forward_length", c.feed_forward_size),
        ("expert_shared_count", c.shared_experts),
        ("expert_gating_func", 4),
        ("attention.output_group_count", c.output_groups),
        ("attention.output_lora_rank", c.output_lora_rank),
        ("hyper_connection.count", c.hyper_connections),
        (
            "hyper_connection.sinkhorn_iterations",
            c.sinkhorn_iterations,
        ),
        ("block_size", c.block_size),
    ] {
        m.push((format!("dflash.{key}"), MetaValue::U32(value as u32)));
    }
    for (key, value) in [
        ("rope.freq_base", 10000.0),
        ("attention.layer_norm_rms_epsilon", 1e-20),
        ("expert_weights_scale", 1.5),
        ("hyper_connection.epsilon", 1e-6),
    ] {
        m.push((format!("dflash.{key}"), MetaValue::F32(value)));
    }
    for key in [
        "expert_weights_norm",
        "hyper_connection.single_pass",
        "sample_from_anchor",
        "has_confidence_head",
    ] {
        m.push((format!("dflash.{key}"), MetaValue::Bool(true)));
    }
    for key in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
        m.push((format!("dflash.{key}"), MetaValue::ArrayF32(vec![10.0; 3])));
    }
    m.push((
        "dflash.attention.compress_ratios".into(),
        MetaValue::ArrayU32(vec![0; 3]),
    ));
    m.push((
        "dflash.target_layers".into(),
        MetaValue::ArrayU32(c.target_layers.into()),
    ));
    m.push((
        "tokenizer.ggml.mask_token_id".into(),
        MetaValue::U32(c.noise_token_id),
    ));
    m
}

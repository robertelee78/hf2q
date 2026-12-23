//! The model's own DSpark drafter in the `dflash` layout other engines read.
use super::plan::{check, Entry, Source, Transform};
use super::*;
use crate::convert::arch::inkling2_loop::catalog::{Catalog, Component, Dtype};

const WIDTH: u64 = 2304;
const VOCAB: u64 = 200_058;
const LAYERS: usize = 3;

pub(super) fn plan(catalog: &Catalog) -> Result<Vec<Entry<'_>>> {
    let tensor = |name: &str| {
        catalog
            .get_key_value(name)
            .filter(|(_, tensor)| tensor.component == Component::Mtp)
            .with_context(|| format!("no drafter tensor {name}"))
    };
    let model = |destination: &str| {
        catalog
            .iter()
            .find(|(_, tensor)| tensor.component == Component::Text && tensor.destination == destination)
            .with_context(|| format!("no model tensor {destination}"))
    };
    let mut entries = Vec::new();
    let mut add = |name: String, dims: Vec<u64>, kind, source| {
        entries.push(Entry { name, dims, kind, source })
    };
    let dense = |name: &str, matrix: GgmlType| -> Result<_> {
        let (name, tensor) = tensor(name)?;
        let dims = tensor.shape.iter().rev().map(|&n| u64::from(n)).collect::<Vec<_>>();
        let kind = if dims.len() == 2 { matrix } else { GgmlType::F32 };
        Ok((dims, kind, Source::Dense { name, dtype: tensor.dtype, transform: Transform::Identity }))
    };

    for (target, name) in [
        ("output_norm.weight", "norm.weight"),
        ("markov_ctx_norm.weight", "markov_head.dflare_norm.weight"),
        ("joint_proj.weight", "markov_head.rnn_proj.weight"),
        ("joint_proj.bias", "markov_head.rnn_proj.bias"),
    ] {
        let (dims, kind, source) = dense(name, GgmlType::BF16)?;
        add(target.into(), dims, kind, source);
    }
    // The padded rows at the end of the vocabulary are never proposed.
    let (dims, kind, source) = dense("markov_head.markov_w1.weight", GgmlType::BF16)?;
    let rank = dims[0];
    add("markov_w1.weight".into(), vec![rank, VOCAB], kind, source);
    let output = model("output.weight")?;
    ensure!(output.1.dtype == Dtype::BF16, "the output matrix is not BF16");
    let head = |projection| -> Result<_> {
        Ok(Source::Head { output: output.0, projection: tensor(projection)?.0 })
    };
    add(
        "markov_w2.weight".into(),
        vec![rank, VOCAB],
        GgmlType::BF16,
        head("markov_head.hidden_out.weight")?,
    );
    add("markov_w2.bias".into(), vec![VOCAB], GgmlType::F32, head("markov_head.hidden_out.bias")?);
    let (name, norm) = model("token_embd_norm.weight")?;
    add(
        "token_embd_norm.weight".into(),
        vec![WIDTH],
        GgmlType::F32,
        Source::Model { name, dtype: norm.dtype },
    );
    add(
        "mask_embd.weight".into(),
        vec![WIDTH, 7],
        GgmlType::F32,
        Source::Repeat { name: tensor("mask_embed")?.0 },
    );
    // One row for each layer, and a last one for the Markov head.
    let shares = |row| -> Result<_> { Ok(Source::Shares { name: tensor("fuse_weight")?.0, row }) };
    add("markov_ctx_mix.weight".into(), vec![4], GgmlType::F32, shares(LAYERS)?);
    for layer in 0..LAYERS {
        add(format!("blk.{layer}.ctx_mix.weight"), vec![4], GgmlType::F32, shares(layer)?);
        for (target, name) in [
            ("ctx_norm", "dflare_norm"),
            ("attn_norm", "input_layernorm"),
            ("ffn_norm", "post_attention_layernorm"),
            ("ffn_gate", "mlp.gate_proj"),
            ("ffn_up", "mlp.up_proj"),
            ("ffn_down", "mlp.down_proj"),
            ("attn_q", "self_attn.q_proj"),
            ("attn_k", "self_attn.k_proj"),
            ("attn_v", "self_attn.v_proj"),
            ("attn_output", "self_attn.o_proj"),
            ("attn_k_ctx", "self_attn.k_proj_ctx"),
            ("attn_v_ctx", "self_attn.v_proj_ctx"),
            ("attn_q_norm", "self_attn.q_norm"),
            ("attn_k_norm", "self_attn.k_norm"),
            ("attn_k_ctx_norm", "self_attn.k_norm_ctx"),
        ] {
            let (dims, kind, source) = dense(&format!("layers.{layer}.{name}.weight"), GgmlType::Q8_0)?;
            add(format!("blk.{layer}.{target}.weight"), dims, kind, source);
        }
    }
    check(&entries)?;
    Ok(entries)
}

pub(super) fn metadata(root: &Path) -> Result<Metadata> {
    use M::{ArrayBool, ArrayU32, Bool, String as Text, F32, U32};
    let mut fields = vec![
        ("general.architecture", Text("dflash".into())),
        ("general.type", Text("model".into())),
        ("general.name", Text("Inkling 2 Mini DSpark".into())),
        ("general.file_type", U32(7)),
        ("general.quantization_version", U32(2)),
        ("dflash.block_count", U32(LAYERS as u32)),
        ("dflash.context_length", U32(1 << 20)),
        ("dflash.embedding_length", U32(WIDTH as u32)),
        ("dflash.feed_forward_length", U32(9216)),
        ("dflash.attention.head_count", U32(24)),
        ("dflash.attention.head_count_kv", U32(8)),
        ("dflash.attention.key_length", U32(128)),
        ("dflash.attention.value_length", U32(128)),
        ("dflash.rope.dimension_count", U32(128)),
        ("dflash.rope.freq_base", F32(1e6)),
        ("dflash.attention.layer_norm_rms_epsilon", F32(1e-6)),
        // A window of 1024 earlier positions; readers count the current one too.
        ("dflash.attention.sliding_window", U32(1025)),
        ("dflash.attention.sliding_window_pattern", ArrayBool(vec![true, false, true])),
        ("dflash.final_logit_softcapping", F32(30.)),
        ("dflash.block_size", U32(8)),
        ("dflash.target_layers", ArrayU32(crate::arch::entries::inkling2_loop::TAPS.to_vec())),
        ("dflash.sample_from_anchor", Bool(false)),
        ("dflash.has_confidence_head", Bool(false)),
        ("dflash.has_markov_context", Bool(true)),
    ];
    fields.extend(InklingTokenizer::public_gguf_metadata(root)?);
    fields.extend([
        ("tokenizer.ggml.add_eos_token", Bool(false)),
        ("tokenizer.ggml.clean_spaces", Bool(false)),
        // The masked positions have their own vector; no token stands for them.
        ("tokenizer.ggml.mask_token_id", U32(0)),
    ]);
    Ok(fields)
}

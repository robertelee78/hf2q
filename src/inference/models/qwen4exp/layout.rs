//! The shared Qwen4 GGUF layout, and what the graph binds from it. Matrices
//! stay as they are stored, in the row order of the public converter
//! (llama.cpp 5c9cd370, conversion/qwen4exp.py and conversion/qwen.py):
//!
//! - projections that read the same input are joined by rows;
//! - the 32 value heads are tiled over the 16 key heads (k0..k15, k0..k15);
//! - learned norm scales are stored as 1 + w, `ssm_a` as -exp(A_log).
//!
//! A joined tensor and its separate parts are both valid: the public
//! converter keeps the parts when a source cannot be joined.
use super::files::{Files, Gguf, Stored};
use crate::input::config_parser::qwen4::{self, Layer, LAYERS, PLE_LAYER};
use anyhow::{Context, Result};

pub(super) const OUTER_NORM: &str = "hc_attn_norm.weight";
pub(super) const VOCAB: usize = crate::core::qwen4_encoding::VOCAB as usize;

struct Recipe {
    key: &'static str,
    rows: usize,
    width: usize,
    /// Tensors that hold these rows in this order when `key` is absent.
    parts: Vec<(&'static str, usize)>,
}

fn whole(key: &'static str, rows: usize, width: usize) -> Recipe {
    joined(key, width, &[(key, rows)])
}

fn vector(key: &'static str, width: usize) -> Recipe {
    whole(key, 1, width)
}

fn joined(key: &'static str, width: usize, parts: &[(&'static str, usize)]) -> Recipe {
    Recipe {
        key,
        rows: parts.iter().map(|p| p.1).sum(),
        width,
        parts: parts.to_vec(),
    }
}

fn block(layer: usize) -> Vec<Recipe> {
    let mut list = vec![
        vector(OUTER_NORM, 8192),
        joined(
            "hc_attn_down_inject.weight",
            8192,
            &[("hc_attn_down.weight", 256), ("hc_attn_inject.weight", 4)],
        ),
        whole("hc_attn_up.weight", 8192, 256),
        vector("hc_ffn_norm.weight", 8192),
        joined(
            "hc_ffn_down_inject.weight",
            8192,
            &[("hc_ffn_down.weight", 256), ("hc_ffn_inject.weight", 4)],
        ),
        whole("hc_ffn_up.weight", 8192, 256),
        joined(
            "router",
            2048,
            &[("ffn_gate_inp.weight", 256), ("ffn_gate_inp_shexp.weight", 1)],
        ),
        joined(
            "ffn_gate_up_shexp.weight",
            2048,
            &[("ffn_gate_shexp.weight", 512), ("ffn_up_shexp.weight", 512)],
        ),
        whole("ffn_down_shexp.weight", 2048, 512),
    ];
    match qwen4::plan()[layer] {
        Layer::DeltaNet => list.extend([
            joined(
                "attn_qkv_gate.weight",
                2048,
                &[("attn_qkv.weight", 8192), ("attn_gate.weight", 4096)],
            ),
            joined(
                "ssm_beta_alpha.weight",
                2048,
                &[("ssm_beta.weight", 32), ("ssm_alpha.weight", 32)],
            ),
            vector("ssm_a", 32),
            vector("ssm_dt.bias", 32),
            whole("ssm_conv1d.weight", 8192, 4),
            vector("ssm_norm.weight", 128),
            whole("ssm_out.weight", 2048, 4096),
        ]),
        Layer::Qsa => list.extend([
            joined(
                "heads",
                2048,
                &[
                    ("attn_q.weight", 8192),
                    ("attn_k.weight", 512),
                    ("attn_v.weight", 512),
                ],
            ),
            joined(
                "index",
                2048,
                &[("indexer.q_proj.weight", 512), ("indexer.k_proj.weight", 128)],
            ),
            vector("attn_q_norm.weight", 256),
            vector("attn_k_norm.weight", 256),
            vector("indexer.q_norm.weight", 128),
            vector("indexer.k_norm.weight", 128),
            whole("attn_output.weight", 2048, 4096),
        ]),
    }
    if layer == PLE_LAYER {
        list.extend([
            joined(
                "ple_key_value",
                2048,
                &[("ple_key.weight", 8192), ("ple_value.weight", 2048)],
            ),
            whole("ple_conv1d.weight", 8192, 4),
            vector("ple_norm_key.weight", 8192),
            vector("ple_norm_query.weight", 8192),
            vector("ple_norm_conv.weight", 8192),
        ]);
    }
    if layer == LAYERS {
        list.extend([
            whole("nextn.eh_proj.weight", 2048, 4096),
            vector("nextn.enorm.weight", 2048),
            vector("nextn.hnorm.weight", 8192),
            vector("nextn.hc_head_norm.weight", 8192),
            whole("nextn.hc_head_down.weight", 256, 8192),
            whole("nextn.hc_head_up.weight", 8192, 256),
        ]);
    }
    list
}

/// Rows of the graph and the tensors that hold them, in order.
pub(super) struct Matrix {
    pub key: &'static str,
    pub rows: usize,
    pub width: usize,
    pub parts: Vec<(String, Stored, usize)>,
}

impl Matrix {
    fn bind(file: &Gguf, prefix: &str, r: Recipe) -> Result<Self> {
        let present = |name: &str| file.tensor_info(&format!("{prefix}{name}")).is_some();
        let parts = if present(r.key) {
            vec![(r.key, r.rows)]
        } else {
            r.parts
        };
        Ok(Self {
            key: r.key,
            rows: r.rows,
            width: r.width,
            parts: parts
                .into_iter()
                .map(|(name, rows)| {
                    let name = format!("{prefix}{name}");
                    let stored = file.stored(&name, rows, r.width)?;
                    Ok((name, stored, rows))
                })
                .collect::<Result<_>>()?,
        })
    }
}

/// One projection of every expert, `rows` rows each. Gate and up can share
/// a tensor; then they alternate per expert.
pub(super) struct ExpertBank {
    pub name: String,
    pub stored: Stored,
    /// Rows from the start of the tensor to expert 0, and between experts.
    pub first: usize,
    pub stride: usize,
    pub rows: usize,
}

pub(super) const EXPERTS: usize = 256;

fn experts(file: &Gguf, prefix: &str) -> Result<[ExpertBank; 3]> {
    let bank = |name: &str, first: usize, stride: usize, rows: usize, width: usize| {
        let name = format!("{prefix}{name}");
        anyhow::Ok(ExpertBank {
            stored: file.stored(&name, EXPERTS * stride, width)?,
            name,
            first,
            stride,
            rows,
        })
    };
    let both = "ffn_gate_up_exps.weight";
    let down = bank("ffn_down_exps.weight", 0, 2048, 2048, 512)?;
    Ok(if file.tensor_info(&format!("{prefix}{both}")).is_some() {
        [bank(both, 0, 1024, 512, 2048)?, bank(both, 512, 1024, 512, 2048)?, down]
    } else {
        [
            bank("ffn_gate_exps.weight", 0, 512, 512, 2048)?,
            bank("ffn_up_exps.weight", 0, 512, 512, 2048)?,
            down,
        ]
    })
}

/// Everything one block needs, or the output head at `LAYERS`.
pub(super) struct Parts<'a> {
    pub file: &'a Gguf,
    pub matrices: Vec<Matrix>,
    pub experts: Option<[ExpertBank; 3]>,
}

fn layer(file: &Gguf, index: usize) -> Result<Parts<'_>> {
    let prefix = format!("blk.{index}.");
    Ok(Parts {
        file,
        matrices: block(index)
            .into_iter()
            .map(|r| Matrix::bind(file, &prefix, r))
            .collect::<Result<_>>()?,
        experts: Some(experts(file, &prefix)?),
    })
}

fn head(file: &Gguf) -> Result<Parts<'_>> {
    // Files with tied vocabulary matrices store only the embedding.
    let output = joined("output.weight", 2048, &[("token_embd.weight", VOCAB)]);
    Ok(Parts {
        file,
        matrices: [
            vector("output_hc_norm.weight", 8192),
            whole("output_hc_down.weight", 256, 8192),
            whole("output_hc_up.weight", 8192, 256),
            output,
        ]
        .into_iter()
        .map(|r| Matrix::bind(file, "", r))
        .collect::<Result<_>>()?,
        experts: None,
    })
}

/// The decoder blocks, the output head and, when there is one, the draft.
pub(super) fn body(files: &Files) -> Result<Vec<Parts<'_>>> {
    let text = files.text();
    let mut list = (0..LAYERS).map(|i| layer(text, i)).collect::<Result<Vec<_>>>()?;
    list.push(head(text)?);
    if let Some(file) = files.draft() {
        list.push(draft(file)?);
    }
    Ok(list)
}

/// The appended draft block, from the model file or its own.
pub(super) fn draft(file: &Gguf) -> Result<Parts<'_>> {
    layer(file, LAYERS).context("the draft (MTP) block")
}

pub(super) fn embedding(files: &Files) -> Result<Stored> {
    files.text().stored("token_embd.weight", VOCAB, 2048)
}

/// Resolve every tensor before anything is allocated.
pub(super) fn check(files: &Files) -> Result<()> {
    body(files)?;
    embedding(files)?;
    super::ple::Descriptor::from_set(files)?;
    Ok(())
}

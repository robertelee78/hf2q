//! The shared Qwen4 GGUF layout, and how each matrix of the graph is read
//! from it. Taken from the public converter (llama.cpp 5c9cd370,
//! conversion/qwen4exp.py and conversion/qwen.py):
//!
//! - projections that read the same input are joined by rows;
//! - the 32 value heads are tiled over the 16 key heads (k0..k15, k0..k15),
//!   where the source and this graph group them (k0, k0, k1, k1, ..);
//! - learned norm scales are stored as 1 + w, `ssm_a` as -exp(A_log).
//!
//! A joined tensor and its separate halves are both valid: the public
//! converter keeps the halves when a source cannot be joined.
use super::files::{Files, Geometry, Gguf, Stored};
use crate::input::config_parser::qwen4::{Layer, PLE_LAYER};
use anyhow::{ensure, Context, Result};
use half::bf16;
use mlx_native::GgmlType;
use rayon::prelude::*;

pub(super) const OUTER_NORM: &str = "hc_attn_norm.weight";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Order {
    Same,
    /// Value heads of this many rows each, from this row on.
    HeadRows {
        from: usize,
        head: usize,
    },
    /// Value heads of this many columns each.
    HeadColumns {
        head: usize,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Same,
    OnePlus,
    MinusExp,
}

/// One matrix of the graph. `stored` lists where it can be: tensor name,
/// rows in that tensor, first row of this matrix.
struct Recipe {
    key: &'static str,
    rows: usize,
    width: usize,
    stored: Vec<(&'static str, usize, usize)>,
    order: Order,
    value: Value,
}

fn same(key: &'static str, rows: usize, width: usize) -> Recipe {
    Recipe {
        key,
        rows,
        width,
        stored: vec![(key, rows, 0)],
        order: Order::Same,
        value: Value::Same,
    }
}

fn norm(key: &'static str, width: usize) -> Recipe {
    Recipe {
        value: Value::OnePlus,
        ..same(key, 1, width)
    }
}

impl Recipe {
    /// Rows `first..` of a joined tensor with `total` rows.
    fn joined(mut self, name: &'static str, total: usize, first: usize) -> Self {
        self.stored.insert(0, (name, total, first));
        self
    }

    fn order(mut self, order: Order) -> Self {
        self.order = order;
        self
    }
}

fn mixers(h: usize, low: usize) -> Vec<Recipe> {
    let wide = 4 * h;
    vec![
        norm(OUTER_NORM, wide),
        same("hc_attn_down.weight", low, wide).joined("hc_attn_down_inject.weight", low + 4, 0),
        same("hc_attn_inject.weight", 4, wide).joined("hc_attn_down_inject.weight", low + 4, low),
        same("hc_attn_up.weight", wide, low),
        norm("hc_ffn_norm.weight", wide),
        same("hc_ffn_down.weight", low, wide).joined("hc_ffn_down_inject.weight", low + 4, 0),
        same("hc_ffn_inject.weight", 4, wide).joined("hc_ffn_down_inject.weight", low + 4, low),
        same("hc_ffn_up.weight", wide, low),
    ]
}

fn block(g: Geometry, layer: usize) -> Vec<Recipe> {
    let h = g.hidden;
    let (experts, ffn) = g.pick((256, 512), (8, 12));
    let mut list = mixers(h, g.pick(256, 4));
    list.extend([
        same("ffn_gate_inp.weight", experts, h),
        same("ffn_gate_inp_shexp.weight", 1, h),
        same("ffn_gate_shexp.weight", ffn, h),
        same("ffn_up_shexp.weight", ffn, h),
        same("ffn_down_shexp.weight", h, ffn),
    ]);
    match g.layer(layer) {
        Layer::DeltaNet => {
            // Q and K heads, V heads, width of one head.
            let (keys, values, head) = g.pick((16, 32, 128), (2, 4, 8));
            let (qk, v) = (2 * keys * head, values * head);
            let all = qk + v;
            list.extend([
                same("attn_qkv.weight", all, h)
                    .joined("attn_qkv_gate.weight", all + v, 0)
                    .order(Order::HeadRows { from: qk, head }),
                same("attn_gate.weight", v, h)
                    .joined("attn_qkv_gate.weight", all + v, all)
                    .order(Order::HeadRows { from: 0, head }),
                same("ssm_beta.weight", values, h)
                    .joined("ssm_beta_alpha.weight", 2 * values, 0)
                    .order(Order::HeadRows { from: 0, head: 1 }),
                same("ssm_alpha.weight", values, h)
                    .joined("ssm_beta_alpha.weight", 2 * values, values)
                    .order(Order::HeadRows { from: 0, head: 1 }),
                Recipe {
                    value: Value::MinusExp,
                    ..same("ssm_a", 1, values).order(Order::HeadColumns { head: 1 })
                },
                same("ssm_dt.bias", 1, values).order(Order::HeadColumns { head: 1 }),
                same("ssm_conv1d.weight", all, 4).order(Order::HeadRows { from: qk, head }),
                same("ssm_norm.weight", 1, head),
                same("ssm_out.weight", h, v).order(Order::HeadColumns { head }),
            ]);
        }
        Layer::Qsa => {
            let (q, kv, out, head, index) =
                g.pick((8192, 512, 4096, 256, 128), (256, 32, 128, 32, 16));
            list.extend([
                same("attn_q.weight", q, h),
                same("attn_k.weight", kv, h),
                same("attn_v.weight", kv, h),
                same("attn_output.weight", h, out),
                norm("attn_q_norm.weight", head),
                norm("attn_k_norm.weight", head),
                same("indexer.q_proj.weight", 4 * index, h),
                same("indexer.k_proj.weight", index, h),
                norm("indexer.q_norm.weight", index),
                norm("indexer.k_norm.weight", index),
            ]);
        }
    }
    if layer == PLE_LAYER {
        list.extend([
            same("ple_key.weight", 4 * h, h),
            same("ple_value.weight", h, h),
            same("ple_conv1d.weight", 4 * h, 4),
            norm("ple_norm_key.weight", 4 * h),
            norm("ple_norm_query.weight", 4 * h),
            norm("ple_norm_conv.weight", 4 * h),
        ]);
    }
    if layer == g.layers {
        list.extend([
            same("nextn.eh_proj.weight", h, 2 * h),
            norm("nextn.enorm.weight", h),
            norm("nextn.hnorm.weight", 4 * h),
            norm("nextn.hc_head_norm.weight", 4 * h),
            same("nextn.hc_head_down.weight", g.pick(256, 4), 4 * h),
            same("nextn.hc_head_up.weight", 4 * h, g.pick(256, 4)),
        ]);
    }
    list
}

const VOCAB: usize = crate::core::qwen4_encoding::VOCAB as usize;

fn head(g: Geometry) -> Vec<Recipe> {
    let (h, low) = (g.hidden, g.pick(256, 4));
    let mut output = same("output.weight", VOCAB, h);
    // Files with tied vocabulary matrices store only the embedding.
    output.stored.push(("token_embd.weight", VOCAB, 0));
    vec![
        norm("output_hc_norm.weight", 4 * h),
        same("output_hc_down.weight", low, 4 * h),
        same("output_hc_up.weight", 4 * h, low),
        output,
    ]
}

/// A matrix of the graph, bound to the rows that hold it.
pub(super) struct Matrix {
    pub key: &'static str,
    pub rows: usize,
    pub width: usize,
    parts: Vec<(Stored, usize)>,
    group: usize,
    order: Order,
    value: Value,
}

/// BF16 is the graph's own precision; F32 serves the reference comparison.
pub(super) trait Real: Copy + Send {
    fn from_f32(x: f32) -> Self;
}
impl Real for bf16 {
    fn from_f32(x: f32) -> Self {
        bf16::from_f32(x)
    }
}
impl Real for f32 {
    fn from_f32(x: f32) -> Self {
        x
    }
}

const RUN: usize = 128;

impl Matrix {
    fn bind(file: &Gguf, prefix: &str, r: Recipe) -> Result<Self> {
        let found = r
            .stored
            .iter()
            .find(|(name, ..)| file.tensor_info(&format!("{prefix}{name}")).is_some());
        let &(name, total, first) = found.or(r.stored.last()).context("empty Qwen4 recipe")?;
        let stored = file.stored(&format!("{prefix}{name}"), total, r.width)?;
        Ok(Self {
            key: r.key,
            rows: r.rows,
            width: r.width,
            parts: vec![(stored, first)],
            group: r.rows,
            order: r.order,
            value: r.value,
        })
    }

    pub fn shape(&self) -> Vec<usize> {
        if self.rows == 1 {
            vec![self.width]
        } else {
            vec![self.rows, self.width]
        }
    }

    /// Value head `i` of the graph is head `tiled(i)` of the file.
    fn tiled(i: usize, heads: usize) -> usize {
        i / 2 + i % 2 * (heads / 2)
    }

    // Adjacent parts alternate every `group` rows: gate, up, gate, up.
    fn locate(&self, row: usize) -> (&Stored, usize) {
        let n = self.parts.len();
        let (stored, first) = &self.parts[row / self.group % n];
        let mut row = row / self.group / n * self.group + row % self.group;
        if let Order::HeadRows { from, head } = self.order {
            if row >= from {
                let i = row - from;
                row = from + Self::tiled(i / head, (self.rows - from) / head) * head + i % head;
            }
        }
        (stored, first + row)
    }

    // Consecutive rows of the graph that are consecutive in the file too.
    fn run(&self) -> usize {
        let run = match self.order {
            Order::HeadRows { head, .. } => head,
            _ => RUN,
        };
        run.min(self.group)
    }

    /// Read whole rows, starting at a multiple of 128, in graph order.
    pub fn read<T: Real>(&self, first: usize, out: &mut [T]) -> Result<()> {
        let run = self.run();
        ensure!(first % run == 0, "unaligned Qwen4 weight read");
        out.par_chunks_mut(run * self.width)
            .enumerate()
            .try_for_each(|(i, out)| {
                let (stored, row) = self.locate(first + i * run);
                let mut raw = vec![0; out.len() / self.width * stored.row_bytes];
                stored.read(row, &mut raw)?;
                let mut wide = vec![0.; out.len()];
                stored.decode(&raw, &mut wide)?;
                for (src, dst) in wide.chunks(self.width).zip(out.chunks_mut(self.width)) {
                    for (c, dst) in dst.iter_mut().enumerate() {
                        let x = src[match self.order {
                            Order::HeadColumns { head } => {
                                Self::tiled(c / head, self.width / head) * head + c % head
                            }
                            _ => c,
                        }];
                        *dst = T::from_f32(match self.value {
                            Value::Same => x,
                            Value::OnePlus => x - 1.0,
                            Value::MinusExp => (-x).ln(),
                        });
                    }
                }
                Ok(())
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

pub(super) struct Experts {
    pub gate: ExpertBank,
    pub up: ExpertBank,
    pub down: ExpertBank,
    pub count: usize,
}

impl Experts {
    fn bind(file: &Gguf, prefix: &str, g: Geometry) -> Result<Self> {
        let (count, ffn) = g.pick((256, 512), (8, 12));
        let h = g.hidden;
        let bank = |name: &str, first: usize, stride: usize, rows: usize, width: usize| {
            let name = format!("{prefix}{name}");
            anyhow::Ok(ExpertBank {
                stored: file.stored(&name, count * stride, width)?,
                name,
                first,
                stride,
                rows,
            })
        };
        let joined = "ffn_gate_up_exps.weight";
        let (gate, up) = if file.tensor_info(&format!("{prefix}{joined}")).is_some() {
            (
                bank(joined, 0, 2 * ffn, ffn, h)?,
                bank(joined, ffn, 2 * ffn, ffn, h)?,
            )
        } else {
            (
                bank("ffn_gate_exps.weight", 0, ffn, ffn, h)?,
                bank("ffn_up_exps.weight", 0, ffn, ffn, h)?,
            )
        };
        Ok(Self {
            gate,
            up,
            down: bank("ffn_down_exps.weight", 0, h, h, ffn)?,
            count,
        })
    }

    pub fn banks(&self) -> [&ExpertBank; 3] {
        [&self.gate, &self.up, &self.down]
    }

    /// Whether mlx-native multiplies these blocks as they are stored. Any
    /// other readable type is widened to BF16 when the model loads.
    pub fn packed(&self) -> bool {
        use GgmlType::*;
        self.count == 256
            && self
                .banks()
                .iter()
                .all(|b| !matches!(b.stored.ty, F32 | F16 | BF16 | MXFP8 | F8_E4M3))
    }

    fn matrix(&self, key: &'static str, banks: &[&ExpertBank]) -> Matrix {
        let b = banks[0];
        Matrix {
            key,
            rows: self.count * b.rows * banks.len(),
            width: b.stored.width,
            // Joined gate and up alternate in the file already.
            parts: banks
                .iter()
                .take(if b.stride == b.rows { banks.len() } else { 1 })
                .map(|b| (b.stored.clone(), 0))
                .collect(),
            group: b.rows,
            order: Order::Same,
            value: Value::Same,
        }
    }

    pub fn gate_up(&self) -> Matrix {
        self.matrix("ffn_gate_up_exps.weight", &[&self.gate, &self.up])
    }

    pub fn down(&self) -> Matrix {
        self.matrix("ffn_down_exps.weight", &[&self.down])
    }
}

/// Everything one block (or, at `layers`, the output head) needs.
pub(super) fn matrices(files: &Files, layer: usize) -> Result<Vec<Matrix>> {
    let g = files.geometry();
    let (prefix, list) = if layer == g.layers {
        (String::new(), head(g))
    } else {
        (format!("blk.{layer}."), block(g, layer))
    };
    list.into_iter()
        .map(|r| Matrix::bind(files.text(), &prefix, r))
        .collect()
}

/// The appended draft block with its experts, from the model file or its own.
pub(super) fn draft(file: &Gguf, g: Geometry) -> Result<Vec<Matrix>> {
    let prefix = format!("blk.{}.", g.layers);
    let mut list = block(g, g.layers)
        .into_iter()
        .map(|r| Matrix::bind(file, &prefix, r))
        .collect::<Result<Vec<_>>>()?;
    let experts = Experts::bind(file, &prefix, g)?;
    list.extend([experts.gate_up(), experts.down()]);
    Ok(list)
}

pub(super) fn experts(files: &Files, layer: usize) -> Result<Experts> {
    Experts::bind(files.text(), &format!("blk.{layer}."), files.geometry())
}

pub(super) fn embedding(files: &Files) -> Result<Stored> {
    files
        .text()
        .stored("token_embd.weight", VOCAB, files.geometry().hidden)
}

/// Resolve every tensor before anything is allocated.
pub(super) fn check(files: &Files) -> Result<()> {
    let layers = files.geometry().layers;
    for layer in 0..=layers {
        matrices(files, layer)?;
        if layer < layers {
            experts(files, layer)?;
        }
    }
    embedding(files)?;
    super::ple::Descriptor::from_set(files)?;
    Ok(())
}

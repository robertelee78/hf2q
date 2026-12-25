//! Source names and outermost-first shapes of this architecture. GGUF names, joins, head order and value
//! forms follow the shared qwen4exp layout (llama.cpp 5c9cd370,
//! conversion/qwen4exp.py), so other engines read hf2q's files and hf2q
//! reads theirs. `inference::models::qwen4exp::layout` is the inverse.

use std::collections::BTreeMap;

use anyhow::{ensure, Result};

use crate::input::config_parser::qwen4::{
    Layer, Plan, LAYERS, PART_ROWS, PLE_LAYER, TABLE_PARTS, VISION_LAYERS,
};
use crate::models::vit::convert::hf_vit_name_to_gguf;
use crate::quantize::ggml_quants::{GgmlType, GgufFtype};

type Shape = &'static [usize];

const DRAFT: &str = "mtp.";

/// The full model, or the small proof model of the ADR-069 oracle, which is
/// only converted on request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Profile {
    B1,
    B2,
}

impl Profile {
    pub fn pick<T>(self, full: T, proof: T) -> T {
        match self {
            Self::B1 => full,
            Self::B2 => proof,
        }
    }

    pub fn name(self) -> &'static str {
        self.pick("qwen4exp", "qwen4exp-b2")
    }

    pub fn layers(self) -> usize {
        self.pick(LAYERS, 4)
    }

    pub fn hidden(self) -> u32 {
        self.pick(2048, 16)
    }

    fn shape(self, full: Shape, proof: Shape) -> Shape {
        self.pick(full, proof)
    }
}

/// What `--quant` selects. Every type here opens in other engines too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Quant {
    /// No quantization. A few tiny norm values are rounded, nine in the official
    /// source, because the shared layout stores a norm as F32(1 + w).
    Bf16,
    Q8_0,
    Q4KM,
}

impl Quant {
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name.to_ascii_lowercase().as_str() {
            "bf16" => Self::Bf16,
            "q8_0" => Self::Q8_0,
            "q4_k_m" => Self::Q4KM,
            _ => anyhow::bail!("Qwen4 converts to --quant bf16 (not quantized), q8_0 or q4_k_m, not {name}"),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4KM => "q4_k_m",
        }
    }

    pub fn file_type(self) -> GgufFtype {
        match self {
            Self::Bf16 => GgufFtype::BF16,
            Self::Q8_0 => GgufFtype::MostlyQ8_0,
            Self::Q4KM => GgufFtype::MostlyQ4_K_M,
        }
    }

    /// The type of a matrix that is BF16 in the lossless file. The experts and
    /// the n-gram table are 97% of the model, so only they go below 8 bits.
    /// What steers the network keeps its source values: the residual mixers,
    /// the sparse-attention index, the DeltaNet gates and the table's filter
    /// (the expert routers are F32 already).
    fn store(self, name: &str) -> Store {
        const KEPT: [&str; 4] = ["hc_", "indexer.", "ssm_beta_alpha", "ple_conv1d"];
        let small = match self {
            Self::Bf16 => return Store::Bf16,
            Self::Q8_0 => (GgmlType::Q8_0, GgmlType::Q8_0),
            // Qwen4 reacts strongly to rounding: Q4_K experts lose 1.7 times
            // as much, and a bit more helps most in the down matrices
            // (ADR-069 C3).
            // Rows of 128 are too short for a 256-value K block.
            Self::Q4KM if name.contains("ffn_down_exps.") => (GgmlType::Q6_K, GgmlType::IQ4_NL),
            Self::Q4KM => (GgmlType::Q5_K, GgmlType::IQ4_NL),
        };
        if name.contains("_exps.") {
            Store::Blocks(small.0)
        } else if name == super::layout::TABLE {
            Store::Blocks(small.1)
        } else if KEPT.iter().any(|kept| name.contains(kept)) {
            Store::Bf16
        } else {
            Store::Blocks(GgmlType::Q8_0)
        }
    }
}

/// How the source's BF16 values are stored. Small tensors that the shared
/// layout keeps in F32 hold them exactly or, for the last two, transformed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Store {
    Bf16,
    F32,
    /// Norm scales: 1 + w.
    OnePlus,
    /// `ssm_a`: -exp(A_log).
    MinusExp,
    /// Quantized row by row.
    Blocks(GgmlType),
}

#[derive(Debug)]
pub(super) struct Tensor {
    pub name: String,
    pub shape: Shape,
    pub store: Store,
}

impl Tensor {
    fn new(name: impl Into<String>, shape: Shape) -> Self {
        Self { name: name.into(), shape, store: Store::Bf16 }
    }

    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// The storage of an output, by its role.
    fn choose_store(&mut self) {
        const F32: [&str; 6] = ["ssm_conv1d.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
            "v.patch_embd.weight", "v.patch_embd.weight.1", "v.position_embd.weight"];
        self.store = if self.name.ends_with("ssm_a") {
            Store::MinusExp
        } else if self.name.contains("norm") && !self.name.contains("ssm_norm") {
            Store::OnePlus
        } else if self.shape.len() == 1 || F32.iter().any(|n| self.name.ends_with(n)) {
            Store::F32
        } else {
            Store::Bf16
        };
    }
}

/// The source groups the value heads by key head (k0 k0 k1 k1 ..); the
/// shared layout tiles them (k0 k1 .. k0 k1 ..).
#[derive(Debug, Clone, Copy)]
pub(super) enum Order {
    Same,
    /// Value heads of `head` rows each, from row `from` on.
    Rows { from: usize, head: usize },
    /// Value heads of `head` columns each.
    Columns { head: usize },
}

#[derive(Debug)]
pub(super) enum Control {
    Multipliers,
    Offsets,
    Vocab,
}

/// One mapping owns both sides. Split and concatenation order is explicit;
/// neither header traversal nor lexical source-name order determines layout.
#[derive(Debug)]
pub(super) enum Mapping {
    One { source: Tensor, output: Tensor },
    Split { source: Tensor, axis: usize, outputs: [Tensor; 2] },
    Join { sources: Vec<Tensor>, axis: usize, output: Tensor },
    /// Projections of the same input, joined by rows; value heads tiled.
    Heads { sources: Vec<Tensor>, orders: Vec<Order>, output: Tensor },
    Control { source: Tensor, control: Control },
}

impl Mapping {
    pub fn sources(&self) -> &[Tensor] {
        match self {
            Self::Join { sources, .. } | Self::Heads { sources, .. } => sources,
            Self::One { source, .. } | Self::Split { source, .. } | Self::Control { source, .. } => {
                std::slice::from_ref(source)
            }
        }
    }

    pub fn outputs(&self) -> &[Tensor] {
        match self {
            Self::One { output, .. } | Self::Join { output, .. } | Self::Heads { output, .. } => std::slice::from_ref(output),
            Self::Split { outputs, .. } => outputs,
            Self::Control { .. } => &[],
        }
    }

    fn outputs_mut(&mut self) -> &mut [Tensor] {
        match self {
            Self::One { output, .. } | Self::Join { output, .. } | Self::Heads { output, .. } => std::slice::from_mut(output),
            Self::Split { outputs, .. } => outputs,
            Self::Control { .. } => &mut [],
        }
    }

    fn check_layout(&self) -> Result<()> {
        let (whole, parts, axis) = match self {
            Self::One { source, output } => {
                ensure!(source.shape.iter().product::<usize>() == output.shape.iter().product::<usize>(),
                    "invalid reshape for {}", source.name);
                return Ok(());
            }
            Self::Split { source, axis, outputs } => (source, outputs.as_slice(), *axis),
            Self::Join { sources, axis, output } => (output, sources.as_slice(), *axis),
            Self::Heads { sources, orders, output } => {
                ensure!(sources.iter().map(Tensor::elements).sum::<usize>() == output.elements()
                    && sources.len() == orders.len(), "invalid join for {}", output.name);
                return Ok(());
            }
            Self::Control { .. } => return Ok(()),
        };
        // Temporal patch slices drop their singleton axis. Other partitions
        // retain the original rank (indexer rows, PLE rows and MTP columns).
        let mut extent = 0;
        for part in parts {
            let squeezed = part.shape.len() + 1 == whole.shape.len();
            let next = if squeezed { axis } else { axis + 1 };
            ensure!(part.shape[..axis] == whole.shape[..axis] && part.shape[next..] == whole.shape[axis + 1..],
                "wrong partition shape for {}", part.name);
            extent += if squeezed { 1 } else { part.shape[axis] };
        }
        ensure!(extent == whole.shape[axis], "incomplete partition for {}", whole.name);
        Ok(())
    }
}

pub(super) struct Catalog {
    pub profile: Profile,
    /// Whether the source has the draft (MTP) block.
    pub draft: bool,
    pub text: Vec<Mapping>,
    pub vision: Vec<Mapping>,
}

impl Catalog {
    pub fn for_profile(layers: &Plan, p: Profile) -> Result<Self> {
        let mut text = Vec::with_capacity(p.pick(1005, 140));
        let embedding = p.shape(&[248320, 2048], &[248320, 16]);
        one(&mut text, "lm_head.weight", "output.weight", embedding);
        one(&mut text, "model.language_model.embed_tokens.weight", "token_embd.weight", embedding);
        mixer(&mut text, "model.language_model", "output_hc", p);
        for (i, layer) in layers[..p.layers()].iter().chain(&layers[LAYERS..]).enumerate() {
            let source = if i == p.layers() {
                "mtp.layers.0".into()
            } else {
                format!("model.language_model.layers.{i}")
            };
            let block = format!("blk.{i}");
            decoder(&mut text, &source, &block, *layer, p);
            if i == PLE_LAYER {
                ple(&mut text, &source, &block, p);
            }
        }
        let mtp = format!("blk.{}.nextn", p.layers());
        mixer(&mut text, "mtp", &format!("{mtp}.hc_head"), p);
        one(&mut text, "mtp.pre_fc_norm_embedding.weight", &format!("{mtp}.enorm.weight"), p.shape(&[2048], &[16]));
        one(&mut text, "mtp.pre_fc_norm_hidden.weight", &format!("{mtp}.hnorm.weight"), p.shape(&[8192], &[64]));
        text.push(Mapping::Join {
            sources: vec![
                Tensor::new("mtp.fc_embedding.weight", p.shape(&[2048, 2048], &[16, 16])),
                Tensor::new("mtp.fc_hidden.weight", p.shape(&[2048, 2048], &[16, 16])),
            ],
            axis: 1,
            output: Tensor::new(format!("{mtp}.eh_proj.weight"), p.shape(&[2048, 4096], &[16, 32])),
        });
        let mut catalog = Self { profile: p, draft: true, text, vision: vision(p)? };
        for mapping in catalog.text.iter_mut().chain(&mut catalog.vision) {
            mapping.outputs_mut().iter_mut().for_each(Tensor::choose_store);
            mapping.check_layout()?;
        }
        Ok(catalog)
    }

    /// The draft block and the vision tower are extras: a source can come
    /// without either. A part of one is a damaged source.
    pub fn drop_absent(&mut self, present: impl Fn(&str) -> bool) {
        let absent = |list: &[Mapping], prefix: &str| !list.iter().flat_map(Mapping::sources)
            .any(|t| t.name.starts_with(prefix) && present(&t.name));
        if absent(&self.text, DRAFT) {
            self.draft = false;
            self.text.retain(|mapping| !mapping.sources()[0].name.starts_with(DRAFT));
        }
        if absent(&self.vision, "") {
            self.vision.clear();
        }
    }

    /// Choose the types of a quantized file. The projector stays as it is.
    pub fn quantize(&mut self, quant: Quant) {
        for tensor in self.text.iter_mut().flat_map(Mapping::outputs_mut) {
            if tensor.store == Store::Bf16 {
                tensor.store = quant.store(&tensor.name);
            }
        }
    }

    pub fn sources(&self) -> Result<BTreeMap<&str, (Shape, &'static str)>> {
        let mut sources = BTreeMap::new();
        for mapping in self.text.iter().chain(&self.vision) {
            let dtype = if matches!(mapping, Mapping::Control { .. }) { "I64" } else { "BF16" };
            for tensor in mapping.sources() {
                ensure!(sources.insert(tensor.name.as_str(), (tensor.shape, dtype)).is_none(),
                    "duplicate source mapping {}", tensor.name);
            }
        }
        Ok(sources)
    }
}

fn one(list: &mut Vec<Mapping>, hf: &str, gguf: &str, shape: Shape) {
    list.push(Mapping::One { source: Tensor::new(hf, shape), output: Tensor::new(gguf, shape) });
}

fn mixer(list: &mut Vec<Mapping>, hf: &str, gguf: &str, p: Profile) {
    let mixer: &[Entry] = &[
        ("hc_norm", "norm", p.shape(&[8192], &[64])),
        ("input_mix_weight_down", "down", p.shape(&[256, 8192], &[4, 64])),
        ("input_mix_weight_up", "up", p.shape(&[8192, 256], &[64, 4])),
    ];
    for &(suffix, label, shape) in mixer {
        one(list, &format!("{hf}.hyper_connection_mixer.{suffix}.weight"),
            &format!("{gguf}_{label}.weight"), shape);
    }
}

type Entry = (&'static str, &'static str, Shape);

fn decoder(list: &mut Vec<Mapping>, hf: &str, gguf: &str, kind: Layer, p: Profile) {
    let moe: &[Entry] = &[
        ("mlp.gate.weight", "ffn_gate_inp.weight", p.shape(&[256, 2048], &[8, 16])),
        ("mlp.experts.down_proj", "ffn_down_exps.weight", p.shape(&[256, 2048, 512], &[8, 16, 12])),
        ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", p.shape(&[2048, 512], &[16, 12])),
        ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", p.shape(&[512, 2048], &[12, 16])),
        ("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight", p.shape(&[1, 2048], &[1, 16])),
        ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", p.shape(&[512, 2048], &[12, 16])),
    ];
    let gdn: &[Entry] = &[
        ("linear_attn.norm.weight", "ssm_norm.weight", p.shape(&[128], &[8])),
    ];
    let qsa: &[Entry] = &[
        ("self_attn.q_proj.weight", "attn_q.weight", p.shape(&[8192, 2048], &[256, 16])),
        ("self_attn.k_proj.weight", "attn_k.weight", p.shape(&[512, 2048], &[32, 16])),
        ("self_attn.v_proj.weight", "attn_v.weight", p.shape(&[512, 2048], &[32, 16])),
        ("self_attn.o_proj.weight", "attn_output.weight", p.shape(&[2048, 4096], &[16, 128])),
        ("self_attn.q_norm.weight", "attn_q_norm.weight", p.shape(&[256], &[32])),
        ("self_attn.k_norm.weight", "attn_k_norm.weight", p.shape(&[256], &[32])),
        ("self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight", p.shape(&[128], &[16])),
        ("self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight", p.shape(&[128], &[16])),
    ];
    let gr: &[Entry] = &[
        ("hc_norm", "norm", p.shape(&[8192], &[64])),
        ("input_mix_weight_up", "up", p.shape(&[8192, 256], &[64, 4])),
    ];
    for (branch, label) in [("attn", "attn"), ("mlp", "ffn")] {
        let hf = format!("{hf}.{branch}_hyper_connection");
        for &(source, target, shape) in gr {
            one(list, &format!("{hf}.{source}.weight"), &format!("{gguf}.hc_{label}_{target}.weight"), shape);
        }
        heads(list, &[
            (format!("{hf}.input_mix_weight_down.weight"), p.shape(&[256, 8192], &[4, 64]), Order::Same),
            (format!("{hf}.block_inject_weight.weight"), p.shape(&[4, 8192], &[4, 64]), Order::Same),
        ], format!("{gguf}.hc_{label}_down_inject.weight"), p.shape(&[260, 8192], &[8, 64]));
    }
    list.push(Mapping::Split {
        source: Tensor::new(format!("{hf}.mlp.experts.gate_up_proj"), p.shape(&[256, 1024, 2048], &[8, 24, 16])),
        axis: 1,
        outputs: ["gate", "up"].map(|half| Tensor::new(
            format!("{gguf}.ffn_{half}_exps.weight"), p.shape(&[256, 512, 2048], &[8, 12, 16]))),
    });
    let attention = match kind {
        Layer::DeltaNet => {
            delta_net(list, &format!("{hf}.linear_attn"), gguf, p);
            gdn
        }
        Layer::Qsa => {
            list.push(Mapping::Split {
                source: Tensor::new(format!("{hf}.self_attn.indexer.index_qk_proj.weight"), p.shape(&[640, 2048], &[80, 16])),
                axis: 0,
                outputs: [
                    Tensor::new(format!("{gguf}.indexer.q_proj.weight"), p.shape(&[512, 2048], &[64, 16])),
                    Tensor::new(format!("{gguf}.indexer.k_proj.weight"), p.shape(&[128, 2048], &[16, 16])),
                ],
            });
            qsa
        }
    };
    for &(source, target, shape) in moe.iter().chain(attention) {
        one(list, &format!("{hf}.{source}"), &format!("{gguf}.{target}"), shape);
    }
}

fn heads(list: &mut Vec<Mapping>, sources: &[(String, Shape, Order)], output: String, shape: Shape) {
    list.push(Mapping::Heads {
        sources: sources.iter().map(|(name, shape, _)| Tensor::new(name, shape)).collect(),
        orders: sources.iter().map(|(.., order)| *order).collect(),
        output: Tensor::new(output, shape),
    });
}

fn delta_net(list: &mut Vec<Mapping>, hf: &str, gguf: &str, p: Profile) {
    // Rows of Q and K together, and of one value head.
    let (keys, head) = p.pick((4096, 128), (32, 8));
    let values = Order::Rows { from: 0, head };
    let each = Order::Rows { from: 0, head: 1 };
    let mixed = Order::Rows { from: keys, head };
    let qkv = p.shape(&[8192, 2048], &[64, 16]);
    let per_head = p.shape(&[32], &[4]);
    let mixer = p.shape(&[32, 2048], &[4, 16]);
    let hf = |name: &str| format!("{hf}.{name}");
    let gguf = |name: &str| format!("{gguf}.{name}");
    heads(list, &[
        (hf("in_proj_qkv.weight"), qkv, mixed),
        (hf("in_proj_z.weight"), p.shape(&[4096, 2048], &[32, 16]), values),
    ], gguf("attn_qkv_gate.weight"), p.shape(&[12288, 2048], &[96, 16]));
    heads(list, &[(hf("in_proj_b.weight"), mixer, each), (hf("in_proj_a.weight"), mixer, each)],
        gguf("ssm_beta_alpha.weight"), p.shape(&[64, 2048], &[8, 16]));
    heads(list, &[(hf("A_log"), per_head, each)], gguf("ssm_a"), per_head);
    heads(list, &[(hf("dt_bias"), per_head, each)], gguf("ssm_dt.bias"), per_head);
    heads(list, &[(hf("conv1d.weight"), p.shape(&[8192, 1, 4], &[64, 1, 4]), mixed)],
        gguf("ssm_conv1d.weight"), p.shape(&[8192, 4], &[64, 4]));
    let out = p.shape(&[2048, 4096], &[16, 32]);
    heads(list, &[(hf("out_proj.weight"), out, Order::Columns { head })], gguf("ssm_out.weight"), out);
}

fn ple(list: &mut Vec<Mapping>, hf: &str, gguf: &str, p: Profile) {
    let hf = format!("{hf}.ple");
    let gguf = format!("{gguf}.ple");
    list.push(Mapping::One {
        source: Tensor::new(format!("{hf}.conv1d.weight"), p.shape(&[8192, 1, 4], &[64, 1, 4])),
        output: Tensor::new(format!("{gguf}_conv1d.weight"), p.shape(&[8192, 4], &[64, 4])),
    });
    let ple: &[Entry] = &[
        ("key_proj", "key", p.shape(&[8192, 2048], &[64, 16])),
        ("value_proj", "value", p.shape(&[2048, 2048], &[16, 16])),
        ("norm_conv", "norm_conv", p.shape(&[8192], &[64])),
        ("norm_query", "norm_query", p.shape(&[8192], &[64])),
        ("norm_key", "norm_key", p.shape(&[8192], &[64])),
    ];
    for &(source, target, shape) in ple {
        one(list, &format!("{hf}.{source}.weight"), &format!("{gguf}_{target}.weight"), shape);
    }
    const CONTROLS: [(&str, Control, Shape); 3] = [
        ("layer_multipliers", Control::Multipliers, &[3]),
        ("ngram_heads_offsets", Control::Offsets, &[16]),
        ("ngram_heads_vocab_sizes", Control::Vocab, &[16]),
    ];
    for (suffix, control, shape) in CONTROLS {
        list.push(Mapping::Control {
            source: Tensor::new(format!("{hf}.ple_embedding.{suffix}"), shape),
            control,
        });
    }
    list.push(Mapping::Join {
        sources: (0..p.pick(TABLE_PARTS, 4)).map(|part| Tensor::new(
            format!("{hf}.ple_embedding.ngram_embedding.shard_{part}.weight"),
            p.shape(&[PART_ROWS, 128], &[640, 1]),
        )).collect(),
        axis: 0,
        output: Tensor::new("per_layer_token_embd.weight", p.shape(&[TABLE_PARTS * PART_ROWS, 128], &[2560, 1])),
    });
}

fn vision(p: Profile) -> Result<Vec<Mapping>> {
    let mut list = Vec::with_capacity(p.pick(333, 21));
    list.push(Mapping::Split {
        source: Tensor::new("model.visual.patch_embed.proj.weight", p.shape(&[1152, 3, 2, 16, 16], &[16, 3, 2, 16, 16])),
        axis: 2,
        outputs: [
            Tensor::new("v.patch_embd.weight", p.shape(&[1152, 3, 16, 16], &[16, 3, 16, 16])),
            Tensor::new("v.patch_embd.weight.1", p.shape(&[1152, 3, 16, 16], &[16, 3, 16, 16])),
        ],
    });
    let mut add = |name: String, shape: Shape| -> Result<()> {
        let output = hf_vit_name_to_gguf(&name)
            .ok_or_else(|| anyhow::anyhow!("unmapped Qwen4 vision tensor {name}"))?;
        list.push(Mapping::One { source: Tensor::new(name, shape), output: Tensor::new(output, shape) });
        Ok(())
    };
    let hidden = p.shape(&[1152], &[16]);
    add("model.visual.patch_embed.proj.bias".into(), hidden)?;
    add("model.visual.pos_embed.weight".into(), p.shape(&[2304, 1152], &[16, 16]))?;
    let merger: &[(&str, Shape, Shape)] = &[
        ("norm", hidden, hidden),
        ("linear_fc1", p.shape(&[4608, 4608], &[64, 64]), p.shape(&[4608], &[64])),
        ("linear_fc2", p.shape(&[2048, 4608], &[16, 64]), p.shape(&[2048], &[16])),
    ];
    let block: &[(&str, Shape, Shape)] = &[
        ("attn.qkv", p.shape(&[3456, 1152], &[48, 16]), p.shape(&[3456], &[48])),
        ("attn.proj", p.shape(&[1152, 1152], &[16, 16]), hidden),
        ("mlp.linear_fc1", p.shape(&[4304, 1152], &[32, 16]), p.shape(&[4304], &[32])),
        ("mlp.linear_fc2", p.shape(&[1152, 4304], &[16, 32]), hidden),
        ("norm1", hidden, hidden),
        ("norm2", hidden, hidden),
    ];
    for &(name, weight, bias) in merger {
        add(format!("model.visual.merger.{name}.weight"), weight)?;
        add(format!("model.visual.merger.{name}.bias"), bias)?;
    }
    for i in 0..p.pick(VISION_LAYERS, 1) {
        for &(name, weight, bias) in block {
            add(format!("model.visual.blocks.{i}.{name}.weight"), weight)?;
            add(format!("model.visual.blocks.{i}.{name}.bias"), bias)?;
        }
    }
    Ok(list)
}

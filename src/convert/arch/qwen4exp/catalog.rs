//! Source names and outermost-first shapes: Qwen/Qwen4-35B-A3B@c93e56b8
//! index + all 33 headers (ADR-069 B1). Wire names: qwen4exp at 3118aeab,
//! unmerged GR/GDN projections, packed gate/up experts. No payload transforms.

use std::collections::BTreeMap;

use anyhow::{ensure, Result};

use crate::input::config_parser::qwen4::{
    Layer, Plan, LAYERS, PART_ROWS, PLE_LAYER, TABLE_PARTS, VISION_LAYERS,
};
use crate::models::vit::convert::hf_vit_name_to_gguf;

type Shape = &'static [usize];

#[derive(Debug)]
pub(super) struct Tensor {
    pub name: String,
    pub shape: Shape,
}

impl Tensor {
    fn new(name: impl Into<String>, shape: Shape) -> Self {
        Self { name: name.into(), shape }
    }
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
    Control { source: Tensor, control: Control },
}

impl Mapping {
    pub fn sources(&self) -> &[Tensor] {
        match self {
            Self::Join { sources, .. } => sources,
            Self::One { source, .. } | Self::Split { source, .. } | Self::Control { source, .. } => {
                std::slice::from_ref(source)
            }
        }
    }

    pub fn outputs(&self) -> &[Tensor] {
        match self {
            Self::One { output, .. } | Self::Join { output, .. } => std::slice::from_ref(output),
            Self::Split { outputs, .. } => outputs,
            Self::Control { .. } => &[],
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
    pub text: Vec<Mapping>,
    pub vision: Vec<Mapping>,
}

impl Catalog {
    pub fn new(layers: &Plan) -> Result<Self> {
        let mut text = Vec::with_capacity(1005);
        one(&mut text, "lm_head.weight", "output.weight", &[248320, 2048]);
        one(&mut text, "model.language_model.embed_tokens.weight", "token_embd.weight", &[248320, 2048]);
        mixer(&mut text, "model.language_model", "output_hc");
        for (i, layer) in layers.iter().enumerate() {
            let source = if i == LAYERS {
                "mtp.layers.0".into()
            } else {
                format!("model.language_model.layers.{i}")
            };
            let block = format!("blk.{i}");
            decoder(&mut text, &source, &block, *layer);
            if i == PLE_LAYER {
                ple(&mut text, &source, &block);
            }
        }
        mixer(&mut text, "mtp", "blk.40.nextn.hc_head");
        one(&mut text, "mtp.pre_fc_norm_embedding.weight", "blk.40.nextn.enorm.weight", &[2048]);
        one(&mut text, "mtp.pre_fc_norm_hidden.weight", "blk.40.nextn.hnorm.weight", &[8192]);
        text.push(Mapping::Join {
            sources: vec![
                Tensor::new("mtp.fc_embedding.weight", &[2048, 2048]),
                Tensor::new("mtp.fc_hidden.weight", &[2048, 2048]),
            ],
            axis: 1,
            output: Tensor::new("blk.40.nextn.eh_proj.weight", &[2048, 4096]),
        });
        let catalog = Self { text, vision: vision()? };
        for mapping in catalog.text.iter().chain(&catalog.vision) {
            mapping.check_layout()?;
        }
        Ok(catalog)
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

fn mixer(list: &mut Vec<Mapping>, hf: &str, gguf: &str) {
    const MIXER: &[Entry] = &[
        ("hc_norm", "norm", &[8192]),
        ("input_mix_weight_down", "down", &[256, 8192]),
        ("input_mix_weight_up", "up", &[8192, 256]),
    ];
    for &(suffix, label, shape) in MIXER {
        one(list, &format!("{hf}.hyper_connection_mixer.{suffix}.weight"),
            &format!("{gguf}_{label}.weight"), shape);
    }
}

type Entry = (&'static str, &'static str, Shape);

fn decoder(list: &mut Vec<Mapping>, hf: &str, gguf: &str, kind: Layer) {
    const MOE: &[Entry] = &[
        ("mlp.gate.weight", "ffn_gate_inp.weight", &[256, 2048]),
        ("mlp.experts.down_proj", "ffn_down_exps.weight", &[256, 2048, 512]),
        ("mlp.experts.gate_up_proj", "ffn_gate_up_exps.weight", &[256, 1024, 2048]),
        ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", &[2048, 512]),
        ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", &[512, 2048]),
        ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", &[512, 2048]),
    ];
    const GDN: &[Entry] = &[
        ("linear_attn.A_log", "ssm_a", &[32]),
        ("linear_attn.dt_bias", "ssm_dt.bias", &[32]),
        ("linear_attn.in_proj_a.weight", "ssm_alpha.weight", &[32, 2048]),
        ("linear_attn.in_proj_b.weight", "ssm_beta.weight", &[32, 2048]),
        ("linear_attn.in_proj_qkv.weight", "attn_qkv.weight", &[8192, 2048]),
        ("linear_attn.in_proj_z.weight", "attn_gate.weight", &[4096, 2048]),
        ("linear_attn.norm.weight", "ssm_norm.weight", &[128]),
        ("linear_attn.out_proj.weight", "ssm_out.weight", &[2048, 4096]),
    ];
    const QSA: &[Entry] = &[
        ("self_attn.q_proj.weight", "attn_q.weight", &[8192, 2048]),
        ("self_attn.k_proj.weight", "attn_k.weight", &[512, 2048]),
        ("self_attn.v_proj.weight", "attn_v.weight", &[512, 2048]),
        ("self_attn.o_proj.weight", "attn_output.weight", &[2048, 4096]),
        ("self_attn.q_norm.weight", "attn_q_norm.weight", &[256]),
        ("self_attn.k_norm.weight", "attn_k_norm.weight", &[256]),
        ("self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight", &[128]),
        ("self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight", &[128]),
    ];
    const GR: &[Entry] = &[
        ("hc_norm", "norm", &[8192]),
        ("block_inject_weight", "inject", &[4, 8192]),
        ("input_mix_weight_down", "down", &[256, 8192]),
        ("input_mix_weight_up", "up", &[8192, 256]),
    ];
    for (branch, label) in [("attn", "attn"), ("mlp", "ffn")] {
        for &(source, target, shape) in GR {
            one(list, &format!("{hf}.{branch}_hyper_connection.{source}.weight"),
                &format!("{gguf}.hc_{label}_{target}.weight"), shape);
        }
    }
    list.push(Mapping::One {
        source: Tensor::new(format!("{hf}.mlp.shared_expert_gate.weight"), &[1, 2048]),
        output: Tensor::new(format!("{gguf}.ffn_gate_inp_shexp.weight"), &[2048]),
    });
    let attention = match kind {
        Layer::DeltaNet => {
            conv(list, &format!("{hf}.linear_attn"), &format!("{gguf}.ssm"));
            GDN
        }
        Layer::Qsa => {
            list.push(Mapping::Split {
                source: Tensor::new(format!("{hf}.self_attn.indexer.index_qk_proj.weight"), &[640, 2048]),
                axis: 0,
                outputs: [
                    Tensor::new(format!("{gguf}.indexer.q_proj.weight"), &[512, 2048]),
                    Tensor::new(format!("{gguf}.indexer.k_proj.weight"), &[128, 2048]),
                ],
            });
            QSA
        }
    };
    for &(source, target, shape) in MOE.iter().chain(attention) {
        one(list, &format!("{hf}.{source}"), &format!("{gguf}.{target}"), shape);
    }
}

fn conv(list: &mut Vec<Mapping>, hf: &str, gguf: &str) {
    list.push(Mapping::One {
        source: Tensor::new(format!("{hf}.conv1d.weight"), &[8192, 1, 4]),
        output: Tensor::new(format!("{gguf}_conv1d.weight"), &[8192, 4]),
    });
}

fn ple(list: &mut Vec<Mapping>, hf: &str, gguf: &str) {
    let hf = format!("{hf}.ple");
    let gguf = format!("{gguf}.ple");
    conv(list, &hf, &gguf);
    const PLE: &[Entry] = &[
        ("key_proj", "key", &[8192, 2048]),
        ("value_proj", "value", &[2048, 2048]),
        ("norm_conv", "norm_conv", &[8192]),
        ("norm_query", "norm_query", &[8192]),
        ("norm_key", "norm_key", &[8192]),
    ];
    for &(source, target, shape) in PLE {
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
        sources: (0..TABLE_PARTS).map(|part| Tensor::new(
            format!("{hf}.ple_embedding.ngram_embedding.shard_{part}.weight"),
            &[PART_ROWS, 128],
        )).collect(),
        axis: 0,
        output: Tensor::new("per_layer_token_embd.weight", &[TABLE_PARTS * PART_ROWS, 128]),
    });
}

fn vision() -> Result<Vec<Mapping>> {
    let mut list = Vec::with_capacity(333);
    list.push(Mapping::Split {
        source: Tensor::new("model.visual.patch_embed.proj.weight", &[1152, 3, 2, 16, 16]),
        axis: 2,
        outputs: [
            Tensor::new("v.patch_embd.weight", &[1152, 3, 16, 16]),
            Tensor::new("v.patch_embd.weight.1", &[1152, 3, 16, 16]),
        ],
    });
    let mut add = |name: String, shape: Shape| -> Result<()> {
        let output = hf_vit_name_to_gguf(&name)
            .ok_or_else(|| anyhow::anyhow!("unmapped Qwen4 vision tensor {name}"))?;
        list.push(Mapping::One { source: Tensor::new(name, shape), output: Tensor::new(output, shape) });
        Ok(())
    };
    add("model.visual.patch_embed.proj.bias".into(), &[1152])?;
    add("model.visual.pos_embed.weight".into(), &[2304, 1152])?;
    const MERGER: &[(&str, Shape, Shape)] = &[
        ("norm", &[1152], &[1152]),
        ("linear_fc1", &[4608, 4608], &[4608]),
        ("linear_fc2", &[2048, 4608], &[2048]),
    ];
    const BLOCK: &[(&str, Shape, Shape)] = &[
        ("attn.qkv", &[3456, 1152], &[3456]),
        ("attn.proj", &[1152, 1152], &[1152]),
        ("mlp.linear_fc1", &[4304, 1152], &[4304]),
        ("mlp.linear_fc2", &[1152, 4304], &[1152]),
        ("norm1", &[1152], &[1152]),
        ("norm2", &[1152], &[1152]),
    ];
    for &(name, weight, bias) in MERGER {
        add(format!("model.visual.merger.{name}.weight"), weight)?;
        add(format!("model.visual.merger.{name}.bias"), bias)?;
    }
    for i in 0..VISION_LAYERS {
        for &(name, weight, bias) in BLOCK {
            add(format!("model.visual.blocks.{i}.{name}.weight"), weight)?;
            add(format!("model.visual.blocks.{i}.{name}.bias"), bias)?;
        }
    }
    Ok(list)
}

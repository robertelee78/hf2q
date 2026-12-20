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

/// The proof checkpoint has its own pinned lock and profile. It shares
/// every mapping and transform, not admission to the production geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Profile {
    B1,
    B2,
    Q8,
    Q4,
}

impl Profile {
    pub fn pick<T>(self, full: T, proof: T) -> T {
        match self {
            Self::B1 | Self::Q8 | Self::Q4 => full,
            Self::B2 => proof,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::B1 => "qwen4exp-bf16",
            Self::B2 => "qwen4exp-b2-bf16",
            Self::Q8 => "qwen4exp-q8_0-ple-q8_0",
            Self::Q4 => "qwen4exp-q4_k_m-ple-q8_0",
        }
    }

    pub(crate) fn from_name(name: &str) -> Result<Self> {
        [Self::B1, Self::B2, Self::Q8, Self::Q4]
            .into_iter()
            .find(|p| p.name() == name)
            .ok_or_else(|| anyhow::anyhow!("unknown Qwen4 split profile: {name}"))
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

#[derive(Debug)]
pub(super) struct Tensor {
    pub name: String,
    pub shape: Shape,
}

impl Tensor {
    fn new(name: impl Into<String>, shape: Shape) -> Self {
        Self {
            name: name.into(),
            shape,
        }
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
    One {
        source: Tensor,
        output: Tensor,
    },
    Split {
        source: Tensor,
        axis: usize,
        outputs: [Tensor; 2],
    },
    Join {
        sources: Vec<Tensor>,
        axis: usize,
        output: Tensor,
    },
    Control {
        source: Tensor,
        control: Control,
    },
}

impl Mapping {
    pub fn sources(&self) -> &[Tensor] {
        match self {
            Self::Join { sources, .. } => sources,
            Self::One { source, .. }
            | Self::Split { source, .. }
            | Self::Control { source, .. } => std::slice::from_ref(source),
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
                ensure!(
                    source.shape.iter().product::<usize>()
                        == output.shape.iter().product::<usize>(),
                    "invalid reshape for {}",
                    source.name
                );
                return Ok(());
            }
            Self::Split {
                source,
                axis,
                outputs,
            } => (source, outputs.as_slice(), *axis),
            Self::Join {
                sources,
                axis,
                output,
            } => (output, sources.as_slice(), *axis),
            Self::Control { .. } => return Ok(()),
        };
        // Temporal patch slices drop their singleton axis. Other partitions
        // retain the original rank (indexer rows, PLE rows and MTP columns).
        let mut extent = 0;
        for part in parts {
            let squeezed = part.shape.len() + 1 == whole.shape.len();
            let next = if squeezed { axis } else { axis + 1 };
            ensure!(
                part.shape[..axis] == whole.shape[..axis]
                    && part.shape[next..] == whole.shape[axis + 1..],
                "wrong partition shape for {}",
                part.name
            );
            extent += if squeezed { 1 } else { part.shape[axis] };
        }
        ensure!(
            extent == whole.shape[axis],
            "incomplete partition for {}",
            whole.name
        );
        Ok(())
    }
}

pub(super) struct Catalog {
    pub profile: Profile,
    pub text: Vec<Mapping>,
    pub vision: Vec<Mapping>,
}

impl Catalog {
    pub fn new(layers: &Plan) -> Result<Self> {
        Self::for_profile(layers, Profile::B1)
    }

    pub fn for_profile(layers: &Plan, p: Profile) -> Result<Self> {
        let mut text = Vec::with_capacity(p.pick(1005, 140));
        let embedding = p.shape(&[248320, 2048], &[248320, 16]);
        one(&mut text, "lm_head.weight", "output.weight", embedding);
        one(
            &mut text,
            "model.language_model.embed_tokens.weight",
            "token_embd.weight",
            embedding,
        );
        mixer(&mut text, "model.language_model", "output_hc", p);
        for (i, layer) in layers[..p.layers()]
            .iter()
            .chain(&layers[LAYERS..])
            .enumerate()
        {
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
        one(
            &mut text,
            "mtp.pre_fc_norm_embedding.weight",
            &format!("{mtp}.enorm.weight"),
            p.shape(&[2048], &[16]),
        );
        one(
            &mut text,
            "mtp.pre_fc_norm_hidden.weight",
            &format!("{mtp}.hnorm.weight"),
            p.shape(&[8192], &[64]),
        );
        text.push(Mapping::Join {
            sources: vec![
                Tensor::new("mtp.fc_embedding.weight", p.shape(&[2048, 2048], &[16, 16])),
                Tensor::new("mtp.fc_hidden.weight", p.shape(&[2048, 2048], &[16, 16])),
            ],
            axis: 1,
            output: Tensor::new(
                format!("{mtp}.eh_proj.weight"),
                p.shape(&[2048, 4096], &[16, 32]),
            ),
        });
        let catalog = Self {
            profile: p,
            text,
            vision: vision(p)?,
        };
        for mapping in catalog.text.iter().chain(&catalog.vision) {
            mapping.check_layout()?;
        }
        Ok(catalog)
    }

    pub fn sources(&self) -> Result<BTreeMap<&str, (Shape, &'static str)>> {
        let mut sources = BTreeMap::new();
        for mapping in self.text.iter().chain(&self.vision) {
            let dtype = if matches!(mapping, Mapping::Control { .. }) {
                "I64"
            } else {
                "BF16"
            };
            for tensor in mapping.sources() {
                ensure!(
                    sources
                        .insert(tensor.name.as_str(), (tensor.shape, dtype))
                        .is_none(),
                    "duplicate source mapping {}",
                    tensor.name
                );
            }
        }
        Ok(sources)
    }
}

fn one(list: &mut Vec<Mapping>, hf: &str, gguf: &str, shape: Shape) {
    list.push(Mapping::One {
        source: Tensor::new(hf, shape),
        output: Tensor::new(gguf, shape),
    });
}

fn mixer(list: &mut Vec<Mapping>, hf: &str, gguf: &str, p: Profile) {
    let mixer: &[Entry] = &[
        ("hc_norm", "norm", p.shape(&[8192], &[64])),
        (
            "input_mix_weight_down",
            "down",
            p.shape(&[256, 8192], &[4, 64]),
        ),
        ("input_mix_weight_up", "up", p.shape(&[8192, 256], &[64, 4])),
    ];
    for &(suffix, label, shape) in mixer {
        one(
            list,
            &format!("{hf}.hyper_connection_mixer.{suffix}.weight"),
            &format!("{gguf}_{label}.weight"),
            shape,
        );
    }
}

type Entry = (&'static str, &'static str, Shape);

fn decoder(list: &mut Vec<Mapping>, hf: &str, gguf: &str, kind: Layer, p: Profile) {
    let moe: &[Entry] = &[
        (
            "mlp.gate.weight",
            "ffn_gate_inp.weight",
            p.shape(&[256, 2048], &[8, 16]),
        ),
        (
            "mlp.experts.down_proj",
            "ffn_down_exps.weight",
            p.shape(&[256, 2048, 512], &[8, 16, 12]),
        ),
        (
            "mlp.experts.gate_up_proj",
            "ffn_gate_up_exps.weight",
            p.shape(&[256, 1024, 2048], &[8, 24, 16]),
        ),
        (
            "mlp.shared_expert.down_proj.weight",
            "ffn_down_shexp.weight",
            p.shape(&[2048, 512], &[16, 12]),
        ),
        (
            "mlp.shared_expert.gate_proj.weight",
            "ffn_gate_shexp.weight",
            p.shape(&[512, 2048], &[12, 16]),
        ),
        (
            "mlp.shared_expert.up_proj.weight",
            "ffn_up_shexp.weight",
            p.shape(&[512, 2048], &[12, 16]),
        ),
    ];
    let gdn: &[Entry] = &[
        ("linear_attn.A_log", "ssm_a", p.shape(&[32], &[4])),
        ("linear_attn.dt_bias", "ssm_dt.bias", p.shape(&[32], &[4])),
        (
            "linear_attn.in_proj_a.weight",
            "ssm_alpha.weight",
            p.shape(&[32, 2048], &[4, 16]),
        ),
        (
            "linear_attn.in_proj_b.weight",
            "ssm_beta.weight",
            p.shape(&[32, 2048], &[4, 16]),
        ),
        (
            "linear_attn.in_proj_qkv.weight",
            "attn_qkv.weight",
            p.shape(&[8192, 2048], &[64, 16]),
        ),
        (
            "linear_attn.in_proj_z.weight",
            "attn_gate.weight",
            p.shape(&[4096, 2048], &[32, 16]),
        ),
        (
            "linear_attn.norm.weight",
            "ssm_norm.weight",
            p.shape(&[128], &[8]),
        ),
        (
            "linear_attn.out_proj.weight",
            "ssm_out.weight",
            p.shape(&[2048, 4096], &[16, 32]),
        ),
    ];
    let qsa: &[Entry] = &[
        (
            "self_attn.q_proj.weight",
            "attn_q.weight",
            p.shape(&[8192, 2048], &[256, 16]),
        ),
        (
            "self_attn.k_proj.weight",
            "attn_k.weight",
            p.shape(&[512, 2048], &[32, 16]),
        ),
        (
            "self_attn.v_proj.weight",
            "attn_v.weight",
            p.shape(&[512, 2048], &[32, 16]),
        ),
        (
            "self_attn.o_proj.weight",
            "attn_output.weight",
            p.shape(&[2048, 4096], &[16, 128]),
        ),
        (
            "self_attn.q_norm.weight",
            "attn_q_norm.weight",
            p.shape(&[256], &[32]),
        ),
        (
            "self_attn.k_norm.weight",
            "attn_k_norm.weight",
            p.shape(&[256], &[32]),
        ),
        (
            "self_attn.indexer.q_layernorm.weight",
            "indexer.q_norm.weight",
            p.shape(&[128], &[16]),
        ),
        (
            "self_attn.indexer.k_layernorm.weight",
            "indexer.k_norm.weight",
            p.shape(&[128], &[16]),
        ),
    ];
    let gr: &[Entry] = &[
        ("hc_norm", "norm", p.shape(&[8192], &[64])),
        (
            "block_inject_weight",
            "inject",
            p.shape(&[4, 8192], &[4, 64]),
        ),
        (
            "input_mix_weight_down",
            "down",
            p.shape(&[256, 8192], &[4, 64]),
        ),
        ("input_mix_weight_up", "up", p.shape(&[8192, 256], &[64, 4])),
    ];
    for (branch, label) in [("attn", "attn"), ("mlp", "ffn")] {
        for &(source, target, shape) in gr {
            one(
                list,
                &format!("{hf}.{branch}_hyper_connection.{source}.weight"),
                &format!("{gguf}.hc_{label}_{target}.weight"),
                shape,
            );
        }
    }
    list.push(Mapping::One {
        source: Tensor::new(
            format!("{hf}.mlp.shared_expert_gate.weight"),
            p.shape(&[1, 2048], &[1, 16]),
        ),
        output: Tensor::new(
            format!("{gguf}.ffn_gate_inp_shexp.weight"),
            p.shape(&[2048], &[16]),
        ),
    });
    let attention = match kind {
        Layer::DeltaNet => {
            conv(
                list,
                &format!("{hf}.linear_attn"),
                &format!("{gguf}.ssm"),
                p,
            );
            gdn
        }
        Layer::Qsa => {
            list.push(Mapping::Split {
                source: Tensor::new(
                    format!("{hf}.self_attn.indexer.index_qk_proj.weight"),
                    p.shape(&[640, 2048], &[80, 16]),
                ),
                axis: 0,
                outputs: [
                    Tensor::new(
                        format!("{gguf}.indexer.q_proj.weight"),
                        p.shape(&[512, 2048], &[64, 16]),
                    ),
                    Tensor::new(
                        format!("{gguf}.indexer.k_proj.weight"),
                        p.shape(&[128, 2048], &[16, 16]),
                    ),
                ],
            });
            qsa
        }
    };
    for &(source, target, shape) in moe.iter().chain(attention) {
        one(
            list,
            &format!("{hf}.{source}"),
            &format!("{gguf}.{target}"),
            shape,
        );
    }
}

fn conv(list: &mut Vec<Mapping>, hf: &str, gguf: &str, p: Profile) {
    list.push(Mapping::One {
        source: Tensor::new(
            format!("{hf}.conv1d.weight"),
            p.shape(&[8192, 1, 4], &[64, 1, 4]),
        ),
        output: Tensor::new(
            format!("{gguf}_conv1d.weight"),
            p.shape(&[8192, 4], &[64, 4]),
        ),
    });
}

fn ple(list: &mut Vec<Mapping>, hf: &str, gguf: &str, p: Profile) {
    let hf = format!("{hf}.ple");
    let gguf = format!("{gguf}.ple");
    conv(list, &hf, &gguf, p);
    let ple: &[Entry] = &[
        ("key_proj", "key", p.shape(&[8192, 2048], &[64, 16])),
        ("value_proj", "value", p.shape(&[2048, 2048], &[16, 16])),
        ("norm_conv", "norm_conv", p.shape(&[8192], &[64])),
        ("norm_query", "norm_query", p.shape(&[8192], &[64])),
        ("norm_key", "norm_key", p.shape(&[8192], &[64])),
    ];
    for &(source, target, shape) in ple {
        one(
            list,
            &format!("{hf}.{source}.weight"),
            &format!("{gguf}_{target}.weight"),
            shape,
        );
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
        sources: (0..p.pick(TABLE_PARTS, 4))
            .map(|part| {
                Tensor::new(
                    format!("{hf}.ple_embedding.ngram_embedding.shard_{part}.weight"),
                    p.shape(&[PART_ROWS, 128], &[640, 1]),
                )
            })
            .collect(),
        axis: 0,
        output: Tensor::new(
            "per_layer_token_embd.weight",
            p.shape(&[TABLE_PARTS * PART_ROWS, 128], &[2560, 1]),
        ),
    });
}

fn vision(p: Profile) -> Result<Vec<Mapping>> {
    let mut list = Vec::with_capacity(p.pick(333, 21));
    list.push(Mapping::Split {
        source: Tensor::new(
            "model.visual.patch_embed.proj.weight",
            p.shape(&[1152, 3, 2, 16, 16], &[16, 3, 2, 16, 16]),
        ),
        axis: 2,
        outputs: [
            Tensor::new(
                "v.patch_embd.weight",
                p.shape(&[1152, 3, 16, 16], &[16, 3, 16, 16]),
            ),
            Tensor::new(
                "v.patch_embd.weight.1",
                p.shape(&[1152, 3, 16, 16], &[16, 3, 16, 16]),
            ),
        ],
    });
    let mut add = |name: String, shape: Shape| -> Result<()> {
        let output = hf_vit_name_to_gguf(&name)
            .ok_or_else(|| anyhow::anyhow!("unmapped Qwen4 vision tensor {name}"))?;
        list.push(Mapping::One {
            source: Tensor::new(name, shape),
            output: Tensor::new(output, shape),
        });
        Ok(())
    };
    let hidden = p.shape(&[1152], &[16]);
    add("model.visual.patch_embed.proj.bias".into(), hidden)?;
    add(
        "model.visual.pos_embed.weight".into(),
        p.shape(&[2304, 1152], &[16, 16]),
    )?;
    let merger: &[(&str, Shape, Shape)] = &[
        ("norm", hidden, hidden),
        (
            "linear_fc1",
            p.shape(&[4608, 4608], &[64, 64]),
            p.shape(&[4608], &[64]),
        ),
        (
            "linear_fc2",
            p.shape(&[2048, 4608], &[16, 64]),
            p.shape(&[2048], &[16]),
        ),
    ];
    let block: &[(&str, Shape, Shape)] = &[
        (
            "attn.qkv",
            p.shape(&[3456, 1152], &[48, 16]),
            p.shape(&[3456], &[48]),
        ),
        ("attn.proj", p.shape(&[1152, 1152], &[16, 16]), hidden),
        (
            "mlp.linear_fc1",
            p.shape(&[4304, 1152], &[32, 16]),
            p.shape(&[4304], &[32]),
        ),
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

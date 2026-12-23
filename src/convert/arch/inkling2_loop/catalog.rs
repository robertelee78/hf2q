//! Physical tensor catalog transcribed from the two H headers, not inferred
//! from a model name, a generic quant_algo, or T's in-memory representation.

use std::collections::BTreeMap;

use crate::arch::entries::inkling2_loop::GLOBAL;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub(crate) enum Component {
    Text,
    Vision,
    Mtp,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize)]
pub(crate) enum Dtype {
    F32,
    BF16,
    #[serde(rename = "F8_E4M3")]
    E4m3,
    U8,
}

impl Dtype {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::BF16 => "BF16",
            Self::E4m3 => "F8_E4M3",
            Self::U8 => "U8",
        }
    }

    fn bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::BF16 => 2,
            Self::E4m3 | Self::U8 => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub(crate) enum Group {
    Float,
    Bfloat,
    Head,
    Nvfp4,
    Mxfp8,
    Companion,
}

/// The wire plan describes future output, never a tensor present in a C1
/// catalog GGUF. Block scales and W13 values undergo the same permutation.
#[derive(Debug, Serialize)]
pub(crate) enum Storage {
    Dense,
    Expert {
        wire: u32,
        gguf_shape: [u32; 3],
        split_gate_up: bool,
    },
    EmbeddedScale {
        split_gate_up: bool,
    },
}

#[derive(Debug, Serialize)]
pub(crate) struct Tensor {
    pub component: Component,
    pub group: Group,
    pub dtype: Dtype,
    pub shape: &'static [u32],
    pub destination: String,
    pub storage: Storage,
}

impl Tensor {
    pub(crate) fn byte_len(&self) -> u64 {
        // Only fixed catalog dimensions participate, never untrusted shapes.
        self.shape.iter().map(|&n| u64::from(n)).product::<u64>() * self.dtype.bytes()
    }
}

pub(crate) type Catalog = BTreeMap<String, Tensor>;

pub(crate) fn catalog() -> Catalog {
    let mut tensors = Catalog::new();
    let mut dense = |component, name: String, destination: String, group, shape| {
        let tensor = Tensor {
            component,
            group,
            dtype: if group == Group::Float {
                Dtype::F32
            } else {
                Dtype::BF16
            },
            shape,
            destination,
            storage: Storage::Dense,
        };
        assert!(tensors.insert(name, tensor).is_none());
    };
    use Component::{Mtp, Text, Vision};
    use Group::{Bfloat, Float, Head};
    for (name, target, group, shape) in [
        (
            "embed.weight",
            "token_embd.weight",
            Bfloat,
            &[201024, 2304][..],
        ),
        (
            "embed_norm.weight",
            "token_embd_norm.weight",
            Bfloat,
            &[2304],
        ),
        ("norm.weight", "output_norm.weight", Bfloat, &[2304]),
        ("unembed.weight", "output.weight", Head, &[201024, 2304]),
        (
            "attn_res.output_query",
            "output_depth_query",
            Float,
            &[2304],
        ),
        (
            "middle_cycle_cross_pass_queries",
            "loop_queries",
            Float,
            &[24, 2304],
        ),
        (
            "middle_cycle_cross_pass_kv_queries",
            "loop_kv_queries",
            Float,
            &[24, 2304],
        ),
    ] {
        dense(
            Text,
            format!("model.llm.{name}"),
            target.into(),
            group,
            shape,
        );
    }
    for l in 0..24 {
        let global = GLOBAL.contains(&l);
        if l != 0 {
            dense(
                Text,
                format!("model.llm.attn_res.attn_queries.{}", l - 1),
                format!("blk.{l}.attn_depth_query"),
                Float,
                if global { &[3, 2304] } else { &[2304] },
            );
        }
        dense(
            Text,
            format!("model.llm.attn_res.mlp_queries.{l}"),
            format!("blk.{l}.ffn_depth_query"),
            Float,
            &[2304],
        );
        let mut block = |name: &str, target: &str, group, shape| {
            dense(
                Text,
                format!("model.llm.layers.{l}.{name}"),
                format!("blk.{l}.{target}"),
                group,
                shape,
            );
        };
        for (name, target, shape) in [
            ("attn.wq_du.weight", "attn_q.weight", &[3072, 2304][..]),
            ("attn.wk_dv.weight", "attn_k.weight", &[1024, 2304]),
            ("attn.wv_dv.weight", "attn_v.weight", &[1024, 2304]),
            ("attn.wo_ud.weight", "attn_output.weight", &[2304, 3072]),
            ("attn.wr_du.weight", "attn_rel.weight", &[384, 2304]),
            ("attn.gate_attn.weight", "attn_gate.weight", &[3072, 2304]),
            (
                "attn.attn_sink_proj.weight",
                "attn_sink.weight",
                &[24, 2304],
            ),
            ("attn.q_l2_clip.scale", "attn_q_clip.scale", &[24, 128]),
            ("attn.rel_l2_clip.scale", "attn_rel_clip.scale", &[24, 16]),
            (
                "attn.rel_logits_proj.proj",
                "attn_rel_logits.weight",
                &[16, 1024],
            ),
            ("attn_sconv.weight", "attn_sconv.weight", &[2304, 1, 4]),
            ("mlp_sconv.weight", "ffn_sconv.weight", &[2304, 1, 4]),
            ("mlp_norm.weight", "ffn_norm.weight", &[2304]),
            ("mlp.gate.weight", "ffn_gate_inp.weight", &[128, 2304]),
        ] {
            block(name, target, Bfloat, shape);
        }
        block("mlp.gate.bias", "ffn_gate_inp.bias", Float, &[128]);
        if global {
            for p in ["q", "k", "v"] {
                let norm = format!("{p}_input_norm.weight");
                block(&norm, &norm, Bfloat, &[2304]);
            }
        } else {
            block("attn_norm.weight", "attn_norm.weight", Bfloat, &[2304]);
        }
        for p in ["k", "v"] {
            let mut conv = |suffix: &str, shape| {
                block(
                    &format!("attn.{p}_sconv.{suffix}"),
                    &format!("attn_{p}_sconv.{suffix}"),
                    Bfloat,
                    shape,
                );
            };
            if global {
                conv("static_w", &[4, 1024]);
                conv("weight_proj", &[32, 2304]);
            } else {
                conv("weight", &[1024, 1, 4]);
            }
        }
        if (6..18).contains(&l) {
            for p in ["attn", "k", "v", "mlp"] {
                for (gate, shape) in [
                    ("down", &[64, 4608][..]),
                    ("forget", &[2304, 64]),
                    ("gain", &[2304, 64]),
                ] {
                    block(
                        &format!("controllers.{p}.{gate}_weight"),
                        &format!("loop_{p}_{gate}.weight"),
                        Bfloat,
                        shape,
                    );
                }
            }
        }
    }
    for (name, target, shape) in [
        (
            "backbone.embeddings.class_embedding",
            "v.class_embd",
            &[1024][..],
        ),
        (
            "backbone.embeddings.cls_position_embedding",
            "v.cls_position_embd",
            &[1024],
        ),
        (
            "backbone.embeddings.patch_embedding.weight",
            "v.patch_embd.weight",
            &[1024, 1200],
        ),
        (
            "backbone.embeddings.position_embedding",
            "v.position_embd.weight",
            &[1024, 1024],
        ),
        ("backbone.ln_pre.bias", "v.pre_ln.bias", &[1024]),
        ("backbone.ln_pre.weight", "v.pre_ln.weight", &[1024]),
        ("proj_in.weight", "mm.0.weight", &[4096, 4096]),
        ("proj_out.weight", "mm.2.weight", &[2304, 4096]),
    ] {
        dense(
            Vision,
            format!("model.visual.{name}"),
            target.into(),
            Bfloat,
            shape,
        );
    }
    for l in 0..23 {
        let mut vision = |name: &str, target: &str, shape| {
            dense(
                Vision,
                format!("model.visual.backbone.layers.{l}.{name}"),
                format!("v.blk.{l}.{target}"),
                Bfloat,
                shape,
            );
        };
        for (name, target, weight, bias) in [
            ("ln_1", "ln1", &[1024][..], &[1024][..]),
            ("ln_2", "ln2", &[1024], &[1024]),
            ("mlp.c_fc", "ffn_up", &[4096, 1024], &[4096]),
            ("mlp.c_proj", "ffn_down", &[1024, 4096], &[1024]),
            ("self_attn.q_proj", "attn_q", &[1024, 1024], &[1024]),
            ("self_attn.k_proj", "attn_k", &[1024, 1024], &[1024]),
            ("self_attn.v_proj", "attn_v", &[1024, 1024], &[1024]),
            ("self_attn.out_proj", "attn_out", &[1024, 1024], &[1024]),
        ] {
            for (suffix, shape) in [("weight", weight), ("bias", bias)] {
                vision(
                    &format!("{name}.{suffix}"),
                    &format!("{target}.{suffix}"),
                    shape,
                );
            }
        }
        for n in [1, 2] {
            vision(&format!("ls_{n}.gamma"), &format!("ls{n}.gamma"), &[1024]);
        }
    }
    // H's independent DSpark/Markov file, not nextn or a DFlash2 adapter.
    for (name, shape) in [
        ("fuse_weight", &[4, 4][..]),
        ("mask_embed", &[2304]),
        ("norm.weight", &[2304]),
        ("markov_head.dflare_norm.weight", &[2304]),
        ("markov_head.hidden_out.bias", &[2304]),
        ("markov_head.hidden_out.weight", &[2304, 256]),
        ("markov_head.markov_w1.weight", &[201024, 256]),
        ("markov_head.rnn_proj.bias", &[768]),
        ("markov_head.rnn_proj.weight", &[768, 5120]),
    ] {
        dense(Mtp, name.into(), format!("mtp.{name}"), Bfloat, shape);
    }
    for l in 0..3 {
        for (name, shape) in [
            ("dflare_norm", &[2304][..]),
            ("input_layernorm", &[2304]),
            ("post_attention_layernorm", &[2304]),
            ("mlp.gate_proj", &[9216, 2304]),
            ("mlp.up_proj", &[9216, 2304]),
            ("mlp.down_proj", &[2304, 9216]),
            ("self_attn.q_norm", &[128]),
            ("self_attn.k_norm", &[128]),
            ("self_attn.k_norm_ctx", &[128]),
            ("self_attn.q_proj", &[3072, 2304]),
            ("self_attn.k_proj", &[1024, 2304]),
            ("self_attn.v_proj", &[1024, 2304]),
            ("self_attn.k_proj_ctx", &[1024, 2304]),
            ("self_attn.v_proj_ctx", &[1024, 2304]),
            ("self_attn.o_proj", &[2304, 3072]),
        ] {
            dense(
                Mtp,
                format!("layers.{l}.{name}.weight"),
                format!("mtp.blk.{l}.{name}.weight"),
                Bfloat,
                shape,
            );
        }
    }
    for l in 0..24 {
        for (source, target, split_gate_up) in [("w13", "gate_up", true), ("w2", "down", false)] {
            let name = format!("model.llm.layers.{l}.mlp.experts.{source}_weight");
            let base = format!("blk.{l}.ffn_{target}_exps");
            let mut add = |suffix: &str, dest: &str, group, dtype, shape, storage| {
                let tensor = Tensor {
                    component: Text,
                    group,
                    dtype,
                    shape,
                    destination: format!("{base}.{dest}"),
                    storage,
                };
                assert!(tensors.insert(format!("{name}{suffix}"), tensor).is_none());
            };
            let nv = l < 20;
            let weight: &'static [u32] = match (nv, split_gate_up) {
                (true, false) => &[128, 2304, 576],
                (false, true) => &[128, 2304, 2304],
                _ => &[128, 2304, 1152],
            };
            let scales: &'static [u32] = match (nv, split_gate_up) {
                (true, true) => &[128, 2304, 144],
                (false, false) => &[128, 2304, 36],
                _ => &[128, 2304, 72],
            };
            add(
                "",
                "weight",
                if nv { Group::Nvfp4 } else { Group::Mxfp8 },
                if nv { Dtype::U8 } else { Dtype::E4m3 },
                weight,
                Storage::Expert {
                    wire: if nv { 40 } else { 43 },
                    gguf_shape: [if split_gate_up { 2304 } else { 1152 }, 2304, 128],
                    split_gate_up,
                },
            );
            add(
                "_scale",
                "weight",
                Group::Companion,
                if nv { Dtype::E4m3 } else { Dtype::U8 },
                scales,
                Storage::EmbeddedScale { split_gate_up },
            );
            if nv {
                add(
                    "_amax",
                    "amax",
                    Group::Companion,
                    Dtype::F32,
                    &[128],
                    Storage::Dense,
                );
                add(
                    "_outer_scale_denominator",
                    "outer_scale_denominator",
                    Group::Companion,
                    Dtype::F32,
                    &[1],
                    Storage::Dense,
                );
            }
        }
    }
    tensors
}

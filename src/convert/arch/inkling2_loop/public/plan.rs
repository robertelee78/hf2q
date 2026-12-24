use super::*;
use crate::convert::arch::inkling2_loop::catalog::{Catalog, Component, Dtype, Group, Storage};

#[derive(Clone, Copy)]
pub(super) enum Transform {
    Identity,
    Transpose {
        rows: usize,
        cols: usize,
        reverse_rows: bool,
    },
    /// Pixel patches as RGB planes: the source keeps the three colours together.
    Patches,
}

#[derive(Clone, Copy)]
pub(super) enum Source<'a> {
    Dense {
        name: &'a str,
        dtype: Dtype,
        transform: Transform,
    },
    Queries {
        q: &'a str,
        kv: &'a str,
        first: usize,
    },
    Expert {
        name: &'a str,
        nv: bool,
        split: bool,
    },
    Outer {
        name: &'a str,
    },
    /// A tensor of the model itself in the drafter's file.
    Model {
        name: &'a str,
        dtype: Dtype,
    },
    /// One vector for each of the drafter's masked positions.
    Repeat {
        name: &'a str,
    },
    /// One row of layer weights, as shares that add up to one.
    Shares {
        name: &'a str,
        row: usize,
    },
    /// The model's output matrix times the drafter's projection to it.
    Head {
        output: &'a str,
        projection: &'a str,
    },
}

pub(super) struct Entry<'a> {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: GgmlType,
    pub source: Source<'a>,
}

impl Entry<'_> {
    pub fn bytes(&self) -> u64 {
        self.kind.row_size(self.dims[0] as usize) as u64 * self.dims[1..].iter().product::<u64>()
    }
}

pub(crate) fn public_tensor_name(name: &str) -> String {
    let mut name = name.to_owned();
    for (a, b) in [
        ("output_depth_query", "output_res_query.weight"),
        (".attn_depth_query", ".attn_res_query.weight"),
        (".ffn_depth_query", ".ffn_res_query.weight"),
        (".ffn_gate_inp.bias", ".exp_probs_b.bias"),
        (".attn_rel_logits.weight", ".attn_rel_bias.weight"),
        (".attn_q_clip.scale", ".attn_q_clip.weight"),
        (".attn_rel_clip.scale", ".attn_rel_clip.weight"),
        (".attn_sink.weight", ".attn_sink_proj.weight"),
        (".attn_sconv.weight", ".attn_post_conv.weight"),
        (".ffn_sconv.weight", ".ffn_post_conv.weight"),
        (".loop_attn_", ".loop_q_ctrl_"),
        (".loop_mlp_", ".loop_ffn_ctrl_"),
        (".loop_k_", ".loop_k_ctrl_"),
        (".loop_v_", ".loop_v_ctrl_"),
    ] {
        name = name.replace(a, b);
    }
    for p in ["q", "k", "v"] {
        name = name.replace(
            &format!(".{p}_input_norm.weight"),
            &format!(".attn_{p}_inp_norm.weight"),
        );
        name = name.replace(
            &format!(".attn_{p}_sconv.weight_proj"),
            &format!(".attn_{p}_conv_proj.weight"),
        );
        name = name.replace(
            &format!(".attn_{p}_sconv.static_w"),
            &format!(".attn_{p}_conv.weight"),
        );
        name = name.replace(
            &format!(".attn_{p}_sconv.weight"),
            &format!(".attn_{p}_conv.weight"),
        );
    }
    name
}

pub(super) fn plan(catalog: &Catalog, profile: Profile) -> Result<Vec<Entry<'_>>> {
    let mut entries = Vec::new();
    for (name, tensor) in catalog {
        if tensor.component != Component::Text || tensor.group == Group::Companion {
            continue;
        }
        if matches!(
            tensor.destination.as_str(),
            "loop_queries" | "loop_kv_queries"
        ) {
            continue;
        }
        match tensor.storage {
            Storage::Dense => {
                let destination = public_tensor_name(&tensor.destination);
                let mut shape = tensor
                    .shape
                    .iter()
                    .map(|&n| u64::from(n))
                    .collect::<Vec<_>>();
                let transform = match public_tensor_layout(&tensor.destination) {
                    PublicTensorLayout::GlobalTaps => {
                        shape = vec![1024, 4];
                        Transform::Transpose {
                            rows: 4,
                            cols: 1024,
                            reverse_rows: true,
                        }
                    }
                    PublicTensorLayout::RelativeBiasTranspose => {
                        shape = vec![1024, 16];
                        Transform::Transpose {
                            rows: 16,
                            cols: 1024,
                            reverse_rows: false,
                        }
                    }
                    PublicTensorLayout::LocalTaps => {
                        ensure!(
                            shape.len() == 3 && shape[1] == 1,
                            "unsupported public tap shape"
                        );
                        shape.remove(1);
                        Transform::Identity
                    }
                    PublicTensorLayout::Identity => Transform::Identity,
                };
                let quantizable = tensor.group != Group::Float
                    && tensor.shape.len() == 2
                    && tensor.shape[0] >= 32
                    && tensor.shape[1] % 32 == 0
                    && !tensor.destination.contains(".loop_")
                    && !tensor.destination.contains("_clip.")
                    && !tensor.destination.contains("_sconv.")
                    && !tensor.destination.contains("attn_rel_logits")
                    && !tensor.destination.ends_with(".ffn_gate_inp.weight");
                let dims = shape.into_iter().rev().collect::<Vec<_>>();
                entries.push(Entry {
                    name: destination,
                    // The output matrix is the most sensitive one.
                    kind: if tensor.destination == "output.weight" {
                        GgmlType::Q8_0
                    } else if quantizable {
                        profile.matrix(dims[0] as usize)
                    } else {
                        GgmlType::F32
                    },
                    dims,
                    source: Source::Dense {
                        name,
                        dtype: tensor.dtype,
                        transform,
                    },
                });
            }
            Storage::Expert {
                gguf_shape,
                split_gate_up,
                ..
            } => {
                let nv = tensor.group == Group::Nvfp4;
                let kind = if nv && profile != Profile::Q8 {
                    GgmlType::NVFP4
                } else {
                    profile.matrix(gguf_shape[0] as usize)
                };
                entries.push(Entry {
                    name: tensor.destination.clone(),
                    dims: gguf_shape.into_iter().map(u64::from).collect(),
                    kind,
                    source: Source::Expert {
                        name,
                        nv,
                        split: split_gate_up,
                    },
                });
                if kind == GgmlType::NVFP4 {
                    entries.push(Entry {
                        name: tensor.destination.replace(".weight", ".scale"),
                        dims: vec![128],
                        kind: GgmlType::F32,
                        source: Source::Outer { name },
                    });
                }
            }
            Storage::EmbeddedScale { .. } => anyhow::bail!("unbound scale {name}"),
        }
    }
    let q = catalog
        .iter()
        .find(|(_, t)| t.destination == "loop_queries")
        .context("missing loop queries")?
        .0
        .as_str();
    let kv = catalog
        .iter()
        .find(|(_, t)| t.destination == "loop_kv_queries")
        .context("missing loop KV queries")?
        .0
        .as_str();
    for first in 0..12 {
        entries.push(Entry {
            name: format!("blk.{}.loop_msg_query.weight", 6 + first),
            dims: vec![2304, 4],
            kind: GgmlType::F32,
            source: Source::Queries {
                q,
                kv,
                first: 2 * first,
            },
        });
    }
    check(&entries)?;
    Ok(entries)
}

/// The vision projector in the layout other engines read. Every value of the
/// source is kept: matrices as BF16, the rest as F32.
pub(super) fn projector(catalog: &Catalog) -> Result<Vec<Entry<'_>>> {
    let mut entries = Vec::new();
    for (name, tensor) in catalog.iter().filter(|(_, t)| t.component == Component::Vision) {
        let (destination, dims, kind, transform) = match tensor.destination.as_str() {
            "v.patch_embd.weight" => (
                tensor.destination.clone(),
                vec![20, 20, 3, 1024],
                GgmlType::F32,
                Transform::Patches,
            ),
            target => {
                let matrix = tensor.shape.len() == 2 && target != "v.position_embd.weight";
                (
                    match target {
                        "v.cls_position_embd" => "v.class_position_embd.weight".into(),
                        "mm.0.weight" => "mm.1.weight".into(),
                        _ => target.replace(".gamma", ".weight"),
                    },
                    tensor.shape.iter().rev().map(|&n| u64::from(n)).collect(),
                    if matrix { GgmlType::BF16 } else { GgmlType::F32 },
                    Transform::Identity,
                )
            }
        };
        entries.push(Entry {
            name: destination,
            dims,
            kind,
            source: Source::Dense {
                name,
                dtype: tensor.dtype,
                transform,
            },
        });
    }
    check(&entries)?;
    Ok(entries)
}

pub(super) fn check(entries: &[Entry<'_>]) -> Result<()> {
    let mut names = std::collections::HashSet::new();
    for entry in entries {
        ensure!(
            names.insert(&entry.name),
            "duplicate public tensor {}",
            entry.name
        );
        ensure!(
            entry.dims[0] as usize % entry.kind.block_size() == 0,
            "unaligned public row {}",
            entry.name
        );
    }
    Ok(())
}

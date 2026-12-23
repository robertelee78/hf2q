//! ADR-069 V1. The Qwen4 projector as any publisher writes it. The CLIP
//! merger name alone does not identify the family: the geometry does.

use std::path::Path;

use anyhow::{ensure, Result};
use mlx_native::gguf::{GgufFile, MetadataValue as V};

use crate::inference::models::qwen4exp::files::Gguf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Official,
    B2,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dimensions {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub side: usize,
    pub projected: usize,
}

impl Profile {
    pub(crate) fn dimensions(self) -> Dimensions {
        match self {
            Self::Official => Dimensions {
                depth: 27,
                hidden: 1152,
                heads: 16,
                intermediate: 4304,
                side: 48,
                projected: 2048,
            },
            Self::B2 => Dimensions {
                depth: 1,
                hidden: 16,
                heads: 2,
                intermediate: 32,
                side: 4,
                projected: 16,
            },
        }
    }
}

/// Keeps its open descriptors; never reopen the projector by name after
/// checking a different file.
pub struct Projector {
    file: Gguf,
    identity: [u8; 32],
    pub(crate) profile: Profile,
}

impl Projector {
    pub(crate) fn file(&self) -> &GgufFile {
        &self.file
    }

    pub(crate) fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn open(path: &Path) -> Result<Self> {
        let file = Gguf::open(path)?;
        ensure!(
            file.metadata_string("general.architecture") == Some("clip")
                && file.metadata_string("clip.projector_type") == Some("qwen3vl_merger"),
            "not a Qwen4 projector"
        );
        let field = |key: &str| file.integer(&format!("clip.vision.{key}"));
        let profile = if cfg!(test) && field("embedding_length") == Some(16) {
            Profile::B2
        } else {
            Profile::Official
        };
        let d = profile.dimensions();
        for (key, value) in [
            ("spatial_merge_size", 2),
            ("patch_size", 16),
            ("image_size", d.side * 16),
            ("embedding_length", d.hidden),
            ("attention.head_count", d.heads),
            ("feed_forward_length", d.intermediate),
            ("block_count", d.depth),
            ("projection_dim", d.projected),
        ] {
            if let Some(got) = field(key) {
                ensure!(
                    got == value as u64,
                    "not the projector of a Qwen4-35B-A3B model: {key} is {got}, expected {value}"
                );
            }
        }
        if let Some(V::Array(taps)) = file.metadata("clip.vision.is_deepstack_layers") {
            ensure!(
                taps.iter().all(|v| matches!(v, V::Bool(false))),
                "not a Qwen4 projector: it feeds intermediate layers to the text model"
            );
        }
        let h = d.hidden;
        let mut tensors = vec![
            ("v.patch_embd.weight".into(), h * 3 * 256),
            ("v.patch_embd.weight.1".into(), h * 3 * 256),
            ("v.patch_embd.bias".into(), h),
            ("v.position_embd.weight".into(), d.side * d.side * h),
            ("v.post_ln.weight".into(), h),
            ("v.post_ln.bias".into(), h),
        ];
        let mut linear = |name: String, input: usize, output: usize| {
            tensors.push((format!("{name}.weight"), input * output));
            tensors.push((format!("{name}.bias"), output));
        };
        linear("mm.0".into(), 4 * h, 4 * h);
        linear("mm.2".into(), 4 * h, d.projected);
        for i in 0..d.depth {
            for (name, input, output) in [
                ("ln1", 1, h),
                ("attn_qkv", h, 3 * h),
                ("attn_out", h, h),
                ("ln2", 1, h),
                ("ffn_up", h, d.intermediate),
                ("ffn_down", d.intermediate, h),
            ] {
                linear(format!("v.blk.{i}.{name}"), input, output);
            }
        }
        for (name, elements) in tensors {
            let found = file.tensor_info(&name).map(|t| t.shape.iter().product());
            ensure!(
                found == Some(elements),
                "the projector's {name} is missing or has the wrong size"
            );
        }
        Ok(Self {
            identity: file.weights_identity()?,
            file,
            profile,
        })
    }
}

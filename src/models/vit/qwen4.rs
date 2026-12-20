//! ADR-069 V1. Only the verified C1/C2 pair can enter the visual graph.
//! The CLIP merger wire name alone does not identify the family or processor.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use mlx_native::gguf::{GgufFile, MetadataValue as V};

use crate::convert::arch::qwen4exp::VerifiedSet;
use crate::core::provenance::KEY_SOURCE_SHA256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Official,
    B2,
    Q8,
    Q4,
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
            Self::Official | Self::Q8 | Self::Q4 => Dimensions {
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

    pub fn name(self) -> &'static str {
        use crate::convert::arch::qwen4exp::Profile as Storage;
        match self {
            Self::Official => Storage::B1.name(),
            Self::B2 => Storage::B2.name(),
            Self::Q8 => Storage::Q8.name(),
            Self::Q4 => Storage::Q4.name(),
        }
    }
}

fn string<'a>(file: &'a GgufFile, key: &str) -> Result<&'a str> {
    match file.metadata(key) {
        Some(V::String(s)) if !s.is_empty() => Ok(s),
        _ => bail!("missing or malformed Qwen4 metadata {key}"),
    }
}

use std::sync::Arc;

/// C2/C3 own the complete member inventory, digest, exact metadata,
/// catalog, shape and extent checks. Keep its open descriptors, never reopen
/// the projector by name after checking a different file.
pub struct Pair {
    set: Arc<VerifiedSet>,
    pub(crate) profile: Profile,
}

impl Pair {
    pub(crate) fn projector(&self) -> &GgufFile {
        self.set.projector().expect("validated Qwen4 pair")
    }

    pub fn open(manifest: &Path, expected: Profile) -> Result<Self> {
        Self::from_verified(Arc::new(VerifiedSet::open(manifest)?), expected)
    }

    pub(crate) fn from_verified(set: Arc<VerifiedSet>, expected: Profile) -> Result<Self> {
        let text = set.text();
        let projector = set.projector().context("missing Qwen4 paired projector")?;
        let dims = expected.dimensions();
        for file in [text, projector] {
            ensure!(
                string(file, "hf2q.qwen4.profile")? == expected.name(),
                "wrong Qwen4 pair profile: expected {}",
                expected.name()
            );
        }
        ensure!(
            string(text, KEY_SOURCE_SHA256)? == string(projector, KEY_SOURCE_SHA256)?,
            "Qwen4 projector checkpoint mismatch"
        );
        ensure!(
            string(projector, "hf2q.qwen4.activation")? == "gelu_pytorch_tanh"
                && string(projector, "hf2q.qwen4.projector_precision")? == "BF16",
            "unsupported Qwen4 activation or projector precision"
        );
        for (field, value) in [
            ("hf2q.qwen4.temporal_patch_size", 2),
            ("clip.vision.spatial_merge_size", 2),
            ("clip.vision.patch_size", 16),
            ("clip.vision.image_size", dims.side * 16),
            ("clip.vision.embedding_length", dims.hidden),
            ("clip.vision.attention.head_count", dims.heads),
            ("clip.vision.feed_forward_length", dims.intermediate),
            ("clip.vision.block_count", dims.depth),
            ("clip.vision.projection_dim", dims.projected),
        ] {
            ensure!(
                matches!(projector.metadata(field), Some(V::Uint32(v)) if *v as usize == value),
                "Qwen4 vision {field} must be {value}"
            );
        }
        ensure!(
            matches!(text.metadata("qwen4exp.embedding_length"), Some(V::Uint32(v)) if *v as usize == dims.projected),
            "Qwen4 text/projector width mismatch"
        );
        ensure!(
            matches!(projector.metadata("clip.vision.is_deepstack_layers"), Some(V::Array(taps)) if taps.len() == dims.depth && taps.iter().all(|v| matches!(v, V::Bool(false)))),
            "Qwen4 requires an explicit empty DeepStack plan"
        );
        ensure!(
            projector.tensor_count() == 10 + 12 * dims.depth,
            "wrong Qwen4 projector catalog"
        );
        Ok(Self {
            set,
            profile: expected,
        })
    }
}

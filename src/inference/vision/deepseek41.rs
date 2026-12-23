//! DeepSeek-V4.1 vision catalog, bounded RGB preprocessing and encoder.
//! Generic projector dispatch and multimodal serving are separately qualified.
//!
//! Authority: official 08c8657f02291e11b6f6b63e0e16014f8e748518
//! inference/vision.py and image_processor.py; peer 74bca3950054eed1795f525cb9cf06bfe796492d
//! conversion/deepseek41.py and tools/mtmd/models/deepseek4v.cpp.
//! The frozen fixtures record bounded real-header provenance, not payload integrity.

use anyhow::{bail, ensure, Result};
use mlx_native::gguf::{GgufFile, MetadataValue};
use mlx_native::GgmlType;

use super::mmproj::{MmprojConfig, ProjectorType};

mod encoder;
mod pixels;

pub use encoder::VisionEncoder;
pub use pixels::{prepare, PreparedImage};

pub const PROJECTOR: &str = "deepseek41v";
/// The same projector as another converter labels it.
const PROJECTOR_ALIAS: &str = "deepseek41";
pub const TEXT_ARCHITECTURE: &str = "deepseek41";
pub const ROPE_THETA: f32 = 10000.0;
pub const MAX_IMAGE_TOKENS: u32 = 1024;
pub const DOWNSAMPLE_RATIO: u32 = 3;
pub const TENSOR_COUNT: usize = 298;

fn exact_u32(gguf: &GgufFile, key: &str, expected: u32) -> Result<()> {
    ensure!(
        matches!(gguf.metadata(key), Some(MetadataValue::Uint32(v)) if *v == expected),
        "deepseek41v: {key} must be UINT32 {expected}"
    );
    Ok(())
}

/// Whether a file declares this family's projector, under either label.
pub(crate) fn is_projector(gguf: &GgufFile) -> bool {
    matches!(gguf.metadata_string("clip.projector_type"), Some(PROJECTOR | PROJECTOR_ALIAS))
}

/// Parse the pinned family geometry. Dynamic image dimensions are NOT constrained
/// to image_size: that metadata is the peer's warmup/compatibility size only.
pub(super) fn parse_config(gguf: &GgufFile) -> Result<MmprojConfig> {
    ensure!(
        gguf.metadata_string("general.architecture") == Some("clip"),
        "deepseek41v: general.architecture must be clip"
    );
    ensure!(
        is_projector(gguf),
        "deepseek41v: clip.projector_type must be deepseek41v"
    );
    ensure!(
        gguf.metadata_string("general.type") == Some("mmproj"),
        "deepseek41v: general.type must be mmproj"
    );
    for key in ["clip.has_vision_encoder", "clip.use_silu"] {
        ensure!(
            matches!(gguf.metadata(key), Some(MetadataValue::Bool(true))),
            "deepseek41v: {key} must be BOOL true"
        );
    }
    for (key, value) in [
        ("clip.vision.patch_size", 14),
        ("clip.vision.embedding_length", 1024),
        ("clip.vision.feed_forward_length", 2816),
        ("clip.vision.block_count", 32),
        ("clip.vision.attention.head_count", 16),
        ("clip.vision.projection_dim", 5120),
        ("clip.vision.projector.scale_factor", DOWNSAMPLE_RATIO),
        ("clip.vision.image_min_pixels", 295936),
    ] {
        exact_u32(gguf, key, value)?;
    }
    ensure!(
        matches!(gguf.metadata("clip.vision.attention.layer_norm_epsilon"),
        Some(MetadataValue::Float32(v)) if v.is_finite() && *v == 1e-6),
        "deepseek41v: layer_norm_epsilon must be finite FLOAT32 1e-6"
    );
    for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
        let Some(MetadataValue::Array(values)) = gguf.metadata(key) else {
            bail!("deepseek41v: {key} must be FLOAT32[3]");
        };
        ensure!(
            values.len() == 3
                && values
                    .iter()
                    .all(|v| matches!(v, MetadataValue::Float32(x) if x.is_finite() && *x == 0.5)),
            "deepseek41v: {key} must contain exactly three finite FLOAT32 0.5 values"
        );
    }
    // These keys describe other families or change the pinned resize/RoPE
    // contract. Never silently accept an override the future graph won't use.
    for key in [
        "clip.vision.is_deepstack_layers",
        "clip.vision.spatial_merge_size",
        "clip.vision.image_max_pixels",
        "clip.vision.rope.freq_base",
    ] {
        ensure!(
            gguf.metadata(key).is_none(),
            "deepseek41v: unexpected metadata {key}"
        );
    }
    Ok(MmprojConfig {
        image_size: 672,
        patch_size: 14,
        num_patches_side: 48,
        hidden_size: 1024,
        intermediate_size: 2816,
        num_attention_heads: 16,
        num_hidden_layers: 32,
        layer_norm_eps: 1e-6,
        projector: ProjectorType::Deepseek41v,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
        image_min_pixels: Some(295936),
        image_max_pixels: None,
        spatial_merge_size: Some(DOWNSAMPLE_RATIO),
        projection_dim: Some(5120),
        deepstack_indexes: None,
    })
}

/// Exact GGUF catalog entry. Shapes are logical outermost-first, just like
/// mlx-native's TensorInfo (the wire order is reversed once by its parser).
#[derive(Debug)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: GgmlType,
}

/// One catalog for conversion/validation/loading consumers. BF16's patch stem
/// is deliberately F32 in the pinned artifact; F16's is F16. Biases, RMSNorm
/// scales and the three sentinel embeddings are F32 in both variants.
pub fn tensor_catalog(dense_type: GgmlType) -> Result<Vec<TensorSpec>> {
    ensure!(
        matches!(dense_type, GgmlType::BF16 | GgmlType::F16),
        "deepseek41v: dense weights must be native BF16 or F16"
    );
    let mut specs = Vec::with_capacity(TENSOR_COUNT);
    let mut add = |name: String, shape: Vec<usize>, dtype| {
        specs.push(TensorSpec { name, shape, dtype });
    };
    for (name, shape, dtype) in [
        ("mm.1.weight", vec![5120, 9216], dense_type),
        ("mm.1.bias", vec![5120], GgmlType::F32),
        ("mm.2.weight", vec![5120, 5120], dense_type),
        ("mm.2.bias", vec![5120], GgmlType::F32),
        (
            "v.patch_embd.weight",
            vec![1024, 3, 14, 14],
            if dense_type == GgmlType::F16 {
                GgmlType::F16
            } else {
                GgmlType::F32
            },
        ),
        ("v.patch_embd.bias", vec![1024], GgmlType::F32),
        ("v.post_ln.weight", vec![1024], GgmlType::F32),
        ("v.token_embd.img_start", vec![5120], GgmlType::F32),
        ("v.token_embd.img_end", vec![5120], GgmlType::F32),
        ("v.image_newline", vec![5120], GgmlType::F32),
    ] {
        add(name.into(), shape, dtype);
    }
    for layer in 0..32 {
        for (suffix, shape, dtype) in [
            ("attn_qkv.weight", vec![3072, 1024], dense_type),
            ("attn_qkv.bias", vec![3072], GgmlType::F32),
            ("attn_out.weight", vec![1024, 1024], dense_type),
            ("attn_out.bias", vec![1024], GgmlType::F32),
            ("ffn_gate.weight", vec![2816, 1024], dense_type),
            ("ffn_up.weight", vec![2816, 1024], dense_type),
            ("ffn_down.weight", vec![1024, 2816], dense_type),
            ("ln1.weight", vec![1024], GgmlType::F32),
            ("ln2.weight", vec![1024], GgmlType::F32),
        ] {
            add(format!("v.blk.{layer}.{suffix}"), shape, dtype);
        }
    }
    Ok(specs)
}

/// Storage the encoder can run: matrices as stored or expanded, and vectors
/// (biases, norm scales, sentinels, the patch stem) in any float type.
fn runnable(spec: &TensorSpec, stored: GgmlType) -> bool {
    let float = matches!(stored, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32);
    float || (stored == GgmlType::Q8_0 && spec.shape.len() == 2)
}

/// Matrices in a float type and F32 vectors are used straight from the file.
pub(crate) fn mapped_as_stored(gguf: &GgufFile, name: &str) -> Result<bool> {
    let info = gguf.tensor_info(name)
        .ok_or_else(|| anyhow::anyhow!("deepseek41v: missing {name}"))?;
    Ok(match info.ggml_type {
        GgmlType::F32 => true,
        GgmlType::BF16 | GgmlType::F16 => info.shape.len() > 1,
        _ => false,
    })
}

/// Catalog/config proof only; does not claim a graph, preprocessing or serving.
/// Retaining the parsed file binds the proof to the loader's actual input.
pub struct ValidatedProjector<'a> {
    gguf: &'a GgufFile,
    config: MmprojConfig,
    dense_type: GgmlType,
}

impl<'a> ValidatedProjector<'a> {
    pub fn new(gguf: &'a GgufFile) -> Result<Self> {
        let config = parse_config(gguf)?;
        let dense_type = gguf
            .tensor_info("mm.1.weight")
            .ok_or_else(|| anyhow::anyhow!("deepseek41v: missing mm.1.weight"))?
            .ggml_type;
        let specs = tensor_catalog(GgmlType::BF16)?;
        ensure!(
            gguf.tensor_count() == specs.len(),
            "deepseek41v: expected exactly {} tensors, got {} (missing or extra-family tensors)",
            specs.len(),
            gguf.tensor_count()
        );
        for spec in specs {
            let tensor = gguf
                .tensor_info(&spec.name)
                .ok_or_else(|| anyhow::anyhow!("deepseek41v: missing {}", spec.name))?;
            ensure!(
                tensor.shape == spec.shape && runnable(&spec, tensor.ggml_type),
                "deepseek41v: {} expected {:?} stored as BF16, F16, F32 or (matrices) Q8_0, got {:?} {:?}",
                spec.name,
                spec.shape,
                tensor.shape,
                tensor.ggml_type
            );
        }
        Ok(Self {
            gguf,
            config,
            dense_type,
        })
    }

    pub fn config(&self) -> &MmprojConfig {
        &self.config
    }
    pub fn dense_type(&self) -> GgmlType {
        self.dense_type
    }
    pub fn gguf(&self) -> &'a GgufFile {
        self.gguf
    }

    /// Explicit architecture identity AND projected geometry, not hidden-size
    /// equality as family admission. Transaction/digest binding remains owned
    /// by core::paired_artifact; this does not introduce another resolver.
    pub fn validate_text(&self, text: &GgufFile) -> Result<()> {
        ensure!(
            text.metadata_string("general.architecture") == Some(TEXT_ARCHITECTURE),
            "deepseek41v requires exact deepseek41 text architecture"
        );
        exact_u32(text, "deepseek41.embedding_length", 5120)?;
        if let Some(embedding) = text.tensor_info("token_embd.weight") {
            ensure!(
                embedding.shape.len() == 2 && embedding.shape[1] == 5120,
                "deepseek41v: text token_embd.weight disagrees with projected dimension 5120"
            );
        }
        Ok(())
    }
}

/// Shared pair-consumer hook. Legacy pairs retain their existing contracts.
pub fn validate_text_pair(text: &GgufFile, projector: &GgufFile) -> Result<()> {
    if is_projector(projector) {
        ValidatedProjector::new(projector)?.validate_text(text)?;
    }
    Ok(())
}

/// Pre-allocation boundary used by every DeepSeek weight-loading entry point.
pub(super) fn validate_load(gguf: &GgufFile, config: &MmprojConfig) -> Result<()> {
    if config.projector == ProjectorType::Deepseek41v
        || is_projector(gguf)
    {
        let validated = ValidatedProjector::new(gguf)?;
        ensure!(
            validated.config() == config,
            "deepseek41v: caller config does not match the loaded projector"
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "deepseek41_tests.rs"]
mod tests;

//! peer3118aeab Inkling2VisionModel mapping, separate from the C2 directory.
use super::storage::{decoded, PublicResources, StoredMatrix};
use super::*;
use std::collections::BTreeMap;

struct Inventory {
    constants: BTreeMap<String, Vec<usize>>,
    matrices: BTreeMap<String, (usize, usize)>,
}

fn inventory(file: &GgufFile) -> Result<Inventory> {
    ensure!(
        file.metadata_string("general.architecture") == Some("clip"),
        "Inkling projector architecture is not clip"
    );
    ensure!(
        file.metadata_string("clip.projector_type")
            .or_else(|| file.metadata_string("clip.vision.projector_type"))
            == Some("inkling2v"),
        "projector is not an Inkling2 vision tower"
    );
    for (key, expected) in [
        ("clip.vision.patch_size", 20),
        ("clip.vision.embedding_length", 1024),
        ("clip.vision.feed_forward_length", 4096),
        ("clip.vision.block_count", 23),
        ("clip.vision.attention.head_count", 16),
        ("clip.vision.spatial_merge_size", 2),
    ] {
        ensure!(
            file.metadata_u32(key) == Some(expected),
            "{key}: expected {expected}"
        );
    }
    ensure!(
        file.metadata_f32("clip.vision.attention.layer_norm_epsilon") == Some(1e-5),
        "Inkling vision layer norm epsilon must be 1e-5"
    );
    for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
        let Some(mlx_native::gguf::MetadataValue::Array(values)) = file.metadata(key) else {
            anyhow::bail!("missing {key}")
        };
        ensure!(
            values.len() == 3
                && values
                    .iter()
                    .all(|v| matches!(v, mlx_native::gguf::MetadataValue::Float32(x) if *x == 0.5)),
            "{key}: this tower requires RGB normalization by 0.5"
        );
    }
    let mut constants = BTreeMap::new();
    for (name, shape) in [
        ("v.class_embd", vec![1024]),
        ("v.class_position_embd.weight", vec![1024]),
        ("v.position_embd.weight", vec![1024, 1024]),
        ("v.patch_embd.weight", vec![1024, 3, 20, 20]),
        ("v.pre_ln.weight", vec![1024]),
        ("v.pre_ln.bias", vec![1024]),
    ] {
        constants.insert(name.into(), shape);
    }
    let mut matrices = BTreeMap::new();
    matrices.insert("mm.1.weight".into(), (4096, 4096));
    matrices.insert("mm.2.weight".into(), (2304, 4096));
    for i in 0..23 {
        for key in [
            "ln1.weight",
            "ln1.bias",
            "ln2.weight",
            "ln2.bias",
            "ls1.weight",
            "ls2.weight",
        ] {
            constants.insert(format!("v.blk.{i}.{key}"), vec![1024]);
        }
        for (key, rows, columns) in [
            ("attn_q", 1024, 1024),
            ("attn_k", 1024, 1024),
            ("attn_v", 1024, 1024),
            ("attn_out", 1024, 1024),
            ("ffn_up", 4096, 1024),
            ("ffn_down", 1024, 4096),
        ] {
            matrices.insert(format!("v.blk.{i}.{key}.weight"), (rows, columns));
            constants.insert(format!("v.blk.{i}.{key}.bias"), vec![rows]);
        }
    }
    for (key, rows) in [("mm.1.bias", 4096), ("mm.2.bias", 2304)] {
        if file.tensor_info(key).is_some() {
            constants.insert(key.into(), vec![rows]);
        }
    }
    ensure!(
        file.tensor_count() == constants.len() + matrices.len(),
        "unclaimed or incomplete public Inkling vision tensor directory"
    );
    for (name, shape) in &constants {
        let info = file
            .tensor_info(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            info.shape == *shape,
            "{name}: expected {shape:?}, got {:?}",
            info.shape
        );
    }
    for (name, &(rows, columns)) in &matrices {
        StoredMatrix::inspect(file, name, rows, columns)?;
    }
    Ok(Inventory {
        constants,
        matrices,
    })
}

impl Tower {
    /// Inspect the real tensor directory before creating a device or placing weights.
    /// The caller adds file-map/page rounding and allocator/driver safety reserves.
    pub fn public_resources(file: &GgufFile, tokens: usize) -> Result<PublicResources> {
        ensure!(
            tokens <= 1 << 20,
            "Inkling vision image token capacity exceeds 1M"
        );
        let inv = inventory(file)?;
        let mut resources = PublicResources::default();
        for (name, &(rows, columns)) in &inv.matrices {
            let bytes = StoredMatrix::inspect(file, name, rows, columns)?;
            resources.resident_bytes += bytes;
            resources.largest_buffer = resources.largest_buffer.max(bytes);
        }
        for (name, shape) in &inv.constants {
            let bytes = if name == "v.patch_embd.weight" {
                4 * OFFICIAL.width * image::STRIDE
            } else {
                4 * shape.iter().product::<usize>()
            };
            resources.resident_bytes += bytes;
            resources.largest_buffer = resources.largest_buffer.max(bytes);
        }
        // Class position is merged into the class vector, not kept twice.
        resources.resident_bytes -= 4 * OFFICIAL.width;
        let patch_staging = 2 * 4 * OFFICIAL.width * image::CHANNELS;
        resources.scratch_bytes = OFFICIAL
            .execution_bytes(tokens, 1 + 4 * tokens)
            .max(patch_staging);
        resources.largest_buffer = resources.largest_buffer.max(image::largest_buffer(tokens));
        Ok(resources)
    }

    /// Standard separate mmproj artifact. Identity is supplied by the already
    /// admitted text owner; no filename, source hash, receipt or C2 bundle gate.
    pub fn from_public(file: &GgufFile, target_identity: &str) -> Result<Self> {
        Self::public_resources(file, 0)?;
        let ctx = Compute::new()?;
        let mut rounded = 0;
        let w = OFFICIAL.width;
        let source = decoded(&file, "v.patch_embd.weight", &[w, 3, 20, 20], &mut rounded)?;
        let mut patch = vec![0.; source.len()];
        for (dst, src) in patch
            .chunks_exact_mut(image::CHANNELS)
            .zip(source.chunks_exact(image::CHANNELS))
        {
            // Converter: [out,H,W,C] -> [out,C,H,W]. Restore the HWC input axis.
            for pixel in 0..400 {
                for channel in 0..3 {
                    dst[3 * pixel + channel] = src[channel * 400 + pixel];
                }
            }
        }
        drop(source);
        let patch = Linear::patch(&ctx, &patch, w)?;
        let mut class = decoded(&file, "v.class_embd", &[w], &mut rounded)?;
        for (x, y) in class.iter_mut().zip(decoded(
            &file,
            "v.class_position_embd.weight",
            &[w],
            &mut rounded,
        )?) {
            *x = bf(*x + y);
        }
        let mut layers = Vec::with_capacity(OFFICIAL.depth);
        for i in 0..OFFICIAL.depth {
            let key = |name: &str| format!("v.blk.{i}.{name}");
            layers.push(Block {
                before: Norm::public(&file, &key("ln1"), w, &mut rounded)?,
                q: Linear::public(&ctx, &file, &key("attn_q"), w, w, &mut rounded)?,
                k: Linear::public(&ctx, &file, &key("attn_k"), w, w, &mut rounded)?,
                v: Linear::public(&ctx, &file, &key("attn_v"), w, w, &mut rounded)?,
                out: Linear::public(&ctx, &file, &key("attn_out"), w, w, &mut rounded)?,
                lambda1: decoded(&file, &key("ls1.weight"), &[w], &mut rounded)?,
                after: Norm::public(&file, &key("ln2"), w, &mut rounded)?,
                up: Linear::public(&ctx, &file, &key("ffn_up"), w, 4 * w, &mut rounded)?,
                down: Linear::public(&ctx, &file, &key("ffn_down"), 4 * w, w, &mut rounded)?,
                lambda2: decoded(&file, &key("ls2.weight"), &[w], &mut rounded)?,
            });
        }
        let mut result = Self {
            identity: target_identity.into(),
            rounded_tensors: 0,
            dims: OFFICIAL,
            patch,
            class,
            layers,
            table: decoded(&file, "v.position_embd.weight", &[1024, w], &mut rounded)?,
            pre: Norm::public(&file, "v.pre_ln", w, &mut rounded)?,
            adapter: [
                Linear::public(&ctx, &file, "mm.1", 4 * w, 4 * w, &mut rounded)?,
                Linear::public(&ctx, &file, "mm.2", 4 * w, OFFICIAL.output, &mut rounded)?,
            ],
            ctx,
        };
        result.rounded_tensors = rounded;
        Ok(result)
    }
}

//! Public DSpark is a different serialized representation from C2: its output
//! correction is already folded and its context mixers are already softmaxed.
//! Retain those operands directly; neither can be inverted into C2 source data.
use super::*;
use crate::core::inkling_encoding::InklingTokenizer;
use crate::inference::models::inkling2_loop::vision::storage::{
    decoded, exact, PublicResources, StoredMatrix,
};
use mlx_native::gguf::MetadataValue as V;
use mlx_native::GgufFile;
use std::collections::BTreeMap;
use std::path::PathBuf;

struct Inventory {
    constants: BTreeMap<String, Vec<usize>>,
    matrices: BTreeMap<String, (usize, usize)>,
}

fn integer(value: &V) -> Option<u32> {
    match value {
        V::Uint32(x) => Some(*x),
        V::Int32(x) => (*x).try_into().ok(),
        V::Uint64(x) => (*x).try_into().ok(),
        V::Int64(x) => (*x).try_into().ok(),
        _ => None,
    }
}

fn inventory(file: &GgufFile) -> Result<Inventory> {
    ensure!(
        file.metadata_string("general.architecture") == Some("dflash"),
        "DSpark architecture is not dflash"
    );
    for (key, expected) in [
        ("dflash.block_count", 3),
        ("dflash.embedding_length", WIDTH as u32),
        ("dflash.feed_forward_length", (4 * WIDTH) as u32),
        ("dflash.attention.head_count", 24),
        ("dflash.attention.head_count_kv", 8),
        ("dflash.attention.key_length", DIM as u32),
        ("dflash.attention.value_length", DIM as u32),
        ("dflash.rope.dimension_count", DIM as u32),
        ("dflash.block_size", BLOCK as u32),
        ("dflash.attention.sliding_window", (WINDOW + 1) as u32),
    ] {
        ensure!(
            file.metadata_u32(key) == Some(expected),
            "{key}: expected {expected}"
        );
    }
    for (key, expected) in [
        ("dflash.rope.freq_base", 1e6),
        ("dflash.attention.layer_norm_rms_epsilon", 1e-6),
        ("dflash.final_logit_softcapping", 30.),
    ] {
        ensure!(
            file.metadata_f32(key) == Some(expected),
            "{key}: expected {expected}"
        );
    }
    ensure!(
        matches!(
            file.metadata("dflash.has_markov_context"),
            Some(V::Bool(true))
        ),
        "DSpark requires real Markov context"
    );
    ensure!(
        matches!(
            file.metadata("dflash.sample_from_anchor"),
            Some(V::Bool(false))
        ),
        "DSpark predicts seven mask slots, not the anchor"
    );
    ensure!(
        matches!(
            file.metadata("dflash.has_confidence_head"),
            Some(V::Bool(false))
        ),
        "unsupported DSpark confidence head"
    );
    let Some(V::Array(taps)) = file.metadata("dflash.target_layers") else {
        anyhow::bail!("missing dflash.target_layers")
    };
    ensure!(
        taps.iter()
            .map(integer)
            .collect::<Option<Vec<_>>>()
            .as_deref()
            == Some(&[5, 23, 41, 48][..]),
        "DSpark capture map must be logical visit-input taps [5,23,41] and terminal norm 48"
    );
    let Some(V::Array(local)) = file.metadata("dflash.attention.sliding_window_pattern") else {
        anyhow::bail!("missing DSpark sliding-window pattern")
    };
    ensure!(
        local.len() == 3
            && local
                .iter()
                .zip([true, false, true])
                .all(|(v, expected)| matches!(v, V::Bool(x) if *x == expected)
                    || integer(v) == Some(u32::from(expected))),
        "DSpark local/global layer pattern must be [local,global,local]"
    );
    ensure!(
        file.metadata_u32("dflash.context_length")
            .is_some_and(|n| n > BLOCK as u32),
        "DSpark context length must contain a full block and context"
    );
    let mut constants = BTreeMap::new();
    for (name, shape) in [
        ("token_embd_norm.weight", vec![WIDTH]),
        ("output_norm.weight", vec![WIDTH]),
        ("markov_ctx_norm.weight", vec![WIDTH]),
        ("markov_ctx_mix.weight", vec![4]),
        ("joint_proj.bias", vec![3 * RANK]),
        ("mask_embd.weight", vec![STEPS, WIDTH]),
        ("markov_w2.bias", vec![VOCAB]),
    ] {
        constants.insert(name.into(), shape);
    }
    let mut matrices = BTreeMap::new();
    matrices.insert("markov_w1.weight".into(), (VOCAB, RANK));
    matrices.insert("markov_w2.weight".into(), (VOCAB, RANK));
    matrices.insert("joint_proj.weight".into(), (3 * RANK, 2 * (RANK + WIDTH)));
    for i in 0..3 {
        for (name, size) in [
            ("ctx_mix", 4),
            ("ctx_norm", WIDTH),
            ("attn_norm", WIDTH),
            ("ffn_norm", WIDTH),
            ("attn_q_norm", DIM),
            ("attn_k_norm", DIM),
            ("attn_k_ctx_norm", DIM),
        ] {
            constants.insert(format!("blk.{i}.{name}.weight"), vec![size]);
        }
        for (name, n, k) in [
            ("attn_q", QUERY, WIDTH),
            ("attn_k", KV, WIDTH),
            ("attn_v", KV, WIDTH),
            ("attn_output", WIDTH, QUERY),
            ("attn_k_ctx", KV, WIDTH),
            ("attn_v_ctx", KV, WIDTH),
            ("ffn_gate", 4 * WIDTH, WIDTH),
            ("ffn_up", 4 * WIDTH, WIDTH),
            ("ffn_down", WIDTH, 4 * WIDTH),
        ] {
            matrices.insert(format!("blk.{i}.{name}.weight"), (n, k));
        }
    }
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
    for (name, &(n, k)) in &matrices {
        StoredMatrix::inspect(file, name, n, k)?;
    }
    for name in file.tensor_names() {
        ensure!(
            constants.contains_key(name) || matrices.contains_key(name),
            "unsupported DSpark tensor {name}"
        );
    }
    Ok(Inventory {
        constants,
        matrices,
    })
}

/// A genuine, separately owned public-file adapter. Loading it does not enable
/// speculative proposal acceptance or alter the target/C2 transaction machinery.
pub struct Public {
    target_identity: String,
    tokenizer_identity: String,
    matrices: BTreeMap<String, StoredMatrix>,
    constants: BTreeMap<String, Vec<f32>>,
    resources: PublicResources,
    rounded_tensors: usize,
    context_capacity: usize,
}

impl Public {
    /// Header/directory-only resource admission before mapping or allocating.
    /// Scratch is tensor-loader staging, not a future D3 transaction. The caller
    /// owns GGUF metadata, temporary tokenizer binding, and allocator overhead.
    pub fn resources(file: &GgufFile) -> Result<PublicResources> {
        let inv = inventory(file)?;
        let mut result = PublicResources::default();
        for (name, &(n, k)) in &inv.matrices {
            let bytes = StoredMatrix::inspect(file, name, n, k)?;
            result.resident_bytes += bytes;
            result.largest_buffer = result.largest_buffer.max(bytes);
        }
        for (name, shape) in &inv.constants {
            let bytes = 4 * shape.iter().product::<usize>();
            result.resident_bytes += bytes;
            result.largest_buffer = result.largest_buffer.max(bytes);
            result.scratch_bytes = result.scratch_bytes.max(
                bytes
                    + file
                        .tensor_info(name)
                        .context("missing inspected constant")?
                        .byte_len,
            );
        }
        Ok(result)
    }

    pub fn from_public(
        device: &MlxDevice,
        path: &Path,
        target_identity: &str,
        tokenizer_identity: &str,
    ) -> Result<Self> {
        let file =
            GgufFile::open(path).with_context(|| format!("opening DSpark {}", path.display()))?;
        Self::load(device, &file, target_identity, tokenizer_identity)
            .with_context(|| format!("DSpark {}", path.display()))
    }

    /// Reuse an already opened optional companion after the owner's preflight.
    pub fn load(
        device: &MlxDevice,
        file: &GgufFile,
        target_identity: &str,
        tokenizer_identity: &str,
    ) -> Result<Self> {
        let resources = Self::resources(file)?;
        let tokenizer = InklingTokenizer::from_gguf(file)?;
        ensure!(
            tokenizer.semantic_identity() == tokenizer_identity,
            "DSpark tokenizer differs from target token IDs/merge semantics"
        );
        drop(tokenizer);
        let inv = inventory(file)?;
        let mut rounded = 0;
        let mut constants = BTreeMap::new();
        for (name, shape) in inv.constants {
            // Converter softmax probabilities and F64->F32 folded output bias
            // are final public operands, not source BF16 fuse logits/hidden_out.
            let values = if name.ends_with("ctx_mix.weight") || name == "markov_w2.bias" {
                exact(file, &name, &shape)?
            } else {
                decoded(file, &name, &shape, &mut rounded)?
            };
            constants.insert(name, values);
        }
        let mut matrices = BTreeMap::new();
        for (name, (n, k)) in inv.matrices {
            let matrix = StoredMatrix::load(device, file, &name, n, k)?;
            matrices.insert(name, matrix);
        }
        Ok(Self {
            target_identity: target_identity.into(),
            tokenizer_identity: tokenizer_identity.into(),
            matrices,
            constants,
            resources,
            rounded_tensors: rounded,
            context_capacity: file
                .metadata_u32("dflash.context_length")
                .context("missing validated DSpark context length")?
                as usize,
        })
    }

    pub fn target_identity(&self) -> &str {
        &self.target_identity
    }
    pub fn tokenizer_identity(&self) -> &str {
        &self.tokenizer_identity
    }
    pub fn resident_resources(&self) -> PublicResources {
        self.resources
    }
    pub fn rounded_tensors(&self) -> usize {
        self.rounded_tensors
    }
    pub fn context_capacity(&self) -> usize {
        self.context_capacity
    }
    pub fn matrix(&self, name: &str) -> Result<&StoredMatrix> {
        self.matrices
            .get(name)
            .with_context(|| format!("no public DSpark matrix {name}"))
    }
    pub fn constant(&self, name: &str) -> Result<&[f32]> {
        self.constants
            .get(name)
            .map(Vec::as_slice)
            .with_context(|| format!("no public DSpark constant {name}"))
    }

    /// Local sibling discovery follows tensor roles. No downloads or source
    /// hashes, and no requirement that a text artifact have any companion.
    pub fn discover(model_path: &Path, target: &GgufFile) -> Result<Option<PathBuf>> {
        ensure!(
            target.metadata_string("general.architecture") == Some("inkling2_loop")
                && target.metadata_u32("inkling2_loop.embedding_length") == Some(WIDTH as u32),
            "DSpark discovery requires an Inkling2 target"
        );
        let directory = model_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let selected = std::fs::canonicalize(model_path)?;
        let mut candidates = Vec::new();
        let mut entries = std::fs::read_dir(directory)?.collect::<std::io::Result<Vec<_>>>()?;
        entries.sort_by_key(|entry| entry.path());
        for entry in entries {
            let path = entry.path();
            if path.extension().and_then(|v| v.to_str()) != Some("gguf") {
                continue;
            }
            let metadata = match std::fs::metadata(&path) {
                Ok(metadata) => metadata,
                Err(_) => continue,
            };
            if !metadata.is_file() || std::fs::canonicalize(&path)? == selected {
                continue;
            }
            let file = match GgufFile::open(&path) {
                Ok(file) => file,
                Err(_) => continue,
            };
            let is_dspark = file.metadata_string("general.architecture") == Some("dflash")
                && ["markov_w1.weight", "markov_w2.weight", "joint_proj.weight"]
                    .iter()
                    .any(|key| file.tensor_info(key).is_some());
            if !is_dspark {
                continue;
            }
            Self::resources(&file)
                .with_context(|| format!("incompatible DSpark companion {}", path.display()))?;
            candidates.push(path);
        }
        ensure!(
            candidates.len() <= 1,
            "multiple public DSpark companions in {}: {:?}; select one explicitly",
            directory.display(),
            candidates
        );
        Ok(candidates.pop())
    }
}

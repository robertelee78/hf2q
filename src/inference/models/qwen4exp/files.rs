//! A Qwen4 model as users have it: one text GGUF (single or split), and next
//! to it possibly a draft (MTP) file and a projector. Whether it can run is
//! decided from the architecture, the geometry and the tensors; never from
//! who made it, its name, its quantization label or hf2q's own metadata.
use crate::arch::entries::qwen4exp::ENTRY;
use crate::inference::gguf_storage;
use crate::input::config_parser::qwen4::{LAYERS, PLE_LAYER};
use crate::models::vit::qwen4::Projector;
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use mlx_native::gguf::{test_only_dequantize, MetadataValue as V};
use mlx_native::{GgmlType, GgufFile};
use sha2::{Digest, Sha256};
use std::{fs::File, os::unix::fs::{FileExt, MetadataExt}, path::Path, sync::Arc};

pub(crate) struct Gguf {
    header: GgufFile,
    shards: Vec<Arc<File>>,
}

/// Identify weights by the tensor inventory, samples of every payload and
/// the n-gram lookup. Reading everything would delay each start, so a file
/// that was edited in place is told apart by its size, inode and time. A
/// renamed file keeps its identity; a copy only misses the saved caches.
pub(crate) fn weights_identity(gguf: &GgufFile) -> Result<[u8; 32]> {
    const SAMPLE: usize = 4096;
    let shards = (0..gguf.shard_count())
        .map(|i| Ok(gguf.try_clone_shard_file(i)?))
        .collect::<Result<Vec<_>>>()?;
    let mut names = gguf.tensor_names();
    names.sort_unstable();
    let mut hash = Sha256::new();
    for shard in &shards {
        let m = shard.metadata()?;
        hash.update(format!("{} {} {}.{};", m.len(), m.ino(), m.mtime(), m.mtime_nsec()));
    }
    for key in super::ple::CONTROLS {
        hash.update(format!("{:?};", gguf.metadata(key)));
    }
    let mut sample = [0; SAMPLE];
    for name in names {
        let info = gguf.tensor_info(name).context("GGUF directory")?;
        let range = gguf.tensor_source(name)?.range();
        hash.update(name);
        hash.update(format!("{:?}{:?}", info.shape, info.ggml_type));
        let n = SAMPLE.min(info.byte_len);
        let last = range.end - n as u64;
        for at in [range.start, range.start + (last - range.start) / 2, last] {
            shards[info.shard_index]
                .read_exact_at(&mut sample[..n], at)
                .with_context(|| format!("{name} cannot be read"))?;
            hash.update(&sample[..n]);
        }
    }
    Ok(hash.finalize().into())
}

impl std::ops::Deref for Gguf {
    type Target = GgufFile;
    fn deref(&self) -> &GgufFile {
        &self.header
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        Self::new(
            gguf_storage::published(path)
                .with_context(|| format!("{} cannot be opened", path.display()))?,
        )
    }

    /// Read an open header a second time.
    fn again(gguf: &GgufFile) -> Result<Self> {
        let mut header = match gguf.shard_info(0).and_then(|shard| shard.path.as_deref()) {
            Some(path) => GgufFile::open(path)?,
            None => GgufFile::from_file(gguf.try_clone_shard_file(0)?)?,
        };
        if let Some(table) = gguf_storage::joined_table(gguf) {
            header = header.with_detached_tensor(table, gguf_storage::ENGRAM_TENSOR)?;
        }
        Self::new(header)
    }

    fn new(header: GgufFile) -> Result<Self> {
        crate::inference::gguf_storage::plain_weights(&header)?;
        let shards = (0..header.shard_count())
            .map(|i| Ok(Arc::new(header.try_clone_shard_file(i)?)))
            .collect::<Result<_>>()?;
        Ok(Self { header, shards })
    }

    pub fn weights_identity(&self) -> Result<[u8; 32]> {
        weights_identity(&self.header)
    }

    /// Rows of one stored tensor. `rows` and `width` are what the model
    /// needs; the file decides the storage type.
    pub fn stored(&self, name: &str, rows: usize, width: usize) -> Result<Stored> {
        let source = self
            .tensor_source(name)
            .with_context(|| format!("{name} is missing or cut off"))?;
        let info = source.tensor_info();
        let ty = info.ggml_type;
        let block = ty.block_values() as usize;
        ensure!(
            info.shape.iter().product::<usize>() == rows * width
                && (block == 1 || info.shape.last() == Some(&width)),
            "{name} has shape {:?}, but this model needs {rows} rows of {width}",
            info.shape
        );
        ensure!(
            width % block == 0
                && !matches!(ty, GgmlType::NVFP4 | GgmlType::I16 | GgmlType::I32),
            "{name} is stored as {ty:?}, which hf2q cannot read for Qwen4"
        );
        let scale = match name.strip_suffix(".weight").map(|s| format!("{s}.scale")) {
            Some(key) if self.tensor_info(&key).is_some() => {
                let value = self.read_tensor_f32_host(&key)?;
                ensure!(value.len() == 1, "{key} must hold one value");
                value[0]
            }
            _ => 1.0,
        };
        Ok(Stored {
            file: Arc::clone(&self.shards[info.shard_index]),
            start: source.range().start,
            row_bytes: width / block * ty.block_bytes() as usize,
            width,
            ty,
            scale,
        })
    }

    /// Some published models were pruned of the n-gram table and the matrices
    /// that read it. A file that has only some of it, or that names a layer for
    /// it, is incomplete without the rest.
    pub fn has_table(&self) -> bool {
        self.metadata("qwen4exp.ple.layers").is_some()
            || self.tensor_info(super::ple::TABLE).is_some()
            || self
                .tensor_names()
                .iter()
                .any(|name| name.starts_with(&format!("blk.{PLE_LAYER}.ple_")))
    }

    pub fn integer(&self, key: &str) -> Option<u64> {
        self.metadata(key).and_then(integer)
    }
}

fn integer(value: &V) -> Option<u64> {
    match *value {
        V::Uint8(n) => Some(n.into()),
        V::Uint16(n) => Some(n.into()),
        V::Uint32(n) => Some(n.into()),
        V::Uint64(n) => Some(n),
        V::Int8(n) => n.try_into().ok(),
        V::Int16(n) => n.try_into().ok(),
        V::Int32(n) => n.try_into().ok(),
        V::Int64(n) => n.try_into().ok(),
        _ => None,
    }
}

pub(crate) fn integers(file: &GgufFile, key: &str) -> Result<Vec<u64>> {
    let Some(V::Array(values)) = file.metadata(key) else {
        bail!("missing {key}")
    };
    values
        .iter()
        .map(|v| integer(v).with_context(|| format!("{key} must hold integers")))
        .collect()
}

/// Whole rows of a tensor in its stored type.
#[derive(Clone)]
pub(crate) struct Stored {
    file: Arc<File>,
    start: u64,
    pub row_bytes: usize,
    pub width: usize,
    pub ty: GgmlType,
    scale: f32,
}

impl Stored {
    pub fn offset(&self, row: usize) -> u64 {
        self.start + (row * self.row_bytes) as u64
    }

    /// The blocks alone are the values.
    pub fn plain(&self) -> bool {
        self.scale == 1.0
    }

    pub fn map(&self, rows: usize) -> Result<memmap2::Mmap> {
        // SAFETY: as for every mapped model tensor, the file must not be
        // truncated while the model is loaded. The extent was checked on open.
        unsafe {
            memmap2::MmapOptions::new()
                .offset(self.start)
                .len(rows * self.row_bytes)
                .map(&*self.file)
        }
        .context("mapping the model file")
    }

    pub fn read(&self, row: usize, raw: &mut [u8]) -> Result<()> {
        let at = self.offset(row);
        self.file
            .read_exact_at(raw, at)
            .with_context(|| format!("model file read at {at}"))
    }

    /// The decoder is the one mlx-native uses for whole tensors; only this
    /// entry point accepts a range of blocks.
    pub fn decode(&self, raw: &[u8], out: &mut [f32]) -> Result<()> {
        test_only_dequantize(raw, self.ty, out)?;
        if self.scale != 1.0 {
            out.iter_mut().for_each(|x| *x *= self.scale);
        }
        Ok(())
    }

    pub fn narrow(&self, raw: &[u8], out: &mut [bf16]) -> Result<()> {
        if self.ty == GgmlType::BF16 && self.scale == 1.0 {
            bytemuck::cast_slice_mut(out).copy_from_slice(raw);
            return Ok(());
        }
        let mut wide = vec![0.; out.len()];
        self.decode(raw, &mut wide)?;
        for (dst, x) in out.iter_mut().zip(wide) {
            *dst = bf16::from_f32(x);
        }
        Ok(())
    }
}

/// The file describes the one geometry hf2q has a graph for.
fn check_geometry(file: &Gguf) -> Result<()> {
    let arch = file.metadata_string("general.architecture");
    ensure!(
        arch == Some(ENTRY.arch),
        "not a Qwen4 model: the file's architecture is {}",
        arch.unwrap_or("missing")
    );
    let field = |key: &str| file.integer(&format!("qwen4exp.{key}"));
    let blocks = field("block_count").context("missing qwen4exp.block_count")?;
    let decoder = blocks.saturating_sub(field("nextn_predict_layers").unwrap_or(0));
    ensure!(
        decoder == LAYERS as u64,
        "hf2q implements Qwen4 with {} layers, but this file has {decoder}",
        LAYERS
    );
    // A key the writer left out is settled by the tensor shapes below; a
    // key that is present must describe the graph hf2q implements. The number
    // of experts and the width of the shared one come from the tensors alone,
    // and `layout::used` reads how many of them a token uses.
    for (key, want) in [
        ("embedding_length", 2048),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("full_attention_interval", 4),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 256),
        ("expert_feed_forward_length", 512),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.time_step_rank", 32),
        ("ssm.inner_size", 4096),
        ("embedding_length_per_layer_input", 128),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 8),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 248044),
        ("rope.dimension_count", 64),
    ] {
        if let Some(got) = field(key) {
            ensure!(
                got == want,
                "hf2q implements Qwen4 with {key} {want}, but this file has {got}"
            );
        }
    }
    for (key, want) in [
        ("rope.freq_base", 1e7_f32),
        ("attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        if let Some(got) = file.metadata_f32(&format!("qwen4exp.{key}")) {
            ensure!(
                got == want,
                "hf2q implements Qwen4 with {key} {want}, but this file has {got}"
            );
        }
    }
    Ok(())
}

pub(crate) struct Files {
    text: Gguf,
    draft: Option<Gguf>,
    /// False when the operator asks for no guessing ahead.
    drafting: bool,
    projector: Option<Projector>,
    descriptor: Descriptor,
}

/// What a cache has to match before its rows can be used with a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub model_set: [u8; 32],
    pub token_map: [u8; 32],
    /// The weights of the draft (MTP) block, when there is one.
    pub draft: Option<[u8; 32]>,
    /// Experts per token, which the weights do not tell.
    pub used: usize,
    pub hidden: usize,
    pub block: usize,
}

/// The header check for a file that is not here yet, or not chosen yet.
pub(crate) fn validate(gguf: &GgufFile) -> Result<Vec<String>> {
    Files::new(Gguf::again(gguf)?).map(|_| Vec::new())
}

impl Files {
    pub fn open(path: &Path) -> Result<Self> {
        Self::new(Gguf::open(path)?).with_context(|| path.display().to_string())
    }

    fn new(text: Gguf) -> Result<Self> {
        if let Some(kind) = crate::inference::gguf_contract::not_a_model(&text) {
            bail!("{kind}");
        }
        check_geometry(&text)?;
        let first = format!("blk.0.{}", super::layout::OUTER_NORM);
        ensure!(
            text.tensor_info(&first).is_some()
                || !has_draft(&text),
            "the file holds only the Qwen4 draft (MTP) block; pass the main model file"
        );
        let model_set = text.weights_identity()?;
        let descriptor = Descriptor {
            model_set,
            draft: has_draft(&text).then_some(model_set),
            token_map: token_map(&text)?,
            used: super::layout::used(&text)?,
            hidden: 2048,
            block: LAYERS,
        };
        let files = Self {
            text,
            draft: None,
            drafting: true,
            projector: None,
            descriptor,
        };
        ensure!(
            !files.text.has_table()
                || integers(&files.text, "qwen4exp.ple.layers")? == [PLE_LAYER as u64],
            "hf2q implements Qwen4 with its n-gram table at layer {PLE_LAYER}"
        );
        super::layout::check(&files).context("this Qwen4 file cannot be used")?;
        Ok(files)
    }

    pub fn with_projector(mut self, projector: Option<Projector>) -> Self {
        self.projector = projector;
        self
    }

    /// The draft block can be part of the model file or a file of its own.
    pub fn with_draft(mut self, draft: Gguf) -> Result<Self> {
        self.descriptor.draft = Some(draft.weights_identity()?);
        self.draft = Some(draft);
        Ok(self)
    }

    /// Leave every draft block out, also one in the model file, and propose no
    /// tokens from earlier in the conversation either.
    pub fn without_drafting(mut self) -> Self {
        self.drafting = false;
        self.drop_draft();
        self
    }

    pub fn drafting(&self) -> bool {
        self.drafting
    }

    /// Go on without a draft block that has a file of its own.
    pub fn drop_draft(&mut self) -> Option<Gguf> {
        let inside = self.drafting && has_draft(&self.text);
        self.descriptor.draft = inside.then_some(self.descriptor.model_set);
        self.draft.take()
    }

    /// Check a file of its own before `with_draft`.
    pub fn open_draft(&self, path: &Path) -> Result<Gguf> {
        let file = Gguf::open(path)?;
        ensure!(has_draft(&file), "no Qwen4 draft (MTP) block");
        super::layout::draft(&file)?;
        Ok(file)
    }

    pub fn text(&self) -> &Gguf {
        &self.text
    }

    pub fn draft(&self) -> Option<&Gguf> {
        self.draft
            .as_ref()
            .or_else(|| (self.drafting && has_draft(&self.text)).then_some(&self.text))
    }

    pub fn projector(&self) -> Option<&Projector> {
        self.projector.as_ref()
    }

    pub fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    pub fn identity(&self) -> [u8; 32] {
        self.descriptor.model_set
    }
}

fn has_draft(file: &Gguf) -> bool {
    file.tensor_info(&format!("blk.{}.nextn.eh_proj.weight", LAYERS))
        .is_some()
}

fn token_map(file: &Gguf) -> Result<[u8; 32]> {
    let Some(V::Array(tokens)) = file.metadata("tokenizer.ggml.tokens") else {
        bail!("the file has no tokenizer (tokenizer.ggml.tokens)")
    };
    let mut hash = Sha256::new();
    for token in tokens {
        let text = token.as_str().context("tokenizer.ggml.tokens must hold strings")?;
        hash.update((text.len() as u64).to_le_bytes());
        hash.update(text);
    }
    Ok(hash.finalize().into())
}

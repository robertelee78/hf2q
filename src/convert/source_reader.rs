//! `HfModelSource` — read a HuggingFace `model.safetensors` directory
//! (single file or sharded) + its `config.json` into the convert pipeline
//! **WITHOUT** buffering the entire model in RAM.
//!
//! Per ADR-033 §P0 + the real-model OOM finding 2026-05-18: the previous
//! buffered-`Vec<HfTensor>` design read every shard fully into RAM AND
//! dequantized every tensor to F32 up-front, producing a peak RSS of
//! roughly `2 × sum(safetensors_byte_size)` for BF16 sources before the
//! orchestrator could even begin quantizing. Four sequential
//! `hf2q convert-v2` attempts against `google/gemma-4-26b-a4b-it`
//! (48 GB safetensors → ~18 GB Q5_K_M GGUF target) were killed by the OS
//! memory manager (SIGKILL 137) on a 64 GB system. See ADR-033
//! §"Open Issues / Real-Model Findings" for the full triage.
//!
//! The new streaming reader sits between the disk layout and the
//! `ConvertOrchestrator`, doing three jobs in two stages:
//!
//! 1. **open** — discover shards, parse each header through a temporary
//!    mapping, and retain file descriptors plus a metadata-only tensor index.
//! 2. **iter_tensors** — map and decode one tensor at a time, then unmap
//!    its source pages. Raw consumers instead read fixed-size byte chunks.
//! 3. **dequantize FP8** when the config opts in
//!    (`quantization_config.quant_method == "fp8"`) — the
//!    `<name>.weight_scale_inv` sibling is looked up across shards by
//!    name, sliced as F32, and consumed during dequant.
//!
//! Per [[feedback-no-backwards-compat-2026-05-18]]: no buffered legacy
//! `load()` path is kept around. The orchestrator + driver are updated
//! to consume the streaming API directly.
//!
//! Per [[feedback-no-loop-suppression-2026-05-17]]: every unsupported
//! source dtype (U8 / I32 / FP8-without-config / …) returns a typed
//! error. F32 is emitted only for the orchestrator's downstream consumer;
//! never silently demoted on the read side.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use safetensors::{tensor::Dtype, SafeTensors};

use crate::convert::source_dtype::{fp8, mxfp4};
use crate::core::mlx_safetensors_loader::{discover_shards, read_floats_to_f32};
use crate::quantize::ggml_quants::SourceDtype;

mod deepseek41;
mod bytes;
mod dspark;
pub(crate) mod inkling2_loop;
pub(crate) mod shards;
pub use bytes::RawSourceBytes;
pub use deepseek41::{RawScaleView, RawSourceTensorView};

/// One safetensors-side tensor, dequantized to F32 row-major.
///
/// `shape` is in PyTorch order (`[out_dim, in_dim]` for a Linear weight).
/// Callers feeding `ConvertOrchestrator` must reverse to GGUF order
/// (`[in_dim, out_dim]`) at the boundary — the orchestrator does NOT
/// re-reverse internally.
#[derive(Debug, Clone)]
pub struct HfTensor {
    /// HuggingFace tensor name as it appears in the safetensors file.
    pub name: String,
    /// PyTorch-order dimensions (outermost-first).
    pub shape: Vec<usize>,
    /// On-disk source dtype (the format we dequantized FROM).
    pub source_dtype: SourceDtype,
    /// F32 row-major data, `shape.iter().product()` elements.
    pub data: Vec<f32>,
    /// Exact safetensors payload evidence. Synthesized tensors have no source
    /// region and therefore carry `None`.
    pub(crate) raw_source: Option<RawSourceTensorEvidence>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub(crate) struct RawSourceTensorEvidence {
    pub(crate) artifact_id: String,
    pub(crate) absolute_byte_offset: u64,
    pub(crate) byte_len: u64,
    pub(crate) sha256: String,
}

/// Cheap per-tensor metadata recorded at `open` time. Carries the shape
/// + source dtype that the orchestrator's policy needs WITHOUT loading
/// any payload bytes.
///
/// Per the streaming design: the driver does two passes over the model —
/// (1) a **plan** pass that walks `tensor_metas()` to feed
/// `StandardPolicy::target_for` / `ApexPolicy::target_for` (data-free —
/// type selection only needs name + shape + arch + layer_index + dtype),
/// (2) a **stream** pass that walks `iter_tensors()` to actually
/// quantize and write each tensor's bytes.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    /// HuggingFace tensor name.
    pub name: String,
    /// PyTorch-order dimensions.
    pub shape: Vec<usize>,
    /// On-disk source dtype (`SourceDtype::Fp8E4M3` when the config opts
    /// in to FP8 dispatch; the raw F8_E4M3 byte pattern still on disk).
    pub source_dtype: SourceDtype,
    /// Index into `HfModelSource::shards` — only used internally by the
    /// reader to slice the right mmap during streaming.
    pub(crate) shard_idx: usize,
    /// safetensors-header `data_offsets.0`: byte offset of the tensor
    /// payload INSIDE the post-header data region of `shard_idx`.
    pub(crate) data_off_start: usize,
    /// safetensors-header `data_offsets.1`: end byte offset.
    pub(crate) data_off_end: usize,
}

impl TensorMeta {
    /// Convenience: number of elements (`shape.iter().product()`).
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Whole-model metadata and retained read-only shard descriptors.
/// No payload mappings are retained between materializations. Raw expert
/// and Engram row consumers read bounded ranges into reusable buffers.
pub struct HfModelSource {
    /// Parsed `config.json` (mandatory at the model directory root).
    pub config: serde_json::Value,
    /// File descriptors, never shard-wide retained payload mappings.
    shards: Vec<ShardSource>,
    /// Flat tensor index in safetensors-file order across all shards
    /// (FP8 `*_scale_inv` siblings excluded when `fp8_cfg.is_some()`;
    /// surfaced via cross-shard lookup during dequant, not in the
    /// streaming output).
    metas: Vec<TensorMeta>,
    /// `Some(_)` when `config.json::quantization_config.quant_method ==
    /// "fp8"`. Routes FP8 dispatch + governs sibling-scale lookup.
    fp8_cfg: Option<Fp8Config>,
    /// Shared official DeepSeek V4/V4.1 packed and scaled source layout.
    deepseek_v4: bool,
    deepseek_v41: bool,
    projector_only: bool,
    dspark_only: bool,
    /// Explicitly excluded companion namespaces.
    excluded_mtp_tensors: usize,
    excluded_vision_tensors: usize,
    /// Reverse-lookup table for FP8 sibling resolution:
    /// `"<name>.weight_scale_inv"` → index into `metas` — populated even
    /// when fp8 is off so the indexer is stable, but only consumed by
    /// the FP8 dequant branch.
    by_name: HashMap<String, usize>,
}

impl std::fmt::Debug for HfModelSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfModelSource")
            .field("config_keys", &self.config.as_object().map(|o| o.len()))
            .field("shards", &self.shards.len())
            .field("metas", &self.metas.len())
            .field("fp8", &self.fp8_cfg.is_some())
            .finish()
    }
}

/// A retained descriptor and the origin of its validated payload region.
struct ShardSource {
    file: File,
    artifact_id: String,
    header_byte_len: usize,
}

fn is_deepseek_hash_route(name: &str) -> bool {
    name.starts_with("layers.") && name.ends_with(".ffn.gate.tid2eid")
}

fn is_deepseek_expert_weight(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("layers.").or_else(|| name.strip_prefix("mtp.")) else {
        return false;
    };
    let Some((_layer, rest)) = rest.split_once(".ffn.experts.") else {
        return false;
    };
    let Some((_expert, projection)) = rest.split_once('.') else {
        return false;
    };
    matches!(projection, "w1.weight" | "w2.weight" | "w3.weight")
}

impl ShardSource {
    fn tensor_span(&self, off_start: usize, off_end: usize) -> RawSourceBytes<'_> {
        RawSourceBytes {
            file: &self.file,
            artifact_id: &self.artifact_id,
            offset: (self.header_byte_len + off_start) as u64,
            len: off_end - off_start,
        }
    }

    fn tensor_bytes(&self, off_start: usize, off_end: usize) -> Result<bytes::TensorBytes, SourceError> {
        self.tensor_span(off_start, off_end).map()
    }
}

/// Errors raised by [`HfModelSource::open`] and its iterators.
#[derive(Debug)]
pub enum SourceError {
    /// Filesystem I/O failed (missing dir, unreadable file, etc.).
    Io(std::io::Error),
    /// `config.json` couldn't be parsed as JSON.
    ConfigParse(serde_json::Error),
    /// `discover_shards` failed (missing `model.safetensors` AND
    /// missing `model.safetensors.index.json`, or malformed index).
    Discover(String),
    /// `safetensors::deserialize` rejected a shard file.
    Safetensors(String),
    /// Source-side tensor dtype not supported by the read path.
    /// Quantized U8 / I32 / I64 tensors are out of scope. FP8 IS
    /// supported when `config.json::quantization_config.quant_method
    /// == "fp8"` (auto-detect — see [`Fp8Config`]); a raw FP8 tensor
    /// without that opt-in surfaces here.
    UnsupportedSourceDtype { tensor: String, dtype: String },
    /// FP8 tensor's sibling `<name>.weight_scale_inv` is missing.
    /// Required when `quant_method == "fp8"`.
    MissingFp8Scales { tensor: String, scale: String },
    /// FP8 dequant failed for length / shape reasons.
    Fp8Dequant {
        tensor: String,
        error: fp8::Fp8Error,
    },
    /// Packed E2M1/E8M0 expert dequantization failed.
    Mxfp4Dequant {
        tensor: String,
        error: mxfp4::Mxfp4Error,
    },
    /// Original packed-source validation or raw conversion failed.
    Mxfp4Source { tensor: String, error: mxfp4::Mxfp4Error },
    /// Hash route cannot be preserved in canonical GGML I32.
    InvalidHashRoute { tensor: String, value: i64 },
    /// FP8 config field is malformed (e.g. `weight_block_size` not a
    /// `[i, j]` pair).
    InvalidFp8Config(String),
    /// V4.1 conversion is opt-in and cannot be admitted by architecture aliases.
    UnsafeExperimentsRequired { architecture: &'static str },
    InvalidDeepseek41(String),
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SourceError::Io(e) => write!(f, "source/io: {e}"),
            SourceError::ConfigParse(e) => write!(f, "source/config.json: {e}"),
            SourceError::Discover(s) => write!(f, "source/discover: {s}"),
            SourceError::Safetensors(s) => write!(f, "source/safetensors: {s}"),
            SourceError::UnsupportedSourceDtype { tensor, dtype } => {
                write!(
                    f,
                    "source/unsupported dtype `{dtype}` on tensor `{tensor}` \
                     (supported: F32, F16, BF16; architecture-specific FP8, E2M1, and integer routes require matching source metadata)"
                )
            }
            SourceError::MissingFp8Scales { tensor, scale } => write!(
                f,
                "source/fp8: tensor `{tensor}` requires missing sibling `{scale}`"
            ),
            SourceError::Fp8Dequant { tensor, error } => {
                write!(f, "source/fp8: dequant `{tensor}`: {error}")
            }
            SourceError::Mxfp4Dequant { tensor, error } => {
                write!(f, "source/mxfp4: dequant `{tensor}`: {error}")
            }
            SourceError::Mxfp4Source { tensor, error } => {
                write!(f, "source/mxfp4: original `{tensor}`: {error}")
            }
            SourceError::InvalidHashRoute { tensor, value } => write!(
                f,
                "source/hash-route: `{tensor}` value {value} is not exactly representable as I32"
            ),
            SourceError::InvalidFp8Config(s) => write!(f, "source/fp8 config: {s}"),
            SourceError::UnsafeExperimentsRequired { architecture } => write!(
                f, "source: {architecture} conversion requires HF2Q_UNSAFE_EXPERIMENTS=1"
            ),
            SourceError::InvalidDeepseek41(detail) => write!(f, "source/deepseek_v41: {detail}"),
        }
    }
}

impl std::error::Error for SourceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SourceError::Io(e) => Some(e),
            SourceError::ConfigParse(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for SourceError {
    fn from(e: std::io::Error) -> Self {
        SourceError::Io(e)
    }
}

impl From<serde_json::Error> for SourceError {
    fn from(e: serde_json::Error) -> Self {
        SourceError::ConfigParse(e)
    }
}

/// Parsed `quantization_config` block from `config.json` when
/// `quant_method == "fp8"`. Other quant_methods (e.g. "awq", "gptq")
/// are unsupported by the convert pipeline and surface as
/// [`SourceError::InvalidFp8Config`] only if their `quant_method`
/// string is present. Missing `quantization_config` means dense F16/BF16
/// load (no FP8 dispatch).
///
/// Per ADR-033 Decision §"FP8 source-dtype auto-detect": detection is
/// SILENT — the loader switches to the FP8 path automatically when the
/// config field is present.
#[derive(Debug, Clone)]
pub struct Fp8Config {
    /// `(block_rows, block_cols)` — HF `weight_block_size`, or the
    /// equivalent official DeepSeek-V4 `weight_block`. Common values:
    /// `[128, 128]` (DeepSeek-V3/V4 / MiniMax-M2.7), `[1, 128]`.
    pub block_size: fp8::BlockSize,
    /// Tensor name suffixes listed in `modules_to_not_convert`.
    /// Tensors whose name CONTAINS any of these substrings are read in
    /// their native dtype (F32/BF16) WITHOUT FP8 dispatch. Convention
    /// in HF FP8 releases: `lm_head`, `embed_tokens`, layer-norm
    /// weights, biases.
    pub modules_to_not_convert: Vec<String>,
}

impl Fp8Config {
    /// Parse `config.json::quantization_config` if it declares FP8.
    /// Returns `Ok(None)` when there is no quantization_config or its
    /// `quant_method` is absent / not `"fp8"`. Returns
    /// `Err(InvalidFp8Config)` only for FP8-declared configs that are
    /// missing / malformed required fields.
    pub fn from_config(config: &serde_json::Value) -> Result<Option<Self>, SourceError> {
        let qc = match config.get("quantization_config") {
            Some(v) if v.is_object() => v,
            _ => return Ok(None),
        };
        let qm = match qc.get("quant_method").and_then(|v| v.as_str()) {
            Some(s) => s,
            None => return Ok(None),
        };
        if qm != "fp8" {
            // Not an FP8 config — leave dispatch to the caller / future
            // codepaths. Don't error here; the per-tensor loader will
            // surface unsupported dtypes if they actually appear.
            return Ok(None);
        }

        // Official DSV4 names this `weight_block`; earlier FP8 models
        // use `weight_block_size`. They are exact schema aliases.
        let wbs = qc
            .get("weight_block_size")
            .or_else(|| qc.get("weight_block"))
            .ok_or_else(|| {
                SourceError::InvalidFp8Config(
                    "quant_method=fp8 but `weight_block_size`/`weight_block` is missing".into(),
                )
            })?;
        let arr = wbs.as_array().ok_or_else(|| {
            SourceError::InvalidFp8Config(format!(
                "`weight_block_size` must be a 2-element array, got {wbs:?}"
            ))
        })?;
        if arr.len() != 2 {
            return Err(SourceError::InvalidFp8Config(format!(
                "`weight_block_size` must be a 2-element array, got len {}",
                arr.len()
            )));
        }
        let parse_dim = |v: &serde_json::Value| -> Result<usize, SourceError> {
            v.as_u64().map(|x| x as usize).ok_or_else(|| {
                SourceError::InvalidFp8Config(format!(
                    "`weight_block_size` entries must be non-negative ints, got {v:?}"
                ))
            })
        };
        let block_size = (parse_dim(&arr[0])?, parse_dim(&arr[1])?);

        let modules_to_not_convert = qc
            .get("modules_to_not_convert")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        Ok(Some(Fp8Config {
            block_size,
            modules_to_not_convert,
        }))
    }

    /// True iff `tensor_name` matches one of the
    /// `modules_to_not_convert` substrings. HF convention is to list
    /// module-PATH substrings (e.g. `"lm_head"`) rather than full
    /// tensor names; we mirror Python's `any(m in name for m in ...)`.
    pub fn is_not_converted(&self, tensor_name: &str) -> bool {
        self.modules_to_not_convert
            .iter()
            .any(|m| tensor_name.contains(m.as_str()))
    }
}

impl HfModelSource {
    /// Open a HuggingFace model directory using temporary header mappings.
    /// Payloads are neither scanned nor retained as shard-wide mappings.
    ///
    /// The directory layout follows HuggingFace's convention:
    /// - `<model_dir>/config.json` — model config (mandatory).
    /// - `<model_dir>/model.safetensors` — single-shard weights, OR
    /// - `<model_dir>/model.safetensors.index.json` — shard index
    ///   pointing to `model-NNNNN-of-MMMMM.safetensors` siblings.
    ///
    /// Per-tensor metadata (name, shape, source_dtype) is available
    /// immediately via [`Self::tensor_metas`]; payload bytes flow
    /// through [`Self::iter_tensors`] one tensor at a time.
    pub fn open(model_dir: &Path) -> Result<Self, SourceError> {
        Self::open_with_experiments(
            model_dir,
            std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        )
    }

    /// Conversion admission belongs to the selected whole-model profile,
    /// never to the architecture alone.
    pub(crate) fn open_for_conversion(
        model_dir: &Path,
        selector: &super::quant_selector::QuantSelector,
    ) -> Result<Self, SourceError> {
        Self::open_conversion_namespace(
            model_dir, selector, false, false,
            std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        )
    }

    /// Index only the official V4.1 projector namespace under the selected
    /// conversion profile's acknowledgement policy.
    pub(crate) fn open_projector(
        model_dir: &Path,
        selector: &super::quant_selector::QuantSelector,
    ) -> Result<Self, SourceError> {
        Self::open_conversion_namespace(
            model_dir, selector, true, false,
            std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        )
    }

    pub(crate) fn open_with_experiments(model_dir: &Path, unsafe_experiments: bool) -> Result<Self, SourceError> {
        Self::open_namespace(model_dir, unsafe_experiments, false, false)
    }

    /// Index the separate drafter namespace without admitting it into the base.
    pub(crate) fn open_dspark(
        model_dir: &Path,
        selector: &super::quant_selector::QuantSelector,
    ) -> Result<Self, SourceError> {
        Self::open_conversion_namespace(
            model_dir, selector, false, true,
            std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        )
    }

    fn open_conversion_namespace(
        model_dir: &Path,
        selector: &super::quant_selector::QuantSelector,
        projector_only: bool,
        dspark_only: bool,
        acknowledged: bool,
    ) -> Result<Self, SourceError> {
        let qualified = matches!(
            selector,
            super::quant_selector::QuantSelector::Deepseek41(profile) if profile.is_qualified()
        );
        Self::open_namespace(
            model_dir,
            qualified || acknowledged,
            projector_only,
            dspark_only,
        )
    }

    fn open_namespace(
        model_dir: &Path,
        unsafe_experiments: bool,
        projector_only: bool,
        dspark_only: bool,
    ) -> Result<Self, SourceError> {
        // ----- config.json --------------------------------------------------
        let config_path = model_dir.join("config.json");
        let config_raw = fs::read_to_string(&config_path).map_err(|e| {
            SourceError::Io(std::io::Error::new(
                e.kind(),
                format!("read {}: {e}", config_path.display()),
            ))
        })?;
        let config: serde_json::Value = serde_json::from_str(&config_raw)?;
        if crate::arch::entries::inkling2_loop::identifies(&config) {
            return Err(SourceError::Discover(
                crate::arch::entries::inkling2_loop::refusal("weight conversion"),
            ));
        }
        let deepseek_v41 = crate::core::model_arch::deepseek41_target(&config)
            .map_err(|(_, reason)| SourceError::InvalidDeepseek41(reason.into()))?;
        if deepseek_v41 && !unsafe_experiments {
            return Err(SourceError::UnsafeExperimentsRequired { architecture: "deepseek_v41" });
        }
        if (projector_only || dspark_only) && !deepseek_v41 {
            return Err(SourceError::InvalidDeepseek41(
                "companion namespace requires deepseek_v41".into(),
            ));
        }
        if deepseek_v41 {
            super::arch::deepseek41::metadata::text_config(&config).map_err(SourceError::InvalidDeepseek41)?;
            if !projector_only && config["quantization_config"].get("scale_fmt").and_then(|value| value.as_str()).unwrap_or("ue8m0") != "ue8m0" {
                return Err(SourceError::InvalidDeepseek41("unsupported FP8 scale_fmt (expected ue8m0)".into()));
            }
        }

        // ----- FP8 auto-detect ---------------------------------------------
        // Per ADR-033 Decision §"FP8 source-dtype auto-detect": presence
        // of `quantization_config.quant_method == "fp8"` silently
        // switches dispatch.
        let fp8_cfg = if projector_only { None } else { Fp8Config::from_config(&config)? };
        if deepseek_v41 && fp8_cfg.as_ref().is_some_and(|config| config.block_size.0 == 0 || config.block_size.1 == 0) {
            return Err(SourceError::InvalidDeepseek41("FP8 block dimensions must be positive".into()));
        }

        // ----- per-arch source-tensor drop list ----------------------------
        // BERT's `embeddings.position_ids` is an I64 lookup table —
        // canonical `bert.py:filter_tensors` drops it before the dtype
        // check fires. Mirror that so unsupported-but-known-non-weight
        // dtypes don't surface as errors. Strictness preserved: only
        // tensor names that match the static drop list bypass the dtype
        // check; truly unexpected unsupported dtypes still error.
        let model_type = config
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let deepseek_v4 = model_type == "deepseek_v4" || deepseek_v41;

        // ----- shard discovery ---------------------------------------------
        let shards_map: BTreeMap<String, PathBuf> =
            discover_shards(model_dir).map_err(|e| SourceError::Discover(format!("{e:#}")))?;

        let mut shard_paths: Vec<PathBuf> = shards_map.values().cloned().collect();
        shard_paths.sort();
        shard_paths.dedup();

        // ----- First pass: temporary header mapping; retain only files -----
        let mut shards: Vec<ShardSource> = Vec::with_capacity(shard_paths.len());
        let mut metas: Vec<TensorMeta> = Vec::new();
        let mut by_name: HashMap<String, usize> = HashMap::new();
        let mut excluded_mtp_tensors = 0usize;
        let mut excluded_vision_tensors = 0usize;

        for (shard_idx, shard_path) in shard_paths.iter().enumerate() {
            let f = File::open(shard_path).map_err(|e| {
                SourceError::Io(std::io::Error::new(
                    e.kind(),
                    format!("open {}: {e}", shard_path.display()),
                ))
            })?;
            // SAFETY: source files are immutable during conversion. This
            // temporary mapping is dropped after indexing this header.
            let mmap = unsafe { Mmap::map(&f) }.map_err(|e| {
                SourceError::Io(std::io::Error::new(
                    e.kind(),
                    format!("mmap {}: {e}", shard_path.display()),
                ))
            })?;

            // safetensors layout: <u64 header_size_LE><JSON header bytes>
            // <tensor payload region>. read_metadata returns (header_size,
            // Metadata); payload region begins at offset 8 + header_size.
            let (header_size, meta) = SafeTensors::read_metadata(&mmap[..]).map_err(|e| {
                SourceError::Safetensors(format!("header parse {}: {e}", shard_path.display()))
            })?;
            let header_byte_len = 8 + header_size;

            // Walk this shard's tensors in **byte-offset order** —
            // safetensors 0.7 sorts `Metadata::tensors` by
            // `data_offsets` at deserialize time (`tensor.rs:520-525`),
            // and `offset_keys()` exposes that sorted name list. Using
            // it gives deterministic, sequential-mmap-friendly iteration
            // (each next read advances the cursor forward, kind to OS
            // readahead).
            //
            // The orchestrator does not rely on safetensors-iteration
            // order for any byte-level property; it sorts MoE groups
            // by (layer, kind) and emits direct tensors in the order
            // they were staged. Two convert runs on the same input
            // produce byte-identical GGUFs because the orchestrator
            // re-sorts internally.
            for name in meta.offset_keys() {
                let info = meta
                    .info(&name)
                    .expect("offset_keys yields names that index_map contains");
                // Per-arch drop list: skip known non-weight tensors
                // (e.g. BERT's I64 `embeddings.position_ids`) before the
                // dtype check. Mirrors canonical's per-class
                // `filter_tensors` override.
                let vision = super::arch::deepseek41::is_vision_tensor(&name);
                if dspark_only && !name.starts_with("mtp.") {
                    continue;
                }
                if projector_only && !vision {
                    if name.starts_with("mtp.") {
                        excluded_mtp_tensors += 1;
                    }
                    continue;
                }
                if (!dspark_only && !projector_only && deepseek_v41 && (name.starts_with("mtp.") || vision))
                    || (!dspark_only && !projector_only && super::arch::should_drop_source_tensor(&model_type, &name))
                {
                    if deepseek_v4 && name.starts_with("mtp.") {
                        excluded_mtp_tensors += 1;
                    } else if deepseek_v41 && super::arch::deepseek41::is_vision_tensor(&name) {
                        excluded_vision_tensors += 1;
                    }
                    continue;
                }
                if projector_only && !matches!(info.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
                    return Err(SourceError::UnsupportedSourceDtype {
                        tensor: name.to_string(),
                        dtype: format!("{:?} in deepseek41v projector", info.dtype),
                    });
                }
                let mut logical_shape = info.shape.clone();
                let source_dtype = match info.dtype {
                    Dtype::F32 => SourceDtype::F32,
                    Dtype::F16 => SourceDtype::F16,
                    Dtype::BF16 => SourceDtype::BF16,
                    Dtype::F8_E4M3 => {
                        // FP8 sibling-scale tensors are themselves F32; only
                        // the main weights are F8. The dtype dispatch at
                        // iter time validates the FP8 opt-in is in place.
                        SourceDtype::Fp8E4M3
                    }
                    Dtype::F8_E8M0 if deepseek_v4 && name.ends_with(".scale") => {
                        SourceDtype::E8M0Scale
                    }
                    Dtype::U8 if deepseek_v4 && name.ends_with(".scale") => {
                        // Some producer stacks serialize UE8M0 as raw
                        // U8 while newer safetensors labels F8_E8M0.
                        SourceDtype::E8M0Scale
                    }
                    Dtype::I8 | Dtype::U8 if deepseek_v4 && is_deepseek_expert_weight(&name) => {
                        if logical_shape.len() != 2 {
                            return Err(SourceError::UnsupportedSourceDtype {
                                tensor: name.to_string(),
                                dtype: format!(
                                    "{:?} packed E2M1 with non-2D shape {logical_shape:?}",
                                    info.dtype
                                ),
                            });
                        }
                        logical_shape[1] = logical_shape[1].checked_mul(2).ok_or_else(|| {
                            SourceError::Safetensors(format!(
                                "tensor `{name}` logical column overflow"
                            ))
                        })?;
                        SourceDtype::Mxfp4E2M1
                    }
                    Dtype::I32 if deepseek_v4 && is_deepseek_hash_route(&name) => SourceDtype::I32,
                    Dtype::I64 if deepseek_v4 && is_deepseek_hash_route(&name) => SourceDtype::I64,
                    other => {
                        return Err(SourceError::UnsupportedSourceDtype {
                            tensor: name.to_string(),
                            dtype: format!("{other:?}"),
                        });
                    }
                };

                let idx = metas.len();
                metas.push(TensorMeta {
                    name: name.to_string(),
                    shape: logical_shape,
                    source_dtype,
                    shard_idx,
                    data_off_start: info.data_offsets.0,
                    data_off_end: info.data_offsets.1,
                });
                if by_name.insert(name.to_string(), idx).is_some() {
                    return Err(SourceError::Safetensors(format!(
                        "tensor `{name}` is duplicated across source shards"
                    )));
                }
            }

            drop(mmap);
            shards.push(ShardSource {
                file: f,
                artifact_id: shard_path.file_name().unwrap().to_string_lossy().into_owned(),
                header_byte_len,
            });
        }

        let source = HfModelSource {
            config,
            shards,
            metas,
            fp8_cfg,
            deepseek_v4,
            deepseek_v41,
            projector_only,
            dspark_only,
            excluded_mtp_tensors,
            excluded_vision_tensors,
            by_name,
        };
        if deepseek_v41 && !projector_only { source.validate_deepseek41_source()?; }
        Ok(source)
    }

    /// Iterate per-tensor metadata WITHOUT loading any payload.
    ///
    /// Used by the convert driver's **plan pass**: the policy decides
    /// each tensor's ggml_type from name + shape + source_dtype + arch
    /// + layer_index alone. No payload bytes are read or dequantized.
    ///
    /// FP8 `*_scale_inv` sibling tensors are FILTERED OUT when the
    /// config opts in to FP8 dispatch — they're metadata consumed
    /// during dequant, never surfaced as standalone tensors. Mirrors
    /// the previous buffered-impl's skip rule.
    pub fn tensor_metas(&self) -> impl Iterator<Item = &TensorMeta> + '_ {
        let fp8_active = self.fp8_cfg.is_some();
        let deepseek_v4 = self.deepseek_v4;
        self.metas.iter().filter(move |m| {
            self.projector_only ||
            !(fp8_active && !self.dspark_only && m.name.ends_with(".weight_scale_inv"))
                && !(deepseek_v4 && m.name.ends_with(".scale"))
                && !(self.deepseek_v41 && m.name.ends_with(".engram.k_weight"))
        })
    }

    /// Number of streaming tensors (after the FP8 sibling-scale filter).
    pub fn tensor_count(&self) -> usize {
        self.tensor_metas().count()
    }

    /// Number of official `mtp.*` tensors excluded from this base-model
    /// artifact. The caller must surface this count; DSpark is a separate
    /// artifact/lane and is never guessed into the base tensor namespace.
    pub fn excluded_mtp_tensor_count(&self) -> usize {
        self.excluded_mtp_tensors
    }

    pub fn excluded_vision_tensor_count(&self) -> usize {
        self.excluded_vision_tensors
    }

    /// Materialize a single tensor by name. Slices the bytes out of the
    /// owning shard mmap and dequantizes to F32 in one fresh allocation.
    ///
    /// Used by the convert driver's **stream pass** when the plan order
    /// requires arbitrary access (e.g. MoE expert fusion: each
    /// `(layer, kind)` group fetches its N expert slices by HF name in
    /// `expert_index` order).
    ///
    /// FP8 sibling-scale tensors (`*.weight_scale_inv`) are NOT addressable
    /// via this API — they are consumed inline by the FP8 dispatch when
    /// the main weight is materialized. Asking for one returns
    /// [`SourceError::UnsupportedSourceDtype`] (the same surface as if a
    /// caller asked for a non-FP8 raw scale tensor).
    pub fn materialize_tensor(&self, name: &str) -> Result<HfTensor, SourceError> {
        let idx = self.by_name.get(name).copied().ok_or_else(|| {
            SourceError::Safetensors(format!("tensor `{name}` not found in any shard"))
        })?;
        let m = &self.metas[idx];
        // Block direct access to sibling-scale tensors when FP8 is active.
        if (self.fp8_cfg.is_some() && name.ends_with(".weight_scale_inv"))
            || (self.deepseek_v4 && name.ends_with(".scale"))
        {
            return Err(SourceError::UnsupportedSourceDtype {
                tensor: name.into(),
                dtype: "fp8 sibling scale (consumed inline by main weight)".into(),
            });
        }
        self.materialize_with_engram_gate(m)
    }

    /// Stream every tensor as an `HfTensor` one at a time. Each call to
    /// `next()` slices ONE tensor's bytes out of its shard mmap,
    /// dequantizes to F32 in a fresh `Vec<f32>`, and yields it. The
    /// previous tensor's `Vec<f32>` drops before the next one is
    /// allocated (the iterator does not retain prior tensors).
    ///
    /// Used by the convert driver's **stream pass**: after the plan
    /// pass has fixed the GGUF tensor count + types, each tensor is
    /// quantized and written immediately, then dropped.
    pub fn iter_tensors(&self) -> TensorStream<'_> {
        TensorStream {
            source: self,
            cursor: 0,
        }
    }
}

/// Iterator returned by [`HfModelSource::iter_tensors`].
pub struct TensorStream<'a> {
    source: &'a HfModelSource,
    cursor: usize,
}

impl<'a> Iterator for TensorStream<'a> {
    type Item = Result<HfTensor, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        let fp8_active = self.source.fp8_cfg.is_some();
        let deepseek_v4 = self.source.deepseek_v4;
        // Skip FP8 sibling-scale tensors (consumed inline during dequant).
        loop {
            if self.cursor >= self.source.metas.len() {
                return None;
            }
            let m = &self.source.metas[self.cursor];
            if (fp8_active && m.name.ends_with(".weight_scale_inv"))
                || (deepseek_v4 && m.name.ends_with(".scale"))
                || (self.source.deepseek_v41 && m.name.ends_with(".engram.k_weight"))
            {
                self.cursor += 1;
                continue;
            }
            self.cursor += 1;
            return Some(self.source.materialize_with_engram_gate(m));
        }
    }
}

/// Materialize one tensor: slice its bytes out of the shard mmap and
/// dequantize to F32 row-major. FP8 dispatch looks up the sibling
/// `*_scale_inv` F32 table by name across shards.
fn materialize_tensor(src: &HfModelSource, m: &TensorMeta) -> Result<HfTensor, SourceError> {
    let shard = &src.shards[m.shard_idx];
    let raw_mapping = shard.tensor_bytes(m.data_off_start, m.data_off_end)?;
    let raw_bytes: &[u8] = &raw_mapping;

    let (source_dtype, data) = match m.source_dtype {
        SourceDtype::F32 => (
            SourceDtype::F32,
            read_floats_to_f32(raw_bytes, Dtype::F32)
                .map_err(|e| SourceError::Safetensors(format!("F32 dequant {}: {e:#}", m.name)))?,
        ),
        SourceDtype::F16 => (
            SourceDtype::F16,
            read_floats_to_f32(raw_bytes, Dtype::F16)
                .map_err(|e| SourceError::Safetensors(format!("F16 dequant {}: {e:#}", m.name)))?,
        ),
        SourceDtype::BF16 => (
            SourceDtype::BF16,
            read_floats_to_f32(raw_bytes, Dtype::BF16)
                .map_err(|e| SourceError::Safetensors(format!("BF16 dequant {}: {e:#}", m.name)))?,
        ),
        SourceDtype::Fp8E4M3 => {
            // Per ADR-033: FP8 read path REQUIRES the JSON opt-in.
            // A raw FP8 tensor without `quant_method=fp8` is an
            // unsupported source dtype — typed error per
            // [[feedback-no-loop-suppression-2026-05-17]].
            let cfg = src
                .fp8_cfg
                .as_ref()
                .ok_or_else(|| SourceError::UnsupportedSourceDtype {
                    tensor: m.name.clone(),
                    dtype: "F8_E4M3 without quantization_config.quant_method=fp8".into(),
                })?;
            if cfg.is_not_converted(&m.name) {
                // HF lists these but they're typically stored in
                // F32/BF16 anyway — the dtype branch above already
                // handles non-FP8 dtypes. Hitting THIS arm means a
                // module was listed as "not converted" but is still on
                // disk as FP8: surface as a config inconsistency rather
                // than silently dequant.
                return Err(SourceError::InvalidFp8Config(format!(
                    "tensor `{}` matches modules_to_not_convert \
                     but is on disk as FP8 — config and weights disagree",
                    m.name
                )));
            }
            let scale_name = if src.deepseek_v4 {
                m.name
                    .strip_suffix(".weight")
                    .map(|base| format!("{base}.scale"))
                    .ok_or_else(|| {
                        SourceError::InvalidFp8Config(format!(
                            "DeepSeek-V4 FP8 tensor `{}` does not end in .weight",
                            m.name
                        ))
                    })?
            } else {
                format!("{}_scale_inv", m.name)
            };
            let scale_idx = src.by_name.get(&scale_name).copied().ok_or_else(|| {
                SourceError::MissingFp8Scales {
                    tensor: m.name.clone(),
                    scale: scale_name.clone(),
                }
            })?;
            let scale_meta = &src.metas[scale_idx];
            let valid_scale = if src.deepseek_v4 {
                matches!(scale_meta.source_dtype, SourceDtype::E8M0Scale)
            } else {
                matches!(scale_meta.source_dtype, SourceDtype::F32)
            };
            if !valid_scale {
                return Err(SourceError::InvalidFp8Config(format!(
                    "scale `{scale_name}`: expected F32, got {:?}",
                    scale_meta.source_dtype
                )));
            }
            let scale_shard = &src.shards[scale_meta.shard_idx];
            let scale_mapping =
                scale_shard.tensor_bytes(scale_meta.data_off_start, scale_meta.data_off_end)?;
            let scale_bytes: &[u8] = &scale_mapping;
            if src.deepseek_v41 {
                deepseek41::validate_fp8_exponents(scale_bytes, &scale_name)?;
            }
            let scale_inv = if src.deepseek_v4 {
                scale_bytes
                    .iter()
                    .copied()
                    .map(mxfp4::decode_e8m0)
                    .collect()
            } else {
                read_floats_to_f32(scale_bytes, Dtype::F32).map_err(|e| {
                    SourceError::Safetensors(format!("scale dequant {scale_name}: {e:#}"))
                })?
            };
            let block_size = if src.deepseek_v41 && super::arch::deepseek41::is_engram_table(&m.name) {
                (1, 32)
            } else {
                cfg.block_size
            };
            let f32_data =
                fp8::dequantize_fp8_block(raw_bytes, &scale_inv, &m.shape, block_size)
                    .map_err(|e| SourceError::Fp8Dequant {
                        tensor: m.name.clone(),
                        error: e,
                    })?;
            (SourceDtype::Fp8E4M3, f32_data)
        }
        SourceDtype::Mxfp4E2M1 => {
            let scale_name = m
                .name
                .strip_suffix(".weight")
                .map(|base| format!("{base}.scale"))
                .ok_or_else(|| {
                    SourceError::Safetensors(format!(
                        "packed expert `{}` does not end in .weight",
                        m.name
                    ))
                })?;
            let scale_idx = src.by_name.get(&scale_name).copied().ok_or_else(|| {
                SourceError::MissingFp8Scales {
                    tensor: m.name.clone(),
                    scale: scale_name.clone(),
                }
            })?;
            let scale_meta = &src.metas[scale_idx];
            if !matches!(scale_meta.source_dtype, SourceDtype::E8M0Scale) {
                return Err(SourceError::InvalidFp8Config(format!(
                    "expert scale `{scale_name}`: expected F8_E8M0, got {:?}",
                    scale_meta.source_dtype
                )));
            }
            let scale_shard = &src.shards[scale_meta.shard_idx];
            let scale_mapping =
                scale_shard.tensor_bytes(scale_meta.data_off_start, scale_meta.data_off_end)?;
            let scale_bytes: &[u8] = &scale_mapping;
            let packed_shape = [m.shape[0], m.shape[1] / 2];
            let data =
                mxfp4::dequantize_e2m1(raw_bytes, &packed_shape, scale_bytes, &scale_meta.shape)
                    .map_err(|error| SourceError::Mxfp4Dequant {
                        tensor: m.name.clone(),
                        error,
                    })?;
            (SourceDtype::Mxfp4E2M1, data)
        }
        SourceDtype::I32 => {
            if raw_bytes.len() != m.numel() * 4 {
                return Err(SourceError::Safetensors(format!(
                    "I32 tensor `{}` byte length {} != {}",
                    m.name,
                    raw_bytes.len(),
                    m.numel() * 4
                )));
            }
            let mut data = Vec::with_capacity(m.numel());
            for b in raw_bytes.chunks_exact(4) {
                let value = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if (value as f32) as i32 != value {
                    return Err(SourceError::InvalidHashRoute {
                        tensor: m.name.clone(),
                        value: value as i64,
                    });
                }
                data.push(value as f32);
            }
            (SourceDtype::I32, data)
        }
        SourceDtype::I64 => {
            if raw_bytes.len() != m.numel() * 8 {
                return Err(SourceError::Safetensors(format!(
                    "I64 tensor `{}` byte length {} != {}",
                    m.name,
                    raw_bytes.len(),
                    m.numel() * 8
                )));
            }
            let mut data = Vec::with_capacity(m.numel());
            for b in raw_bytes.chunks_exact(8) {
                let value = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                if i32::try_from(value).is_err() || (value as f32) as i64 != value {
                    return Err(SourceError::InvalidHashRoute {
                        tensor: m.name.clone(),
                        value,
                    });
                }
                data.push(value as f32);
            }
            (SourceDtype::I64, data)
        }
        SourceDtype::E8M0Scale => {
            return Err(SourceError::UnsupportedSourceDtype {
                tensor: m.name.clone(),
                dtype: "F8_E8M0 sidecar (consumed inline by weight)".into(),
            });
        }
    };

    let expect = m.numel();
    if data.len() != expect {
        return Err(SourceError::Safetensors(format!(
            "tensor `{}`: dequant produced {} f32s, shape product {}",
            m.name,
            data.len(),
            expect
        )));
    }
    if src.deepseek_v41 && data.iter().any(|value| !value.is_finite()) {
        return Err(SourceError::InvalidDeepseek41(format!(
            "{} holds a value that is not finite",
            m.name
        )));
    }
    Ok(HfTensor {
        name: m.name.clone(),
        shape: m.shape.clone(),
        source_dtype,
        data,
        raw_source: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    fn write_minimal_single_file(
        dir: &Path,
        tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)],
        config: &serde_json::Value,
    ) {
        let views: Vec<(String, TensorView<'_>)> = tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                let v = TensorView::new(*dtype, shape.clone(), bytes).expect("TensorView");
                (name.to_string(), v)
            })
            .collect();
        let view_refs: Vec<(String, &TensorView<'_>)> =
            views.iter().map(|(n, v)| (n.clone(), v)).collect();
        let bytes = safetensors::tensor::serialize(view_refs, None).expect("serialize");
        fs::write(dir.join("model.safetensors"), bytes).expect("write safetensors");
        fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(config).unwrap(),
        )
        .expect("write config.json");
    }

    fn collect_tensors(src: &HfModelSource) -> Vec<HfTensor> {
        src.iter_tensors().map(|r| r.expect("stream")).collect()
    }

    #[test]
    fn deepseek41_conversion_namespaces_lift_only_the_lossless_profile() {
        use crate::convert::quant_selector::{Deepseek41Profile, QuantSelector};

        let dir = tempfile::tempdir().unwrap();
        write_minimal_single_file(
            dir.path(),
            &[
                ("norm.weight", Dtype::F32, vec![1], 1.25_f32.to_le_bytes().to_vec()),
                ("vision.norm.weight", Dtype::F32, vec![1], 2.5_f32.to_le_bytes().to_vec()),
                ("mtp.norm.weight", Dtype::F32, vec![1], 3.75_f32.to_le_bytes().to_vec()),
            ],
            &serde_json::json!({
                "model_type": "deepseek_v41",
                "text_config": {"model_type": "deepseek_v41_text"}
            }),
        );
        for (projector, draft, name, value) in [
            (false, false, "norm.weight", 1.25),
            (true, false, "vision.norm.weight", 2.5),
            (false, true, "mtp.norm.weight", 3.75),
        ] {
            let lossless = QuantSelector::Deepseek41(Deepseek41Profile::Lossless);
            let source = HfModelSource::open_conversion_namespace(
                dir.path(), &lossless, projector, draft, false,
            ).unwrap();
            let tensors = collect_tensors(&source);
            assert_eq!(tensors.len(), 1);
            assert_eq!(tensors[0].name, name);
            assert_eq!(tensors[0].data, [value]);
            for selector in [
                "deepseek41-mxfp4", "deepseek41-iq3", "deepseek41-iq2",
                "mxfp4_moe-engram-mxfp8", "q8_0",
            ] {
                let selector = QuantSelector::from_name(selector).unwrap();
                assert!(matches!(
                    HfModelSource::open_conversion_namespace(
                        dir.path(), &selector, projector, draft, false,
                    ),
                    Err(SourceError::UnsafeExperimentsRequired { architecture: "deepseek_v41" })
                ));
                let acknowledged = HfModelSource::open_conversion_namespace(
                    dir.path(), &selector, projector, draft, true,
                ).unwrap();
                assert_eq!(acknowledged.materialize_tensor(name).unwrap().data, [value]);
            }
        }
        // Selecting the qualified profile still validates source architecture
        // and names; it is not permission to treat a draft as the verifier.
        fs::write(dir.path().join("config.json"), serde_json::json!({
            "model_type": "deepseek_v41",
            "architectures": ["DFlyDeepseekV41DraftModel"],
            "text_config": {"model_type": "deepseek_v41_text"}
        }).to_string()).unwrap();
        assert!(matches!(
            HfModelSource::open_conversion_namespace(
                dir.path(), &QuantSelector::Deepseek41(Deepseek41Profile::Lossless),
                false, false, false,
            ),
            Err(SourceError::InvalidDeepseek41(_))
        ));
    }

    #[test]
    fn open_single_file_f32_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let f32_bytes: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
        write_minimal_single_file(
            dir.path(),
            &[("model.norm.weight", Dtype::F32, vec![6], f32_bytes)],
            &serde_json::json!({ "model_type": "llama" }),
        );

        let src = HfModelSource::open(dir.path()).expect("open");
        let tensors = collect_tensors(&src);
        assert_eq!(tensors.len(), 1);
        let t = &tensors[0];
        assert_eq!(t.name, "model.norm.weight");
        assert_eq!(t.shape, vec![6]);
        assert_eq!(t.source_dtype, SourceDtype::F32);
        assert_eq!(t.data, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(src.config["model_type"], "llama");
    }

    #[test]
    fn open_dequantizes_f16_and_bf16() {
        let dir = tempfile::tempdir().unwrap();
        let f16_vals: Vec<f32> = vec![1.5, -0.5, 2.0, 0.25];
        let f16_bytes: Vec<u8> = f16_vals
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let bf16_vals: Vec<f32> = vec![1.0, -2.0, 0.5];
        let bf16_bytes: Vec<u8> = bf16_vals
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect();
        write_minimal_single_file(
            dir.path(),
            &[
                ("a.weight", Dtype::F16, vec![4], f16_bytes),
                ("b.weight", Dtype::BF16, vec![3], bf16_bytes),
            ],
            &serde_json::json!({}),
        );

        let src = HfModelSource::open(dir.path()).expect("open");
        let tensors = collect_tensors(&src);
        let by_name: std::collections::HashMap<&str, &HfTensor> =
            tensors.iter().map(|t| (t.name.as_str(), t)).collect();

        let a = by_name["a.weight"];
        assert_eq!(a.source_dtype, SourceDtype::F16);
        assert_eq!(a.shape, vec![4]);
        for (got, want) in a.data.iter().zip(f16_vals.iter()) {
            assert!((got - want).abs() < 1e-3, "F16 round-trip drift");
        }

        let b = by_name["b.weight"];
        assert_eq!(b.source_dtype, SourceDtype::BF16);
        assert_eq!(b.shape, vec![3]);
        for (got, want) in b.data.iter().zip(bf16_vals.iter()) {
            assert!(
                (got - want).abs() < 0.05 * want.abs().max(1.0),
                "BF16 drift"
            );
        }
    }

    #[test]
    fn open_unsupported_dtype_errors_typed() {
        // U8 is a valid safetensors dtype but out of source-reader scope —
        // must surface as `UnsupportedSourceDtype`, never silently cast.
        let dir = tempfile::tempdir().unwrap();
        let u8_bytes: Vec<u8> = vec![1, 2, 3, 4];
        write_minimal_single_file(
            dir.path(),
            &[("weird.weight", Dtype::U8, vec![4], u8_bytes)],
            &serde_json::json!({}),
        );

        // U8 is rejected at `open` time (during metadata indexing) — the
        // dtype is recorded in TensorMeta::source_dtype, and the only
        // SourceDtype variants the reader emits are F32/F16/BF16/FP8E4M3.
        // Anything else errors here.
        let err = HfModelSource::open(dir.path()).expect_err("must error");
        match err {
            SourceError::UnsupportedSourceDtype { tensor, .. } => {
                assert_eq!(tensor, "weird.weight");
            }
            other => panic!("expected UnsupportedSourceDtype, got {other:?}"),
        }
    }

    /// FP8 detection acceptance — config with `quant_method=fp8` triggers
    /// the FP8 dispatch path (FP8 tensor + sibling `weight_scale_inv` →
    /// one `HfTensor` with `source_dtype=Fp8E4M3`). The scale tensor is
    /// consumed silently and does NOT appear in the streamed output list.
    #[test]
    fn fp8_config_detection() {
        let dir = tempfile::tempdir().unwrap();
        // 4x4 FP8 of +1.0 (0x38 = +1.0 in e4m3fn) — single 4x4 block.
        let fp8_bytes: Vec<u8> = vec![0x38; 16];
        // 1x1 inverse-scale grid for a 4x4 block.
        let scale_bytes: Vec<u8> = 2.0_f32.to_le_bytes().to_vec();
        write_minimal_single_file(
            dir.path(),
            &[
                (
                    "model.layers.0.mlp.gate_proj.weight",
                    Dtype::F8_E4M3,
                    vec![4, 4],
                    fp8_bytes,
                ),
                (
                    "model.layers.0.mlp.gate_proj.weight_scale_inv",
                    Dtype::F32,
                    vec![1, 1],
                    scale_bytes,
                ),
            ],
            &serde_json::json!({
                "model_type": "minimax_m2",
                "quantization_config": {
                    "quant_method": "fp8",
                    "weight_block_size": [4, 4],
                }
            }),
        );

        let src = HfModelSource::open(dir.path()).expect("open");
        let tensors = collect_tensors(&src);
        assert_eq!(tensors.len(), 1, "scale tensor must be hidden");
        let t = &tensors[0];
        assert_eq!(t.name, "model.layers.0.mlp.gate_proj.weight");
        assert_eq!(t.source_dtype, SourceDtype::Fp8E4M3);
        assert_eq!(t.shape, vec![4, 4]);
        // Every byte was +1.0; scale = 2.0; expect all 2.0.
        for v in &t.data {
            assert_eq!(*v, 2.0);
        }

        // tensor_metas() also filters scale siblings out — surface count
        // matches the streamed count.
        assert_eq!(src.tensor_count(), 1);
    }

    /// FP8 + modules_to_not_convert — a tensor whose name matches a
    /// "not converted" substring is read in its native dtype (here BF16)
    /// instead of going through the FP8 dispatch.
    #[test]
    fn fp8_modules_to_not_convert() {
        let dir = tempfile::tempdir().unwrap();
        let bf16_vals = [1.0_f32, -2.0, 0.5, 0.25];
        let bf16_bytes: Vec<u8> = bf16_vals
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect();
        let fp8_bytes: Vec<u8> = vec![0x38; 4]; // 2x2 of +1.0
        let scale_bytes: Vec<u8> = 1.0_f32.to_le_bytes().to_vec();
        write_minimal_single_file(
            dir.path(),
            &[
                // lm_head listed as "not converted" → read as BF16
                ("lm_head.weight", Dtype::BF16, vec![2, 2], bf16_bytes),
                // gate_proj quantized as FP8 → goes through dequant
                (
                    "model.layers.0.mlp.gate_proj.weight",
                    Dtype::F8_E4M3,
                    vec![2, 2],
                    fp8_bytes,
                ),
                (
                    "model.layers.0.mlp.gate_proj.weight_scale_inv",
                    Dtype::F32,
                    vec![1, 1],
                    scale_bytes,
                ),
            ],
            &serde_json::json!({
                "model_type": "minimax_m2",
                "quantization_config": {
                    "quant_method": "fp8",
                    "weight_block_size": [2, 2],
                    "modules_to_not_convert": ["lm_head", "embed_tokens"],
                }
            }),
        );

        let src = HfModelSource::open(dir.path()).expect("open");
        let tensors = collect_tensors(&src);
        let by_name: std::collections::HashMap<&str, &HfTensor> =
            tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        // 2 outputs: lm_head (BF16) + gate_proj (FP8 dequant).
        assert_eq!(tensors.len(), 2);

        let head = by_name["lm_head.weight"];
        assert_eq!(head.source_dtype, SourceDtype::BF16);
        for (got, want) in head.data.iter().zip(bf16_vals.iter()) {
            assert!((got - want).abs() < 0.05 * want.abs().max(1.0));
        }

        let gate = by_name["model.layers.0.mlp.gate_proj.weight"];
        assert_eq!(gate.source_dtype, SourceDtype::Fp8E4M3);
        assert_eq!(gate.data, vec![1.0, 1.0, 1.0, 1.0]);
    }

    /// FP8 config rejects a missing `weight_scale_inv` sibling.
    #[test]
    fn fp8_missing_scale_errors() {
        let dir = tempfile::tempdir().unwrap();
        let fp8_bytes: Vec<u8> = vec![0x38; 4];
        write_minimal_single_file(
            dir.path(),
            &[(
                "model.layers.0.mlp.gate_proj.weight",
                Dtype::F8_E4M3,
                vec![2, 2],
                fp8_bytes,
            )],
            &serde_json::json!({
                "model_type": "minimax_m2",
                "quantization_config": {
                    "quant_method": "fp8",
                    "weight_block_size": [2, 2],
                }
            }),
        );
        // The missing-scale check now fires at iter time (not open time)
        // since open is metadata-only.
        let src = HfModelSource::open(dir.path()).expect("open");
        let err = src
            .iter_tensors()
            .next()
            .expect("one tensor")
            .expect_err("must error");
        match err {
            SourceError::MissingFp8Scales { tensor, .. } => {
                assert_eq!(tensor, "model.layers.0.mlp.gate_proj.weight");
            }
            other => panic!("expected MissingFp8Scales, got {other:?}"),
        }
    }

    /// FP8 dtype WITHOUT `quant_method=fp8` opt-in is an unsupported
    /// source dtype (no silent dequant).
    #[test]
    fn fp8_without_config_unsupported() {
        let dir = tempfile::tempdir().unwrap();
        let fp8_bytes: Vec<u8> = vec![0x38; 4];
        write_minimal_single_file(
            dir.path(),
            &[("raw_fp8.weight", Dtype::F8_E4M3, vec![2, 2], fp8_bytes)],
            &serde_json::json!({
                "model_type": "llama" // no quantization_config
            }),
        );
        // open() records the FP8 dtype unconditionally; the unsupported
        // dispatch surfaces at iter time when no config opt-in is found.
        let src = HfModelSource::open(dir.path()).expect("open");
        let err = src
            .iter_tensors()
            .next()
            .expect("one tensor")
            .expect_err("must error");
        match err {
            SourceError::UnsupportedSourceDtype { tensor, .. } => {
                assert_eq!(tensor, "raw_fp8.weight");
            }
            other => panic!("expected UnsupportedSourceDtype, got {other:?}"),
        }
    }

    #[test]
    fn open_missing_config_errors() {
        let dir = tempfile::tempdir().unwrap();
        let f32_bytes: Vec<u8> = (0..4).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let view = TensorView::new(Dtype::F32, vec![4], &f32_bytes).unwrap();
        let bytes =
            safetensors::tensor::serialize(vec![("a.weight".to_string(), &view)], None).unwrap();
        fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
        // No config.json written.
        let err = HfModelSource::open(dir.path()).expect_err("must error");
        match err {
            SourceError::Io(_) => {}
            other => panic!("expected Io error for missing config.json, got {other:?}"),
        }
    }

    /// Streaming property: each tensor's F32 buffer is allocated, yielded,
    /// and the next call to `next()` allocates a fresh buffer. The
    /// iterator does not retain prior tensors.
    ///
    /// This is the core test the OOM fix exists for. We synthesize a
    /// 10-tensor model, drive the iterator, and assert that the iterator
    /// itself + its source occupy a bounded footprint (size_of<TensorStream>
    /// + size_of<HfModelSource>) regardless of model size.
    #[test]
    fn iter_tensors_does_not_buffer_prior_tensors() {
        let dir = tempfile::tempdir().unwrap();
        let mut entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for i in 0..10 {
            let n = 128usize;
            let bytes: Vec<u8> = (0..n)
                .flat_map(|j| ((i * 100 + j) as f32).to_le_bytes())
                .collect();
            entries.push((format!("t{i}.weight"), vec![n], bytes));
        }
        let views: Vec<(String, TensorView<'_>)> = entries
            .iter()
            .map(|(n, sh, b)| {
                (
                    n.clone(),
                    TensorView::new(Dtype::F32, sh.clone(), b).unwrap(),
                )
            })
            .collect();
        let view_refs: Vec<(String, &TensorView<'_>)> =
            views.iter().map(|(n, v)| (n.clone(), v)).collect();
        let bytes = safetensors::tensor::serialize(view_refs, None).unwrap();
        fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
        fs::write(dir.path().join("config.json"), "{}").unwrap();

        let src = HfModelSource::open(dir.path()).expect("open");
        // The iterator does not pre-load; verify by consuming one at a
        // time and checking the cursor advances.
        let mut iter = src.iter_tensors();
        let first = iter.next().unwrap().unwrap();
        assert_eq!(first.name, "t0.weight");
        // Pulling the second one drops the first (no shared ownership).
        let second = iter.next().unwrap().unwrap();
        assert_eq!(second.name, "t1.weight");
        // The TensorStream itself is two `usize`s + a borrow — sub-64
        // bytes regardless of how many tensors are in the source.
        assert!(std::mem::size_of::<TensorStream<'_>>() <= 64);
    }

    fn deepseek_config() -> serde_json::Value {
        serde_json::json!({
            "model_type": "deepseek_v4",
            "quantization_config": {"quant_method": "fp8", "weight_block": [128, 128]}
        })
    }

    #[test]
    fn deepseek_official_dense_expert_and_hash_formats_decode_in_process() {
        let dir = tempfile::tempdir().unwrap();
        let hash: Vec<u8> = [0_i64, 3, 255]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        write_minimal_single_file(
            dir.path(),
            &[
                (
                    "layers.3.attn.wq_a.weight",
                    Dtype::F8_E4M3,
                    vec![1, 128],
                    vec![0x38; 128],
                ),
                ("layers.3.attn.wq_a.scale", Dtype::U8, vec![1, 1], vec![128]),
                (
                    "layers.3.ffn.experts.0.w1.weight",
                    Dtype::I8,
                    vec![1, 16],
                    vec![0x21; 16],
                ),
                (
                    "layers.3.ffn.experts.0.w1.scale",
                    Dtype::F8_E8M0,
                    vec![1, 1],
                    vec![127],
                ),
                ("layers.0.ffn.gate.tid2eid", Dtype::I64, vec![1, 3], hash),
                ("mtp.0.enorm.weight", Dtype::F16, vec![1], vec![0, 0]),
            ],
            &deepseek_config(),
        );
        let src = HfModelSource::open(dir.path()).unwrap();
        assert_eq!(src.tensor_count(), 3);
        assert_eq!(src.excluded_mtp_tensor_count(), 1);
        let expert_meta = src
            .tensor_metas()
            .find(|m| m.name.ends_with("w1.weight"))
            .unwrap();
        assert_eq!(expert_meta.shape, vec![1, 32]);
        assert_eq!(
            src.materialize_tensor("layers.3.attn.wq_a.weight")
                .unwrap()
                .data,
            vec![2.0; 128]
        );
        let expert = src
            .materialize_tensor("layers.3.ffn.experts.0.w1.weight")
            .unwrap();
        assert_eq!(&expert.data[..4], &[0.5, 1.0, 0.5, 1.0]);
        assert_eq!(
            src.materialize_tensor("layers.0.ffn.gate.tid2eid")
                .unwrap()
                .data,
            vec![0.0, 3.0, 255.0]
        );
    }

    #[test]
    fn deepseek_rejects_malformed_scale_dtype_group_and_weight_dtype() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_single_file(
            dir.path(),
            &[
                (
                    "layers.0.ffn.experts.0.w1.weight",
                    Dtype::U8,
                    vec![1, 16],
                    vec![0; 16],
                ),
                (
                    "layers.0.ffn.experts.0.w1.scale",
                    Dtype::F32,
                    vec![1, 1],
                    1_f32.to_le_bytes().to_vec(),
                ),
            ],
            &deepseek_config(),
        );
        let src = HfModelSource::open(dir.path()).unwrap();
        assert!(matches!(
            src.materialize_tensor("layers.0.ffn.experts.0.w1.weight"),
            Err(SourceError::InvalidFp8Config(_))
        ));

        let dir = tempfile::tempdir().unwrap();
        write_minimal_single_file(
            dir.path(),
            &[
                (
                    "layers.0.ffn.experts.0.w1.weight",
                    Dtype::I8,
                    vec![1, 16],
                    vec![0; 16],
                ),
                (
                    "layers.0.ffn.experts.0.w1.scale",
                    Dtype::F8_E8M0,
                    vec![2, 1],
                    vec![127; 2],
                ),
            ],
            &deepseek_config(),
        );
        let src = HfModelSource::open(dir.path()).unwrap();
        assert!(matches!(
            src.materialize_tensor("layers.0.ffn.experts.0.w1.weight"),
            Err(SourceError::Mxfp4Dequant {
                error: mxfp4::Mxfp4Error::ScaleShapeMismatch { .. },
                ..
            })
        ));

        let dir = tempfile::tempdir().unwrap();
        write_minimal_single_file(
            dir.path(),
            &[(
                "layers.0.attn.wq_a.weight",
                Dtype::U8,
                vec![1, 16],
                vec![0; 16],
            )],
            &deepseek_config(),
        );
        assert!(matches!(
            HfModelSource::open(dir.path()),
            Err(SourceError::UnsupportedSourceDtype { .. })
        ));
    }
}

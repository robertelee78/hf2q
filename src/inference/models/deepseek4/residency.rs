//! Role-aware DeepSeek-V4 weight residency.
//!
//! Elementwise kernels consume F32; hash routing remains I32. Flash-1017
//! also prepares the grouped output and exact served projection weights.

mod compact;
mod restored;
pub(super) use restored::for_rows;
pub(crate) use restored::{output_stays_packed, WORKSPACE as RESTORED_WORKSPACE};

use std::collections::HashMap;

use mlx_native::gguf::GgufFile;
use mlx_native::ops::deepseek41_served_linear::DeepSeek41DecodeWeights;
use mlx_native::ops::quantized_matmul_ggml::GgmlType;
use mlx_native::{DType, MlxBuffer, MlxDevice, MlxError};
use thiserror::Error;

use super::weights::{validate_tensor_catalog, TensorRole, WeightCatalogError};
use super::Deepseek4Config;
use crate::inference::models::route_default::Resolved;
use crate::serve::startup_progress::{load_stage, load_tensors, LoadStage};

#[derive(Debug, Error)]
pub enum WeightResidencyError {
    #[error("DeepSeek-V4.1 requires separate CPU Engram ownership, not 0731 residency")]
    UnsupportedVariant,
    #[error(transparent)]
    Catalog(#[from] WeightCatalogError),
    #[error("hf2q cannot run {name} stored as {actual:?}")]
    StorageType {
        name: String,
        role: TensorRole,
        actual: GgmlType,
    },
    #[error("failed to make DeepSeek-V4 tensor '{name}' resident: {source}")]
    Load {
        name: String,
        #[source]
        source: MlxError,
    },
    #[error("resident tensor '{name}' has dtype {actual}, expected {expected}")]
    LoadedDtype {
        name: String,
        expected: DType,
        actual: DType,
    },
    #[error("resident tensor '{name}' uses {actual} bytes, expected {expected}")]
    LoadedBytes {
        name: String,
        expected: u64,
        actual: u64,
    },
    #[error("resident-byte accounting overflowed while adding tensor '{name}'")]
    ByteOverflow { name: String },
    #[error("tensor '{name}' disappeared after exact catalog validation")]
    MissingAfterCatalog { name: String },
}

#[derive(Debug, Error, Eq, PartialEq)]
pub enum WeightLookupError {
    #[error("DeepSeek-V4 tensor '{name}' is not resident")]
    Missing { name: String },
    #[error("DeepSeek-V4 tensor '{name}' has role {actual:?}, requested {expected:?}")]
    RoleMismatch {
        name: String,
        expected: TensorRole,
        actual: TensorRole,
    },
}

struct ResidentTensor {
    role: TensorRole,
    encoded_type: GgmlType,
    ggml_type: GgmlType,
    projection_type: GgmlType,
    shape: Vec<usize>,
    buffer: MlxBuffer,
    decode: Option<DeepSeek41DecodeWeights>,
    /// What the GPU restores into `buffer` right before each use.
    stored: Option<MlxBuffer>,
}

/// Kernel family of the few-row (`m <= 8`) F16 and Q8_0 products one model
/// issues. Chosen once at model load, so the serial, joint-decode, prefill
/// and verifier graphs of a process share one family. Both families produce
/// the same bits; they differ in how many dispatches and weight reads a
/// joint step costs.
///
/// `Default` is [`Self::Stock`], the family fixtures build with; the serving
/// default is [`Self::resolve`] of an unset switch ([`Self::RowExact`]).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MatvecKernels {
    /// The routes of every release through v0.1.29 (kill switch): the F16
    /// `m = 1` matvec (L9) with tiled kernels above it, the canonical GGUF
    /// matvec family (Q8_0 NR2) for block storage; independent F16 rows run
    /// one dispatch per row.
    #[default]
    Stock,
    /// mlx-native `row_exact_matvec_stock` where it reproduces the stock
    /// route bitwise: F16 at `m = 1` and independent F16 rows, Q8_0 at
    /// `m <= 8` and Q8_0 grouped output-A at `rows <= 8` while the stock Q8_0
    /// route at that width is the NR2 matvec (not under
    /// `HF2Q_Q8_0_MV_NR2=0`, nor at 2..=8 rows under `HF2Q_DECODE_MV_EXT=1`;
    /// those products keep the stock route). One dispatch reads the weights
    /// once for all rows, and every row is the stock one-row result.
    RowExact,
}

impl MatvecKernels {
    /// Process switch read by [`Self::from_env`].
    pub const ENV: &'static str = "HF2Q_DEEPSEEK_ROW_EXACT_MATVEC";

    /// `HF2Q_DEEPSEEK_ROW_EXACT_MATVEC`: unset or `1` selects
    /// [`Self::RowExact`] (the release-gate family), `0` [`Self::Stock`]
    /// (kill switch); anything else is an error.
    pub(crate) fn from_env() -> anyhow::Result<Resolved<Self>> {
        Self::resolve(std::env::var_os(Self::ENV).as_deref())
    }

    /// Resolution rule of [`Self::from_env`].
    pub(crate) fn resolve(value: Option<&std::ffi::OsStr>) -> anyhow::Result<Resolved<Self>> {
        super::route_defaults::resolve_zero_one(Self::ENV, value, Self::Stock, Self::RowExact)
    }
}

pub struct RawMatrixRef<'a> {
    pub buffer: &'a MlxBuffer,
    pub ggml_type: GgmlType,
    pub shape: &'a [usize],
    /// The owning model's few-row kernel family.
    pub matvec: MatvecKernels,
}

pub struct Deepseek4Weights {
    tensors: HashMap<String, ResidentTensor>,
    resident_bytes: u64,
    file_backed_bytes: u64,
    anonymous_bytes: u64,
    mapped_segment_count: usize,
    matvec: MatvecKernels,
    _device: MlxDevice,
}

impl Deepseek4Weights {
    /// Validate the complete verifier catalog, then load each tensor according
    /// to its runtime role. No allocation occurs before catalog and storage
    /// types have both passed validation.
    pub fn load_from_gguf(
        gguf: &GgufFile,
        cfg: &Deepseek4Config,
        device: MlxDevice,
    ) -> Result<Self, WeightResidencyError> {
        if !matches!(cfg.variant, super::Deepseek4Variant::V4Flash0731) {
            return Err(WeightResidencyError::UnsupportedVariant);
        }
        Self::load_resident(gguf, cfg, device, HashMap::new())
    }

    /// `stored_dense` keeps quantized projections as the file holds them, for
    /// hosts without room for their expanded copies. `restores` says that the
    /// caller goes on to [`Self::restored`], so grouped ones may stay as well.
    pub(super) fn load_flash1017(
        gguf: GgufFile,
        cfg: &Deepseek4Config,
        device: MlxDevice,
        stored_dense: bool,
        restores: bool,
    ) -> Result<(Self, GgufFile), WeightResidencyError> {
        if !matches!(cfg.variant, super::Deepseek4Variant::V41Flash1017(_))
            || !gguf.is_tensor_excluded(super::engram::reader::ENGRAM_TABLE_NAME)
        {
            return Err(WeightResidencyError::UnsupportedVariant);
        }
        // A replaced matrix is read before mapping, so that its stored form
        // never occupies memory beside the copy the kernels use.
        load_stage(LoadStage::WeightPreparation);
        let mut copies = HashMap::new();
        for spec in validate_tensor_catalog(&gguf, cfg)? {
            let Some(info) = gguf.tensor_info(&spec.name) else {
                continue;
            };
            if gguf.is_tensor_excluded(&spec.name) || !replaced(&spec, info, stored_dense) {
                continue;
            }
            let packed = restores
                && output_stays_packed(&gguf, &spec.name).map_err(|source| {
                    WeightResidencyError::Load { name: spec.name.clone(), source }
                })?;
            if packed {
                continue;
            }
            let layout = served_type(&spec).expect("a replaced matrix has a layout");
            let copy = gguf.load_tensor_f32(&spec.name, &device).and_then(|mut wide| {
                if source_quantized(&spec.name, info.ggml_type) {
                    let restored = restore(wide.as_mut_slice()?, info.ggml_type);
                    // A fine-tuned matrix has left the checkpoint's grid. Keep
                    // the publisher's own form, which the general kernels read.
                    if !restored && !always_expanded(&spec) {
                        return Ok(None);
                    }
                }
                // Kernels read F16 as well, at half the width of an F32 copy
                // that cannot be packed.
                if from_mxfp8(&spec.name)
                    && info.ggml_type == GgmlType::F16
                    && !always_expanded(&spec)
                    && !compact::exact(wide.as_slice()?)
                {
                    return Ok(None);
                }
                Ok(Some(match layout {
                    GgmlType::BF16 => narrow(&device, &wide)?,
                    _ => wide,
                }))
            });
            let copy = copy.map_err(|source| WeightResidencyError::Load {
                name: spec.name.clone(),
                source,
            })?;
            if let Some(copy) = copy {
                copies.insert(spec.name, copy);
            }
        }
        let names: Vec<&str> = copies.keys().map(String::as_str).collect();
        let gguf = gguf.with_tensor_exclusions(&names).map_err(|source| WeightResidencyError::Load {
            name: "GGUF tensor data".to_string(),
            source,
        })?;
        Ok((Self::load_resident(&gguf, cfg, device, copies)?, gguf))
    }

    fn load_resident(
        gguf: &GgufFile,
        cfg: &Deepseek4Config,
        device: MlxDevice,
        mut copies: HashMap<String, MlxBuffer>,
    ) -> Result<Self, WeightResidencyError> {
        let flash = matches!(cfg.variant, super::Deepseek4Variant::V41Flash1017(_));
        load_stage(LoadStage::WeightCatalog);
        let mut specs = validate_tensor_catalog(gguf, cfg)?;
        if flash {
            specs.retain(|spec| spec.name != super::engram::reader::ENGRAM_TABLE_NAME);
        }
        for spec in &specs {
            let info = gguf.tensor_info(&spec.name).ok_or_else(|| {
                WeightResidencyError::MissingAfterCatalog {
                    name: spec.name.clone(),
                }
            })?;
            validate_storage_type(&spec.name, spec.role, info.ggml_type)?;
        }

        let mut tensors = HashMap::with_capacity(specs.len());
        let mut resident_bytes = 0_u64;
        let mut file_backed_bytes = 0_u64;
        let mut anonymous_bytes = 0_u64;
        let map_raw_weights = std::env::var("HF2Q_DEEPSEEK_MMAP_WEIGHTS").as_deref() != Ok("0");
        load_stage(LoadStage::WeightMapping);
        let mapped_tensor_data = map_raw_weights
            .then(|| {
                gguf.map_tensor_data(&device)
                    .map_err(|source| WeightResidencyError::Load {
                        name: "GGUF tensor data".to_string(),
                        source,
                    })
            })
            .transpose()?;
        let mapped_segment_count = mapped_tensor_data
            .as_ref()
            .map_or(0, |mapping| mapping.segment_count());
        let total_tensors = specs.len() as u64;
        load_tensors(LoadStage::WeightResidency, 0, Some(total_tensors));
        for (index, spec) in specs.into_iter().enumerate() {
            let info = gguf.tensor_info(&spec.name).ok_or_else(|| {
                WeightResidencyError::MissingAfterCatalog {
                    name: spec.name.clone(),
                }
            })?;
            // Every publisher's dense matrices reach the same packed kernels.
            let copy = copies.remove(&spec.name);
            let expand = copy.is_some();
            let layout = served_type(&spec).filter(|_| expand);
            let buffer = match spec.role {
                _ if expand => copy.expect("a replaced matrix"),
                TensorRole::RawMatrix | TensorRole::IntegerLookupI32 if map_raw_weights => {
                    mapped_tensor_data
                        .as_ref()
                        .expect("mapped tensor data exists when mmap weights are enabled")
                        .load_tensor(&spec.name)
                        .map_err(|source| WeightResidencyError::Load {
                            name: spec.name.clone(),
                            source,
                        })?
                }
                TensorRole::RawMatrix | TensorRole::IntegerLookupI32 => gguf
                    .load_tensor(&spec.name, &device)
                    .map_err(|source| WeightResidencyError::Load {
                        name: spec.name.clone(),
                        source,
                    })?,
                TensorRole::ElementwiseF32 => {
                    gguf.load_tensor_f32(&spec.name, &device)
                        .map_err(|source| WeightResidencyError::Load {
                            name: spec.name.clone(),
                            source,
                        })?
                }
            };
            if !expand {
                validate_loaded_buffer(&spec.name, spec.role, info.byte_len, &buffer)?;
            }
            // convert.py rounds the FP8 grouped projection to BF16 on load.
            // The lossless file keeps all F32 values, including subnormals.
            let (buffer, ggml_type) = if flash
                && spec.name.ends_with(".attn_output_a.weight")
                && info.ggml_type == GgmlType::F32
            {
                let rounded = output_a_bf16(&device, &buffer).map_err(|source| {
                    WeightResidencyError::Load {
                        name: spec.name.clone(),
                        source,
                    }
                })?;
                (rounded, GgmlType::BF16)
            } else if let Some(ty) = layout {
                (buffer, ty)
            } else {
                (buffer, info.ggml_type)
            };
            let bytes = u64::try_from(buffer.data_byte_len()).map_err(|_| {
                WeightResidencyError::ByteOverflow {
                    name: spec.name.clone(),
                }
            })?;
            resident_bytes = resident_bytes.checked_add(bytes).ok_or_else(|| {
                WeightResidencyError::ByteOverflow {
                    name: spec.name.clone(),
                }
            })?;
            if buffer.is_file_backed() {
                file_backed_bytes = file_backed_bytes.checked_add(bytes).ok_or_else(|| {
                    WeightResidencyError::ByteOverflow {
                        name: spec.name.clone(),
                    }
                })?;
            } else {
                anonymous_bytes = anonymous_bytes.checked_add(bytes).ok_or_else(|| {
                    WeightResidencyError::ByteOverflow {
                        name: spec.name.clone(),
                    }
                })?;
            }
            let encoded_type = if expand && spec.name.ends_with(".attn_output_a.weight") {
                GgmlType::F32
            } else {
                info.ggml_type
            };
            tensors.insert(
                spec.name,
                ResidentTensor {
                    role: spec.role,
                    // Restored source values, whatever the file stored.
                    encoded_type,
                    ggml_type,
                    projection_type: ggml_type,
                    shape: info.shape.clone(),
                    buffer,
                    decode: None,
                    stored: None,
                },
            );
            let completed = index as u64 + 1;
            if completed % 32 == 0 || completed == total_tensors {
                load_tensors(LoadStage::WeightResidency, completed, Some(total_tensors));
            }
        }
        Ok(Self {
            tensors,
            resident_bytes,
            file_backed_bytes,
            anonymous_bytes,
            mapped_segment_count,
            matvec: MatvecKernels::Stock,
            _device: device,
        })
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Sum of logical Metal tensor bytes including expanded elementwise
    /// state and auxiliary decode planes, excluding page-alignment padding.
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Immutable raw weight bytes served directly from the GGUF mapping.
    pub fn file_backed_bytes(&self) -> u64 {
        self.file_backed_bytes
    }

    /// Weight bytes copied or expanded into anonymous Metal allocations.
    pub fn anonymous_bytes(&self) -> u64 {
        self.anonymous_bytes
    }

    /// Number of shared Metal resources spanning the file-backed tensors.
    pub fn mapped_segment_count(&self) -> usize {
        self.mapped_segment_count
    }

    /// Drop the source head once its served form exists. Nothing reads it
    /// afterwards; a file-backed one frees nothing.
    pub(super) fn release_head(&mut self) {
        let Some(head) = self.tensors.remove("output.weight") else {
            return;
        };
        let bytes = head.buffer.data_byte_len() as u64;
        self.resident_bytes -= bytes;
        if head.buffer.is_file_backed() {
            self.file_backed_bytes -= bytes;
        } else {
            self.anonymous_bytes -= bytes;
        }
    }

    /// Select the few-row kernel family; the model loader calls this once,
    /// before any graph is built.
    pub fn set_matvec_kernels(&mut self, matvec: MatvecKernels) {
        self.matvec = matvec;
    }

    pub fn tensor(
        &self,
        name: &str,
        expected: TensorRole,
    ) -> Result<&MlxBuffer, WeightLookupError> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| WeightLookupError::Missing {
                name: name.to_string(),
            })?;
        if entry.role != expected {
            return Err(WeightLookupError::RoleMismatch {
                name: name.to_string(),
                expected,
                actual: entry.role,
            });
        }
        Ok(&entry.buffer)
    }

    pub fn raw_matrix(&self, name: &str) -> Result<&MlxBuffer, WeightLookupError> {
        self.tensor(name, TensorRole::RawMatrix)
    }

    pub fn raw_matrix_ref(&self, name: &str) -> Result<RawMatrixRef<'_>, WeightLookupError> {
        Ok(self.projection_ref(name)?.0)
    }

    pub(super) fn decode_weights(&self, name: &str) -> Option<&DeepSeek41DecodeWeights> {
        self.tensors.get(name)?.decode.as_ref()
    }

    /// The storage type alone cannot distinguish compacted MXFP8 from a
    /// native BF16 control. Preserve the source reduction independently.
    pub(super) fn projection_ref(
        &self,
        name: &str,
    ) -> Result<(RawMatrixRef<'_>, GgmlType), WeightLookupError> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| WeightLookupError::Missing {
                name: name.to_string(),
            })?;
        if entry.role != TensorRole::RawMatrix {
            return Err(WeightLookupError::RoleMismatch {
                name: name.to_string(),
                expected: TensorRole::RawMatrix,
                actual: entry.role,
            });
        }
        Ok((
            RawMatrixRef {
                buffer: &entry.buffer,
                ggml_type: entry.ggml_type,
                shape: &entry.shape,
                matvec: self.matvec,
            },
            entry.projection_type,
        ))
    }

    pub fn f32_state(&self, name: &str) -> Result<&MlxBuffer, WeightLookupError> {
        self.tensor(name, TensorRole::ElementwiseF32)
    }

    pub fn i32_lookup(&self, name: &str) -> Result<&MlxBuffer, WeightLookupError> {
        self.tensor(name, TensorRole::IntegerLookupI32)
    }
}

fn output_a_bf16(device: &MlxDevice, weight: &MlxBuffer) -> Result<MlxBuffer, MlxError> {
    use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
    let mut out = device.alloc_buffer(
        weight.element_count() * 2,
        DType::BF16,
        weight.shape().to_vec(),
    )?;
    out.as_mut_slice::<u16>()?
        .reinterpret_cast_mut::<half::bf16>()
        .convert_from_f32_slice(weight.as_slice::<f32>()?);
    Ok(out)
}

/// Dense storage the served graph needs, by source operation. The packed
/// kernels read the checkpoint's own MXFP8 projections, held here as F32.
fn served_type(spec: &super::weights::TensorSpec) -> Option<GgmlType> {
    if spec.role != TensorRole::RawMatrix || spec.name.ends_with("_exps.weight") {
        return None;
    }
    let narrow = [
        "output.weight",
        "token_embd.weight",
        ".ffn_gate_inp.weight",
        ".attn_compressor_kv.weight",
        ".attn_compressor_gate.weight",
        ".indexer.proj.weight",
        ".indexer.attn_k.weight",
        ".attn_output_a.weight",
    ];
    if narrow.iter().any(|name| match name.strip_prefix('.') {
        Some(_) => spec.name.ends_with(name),
        None => spec.name == *name,
    }) {
        return Some(GgmlType::BF16);
    }
    Some(GgmlType::F32)
}

/// Whether V4.1 loading rewrites this matrix from any storage it can decode, so
/// that no kernel ever reads the stored type. A fine-tuned projection may keep
/// its own, except the grouped one, which only has BF16 kernels.
pub(super) fn always_expanded(spec: &super::weights::TensorSpec) -> bool {
    served_type(spec).is_some()
        && (!from_mxfp8(&spec.name) || spec.name.ends_with(".attn_output_a.weight"))
}

/// Whether loading replaces this matrix, unless it turns out to be a fine-tuned
/// projection that must keep its stored form.
pub(crate) fn replaced(
    spec: &super::weights::TensorSpec,
    info: &mlx_native::gguf::TensorInfo,
    stored_dense: bool,
) -> bool {
    let grouped = spec.name.ends_with(".attn_output_a.weight");
    served_type(spec).is_some_and(|ty| ty != info.ggml_type)
        && !(info.ggml_type == GgmlType::F32 && grouped)
        && !(stored_dense && source_quantized(&spec.name, info.ggml_type) && !grouped)
}

/// Matrices the checkpoint publishes as MXFP8. The remaining dense ones are BF16.
fn from_mxfp8(name: &str) -> bool {
    [
        ".attn_q_a.weight",
        ".attn_q_b.weight",
        ".attn_kv.weight",
        ".attn_output_a.weight",
        ".attn_output_b.weight",
        ".engram_kv.weight",
        ".ffn_gate_shexp.weight",
        ".ffn_up_shexp.weight",
        ".ffn_down_shexp.weight",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix))
}

fn source_quantized(name: &str, stored: GgmlType) -> bool {
    from_mxfp8(name)
        && !matches!(stored, GgmlType::F32 | GgmlType::BF16 | GgmlType::F16)
}

/// Snap in place if these values came from the grid, by their mean distance to
/// it in grid steps. Unrelated values average a quarter step. Measured on
/// Flash-1214, Q8_0 of the source averages 0.036 and Q5_K at most 0.21. Q8_0
/// is precise enough to hold a light fine-tune (0.06 for half a percent), which
/// snapping would erase; coarser types bury one in their own rounding.
fn restore(values: &mut [f32], stored: GgmlType) -> bool {
    let near = near_grid(values, stored, 97);
    if near {
        snap_mxfp8(values);
    }
    near
}

/// Looks at one block of 32 out of `every`.
fn near_grid(values: &[f32], stored: GgmlType, every: usize) -> bool {
    let (mut offset, mut count) = (0f64, 0u32);
    for block in values.chunks(32).step_by(every) {
        let max = block.iter().fold(0f32, |max, x| max.max(x.abs()));
        for x in block.iter().filter(|x| max > 0. && x.abs() * 2. >= max) {
            let near = f32::from_bits((x.to_bits() + (1 << 19)) & !((1 << 20) - 1));
            let step = f32::from_bits(x.to_bits() & 0x7f80_0000) / 8.;
            offset += f64::from((near - x).abs() / step);
            count += 1;
        }
    }
    let limit = if stored == GgmlType::Q8_0 { 0.05 } else { 0.22 };
    count == 0 || offset / f64::from(count) <= limit
}

/// One requantized MXFP8 matrix as BF16, which holds every E4M3 value exactly.
pub(super) fn restore_mxfp8(
    gguf: &GgufFile,
    name: &str,
    device: &MlxDevice,
) -> mlx_native::Result<MlxBuffer> {
    let mut wide = gguf.load_tensor_f32(name, device)?;
    snap_mxfp8(wide.as_mut_slice()?);
    narrow(device, &wide)
}

/// Return requantized values to the checkpoint's E4M3 grid. A value large in
/// its block lands exactly on its source; a small one moves by at most a
/// sixteenth of itself, below the error its requantization already had.
fn snap_mxfp8(values: &mut [f32]) {
    use rayon::prelude::*;
    const HALF: u32 = 1 << 19;
    values.par_chunks_mut(1 << 16).for_each(|part| {
        for block in part.chunks_mut(32) {
            // E4M3 normals span fourteen octaves below a block's largest.
            let least = block.iter().fold(0f32, |max, x| max.max(x.abs())) / 8192.;
            for x in block {
                *x = if x.abs() < least {
                    0.
                } else {
                    f32::from_bits((x.to_bits() + HALF) & !(2 * HALF - 1))
                };
            }
        }
    });
}

/// Memory V4.1 loading allocates for one tensor beside the mapped file: what
/// the model keeps, and what only loading holds.
pub(crate) fn added_bytes(
    spec: &super::weights::TensorSpec,
    info: &mlx_native::gguf::TensorInfo,
    served: bool,
    stored_dense: bool,
) -> (usize, usize) {
    let elements: usize = info.shape.iter().product();
    if spec.role == TensorRole::ElementwiseF32 {
        return (elements * 4, 0);
    }
    let Some(layout) = served_type(spec) else {
        return (0, 0);
    };
    // Compaction keeps a BF16 copy and an E4M3 one with its block exponents.
    let packed = elements.div_ceil(32) * 97;
    let grouped = spec.name.ends_with(".attn_output_a.weight");
    let stored = stored_dense && source_quantized(&spec.name, info.ggml_type);
    match layout {
        GgmlType::BF16 if info.ggml_type == GgmlType::BF16 => (0, 0),
        GgmlType::BF16 if grouped && served && !stored => (packed, 0),
        GgmlType::BF16 => (elements * 2, 0),
        _ if stored => (0, 0),
        _ if info.ggml_type == GgmlType::F32 => (if served { packed } else { 0 }, 0),
        // Every wide copy is alive until compaction starts. Only these pack.
        _ if served && from_mxfp8(&spec.name) => (packed, elements * 4 - packed.min(elements * 4)),
        _ => (elements * 4, 0),
    }
}

fn narrow(device: &MlxDevice, wide: &MlxBuffer) -> mlx_native::Result<MlxBuffer> {
    let mut out = device.alloc_buffer(
        wide.element_count() * 2,
        DType::BF16,
        wide.shape().to_vec(),
    )?;
    for (dst, &src) in out.as_mut_slice::<u16>()?.iter_mut().zip(wide.as_slice::<f32>()?) {
        *dst = half::bf16::from_f32(src).to_bits();
    }
    Ok(out)
}

pub(super) fn validate_storage_type(
    name: &str,
    role: TensorRole,
    actual: GgmlType,
) -> Result<(), WeightResidencyError> {
    let valid = match role {
        TensorRole::RawMatrix => !matches!(actual, GgmlType::I16 | GgmlType::I32),
        TensorRole::ElementwiseF32 => actual != GgmlType::I32,
        TensorRole::IntegerLookupI32 => actual == GgmlType::I32,
    };
    if valid {
        Ok(())
    } else {
        Err(WeightResidencyError::StorageType {
            name: name.to_string(),
            role,
            actual,
        })
    }
}

fn validate_loaded_buffer(
    name: &str,
    role: TensorRole,
    disk_bytes: usize,
    buffer: &MlxBuffer,
) -> Result<(), WeightResidencyError> {
    let expected_dtype = match role {
        TensorRole::ElementwiseF32 => Some(DType::F32),
        TensorRole::IntegerLookupI32 => Some(DType::I32),
        TensorRole::RawMatrix => None,
    };
    if let Some(expected) = expected_dtype {
        if buffer.dtype() != expected {
            return Err(WeightResidencyError::LoadedDtype {
                name: name.to_string(),
                expected,
                actual: buffer.dtype(),
            });
        }
    } else if !matches!(
        buffer.dtype(),
        DType::F32 | DType::F16 | DType::BF16 | DType::U8
    ) {
        return Err(WeightResidencyError::LoadedDtype {
            name: name.to_string(),
            expected: DType::U8,
            actual: buffer.dtype(),
        });
    }

    let expected = match role {
        TensorRole::ElementwiseF32 => buffer
            .element_count()
            .checked_mul(DType::F32.size_of())
            .and_then(|bytes| u64::try_from(bytes).ok()),
        _ => u64::try_from(disk_bytes).ok(),
    }
    .ok_or_else(|| WeightResidencyError::ByteOverflow {
        name: name.to_string(),
    })?;
    let actual =
        u64::try_from(buffer.data_byte_len()).map_err(|_| WeightResidencyError::ByteOverflow {
            name: name.to_string(),
        })?;
    if actual != expected {
        return Err(WeightResidencyError::LoadedBytes {
            name: name.to_string(),
            expected,
            actual,
        });
    }
    Ok(())
}

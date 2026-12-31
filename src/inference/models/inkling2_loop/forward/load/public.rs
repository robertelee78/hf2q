//! Standard Inkling GGUF storage, independent of the preserved C2 bundle.
use super::*;
use crate::convert::arch::inkling2_loop::{
    catalog::{catalog, Component, Dtype, Storage},
    public_tensor_layout, public_tensor_name, PublicTensorLayout,
};
use mlx_native::{
    ggml_capability::{
        ggml_capability, GgmlCapabilityRequest, GgmlInvocation, GgmlRoutingPolicy,
        GgmlWorkloadClass, GGML_CAPABILITY_SCHEMA_VERSION,
    },
    gguf::{decode_ggml_to_f32, GgufMappedTensorSet, MetadataValue},
    ops::{
        dense_mm_f16::{dense_matmul_f16_f32_tensor, DenseMmF16F32Params},
        elementwise::dispatch_cast_bf16_to_f32_with_encoder,
        quantized_matmul_ggml::{
            quantized_matmul_ggml, GgmlQuantizedMatmulParams, MM_ROUTING_THRESHOLD,
        },
    },
    KernelArg,
};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

const ROWS: &str = include_str!("rows.metal");
const TILE: &str = concat!(
    include_str!("../../experts/registers.metal"),
    include_str!("tile.metal")
);

const TILES: [&str; 3] = [
    "inkling_tile_q8_bfloat",
    "inkling_tile_q8_float",
    "inkling_tile_q8_narrow",
];

/// Builds the projections of `Matrix::tile`, so that a host which cannot run
/// them is known before the first prompt.
pub(in super::super) fn tiles(r: &mut KernelRegistry, d: &MlxDevice) -> Result<()> {
    for name in TILES {
        r.try_register_source(name, TILE)?;
        let pipeline = r.get_pipeline(name, d.metal_device())?;
        ensure!(
            pipeline.thread_execution_width() == 32
                && pipeline.max_total_threads_per_threadgroup() >= 128,
            "{name} does not fit this GPU"
        );
    }
    Ok(())
}

pub(in super::super) struct Matrix {
    blocks: MlxBuffer,
    kind: GgmlType,
    rows: usize,
    columns: usize,
    row_bytes: usize,
    /// A few rows share one read of the weights.
    shared: bool,
}

impl Matrix {
    pub(in super::super) fn shape(&self) -> (usize, usize) {
        (self.rows, self.columns)
    }

    pub(in super::super) fn validate(file: &GgufFile, name: &str, rows: usize, columns: usize) -> Result<()> {
        let (_, actual_rows, actual_columns, _) = Self::geometry(file, name)?;
        ensure!((actual_rows, actual_columns) == (rows, columns), "{name}: shape ({actual_rows}, {actual_columns}), expected ({rows}, {columns})");
        Ok(())
    }

    fn geometry(file: &GgufFile, name: &str) -> Result<(GgmlType, usize, usize, usize)> {
        let info = file
            .tensor_info(name)
            .with_context(|| format!("missing {name}"))?;
        let &[rows, columns] = info.shape.as_slice() else {
            anyhow::bail!("{name}: expected a matrix")
        };
        let kind = info.ggml_type;
        ensure!(
            columns % kind.block_values() as usize == 0,
            "{name}: storage block crosses a row"
        );
        let row_bytes = columns / kind.block_values() as usize * kind.block_bytes() as usize;
        ensure!(
            rows.checked_mul(row_bytes) == Some(info.byte_len),
            "{name}: damaged matrix extent"
        );
        if !matches!(kind, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            let capability = ggml_capability(GgmlCapabilityRequest {
                schema_version: GGML_CAPABILITY_SCHEMA_VERSION,
                invocation: GgmlInvocation::DenseAuto {
                    m: 1,
                    n: rows.try_into()?,
                    k: columns.try_into()?,
                },
                ggml_type: kind,
                workload: GgmlWorkloadClass::DecodeSingle,
                routing: GgmlRoutingPolicy::default(),
            });
            ensure!(
                capability.executable,
                "{name}: unreadable storage for dense projection: {}",
                capability.diagnostic
            );
        }
        Ok((kind, rows, columns, row_bytes))
    }

    pub(in super::super) fn load(
        file: &GgufFile,
        mapped: &GgufMappedTensorSet<'_>,
        name: &str,
    ) -> Result<Self> {
        let (kind, rows, columns, row_bytes) = Self::geometry(file, name)?;
        let info = file.tensor_info(name).context("missing public matrix")?;
        let blocks = mapped.load_tensor(name)?;
        let blocks = if blocks.dtype() == DType::U8 {
            blocks
                .slice_view(0, info.byte_len)
                .with_shape(vec![info.byte_len])?
        } else {
            blocks
        };
        Ok(Self {
            blocks,
            kind,
            rows,
            columns,
            row_bytes,
            // The shared kernel has the bits of this one-row kernel.
            shared: kind == GgmlType::Q8_0
                && mlx_native::ggml_routing_policy_from_environment().dense_q8_0_mv_nr2,
        })
    }

    pub(in super::super) fn dispatch(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        input: &MlxBuffer,
        output: &MlxBuffer,
        widening: &MlxBuffer,
    ) -> Result<()> {
        self.encode(e, r, d, input, output, widening)?;
        e.memory_barrier();
        Ok(())
    }

    /// Without the barrier after the projection.
    pub(in super::super) fn encode(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        input: &MlxBuffer,
        output: &MlxBuffer,
        widening: &MlxBuffer,
    ) -> Result<()> {
        let rows = input.element_count() / self.columns;
        ensure!(
            rows > 0 && input.element_count() == rows * self.columns,
            "invalid public projection input"
        );
        let widened;
        let input = if input.dtype() == DType::BF16 {
            ensure!(
                widening.dtype() == DType::F32 && widening.element_count() >= input.element_count(),
                "missing public activation workspace"
            );
            widened = widening
                .slice_view(0, input.element_count())
                .with_shape(vec![rows, self.columns])?;
            dispatch_cast_bf16_to_f32_with_encoder(
                e,
                r,
                d.metal_device(),
                input,
                &widened,
                input.element_count().try_into()?,
            )?;
            e.memory_barrier();
            &widened
        } else {
            input
        };
        let input = input.with_shape(vec![rows, self.columns])?;
        let output = output.with_shape(vec![rows, self.rows])?;
        match self.kind {
            GgmlType::F32 | GgmlType::BF16 => {
                state::dispatch_ordered_projection(e, r, d, &input, &self.blocks, &output)?
            }
            GgmlType::F16 => dense_matmul_f16_f32_tensor(
                e,
                r,
                d,
                &self.blocks.with_shape(vec![1, self.rows, self.columns])?,
                &input.with_shape(vec![1, rows, self.columns])?,
                &output.with_shape(vec![1, rows, self.rows])?,
                &DenseMmF16F32Params {
                    m: rows.try_into()?,
                    n: self.rows.try_into()?,
                    k: self.columns.try_into()?,
                    src0_batch: 1,
                    src1_batch: 1,
                },
            )?,
            _ if self.shared && (2..=MM_ROUTING_THRESHOLD as usize).contains(&rows) => {
                self.few_rows(e, r, d, &input, &output, rows)?
            }
            _ => quantized_matmul_ggml(
                e,
                r,
                d,
                &input,
                &self.blocks,
                &output,
                &GgmlQuantizedMatmulParams {
                    m: rows.try_into()?,
                    n: self.rows.try_into()?,
                    k: self.columns.try_into()?,
                    ggml_type: self.kind,
                },
            )?,
        }
        Ok(())
    }

    pub(super) fn has_tile(&self) -> bool {
        self.kind == GgmlType::Q8_0
    }

    /// BF16 or F32 rows of a prompt tile, for a host whose wide kernels work.
    /// BF16 rows also give BF16.
    /// Leaves the barrier to the caller. False if the storage has no such kernel.
    /// Sets bit zero of `status` for a value that is not finite as BF16.
    pub(in super::super) fn tile(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        input: &MlxBuffer,
        output: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<bool> {
        let rows = input.element_count() / self.columns;
        if !self.has_tile() {
            return Ok(false);
        }
        let name = match (input.dtype(), output.dtype()) {
            (DType::BF16, DType::F32) => TILES[0],
            (DType::F32, DType::F32) => TILES[1],
            (DType::BF16, DType::BF16) => TILES[2],
            _ => anyhow::bail!("invalid types for a projection of a tile"),
        };
        ensure!(
            input.element_count() == rows * self.columns
                && output.element_count() == rows * self.rows,
            "invalid public projection of a tile"
        );
        r.try_register_source(name, TILE)?;
        let shape = [
            rows.try_into()?,
            self.rows.try_into()?,
            u32::try_from(self.columns)?,
        ];
        e.encode_threadgroups_with_args(
            r.get_pipeline(name, d.metal_device())?,
            &[
                (0, KernelArg::Bytes(bytemuck::cast_slice(&shape))),
                (1, KernelArg::Buffer(input)),
                (2, KernelArg::Buffer(&self.blocks)),
                (3, KernelArg::Buffer(output)),
                (4, KernelArg::Buffer(status)),
            ],
            mlx_native::metal::MTLSize::new(
                self.rows.div_ceil(128) as u64,
                rows.div_ceil(32) as u64,
                1,
            ),
            mlx_native::metal::MTLSize::new(128, 1, 1),
        );
        Ok(true)
    }

    fn few_rows(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        input: &MlxBuffer,
        output: &MlxBuffer,
        rows: usize,
    ) -> Result<()> {
        const NAME: &str = "inkling_q8_rows";
        r.try_register_source(NAME, ROWS)?;
        let kernel = r.get_pipeline(NAME, d.metal_device())?;
        let shape = [
            rows.try_into()?,
            self.rows.try_into()?,
            u32::try_from(self.columns)?,
        ];
        e.encode_threadgroups_with_args_and_shared(
            kernel,
            &[
                (0, KernelArg::Buffer(&self.blocks)),
                (1, KernelArg::Buffer(input)),
                (2, KernelArg::Buffer(output)),
                (3, KernelArg::Bytes(bytemuck::cast_slice(&shape))),
            ],
            &[(0, 256)],
            mlx_native::metal::MTLSize::new(
                self.rows.div_ceil(2) as u64,
                rows.div_ceil(8) as u64,
                1,
            ),
            mlx_native::metal::MTLSize::new(128, 1, 1),
        );
        Ok(())
    }

    /// The rows of an embedding, for any thread.
    pub(in super::super) fn table(&self) -> Result<Table<'_>> {
        let bytes = match self.blocks.dtype() {
            DType::F32 => bytemuck::cast_slice(self.blocks.as_logical_slice::<f32>()?),
            DType::BF16 => bytemuck::cast_slice(self.blocks.as_logical_slice::<bf16>()?),
            DType::F16 => bytemuck::cast_slice(self.blocks.as_logical_slice::<half::f16>()?),
            DType::U8 => self.blocks.as_logical_slice()?,
            _ => anyhow::bail!("unreadable embedding storage"),
        };
        Ok(Table {
            bytes,
            kind: self.kind,
            row_bytes: self.row_bytes,
            rows: self.rows,
            columns: self.columns,
        })
    }
}

pub(in super::super) struct Table<'a> {
    bytes: &'a [u8],
    kind: GgmlType,
    row_bytes: usize,
    rows: usize,
    columns: usize,
}

impl Table<'_> {
    pub(in super::super) fn row(&self, index: usize) -> Result<Vec<f32>> {
        ensure!(index < self.rows, "public embedding index out of range");
        let start = index * self.row_bytes;
        let mut values = vec![0.; self.columns];
        decode_ggml_to_f32(
            &self.bytes[start..start + self.row_bytes],
            self.kind,
            &mut values,
        )?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "damaged nonfinite embedding row"
        );
        Ok(values)
    }
}

pub(in super::super) fn projection(name: &str) -> bool {
    matches!(
        name,
        "token_embd.weight"
            | "output.weight"
            | "attn_q.weight"
            | "attn_k.weight"
            | "attn_v.weight"
            | "attn_gate.weight"
            | "attn_output.weight"
            | "attn_rel.weight"
            | "attn_sink.weight"
            | "attn_k_sconv.weight_proj"
            | "attn_v_sconv.weight_proj"
    )
}

/// Match the host reader's block/outer-factor contract without decoding any
/// payload. Value finiteness is still checked when these small tensors load.
fn decoded_geometry(file: &GgufFile, name: &str) -> Result<()> {
    let info = file
        .tensor_info(name)
        .with_context(|| format!("missing {name}"))?;
    let elements = info.shape.iter().try_fold(1_usize, |n, &dimension| {
        n.checked_mul(dimension)
            .context("public tensor element overflow")
    })?;
    let block = info.ggml_type.block_values() as usize;
    ensure!(
        elements > 0
            && elements % block == 0
            && (elements / block).checked_mul(info.ggml_type.block_bytes() as usize)
                == Some(info.byte_len),
        "{name}: damaged tensor extent"
    );
    if info.ggml_type == GgmlType::NVFP4 {
        let count = match info.shape.as_slice() {
            [_, _] => 1,
            &[experts, _, _] => experts,
            _ => anyhow::bail!("{name}: NVFP4 host decoding requires a matrix or expert bank"),
        };
        let base = name
            .strip_suffix(".weight")
            .with_context(|| format!("{name}: NVFP4 weight suffix is missing"))?;
        let scale = format!("{base}.scale");
        if let Some(info) = file.tensor_info(&scale) {
            ensure!(
                info.ggml_type == GgmlType::F32
                    && info.shape == [count]
                    && count.checked_mul(4) == Some(info.byte_len),
                "{scale}: NVFP4 outer factors require F32 [{count}]"
            );
        }
    }
    Ok(())
}

/// Refuses a file that cannot be computed. Returns a line about unused extras.
pub(in super::super) fn validate(file: &GgufFile) -> Result<Option<String>> {
    ensure!(
        file.metadata_string("general.architecture") == Some("inkling2_loop"),
        "unsupported model architecture; expected inkling2_loop"
    );
    // hf2q's own source format has another name for this tensor. The joined
    // expert banks do not tell the two apart: published files have them too.
    ensure!(
        file.tensor_info("blk.0.attn_sconv.weight").is_none()
            || file.tensor_info("blk.0.attn_post_conv.weight").is_some(),
        "this file is in hf2q's old source format for Inkling 2 Mini, which cannot be served; convert the original checkpoint again with `hf2q convert SOURCE --quant q4_k_m --output NAME.gguf`"
    );
    for (key, expected) in [
        ("block_count", 24),
        ("embedding_length", 2304),
        ("expert_feed_forward_length", 1152),
        ("expert_count", 128),
        ("expert_used_count", 8),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("attention.sliding_window", 1024),
        ("attention.relative_length", 16),
        ("attention.relative_extent", 1024),
        ("shortconv.l_cache", 4),
        ("attn_res.block_size", 6),
        ("loop.start", 6),
        ("loop.end", 18),
        ("loop.count", 3),
        ("loop.gate_rank", 64),
    ] {
        let key = format!("inkling2_loop.{key}");
        ensure!(
            file.metadata_u32(&key) == Some(expected),
            "unsupported {key}: expected {expected}"
        );
    }
    for (key, expected) in [("attention.head_count", 24), ("attention.head_count_kv", 8)] {
        let key = format!("inkling2_loop.{key}");
        let valid = match file.metadata(&key) {
            Some(MetadataValue::Array(values)) => {
                values.len() == 24 && values.iter().all(|v| v.as_u32() == Some(expected))
            }
            Some(value) => value.as_u32() == Some(expected),
            None => false,
        };
        ensure!(valid, "unsupported {key}");
    }
    for (key, expected) in [
        ("attention.layer_norm_rms_epsilon", 1e-6f32),
        ("expert_weights_scale", 8.),
        ("activation.situ_beta", 4.),
        ("activation.situ_linear_beta", 25.),
        ("final_logit_softcapping", 30.),
        ("attention.qk_clip", 22.627_417),
        ("attention.relative_clip", 8.),
        ("attention.log_scale_alpha", 0.1),
    ] {
        let key = format!("inkling2_loop.{key}");
        ensure!(
            file.metadata_f32(&key) == Some(expected),
            "unsupported {key}: expected {expected}"
        );
    }
    ensure!(
        file.metadata_u32("inkling2_loop.attention.log_scale_floor") == Some(8192),
        "unsupported attention log scale floor"
    );
    ensure!(
        !matches!(
            file.metadata("inkling2_loop.loop.varying"),
            Some(MetadataValue::Bool(true))
        ),
        "variable Inkling loops are not implemented"
    );
    if let Some(MetadataValue::Array(values)) =
        file.metadata("inkling2_loop.attention.sliding_window_pattern")
    {
        ensure!(values.len() == 24 && values.iter().enumerate().all(|(p, v)| matches!(v, MetadataValue::Bool(local) if *local == !crate::arch::entries::inkling2_loop::GLOBAL.contains(&(p as u32)))), "unsupported local/global attention schedule");
    }
    // Validate every required name, layout and readable role before identity()
    // streams the full weight bank. This pass reads only the parsed directory.
    let mut used = HashSet::new();
    for spec in catalog()
        .values()
        .filter(|t| t.component == Component::Text && matches!(t.storage, Storage::Dense))
    {
        let internal = spec.destination.as_str();
        if internal.ends_with(".amax")
            || internal.ends_with(".outer_scale_denominator")
            || matches!(internal, "loop_queries" | "loop_kv_queries")
        {
            continue;
        }
        let suffix = if let Some(rest) = internal.strip_prefix("blk.") {
            rest.split_once('.')
                .context("invalid implemented tensor name")?
                .1
        } else {
            internal
        };
        if suffix.starts_with("ffn_gate_inp.") {
            continue;
        }
        let name = public_tensor_name(internal);
        let info = file
            .tensor_info(&name)
            .with_context(|| format!("incomplete Inkling file: missing {name}"))?;
        let mut expected: Vec<_> = spec.shape.iter().map(|&v| v as usize).collect();
        match public_tensor_layout(internal) {
            PublicTensorLayout::LocalTaps => {
                expected.remove(1);
            }
            PublicTensorLayout::GlobalTaps | PublicTensorLayout::RelativeBiasTranspose => {
                expected.reverse()
            }
            PublicTensorLayout::Identity
                if suffix == "attn_depth_query"
                    && expected.len() == 1
                    && info.shape == [1, expected[0]] =>
            {
                expected.insert(0, 1)
            }
            _ => (),
        }
        ensure!(
            info.shape == expected,
            "{name}: unsupported tensor geometry {:?}, expected {expected:?}",
            info.shape
        );
        if projection(suffix) {
            Matrix::geometry(file, &name)?;
        } else {
            decoded_geometry(file, &name)?;
        }
        used.insert(name);
    }
    for physical in 0..24 {
        used.extend(experts::public::Layer::validate_directory(file, physical)?);
        if (6..18).contains(&physical) {
            let name = format!("blk.{physical}.loop_msg_query.weight");
            let info = file
                .tensor_info(&name)
                .with_context(|| format!("incomplete file: missing {name}"))?;
            ensure!(
                info.shape == [4, WIDTH],
                "{name}: unsupported message query shape"
            );
            decoded_geometry(file, &name)?;
            used.insert(name);
        }
    }
    // Reading an NVFP4 matrix applies its factor.
    let factors: Vec<_> = used
        .iter()
        .filter(|name| {
            file.tensor_info(name)
                .is_some_and(|info| info.ggml_type == GgmlType::NVFP4)
        })
        .filter_map(|name| Some(format!("{}.scale", name.strip_suffix(".weight")?)))
        .collect();
    used.extend(factors);
    // Skipping a tensor inside a computed layer, or one that belongs to a
    // tensor in use, would change the answers. Anything else is an extra.
    let mut extra: Vec<_> = file
        .tensor_names()
        .into_iter()
        .filter(|&name| !used.contains(name))
        .collect();
    extra.sort_unstable();
    for name in &extra {
        let layer = name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.')?.0.parse::<u32>().ok());
        let stem = name.rsplit_once('.').map_or(*name, |(stem, _)| stem);
        ensure!(
            layer.is_none_or(|layer| layer >= 24) && !used.contains(&format!("{stem}.weight")),
            "{name}: hf2q does not know this tensor, and the model cannot be computed without it"
        );
    }
    Ok(extra.first().map(|first| {
        format!(
            "Inkling 2 Mini: {} tensors of this file are not used, the first is {first}",
            extra.len()
        )
    }))
}

fn empty(physical: Option<usize>) -> Weights {
    Weights {
        width: WIDTH,
        physical,
        dense: HashMap::new(),
        classifier: None,
        inputs: None,
        output: None,
        expert: None,
        public_expert: None,
        matrices: HashMap::new(),
    }
}

pub(in super::super) fn place(
    d: &MlxDevice,
    file: &GgufFile,
) -> Result<(Weights, Vec<Weights>, usize)> {
    if let Some(extras) = validate(file)? {
        tracing::warn!("{extras}");
    }
    let mapped = file.map_tensor_data(d)?;
    let mut shared = empty(None);
    let mut layers: Vec<_> = (0..24).map(|p| empty(Some(p))).collect();
    let mut rounded = 0;
    for spec in catalog()
        .values()
        .filter(|t| t.component == Component::Text && matches!(t.storage, Storage::Dense))
    {
        let internal = &spec.destination;
        if internal.ends_with(".amax")
            || internal.ends_with(".outer_scale_denominator")
            || matches!(internal.as_str(), "loop_queries" | "loop_kv_queries")
        {
            continue;
        }
        let (weights, suffix) = if let Some(rest) = internal.strip_prefix("blk.") {
            let (physical, suffix) = rest
                .split_once('.')
                .context("invalid implemented tensor name")?;
            (&mut layers[physical.parse::<usize>()?], suffix)
        } else {
            (&mut shared, internal.as_str())
        };
        if suffix.starts_with("ffn_gate_inp.") {
            continue;
        }
        let name = public_tensor_name(internal);
        let layout = public_tensor_layout(internal);
        if projection(suffix) {
            weights
                .matrices
                .insert(suffix.into(), Matrix::load(file, &mapped, &name)?);
            continue;
        }
        let values = file.read_tensor_f32_host(&name)?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "{name}: damaged nonfinite values"
        );
        let mut shape: Vec<_> = spec.shape.iter().map(|&v| v as usize).collect();
        let values = match layout {
            PublicTensorLayout::LocalTaps => {
                let channels = shape[0];
                shape = vec![4, channels];
                (0..4)
                    .flat_map(|tap| (0..channels).map(move |c| (c, tap)))
                    .map(|(c, t)| values[c * 4 + t])
                    .collect()
            }
            PublicTensorLayout::GlobalTaps => (0..4)
                .flat_map(|lag| (0..1024).map(move |c| (c, lag)))
                .map(|(c, lag)| values[c * 4 + 3 - lag])
                .collect(),
            PublicTensorLayout::RelativeBiasTranspose => (0..16)
                .flat_map(|r| (0..1024).map(move |c| (c, r)))
                .map(|(c, r)| values[c * 16 + r])
                .collect(),
            PublicTensorLayout::Identity => values,
        };
        let ty = if spec.dtype == Dtype::BF16 {
            if values
                .iter()
                .any(|&x| bf16::from_f32(x).to_f32().to_bits() != x.to_bits())
            {
                rounded += 1;
            }
            DType::BF16
        } else {
            DType::F32
        };
        weights
            .dense
            .insert(suffix.into(), upload(d, ty, &shape, &values)?);
    }
    for (p, layer) in layers.iter_mut().enumerate() {
        layer.public_expert = Some(experts::public::Layer::load(d, file, p, &mapped)?);
        if (6..18).contains(&p) {
            let name = format!("blk.{p}.loop_msg_query.weight");
            let info = file
                .tensor_info(&name)
                .with_context(|| format!("incomplete file: missing {name}"))?;
            ensure!(
                info.shape == [4, WIDTH],
                "{name}: unsupported message query shape"
            );
            let values = file.read_tensor_f32_host(&name)?;
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "{name}: nonfinite message queries"
            );
            layer.dense.insert(
                "message_query".into(),
                upload(d, DType::F32, &[4, WIDTH], &values)?,
            );
        }
    }
    super::bounded(&layers)?;
    Ok((shared, layers, rounded))
}

/// Actual stored weights, not file names or publisher paperwork. Computed once
/// when opening a generation; conversation turns reuse the resulting identity.
pub(in super::super) fn identity(file: &GgufFile) -> Result<String> {
    let mut names = file.tensor_names();
    names.sort_unstable();
    let mut digest = Sha256::new_with_prefix(b"inkling2-public-weights-v1");
    let mut buffer = vec![0; 1 << 20];
    for name in names {
        let source = file.tensor_source(name)?;
        let info = source.tensor_info();
        digest.update((name.len() as u64).to_le_bytes());
        digest.update(name.as_bytes());
        for &dimension in &info.shape {
            digest.update((dimension as u64).to_le_bytes());
        }
        digest.update(format!("{:?}", info.ggml_type).as_bytes());
        let range = source.range();
        let mut at = range.start;
        while at < range.end {
            let n = (range.end - at).min(buffer.len() as u64) as usize;
            source.read_exact_at(at, &mut buffer[..n])?;
            digest.update(&buffer[..n]);
            at += n as u64;
        }
    }
    Ok(hex::encode(digest.finalize()))
}

//! Ordinary public GGUF experts: immutable mapped storage and lane-private F32 arithmetic.
use super::{alloc, tile, Whole, E, H, K, S};
use anyhow::{ensure, Context, Result};
use mlx_native::ggml_capability::{
    ggml_capability, ggml_expert_bytes, ggml_matrix_bytes, ggml_packed_row_bytes, ExpertMmSchedule,
    GgmlCapabilityRequest, GgmlExpertInputLayout, GgmlExpertShape, GgmlInvocation,
    GgmlRoutingPolicy, GgmlScratchRequirement, GgmlWorkloadClass, GGML_CAPABILITY_SCHEMA_VERSION,
};
use mlx_native::gguf::GgufMappedTensorSet;
use mlx_native::ops::dense_matmul_id::{
    dense_matmul_id, dense_matmul_id_capability, DenseMatmulIdInputLayout,
    DenseMatmulIdMultiplicity, DenseMatmulIdParams, DenseMatmulIdRoute,
};
use mlx_native::ops::encode_helpers::{as_bytes, KernelArg};
use mlx_native::ops::quantized_matmul_ggml::{
    quantized_matmul_ggml_with_policy, GgmlQuantizedMatmulParams,
};
use mlx_native::ops::quantized_matmul_id_ggml::{
    quantized_matmul_id_ggml_pooled_with_policy, quantized_matmul_id_nvfp4_pooled,
    GgmlQuantizedMatmulIdParams, IdMmScratch,
};
use mlx_native::{
    metal, CommandEncoder, DType, GgmlType, GgufFile, KernelRegistry, MlxBuffer, MlxDevice,
};

const SHADER: &str = concat!(
    include_str!("public.metal"),
    include_str!("step.metal"),
    include_str!("shared.metal"),
);
/// From so many rows on, enough of them share experts to read each once.
const SHARED_ROWS: usize = 8;
/// Rows of a prompt that take the two joined NVFP4 launches. Those of the
/// writing graph always take them.
const STEP_ROWS: usize = 8;
/// The most rows of a lane. Admission gives more than 4,096 only to files
/// whose experts are NVFP4, which `tile` reads.
const ROWS: u32 = 8192;

fn scalar(kind: GgmlType) -> Option<DType> {
    match kind {
        GgmlType::F32 => Some(DType::F32),
        GgmlType::F16 => Some(DType::F16),
        GgmlType::BF16 => Some(DType::BF16),
        _ => None,
    }
}

fn row_bytes(kind: GgmlType, k: usize) -> Result<u64> {
    match scalar(kind) {
        Some(dtype) => Ok((k * dtype.size_of()) as u64),
        None => Ok(ggml_packed_row_bytes(kind, k as u32)?),
    }
}

fn scale_name(weight: &str) -> Result<String> {
    let base = weight
        .strip_suffix(".weight")
        .context("expert weight suffix")?;
    Ok(format!("{base}.scale"))
}

fn scalar_params(rows: u32, n: usize, k: usize, slots: u32, stride: u64) -> DenseMatmulIdParams {
    DenseMatmulIdParams {
        m: rows,
        n: n as u32,
        k: k as u32,
        top_k: slots,
        n_experts: E as u32,
        expert_stride_bytes: stride,
        input_layout: DenseMatmulIdInputLayout::SharedPerToken,
        id_multiplicity: DenseMatmulIdMultiplicity::DistinctPerToken,
        route: DenseMatmulIdRoute::Direct,
    }
}

fn request(
    kind: GgmlType,
    rows: u32,
    n: usize,
    k: usize,
    slots: u32,
    stride: u64,
    routing: GgmlRoutingPolicy,
) -> GgmlCapabilityRequest {
    GgmlCapabilityRequest {
        schema_version: GGML_CAPABILITY_SCHEMA_VERSION,
        invocation: GgmlInvocation::ExpertPooled {
            shape: GgmlExpertShape {
                n_tokens: rows,
                n: n as u32,
                k: k as u32,
                top_k: slots,
                n_experts: E as u32,
                expert_stride_bytes: stride,
                ids_are_distinct_per_token: true,
                ids_within_expert_range: true,
            },
            input_layout: GgmlExpertInputLayout::SharedPerToken,
        },
        ggml_type: kind,
        workload: if rows == 1 {
            GgmlWorkloadClass::DecodeSingle
        } else {
            GgmlWorkloadClass::Prompt
        },
        routing,
    }
}

struct Bank {
    weights: MlxBuffer,
    outer: Option<MlxBuffer>,
    kind: GgmlType,
    stride: u64,
    n: usize,
    k: usize,
    owned_bytes: usize,
}

impl Bank {
    fn directory(
        file: &GgufFile,
        name: &str,
        n: usize,
        k: usize,
        joined: bool,
        routing: GgmlRoutingPolicy,
    ) -> Result<u64> {
        let info = file
            .tensor_info(name)
            .with_context(|| format!("missing public expert {name}"))?;
        ensure!(
            info.shape == [E, n, k],
            "invalid public expert shape for {name}"
        );
        let stride = row_bytes(info.ggml_type, k)? * n as u64;
        ensure!(
            info.byte_len as u64 == E as u64 * stride,
            "invalid expert extent for {name}"
        );
        let rows = if joined { n / 2 } else { n };
        if let Some(dtype) = scalar(info.ggml_type) {
            let cap =
                dense_matmul_id_capability(dtype, &scalar_params(1, rows, k, S as u32, stride))?;
            ensure!(
                cap.required_weight_bytes <= info.byte_len,
                "short scalar expert {name}"
            );
        } else if info.ggml_type == GgmlType::NVFP4 {
            let required =
                ggml_expert_bytes(info.ggml_type, E as u32, rows as u32, k as u32, stride)?;
            ensure!(
                required <= info.byte_len as u64,
                "short NVFP4 expert {name}"
            );
        } else {
            let cap = ggml_capability(request(
                info.ggml_type,
                1,
                rows,
                k,
                S as u32,
                stride,
                routing,
            ));
            ensure!(
                cap.executable,
                "unsupported public expert {name}: {}",
                cap.diagnostic
            );
        }
        let scale = scale_name(name)?;
        if let Some(info) = file.tensor_info(&scale) {
            ensure!(
                info.ggml_type == GgmlType::F32 && info.shape == [E] && info.byte_len == E * 4,
                "{scale}: expert scale requires F32 [128]"
            );
        }
        Ok(stride)
    }

    fn load(
        d: &MlxDevice,
        file: &GgufFile,
        mapped: &GgufMappedTensorSet<'_>,
        name: &str,
        n: usize,
        k: usize,
        joined: bool,
        routing: GgmlRoutingPolicy,
    ) -> Result<(Self, usize)> {
        let stride = Self::directory(file, name, n, k, joined, routing)?;
        let info = file
            .tensor_info(name)
            .context("validated public expert disappeared")?;
        let mut owned_bytes = 0;
        let bank = Self {
            weights: mapped.load_tensor(name)?,
            outer: if info.ggml_type == GgmlType::NVFP4 {
                // This validates the public association, including finite direct multipliers.
                let factors = file.nvfp4_scale(name)?;
                let scale = scale_name(name)?;
                Some(if file.tensor_info(&scale).is_some() {
                    mapped.load_tensor(&scale)?
                } else {
                    let mut outer = alloc(d, DType::F32, &[E])?;
                    owned_bytes = outer.data_byte_len();
                    outer.as_mut_slice::<f32>()?.copy_from_slice(&factors);
                    outer
                })
            } else {
                // Requantizing an NVFP4 file keeps its factors beside the new weights.
                let scale = scale_name(name)?;
                if file.tensor_info(&scale).is_some() {
                    ensure!(
                        file.read_tensor_f32_host(&scale)?
                            .iter()
                            .all(|v| v.is_finite()),
                        "{scale}: damaged nonfinite expert scale"
                    );
                    Some(mapped.load_tensor(&scale)?)
                } else {
                    None
                }
            },
            kind: info.ggml_type,
            stride,
            n: if joined { n / 2 } else { n },
            k,
            owned_bytes,
        };
        bank.validate(1, S as u32, routing)?;
        let bytes =
            info.byte_len + bank.outer.as_ref().map_or(0, MlxBuffer::data_byte_len) - owned_bytes;
        Ok((bank, bytes))
    }

    fn half(&self, offset_rows: usize) -> Result<Self> {
        let offset = offset_rows as u64 * row_bytes(self.kind, self.k)?;
        let elements =
            (self.weights.data_byte_len() - offset as usize) / self.weights.dtype().size_of();
        Ok(Self {
            weights: self.weights.slice_view(offset, elements),
            outer: self.outer.clone(),
            kind: self.kind,
            stride: self.stride,
            n: self.n,
            k: self.k,
            owned_bytes: 0,
        })
    }

    fn validate(&self, rows: u32, slots: u32, routing: GgmlRoutingPolicy) -> Result<()> {
        if let Some(dtype) = scalar(self.kind) {
            let cap = dense_matmul_id_capability(
                dtype,
                &scalar_params(rows, self.n, self.k, slots, self.stride),
            )?;
            ensure!(
                cap.required_weight_bytes <= self.weights.data_byte_len(),
                "short scalar expert view"
            );
        } else if self.kind == GgmlType::NVFP4 {
            // The dedicated public NVFP4 ID API is newer than the generic
            // capability vocabulary. Validate its real byte/outer contract,
            // never substitute another codec to obtain a capability receipt.
            let bytes = ggml_expert_bytes(
                self.kind,
                E as u32,
                self.n as u32,
                self.k as u32,
                self.stride,
            )?;
            ensure!(
                bytes <= self.weights.data_byte_len() as u64 && self.outer.is_some(),
                "invalid public NVFP4 expert view"
            );
        } else {
            let cap = ggml_capability(request(
                self.kind,
                rows,
                self.n,
                self.k,
                slots,
                self.stride,
                routing,
            ));
            ensure!(
                cap.executable,
                "unsupported public expert role {:?}, N={}, K={}: {:?}",
                self.kind,
                self.n,
                self.k,
                cap.rejection_code
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        input: &MlxBuffer,
        ids: &MlxBuffer,
        output: &MlxBuffer,
        scratch: &mut IdMmScratch,
        rows: u32,
        slots: u32,
        routing: GgmlRoutingPolicy,
        scale: &metal::ComputePipelineStateRef,
    ) -> Result<()> {
        if scalar(self.kind).is_some() {
            dense_matmul_id(
                e,
                r,
                d,
                &self.weights,
                input,
                ids,
                output,
                None,
                &scalar_params(rows, self.n, self.k, slots, self.stride),
            )?;
        } else {
            let params = GgmlQuantizedMatmulIdParams {
                n_tokens: rows,
                top_k: slots,
                n: self.n as u32,
                k: self.k as u32,
                n_experts: E as u32,
                expert_stride: self.stride,
                ggml_type: self.kind,
            };
            if let (GgmlType::NVFP4, Some(outer)) = (self.kind, &self.outer) {
                quantized_matmul_id_nvfp4_pooled(
                    e,
                    r,
                    d,
                    input,
                    &self.weights,
                    outer,
                    ids,
                    output,
                    scratch,
                    &params,
                    &routing,
                )?;
            } else {
                quantized_matmul_id_ggml_pooled_with_policy(
                    e,
                    r,
                    d,
                    input,
                    &self.weights,
                    ids,
                    output,
                    scratch,
                    &params,
                    &routing,
                )?;
            }
        }
        // The NVFP4 kernel applies the factors itself.
        if let Some(outer) = self.outer.as_ref().filter(|_| self.kind != GgmlType::NVFP4) {
            let count = rows as usize * slots as usize * self.n;
            let width = self.n as u32;
            e.memory_barrier();
            e.encode_threadgroups_with_args(
                scale,
                &[
                    (0, KernelArg::Bytes(as_bytes(&width))),
                    (1, KernelArg::Buffer(ids)),
                    (2, KernelArg::Buffer(outer)),
                    (3, KernelArg::Buffer(output)),
                ],
                metal::MTLSize::new(count.div_ceil(128) as u64, 1, 1),
                metal::MTLSize::new(128, 1, 1),
            );
            e.memory_barrier();
        }
        Ok(())
    }
}

pub struct Layer {
    gate: Bank,
    up: Bank,
    down: Bank,
    router: MlxBuffer,
    router_type: GgmlType,
    bias: MlxBuffer,
    routing: GgmlRoutingPolicy,
    mapped_bytes: usize,
}

impl Layer {
    /// Complete expert directory preflight; never reads tensor payloads or scales.
    /// Returns the names of the tensors that [`Self::load`] uses.
    pub(crate) fn validate_directory(file: &GgufFile, physical: usize) -> Result<Vec<String>> {
        ensure!(physical < 24, "invalid public expert physical layer");
        let routing = mlx_native::ggml_routing_policy_from_environment();
        let name = |suffix| format!("blk.{physical}.{suffix}");
        let joined = name("ffn_gate_up_exps.weight");
        let down = name("ffn_down_exps.weight");
        let mut banks = if file.tensor_info(&joined).is_some() {
            Bank::directory(file, &joined, 2 * H, K, true, routing)?;
            vec![joined]
        } else {
            let banks = vec![name("ffn_gate_exps.weight"), name("ffn_up_exps.weight")];
            for bank in &banks {
                Bank::directory(file, bank, H, K, false, routing)?;
            }
            banks
        };
        Bank::directory(file, &down, K, H, false, routing)?;
        banks.push(down);
        Self::router_directory(file, physical, routing)?;
        let mut used = vec![name("ffn_gate_inp.weight"), name("exp_probs_b.bias")];
        for bank in banks {
            used.push(scale_name(&bank)?);
            used.push(bank);
        }
        Ok(used)
    }

    fn router_directory(
        file: &GgufFile,
        physical: usize,
        routing: GgmlRoutingPolicy,
    ) -> Result<GgmlType> {
        let router_name = format!("blk.{physical}.ffn_gate_inp.weight");
        let info = file
            .tensor_info(&router_name)
            .context("missing public router")?;
        ensure!(
            info.shape == [E, K]
                && info.byte_len as u64 == E as u64 * row_bytes(info.ggml_type, K)?,
            "public router requires complete [128,2304] storage"
        );
        if scalar(info.ggml_type).is_none() {
            let cap = ggml_capability(GgmlCapabilityRequest {
                schema_version: GGML_CAPABILITY_SCHEMA_VERSION,
                invocation: GgmlInvocation::DenseAuto {
                    m: 1,
                    n: E as u32,
                    k: K as u32,
                },
                ggml_type: info.ggml_type,
                workload: GgmlWorkloadClass::DecodeSingle,
                routing,
            });
            ensure!(
                cap.executable,
                "unsupported public router storage: {}",
                cap.diagnostic
            );
        }
        let bias_name = format!("blk.{physical}.exp_probs_b.bias");
        let bias = file
            .tensor_info(&bias_name)
            .context("missing public router correction")?;
        ensure!(
            bias.shape == [E] && bias.ggml_type == GgmlType::F32 && bias.byte_len == E * 4,
            "public router correction requires F32 [128]"
        );
        Ok(info.ggml_type)
    }

    pub fn load(
        d: &MlxDevice,
        file: &GgufFile,
        physical: usize,
        mapped: &GgufMappedTensorSet<'_>,
    ) -> Result<Self> {
        ensure!(physical < 24, "invalid public expert physical layer");
        let routing = mlx_native::ggml_routing_policy_from_environment();
        let name = |suffix| format!("blk.{physical}.{suffix}");
        let joined = name("ffn_gate_up_exps.weight");
        let (gate, up, bytes) = if file.tensor_info(&joined).is_some() {
            let (gate, bytes) = Bank::load(d, file, mapped, &joined, 2 * H, K, true, routing)?;
            let up = gate.half(H)?;
            (gate, up, bytes)
        } else {
            let (gate, a) = Bank::load(
                d,
                file,
                mapped,
                &name("ffn_gate_exps.weight"),
                H,
                K,
                false,
                routing,
            )?;
            let (up, b) = Bank::load(
                d,
                file,
                mapped,
                &name("ffn_up_exps.weight"),
                H,
                K,
                false,
                routing,
            )?;
            (gate, up, a + b)
        };
        let (down, down_bytes) = Bank::load(
            d,
            file,
            mapped,
            &name("ffn_down_exps.weight"),
            K,
            H,
            false,
            routing,
        )?;
        let router_name = name("ffn_gate_inp.weight");
        let bias_name = name("exp_probs_b.bias");
        let router_type = Self::router_directory(file, physical, routing)?;
        let router = mapped.load_tensor(&router_name)?;
        let bias = mapped.load_tensor(&bias_name)?;
        let mapped_bytes = bytes + down_bytes + router.data_byte_len() + bias.data_byte_len();
        Ok(Self {
            gate,
            up,
            down,
            router,
            router_type,
            bias,
            routing,
            mapped_bytes,
        })
    }

    /// The factors of the three banks, if all of them are NVFP4.
    fn packed(&self) -> Option<[&MlxBuffer; 3]> {
        let banks = [&self.gate, &self.up, &self.down];
        if banks.iter().any(|bank| bank.kind != GgmlType::NVFP4) {
            return None;
        }
        let [gate, up, down] = banks.map(|bank| bank.outer.as_ref());
        Some([gate?, up?, down?])
    }

    /// Logical immutable mapped bytes; joined half views are counted only once.
    /// The model's shared mapped-set plan, not this sum, owns page rounding.
    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    /// Anonymous immutable bytes, only unity factors for NVFP4 without a scale tensor.
    pub fn owned_bytes(&self) -> usize {
        self.gate.owned_bytes + self.up.owned_bytes + self.down.owned_bytes
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    rows: u32,
    stride: u32,
    lanes: u32,
    input_kind: u32,
    valid: [u32; 4],
}

pub(super) fn kind(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        _ => anyhow::bail!("invalid public MoE scalar dtype {dtype:?}"),
    }
}

fn rows(stride: u32, valid: &[u32]) -> Result<usize> {
    ensure!(
        (1..=4).contains(&valid.len())
            && (1..=ROWS).contains(&stride)
            && valid.iter().all(|&n| n <= stride)
            && valid.iter().any(|&n| n > 0),
        "invalid public MoE lanes"
    );
    Ok(stride as usize * valid.len())
}

fn schedule_bytes(rows: usize) -> Result<usize> {
    // Match IdMmScratch::alloc_with_top_k(E, rows*S, 1): capacity covers both
    // W13's [rows,8] routes and flattened W2's [rows*8,1] routes.
    let tokens = u32::try_from(
        rows.checked_mul(S)
            .context("public route extent overflow")?,
    )?;
    let mut htpe = 0;
    let mut hids = 0;
    for schedule in [
        ExpertMmSchedule::UniformGrid,
        ExpertMmSchedule::CompactTiles,
    ] {
        let routing = GgmlRoutingPolicy {
            expert_mm_threshold: 1,
            expert_mm_schedule: schedule,
            ..Default::default()
        };
        let cap = ggml_capability(request(
            GgmlType::Q8_0,
            tokens,
            K,
            H,
            1,
            ggml_matrix_bytes(GgmlType::Q8_0, K as u32, H as u32)?,
            routing,
        ));
        ensure!(
            cap.executable,
            "cannot size public expert routing scratch: {}",
            cap.diagnostic
        );
        let GgmlScratchRequirement::ExpertMm {
            htpe_bytes,
            hids_bytes,
            ..
        } = cap.scratch
        else {
            anyhow::bail!("missing public expert routing scratch contract");
        };
        htpe = htpe.max(usize::try_from(htpe_bytes)?);
        hids = hids.max(usize::try_from(hids_bytes)?);
    }
    Ok(htpe + hids)
}

struct Kernels {
    input: metal::ComputePipelineState,
    routers: [metal::ComputePipelineState; 3],
    top8: metal::ComputePipelineState,
    activation: metal::ComputePipelineState,
    reduce: metal::ComputePipelineState,
    scale: metal::ComputePipelineState,
    /// The two joined launches, on a GPU that takes their groups.
    joined: Option<[metal::ComputePipelineState; 2]>,
    /// The same for rows that share experts: list, ups, downs and sum.
    shared: Option<[metal::ComputePipelineState; 4]>,
    /// For prompts that are read with them.
    tile: Option<tile::Kernels>,
}

impl Kernels {
    fn new(r: &mut KernelRegistry, d: &MlxDevice, tiles: bool) -> Result<Self> {
        let mut pipeline = |name: &str| -> Result<metal::ComputePipelineState> {
            r.try_register_source(name, SHADER)?;
            Ok(r.get_pipeline(name, d.metal_device())?.clone())
        };
        Ok(Self {
            input: pipeline("inkling_public_input")?,
            // In the order of `kind`.
            routers: [
                pipeline("inkling_step_router_float")?,
                pipeline("inkling_step_router_half")?,
                pipeline("inkling_step_router_bfloat")?,
            ],
            top8: pipeline("inkling_public_top8")?,
            activation: pipeline("inkling_public_activation")?,
            reduce: pipeline("inkling_public_reduce")?,
            scale: pipeline("inkling_public_scale")?,
            joined: Some([
                pipeline("inkling_step_ups")?,
                pipeline("inkling_step_downs")?,
            ])
            .filter(|kernels| {
                kernels
                    .iter()
                    .all(|k| k.max_total_threads_per_threadgroup() >= S as u64 * 32)
            }),
            shared: Some([
                pipeline("inkling_shared_plan")?,
                pipeline("inkling_shared_ups")?,
                pipeline("inkling_shared_downs")?,
                pipeline("inkling_shared_sum")?,
            ])
            .filter(|kernels| {
                // The list has a SIMD group for each of up to 32 rows.
                kernels[0].max_total_threads_per_threadgroup() >= 32 * 32
                    && kernels.iter().all(|k| {
                        k.thread_execution_width() == 32
                            && k.max_total_threads_per_threadgroup() >= 256
                    })
            }),
            tile: tiles.then(|| tile::Kernels::new(r, d)).transpose()?,
        })
    }
}

pub struct Workspace {
    pub(crate) input: MlxBuffer,
    pub(crate) logits: MlxBuffer,
    pub(crate) ids: MlxBuffer,
    pub(crate) weights: MlxBuffer,
    pub(crate) gate: MlxBuffer,
    pub(crate) up: MlxBuffer,
    pub(crate) mid: MlxBuffer,
    pub(crate) down: MlxBuffer,
    pub(crate) accumulated: MlxBuffer,
    /// The picks by expert, for the kernels of `tile`.
    order: MlxBuffer,
    scratch: IdMmScratch,
    rows: usize,
    /// The rows it was made for, and the buffers for them.
    full: usize,
    whole: Whole,
    /// Whether the kernels of `tile` may be used.
    tiles: bool,
    /// Whether these are rows of the writing graph, which get the same bits
    /// however many they are.
    pub(crate) writing: bool,
    kernels: Option<Kernels>,
}

impl Workspace {
    /// Exact payload, including the reusable F32 input, excluding caller U32 status.
    pub fn bytes(stride: u32, valid: &[u32]) -> Result<usize> {
        let rows = rows(stride, valid)?;
        let planes = rows
            .checked_mul(4 * (2 * K + E + 2 * S + 3 * S * H + S * K))
            .context("public workspace size overflow")?;
        planes
            .checked_add(schedule_bytes(rows)? + 4 * tile::words(rows))
            .context("public workspace size overflow")
    }

    pub fn new(
        d: &MlxDevice,
        stride: u32,
        valid: &[u32],
        allowance: usize,
        tiles: bool,
    ) -> Result<Self> {
        ensure!(
            Self::bytes(stride, valid)? <= allowance,
            "public expert workspace exceeds admission"
        );
        let rows = rows(stride, valid)?;
        Ok(Self {
            input: alloc(d, DType::F32, &[rows, K])?,
            logits: alloc(d, DType::F32, &[rows, E])?,
            ids: alloc(d, DType::U32, &[rows, S])?,
            weights: alloc(d, DType::F32, &[rows, S])?,
            gate: alloc(d, DType::F32, &[rows * S, H])?,
            up: alloc(d, DType::F32, &[rows * S, H])?,
            mid: alloc(d, DType::F32, &[rows * S, H])?,
            down: alloc(d, DType::F32, &[rows * S, K])?,
            accumulated: alloc(d, DType::F32, &[rows, K])?,
            order: alloc(d, DType::U32, &[tile::words(rows)])?,
            scratch: IdMmScratch::alloc_with_top_k(d, E as u32, u32::try_from(rows * S)?, 1)?,
            rows,
            full: rows,
            whole: Whole::default(),
            tiles,
            writing: false,
            kernels: None,
        })
    }

    /// Use the front of the planes for a tile of `rows` rows. The order of the
    /// picks and the routing scratch may be larger than their tile.
    pub(crate) fn fit(&mut self, rows: usize) -> Result<()> {
        let planes = [
            &mut self.input,
            &mut self.logits,
            &mut self.ids,
            &mut self.weights,
            &mut self.gate,
            &mut self.up,
            &mut self.mid,
            &mut self.down,
            &mut self.accumulated,
        ];
        let planes = planes.into_iter().map(|plane| (plane, false)).collect();
        self.whole.fit(planes, self.full, rows)?;
        self.rows = rows;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        layer: &Layer,
        stride: u32,
        valid: &[u32],
        input: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<()> {
        ensure!(
            rows(stride, valid)? == self.rows && input.element_count() == self.rows * K,
            "public expert workspace shape mismatch"
        );
        ensure!(
            status.dtype() == DType::U32 && status.element_count() == 1,
            "invalid public expert status"
        );
        let mut p = Params {
            rows: self.rows as u32,
            stride,
            lanes: valid.len() as u32,
            input_kind: kind(input.dtype())?,
            valid: [0; 4],
        };
        p.valid[..valid.len()].copy_from_slice(valid);
        // Scratch and these retained pipelines belong to the same worker/device.
        if self.kernels.is_none() {
            self.kernels = Some(Kernels::new(r, d, self.tiles)?);
        }
        let kernels = self
            .kernels
            .as_ref()
            .context("missing public MoE pipelines")?;
        let full = valid.iter().all(|&n| n == stride);
        let few = full && (self.writing || self.rows <= STEP_ROWS);
        let tile = match (&kernels.tile, layer.packed()) {
            (Some(tile), Some([gate, up, down]))
                if full && !few && input.dtype() == DType::BF16 =>
            {
                let planes = tile::Planes {
                    logits: &self.logits,
                    ids: &self.ids,
                    weights: &self.weights,
                    mid: &self.mid,
                    down: &self.down,
                    order: &self.order,
                    status,
                };
                let banks = [(&layer.gate, gate), (&layer.up, up), (&layer.down, down)];
                let banks = banks.map(|(bank, scale)| tile::Bank {
                    weights: &bank.weights,
                    scale,
                    stride: bank.stride,
                });
                Some((tile, input, banks, planes))
            }
            _ => None,
        };
        let scored = match (&tile, scalar(layer.router_type)) {
            (Some((tile, input, _, planes)), Some(dtype)) => {
                tile.router(e, self.rows, input, (&layer.router, dtype), planes)?
            }
            _ => false,
        };
        let input = if scored {
            input
        } else if input.dtype() != DType::F32 || !full {
            dispatch(
                e,
                &kernels.input,
                &p,
                &[input, &self.input, status],
                self.rows * K,
                128,
            )?;
            &self.input
        } else {
            input
        };
        if scored {
            // The tile's own router has run.
        } else if let Some(dtype) = scalar(layer.router_type) {
            e.memory_barrier();
            e.encode_threadgroups_with_args(
                &kernels.routers[kind(dtype)? as usize],
                &[
                    (0, KernelArg::Bytes(as_bytes(&p.rows))),
                    (1, KernelArg::Buffer(input)),
                    (2, KernelArg::Buffer(&layer.router)),
                    (3, KernelArg::Buffer(&self.logits)),
                    (4, KernelArg::Buffer(status)),
                ],
                metal::MTLSize::new(E as u64 / 4, self.rows as u64, 1),
                metal::MTLSize::new(4 * 32, 1, 1),
            );
            e.memory_barrier();
        } else {
            // More rows at once would go to the kernel for prompts.
            let most = if self.writing { STEP_ROWS } else { self.rows };
            for at in (0..self.rows).step_by(most) {
                let n = most.min(self.rows - at);
                let part = |plane: &MlxBuffer, width: usize| {
                    plane
                        .slice_view((4 * at * width) as u64, n * width)
                        .with_shape(vec![n, width])
                };
                quantized_matmul_ggml_with_policy(
                    e,
                    r,
                    d,
                    &part(input, K)?,
                    &layer.router,
                    &part(&self.logits, E)?,
                    &GgmlQuantizedMatmulParams {
                        m: n as u32,
                        n: E as u32,
                        k: K as u32,
                        ggml_type: layer.router_type,
                    },
                    &layer.routing,
                )?;
            }
        }
        if let Some((tile, input, banks, planes)) = tile {
            e.memory_barrier(); // a quantized router leaves none behind it
            tile.encode(e, self.rows, input, &layer.bias, banks, &planes)?;
            let buffers = [&self.down, &self.weights, &self.accumulated, status];
            return dispatch(e, &kernels.reduce, &p, &buffers, self.rows * K, 128);
        }
        let shares = few && (SHARED_ROWS..=32).contains(&self.rows);
        if let (true, Some(shared), Some(factors)) = (shares, &kernels.shared, layer.packed()) {
            self.shared(e, shared, layer, factors, input, status);
            return Ok(());
        }
        if let (true, Some(joined), Some(factors)) = (few, &kernels.joined, layer.packed()) {
            self.joined(e, joined, layer, factors, input, status);
            return Ok(());
        }
        let mut routing = layer.routing;
        if self.writing {
            // `down` has a line for each pick, and many lines would go to the
            // kernel for prompts.
            let lines = (self.rows * S) as u32;
            routing.expert_mm_threshold = routing.expert_mm_threshold.max(lines);
        }
        dispatch(
            e,
            &kernels.top8,
            &p,
            &[&self.logits, &layer.bias, &self.ids, &self.weights, status],
            self.rows * 32,
            32,
        )?;
        layer.gate.encode(
            e,
            r,
            d,
            input,
            &self.ids,
            &self.gate,
            &mut self.scratch,
            self.rows as u32,
            S as u32,
            routing,
            &kernels.scale,
        )?;
        layer.up.encode(
            e,
            r,
            d,
            input,
            &self.ids,
            &self.up,
            &mut self.scratch,
            self.rows as u32,
            S as u32,
            routing,
            &kernels.scale,
        )?;
        dispatch(
            e,
            &kernels.activation,
            &p,
            &[&self.gate, &self.up, &self.mid, status],
            self.rows * S * H,
            128,
        )?;
        layer.down.encode(
            e,
            r,
            d,
            &self.mid,
            &self.ids,
            &self.down,
            &mut self.scratch,
            (self.rows * S) as u32,
            1,
            routing,
            &kernels.scale,
        )?;
        dispatch(
            e,
            &kernels.reduce,
            &p,
            &[&self.down, &self.weights, &self.accumulated, status],
            self.rows * K,
            128,
        )?;
        Ok(())
    }

    /// The experts of NVFP4 banks in two launches: picks, gate, up and
    /// activation, then down and the weighted sum. Same bits as one by one.
    fn joined(
        &self,
        e: &mut CommandEncoder,
        [ups, downs]: &[metal::ComputePipelineState; 2],
        layer: &Layer,
        [gate, up, down]: [&MlxBuffer; 3],
        input: &MlxBuffer,
        status: &MlxBuffer,
    ) {
        let rows = self.rows as u32;
        e.memory_barrier(); // a quantized router leaves none behind it
        let stride = [layer.gate.stride, layer.up.stride];
        e.encode_threadgroups_with_args(
            ups,
            &[
                (0, KernelArg::Bytes(as_bytes(&rows))),
                (1, KernelArg::Buffer(input)),
                (2, KernelArg::Buffer(&self.ids)),
                (3, KernelArg::Buffer(&layer.gate.weights)),
                (4, KernelArg::Buffer(&layer.up.weights)),
                (5, KernelArg::Buffer(gate)),
                (6, KernelArg::Buffer(up)),
                (7, KernelArg::Buffer(&self.mid)),
                (8, KernelArg::Buffer(status)),
                (9, KernelArg::Bytes(as_bytes(&stride))),
                (10, KernelArg::Buffer(&self.logits)),
                (11, KernelArg::Buffer(&layer.bias)),
                (12, KernelArg::Buffer(&self.weights)),
            ],
            // Four SIMD groups with IP_UPS hidden units each.
            metal::MTLSize::new(H as u64 / (4 * 2), (self.rows * S) as u64, 1),
            metal::MTLSize::new(4 * 32, 1, 1),
        );
        e.memory_barrier();
        e.encode_threadgroups_with_args(
            downs,
            &[
                (0, KernelArg::Bytes(as_bytes(&rows))),
                (1, KernelArg::Buffer(&self.mid)),
                (2, KernelArg::Buffer(&self.ids)),
                (3, KernelArg::Buffer(&self.weights)),
                (4, KernelArg::Buffer(&layer.down.weights)),
                (5, KernelArg::Buffer(down)),
                (6, KernelArg::Buffer(&self.accumulated)),
                (7, KernelArg::Buffer(status)),
                (8, KernelArg::Bytes(as_bytes(&layer.down.stride))),
            ],
            metal::MTLSize::new(K as u64 / 4, self.rows as u64, 1),
            metal::MTLSize::new(S as u64 * 32, 1, 1),
        );
        e.memory_barrier();
    }

    /// The same experts, each read once for up to four of its rows. Same bits.
    fn shared(
        &self,
        e: &mut CommandEncoder,
        [plan, ups, downs, sum]: &[metal::ComputePipelineState; 4],
        layer: &Layer,
        [gate, up, down]: [&MlxBuffer; 3],
        input: &MlxBuffer,
        status: &MlxBuffer,
    ) {
        let rows = self.rows as u32;
        let picks = self.rows as u64 * S as u64;
        // The list of experts, four words for each, then two group counts.
        // `order` has at least 128 words for each row.
        let list = &self.order;
        let groups = self.order.slice_view(16 * picks, 6);
        let size = metal::MTLSize::new(4 * 32, 1, 1);
        e.memory_barrier(); // a quantized router leaves none behind it
        e.encode_threadgroups_with_args(
            plan,
            &[
                (0, KernelArg::Bytes(as_bytes(&rows))),
                (1, KernelArg::Buffer(&self.logits)),
                (2, KernelArg::Buffer(&layer.bias)),
                (3, KernelArg::Buffer(&self.weights)),
                (4, KernelArg::Buffer(list)),
                (5, KernelArg::Buffer(&groups)),
                (6, KernelArg::Buffer(status)),
            ],
            metal::MTLSize::new(1, 1, 1),
            metal::MTLSize::new((32 * self.rows as u64).max(E as u64), 1, 1),
        );
        e.memory_barrier();
        let stride = [layer.gate.stride, layer.up.stride];
        e.encode_threadgroups_indirect_with_args(
            ups,
            &[
                (0, KernelArg::Buffer(list)),
                (1, KernelArg::Buffer(input)),
                (2, KernelArg::Buffer(&layer.gate.weights)),
                (3, KernelArg::Buffer(&layer.up.weights)),
                (4, KernelArg::Buffer(gate)),
                (5, KernelArg::Buffer(up)),
                (6, KernelArg::Buffer(&self.mid)),
                (7, KernelArg::Buffer(status)),
                (8, KernelArg::Bytes(as_bytes(&stride))),
            ],
            &groups,
            0,
            metal::MTLSize::new(H as u64 / (4 * 2), picks, 1),
            size,
        );
        e.memory_barrier();
        e.encode_threadgroups_indirect_with_args(
            downs,
            &[
                (0, KernelArg::Buffer(list)),
                (1, KernelArg::Buffer(&self.mid)),
                (2, KernelArg::Buffer(&layer.down.weights)),
                (3, KernelArg::Buffer(down)),
                (4, KernelArg::Buffer(&self.down)),
                (5, KernelArg::Bytes(as_bytes(&layer.down.stride))),
            ],
            &groups,
            12,
            metal::MTLSize::new(K as u64 / (4 * 4), picks, 1),
            size,
        );
        e.memory_barrier();
        e.encode_threadgroups_with_args(
            sum,
            &[
                (0, KernelArg::Buffer(&self.down)),
                (1, KernelArg::Buffer(&self.weights)),
                (2, KernelArg::Buffer(&self.accumulated)),
                (3, KernelArg::Buffer(status)),
            ],
            metal::MTLSize::new((self.rows * K / 256) as u64, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
        e.memory_barrier();
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    e: &mut CommandEncoder,
    pipeline: &metal::ComputePipelineStateRef,
    p: &Params,
    buffers: &[&MlxBuffer],
    threads: usize,
    group: usize,
) -> Result<()> {
    let mut args: [(u64, KernelArg<'_>); 6] =
        std::array::from_fn(|_| (0, KernelArg::Bytes(as_bytes(p))));
    for (i, buffer) in buffers.iter().enumerate() {
        args[i + 1] = ((i + 1) as u64, KernelArg::Buffer(buffer));
    }
    e.memory_barrier();
    e.encode_threadgroups_with_args(
        pipeline,
        &args[..buffers.len() + 1],
        metal::MTLSize::new(threads.div_ceil(group) as u64, 1, 1),
        metal::MTLSize::new(group as u64, 1, 1),
    );
    e.memory_barrier();
    Ok(())
}

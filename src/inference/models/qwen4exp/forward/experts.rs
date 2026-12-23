//! Experts in the file's own block format. They are never unpacked: the
//! products read the mapped blocks and carry F32, and only the sum of the
//! routed and the shared expert is rounded to the graph's BF16.
use super::load::{Blocks, Quantized};
use super::*;
use mlx_native::{
    ops::{
        elementwise::dispatch_cast_bf16_to_f32_with_encoder,
        grouped_delta::single::Kernels,
        quantized_matmul_id_ggml::{quantized_matmul_id_ggml, GgmlQuantizedMatmulIdParams},
    },
    CommandEncoder, KernelArg, MlxBuffer as B,
};

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

static inline float logistic(float x) {
    return 1.0f / (1.0f + precise::exp(-clamp(x, -80.0f, 80.0f)));
}

kernel void qwen4_blocks_swiglu(device float *gate [[buffer(0)]],
                                device const float *up [[buffer(1)]],
                                uint2 p [[thread_position_in_grid]]) {
    uint i = p.y * 512 + p.x;
    gate[i] = gate[i] * logistic(gate[i]) * up[i];
}

kernel void qwen4_blocks_sum(device const float *down [[buffer(0)]],
                             device const bfloat *weights [[buffer(1)]],
                             device const bfloat *shared [[buffer(2)]],
                             device const bfloat *scale [[buffer(3)]],
                             device bfloat *out [[buffer(4)]],
                             uint2 p [[thread_position_in_grid]]) {
    uint i = p.y * 2048 + p.x;
    float sum = logistic(float(scale[p.y])) * float(shared[i]);
    for (uint slot = p.y * 8; slot < p.y * 8 + 8; slot++) {
        sum += float(weights[slot]) * down[slot * 2048 + p.x];
    }
    out[i] = bfloat(sum);
}
"#;
const SWIGLU: &str = "qwen4_blocks_swiglu";
const SUM: &str = "qwen4_blocks_sum";
const ROUTE: &str = "grouped_delta_single_route";

const TOP: usize = 8;

fn run<const N: usize>(
    enc: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    name: &str,
    buffers: [&B; N],
    groups: (usize, usize),
    threads: u64,
) -> Result<()> {
    if name != ROUTE && !registry.is_cached(name) {
        registry.register_source(name, SOURCE);
    }
    let args: [_; N] = std::array::from_fn(|i| (i as u64, KernelArg::Buffer(buffers[i])));
    enc.encode_threadgroups_with_args(
        registry.get_pipeline(name, device.metal_device())?,
        &args,
        mlx_native::MTLSize::new(groups.0 as u64, groups.1 as u64, 1),
        mlx_native::MTLSize::new(threads, 1, 1),
    );
    Ok(())
}

/// One decode row: eight experts, their weights and their order by ID.
pub(super) fn route(
    enc: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    [logits, ids, weights, order]: [&B; 4],
) -> Result<()> {
    run(
        enc,
        registry,
        device,
        ROUTE,
        [logits, ids, weights, order],
        (1, 1),
        32,
    )
}

/// The dense half of the block. Destinations of the four projections, then
/// the shared expert's activation and output.
pub(super) struct Shared<'a> {
    pub router: &'a B,
    pub gate: &'a B,
    pub up: &'a B,
    pub scale: &'a B,
    pub activation: &'a B,
    pub output: &'a B,
}

impl Shared<'_> {
    pub fn project(
        &self,
        enc: &mut CommandEncoder,
        device: &MlxDevice,
        k: &Kernels,
        w: Weights<'_>,
        x: &B,
    ) -> Result<()> {
        for (key, dst) in [
            ("ffn_gate_inp.weight", self.router),
            ("ffn_gate_shexp.weight", self.gate),
            ("ffn_up_shexp.weight", self.up),
        ] {
            k.project(enc, device, w.get(key)?, x, dst)?;
        }
        let scale = w.get("ffn_gate_inp_shexp.weight")?;
        k.project(enc, device, &scale.with_shape(vec![1, 2048])?, x, self.scale)?;
        enc.memory_barrier();
        Ok(())
    }

    pub fn finish(
        &self,
        enc: &mut CommandEncoder,
        device: &MlxDevice,
        k: &Kernels,
        w: Weights<'_>,
        silu: &B,
    ) -> Result<()> {
        k.activate_shared(enc, device, self.gate, self.up, silu, self.activation)?;
        enc.memory_barrier();
        let down = w.get("ffn_down_shexp.weight")?;
        k.project(enc, device, down, self.activation, self.output)?;
        Ok(())
    }
}

/// F32 rows between the block products of one window shape.
pub(super) struct Scratch {
    rows: usize,
    input: B,
    gate: B,
    up: B,
    down: B,
    ids: B,
    weights: B,
}

impl Scratch {
    pub fn new(device: &MlxDevice, rows: usize) -> Result<Self> {
        let slots = rows * TOP;
        Ok(Self {
            rows,
            input: empty(device, DType::F32, &[rows, 2048])?,
            gate: empty(device, DType::F32, &[slots, 512])?,
            up: empty(device, DType::F32, &[slots, 512])?,
            down: empty(device, DType::F32, &[slots, 2048])?,
            ids: empty(device, DType::U32, &[slots])?,
            weights: empty(device, DType::BF16, &[slots])?,
        })
    }

    /// Take the host's routing decision for a whole window.
    pub fn routes(&mut self, ids: &[i64], weights: &[f32]) -> Result<(B, B)> {
        ensure!(
            ids.len() == self.rows * TOP && weights.len() == ids.len(),
            Refusal::History
        );
        for (dst, &id) in self.ids.as_logical_mut_slice::<u32>()?.iter_mut().zip(ids) {
            *dst = id.try_into()?;
        }
        let dst = self.weights.as_logical_mut_slice::<bf16>()?;
        for (dst, &w) in dst.iter_mut().zip(weights) {
            *dst = bf16::from_f32(w);
        }
        let n = ids.len();
        Ok((self.ids.slice_view(0, n), self.weights.slice_view(0, n)))
    }

    /// `ids` and `weights` hold eight slots per row in the same order.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        enc: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        bank: &Blocks,
        x: &B,
        (ids, weights): (&B, &B),
        shared: &Shared<'_>,
        out: &B,
    ) -> Result<()> {
        let rows = self.rows;
        let product = |enc: &mut CommandEncoder,
                           registry: &mut KernelRegistry,
                           w: &Quantized,
                           (tokens, top): (usize, usize),
                           x: &B,
                           out: &B|
         -> Result<()> {
            quantized_matmul_id_ggml(
                enc,
                registry,
                device,
                x,
                &w.blocks,
                ids,
                out,
                &GgmlQuantizedMatmulIdParams {
                    n_tokens: tokens as u32,
                    top_k: top as u32,
                    n: w.rows,
                    k: w.width,
                    n_experts: 256,
                    expert_stride: w.stride,
                    ggml_type: w.ty,
                },
            )
            .with_context(|| format!("Qwen4 experts stored as {:?}", w.ty))
        };
        let metal = device.metal_device();
        let n = (rows * 2048) as u32;
        dispatch_cast_bf16_to_f32_with_encoder(enc, registry, metal, x, &self.input, n)?;
        enc.memory_barrier();
        for (w, dst) in [(&bank.gate, &self.gate), (&bank.up, &self.up)] {
            product(enc, registry, w, (rows, TOP), &self.input, dst)?;
        }
        enc.memory_barrier();
        let slots = rows * TOP;
        run(
            enc,
            registry,
            device,
            SWIGLU,
            [&self.gate, &self.up],
            (2, slots),
            256,
        )?;
        enc.memory_barrier();
        // Every slot has its own input here, so each one is a token.
        product(
            enc,
            registry,
            &bank.down,
            (slots, 1),
            &self.gate,
            &self.down,
        )?;
        enc.memory_barrier();
        run(
            enc,
            registry,
            device,
            SUM,
            [&self.down, weights, shared.output, shared.scale, out],
            (8, rows),
            256,
        )
    }
}

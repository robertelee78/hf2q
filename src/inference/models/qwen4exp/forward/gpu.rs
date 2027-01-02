//! Command encoding for the Qwen4 graph: its own kernels, and products with
//! weights in the storage type of the file.
use super::load::{Bank, Lin};
use super::*;
use mlx_native::{
    ops::{
        dense_gemv_bf16::{dense_gemv_bf16_f32, dense_gemv_bf16_f32_tiled4},
        dense_matmul_id::*,
        dense_matvec_f32_rows::dispatch_dense_matvec_f32_rows,
        dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params},
        dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params},
        glp_projection::GLP_PROJECTION_SHADER_SOURCE,
        quantized_matmul_ggml::{
            quantized_matmul_ggml, quantized_matmul_ggml_column_invariant_mma,
            GgmlQuantizedMatmulParams,
        },
        quantized_matmul_id_ggml::*,
    },
    CommandEncoder, GgmlType, KernelArg, KernelRegistry, MTLSize,
};

const SOURCE: &str = include_str!("graph.metal");
const TENSOR: &str = include_str!("tensor.metal");
const STEPS: &str = include_str!("step.metal");
pub(super) const EXPERTS: &str = include_str!("experts.metal");
/// Up to this many rows a product treats each row by itself, so a verified
/// row equals the row a plain decode would have computed.
const ROWWISE: usize = 8;
/// Up to this many rows experts run per row, not grouped by expert.
pub(super) const SMALL: usize = 32;

pub(super) enum Size {
    Threads(usize, usize, usize),
    Groups(usize, usize, usize),
}

pub(super) struct Gpu<'d> {
    pub device: &'d MlxDevice,
    pub(super) registry: KernelRegistry,
    blocks: Option<IdMmScratch>,
    pub(super) lists: Option<super::experts::Lists>,
    dense: Option<DenseMatmulIdScratch>,
    /// The GPU has matrix units.
    pub tensor: bool,
    /// It can also run the kernels of `JOINED`.
    pub joined: bool,
    /// Threads that pick the attended blocks of a row.
    picks: usize,
}

/// "q4_down_rows" for one to eight rows.
const DOWN_Q8: [&str; ROWWISE] = [
    "q4_down_q8_1",
    "q4_down_q8_2",
    "q4_down_q8_3",
    "q4_down_q8_4",
    "q4_down_q8_5",
    "q4_down_q8_6",
    "q4_down_q8_7",
    "q4_down_q8_8",
];
const DOWN_BF16: [&str; ROWWISE] = [
    "q4_down_bf16_1",
    "q4_down_bf16_2",
    "q4_down_bf16_3",
    "q4_down_bf16_4",
    "q4_down_bf16_5",
    "q4_down_bf16_6",
    "q4_down_bf16_7",
    "q4_down_bf16_8",
];

/// The kernels of step.metal, with the threads of a threadgroup. They do several
/// steps for few rows at once and were measured on GPUs with matrix units only.
const JOINED: &[(&str, u64)] = &[
    ("q4_delta", 1024),
    ("q4_down_q8", 256),
    ("q4_down_bf16", 256),
    ("q4_norm", 256),
    (DOWN_Q8[0], 64),
    (DOWN_Q8[1], 64),
    (DOWN_Q8[2], 64),
    (DOWN_Q8[3], 64),
    (DOWN_Q8[4], 64),
    (DOWN_Q8[5], 64),
    (DOWN_Q8[6], 64),
    (DOWN_Q8[7], 64),
    (DOWN_BF16[0], 64),
    (DOWN_BF16[1], 64),
    (DOWN_BF16[2], 64),
    (DOWN_BF16[3], 64),
    (DOWN_BF16[4], 64),
    (DOWN_BF16[5], 64),
    (DOWN_BF16[6], 64),
    (DOWN_BF16[7], 64),
    ("q4_steer", 256),
    ("q4_up_q8", 256),
    ("q4_up_bf16", 256),
    ("q4_product_q8_1", 64),
    ("q4_product_q8_2", 64),
    ("q4_product_q8_3", 64),
    ("q4_product_q8_4", 64),
    ("q4_product_q8_5", 64),
    ("q4_product_q8_6", 64),
    ("q4_product_q8_7", 64),
    ("q4_product_q8_8", 64),
    ("q4_attend_parts", 256),
    ("q4_attend_sum", 256),
    ("q4_gate_up_q4k", 64),
    ("q4_gate_up_q5k", 64),
    ("q4_down_sum_q4k", 64),
    ("q4_down_sum_q5k", 64),
    ("q4_down_sum_q6k", 64),
];

impl<'d> Gpu<'d> {
    pub fn new(device: &'d MlxDevice) -> Self {
        let mut registry = KernelRegistry::new();
        let tensor = units(&mut registry, device);
        // Other GPUs keep the separate steps: nothing was measured there.
        let missing = JOINED.iter().filter(|_| tensor).find(|&&(name, threads)| {
            registry.register_source(name, STEPS);
            let kernel = registry.get_pipeline(name, device.metal_device());
            !kernel.is_ok_and(|p| {
                p.max_total_threads_per_threadgroup() >= threads && p.thread_execution_width() == 32
            })
        });
        if let Some((name, _)) = missing {
            tracing::warn!("Qwen4 writes more slowly: this GPU cannot run {name}");
        }
        let joined = tensor && missing.is_none();
        // Any number from 256 picks the same blocks; 512 was the fastest.
        let wide = joined
            && ["q4_select", "q4_pick"].into_iter().all(|name| {
                registry.register_source(name, SOURCE);
                let kernel = registry.get_pipeline(name, device.metal_device());
                kernel.is_ok_and(|p| p.max_total_threads_per_threadgroup() >= 512)
            });
        Self {
            device,
            registry,
            blocks: None,
            lists: None,
            dense: None,
            tensor,
            joined,
            picks: if wide { 512 } else { 256 },
        }
    }

    pub fn pass(&mut self) -> Result<Pass<'_, 'd>> {
        Ok(Pass {
            encoder: self.device.command_encoder()?,
            sent: Vec::new(),
            f16: self.tensor,
            awake: false,
            gpu: self,
        })
    }
}

fn units(registry: &mut KernelRegistry, device: &MlxDevice) -> bool {
    registry.register_source("q4_attend_tensor", TENSOR);
    let kernel = registry.get_pipeline("q4_attend_tensor", device.metal_device());
    kernel.is_ok_and(|p| p.max_total_threads_per_threadgroup() >= 256)
}

/// Whether the graph uses this GPU's matrix units, and the memory they need.
pub fn matrix_units(device: &MlxDevice) -> bool {
    units(&mut KernelRegistry::new(), device)
}

fn params(w: &Bank, rows: usize) -> GgmlQuantizedMatmulIdParams {
    GgmlQuantizedMatmulIdParams {
        n_tokens: rows as u32,
        top_k: 8,
        n: w.rows as u32,
        k: w.width as u32,
        n_experts: w.count as u32,
        expert_stride: w.stride as u64,
        ggml_type: w.ty,
    }
}

/// A short window takes less time than this.
const AWAKE: std::time::Duration = std::time::Duration::from_millis(40);

/// Command buffers in submission order. All of them end before the pass
/// does, also after an error: their scratch belongs to the graph.
pub(super) struct Pass<'g, 'd> {
    pub(super) gpu: &'g mut Gpu<'d>,
    pub(super) encoder: CommandEncoder,
    sent: Vec<CommandEncoder>,
    /// Whether products may read F16 rows, see "halves".
    pub f16: bool,
    /// Whether "wait" keeps its thread awake: the window is a short one, and a
    /// thread that sleeps in each of them soon runs on a slow core.
    pub awake: bool,
}

impl Drop for Pass<'_, '_> {
    fn drop(&mut self) {
        for command in &self.sent {
            let _ = command.wait_until_completed();
        }
    }
}

impl Pass<'_, '_> {
    pub fn tensor(&self) -> bool {
        self.gpu.tensor
    }

    /// Whether this product reads its rows as F16, half the bytes of F32.
    pub fn halves(&self, w: &Lin, rows: usize) -> bool {
        // The one for Q8_0 always reads 256 numbers of a row at once.
        let whole = match w.ty {
            GgmlType::Q8_0 => w.width % 256 == 0,
            ty => ty == GgmlType::BF16,
        };
        self.f16 && rows > SMALL && whole
    }

    /// `lin` for rows that were stored as F16.
    pub fn lin_half(&mut self, w: &Lin, x: &B, y: &B, rows: usize) -> Result<()> {
        let reduced = (257..=264).contains(&w.rows);
        let (data, name, columns, tile) = match (&w.wide, w.ty) {
            (Some(wide), _) if reduced => (wide, "q4_half_f16_260_tensor", 88, 64),
            (Some(wide), _) => (wide, "q4_half_f16_tensor", 128, 64),
            (_, GgmlType::Q8_0) => (&w.data, "q4_half_q8_tensor", 32, 256),
            _ if reduced => (&w.data, "q4_half_bf16_260_tensor", 88, 64),
            _ => (&w.data, "q4_half_bf16_tensor", 64, 128),
        };
        self.run(
            name,
            [rows, w.width, w.rows, 0],
            &[(1, data, 0), (2, x, 0), (3, y, 0)],
            Size::Groups(w.rows.div_ceil(columns), rows.div_ceil(tile), 128),
        )
    }

    /// How a buffer is written for the matrices that read it. 1: they will cut
    /// its rows, so that they have to be rounded first; see "fit" in
    /// graph.metal. 2: one of them reads F16. mlx-native
    /// keeps Q5_0 off the matrix units, and the F32 product does not cut.
    pub fn cut(&self, readers: &[&Lin], rows: usize) -> usize {
        let cuts = readers.iter().any(|w| !matches!(w.ty, GgmlType::F32 | GgmlType::Q5_0));
        let half = readers.iter().any(|w| self.halves(w, rows));
        usize::from(self.gpu.tensor && rows > SMALL && cuts) + 2 * usize::from(half)
    }

    pub fn joined(&self) -> bool {
        self.gpu.joined
    }

    pub fn picks(&self) -> usize {
        self.gpu.picks
    }

    /// Start what is encoded so far.
    pub fn send(&mut self) -> Result<()> {
        let next = self.gpu.device.command_encoder()?;
        let mut command = std::mem::replace(&mut self.encoder, next);
        command.commit();
        self.sent.push(command);
        Ok(())
    }

    pub fn sent(&self) -> usize {
        self.sent.len()
    }

    /// The first `count` commands are complete and their results can be read.
    pub fn wait(&mut self, count: usize) -> Result<()> {
        // Also after an error: later commands still use the scratch.
        let count = count.min(self.sent.len());
        if let Some(last) = self.sent[..count].last().filter(|_| self.awake) {
            // An error is reported below.
            let _ = last.watch_until_completed(AWAKE);
        }
        let done = self.sent.drain(..count);
        let done = done.map(|command| command.wait_until_completed());
        Ok(done.fold(Ok(()), |first, next| first.and(next))?)
    }

    pub fn barrier(&mut self) {
        self.encoder.memory_barrier();
    }

    pub fn run<const N: usize>(
        &mut self,
        name: &'static str,
        params: [usize; N],
        buffers: &[(u64, &B, usize)],
        size: Size,
    ) -> Result<()> {
        let Gpu {
            device, registry, ..
        } = &mut *self.gpu;
        if !registry.is_cached(name) {
            let source = match name {
                _ if name.starts_with("glp_") => GLP_PROJECTION_SHADER_SOURCE,
                _ if name.ends_with("_tensor") => TENSOR,
                _ if JOINED.iter().any(|step| step.0 == name) => STEPS,
                _ => SOURCE,
            };
            registry.register_source(name, source);
        }
        let params = params.map(|p| p as u32);
        let mut args = vec![(0, KernelArg::Bytes(bytemuck::cast_slice(params.as_slice())))];
        args.extend(buffers.iter().map(|&(i, b, at)| {
            (i, KernelArg::BufferWithOffset(b, b.byte_offset() + (at * b.dtype().size_of()) as u64))
        }));
        let pipeline = registry.get_pipeline(name, device.metal_device())?;
        let three = |w: usize, h: usize| MTLSize::new(w as u64, h as u64, 1);
        match size {
            Size::Threads(w, h, group) => {
                self.encoder
                    .encode_with_args(pipeline, &args, three(w, h), three(group, 1));
            }
            Size::Groups(w, h, group) if matches!(name, "q4_attend_tensor" | "q4_attend_wide" | "q4_attend") => {
                self.encoder.encode_threadgroups_with_args_and_shared(
                    pipeline,
                    &args,
                    &[(0, if name == "q4_attend_tensor" { 29 << 10 } else { 32 * 256 * 2 })],
                    three(w, h),
                    three(group, 1),
                );
            }
            Size::Groups(w, h, group) => {
                self.encoder.encode_threadgroups_with_args(
                    pipeline,
                    &args,
                    three(w, h),
                    three(group, 1),
                );
            }
        }
        Ok(())
    }

    /// `y[rows, w.rows] = x[rows, w.width] * w`
    ///
    /// Most kernels for whole windows round the input to 16 bits. An answer must
    /// not depend on what else is running, so small windows are done in groups,
    /// with kernels whose rows do not depend on each other.
    pub fn lin(&mut self, w: &Lin, x: &B, y: &B, rows: usize) -> Result<()> {
        if rows > SMALL {
            return self.product(w, x, y, rows);
        }
        for at in (0..rows).step_by(ROWWISE) {
            let n = ROWWISE.min(rows - at);
            let x = x.slice_view((at * w.width * 4) as u64, n * w.width);
            let y = y.slice_view((at * w.rows * 4) as u64, n * w.rows);
            self.product(w, &x, &y, n)?;
        }
        Ok(())
    }

    /// The down products of "q4_down" for rows that "q4_norm" has written.
    pub fn down_rows(&mut self, w: &Lin, norm: &B, down: &B, rows: usize) -> Result<()> {
        let kernels = if w.ty == GgmlType::Q8_0 { DOWN_Q8 } else { DOWN_BF16 };
        for at in (0..rows).step_by(ROWWISE) {
            let n = ROWWISE.min(rows - at);
            self.run(
                kernels[n - 1],
                [n, w.rows, 0, 0],
                &[(1, &w.data, 0), (7, norm, at * 8192), (8, down, at * 4 * w.rows)],
                Size::Groups(2 * w.rows, 1, 64),
            )?;
        }
        Ok(())
    }

    fn product(&mut self, w: &Lin, x: &B, y: &B, rows: usize) -> Result<()> {
        if self.gpu.tensor && w.ty == GgmlType::BF16 && rows > ROWWISE {
            return self.run(
                "q4_matmul_tensor",
                [rows, w.width, w.rows, 0],
                &[(1, &w.data, 0), (2, x, 0), (3, y, 0)],
                Size::Groups(w.rows.div_ceil(64), rows.div_ceil(128), 128),
            );
        }
        if self.gpu.tensor && w.ty == GgmlType::F32 && rows > SMALL && w.rows == 257 {
            return self.run(
                "q4_router_tensor",
                [rows, w.width, w.rows, 0],
                &[(1, &w.data, 0), (2, x, 0), (3, y, 0)],
                Size::Groups(w.rows.div_ceil(88), rows.div_ceil(64), 128),
            );
        }
        if self.gpu.joined && w.ty == GgmlType::Q8_0 && rows <= ROWWISE {
            const KERNELS: [&str; ROWWISE] = [
                "q4_product_q8_1",
                "q4_product_q8_2",
                "q4_product_q8_3",
                "q4_product_q8_4",
                "q4_product_q8_5",
                "q4_product_q8_6",
                "q4_product_q8_7",
                "q4_product_q8_8",
            ];
            return self.run(
                KERNELS[rows - 1],
                [rows, w.rows, w.width, 0],
                &[(1, &w.data, 0), (2, x, 0), (3, y, 0)],
                Size::Groups(w.rows.div_ceil(2), 1, 64),
            );
        }
        let Gpu {
            device, registry, ..
        } = &mut *self.gpu;
        let enc = &mut self.encoder;
        let (m, n, k) = (rows as u32, w.rows as u32, w.width as u32);
        match w.ty {
            GgmlType::F32 if rows <= ROWWISE => {
                dispatch_dense_matvec_f32_rows(enc, registry, device, x, &w.data, y, m, n, k)?
            }
            GgmlType::F32 => dense_matmul_f32_f32_tensor(
                enc,
                registry,
                device,
                &w.data,
                x,
                y,
                &DenseMmF32F32Params {
                    m,
                    n,
                    k,
                    src0_batch: 1,
                    src1_batch: 1,
                },
            )?,
            GgmlType::BF16 => {
                let product = match rows {
                    1 => dense_gemv_bf16_f32,
                    2..=ROWWISE => dense_gemv_bf16_f32_tiled4,
                    // Without matrix units: rounds the rows to BF16. With this path
                    // forced on an M5 Ultra, the exact kernel read prompts 40%
                    // slower.
                    _ => dense_matmul_bf16_f32_tensor,
                };
                product(
                    enc,
                    registry,
                    device,
                    &w.data,
                    x,
                    y,
                    &DenseMmBf16F32Params {
                        m,
                        n,
                        k,
                        src0_batch: 1,
                        src1_batch: 1,
                    },
                )?
            }
            // Reads the weights once for all rows.
            ggml_type @ (GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q5_0)
                if rows <= ROWWISE =>
            {
                quantized_matmul_ggml_column_invariant_mma(
                    enc,
                    registry,
                    device,
                    x,
                    &w.data,
                    y,
                    &GgmlQuantizedMatmulParams { m, n, k, ggml_type },
                )?
            }
            ggml_type => quantized_matmul_ggml(
                enc,
                registry,
                device,
                x,
                &w.data,
                y,
                &GgmlQuantizedMatmulParams { m, n, k, ggml_type },
            )?,
        }
        Ok(())
    }

    /// Gate and up products of the experts in `ids`.
    pub fn gate_up(
        &mut self,
        [gate, up]: [&Bank; 2],
        x: &B,
        ids: &B,
        [y, z]: [&B; 2],
        rows: usize,
    ) -> Result<()> {
        let float = matches!(gate.ty, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32);
        if rows <= SMALL || float || gate.ty != up.ty || gate.stride != up.stride {
            self.experts(gate, x, ids, y, rows, false, false)?;
            return self.experts(up, x, ids, z, rows, false, false);
        }
        self.schedule(rows)?;
        let Gpu { device, registry, blocks, .. } = &mut *self.gpu;
        let enc = &mut self.encoder;
        let scratch = blocks.as_mut().context("Qwen4 expert schedule")?;
        enc.memory_barrier();
        let params = params(gate, rows);
        quantized_matmul_id_ggml_pooled_pair(
            enc, registry, device, x, &gate.data, &up.data, ids, y, z, scratch, &params,
        )?;
        Ok(())
    }

    /// Whether this GPU has kernels that take the rows of all these experts as
    /// F16. They need enough rows; windows with fewer round them in the kernel.
    pub fn half_experts(&mut self, banks: &[Bank; 3], rows: usize) -> Result<bool> {
        let Gpu { device, registry, .. } = &mut *self.gpu;
        let mut all = self.f16 && rows > SMALL;
        for w in banks {
            all = all && super::block::blocks(w) && quantized_matmul_id_ggml_takes_half(registry, device, &params(w, rows))?;
        }
        Ok(all)
    }

    /// `experts` for F16 rows, where `half_experts` says so. The matrices have
    /// one type and shape.
    pub fn experts_half(
        &mut self,
        products: &[(&Bank, &B)],
        x: &B,
        ids: &B,
        rows: usize,
        [slotted, reuse]: [bool; 2],
    ) -> Result<()> {
        self.schedule(rows)?;
        let Gpu { device, registry, blocks, .. } = &mut *self.gpu;
        let scratch = blocks.as_mut().context("Qwen4 expert schedule")?;
        let x = x.view_dtype(DType::F16)?;
        let params = params(products[0].0, rows);
        let products: Vec<_> = products.iter().map(|&(w, y)| (&w.data, y)).collect();
        quantized_matmul_id_ggml_half(
            &mut self.encoder, registry, device, &x, ids, &products, scratch, &params, slotted, reuse,
        )?;
        Ok(())
    }

    fn schedule(&mut self, rows: usize) -> Result<()> {
        let Gpu { device, blocks, .. } = &mut *self.gpu;
        if blocks.as_ref().is_none_or(|s| (s.capacity_n_tokens() as usize) < rows) {
            *blocks = Some(IdMmScratch::alloc(device, 256, rows as u32)?);
        }
        Ok(())
    }

    /// Eight products per row with the experts in `ids`. `slotted` input has
    /// a row for each of them. `reuse`: the last product with blocks had the
    /// same `ids`.
    pub fn experts(
        &mut self,
        w: &Bank,
        x: &B,
        ids: &B,
        y: &B,
        rows: usize,
        slotted: bool,
        reuse: bool,
    ) -> Result<()> {
        self.schedule(rows)?;
        let Gpu {
            device,
            registry,
            blocks,
            dense,
            ..
        } = &mut *self.gpu;
        let enc = &mut self.encoder;
        let small = rows <= SMALL;
        if matches!(w.ty, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32) {
            if !small && dense.as_ref().is_none_or(|s| (s.max_tokens() as usize) < rows) {
                *dense = Some(DenseMatmulIdScratch::new(device, 256, rows as u32)?);
            }
            dense_matmul_id(
                enc,
                registry,
                device,
                &w.data,
                x,
                ids,
                y,
                dense.as_ref().filter(|_| !small),
                &DenseMatmulIdParams {
                    m: rows as u32,
                    n: w.rows as u32,
                    k: w.width as u32,
                    top_k: 8,
                    n_experts: w.count as u32,
                    expert_stride_bytes: w.stride as u64,
                    input_layout: if slotted {
                        DenseMatmulIdInputLayout::Slotted
                    } else {
                        DenseMatmulIdInputLayout::SharedPerToken
                    },
                    id_multiplicity: DenseMatmulIdMultiplicity::DistinctPerToken,
                    route: if small {
                        DenseMatmulIdRoute::Direct
                    } else {
                        DenseMatmulIdRoute::GroupedPrefill
                    },
                },
            )?;
            return Ok(());
        }
        let mut params = params(w, rows);
        if small {
            if slotted {
                (params.n_tokens, params.top_k) = (8 * params.n_tokens, 1);
            }
            quantized_matmul_id_ggml_mv(enc, registry, device, x, &w.data, ids, y, &params)?;
            return Ok(());
        }
        let scratch = blocks.as_mut().context("Qwen4 expert schedule")?;
        let product = match (slotted, reuse) {
            (true, true) => quantized_matmul_id_ggml_pooled_slotted_reusing_schedule,
            (true, false) => quantized_matmul_id_ggml_pooled_slotted,
            _ => quantized_matmul_id_ggml_pooled,
        };
        if !reuse {
            // The previous product may still read the schedule this one builds.
            enc.memory_barrier();
        }
        product(enc, registry, device, x, &w.data, ids, y, scratch, &params)?;
        Ok(())
    }
}

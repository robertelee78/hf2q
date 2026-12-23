//! ADR-069 V1. The Qwen4 image and video encoder: a 27-layer transformer over
//! the patches of one frame pair, then a merger that turns four neighbouring
//! patches into one text row. It runs on the GPU in F32 with the operations
//! the other vision encoders use.

mod processor;
mod resize;
#[cfg(test)]
mod tests;
pub(crate) mod video;

use anyhow::{ensure, Context, Result};
use half::bf16;
use mlx_native::gguf::GgufFile;
use mlx_native::ops::dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params};
use mlx_native::ops::elementwise::elementwise_add;
use mlx_native::ops::gelu::dispatch_gelu;
use mlx_native::ops::rope_multi::{dispatch_rope_multi_cached, RopeMultiMode, RopeMultiParams};
use mlx_native::{CommandEncoder, DType, GraphExecutor, KernelRegistry, MlxBuffer, MlxDevice};

use super::vit_gpu::{
    register_vit_custom_shaders, vit_attention_flash_d72_gpu, vit_gelu_erf_f32_gpu,
};
use crate::inference::models::bert::bert_gpu::{
    bert_bias_add_into, bert_layer_norm_into, register_bert_custom_shaders,
};
use crate::models::vit::qwen4::{Dimensions, Projector};
pub(crate) use processor::{Grid, ImagePlan, Prepared, VideoPlan, VIDEO_PATCHES};
use processor::{PATCH, PATCH_WIDTH};

/// Memory the encoder uses per patch of a picture: about 24 results as wide as
/// its state, one as wide as its feed-forward layer.
pub(crate) const PATCH_BYTES: u64 = 4 * (24 * 1152 + 4304);

/// Memory per patch for its pixels, and for its part of the features.
pub(crate) const PATCH_PIXELS: usize = 4 * PATCH_WIDTH;
pub(crate) const PATCH_FEATURES: usize = 2048;

/// The most patches one picture may have on a machine with this much memory.
/// Larger pictures are scaled down, as those over the model's own limit are.
pub(crate) fn largest_picture(physical: u64) -> usize {
    ((physical / 32 / PATCH_BYTES) as usize).min(processor::IMAGE_PATCHES)
}

/// A weight and its bias.
type Pair = [MlxBuffer; 2];

struct Block {
    norm1: Pair,
    /// Query, key and value: three views of the one fused tensor.
    qkv: [Pair; 3],
    proj: Pair,
    norm2: Pair,
    up: Pair,
    down: Pair,
}

pub(crate) struct Tower {
    executor: GraphExecutor,
    registry: KernelRegistry,
    dims: Dimensions,
    stem: Pair,
    positions: Vec<f32>,
    blocks: Vec<Block>,
    post: Pair,
    merger: [Pair; 2],
    /// For the layers, and for what comes before and after them.
    scratch: [Scratch; 2],
}

/// Results in the order a layer asks for them. Every layer asks for the same
/// ones, so they are allocated once; a new buffer costs more than most layers.
#[derive(Default)]
struct Scratch {
    buffers: Vec<MlxBuffer>,
    next: usize,
}

impl Scratch {
    fn take(&mut self, device: &MlxDevice, dtype: DType, shape: Vec<usize>) -> Result<MlxBuffer> {
        let bytes = shape.iter().product::<usize>() * dtype.size_of();
        let fits = |b: &MlxBuffer| b.dtype() == dtype && b.data_byte_len() == bytes;
        if !self.buffers.get(self.next).is_some_and(fits) {
            self.buffers.truncate(self.next);
            self.buffers
                .push(device.alloc_buffer(bytes, dtype, shape.clone())?);
        }
        self.next += 1;
        Ok(self.buffers[self.next - 1].with_shape(shape)?)
    }
}

/// Records operations; each result is ready for the next one.
struct Pass<'a> {
    encoder: &'a mut CommandEncoder,
    registry: &'a mut KernelRegistry,
    device: &'a MlxDevice,
    scratch: &'a mut Scratch,
}

impl Pass<'_> {
    fn out(&mut self, rows: usize, width: usize) -> Result<MlxBuffer> {
        self.scratch
            .take(self.device, DType::F32, vec![rows, width])
    }

    fn linear(&mut self, x: &MlxBuffer, [weight, bias]: &Pair) -> Result<MlxBuffer> {
        let n = bias.element_count();
        let k = weight.element_count() / n;
        let m = x.element_count() / k;
        let product = self.out(m, n)?;
        dense_matmul_f32_f32_tensor(
            self.encoder,
            self.registry,
            self.device,
            weight,
            x,
            &product,
            &DenseMmF32F32Params {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                src0_batch: 1,
                src1_batch: 1,
            },
        )?;
        self.encoder.memory_barrier();
        bert_bias_add_into(
            self.encoder,
            self.registry,
            self.device,
            &product,
            bias,
            m as u32,
            n as u32,
            &product,
        )?;
        self.encoder.memory_barrier();
        Ok(product)
    }

    fn norm(&mut self, x: &MlxBuffer, [scale, bias]: &Pair) -> Result<MlxBuffer> {
        let width = scale.element_count();
        let rows = x.element_count() / width;
        let out = self.out(rows, width)?;
        bert_layer_norm_into(
            self.encoder,
            self.registry,
            self.device,
            x,
            scale,
            bias,
            1e-6,
            rows as u32,
            width as u32,
            &out,
        )?;
        self.encoder.memory_barrier();
        Ok(out)
    }

    fn add(&mut self, x: &MlxBuffer, y: &MlxBuffer) -> Result<MlxBuffer> {
        let [rows, width] = [y.shape()[0], y.shape()[1]];
        let out = self.out(rows, width)?;
        elementwise_add(
            self.encoder,
            self.registry,
            self.device.metal_device(),
            x,
            y,
            &out,
            rows * width,
            DType::F32,
        )?;
        self.encoder.memory_barrier();
        Ok(out)
    }

    fn rotate(&mut self, x: &MlxBuffer, places: &MlxBuffer, heads: u32) -> Result<MlxBuffer> {
        let rows = (places.element_count() / 4) as u32;
        let head = x.element_count() as u32 / rows / heads;
        let out = self.out(x.shape()[0], x.shape()[1])?;
        let params = RopeMultiParams {
            head_dim: head,
            rope_dim: head,
            n_heads: heads,
            seq_len: rows,
            freq_base: 10_000.,
            mode: RopeMultiMode::Vision,
            sections: [head / 4; 4],
        };
        dispatch_rope_multi_cached(
            self.encoder,
            self.registry,
            self.device,
            x,
            &out,
            places,
            params,
        )?;
        self.encoder.memory_barrier();
        Ok(out)
    }

    fn block(
        &mut self,
        block: &Block,
        state: &MlxBuffer,
        places: &MlxBuffer,
        heads: u32,
    ) -> Result<MlxBuffer> {
        let x = self.norm(state, &block.norm1)?;
        let [query, key, value] = &block.qkv;
        let query = self.linear(&x, query)?;
        let query = self.rotate(&query, places, heads)?;
        let key = self.linear(&x, key)?;
        let key = self.rotate(&key, places, heads)?;
        let value = self.linear(&x, value)?;
        let rows = (places.element_count() / 4) as u32;
        let (scratch, device) = (&mut *self.scratch, self.device);
        let x = vit_attention_flash_d72_gpu(
            self.encoder,
            self.registry,
            device,
            &query,
            &key,
            &value,
            rows,
            heads,
            72_f32.sqrt().recip(),
            &mut |dtype, shape| scratch.take(device, dtype, shape),
        )?;
        self.encoder.memory_barrier();
        let x = self.linear(&x, &block.proj)?;
        let state = self.add(state, &x)?;
        let x = self.norm(&state, &block.norm2)?;
        let x = self.linear(&x, &block.up)?;
        dispatch_gelu(
            self.encoder,
            self.registry,
            self.device.metal_device(),
            &x,
            &x,
        )?;
        self.encoder.memory_barrier();
        let x = self.linear(&x, &block.down)?;
        self.add(&state, &x)
    }
}

fn taps(index: usize, count: usize, side: usize) -> [(usize, f32); 2] {
    let pos = (index * (side - 1)) as f32 / (count - 1) as f32;
    let floor = pos as usize;
    let frac = pos - floor as f32;
    [(floor, 1. - frac), ((floor + 1).min(side - 1), frac)]
}

/// Adds the learned positions, stretched from their square table to the grid.
fn add_positions(grid: Grid, width: usize, side: usize, table: &[f32], dst: &mut [f32]) {
    for (i, row) in dst.chunks_exact_mut(width).enumerate() {
        let [y, x] = grid.coords(i);
        for (y, wy) in taps(y, grid.height, side) {
            for (x, wx) in taps(x, grid.width, side) {
                let source = &table[(y * side + x) * width..][..width];
                for (value, position) in row.iter_mut().zip(source) {
                    *value += wy * wx * position;
                }
            }
        }
    }
}

impl Tower {
    pub(crate) fn load(projector: &Projector) -> Result<Self> {
        let dims = projector.profile.dimensions();
        let file = projector.file();
        let executor = GraphExecutor::new(MlxDevice::new()?);
        let mut registry = KernelRegistry::new();
        register_vit_custom_shaders(&mut registry);
        register_bert_custom_shaders(&mut registry);
        mlx_native::ops::rope_multi::register(&mut registry);
        let device = executor.device();
        let tensor = |name: String| -> Result<MlxBuffer> {
            let values = file.load_tensor_f32(&name, device)?;
            ensure!(
                values.as_slice::<f32>()?.iter().all(|x| x.is_finite()),
                "the projector's {name} holds a value that is not a number"
            );
            Ok(values)
        };
        let pair = |name: &str| -> Result<Pair> {
            Ok([
                tensor(format!("{name}.weight"))?,
                tensor(format!("{name}.bias"))?,
            ])
        };
        let h = dims.hidden;
        let mut blocks = Vec::with_capacity(dims.depth);
        for i in 0..dims.depth {
            let part = |suffix: &str| pair(&format!("v.blk.{i}.{suffix}"));
            let [weight, bias] = part("attn_qkv")?;
            blocks.push(Block {
                norm1: part("ln1")?,
                qkv: [0, 1, 2].map(|i| {
                    [
                        weight.slice_view((i * h * h * 4) as u64, h * h),
                        bias.slice_view((i * h * 4) as u64, h),
                    ]
                }),
                proj: part("attn_out")?,
                norm2: part("ln2")?,
                up: part("ffn_up")?,
                down: part("ffn_down")?,
            });
        }
        Ok(Self {
            stem: stem(file, device, h)?,
            positions: file.read_tensor_f32_host("v.position_embd.weight")?,
            blocks,
            post: pair("v.post_ln")?,
            merger: [pair("mm.0")?, pair("mm.2")?],
            scratch: Default::default(),
            dims,
            registry,
            executor,
        })
    }

    /// Values in one text row.
    pub(crate) fn width(&self) -> usize {
        self.dims.projected
    }

    /// Text rows of one frame pair; an image is a single one. `stop` is asked
    /// between layers.
    pub(crate) fn pair(
        &mut self,
        input: &Prepared,
        index: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let grid = input.grid();
        let d = self.dims;
        let heads = d.heads as u32;
        let device = self.executor.device();
        let frame = grid.width * grid.height;
        let mut places = device.alloc_buffer(frame * 16, DType::I32, vec![4 * frame])?;
        let slots = places.as_mut_slice::<i32>()?;
        slots.fill(0);
        for i in 0..frame {
            let [y, x] = grid.coords(i);
            slots[i] = y as i32;
            slots[frame + i] = x as i32;
        }
        let [layer, ends] = &mut self.scratch;
        let patches = input
            .patches()
            .chunks_exact(frame * PATCH_WIDTH)
            .nth(index)
            .context("no such Qwen4 frame pair")?;
        let mut pixels =
            device.alloc_buffer(patches.len() * 4, DType::F32, vec![frame, PATCH_WIDTH])?;
        pixels.as_mut_slice::<f32>()?.copy_from_slice(patches);
        macro_rules! run {
            ($scratch:ident, $pass:ident => $body:expr) => {{
                let mut session = self.executor.begin()?;
                $scratch.next = 0;
                let mut $pass = Pass {
                    encoder: session.encoder_mut(),
                    registry: &mut self.registry,
                    device,
                    scratch: &mut *$scratch,
                };
                let out = $body?;
                session.finish()?;
                out
            }};
        }
        let mut state = run!(ends, pass => pass.linear(&pixels, &self.stem));
        add_positions(
            grid,
            d.hidden,
            d.side,
            &self.positions,
            state.as_mut_slice()?,
        );
        // A layer has finished with its input before it writes its last
        // buffer, which is the input of the next layer.
        for block in &self.blocks {
            ensure!(!stop(), "cancelled Qwen4 image");
            state = run!(layer, pass => pass.block(block, &state, &places, heads));
        }
        // The patches of one text row are already neighbours.
        let rows = run!(ends, pass => (|| -> Result<MlxBuffer> {
            let x = pass.norm(&state, &self.post)?;
            let x = pass.linear(&x, &self.merger[0])?;
            let x = vit_gelu_erf_f32_gpu(pass.encoder, pass.registry, device, &x)?;
            pass.encoder.memory_barrier();
            pass.linear(&x, &self.merger[1])
        })());
        let values = rows.as_slice::<f32>()?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "the Qwen4 image encoder produced a value that is not a number"
        );
        // The text model takes its input rows in BF16.
        Ok(values.iter().map(|&v| bf16::from_f32(v).to_f32()).collect())
    }
}

/// The two frames of a pair have a kernel each; the patches interleave them
/// inside each colour channel, so one product covers both.
fn stem(file: &GgufFile, device: &MlxDevice, hidden: usize) -> Result<Pair> {
    let mut weights =
        device.alloc_buffer(hidden * PATCH_WIDTH * 4, DType::F32, vec![hidden, PATCH_WIDTH])?;
    let dst = weights.as_mut_slice::<f32>()?;
    let plane = PATCH * PATCH;
    for (time, key) in ["v.patch_embd.weight", "v.patch_embd.weight.1"]
        .into_iter()
        .enumerate()
    {
        let source = file.read_tensor_f32_host(key)?;
        for (index, values) in source.chunks_exact(plane).enumerate() {
            let start = index / 3 * PATCH_WIDTH + (2 * (index % 3) + time) * plane;
            dst[start..start + plane].copy_from_slice(values);
        }
    }
    Ok([weights, file.load_tensor_f32("v.patch_embd.bias", device)?])
}

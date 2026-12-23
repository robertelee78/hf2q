//! Official Flash-1017 ViT and projector. Intermediate storage is F32, with
//! explicit BF16 rounding at the original activation boundaries.
use super::{PreparedImage, ValidatedProjector, MAX_IMAGE_TOKENS, ROPE_THETA};
use crate::inference::vision::vit_gpu::{register_vit_custom_shaders, vit_residual_add_gpu};
use crate::serve::gpu::GpuContext;
use anyhow::{ensure, Result};
use half::bf16;
use mlx_native::ops::{
    deepseek41_served_norm::{dispatch_deepseek41_served_norm, ServedNorm},
    deepseek41_vision::{
        dispatch_deepseek41_vision_swiglu_bf16, dispatch_deepseek41_vision_unfold3x3, served,
    },
    elementwise::scalar_mul_f32_with_precision,
    encode_helpers::{as_bytes, KernelArg},
    ActivationPrecision::Bf16,
};
use mlx_native::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice};

use mlx_native::metal::MTLSize;

mod attention;
mod rope;

const ROTATE: &str = "deepseek41_vision_split_rotate";
const LINEAR: &str = "deepseek41_vision_linear_ordered";
const RMS: &str = "deepseek41_vision_rms_ordered";
const UNFOLD_PROJECTION: &str = "deepseek41_vision_unfold_projection";
const GELU: &str = "deepseek41_vision_gelu_ordered";
const WIDTH: usize = 1024;
const PATCH: usize = 3 * 14 * 14;
const MLP: usize = 2816;
const TEXT: usize = 5120;

struct Linear {
    weight: MlxBuffer,
    bias: Option<MlxBuffer>,
    input: usize,
    output: usize,
}

struct Layer {
    ln1: MlxBuffer,
    ln2: MlxBuffer,
    qkv: Linear,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

pub struct VisionEncoder {
    ctx: GpuContext,
    served: bool,
    patch: Linear,
    layers: Vec<Layer>,
    norm: MlxBuffer,
    align: [Linear; 2],
    start: MlxBuffer,
    newline: MlxBuffer,
    end: MlxBuffer,
}

impl VisionEncoder {
    pub fn load(projector: &ValidatedProjector<'_>) -> Result<Self> {
        let mut ctx = GpuContext::new()?;
        let (_, registry) = ctx.split();
        register_vit_custom_shaders(registry);
        for name in [
            LINEAR,
            RMS,
            attention::TILES,
            attention::FOLD,
            ROTATE,
            GELU,
            UNFOLD_PROJECTION,
        ] {
            registry.register_source(name, include_str!("encoder/ordered.metal"));
        }
        let load = |name: &str| -> Result<MlxBuffer> {
            // Q8_0 matrices and packed vectors run as their exact F32 values.
            Ok(if super::mapped_as_stored(projector.gguf(), name)? {
                projector.gguf().load_tensor_mapped(name, ctx.device())?
            } else {
                projector.gguf().load_tensor_f32(name, ctx.device())?
            })
        };
        let linear = |name: &str, input, output, bias: bool| -> Result<Linear> {
            Ok(Linear {
                weight: load(&format!("{name}.weight"))?.with_shape(vec![output, input])?,
                bias: bias.then(|| load(&format!("{name}.bias"))).transpose()?,
                input,
                output,
            })
        };
        let mut layers = Vec::with_capacity(32);
        for i in 0..32 {
            let name = |suffix: &str| format!("v.blk.{i}.{suffix}");
            layers.push(Layer {
                ln1: load(&name("ln1.weight"))?,
                ln2: load(&name("ln2.weight"))?,
                qkv: linear(&name("attn_qkv"), WIDTH, 3 * WIDTH, true)?,
                out: linear(&name("attn_out"), WIDTH, WIDTH, true)?,
                gate: linear(&name("ffn_gate"), WIDTH, MLP, false)?,
                up: linear(&name("ffn_up"), WIDTH, MLP, false)?,
                down: linear(&name("ffn_down"), MLP, WIDTH, false)?,
            });
        }
        Ok(Self {
            served: false,
            patch: linear("v.patch_embd", PATCH, WIDTH, true)?,
            layers,
            norm: load("v.post_ln.weight")?,
            align: [
                linear("mm.1", WIDTH * 9, TEXT, true)?,
                linear("mm.2", TEXT, TEXT, true)?,
            ],
            start: load("v.token_embd.img_start")?,
            newline: load("v.image_newline")?,
            end: load("v.token_embd.img_end")?,
            ctx,
        })
    }

    /// Select arithmetic once when the owning session selects served execution.
    pub(crate) fn enable_served(&mut self) {
        self.served = true;
    }

    /// One row for every image-span token, including learned delimiters.
    pub fn encode(&mut self, image: &PreparedImage) -> Result<Vec<bf16>> {
        self.encode_with(image, |_, _| Ok(()))
    }

    fn encode_with(
        &mut self,
        image: &PreparedImage,
        mut observe: impl FnMut(Stage, &MlxBuffer) -> Result<()>,
    ) -> Result<Vec<bf16>> {
        let h = image.vit_h;
        let w = image.vit_w;
        let rows = h
            .checked_mul(w)
            .filter(|&r| r > 0 && r <= 9 * MAX_IMAGE_TOKENS as usize)
            .ok_or_else(|| anyhow::anyhow!("invalid DeepSeek-V4.1 image grid"))?;
        let (lh, lw) = (h.div_ceil(3), w.div_ceil(3));
        let span = lh * (lw + 1) + 2;
        ensure!(
            span <= MAX_IMAGE_TOKENS as usize
                && (lh, lw) == (image.llm_h, image.llm_w)
                && image.patches.len() == rows * PATCH
                && image.types.len() == span,
            "DeepSeek-V4.1 patch or image span geometry mismatch"
        );
        let mut input =
            self.ctx
                .device()
                .alloc_buffer(rows * PATCH * 4, DType::F32, vec![rows, PATCH])?;
        for (out, patch) in input
            .as_logical_mut_slice::<f32>()?
            .iter_mut()
            .zip(&image.patches)
        {
            *out = patch.to_f32();
        }
        let patch = &self.patch;
        let mut x = run(&mut self.ctx, self.served, rows, |g| {
            g.linear(&input, patch)
        })?;
        drop(input);
        observe(Stage::Patch, &x)?;
        let (axis, mut scratch) = if self.served {
            (rope::served_table(self.ctx.device(), h.max(w))?, None)
        } else {
            (
                rope::table(self.ctx.device(), h.max(w))?,
                Some(attention::Scratch::new(self.ctx.device(), rows)?),
            )
        };
        // Bound transient activation ownership even at the 1024-token cap.
        for layer in &self.layers {
            let qkv = run(&mut self.ctx, self.served, rows, |g| {
                g.project_qkv(&x, layer, &axis, w)
            })?;
            let attention = if let Some(scratch) = &mut scratch {
                scratch.apply(&mut self.ctx, qkv)?
            } else {
                run(&mut self.ctx, self.served, rows, |g| {
                    let out = g.allocate(WIDTH)?;
                    served::attention(
                        g.encoder,
                        g.registry,
                        g.device.metal_device(),
                        [&qkv.0, &qkv.1, &qkv.2],
                        &out,
                    )?;
                    Ok(out)
                })?
            };
            x = run(&mut self.ctx, self.served, rows, |g| {
                g.finish_block(&x, layer, attention)
            })?;
            observe(Stage::Block, &x)?;
        }
        x = run(&mut self.ctx, self.served, rows, |g| g.norm(&x, &self.norm))?;
        observe(Stage::Tower, &x)?;
        let aligned = run(&mut self.ctx, self.served, lh * lw, |g| {
            g.project(&x, h, w, &self.align)
        })?;
        observe(Stage::Aligner, &aligned)?;
        let mut output = Vec::with_capacity(span * TEXT);
        let mut extend = |data: &[f32]| output.extend(data.iter().copied().map(bf16::from_f32));
        extend(self.start.as_logical_slice::<f32>()?);
        for row in aligned.as_logical_slice::<f32>()?.chunks_exact(lw * TEXT) {
            extend(row);
            extend(self.newline.as_logical_slice::<f32>()?);
        }
        extend(self.end.as_logical_slice::<f32>()?);
        Ok(output)
    }
}

enum Stage {
    Patch,
    Block,
    Tower,
    Aligner,
}

struct Pass<'a> {
    encoder: &'a mut CommandEncoder,
    registry: &'a mut KernelRegistry,
    device: &'a MlxDevice,
    served: bool,
    rows: usize,
}

fn run<T>(
    ctx: &mut GpuContext,
    served: bool,
    rows: usize,
    encode: impl FnOnce(&mut Pass<'_>) -> Result<T>,
) -> Result<T> {
    let (executor, registry) = ctx.split();
    let mut session = executor
        .begin()
        .map(crate::inference::native_observation::session)?;
    let result = encode(&mut Pass {
        encoder: session.encoder_mut(),
        registry,
        device: executor.device(),
        served,
        rows,
    });
    session.finish()?;
    result
}

impl Pass<'_> {
    fn allocate(&self, width: usize) -> Result<MlxBuffer> {
        Ok(self
            .device
            .alloc_buffer(self.rows * width * 4, DType::F32, vec![self.rows, width])?)
    }
    fn round(&mut self, buffer: MlxBuffer, width: usize) -> Result<MlxBuffer> {
        self.encoder.memory_barrier();
        scalar_mul_f32_with_precision(
            self.encoder,
            self.registry,
            self.device.metal_device(),
            &buffer,
            &buffer,
            self.rows * width,
            1.,
            Bf16,
        )?;
        self.encoder.memory_barrier();
        Ok(buffer)
    }
    fn dispatch(
        &mut self,
        name: &str,
        args: &[(u64, KernelArg<'_>)],
        gx: usize,
        gy: usize,
        threads: u64,
    ) -> Result<()> {
        let pipeline = self
            .registry
            .get_pipeline(name, self.device.metal_device())?;
        ensure!(
            pipeline.thread_execution_width() == 32
                && pipeline.max_total_threads_per_threadgroup() >= threads,
            "incompatible vision SIMD group"
        );
        self.encoder.encode_threadgroups_with_args(
            pipeline,
            args,
            MTLSize::new(gx as u64, gy as u64, 1),
            MTLSize::new(threads, 1, 1),
        );
        self.encoder.memory_barrier();
        Ok(())
    }

    fn linear(&mut self, x: &MlxBuffer, weights: &Linear) -> Result<MlxBuffer> {
        if self.served {
            let result = self.allocate(weights.output)?;
            served::linear(
                self.encoder,
                self.registry,
                self.device.metal_device(),
                x,
                &weights.weight,
                weights.bias.as_ref(),
                &result,
            )?;
            return Ok(result);
        }
        let format = match weights.weight.dtype() {
            DType::BF16 => 0,
            DType::F16 => 1,
            DType::F32 => 2,
            other => anyhow::bail!("unexpected vision projection type {other:?}"),
        };
        let dims = [
            self.rows as u32,
            weights.input as u32,
            weights.output as u32,
            format,
            u32::from(weights.bias.is_some()),
        ];
        let result = self.allocate(weights.output)?;
        let (kernel, groups) = if weights.input == 9 * WIDTH && self.rows > 1 {
            (UNFOLD_PROJECTION, weights.output / 8)
        } else {
            (LINEAR, weights.output)
        };
        self.dispatch(
            kernel,
            &[
                (0, KernelArg::Bytes(as_bytes(&dims))),
                (1, KernelArg::Buffer(x)),
                (2, KernelArg::Buffer(&weights.weight)),
                (3, KernelArg::Buffer(weights.bias.as_ref().unwrap_or(x))),
                (4, KernelArg::Buffer(&result)),
            ],
            groups,
            self.rows.div_ceil(4),
            32,
        )?;
        Ok(result)
    }

    fn norm(&mut self, x: &MlxBuffer, gain: &MlxBuffer) -> Result<MlxBuffer> {
        let result = self.allocate(WIDTH)?;
        if self.served {
            dispatch_deepseek41_served_norm(
                self.encoder,
                self.registry,
                self.device,
                x,
                gain,
                &result,
                1e-6,
                ServedNorm::Matrix,
            )?;
            return Ok(result);
        }
        self.dispatch(
            RMS,
            &[
                (0, KernelArg::Buffer(x)),
                (1, KernelArg::Buffer(gain)),
                (2, KernelArg::Buffer(&result)),
            ],
            self.rows,
            1,
            32,
        )?;
        Ok(result)
    }

    fn add(&mut self, x: &MlxBuffer, y: &MlxBuffer) -> Result<MlxBuffer> {
        let value = vit_residual_add_gpu(
            self.encoder,
            self.registry,
            self.device,
            x,
            y,
            (self.rows * WIDTH) as u32,
        )?;
        self.round(value, WIDTH)
    }
    fn project_qkv(
        &mut self,
        input: &MlxBuffer,
        layer: &Layer,
        axis: &MlxBuffer,
        w: usize,
    ) -> Result<(MlxBuffer, MlxBuffer, MlxBuffer)> {
        let norm = self.norm(input, &layer.ln1)?;
        let qkv = self.linear(&norm, &layer.qkv)?;
        let (q, k, v) = (
            self.allocate(WIDTH)?,
            self.allocate(WIDTH)?,
            self.allocate(WIDTH)?,
        );
        let width = w as u32;
        self.dispatch(
            ROTATE,
            &[
                (0, KernelArg::Bytes(as_bytes(&width))),
                (1, KernelArg::Buffer(&qkv)),
                (2, KernelArg::Buffer(axis)),
                (3, KernelArg::Buffer(&q)),
                (4, KernelArg::Buffer(&k)),
                (5, KernelArg::Buffer(&v)),
            ],
            2,
            self.rows,
            256,
        )?;
        Ok((q, k, v))
    }

    fn finish_block(
        &mut self,
        input: &MlxBuffer,
        layer: &Layer,
        attention: MlxBuffer,
    ) -> Result<MlxBuffer> {
        let attn = self.linear(&attention, &layer.out)?;
        let x = self.add(input, &attn)?;
        let norm = self.norm(&x, &layer.ln2)?;
        let gate = self.linear(&norm, &layer.gate)?;
        let up = self.linear(&norm, &layer.up)?;
        let hidden = self.allocate(MLP)?;
        let swiglu = if self.served {
            served::swiglu
        } else {
            dispatch_deepseek41_vision_swiglu_bf16
        };
        swiglu(
            self.encoder,
            self.registry,
            self.device.metal_device(),
            &gate,
            &up,
            &hidden,
        )?;
        self.encoder.memory_barrier();
        let down = self.linear(&hidden, &layer.down)?;
        self.add(&x, &down)
    }
    fn project(
        &mut self,
        x: &MlxBuffer,
        h: usize,
        w: usize,
        weights: &[Linear; 2],
    ) -> Result<MlxBuffer> {
        let patches = self.allocate(9 * WIDTH)?;
        dispatch_deepseek41_vision_unfold3x3(
            self.encoder,
            self.registry,
            self.device.metal_device(),
            x,
            &patches,
            h as u32,
            w as u32,
            WIDTH as u32,
        )?;
        self.encoder.memory_barrier();
        let hidden = self.linear(&patches, &weights[0])?;
        let activated = self.allocate(TEXT)?;
        if self.served {
            served::gelu(
                self.encoder,
                self.registry,
                self.device.metal_device(),
                &hidden,
                &activated,
            )?;
        } else {
            self.dispatch(
                GELU,
                &[
                    (0, KernelArg::Buffer(&hidden)),
                    (1, KernelArg::Buffer(&activated)),
                ],
                self.rows * TEXT / 256,
                1,
                256,
            )?;
        }
        self.linear(&activated, &weights[1])
    }
}

#[cfg(test)]
mod tests;

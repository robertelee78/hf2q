//! The layers of an ordinary projector, on the GPU in F32 with F16 attention, as
//! the other vision encoders and the peer compute them. The converted control
//! bundle keeps the exact arithmetic of [`Block`](super::Block).
use super::attention::Rotary;
use super::math::Compute;
use super::storage::{decoded, StoredMatrix};
use super::Dimensions;
use crate::inference::models::bert::bert_gpu::{
    bert_bias_add_into, bert_layer_norm_into, register_bert_custom_shaders,
};
use crate::inference::vision::vit_gpu::{register_vit_custom_shaders, vit_flash_attention_f16};
use anyhow::{Context, Result};
use mlx_native::ops::encode_helpers::KernelArg;
use mlx_native::{CommandEncoder, DType, GgufFile, KernelRegistry, MTLSize, MlxBuffer, MlxDevice};

const HEAD: usize = 64;
const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Rows of all heads with their bias, turned by their place, to one head after
// the other. Neighbouring values are a pair; `at` is a pair and a row.
kernel void inkling_vision_split(
    device const float2* x    [[buffer(0)]],
    device const float2* bias [[buffer(1)]],
    device const float2* turn [[buffer(2)]], // sine, cosine
    device half2* out         [[buffer(3)]],
    constant uint3& p         [[buffer(4)]], // heads, rows, turned
    uint2 at [[thread_position_in_grid]])
{
    const uint pair = at.x % 32;
    float2 v = x[at.y * p.x * 32 + at.x] + bias[at.x];
    if (p.z != 0) {
        const float2 t = turn[at.y * 32 + pair];
        v = float2(v.x * t.y - v.y * t.x, v.y * t.y + v.x * t.x);
    }
    out[(at.x / 32 * p.y + at.y) * 32 + pair] = half2(v);
}

kernel void inkling_vision_join(
    device const half2* x [[buffer(0)]],
    device float2* out    [[buffer(1)]],
    constant uint3& p     [[buffer(2)]],
    uint2 at [[thread_position_in_grid]])
{
    out[at.y * p.x * 32 + at.x] = float2(x[(at.x / 32 * p.y + at.y) * 32 + at.x % 32]);
}

kernel void inkling_vision_residual(
    device float2* state       [[buffer(0)]],
    device const float2* x     [[buffer(1)]],
    device const float2* bias  [[buffer(2)]],
    device const float2* scale [[buffer(3)]],
    constant uint3& p          [[buffer(4)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint i = at.y * p.x * 32 + at.x;
    state[i] += (x[i] + bias[at.x]) * scale[at.x];
}
"#;

type Linear = (StoredMatrix, MlxBuffer);
type Norm = [MlxBuffer; 2];

struct Layer {
    before: Norm,
    qkv: [Linear; 3],
    out: Linear,
    scale: MlxBuffer,
    after: Norm,
    up: Linear,
    down: Linear,
    scale2: MlxBuffer,
}

pub(super) struct Layers(Vec<Layer>);

/// For one picture; every layer uses the same buffers.
pub(super) struct Scratch {
    turns: MlxBuffer,
    /// As wide as the state.
    narrow: MlxBuffer,
    /// Four times as wide: queries, keys and values, or the feed-forward rows.
    wide: MlxBuffer,
    /// F16: queries, keys, values and what the attention makes of them.
    heads: MlxBuffer,
}

impl Scratch {
    pub fn new(ctx: &Compute, rows: usize, width: usize, rotary: &Rotary) -> Result<Self> {
        let mut turns = ctx.alloc(rows, HEAD)?;
        turns
            .as_mut_slice::<f32>()?
            .copy_from_slice(&rotary.pairs());
        Ok(Self {
            turns,
            narrow: ctx.alloc(rows, width)?,
            wide: ctx.alloc(rows, 4 * width)?,
            heads: ctx.device.alloc_buffer(
                rows * 4 * width * 2,
                DType::F16,
                vec![rows, 4 * width],
            )?,
        })
    }
}

fn vector(
    ctx: &Compute,
    file: &GgufFile,
    key: &str,
    width: usize,
    rounded: &mut usize,
) -> Result<MlxBuffer> {
    let mut out = ctx.alloc(1, width)?;
    out.as_mut_slice::<f32>()?
        .copy_from_slice(&decoded(file, key, &[width], rounded)?);
    Ok(out)
}

struct Pass<'a> {
    encoder: CommandEncoder,
    registry: &'a mut KernelRegistry,
    device: &'a MlxDevice,
    rows: usize,
    width: usize,
}

impl Pass<'_> {
    /// One of the kernels above, for each pair of values of each row.
    fn pairs(&mut self, name: &str, buffers: &[&MlxBuffer], turned: bool) -> Result<()> {
        let pipeline = self
            .registry
            .get_pipeline(name, self.device.metal_device())
            .with_context(|| format!("compile {name}"))?;
        // A uint3 of Metal takes four places.
        let heads = self.width / HEAD;
        let sizes = [heads as u32, self.rows as u32, u32::from(turned), 0];
        let mut arguments: Vec<_> = (0..)
            .zip(buffers.iter().map(|&buffer| KernelArg::Buffer(buffer)))
            .collect();
        arguments.push((
            buffers.len() as u64,
            KernelArg::Bytes(bytemuck::cast_slice(&sizes)),
        ));
        self.encoder.encode_with_args(
            pipeline,
            &arguments,
            MTLSize::new(self.width as u64 / 2, self.rows as u64, 1),
            MTLSize::new(32, 8, 1),
        );
        Ok(())
    }

    fn norm(&mut self, x: &MlxBuffer, [gain, bias]: &Norm, out: &MlxBuffer) -> Result<()> {
        let (rows, width) = (self.rows as u32, self.width as u32);
        bert_layer_norm_into(
            &mut self.encoder,
            self.registry,
            self.device,
            x,
            gain,
            bias,
            1e-5,
            rows,
            width,
            out,
        )?;
        self.encoder.memory_barrier();
        Ok(())
    }

    fn product(&mut self, x: &MlxBuffer, weight: &StoredMatrix, out: &MlxBuffer) -> Result<()> {
        weight.dispatch(&mut self.encoder, self.registry, self.device, x, out)
    }
}

impl Layers {
    pub fn load(
        ctx: &mut Compute,
        file: &GgufFile,
        dims: Dimensions,
        rounded: &mut usize,
    ) -> Result<Self> {
        for name in ["split", "join", "residual"] {
            ctx.registry
                .register_source(format!("inkling_vision_{name}"), SOURCE);
        }
        mlx_native::ops::flash_attn_prefill::register(&mut ctx.registry);
        register_vit_custom_shaders(&mut ctx.registry);
        register_bert_custom_shaders(&mut ctx.registry);
        let w = dims.width;
        let mut layers = Vec::with_capacity(dims.depth);
        for i in 0..dims.depth {
            let key = |name: &str| format!("v.blk.{i}.{name}");
            let mut vector = |name: &str, n| vector(ctx, file, &key(name), n, rounded);
            let mut linear = |name: &str, input, output| -> Result<Linear> {
                let weight = key(&format!("{name}.weight"));
                Ok((
                    StoredMatrix::load(&ctx.device, file, &weight, output, input)?,
                    vector(&format!("{name}.bias"), output)?,
                ))
            };
            let qkv = [
                linear("attn_q", w, w)?,
                linear("attn_k", w, w)?,
                linear("attn_v", w, w)?,
            ];
            let out = linear("attn_out", w, w)?;
            let up = linear("ffn_up", w, 4 * w)?;
            let down = linear("ffn_down", 4 * w, w)?;
            layers.push(Layer {
                qkv,
                out,
                up,
                down,
                before: [vector("ln1.weight", w)?, vector("ln1.bias", w)?],
                scale: vector("ls1.weight", w)?,
                after: [vector("ln2.weight", w)?, vector("ln2.bias", w)?],
                scale2: vector("ls2.weight", w)?,
            });
        }
        Ok(Self(layers))
    }

    /// Runs layer `i` on `state`; false after the last one.
    pub fn apply(
        &self,
        ctx: &mut Compute,
        i: usize,
        state: &MlxBuffer,
        s: &Scratch,
    ) -> Result<bool> {
        let Some(layer) = self.0.get(i) else {
            return Ok(false);
        };
        let &[rows, w] = state.shape() else {
            anyhow::bail!("Inkling vision state rank")
        };
        let part = |b: &MlxBuffer, i: usize| -> Result<MlxBuffer> {
            let bytes = i * rows * w * b.dtype().size_of();
            Ok(b.slice_view(bytes as u64, rows * w)
                .with_shape(vec![rows, w])?)
        };
        let mut pass = Pass {
            encoder: ctx.device.command_encoder()?,
            registry: &mut ctx.registry,
            device: &ctx.device,
            rows,
            width: w,
        };
        pass.norm(state, &layer.before, &s.narrow)?;
        let wide = [part(&s.wide, 0)?, part(&s.wide, 1)?, part(&s.wide, 2)?];
        let [q, k, v, out] = [0, 1, 2, 3].map(|i| part(&s.heads, i));
        let (heads, out) = ([q?, k?, v?], out?);
        for (x, (weight, _)) in wide.iter().zip(&layer.qkv) {
            pass.product(&s.narrow, weight, x)?;
        }
        pass.encoder.memory_barrier();
        for (i, (x, (_, bias))) in wide.iter().zip(&layer.qkv).enumerate() {
            pass.pairs(
                "inkling_vision_split",
                &[x, bias, &s.turns, &heads[i]],
                i < 2,
            )?;
        }
        pass.encoder.memory_barrier();
        vit_flash_attention_f16(
            &mut pass.encoder,
            pass.registry,
            pass.device,
            [&heads[0], &heads[1], &heads[2]],
            &out,
            rows as u32,
            (w / HEAD) as u32,
            HEAD as u32,
            (HEAD as f32).sqrt().recip(),
        )?;
        pass.encoder.memory_barrier();
        pass.pairs("inkling_vision_join", &[&out, &s.narrow], false)?;
        pass.encoder.memory_barrier();
        pass.product(&s.narrow, &layer.out.0, &wide[0])?;
        pass.encoder.memory_barrier();
        pass.pairs(
            "inkling_vision_residual",
            &[state, &wide[0], &layer.out.1, &layer.scale],
            false,
        )?;
        pass.encoder.memory_barrier();
        pass.norm(state, &layer.after, &s.narrow)?;
        pass.product(&s.narrow, &layer.up.0, &s.wide)?;
        pass.encoder.memory_barrier();
        bert_bias_add_into(
            &mut pass.encoder,
            pass.registry,
            pass.device,
            &s.wide,
            &layer.up.1,
            rows as u32,
            4 * w as u32,
            &s.wide,
        )?;
        pass.encoder.memory_barrier();
        let gelu = pass
            .registry
            .get_pipeline("vit_gelu_erf_f32", pass.device.metal_device())
            .context("compile vit_gelu_erf_f32")?;
        pass.encoder.encode(
            gelu,
            &[(0, &s.wide), (1, &s.wide)],
            MTLSize::new((rows * 4 * w) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        pass.encoder.memory_barrier();
        pass.product(&s.wide, &layer.down.0, &s.narrow)?;
        pass.encoder.memory_barrier();
        pass.pairs(
            "inkling_vision_residual",
            &[state, &s.narrow, &layer.down.1, &layer.scale2],
            false,
        )?;
        pass.encoder.commit_and_wait()?;
        Ok(true)
    }
}

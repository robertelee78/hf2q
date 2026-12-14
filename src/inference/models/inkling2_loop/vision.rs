//! ADR-070 V1. The only production weight authority is the verified C2 set.
//! Each image owns an independent class, position domain and attention call.
//! No implicit model-family selection or text-only execution lives here.
mod attention;
mod image;
mod math;
#[cfg(test)]
mod proof;
#[cfg(test)]
mod tests;

use std::path::{absolute, Path};

use anyhow::{ensure, Context, Result};
use mlx_native::{GgufFile, MlxBuffer};

use crate::convert::arch::inkling2_loop::VerifiedSet;
use crate::core::split_artifact::resolve_split_bundle;
use attention::{attend, Rotary};
pub use image::{Batch, Image};
use math::{bf, gelu, vector, Compute, Linear, Norm, Trace};

#[derive(Clone, Copy)]
struct Dimensions {
    width: usize,
    heads: usize,
    output: usize,
    depth: usize,
}

const OFFICIAL: Dimensions = Dimensions {
    width: 1024,
    heads: 16,
    output: 2304,
    depth: 23,
};

/// `TextOnly` reports absence, never authorizes loading unverified text. A
/// corrupt, incomplete or ambiguous declared bundle is always an error.
pub enum Binding {
    TextOnly { reason: &'static str },
    Ready(Box<Tower>),
}

impl Batch<'_> {
    /// A bare text path has no automatic vision binding. Explicit selection
    /// must name exactly the unique immutable projector of this generation;
    /// preflight that assertion using just the small descriptor and stats.
    pub fn bind(&self, model: &Path, explicit: Option<&Path>) -> Result<Binding> {
        let Some(snapshot) = resolve_split_bundle(model)? else {
            ensure!(
                explicit.is_none(),
                "explicit Inkling projector requires a C2 descriptor"
            );
            return Ok(Binding::TextOnly {
                reason: "no bound Inkling projector descriptor; image input unavailable",
            });
        };
        let path = snapshot
            .projector_path()
            .context("missing bound Inkling projector")?;
        if let Some(requested) = explicit {
            ensure!(
                absolute(requested)? == absolute(path)?,
                "explicit Inkling projector is not the bound companion"
            );
        }
        // Never re-resolve a mutable public name. Compare the retained set
        // identity as well as the immutable companion path before placement.
        let set = VerifiedSet::open(snapshot.manifest_path())?;
        ensure!(
            set.projector_path() == path
                && set.identity == snapshot.manifest().text.identity_sha256,
            "Inkling generation changed during projector binding"
        );
        let mut tower = Tower::load(&set.projector, OFFICIAL)?;
        set.validate()?;
        tower.identity = set.identity;
        Ok(Binding::Ready(Box::new(tower)))
    }
}

struct Block {
    before: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    lambda1: Vec<f32>,
    after: Norm,
    up: Linear,
    down: Linear,
    lambda2: Vec<f32>,
}

fn residual(state: &mut MlxBuffer, update: MlxBuffer, scale: &[f32]) -> Result<()> {
    for (i, (x, &y)) in state
        .as_mut_slice::<f32>()?
        .iter_mut()
        .zip(update.as_slice::<f32>()?)
        .enumerate()
    {
        *x = bf(*x + bf(scale[i % scale.len()] * y));
    }
    Ok(())
}

impl Block {
    fn load(ctx: &Compute, file: &GgufFile, i: usize, w: usize) -> Result<Self> {
        let key = |name: &str| format!("v.blk.{i}.{name}");
        let project =
            |name, input, output| Linear::load(ctx, file, &key(name), input, output, true);
        Ok(Self {
            before: Norm::load(file, &key("ln1"), w)?,
            q: project("attn_q", w, w)?,
            k: project("attn_k", w, w)?,
            v: project("attn_v", w, w)?,
            out: project("attn_out", w, w)?,
            lambda1: vector(file, &key("ls1.gamma"), &[w])?,
            after: Norm::load(file, &key("ln2"), w)?,
            up: project("ffn_up", w, 4 * w)?,
            down: project("ffn_down", 4 * w, w)?,
            lambda2: vector(file, &key("ls2.gamma"), &[w])?,
        })
    }

    fn apply(
        &self,
        ctx: &mut Compute,
        state: &mut MlxBuffer,
        rotary: &Rotary,
        dims: Dimensions,
        index: usize,
        trace: &mut Trace<'_>,
    ) -> Result<()> {
        let z = self.before.apply(ctx, state)?;
        let mut q = self.q.apply(ctx, &z)?;
        let mut k = self.k.apply(ctx, &z)?;
        let v = self.v.apply(ctx, &z)?;
        drop(z);
        rotary.rotate(q.as_mut_slice()?);
        rotary.rotate(k.as_mut_slice()?);
        let shape = [state.shape()[0], dims.heads, dims.width / dims.heads];
        trace.layer(index, "query", &shape, &q)?;
        trace.layer(index, "key", &shape, &k)?;
        let attention = attend(ctx, dims, q, k, v)?;
        trace.layer(index, "attention", state.shape(), &attention)?;
        residual(state, self.out.apply(ctx, &attention)?, &self.lambda1)?;
        drop(attention);
        let z = self.after.apply(ctx, state)?;
        let mut up = self.up.apply(ctx, &z)?;
        drop(z);
        gelu(&mut up)?;
        residual(state, self.down.apply(ctx, &up)?, &self.lambda2)?;
        trace.layer(index, "output", state.shape(), state)
    }
}

pub struct Tower {
    identity: String,
    ctx: Compute,
    dims: Dimensions,
    patch: Linear,
    table: Vec<f32>,
    class: Vec<f32>,
    pre: Norm,
    layers: Vec<Block>,
    adapter: [Linear; 2],
}

impl Tower {
    /// Exact C2 text-set identity to require at the splice boundary.
    pub fn identity(&self) -> &str {
        &self.identity
    }

    fn load(file: &GgufFile, dims: Dimensions) -> Result<Self> {
        ensure!(
            file.tensor_count() == 8 + 18 * dims.depth,
            "incomplete Inkling vision weights"
        );
        let ctx = Compute::new()?;
        let w = dims.width;
        let mut class = vector(file, "v.class_embd", &[w])?;
        for (x, y) in class
            .iter_mut()
            .zip(vector(file, "v.cls_position_embd", &[w])?)
        {
            *x = bf(*x + y);
        }
        let layers = (0..dims.depth)
            .map(|i| Block::load(&ctx, file, i, w))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            identity: String::new(),
            patch: Linear::load(&ctx, file, "v.patch_embd", image::CHANNELS, w, false)?,
            table: vector(file, "v.position_embd.weight", &[1024, w])?,
            class,
            pre: Norm::load(file, "v.pre_ln", w)?,
            layers,
            adapter: [
                Linear::load(&ctx, file, "mm.0", 4 * w, 4 * w, false)?,
                Linear::load(&ctx, file, "mm.2", 4 * w, dims.output, false)?,
            ],
            dims,
            ctx,
        })
    }

    /// Each result is a separate `[merged rows * merged columns, 2304]`
    /// F32 Metal buffer of widened BF16 soft tokens, in input order.
    pub fn forward(&mut self, batch: &Batch<'_>) -> Result<Vec<MlxBuffer>> {
        batch
            .images
            .iter()
            .map(|&image| self.run(image, &mut Trace(None)))
            .collect()
    }

    fn run(&mut self, image: Image<'_>, trace: &mut Trace<'_>) -> Result<MlxBuffer> {
        let dims = self.dims;
        let w = dims.width;
        let count = image.count();
        let ctx = &mut self.ctx;
        let mut state = {
            let flat = image.patches(ctx, trace)?;
            let patch = self.patch.apply(ctx, &flat)?;
            drop(flat);
            let mut joined = ctx.alloc(1 + 4 * count, w)?;
            let (cls, rows) = joined.as_mut_slice::<f32>()?.split_at_mut(w);
            cls.copy_from_slice(&self.class);
            image::interpolate(image.grid, &self.table, w, rows);
            let projected = patch.as_slice::<f32>()?;
            trace.f32("patch", patch.shape(), projected)?;
            trace.f32("learned", patch.shape(), rows)?;
            trace.f32("cls", &[w], cls)?;
            for (v, x) in rows.iter_mut().zip(projected) {
                *v = bf(*v + x);
            }
            self.pre.apply(ctx, &joined)?
        };
        let rotary = Rotary::new(image.grid, dims, trace)?;
        trace.f32("pre", state.shape(), state.as_slice()?)?;
        for (i, layer) in self.layers.iter().enumerate() {
            layer
                .apply(ctx, &mut state, &rotary, dims, i, trace)
                .with_context(|| format!("Inkling vision layer {i}"))?;
        }
        // Drop exactly one class. Each group of four patches is contiguous
        // by construction, so merging is a checked view, not a gather.
        let merged = state
            .slice_view((w * 4) as u64, count * 4 * w)
            .with_shape(vec![count, 4 * w])?;
        trace.f32("merged", merged.shape(), merged.as_slice()?)?;
        let mut hidden = self.adapter[0].apply(ctx, &merged)?;
        gelu(&mut hidden)?;
        let soft = self.adapter[1].apply(ctx, &hidden)?;
        let values = soft.as_slice::<f32>()?;
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "nonfinite Inkling image embeddings"
        );
        trace.f32("soft", soft.shape(), values)?;
        Ok(soft)
    }
}

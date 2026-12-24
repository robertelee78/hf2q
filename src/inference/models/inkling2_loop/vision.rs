//! ADR-070 V1/V2. Public companions and verified C2 controls have separate loaders.
//! Each image owns an independent class, position domain and attention call.
mod attention;
mod image;
mod layers;
mod math;
mod public;
pub(crate) mod storage;
pub use storage::PublicResources;
#[cfg(test)]
mod proof;
#[cfg(test)]
mod tests;

use std::path::{absolute, Path};
use std::task::Poll;

use anyhow::{ensure, Context, Result};
use mlx_native::{GgufFile, MlxBuffer, MlxDevice};

use crate::convert::arch::inkling2_loop::VerifiedSet;
use crate::core::split_artifact::resolve_split_bundle;
use attention::{attend, Rotary};
pub(crate) use image::{largest_buffer, on_checkerboard, serving_bytes};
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
        let tower = Tower::from_set(&set)?;
        set.validate()?;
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

enum Layers {
    /// Of the converted control bundle.
    Exact(Vec<Block>),
    Public(layers::Layers),
}

impl Layers {
    /// Change it with any kernel or rounding of the tower: rows with equal keys
    /// are taken as equal without comparing them.
    fn arithmetic(&self) -> &'static str {
        match self {
            Self::Exact(_) => "inkling2-tower-exact/v1",
            Self::Public(_) => "inkling2-tower-public/v1",
        }
    }
}

/// Owned state for one admitted image. Resume on the same tower, or drop
/// between steps to cancel. No pixel, trace or command encoder is retained.
pub(crate) struct Progress {
    state: MlxBuffer,
    rotary: Rotary,
    scratch: Option<layers::Scratch>,
    count: usize,
    next_layer: Option<usize>,
}

pub struct Tower {
    identity: String,
    rounded_tensors: usize,
    ctx: Compute,
    dims: Dimensions,
    patch: Linear,
    table: Vec<f32>,
    class: Vec<f32>,
    pre: Norm,
    layers: Layers,
    adapter: [Linear; 2],
}

impl Tower {
    /// Names the rows this tower makes of a picture with these pixels.
    pub(crate) fn key(&self, pixels: [u8; 32]) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        Sha256::new()
            .chain_update(self.layers.arithmetic())
            .chain_update(&self.identity)
            .chain_update(pixels)
            .finalize()
            .into()
    }

    /// Aggregate with the target and drafter into one startup precision report.
    pub fn rounded_tensors(&self) -> usize {
        self.rounded_tensors
    }

    /// The owner validates the retained generation before and after placement.
    pub(crate) fn from_set(set: &VerifiedSet) -> Result<Self> {
        let mut tower = Self::load(&set.projector, OFFICIAL)?;
        tower.identity = set.identity.clone();
        Ok(tower)
    }

    pub(crate) fn device(&self) -> &MlxDevice {
        &self.ctx.device
    }

    /// Drop all weights and the registry before committing their removals
    /// on the original queue. The owner first drops progress and outputs.
    pub(crate) fn settle(self) -> Result<()> {
        let device = {
            let tower = self;
            tower.ctx.device
        };
        crate::inference::device_settle::settle_or_record(&device)
    }

    fn load(file: &GgufFile, dims: Dimensions) -> Result<Self> {
        ensure!(
            file.tensor_count() == dims.tensor_count(),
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
            rounded_tensors: 0,
            patch: Linear::load(&ctx, file, "v.patch_embd", image::CHANNELS, w, false)?,
            table: vector(file, "v.position_embd.weight", &[1024, w])?,
            class,
            pre: Norm::load(file, "v.pre_ln", w)?,
            layers: Layers::Exact(layers),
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
        let mut progress = self.begin_traced(image, trace)?;
        loop {
            if let Poll::Ready(soft) = self.advance_traced(&mut progress, trace)? {
                return Ok(soft);
            }
        }
    }

    /// Call only with an unchanged image from a fully admitted batch.
    /// Patch projection, class insertion and pre-norm finish in this step.
    pub(crate) fn begin(&mut self, image: Image<'_>) -> Result<Progress> {
        self.begin_traced(image, &mut Trace(None))
    }

    fn begin_traced(&mut self, image: Image<'_>, trace: &mut Trace<'_>) -> Result<Progress> {
        let dims = self.dims;
        let w = dims.width;
        let count = image.count();
        let ctx = &mut self.ctx;
        let state = {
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
        let scratch = match &self.layers {
            Layers::Exact(_) => None,
            Layers::Public(_) => Some(layers::Scratch::new(ctx, 1 + 4 * count, w, &rotary)?),
        };
        Ok(Progress {
            state,
            rotary,
            scratch,
            count,
            next_layer: Some(0),
        })
    }

    /// Run exactly one encoder layer (Pending) or the final adapter (Ready).
    /// Every submission is complete before yielding. Ready and errors are terminal.
    pub(crate) fn advance(&mut self, progress: &mut Progress) -> Result<Poll<MlxBuffer>> {
        self.advance_traced(progress, &mut Trace(None))
    }

    fn advance_traced(
        &mut self,
        progress: &mut Progress,
        trace: &mut Trace<'_>,
    ) -> Result<Poll<MlxBuffer>> {
        let i = progress
            .next_layer
            .take()
            .context("image projection ended")?;
        let ctx = &mut self.ctx;
        let state = &mut progress.state;
        let more = match (&self.layers, &progress.scratch) {
            (Layers::Exact(layers), _) => layers.get(i).map_or(Ok(false), |layer| {
                layer
                    .apply(ctx, state, &progress.rotary, self.dims, i, trace)
                    .map(|()| true)
            }),
            (Layers::Public(layers), Some(scratch)) => layers.apply(ctx, i, state, scratch),
            _ => anyhow::bail!("image of another projector"),
        };
        if more.with_context(|| format!("Inkling vision layer {i}"))? {
            progress.next_layer = Some(i + 1);
            return Ok(Poll::Pending);
        }
        progress.scratch = None;
        let w = self.dims.width;
        let count = progress.count;
        // Drop exactly one class. Each group of four patches is contiguous
        // by construction, so merging is a checked view, not a gather.
        let merged = progress
            .state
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
        Ok(Poll::Ready(soft))
    }
}

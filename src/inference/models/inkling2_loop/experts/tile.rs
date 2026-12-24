//! NVFP4 experts of a prompt tile on the GPU's tensor units.
use super::{alloc, public::kind, E, H, K, S};
use anyhow::{ensure, Result};
use mlx_native::ops::{
    encode_helpers::{as_bytes, KernelArg},
    flash_attn_prefill_tensor::flash_attn_prefill_tensor_available,
};
use mlx_native::{metal, CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice};

const SHADER: &str = concat!(
    include_str!("registers.metal"),
    include_str!("public.metal"),
    include_str!("tile.metal")
);
/// Picks of one expert that are multiplied together.
const PICKS: usize = 32;

/// Tiles of `rows` rows at most: full ones, and one that is not for each expert.
fn tiles(rows: usize) -> usize {
    rows * S / PICKS + E
}

/// Words that hold the order of the picks: a count and a list for each
/// expert, and the tiles with their number.
pub(super) fn words(rows: usize) -> usize {
    E + 1 + 3 * tiles(rows) + E * rows
}

/// The kernels over registers.metal have to know which elements of a tile a
/// SIMD lane holds. Metal does not promise that, so the GPU is asked.
pub(crate) fn places(r: &mut KernelRegistry, d: &MlxDevice) -> Result<()> {
    const NAME: &str = "inkling_tile_places";
    r.try_register_source(NAME, SHADER)?;
    let kernel = r.get_pipeline(NAME, d.metal_device())?;
    let wrong = alloc(d, DType::U32, &[1])?;
    let mut e = d.command_encoder()?;
    e.encode_threadgroups_with_args(
        kernel,
        &[(0, KernelArg::Buffer(&wrong))],
        metal::MTLSize::new(1, 1, 1),
        metal::MTLSize::new(32, 1, 1),
    );
    e.commit_and_wait()?;
    ensure!(
        kernel.thread_execution_width() == 32 && wrong.as_slice::<u32>()?[0] == 0,
        "this GPU orders the registers of its tensor units in another way"
    );
    Ok(())
}

/// Planes of a workspace that these kernels use, and the order of its picks.
pub(super) struct Planes<'a> {
    pub(super) logits: &'a MlxBuffer,
    pub(super) ids: &'a MlxBuffer,
    pub(super) weights: &'a MlxBuffer,
    pub(super) mid: &'a MlxBuffer,
    pub(super) down: &'a MlxBuffer,
    pub(super) order: &'a MlxBuffer,
    pub(super) status: &'a MlxBuffer,
}

pub(super) struct Bank<'a> {
    pub(super) weights: &'a MlxBuffer,
    pub(super) scale: &'a MlxBuffer,
    pub(super) stride: u64,
}

pub(super) struct Kernels {
    routers: [metal::ComputePipelineState; 3],
    picks: metal::ComputePipelineState,
    order: metal::ComputePipelineState,
    ups: metal::ComputePipelineState,
    downs: metal::ComputePipelineState,
}

impl Kernels {
    /// None on a host whose GPU cannot run them.
    pub(super) fn new(r: &mut KernelRegistry, d: &MlxDevice) -> Result<Option<Self>> {
        if !flash_attn_prefill_tensor_available(r, d, 256)? {
            return Ok(None);
        }
        let kernels = Self::build(r, d);
        if let Err(error) = &kernels {
            eprintln!("Inkling: prompts are read more slowly here, the fast expert kernels do not work: {error:#}");
        }
        Ok(kernels.ok())
    }

    fn build(r: &mut KernelRegistry, d: &MlxDevice) -> Result<Self> {
        places(r, d)?;
        let mut pipeline = |name: &str| -> Result<metal::ComputePipelineState> {
            r.try_register_source(name, SHADER)?;
            let pipeline = r.get_pipeline(name, d.metal_device())?.clone();
            ensure!(
                pipeline.thread_execution_width() == 32
                    && pipeline.max_total_threads_per_threadgroup() >= 256,
                "{name} does not fit this GPU"
            );
            Ok(pipeline)
        };
        Ok(Self {
            // In the order of `kind`.
            routers: [
                pipeline("inkling_tile_router_float")?,
                pipeline("inkling_tile_router_half")?,
                pipeline("inkling_tile_router_bfloat")?,
            ],
            picks: pipeline("inkling_tile_picks")?,
            order: pipeline("inkling_tile_order")?,
            ups: pipeline("inkling_tile_ups")?,
            downs: pipeline("inkling_tile_downs")?,
        })
    }

    /// Scores of BF16 rows by a router that is not packed. False if the rows
    /// are not stored in whole blocks of 16, which the products read.
    pub(super) fn router(
        &self,
        e: &mut CommandEncoder,
        rows: usize,
        input: &MlxBuffer,
        (router, dtype): (&MlxBuffer, DType),
        planes: &Planes<'_>,
    ) -> Result<bool> {
        let end = input.byte_offset() + (rows.next_multiple_of(16) * K * 2) as u64;
        if input.metal_buffer().length() < end {
            return Ok(false);
        }
        launch(
            e,
            &self.routers[kind(dtype)? as usize],
            rows,
            &[input, router, planes.logits, planes.status],
            &[],
            [E / 32, rows.div_ceil(16)],
            256,
        );
        Ok(true)
    }

    /// Picks, gate and up with the activation, and down, for scores that are ready.
    pub(super) fn encode(
        &self,
        e: &mut CommandEncoder,
        rows: usize,
        input: &MlxBuffer,
        bias: &MlxBuffer,
        [gate, up, down]: [Bank<'_>; 3],
        planes: &Planes<'_>,
    ) -> Result<()> {
        let part = |at: usize, n: usize| planes.order.slice_view((4 * at) as u64, n);
        let (tile_words, all) = (1 + 3 * tiles(rows), tiles(rows));
        let counts = part(0, E);
        let order = part(E, tile_words);
        let lists = part(E + tile_words, E * rows);
        let buffers = [
            planes.logits,
            bias,
            planes.ids,
            planes.weights,
            planes.status,
            &counts,
            &lists,
        ];
        launch(e, &self.picks, rows, &buffers, &[], [rows, 1], 32);
        launch(e, &self.order, rows, &[&counts, &order, planes.status], &[], [1, 1], E);
        let buffers = [
            input,
            &order,
            &lists,
            gate.weights,
            up.weights,
            gate.scale,
            up.scale,
            planes.mid,
            planes.status,
        ];
        let strides = [gate.stride, up.stride];
        let groups = [all, H / 64];
        launch(e, &self.ups, rows, &buffers, &strides, groups, 128);
        let buffers = [
            planes.mid,
            &order,
            &lists,
            down.weights,
            down.scale,
            planes.down,
        ];
        let groups = [all, K / 128];
        launch(e, &self.downs, rows, &buffers, &[down.stride], groups, 128);
        Ok(())
    }
}

/// Binds `rows`, the buffers, and the strides if there are any, in this order.
fn launch(
    e: &mut CommandEncoder,
    kernel: &metal::ComputePipelineStateRef,
    rows: usize,
    buffers: &[&MlxBuffer],
    strides: &[u64],
    groups: [usize; 2],
    threads: usize,
) {
    let rows = rows as u32;
    let mut args = vec![(0, KernelArg::Bytes(as_bytes(&rows)))];
    args.extend((1..).zip(buffers.iter().map(|b| KernelArg::Buffer(b))));
    if !strides.is_empty() {
        let at = args.len() as u64;
        args.push((at, KernelArg::Bytes(bytemuck::cast_slice(strides))));
    }
    e.memory_barrier();
    e.encode_threadgroups_with_args(
        kernel,
        &args,
        metal::MTLSize::new(groups[0] as u64, groups[1] as u64, 1),
        metal::MTLSize::new(threads as u64, 1, 1),
    );
    e.memory_barrier();
}

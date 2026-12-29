//! The experts of a long window whose rows are F16: gate, up and activation in
//! one kernel, then the down product (experts.metal). The bits are those of
//! `Pass::experts_half`, which takes the other types.
use super::{gpu::*, load::Bank, *};
use anyhow::Result;
use mlx_native::{GgmlType, KernelArg, MTLSize};

/// Rows of one expert that a tile takes at most.
const TILE: usize = 128;
const COUNT: usize = 256;
/// Tiles that the down product does before their next columns. Matches the
/// kernels, as TILE does.
const SIDE: usize = 32;
const LISTS: &str = "q4_lists_tensor";
/// SIMD groups that list the rows, as many as have room in threadgroup memory.
const GROUPS: usize = 30;

/// For each tile its expert, where its rows begin in `rows`, and their number.
pub(super) struct Lists {
    tiles: B,
    rows: B,
    capacity: usize,
}

/// Matches `Tiles` in experts.metal.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TileParams {
    width: i32,
    columns: i32,
    each: i32,
    rows: i32,
    row_stride: u64,
    expert_stride: u64,
    slotted: i32,
    pad: i32,
}

/// Gate and up together, and down.
fn names(w: &Bank) -> Option<[&'static str; 2]> {
    Some(match w.ty {
        GgmlType::Q4_K => ["q4_gate_up_q4k_tensor", "q4_down_q4k_tensor"],
        GgmlType::Q5_K => ["q4_gate_up_q5k_tensor", "q4_down_q5k_tensor"],
        GgmlType::Q6_K => ["q4_gate_up_q6k_tensor", "q4_down_q6k_tensor"],
        _ => return None,
    })
}

/// One tile per expert may be a part.
fn most_tiles(rows: usize) -> usize {
    (8 * rows).div_ceil(TILE) + COUNT - 1
}

fn tile_params(w: &Bank, rows: usize, slotted: bool) -> TileParams {
    TileParams {
        width: w.width as i32,
        columns: w.rows as i32,
        each: 8,
        rows: rows as i32,
        row_stride: (w.width / w.ty.block_values() as usize * w.ty.block_bytes() as usize) as u64,
        expert_stride: w.stride as u64,
        slotted: slotted.into(),
        pad: 0,
    }
}

fn arg(b: &B) -> KernelArg<'_> {
    KernelArg::BufferWithOffset(b, b.byte_offset())
}

impl Pass<'_, '_> {
    /// Whether windows of more rows than this one would use the kernels here,
    /// which round the down products to F16.
    pub fn rounds_experts(&self, [gate, up, down]: [&Bank; 3], rows: usize) -> bool {
        self.f16 && rows > SMALL && names(down).is_some() && names(gate).is_some() && gate.ty == up.ty
    }

    /// Whether there are kernels for these matrices, where `half_experts` holds.
    pub fn expert_tiles(&mut self, [gate, up, down]: [&Bank; 3], rows: usize) -> Result<bool> {
        let (Some([first, _]), Some([_, second])) = (names(gate), names(down)) else {
            return Ok(false);
        };
        // They read and write whole steps and tiles.
        let whole = [(gate, 32), (up, 32), (down, 64)].iter().all(|(w, n)| w.width % 128 == 0 && w.rows % n == 0);
        if gate.ty != up.ty || gate.stride != up.stride || !whole {
            return Ok(false);
        }
        let gpu = &mut *self.gpu;
        for (name, threads) in [(LISTS, 32 * GROUPS), (first, 256), (second, 256)] {
            gpu.registry.register_source(name, EXPERTS);
            let kernel = gpu.registry.get_pipeline(name, gpu.device.metal_device())?;
            if kernel.thread_execution_width() != 32
                || kernel.max_total_threads_per_threadgroup() < threads as u64
            {
                return Ok(false);
            }
        }
        if gpu.lists.as_ref().is_none_or(|lists| lists.capacity < rows) {
            let (tiles, routes) = (1 + 3 * most_tiles(rows), 8 * rows + COUNT);
            gpu.lists = Some(Lists {
                tiles: gpu
                    .device
                    .alloc_buffer(4 * tiles, DType::U32, vec![tiles])?,
                rows: gpu
                    .device
                    .alloc_buffer(4 * routes, DType::I32, vec![routes])?,
                capacity: rows,
            });
        }
        Ok(true)
    }

    /// List the rows of every expert, then `out = silu(gate(x)) * up(x)`.
    pub fn gate_up_tiles(
        &mut self,
        [gate, up]: [&Bank; 2],
        [x, ids, out, broken]: [&B; 4],
        rows: usize,
    ) -> Result<()> {
        let [name, _] = names(gate).context("Qwen4 expert kernel")?;
        let gpu = &mut *self.gpu;
        let lists = gpu.lists.as_ref().context("Qwen4 expert lists")?;
        let metal = gpu.device.metal_device();
        let kernel = gpu.registry.get_pipeline(LISTS, metal)?;
        let params = [rows as u32, 0, most_tiles(rows) as u32, 0];
        let groups = rows.max(COUNT).div_ceil(32).min(GROUPS);
        self.encoder.memory_barrier();
        self.encoder.encode_threadgroups_with_args(
            kernel,
            &[
                (0, KernelArg::Bytes(bytemuck::bytes_of(&params))),
                (1, arg(ids)),
                (2, arg(&lists.tiles)),
                (3, arg(&lists.rows)),
            ],
            MTLSize::new(1, 1, 1),
            MTLSize::new(32 * groups as u64, 1, 1),
        );
        self.encoder.memory_barrier();
        let kernel = gpu.registry.get_pipeline(name, metal)?;
        self.encoder.encode_threadgroups_with_args(
            kernel,
            &[
                (
                    0,
                    KernelArg::Bytes(bytemuck::bytes_of(&tile_params(gate, rows, false))),
                ),
                (1, arg(&gate.data)),
                (2, arg(x)),
                (3, arg(&lists.tiles)),
                (4, arg(&lists.rows)),
                (5, arg(out)),
                (6, arg(&up.data)),
                (7, arg(broken)),
            ],
            MTLSize::new(most_tiles(rows) as u64, (gate.rows / 32) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        Ok(())
    }

    /// The down products of what `gate_up_tiles` wrote, as F16, with its lists.
    pub fn down_tiles(&mut self, down: &Bank, [x, y, broken]: [&B; 3], rows: usize) -> Result<()> {
        let [_, name] = names(down).context("Qwen4 expert kernel")?;
        let gpu = &mut *self.gpu;
        let lists = gpu.lists.as_ref().context("Qwen4 expert lists")?;
        let kernel = gpu.registry.get_pipeline(name, gpu.device.metal_device())?;
        self.encoder.encode_threadgroups_with_args(
            kernel,
            &[
                (
                    0,
                    KernelArg::Bytes(bytemuck::bytes_of(&tile_params(down, rows, true))),
                ),
                (1, arg(&down.data)),
                (2, arg(x)),
                (3, arg(&lists.tiles)),
                (4, arg(&lists.rows)),
                (5, arg(y)),
                // Not used.
                (6, arg(&down.data)),
                (7, arg(broken)),
            ],
            MTLSize::new(SIDE as u64, (most_tiles(rows).div_ceil(SIDE) * down.rows / 64) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        Ok(())
    }
}

//! The auxiliary staged draft route (`HF2Q_DFLASH2_DRAFT_STAGED=1`).
//!
//! BF16 AF4 QKV and context prefill have independent source-matched producer
//! profiles. This switch selects each remaining BF16 projection's source-owned
//! decode plan and lets attention read the rings in place; at 32 rows the
//! head runs the prepared target tile. Smaller original geometries retain the
//! stock head (reported separately). Narrow decode grids use the register tile.
//! Gate/up runs in one pass: both completed sums round to BF16 before SiLU,
//! and the gated product lands directly in the down projection's BF16 input.

use super::{
    config::DFlash2Config,
    tensors::{DFlash2ModelTensors, DFlash2Projection},
    workspace::{allocate, DFlash2Workspace, DFlash2WorkspaceError, WorkspaceGeometry},
};
use crate::inference::route_host;
use crate::serve::forward_mlx_shared::MlxQWeight;
use anyhow::{bail, ensure, Context, Result};
use mlx_native::ops::{
    dflash2_af4g64_staged::{
        dispatch_dflash2_af4g64_staged_with_precision,
        dispatch_dflash2_af4g64_staged_gate_up_with_precision,
    },
    dflash2_ring_attention::{
        dispatch_dflash2_ring_attention, DFlash2RingAttentionBuffers, DFlash2RingAttentionParams,
        DFLASH2_RING_ATTENTION_CURRENT_VALUES,
    },
    elementwise::dispatch_cast_f32_to_bf16_with_encoder,
    repacked_gguf_mm::{
        prepare_repacked_gguf_weight_planes, PreparedGgufWeightPlanes, RepackedGgufMmExecution,
    },
    ActivationPrecision,
};
use mlx_native::{
    CommandEncoder, DType, GgmlType, KernelRegistry, MlxBuffer, MlxDevice, TensorKernelFamily,
};

mod memory;
use memory::StagedGeometry;

pub const DFLASH2_DRAFT_STAGED_ENV: &str = "HF2Q_DFLASH2_DRAFT_STAGED";

/// Rows the prepared target head tile takes.
const PREPARED_HEAD_ROWS: usize = 32;

/// Whether a draft command over `workspace` projects its vocabulary through
/// prepared head planes: the staged route, at the prepared tile's row count.
/// Only such a command reads a prepared head, its own or the target's.
pub(super) fn reads_prepared_head(workspace: &DFlash2Workspace, config: &DFlash2Config) -> bool {
    workspace.staged.is_some() && workspace.max_lanes * config.block_size == PREPARED_HEAD_ROWS
}

/// Rows of the smallest staged tile; a command's rows are covered by 32-,
/// 16- and 8-row tiles.
const STAGED_TILE_ROWS: usize = 8;


/// Whether the checkpoint's shapes at `lanes` lanes fit the staged route.
fn supports(config: &DFlash2Config, tensors: &DFlash2ModelTensors, lanes: usize) -> Result<()> {
    // The staged tiles, the ring attention and the prepared head tile exist
    // only on the Metal tensor API.
    for family in [
        TensorKernelFamily::Dflash2Af4g64Staged,
        TensorKernelFamily::Dflash2RingAttention,
        TensorKernelFamily::RepackedGgufMm,
    ] {
        ensure!(
            route_host::runs(family),
            "{DFLASH2_DRAFT_STAGED_ENV}=1: {} cannot run on this host: {}",
            family.name(),
            mlx_native::tensor_kernel_family_unavailable_reason()
        );
    }
    ensure!(
        matches!(tensors.context_projection, DFlash2Projection::Af4G64 { .. }),
        "{DFLASH2_DRAFT_STAGED_ENV}=1 requires HF2Q_DFLASH2_DRAFT_AF4_G64=1"
    );
    ensure!(
        tensors
            .layers
            .iter()
            .all(|layer| layer.gate_up_halves.is_some()),
        "{DFLASH2_DRAFT_STAGED_ENV}=1 requires gate and up projections of whole 64-row tiles, got {} rows",
        config.intermediate_size
    );
    ensure!(
        (lanes * config.block_size) % STAGED_TILE_ROWS == 0,
        "{DFLASH2_DRAFT_STAGED_ENV}=1 requires a multiple of {STAGED_TILE_ROWS} draft rows, got {lanes} lanes of {} rows",
        config.block_size
    );
    Ok(())
}

/// Resolve the staged-route switch against the uploaded checkpoint.
pub(super) fn resolve_staged_draft(
    raw: Option<&str>,
    config: &DFlash2Config,
    tensors: &DFlash2ModelTensors,
    lanes: usize,
) -> Result<bool> {
    match raw {
        None | Some("" | "0") => Ok(false),
        Some("1") => supports(config, tensors, lanes).map(|()| true),
        Some(value) => bail!("{DFLASH2_DRAFT_STAGED_ENV} must be 0 or 1, got {value:?}"),
    }
}

/// Scratch of the ring attention.
pub struct DFlash2RingAttentionScratch {
    /// BF16 `[lanes, query heads, block, head dim]`.
    pub queries: MlxBuffer,
    /// BF16 `[lanes, KV heads, block, head dim]`.
    pub current_keys: MlxBuffer,
    /// BF16 `[lanes, KV heads, 16, head dim]`.
    pub current_values: MlxBuffer,
    pub partials: MlxBuffer,
    /// BF16 `[rows, query width]`: the rows the output projection reads.
    pub output: MlxBuffer,
}

pub struct DFlash2StagedScratch {
    /// BF16 `[rows, widest projection input]`: the rounded input of the
    /// projection being encoded.
    pub projection_input: MlxBuffer,
    /// BF16 `[rows, intermediate]`: the gated product the down projection reads.
    pub gated: MlxBuffer,
    /// F32 run sums of a split projection.
    pub partials: MlxBuffer,
    /// `None` when the attention shape is not the one the ring kernels are
    /// compiled for; the draft then keeps the packed attention.
    pub attention: Option<DFlash2RingAttentionScratch>,
    /// The target vocabulary head repacked for the staged tile. It is
    /// recorded by [`Self::command_committed`], once the command that repacks
    /// it has been committed: a command abandoned while it is encoded leaves
    /// no head whose planes were never written.
    pub head: Option<PreparedGgufWeightPlanes>,
    /// The head the command being encoded repacks.
    pending_head: Option<PreparedGgufWeightPlanes>,
}

impl DFlash2StagedScratch {
    pub(super) fn allocate(
        device: &MlxDevice,
        config: &DFlash2Config,
        lanes: usize,
        workspace: &WorkspaceGeometry,
        bytes: &mut usize,
    ) -> Result<Self, DFlash2WorkspaceError> {
        let geometry = StagedGeometry::new(config, lanes, workspace)?;
        let block = config.block_size;
        let rows = geometry.rows;
        let (q_heads, kv_heads, dim) = (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        );
        let query = geometry.query;
        let intermediate = config.intermediate_size;
        let widest_input = geometry.widest_input;
        let partial_elements = geometry.partial_elements;
        let attention = if let Some(attention_partial_elements) = geometry.attention_partial_elements {
            Some(DFlash2RingAttentionScratch {
                queries: allocate(device, DType::BF16, &[lanes, q_heads, block, dim], bytes)?,
                current_keys: allocate(device, DType::BF16, &[lanes, kv_heads, block, dim], bytes)?,
                current_values: allocate(
                    device,
                    DType::BF16,
                    &[lanes, kv_heads, DFLASH2_RING_ATTENTION_CURRENT_VALUES, dim],
                    bytes,
                )?,
                partials: allocate(
                    device,
                    DType::F32,
                    &[attention_partial_elements],
                    bytes,
                )?,
                output: allocate(device, DType::BF16, &[rows, query], bytes)?,
            })
        } else {
            None
        };
        Ok(Self {
            projection_input: allocate(device, DType::BF16, &[rows, widest_input], bytes)?,
            gated: allocate(device, DType::BF16, &[rows, intermediate], bytes)?,
            partials: allocate(device, DType::F32, &[partial_elements], bytes)?,
            attention,
            head: None,
            pending_head: None,
        })
    }

    /// Record that the command encoded through this scratch was committed.
    pub fn command_committed(&mut self) {
        if let Some(head) = self.pending_head.take() {
            self.head = Some(head);
        }
    }

    /// Round F32 rows into `projection_input`.
    pub(super) fn round_input(
        &self,
        encoder: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        input: &MlxBuffer,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        dispatch_cast_f32_to_bf16_with_encoder(
            encoder,
            registry,
            device.metal_device(),
            input,
            &self.projection_input,
            u32::try_from(rows * width)?,
        )?;
        encoder.memory_barrier();
        Ok(())
    }

    /// Project BF16 rows through AF4G64 planes on the staged tile.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &self,
        encoder: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        weights: &MlxBuffer,
        metadata: &MlxBuffer,
        input: &MlxBuffer,
        output: &MlxBuffer,
        rows: u32,
        input_width: u32,
        output_width: u32,
        precision: ActivationPrecision,
    ) -> Result<()> {
        dispatch_dflash2_af4g64_staged_with_precision(
            encoder,
            registry,
            device,
            input,
            weights,
            metadata,
            &self.partials,
            output,
            rows,
            output_width,
            input_width,
            precision,
        )
        .map_err(anyhow::Error::from)?;
        Ok(())
    }

    /// Gate and up round separately before SiLU; the result is stored as BF16.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gate_up(
        &self,
        encoder: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        halves: &[DFlash2Projection; 2],
        rows: usize,
        input_width: usize,
        output_width: usize,
    ) -> Result<()> {
        let [DFlash2Projection::Af4G64 {
            weights: gate_weights,
            metadata: gate_metadata,
        }, DFlash2Projection::Af4G64 {
            weights: up_weights,
            metadata: up_metadata,
        }] = halves
        else {
            bail!("the staged gate/up pair requires AF4G64 planes");
        };
        dispatch_dflash2_af4g64_staged_gate_up_with_precision(
            encoder,
            registry,
            device,
            &self.projection_input,
            gate_weights,
            gate_metadata,
            up_weights,
            up_metadata,
            &self.partials,
            &self.gated,
            u32::try_from(rows)?,
            u32::try_from(output_width)?,
            u32::try_from(input_width)?,
            ActivationPrecision::Bf16,
        )?;
        Ok(())
    }

}

/// Attention of the rotated current rows over layer `layer_index`'s rings.
pub(super) fn dispatch_ring_attention(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    config: &DFlash2Config,
    workspace: &DFlash2Workspace,
    scratch: &DFlash2RingAttentionScratch,
    layer_index: usize,
) -> Result<()> {
    dispatch_dflash2_ring_attention(
        encoder,
        registry,
        device,
        &DFlash2RingAttentionBuffers {
            query: &workspace.query,
            key: &workspace.key,
            value: &workspace.value,
            ring_keys: &workspace.ring_keys[layer_index],
            ring_values: &workspace.ring_values[layer_index],
            cache_lengths: &workspace.cache_lengths,
            queries: &scratch.queries,
            current_keys: &scratch.current_keys,
            current_values: &scratch.current_values,
            partials: &scratch.partials,
            output: &scratch.output,
        },
        DFlash2RingAttentionParams {
            lanes: u32::try_from(workspace.max_lanes)?,
            q_heads: u32::try_from(config.num_attention_heads)?,
            kv_heads: u32::try_from(config.num_key_value_heads)?,
            window: u32::try_from(config.sliding_window)?,
        },
    )
    .map_err(anyhow::Error::from)?;
    Ok(())
}

/// Project `input` through the target's native head on the prepared tile.
/// Returns `false`, encoding nothing, when the head or the row count is not
/// one the tile takes. With `shared`, the planes are the target's own and
/// nothing is repacked here. Otherwise the first command also repacks the
/// head; the caller reports that command's commit with
/// [`DFlash2StagedScratch::command_committed`].
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_prepared_head(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    staged: &mut DFlash2StagedScratch,
    weight: &MlxQWeight,
    shared: Option<&PreparedGgufWeightPlanes>,
    input: &MlxBuffer,
    output: &MlxBuffer,
    rows: usize,
) -> Result<bool> {
    if rows != PREPARED_HEAD_ROWS
        || weight.affine.is_some()
        || !matches!(weight.info.ggml_dtype, GgmlType::Q4_K | GgmlType::Q6_K)
        || weight.info.rows % 64 != 0
        || weight.info.cols % 256 != 0
    {
        return Ok(false);
    }
    let params = weight.matmul_params(u32::try_from(rows)?)?;
    if shared.is_none() && staged.head.is_none() {
        // Replaces a head that a command abandoned before its commit prepared.
        // Its command was abandoned, so none of these planes are valid.
        // Release that owner before allocating its replacement, not after the
        // RHS finishes with two complete prepared heads live.
        drop(staged.pending_head.take());
        staged.pending_head = Some(
            prepare_repacked_gguf_weight_planes(encoder, registry, device, &weight.buffer, &params)
                .context("prepare the DFlash2 vocabulary head")?,
        );
    }
    let prepared = shared
        .or(staged.head.as_ref())
        .or(staged.pending_head.as_ref())
        .expect("prepared above");
    staged.round_input(encoder, registry, device, input, rows, weight.info.cols)?;
    crate::inference::models::qwen35::prepared_scratch::dispatch(
        encoder,
        registry,
        device,
        &staged.projection_input,
        prepared,
        output,
        &params,
        RepackedGgufMmExecution::Auto,
    )?;
    Ok(true)
}

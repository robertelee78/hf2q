//! Projection kernel for the packed products of a padded Qwen joint step.
//!
//! [`JointRouteMode::PaddedMvExt`] normally runs every packed Q4_K / Q6_K
//! product at a fixed width of [`PADDED_MV_EXT_WIDTH`] rows, so a step always
//! pays the width-4 cost, including 1-lane steps. Under
//! [`JointProjectionKernel::ColumnInvariantMma`] (switch
//! [`QWEN_JOINT_MMA_ENV`]) those products use mlx-native's few-row MMA
//! kernel ([`quantized_matmul_ggml_column_invariant_mma`]): one pipeline for
//! every width, and each row's result is independent of the width, of its
//! packed position and of the other rows. Qualified single-lane Q8_0
//! DFlash2 verification also uses this kernel, only at physical width eight.
//! Against the canonical route this is a different accumulation order (Q1
//! Class B); cohort invariance holds by construction.
//!
//! The kernel applies inside [`JointProjectionScope`] only: joint layer
//! chains retain it through the output head. Joint MTP drafting and accepted
//! target-row catch-up open the same selected scope at their own row widths;
//! ordinary prompt catch-up and serial graphs keep the canonical dispatcher.
//!
//! [`JointRouteMode::PaddedMvExt`]: super::joint_decode_routes::JointRouteMode::PaddedMvExt
//! [`PADDED_MV_EXT_WIDTH`]: super::joint_decode_routes::PADDED_MV_EXT_WIDTH

use std::cell::Cell;

use mlx_native::ops::quantized_matmul_ggml::{GgmlQuantizedMatmulParams, GgmlType};
use mlx_native::{
    quantized_matmul_ggml_column_invariant_mma, CommandEncoder, KernelRegistry, MlxBuffer,
    MlxDevice,
};

use super::joint_decode_routes::JointRouteMode;

/// Diagnostic override for [`JointProjectionKernel::ColumnInvariantMma`]:
/// `1`/`on`/`true` selects it in padded mode and `0`/`off`/`false` disables
/// it. Unset or blank follows the joint-MTP candidate switch.
pub(crate) const QWEN_JOINT_MMA_ENV: &str = "HF2Q_QWEN_JOINT_MMA";

/// K step of the MMA kernel's generic (Q4_K / Q6_K) kind.
const MMA_K_STEP: u32 = 64;

/// Kernel for the admitted packed quantized products of a joint step.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum JointProjectionKernel {
    /// The canonical dispatcher (`mul_mv_ext` at the padded width).
    #[default]
    Canonical,
    /// [`quantized_matmul_ggml_column_invariant_mma`].
    ColumnInvariantMma,
}

/// Kernel for `mode` under the switch. Exact mode keeps the canonical
/// dispatcher: its rows must stay bitwise equal to serial decode.
pub(crate) fn select_joint_projection_kernel(
    mode: JointRouteMode,
    mma: bool,
) -> JointProjectionKernel {
    match mode {
        JointRouteMode::PaddedMvExt if mma => JointProjectionKernel::ColumnInvariantMma,
        JointRouteMode::Exact | JointRouteMode::PaddedMvExt => JointProjectionKernel::Canonical,
    }
}

thread_local! {
    /// Packed width of the open MMA scope, if any.
    static MMA_SCOPE_WIDTH: Cell<Option<u32>> = const { Cell::new(None) };
    /// Packed width of the open joint layer chain, independent of its kernel.
    static JOINT_SCOPE_WIDTH: Cell<Option<u32>> = const { Cell::new(None) };
    /// Whether the open joint layer chain is a DFlash2 target verify step.
    static DFLASH2_VERIFY_SCOPE: Cell<bool> = const { Cell::new(false) };
}

/// Marks this thread's packed joint products until dropped.
pub(crate) struct JointProjectionScope {
    previous: Option<u32>,
    previous_joint: Option<u32>,
    previous_dflash2_verify: bool,
}

impl JointProjectionScope {
    /// Open a scope for products of exactly `width` rows. Only
    /// [`JointProjectionKernel::ColumnInvariantMma`] changes MMA routing;
    /// both kernels expose the joint width to other joint-only projections.
    /// `dflash2_verify` marks a DFlash2 target verify step: the only step
    /// whose rows are not held to the serial one-token forward's bits, and
    /// so the only one the prepared routes may serve at widths below 32
    /// ([`dflash2_verify_scope`]).
    pub(crate) fn enter_step(
        kernel: JointProjectionKernel,
        width: u32,
        dflash2_verify: bool,
    ) -> Self {
        let scoped = (kernel == JointProjectionKernel::ColumnInvariantMma).then_some(width);
        Self {
            previous: MMA_SCOPE_WIDTH.with(|cell| cell.replace(scoped)),
            previous_joint: JOINT_SCOPE_WIDTH.with(|cell| cell.replace(Some(width))),
            previous_dflash2_verify: DFLASH2_VERIFY_SCOPE.with(|cell| cell.replace(dflash2_verify)),
        }
    }
}

impl Drop for JointProjectionScope {
    fn drop(&mut self) {
        MMA_SCOPE_WIDTH.with(|cell| cell.set(self.previous));
        JOINT_SCOPE_WIDTH.with(|cell| cell.set(self.previous_joint));
        DFLASH2_VERIFY_SCOPE.with(|cell| cell.set(self.previous_dflash2_verify));
    }
}

/// Whether this thread is encoding the layer chain for this packed width.
pub(crate) fn active_width(width: u32) -> bool {
    JOINT_SCOPE_WIDTH.with(Cell::get) == Some(width)
}

/// Whether this thread is encoding the layer chain of a DFlash2 target
/// verify step.
pub(crate) fn dflash2_verify_scope() -> bool {
    DFLASH2_VERIFY_SCOPE.with(Cell::get)
}

/// Pure product admission for a selected MMA scope and input byte offset.
/// Q4_K / Q6_K retain their K-step contract at every selected width. Q8_0
/// is admitted only in a width-eight DFlash2 target verify scope.
fn admits_params(
    input_byte_offset: u64,
    params: &GgmlQuantizedMatmulParams,
    mma_scope_width: Option<u32>,
    dflash2_verify: bool,
) -> bool {
    if mma_scope_width != Some(params.m) || input_byte_offset % 16 != 0 {
        return false;
    }
    match params.ggml_type {
        GgmlType::Q4_K | GgmlType::Q6_K => params.k % MMA_K_STEP == 0,
        GgmlType::Q8_0 => dflash2_verify && params.m == 8 && params.k % 32 == 0,
        _ => false,
    }
}

/// Whether the open scope takes this product and its aligned input.
fn admits(input: &MlxBuffer, params: &GgmlQuantizedMatmulParams) -> bool {
    admits_params(
        input.byte_offset(),
        params,
        MMA_SCOPE_WIDTH.with(Cell::get),
        dflash2_verify_scope(),
    )
}

/// Dispatch an admitted product on the MMA kernel; `None` when the open
/// scope does not take it (the caller runs the canonical dispatcher).
pub(crate) fn dispatch_in_scope(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    params: &GgmlQuantizedMatmulParams,
) -> Option<mlx_native::Result<()>> {
    admits(input, params).then(|| {
        quantized_matmul_ggml_column_invariant_mma(
            encoder, registry, device, input, weight, output, params,
        )
    })
}

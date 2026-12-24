//! Which GGUF storage types run in each tensor role, answered by the kernels
//! `mlx-native` ships, and the one embedding gather every family shares.

use anyhow::{Context, Result};
use mlx_native::ops::ActivationPrecision;
use mlx_native::{
    ggml_capability, CommandEncoder, GgmlCapabilityRequest, GgmlExpertShape, GgmlInvocation,
    GgmlRoutingPolicy, GgmlType, GgmlWorkloadClass, KernelRegistry, MlxBuffer, MlxDevice,
    GGML_CAPABILITY_SCHEMA_VERSION,
};

fn runs(ggml_type: GgmlType, workload: GgmlWorkloadClass, invocation: GgmlInvocation) -> bool {
    ggml_capability(GgmlCapabilityRequest {
        schema_version: GGML_CAPABILITY_SCHEMA_VERSION,
        invocation,
        ggml_type,
        workload,
        routing: GgmlRoutingPolicy::default(),
    })
    .executable
}

/// One decode token and a prompt chunk.
const WIDTHS: [(u32, GgmlWorkloadClass); 2] = [
    (1, GgmlWorkloadClass::DecodeSingle),
    (512, GgmlWorkloadClass::Prompt),
];

fn is_float(ggml_type: GgmlType) -> bool {
    matches!(ggml_type, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

/// Whether a dense projection stored in `ggml_type` blocks runs. Float
/// weights have kernels of their own; see [`stored_projection_runs`].
pub(crate) fn projection_runs(ggml_type: GgmlType) -> bool {
    !is_float(ggml_type) && WIDTHS.into_iter().all(|(m, workload)| {
        let (n, k) = (256, 256);
        runs(ggml_type, workload, GgmlInvocation::DenseAuto { m, n, k })
    })
}

/// Whether routed experts stored in `ggml_type` blocks run.
pub(crate) fn experts_run(ggml_type: GgmlType) -> bool {
    let Ok(expert_stride_bytes) = mlx_native::ggml_matrix_bytes(ggml_type, 256, 256) else {
        return false;
    };
    !is_float(ggml_type) && WIDTHS.into_iter().all(|(n_tokens, workload)| {
        let shape = GgmlExpertShape {
            n_tokens,
            n: 256,
            k: 256,
            top_k: 8,
            n_experts: 16,
            expert_stride_bytes,
            ids_are_distinct_per_token: true,
            ids_within_expert_range: true,
        };
        runs(ggml_type, workload, GgmlInvocation::ExpertAutoAllocated { shape })
    })
}

/// Whether token embeddings stored as `ggml_type` can be gathered.
pub(crate) fn embedding_runs(ggml_type: GgmlType) -> bool {
    let (n_tokens, vocab_size, embed_dim) = (1, 256, 256);
    runs(
        ggml_type,
        GgmlWorkloadClass::Embedding,
        GgmlInvocation::EmbeddingGather { n_tokens, vocab_size, embed_dim },
    )
}

/// Whether a projection stored as `ggml_type` runs as stored, float included.
pub(crate) fn stored_projection_runs(ggml_type: GgmlType) -> bool {
    is_float(ggml_type) || projection_runs(ggml_type)
}

/// `[m, k]` F32 rows times an `[n, k]` F16 weight.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_f16(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    m: u32,
    k: u32,
    n: u32,
) -> Result<()> {
    use mlx_native::ops::{dense_gemm, quantized_matmul_ggml};
    if m == 1 {
        dense_gemm::dispatch_dense_matvec_f16w_f32io(
            encoder,
            registry,
            device.metal_device(),
            input,
            weight,
            output,
            &dense_gemm::DenseGemmF16Params { m, n, k },
        )
    } else {
        quantized_matmul_ggml::dispatch_mm_v2_f16(
            encoder, registry, device, weight, input, output, m, n, k,
        )
    }
    .context("F16 projection")
}

/// `[m, k]` F32 rows times an `[n, k]` F32 weight, as stored. Up to 32 rows,
/// each row is bitwise the row it would be alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_f32(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    m: u32,
    k: u32,
    n: u32,
) -> Result<()> {
    use mlx_native::ops::{dense_matvec_f32_rows as rows, dense_mm_f32_f32 as mm};
    if m > 32 || k % 4 != 0 {
        let params = mm::DenseMmF32F32Params { m, n, k, src0_batch: 1, src1_batch: 1 };
        return mm::dense_matmul_f32_f32_tensor(
            encoder, registry, device, weight, input, output, &params,
        )
        .context("F32 projection");
    }
    let whole = m / 8;
    if whole > 0 {
        rows::dispatch_dense_matvec_f32_row_blocks(
            encoder, registry, device, input, weight, output, 8, whole, n, k,
        )
        .context("F32 projection blocks")?;
    }
    if m % 8 > 0 {
        let rest = |buffer: &MlxBuffer, width: u32| {
            buffer.slice_view(u64::from(whole * 8 * width) * 4, (m % 8 * width) as usize)
        };
        rows::dispatch_dense_matvec_f32_rows(
            encoder, registry, device, &rest(input, k), weight, &rest(output, n), m % 8, n, k,
        )
        .context("F32 projection rows")?;
    }
    Ok(())
}

/// Gather `token_ids` rows of a `[vocab_size, embed_dim]` table in its stored
/// format into F32 rows. No table is expanded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_embedding(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    ggml_type: GgmlType,
    weight: &MlxBuffer,
    [vocab_size, embed_dim]: [usize; 2],
    token_ids: &MlxBuffer,
    output: &MlxBuffer,
    n_tokens: usize,
    precision: ActivationPrecision,
) -> Result<()> {
    use mlx_native::ops;
    macro_rules! gather {
        ($module:ident, $gather:ident, $params:ident) => {{
            ops::$module::register(registry);
            ops::$module::$gather(
                encoder,
                registry,
                device,
                weight,
                token_ids,
                output,
                &ops::$module::$params { vocab_size, embed_dim, n_tokens },
                precision,
            )
        }};
    }
    match ggml_type {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
            gather!(embedding_dense, embedding_gather_dense_with_precision, EmbeddingDenseParams)
        }
        GgmlType::Q4_0 => {
            gather!(embedding_q4_0, embedding_gather_q4_0_with_precision, EmbeddingQ4_0Params)
        }
        GgmlType::Q5_0 => {
            gather!(embedding_q5_0, embedding_gather_q5_0_with_precision, EmbeddingQ5_0Params)
        }
        GgmlType::Q8_0 => {
            gather!(embedding_q8_0, embedding_gather_q8_0_with_precision, EmbeddingQ8_0Params)
        }
        GgmlType::Q2_K => {
            gather!(embedding_q2_k, embedding_gather_q2_k_with_precision, EmbeddingQ2KParams)
        }
        GgmlType::Q4_K => {
            gather!(embedding_q4_k, embedding_gather_q4_k_with_precision, EmbeddingQ4KParams)
        }
        GgmlType::Q5_K => {
            gather!(embedding_kquant, embedding_gather_q5_k_with_precision, EmbeddingQ5KParams)
        }
        GgmlType::Q6_K => {
            gather!(embedding_kquant, embedding_gather_q6_k_with_precision, EmbeddingQ6KParams)
        }
        ggml_type => {
            ops::embedding_kquant::register(registry);
            ops::embedding_kquant::embedding_gather_block(
                encoder,
                registry,
                device,
                weight,
                token_ids,
                output,
                &ops::embedding_kquant::EmbeddingBlockParams {
                    vocab_size,
                    embed_dim,
                    n_tokens,
                    ggml_type,
                },
                precision,
            )
        }
    }
    .with_context(|| format!("gather {ggml_type:?} token embeddings"))
}

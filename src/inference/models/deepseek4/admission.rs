//! ADR-066 L6: hosted storage and execution capabilities, not serving
//! qualification. E7a independently checks the owned generation and profile.

use anyhow::{bail, ensure, Context, Result};
use mlx_native::gguf::{GgufFile, TensorInfo};
use mlx_native::{
    ggml_capability, ggml_routing_policy_from_environment, GgmlCapabilityRequest, GgmlExpertShape,
    GgmlInvocation, GgmlRoutingPolicy, GgmlType, GgmlWorkloadClass,
    GGML_CAPABILITY_SCHEMA_VERSION,
};

use super::engram::reader::ENGRAM_TABLE_NAME;
use super::weights::{validate_tensor_catalog, TensorRole};
use crate::core::deepseek_v41_encoding as v41;
use super::{layer_plan, Deepseek4Config, Deepseek4Variant};

/// Few writers state these sizes and nothing else reads them. A file may leave
/// one out; it may not contradict the model.
fn stated(gguf: &GgufFile, key: &str, expected: u32) -> bool {
    gguf.metadata(key).is_none_or(|value| value.as_u32() == Some(expected))
}

fn config(gguf: &GgufFile) -> Result<Deepseek4Config> {
    // Bound layer-plan construction even for metadata that would otherwise
    // look like a larger or synthetic member of the same architecture.
    ensure!(
        gguf.metadata_u32("deepseek41.block_count") == Some(40),
        "expected 40 verifier layers"
    );
    let cfg = Deepseek4Config::from_gguf(gguf)?;
    let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
        bail!("expected deepseek41");
    };
    // G1 checks relationships (including the three DSpark zero tails). B2
    // fixes their actual values, even when another topology is self-consistent.
    ensure!(
        cfg.vocab_size == 129_280
            && cfg.rope_factor == 16.0
            && cfg.original_context_length == 65_536
            && cfg.yarn_beta_fast == 32.0
            && cfg.yarn_beta_slow == 1.0
            && cfg.compress_rope_theta == 160_000.0
            && cfg.index_num_heads == 32
            && cfg.index_head_dim == 128
            && cfg.index_top_k == 512
            && extra.candidate_block_size == 8
            && extra.candidate_top_k_blocks == 2048
            && stated(gguf, "deepseek41.embedding_length_out", 20_480)
            && cfg.swiglu_clamp_experts == [10.0; 40]
            && cfg.swiglu_clamp_shared == [10.0; 40],
        "incompatible Flash-1017 vocabulary, attention, YaRN or SwiGLU metadata"
    );
    ensure!(
        cfg.layer_plans
            == layer_plan::resolve1017(
                40,
                &[2, 8, 14, 20],
                &[2, 8, 14, 20, 24, 28, 32, 36],
                20,
                &[1, 14]
            ),
        "incompatible Flash-1017 KV, index, candidate or Engram source schedule"
    );
    // The layout digest covers every bucket offset/size, multiplier, layer,
    // mapped ID, n-gram geometry and compressed pad ID in the pinned header.
    ensure!(
        extra.engram_head_dim == 256
            && stated(gguf, "deepseek41.engram.vocab_size", 16_000_000)
            && stated(gguf, "deepseek41.engram.compressed_vocab_size", 99_092)
            && gguf.metadata_u32("deepseek41.engram.pad_token_id") == Some(2)
            && hex::encode(extra.engram.layout_fingerprint())
                == "94875d724cdda8880af04d51ee578c505668bba4ba684cb4e787c476a2eeb8a1",
        "incompatible B2 Engram layout or token map"
    );
    Ok(cfg)
}

fn capability(
    info: &TensorInfo,
    routing: &GgmlRoutingPolicy,
    invocation: GgmlInvocation,
    workload: GgmlWorkloadClass,
    available: usize,
) -> Result<()> {
    let decision = ggml_capability(GgmlCapabilityRequest {
        schema_version: GGML_CAPABILITY_SCHEMA_VERSION,
        invocation,
        ggml_type: info.ggml_type,
        workload,
        routing: routing.clone(),
    });
    ensure!(
        decision.executable && available as u64 >= decision.minimum_weight_buffer_bytes,
        "{} ({:?}) has no executable {workload:?} capability with {available} bytes: {}",
        info.name,
        info.ggml_type,
        decision.diagnostic
    );
    Ok(())
}

fn matrix(
    info: &TensorInfo,
    cfg: &Deepseek4Config,
    routing: &GgmlRoutingPolicy,
    max_rows: u32,
    ) -> Result<()> {
    let name: &str = &info.name;
    let expert = name.ends_with("_exps.weight");
    let groups = if name.ends_with(".attn_output_a.weight") {
        cfg.output_groups
    } else {
        1
    };
    let n = u32::try_from(info.shape[usize::from(expert)])? / groups;
    let k = u32::try_from(*info.shape.last().expect("catalog matrix"))?;
    let available = info.byte_len / groups as usize;
    for rows in [1, 2, 3, 4, 8, 9, 32, max_rows] {
        if name == "token_embd.weight" {
            capability(
                info,
                routing,
                GgmlInvocation::EmbeddingGather {
                    n_tokens: rows,
                    vocab_size: n,
                    embed_dim: k,
                },
                GgmlWorkloadClass::Embedding,
                available,
            )?;
            continue;
        }
        let (invocation, m) = if expert {
            // G4 consumes one row per selected expert on the down path, not
            // top-k copies of the original activation. The ID route forces MV.
            let (n_tokens, top_k) = if name.ends_with(".ffn_down_exps.weight") {
                (
                    rows.checked_mul(cfg.num_experts_per_tok)
                        .context("expert row overflow")?,
                    1,
                )
            } else {
                (rows, cfg.num_experts_per_tok)
            };
            let shape = GgmlExpertShape {
                n_tokens,
                n,
                k,
                top_k,
                n_experts: cfg.num_experts,
                expert_stride_bytes: info.byte_len as u64 / u64::from(cfg.num_experts),
                ids_are_distinct_per_token: true,
                ids_within_expert_range: true,
            };
            (GgmlInvocation::ExpertForceMv { shape }, n_tokens)
        } else {
            (GgmlInvocation::DenseAuto { m: rows, n, k }, rows)
        };
        let workload = match m {
            1 => GgmlWorkloadClass::DecodeSingle,
            2..=8 => GgmlWorkloadClass::ContinuousWidth,
            _ => GgmlWorkloadClass::Prompt,
        };
        capability(info, routing, invocation, workload, available)?;
    }
    Ok(())
}

fn validate_catalog(
    gguf: &GgufFile,
    cfg: &Deepseek4Config,
    max_rows: u32,
) -> Result<()> {
    ensure!(
        gguf.tensor_info(ENGRAM_TABLE_NAME).is_some(),
        "the Engram table {ENGRAM_TABLE_NAME} is not in this model; if it was published as a \
         separate file, put that file beside the model"
    );
    ensure!(
        gguf.is_tensor_excluded(ENGRAM_TABLE_NAME),
        "the Engram table must stay outside mapped weights"
    );
    super::engram::reader::table_decoder(gguf).context("Engram table storage")?;
    let routing = ggml_routing_policy_from_environment();
    for spec in validate_tensor_catalog(gguf, cfg)? {
        if spec.name == ENGRAM_TABLE_NAME {
            // L4 also constructs the native row decoder and checks row count.
            continue;
        }
        let info = gguf
            .tensor_info(&spec.name)
            .expect("validated tensor catalog");
        // Which file holds a tensor is the publisher's choice.
        ensure!(!gguf.is_tensor_excluded(&spec.name), "{} must be mapped", spec.name);
        match spec.role {
            TensorRole::RawMatrix if super::residency::always_expanded(&spec) => ensure!(
                !matches!(info.ggml_type, GgmlType::I16 | GgmlType::I32 | GgmlType::NVFP4),
                "unsupported storage {:?} for {}",
                info.ggml_type,
                spec.name
            ),
            TensorRole::RawMatrix => matrix(info, cfg, &routing, max_rows)?,
            TensorRole::ElementwiseF32 => ensure!(
                matches!(info.ggml_type, GgmlType::F32 | GgmlType::BF16 | GgmlType::F16),
                "unsupported elementwise storage {:?} for {}",
                info.ggml_type,
                spec.name
            ),
            TensorRole::IntegerLookupI32 => bail!("unexpected hash tensor {}", spec.name),
        }
    }
    Ok(())
}

/// The embedded tokenizer and its end token, with every control token that the
/// native chat encoding writes.
pub(crate) fn tokenizer(gguf: &GgufFile) -> Result<(tokenizers::Tokenizer, u32)> {
    let tokenizer = super::tokenizer::build_tokenizer_from_gguf(gguf)
        .context("embedded DeepSeek-V4.1 tokenizer")?;
    let controls = tokenizer.get_added_vocabulary().get_vocab();
    for atom in [
        v41::BOS, v41::EOS, v41::SYSTEM, v41::USER, v41::ASSISTANT,
        v41::THINK_START, v41::THINK_END, v41::DSML,
    ] {
        ensure!(
            controls.contains_key(atom),
            "DeepSeek-V4.1 tokenizer lacks the native control {atom:?}"
        );
    }
    let eos = controls[v41::EOS];
    ensure!(
        gguf.metadata_u32("tokenizer.ggml.bos_token_id") == Some(controls[v41::BOS])
            && gguf.metadata_u32("tokenizer.ggml.eos_token_id") == Some(eos),
        "DeepSeek-V4.1 BOS/EOS IDs disagree with the embedded tokenizer"
    );
    Ok((tokenizer, eos))
}

/// Can this build run these contents? Capacity belongs to activation, which
/// knows the operator's context and slots; a transfer must not assume them.
pub(crate) fn validate(gguf: &GgufFile) -> Result<()> {
    let cfg = config(gguf)?;
    tokenizer(gguf)?;
    validate_catalog(gguf, &cfg, 2048)
}

/// The 0731 checkpoint.
pub(crate) fn validate_0731(gguf: &GgufFile) -> Result<Vec<String>> {
    let cfg = Deepseek4Config::from_gguf(gguf).context("DeepSeek-V4 metadata")?;
    for spec in validate_tensor_catalog(gguf, &cfg).context("DeepSeek-V4 tensors")? {
        let info = gguf.tensor_info(&spec.name).expect("validated tensor catalog");
        super::residency::validate_storage_type(&spec.name, spec.role, info.ggml_type)?;
    }
    super::tokenizer::build_tokenizer_from_gguf(gguf)
        .context("embedded DeepSeek-V4 tokenizer")?;
    Ok(Vec::new())
}

#[cfg(test)]
mod tests;

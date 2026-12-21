//! ADR-066 L6: hosted storage and execution capabilities, not serving
//! qualification. E7a independently checks the owned generation and profile.

use anyhow::{bail, ensure, Context, Result};
use mlx_native::gguf::{GgufFile, TensorInfo};
use mlx_native::{
    ggml_capability, ggml_routing_policy_from_environment, GgmlCapabilityRequest, GgmlExpertShape,
    GgmlInvocation, GgmlRoutingPolicy, GgmlType, GgmlWorkloadClass, MlxDevice,
    GGML_CAPABILITY_SCHEMA_VERSION,
};

use super::engram::reader::ENGRAM_TABLE_NAME;
use super::resource_admission::CapacitySnapshot;
use super::weights::{validate_tensor_catalog, TensorRole};
use super::{dspark, layer_plan, Deepseek4Config, Deepseek4Variant};
use crate::input::hf_download::gguf_set::{HubGgufSet, B2_REPOSITORY};
use crate::serve::{api::engine::EngineMode, load_resource_admission};

// The selector binds a particular set of files, not general.file_type. Table
// layout from the reviewed B2 shard headers; byte counts come from the lock.
struct Profile {
    table: GgmlType,
    experts: &'static [GgmlType],
}

fn profile(selector: &str) -> Result<Profile> {
    use GgmlType::*;
    let (table, experts): (_, &[GgmlType]) = match selector {
        "UD-IQ1_S" => (IQ4_NL, &[IQ1_S, IQ2_XXS]),
        "UD-IQ2_XXS" => (Q5_K, &[IQ2_S, IQ2_XXS, IQ3_XXS, IQ1_S, IQ2_XS, Q2_K]),
        "UD-Q2_K_XL" => (Q5_K, &[IQ3_XXS, IQ2_XXS, IQ2_S, IQ3_S, MXFP4, IQ2_XS]),
        "UD-IQ3_XXS" => (Q6_K, &[MXFP4, Q3_K, IQ3_XXS, IQ2_S, IQ3_S, IQ2_XXS, IQ2_XS]),
        "UD-IQ3_S" => (Q6_K, &[MXFP4, Q3_K, IQ3_XXS, IQ2_S, IQ3_S]),
        "UD-Q3_K_XL" => (Q8_0, &[MXFP4, IQ3_S, Q3_K, IQ2_S, IQ3_XXS]),
        "UD-Q4_K_XL" => (Q8_0, &[MXFP4]),
        "UD-Q8_K_XL" => (MXFP8, &[MXFP4]),
        _ => bail!("{selector} is not an admitted B2 profile"),
    };
    Ok(Profile { table, experts })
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
            && gguf.metadata_u32("deepseek41.embedding_length_out") == Some(20_480)
            && gguf.metadata("deepseek41.swiglu_clamp_shexp").is_some()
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
            && gguf.metadata_u32("deepseek41.engram.vocab_size") == Some(16_000_000)
            && gguf.metadata_u32("deepseek41.engram.compressed_vocab_size") == Some(99_092)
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
    profile: &Profile,
) -> Result<()> {
    use GgmlType::*;
    let name: &str = &info.name;
    let ty = info.ggml_type;
    let expert = name.ends_with("_exps.weight");
    if expert {
        ensure!(
            profile.experts.contains(&ty),
            "{name} uses unsupported B2 routed-expert storage {ty:?}"
        );
    } else {
        ensure!(
            matches!(ty, F32 | BF16 | Q8_0 | Q5_K | Q6_K),
            "{name} uses unsupported B2 dense storage {ty:?}"
        );
    }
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
    selector: &str,
    max_rows: u32,
) -> Result<()> {
    let profile = profile(selector)?;
    let expected = profile.table;
    let table = gguf
        .tensor_info(ENGRAM_TABLE_NAME)
        .context("missing B2 Engram table")?;
    let owner = gguf
        .shard_info(table.shard_index)
        .context("missing Engram shard")?;
    ensure!(
        table.ggml_type == expected
            && table.offset == 0
            && table.shape == [768_022_850, 256]
            && table.byte_len as u64 + 192 == owner.file_len
            && gguf.is_tensor_excluded(ENGRAM_TABLE_NAME),
        "{selector} requires a dedicated excluded B2 {expected:?} Engram table of the locked size"
    );
    let routing = ggml_routing_policy_from_environment();
    for spec in validate_tensor_catalog(gguf, cfg)? {
        if spec.name == ENGRAM_TABLE_NAME {
            // L4 also constructs the native row decoder and checks row count.
            continue;
        }
        let info = gguf
            .tensor_info(&spec.name)
            .expect("validated tensor catalog");
        ensure!(
            info.shard_index != 0
                && info.shard_index != table.shard_index
                && !gguf.is_tensor_excluded(&spec.name),
            "invalid body shard or exclusion for {}",
            spec.name
        );
        match spec.role {
            TensorRole::RawMatrix => matrix(info, cfg, &routing, max_rows, &profile)?,
            TensorRole::ElementwiseF32 => ensure!(
                matches!(info.ggml_type, GgmlType::F32 | GgmlType::BF16),
                "unsupported elementwise storage {:?} for {}",
                info.ggml_type,
                spec.name
            ),
            TensorRole::IntegerLookupI32 => bail!("unexpected hash tensor {}", spec.name),
        }
    }
    Ok(())
}

pub(crate) fn validate(gguf: &GgufFile, set: &HubGgufSet) -> Result<()> {
    ensure!(
        set.repository == B2_REPOSITORY,
        "missing B2 hosted authority"
    );
    ensure!(gguf.shard_count() == set.members.len(), "incomplete B2 set");
    for (index, member) in set.members.iter().enumerate() {
        let shard = gguf.shard_info(index).context("missing native shard")?;
        ensure!(
            shard.file_len == member.bytes,
            "B2 size mismatch for {}",
            member.filename
        );
    }
    let cfg = config(gguf)?;
    // Reuse D1's fixed 1017 target geometry, BOS/EOS and pinned token, token
    // type and merge digests. It checks every retained tensor extent as well.
    dspark::inspect_target(gguf).context("Flash-1017 reference target")?;
    super::tokenizer::build_tokenizer_from_gguf(gguf).context("Flash-1017 tokenizer")?;

    // Explicit retrieval has no serving overrides. Require the full four-slot
    // declared context. This is a point-in-time check, not a ledger reservation;
    // activation still samples its own mapping device and all other promises.
    let device = MlxDevice::new().context("hosted Flash-1017 capacity probe")?;
    let capacity = CapacitySnapshot::for_device(&device)?;
    let plan = load_resource_admission::plan(
        gguf,
        cfg.max_position_embeddings,
        EngineMode::SlotAware { max_slots: 4 },
        load_resource_admission::AllocationProfile::default(),
        capacity.physical_memory_bytes()?,
    )?;
    validate_catalog(
        gguf,
        &cfg,
        &set.selector,
        plan.envelope.prefill_rows.try_into()?,
    )?;
    plan.require_admission(&capacity)
}

#[cfg(test)]
mod tests;

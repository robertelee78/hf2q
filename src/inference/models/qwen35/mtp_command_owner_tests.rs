use super::*;
use super::super::{MtpDraftLane, MtpFfnWeightsGpu, MtpWeights};
use super::super::super::decode_pool::{checked_reset_decode_pool, StepPooledOutputs};
use super::super::super::encoder_stage::{settle_submitted, FailSubmitted, SubmittedCommands};
use super::super::super::expert_storage::MoeExpertStorage;
use super::super::super::ffn::MoeFfnShape;
use super::super::super::gpu_ffn::{DenseFfnWeightsGpuQ, MoeFfnWeightsGpuQ};
use super::super::super::in_memory_loader::quantize_f32_to_q8_0_buffer;
use super::super::super::weight_loader::{DenseFfnWeightsQ, MoeFfnWeightsQ};
use crate::serve::forward_mlx_shared::MlxQWeight;
use crate::serve::gpu::QuantWeightInfo;
use crate::serve::multi_seq_kv::SlotId;
use mlx_native::ops::quantized_matmul_ggml::GgmlType;
use mlx_native::{DType, MlxBuffer};
use std::cell::Cell;
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug)]
enum DraftEntry {
    Logits,
    Greedy,
    Batch,
}

fn draft_owner_inventory(entry: DraftEntry, variant: usize, native_gather: bool) -> Vec<&'static str> {
    let profiled = crate::inference::stage_profile::enabled();
    let mut owners = Vec::new();
    if native_gather {
        owners.push("qwen35.embedding.native");
    }
    if matches!(entry, DraftEntry::Batch) {
        owners.extend(["mtp.draft.pack_prev_hidden", "mtp.embedding_hidden_projection",
            "mtp.draft.batched_attention"]);
    } else {
        owners.push("mtp.embedding_hidden_projection");
        if !profiled {
            owners.push("mtp.draft.attention_projections");
        }
        owners.push("layer.full_attn.sdpa_kv");
        if !profiled {
            owners.push("mtp.draft.attention_output");
        }
    }
    if !profiled {
        owners.push("mtp.draft.residual_norm");
    }
    match (entry, variant) {
        (DraftEntry::Logits | DraftEntry::Greedy, 0) => owners.push("layer.dense_ffn.wrapper"),
        (DraftEntry::Logits | DraftEntry::Greedy, 1) => owners.push("layer.dense_ffn_q.wrapper"),
        (_, 2) if !profiled => owners.push("mtp.draft.moe_ffn"),
        _ => {} // Multi-row dense FFNs already check their own original command.
    }
    owners
}

fn quantized_draft_embeddings(device: &MlxDevice) -> MlxQWeight {
    let values = vec![0.125; 64 * 32];
    MlxQWeight {
        buffer: quantize_f32_to_q8_0_buffer(&values, vec![64, 32], device).unwrap(),
        info: QuantWeightInfo { ggml_dtype: GgmlType::Q8_0, rows: 64, cols: 32 },
        affine: None,
        f16_shadow: None,
        decode_record_q6k_m1: OnceLock::new(),
    }
}

fn install_draft_ffn(mtp: &mut MtpWeights, variant: usize, device: &MlxDevice) {
    let quantized = |experts: usize| {
        quantize_f32_to_q8_0_buffer(
            &vec![0.0; experts * 32 * 32], vec![experts * 32, 32], device,
        ).unwrap()
    };
    match variant {
        0 => {}
        1 => {
            mtp.ffn = MtpFfnWeightsGpu::DenseQ {
                weights: DenseFfnWeightsGpuQ::from_quantized(&DenseFfnWeightsQ {
                    gate_q: quantized(1), up_q: quantized(1), down_q: quantized(1),
                    ggml_type_gate: GgmlType::Q8_0,
                    ggml_type_up: GgmlType::Q8_0, ggml_type_down: GgmlType::Q8_0,
                    intermediate_size: 32, hidden_size: 32,
                }),
            };
        }
        2 => {
            let shape = MoeFfnShape {
                hidden_size: 32, num_experts: 4, num_experts_per_tok: 2,
                moe_intermediate_size: 32, shared_intermediate_size: 32,
            };
            let weights = MoeFfnWeightsQ {
                router: vec![0.0; 4 * 32],
                experts: Arc::new(MoeExpertStorage::from_ggml(
                    quantized(4), quantized(4), quantized(4),
                )),
                ggml_type_gate: GgmlType::Q8_0,
                ggml_type_up: GgmlType::Q8_0, ggml_type_down: GgmlType::Q8_0,
                shared_gate_logit: vec![0.0; 32],
                shared_gate: vec![0.0; 32 * 32], shared_up: vec![0.0; 32 * 32],
                shared_down: vec![0.0; 32 * 32], native_dense: None,
            };
            mtp.ffn = MtpFfnWeightsGpu::Moe {
                weights: MoeFfnWeightsGpuQ::from_quantized(&weights, 4, 32, 32, device).unwrap(),
                shape,
            };
        }
        _ => unreachable!(),
    }
}

// Observe the real active MTP cache bytes, not a replay/fence/stand-in owner.
// The caller invokes this only through the actual draft entry's Result.
fn draft_state_bytes(cache: &HybridKvCache, lanes: usize) -> anyhow::Result<Vec<u8>> {
    let slot = cache.mtp_slot.as_ref().unwrap();
    let mut bytes = Vec::new();
    let mut read = |buffer: &MlxBuffer| -> anyhow::Result<()> {
        let shape = buffer.shape();
        anyhow::ensure!(shape.len() == 4 && lanes <= shape[0]);
        for lane in 0..lanes {
            anyhow::ensure!(slot.current_len[lane] == 1);
            for head in 0..shape[1] {
                let start = (lane * shape[1] + head) * shape[2] * shape[3];
                let active = start..start + shape[3];
                match buffer.dtype() {
                    DType::U8 => bytes.extend_from_slice(&buffer.as_logical_slice::<u8>()?[active]),
                    DType::F32 => bytes.extend(buffer.as_logical_slice::<f32>()?[active].iter()
                        .flat_map(|value| value.to_bits().to_le_bytes())),
                    _ => anyhow::bail!("unexpected MTP state dtype"),
                }
            }
        }
        Ok(())
    };
    if let Some(tq) = &slot.tq {
        for buffer in [&tq.k_packed, &tq.k_norms, &tq.v_packed, &tq.v_norms] {
            read(buffer)?;
        }
    }
    for buffer in [&slot.k, &slot.v].into_iter().flatten() {
        read(buffer)?;
    }
    Ok(bytes)
}

#[test]
fn mtp_draft_every_original_owner_fails_before_state_observation() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let Some(device) = try_device() else {
        eprintln!("MTP owner regression skipped: Metal device unavailable");
        return;
    };
    let native_gather = std::env::var("MLX_UNRETAINED_REFS").as_deref() != Ok("1");
    let _pooled_outputs = StepPooledOutputs::enter(false);
    let mut cfg = tiny_cfg(1);
    // Both the ordinary cache and actual production TQ decode geometry.
    cfg.head_dim = 256;
    cfg.rotary_dim = 256;
    cfg.mrope_section = [64; 4];
    let mut tensors = tiny_tensors();
    for tensor in &mut tensors {
        match tensor.name {
            "blk.2.attn_q.weight" | "blk.2.attn_k.weight" | "blk.2.attn_v.weight" => {
                tensor.dims = vec![32, 256]; tensor.data = zeros(32 * 256);
            }
            "blk.2.attn_output.weight" => {
                tensor.dims = vec![256, 32]; tensor.data = zeros(256 * 32);
            }
            "blk.2.attn_q_norm.weight" | "blk.2.attn_k_norm.weight" => {
                tensor.dims = vec![256]; tensor.data = ones(256);
            }
            _ => {}
        }
    }
    let path = std::env::temp_dir().join(format!("mtp_draft_owners_{}.gguf", std::process::id()));
    write_gguf(&path, &tensors);
    let gguf = GgufFile::open(&path).unwrap();
    for variant in 0..3 {
        for entry in [DraftEntry::Logits, DraftEntry::Greedy, DraftEntry::Batch] {
            let mut mtp = load_mtp_weights_if_present(&gguf, &cfg, &device).unwrap().unwrap();
            install_draft_ffn(&mut mtp, variant, &device);
            // Logits exercises the real nested for_token/with_hidden entry.
            // Greedy and batch retain their asynchronous dedicated gather
            // alongside cache producers; the head checks its own status inline.
            if !matches!(entry, DraftEntry::Logits) {
                mtp.embed_tokens = Some(quantized_draft_embeddings(&device));
            }
            let lanes = if matches!(entry, DraftEntry::Batch) { 2 } else { 1 };
            let owners = draft_owner_inventory(entry, variant, native_gather);
            for tq in [false, true] {
                for owner in owners.iter().copied().map(Some).chain(std::iter::once(None)) {
                    checked_reset_decode_pool().unwrap();
                    let mut cache = HybridKvCache::new_with_options(&cfg, &device, 16, 2, tq).unwrap();
                    let prev = upload_f32(&(1..=32).map(|n| n as f32).collect::<Vec<_>>(), &device).unwrap();
                    let shared = upload_f32(&vec![0.0; lanes * 32], &device).unwrap();
                    let mut registry = KernelRegistry::new();
                    // Inject by semantic original-owner label, not incidental
                    // command position. The control counts this named inventory.
                    // No already-checked head or synchronous dense batch FFN is
                    // re-enrolled just to make the injection see it.
                    let point = FailSubmitted::nth(owner.unwrap_or(""), if owner.is_some() { 0 } else { usize::MAX });
                    let result = match entry {
                        DraftEntry::Logits => mtp.forward_draft_for_token(
                            &prev, 0, &shared, &mut cache, SlotId(0), &[0; 4],
                            &device, &mut registry, &cfg,
                        ).map(|(_, hidden)| vec![hidden]),
                        DraftEntry::Greedy => mtp.forward_draft_greedy_for_token(
                            &prev, 0, &shared, &mut cache, SlotId(0), &[0; 4],
                            &device, &mut registry, &cfg,
                        ).map(|(_, hidden)| vec![hidden]),
                        DraftEntry::Batch => mtp.forward_draft_greedy_batch(
                            &[
                                MtpDraftLane { slot_id: SlotId(0), prev_hidden: &prev, token: 0, position: 0 },
                                MtpDraftLane { slot_id: SlotId(1), prev_hidden: &prev, token: 1, position: 0 },
                            ],
                            &shared, &mut cache, &device, &mut registry, &cfg,
                            JointProjectionKernel::Canonical,
                        ).map(|outputs| outputs.into_iter().map(|(_, hidden)| hidden).collect()),
                    };
                    let seen = if owner.is_some() { 1 } else { owners.len() };
                    assert_eq!(point.seen(), (owner.is_some(), seen),
                        "variant={variant}, entry={entry:?}, tq={tq}, owner={owner:?}: the named original async owner must be checked");
                    let observed = Cell::new(false);
                    let observed_result = result.and_then(|hidden| {
                        observed.set(true);
                        anyhow::ensure!(hidden.len() == lanes);
                        let bytes = draft_state_bytes(&cache, lanes)?;
                        anyhow::ensure!(!bytes.is_empty());
                        Ok(bytes)
                    });
                    if let Some(owner) = owner {
                        let error = observed_result.expect_err("original owner failure must reach the consumer");
                        let message = format!("{error:#}");
                        assert!(message.contains(&format!("injected failure of {owner}")), "{message}");
                        let boundary = if matches!(entry, DraftEntry::Logits) && owner == "qwen35.embedding.native" {
                            // Its projection scope checks the gather it inherits.
                            "MTP inherited original command drain"
                        } else if matches!(entry, DraftEntry::Logits) {
                            "MTP checked original owners before logits"
                        } else {
                            "MTP checked original owners before argmax read"
                        };
                        assert!(message.contains(boundary),
                            "the error must propagate after the real head checked its own successful completion: {message}");
                        assert!(!observed.get(), "failed draft must not expose state for observation");
                    } else {
                        observed_result.expect("all original commands completed before state observation");
                        assert!(observed.get());
                    }
                    // A subsequent drain cannot discover work the entry forgot
                    // to check, nor silently move its failure to a later caller.
                    settle_submitted().unwrap();
                    assert_eq!(point.seen(), (owner.is_some(), seen));
                }
            }
        }
    }
    checked_reset_decode_pool().unwrap();
    std::fs::remove_file(path).unwrap();
}

#[test]
fn mtp_draft_nested_entry_checks_inherited_shared_gather_before_new_scope() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    if std::env::var("MLX_UNRETAINED_REFS").as_deref() == Ok("1") {
        eprintln!("skipping asynchronous inherited-gather regression: unretained mode waits inline");
        return;
    }
    let Some(device) = try_device() else {
        eprintln!("MTP owner regression skipped: Metal device unavailable");
        return;
    };
    let _pooled_outputs = StepPooledOutputs::enter(false);
    let cfg = tiny_cfg(1);
    let path = std::env::temp_dir().join(format!("mtp_inherited_owner_{}.gguf", std::process::id()));
    write_gguf(&path, &tiny_tensors());
    let gguf = GgufFile::open(&path).unwrap();
    let mtp = load_mtp_weights_if_present(&gguf, &cfg, &device).unwrap().unwrap();
    let table = quantized_draft_embeddings(&device);
    for entry in [DraftEntry::Logits, DraftEntry::Greedy, DraftEntry::Batch] {
        checked_reset_decode_pool().unwrap();
        let _outer = SubmittedCommands::open(true);
        let mut registry = KernelRegistry::new();
        let mut shared = device.alloc_buffer(32 * 4, DType::F32, vec![1, 32]).unwrap();
        let point = FailSubmitted::nth("qwen35.embedding.native", 0);
        super::super::super::forward_gpu::embed_tokens_gpu_into(
            &[0], &[], Some(&table), 64, 32, &device, &mut registry, &mut shared, None,
        ).unwrap();
        let prev = upload_f32(&ones(32), &device).unwrap();
        let mut cache = HybridKvCache::new(&cfg, &device, 16, 1).unwrap();
        let result = match entry {
            DraftEntry::Logits => mtp.forward_draft_for_token(
                &prev, 0, &shared, &mut cache, SlotId(0), &[0; 4], &device, &mut registry, &cfg,
            ).map(|_| ()),
            DraftEntry::Greedy => mtp.forward_draft_greedy_for_token(
                &prev, 0, &shared, &mut cache, SlotId(0), &[0; 4], &device, &mut registry, &cfg,
            ).map(|_| ()),
            DraftEntry::Batch => mtp.forward_draft_greedy_batch(
                &[MtpDraftLane { slot_id: SlotId(0), prev_hidden: &prev, token: 0, position: 0 }],
                &shared, &mut cache, &device, &mut registry, &cfg, JointProjectionKernel::Canonical,
            ).map(|_| ()),
        };
        let error = result.expect_err("nested draft must not hide its inherited original gather");
        assert!(format!("{error:#}").contains("injected failure of qwen35.embedding.native"));
        assert_eq!(point.seen(), (true, 1));
        assert_eq!(cache.mtp_slot.as_ref().unwrap().current_len[0], 0,
            "inherited failure must stop the draft before any new cache-producing submission");
        settle_submitted().unwrap();
        assert_eq!(point.seen(), (true, 1));
    }
    checked_reset_decode_pool().unwrap();
    std::fs::remove_file(path).unwrap();
}

#[test]
fn mtp_draft_host_error_still_checks_every_submitted_original_owner() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let Some(device) = try_device() else {
        eprintln!("MTP owner regression skipped: Metal device unavailable");
        return;
    };
    let _pooled_outputs = StepPooledOutputs::enter(false);
    let cfg = tiny_cfg(1);
    let path = std::env::temp_dir().join(format!("mtp_error_owners_{}.gguf", std::process::id()));
    write_gguf(&path, &tiny_tensors());
    let gguf = GgufFile::open(&path).unwrap();
    let mtp = load_mtp_weights_if_present(&gguf, &cfg, &device).unwrap().unwrap();
    for entry in [DraftEntry::Logits, DraftEntry::Greedy, DraftEntry::Batch] {
        checked_reset_decode_pool().unwrap();
        let mut cache = HybridKvCache::new(&cfg, &device, 16, 1).unwrap();
        // A real entry validation error after two original submissions:
        // projection/QKV for scalar, packing/projection for batch.
        cache.mtp_slot = None;
        let prev = upload_f32(&ones(32), &device).unwrap();
        let shared = upload_f32(&zeros(32), &device).unwrap();
        let mut registry = KernelRegistry::new();
        let point = FailSubmitted::nth("", 0);
        let result = match entry {
            DraftEntry::Logits => mtp.forward_draft_for_token(
                &prev, 0, &shared, &mut cache, SlotId(0), &[0; 4], &device, &mut registry, &cfg,
            ).map(|_| ()),
            DraftEntry::Greedy => mtp.forward_draft_greedy_for_token(
                &prev, 0, &shared, &mut cache, SlotId(0), &[0; 4], &device, &mut registry, &cfg,
            ).map(|_| ()),
            DraftEntry::Batch => mtp.forward_draft_greedy_batch(
                &[MtpDraftLane { slot_id: SlotId(0), prev_hidden: &prev, token: 0, position: 0 }],
                &shared, &mut cache, &device, &mut registry, &cfg, JointProjectionKernel::Canonical,
            ).map(|_| ()),
        };
        let error = result.expect_err("host encoding error must not bypass original-owner checks");
        assert!(format!("{error:#}").contains("injected failure of"), "{error:#}");
        assert_eq!(point.seen(), (true, 2),
            "entry={entry:?}: both submitted originals must be checked despite encoding/failure errors");
        settle_submitted().unwrap();
        assert_eq!(point.seen(), (true, 2));
    }
    checked_reset_decode_pool().unwrap();
    std::fs::remove_file(path).unwrap();
}

#[test]
fn mtp_logits_nested_entry_checks_its_own_dedicated_gather() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    if std::env::var("MLX_UNRETAINED_REFS").as_deref() == Ok("1") {
        eprintln!("skipping asynchronous dedicated-gather regression: unretained mode waits inline");
        return;
    }
    let Some(device) = try_device() else {
        eprintln!("MTP owner regression skipped: Metal device unavailable");
        return;
    };
    let _pooled_outputs = StepPooledOutputs::enter(false);
    let cfg = tiny_cfg(1);
    let path = std::env::temp_dir().join(format!("mtp_nested_dedicated_{}.gguf", std::process::id()));
    write_gguf(&path, &tiny_tensors());
    let gguf = GgufFile::open(&path).unwrap();
    let mut mtp = load_mtp_weights_if_present(&gguf, &cfg, &device).unwrap().unwrap();
    mtp.embed_tokens = Some(quantized_draft_embeddings(&device));
    for fail in [true, false] {
        checked_reset_decode_pool().unwrap();
        let mut cache = HybridKvCache::new(&cfg, &device, 16, 1).unwrap();
        let prev = upload_f32(&ones(32), &device).unwrap();
        let shared = upload_f32(&zeros(32), &device).unwrap();
        let mut registry = KernelRegistry::new();
        let point = FailSubmitted::nth("qwen35.embedding.native", usize::from(!fail));
        let result = mtp.forward_draft_for_token(
            &prev, 0, &shared, &mut cache, SlotId(0), &[0; 4], &device, &mut registry, &cfg,
        );
        assert_eq!(point.seen(), (fail, 1));
        if fail {
            let error = result.expect_err("inner with_hidden scope must check the outer dedicated gather");
            assert!(format!("{error:#}").contains("injected failure of qwen35.embedding.native"));
            assert_eq!(cache.mtp_slot.as_ref().unwrap().current_len[0], 0);
        } else {
            let _completed = result.expect("checked dedicated gather and all nested draft owners");
            assert!(!draft_state_bytes(&cache, 1).unwrap().is_empty());
        }
        settle_submitted().unwrap();
        assert_eq!(point.seen(), (fail, 1));
    }
    checked_reset_decode_pool().unwrap();
    std::fs::remove_file(path).unwrap();
}

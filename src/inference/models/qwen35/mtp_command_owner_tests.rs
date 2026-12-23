use super::*;
use super::super::MtpDraftLane;
use super::super::super::decode_pool::{checked_reset_decode_pool, StepPooledOutputs};
use super::super::super::encoder_stage::{settle_submitted, FailSubmitted, SubmittedCommands};
use super::super::super::in_memory_loader::quantize_f32_to_q8_0_buffer;
use crate::serve::forward_mlx_shared::MlxQWeight;
use crate::serve::gpu::QuantWeightInfo;
use crate::serve::multi_seq_kv::SlotId;
use mlx_native::ops::quantized_matmul_ggml::GgmlType;
use mlx_native::{DType, MlxBuffer};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug)]
enum DraftEntry {
    Logits,
    Greedy,
    Batch,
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

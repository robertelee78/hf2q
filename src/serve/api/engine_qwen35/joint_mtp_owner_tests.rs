use super::*;
use crate::inference::models::qwen35::mtp::FailSubmitted;
use crate::inference::models::qwen35::in_memory_loader::quantize_f32_to_q8_0_buffer;
use crate::serve::forward_mlx_shared::MlxQWeight;
use crate::serve::gpu::QuantWeightInfo;
use mlx_native::ops::quantized_matmul_ggml::GgmlType;
use std::cell::Cell;

#[derive(Clone, Copy, Debug)]
enum ServingDraft {
    Joint,
    K3,
}

fn serving_owner_inventory(route: ServingDraft) -> Vec<&'static str> {
    let profiled = crate::inference::stage_profile::enabled();
    let mut owners = vec!["qwen35.embedding.native"];
    match route {
        ServingDraft::Joint => owners.extend(["mtp.draft.pack_prev_hidden",
            "mtp.embedding_hidden_projection", "mtp.draft.batched_attention"]),
        ServingDraft::K3 => {
            owners.push("mtp.embedding_hidden_projection");
            if !profiled {
                owners.push("mtp.draft.attention_projections");
            }
            owners.push("layer.full_attn.sdpa_kv");
            if !profiled {
                owners.push("mtp.draft.attention_output");
            }
        }
    }
    if !profiled {
        owners.push("mtp.draft.residual_norm");
    }
    // This serving fixture has one active lane: its DenseQ wrapper is
    // asynchronous. The separate two-lane MTP regression excludes this owner
    // because the multi-row wrapper already checks its own command inline.
    owners.push("layer.dense_ffn_q.wrapper");
    owners
}

#[test]
fn serving_mtp_draft_checks_shared_producer_and_cache_owners_before_observation() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    if MlxDevice::new().is_err() {
        eprintln!("serving MTP owner regression skipped: Metal device unavailable");
        return;
    }
    if std::env::var("MLX_UNRETAINED_REFS").as_deref() == Ok("1") {
        eprintln!("skipping asynchronous shared-producer regression: unretained mode waits inline");
        return;
    }
    for route in [ServingDraft::Joint, ServingDraft::K3] {
        // Three independently checked shared producers; one real cache writer
        // with a later successful original head; one all-completed control.
        for case in 0..5 {
            let mut qwen = qwen(padded_policy(), &[], true);
            // The synthetic model moved while being wrapped; establish its
            // address-keyed device ownership before allocating the TQ cache.
            qwen.model
                .ensure_gpu_cache_primed()
                .expect("prime GPU cache at the serving fixture's final address");
            let plan = LanePlan {
                slot: 0, prompt: vec![1, 2, 3], max_tokens: 8,
                penalty: false, mtp: true, join_turn: 0,
            };
            let mut cache = qwen.model.with_gpu_cache_mut(|device, _| {
                Ok(HybridKvCache::new_with_options(&qwen.model.cfg, device, 32, SLOTS, true)?)
            }).unwrap();
            let mut state = seed(&qwen, &mut cache, &plan, true);
            let entry = state.k3_entry(&cache).unwrap();
            let prior = entry.prior_mtp_len;
            let original_embedding = &qwen.model.token_embd;
            let native = qwen.model.with_gpu_cache_mut(|device, _| {
                let h = qwen.model.cfg.hidden_size as usize;
                let vocab = qwen.model.cfg.vocab_size as usize;
                Ok(MlxQWeight {
                    buffer: quantize_f32_to_q8_0_buffer(original_embedding, vec![vocab, h], device)?,
                    info: QuantWeightInfo { ggml_dtype: GgmlType::Q8_0, rows: vocab, cols: h },
                    affine: None,
                    f16_shadow: None,
                    decode_record_q6k_m1: std::sync::OnceLock::new(),
                })
            }).unwrap();
            qwen.model.token_embd_native = Some(native);
            qwen.model.token_embd.clear();
            let owners = serving_owner_inventory(route);
            let cache_owner = match route {
                ServingDraft::Joint => "mtp.draft.batched_attention",
                ServingDraft::K3 => "layer.full_attn.sdpa_kv",
            };
            let (prefix, occurrence, expected_seen) = if case < 3 {
                ("qwen35.embedding.native", case, case + 1)
            } else if case == 3 {
                (cache_owner, 0, 1)
            } else {
                ("", usize::MAX, 3 * owners.len())
            };
            let point = FailSubmitted::nth(prefix, occurrence);
            let supervisor = EngineSupervisor::new();
            // These are the real serving producer entries, not a test-owned
            // enclosing collector or replacement drafter. Removing their
            // pre-producer scopes loses the real gather and fails this gate.
            let result = match route {
                ServingDraft::Joint => qwen.draft_joint_mtp(
                    &mut cache,
                    &[Qwen35JointMtpDraftRequest {
                        slot: SlotId(0), token: entry.next_token, position: entry.next_pos,
                        hidden: &state.mtp.as_ref().unwrap().verifier_hidden,
                        depth: 3, prior_mtp: prior,
                    }],
                    JointProjectionKernel::Canonical,
                    &supervisor,
                ).map(|_| ()),
                ServingDraft::K3 => state.k3_draft(&qwen, &mut cache, &supervisor, entry).map(|_| ()),
            };
            let failed = case != 4;
            assert_eq!(point.seen(), (failed, expected_seen),
                "route={route:?}, case={case}: all original submitted owners must be checked");
            let observed = Cell::new(false);
            let consumed = result.and_then(|()| -> anyhow::Result<()> {
                observed.set(true);
                let mtp = cache.mtp_slot.as_ref().unwrap();
                anyhow::ensure!(mtp.current_len[0] == prior);
                // Same real packed/norm buffers observed by the controller;
                // no observation is reached from a failed producer Result.
                let tq = mtp.tq.as_ref().unwrap();
                for buffer in [&tq.k_packed, &tq.v_packed] {
                    anyhow::ensure!(!buffer.as_logical_slice::<u8>()?.is_empty());
                }
                for buffer in [&tq.k_norms, &tq.v_norms] {
                    anyhow::ensure!(!buffer.as_logical_slice::<f32>()?.is_empty());
                }
                Ok(())
            });
            if failed {
                let error = consumed.expect_err("failed original command must reach the serving consumer");
                let message = format!("{error:#}");
                assert!(message.contains("injected failure of"), "{message}");
                if case < 3 {
                    assert!(message.contains("injected failure of qwen35.embedding.native"), "{message}");
                } else {
                    assert!(message.contains(cache_owner), "{message}");
                    assert!(message.contains("MTP checked original owners before argmax read"),
                        "the real later head must have checked its own successful completion before this prior-owner failure propagates: {message}");
                }
                assert!(!observed.get(), "failed serving draft must not expose state for observation");
            } else {
                consumed.expect("every original producer and draft owner checked before observation");
                assert!(observed.get());
            }
            assert_eq!(cache.mtp_slot.as_ref().unwrap().current_len[0], prior,
                "route={route:?}, case={case}: checked drain must precede draft cursor restoration");
        }
    }
}

//! Original-owner status gates on the actual target forward entry points.
//! Real Metal commands execute and wait before the test-only status failpoint
//! injects an error. This proves propagation, not an observed Native GPU failure.

use super::*;
use crate::inference::models::qwen35::encoder_stage::{
    retain_submitted, FailSubmitted, SubmittedCommands,
};
use crate::inference::models::qwen35::joint_decode_routes::{
    JointDenseFfnRoute, JointRouteMode,
};
use crate::inference::models::qwen35::joint_projection::JointProjectionKernel;
use crate::inference::models::qwen35::joint_step_options::JointStepOptions;
use crate::inference::models::qwen35::joint_verify_tests::dflash_arm;
use crate::inference::models::qwen35::prefill_prepared_tests::observable_synthetic_model;
use crate::inference::models::qwen35::spec_decode::positions_for_range;

fn checked_owner_failure<T>(
    result: Result<T>,
    point: &FailSubmitted,
    prefix: &str,
    boundary: &str,
) {
    let error = result.err().expect("target success must not reach the state consumer");
    let (hit, seen) = point.seen();
    assert!(hit && seen > 0, "original owner {prefix} was not checked");
    let message = format!("{error:#}");
    assert!(message.contains(boundary), "{message}");
    assert!(message.contains(&format!("injected failure of {prefix}")), "{message}");
    assert!(matches!(
        error.downcast_ref::<mlx_native::MlxError>(),
        Some(mlx_native::MlxError::CommandBufferError(_))
    ), "the consumer must receive the typed GPU failure: {message}");
}

#[test]
fn target_owner_one_row_logits_and_helper_greedy_fail_before_readback() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let Ok(device) = MlxDevice::new() else {
        eprintln!("target owner regression skipped: Metal device unavailable");
        return;
    };
    // F32 FFNs select the real per-helper greedy graph without changing any
    // process environment. This also exercises the serial one-row adapter.
    let model = super::tests::tiny_hybrid_model_nonzero();
    model.ensure_gpu_cache_primed().expect("prime F32 model");
    let positions = positions_for_range(0, 1);
    for greedy in [false, true] {
        for prefix in [
            "layer.delta_net.ops1-9",
            "layer.full_attn.sdpa_kv",
            if greedy { "decode.greedy.residual_norm" } else { "decode.layer.unlabeled" },
        ] {
            let mut cache = HybridKvCache::new(&model.cfg, &device, 64, 1).expect("cache");
            let point = FailSubmitted::nth(prefix, 0);
            let result = if greedy {
                model.forward_gpu_greedy(&[11], &positions, &mut cache, SlotId(0)).map(|_| ())
            } else {
                model.forward_gpu_last_logits(&[11], &positions, &mut cache, SlotId(0)).map(|_| ())
            };
            checked_owner_failure(result, &point, prefix, if greedy {
                "original greedy target commands before output readback"
            } else {
                "original target commands before output-head readback"
            });
            // Those boundaries execute only after the separate head returned
            // checked success. Its success must not hide the earlier fault.
        }
    }
}

#[test]
fn target_owner_default_greedy_checks_later_chains_after_first_failure() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let Ok(device) = MlxDevice::new() else {
        eprintln!("target owner regression skipped: Metal device unavailable");
        return;
    };
    let model = observable_synthetic_model(&device);
    model.ensure_gpu_cache_primed().expect("prime native model");
    let mut cache = HybridKvCache::new_with_options(&model.cfg, &device, 64, 4, true)
        .expect("four-slot TQ cache");
    let point = FailSubmitted::nth("layer.", 0);
    let result = model.forward_gpu_greedy(
        &[11], &positions_for_range(0, 1), &mut cache, SlotId(0),
    );
    checked_owner_failure(
        result, &point, "layer.",
        "original greedy target commands before output readback",
    );
    assert!(point.seen().1 > 1, "later original chains must also be waited for");
}

#[test]
fn target_owner_joint_decode_mtp_and_dflash_fail_after_checked_head_before_readback() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let Ok(device) = MlxDevice::new() else {
        eprintln!("target owner regression skipped: Metal device unavailable");
        return;
    };
    let model = observable_synthetic_model(&device);
    model.ensure_gpu_cache_primed().expect("prime native model");
    let tokens = [11u32, 48];
    let lanes = [Qwen35JointVerifyLane {
        slot_id: SlotId(0), position: 0, tokens: &tokens,
        output: Qwen35JointOutput::GreedyTokenAndHidden,
    }];
    let rows = [Qwen35JointRow {
        slot_id: SlotId(0), token: tokens[0], position: 0,
        output: Qwen35JointOutput::GreedyTokenAndHidden,
    }];
    let mtp_options = JointStepOptions {
        projection: JointProjectionKernel::ColumnInvariantMma,
        pooled_outputs: true,
        ..Default::default()
    };
    for (entry, prefix) in [
        (0, "qwen35.joint_decode.layers"),
        (1, "qwen35.joint_decode.layers"),
        (2, "qwen35.joint_decode.layers"),
        (2, "qwen35.joint_decode.output_head"),
    ] {
        let mut cache = HybridKvCache::new_with_options(&model.cfg, &device, 64, 4, true)
            .expect("four-slot TQ cache");
        let point = FailSubmitted::nth(prefix, 0);
        let mut host_work_ran = false;
        let mut host_work = || { host_work_ran = true; };
        let result = match entry {
            0 => model.forward_gpu_decode_joint_with_options(
                &rows, &mut cache, JointRouteMode::PaddedMvExt,
                JointDenseFfnRoute::SharedWeights, JointStepOptions::default(),
            ).map(|_| ()),
            1 => model.forward_gpu_joint_verify(
                &lanes, &mut cache, JointRouteMode::PaddedMvExt,
                JointDenseFfnRoute::SharedWeights, mtp_options,
            ).map(|_| ()),
            2 => {
                let arm = dflash_arm();
                model.forward_gpu_dflash2_verify(
                    &lanes, &mut cache, arm.mode, arm.dense_ffn, arm.options,
                    None, Some(&mut host_work),
                ).map(|_| ())
            }
            _ => unreachable!(),
        };
        checked_owner_failure(
            result, &point, prefix,
            "original joint target commands before output readback",
        );
        if prefix.ends_with("layers") {
            assert!(point.seen().1 > 1, "entry {entry}: later target chains must be checked");
        } else {
            assert_eq!(point.seen(), (true, 1), "the async head retains its original owner");
        }
        assert_eq!(host_work_ran, entry == 2);
    }
}

#[test]
fn target_owner_nested_entry_checks_parent_before_replacing_its_scope() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let Ok(device) = MlxDevice::new() else {
        eprintln!("target owner regression skipped: Metal device unavailable");
        return;
    };
    let model = observable_synthetic_model(&device);
    model.ensure_gpu_cache_primed().expect("prime native model");
    for entry in 0..3 {
        let mut cache = HybridKvCache::new_with_options(&model.cfg, &device, 64, 4, true)
            .expect("four-slot TQ cache");
        let _parent = SubmittedCommands::open(true);
        // This original producer is a real nonempty command, not a later
        // empty encoder used as a stand-in for a dropped owner.
        let input = upload_f32(&[3.0f32, 5.0], &device).expect("input");
        let output = device.alloc_buffer(8, DType::F32, vec![2]).expect("output");
        let mut registry = KernelRegistry::new();
        let mut encoder = device.command_encoder().expect("parent encoder");
        dispatch_copy_f32(
            &mut encoder, &mut registry, device.metal_device(),
            &input, &output, 0, 0, 2,
        ).expect("parent copy");
        encoder.commit_labeled("test.target.parent");
        retain_submitted(encoder, "test.target.parent");
        let point = FailSubmitted::nth("test.target.parent", 0);
        let result = match entry {
            0 => model.forward_gpu_last_logits(
                &[11], &positions_for_range(0, 1), &mut cache, SlotId(0),
            ).map(|_| ()),
            1 => model.forward_gpu_greedy(
                &[11], &positions_for_range(0, 1), &mut cache, SlotId(0),
            ).map(|_| ()),
            2 => model.forward_gpu_decode_joint_with_options(
                &[Qwen35JointRow {
                    slot_id: SlotId(0), token: 11, position: 0,
                    output: Qwen35JointOutput::GreedyToken,
                }],
                &mut cache, JointRouteMode::PaddedMvExt,
                JointDenseFfnRoute::SharedWeights, JointStepOptions::default(),
            ).map(|_| ()),
            _ => unreachable!(),
        };
        checked_owner_failure(result, &point, "test.target.parent", "original parent commands");
        assert_eq!(point.seen(), (true, 1));
        for slot in &cache.full_attn {
            assert_eq!(slot.current_len[0], 0, "nested target must not submit after parent failure");
        }
    }
}

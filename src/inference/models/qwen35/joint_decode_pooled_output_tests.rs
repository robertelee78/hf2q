//! Allocation-only native qualification. No model, environment mutation, or
//! timing threshold. Each worker has a fresh thread-local decode pool; the
//! ordinary GPU-test lock serializes these workers with other native tests.

use std::time::{Duration, Instant};

use super::*;
use crate::inference::models::qwen35::gpu_ffn::DenseFfnWeightsGpuQ;
use crate::inference::models::qwen35::gpu_full_attn::{
    apply_linear_projection_f32_pooled_with_ggml_type, upload_f32,
};
use crate::inference::models::qwen35::joint_decode_test_support::{random_f32, synthetic_blocks};
use crate::inference::models::qwen35::prepared_switch_override::{Override, PreparedSwitches};
use mlx_native::ops::quantized_matmul_ggml::GgmlType;
use mlx_native::PoolMemorySnapshot;

struct Fixture {
    rows: usize,
    hidden: u32,
    projected: u32,
    inputs: [MlxBuffer; 2],
    residuals: Option<[MlxBuffer; 2]>,
    ffn: Option<DenseFfnWeightsGpuQ>,
    projection: MlxBuffer,
    projection_type: GgmlType,
}

impl Fixture {
    fn new(
        device: &MlxDevice,
        rows: usize,
        hidden: u32,
        projected: u32,
        ffn_types: Option<(GgmlType, GgmlType)>,
    ) -> Self {
        let mut seed = 0x51A7_0005_u32;
        let ffn = ffn_types.map(|(gate_up, down)| {
            let intermediate = 1024;
            DenseFfnWeightsGpuQ {
                gate_q: synthetic_blocks(device, gate_up, intermediate, hidden, &mut seed),
                up_q: synthetic_blocks(device, gate_up, intermediate, hidden, &mut seed),
                down_q: synthetic_blocks(device, down, hidden, intermediate, &mut seed),
                ggml_type_gate: gate_up,
                ggml_type_up: gate_up,
                ggml_type_down: down,
                intermediate_size: intermediate,
                hidden_size: hidden,
                repacked_m32: Default::default(),
            }
        });
        let projection_type = ffn_types.map_or(GgmlType::Q8_0, |types| types.0);
        let projection = synthetic_blocks(device, projection_type, projected, hidden, &mut seed);
        let mut input = || {
            upload_f32(&random_f32(&mut seed, rows * hidden as usize), device)
                .expect("upload fixture rows")
                .with_shape(vec![rows, hidden as usize])
                .expect("shape fixture rows")
        };
        Self {
            rows,
            hidden,
            projected,
            inputs: std::array::from_fn(|_| input()),
            residuals: ffn_types.map(|_| std::array::from_fn(|_| input())),
            ffn,
            projection,
            projection_type,
        }
    }

    fn encode(
        &self,
        device: &MlxDevice,
        registry: &mut KernelRegistry,
        enc: &mut CommandEncoder,
        pooled: bool,
        step: usize,
    ) -> Vec<MlxBuffer> {
        // Exactly the same dispatch policy, dimensions, barriers and kernels in
        // both arms. In particular, no Q4/Q6 prepared kernel is forced on Q8.
        let _joint = JointProjectionScope::enter_step(
            JointProjectionKernel::Canonical,
            self.rows as u32,
            true,
        );
        let _outputs = decode_pool::StepPooledOutputs::enter(pooled);
        let mut outputs = Vec::with_capacity(2);
        if let Some(weights) = &self.ffn {
            outputs.push(
                build_dense_ffn_layer_gpu_q_into_with_gate_up(
                    enc,
                    device,
                    registry,
                    &self.inputs[step],
                    weights,
                    Some(&self.residuals.as_ref().expect("FFN residuals")[step]),
                    DenseGateUpDispatch::Separate,
                )
                .expect("dense FFN with residual"),
            );
        }
        outputs.push(
            apply_linear_projection_f32_pooled_with_ggml_type(
                enc,
                registry,
                device,
                &self.inputs[step],
                &self.projection,
                self.projection_type,
                self.rows as u32,
                self.hidden,
                self.projected,
            )
            .expect("projection"),
        );
        outputs
    }
}

fn registry() -> KernelRegistry {
    // Freeze a deterministic policy rather than mutating process-wide knobs.
    let mut policy = mlx_native::GgmlRoutingPolicy::default();
    policy.dense_decode_mvn = false;
    policy.dense_decode_mv_ext = true;
    let mut registry = KernelRegistry::new();
    registry
        .freeze_ggml_routing_policy(policy)
        .expect("freeze policy");
    registry
}

fn require_native_pool() {
    assert!(
        decode_pool::default_pool(),
        "qualification requires the ordinary pool"
    );
    assert_ne!(
        std::env::var("HF2Q_DENSE_Q_ARENA_RESET").as_deref(),
        Ok("0"),
        "qualification requires the ordinary dense FFN allocation route"
    );
    assert_ne!(
        std::env::var("HF2Q_PROFILE_DENSE_Q_SPLIT_COMMITS").as_deref(),
        Ok("1"),
        "qualification must keep the ordinary wait cadence"
    );
}

struct Observation {
    host: Duration,
    complete: Duration,
    pool: PoolMemorySnapshot,
    logical_bits: Vec<Vec<u32>>,
}

fn run(
    fixture: &Fixture,
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    pooled: bool,
    step: usize,
) -> Observation {
    // The previous call returned only host-owned bits, after its checked wait
    // and destruction of all issued handles. Never reset with an escaped view.
    let start = Instant::now();
    decode_pool::checked_reset_decode_pool().expect("reset settled pool");
    let mut enc = device.command_encoder().expect("encoder");
    let outputs = fixture.encode(device, registry, &mut enc, pooled, step);
    let host = start.elapsed();
    enc.commit_and_wait_labeled("test.qwen.joint.pooled_outputs")
        .expect("complete original output commands");
    let complete = start.elapsed();
    // Census and host downloads are outside both timing intervals. The host
    // interval includes reset/encoding before submission; complete also waits.
    let (kind, pool) = decode_pool::worker_memory_snapshot().expect("native pool census");
    assert_eq!(kind, "legacy");
    let logical_bits = outputs
        .iter()
        .map(|output| {
            let count = output.element_count();
            let values = &output.as_slice::<f32>().expect("map settled output")[..count];
            assert!(
                values.iter().all(|value| value.is_finite()),
                "unwritten or nonfinite output"
            );
            values.iter().map(|value| value.to_bits()).collect()
        })
        .collect();
    drop(outputs);
    Observation {
        host,
        complete,
        pool,
        logical_bits,
    }
}

fn poison_reusable_logical_outputs(device: &MlxDevice, requests: &[(&str, u32, usize)]) {
    decode_pool::checked_reset_decode_pool().expect("reset settled warm step");
    // Replay the existing scratch-request trace, not an inferred allocation
    // count. Hold every handout until all are poisoned, including down_out and
    // internal FFN scratch that the returned residual sum no longer exposes.
    let dirty: Vec<MlxBuffer> = requests
        .iter()
        .map(|&(_, _, bytes)| {
            let mut output =
                decode_pool::pooled_alloc_buffer(device, bytes, DType::U8, vec![bytes])
                    .expect("borrow warm logical buffer");
            output
                .as_mut_slice::<u8>()
                .expect("map settled logical buffer")[..bytes]
                .fill(0xff);
            output
        })
        .collect();
    drop(dirty);
    // No GPU work was submitted by the poison pass and no handle escapes it.
    decode_pool::checked_reset_decode_pool().expect("reset poisoned logical buffers");
    // Negative control: before any producing kernel, the next set of logical
    // handouts really contains the poison, not freshly zero-initialized bytes.
    // This checks reuse without pretending that an address is an alloc counter.
    let untouched: Vec<MlxBuffer> = requests
        .iter()
        .map(|&(_, _, bytes)| {
            let output = decode_pool::pooled_alloc_buffer(device, bytes, DType::U8, vec![bytes])
                .expect("reborrow poisoned logical buffer");
            assert!(
                output.as_slice::<u8>().expect("read logical poison")[..bytes]
                    .iter()
                    .all(|&byte| byte == 0xff),
                "negative control did not find dirty reused bytes"
            );
            output
        })
        .collect();
    drop(untouched);
    decode_pool::checked_reset_decode_pool().expect("reset negative-control handouts");
}

fn check_dirty_reuse(fixture: &Fixture, device: &MlxDevice, registry: &mut KernelRegistry) {
    let fresh = [
        run(fixture, device, registry, false, 0),
        run(fixture, device, registry, false, 1),
    ];
    decode_pool::trace_scratch(true);
    let warm = run(fixture, device, registry, true, 1);
    let requests = decode_pool::trace_scratch(false);
    assert!(
        !requests.is_empty(),
        "the pooled route must issue real scratch"
    );
    assert_ne!(
        fresh[0].logical_bits, fresh[1].logical_bits,
        "cross-step inputs must change outputs"
    );
    assert_eq!(
        warm.logical_bits, fresh[1].logical_bits,
        "warm pooled output differs from fresh"
    );
    for step in 0..2 {
        let expected = &fresh[step].logical_bits;
        poison_reusable_logical_outputs(device, &requests);
        let reused = run(fixture, device, registry, true, step);
        assert_eq!(
            reused.logical_bits, *expected,
            "dirty reuse at width {} step {step}",
            fixture.rows
        );
        assert_eq!(
            reused.pool.retained, warm.pool.retained,
            "same-shape reuse grew pool owners"
        );
    }
    decode_pool::checked_reset_decode_pool().expect("reset last settled step");
}

#[test]
fn step_pooled_outputs_keep_packed_ffn_and_projection_bitwise() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    std::thread::spawn(|| {
        let Ok(device) = MlxDevice::new() else {
            eprintln!("pooled-output native equality unavailable: no Metal device");
            return;
        };
        require_native_pool();
        let _prepared = Override::set(PreparedSwitches::default());
        let mut registry = registry();
        // Preserve the original Q4_K gate/up/projection + Q6_K down width-4
        // proof, now also after explicit dirty cross-step reuse.
        let k_blocks = Fixture::new(&device, 4, 512, 256, Some((GgmlType::Q4_K, GgmlType::Q6_K)));
        check_dirty_reuse(&k_blocks, &device, &mut registry);
        let mut all_widths_retained = None;
        for rows in [1, 2, 3, 4, 8, 16, 32, 16, 4, 32, 1] {
            let q8 = Fixture::new(
                &device,
                rows,
                512,
                256,
                Some((GgmlType::Q8_0, GgmlType::Q8_0)),
            );
            check_dirty_reuse(&q8, &device, &mut registry);
            let retained = decode_pool::worker_memory_snapshot()
                .expect("width census")
                .1
                .retained;
            if let Some(expected) = all_widths_retained {
                assert_eq!(
                    retained, expected,
                    "revisiting warmed widths grew retained roots"
                );
            } else if rows == 32 {
                all_widths_retained = Some(retained);
            }
        }
        // Actual current m=32 F32 output extents, but a deliberately thin
        // reduction K=32. This qualifies allocation size, NOT full-shape FFN
        // arithmetic, bandwidth, or Q8/~40k model latency.
        for projected in [5120, 12288] {
            let output_extent = Fixture::new(&device, 32, 32, projected, None);
            check_dirty_reuse(&output_extent, &device, &mut registry);
        }
    })
    .join()
    .expect("isolated native equality worker");
}

#[test]
fn step_pooled_outputs_bounded_native_measurement() {
    const WARM: usize = 2;
    const REPEAT: usize = 5;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    assert!(
        std::env::var_os("MLX_PROFILE_CB").is_none(),
        "timing requires MLX_PROFILE_CB absent"
    );
    for (case, hidden, projected, ffn) in [
        ("scaled_ffn_h512_i1024", 512, 256, true),
        ("current_hidden_output_thin_k32", 32, 5120, false),
        ("current_fused_q_gate_output_thin_k32", 32, 12288, false),
    ] {
        let mut reference = None;
        // ABBA blocks reduce a one-way order bias. Each arm/block gets its own
        // TLS pool and registry; setup and kernel warming are never timed.
        for (block, pooled) in [false, true, true, false].into_iter().enumerate() {
            let observed = std::thread::spawn(move || {
                let Ok(device) = MlxDevice::new() else {
                    eprintln!("pooled-output native measurement unavailable: no Metal device");
                    return None;
                };
                require_native_pool();
                let _prepared = Override::set(PreparedSwitches::default());
                let mut registry = registry();
                let fixture = Fixture::new(
                    &device, 32, hidden, projected,
                    ffn.then_some((GgmlType::Q8_0, GgmlType::Q8_0)),
                );
                let initial = decode_pool::worker_memory_snapshot().expect("initial pool census").1;
                assert_eq!(initial.retained.bytes, 0, "worker pool must be isolated");
                let mut high_water = 0;
                // Derived measured-arm peak of retained root capacities only:
                // native MlxBufferPool::alloc_inner only adds owners, reset
                // moves in_use to free, and this fresh TLS worker never calls
                // clear/cap_pool/release. Ordinary pool, no caps or growth
                // profile: retained roots cannot fall between these censuses.
                // NOT native all-time HWM, physical pages, or outside owners;
                // those remain the snapshot's explicit unavailable fields.
                for step in 0..WARM {
                    let warm = run(&fixture, &device, &mut registry, pooled, step % 2);
                    high_water = high_water.max(warm.pool.retained.bytes);
                }
                let warmed = decode_pool::worker_memory_snapshot().expect("warm pool census").1;
                let mut host_us = [0.0; REPEAT];
                let mut complete_us = [0.0; REPEAT];
                let mut first_bits: [Option<Vec<Vec<u32>>>; 2] = [None, None];
                for repeat in 0..REPEAT {
                    let sample = run(&fixture, &device, &mut registry, pooled, repeat % 2);
                    host_us[repeat] = sample.host.as_secs_f64() * 1e6;
                    complete_us[repeat] = sample.complete.as_secs_f64() * 1e6;
                    high_water = high_water.max(sample.pool.retained.bytes);
                    assert_eq!(sample.pool.retained, warmed.retained, "steady repeat grew retained roots");
                    let expected = &mut first_bits[repeat % 2];
                    if let Some(expected) = expected {
                        assert_eq!(&sample.logical_bits, expected, "repeated native output changed");
                    } else {
                        *expected = Some(sample.logical_bits);
                    }
                }
                decode_pool::checked_reset_decode_pool().expect("reset last completed measurement");
                let retained = decode_pool::worker_memory_snapshot().expect("final pool census").1;
                assert_eq!(retained.issued.bytes, 0, "reset must settle all pool handouts");
                let mut host_sorted = host_us;
                let mut complete_sorted = complete_us;
                host_sorted.sort_by(f64::total_cmp);
                complete_sorted.sort_by(f64::total_cmp);
                eprintln!(
                    "[POOLED_OUTPUTS_NATIVE] case={case} block={block} pooled={pooled} m=32 k={hidden} n={projected} projection_logical_bytes={} warm={WARM} repeat={REPEAT} host_encode_us={host_us:?} complete_us={complete_us:?} host_median_us={} complete_median_us={} pool_derived_measured_arm_peak_retained_bytes={high_water} native_pool={retained:?}; peak_scope=isolated_monotone_retained_roots_not_physical_or_lifetime; allocation_count=unavailable; full_h5120_i17408_ffn=unmeasured",
                    32 * projected as usize * 4,
                    host_sorted[REPEAT / 2],
                    complete_sorted[REPEAT / 2],
                );
                Some(first_bits.map(|bits| bits.expect("each input was measured")))
            })
            .join()
            .expect("isolated native measurement worker");
            if let Some(observed) = observed {
                if let Some(expected) = &reference {
                    assert_eq!(
                        &observed, expected,
                        "allocation arm changed {case} logical bytes"
                    );
                } else {
                    reference = Some(observed);
                }
            }
        }
    }
}

use super::*;
use crate::serve::resident_memory::Commitment;
use plan::Bank;

const PAGE: u64 = 16 << 10;
const HEAD: u64 = 201_024 * 2304 * 2;

// Synthetic pressure fixture; no claim about C2 file sizes or host readiness.
fn bank(bundled: bool) -> Bank {
    Bank {
        weights: 17 << 30,
        head: HEAD,
        draft: if bundled { 640 << 20 } else { 0 },
        page_cache: 20 << 30,
        staging: 512 << 10,
        largest: HEAD,
    }
}

fn idle() -> Sample {
    Sample {
        registry: 7,
        page: PAGE,
        physical: 128 << 30,
        available: 128 << 30,
        recommended: 112 << 30,
        buffer_limit: 32 << 30,
        allocated: 0,
        process_footprint: 0,
        swap_used: 0,
    }
}

fn take(ledger: &Arc<Ledger>, plan: Plan, sample: Sample) -> Result<Lease> {
    acquire(ledger, Path::new("target"), "test", plan, || Ok(sample))
}

#[test]
fn every_root_rounded_even_for_short_global_prefix_and_local_wrap() -> Result<()> {
    for capacity in [1, 1024, 1025, 8192, 8194] {
        let plan = Plan::build(bank(false), capacity, 1, PAGE)?;
        let global = 16 * (2048 * capacity as u64).next_multiple_of(PAGE);
        let local = 40 * 4096 * 1024;
        let conv = 48 * (2 * PAGE + 2 * 2 * PAGE);
        let o = &plan.owners;
        assert_eq!(o.target_kv, global + local);
        assert_eq!(o.conv, conv);
        assert_eq!(o.checkpoints, global + local + conv + PAGE);
        let journal = (48_u64 * (4 * 1024 + 2 * 2304) * 2).next_multiple_of(PAGE);
        assert_eq!(o.pending, 9 * journal + (48 * 13 + 8 * 2) * PAGE);
    }
    let short = Plan::build(bank(false), 1024, 1, PAGE)?;
    let split = Plan::build(bank(false), 1025, 1, PAGE)?;
    assert_eq!(split.owners.scratch - short.owners.scratch, 9 * 2 * PAGE);
    let tiled = Plan::build(bank(false), 8192, 1, PAGE)?;
    let prompt = (128_u64 * 8 * 24 * 130 * 4).next_multiple_of(PAGE);
    let decoder = (8_u64 * 24 * 130 * 4).next_multiple_of(PAGE);
    assert_eq!(
        tiled.owners.scratch - short.owners.scratch,
        9 * decoder + prompt
    );
    Ok(())
}

#[test]
fn image_placement_needs_room_for_encoded_queue_and_shared_decoder_and_tower() -> Result<()> {
    let mut plan = Plan::build(bank(false), 8192, 4, PAGE)?;
    let mut host = idle();
    host.available = host.physical.div_ceil(8) + plan.charge;
    let limits = Limits::new(host, 0);
    limits.check(host, &plan)?;
    let text = plan.owners.commitment()?;
    plan.add_vision(8)?;
    assert!(limits.check(host, &plan).is_err());
    let images = plan.owners.commitment()?;
    assert_eq!(plan.charge, images.total());
    assert!(images.scratch_bytes >= text.scratch_bytes + 8 * (16 << 20) + 2 * (128 << 20));
    assert!(images.model_file_bytes > text.model_file_bytes);
    Ok(())
}

#[test]
fn serving_must_reserve_glp_before_placing_the_bank() -> Result<()> {
    let mut plan = Plan::build(bank(false), 8192, 4, PAGE)?;
    plan.add_vision(8)?;
    let mut host = idle();
    host.available = host.physical.div_ceil(8) + plan.charge;
    let limits = Limits::new(host, 0);
    limits.check(host, &plan)?;
    plan.add_glp()?;
    assert!(limits.check(host, &plan).is_err());
    assert_eq!(plan.charge, plan.owners.commitment()?.total());
    Ok(())
}

#[test]
fn single_and_multi_lane_plans_charge_shared_bank_once() -> Result<()> {
    let roomy = Sample {
        physical: 512 << 30,
        available: 512 << 30,
        recommended: 448 << 30,
        ..idle()
    };
    let limits = Limits::new(roomy, 0);
    let wide = Plan::build(bank(false), 1 << 20, 1, PAGE)?;
    limits.check(roomy, &wide)?;
    assert_eq!(wide.largest_buffer, 1 << 31);
    assert_eq!(wide.owners.target_kv, (32 << 30) + (160 << 20));
    let one = Plan::build(bank(false), 131_072, 1, PAGE)?;
    for slots in 2..=8 {
        let multi = Plan::build(bank(false), 131_072, slots, PAGE)?;
        limits.check(roomy, &multi)?;
        assert_eq!(multi.owners.weights, one.owners.weights);
        assert_eq!(multi.owners.target_kv, one.owners.target_kv * slots as u64);
        assert_eq!(multi.owners.pending, one.owners.pending * slots as u64);
        assert_eq!(
            multi.owners.checkpoints,
            one.owners.checkpoints * slots as u64
        );
        assert_eq!(multi.owners.scratch, one.owners.scratch * slots as u64);
        let beyond = Plan::build(bank(false), 131_073, slots, PAGE)?;
        limits.check(roomy, &beyond)?;
    }
    let large = Plan::build(bank(false), 1 << 20, 4, PAGE)?;
    assert!(Limits::new(idle(), 0).check(idle(), &large).is_err());
    limits.check(roomy, &large)?;
    Ok(())
}

#[test]
fn global_draft_history_and_its_checkpoint_grow_beyond_the_local_window() -> Result<()> {
    let target = Plan::build(bank(false), 131_072, 4, PAGE)?;
    let draft = Plan::build(bank(true), 131_072, 4, PAGE)?;
    let longer = Plan::build(bank(true), 131_080, 4, PAGE)?;
    Limits::new(idle(), 0).check(idle(), &draft)?;
    assert_eq!(draft.owners.draft_kv, 4 * 4096 * (131_072 + 2048));
    assert_eq!(longer.owners.draft_kv - draft.owners.draft_kv, 4 * 4096 * 8);
    assert_eq!(
        longer.owners.checkpoints - draft.owners.checkpoints,
        4 * (32768 + 4096) * 8
    );
    assert!(draft.owners.checkpoints > target.owners.checkpoints + draft.owners.draft_kv);
    assert!(draft.owners.pending > target.owners.pending);
    assert!(draft.charge > target.charge + draft.owners.draft + 2 * draft.owners.draft_kv);
    let ledger = Ledger::new();
    let charge = draft.charge;
    let limit = Sample {
        recommended: charge - 1,
        ..idle()
    };
    assert!(take(&ledger, Plan::build(bank(true), 131_072, 4, PAGE)?, limit).is_err());
    assert_eq!(ledger.total(), 0);
    let lease = take(&ledger, draft, idle())?;
    assert_eq!(ledger.total(), charge);
    drop(lease);
    assert_eq!(ledger.total(), 0);
    Ok(())
}

#[test]
fn overflow_is_not_a_saturated_commitment() {
    for (capacity, slots, page) in [
        (0, 1, PAGE),
        (1_048_577, 1, PAGE),
        (usize::MAX, 1, PAGE),
        (1, 0, PAGE),
        (1, 9, PAGE),
        (1, usize::MAX, PAGE),
        (1, 1, 0),
        (1, 1, 4095),
        (1, 1, 1 << 63),
    ] {
        assert!(Plan::build(bank(false), capacity, slots, page).is_err());
    }
    let mut huge = bank(false);
    huge.weights = u64::MAX - HEAD;
    assert!(Plan::build(huge, 1, 1, PAGE).is_err());
    let mut overflow = bank(false);
    overflow.page_cache = u64::MAX;
    assert!(Plan::build(overflow, 1, 1, PAGE).is_err());
}

#[test]
fn exact_fit_and_each_one_byte_shortfall_are_transactional() -> Result<()> {
    let ledger = Ledger::new();
    let plan = || Plan::build(bank(false), 8194, 4, PAGE);
    let bytes = plan()?.charge;
    let physical = (bytes * 8).div_ceil(7);
    let exact = Sample {
        physical,
        available: physical,
        recommended: bytes,
        buffer_limit: HEAD,
        ..idle()
    };
    let lease = take(&ledger, plan()?, exact)?;
    assert_eq!(ledger.total(), bytes);
    assert!(take(&ledger, plan()?, exact).is_err());
    assert_eq!(ledger.total(), bytes);
    drop(lease);
    for live in [
        Sample {
            available: exact.available - 1,
            ..exact
        },
        Sample {
            physical: exact.physical - 1,
            ..exact
        },
        Sample {
            recommended: bytes - 1,
            ..exact
        },
        Sample {
            allocated: 1,
            ..exact
        },
        Sample {
            buffer_limit: HEAD - 1,
            ..exact
        },
        Sample {
            allocated: u64::MAX,
            ..exact
        },
    ] {
        assert!(take(&ledger, plan()?, live).is_err());
        assert_eq!(ledger.total(), 0);
    }
    drop(take(&ledger, plan()?, exact)?);
    assert_eq!(ledger.total(), 0);
    Ok(())
}

#[test]
fn competing_load_forces_live_resample_and_never_leaks() -> Result<()> {
    let ledger = Ledger::new();
    let plan = Plan::build(bank(false), 2048, 1, PAGE)?;
    let mut peer = None;
    let mut calls = 0;
    let result = acquire(&ledger, Path::new("target"), "test", plan, || {
        calls += 1;
        if calls == 1 {
            peer = Some(ledger.reserve(
                Path::new("racing engine"),
                Commitment {
                    model_file_bytes: 1,
                    ..Default::default()
                },
            ));
            Ok(idle())
        } else {
            Ok(Sample {
                available: idle().physical.div_ceil(8),
                ..idle()
            })
        }
    });
    assert!(result.unwrap_err().to_string().contains("after reserve"));
    assert_eq!(calls, 2);
    assert_eq!(ledger.total(), 1);
    drop(peer);
    assert_eq!(ledger.total(), 0);
    Ok(())
}

#[test]
fn simultaneous_readings_overlap_but_growth_and_swap_are_not_credited() -> Result<()> {
    let ledger = Ledger::new();
    let lease = take(&ledger, Plan::build(bank(false), 2048, 1, PAGE)?, idle())?;
    let report = &lease.report;
    let both = Sample {
        allocated: report.plan.charge,
        process_footprint: report.plan.charge,
        ..report.before
    };
    report.observe(both)?;
    assert!(report
        .observe(Sample {
            allocated: both.allocated + 1,
            ..both
        })
        .is_err());
    assert!(report
        .observe(Sample {
            registry: 8,
            ..both
        })
        .is_err());
    Ok(())
}

#[test]
#[ignore = "exclusive device, verified HF2Q_INKLING_C2, fresh HF2Q_INKLING_GRAPH"]
fn verified_memory_matrix() -> Result<()> {
    use serde_json::json;
    use std::{env, fs::File, path::PathBuf};
    let path = PathBuf::from(env::var("HF2Q_INKLING_C2")?);
    let output = PathBuf::from(env::var("HF2Q_INKLING_GRAPH")?).join("admission.json");
    let ledger = resident_memory::process();
    ensure!(ledger.total() == 0, "run alone");
    let set = VerifiedSet::open(&path)?;
    let device = MlxDevice::new()?;
    let before = Sample::read(&device)?;
    let limits = Limits::new(before, ledger.total());
    let mut matrix = Vec::new();
    for (slots, contexts) in [
        (1, &[2048, 8192, 131_072, 524_288, 1_048_576][..]),
        (4, &[2048, 8192, 131_072, 1_048_576][..]),
    ] {
        for &capacity in contexts {
            for bundled in [false, true] {
                let plan = Plan::for_set(&set, capacity, slots, before.page, bundled)?;
                let refusal = limits.check(before, &plan).err().map(|e| e.to_string());
                assert_eq!(plan.bundled, bundled);
                assert_eq!(plan.owners.commitment()?.total(), plan.charge);
                matrix.push(json!({"plan":plan, "resource_refusal":refusal}));
            }
        }
    }
    let lease = reserve(&device, &path, &set, 2048, 1, &Route::Serial)?;
    let reserved = ledger.total();
    assert_eq!(reserved, lease.report.plan.charge);
    let larger = reserve(&device, &path, &set, 1_048_576, 4, &Route::Serial);
    let larger_result = match larger {
        Ok(lease) => {
            assert_eq!(ledger.total(), reserved + lease.report.plan.charge);
            drop(lease);
            "admitted".to_owned()
        }
        Err(error) => error.to_string(),
    };
    assert_eq!(ledger.total(), reserved);
    let receipt = serde_json::to_value(&lease.report)?;
    drop(lease);
    let after = Sample::read(&device)?;
    assert_eq!(ledger.total(), 0);
    serde_json::to_writer_pretty(
        File::create_new(output)?,
        &json!({
            "schema":"hf2q.inkling2_loop.memory_matrix.v1", "qualified":false,
            "scope":"authenticated C2 resource planning only; no graph placement or execution",
            "before":before, "limits":limits, "dry_runs":matrix, "reservation":receipt,
            "four_million_result":larger_result, "after_drop":after,
            "ledger_reserved":reserved, "ledger_after_drop":ledger.total(),
        }),
    )?;
    Ok(())
}

#[test]
#[ignore = "exclusive Metal device; inject settlement failure on a private test ledger"]
fn unsettled_queue_strands_the_whole_charge() -> Result<()> {
    use crate::inference::device_settle::{fault, take_thread_unsettled};
    let d = MlxDevice::new()?;
    let ledger = Ledger::new();
    let lease = take(&ledger, Plan::build(bank(false), 1024, 1, PAGE)?, idle())?;
    let charge = lease.report.plan.charge;
    let queue = Queue::new(&d, Some(&lease));
    drop(lease);
    assert_eq!(ledger.total(), charge);
    fault::inject(|| anyhow::bail!("test Inkling queue failed"));
    drop(queue);
    fault::clear();
    assert!(take_thread_unsettled()
        .unwrap()
        .contains("test Inkling queue failed"));
    assert_eq!(ledger.total(), charge);
    Ok(())
}

#[test]
#[ignore = "exclusive Metal device; private queue and reservation ledger"]
fn failed_worker_never_submits_a_teardown_fence() -> Result<()> {
    use crate::inference::device_settle::{fault, take_thread_unsettled};
    let d = MlxDevice::new()?;
    for failed in [false, true] {
        let ledger = Ledger::new();
        let lease = take(&ledger, Plan::build(bank(false), 1024, 1, PAGE)?, idle())?;
        let charge = lease.report.plan.charge;
        let queue = Queue::new(&d, Some(&lease));
        let result = queue.supervise(|| {
            ensure!(!failed, "injected worker failure");
            Ok(())
        });
        assert_eq!(result.is_err(), failed);
        drop(lease);
        let calls = Rc::new(Cell::new(0));
        let count = calls.clone();
        fault::inject(move || {
            count.set(count.get() + 1);
            Ok(())
        });
        drop(queue);
        fault::clear();
        assert_eq!(calls.get(), usize::from(!failed));
        assert_eq!(ledger.total(), if failed { charge } else { 0 });
        assert!(take_thread_unsettled().is_none());
    }
    Ok(())
}

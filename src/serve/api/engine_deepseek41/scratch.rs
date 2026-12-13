//! G6 calibration: observe the actual joint layer pool, not process RSS.
//! Separate graph allocations and long-key growth need their own source bound.
use super::*;
use crate::inference::models::deepseek4::{
    cache::flash1017::prefix::cohort::Cohort, flash1017::Flash1017,
};

#[test]
#[ignore = "requires the C9a lossless artifact and an exclusive Studio reservation"]
fn trained_joint_scratch() -> Result<()> {
    const SLOTS: usize = 4;
    const CONTEXT: u32 = 16384;
    let path = PathBuf::from(std::env::var_os("MODEL").context("set MODEL")?);
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let gguf = gguf_storage::open(&path)?;
    let mut target = preflight(&gguf, &path, CONTEXT, None)?;
    ensure!(target.execution == Execution::Served && target.draft.is_none() && target.vision.is_none());
    let identity = &target.bundle.manifest().text.identity_sha256;
    ensure!(identity == "942dc3b67b5cb54db2db160a7ae2244d9472f90ec1a88ae1c529ed317835678b");
    let mut plan = load_resource_admission::plan(
        &gguf,
        CONTEXT,
        EngineMode::SlotAware { max_slots: SLOTS as u32 },
        AllocationProfile::default(),
        CapacitySnapshot::for_info().physical_memory_bytes()?,
    )?;
    target.plan_companions(&mut plan)?;
    let rows = usize::try_from(plan.envelope.prefill_rows)?;
    ensure!(rows == 8192, "set HF2Q_DEEPSEEK_PREFILL_WINDOWS=64");
    ensure!(plan.planned_kv_bytes == target.cache_bytes * SLOTS as u64);
    println!("G6 text={identity} context={CONTEXT} slots={SLOTS} rows={rows}");
    target.verify_companions()?;
    let ctx = GpuContext::new()?;
    plan.require_admission(&CapacitySnapshot::for_device(ctx.device())?)?;
    let (mut session, draft) = PrefixSession::load(
        gguf,
        ctx,
        CONTEXT as usize,
        rows,
        target.execution,
        &target.bundle.manifest().text.identity_sha256,
        None,
        None,
    )?;
    ensure!(draft.is_none());
    session.reserve_slots(SLOTS)?;
    let mut cohort = Cohort::new(session)?;
    let mut peak = 0;
    let mut cursors = [0usize; SLOTS];
    for (label, counts, remaining) in [
        ("encode", [2048; SLOTS], Some(2048)),
        ("replay", [2048; SLOTS], Some(0)),
        ("mixed", [1, 127, 383, 2048], Some(0)),
        ("decode", [1; SLOTS], None),
    ] {
        let tokens: [Vec<_>; SLOTS] = std::array::from_fn(|slot| {
            (cursors[slot]..cursors[slot] + counts[slot])
                .map(|pos| ((97 * pos + 331 * slot + 11) % 120_000) as u32)
                .collect()
        });
        let lanes = std::array::from_fn::<_, SLOTS, _>(|slot| {
            let intent = if counts[slot] == 1 { None } else { remaining };
            (slot, tokens[slot].as_slice(), &[][..], intent)
        });
        let result = cohort.forward_vision(&lanes)?;
        let bytes = Flash1017::take_joint_pool_bytes();
        ensure!(bytes > 0 && result.len() == SLOTS);
        peak = peak.max(bytes);
        for (slot, logits) in result.iter().enumerate() {
            cursors[slot] += counts[slot];
            let committed = cohort.committed_tokens(slot)?;
            ensure!(committed.len() == cursors[slot] && committed.ends_with(&tokens[slot]));
            ensure!(logits.is_none() == (label == "encode"));
            if let Some(logits) = logits {
                let values = logits.as_logical_slice::<f32>()?;
                ensure!(values.len() == 129_280 && values.iter().all(|x| x.is_finite()));
            }
        }
        println!("G6 {label} counts={counts:?} cursors={cursors:?} pool_bytes={bytes}");
    }
    println!("G6 joint_pool_peak_bytes={peak}");
    Ok(())
}

//! Developer-only comparison against the independently reviewed B2 captures.
//! Physical bytes are process counters, not payload lengths or a cold-cache claim.

mod native;
use super::super::cache::{self, Backend, Plan, Precision};
use super::*;
use admission::PAIRS;
use mlx_native::metal::objc::rc::autoreleasepool;
use safetensors::{Dtype, SafeTensors};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

fn env(name: &str) -> Result<PathBuf> {
    Ok(std::env::var_os(name)
        .with_context(|| format!("set {name}"))?
        .into())
}

fn checked(name: &str) -> Result<Vec<u8>> {
    let review: Value = serde_json::from_slice(&fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/fixtures/adr069-oracle-review.json"),
    )?)?;
    let bytes = fs::read(env("HF2Q_QWEN4_B2")?.join(name))?;
    ensure!(
        review["artifact_sha256"][name] == hex::encode(Sha256::digest(&bytes)),
        "unreviewed B2 {name}"
    );
    Ok(bytes)
}

fn ints(data: &SafeTensors<'_>, name: &str) -> Result<Vec<u64>> {
    let view = data.tensor(name)?;
    ensure!(view.dtype() == Dtype::I64, "expected {name} I64");
    view.data()
        .chunks_exact(8)
        .map(|v| Ok(i64::from_le_bytes(v.try_into()?).try_into()?))
        .collect()
}

fn tokens(data: &SafeTensors<'_>, key: &str) -> Result<Vec<Token>> {
    let ids = ints(data, key)?;
    let positions = if ids.len() == 1 {
        ints(data, "positions")?
    } else {
        let capture = checked("bf16.media.safetensors")?;
        let media = SafeTensors::deserialize(&capture)?;
        ensure!(
            ids == ints(&media, "ids")?,
            "original media placeholder IDs differ"
        );
        ints(&media, "positions")?
    };
    let n = ids.len();
    ensure!(
        positions.len() == 3 * n,
        "expected three media coordinate planes"
    );
    ids.into_iter()
        .enumerate()
        .map(|(i, id)| {
            let rope = [
                positions[i].try_into()?,
                positions[n + i].try_into()?,
                positions[2 * n + i].try_into()?,
            ];
            Ok(Token {
                id: id.try_into()?,
                absolute: i as u32,
                rope,
                valid: true,
                media: 0,
                segment: 0,
            })
        })
        .collect()
}

fn slot(source: &Descriptor, n: usize, precision: Precision) -> Result<Cache> {
    let mut id = cache::tests::identity();
    id.model_set = source.identity();
    id.native_mtp = None;
    id.precision = precision;
    let plan = if source.width == 1 {
        cache::tests::tiny(&id)?
    } else {
        Plan::new(&id)?
    };
    let limit = plan.bytes(n, false)?.host;
    Cache::allocate(plan, n, Backend::Host, limit)
}

struct Oracle {
    tokens: Vec<Token>,
    hashes: Vec<u64>,
    values: Vec<u16>,
}

impl Oracle {
    fn new(data: &SafeTensors<'_>, full_table: bool) -> Result<Self> {
        let (ids, rows, values) = if full_table {
            ("ple.ids", "ple.rows", "ple.values")
        } else {
            ("1.ids", "1.rows", "1.ngrams")
        };
        let view = data.tensor(values)?;
        let mut words = Vec::new();
        match view.dtype() {
            Dtype::BF16 => {
                for b in view.data().chunks_exact(2) {
                    words.push(u16::from_le_bytes(b.try_into()?));
                }
            }
            Dtype::F32 => {
                for b in view.data().chunks_exact(4) {
                    let bits = u32::from_le_bytes(b.try_into()?);
                    ensure!(bits & 0xffff == 0, "reference did not widen BF16 exactly");
                    words.push((bits >> 16) as u16);
                }
            }
            kind => anyhow::bail!("wrong {values} type {kind:?}"),
        }
        Ok(Self {
            tokens: tokens(data, ids)?,
            hashes: ints(data, rows)?,
            values: words,
        })
    }

    fn selected_pages(&self, source: &Descriptor, page: usize) -> usize {
        let row = (source.width * 2) as u64;
        let mut pages = std::collections::BTreeSet::new();
        for id in &self.hashes {
            let start = source.table.offset(0) + id * row;
            pages.insert(start / page as u64);
            pages.insert((start + row - 1) / page as u64);
        }
        pages.len()
    }

    fn compare(&self, batch: &Batch<'_>, start: usize) -> Result<()> {
        let end = start + batch.tokens.len();
        let stride = batch.values.len() / batch.tokens.len();
        ensure!(
            self.hashes.len() == HEADS * self.tokens.len()
                && self.values.len() == stride * self.tokens.len(),
            "PLE reference geometry mismatch"
        );
        if let Some(i) = batch
            .hashes
            .as_flattened()
            .iter()
            .zip(&self.hashes[start * HEADS..end * HEADS])
            .position(|(a, b)| a != b)
        {
            let t = start + i / HEADS;
            anyhow::bail!(
                "stage=hash token={t} id={} head={} expected={} actual={}",
                self.tokens[t].id,
                i % HEADS,
                self.hashes[start * HEADS + i],
                batch.hashes.as_flattened()[i]
            );
        }
        if let Some(i) = batch
            .values
            .iter()
            .zip(&self.values[start * stride..end * stride])
            .position(|(a, b)| a != b)
        {
            let t = start + i / stride;
            let width = stride / HEADS;
            anyhow::bail!(
                "stage=row token={t} id={} head={} row={} column={} expected={:04x} actual={:04x}",
                self.tokens[t].id,
                i % stride / width,
                self.hashes[t * HEADS + i % stride / width],
                i % width,
                self.values[start * stride + i],
                batch.values[i]
            );
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct Process {
    disk_read_bytes: u64,
    footprint_bytes: u64,
    resident_bytes: u64,
    pageins: u64,
    metal_allocated_bytes: u64,
}

fn observe(device: &MlxDevice) -> Result<Process> {
    // SAFETY: proc_pid_rusage initializes the plain v4 struct of that exact flavor.
    let mut info = unsafe { std::mem::zeroed::<libc::rusage_info_v4>() };
    let rc = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            (&mut info as *mut libc::rusage_info_v4).cast(),
        )
    };
    ensure!(
        rc == 0,
        "proc_pid_rusage: {}",
        std::io::Error::last_os_error()
    );
    Ok(Process {
        disk_read_bytes: info.ri_diskio_bytesread,
        footprint_bytes: info.ri_phys_footprint,
        resident_bytes: info.ri_resident_size,
        pageins: info.ri_pageins,
        metal_allocated_bytes: device.metal_device().current_allocated_size() as u64,
    })
}

fn isolated<T>(device: &MlxDevice, run: impl FnOnce() -> Result<T>) -> Result<T> {
    let result = autoreleasepool(run);
    // Buffer drops only stage residency removals. Flush the owning queue
    // after all handles are gone, including when the observation failed.
    autoreleasepool(|| crate::inference::device_settle::settle(device))?;
    result
}

fn compare_placements(
    set: &Files,
    source: &Descriptor,
    data: &SafeTensors<'_>,
    device: &MlxDevice,
    cap: usize,
    reserve: usize,
) -> Result<()> {
    let full = source.width == 128;
    let oracle = Oracle::new(data, full)?;
    if full {
        for (name, actual) in [
            ("ple.sizes", source.hash.sizes.as_slice()),
            ("ple.offsets", &source.hash.offsets),
            ("ple.multipliers", &source.hash.multipliers),
        ] {
            ensure!(
                ints(data, name)? == actual,
                "stage=control {name} differs from B2"
            );
        }
    }
    let n = oracle.tokens.len();
    let cache = slot(source, n, Precision::Bf16)?;
    let mut layer = native::Layer::new(set.text(), device, data, full)?;
    let envelope = Envelope {
        budget: Budget::observe(Some(device), reserve)?.cap(cap, cap),
        tokens: n,
        boundaries: n,
        precision: Precision::Bf16,
    };
    let cancel = AtomicBool::new(false);
    let mut workload = Sha256::new();
    workload.update(b"qwen4exp.ple.overlap.warm-repeat.v2");
    workload.update(source.identity());
    for token in &oracle.tokens {
        workload.update(token.id.to_le_bytes());
        workload.update(bytemuck::bytes_of(&token.rope));
    }
    workload.update(bytemuck::cast_slice::<_, u8>(&oracle.hashes));
    workload.update(bytemuck::cast_slice::<_, u8>(&oracle.values));
    workload.update(layer.input_bytes()?);
    let workload = workload.finalize().into();
    println!(
        "{}",
        json!({"stage":"envelope", "model_set":hex::encode(source.identity()), "device":device.metal_device().name(),
        "ids":oracle.tokens.iter().map(|t|t.id).collect::<Vec<_>>(), "hashes":oracle.hashes, "bf16_sha256":hex::encode(Sha256::digest(bytemuck::cast_slice::<_,u8>(&oracle.values))),
        "layer":layer.site, "cache_bytes":cache.owned().host, "reserve_bytes":reserve, "envelope":envelope,
        "treatment":"warm repeated window; prefetch charges all addressed pages; no cold inference",
        "pairs":PAIRS,"workload":hex::encode(workload)})
    );
    let mut observations = Vec::new();
    for placement in Placement::ALL {
        let charge = match source.admit(placement, envelope) {
            Ok(charge) => charge,
            Err(reason) => {
                println!(
                    "{}",
                    json!({"stage":"withheld", "charge":source.charge(placement,envelope)?, "reason":reason.to_string()})
                );
                continue;
            }
        };
        observations.push(Measurement {
            charge,
            workload,
            calibration_ns: [[0; PAIRS]; 2],
            combined_ns: [0; PAIRS],
        });
    }
    let baseline = observe(device)?;
    let required = observations
        .iter()
        .map(|m| m.charge.unified_bytes)
        .max()
        .context("no admitted PLE placement")?;
    let arms = observations.len();
    let recheck = |placement| -> Result<()> {
        let live = Budget::observe(Some(device), reserve)?.cap(cap, cap);
        let requested = Envelope {
            budget: live,
            ..envelope
        };
        if let Err(error) = source.admit(placement, requested) {
            println!(
                "{}",
                json!({"stage":"admission-lost","status":"unresolved","charge":source.charge(placement,requested)?,
                "reason":error.to_string(),"process":observe(device)?})
            );
            return Err(error);
        }
        Ok(())
    };
    let mut trial = |placement, phase: &str, block, position| -> Result<u64> {
        recheck(placement)?;
        let before = observe(device)?;
        let begin = Instant::now();
        let mut reader = source.load(placement, envelope, Some(device), &cancel)?;
        let load_ns = begin.elapsed().as_nanos() as u64;
        let after = observe(device)?;
        let trial = json!({"phase":phase,"block":block,"position":position,"placement":placement});
        println!(
            "{}",
            json!({"stage":"placement-load", "trial":trial, "before":before, "after":after,
            "process_disk_read_bytes":after.disk_read_bytes-before.disk_read_bytes, "load_ns":load_ns})
        );
        let ticket = cache.ticket();
        ensure!(
            reader
                .gather(&cache, &oracle.tokens, &cancel, || {
                    cancel.store(true, Ordering::Release);
                    Ok(())
                })
                .is_err()
                && ticket == cache.ticket(),
            "PLE cancellation escaped"
        );
        cancel.store(false, Ordering::Release);
        let unique_file_pages = if placement == Placement::SsdPrefetch {
            oracle.selected_pages(source, envelope.budget.page)
        } else {
            0
        };
        ensure!(
            unique_file_pages * envelope.budget.page <= reader.charge().cached_file_pages_bytes,
            "PLE cache charge below pages addressed"
        );
        let mut combined_ns = 0;
        for run in 0..=1 {
            let first = observe(device)?;
            let batch = reader.gather(&cache, &oracle.tokens, &cancel, || layer.run(device))?;
            let end = observe(device)?;
            let physical = end
                .disk_read_bytes
                .checked_sub(first.disk_read_bytes)
                .context("physical I/O counter reset")?;
            oracle
                .compare(&batch, 0)
                .with_context(|| format!("{placement:?} run {run}"))?;
            layer.check(data)?;
            let timing = batch.timing();
            println!(
                "{}",
                json!({"stage":"gather+native-residual-read", "trial":trial,"warmup":run==0,
                "unique_file_pages_addressed":unique_file_pages,
                "timing":timing, "process_disk_read_bytes":physical, "process":end})
            );
            combined_ns = timing.combined_ns;
        }
        if phase == "AB" && block == PAIRS - 1 && placement == Placement::SsdPrefetch {
            // A separate bounded witness, never a trial in the comparison.
            // Count successful preads during settled native work, not merely
            // the intersection of two scheduled intervals.
            let start = observe(device)?;
            let batch = reader.gather(&cache, &oracle.tokens, &cancel, || {
                for _ in 0..64 {
                    layer.run(device)?;
                }
                Ok(())
            })?;
            let end = observe(device)?;
            oracle.compare(&batch, 0)?;
            layer.check(data)?;
            let timing = batch.timing();
            println!(
                "{}",
                json!({"stage":"native-overlap-witness","native_reads":64,"timing":timing,
                "process_disk_read_bytes":end.disk_read_bytes-start.disk_read_bytes,
                "unique_file_pages_addressed":unique_file_pages})
            );
            ensure!(
                timing.completed_preads_during_layer != 0 && timing.overlap_ns != 0,
                "no completed retained reads during native submission/wait"
            );
        }
        Ok(combined_ns)
    };
    // Complete all calibrations before contrasts. Reverse the whole order
    // on alternate blocks, thus alternating every pair including the two
    // copies of each A. Drain Metal before admitting the next table.
    for phase in ["AA", "AB"] {
        let copies = if phase == "AA" { 2 } else { 1 };
        let count = arms * copies;
        for block in 0..PAIRS {
            for position in 0..count {
                let index = if block % 2 == 0 {
                    position
                } else {
                    count - 1 - position
                };
                let arm = &mut observations[index % arms];
                let placement = arm.charge.placement;
                let ns = isolated(device, || trial(placement, phase, block, position))?;
                // Metal's counter can drop a full table before macOS
                // releases its pages. Observe reclamation outside the timed
                // cell; never retry a load or reuse a stale admission.
                let start = Instant::now();
                let mut drained = observe(device)?;
                let settled = |p: &Process| {
                    p.metal_allocated_bytes <= baseline.metal_allocated_bytes + (16 << 20)
                        && p.footprint_bytes <= baseline.footprint_bytes + (256 << 20)
                        && p.resident_bytes <= baseline.resident_bytes + (256 << 20)
                };
                // Host VM availability can lag even proc_pid_rusage.
                // Require headroom for the entire enrolled comparison,
                // not just whichever arm happens to come next.
                let mut available = Budget::observe(Some(device), reserve)?.unified;
                let initial = available;
                while (!settled(&drained) || available < required) && start.elapsed().as_secs() < 10
                {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    drained = observe(device)?;
                    if settled(&drained) {
                        available = Budget::observe(Some(device), reserve)?.unified;
                    }
                }
                println!(
                    "{}",
                    json!({"stage":"teardown","placement":placement,"phase":phase,
                    "block":block,"position":position,"reclaim_ns":start.elapsed().as_nanos(),
                    "initial_available":initial,"available":available,"required":required,
                    "settled":settled(&drained) && available>=required,"process":drained})
                );
                ensure!(settled(&drained), "PLE table still resident after teardown");
                ensure!(
                    available >= required,
                    "PLE host headroom not restored after teardown"
                );
                if phase == "AA" {
                    arm.calibration_ns[index / arms][block] = ns;
                } else {
                    arm.combined_ns[block] = ns;
                }
            }
        }
    }
    let control = Comparison::measured(source, envelope, &observations)?;
    let status = if let Some(placement) = control.winner() {
        recheck(placement)?;
        isolated(device, || -> Result<()> {
            let mut reader = control.load(source, envelope, workload, Some(device), &cancel)?;
            let batch = reader.gather(&cache, &oracle.tokens, &cancel, || layer.run(device))?;
            oracle.compare(&batch, 0)?;
            layer.check(data)
        })?;
        "adopted"
    } else {
        "unresolved"
    };
    println!(
        "{}",
        json!({"stage":"matched-layer-cell-only", "comparison":control,"status":status,"measurements":observations})
    );
    Ok(())
}

fn exercise(width: usize) -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let cap: usize = std::env::var("HF2Q_QWEN4_PLE_BUDGET_BYTES")?.parse()?;
    let reserve: usize = std::env::var("HF2Q_QWEN4_PLE_RESERVE_BYTES")?.parse()?;
    let start = observe(&device)?;
    let set = Files::open(&env("HF2Q_QWEN4_MANIFEST")?)?;
    let source = Descriptor::from_set(&set)?;
    ensure!(source.width == width, "wrong verified PLE profile");
    let after = observe(&device)?;
    println!(
        "{}",
        json!({"stage":"whole-set-verification", "before":start,"after":after,
        "process_disk_read_bytes":after.disk_read_bytes-start.disk_read_bytes})
    );
    let name = if width == 1 {
        "bf16.prefill.safetensors"
    } else {
        "real.safetensors"
    };
    let bytes = checked(name)?;
    let data = SafeTensors::deserialize(&bytes)?;
    compare_placements(&set, &source, &data, &device, cap, reserve)?;
    native::replay(&set, &source, &device, cap, reserve, &data)
}

#[test]
#[ignore = "requires Metal, verified C2 B2 manifest, reviewed B2 captures and explicit resource budget"]
fn b2_native_placements_and_history() -> Result<()> {
    exercise(1)
}

#[test]
#[ignore = "requires reserved host, Metal, verified full C2 manifest, reviewed B2 captures and explicit resource budget"]
fn full_retained_descriptor_and_native_placements() -> Result<()> {
    exercise(128)
}

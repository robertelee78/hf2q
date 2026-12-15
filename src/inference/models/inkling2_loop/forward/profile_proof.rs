//! Developer evidence, not a gate run. Save raw full-vocabulary rows and
//! separate decoded-value loss from same-input Metal vs scalar dot errors.
use super::*;
use crate::core::bounded_file::read_bounded_regular_nofollow;
use mlx_native::gguf::test_only_dequantize;
use serde_json::{json, Value};
use std::{
    env,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

mod panels;

const PROBE: &[u32] = &[200000, 200004, 69, 7, 16, 8, 200010, 200001, 200004, 16];
const GATES: &[u8] = include_bytes!("../../../../../scripts/fixtures/adr070-gates.json");

#[derive(Default)]
struct Error {
    count: usize,
    norm: f64,
    delta: f64,
    peak: f64,
    worst: f64,
}
impl Error {
    fn add(&mut self, source: f64, measured: f64) {
        let d = (source - measured).abs();
        self.count += 1;
        self.norm += source * source;
        self.delta += d * d;
        self.peak = self.peak.max(source.abs());
        self.worst = self.worst.max(d);
    }
    fn report(&self) -> Result<Value> {
        ensure!(
            self.count != 0 && self.norm.is_finite() && self.delta.is_finite(),
            "invalid C3 error sample"
        );
        Ok(
            json!({"count":self.count, "reference_l2":self.norm.sqrt(), "error_l2":self.delta.sqrt(),
            "reference_peak":self.peak, "max_abs":self.worst, "rmse":(self.delta / self.count as f64).sqrt()}),
        )
    }
}

// Recompute each selected expert separately in F64, starting with the actual
// device input and comparing before BF16 rounding. The first probe row only
// is instrumented and is never used for a timing measurement.
pub(super) fn audit(matrix: &packed::Matrix, x: &[f32], ids: &[u32], out: &[f32]) -> Result<()> {
    let Some(audit) = &matrix.audit else {
        return Ok(());
    };
    let m = matrix.spec;
    let bytes = matrix.blocks.as_logical_slice::<u8>()?;
    let extent = m.bytes() / m.experts();
    let mut row = vec![0.; m.stride()];
    let mut audit = audit.borrow_mut();
    let visit = audit.len() / ids.len();
    let logical = VisitPlan::reference()
        .0
        .iter()
        .enumerate()
        .filter(|(_, v)| v.physical as usize == m.physical)
        .nth(visit)
        .context("unexpected repeated profile projection")?
        .0;
    for (slot, &id) in ids.iter().enumerate() {
        let input = &x[slot * m.stride()..][..m.stride()];
        let payload = &bytes[id as usize * extent..][..extent];
        let mut err = Error::default();
        for (i, raw) in payload
            .chunks_exact(m.wire.row_size(m.stride()))
            .enumerate()
        {
            test_only_dequantize(raw, m.native(), &mut row)?;
            let expected = row
                .iter()
                .zip(input)
                .map(|(&w, &a)| f64::from(w) * f64::from(a))
                .sum();
            err.add(expected, f64::from(out[slot * m.rows() + i]));
        }
        audit.push(json!({"name":m.name(), "logical":logical, "expert":id, "error":err.report()?}));
    }
    Ok(())
}

fn value_error(set: &VerifiedSet, matrix: &packed::Matrix) -> Result<Value> {
    let m = matrix.spec;
    let bytes = matrix.blocks.as_logical_slice::<u8>()?;
    let mut offset = 0;
    let mut decoded = Vec::new();
    let mut errors: Vec<_> = (0..m.experts()).map(|_| Error::default()).collect();
    profile::stream_source(&set.text, m, |expert, source| {
        let n = m.wire.row_size(source.len());
        decoded.resize(source.len(), 0.);
        test_only_dequantize(&bytes[offset..offset + n], m.native(), &mut decoded)?;
        offset += n;
        for (a, b) in source
            .chunks_exact(m.stride())
            .zip(decoded.chunks_exact(m.stride()))
        {
            for (&x, &y) in a[..m.width()].iter().zip(b) {
                errors[expert].add(x.into(), y.into());
            }
        }
        Ok(())
    })?;
    ensure!(offset == bytes.len(), "unread C3 blocks");
    let rows = errors
        .iter()
        .map(Error::report)
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({"name":m.name(), "by_expert":rows}))
}

fn path(key: &str) -> Result<PathBuf> {
    Ok(env::var_os(key)
        .with_context(|| format!("missing {key}"))?
        .into())
}
fn write(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = File::create_new(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn measure(target: &mut Target<'_>, report: &mut Value, dir: &Path) -> Result<Vec<f32>> {
    let mut timings = Vec::new();
    let mut logits = Vec::with_capacity(PROBE.len() * VOCAB);
    let mut top = Vec::new();
    for (i, &id) in PROBE.iter().enumerate() {
        let start = Instant::now();
        let row = target.token(id)?;
        let elapsed = start.elapsed().as_nanos();
        ensure!(row.logits.len() == VOCAB, "truncated vocabulary");
        top.push(row.greedy());
        logits.extend_from_slice(&row.logits);
        if i == 0 {
            let mut checks = Vec::new();
            let bank = Rc::get_mut(&mut target.bank).context("shared profile audit bank")?;
            for layer in &mut bank.layers {
                for matrix in &mut layer.packed {
                    checks.extend(
                        matrix
                            .audit
                            .take()
                            .context("missing projection check")?
                            .into_inner(),
                    );
                }
            }
            report["same_input_scalar"] = Value::Array(checks);
        } else {
            timings.push(elapsed);
        }
    }
    report["top1"] = json!(top);
    report["serial_row_ns_excluding_first"] = json!(timings);
    report["process_peak_rss_bytes_including_diagnostics"] = json!(peak_rss()?);
    let raw = bytemuck::cast_slice(&logits);
    write(&dir.join("logits.f32le"), raw)?;
    report["logits_sha256"] = json!(profile::digest(raw));
    Ok(logits)
}

fn peak_rss() -> Result<u64> {
    let mut usage = std::mem::MaybeUninit::uninit();
    // SAFETY: getrusage initializes the supplied rusage on success only.
    let usage = unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        usage.assume_init()
    };
    let unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
    u64::try_from(usage.ru_maxrss)?
        .checked_mul(unit)
        .context("RSS overflow")
}

fn report(d: &MlxDevice, c2: &str, name: &str, imatrix: &str, start: Instant) -> Value {
    json!({"schema":"hf2q.inkling2.c3.probe.v1", "c2":c2, "control":Target::ARITHMETIC,
        "imatrix_sha256":imatrix, "profile":name, "gates_sha256":profile::digest(GATES),
        "probe":PROBE, "vocabulary":VOCAB, "load_and_verify_ns":start.elapsed().as_nanos(),
        "device":d.metal_device().name(), "registry":d.registry_id(),
        "source_numeric":false, "qualified":false})
}

#[test]
#[ignore = "exclusive Metal, verified C2; freeze before generating ANY profile"]
fn c3_freeze() -> Result<()> {
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let dir = path("HF2Q_INKLING_C3_DIR")?;
    let source = path("HF2Q_INKLING_C2")?;
    let d = MlxDevice::new()?;
    let start = Instant::now();
    let worker = Worker::new(&d);
    let mut target = Target::load(&worker, &source, profile::CORPUS.len())?;
    let mut receipt = report(
        &d,
        target.identity(),
        "inkling2-source-preserved",
        "",
        start,
    );
    receipt["admission"] = json!(target.admission().context("missing control reservation")?);
    let sha = calibrate(&mut target, &dir.join("imatrix.json"))?;
    receipt["imatrix_sha256"] = json!(sha);
    // Retain the authenticated weights, discard every calibration history.
    target.reset()?;
    let logits = measure(&mut target, &mut receipt, &dir)?;
    receipt["observed"] = json!(target
        .admission()
        .unwrap()
        .observe(admission::Sample::read(&d)?)?);
    receipt["sensitivity"] = Value::Array(sensitivity(&logits)?);
    let bytes = serde_json::to_vec(&receipt)?;
    write(&dir.join("control.json"), &bytes)?;
    eprintln!(
        "imatrix_sha256={sha} control_sha256={}",
        profile::digest(&bytes)
    );
    Ok(())
}

#[test]
#[ignore = "exclusive Metal, frozen control and explicit owned .c3.gguf"]
fn c3_candidate() -> Result<()> {
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let dir = path("HF2Q_INKLING_C3_DIR")?;
    let profile = profile::Profile::parse(&env::var("HF2Q_INKLING_PROFILE")?)?;
    let name = profile.name();
    let sha = env::var("HF2Q_INKLING_OVERLAY_SHA256")?;
    let imatrix = env::var("HF2Q_INKLING_IMATRIX_SHA256")?;
    let control = read_bounded_regular_nofollow(&dir.join("control.json"), 1 << 20)?
        .context("missing control")?;
    let seal = profile::digest(&control);
    ensure!(
        seal == env::var("HF2Q_INKLING_CONTROL_SHA256")?,
        "changed C3 control"
    );
    let control: Value = serde_json::from_slice(&control)?;
    let d = MlxDevice::new()?;
    let start = Instant::now();
    let set = VerifiedSet::open(&path("HF2Q_INKLING_C2")?)?;
    ensure!(
        control["c2"] == set.identity
            && control["probe"] == json!(PROBE)
            && control["gates_sha256"] == profile::digest(GATES)
            && control["imatrix_sha256"] == imatrix
            && control["profile"] == "inkling2-source-preserved"
            && control["control"] == Target::ARITHMETIC
            && control["sensitivity"].is_array(),
        "unmatched C3 freeze"
    );
    let worker = Worker::new(&d);
    let mut target = ProfileTarget::bound(
        &worker,
        &set,
        profile::CORPUS.len(),
        name,
        &path("HF2Q_INKLING_OVERLAY")?,
        &sha,
        &imatrix,
    )?;
    let mut receipt = report(&d, &set.identity, name, &imatrix, start);
    receipt["admission"] = json!(target
        .0
        .admission()
        .context("missing profile reservation")?);
    receipt["overlay_sha256"] = Value::String(sha);
    receipt["control_sha256"] = Value::String(seal);
    let mut values = Vec::new();
    let bank = Rc::get_mut(&mut target.0.bank).context("shared profile audit bank")?;
    for layer in &mut bank.layers {
        for matrix in &mut layer.packed {
            values.push(value_error(&set, matrix)?);
            matrix.audit = Some(Default::default());
        }
    }
    set.validate()?;
    receipt["value_error"] = Value::Array(values);
    let out = dir.join(name);
    std::fs::create_dir(&out)?;
    measure(&mut target.0, &mut receipt, &out)?;
    receipt["observed"] = json!(target
        .0
        .admission()
        .unwrap()
        .observe(admission::Sample::read(&d)?)?);
    ensure!(
        receipt["same_input_scalar"].as_array().unwrap().len() == 48 * 4 + 4 * 8,
        "not all profile sites reached"
    );
    write(&out.join("probe.json"), &serde_json::to_vec(&receipt)?)
}

fn sensitivity(logits: &[f32]) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for x in logits.chunks_exact(VOCAB) {
        let rms = (x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / VOCAB as f64).sqrt();
        let mut order = [f32::NEG_INFINITY; 2];
        let mut saturation = [0usize; 4];
        let mut margins = [0usize; 5];
        for &v in x {
            if v > order[0] {
                order = [v, order[0]];
            } else if v > order[1] {
                order[1] = v;
            }
            saturation[[25., 29., 30.].partition_point(|&edge| edge <= v.abs())] += 1;
        }
        for &v in x {
            margins[[0.01, 0.1, 1., 10.].partition_point(|&edge| edge <= order[0] - v)] += 1;
        }
        let mut perturbations = Vec::new();
        for scale in [0., 0.005, 0.02, 0.05] {
            let mut error = Error::default();
            let mut peak = f64::NEG_INFINITY;
            let mut top1 = 0;
            let mut z = 0.;
            let mut other = 0.;
            let mut gap = 0.;
            for (i, &v) in x.iter().enumerate() {
                let a = f64::from(v);
                let b = if scale == 0. {
                    f64::from(bf(v))
                } else if i % 2 == 0 {
                    a - scale * rms
                } else {
                    a + scale * rms
                };
                error.add(a, b);
                if b > peak {
                    top1 = i;
                    peak = b;
                }
                z += a.exp();
                other += b.exp();
                gap += a.exp() * (a - b);
            }
            perturbations.push(json!({"bf16":scale == 0., "scale":scale, "top1":top1,
                "kl":(gap / z + (other / z).ln()).max(0.), "error":error.report()?}));
        }
        rows.push(
            json!({"abs_ge_25_29_30_bins":saturation, "gap_ge_001_01_1_10_bins":margins,
            "margin":order[0]-order[1], "perturbations":perturbations}),
        );
    }
    Ok(rows)
}

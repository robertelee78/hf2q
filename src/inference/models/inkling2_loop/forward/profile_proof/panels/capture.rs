//! Single-panel teacher forcing, never a serving or timing verdict. Use the
//! exact same S1 prompts, V1 patch rows and reference replies for every arm.
//! Rows before and after checkpoint restore stay addressable in the tape.
use super::*;
use crate::core::inkling_encoding::PATCH;
use crate::inference::models::inkling2_loop::vision::{Batch, Binding};
use std::collections::BTreeMap;

mod archive;
mod prefix;

const CONTROL: &str = "inkling2-source-preserved";

type Features = BTreeMap<String, Vec<f32>>;

// Finish the projector and retire its device before placing any text graph.
// Preserve actual features, not just the original PNG or expected answer.
fn project(cases: &[Case], model: &Path, c2: &str, out: &Path) -> Result<Features> {
    let mut features = Features::new();
    let mut tower = None;
    for case in cases {
        for (key, (_, image)) in case.keys.iter().zip(case.request.images()) {
            if features.contains_key(key) {
                continue;
            }
            let images = [image];
            let batch = Batch::admit(&images, 128, 2 << 30)?;
            if tower.is_none() {
                let Binding::Ready(t) = batch.bind(model, None)? else {
                    anyhow::bail!("no verified projector")
                };
                ensure!(t.identity() == c2, "different image generation");
                tower = Some(t);
            }
            let mut rows = tower.as_mut().unwrap().forward(&batch)?;
            let buffer = rows.pop().context("missing native image")?;
            let values = buffer.as_slice::<f32>()?;
            ensure!(
                rows.is_empty() && values.len() == 128 * WIDTH,
                "wrong projected extent"
            );
            write(
                &out.join(format!("{key}.f32le")),
                bytemuck::cast_slice(values),
            )?;
            features.insert(key.clone(), values.to_vec());
        }
    }
    Ok(features)
}

// Keep the final normalized states as well as a materialized tape. All C3
// profiles share the C2 head; a reader can regenerate every F32 logit and
// check the original byte digest even after archiving the large tape.
struct Tape {
    file: File,
    sha: Sha256,
}

impl Tape {
    fn create(path: &Path) -> Result<Self> {
        Ok(Self {
            file: File::create_new(path)?,
            sha: Sha256::new(),
        })
    }
    fn push(&mut self, row: &[f32]) -> Result<()> {
        let bytes = bytemuck::cast_slice(row);
        self.file.write_all(bytes)?;
        self.sha.update(bytes);
        Ok(())
    }
    fn finish(self, rows: usize, width: usize) -> Result<String> {
        self.file.sync_all()?;
        ensure!(
            self.file.metadata()?.len() == (rows * width * 4) as u64,
            "truncated panel tape"
        );
        Ok(hex::encode(self.sha.finalize()))
    }
}

fn capture_case(
    target: &mut Target<'_>,
    case: &mut Case,
    decoder: &GreedyControl,
    features: &Features,
    (logits, states): (&mut Tape, &mut Tape),
    shared: Option<&mut prefix::Shared>,
    offset: usize,
) -> Result<Value> {
    let prompt = &case.ids.prompt_ids;
    let reply = &case.ids.answer_ids;
    let prime = case.receipt["prime_tokens"]
        .as_u64()
        .context("missing cut")? as usize;
    ensure!(
        prime < prompt.len() && prompt.len() + reply.len() <= target.capacity,
        "invalid panel extent"
    );
    let mut soft = Vec::new();
    for (i, key) in case.keys.iter().enumerate() {
        let start = case.receipt["images"][i]["start"]
            .as_u64()
            .context("missing soft offset")? as usize;
        let matrix = features.get(key).context("missing V1 projection")?;
        soft.extend(
            matrix
                .chunks_exact(WIDTH)
                .enumerate()
                .map(|(j, x)| (start + j, x)),
        );
    }
    let mut soft = soft.into_iter().peekable();
    let mut greedy = Vec::with_capacity(prompt.len() + reply.len());
    let sharing = shared.is_some();
    let mut compute_ns = if let Some(prefix) = shared {
        prefix.begin(target, prompt, offset, logits, states, &mut greedy)?
    } else {
        target.reset()?;
        0
    };
    let start_at = greedy.len();
    let reused = if offset == 0 { 0 } else { start_at };
    let mut restored = None;
    let mut response = None;
    let budget = target
        .admission()
        .context("missing admission")?
        .plan
        .checkpoint_bytes()
        .try_into()?;
    for (pos, &id) in prompt.iter().chain(reply).enumerate().skip(start_at) {
        if prime != 0 && pos == prime {
            let prefix = target.prefix_key();
            let image = target.checkpoint(budget)?;
            target.reset()?;
            target.restore(prefix, &image)?;
            ensure!(
                target.position() == pos && target.prefix_key() == prefix,
                "wrong restored position"
            );
            restored = Some(hex::encode(prefix));
        }
        let start = Instant::now();
        let row = if id == PATCH {
            let (expected, values) = soft.next().context("unbound image placeholder")?;
            ensure!(pos == expected, "misplaced soft row");
            target.begin_image_row(values, true)?;
            let Poll::Ready(Some(row)) = target
                .run(&mut Trace::default(), usize::MAX, None, Target::head)?
                .result
            else {
                anyhow::bail!("incomplete image step")
            };
            row
        } else {
            target.token(id)?
        };
        compute_ns += u64::try_from(start.elapsed().as_nanos())?;
        ensure!(
            row.logits.len() == VOCAB && target.position() == pos + 1,
            "incomplete output"
        );
        logits.push(&row.logits)?;
        states.push(&row.captures[3])?;
        greedy.push(row.greedy());
        if pos + 1 == prompt.len() {
            // Fork at the last prompt logit. Do not show the decoder any
            // reference reply, or include its work in fixed-history timings.
            let prefix = target.prefix_key();
            let image = target.checkpoint(budget)?;
            let start = Instant::now();
            let mut result = case
                .request
                .decode(decoder, row.logits, |id| Ok(target.token(id)?.logits))?;
            result["elapsed_ns"] = json!(u64::try_from(start.elapsed().as_nanos())?);
            target.reset()?;
            target.restore(prefix, &image)?;
            ensure!(
                target.position() == prompt.len() && target.prefix_key() == prefix,
                "generated branch changed the teacher prefix"
            );
            result["prefix"] = json!(hex::encode(prefix));
            response = Some(result);
        }
    }
    ensure!(soft.next().is_none(), "unused image rows");
    let mut record = json!({"case":case.ids.row, "ids_sha256":case.receipt["ids_sha256"],
        "request_sha256":case.receipt["request_sha256"],"first_row":offset,"prompt":prompt.len(),
        "continuation":reply.len(),"restored_at":prime,"restored_key":restored,
        "committed":target.position(),"greedy":greedy,"graph_ns":compute_ns,
        "free_response":response.context("no prompt decision")?,
        "observation":target.observe()?, "process_peak_rss":peak_rss()?});
    if sharing {
        record["reused_text_rows"] = json!(reused);
    }
    Ok(record)
}

#[test]
#[ignore = "exclusive Metal; authenticated C3 input manifest, calibration and explicit arm"]
fn c3_panel_capture() -> Result<()> {
    capture_panel(Storage::Cold)
}

#[test]
#[ignore = "exclusive Metal; reuse one authenticated text history per C3 quality cell, not timing"]
fn c3_shared_text_capture() -> Result<()> {
    capture_panel(Storage::Shared)
}

#[test]
#[ignore = "exclusive Metal; C3 shared text with checked per-case head archives, not timing"]
fn c3_archive_text_capture() -> Result<()> {
    capture_panel(Storage::Archive)
}

enum Storage {
    Cold,
    Shared,
    Archive,
}

fn capture_panel(storage: Storage) -> Result<()> {
    let archive = matches!(storage, Storage::Archive);
    let share_text = !matches!(storage, Storage::Cold);
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let (manifest, mut cases, decoder) = read_panel()?;
    let panel = env::var("HF2Q_INKLING_CELL_PANEL")?;
    let capacity = env::var("HF2Q_INKLING_CONTEXT")?.parse::<usize>()?;
    cases.retain(|case| {
        case.receipt["panel"].as_str().unwrap_or("retrieval") == panel
            && case.receipt["context"] == capacity
    });
    ensure!(!cases.is_empty(), "empty panel/context");
    let out = path("HF2Q_INKLING_C3_DIR")?;
    let source = path("HF2Q_INKLING_C2")?;
    let raw = read_bounded_regular_nofollow(&path("HF2Q_INKLING_CONTROL")?, 1 << 20)?
        .context("missing control")?;
    let seal = digest(&raw);
    ensure!(
        env::var("HF2Q_INKLING_CONTROL_SHA256")? == seal,
        "changed calibration control"
    );
    let control: Value = serde_json::from_slice(&raw)?;
    ensure!(
        control["profile"] == CONTROL
            && control["gates_sha256"] == digest(GATES)
            && control["control"] == Target::ARITHMETIC
            && control["vocabulary"] == VOCAB
            && control["probe"] == json!(PROBE)
            && control["sensitivity"].is_array(),
        "unmatched calibration"
    );
    let c2 = control["c2"].as_str().context("no C2 identity")?;
    let imatrix = control["imatrix_sha256"]
        .as_str()
        .context("missing calibration identity")?;
    let name = env::var("HF2Q_INKLING_PROFILE")?;
    let arm = if name == CONTROL {
        None
    } else {
        ensure!(
            profile::Profile::parse(&name)?.name() == name,
            "require canonical profile name"
        );
        Some((
            path("HF2Q_INKLING_OVERLAY")?,
            env::var("HF2Q_INKLING_OVERLAY_SHA256")?,
        ))
    };
    std::fs::create_dir(&out)?;
    let features = project(&cases, &source, c2, &out)?;
    let projected: BTreeMap<_, _> = features
        .iter()
        .map(|(k, v)| (k, digest(bytemuck::cast_slice(v))))
        .collect();
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let start = Instant::now();
    let mut target = if let Some((overlay, sha)) = &arm {
        let set = VerifiedSet::open(&source)?;
        ensure!(set.identity == c2, "wrong source generation");
        ProfileTarget::bound(&worker, &set, capacity, &name, overlay, sha, imatrix)?.0
    } else {
        let target = Target::load(&worker, &source, capacity)?;
        ensure!(target.identity() == c2, "wrong control generation");
        target
    };
    let load_ns = start.elapsed().as_nanos();
    let mut logits = if archive {
        Tape {
            file: tempfile::tempfile_in(&out)?,
            sha: Sha256::new(),
        }
    } else {
        Tape::create(&out.join("logits.f32le"))?
    };
    let mut states = Tape::create(&out.join("head-input.f32le"))?;
    let mut shared = share_text
        .then(|| prefix::Shared::seed(&mut target, &cases, &out, &mut logits, &mut states))
        .transpose()?;
    let mut records = Vec::new();
    let mut rows = 0usize;
    for case in &mut cases {
        let mut record = capture_case(
            &mut target,
            case,
            &decoder,
            &features,
            (&mut logits, &mut states),
            shared.as_mut(),
            rows,
        )?;
        let count = target.position();
        if archive {
            archive::check(&mut target, &mut logits, &states, rows, count, &mut record)?;
        }
        rows += count;
        records.push(record);
        eprintln!(
            "{panel} {name} case={} cumulative_rows={rows}",
            case.ids.row
        );
    }
    // The archive scratch holds the last case; sha still covers all cases.
    let stored = if archive { target.position() } else { rows };
    let logits_sha = logits.finish(stored, VOCAB)?;
    let states_sha = states.finish(rows, WIDTH)?;
    let receipt = json!({"schema":"hf2q.adr070.c3.rows.v1", "panel":panel, "context":capacity,
        "manifest_sha256":manifest,"control_sha256":seal,"gates_sha256":digest(GATES),
        "c2":c2,"imatrix_sha256":imatrix,"profile":name,"target":target.identity(),
        "load_ns":load_ns,"admission":target.admission(),"projected":projected,
        "cases":records,"rows":rows,"vocabulary":VOCAB,"logits_sha256":logits_sha,
        "head_input_sha256":states_sha,"head_width":WIDTH,
        "teacher_forced":true,"qualified":false,"source_numeric":false});
    drop(target);
    let bytes = serde_json::to_vec(&receipt)?;
    write(&out.join("capture.json"), &bytes)?;
    eprintln!("capture_sha256={}", digest(&bytes));
    Ok(())
}

#[test]
#[ignore = "exclusive Metal; regenerate a C3 tape from a retained capture and the paired C2 head"]
fn c3_replay_head() -> Result<()> {
    replay(None)
}

#[test]
#[ignore = "exclusive Metal; replay one zero-based case from an authenticated C3 archive"]
fn c3_replay_case() -> Result<()> {
    replay(Some(env::var("HF2Q_INKLING_CASE_INDEX")?.parse()?))
}

fn replay(index: Option<usize>) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let dir = path("HF2Q_INKLING_C3_DIR")?;
    let raw = read_bounded_regular_nofollow(&dir.join("capture.json"), 8 << 20)?
        .context("missing capture")?;
    ensure!(
        digest(&raw) == env::var("HF2Q_INKLING_CAPTURE_SHA256")?,
        "wrong capture"
    );
    let capture: Value = serde_json::from_slice(&raw)?;
    ensure!(
        capture["schema"] == "hf2q.adr070.c3.rows.v1"
            && capture["head_width"] == WIDTH
            && capture["vocabulary"] == VOCAB
            && capture["gates_sha256"] == digest(GATES),
        "incompatible capture"
    );
    let mut input = File::open(dir.join("head-input.f32le"))?;
    let size = usize::try_from(input.metadata()?.len())?;
    ensure!(size % (WIDTH * 4) == 0, "partial state row");
    let rows = size / (WIDTH * 4);
    ensure!(
        rows > 0 && capture["rows"] == rows && rows.checked_mul(VOCAB * 4).is_some(),
        "wrong tape extent"
    );
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let mut target = Target::load(&worker, &path("HF2Q_INKLING_C2")?, 1)?;
    ensure!(capture["c2"] == target.identity(), "wrong head identity");
    let (first, rows, expected) = match index {
        Some(i) => archive::window(&capture, i, rows)?,
        None => (0, rows, &capture),
    };
    input.seek(SeekFrom::Start((first * WIDTH * 4) as u64))?;
    let output = path("HF2Q_INKLING_REPLAY")?;
    let mut logits = Tape::create(&output)?;
    let mut hash = Sha256::new();
    let mut state = vec![0f32; WIDTH];
    for _ in 0..rows {
        let bytes = bytemuck::cast_slice_mut(&mut state);
        input.read_exact(bytes)?;
        hash.update(bytes);
        let row = mlx_native::metal::objc::rc::autoreleasepool(|| target.project_head(&state))?;
        logits.push(&row)?;
    }
    ensure!(
        (index.is_some() || input.read(&mut [0])? == 0)
            && expected["head_input_sha256"] == hex::encode(hash.finalize()),
        "changed head inputs"
    );
    let sha = logits.finish(rows, VOCAB)?;
    ensure!(
        expected["logits_sha256"] == sha,
        "head replay changed logits"
    );
    eprintln!("rows={rows} logits_sha256={sha}");
    Ok(())
}

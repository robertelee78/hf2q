//! I1 converted graph differential. Generate independent GGUF controls with
//! scripts/adr070_glp.py --mode fixtures --out "$HF2Q_INKLING_GLP".
use super::*;
use crate::inference::glp::{discovery::read_inkling_glp, GlpVector};
use safetensors::SafeTensors;
use std::{collections::HashSet, fs, time::Duration};

fn field<'a>(t: &SafeTensors<'a>, pos: usize, logical: usize, name: &str) -> Result<&'a [f32]> {
    let v = VisitPlan::reference().0[logical];
    let key = format!(
        "target{pos}/visit{logical:02}.p{}.pass{}.slot{}/{name}",
        v.physical, v.pass, v.cache_slot
    );
    let view = t.tensor(&key)?;
    ensure!(
        view.dtype() == safetensors::Dtype::F32,
        "unexpected type at {key}"
    );
    Ok(bytemuck::cast_slice(view.data()))
}

const IDS: [u32; 5] = [1, 7, 13, 11, 3];

fn sites(case: &str) -> &'static [usize] {
    match case {
        "off" | "zero" => &[],
        "distinct" => &[5, 17, 21, 43, 47],
        "physical" | "expanded" => &[6, 18, 30],
        "restart" => &[5],
        "message" => &[17],
        "writer" | "writer-project" | "residual" | "subulp" => &[18],
        _ => panic!("missing differential for {case}"),
    }
}

fn differential(
    case: &str,
    control: &SafeTensors<'_>,
    actual: &SafeTensors<'_>,
    vector: &GlpVector,
    dose: f32,
) -> Result<()> {
    let visits = sites(case);
    let writer = !matches!(case, "residual" | "restart" | "message");
    let project = matches!(case, "residual" | "writer-project");
    let first = visits[0];
    for pos in 0..IDS.len() {
        for logical in 0..first {
            for name in ["live", "residual", "ffn", "output"] {
                ensure!(
                    field(actual, pos, logical, name)? == field(control, pos, logical, name)?,
                    "{case} changed {pos}/{logical}/{name} below hook"
                );
            }
        }
        for name in [
            "live",
            "attention_inputs",
            "residual",
            "mlp_input",
            "ffn",
            "history/2",
            "history/3",
        ] {
            ensure!(
                field(actual, pos, first, name)? == field(control, pos, first, name)?,
                "{case} modified producer {pos}/{name}"
            );
        }
        let baseline = if writer { "ffn" } else { "output" };
        ensure!(
            field(actual, pos, first, "glp_before")? == field(control, pos, first, baseline)?,
            "{case} wrong site"
        );
        if first >= 6 {
            for logical in [6, 18, 30] {
                ensure!(
                    field(actual, pos, logical, "live")? == field(control, pos, logical, "live")?,
                    "corrupted restart {pos}/{logical}"
                );
                if logical > 6 && logical <= first {
                    ensure!(
                        field(actual, pos, logical, "bank")?
                            == field(control, pos, logical, "bank")?,
                        "corrupted prior-pass messages"
                    );
                }
            }
        }
    }
    ensure!(
        actual
            .names()
            .iter()
            .filter(|k| k.ends_with("/glp_before"))
            .count()
            == IDS.len() * visits.len(),
        "{case} extra hook"
    );
    for pos in 0..IDS.len() {
        for &visit in visits {
            let key = if case == "physical" { 6 } else { visit as u32 };
            let direction = &vector.layers[&key];
            let get = |name: &str| field(actual, pos, visit, name);
            let before = get("glp_before")?;
            let after = get("glp_after")?;
            let residual = get("residual")?;
            let output = get("output")?;
            ensure!(
                (before == after) == (case == "subulp") && after.len() == WIDTH,
                "{case} missing change at {visit}"
            );
            let scale = if project {
                -dose
                    * before
                        .iter()
                        .zip(direction)
                        .map(|(x, d)| x * d)
                        .sum::<f32>()
                    / direction.iter().map(|d| d * d).sum::<f32>()
            } else {
                dose
            };
            for i in 0..WIDTH {
                let expected = bf(before[i] + scale * direction[i]);
                let folded = if writer {
                    bf(residual[i] + expected)
                } else {
                    expected
                };
                ensure!(
                    after[i].to_bits() == expected.to_bits()
                        && output[i].to_bits() == folded.to_bits(),
                    "{case} bad fold at {pos}/{visit}/{i}"
                );
            }
        }
    }
    if case == "subulp" {
        for name in control.names() {
            ensure!(
                control.tensor(name)?.data() == actual.tensor(name)?.data(),
                "unfused writer differs at {name}"
            );
        }
        return Ok(());
    }
    let live = |visit| field(actual, 0, visit, "live");
    let output = field(actual, 0, first, "output")?;
    if visits.contains(&17) {
        ensure!(
            live(18)? == live(6)?
                && &field(actual, 0, 18, "bank")?[WIDTH..] == field(actual, 0, 17, "output")?,
            "wrong pass handoff"
        );
    } else {
        ensure!(
            live(first + 1)? == output,
            "{case} consumer missed modified live stream"
        );
    }
    if visits.contains(&5) {
        ensure!(
            live(18)? == output && live(30)? == output,
            "restart applied intervention again or lost it"
        );
    }
    ensure!(
        actual.tensor("target0/logits")?.data() != control.tensor("target0/logits")?.data(),
        "{case} no downstream difference"
    );
    Ok(())
}

fn replay(
    lanes: &mut [Target<'_>],
    reference: &Row,
    state: [u8; 32],
    visits: &[usize],
) -> Result<()> {
    let split_at = visits.first().copied().unwrap_or(18) * 2 + 1;
    let [a, b] = lanes else { unreachable!() };
    let limit = Instant::now() + Duration::from_secs(60);
    let other = b.prefill(&[19, 23, 29])?;
    let other_state = fingerprint(b)?;
    a.reset()?;
    equal(reference, &a.prefill(&IDS)?);
    assert_eq!(fingerprint(a)?, state);
    // Displace four live raw-ring entries, including the last steered FFN,
    // then compare before replay can overwrite any incorrectly retained cell.
    a.begin_prefill(&[41, 43, 47, 53], true)?;
    assert!(a.resume_row(96, limit)?.result.is_pending());
    a.cancel_row()?;
    assert_eq!(fingerprint(a)?, state);
    let expected = [a.token(31)?, b.token(37)?];
    let committed = [fingerprint(a)?, fingerprint(b)?];
    a.reset()?;
    b.reset()?;
    b.prefill(&[19, 23])?;
    a.begin_prefill(&IDS, true)?;
    b.begin_row(29, true)?;
    for t in [&mut *a, &mut *b] {
        assert!(t.resume_row(split_at, limit)?.result.is_pending());
    }
    for (t, row, digest) in [(&mut *b, &other, other_state), (&mut *a, reference, state)] {
        let Poll::Ready(Some(actual)) = t.resume_row(97 - split_at, limit)?.result else {
            anyhow::bail!("mixed head missing")
        };
        equal(row, &actual);
        assert_eq!(fingerprint(t)?, digest);
    }
    // Exercise paired tile, then packed joined and split FFNs with distinct histories.
    a.reset()?;
    a.begin_prefill(&IDS, true)?;
    let Poll::Ready(Some(row)) = a.resume_row(97, limit)?.result else {
        anyhow::bail!("tile head missing")
    };
    equal(reference, &row);
    assert_eq!(fingerprint(a)?, state);
    for split in [false, true] {
        a.begin_row(31, true)?;
        b.begin_row(37, true)?;
        let mut pair = [&mut *a, &mut *b];
        if split {
            let partial = joint::resume(&mut pair, split_at, None)?;
            assert!(partial.rows.is_pending());
            assert_eq!(partial.width.attention, partial.width.experts + 1);
            assert_eq!(joint::stage(pair[0]), split_at);
        }
        let Poll::Ready(rows) = joint::resume(&mut pair, 97, None)?.rows else {
            anyhow::bail!("joint head missing")
        };
        for (i, t) in pair.iter_mut().enumerate() {
            equal(&rows[i], &expected[i]);
            assert_eq!(fingerprint(t)?, committed[i]);
            t.trim(t.position() - 1)?;
        }
    }
    Ok(())
}

fn capture_passes(t: &mut Target<'_>, tape: &SafeTensors<'_>) -> Result<()> {
    use crate::inference::glp::GlpHookPoint::*;
    let mut log = File::create_new(root()?.join("capture.jsonl"))?;
    let plan = VisitPlan::reference().0;
    t.reset()?;
    let origin = t.prefix_key();
    for (pos, logical) in [(0, 0), (1, 5), (4, 6), (4, 18), (4, 30), (4, 47)] {
        let v = plan[logical];
        let pass = plan[..logical]
            .iter()
            .filter(|s| s.physical == v.physical)
            .count();
        for (site, name) in [
            (FfnOutPreResidual, "ffn"),
            (ResidualStreamPostLayer, "output"),
        ] {
            let values = t.capture_visit(&IDS[..=pos], logical, site)?;
            let bytes: &[u8] = bytemuck::cast_slice(&values);
            ensure!(
                bytes == bytemuck::cast_slice::<f32, u8>(field(tape, pos, logical, name)?),
                "capture mismatch {pos}/{logical}/{name}"
            );
            ensure!(
                t.position() == 0 && t.prefix_key() == origin,
                "capture leaked history"
            );
            writeln!(
                log,
                "{}",
                json!({"position":pos, "logical":logical, "physical":v.physical, "pass":pass, "site":site.as_str(), "sha256":hex::encode(Sha256::digest(bytes))})
            )?;
        }
    }
    assert!(t
        .capture_visit(&IDS, plan.len(), FfnOutPreResidual)
        .is_err());
    assert!(t.capture_visit(&IDS, 0, AttnOutPreResidual).is_err());
    assert!(t.capture_visit(&[], 0, ResidualStreamPostLayer).is_err());
    Ok(())
}
#[test]
#[ignore = "exclusive Metal; authenticated C2, fresh HF2Q_INKLING_GRAPH and HF2Q_INKLING_GLP fixtures"]
fn converted_glp() -> Result<()> {
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let path = PathBuf::from(std::env::var("HF2Q_INKLING_C2")?);
    let fixtures = PathBuf::from(std::env::var("HF2Q_INKLING_GLP")?);
    let mut log = File::create_new(root()?.join("glp.jsonl"))?;
    let mut keys = HashSet::new();
    let mut clean = None;
    // Reserve one complete steering-enabled placement. A retained checkpoint
    // owns this grant too. Rebuild the lanes, not a second 40 GiB bank, for
    // each control. The HTTP witness independently exercises real reloads.
    let initial = read_inkling_glp(&fs::read(fixtures.join("writer.gguf"))?, None)?;
    let (placed, _tower) = Target::load_serving(&worker, &path, 16, 2, 2, |_| Ok(Some(initial)))?;
    let pool = Rc::clone(&placed[0].state.pool);
    let mut bank = Rc::clone(&placed[0].bank);
    drop(placed);
    for case in [
        "off",
        "zero",
        "writer",
        "writer-project",
        "subulp",
        "distinct",
        "residual",
        "restart",
        "message",
        "physical",
        "expanded",
    ] {
        let file = if matches!(case, "zero" | "subulp") {
            "writer"
        } else {
            case
        };
        let dose = match case {
            "zero" => 0.0,
            "subulp" => f32::from_bits(1),
            "distinct" | "writer-project" => 0.37,
            _ => 1.0,
        };
        let glp = (case != "off")
            .then(|| read_inkling_glp(&fs::read(fixtures.join(format!("{file}.gguf")))?, Some(dose)))
            .transpose()?;
        Rc::get_mut(&mut bank)
            .context("previous GLP lanes still active")?
            .glp = glp.map(steering::Plan::new).transpose()?;
        let lane = || Target::new(&worker, Rc::clone(&bank), Rc::clone(&pool), 16, VOCAB);
        let mut lanes = [lane()?, lane()?];
        let t = &mut lanes[0];
        let origin = t.prefix_key();
        ensure!(keys.insert(origin), "{case} cache key collision");
        let mut trace = Trace {
            tape: Some(proof::Tape::default()),
            ..Trace::default()
        };
        let (&last, prefix) = IDS.split_last().unwrap();
        for &id in prefix {
            t.advance(id, &mut trace)?;
        }
        let row = t.advance(last, &mut trace)?;
        let state = fingerprint(t)?;
        let capture = root()?.join(format!("{case}.safetensors"));
        trace.tape.unwrap().write(&capture)?;
        let raw = fs::read(&capture)?;
        let actual = SafeTensors::deserialize(&raw)?;
        if case == "off" {
            clean = Some((t.prefix_key(), t.checkpoint(usize::MAX)?));
        } else {
            let (prefix, image) = clean.as_ref().unwrap();
            assert_eq!(
                t.restore(*prefix, image).unwrap_err().to_string(),
                "incompatible Inkling checkpoint"
            );
            let bytes = fs::read(root()?.join("off.safetensors"))?;
            let control = SafeTensors::deserialize(&bytes)?;
            if case != "zero" {
                let vector = t.bank.glp.as_ref().unwrap().envelope.vector();
                differential(case, &control, &actual, vector, dose)?;
            } else {
                assert!(image.data[..] == t.checkpoint(usize::MAX)?.data[..]);
            }
            if matches!(case, "zero" | "expanded") {
                let compare = if case == "zero" {
                    bytes
                } else {
                    fs::read(root()?.join("physical.safetensors"))?
                };
                let expected = SafeTensors::deserialize(&compare)?;
                ensure!(
                    actual.len() == expected.len(),
                    "{case} unexpected site count"
                );
                for name in expected.names() {
                    ensure!(
                        actual.tensor(name)?.data() == expected.tensor(name)?.data(),
                        "{case} mismatch: {name}"
                    );
                }
            }
        }
        replay(&mut lanes, &row, state, sites(case))?;
        if case == "off" {
            capture_passes(&mut lanes[0], &actual)?;
        }
        writeln!(
            log,
            "{}",
            json!({"case":case,"tokens":IDS,"top1":row.greedy(),"origin":hex::encode(origin),"checkpoint":hex::encode(state),"tape":format!("{case}.safetensors"),"tape_sha256":hex::encode(Sha256::digest(&raw)),"model":lanes[0].identity(),"arithmetic":Target::ARITHMETIC,"qualified":false,"sites":sites(case),"alpha":dose,"split_after":2*sites(case).first().copied().unwrap_or(18)+1})
        )?;
    }
    Ok(())
}

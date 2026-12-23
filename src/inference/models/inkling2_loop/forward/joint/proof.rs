//! G5 consumer: one authenticated placement, cold serial controls, then the
//! same lane owners under different verifier schedules. Not a speed gate.
use super::super::{Row, Target, Worker, TAPS, VOCAB, WIDTH};
use super::{verify, Block, Control, End};
use crate::arch::entries::inkling2_loop::REVISION;
use crate::core::sha256::compute_file_sha256;
use anyhow::{bail, ensure, Context, Result};
use mlx_native::MlxDevice;
use safetensors::{tensor::serialize, tensor::TensorView, Dtype};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::Write,
    path::PathBuf,
    rc::Rc,
};

const C2: &str = "c27d3565c273897c0e0a8c38840da45ee95d2ab0c18a0b79865dbe5c33d4e5d2";
const FAILURE: &str = "joint witness decision failure";
// The longer prefixes already have live conv cells in their prior undo.
const HISTORY: [&[u32]; 4] = [
    &[1, 7],
    &[11, 13, 17],
    &[19, 23, 29, 31, 37],
    &[41, 43, 47, 53, 59, 61],
];
const INPUT: [[u32; 4]; 4] = [
    [67, 71, 73, 79],
    [83, 89, 97, 101],
    [103, 107, 109, 113],
    [127, 131, 137, 139],
];

struct Evidence {
    root: PathBuf,
    log: File,
}

impl Evidence {
    fn record(&mut self, event: Value) -> Result<()> {
        writeln!(self.log, "{event}")?;
        Ok(())
    }

    fn row(
        &mut self,
        case: &str,
        owner: usize,
        position: usize,
        token: u32,
        row: &Row,
    ) -> Result<()> {
        let mut views = Vec::with_capacity(5);
        for (name, values) in std::iter::once(("logits".to_owned(), &row.logits)).chain(
            TAPS.into_iter()
                .map(|tap| format!("tap{tap}"))
                .zip(&row.captures),
        ) {
            let size = if views.is_empty() { VOCAB } else { WIDTH };
            ensure!(
                values.len() == size && values.iter().all(|x| x.is_finite()),
                "{case} owner {owner} position {position}: invalid {name}"
            );
            let view = TensorView::new(Dtype::F32, vec![size], bytemuck::cast_slice(values))?;
            views.push((name, view));
        }
        let bytes = serialize(views, None)?;
        let file = format!("{case}-{owner}-{position}.safetensors");
        File::create_new(self.root.join(&file))?.write_all(&bytes)?;
        self.record(json!({
            "stage":"row", "case":case, "owner":owner, "position":position, "token":token,
            "greedy":row.greedy(), "file":file, "sha256":hex::encode(Sha256::digest(&bytes)),
        }))
    }
}

fn equal(actual: &Row, serial: &Row) -> Result<()> {
    ensure!(actual.greedy() == serial.greedy(), "greedy mismatch");
    for (i, (a, b)) in std::iter::once((&actual.logits, &serial.logits))
        .chain(actual.captures.iter().zip(&serial.captures))
        .enumerate()
    {
        ensure!(
            bytemuck::cast_slice::<f32, u8>(a) == bytemuck::cast_slice::<f32, u8>(b),
            "bit mismatch in logits/tap tensor {i}"
        );
    }
    Ok(())
}

// checkpoint checks all 48 visit owners and cursors and hashes the live KV
// and conv planes. The one-step undo is tested separately by consuming it.
fn state(t: &Target<'_>) -> Result<Value> {
    Ok(json!({
        "cursor":t.position(), "prefix_sha256":hex::encode(t.prefix_key()),
        "checkpoint_sha256":hex::encode(t.checkpoint(usize::MAX)?.digest()),
    }))
}

struct Serial {
    before_last: Value,
    // Index zero is the last history token. Index k is the state and decision
    // after independently running exactly k candidate inputs on that history.
    points: Vec<(Value, Row)>,
}

fn serial(out: &mut Evidence, owner: usize, t: &mut Target<'_>) -> Result<Serial> {
    let (last, prefix) = HISTORY[owner].split_last().unwrap();
    t.prefill(prefix)?;
    let before_last = state(t)?;
    let mut points: Vec<(Value, Row)> = Vec::with_capacity(1 + INPUT[owner].len());
    for &token in std::iter::once(last).chain(&INPUT[owner]) {
        let position = t.position();
        let row = t.token(token)?;
        out.row("serial", owner, position, token, &row)?;
        let after = state(t)?;
        out.record(
            json!({"stage":"control", "owner":owner, "position":position,
            "before":points.last().map_or(&before_last, |p| &p.0), "after":after}),
        )?;
        points.push((after, row));
    }
    t.reset()?;
    let replay = t.prefill(HISTORY[owner])?;
    equal(&replay, &points[0].1)?;
    assert_eq!(state(t)?, points[0].0);
    Ok(Serial {
        before_last,
        points,
    })
}

#[derive(Clone, Copy, Debug)]
enum Script {
    Empty,
    Padding,
    Reject(usize),
    Stop(usize),
    Length(usize),
    Cancel(usize),
    Fail(usize),
    Full,
}

impl Script {
    fn inputs(self, owner: usize) -> &'static [u32] {
        match self {
            Self::Empty => &[],
            Self::Padding => &[7, VOCAB as u32],
            _ => &INPUT[owner],
        }
    }

    // Counts include the final callback, even if it refuses that input.
    fn calls(self) -> usize {
        match self {
            Self::Empty | Self::Padding => 0,
            Self::Reject(n) | Self::Stop(n) | Self::Length(n) | Self::Cancel(n) | Self::Fail(n) => {
                n
            }
            Self::Full => 4,
        }
    }

    fn decide(self, offset: usize) -> Result<Control> {
        assert!(offset < self.calls());
        if offset + 1 < self.calls() {
            return Ok(Control::More);
        }
        Ok(match self {
            Self::Reject(_) => Control::Reject,
            Self::Stop(_) => Control::Stop,
            Self::Length(_) => Control::Length,
            Self::Cancel(_) => Control::Cancel,
            Self::Fail(_) => bail!(FAILURE),
            Self::Full => Control::More,
            Self::Empty | Self::Padding => unreachable!(),
        })
    }

    fn check(self, end: &End) -> usize {
        match (self, end) {
            (Self::Empty, End::Full) | (Self::Cancel(_), End::Cancelled) => 0,
            (Self::Padding, End::Fault(s)) if !s.is_empty() => 0,
            (Self::Fail(_), End::Fault(s)) if s.contains(FAILURE) => 0,
            (Self::Reject(n), End::Mismatch) => n - 1,
            (Self::Stop(n), End::Stop) | (Self::Length(n), End::Length) => n,
            (Self::Full, End::Full) => 4,
            _ => panic!("{self:?} ended with {end:?}"),
        }
    }
}

fn exercise<const N: usize>(
    out: &mut Evidence,
    lanes: &mut [Target<'_>],
    controls: &[Serial],
    case: &str,
    plan: [(usize, Script); N],
) -> Result<()> {
    let owners = plan.map(|(owner, _)| owner);
    let before = lanes.iter().map(state).collect::<Result<Vec<_>>>()?;
    for (owner, actual) in before.iter().enumerate() {
        assert_eq!(actual, &controls[owner].points[0].0);
    }
    let mut blocks = lanes
        .get_disjoint_mut(owners)?
        .into_iter()
        .zip(plan)
        .map(|(target, (owner, script))| Block {
            target,
            tokens: script.inputs(owner),
        })
        .collect::<Vec<_>>();
    let mut seen = [0; N];
    let mut waves = Vec::new();
    let verdicts = verify(
        &mut blocks,
        |lane, offset, row| {
            let (owner, script) = plan[lane];
            assert_eq!(offset, seen[lane]);
            seen[lane] += 1;
            out.row(
                case,
                owner,
                HISTORY[owner].len() + offset,
                INPUT[owner][offset],
                row,
            )?;
            equal(row, &controls[owner].points[offset + 1].1)?;
            script.decide(offset)
        },
        |active, width| {
            let offset = waves.len();
            let expected: Vec<_> = (0..N).filter(|&i| plan[i].1.calls() > offset).collect();
            assert_eq!(active, expected);
            assert_eq!(
                (width.rows, width.attention, width.experts, width.head_rows),
                (active.len(), 48, 48, active.len())
            );
            let physical: Vec<_> = active.iter().map(|&i| owners[i]).collect();
            waves.push(json!({"stage":"wave", "case":case, "offset":offset,
                "lanes":active, "owners":physical, "width":width}));
        },
    )?;
    assert_eq!(verdicts.len(), N);
    assert_eq!(seen, plan.map(|(_, script)| script.calls()));
    assert_eq!(waves.len(), *seen.iter().max().unwrap());
    for wave in waves {
        out.record(wave)?;
    }
    // Observe the entire cohort before any trim or replay can change it.
    let after = lanes.iter().map(state).collect::<Result<Vec<_>>>()?;
    for owner in 0..lanes.len() {
        if !owners.contains(&owner) {
            assert_eq!(before[owner], after[owner]);
        }
    }
    for (lane, (owner, script)) in plan.into_iter().enumerate() {
        let verdict = &verdicts[lane];
        out.record(
            json!({"stage":"verdict", "case":case, "lane":lane, "owner":owner,
            "script":format!("{script:?}"), "inputs":script.inputs(owner), "callbacks":seen[lane],
            "before":before[owner], "after":after[owner], "verdict":verdict}),
        )?;
        let kept = script.check(&verdict.end);
        assert_eq!(verdict.retained, kept);
        let control = &controls[owner];
        assert_eq!(after[owner], control.points[kept].0);
        let t = &mut lanes[owner];
        let position = t.position() - 1;
        t.trim(position)?;
        let trimmed = state(t)?;
        let (predecessor, token) = if kept == 0 {
            (&control.before_last, *HISTORY[owner].last().unwrap())
        } else {
            (&control.points[kept - 1].0, INPUT[owner][kept - 1])
        };
        assert_eq!(&trimmed, predecessor);
        let row = t.token(token)?;
        out.row(&format!("{case}-replay"), owner, position, token, &row)?;
        equal(&row, &control.points[kept].1)?;
        let replayed = state(t)?;
        assert_eq!(replayed, after[owner]);
        out.record(json!({"stage":"trim", "case":case, "owner":owner,
            "trimmed":trimmed, "replayed":replayed}))?;
    }
    Ok(())
}

#[test]
#[ignore = "exclusive Metal worker, authenticated H C2 and fresh HF2Q_INKLING_JOINT"]
fn converted_joint() -> Result<()> {
    use Script::*;
    let path = PathBuf::from(env::var("HF2Q_INKLING_C2")?);
    let root = PathBuf::from(env::var("HF2Q_INKLING_JOINT")?);
    if !root.exists() {
        fs::create_dir(&root)?;
    }
    ensure!(
        root.read_dir()?.next().is_none(),
        "expected fresh joint output directory"
    );
    let log = File::create_new(root.join("joint.jsonl"))?;
    let mut out = Evidence { root, log };
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let worker = Worker::new(&device);
    let ledger = crate::serve::resident_memory::process();
    ensure!(ledger.total() == 0, "run the joint witness alone");
    let mut lanes = Target::load_lanes(&worker, &path, 12, 4)?;
    let first = &lanes[0];
    ensure!(
        first.identity() == C2,
        "expected accepted H C2 text identity"
    );
    let report = first.admission().context("missing placement report")?;
    assert!(!report.plan.bundled && first.bank.draft.is_none());
    assert!(lanes.iter().all(|t| Rc::ptr_eq(&first.bank, &t.bank)));
    assert_eq!(ledger.total(), report.plan.charge);
    let binary = env::current_exe()?;
    out.record(json!({
        "stage":"placement", "schema":"hf2q.adr070.g5.joint.v1", "qualified":false,
        "source_numeric":false, "revision":REVISION, "identity":first.identity(),
        "arithmetic":Target::ARITHMETIC, "admission":report, "observed":first.observe()?,
        "ledger":ledger.total(), "device":device.metal_device().name(),
        "binary":binary, "binary_sha256":compute_file_sha256(&binary)?,
        "history":HISTORY, "inputs":INPUT, "taps":TAPS, "valid":VOCAB, "width":WIDTH,
    }))?;
    let controls = lanes
        .iter_mut()
        .enumerate()
        .map(|(owner, t)| serial(&mut out, owner, t))
        .collect::<Result<Vec<_>>>()?;
    exercise(
        &mut out,
        &mut lanes,
        &controls,
        "compact",
        [(0, Full), (1, Reject(1)), (2, Cancel(2)), (3, Fail(3))],
    )?;
    // Only owner 0 advanced. Rebuild its short history, preserving the other
    // three owners and their undo records across all subsequent calls.
    lanes[0].reset()?;
    lanes[0].prefill(HISTORY[0])?;
    exercise(&mut out, &mut lanes, &controls, "solo", [(0, Reject(1))])?;
    exercise(
        &mut out,
        &mut lanes,
        &controls,
        "pair",
        [(2, Reject(1)), (0, Reject(1))],
    )?;
    exercise(
        &mut out,
        &mut lanes,
        &controls,
        "triple",
        [(1, Reject(1)), (3, Reject(1)), (0, Reject(1))],
    )?;
    exercise(
        &mut out,
        &mut lanes,
        &controls,
        "padded",
        [(3, Empty), (0, Reject(1)), (2, Padding), (1, Reject(1))],
    )?;
    exercise(
        &mut out,
        &mut lanes,
        &controls,
        "reordered",
        [(3, Reject(2)), (0, Stop(2)), (2, Full), (1, Length(3))],
    )?;
    // Lane 0 has exactly eight positions free; lane 1 cannot admit eight.
    // Exhaust the maximum journal and discard the entire block. Neither
    // preflight failure nor the last callback may damage earlier history.
    let before = lanes.iter().map(state).collect::<Result<Vec<_>>>()?;
    let [a, b] = lanes.get_disjoint_mut([0, 1])?;
    assert!(verify(
        &mut [Block {
            target: a,
            tokens: &[11; 9]
        }],
        |_, _, _| unreachable!(),
        |_, _| unreachable!()
    )
    .is_err());
    let mut last = 0;
    let results = verify(
        &mut [
            Block {
                target: a,
                tokens: &[11; 8],
            },
            Block {
                target: b,
                tokens: &[7; 8],
            },
        ],
        |lane, offset, _| {
            assert_eq!(lane, 0);
            last += 1;
            Ok(if offset == 7 {
                Control::Cancel
            } else {
                Control::More
            })
        },
        |active, width| {
            assert_eq!(active, &[0]);
            assert_eq!(width.head_rows, 1);
        },
    )?;
    assert_eq!(last, 8);
    assert_eq!(results[0].end, End::Cancelled);
    assert!(matches!(results[1].end, End::Fault(_)));
    assert!(results.iter().all(|v| v.retained == 0));
    // An occupied sibling cannot be taken over. Abandon only the row this
    // operation began; the caller must still own the other pending journal.
    b.begin_row(11, true)?;
    assert!(verify(
        &mut [
            Block {
                target: a,
                tokens: &[11]
            },
            Block {
                target: b,
                tokens: &[7]
            }
        ],
        |_, _, _| unreachable!(),
        |_, _| unreachable!()
    )
    .is_err());
    b.cancel_row()?;
    let after = lanes.iter().map(state).collect::<Result<Vec<_>>>()?;
    assert_eq!(after, before);
    out.record(
        json!({"stage":"limits","callbacks":last,"verdicts":results,"before":before,"after":after}),
    )?;
    out.record(json!({"stage":"observed", "observed":lanes[0].observe()?}))?;
    drop(lanes);
    ensure!(
        crate::inference::device_settle::take_thread_unsettled().is_none(),
        "unsettled joint queue"
    );
    assert_eq!(ledger.total(), 0);
    out.record(json!({"stage":"released", "ledger":ledger.total()}))
}

// Checks what the GLP steering kernels wrote at the site against the formula
// the file declares, recomputed here in double precision. Developer tool, not
// product code: it reads the capture that `qwen4_glp_site_capture.diff` adds
// to the Qwen4 graph. See docs/research/qwen4-glp-dose-and-site-2026-12-24.md.
//
// Build: rustc -O scripts/glp_site_check.rs -o /tmp/glp_site_check
//   glp_site_check FILE.site...        formula check, 0.9 x dose control, routes,
//                                      windows that steer nothing, draft block
//   glp_site_check pair A.site B.site  the same steering rows, bit for bit
//
// W is the width the capture was taken at: 2048 for a file over the mean of
// the four streams, 8192 for one over the streams joined.
use std::collections::BTreeMap;
use std::convert::TryInto;
use std::{env, fs};

const W: usize = 2048;

struct Call {
    /// How many calls with this layer and hook came before it: the serving
    /// worker's three warm-up windows are 0, 1 and 2.
    nth: usize,
    layer: u32,
    hook: u32,
    rows: u32,
    streams: usize,
    rank: usize,
    relu: bool,
    phase: u32,
    window: u32,
    dose: Vec<f32>,
    bias: Vec<f32>,
    probes: Vec<f32>,
    dirs: Vec<f32>,
    spans: Vec<[u32; 4]>,
    take: Vec<u32>,
    before: Vec<f32>,
    after: Vec<f32>,
}

struct Capture {
    calls: Vec<Call>,
    absent: Vec<[u32; 7]>,
    draft: Vec<[u32; 4]>,
}

fn u(b: &[u8], p: &mut usize) -> u32 {
    *p += 4;
    u32::from_le_bytes(b[*p - 4..*p].try_into().unwrap())
}

fn fs_(b: &[u8], p: &mut usize, n: usize) -> Vec<f32> {
    let v = b[*p..*p + 4 * n]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    *p += 4 * n;
    v
}

fn read(f: &str) -> Capture {
    let b = fs::read(f).unwrap();
    let mut p = 0;
    let mut c = Capture { calls: vec![], absent: vec![], draft: vec![] };
    while p < b.len() {
        match u(&b, &mut p) {
            0x51 => {
                let (layer, hook, rows) = (u(&b, &mut p), u(&b, &mut p), u(&b, &mut p));
                let (streams, rank) = (u(&b, &mut p) as usize, u(&b, &mut p) as usize);
                let relu = u(&b, &mut p) != 0;
                let (phase, window) = (u(&b, &mut p), u(&b, &mut p));
                let (nspans, nsamp) = (u(&b, &mut p) as usize, u(&b, &mut p) as usize);
                let dose = fs_(&b, &mut p, rank);
                let bias = fs_(&b, &mut p, rank);
                let probes = fs_(&b, &mut p, rank * W);
                let dirs = fs_(&b, &mut p, rank * W);
                let spans = (0..nspans)
                    .map(|_| [u(&b, &mut p), u(&b, &mut p), u(&b, &mut p), u(&b, &mut p)])
                    .collect();
                let take = (0..nsamp).map(|_| u(&b, &mut p)).collect();
                let n = nsamp * streams * W;
                let before = fs_(&b, &mut p, n);
                let after = fs_(&b, &mut p, n);
                c.calls.push(Call {
                    nth: 0, layer, hook, rows, streams, rank, relu, phase, window,
                    dose, bias, probes, dirs, spans, take, before, after,
                });
            }
            0xA0 => {
                let mut r = [0xA0u32; 7];
                for x in r.iter_mut().skip(1) {
                    *x = u(&b, &mut p);
                }
                c.absent.push(r);
            }
            0xD0 => {
                let mut r = [0xD0u32; 4];
                for x in r.iter_mut().skip(1) {
                    *x = u(&b, &mut p);
                }
                c.draft.push(r);
            }
            k => panic!("unknown record at {}", p - 4 + (k as usize) * 0),
        }
    }
    let mut seen: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for call in c.calls.iter_mut() {
        let n = seen.entry((call.layer, call.hook)).or_default();
        call.nth = *n;
        *n += 1;
    }
    c
}

fn half_ulp(x: f64) -> f64 {
    let e = if x == 0.0 { -126 } else { (x.abs().log2().floor() as i32).max(-126) };
    2f64.powi(e - 24)
}

/// values, equal to the rounded formula, outside the f32 rounding bound,
/// largest change made by steering
fn check(c: &Capture, factor: f64, warm: bool) -> (u64, u64, u64, f64) {
    let eps = 2f64.powi(-24);
    let (mut n, mut same, mut bad, mut moved) = (0u64, 0u64, 0u64, 0f64);
    for call in c.calls.iter().filter(|x| (x.nth < 3) == warm) {
        for (i, _) in call.take.iter().enumerate() {
            let at = i * call.streams * W;
            let row_in = &call.before[at..at + call.streams * W];
            let row_out = &call.after[at..at + call.streams * W];
            // the kernel's mean over the streams of this row
            let mean: Vec<f64> = (0..W)
                .map(|col| {
                    (0..call.streams)
                        .map(|s| f64::from(row_in[s * W + col]))
                        .sum::<f64>()
                        / call.streams as f64
                })
                .collect();
            let mut coeff = vec![0f64; call.rank];
            let mut slack_c = vec![0f64; call.rank];
            for j in 0..call.rank {
                let dose = f64::from(call.dose[j]) * factor;
                if dose == 0.0 {
                    continue;
                }
                let (mut dot, mut mag) = (0f64, 0f64);
                for col in 0..W {
                    let t = mean[col] * f64::from(call.probes[j * W + col]);
                    dot += t;
                    mag += t.abs();
                }
                let mut z = dot - f64::from(call.bias[j]);
                if call.relu {
                    z = z.max(0.0);
                }
                coeff[j] = dose * z;
                // f32 accumulation of the dot in 256 lanes plus a tree sum
                slack_c[j] = dose * mag * eps * 32.0;
            }
            for col in 0..W {
                let mut update = 0f64;
                let mut slack = 0f64;
                for j in 0..call.rank {
                    let d = f64::from(call.dirs[j * W + col]);
                    update += coeff[j] * d;
                    slack += slack_c[j] * d.abs();
                }
                for s in 0..call.streams {
                    let x = f64::from(row_in[s * W + col]);
                    let got = f64::from(row_out[s * W + col]);
                    let want = x - update;
                    n += 1;
                    same += u64::from((want as f32) == row_out[s * W + col]);
                    let bound = half_ulp(want).max(half_ulp(got))
                        + slack
                        + 4.0 * eps * (want.abs() + update.abs());
                    bad += u64::from((got - want).abs() > bound);
                    moved = moved.max((got - x).abs());
                }
            }
        }
    }
    (n, same, bad, moved)
}

/// prompt tile, single step, or a joint window of several lanes
fn routes(c: &Capture) -> String {
    let mut m: BTreeMap<String, usize> = BTreeMap::new();
    for call in c.calls.iter().filter(|x| x.nth >= 3) {
        let writers = call.spans.len();
        let kind = if call.phase > 0 {
            "draft-block window".to_string()
        } else if call.window == 1 && writers == 1 {
            "single step".into()
        } else if writers == 1 && call.spans[0][3] == 0 {
            "prompt tile".into()
        } else if writers == 1 {
            format!("continued prompt or guesses, {} rows", call.window)
        } else {
            format!("{writers} lanes together, {} rows", call.window)
        };
        *m.entry(kind).or_default() += 1;
    }
    format!("{m:?}")
}

fn main() {
    let a: Vec<String> = env::args().collect();
    let mut fault = false;
    if a[1] == "pair" {
        let (x, y) = (read(&a[2]), read(&a[3]));
        // Only the prompt tiles are a like-for-like pair: same prompt, same
        // rows, read before anything is written. They are matched per layer in
        // the order they occur.
        let tile = |c: &&Call| c.nth >= 3 && c.window > 1 && c.phase == 0 && c.spans.len() == 1 && c.spans[0][3] == 0;
        let key = |c: &Call| (c.layer, c.hook, c.window, c.take.clone());
        let mut map: BTreeMap<_, &Call> = BTreeMap::new();
        for call in y.calls.iter().filter(tile) {
            map.insert(key(call), call);
        }
        let (mut common, mut di, mut dout, mut only) = (0u64, 0u64, 0u64, 0u64);
        let mut largest = 0f64;
        for call in x.calls.iter().filter(tile) {
            match map.get(&key(call)) {
                None => only += 1,
                Some(q) => {
                    common += call.before.len() as u64;
                    di += call.before.iter().zip(&q.before).filter(|(a, b)| a != b).count() as u64;
                    dout += call.after.iter().zip(&q.after).filter(|(a, b)| a != b).count() as u64;
                    for (p, r) in call.after.iter().zip(&q.after) {
                        largest = largest.max(f64::from(*p - *r).abs());
                    }
                }
            }
        }
        fault |= di > 0 || dout > 0 || common == 0;
        println!(
            "{} | prompt tiles compared, values {common}, inputs differ {di}, outputs differ {dout}, tiles only in A {only}, largest output difference {largest}",
            if fault { "DIFFERENT" } else { "EQUAL" }
        );
        std::process::exit(i32::from(fault));
    }
    for f in &a[1..] {
        let c = read(f);
        let (n, same, bad, moved) = check(&c, 1.0, false);
        let wrong = check(&c, 0.9, false).2;
        let (wn, wsame, wbad, _) = check(&c, 1.0, true);
        let layers: Vec<u32> = {
            let mut v: Vec<u32> = c.calls.iter().map(|x| x.layer).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let hooks: Vec<u32> = {
            let mut v: Vec<u32> = c.calls.iter().map(|x| x.hook).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let draft_bad = c.draft.iter().filter(|r| r[2] != r[3]).count();
        let absent_calls = c.absent.len();
        fault |= bad > 0 || wbad > 0 || n == 0 || draft_bad > 0 || (n > 0 && wrong == 0);
        println!(
            "{} | calls {} over {} layers {:?}..{:?} hooks {hooks:?} | rank {} relu {} dose {:?} | values {n}, equal to the rounded formula {same}, outside rounding {bad} | control with 0.9 x dose outside {wrong} | largest change by steering {moved:.4} | the worker's three warm-up windows per layer, excluded from those figures: values {wn}, equal {wsame}, outside {wbad} | records of a window applying nothing {absent_calls} | draft-block counter records {} with applications {draft_bad} | routes {}",
            f.rsplit('/').next().unwrap(),
            c.calls.len(),
            layers.len(),
            layers.first(),
            layers.last(),
            c.calls.first().map_or(0, |x| x.rank),
            c.calls.first().is_some_and(|x| x.relu),
            c.calls.first().map(|x| x.dose.clone()).unwrap_or_default(),
            c.draft.len(),
            routes(&c),
        );
    }
    std::process::exit(i32::from(fault));
}

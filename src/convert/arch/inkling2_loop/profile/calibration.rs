use super::*;
use crate::core::bounded_file::read_bounded_regular_nofollow;
use serde::{Deserialize, Serialize};

// Fixed H native IDs, one continuous teacher-forced conversation. Deliberately
// not a B3 test instance; no tokenizer, path discovery or sampler at capture.
pub(crate) const CORPUS: &[u32] = &[
    200002, 200004, 2505, 13, 200010, 200000, 200004, 1055, 220, 64, 13, 31677, 200010, 200001,
    1055, 200049, 90, 1, 930, 1, 25, 1, 1055, 1, 11, 1, 70747, 1, 25, 90, 1, 1448, 1, 25, 1, 64,
    13, 31677, 1, 92, 92, 200010, 200003, 1055, 200004, 69, 77, 220, 69, 7, 8, 220, 90, 220, 92,
    200010, 200001, 200004, 4896, 13, 200010, 200006,
];
pub(super) const WEIGHTING: &str = "F64 sum(x*x) on G1 F32 projection inputs; per-channel max of logical visit means. MX W2 decoded device activations: one forced first-row pilot per expert plus each natural hit once, never mix experts. Floor 1e-12 then F32, pad 0. Q8_0 uses canonical unweighted codec.";
const LIMIT: u64 = 48 << 20;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stats {
    count: usize,
    squares: Vec<f64>,
}
impl Stats {
    fn check(&self, width: usize, range: std::ops::RangeInclusive<usize>) -> Result<()> {
        ensure!(
            self.squares.len() == width && range.contains(&self.count),
            "wrong imatrix shape or sample count"
        );
        ensure!(
            self.squares
                .iter()
                .all(|&x| x.is_finite() && x >= 0. && x <= f32::MAX as f64)
                && self.squares.iter().any(|&x| x > 0.),
            "invalid or empty imatrix activation statistics"
        );
        Ok(())
    }
    fn envelope(&self, dst: &mut [f32]) {
        for (out, &sum) in dst.iter_mut().zip(&self.squares) {
            *out = out.max((sum / self.count as f64) as f32).max(1e-12);
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Calibration {
    c2: String,
    policy: Value,
    // Index by logical visit, then Q K V O. MX W2 is physical 20..23, each
    // with one visit only; index its 128 rows by logical id, not score rank.
    visits: Vec<[Stats; 4]>,
    down: Vec<Vec<Stats>>,
}
impl Calibration {
    fn validate(&self, c2: &str) -> Result<()> {
        ensure!(self.c2 == c2, "wrong imatrix source: C2 identity mismatch");
        ensure!(
            self.policy == policy(),
            "imatrix corpus, arithmetic or policy mismatch"
        );
        ensure!(
            self.visits.len() == 48 && self.down.len() == 4,
            "wrong imatrix visit or layer shape"
        );
        let n = CORPUS.len();
        for (v, stats) in self.visits.iter().enumerate() {
            for (s, width) in stats.iter().zip([2304, 2304, 2304, 3072]) {
                s.check(width, n..=n)
                    .with_context(|| format!("imatrix visit {v}"))?;
            }
        }
        for (l, stats) in self.down.iter().enumerate() {
            ensure!(stats.len() == EXPERTS, "wrong imatrix expert shape");
            for (e, s) in stats.iter().enumerate() {
                s.check(MID, 1..=n + 1)
                    .with_context(|| format!("imatrix W2 layer {} expert {e}", l + 20))?;
            }
            ensure!(
                stats.iter().map(|s| s.count).sum::<usize>() == EXPERTS + 8 * n,
                "missing or extra imatrix routed samples"
            );
        }
        Ok(())
    }
    pub(super) fn read(path: &Path, sha: &str, c2: &str) -> Result<Self> {
        let bytes = read_bounded_regular_nofollow(path, LIMIT)?
            .context("missing, unstable or oversized Inkling imatrix")?;
        ensure!(
            digest(&bytes) == sha,
            "Inkling imatrix differs from preselection freeze"
        );
        let result: Self =
            serde_json::from_slice(&bytes).context("wrong Inkling imatrix schema or shape")?;
        result.validate(c2)?;
        Ok(result)
    }
    pub(super) fn weights(&self, m: Matrix, expert: usize, result: &mut [f32]) {
        result.fill(0.);
        if m.experts() > 1 {
            self.down[m.physical - 20][expert].envelope(result);
        } else {
            for (v, stats) in VisitPlan::reference().0.iter().zip(&self.visits) {
                if v.physical as usize == m.physical {
                    stats[m.site].envelope(result);
                }
            }
        }
    }
}

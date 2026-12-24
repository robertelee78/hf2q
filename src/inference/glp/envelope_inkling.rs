//! ADR-070 I1 uses F1s v1. A writer is the BF16 output of mlp_sconv
//! before the FFN residual addition. A residual is the resulting BF16 live
//! stream before the next visit's depth, restart or message-bank reads.
use super::*;
use crate::arch::entries::inkling2_loop::{VisitPlan, ENTRY, REPO, REVISION};
use crate::inference::glp::standard::StandardGlp;
use std::sync::LazyLock;

pub(super) const ARCH: &str = ENTRY.arch;

// F1s passes are zero-based occurrences, not B2's one-based core cycle,
// cache slots, or the numbers of the draft taps.
static VISITS: LazyLock<[Visit; 48]> = LazyLock::new(|| {
    let mut seen = [0; 24];
    VisitPlan::reference().0.map(|v| {
        let count = &mut seen[v.physical as usize];
        let visit = Visit {
            physical: v.physical,
            pass: *count,
        };
        *count += 1;
        visit
    })
});

/// Published files do not say how they number the 48 passes. These are read the
/// way the engine they were made for applies them; the hash names the file.
struct Published {
    sha256: &'static str,
    hook_point: GlpHookPoint,
    mode: GlpMode,
    dose: f32,
}

const PUBLISHED: &[Published] = &[
    // grenforcer/Kintsugi-Inkling-2-Mini-control-vector (Apache-2.0). In its
    // engine (v1.0.2 de9d7a669, src/models/inkling2.cpp) `il` counts every pass
    // from 0. That release never applies a vector to Inkling; the model card has
    // the user add `cur = build_cvec(cur, il)` right before `cb(cur, "l_out", il)`,
    // after the experts' output joined the residual. `--cvec-mode project` at the
    // card's 0.6 is `h -= 0.6 (h.v) v`; the directions have length 1.
    Published {
        sha256: "025f862925385fefeefc9cf6e1dbc48d04f5405bfa9d10f98ca6d7c4c47fd1cb",
        hook_point: Residual,
        mode: Project,
        dose: 0.6,
    },
];

fn published(bytes: &[u8]) -> Option<&'static Published> {
    let sha256 = hex::encode(Sha256::digest(bytes));
    PUBLISHED.iter().find(|file| file.sha256 == sha256)
}

/// How such a file steers, where its own declarations do not say so.
pub(super) fn published_use(bytes: &[u8]) -> Option<String> {
    published(bytes).map(|file| {
        let mode = match file.mode {
            Add => "add",
            Project => "project",
        };
        format!("mode {mode}, alpha {}, hook {}", file.dose, file.hook_point.as_str())
    })
}

/// Read such a file. `None` for any other: its numbering is unknown.
pub(super) fn read_published(bytes: &[u8]) -> Result<Option<GlpVector>> {
    let Some(file) = published(bytes) else {
        return Ok(None);
    };
    let read = StandardGlp::from_bytes(bytes)?;
    Ok(Some(GlpVector {
        mode: file.mode,
        hook_point: file.hook_point,
        derived_at: Some(file.hook_point.as_str().into()),
        alpha_default: file.dose,
        rank: read.rank,
        width: read.width,
        layers: read.directions.into_iter().map(|row| (row.coordinate.layer, row.values)).collect(),
        content_sha256: Some(read.content_sha256),
        method: None,
        base_model_name: None,
    }))
}

pub(super) fn family() -> Family {
    Family {
        architecture: ARCH,
        repository: REPO,
        revision: REVISION,
        source_sha256: "b72ee0cbb7a172ac4dfbef6c96be12ddc2a1e6ae707acf16ae4b24199724a72a",
        oracle_sha256: "2572026ebe118a6e51cc0bb32fcd5ee9f3352e68856a4336809550f251c76078",
        layers: 24,
        hidden: 2304,
        residual_streams: 1,
        visits: &*VISITS,
        permissions: &[
            (Writer, Add, Layout::Dense, Index::Visit),
            (Writer, Project, Layout::Dense, Index::Visit),
            (Residual, Add, Layout::Dense, Index::Visit),
            (Residual, Project, Layout::Dense, Index::Visit),
            (Writer, Add, Layout::Dense, Index::Physical),
            (Writer, Project, Layout::Dense, Index::Physical),
            (Residual, Add, Layout::Dense, Index::Physical),
            (Residual, Project, Layout::Dense, Index::Physical),
        ],
    }
}

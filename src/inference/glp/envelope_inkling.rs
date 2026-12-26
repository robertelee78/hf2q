//! ADR-070 I1 uses F1s v1. A writer is the BF16 output of mlp_sconv
//! before the FFN residual addition. A residual is the resulting BF16 live
//! stream before the next visit's depth, restart or message-bank reads.
use super::*;
use crate::arch::entries::inkling2_loop::{VisitPlan, ENTRY, REPO, REVISION};
use crate::inference::glp::standard::support::{self, Geometry};
use crate::inference::glp::standard::{Hook, Mode, StandardGlp};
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

/// These files leave open how they steer. They are read the way the engine they
/// were made for applies them; the hash names the file. Its `direction.N`
/// belongs to pass N, counted from 0.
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

/// How a file steers, where its own declarations do not say so.
pub(super) fn published_use(bytes: &[u8]) -> Option<String> {
    let Some(file) = published(bytes) else {
        return read_standard(bytes, None).ok().map(|_| "direction.N steers layer pass N-1, passes counted from 0".into());
    };
    let mode = match file.mode {
        Add => "add",
        Project => "project",
    };
    Some(format!("mode {mode}, alpha {}, hook {}; the file itself does not say", file.dose, file.hook_point.as_str()))
}

/// Read a standard file that has a direction for the last pass. The format has
/// no key for the numbering of a model that repeats layers. Weightless, which
/// defines the format, writes pass N-1 as `direction.N` there, so the last of 48
/// passes is `direction.48`. A file that counts stored layers ends at 24 at the
/// latest, and one that counts passes from 0 at 47: `direction.48` rules both
/// out. Without it nothing in the file tells the three apart.
pub(super) fn read_standard(bytes: &[u8], dose: Option<f32>) -> Result<(GlpVector, CheckpointIdentity)> {
    let passes = VISITS.len() as u32;
    let shape = Geometry {
        architecture: ARCH.into(),
        layers: passes + 1,
        hidden: 2304,
        streams: 1,
    };
    let mut private = Vec::new();
    let mut reasons = support::problems(bytes, &shape, &mut private)?;
    // The same strict reader as glp-inspect, so the two always agree.
    let file = StandardGlp::from_bytes(bytes);
    if let Ok(file) = &file {
        if !file.directions.iter().any(|row| row.coordinate.layer == passes) {
            reasons.push(format!(
                "it has no direction.{passes}, and without that hf2q cannot tell how the file counts Inkling's \
                 {passes} passes through 24 layers"
            ));
        }
        // A dose that the user gives replaces the file's.
        match dose.or(file.alpha_default) {
            None => reasons.push("it states no dose (glp.alpha_default); give one with --glp-alpha".into()),
            Some(dose) if dose < 0.0 => reasons.push(format!(
                "a negative dose ({dose}) is not possible on this model; give another with --glp-alpha"
            )),
            Some(_) => {}
        }
    }
    // A file may name its model in several keys; one that names this model counts.
    let mut names = support::declared_base(bytes)?;
    let plain = |name: &str| normalize_name(name.rsplit('/').next().unwrap_or(name));
    if !reasons.is_empty() && !names.is_empty() && !names.iter().any(|name| plain(name).contains(&plain(REPO))) {
        let other = super::super::discovery::model_name(&names[0]);
        reasons.insert(0, format!("the file was made for {other}, but the model is Inkling-2-Mini"));
    }
    ensure!(private.is_empty(), "{}", private.join("; "));
    fits(reasons.is_empty(), || reasons.join("; "))?;

    let file = file?;
    let hook_point = match file.hook {
        Hook::ResidualStreamPostLayer => Residual,
        Hook::FfnOutPreResidual => Writer,
        other => bail!("hf2q does not steer Inkling at {}", other.as_str()),
    };
    let vector = GlpVector {
        mode: match file.mode {
            Mode::Add => Add,
            Mode::Project => Project,
        },
        hook_point,
        // The envelope check wants the site of the capture and of the steering to be equal, but the
        // format lets them differ. So this is where it steers; glp-inspect --json shows the file's value.
        derived_at: Some(hook_point.as_str().into()),
        alpha_default: dose.or(file.alpha_default).context("the GLP file states no dose")?,
        rank: file.rank,
        width: file.width,
        layers: file.directions.into_iter().map(|row| (row.coordinate.layer - 1, row.values)).collect(),
        content_sha256: Some(file.content_sha256),
        method: None,
        base_model_name: None,
    };
    let own = names.iter().position(|name| plain(name) == plain(REPO)).unwrap_or(0);
    let checkpoint = CheckpointIdentity {
        repository: (!names.is_empty()).then(|| names.swap_remove(own)),
        revision: support::declared_revision(bytes)?,
        ..Default::default()
    };
    Ok((vector, checkpoint))
}

/// Read a file of the table above. `None` for any other.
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

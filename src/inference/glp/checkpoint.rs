//! Which checkpoint is this file? Decided from its weights, never from names,
//! publishers, revisions or receipts (ADR-066 R7).
//!
//! For each checkpoint hf2q carries a small sample of the original weights:
//! from every layer, 16 rows of 64 values of the attention output, query and
//! value matrices and, where it has one, the dense or shared MLP output. Those
//! are the matrices that ablation and fine-tuning change. Two things are read:
//!
//! - How far each stored matrix is from the original, as a multiple of what its
//!   storage type costs any matrix. This works for every type. Files of the
//!   original measure 1.0 to 1.2; another release measures 3 to 30.
//! - For types that code each value on its own, which values are not at the
//!   level nearest to the original. Plain quantization leaves none, whichever
//!   publisher picked the scales. Quantizers that adjust their rounding (GSQ)
//!   leave some in every matrix, often most of a step away. Fine-tuning leaves
//!   some in part of the matrices, or only just over the boundary.
//!
//! A file near the original that fails the second reading, or that keeps most of
//! the sample in codebook types (IQ1, IQ2, IQ3), which hide a small change, is
//! called close, not a match. The check does not see experts, norms, routers,
//! embeddings, unsampled rows, or an edit smaller than the rounding step. The
//! survey behind the limits is in ADR-066 R7.
//!
//! A sample file is a list of records, little endian: `u8` name length, tensor
//! name, `u32` width, rows and first row, then 16 x 64 BF16 values. Make one
//! with `scripts/glp_weight_sample.py`.

use super::CheckpointIdentity;
use anyhow::{Context, Result};
use mlx_native::gguf::{decode_ggml_to_f32, GgufFile};
use mlx_native::GgmlType;

const ROWS: usize = 16;
const VALUES: usize = 64;

/// A GLP file that passed real coding tasks on its checkpoint.
pub(crate) struct Default {
    pub repository: &'static str,
    pub revision: &'static str,
    pub filename: &'static str,
    pub sha256: &'static str,
    /// Bare `--glp` also uses it on weights that are close to the original but
    /// not confirmed. Set it only when every other release surveyed differs
    /// clearly, at low bits too. Qwen3.5-9B's base model does not (ADR-066 R7).
    pub when_close: bool,
}

impl Default {
    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repository, self.revision, self.filename
        )
    }
}

pub(crate) struct Checkpoint {
    repository: &'static str,
    /// The commit the sample was taken from.
    revision: &'static str,
    architectures: &'static [&'static str],
    sample: &'static [u8],
    /// What bare `--glp` uses. Add one only after real omp tasks pass with it.
    pub glp: Option<Default>,
}

impl Checkpoint {
    pub fn name(&self) -> &'static str {
        self.repository
            .rsplit('/')
            .next()
            .unwrap_or(self.repository)
    }

    pub fn identity(&self) -> CheckpointIdentity {
        CheckpointIdentity {
            repository: Some(self.repository.into()),
            revision: Some(self.revision.into()),
            ..CheckpointIdentity::default()
        }
    }
}

macro_rules! checkpoint {
    ($repository:literal, $revision:literal, $architectures:expr, $sample:literal, $glp:expr) => {
        Checkpoint {
            repository: $repository,
            revision: $revision,
            architectures: &$architectures,
            sample: include_bytes!(concat!("checkpoints/", $sample, ".weights")),
            glp: $glp,
        }
    };
}

static CHECKPOINTS: [Checkpoint; 8] = [
    checkpoint!(
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "1589ebaad349c28fa53ee02584ff0b48c1728522",
        ["deepseek41"],
        "deepseek-v4.1-flash-1214",
        // Same file as v0.1.39.
        Some(Default {
            repository: "msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40",
            revision: "6f87d6a03d17a0adbb3cfdfb901d3d979d974fd2",
            filename: "glp.dsv41-flash-1214-GLP-40-L1-30.gguf",
            sha256: "8361f1d18f88040a51b604b7c756559f3c4aae9b8f68faabad5f44bd17a6b633",
            when_close: true,
        })
    ),
    checkpoint!(
        "Qwen/Qwen4-35B-A3B",
        "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        ["qwen4exp"],
        "qwen4-35b-a3b",
        // omp coding tasks with thinking off and on, one agent and four, on
        // the ggml-org Q4_K_M file. It gets two easy fact questions wrong that
        // the plain model answers (ADR-066 R8).
        Some(Default {
            repository: "msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39",
            revision: "d1a5dea6131c7b7766603cb7d9e406b2227bf9f6",
            filename: "qwen4-perlayer-glp.gguf",
            sha256: "601c1809d58cf3c95bf5170c631b389eb659171aaafbb65fd8057bf99ccc7f7e",
            when_close: true,
        })
    ),
    // Later commits have the same weights; the native GLP format names this one.
    checkpoint!(
        "thinkingmachines/Inkling-2-Mini",
        "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
        ["inkling2_loop"],
        "inkling-2-mini",
        // Read the way its own engine applies it: `envelope_inkling.rs`.
        Some(Default {
            repository: "grenforcer/Kintsugi-Inkling-2-Mini-control-vector",
            revision: "ec7e16f2a25b936702b719d80f1d57039a429162",
            filename: "refusal-inkling2-late.gguf",
            sha256: "025f862925385fefeefc9cf6e1dbc48d04f5405bfa9d10f98ca6d7c4c47fd1cb",
            when_close: true,
        })
    ),
    checkpoint!(
        "Qwen/Qwen3.8-27B",
        "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        ["qwen35", "qwen35moe"],
        "qwen3.8-27b",
        // omp coding tasks, one agent and four: thinking on with Unsloth
        // UD-Q4_K_XL, thinking on and off with ggml-org Q4_K_M (ADR-066 R8).
        Some(Default {
            repository: "msuiche/Qwen3.8-27B-abliterated-cyber-GLP-49",
            revision: "5f1be31cfde653f24fe74c71047433012b8ede9e",
            filename: "Qwen3.8-27B-abliterated-cyber-GLP-49-L10-58-a1.gguf",
            sha256: "93c0742d597a77f9aea67298ef0abe06675da69bf8f7fa46c79c0365728f31d2",
            when_close: true,
        })
    ),
    checkpoint!(
        "Qwen/Qwen3.6-35B-A3B",
        "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
        ["qwen35", "qwen35moe"],
        "qwen3.6-35b-a3b",
        None
    ),
    checkpoint!(
        "Qwen/Qwen3.5-9B",
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        ["qwen35", "qwen35moe"],
        "qwen3.5-9b",
        None
    ),
    checkpoint!(
        "google/gemma-4-26B-A4B-it",
        "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        ["gemma4"],
        "gemma-4-26b-a4b-it",
        // omp coding tasks on an Unsloth UD-IQ2_XXS file: all passed with
        // thinking on. With it off, 3 of 16 agents missed the asked closing
        // line once, though their code was right (ADR-066 R8).
        Some(Default {
            repository: "msuiche/gemma-4-26B-A4B-it-abliterated-GLP-27-L3-29-a0.5",
            revision: "07ce5ad44c1bac3bad6a117290b5ba8b451d2593",
            filename: "glp.gemma-4-26B-A4B-it-GLP-27-L3-29-a0.5.gguf",
            sha256: "8848145b9758222c6b1fa496d1ffb435d6f7687e3bc5265f3d6c4164096907bb",
            when_close: true,
        })
    ),
    checkpoint!(
        "deepseek-ai/DeepSeek-V4-Flash-0731",
        "7872f01b1d1fe23eabc4c98b48bffcef5a386062",
        ["deepseek4"],
        "deepseek-v4-flash-0731",
        None
    ),
];

/// Revisions whose weight files are the same as those of the revision above, by
/// the SHA-256 that Hugging Face lists: (this one, the one above).
const SAME_WEIGHTS: [(&str, &str); 1] = [
    // Inkling 2 Mini: only the README and an evaluation result differ.
    ("b85c3cfa615fc413cc9af3379f491b963f3b586a", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"),
];

pub(crate) enum Identity {
    Matches(&'static Checkpoint),
    /// Near the original: a low-bit file of it, or a light fine-tune.
    Close(&'static Checkpoint),
    /// Another release, or a model with changed matrices.
    Differs,
    CannotTell,
}

/// Which GLP file a model gets: hf2q picks the tested one itself on a match, or
/// when the weights are close and [`Default::when_close`] allows it.
/// A file the user names runs with a warning when its fit is unproven, and is
/// refused only when something shows it was made for another model.
pub(crate) struct Finding {
    pub identity: Identity,
    /// The checkpoint compared against, when any has this shape.
    pub nearest: Option<&'static Checkpoint>,
    /// What was compared and what that showed, for the operator.
    pub text: String,
}

fn plain(name: &str) -> String {
    name.rsplit('/')
        .next()
        .unwrap_or(name)
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '.')
        .flat_map(char::to_lowercase)
        .collect()
}

impl Finding {
    /// The checkpoint whose tested file bare `--glp` uses here, if any.
    pub fn default(&self) -> Option<(&'static Checkpoint, &'static Default)> {
        let (checkpoint, confirmed) = match self.identity {
            Identity::Matches(checkpoint) => (checkpoint, true),
            Identity::Close(checkpoint) => (checkpoint, false),
            _ => return None,
        };
        let default = checkpoint.glp.as_ref()?;
        (confirmed || default.when_close).then_some((checkpoint, default))
    }

    /// Apply the rule above to a file made for the model called `made_for`
    /// (empty when the file does not say). Returns at most one warning.
    pub fn admit(&self, made_for: &[String]) -> Result<Option<String>> {
        let (Identity::Matches(checkpoint) | Identity::Close(checkpoint)) = self.identity else {
            return Ok(Some(
                "it is not known whether this file fits these weights; check its output".into(),
            ));
        };
        let name = checkpoint.name();
        let ours = plain(name);
        let Some(first) = made_for.first() else {
            return Ok(Some(format!(
                "the file does not name the model it was made for, so whether it fits {name} is unverified"
            )));
        };
        if made_for.iter().any(|name| plain(name) == ours) {
            return Ok(None);
        }
        if made_for.iter().any(|name| plain(name).contains(&ours)) {
            return Ok(Some(format!(
                "the file was made for {first}, a variant of {name}"
            )));
        }
        anyhow::ensure!(
            matches!(self.identity, Identity::Close(_)),
            "the file was made for {first}, but the model is {name}"
        );
        Ok(Some(format!(
            "the file was made for {first}, but the model looks like {name}; check its output"
        )))
    }

    /// The warning for a file that names this model but not the revision hf2q
    /// compares with, nor one known to have the same weights.
    pub fn revision_warning(&self, made_for: Option<&str>) -> Option<String> {
        let (Identity::Matches(checkpoint) | Identity::Close(checkpoint)) = self.identity else {
            return None;
        };
        match made_for {
            None => Some("the file does not say which revision of the model it was made for, so its fit is unverified".into()),
            Some(own) if own.eq_ignore_ascii_case(checkpoint.revision) => None,
            Some(own)
                if SAME_WEIGHTS.iter().any(|(same, known)| {
                    own.eq_ignore_ascii_case(same) && *known == checkpoint.revision
                }) =>
            {
                None
            }
            Some(own) => Some(format!(
                "the file was made for revision {own} of {}, hf2q knows {}; its fit is unverified",
                checkpoint.name(),
                checkpoint.revision
            )),
        }
    }

    /// A graft is saved state computed by its donor's weights, so it is also
    /// refused when the donor is the reference and these weights differ from it.
    /// Differing from any other reference proves nothing.
    pub fn admit_graft(&self, donor: &[String]) -> Result<Option<String>> {
        let reference = self.nearest.map(|checkpoint| plain(checkpoint.name()));
        anyhow::ensure!(
            !(matches!(self.identity, Identity::Differs)
                && donor.iter().any(|name| Some(plain(name)) == reference)),
            "the graft was made for the original checkpoint, but {}",
            self.text
        );
        self.admit(donor)
    }

    /// What a file made from this model may say it was made from.
    pub fn label(&self) -> CheckpointIdentity {
        match self.identity {
            Identity::Matches(checkpoint) => checkpoint.identity(),
            _ => CheckpointIdentity::default(),
        }
    }
}

/// The entry for an original repository, for loaders that already know it.
pub(crate) fn named(repository: &str) -> &'static Checkpoint {
    CHECKPOINTS
        .iter()
        .find(|checkpoint| checkpoint.repository == repository)
        .expect("every served checkpoint has an entry")
}

/// Reads about a megabyte of the file; no model is loaded.
pub(crate) fn identify(gguf: &GgufFile) -> Result<Finding> {
    let architecture = gguf.metadata_string("general.architecture").unwrap_or("");
    let mut best: Option<(&'static Checkpoint, Comparison)> = None;
    for checkpoint in &CHECKPOINTS {
        if !checkpoint.architectures.contains(&architecture) {
            continue;
        }
        let Some(found) = compare(gguf, checkpoint)? else {
            continue;
        };
        if best
            .as_ref()
            .is_none_or(|(_, b)| found.distance() < b.distance())
        {
            best = Some((checkpoint, found));
        }
    }
    let Some((checkpoint, found)) = best else {
        return Ok(Finding {
            identity: Identity::CannotTell,
            nearest: None,
            text: "hf2q has no reference weights for a model of this shape".into(),
        });
    };
    let name = checkpoint.name();
    let Comparison {
        total,
        read,
        far,
        fine,
        touched,
        moved,
        jumped,
        float_moved,
        ..
    } = found;
    let distance = found.distance();
    let close = |why: String| {
        (
            Identity::Close(checkpoint),
            format!("the model is close to {name} but could not be confirmed as the original release: {why} (experts, norms and embeddings not compared)"),
        )
    };
    let matches = |how: &str| {
        (
            Identity::Matches(checkpoint),
            format!("model weights match {name}{how} ({read} attention and output matrices sampled, {distance:.2} times the usual rounding error; experts, norms and embeddings not compared)"),
        )
    };
    let (identity, text) = if far >= 3 {
        (
            Identity::Differs,
            format!("model weights differ from {name}: {far} of {read} sampled attention and output matrices are changed"),
        )
    } else if read * 2 < total {
        (
            Identity::CannotTell,
            format!("cannot tell whether this is {name}: hf2q can compare only {read} of {total} sampled matrices"),
        )
    } else if fine * 2 < total {
        close(format!("only {fine} of {total} sampled matrices are stored in a type that would show a small change"))
    } else if moved * 25_000 <= fine * ROWS * VALUES * 3 {
        matches("")
    } else if !float_moved && touched * 20 >= fine * 19 && jumped * 10 >= moved && distance <= 1.2 {
        matches(", quantized with adjusted rounding")
    } else {
        close(format!("{moved} sampled weights in {touched} of {fine} matrices are not rounded from it, as in a light fine-tune"))
    };
    Ok(Finding {
        identity,
        nearest: Some(checkpoint),
        text,
    })
}

#[derive(Default)]
struct Comparison {
    /// Matrices sampled, and those stored in a type hf2q can compare.
    total: usize,
    read: usize,
    /// Their distances from the original, summed, and how many exceed 2.
    distances: f64,
    far: usize,
    /// Matrices whose type codes each value on its own; those with a value that
    /// is not at its nearest level; such values; and those over 0.4 steps off.
    fine: usize,
    touched: usize,
    moved: usize,
    jumped: usize,
    /// A float type has nothing to round, so any difference there is a change.
    float_moved: bool,
}

impl Comparison {
    fn distance(&self) -> f64 {
        self.distances / self.read.max(1) as f64
    }
}

/// `None` when the file's matrices do not have this checkpoint's shape.
fn compare(gguf: &GgufFile, checkpoint: &Checkpoint) -> Result<Option<Comparison>> {
    let mut found = Comparison::default();
    let mut rest = checkpoint.sample;
    while !rest.is_empty() {
        let mut take = |n: usize| {
            let (head, tail) = rest.split_at(n);
            rest = tail;
            head
        };
        let length = usize::from(take(1)[0]);
        let name = std::str::from_utf8(take(length)).context("weight sample name")?;
        let mut number = || u32::from_le_bytes(take(4).try_into().expect("four bytes")) as usize;
        let (width, rows, first) = (number(), number(), number());
        let original = take(ROWS * VALUES * 2);
        let Some(info) = gguf.tensor_info(name) else {
            return Ok(None);
        };
        // Row width is the last logical dimension; publishers split the others
        // differently.
        if info.shape.last() != Some(&width) || info.shape.iter().product::<usize>() != width * rows
        {
            return Ok(None);
        }
        found.total += 1;
        let Some((usual_error, fine)) = rounding(info.ggml_type) else {
            continue;
        };
        let block = info.ggml_type.block_values() as usize;
        let block_bytes = info.ggml_type.block_bytes() as usize;
        let row_bytes = width / block * block_bytes;
        let mut raw = vec![0; VALUES.div_ceil(block) * block_bytes];
        let mut values = vec![0f32; VALUES.div_ceil(block) * block];
        let source = gguf.tensor_source(name)?;
        let (mut error, mut size, mut moved) = (0f64, 0f64, 0);
        for row in 0..ROWS {
            source
                .read_exact_at(
                    source.range().start + ((first + row) * row_bytes) as u64,
                    &mut raw,
                )
                .with_context(|| format!("read {name}"))?;
            decode_ggml_to_f32(&raw, info.ggml_type, &mut values)?;
            let original: Vec<f32> = original[row * VALUES * 2..][..VALUES * 2]
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect();
            for (&stored, &value) in values.iter().zip(&original) {
                error += f64::from(stored - value).powi(2);
                size += f64::from(value).powi(2);
            }
            if !fine {
                continue;
            }
            for (levels, original) in values[..VALUES]
                .chunks_exact(16)
                .zip(original.chunks_exact(16))
            {
                for (&stored, &value) in levels.iter().zip(original) {
                    let past = steps_past_nearest(stored, value, levels, block == 1);
                    moved += usize::from(past > 0.05);
                    found.jumped += usize::from(past > 0.4);
                }
            }
        }
        let distance = (error / size).sqrt() / usual_error;
        found.read += 1;
        found.distances += distance;
        found.far += usize::from(distance > 2.0);
        found.fine += usize::from(fine);
        found.touched += usize::from(moved > 0);
        found.moved += moved;
        found.float_moved |= block == 1 && moved > 0;
    }
    Ok(Some(found))
}

/// How much nearer the original is to another level its block uses than to the
/// stored one, as a share of the step between them.
fn steps_past_nearest(stored: f32, value: f32, levels: &[f32], float: bool) -> f32 {
    let error = (stored - value).abs();
    if float {
        return f32::from(u8::from(error > value.abs() * 1e-3 + 1e-7));
    }
    levels
        .iter()
        .filter(|&&level| level != stored)
        .map(|&level| (error - (value - level).abs()) / (level - stored).abs())
        .fold(0.0, f32::max)
}

/// The usual relative error of a matrix stored in this type, measured on files
/// of the original checkpoints, and whether the type codes each value on its
/// own. The rest pick whole groups of values from a codebook.
fn rounding(kind: GgmlType) -> Option<(f64, bool)> {
    use GgmlType::*;
    Some(match kind {
        // Nothing is rounded here; this only sets how large a change counts.
        F32 | F16 | BF16 => (0.01, true),
        Q8_0 => (0.0055, true),
        Q6_K => (0.0172, true),
        Q5_K => (0.0365, true),
        Q5_0 | Q5_1 => (0.04, true),
        Q4_1 => (0.073, true),
        Q4_K => (0.075, true),
        IQ4_NL => (0.077, true),
        IQ4_XS => (0.078, true),
        Q4_0 => (0.085, true),
        Q3_K => (0.145, true),
        Q2_K => (0.277, true),
        IQ3_S => (0.142, false),
        IQ3_XXS => (0.188, false),
        IQ2_S => (0.255, false),
        IQ2_XS => (0.312, false),
        IQ2_XXS => (0.352, false),
        IQ1_M => (0.47, false),
        IQ1_S => (0.507, false),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_revision_with_other_or_unknown_weights_is_warned_about() {
        for (same, known) in SAME_WEIGHTS {
            let checkpoint = CHECKPOINTS.iter().find(|c| c.revision == known).unwrap();
            let finding = Finding { identity: Identity::Matches(checkpoint), nearest: None, text: String::new() };
            assert_eq!(finding.revision_warning(Some(same)), None);
            assert_eq!(finding.revision_warning(Some(known)), None);
            assert!(finding.revision_warning(Some(&"a".repeat(40))).unwrap().contains("unverified"));
            assert!(finding.revision_warning(None).is_some());
        }
        // The list is for its own model only.
        let other = Finding { identity: Identity::Matches(&CHECKPOINTS[1]), nearest: None, text: String::new() };
        assert!(other.revision_warning(Some(SAME_WEIGHTS[0].0)).is_some());
    }
}

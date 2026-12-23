//! Which checkpoint is this file? Decided from its weights, never from names,
//! publishers, revisions or receipts (ADR-066 R7).
//!
//! For each checkpoint hf2q carries a small sample of the original weights:
//! from every layer, 16 rows of 64 values of the attention output, query and
//! value matrices and, where it has one, the dense or shared MLP output. Those
//! are the matrices that ablation and fine-tuning change. A file matches when
//! each sampled value it stores is what plain rounding of the original gives:
//! for float types the value itself, and for scalar-coded types the nearest of
//! the levels its block uses. That holds whichever publisher picked the scales.
//!
//! It cannot tell when a type hides its rounding (IQ1, IQ2, IQ3 and other
//! codebooks), or when a few values are off: that is what a very light fine-tune
//! and a quantizer that adjusts its rounding (GSQ, some imatrix files) both look
//! like. It does not see experts, norms, routers, embeddings, unsampled rows, or
//! an edit smaller than the rounding step.
//!
//! A sample file is a list of records, little endian: `u8` name length, tensor
//! name, `u32` width, rows and first row, then 16 x 64 BF16 values. Make one
//! with `scripts/glp_weight_sample.py`.

use super::CheckpointIdentity;
use anyhow::{Context, Result};
use mlx_native::gguf::{test_only_dequantize as decode, GgufFile};
use mlx_native::GgmlType;

const ROWS: usize = 16;
const VALUES: usize = 64;

/// A GLP file that passed real coding tasks on its checkpoint.
pub(crate) struct Default {
    pub repository: &'static str,
    pub revision: &'static str,
    pub filename: &'static str,
    pub sha256: &'static str,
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
        self.repository.rsplit('/').next().unwrap_or(self.repository)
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
        })
    ),
    checkpoint!("Qwen/Qwen4-35B-A3B",
        "c93e56b88723044caa5fb44d752795e41f7a0cc8", ["qwen4exp"], "qwen4-35b-a3b", None),
    // Later commits have the same weights; the native GLP format names this one.
    checkpoint!(
        "thinkingmachines/Inkling-2-Mini",
        "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", ["inkling2_loop"], "inkling-2-mini", None),
    checkpoint!("Qwen/Qwen3.8-27B",
        "37561816e66b5b9153b1b64c10968c18c1e6f4a0", ["qwen35", "qwen35moe"], "qwen3.8-27b", None),
    checkpoint!(
        "Qwen/Qwen3.6-35B-A3B",
        "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
        ["qwen35", "qwen35moe"],
        "qwen3.6-35b-a3b",
        None
    ),
    checkpoint!("Qwen/Qwen3.5-9B",
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a", ["qwen35", "qwen35moe"], "qwen3.5-9b", None),
    checkpoint!("google/gemma-4-26B-A4B-it",
        "4d7ae4984b7db7de8f8457170b3f1a419ee76d52", ["gemma4"], "gemma-4-26b-a4b-it", None),
    checkpoint!(
        "deepseek-ai/DeepSeek-V4-Flash-0731",
        "7872f01b1d1fe23eabc4c98b48bffcef5a386062",
        ["deepseek4"],
        "deepseek-v4-flash-0731",
        None
    ),
];

pub(crate) enum Identity {
    Matches(&'static Checkpoint),
    Differs,
    CannotTell,
}

/// Which models a named file runs on: hf2q picks a file itself only on a match.
/// A file the user names runs with a warning when its fit is unproven, and is
/// refused only when something shows it was made for another model.
pub(crate) struct Finding {
    pub identity: Identity,
    /// The checkpoint compared against, when any has this shape.
    pub nearest: Option<&'static Checkpoint>,
    /// Its weights were read and are not known to differ.
    related: bool,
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
    /// Apply the rule above to a file made for the model called `made_for`
    /// (empty when the file does not say). Returns at most one warning.
    pub fn admit(&self, made_for: &[String]) -> Result<Option<String>> {
        // Another release of the same model, such as Flash-1017 for Flash-1214.
        let letters = |name: &str| plain(name).replace(|c: char| !c.is_alphabetic(), "");
        if let Some(nearest) = self.nearest.filter(|_| self.related) {
            let ours = nearest.name();
            if let Some(other) = made_for
                .iter()
                .find(|name| letters(name) == letters(ours) && plain(name) != plain(ours))
            {
                anyhow::bail!("the file was made for {other}, but these weights are {ours} or a light change of it");
            }
        }
        let Identity::Matches(checkpoint) = self.identity else {
            return Ok(Some("it is not known whether this file fits these weights; check its output".into()));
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
        anyhow::ensure!(
            made_for.iter().any(|name| plain(name).contains(&ours)),
            "the file was made for {first}, but the model is {name}"
        );
        Ok(Some(format!("the file was made for {first}, a variant of {name}")))
    }

    /// A graft is saved state computed by the original weights, so it is also
    /// refused when the weights are known to have changed.
    pub fn admit_graft(&self, made_for: &[String]) -> Result<Option<String>> {
        anyhow::ensure!(!matches!(self.identity, Identity::Differs), "{}", self.text);
        self.admit(made_for)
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
    let mut best: Option<(&'static Checkpoint, Count)> = None;
    for checkpoint in &CHECKPOINTS {
        if !checkpoint.architectures.contains(&architecture) {
            continue;
        }
        let Some(count) = compare(gguf, checkpoint)? else {
            continue;
        };
        if best
            .as_ref()
            .is_none_or(|(_, b)| count.moved * b.read.max(1) < b.moved * count.read.max(1))
        {
            best = Some((checkpoint, count));
        }
    }
    let Some((checkpoint, count)) = best else {
        return Ok(Finding {
            identity: Identity::CannotTell,
            nearest: None,
            related: false,
            text: "hf2q has no reference weights for a model of this shape".into(),
        });
    };
    let name = checkpoint.name();
    let Count {
        read,
        moved,
        total,
        matrices,
        changed,
    } = count;
    let (identity, text) = if changed >= 2 {
        (
            Identity::Differs,
            format!("model weights differ from {name}: {changed} of {matrices} attention and output matrices are changed"),
        )
    } else if read * 4 < total * 3 {
        (
            Identity::CannotTell,
            format!("cannot tell whether this is {name}: only {}% of the sampled weights are stored in a type that shows their rounding", read * 100 / total),
        )
    } else if moved * 25_000 > read * 3 {
        (
            Identity::CannotTell,
            format!("cannot tell whether this is {name}: {moved} of {read} sampled weights are not plainly rounded from it, so it is a light fine-tune or was quantized with adjusted rounding"),
        )
    } else {
        (
            Identity::Matches(checkpoint),
            format!("model weights match {name} ({read} values from {matrices} attention and output matrices; experts, norms and embeddings not compared)"),
        )
    };
    Ok(Finding {
        identity,
        nearest: Some(checkpoint),
        related: changed < 2 && matrices >= 2,
        text,
    })
}

struct Count {
    /// Sampled values; those in a type that shows its rounding; and of those,
    /// the ones the original would not round to.
    total: usize,
    read: usize,
    moved: usize,
    matrices: usize,
    /// Matrices where over 1% of the values are more than 1.5 steps from the
    /// original. Adjusted rounding picks a neighbouring step (at most 0.5% were
    /// farther in the files surveyed); ablated files have up to 40%.
    changed: usize,
}

/// `None` when the file's matrices do not have this checkpoint's shape.
fn compare(gguf: &GgufFile, checkpoint: &Checkpoint) -> Result<Option<Count>> {
    let mut count = Count {
        total: 0,
        read: 0,
        moved: 0,
        matrices: 0,
        changed: 0,
    };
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
        count.total += ROWS * VALUES;
        let block = info.ggml_type.block_values() as usize;
        if !shows_rounding(info.ggml_type) {
            continue;
        }
        let block_bytes = info.ggml_type.block_bytes() as usize;
        let row_bytes = width / block * block_bytes;
        let mut raw = vec![0; VALUES.div_ceil(block) * block_bytes];
        let mut values = vec![0f32; VALUES.div_ceil(block) * block];
        let source = gguf.tensor_source(name)?;
        let (mut moved, mut far) = (0, 0);
        for row in 0..ROWS {
            source
                .read_exact_at(
                    source.range().start + ((first + row) * row_bytes) as u64,
                    &mut raw,
                )
                .with_context(|| format!("read {name}"))?;
            decode(&raw, info.ggml_type, &mut values)?;
            let original: Vec<f32> = original[row * VALUES * 2..][..VALUES * 2]
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect();
            for (levels, original) in values[..VALUES]
                .chunks_exact(16)
                .zip(original.chunks_exact(16))
            {
                for (&stored, &value) in levels.iter().zip(original) {
                    let error = (stored - value).abs();
                    if block == 1 {
                        let differs = error > value.abs() * 1e-3 + 1e-7;
                        moved += usize::from(differs);
                        far += usize::from(differs);
                        continue;
                    }
                    let others = || levels.iter().filter(|&&level| level != stored);
                    // Would another level of this block have been nearer, by
                    // over 5% of the step between them?
                    if others()
                        .any(|&level| error - (value - level).abs() > 0.05 * (level - stored).abs())
                    {
                        moved += 1;
                        let step = others()
                            .map(|&level| (level - stored).abs())
                            .fold(f32::INFINITY, f32::min);
                        far += usize::from(error > 1.5 * step);
                    }
                }
            }
        }
        count.matrices += 1;
        count.read += ROWS * VALUES;
        count.moved += moved;
        count.changed += usize::from(far * 100 > ROWS * VALUES);
    }
    Ok(Some(count))
}

/// Types whose blocks store each value separately. The rest pick whole groups
/// of values from a codebook.
fn shows_rounding(kind: GgmlType) -> bool {
    use GgmlType::*;
    matches!(
        kind,
        F32 | F16
            | BF16
            | Q8_0
            | Q2_K
            | Q3_K
            | Q4_K
            | Q5_K
            | Q6_K
            | Q4_0
            | Q5_0
            | Q5_1
            | IQ4_NL
            | IQ4_XS
    )
}

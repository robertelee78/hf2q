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
    pub name: &'static str,
    architectures: &'static [&'static str],
    sample: &'static [u8],
    /// What bare `--glp` uses. Add one only after real omp tasks pass with it.
    pub glp: Option<Default>,
}

macro_rules! checkpoint {
    ($name:literal, $architectures:expr, $sample:literal, $glp:expr) => {
        Checkpoint {
            name: $name,
            architectures: &$architectures,
            sample: include_bytes!(concat!("checkpoints/", $sample, ".weights")),
            glp: $glp,
        }
    };
}

/// Samples were taken from these revisions of the original repositories:
/// deepseek-ai/DeepSeek-V4.1-Flash-1214 1589ebaa, Qwen/Qwen4-35B-A3B c93e56b8,
/// thinkingmachines/Inkling-2-Mini 5703cc20, Qwen/Qwen3.8-27B 37561816,
/// Qwen/Qwen3.6-35B-A3B 345d467b, Qwen/Qwen3.5-9B c2022362,
/// google/gemma-4-26B-A4B-it 4d7ae498, deepseek-ai/DeepSeek-V4-Flash-0731 7872f01b.
static CHECKPOINTS: [Checkpoint; 8] = [
    checkpoint!(
        "DeepSeek-V4.1-Flash-1214",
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
    checkpoint!("Qwen4-35B-A3B", ["qwen4exp"], "qwen4-35b-a3b", None),
    checkpoint!("Inkling-2-Mini", ["inkling2_loop"], "inkling-2-mini", None),
    checkpoint!("Qwen3.8-27B", ["qwen35", "qwen35moe"], "qwen3.8-27b", None),
    checkpoint!(
        "Qwen3.6-35B-A3B",
        ["qwen35", "qwen35moe"],
        "qwen3.6-35b-a3b",
        None
    ),
    checkpoint!("Qwen3.5-9B", ["qwen35", "qwen35moe"], "qwen3.5-9b", None),
    checkpoint!("gemma-4-26B-A4B-it", ["gemma4"], "gemma-4-26b-a4b-it", None),
    checkpoint!(
        "DeepSeek-V4-Flash-0731",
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

pub(crate) struct Finding {
    pub identity: Identity,
    /// The checkpoint compared against, when any has this shape.
    pub nearest: Option<&'static Checkpoint>,
    /// What was compared and what that showed, for the operator.
    pub text: String,
}

/// The entry for an original repository, for loaders that already know it.
pub(crate) fn named(repository: &str) -> &'static Checkpoint {
    CHECKPOINTS
        .iter()
        .find(|checkpoint| repository.ends_with(checkpoint.name))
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
            text: "hf2q has no reference weights for a model of this shape".into(),
        });
    };
    let name = checkpoint.name;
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

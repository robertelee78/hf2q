//! Ordinary peer-readable text GGUF. C2's operand-preserving bundle is separate.
use std::fs::File;
use std::io::{Cursor, Seek, Write};
use std::path::Path;

use crate::backends::gguf::{types::MetaValue as M, writer::GgufWriter};
use crate::convert::source_reader::inkling2_loop::open_text_checkpoint;
use crate::core::inkling_encoding::InklingTokenizer;
use crate::input::hf_download::check_conversion_output_preflight;
use crate::quantize::ggml_quants::GgmlType;
use anyhow::{ensure, Context, Result};

mod plan;
mod stream;

pub(crate) use plan::public_tensor_name;

/// Source/runtime dense layout relative to the ordinary public tensor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PublicTensorLayout {
    Identity,
    LocalTaps,
    GlobalTaps,
    RelativeBiasTranspose,
}

pub(crate) fn public_tensor_layout(internal: &str) -> PublicTensorLayout {
    if internal.ends_with(".static_w") {
        PublicTensorLayout::GlobalTaps
    } else if internal.ends_with("attn_rel_logits.weight") {
        PublicTensorLayout::RelativeBiasTranspose
    } else if internal.ends_with("_sconv.weight") {
        PublicTensorLayout::LocalTaps
    } else {
        PublicTensorLayout::Identity
    }
}

type Metadata = Vec<(&'static str, M)>;

/// What `--quant` stores. The official source is already 4-bit in the experts
/// of layers 0-19 (NVFP4) and 8-bit in those of layers 20-23 (MXFP8).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Profile {
    /// Every expert and large dense matrix is re-encoded as Q8_0.
    Q8,
    /// Keeps the source's NVFP4 experts; everything else large is Q4_K, or
    /// Q8_0 where the row width is not a multiple of 256.
    Q4,
    /// Keeps the source's NVFP4 experts; everything else large is Q8_0.
    Nvfp4,
}

impl Profile {
    fn parse(quant: &str) -> Result<Self> {
        Ok(match quant.to_ascii_lowercase().as_str() {
            "q8_0" => Self::Q8,
            "q4_k_m" => Self::Q4,
            "nvfp4" => Self::Nvfp4,
            _ => anyhow::bail!("Inkling has no {quant} conversion; use --quant q8_0, q4_k_m or nvfp4"),
        })
    }

    fn file_type(self) -> u32 {
        match self {
            Self::Q8 => 7,
            Self::Q4 => 15,
            Self::Nvfp4 => 39,
        }
    }

    /// Storage of a large matrix that does not stay NVFP4.
    fn matrix(self, width: usize) -> GgmlType {
        if self == Self::Q4 && width % GgmlType::Q4_K.block_size() == 0 {
            GgmlType::Q4_K
        } else {
            GgmlType::Q8_0
        }
    }
}

fn metadata(root: &Path, profile: Profile) -> Result<Metadata> {
    use M::{ArrayBool, ArrayU32, Bool, String as Text, F32, U32};
    let mut fields = vec![
        ("general.architecture", Text("inkling2_loop".into())),
        ("general.name", Text("Inkling 2 Mini".into())),
        ("general.file_type", U32(profile.file_type())),
        ("general.quantization_version", U32(2)),
        ("inkling2_loop.block_count", U32(24)),
        ("inkling2_loop.context_length", U32(1048576)),
        ("inkling2_loop.embedding_length", U32(2304)),
        ("inkling2_loop.feed_forward_length", U32(1152)),
        ("inkling2_loop.attention.head_count", ArrayU32(vec![24; 24])),
        (
            "inkling2_loop.attention.head_count_kv",
            ArrayU32(vec![8; 24]),
        ),
        ("inkling2_loop.attention.layer_norm_rms_epsilon", F32(1e-6)),
        ("inkling2_loop.expert_count", U32(128)),
        ("inkling2_loop.expert_used_count", U32(8)),
        ("inkling2_loop.attention.key_length", U32(128)),
        ("inkling2_loop.attention.value_length", U32(128)),
        ("inkling2_loop.vocab_size", U32(201024)),
        ("inkling2_loop.vocab_size_unpadded", U32(200058)),
        ("inkling2_loop.expert_feed_forward_length", U32(1152)),
        ("inkling2_loop.attention.key_length_swa", U32(128)),
        ("inkling2_loop.attention.value_length_swa", U32(128)),
        ("inkling2_loop.rope.dimension_count", U32(0)),
        ("inkling2_loop.attention.sliding_window", U32(1024)),
        (
            "inkling2_loop.attention.sliding_window_pattern",
            ArrayBool(
                (0..24)
                    .map(|l| !crate::arch::entries::inkling2_loop::GLOBAL.contains(&l))
                    .collect(),
            ),
        ),
        ("inkling2_loop.shortconv.l_cache", U32(4)),
        ("inkling2_loop.expert_weights_scale", F32(8.)),
        ("inkling2_loop.activation.situ_beta", F32(4.)),
        ("inkling2_loop.activation.situ_linear_beta", F32(25.)),
        ("inkling2_loop.attn_res.block_size", U32(6)),
        ("inkling2_loop.final_logit_softcapping", F32(30.)),
        ("inkling2_loop.attention.relative_length", U32(16)),
        ("inkling2_loop.attention.relative_extent", U32(1024)),
        ("inkling2_loop.attention.qk_clip", F32(22.627_417)),
        ("inkling2_loop.attention.relative_clip", F32(8.)),
        ("inkling2_loop.attention.log_scale_floor", U32(8192)),
        ("inkling2_loop.attention.log_scale_alpha", F32(0.1)),
        ("inkling2_loop.loop.start", U32(6)),
        ("inkling2_loop.loop.end", U32(18)),
        ("inkling2_loop.loop.count", U32(3)),
        ("inkling2_loop.loop.gate_rank", U32(64)),
        ("inkling2_loop.loop.varying", Bool(false)),
    ];
    // The source assets are conversion inputs, never runtime dependencies or
    // private-format admission markers in this ordinary public artifact.
    fields.extend(InklingTokenizer::public_gguf_metadata(root)?);
    fields.extend([
        ("tokenizer.ggml.add_eos_token", Bool(false)),
        ("tokenizer.ggml.clean_spaces", Bool(false)),
    ]);
    Ok(fields)
}

fn writer<W: Write + Seek>(
    sink: W,
    fields: &Metadata,
    entries: &[plan::Entry<'_>],
) -> Result<GgufWriter<W>> {
    let mut writer = GgufWriter::new(sink);
    writer.write_header(entries.len() as u64, fields.len() as u64)?;
    for (key, value) in fields {
        writer.write_metadata_kv(key, value)?;
    }
    for entry in entries {
        writer.reserve_tensor_info(&entry.name, &entry.dims, entry.kind)?;
    }
    writer.pad_to_alignment()?;
    Ok(writer)
}

/// Export the local raw checkpoint using standard storage spellings; see
/// [`Profile`]. MXFP8 experts are always re-encoded (wire 43 is not public
/// MXFP8). Controls, norms, taps, router and small data use F32.
/// Returns the planned file size.
/// Optional vision and drafter files are not read or required by this text writer.
pub(crate) fn convert_public(
    root: &Path,
    quant: &str,
    output: &Path,
    text_only: bool,
    dry_run: bool,
) -> Result<u64> {
    ensure!(
        std::env::var("HF2Q_UNSAFE_EXPERIMENTS").as_deref() == Ok("1"),
        "Inkling conversion requires HF2Q_UNSAFE_EXPERIMENTS=1"
    );
    let profile = Profile::parse(quant)?;
    ensure!(
        root.is_dir(),
        "Inkling public export requires a local HF checkpoint"
    );
    ensure!(
        !output.try_exists()? && std::fs::symlink_metadata(output).is_err(),
        "output already exists: {}",
        output.display()
    );
    let (catalog, source) = open_text_checkpoint(root)?;
    let entries = plan::plan(&catalog, profile)?;
    let fields = metadata(root, profile)?;
    let header = writer(Cursor::new(Vec::new()), &fields, &entries)?.planned_header()?;
    let bytes = header.len() as u64
        + entries
            .iter()
            .map(|entry| entry.bytes().next_multiple_of(32))
            .sum::<u64>();
    let kept = entries.iter().filter(|entry| entry.kind == GgmlType::NVFP4);
    let kept_bytes = kept.clone().map(plan::Entry::bytes).sum::<u64>();
    eprintln!("hf2q convert: Inkling 2 Mini {quant}, {:.1} GB", bytes as f64 / 1e9);
    if kept_bytes > 0 {
        eprintln!(
            "hf2q convert: {} expert matrices ({:.1} GB) keep the 4-bit NVFP4 form they have in the source; they are not converted again",
            kept.count(),
            kept_bytes as f64 / 1e9
        );
    }
    if !text_only {
        eprintln!("hf2q convert: this file holds the text model; the vision projector and drafter are not included");
    }
    if dry_run {
        return Ok(bytes);
    }
    check_conversion_output_preflight(crate::arch::entries::inkling2_loop::REPO, output, bytes)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let staged = tempfile::NamedTempFile::new_in(parent)?;
    let mut writer = writer(staged.as_file().try_clone()?, &fields, &entries)?;
    stream::stream(&entries, &source, &mut writer)?;
    writer.finalize()?;
    let file = writer.into_inner();
    file.sync_all()?;
    ensure!(
        file.metadata()?.len() == bytes,
        "public GGUF extent differs from plan"
    );
    ensure!(
        source.file.is_stable()?,
        "Inkling source changed while streaming"
    );
    staged
        .persist_noclobber(output)
        .map_err(|error| error.error)
        .with_context(|| format!("publishing {}", output.display()))?;
    File::open(parent)?.sync_all()?;
    eprintln!("published {}", output.display());
    Ok(bytes)
}

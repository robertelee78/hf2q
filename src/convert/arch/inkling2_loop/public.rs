//! Ordinary peer-readable text GGUF. C2's operand-preserving bundle is separate.
use std::fs::File;
use std::io::{Cursor, Seek, Write};
use std::path::{Path, PathBuf};

use crate::backends::gguf::{types::MetaValue as M, writer::GgufWriter};
use crate::convert::source_reader::{
    inkling2_loop::{open_drafter, open_text_checkpoint}, shards::Shards,
};
use crate::core::inkling_encoding::InklingTokenizer;
use crate::core::paired_artifact::ConversionOperationLocks;
use crate::input::hf_download::check_conversion_output_preflight;
use crate::quantize::ggml_quants::standard_policy::{
    HParams, LlmType, QsState, StandardPolicy, TensorCategory,
};
use crate::quantize::ggml_quants::tensor_ref::{ArchName, SourceDtype, TensorRef};
use crate::quantize::ggml_quants::{ftype::GgufFtype, GgmlType};
use anyhow::{ensure, Context, Result};

mod drafter;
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
    /// Every expert and large dense matrix is re-encoded in the mix that
    /// other converters use for this type.
    Standard(GgufFtype),
}

const TYPES: &str = "bf16, q8_0, q6_k, q5_k_m, q5_k_s, nvfp4, q4_k_m, q4_k_s, q4_0, iq4_nl or iq4_xs";

impl Profile {
    fn parse(quant: &str) -> Result<Self> {
        let name = quant.to_ascii_lowercase().replace('-', "_");
        let name = name.strip_prefix("ud_").unwrap_or(&name);
        Ok(match name {
            "q8_0" => Self::Q8,
            "q4_k_m" => Self::Q4,
            "nvfp4" => Self::Nvfp4,
            "bf16" | "q6_k" | "q5_k_m" | "q5_k_s" | "q4_k_s" | "q4_0" | "iq4_nl" | "iq4_xs" => {
                Self::Standard(GgufFtype::from_name(name).context("unknown file type")?)
            }
            _ if name.ends_with("_xl") => {
                let nearest = match name {
                    "q8_k_xl" => "q8_0",
                    "q6_k_xl" => "q6_k",
                    "q5_k_xl" => "q5_k_m",
                    "q4_k_xl" => "nvfp4",
                    _ => "q4_k_m",
                };
                anyhow::bail!(
                    "{quant} is a mix that its publisher chose by hand, not a standard type; the nearest type hf2q writes for Inkling is --quant {nearest}"
                )
            }
            _ => anyhow::bail!("hf2q does not convert Inkling to {quant}; use --quant {TYPES}"),
        })
    }

    fn file_type(self) -> u32 {
        match self {
            Self::Q8 => 7,
            Self::Q4 => 15,
            Self::Nvfp4 => 39,
            Self::Standard(ftype) => ftype as u32,
        }
    }

    /// Storage of a large matrix that does not stay NVFP4.
    fn matrix(self, name: &str, dims: &[u64], imatrix: bool) -> Result<GgmlType> {
        let width = dims[0] as usize;
        Ok(match self {
            // The output matrix is the most sensitive one.
            Self::Q4 if name != "output.weight" && width % GgmlType::Q4_K.block_size() == 0 => {
                GgmlType::Q4_K
            }
            Self::Standard(GgufFtype::BF16) => GgmlType::BF16,
            Self::Standard(ftype) => standard(ftype, name, dims, imatrix)?,
            _ => GgmlType::Q8_0,
        })
    }
}

fn standard(ftype: GgufFtype, name: &str, dims: &[u64], imatrix: bool) -> Result<GgmlType> {
    let layer = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split('.').next())
        .map(str::parse::<usize>)
        .transpose()?;
    // The recipe asks only whether the architecture is Falcon.
    let arch = ArchName::Llama3;
    // It counts 24 layers, and 12 of them again for each of two more passes.
    let visits = 48;
    let hparams = HParams { n_expert: 128, n_head: 24, n_head_kv: 8, n_layer: visits, n_mtp_layers: 0 };
    let mut state = QsState::new(ftype, arch, LlmType::Other, hparams);
    state.has_tied_embeddings = false;
    state.has_imatrix = imatrix;
    state.n_attention_wv = 24;
    state.n_ffn_down = visits as i32;
    state.n_ffn_gate = visits as i32;
    state.n_ffn_up = visits as i32;
    // Every layer has one matrix of each kind, so the layer is the count.
    state.i_attention_wv = layer.unwrap_or(0) as i32;
    state.i_ffn_down = state.i_attention_wv;
    let shape = dims.iter().map(|&n| n as usize).collect::<Vec<_>>();
    let tensor = TensorRef { name, shape: &shape, source_dtype: SourceDtype::BF16, arch, layer_index: layer };
    Ok(StandardPolicy::new().target_for(&mut state, &tensor, TensorCategory::classify(name))?)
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
/// Unless `text_only`, the vision projector goes to a second file beside the
/// model, `NAME-mmproj.gguf`. The source's own drafter goes to
/// `dspark-NAME.gguf`; without a usable one the model is still written.
/// Returns the planned size of all files.
/// Optional vision and drafter files are not read or required by this text writer.
pub(crate) fn convert_public(
    root: &Path,
    quant: &str,
    output: &Path,
    origin: Option<&str>,
    drafter_problem: Option<&str>,
    imatrix: Option<&Path>,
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
    let (catalog, source, vision) = open_text_checkpoint(root, !text_only)?;
    let stem = output.file_stem().context("the output has no file name")?.to_string_lossy();
    let mut members = Vec::new();
    // The model is published last, so it never appears without the others.
    if vision {
        members.push(Member::new(
            output.with_file_name(format!("{stem}-mmproj.gguf")),
            projector_metadata(),
            plan::projector(&catalog)?,
            None,
            Importance::new(),
        )?);
    }
    let drafter = || -> Result<Option<Member<'_>>> {
        let Some(shards) = open_drafter(root, &catalog)? else {
            return Ok(None);
        };
        Member::new(
            output.with_file_name(format!("dspark-{stem}.gguf")),
            drafter::metadata(root)?,
            drafter::plan(&catalog)?,
            Some(shards),
            Importance::new(),
        )
        .map(Some)
    };
    let mut problem = drafter_problem.map(str::to_owned);
    let mut no_drafter = false;
    if problem.is_none() {
        match drafter() {
            Ok(Some(member)) => members.push(member),
            Ok(None) => no_drafter = true,
            Err(error) => problem = Some(format!("{error:#}")),
        }
    }
    // Said last, where it is seen.
    let report = |problem: Option<String>| {
        let tense = if dry_run { "will be" } else { "was" };
        if let Some(problem) = problem {
            // Download errors go on with general advice.
            let problem = problem.lines().next().unwrap_or_default();
            eprintln!(
                "hf2q convert: no drafter {tense} written: {}. The model works without it, but slower. To try again: {}",
                problem.trim_end_matches('.'),
                again(root, origin, quant, output, imatrix, text_only)
            );
        } else if no_drafter {
            eprintln!("hf2q convert: no drafter {tense} written: the source has none");
        }
    };
    let entries = plan::plan(&catalog, profile, imatrix.is_some())?;
    let mut fields = metadata(root, profile)?;
    let mut weights = Importance::new();
    if let Some(path) = imatrix {
        weights = importance(path, &entries, &mut fields)?;
    }
    members.push(Member::new(output.to_owned(), fields, entries, None, weights)?);
    let bytes = members.iter().map(|member| member.bytes).sum::<u64>();
    // One writer per file, together with the other conversions. A second run
    // waits here and then finds the outputs below.
    let _locks = (!dry_run)
        .then(|| ConversionOperationLocks::exclusive(members.iter().map(|m| m.path.clone())))
        .transpose()?;
    for member in &members {
        ensure!(
            std::fs::symlink_metadata(&member.path).is_err(),
            "output already exists: {}; delete it or choose another --output name",
            member.path.display()
        );
        eprintln!("hf2q convert: {} {:.1} GB", member.path.display(), member.bytes as f64 / 1e9);
    }
    let kept = members
        .iter()
        .flat_map(|member| &member.entries)
        .filter(|entry| entry.kind == GgmlType::NVFP4);
    let count = kept.clone().count();
    if count > 0 {
        eprintln!(
            "hf2q convert: {count} expert matrices ({:.1} GB) keep the 4-bit NVFP4 form they have in the source; they are not converted again",
            kept.map(plan::Entry::bytes).sum::<u64>() as f64 / 1e9
        );
    }
    if profile == Profile::Q8 {
        eprintln!(
            "hf2q convert: nvfp4 is 10 GB smaller and was nearly identical to q8_0 in our test, because the source stores most experts in 4 bits"
        );
    }
    if !text_only && !vision {
        eprintln!("hf2q convert: the source has no vision tensors; the model will not read pictures");
    }
    if dry_run {
        report(problem);
        return Ok(bytes);
    }
    check_conversion_output_preflight(crate::arch::entries::inkling2_loop::REPO, output, bytes)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    // Nothing gets its final name before every file is complete on disk.
    let mut staged = Vec::new();
    for member in &members {
        match member.write(parent, &source) {
            Ok(file) => staged.push((file, member)),
            Err(error) if member.drafter.is_some() => {
                problem = Some(format!("{error:#}"))
            }
            Err(error) => return Err(error),
        }
    }
    source.check_stable()?;
    for (file, member) in staged {
        let path = member.path.display();
        match crate::core::no_replace::persist_no_replace(file.into_temp_path(), &member.path) {
            Ok(_) => eprintln!("published {path}"),
            Err(error) if member.drafter.is_some() => {
                problem = Some(format!("publishing {path}: {}", error.error))
            }
            Err(error) => return Err(error.error).with_context(|| format!("publishing {path}")),
        }
    }
    File::open(parent)?.sync_all()?;
    report(problem);
    Ok(bytes)
}

/// The command that converts the same source again, to names that are free.
fn again(
    root: &Path,
    origin: Option<&str>,
    quant: &str,
    output: &Path,
    imatrix: Option<&Path>,
    text_only: bool,
) -> String {
    let quote = |text: String| {
        let plain = |c: char| c.is_ascii_alphanumeric() || "/._-@+=:".contains(c);
        if text.chars().all(plain) {
            text
        } else {
            format!("'{}'", text.replace('\'', "'\\''"))
        }
    };
    let stem = output.file_stem().unwrap_or_default().to_string_lossy();
    let free = (2..)
        .map(|n| format!("{stem}-{n}"))
        .find(|name| {
            [format!("{name}.gguf"), format!("{name}-mmproj.gguf"), format!("dspark-{name}.gguf")]
                .iter()
                .all(|file| std::fs::symlink_metadata(output.with_file_name(file)).is_err())
        })
        .unwrap_or_default();
    format!(
        "HF2Q_UNSAFE_EXPERIMENTS=1 hf2q convert {} --quant {quant} -o {}{}{}",
        quote(origin.map_or_else(|| root.display().to_string(), str::to_owned)),
        quote(output.with_file_name(format!("{free}.gguf")).display().to_string()),
        imatrix.map(|path| format!(" --imatrix {}", quote(path.display().to_string()))).unwrap_or_default(),
        if text_only { " --text-only" } else { "" },
    )
}

/// The weights of an imatrix by tensor name, one row or one row per expert.
type Importance = std::collections::HashMap<String, Vec<f32>>;

/// Use any imatrix whose tensors have the names and widths of this model.
fn importance(path: &Path, entries: &[plan::Entry<'_>], fields: &mut Metadata) -> Result<Importance> {
    use crate::quantize::imatrix::{third_party, AccumulatorRegistry, ImatrixData};
    let mut data = ImatrixData::load_from_path(path)?;
    // Some converters use the source's names for the loop gates.
    let mut renamed = AccumulatorRegistry::new();
    for (name, bank) in data.loaded.registry.iter() {
        let mut bank = bank.clone();
        if !entries.iter().any(|entry| entry.name == name) {
            bank.name = public_tensor_name(name);
        }
        renamed.insert_completed(bank)?;
    }
    data.loaded.registry = renamed;
    let targets = entries
        .iter()
        .map(|entry| third_party::ImatrixTarget {
            name: entry.name.clone(),
            n_per_row: entry.dims[0] as usize,
            n_mat: entry.dims.get(2).map_or(1, |&n| n as usize),
        })
        .collect::<Vec<_>>();
    third_party::validate_targets(&data, &targets)?;
    let mut weights = Importance::new();
    let mut users = 0;
    for entry in entries.iter().filter(|entry| entry.kind.consumes_importance()) {
        users += 1;
        if let Some(bank) = data.loaded.accumulator(&entry.name) {
            weights.insert(entry.name.clone(), bank.importance());
        }
    }
    if users == 0 {
        eprintln!("hf2q convert: the imatrix changes nothing, because this type does not use one");
    } else {
        eprintln!(
            "hf2q convert: the imatrix covers {} of the {users} matrices that use one",
            weights.len()
        );
    }
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    fields.extend([
        ("quantize.imatrix.file", M::String(file.into_owned())),
        ("quantize.imatrix.dataset", M::String(data.loaded.datasets.join(", "))),
        ("quantize.imatrix.entries_count", M::U32(data.tensor_pair_count() as u32)),
        ("quantize.imatrix.chunks_count", M::U32(data.loaded.chunk_count)),
    ]);
    Ok(weights)
}

/// One GGUF file of the conversion.
struct Member<'a> {
    path: PathBuf,
    fields: Metadata,
    entries: Vec<plan::Entry<'a>>,
    bytes: u64,
    /// Where the tensors of the drafter come from; the others are the model's.
    drafter: Option<Shards>,
    importance: Importance,
}

impl<'a> Member<'a> {
    fn new(path: PathBuf, fields: Metadata, entries: Vec<plan::Entry<'a>>, drafter: Option<Shards>, importance: Importance) -> Result<Self> {
        let header = writer(Cursor::new(Vec::new()), &fields, &entries)?.planned_header()?;
        let payload = entries
            .iter()
            .map(|entry| entry.bytes().next_multiple_of(32))
            .sum::<u64>();
        Ok(Self {
            path,
            fields,
            entries,
            bytes: header.len() as u64 + payload,
            drafter,
            importance,
        })
    }

    fn write(&self, parent: &Path, source: &Shards) -> Result<tempfile::NamedTempFile> {
        let staged = tempfile::NamedTempFile::new_in(parent)?;
        let mut writer = writer(staged.as_file().try_clone()?, &self.fields, &self.entries)?;
        let shards = self.drafter.as_ref().unwrap_or(source);
        stream::stream(&self.entries, &self.importance, shards, source, &mut writer)?;
        shards.check_stable()?;
        writer.finalize()?;
        let file = writer.into_inner();
        file.sync_all()?;
        ensure!(
            file.metadata()?.len() == self.bytes,
            "{}: size differs from the plan",
            self.path.display()
        );
        Ok(staged)
    }
}

/// The layout of the publisher-independent `clip` projector files.
fn projector_metadata() -> Metadata {
    use M::{ArrayF32, Bool, String as Text, F32, U32};
    vec![
        ("general.architecture", Text("clip".into())),
        ("general.type", Text("mmproj".into())),
        ("general.name", Text("Inkling 2 Mini".into())),
        ("general.file_type", U32(32)),
        ("general.quantization_version", U32(2)),
        ("clip.has_vision_encoder", Bool(true)),
        ("clip.vision.projector_type", Text("inkling2v".into())),
        ("clip.vision.projection_dim", U32(2304)),
        ("clip.vision.image_size", U32(640)),
        ("clip.vision.patch_size", U32(20)),
        ("clip.vision.embedding_length", U32(1024)),
        ("clip.vision.feed_forward_length", U32(4096)),
        ("clip.vision.block_count", U32(23)),
        ("clip.vision.attention.head_count", U32(16)),
        ("clip.vision.attention.layer_norm_epsilon", F32(1e-5)),
        ("clip.vision.spatial_merge_size", U32(2)),
        ("clip.vision.image_mean", ArrayF32(vec![0.5; 3])),
        ("clip.vision.image_std", ArrayF32(vec![0.5; 3])),
    ]
}

//! What this build can run: one check of a GGUF header, one plain answer.
//!
//! `hf2q info`, `hf2q serve` and the Hub resolver all ask here, so a file gets
//! the same verdict and the same reason wherever it is met. The answer comes
//! from the tensors: a filename or publisher label grants no capability. A
//! notice is one line about an extra that will not be used; it never stops
//! the model.

use anyhow::{anyhow, bail, ensure, Context, Result};
use mlx_native::gguf::{GgufFile, MetadataValue};
use std::path::Path;

type Admission = fn(&GgufFile) -> Result<Vec<String>>;

pub(crate) struct RuntimeContract {
    pub(crate) architecture: &'static str,
    /// Header check before a transfer: can this build run these contents?
    /// One file and a complete split set are the same model.
    admission: Admission,
    /// The V4.1 engine makes this check itself, with its companions, for
    /// `info` and `serve` alike.
    engine_checks: bool,
}

const CONTRACTS: &[RuntimeContract] = &[
    RuntimeContract {
        architecture: "gemma4",
        admission: super::models::gemma4::admission::validate,
        engine_checks: false,
    },
    RuntimeContract {
        architecture: "qwen35",
        admission: super::models::qwen35::admission::validate,
        engine_checks: false,
    },
    RuntimeContract {
        architecture: "qwen35moe",
        admission: super::models::qwen35::admission::validate,
        engine_checks: false,
    },
    RuntimeContract {
        architecture: "deepseek4",
        admission: super::models::deepseek4::admission::validate_0731,
        engine_checks: false,
    },
    RuntimeContract {
        architecture: super::models::deepseek4::ARCH_DEEPSEEK41,
        admission: |gguf| super::models::deepseek4::admission::validate(gguf).map(|()| Vec::new()),
        engine_checks: true,
    },
    RuntimeContract {
        architecture: crate::arch::entries::qwen4exp::ENTRY.arch,
        admission: super::models::qwen4exp::files::validate,
        engine_checks: false,
    },
    RuntimeContract {
        architecture: crate::arch::entries::inkling2_loop::ENTRY.arch,
        admission: |gguf| super::models::inkling2_loop::forward::validate_public(gguf).map(|()| Vec::new()),
        engine_checks: false,
    },
];

pub(crate) fn runtime_contract(architecture: &str) -> Option<&'static RuntimeContract> {
    CONTRACTS
        .iter()
        .find(|entry| entry.architecture == architecture)
}

/// The contract of a model file, or what the file is instead.
fn contract(gguf: &GgufFile) -> Result<&'static RuntimeContract> {
    if let Some(kind) = not_a_model(gguf) {
        bail!("{kind}");
    }
    let architecture = gguf.metadata_string("general.architecture").unwrap_or("");
    ensure!(
        !architecture.is_empty(),
        "the file does not say which model it holds (general.architecture is missing)"
    );
    plain_weights(gguf)?;
    if architecture == crate::arch::entries::qwen4exp::ENTRY.arch {
        crate::serve::qwen4_admission::check_gate()?;
    } else {
        crate::serve::qwen4_admission::require_ordinary_arch(Some(architecture))?;
    }
    runtime_contract(architecture).ok_or_else(|| {
        let known: Vec<_> = CONTRACTS.iter().map(|entry| entry.architecture).collect();
        anyhow!(
            "hf2q does not implement {architecture:?} models; it runs {}",
            known.join(", ")
        )
    })
}

/// Some publishers store matrices rotated, and the runtime must rotate each
/// input to match. The tensors look ordinary, so without this check the model
/// would load and answer wrongly.
pub(crate) fn plain_weights(gguf: &GgufFile) -> Result<()> {
    let has = |key: &str| gguf.metadata(key).is_some();
    let names_weights =
        has("prism.hadamard.weight_names") || has("prism.hadamard.inverse_weight_names");
    if !names_weights && !has("prism.hadamard.version") {
        return Ok(());
    }
    let block = gguf
        .metadata("prism.hadamard.block_size")
        .and_then(|value| value.as_u32());
    let signs = gguf
        .metadata_string("prism.hadamard.sign_mode")
        .unwrap_or("not given");
    // Blocks of one value without signs change nothing.
    ensure!(
        block == Some(1) && signs == "identity",
        "the weights are stored rotated (prism.hadamard.*, sign mode {signs}), and hf2q cannot undo that yet; use a file of this model without the rotation"
    );
    Ok(())
}

/// Refuse a file that the shared engine cannot load, before its settings are
/// read. Qwen4 has a server of its own.
pub(crate) fn require_model(gguf: &GgufFile) -> Result<()> {
    let contract = contract(gguf)?;
    crate::serve::qwen4_admission::require_ordinary_arch(Some(contract.architecture))
}

/// The check before any weight is read. The result lists the extras that will
/// not be used, one line each.
pub(crate) fn check(gguf: &GgufFile) -> Result<Vec<String>> {
    let contract = contract(gguf)?;
    check_extents(gguf)?;
    if contract.engine_checks {
        return Ok(Vec::new());
    }
    (contract.admission)(gguf)
}

/// `gguf` is one file or a merged split set, of which only the header has
/// been fetched.
pub(crate) fn validate_hosted(gguf: &GgufFile) -> Result<()> {
    (contract(gguf)?.admission)(gguf)?;
    embedded_tokenizer(gguf)
}

/// The tokenizer that a load would use, for `info` and `serve` alike.
pub(crate) fn check_tokenizer(gguf: &GgufFile, model: &Path, named: Option<&Path>) -> Result<()> {
    let file = match gguf.metadata_string("general.architecture") {
        Some("gemma4") => crate::serve::api::engine::gemma4_tokenizer_file(model, named),
        Some("deepseek4") => named.map(Path::to_owned),
        _ => return Ok(()),
    };
    match file {
        Some(file) => tokenizers::Tokenizer::from_file(&file)
            .map(drop)
            .map_err(|error| anyhow!("load tokenizer {}: {error}", file.display())),
        None => embedded_tokenizer(gguf),
    }
}

/// The other families check theirs with the tensors.
fn embedded_tokenizer(gguf: &GgufFile) -> Result<()> {
    use super::models::{deepseek4, gemma4};
    match gguf.metadata_string("general.architecture") {
        Some("gemma4") => gemma4::tokenizer::build_tokenizer_from_gguf(gguf).map(drop),
        Some("deepseek4") => deepseek4::tokenizer::build_tokenizer_from_gguf(gguf).map(drop),
        _ => Ok(()),
    }
    .context("the embedded tokenizer cannot be used")
}

/// Companion files are published beside models and under any name. Only their
/// tensors tell.
pub(crate) fn not_a_model(gguf: &GgufFile) -> Option<&'static str> {
    let has = |name: &str| gguf.tensor_info(name).is_some();
    if has("markov_w1.weight") && has("fc.weight") {
        return Some("this is a DSpark drafter, not a model; keep it beside its model and serve the model");
    }
    if has("fc.weight") && has("enc.output_norm.weight") {
        return Some("this is a DFlash drafter, not a model; serve the model it was made for");
    }
    if has("nextn.pre_projection.weight") && has("nextn.post_projection.weight") {
        return Some("this is a Gemma drafter, not a model; serve the model it was made for");
    }
    let names = gguf.tensor_names();
    let any = |test: fn(&str) -> bool| names.iter().any(|name| test(name));
    if any(|name| name.starts_with("blk.0.")) {
        return None;
    }
    if any(|name| name.contains(".nextn.")) {
        return Some("this holds only MTP draft layers, not a model; serve the model it was made for");
    }
    if any(|name| name.starts_with("v.") || name.starts_with("mm.")) {
        return Some("this is a vision projector, not a model; serve its text model and name this file with --mmproj");
    }
    (names.len() == 1 && has(super::gguf_storage::ENGRAM_TENSOR))
        .then_some("this holds only the Engram table of a DeepSeek V4.1 model; keep it beside the model and serve the model")
}

/// Every tensor lies inside its file. Damage inside a tensor shows only when
/// the weights are read.
pub(crate) fn check_extents(gguf: &GgufFile) -> Result<()> {
    ensure!(gguf.tensor_count() > 0, "the GGUF holds no tensors");
    for name in gguf.tensor_names() {
        let info = gguf
            .tensor_info(name)
            .ok_or_else(|| anyhow!("tensor directory entry {name:?} cannot be read"))?;
        ensure!(
            !info.shape.is_empty() && info.shape.iter().all(|dimension| *dimension > 0),
            "tensor {name:?} has invalid shape {:?}",
            info.shape
        );
        ensure!(info.byte_len > 0, "tensor {name:?} has zero encoded bytes");
        let shard = gguf
            .shard_info(info.shard_index)
            .ok_or_else(|| anyhow!("tensor {name:?} references a missing shard"))?;
        let end = shard
            .tensor_data_offset
            .checked_add(info.offset)
            .and_then(|start| start.checked_add(info.byte_len as u64))
            .ok_or_else(|| anyhow!("tensor {name:?} file range overflows u64"))?;
        ensure!(
            end <= shard.file_len,
            "the file is incomplete: tensor {name:?} ends at byte {end}, beyond shard {} ({} bytes)",
            info.shard_index + 1,
            shard.file_len
        );
    }
    Ok(())
}

/// The kind of a metadata value, in the format's own words.
pub(crate) fn value_kind(value: &MetadataValue) -> &'static str {
    match value {
        MetadataValue::Uint8(_) => "u8",
        MetadataValue::Int8(_) => "i8",
        MetadataValue::Uint16(_) => "u16",
        MetadataValue::Int16(_) => "i16",
        MetadataValue::Uint32(_) => "u32",
        MetadataValue::Int32(_) => "i32",
        MetadataValue::Uint64(_) => "u64",
        MetadataValue::Int64(_) => "i64",
        MetadataValue::Float32(_) => "f32",
        MetadataValue::Float64(_) => "f64",
        MetadataValue::Bool(_) => "bool",
        MetadataValue::String(_) => "string",
        MetadataValue::Array(_) => "array",
    }
}

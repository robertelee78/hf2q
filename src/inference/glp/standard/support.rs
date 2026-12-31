//! Every reason hf2q cannot run an upstream GLP file on one model, at once.
use super::wire::{self, Value, Wire};
use super::{semantics, Error, StandardGlp};
use crate::inference::glp::GlpVector;
use anyhow::{Context, Result};
use mlx_native::gguf::GgufFile;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// The parts of a model a GLP file has to fit.
pub(crate) struct Geometry {
    pub architecture: String,
    pub layers: u32,
    pub hidden: u32,
    pub streams: u32,
}

pub(crate) const NOT_STEERED: &str = "hf2q does not steer this model family yet";

pub(crate) const MALFORMED: &str = "the file does not follow the GLP format";

impl Geometry {
    /// Reads configuration metadata only. `None` for a family hf2q does not steer.
    pub fn of(gguf: &GgufFile) -> Result<Option<Self>> {
        let architecture = gguf
            .metadata_string("general.architecture")
            .context("the model is missing general.architecture")?;
        let (layers, hidden, streams) = match architecture {
            "qwen35" | "qwen35moe" => {
                let config =
                    crate::inference::models::qwen35::model::Qwen35Model::load_config_only(gguf)?;
                (config.num_hidden_layers, config.hidden_size, 1)
            }
            "gemma4" => {
                let config = crate::serve::config::Gemma4Config::from_gguf(gguf)?;
                (
                    config.num_hidden_layers.try_into()?,
                    config.hidden_size.try_into()?,
                    1,
                )
            }
            "deepseek4" | "deepseek41" => {
                let config =
                    crate::inference::models::deepseek4::Deepseek4Model::load_config_only(gguf)?;
                (
                    config.num_hidden_layers,
                    config.hidden_size,
                    config.hyper_connection_count,
                )
            }
            // The only geometry the Qwen4 loader accepts.
            "qwen4exp" => (crate::input::config_parser::qwen4::LAYERS as u32, 2048, 4),
            _ => return Ok(None),
        };
        Ok(Some(Self {
            architecture: architecture.to_owned(),
            layers,
            hidden,
            streams,
        }))
    }
}

fn text<'a>(wire: &'a Wire, key: &str) -> Option<&'a str> {
    match wire.metadata.get(key) {
        Some(Value::Str(value)) => Some(value),
        _ => None,
    }
}

/// A value from the file as a client may see it: a word of the format or nothing.
fn word(value: &str) -> &str {
    let known = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '.');
    if value.len() <= 40 && value.chars().all(known) { value } else { "(not a GLP value)" }
}

fn uint(wire: &Wire, key: &str) -> Option<u32> {
    match wire.metadata.get(key) {
        Some(Value::U32(value)) => Some(*value),
        _ => None,
    }
}

/// Keys of format versions 1-4 that change or describe the steering.
const KNOWN: &[&str] = &[
    "glp.alpha_default",
    "glp.base_model",
    "glp.base_revision",
    "glp.clamp",
    "glp.clamp_tau",
    "glp.content_sha256",
    "glp.contrast",
    "glp.derived_at",
    "glp.dir_scales",
    "glp.dose_cos",
    "glp.hook_point",
    "glp.layer_biases",
    "glp.layer_ids_zero_based",
    "glp.layer_scales",
    "glp.layer_taus",
    "glp.method",
    "glp.mode",
    "glp.orientation_margin",
    "glp.orthonormal",
    "glp.preserve_norm",
    "glp.probe_sha256",
    "glp.rank",
    "glp.resid_norm_median",
    "glp.spec_version",
    "glp.stream_convention",
    "glp.structure",
    "glp.validation",
];

/// The two names of the switch that gives a steered token its old length back.
/// The second is that of the control vectors GLP grew out of.
pub(crate) const KEEP_NORM: [&str; 2] = ["glp.preserve_norm", "controlvector.preserve_norm"];

/// Whether a file asks for the old length. `None`: no such key; `Some(None)`: it is
/// not a boolean.
pub(crate) fn keep_norm(declared: [Option<Option<bool>>; 2]) -> Result<bool, String> {
    if let Some(at) = declared.iter().position(|value| *value == Some(None)) {
        return Err(format!("{} must be a GGUF bool", KEEP_NORM[at]));
    }
    match declared.map(Option::flatten) {
        [Some(a), Some(b)] if a != b => Err(format!(
            "{}={a} and {}={b} contradict each other",
            KEEP_NORM[0], KEEP_NORM[1]
        )),
        values => Ok(values.contains(&Some(true))),
    }
}

/// [`keep_norm`] of a file's metadata.
pub(super) fn keeps_norm(metadata: &BTreeMap<String, Value>) -> Result<bool, String> {
    keep_norm(KEEP_NORM.map(|key| {
        metadata.get(key).map(|value| match value {
            Value::Bool(value) => Some(*value),
            _ => None,
        })
    }))
}

/// What no hf2q engine implements, whatever the model.
fn unimplemented(wire: &Wire) -> Vec<String> {
    let mut reasons = Vec::new();
    reasons.extend(keeps_norm(&wire.metadata).err());
    for key in ["glp.clamp_tau", "glp.layer_taus"] {
        if wire.metadata.contains_key(key) {
            reasons.push(format!("{key} (clamp thresholds)"));
        }
    }
    if let Some(version) = uint(wire, "glp.spec_version").filter(|version| *version > 4) {
        let new: Vec<_> = wire
            .metadata
            .keys()
            .filter(|key| key.starts_with("glp.") && !KNOWN.contains(&key.as_str()))
            .map(|key| word(key))
            .collect();
        reasons.push(format!(
            "format version {version} (new keys: {})",
            new.join(", ")
        ));
    }
    reasons
}

fn neutral_scales(values: &str) -> bool {
    values.split(',').all(|entry| {
        entry
            .rsplit(':')
            .next()
            .and_then(|v| v.trim().parse::<f32>().ok())
            == Some(1.0)
    })
}

/// What the plain one-direction engines (every family but Flash and Qwen4) lack.
fn beyond_one_direction(wire: &Wire) -> Vec<String> {
    let mut reasons = unimplemented(wire);
    if let Some(rank) = uint(wire, "glp.rank").filter(|rank| *rank != 1) {
        reasons.push(format!("glp.rank={rank} (several directions per layer)"));
    }
    if wire
        .tensors
        .iter()
        .any(|tensor| tensor.name.starts_with("probe."))
    {
        reasons.push("probe tensors (oblique projection)".into());
    }
    if let Some(clamp) = text(wire, "glp.clamp").filter(|clamp| *clamp != "none") {
        reasons.push(format!("glp.clamp={}", word(clamp)));
    }
    if wire.metadata.contains_key("glp.layer_biases") {
        reasons.push("glp.layer_biases".into());
    }
    for key in ["glp.dir_scales", "glp.layer_scales"] {
        if text(wire, key).is_some_and(|values| !neutral_scales(values)) {
            reasons.push(format!("{key} (separate doses)"));
        }
    }
    reasons
}

/// Guards the one-direction reader itself, for files newer than version 1.
pub(crate) fn require_one_direction(bytes: &[u8]) -> Result<(), Error> {
    let reasons = beyond_one_direction(&wire::parse(bytes)?);
    if reasons.is_empty() {
        return Ok(());
    }
    super::fail(format!(
        "this GLP file needs features hf2q lacks here: {}",
        reasons.join("; ")
    ))
}

/// Do the tensors still have the bytes the publisher hashed? Hashes cover the
/// directions, then the probes. Some publishers hash only the directions; that
/// is enough when a separate probe hash covers the rest.
fn damage(bytes: &[u8], wire: &Wire) -> Option<String> {
    let mut rows: BTreeMap<(bool, u32, u32), &[u8]> = BTreeMap::new();
    for tensor in &wire.tensors {
        let (kind, position) = tensor.name.split_once('.')?;
        let (layer, direction) = position.split_once('.').unwrap_or((position, "0"));
        let key = (
            kind == "probe",
            layer.parse().ok()?,
            direction.parse().ok()?,
        );
        rows.insert(key, &bytes[tensor.start..tensor.end]);
    }
    let hash = |keep: &dyn Fn(bool) -> bool| {
        let mut hash = Sha256::new();
        rows.iter()
            .filter(|((probe, ..), _)| keep(*probe))
            .for_each(|(_, raw)| hash.update(raw));
        hex::encode(hash.finalize())
    };
    let declared = |key| text(wire, key).map(str::to_ascii_lowercase);
    let probes = declared("glp.probe_sha256");
    if probes
        .as_ref()
        .is_some_and(|declared| *declared != hash(&|probe| probe))
    {
        return Some("damaged file: the probes do not match glp.probe_sha256".into());
    }
    let content = declared("glp.content_sha256")?;
    let intact =
        content == hash(&|_| true) || (probes.is_some() && content == hash(&|probe| !probe));
    (!intact).then(|| "damaged file: the directions do not match glp.content_sha256".into())
}

/// Empty when hf2q can run the file on this model. Errors only when the bytes
/// are not a readable GLP container at all. Clients see the result; what they
/// must not see goes to `private`.
pub(crate) fn problems(bytes: &[u8], model: &Geometry, private: &mut Vec<String>) -> Result<Vec<String>> {
    let wire = wire::parse(bytes)?;
    let flash = model.architecture == "deepseek41";
    let qwen4 = model.architecture == "qwen4exp";
    let mut reasons = if flash || qwen4 {
        unimplemented(&wire)
    } else {
        beyond_one_direction(&wire)
    };

    let hook = text(&wire, "glp.hook_point").unwrap_or("undeclared");
    let hooks: &[&str] = match model.architecture.as_str() {
        "deepseek41" => &["hc_fold_pre_engram"],
        "gemma4" => &["residual_stream_post_layer"],
        "qwen4exp" => &[
            "residual_stream_post_layer",
            "ffn_out_pre_residual",
            "hc_fold_pre_engram",
        ],
        _ => &["residual_stream_post_layer", "ffn_out_pre_residual"],
    };
    if !hooks.contains(&hook) {
        reasons.push(format!(
            "glp.hook_point={} (this model steers at {})",
            word(hook),
            hooks.join(" or ")
        ));
    }
    let mode = text(&wire, "glp.mode").unwrap_or("add");
    let residual_streams = if hook == "residual_stream_post_layer" {
        model.streams
    } else {
        1
    };
    let projects_only = if qwen4 {
        // The format defines this hook as a projection.
        hook == "hc_fold_pre_engram"
    } else {
        flash || residual_streams > 1
    };
    if mode == "add" && projects_only {
        reasons.push("glp.mode=add".into());
    }
    let stream = text(&wire, "glp.stream_convention");
    let width = wire.tensors[0].width as u64;
    let hidden = u64::from(model.hidden);
    // Directions as wide as all streams together act on them as one state.
    let joined = width == hidden * u64::from(model.streams)
        && match hook {
            "residual_stream_post_layer" => qwen4 && matches!(stream, None | Some("concat")),
            "hc_fold_pre_engram" => flash && stream == Some("concat"),
            _ => false,
        };
    // A V4 Flash file older than version 4 that declares nothing acts on each
    // stream by itself. The format's default is mean, but the publisher of such
    // files describes each stream. Mean itself has no kernel here.
    let each_stream = model.architecture == "deepseek4"
        && !wire.metadata.contains_key("glp.stream_convention")
        && width == hidden
        && uint(&wire, "glp.spec_version").is_some_and(|version| (1..4).contains(&version));
    let runs = match stream {
        _ if joined || each_stream => true,
        // The expert output has no streams to reduce.
        _ if qwen4 && hook == "ffn_out_pre_residual" => true,
        None | Some("mean") if qwen4 => true,
        Some("per_stream") if qwen4 => hook == "residual_stream_post_layer",
        Some(_) if qwen4 => false,
        None => flash || residual_streams == 1,
        Some("mean") => flash || residual_streams == 1,
        Some("single" | "concat") => !flash && residual_streams == 1,
        Some("per_stream") => !flash,
        Some(_) => false,
    };
    if !runs {
        // The format reads an undeclared convention as mean.
        reasons.push(format!(
            "glp.stream_convention={}",
            stream.map_or("mean (undeclared)", word)
        ));
    }
    if width != hidden && !joined && (flash || qwen4 || width != hidden * u64::from(residual_streams)) {
        reasons.push(format!(
            "directions of {width} values (this model has {hidden} per token)"
        ));
    }
    let layers: BTreeSet<_> = wire
        .tensors
        .iter()
        .filter_map(|tensor| tensor.name.strip_prefix("direction."))
        .filter_map(|position| position.split('.').next()?.parse::<u32>().ok())
        .collect();
    reasons.extend(semantics::layer_list(&wire.metadata, &layers).err());
    let outside: Vec<_> = layers.iter().filter(|layer| **layer == 0 || **layer >= model.layers).collect();
    if !outside.is_empty() {
        let outside: Vec<_> = outside.into_iter().map(u32::to_string).collect();
        reasons.push(format!(
            "directions for layer {} (hf2q steers layers 1 to {})",
            outside.join(", "),
            model.layers - 1
        ));
    }
    reasons.extend(damage(bytes, &wire));
    // The strict readers stop at their first complaint, so they only speak when
    // nothing above already explains it.
    if reasons.is_empty() {
        let error = if flash || qwen4 {
            let file = StandardGlp::from_bytes(bytes);
            if file.as_ref().is_ok_and(|file| {
                let covered = |layer| file.directions.iter().any(|row| row.coordinate.layer == layer);
                !file.layer_scales.keys().all(|&layer| covered(layer))
            }) {
                reasons.push("glp.layer_scales names a layer without directions".into());
            }
            file.err()
        } else {
            GlpVector::from_bytes(bytes).err()
        };
        if let Some(error) = error {
            reasons.push(MALFORMED.into());
            private.push(error.to_string());
        }
    }
    Ok(reasons)
}

/// The commit the publisher says the file was made for, if it is one.
pub(crate) fn declared_revision(bytes: &[u8]) -> Result<Option<String>> {
    let wire = wire::parse(bytes)?;
    Ok(["general.base_model.0.version", "glp.base_revision"]
        .iter()
        .filter_map(|key| text(&wire, key))
        .find(|own| own.len() == 40 && own.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_owned))
}

/// Names of the model the publisher says the file was made for. Empty when it
/// names no real model: nothing, "unknown", or a local build.
pub(crate) fn declared_base(bytes: &[u8]) -> Result<Vec<String>> {
    let wire = wire::parse(bytes)?;
    let zeros = |value: &str| !value.is_empty() && value.bytes().all(|b| b == b'0');
    let local = text(&wire, "general.base_model.0.organization") == Some("local")
        || text(&wire, "general.base_model.0.version").is_some_and(zeros);
    let names: Vec<_> = [
        "general.base_model.0.repo_url",
        "general.base_model.0.name",
        "glp.base_model",
    ]
    .iter()
    .filter_map(|key| text(&wire, key))
    .map(|value| {
        value
            .trim()
            .trim_end_matches('/')
            .trim_start_matches("https://huggingface.co/")
            .to_owned()
    })
    .filter(|value| !value.is_empty() && value != "unknown")
    .collect();
    Ok(if local { Vec::new() } else { names })
}

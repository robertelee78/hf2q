//! Portable upstream GLP v1–v4 inspection, pinned to Weightless b262569e.
//!
//! Format recognition is not execution admission. This representation never
//! converts to the native envelope or GlpVector, and does not allocate a device.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};

pub use super::reader::GlpError as Error;
mod semantics;
pub(crate) mod support;
mod wire;

pub const MAX_FILE_BYTES: usize = 72 * 1024 * 1024;
pub const SPECIFICATION: &str = "https://github.com/msuiche/weightless/blob/b262569eb3b7d6cc89887f5358b3231e894927a2/docs/spec/GLP.md";

pub(super) fn fail<T>(message: impl Into<String>) -> Result<T, Error> {
    Err(Error::Conformance(message.into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Add,
    Project,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Hook {
    ResidualStreamPostLayer,
    FfnOutPreResidual,
    AttnOutPreResidual,
    HcFoldPreEngram,
}

impl Hook {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ResidualStreamPostLayer => "residual_stream_post_layer",
            Self::FfnOutPreResidual => "ffn_out_pre_residual",
            Self::AttnOutPreResidual => "attn_out_pre_residual",
            Self::HcFoldPreEngram => "hc_fold_pre_engram",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Clamp {
    None,
    Relu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stream {
    Single,
    Mean,
    PerStream,
    Concat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Coordinate {
    pub layer: u32,
    pub direction: u32,
}

#[derive(Debug)]
pub struct Row {
    pub coordinate: Coordinate,
    /// Exact decoded F32 values; never normalized or dose-scaled on load.
    pub values: Vec<f32>,
    pub sha256: String,
    pub norm: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WarningCode {
    SiteTransfer,
    OrientationUnattested,
    HighProbeGain,
    PairedFoldWriter,
    UnresolvedStream,
}

/// Read one bounded local file through a single descriptor. This is also the
/// byte authority for optional static binding; callers never reopen the vector
/// or reconstruct its policy in another container.
pub fn read_bytes(path: &Path) -> Result<Vec<u8>, Error> {
    let file = File::open(path)?;
    let length = file.metadata()?.len();
    if length > MAX_FILE_BYTES as u64 {
        return fail("standard GLP file exceeds 72 MiB");
    }
    let mut bytes = Vec::with_capacity(length as usize);
    file.take(MAX_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_FILE_BYTES {
        return fail("standard GLP file exceeds 72 MiB");
    }
    Ok(bytes)
}

#[derive(Debug)]
pub struct StandardGlp {
    pub spec_version: u32,
    /// A pre-GLP additive control vector with no glp.* declarations.
    pub legacy: bool,
    pub mode: Mode,
    pub hook: Hook,
    /// Capture provenance; absence means the declared apply hook.
    pub derived_at: Option<String>,
    pub width: usize,
    pub rank: u32,
    /// Project dose has no specification default. Additive control vectors
    /// retain their legacy unit multiplier; explicit zero is never replaced.
    pub alpha_default: Option<f32>,
    pub orthonormal: Option<bool>,
    pub dir_scales: Vec<f32>,
    pub layer_scales: BTreeMap<u32, f32>,
    pub clamp: Clamp,
    /// Give every projected token the length it had before.
    pub keep_norm: bool,
    /// None is intentionally unresolved without model hidden size/copy count.
    /// Legacy H-wide v1–v3 files on multi-copy targets default to mean at bind.
    pub stream_convention: Option<Stream>,
    pub layer_biases: BTreeMap<Coordinate, f32>,
    pub orientation_margins: BTreeMap<Coordinate, f32>,
    /// Ordered numerically by (layer, direction), independent of file order.
    pub directions: Vec<Row>,
    pub probes: Vec<Row>,
    pub content_sha256: String,
    pub declared_content_sha256: Option<String>,
    pub probe_sha256: Option<String>,
    pub file_sha256: String,
    /// A canonical digest of all understood policy fields and tensor identities.
    /// Runtime bindings must additionally salt their resolved model/site policy.
    pub policy_sha256: String,
    pub provenance: BTreeMap<String, serde_json::Value>,
    pub warnings: Vec<String>,
    pub warning_codes: Vec<WarningCode>,
}

impl StandardGlp {
    /// Read one bounded local file. The same descriptor owns size checking and
    /// bytes; growth beyond the cap is rejected before semantic decoding.
    pub fn inspect(path: &Path) -> Result<Self, Error> {
        Self::from_bytes(&read_bytes(path)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let wire = wire::parse(bytes)?;
        semantics::decode(bytes, wire)
    }

    /// No target has been supplied or admitted by format inspection. In
    /// particular recognized fold/stream semantics do not enable an engine.
    pub fn report(&self) -> serde_json::Value {
        let rows = |rows: &[Row]| {
            rows.iter()
                .map(|row| {
                    serde_json::json!({
                        "layer": row.coordinate.layer, "direction": row.coordinate.direction,
                        "sha256": row.sha256, "norm": row.norm,
                    })
                })
                .collect::<Vec<_>>()
        };
        let coordinates = |values: &BTreeMap<Coordinate, f32>| {
            values.iter()
            .map(|(key, value)| serde_json::json!({"layer": key.layer, "direction": key.direction, "value": value}))
            .collect::<Vec<_>>()
        };
        let mut report = serde_json::json!({
            "schema": "hf2q.glp.standard-inspection.v1", "format": "upstream", "gguf_version": 3,
            "specification": SPECIFICATION, "spec_version": self.spec_version, "legacy": self.legacy,
            "mode": self.mode, "hook": self.hook, "derived_at": self.derived_at,
            "rank": self.rank, "width": self.width, "alpha_default": self.alpha_default,
            "orthonormal": self.orthonormal, "dir_scales": self.dir_scales, "layer_scales": self.layer_scales,
            "clamp": self.clamp, "stream_convention": self.stream_convention,
            "layer_biases": coordinates(&self.layer_biases), "orientation_margins": coordinates(&self.orientation_margins),
            "coverage": self.directions.iter().filter(|row| row.coordinate.direction == 0)
                .map(|row| row.coordinate.layer).collect::<Vec<_>>(),
            "directions": rows(&self.directions), "probes": rows(&self.probes),
            "content_sha256": self.content_sha256, "declared_content_sha256": self.declared_content_sha256,
            "content_digest_verified": self.declared_content_sha256.is_some(), "probe_sha256": self.probe_sha256,
            "file_sha256": self.file_sha256, "policy_sha256": self.policy_sha256,
            "provenance": self.provenance, "warnings": self.warnings, "warning_codes": self.warning_codes,
        });
        // Only where it is on: the digest of every other policy stays what it was.
        if self.keep_norm {
            report["preserve_norm"] = serde_json::json!(true);
        }
        report
    }

    pub(super) fn seal_policy(&mut self) {
        let mut policy = self.report();
        let object = policy
            .as_object_mut()
            .expect("inspection report is an object");
        // Physical packaging and producer prose are not steering semantics.
        for key in [
            "file_sha256",
            "policy_sha256",
            "provenance",
            "warnings",
            "warning_codes",
            "declared_content_sha256",
            "content_digest_verified",
        ] {
            object.remove(key);
        }
        // Diagnostic f64 norms are not semantic identities. Every semantic
        // float is an exact eight-hex-digit F32 bit pattern, not a JSON number:
        // independent consumers need neither matching sqrt nor float printers.
        for key in ["directions", "probes"] {
            for row in policy[key].as_array_mut().expect("row array") {
                row.as_object_mut().expect("row object").remove("norm");
            }
        }
        let bits = |value: f32| serde_json::Value::String(format!("{:08x}", value.to_bits()));
        policy["alpha_default"] = self
            .alpha_default
            .map(bits)
            .unwrap_or(serde_json::Value::Null);
        policy["dir_scales"] =
            serde_json::Value::Array(self.dir_scales.iter().copied().map(bits).collect());
        for (&layer, &value) in &self.layer_scales {
            policy["layer_scales"][layer.to_string()] = bits(value);
        }
        for (key, values) in [
            ("layer_biases", &self.layer_biases),
            ("orientation_margins", &self.orientation_margins),
        ] {
            for (row, &value) in policy[key]
                .as_array_mut()
                .expect("coordinate array")
                .iter_mut()
                .zip(values.values())
            {
                row["value"] = bits(value);
            }
        }
        fn sort_keys(value: &mut serde_json::Value) {
            match value {
                serde_json::Value::Object(object) => {
                    object.sort_keys();
                    for value in object.values_mut() {
                        sort_keys(value);
                    }
                }
                serde_json::Value::Array(array) => {
                    for value in array {
                        sort_keys(value);
                    }
                }
                _ => {}
            }
        }
        sort_keys(&mut policy);
        self.policy_sha256 = hex::encode(Sha256::digest(
            serde_json::to_vec(&policy).expect("canonical GLP policy"),
        ));
    }
}

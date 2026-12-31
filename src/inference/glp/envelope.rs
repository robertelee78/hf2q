//! ADR-066 F1s: device-independent, checkpoint-bound GLP site schema.
//!
//! One GGUF, not a sidecar. Keep the ADR-053 rank, mode, hook, derived_at,
//! dose, base model and raw direction digest. Extended files additionally put
//! `Coordinates` in a GGUF string and use `direction.{layer|visit|physical}.N`.
//! An old reader cannot silently treat a visit or shared weight as a layer.
//! This is a schema consumer, **not** a serving architecture registration.

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::compatibility::normalize_name;
use super::{
    BoundGlp, CheckpointIdentity, Compatibility, GlpError, GlpHookPoint, GlpMode, GlpResidualSite,
    GlpVector,
};
use GlpHookPoint::{FfnOutPreResidual as Writer, ResidualStreamPostLayer as Residual};
use GlpMode::{Add, Project};

#[path = "envelope_inkling.rs"]
mod inkling;

pub const METADATA_KEY: &str = "hf2q.glp.envelope";
pub const VERSION: u32 = 1;

/// Trusted model configuration, never inferred from the GLP file. `layers`
/// counts physical backbone layers; `checkpoint` is the selected model's own
/// identity (ADR-053), not its model-card ancestry.
pub struct Target<'a> {
    pub architecture: &'a str,
    pub checkpoint: &'a CheckpointIdentity,
    pub layers: u32,
    pub hidden: u32,
    pub residual_streams: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    /// One hidden-wide vector at a single-stream site.
    Dense,
    /// One hidden-wide vector applied independently to every stream.
    Shared,
    /// One hidden-wide slice per stream, in stream order; never a flat norm.
    PerStream,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Index {
    /// ADR-053 graph layer N, no offset, direction zero forbidden.
    Layer,
    /// Zero-based logical visit N, not a cache slot or weight index.
    Visit,
    /// Explicit opt-in: share direction N across visits of physical layer N.
    Physical,
}

impl Index {
    pub(super) fn suffix(self, name: &str) -> Result<&str, GlpError> {
        let prefix = match self {
            Self::Layer => "layer.",
            Self::Visit => "visit.",
            Self::Physical => "physical.",
        };
        name.strip_prefix(prefix)
            .filter(|n| {
                !n.is_empty()
                    && (n.len() == 1 || !n.starts_with('0'))
                    && n.bytes().all(|b| b.is_ascii_digit())
            })
            .ok_or_else(|| GlpError::Conformance(format!("expected direction.{prefix}N, got direction.{name}")))
    }
}

/// The array position is the logical visit. Both fields are zero-based.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Visit {
    pub physical: u32,
    pub pass: u32,
}

/// JSON value of [`METADATA_KEY`]. The two digests are constants of a family
/// that say nothing about the user's weights. hf2q writes them because hf2q
/// 0.1.39 and older ask for them, and does not read them.
/// `visits` is empty for layer addressing; otherwise it is the entire ordered
/// plan, even for a sparse intervention. It must match the trusted plan exactly.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Coordinates {
    pub version: u32,
    pub architecture: String,
    #[serde(default)]
    pub source_sha256: String,
    #[serde(default)]
    pub oracle_sha256: String,
    pub streams: u32,
    pub layout: Layout,
    pub index: Index,
    pub visits: Vec<Visit>,
}

impl Coordinates {
    /// Calibration declares exactly the same full visit map as the reader.
    pub(crate) fn inkling_visits() -> Self {
        let family = inkling::family();
        Self {
            version: VERSION,
            architecture: family.architecture.into(),
            source_sha256: family.source_sha256.into(),
            oracle_sha256: family.oracle_sha256.into(),
            streams: family.residual_streams,
            layout: Layout::Dense,
            index: Index::Visit,
            visits: family.visits.to_vec(),
        }
    }

    pub(super) fn decode(json: &str) -> Result<Self> {
        ensure!(json.len() <= 64 * 1024 && json.trim_start().starts_with('{'), "invalid GLP envelope object");
        let coordinates: Self = serde_json::from_str(json).context("invalid GLP site coordinates")?;
        ensure!(coordinates.version == VERSION, "unsupported GLP envelope version {}", coordinates.version);
        Ok(coordinates)
    }
}

// Only a reviewed family declaration supplies permissions. No Cartesian
// product of independent site / mode / layout / sharing lists.
struct Family {
    architecture: &'static str,
    repository: &'static str,
    revision: &'static str,
    source_sha256: &'static str,
    oracle_sha256: &'static str,
    layers: u32,
    hidden: u32,
    residual_streams: u32,
    visits: &'static [Visit],
    permissions: &'static [(GlpHookPoint, GlpMode, Layout, Index)],
}

// ADR-066 B2 adr066-reference-inventory.json and B3
// adr066-oracle-calibration-summary.json. B3's reduced hidden=1024 fixture
// is not the official checkpoint. F1 must still prove actual hook placement.
const V41: Family = Family {
    architecture: "deepseek41",
    repository: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    revision: "1589ebaad349c28fa53ee02584ff0b48c1728522",
    source_sha256: "cf498f31165f7207033c7ce03f8d7da3f95bf2223b0a4eabc8431c755ae8f09b",
    oracle_sha256: "7ffa0f34973584b2a0de3a359b6189b754aab6c8dfb3b7a261ba05cedfad8c87",
    layers: 40,
    hidden: 5120,
    residual_streams: 4,
    visits: &[],
    permissions: &[
        (Writer, Project, Layout::Dense, Index::Layer),
        (Residual, Project, Layout::PerStream, Index::Layer),
    ],
};

/// How a published file steers `model` when the file itself does not say.
pub(crate) fn published_use(model: &mlx_native::gguf::GgufFile, bytes: &[u8]) -> Option<String> {
    match model.metadata_string("general.architecture")? {
        inkling::ARCH => inkling::published_use(bytes),
        // Only the residual hook has streams there; see `support::problems`.
        "deepseek4" => {
            let file = super::standard::StandardGlp::from_bytes(bytes).ok()?;
            let residual = file.hook.as_str() == Residual.as_str();
            (residual && file.stream_convention.is_none())
                .then(|| "one direction on each of the four residual streams".into())
        }
        _ => None,
    }
}

/// Source identity for a model independently verified against the 1214 lock.
pub(crate) fn flash1017_checkpoint() -> CheckpointIdentity {
    CheckpointIdentity {
        repository: Some(V41.repository.to_owned()),
        revision: Some(V41.revision.to_owned()),
        ..Default::default()
    }
}

/// Use the same site whitelist as the production reader.
pub(crate) fn flash1214_coordinates(site: GlpHookPoint) -> Result<Coordinates> {
    let &(_, _, layout, index) = V41
        .permissions
        .iter()
        .find(|&&(s, mode, _, _)| s == site && mode == Project)
        .context("unsupported Flash-1214 calibration site")?;
    Ok(Coordinates {
        version: VERSION,
        architecture: V41.architecture.into(),
        source_sha256: V41.source_sha256.into(),
        oracle_sha256: V41.oracle_sha256.into(),
        streams: if site == Residual {
            V41.residual_streams
        } else {
            1
        },
        layout,
        index,
        visits: V41.visits.to_vec(),
    })
}

/// A readable GLP file for another shape of model. The text is written for the
/// user and for clients: numbers from the file, but none of its strings.
#[derive(Debug)]
pub(super) struct Unfit(pub String);

impl std::fmt::Display for Unfit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for Unfit {}

fn fits(fit: bool, reason: impl FnOnce() -> String) -> Result<()> {
    fit.then_some(()).ok_or_else(|| Unfit(reason()).into())
}

impl Family {
    fn other_checkpoint(&self) -> Unfit {
        Unfit(format!("it was not made for {}", self.repository))
    }

    fn validate(
        &self,
        target: &Target<'_>,
        checkpoint: &CheckpointIdentity,
        vector: &GlpVector,
        coords: &Coordinates,
    ) -> Result<()> {
        fits(
            // Only another model name shows another model. A missing or other
            // revision gets a warning at admission.
            checkpoint.slug().is_none_or(|own| {
                let ours = self.repository.rsplit('/').next().unwrap_or(self.repository);
                normalize_name(own) == normalize_name(ours)
            }),
            || self.other_checkpoint().0,
        )?;
        self.validate_coordinates(target, vector, coords)
    }

    fn validate_coordinates(
        &self,
        target: &Target<'_>,
        vector: &GlpVector,
        coords: &Coordinates,
    ) -> Result<()> {
        ensure!(target.architecture == self.architecture, "GLP envelope family mismatch");
        fits(coords.architecture == self.architecture, || {
            format!("made for another model family, this model is {}", self.architecture)
        })?;
        ensure!(
            target.hidden == self.hidden && target.layers == self.layers
                && target.residual_streams == self.residual_streams,
            "GLP target geometry disagrees with the locked family"
        );
        let site = vector.hook_point;
        fits(self.permissions.contains(&(site, vector.mode.plain(), coords.layout, coords.index)), || {
            format!(
                "hf2q does not steer {} at {} with {:?}, {:?} directions per {:?}",
                self.architecture, site.as_str(), vector.mode, coords.layout, coords.index
            )
        })?;
        ensure!(vector.derived_at.as_deref() == Some(site.as_str()), "GLP capture/apply site mismatch");
        let streams = if site == Residual { self.residual_streams } else { 1 };
        fits(coords.streams == streams, || {
            format!("made for {} residual streams at its steering site, this model has {streams}", coords.streams)
        })?;
        ensure!((coords.layout == Layout::Dense) == (streams == 1), "GLP stream layout mismatch");
        let slices = if coords.layout == Layout::PerStream { streams } else { 1 };
        let width = u64::from(self.hidden) * u64::from(slices);
        fits(vector.width as u64 == width, || {
            format!("made for directions of {} values, this model has {width}", vector.width)
        })?;
        ensure!(
            !self.visits.is_empty() || coords.visits.is_empty(),
            "GLP visit/pass plan mismatch"
        );
        fits(coords.visits.len() == self.visits.len(), || {
            format!("made for {} layer passes, this model has {}", coords.visits.len(), self.visits.len())
        })?;
        fits(coords.visits == self.visits, || {
            "made for other layer passes than this model's".into()
        })?;
        ensure!((coords.index == Index::Layer) == self.visits.is_empty(), "GLP visit/pass plan mismatch");
        for &key in vector.layers.keys() {
            let declared = match coords.index {
                Index::Layer => key < self.layers,
                Index::Visit => (key as usize) < self.visits.len(),
                Index::Physical => self.visits.iter().any(|visit| visit.physical == key),
            };
            fits(declared, || match coords.index {
                Index::Visit => format!("it steers layer pass {key}, this model has passes 0 to {}", self.visits.len() - 1),
                _ => format!("it steers layer {key}, this model has layers 0 to {}", self.layers - 1),
            })?;
        }
        ensure!(vector.alpha_default.is_finite() && vector.alpha_default >= 0.0, "invalid GLP default dose");
        Ok(())
    }
}

/// Preserve the shipped engine hook lists, width and mode checks. In
/// particular DeepSeek's dense writer accepts add; its mHC residual does not.
fn legacy(target: &Target<'_>, vector: &GlpVector, dose: Option<f32>) -> Result<f32> {
    const BOTH: &[GlpHookPoint] = &[Residual, Writer];
    let (hooks, site) = match (target.architecture, target.residual_streams, vector.mode.plain()) {
        ("qwen35" | "qwen35moe", 1, Add | Project) => (BOTH, GlpResidualSite::Dense),
        ("gemma4", 1, Add | Project) => (&[Residual][..], GlpResidualSite::Dense),
        ("deepseek4", 4, Add | Project) => (BOTH, GlpResidualSite::MhcStreams { hc: 4 }),
        _ => bail!("no legacy GLP contract for {} with {} streams", target.architecture, target.residual_streams),
    };
    Ok(BoundGlp::preflight(vector, dose, hooks, target.layers, target.hidden, site)?)
}

/// Only constructed after checking the raw GGUF, checkpoint and complete
/// site policy. The GLP part of a cache key is independent of the file path.
#[derive(Debug)]
pub struct Envelope {
    vector: GlpVector,
    checkpoint: CheckpointIdentity,
    compatibility: Compatibility,
    coordinates: Option<Coordinates>,
    hidden: usize,
    streams: u32,
    alpha: f32,
    cache_identity: [u8; 32],
}

impl Envelope {
    pub fn read(bytes: &[u8], target: &Target<'_>, dose: Option<f32>) -> Result<Self> {
        if target.architecture == inkling::ARCH {
            return Self::read_for(bytes, target, dose, Some(&inkling::family()), None);
        }
        let family = (target.architecture == V41.architecture).then_some(&V41);
        Self::read_for(bytes, target, dose, family, None)
    }

    /// Public weights bind by their actual content. The reviewed Inkling
    /// site/visit policy remains mandatory; model-card ancestry is advisory.
    pub(crate) fn read_inkling_public(
        bytes: &[u8],
        target: &Target<'_>,
        dose: Option<f32>,
        weight_identity: &str,
    ) -> Result<Self> {
        ensure!(target.architecture == inkling::ARCH, "expected an Inkling GLP target");
        Self::read_for(bytes, target, dose, Some(&inkling::family()), Some(weight_identity))
    }

    fn read_for(
        bytes: &[u8],
        target: &Target<'_>,
        dose: Option<f32>,
        family: Option<&Family>,
        public_weights: Option<&str>,
    ) -> Result<Self> {
        ensure!(target.hidden > 0, "zero GLP hidden width");
        let published = match target.architecture {
            inkling::ARCH => inkling::read_published(bytes)?,
            _ => None,
        };
        let (vector, checkpoint, coordinates) = match published {
            Some(vector) => (vector, CheckpointIdentity::default(), Some(Coordinates::inkling_visits())),
            None if target.architecture == inkling::ARCH && !super::flash1017::native_namespace(bytes)? => {
                let (vector, checkpoint) = inkling::read_standard(bytes, dose)?;
                (vector, checkpoint, Some(Coordinates::inkling_visits()))
            }
            None if target.architecture == inkling::ARCH => {
                ensure!(bytes.len() <= 1024 * 1024, "Inkling GLP file exceeds 1 MiB");
                GlpVector::read_envelope(bytes)?
            }
            None => GlpVector::read_envelope(bytes)?,
        };
        let compatibility = if public_weights.is_some() {
            Compatibility::Undeclared
        } else {
            checkpoint.validate_for(target.checkpoint).map_err(|error| match family {
                Some(locked) => locked.other_checkpoint().into(),
                None => anyhow::Error::from(error),
            })?
        };
        let alpha = match (family, &coordinates) {
            (None, None) => legacy(target, &vector, dose)?,
            (Some(locked), Some(coords)) => {
                if public_weights.is_some() {
                    locked.validate_coordinates(target, &vector, coords)?;
                } else {
                    locked.validate(target, &checkpoint, &vector, coords)?;
                }
                BoundGlp::dose(&vector, dose)?
            }
            _ => bail!("missing or undeclared GLP envelope for {}", target.architecture),
        };
        let streams = if vector.hook_point == Residual { target.residual_streams } else { 1 };
        let hidden = target.hidden as usize;
        for (key, values) in &vector.layers {
            ensure!(values.iter().all(|x| x.is_finite()), "non-finite GLP direction {key}");
            if vector.mode.projects() {
                // Preserve the legacy whole-direction norm check. Extended
                // projections must have a nonzero direction in each slice.
                let stride = if coordinates.is_some() { hidden } else { vector.width };
                ensure!(values.chunks_exact(stride).all(|s| s.iter().any(|&x| x != 0.0)),
                    "zero GLP projection direction at {key}");
            }
        }
        let cache_identity = if let Some(weights) = public_weights {
            let mut hash = Sha256::new_with_prefix(b"hf2q.glp.public-inkling.v1\0");
            hash.update((weights.len() as u64).to_le_bytes());
            hash.update(weights.as_bytes());
            hash.update(alpha.to_le_bytes());
            hash.update(bytes);
            hash.finalize().into()
        } else {
            cache_identity(bytes, target, alpha)
        };
        // hf2q 0.1.40 read some of these files and did not keep the length. Its
        // saved conversations must not be taken for this one's.
        let cache_identity = if vector.mode == GlpMode::ProjectKeepNorm {
            let mut hash = Sha256::new_with_prefix(b"hf2q.glp.keep-norm.v1\0");
            hash.update(cache_identity);
            hash.finalize().into()
        } else {
            cache_identity
        };
        Ok(Self {
            vector,
            checkpoint,
            compatibility,
            coordinates,
            hidden,
            streams,
            alpha,
            cache_identity,
        })
    }

    /// Only `read` can admit this family's checkpoint, geometry and site table.
    /// Preserve raw directions for provenance; write unit slices directly into
    /// shared device storage. A writer has one slice, a residual has four.
    pub(crate) fn bind_flash1017(self, device: &mlx_native::MlxDevice) -> Result<BoundGlp> {
        ensure!(
            self.coordinates.as_ref().is_some_and(|c| c.architecture == V41.architecture),
            "Flash-1214 GLP binding requires a validated deepseek41 envelope"
        );
        let mut device_directions = std::collections::BTreeMap::new();
        for (&layer, direction) in &self.vector.layers {
            let mut buffer = device.alloc_buffer(
                std::mem::size_of_val(direction.as_slice()),
                mlx_native::DType::F32,
                vec![direction.len()],
            )?;
            let output = buffer.as_logical_mut_slice::<f32>()?;
            for (src, dst) in direction.chunks_exact(self.hidden).zip(output.chunks_exact_mut(self.hidden)) {
                for (out, value) in dst.iter_mut().zip(super::bind::unit_direction(layer, src)?) {
                    *out = value;
                }
            }
            device_directions.insert(layer, buffer);
        }
        Ok(BoundGlp { vector: self.vector, alpha: self.alpha, device_directions })
    }

    /// Resolve one stream at a logical graph step, never a collapsed direction.
    /// A missing sparse key means no intervention at that step.
    pub fn direction(&self, logical: u32, stream: u32) -> Option<&[f32]> {
        if stream >= self.streams {
            return None;
        }
        let key = match &self.coordinates {
            Some(c) if c.index == Index::Physical => c.visits.get(logical as usize)?.physical,
            _ => logical,
        };
        let values = self.vector.layers.get(&key)?;
        let start = if values.len() == self.hidden { 0 } else { stream as usize * self.hidden };
        Some(&values[start..start + self.hidden])
    }

    /// Raw reader provenance. `layers` contains tensor keys, not necessarily
    /// logical steps; use `direction` for the checked stream/visit mapping.
    pub fn vector(&self) -> &GlpVector {
        &self.vector
    }

    pub fn checkpoint(&self) -> &CheckpointIdentity {
        &self.checkpoint
    }

    pub fn compatibility(&self) -> Compatibility {
        self.compatibility
    }

    pub fn coordinates(&self) -> Option<&Coordinates> {
        self.coordinates.as_ref()
    }

    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Mix into target, draft, snapshot and recovery fingerprints alongside
    /// the model content/profile. Not a replacement for model identity.
    pub fn cache_identity(&self) -> &[u8; 32] {
        &self.cache_identity
    }
}

fn cache_identity(bytes: &[u8], target: &Target<'_>, alpha: f32) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"hf2q.glp.envelope\0");
    hash.update(VERSION.to_le_bytes());
    let model = target.checkpoint;
    for field in [
        Some(target.architecture),
        model.repository.as_deref(),
        model.revision.as_deref(),
        model.name.as_deref(),
        model.organization.as_deref(),
    ] {
        if let Some(s) = field {
            hash.update((s.len() as u64).to_le_bytes());
            hash.update(s.as_bytes());
        } else {
            hash.update(u64::MAX.to_le_bytes());
        }
    }
    hash.update(target.layers.to_le_bytes());
    hash.update(target.hidden.to_le_bytes());
    hash.update(target.residual_streams.to_le_bytes());
    hash.update(alpha.to_le_bytes());
    // Includes mode, site, provenance, visit order and sparse tensor names,
    // none of which is covered by glp.content_sha256 alone.
    hash.update(bytes);
    hash.finalize().into()
}

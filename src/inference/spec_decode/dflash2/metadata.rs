//! ADR-069 D4s. Metadata inspection only. In particular, neither an export's
//! `model_type` nor a successful read is a target binding for inference.
//! The runtime checkpoint set and its parser remain separate and unchanged.

use super::{
    config::DFlash2ConfigError,
    schema::{self, DFlash2ConfigSchema, DFlash2SchemaError},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

#[path = "metadata/plan.rs"]
mod plan;
pub use plan::{DraftPlan, Export, Layer, Requirements, Selector, SoftcapOrder};

pub const VERSION: &str = "hf2q.dflash2-descriptor.v1";

// A comparison target, NOT an assertion about the teacher, tokenizer, head
// or feature transform used in training. IDs are the unshifted export IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
enum Evidence<'a> {
    // Struct variants, not units: unknown evidence fields must also fail
    // closed for legacy controls. Source identity is not a policy verdict.
    LegacyFlatTransformersV1 { target_source_sha256: &'a str },
    LegacyNestedSpeculatorsV1 {},
    /// ADR-069 D3: no choice of HC reduction or layer offset is justified.
    InconclusiveUnadmitted { comparison_revision: &'a str },
    /// ADR-070 D2a must independently establish the logical capture sites.
    TrainingUnresolved { comparison_revision: &'a str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Source<'a> {
    repository: &'a str,
    revision: &'a str,
    config_sha256: &'a str,
    // Lock identities, not measurements of local weights by this reader.
    expected_weights_sha256: &'a str,
    expected_weights_bytes: u64,
    expected_tensors: usize,
    target_architecture: &'a str,
    target_model: &'a str,
    target_depth: usize,
    #[serde(borrow, deserialize_with = "object")]
    evidence: Evidence<'a>,
}

// ADR-069/070 B1 hub locks. Both Qwen4 repositories publish the *same*
// config.json. Never resolve a draft from its config digest alone.
const RADIX: Source<'static> = Source {
    repository: "RadixArk/Qwen4-35B-A3B-Dflash2",
    revision: "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
    config_sha256: "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
    expected_weights_sha256: "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
    expected_weights_bytes: 790_326_352,
    expected_tensors: 81,
    target_architecture: "qwen4exp",
    target_model: "Qwen/Qwen4-35B-A3B",
    target_depth: 40,
    evidence: Evidence::InconclusiveUnadmitted {
        comparison_revision: "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    },
};
const INCO: Source<'static> = Source {
    repository: "incoai/Qwen4-35B-A3B-DFlash2",
    revision: "c5a9152602aa9af9165e518f1df3aa09688217fe",
    expected_weights_sha256: "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1",
    expected_weights_bytes: 790_326_328,
    ..RADIX
};
const INKLING: Source<'static> = Source {
    repository: "incoai/Inkling-2-Mini-DFlash2",
    revision: "4f9088ea66c21f2b99ed657d1941c306b03e84d2",
    config_sha256: "d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa",
    expected_weights_sha256: "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee",
    expected_weights_bytes: 989_975_616,
    expected_tensors: 81,
    target_architecture: "inkling2_loop",
    target_model: "thinkingmachines/Inkling-2-Mini",
    target_depth: 48,
    evidence: Evidence::TrainingUnresolved {
        comparison_revision: "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    },
};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire<'a> {
    schema_version: &'a str,
    #[serde(borrow, deserialize_with = "object")]
    source: Source<'a>,
    #[serde(deserialize_with = "object")]
    plan: DraftPlan,
}

// Serde's derived struct reader also accepts positional arrays. This schema
// requires named fields, including in nested objects with nullable exports.
fn object<'de, D, T>(de: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Object<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for Object<T> {
        type Value = T;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a DFlash2 metadata object")
        }

        fn visit_map<M: serde::de::MapAccess<'de>>(self, map: M) -> Result<T, M::Error> {
            T::deserialize(serde::de::value::MapAccessDeserializer::new(map))
        }
    }
    de.deserialize_map(Object(std::marker::PhantomData))
}

/// Only `inspect` creates a trusted descriptor. No public deserializer from
/// untrusted JSON, and no conversion into a runtime DFlash2Config.
#[derive(Debug, Serialize)]
#[serde(transparent)]
pub struct DescriptorV1(Wire<'static>);

fn invalid(reason: &str) -> DFlash2SchemaError {
    DFlash2ConfigError::Invalid(reason.into()).into()
}

fn read_metadata(path: &Path) -> Result<Vec<u8>, DFlash2SchemaError> {
    const LIMIT: u64 = 64 * 1024;
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() > LIMIT {
        return Err(invalid("expected a regular metadata file of at most 64 KiB"));
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        return Err(invalid("metadata exceeds 64 KiB"));
    }
    Ok(bytes)
}

fn require_identity(
    artifact: &'static str,
    actual: &str,
    expected: &str,
) -> Result<(), DFlash2SchemaError> {
    if actual != expected {
        return Err(DFlash2SchemaError::Identity {
            artifact,
            actual: actual.into(),
            expected: expected.into(),
        });
    }
    Ok(())
}

/// Bind an exact export to the intended comparison family before reading its
/// config. No weight, network, cache, device, policy or registry operations.
pub fn inspect(
    repository: &str,
    revision: &str,
    target_architecture: &str,
    target_model: &str,
    config: &Path,
) -> Result<DescriptorV1, DFlash2SchemaError> {
    let (source, plan) = if let Some(source) = [RADIX, INCO, INKLING]
        .into_iter()
        .find(|pin| pin.repository == repository && pin.revision == revision)
    {
        require_identity(
            "target architecture",
            target_architecture,
            source.target_architecture,
        )?;
        require_identity("target source model", target_model, source.target_model)?;
        let bytes = read_metadata(config)?;
        require_identity(
            "config.json SHA256",
            &hex::encode(Sha256::digest(&bytes)),
            source.config_sha256,
        )?;
        (source, DraftPlan::candidate(&bytes, source)?)
    } else {
        let pin = schema::descriptor(repository, revision)?;
        pin.validate_target_identity(target_architecture, target_model)?;
        let bytes = read_metadata(config)?;
        require_identity(
            "config.json SHA256",
            &hex::encode(Sha256::digest(&bytes)),
            pin.config_sha256,
        )?;
        let parsed = pin.parse_config(&bytes)?;
        let evidence = match pin.config_schema {
            DFlash2ConfigSchema::FlatTransformersV1 => Evidence::LegacyFlatTransformersV1 {
                target_source_sha256: pin
                    .target_source_sha256
                    .ok_or_else(|| invalid("missing legacy flat target identity"))?,
            },
            DFlash2ConfigSchema::NestedSpeculatorsV1 => Evidence::LegacyNestedSpeculatorsV1 {},
        };
        let source = Source {
            repository: pin.repository,
            revision: pin.revision,
            config_sha256: pin.config_sha256,
            expected_weights_sha256: pin.weights_sha256,
            expected_weights_bytes: pin.weights_bytes,
            expected_tensors: pin.tensor_count,
            target_architecture: pin.target_architecture,
            target_model: pin.target_model,
            target_depth: pin.target_layers,
            evidence,
        };
        (source, DraftPlan::legacy(parsed, pin.config_schema)?)
    };
    Ok(DescriptorV1(Wire {
        schema_version: VERSION,
        source,
        plan,
    }))
}

/// A plan checked against both caller-supplied identities and the exact
/// source bytes. Arithmetic on raw, deserialized plans would not be safe.
#[derive(Debug)]
pub struct VerifiedPlan(DraftPlan);

impl VerifiedPlan {
    pub fn plan(&self) -> &DraftPlan {
        &self.0
    }
}

impl DescriptorV1 {
    /// Authenticate a separately supplied handoff against a fresh inspection.
    /// Check *all* typed fields, not only the reported SHA or the target shape.
    pub fn readback(&self, path: &Path) -> Result<VerifiedPlan, DFlash2SchemaError> {
        let bytes = read_metadata(path)?;
        let mut json = serde_json::Deserializer::from_slice(&bytes);
        let wire: Wire<'_> = object(&mut json).map_err(DFlash2ConfigError::Json)?;
        json.end().map_err(DFlash2ConfigError::Json)?;
        require_identity("descriptor version", wire.schema_version, VERSION)?;
        if wire.source != self.0.source {
            return Err(invalid("descriptor source or target binding mismatch"));
        }
        if wire.plan != self.0.plan {
            return Err(invalid("descriptor plan differs from authenticated export"));
        }
        Ok(VerifiedPlan(wire.plan))
    }
}

#[cfg(test)]
#[path = "metadata/tests.rs"]
mod tests;

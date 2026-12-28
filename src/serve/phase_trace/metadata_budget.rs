//! Closed prospective serialized-trace profiles; never physical RAM admission.
use serde::{Deserialize, Serialize};
pub(super) const LEGACY_LIMIT: u64 = 256 * 1024 * 1024;
pub(super) const NATIVE_LIMIT: u64 = 2 * 1024 * 1024 * 1024;
pub(super) const NATIVE_V3_LIMIT: u64 = 8 * 1024 * 1024 * 1024;
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Profile {
    NativeCommandCaptureV2,
    NativeCommandCaptureV3,
}
pub(super) fn deserialize_optional<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<Profile>, D::Error> {
    let name = String::deserialize(d)?;
    match name.as_str() {
        "native_command_capture_v2" => Ok(Some(Profile::NativeCommandCaptureV2)),
        "native_command_capture_v3" => Ok(Some(Profile::NativeCommandCaptureV3)),
        _ => Err(serde::de::Error::custom(
            "unsupported metadata budget profile",
        )),
    }
}
pub(super) fn limit(
    profile: Option<Profile>,
    native_diagnostic: Option<bool>,
) -> Result<u64, String> {
    match profile {
        None => Ok(LEGACY_LIMIT),
        Some(Profile::NativeCommandCaptureV2) if native_diagnostic == Some(true) => {
            Ok(NATIVE_LIMIT)
        }
        Some(Profile::NativeCommandCaptureV3) if native_diagnostic == Some(true) => {
            Ok(NATIVE_V3_LIMIT)
        }
        Some(_) => Err(
            "native metadata budget profile requires an explicit native diagnostic observer".into(),
        ),
    }
}
pub(super) fn event_limit(profile: Option<Profile>) -> u64 {
    match profile {
        Some(Profile::NativeCommandCaptureV3) => 16_000_000,
        _ => 1_000_000,
    }
}

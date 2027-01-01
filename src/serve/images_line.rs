//! The one line at the start of every model that says whether it takes images.

use std::path::Path;

use super::startup_progress::{self, StartupEvent, TextOnlyReason};

/// Why a model starts without images. A file that never had a projector or
/// image weights is as its publisher made it; anything else went wrong or can
/// be changed by the user, so it is a warning.
pub(crate) fn off(reason: &str) {
    off_as(if absent(reason) { TextOnlyReason::NoProjector } else { TextOnlyReason::ProjectorUnavailable }, reason);
}

/// `hf2q chat` keeps the server's log in a file, so it is told too.
pub(crate) fn off_as(kind: TextOnlyReason, reason: &str) {
    startup_progress::forward(StartupEvent::TextOnlyFallback { reason: kind });
    let reason = reason.strip_suffix("; serving text-only").unwrap_or(reason);
    if kind == TextOnlyReason::NoProjector {
        tracing::info!(target: crate::inference::models::route_default::AUDIT_TARGET, "Images: off; {reason}");
    } else {
        tracing::warn!("Images: off; {reason}");
    }
}

pub(crate) fn absent(reason: &str) -> bool {
    reason.contains("no projector (mmproj)") || reason.contains("no image routing weights")
}

/// `note` is what else a user should know, such as the memory for pictures.
pub(crate) fn on(projector: &Path, note: &str) -> String {
    let name = projector.file_name().unwrap_or_default().to_string_lossy();
    let note = if note.is_empty() { String::new() } else { format!(" ({note})") };
    format!("Images: on; {name}{note}")
}

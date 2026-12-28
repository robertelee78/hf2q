//! Bounded, structured startup telemetry shared by direct serve and owned chat.
//!
//! Owned chat keeps the server child's stderr private, so human-readable log
//! output cannot be its source of truth. These events cross a dedicated
//! inherited private datagram channel and are rendered by the parent after
//! strict decoding. The sibling stream remains the sole READY/DETACH authority.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::input::transfer_estimate::{TransferEstimate, TransferState, MAX_ETA_SECONDS};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum StartupOrigin {
    Hf2qConversion,
    Hf2qModelCache,
    ManualDownload,
    ManualStructuralMatch,
    HuggingFaceCache,
    HuggingFaceCacheStructuralMatch,
    HuggingFaceDownload,
    ExistingManagedFile,
    ManagedModel,
    OtherLocal,
}

impl StartupOrigin {
    pub(crate) fn from_internal(origin: &str) -> Self {
        match origin {
            "local_receipt" => Self::Hf2qConversion,
            "local_cache" | "cache_manifest" => Self::Hf2qModelCache,
            "manual_adoption" | "manual" | "local_adoption" => Self::ManualDownload,
            "manual_structural" | "manual_metadata" => Self::ManualStructuralMatch,
            "hf_hub_cache_adoption" => Self::HuggingFaceCache,
            "hf_hub_cache_structural" => Self::HuggingFaceCacheStructuralMatch,
            "hosted_download" => Self::HuggingFaceDownload,
            "existing_destination" => Self::ExistingManagedFile,
            "managed_binding" => Self::ManagedModel,
            _ => Self::OtherLocal,
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Hf2qConversion => "hf2q conversion",
            Self::Hf2qModelCache => "hf2q model cache",
            Self::ManualDownload => "manual download",
            Self::ManualStructuralMatch => "manual download, structural match",
            Self::HuggingFaceCache => "Hugging Face cache",
            Self::HuggingFaceCacheStructuralMatch => "Hugging Face cache, structural match",
            Self::HuggingFaceDownload => "Hugging Face download",
            Self::ExistingManagedFile => "existing managed file",
            Self::ManagedModel => "managed model",
            Self::OtherLocal => "local model store",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TextOnlyReason {
    ProjectorUnavailable,
    ProjectorPairRejected,
    ProjectorLoadRejected,
}

impl TextOnlyReason {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::ProjectorUnavailable => {
                "no unambiguous compatible multimodal projector was available"
            }
            Self::ProjectorPairRejected => {
                "the automatic multimodal projector pair failed safety checks"
            }
            Self::ProjectorLoadRejected => {
                "the automatic multimodal projector failed compatibility or warmup"
            }
        }
    }
}

/// Fixed labels only: loader telemetry must never disclose artifact paths,
/// arbitrary errors, tensor names, or private companion metadata.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum LoadStage {
    Admission,
    Header,
    ModelVerification,
    ModelLoad,
    GlpBinding,
    WeightCatalog,
    WeightMapping,
    WeightResidency,
    CacheAllocation,
    WeightPreparation,
    CompanionLoad,
    CompanionPreparation,
    WorkerProvisioning,
    KernelWarmup,
    ProjectorValidation,
    ProjectorTransfer,
    ProjectorWarmup,
    EmbeddingLoad,
    EmbeddingWarmup,
}

impl LoadStage {
    /// Completed work in this stage's own unit: MB for file checks, else tensors.
    pub(crate) fn amount(self, completed: u64, total: u64) -> String {
        if self == Self::ModelVerification {
            let gb = |mb: u64| mb as f64 / 1000.0;
            format!("{:.1}/{:.1} GB checked", gb(completed), gb(total))
        } else {
            format!("{completed}/{total} tensors completed")
        }
    }

    pub(crate) const fn compact_label(self) -> &'static str {
        match self {
            Self::Admission => "model admission",
            Self::Header => "GGUF metadata",
            Self::ModelVerification => "checking files",
            Self::ModelLoad => "weights/tokenizer",
            Self::GlpBinding => "GLP binding",
            Self::WeightCatalog => "tensor catalog",
            Self::WeightMapping => "Metal mapping",
            Self::WeightResidency => "resident tensors",
            Self::CacheAllocation => "cache allocation",
            Self::WeightPreparation => "weight preparation",
            Self::CompanionLoad => "DSpark tensors",
            Self::CompanionPreparation => "DSpark preparation",
            Self::WorkerProvisioning => "worker/slots",
            Self::KernelWarmup => "kernel warmup",
            Self::ProjectorValidation => "projector checks",
            Self::ProjectorTransfer => "projector transfer",
            Self::ProjectorWarmup => "projector warmup",
            Self::EmbeddingLoad => "embedding load",
            Self::EmbeddingWarmup => "embedding warmup",
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Admission => "checking model and companion admission",
            Self::Header => "validating GGUF metadata",
            Self::ModelVerification => "checking new or changed model files",
            Self::ModelLoad => "loading model weights and tokenizer",
            Self::GlpBinding => "binding GLP weights",
            Self::WeightCatalog => "validating weight catalog",
            Self::WeightMapping => "mapping weight storage into Metal",
            Self::WeightResidency => "making weights resident",
            Self::CacheAllocation => "allocating attention caches and scratch",
            Self::WeightPreparation => "preparing served weight projections",
            Self::CompanionLoad => "loading DSpark companion",
            Self::CompanionPreparation => "preparing DSpark companion projections",
            Self::WorkerProvisioning => "provisioning inference worker and slots",
            Self::KernelWarmup => "warming inference kernels",
            Self::ProjectorValidation => "validating multimodal projector",
            Self::ProjectorTransfer => "transferring multimodal projector weights",
            Self::ProjectorWarmup => "warming multimodal projector kernels",
            Self::EmbeddingLoad => "loading embedding model",
            Self::EmbeddingWarmup => "warming embedding kernels",
        }
    }
}

/// Counts are completed operations, never time-derived percentages. An
/// unmeasured stage has no total; its remaining work and ETA are left out.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "phase", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum StartupEvent {
    LocalSearch {
        repository: String,
        requested_quant: Option<String>,
    },
    LocalCandidate {
        quant: String,
        origin: StartupOrigin,
        bytes: u64,
        filename: String,
    },
    VerifyStart {
        artifact: String,
        bytes: u64,
        filename: String,
    },
    VerifyProgress {
        artifact: String,
        completed_bytes: u64,
        total_bytes: u64,
        elapsed_ms: u64,
    },
    LocalReady {
        quant: String,
        origin: StartupOrigin,
        filename: String,
    },
    ModelPrepared {
        quant: String,
        origin: StartupOrigin,
        filename: String,
    },
    HubMetadata {
        repository: String,
    },
    HostedDownload {
        filename: String,
        bytes: u64,
    },
    HostedDownloadProgress {
        filename: String,
        /// Bytes hf-hub reports as written. Native Xet buffers concurrently
        /// fetched chunk ranges and reports them only once reconstructed, so
        /// this advances in bursts while the network stays busy (#249).
        completed_bytes: u64,
        total_bytes: u64,
        elapsed_ms: u64,
        /// Smoothed rate, bounded ETA, and buffering/stalled state.
        #[serde(default)]
        estimate: TransferEstimate,
    },
    ProjectorPrepare {
        filename: String,
        bytes: u64,
    },
    NativeConversion {
        repository: String,
        quant: String,
    },
    TextLoad {
        quant: String,
        bytes: u64,
        filename: String,
    },
    LoadProgress {
        stage: LoadStage,
        completed_tensors: u64,
        total_tensors: Option<u64>,
    },
    TextReady {
        elapsed_ms: u64,
    },
    ProjectorLoad {
        bytes: u64,
        filename: String,
    },
    ProjectorReady {
        elapsed_ms: u64,
        /// Memory that finished pictures may take, used as they come.
        picture_bytes: u64,
    },
    TextOnlyFallback {
        reason: TextOnlyReason,
    },
}

impl StartupEvent {
    pub(crate) fn wire_valid(&self) -> bool {
        match self {
            Self::LocalSearch {
                repository,
                requested_quant,
            } => valid_repository(repository) && requested_quant.as_deref().is_none_or(valid_quant),
            Self::LocalCandidate {
                quant,
                origin,
                bytes,
                filename,
            } => {
                let _ = origin;
                valid_quant(quant) && *bytes > 0 && valid_filename(filename)
            }
            Self::VerifyStart {
                artifact,
                bytes,
                filename,
            } => valid_artifact_label(artifact) && *bytes > 0 && valid_filename(filename),
            Self::VerifyProgress {
                artifact,
                completed_bytes,
                total_bytes,
                ..
            } => {
                valid_artifact_label(artifact)
                    && *total_bytes > 0
                    && *completed_bytes <= *total_bytes
            }
            Self::LocalReady {
                quant,
                origin,
                filename,
            }
            | Self::ModelPrepared {
                quant,
                origin,
                filename,
            } => {
                let _ = origin;
                valid_quant(quant) && valid_filename(filename)
            }
            Self::HubMetadata { repository } => valid_repository(repository),
            Self::HostedDownload { filename, bytes }
            | Self::ProjectorPrepare { filename, bytes } => valid_filename(filename) && *bytes > 0,
            Self::HostedDownloadProgress {
                filename,
                completed_bytes,
                total_bytes,
                estimate,
                ..
            } => {
                valid_filename(filename)
                    && *total_bytes > 0
                    && *completed_bytes <= *total_bytes
                    && estimate.wire_valid()
            }
            Self::NativeConversion { repository, quant } => {
                valid_repository(repository) && valid_quant(quant)
            }
            Self::TextLoad {
                quant,
                bytes,
                filename,
            } => valid_quant(quant) && *bytes > 0 && valid_filename(filename),
            Self::LoadProgress {
                completed_tensors,
                total_tensors,
                ..
            } => match total_tensors {
                Some(total) => *total > 0 && completed_tensors <= total,
                None => *completed_tensors == 0,
            },
            Self::TextReady { .. } | Self::ProjectorReady { .. } => true,
            Self::ProjectorLoad { bytes, filename } => *bytes > 0 && valid_filename(filename),
            Self::TextOnlyFallback { .. } => true,
        }
    }

    pub(crate) fn render(&self) -> String {
        match self {
            Self::LocalSearch {
                repository,
                requested_quant,
            } => format!(
                "local: searching managed, converted, manual, and Hugging Face cache artifacts for {}{}",
                clean(repository),
                requested_quant
                    .as_deref()
                    .map(|quant| format!(":{}", clean(quant)))
                    .unwrap_or_default()
            ),
            Self::LocalCandidate {
                quant,
                origin,
                bytes,
                filename,
            } => format!(
                "local: found {} `{}` ({}, {}); inspecting bounded GGUF metadata before reuse",
                clean(quant),
                clean(filename),
                human_bytes(*bytes),
                origin.label()
            ),
            Self::VerifyStart {
                artifact,
                bytes,
                filename,
            } => format!(
                "verify: checking local {} `{}` ({})",
                clean(artifact),
                clean(filename),
                human_bytes(*bytes)
            ),
            Self::VerifyProgress {
                artifact,
                completed_bytes,
                total_bytes,
                elapsed_ms,
            } => {
                let percent = if *total_bytes == 0 {
                    100
                } else {
                    completed_bytes.saturating_mul(100) / total_bytes
                };
                let elapsed = Duration::from_millis(*elapsed_ms);
                let remaining = total_bytes.saturating_sub(*completed_bytes);
                let speed = if elapsed.is_zero() || *completed_bytes == 0 {
                    String::new()
                } else {
                    let rate = *completed_bytes as f64 / elapsed.as_secs_f64();
                    format!(
                        ", {}/s, ETA {}",
                        human_bytes(rate as u64),
                        format_duration(Duration::from_secs_f64(remaining as f64 / rate))
                    )
                };
                format!(
                    "verify: local {} {}/{} ({}%{speed})",
                    clean(artifact),
                    human_bytes(*completed_bytes),
                    human_bytes(*total_bytes),
                    percent.min(100)
                )
            }
            Self::LocalReady {
                quant,
                origin,
                filename,
            } => format!(
                "local: admitted compatible {} `{}` ({}); no model download or full-file hash needed",
                clean(quant),
                clean(filename),
                origin.label()
            ),
            Self::ModelPrepared {
                quant,
                origin,
                filename,
            } => format!(
                "prepare: {} `{}` is ready in the managed model store ({})",
                clean(quant),
                clean(filename),
                origin.label()
            ),
            Self::HubMetadata { repository } => format!(
                "hub: querying exact-revision metadata for {} (no payload transfer)",
                clean(repository)
            ),
            Self::HostedDownload {
                filename,
                bytes,
            } => format!(
                "download: fetching {} ({}) into the Hugging Face cache; final artifact is a managed-store symlink",
                clean(filename),
                human_bytes(*bytes)
            ),
            Self::HostedDownloadProgress {
                filename,
                completed_bytes,
                total_bytes,
                estimate,
                ..
            } => {
                let percent = completed_bytes.saturating_mul(100) / total_bytes;
                format!(
                    "download: {} {}/{} written ({}%, {})",
                    clean(filename),
                    human_bytes(*completed_bytes),
                    human_bytes(*total_bytes),
                    percent.min(100),
                    download_status_text(estimate)
                )
            }
            Self::ProjectorPrepare { filename, bytes } => format!(
                "projector: locating or downloading exact-revision {} ({})",
                clean(filename),
                human_bytes(*bytes)
            ),
            Self::NativeConversion {
                repository,
                quant,
            } => format!(
                "convert: no compatible hosted GGUF; checking/downloading missing source weights for {}, then converting to {} in the managed model store",
                clean(repository),
                clean(quant)
            ),
            Self::TextLoad {
                quant,
                bytes,
                filename,
            } => format!(
                "load: loading local {} GGUF `{}` ({}) into Metal and warming kernels",
                clean(quant),
                clean(filename),
                human_bytes(*bytes)
            ),
            Self::LoadProgress {
                stage,
                completed_tensors,
                total_tensors,
            } => match total_tensors {
                Some(total) if *stage == LoadStage::ModelVerification => format!(
                    "load: {}; {}",
                    stage.label(),
                    stage.amount(*completed_tensors, *total)
                ),
                Some(total) => format!(
                    "load: {}; {}",
                    stage.label(),
                    stage.amount(*completed_tensors, *total)
                ),
                None => format!("load: {}", stage.label()),
            },
            Self::TextReady { elapsed_ms } => {
                format!(
                    "load: text model load and warmup complete in {}",
                    format_millis(*elapsed_ms)
                )
            }
            Self::ProjectorLoad { bytes, filename } => format!(
                "load: loading and warming local multimodal projector `{}` ({})",
                clean(filename),
                human_bytes(*bytes)
            ),
            Self::ProjectorReady { elapsed_ms, picture_bytes } => format!(
                "load: multimodal projector ready in {}; pictures of conversations use up to {} of memory",
                format_millis(*elapsed_ms),
                human_bytes(*picture_bytes)
            ),
            Self::TextOnlyFallback { reason } => {
                format!("warning: serving text-only because {}", reason.label())
            }
        }
    }

    pub(crate) fn heartbeat_label(&self) -> String {
        match self {
            Self::LocalSearch { .. } => "searching local model stores".into(),
            Self::LocalCandidate { .. } => {
                "inspecting bounded GGUF metadata and tensor directory".into()
            }
            Self::VerifyStart { .. } | Self::VerifyProgress { .. } => {
                "verifying immutable payload bytes".into()
            }
            Self::LocalReady { .. } | Self::ModelPrepared { .. } => {
                "preparing the compatible local model".into()
            }
            Self::HubMetadata { .. } => "querying Hugging Face metadata".into(),
            Self::HostedDownload { .. } | Self::HostedDownloadProgress { .. } => {
                "downloading the selected hosted GGUF".into()
            }
            Self::ProjectorPrepare { .. } => {
                "locating or downloading the multimodal projector".into()
            }
            Self::NativeConversion { .. } => "running native hf2q conversion".into(),
            Self::TextLoad { .. } => "loading and warming the text model".into(),
            Self::LoadProgress { stage, .. } => stage.label().into(),
            Self::TextReady { .. } => "finishing server startup".into(),
            Self::ProjectorLoad { .. } => "loading and warming the multimodal projector".into(),
            Self::ProjectorReady { .. } => "finishing server startup".into(),
            Self::TextOnlyFallback { .. } => "finishing text-only server startup".into(),
        }
    }
}

/// Producer timestamps use the OS monotonic clock, shared by the owned child
/// and parent. Retries retain these timestamps: delivery is never progress.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StartupSnapshot {
    pub(crate) sequence: u64,
    pub(crate) event: StartupEvent,
    pub(crate) stage_started_ms: Option<u64>,
    pub(crate) last_real_update_ms: Option<u64>,
    pub(crate) observed_ms: Option<u64>,
}

impl StartupSnapshot {
    pub(crate) fn wire_valid(&self) -> bool {
        self.sequence > 0
            && self.event.wire_valid()
            && match (
                self.stage_started_ms,
                self.last_real_update_ms,
                self.observed_ms,
            ) {
                (Some(stage), Some(progress), Some(observed)) => {
                    stage <= progress
                        && progress <= observed
                        && startup_clock_ms().is_some_and(|now| observed <= now)
                }
                (None, None, None) => true,
                _ => false,
            }
    }
}

#[cfg(unix)]
pub(crate) fn startup_clock_ms() -> Option<u64> {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut time) } != 0 {
        return None;
    }
    u64::try_from(time.tv_sec).ok()?.checked_mul(1000)?
        .checked_add(u64::try_from(time.tv_nsec).ok()? / 1_000_000)
}

#[cfg(not(unix))]
pub(crate) fn startup_clock_ms() -> Option<u64> {
    use std::sync::LazyLock;
    use std::time::Instant;
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    u64::try_from(START.elapsed().as_millis()).ok()
}

/// Only this small state lock is shared with the loader. Rendering, socket
/// I/O, formatting, and terminal teardown never run while it is held.
#[derive(Debug, Default)]
pub(crate) struct StartupInbox {
    state: Mutex<StartupState>,
}

#[derive(Debug, Default)]
struct StartupState {
    latest: Option<StartupSnapshot>,
    milestones: VecDeque<StartupSnapshot>,
}

impl StartupInbox {
    pub(crate) fn publish(&self, event: StartupEvent) {
        if event.wire_valid() {
            self.record_at(event, startup_clock_ms());
        }
    }

    fn record_at(&self, event: StartupEvent, observed_ms: Option<u64>) {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = state.latest.as_ref();
        let new_item = !matches!(
            event,
            StartupEvent::LoadProgress { .. }
                | StartupEvent::VerifyProgress { .. }
                | StartupEvent::HostedDownloadProgress { .. }
        );
        let stage_changed = previous.is_none_or(|old| {
            new_item || old.event.heartbeat_label() != event.heartbeat_label()
        });
        let advanced = event.completed_work().is_some_and(|completed| {
            previous.and_then(|old| old.event.completed_work()).is_none_or(|old| completed > old)
        });
        let mut snapshot = StartupSnapshot {
            sequence: previous.map_or(1, |old| old.sequence.saturating_add(1)),
            stage_started_ms: if stage_changed {
                observed_ms
            } else {
                previous.and_then(|old| old.stage_started_ms)
            },
            last_real_update_ms: if stage_changed || advanced {
                observed_ms
            } else {
                previous.and_then(|old| old.last_real_update_ms)
            },
            observed_ms,
            event,
        };
        if snapshot.stage_started_ms.is_none()
            || snapshot.last_real_update_ms.is_none()
            || snapshot.observed_ms.is_none()
        {
            snapshot.stage_started_ms = None;
            snapshot.last_real_update_ms = None;
            snapshot.observed_ms = None;
        }
        // Preserve the final count at real stage boundaries, not every
        // intermediate tensor count. The current state is never evicted. What
        // is about to be downloaded is kept too: progress follows at once.
        let announced = matches!(state.latest, Some(StartupSnapshot { event: StartupEvent::HostedDownload { .. }, .. }));
        if stage_changed || announced {
            if let Some(previous) = state.latest.take() {
                if state.milestones.len() == 31 {
                    state.milestones.pop_front();
                }
                state.milestones.push_back(previous);
            }
        }
        state.latest = Some(snapshot);
    }

    pub(crate) fn latest(&self) -> Option<StartupSnapshot> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).latest.clone()
    }

    pub(crate) fn pending(&self, after: u64) -> Vec<StartupSnapshot> {
        let state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.milestones.iter().chain(state.latest.iter())
            .filter(|snapshot| snapshot.sequence > after).cloned().collect()
    }
}

impl StartupEvent {
    pub(crate) fn completed_work(&self) -> Option<u64> {
        match self {
            Self::LoadProgress { completed_tensors, .. } => Some(*completed_tensors),
            Self::VerifyProgress { completed_bytes, .. }
            | Self::HostedDownloadProgress { completed_bytes, .. } => Some(*completed_bytes),
            _ => None,
        }
    }
}

fn valid_repository(value: &str) -> bool {
    let mut parts = value.split('/');
    let owner = parts.next().unwrap_or_default();
    let repository = parts.next().unwrap_or_default();
    value.len() <= 256
        && !owner.is_empty()
        && !repository.is_empty()
        && parts.next().is_none()
        && !value.chars().any(unsafe_display_char)
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-._/".contains(&byte))
}

fn valid_quant(value: &str) -> bool {
    super::quant_select::QuantType::ALL
        .iter()
        .any(|quant| quant.as_str() == value)
}

thread_local! {
    // Startup loads run synchronously on their owning thread. Do not install
    // a process-global observer that could misattribute another model's work.
    static LOAD_OBSERVER: RefCell<Option<Box<dyn Fn(StartupEvent)>>> = RefCell::new(None);
}

pub(crate) struct LoadObserver {
    previous: Option<Box<dyn Fn(StartupEvent)>>,
}

impl Drop for LoadObserver {
    fn drop(&mut self) {
        LOAD_OBSERVER.with(|observer| {
            *observer.borrow_mut() = self.previous.take();
        });
    }
}

/// The caller supplies only nonblocking presentation sinks. Restoring the
/// previous observer on unwind also keeps nested loads and tests isolated.
pub(crate) fn observe_load(observer: impl Fn(StartupEvent) + 'static) -> LoadObserver {
    let previous = LOAD_OBSERVER.with(|slot| slot.replace(Some(Box::new(observer))));
    LoadObserver { previous }
}

pub(crate) fn load_stage(stage: LoadStage) {
    load_tensors(stage, 0, None);
}

/// Fixed-size callback data: no tensor-name cloning, per-tensor formatting,
/// or native-buffer inspection is needed to report completed work.
pub(crate) fn load_tensors(stage: LoadStage, completed_tensors: u64, total_tensors: Option<u64>) {
    LOAD_OBSERVER.with(|observer| {
        if let Some(observer) = observer.borrow().as_ref() {
            observer(StartupEvent::LoadProgress {
                stage,
                completed_tensors,
                total_tensors,
            });
        }
    });
}

/// The n-gram (Engram) table that a repository keeps in a file of its own is
/// about to be downloaded with the model.
pub(crate) fn separate_table(filename: &str, bytes: u64) {
    let name = filename.rsplit('/').next().unwrap_or(filename);
    let event = StartupEvent::HostedDownload { filename: format!("n-gram table {name}"), bytes };
    LOAD_OBSERVER.with(|observer| match observer.borrow().as_ref() {
        Some(observer) => observer(event),
        None => eprintln!("{}", event.render()),
    });
}

fn valid_artifact_label(value: &str) -> bool {
    matches!(value, "text GGUF" | "multimodal projector")
}

fn valid_filename(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 255
        && !value.contains('/')
        && !value.contains('\\')
        && !value.chars().any(unsafe_display_char)
}

pub(crate) fn render_verified_ready(address: &str) -> String {
    format!("ready: verified hf2q endpoint {}", clean(address))
}

/// Bound untrusted operator-facing text and neutralize terminal controls,
/// including Unicode bidi overrides. Shared by every live terminal surface.
pub(crate) fn terminal_safe_text(value: &str) -> String {
    value
        .chars()
        .take(768)
        .map(|character| {
            if unsafe_display_char(character) {
                '\u{fffd}'
            } else {
                character
            }
        })
        .collect()
}

fn clean(value: &str) -> String {
    terminal_safe_text(value)
}

pub(crate) fn unsafe_display_char(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{061c}'
                | '\u{200e}'
                | '\u{200f}'
                | '\u{202a}'..='\u{202e}'
                | '\u{2066}'..='\u{2069}'
        )
}

pub(crate) fn human_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let bytes = bytes as f64;
    if bytes >= GIB {
        format!("{:.1} GiB", bytes / GIB)
    } else if bytes >= MIB {
        format!("{:.1} MiB", bytes / MIB)
    } else if bytes >= KIB {
        format!("{:.1} KiB", bytes / KIB)
    } else {
        format!("{} B", bytes as u64)
    }
}

/// Human status for a hosted download: smoothed rate and bounded ETA, or an
/// explicit estimating/buffering/stalled state, plus the host-network activity
/// indicator when one is available. Never prints an unbounded ETA.
pub(crate) fn download_status_text(estimate: &TransferEstimate) -> String {
    let rate = estimate
        .bytes_per_second
        .map(|rate| format!("{}/s", human_bytes(rate)));
    let eta = estimate.eta_seconds.map(|eta| {
        if eta >= MAX_ETA_SECONDS {
            "ETA more than 24h".to_owned()
        } else {
            format!("ETA {}", format_duration(Duration::from_secs(eta)))
        }
    });
    let idle = format_duration(Duration::from_millis(estimate.idle_ms));
    let mut status = match estimate.state {
        TransferState::Estimating => match rate {
            Some(rate) => format!("{rate} so far, ETA estimating"),
            None => "rate estimating, ETA estimating".to_owned(),
        },
        TransferState::Transferring => match (rate, eta) {
            (Some(rate), Some(eta)) => format!("{rate}, {eta}"),
            _ => "rate estimating, ETA estimating".to_owned(),
        },
        TransferState::Buffering => {
            let mut text = format!(
                "buffering: nothing written for {idle} while the network is busy; Xet writes chunks after reconstruction"
            );
            if let (Some(rate), Some(eta)) = (rate, eta) {
                text.push_str(&format!("; avg {rate}, {eta}"));
            }
            text
        }
        TransferState::Stalled => format!("stalled: no progress for {idle}"),
    };
    if let Some(received) = estimate.host_received_bytes {
        status.push_str(&format!("; host network rx {}", human_bytes(received)));
        if let Some(rate) = estimate.host_receive_bytes_per_second {
            status.push_str(&format!(" at {}/s", human_bytes(rate)));
        }
    }
    status
}

fn format_millis(milliseconds: u64) -> String {
    format_duration(Duration::from_millis(milliseconds))
}

pub(crate) fn format_duration(duration: Duration) -> String {
    let seconds = duration.as_secs();
    if seconds >= 3600 {
        format!("{}h {:02}m", seconds / 3600, (seconds % 3600) / 60)
    } else if seconds >= 60 {
        format!("{}m {:02}s", seconds / 60, seconds % 60)
    } else if seconds > 0 {
        format!("{}s", seconds)
    } else {
        format!("{:.1}s", duration.as_secs_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_ready_explicitly_rules_out_a_download_and_full_file_hash() {
        let event = StartupEvent::LocalReady {
            quant: "Q6_K".into(),
            origin: StartupOrigin::ManualDownload,
            filename: "qwen.gguf".into(),
        };
        let rendered = event.render();
        assert!(rendered.contains("no model download or full-file hash needed"));
        assert!(rendered.contains("Q6_K"));
        assert!(rendered.contains("manual download"));
        assert!(!rendered.contains("manual_adoption"));
    }

    #[test]
    fn rendered_status_replaces_terminal_controls() {
        let event = StartupEvent::HubMetadata {
            repository: "owner/model\nsecret\u{202e}".into(),
        };
        let rendered = event.render();
        assert!(!rendered.contains('\n'));
        assert!(!rendered.contains('\u{202e}'));
        assert!(rendered.contains('\u{fffd}'));
    }

    #[test]
    fn verification_progress_includes_rate_and_eta() {
        let event = StartupEvent::VerifyProgress {
            artifact: "text GGUF".into(),
            completed_bytes: 5 * 1024 * 1024 * 1024,
            total_bytes: 10 * 1024 * 1024 * 1024,
            elapsed_ms: 5_000,
        };
        let rendered = event.render();
        assert!(rendered.contains("50%"));
        assert!(rendered.contains("GiB/s"));
        assert!(rendered.contains("ETA 5s"));
    }

    fn hosted(estimate: TransferEstimate) -> StartupEvent {
        StartupEvent::HostedDownloadProgress {
            filename: "model-q4_k_m.gguf".into(),
            completed_bytes: 5 * 1024 * 1024 * 1024,
            total_bytes: 10 * 1024 * 1024 * 1024,
            elapsed_ms: 5_000,
            estimate,
        }
    }

    #[test]
    fn hosted_download_progress_includes_bytes_percent_rate_and_eta() {
        let event = hosted(TransferEstimate {
            state: TransferState::Transferring,
            bytes_per_second: Some(1024 * 1024 * 1024),
            eta_seconds: Some(5),
            ..TransferEstimate::default()
        });
        assert!(event.wire_valid());
        let rendered = event.render();
        assert!(rendered.contains("model-q4_k_m.gguf"));
        assert!(rendered.contains("5.0 GiB/10.0 GiB written"));
        assert!(rendered.contains("50%"));
        assert!(rendered.contains("1.0 GiB/s"));
        assert!(rendered.contains("ETA 5s"));
    }

    #[test]
    fn hosted_download_states_render_honestly_and_bounded() {
        let estimating = hosted(TransferEstimate::default()).render();
        assert!(estimating.contains("ETA estimating"), "{estimating}");
        let early = hosted(TransferEstimate {
            bytes_per_second: Some(4 * 1024 * 1024),
            ..TransferEstimate::default()
        });
        assert!(early.wire_valid());
        let early = early.render();
        assert!(
            early.contains("4.0 MiB/s so far, ETA estimating"),
            "{early}"
        );

        let buffering = hosted(TransferEstimate {
            state: TransferState::Buffering,
            bytes_per_second: Some(100 * 1024 * 1024),
            eta_seconds: Some(50),
            idle_ms: 36_000,
            host_received_bytes: Some(9 * 1024 * 1024 * 1024),
            host_receive_bytes_per_second: Some(300 * 1024 * 1024),
        });
        assert!(buffering.wire_valid());
        let buffering = buffering.render();
        assert!(buffering.contains("buffering"), "{buffering}");
        assert!(buffering.contains("36s"), "{buffering}");
        assert!(
            buffering.contains("host network rx 9.0 GiB at 300.0 MiB/s"),
            "{buffering}"
        );

        let stalled = hosted(TransferEstimate {
            state: TransferState::Stalled,
            bytes_per_second: Some(100 * 1024 * 1024),
            idle_ms: 45_000,
            ..TransferEstimate::default()
        })
        .render();
        assert!(
            stalled.contains("stalled: no progress for 45s"),
            "{stalled}"
        );
        assert!(!stalled.contains("ETA"), "{stalled}");

        let slow = hosted(TransferEstimate {
            state: TransferState::Transferring,
            bytes_per_second: Some(1),
            eta_seconds: Some(MAX_ETA_SECONDS),
            ..TransferEstimate::default()
        })
        .render();
        assert!(slow.contains("ETA more than 24h"), "{slow}");
        assert!(!slow.contains("years"), "{slow}");
    }

    #[test]
    fn wire_validation_rejects_paths_and_impossible_progress() {
        assert!(!StartupEvent::LocalReady {
            quant: "Q6_K".into(),
            origin: StartupOrigin::ManualDownload,
            filename: "/private/model.gguf".into(),
        }
        .wire_valid());
        assert!(!StartupEvent::HubMetadata {
            repository: "owner/".into(),
        }
        .wire_valid());
        assert!(!StartupEvent::LocalReady {
            quant: "Q6_K".into(),
            origin: StartupOrigin::ManualDownload,
            filename: "safe\u{202e}fdp.exe".into(),
        }
        .wire_valid());
        assert!(!StartupEvent::VerifyProgress {
            artifact: "text GGUF".into(),
            completed_bytes: 2,
            total_bytes: 1,
            elapsed_ms: 1,
        }
        .wire_valid());
        assert!(!StartupEvent::HostedDownloadProgress {
            filename: "model.gguf".into(),
            completed_bytes: 2,
            total_bytes: 1,
            elapsed_ms: 1,
            estimate: TransferEstimate::default(),
        }
        .wire_valid());
        assert!(!StartupEvent::HostedDownloadProgress {
            filename: "../model.gguf".into(),
            completed_bytes: 1,
            total_bytes: 2,
            elapsed_ms: 1,
            estimate: TransferEstimate::default(),
        }
        .wire_valid());
        assert!(!StartupEvent::HostedDownloadProgress {
            filename: "model.gguf".into(),
            completed_bytes: 1,
            total_bytes: 2,
            elapsed_ms: 1,
            estimate: TransferEstimate {
                state: TransferState::Stalled,
                bytes_per_second: Some(1),
                eta_seconds: Some(1),
                ..TransferEstimate::default()
            },
        }
        .wire_valid());
    }

    #[test]
    fn text_only_fallback_is_bounded_visible_and_control_safe() {
        let event = StartupEvent::TextOnlyFallback {
            reason: TextOnlyReason::ProjectorLoadRejected,
        };
        assert!(event.wire_valid());
        assert!(event.render().contains("serving text-only"));
        let wire = serde_json::to_string(&event).unwrap();
        assert!(wire.contains("projector_load_rejected"));
        assert!(!wire.contains('/'));
    }

    #[test]
    fn every_supported_quant_survives_the_text_load_wire_contract() {
        for quant in super::super::quant_select::QuantType::ALL {
            let event = StartupEvent::TextLoad {
                quant: quant.as_str().into(),
                bytes: 1024,
                filename: "model.gguf".into(),
            };
            let wire = serde_json::to_vec(&event).unwrap();
            assert!(
                wire.len() + crate::serve::CHAT_STARTUP_PROGRESS_PREFIX.len()
                    <= crate::serve::CHAT_STARTUP_PROGRESS_MAX_BYTES
            );
            let decoded: StartupEvent = serde_json::from_slice(&wire).unwrap();
            assert!(decoded.wire_valid(), "{}", quant.as_str());
            assert_eq!(decoded, event);
        }
        assert!(!valid_quant("not_a_quant"));
        assert!(!valid_quant("MXFP4_MOE\n"));
    }

    #[test]
    fn loader_progress_rejects_unknown_stages_and_impossible_work() {
        for wire in [
            r#"{"phase":"load_progress","stage":"secret_path","completed_tensors":0,"total_tensors":null}"#,
            r#"{"phase":"load_progress","stage":"kernel_warmup","completed_tensors":0,"total_tensors":null,"ready":true}"#,
            r#"{"phase":"ready","port":9123}"#,
        ] {
            assert!(serde_json::from_str::<StartupEvent>(wire).is_err());
        }
        for (completed, total) in [(1, None), (0, Some(0)), (2, Some(1))] {
            assert!(!StartupEvent::LoadProgress {
                stage: LoadStage::WeightResidency,
                completed_tensors: completed,
                total_tensors: total,
            }
            .wire_valid());
        }
        let unknown = StartupEvent::LoadProgress {
            stage: LoadStage::KernelWarmup,
            completed_tensors: 0,
            total_tensors: None,
        };
        assert!(unknown.wire_valid());
        assert!(!unknown.render().contains("unknown"));
        assert!(!unknown.render().contains('%'));
    }

    #[test]
    fn coalesced_startup_snapshots_preserve_producer_age_and_final_counts() {
        let inbox = StartupInbox::default();
        for completed in 0..=1043 {
            inbox.record_at(StartupEvent::LoadProgress {
                stage: LoadStage::WeightResidency,
                completed_tensors: completed,
                total_tensors: Some(1043),
            }, Some(1000 + completed));
        }
        inbox.record_at(StartupEvent::LoadProgress {
            stage: LoadStage::WeightResidency,
            completed_tensors: 1043,
            total_tensors: Some(1043),
        }, Some(5000));
        let last = inbox.latest().unwrap();
        assert_eq!(last.last_real_update_ms, Some(2043));
        assert_eq!(last.stage_started_ms, Some(1000));
        inbox.record_at(StartupEvent::LoadProgress {
            stage: LoadStage::WeightPreparation,
            completed_tensors: 0,
            total_tensors: None,
        }, Some(6000));
        let pending = inbox.pending(0);
        assert_eq!(pending.len(), 2);
        assert!(matches!(pending[0].event,
            StartupEvent::LoadProgress { completed_tensors: 1043, .. }));
        assert!(matches!(pending[1].event,
            StartupEvent::LoadProgress { stage: LoadStage::WeightPreparation, .. }));
        assert_eq!(pending[1].last_real_update_ms, Some(6000));
    }

    #[test]
    fn text_ready_never_claims_that_a_projector_is_loading() {
        assert_eq!(
            StartupEvent::TextReady { elapsed_ms: 7 }.heartbeat_label(),
            "finishing server startup"
        );
    }
}

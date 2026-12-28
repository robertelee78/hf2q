//! Bounded server-authoritative artifact selections for diagnostic chat.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::input::hf_download::{HubGgufArtifact, HubGgufCatalog};
use crate::serve::api::local_artifacts::{LocalArtifactCatalog, LocalGgufArtifact};

pub const ARTIFACT_CATALOG_SCHEMA: &str = "hf2q.artifact-resolution.v2";
pub const LOCAL_ARTIFACT_CATALOG_SCHEMA: &str = "hf2q.local-artifact-resolution.v1";
const CANDIDATE_TTL: Duration = Duration::from_secs(10 * 60);
const MAX_CANDIDATES: usize = 512;
const HUB_CONCURRENCY: usize = 2;
const HUB_TRANSFER_CONCURRENCY: usize = 2;
const LOCAL_VERIFY_CONCURRENCY: usize = 1;

#[derive(Clone, Debug)]
pub enum StoredArtifact {
    Hosted(HubGgufArtifact),
    Local(LocalGgufArtifact),
}

#[derive(Clone, Debug)]
struct StoredCandidate {
    artifact: StoredArtifact,
    issued_at: Instant,
}

#[derive(Debug, Default)]
struct CatalogState {
    candidates: HashMap<String, StoredCandidate>,
}

/// The server retains exact revision/size/SHA descriptors and gives clients
/// only opaque candidate ids. A client therefore cannot downgrade immutable
/// catalog facts or make activation re-resolve a mutable branch.
#[derive(Clone, Debug)]
pub struct ArtifactCatalogCoordinator {
    state: Arc<Mutex<CatalogState>>,
    hub_slots: Arc<Semaphore>,
    transfer_slots: Arc<Semaphore>,
    local_verify_slots: Arc<Semaphore>,
}

impl Default for ArtifactCatalogCoordinator {
    fn default() -> Self {
        Self {
            state: Arc::new(Mutex::new(CatalogState::default())),
            hub_slots: Arc::new(Semaphore::new(HUB_CONCURRENCY)),
            transfer_slots: Arc::new(Semaphore::new(HUB_TRANSFER_CONCURRENCY)),
            local_verify_slots: Arc::new(Semaphore::new(LOCAL_VERIFY_CONCURRENCY)),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("artifact catalog is busy; retry shortly")]
    Busy,
    #[error("hosted artifact transfers are busy; retry shortly")]
    TransferBusy,
    #[error("local artifact verification is busy; retry shortly")]
    LocalVerifyBusy,
    #[error("artifact selection expired or is unknown; refresh the catalog")]
    Gone,
    #[error("artifact catalog state is unavailable")]
    State,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct ArtifactCatalogView {
    pub schema_version: &'static str,
    pub repository: String,
    pub revision: String,
    pub candidates: Vec<ArtifactCandidateView>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct ArtifactCandidateView {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
    pub filename: String,
    pub bytes: u64,
    pub quant_hint: Option<String>,
    pub role: String,
    pub selectable: bool,
    pub unavailable_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) members: Vec<crate::core::provenance::artifact_identity::set::SetMember>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) catalog_identity_sha256: Option<String>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct LocalArtifactCatalogView {
    pub schema_version: &'static str,
    pub candidates: Vec<LocalArtifactCandidateView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct LocalArtifactCandidateView {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
    pub repository: String,
    pub revision: String,
    pub filename: String,
    pub bytes: u64,
    pub quant_hint: String,
    pub origin: String,
    pub role: String,
    pub selectable: bool,
    pub unavailable_reason: Option<String>,
}

impl ArtifactCatalogCoordinator {
    pub fn try_hub_slot(&self) -> Result<OwnedSemaphorePermit, CatalogError> {
        Arc::clone(&self.hub_slots)
            .try_acquire_owned()
            .map_err(|_| CatalogError::Busy)
    }

    pub fn try_transfer_slot(&self) -> Result<OwnedSemaphorePermit, CatalogError> {
        Arc::clone(&self.transfer_slots)
            .try_acquire_owned()
            .map_err(|_| CatalogError::TransferBusy)
    }

    pub fn try_local_verify_slot(&self) -> Result<OwnedSemaphorePermit, CatalogError> {
        Arc::clone(&self.local_verify_slots)
            .try_acquire_owned()
            .map_err(|_| CatalogError::LocalVerifyBusy)
    }

    pub fn register_hosted(
        &self,
        catalog: HubGgufCatalog,
    ) -> Result<ArtifactCatalogView, CatalogError> {
        let sets = crate::input::hf_download::gguf_set::catalog_choices(&catalog)
            .map_err(|_| CatalogError::State)?;
        let now = Instant::now();
        let mut state = self.state.lock().map_err(|_| CatalogError::State)?;
        state
            .candidates
            .retain(|_, candidate| now.duration_since(candidate.issued_at) < CANDIDATE_TTL);
        let issued = catalog
            .artifacts
            .iter()
            .filter(|artifact| artifact.selectable)
            .count();
        if issued > MAX_CANDIDATES {
            return Err(CatalogError::State);
        }
        while state.candidates.len() + issued > MAX_CANDIDATES {
            remove_oldest(&mut state.candidates);
        }
        let mut candidates = Vec::with_capacity(catalog.artifacts.len());
        for artifact in catalog.artifacts {
            if !artifact.selectable
                && crate::input::hf_download::gguf_set::split_name(&artifact.filename).is_some()
            {
                continue;
            }
            let candidate_id = if artifact.selectable {
                let id = uuid::Uuid::new_v4().to_string();
                state.candidates.insert(
                    id.clone(),
                    StoredCandidate {
                        artifact: StoredArtifact::Hosted(artifact.clone()),
                        issued_at: now,
                    },
                );
                Some(id)
            } else {
                None
            };
            candidates.push(ArtifactCandidateView {
                candidate_id,
                filename: artifact.filename,
                bytes: artifact.bytes,
                quant_hint: artifact.quant_hint,
                role: artifact.role,
                selectable: artifact.selectable,
                unavailable_reason: artifact.unavailable_reason,
                members: Vec::new(),
                catalog_identity_sha256: None,
            });
        }
        for choice in sets {
            let set = choice.set();
            candidates.push(ArtifactCandidateView {
                candidate_id: None,
                filename: set.members[0].filename.clone(),
                bytes: set.bytes().map_err(|_| CatalogError::State)?,
                quant_hint: Some(set.selector.clone()),
                role: "text_model_set".into(),
                selectable: false,
                unavailable_reason: Some(choice.unavailable_reason.clone().unwrap_or_else(|| "complete set resolved; split-set runtime admission is not qualified in this build".into())),
                members: set.members.clone(),
                catalog_identity_sha256: choice.unavailable_reason.is_none().then(|| set.identity_sha256.clone()),
            });
        }
        Ok(ArtifactCatalogView {
            schema_version: ARTIFACT_CATALOG_SCHEMA,
            repository: catalog.repository,
            revision: catalog.revision,
            candidates,
        })
    }

    pub fn register_local(
        &self,
        catalog: LocalArtifactCatalog,
    ) -> Result<LocalArtifactCatalogView, CatalogError> {
        let now = Instant::now();
        let mut state = self.state.lock().map_err(|_| CatalogError::State)?;
        prune_expired(&mut state, now);
        let issued = catalog
            .artifacts
            .iter()
            .filter(|artifact| artifact.selectable)
            .count();
        if issued > MAX_CANDIDATES {
            return Err(CatalogError::State);
        }
        while state.candidates.len() + issued > MAX_CANDIDATES {
            remove_oldest(&mut state.candidates);
        }
        let mut candidates = Vec::with_capacity(catalog.artifacts.len());
        for artifact in catalog.artifacts {
            let candidate_id = if artifact.selectable {
                let id = uuid::Uuid::new_v4().to_string();
                state.candidates.insert(
                    id.clone(),
                    StoredCandidate {
                        artifact: StoredArtifact::Local(artifact.clone()),
                        issued_at: now,
                    },
                );
                Some(id)
            } else {
                None
            };
            candidates.push(LocalArtifactCandidateView {
                candidate_id,
                repository: artifact.repository,
                revision: artifact.revision,
                filename: artifact.filename,
                bytes: artifact.bytes,
                quant_hint: artifact.quant_hint,
                origin: artifact.provenance.as_str().to_owned(),
                role: "text_model".into(),
                selectable: artifact.selectable,
                unavailable_reason: artifact.unavailable_reason,
            });
        }
        Ok(LocalArtifactCatalogView {
            schema_version: LOCAL_ARTIFACT_CATALOG_SCHEMA,
            candidates,
            warnings: catalog.warnings,
        })
    }

    pub fn resolve(&self, candidate_id: &str) -> Result<StoredArtifact, CatalogError> {
        let now = Instant::now();
        let mut state = self.state.lock().map_err(|_| CatalogError::State)?;
        let candidate = state
            .candidates
            .get(candidate_id)
            .filter(|candidate| now.duration_since(candidate.issued_at) < CANDIDATE_TTL)
            .cloned();
        if candidate.is_none() {
            state.candidates.remove(candidate_id);
        }
        candidate
            .map(|candidate| candidate.artifact)
            .ok_or(CatalogError::Gone)
    }
}

fn prune_expired(state: &mut CatalogState, now: Instant) {
    state
        .candidates
        .retain(|_, candidate| now.duration_since(candidate.issued_at) < CANDIDATE_TTL);
}

fn remove_oldest(candidates: &mut HashMap<String, StoredCandidate>) {
    let oldest = candidates
        .iter()
        .map(|(id, candidate)| (candidate.issued_at, id.clone()))
        .min_by_key(|(issued_at, _)| *issued_at);
    if let Some((_, id)) = oldest {
        candidates.remove(&id);
    }
}

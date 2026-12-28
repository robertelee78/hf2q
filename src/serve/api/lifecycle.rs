//! ADR-047 diagnostic model-lifecycle coordination.
//!
//! Ordinary OpenAI requests take a shared admission guard while resolving an
//! engine and acquiring a generation-bound lease. Explicit diagnostic
//! switching takes the exclusive guard, marks exact victims draining, and
//! waits for those leases (including SSE response bodies) to disappear before
//! spilling or stopping a worker.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use tokio::sync::{Notify, OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock};

use crate::serve::load_diagnostic::PublicLoadDiagnostic;
use crate::serve::multi_model::{
    AdmissionOutcome, HotSwapError, HotSwapManager, LoadedEngine, LoadedSummary, NonEvictingLoad,
    PreparedEvictionError,
};
use crate::serve::quant_select::QuantType;

const SERVING: u8 = 0;
const DRAINING: u8 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelIdentity {
    pub pool_key: String,
    pub generation: u64,
}

impl ModelIdentity {
    pub fn from_summary(summary: &LoadedSummary) -> Self {
        Self {
            pool_key: summary.pool_key.clone(),
            generation: summary.generation,
        }
    }

    pub fn from_engine<E>(engine: &LoadedEngine<E>) -> Self {
        Self {
            pool_key: format!("{}@{}", engine.repo, engine.quant.as_str()),
            generation: engine.generation,
        }
    }
}

#[derive(Debug)]
struct ModelActivity {
    identity: ModelIdentity,
    phase: AtomicU8,
    active: AtomicUsize,
    idle: Notify,
}

#[derive(Debug)]
struct LifecycleInner {
    activities: Mutex<HashMap<ModelIdentity, Arc<ModelActivity>>>,
}

/// AppState-owned admission gate and generation-bound activity registry.
#[derive(Debug, Clone)]
pub struct ModelLifecycleCoordinator {
    gate: Arc<RwLock<()>>,
    inner: Arc<LifecycleInner>,
}

impl Default for ModelLifecycleCoordinator {
    fn default() -> Self {
        Self {
            gate: Arc::new(RwLock::new(())),
            inner: Arc::new(LifecycleInner {
                activities: Mutex::new(HashMap::new()),
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LifecycleError {
    Draining(ModelIdentity),
    DrainTimeout {
        victims: Vec<ModelIdentity>,
        timeout: Duration,
    },
    RegistryPoisoned,
    PoolPoisoned,
    StalePlan {
        expected_revision: u64,
        actual_revision: u64,
    },
    VictimPlanChanged,
    PrepareFailed(PreparedEvictionError),
    ShutdownFailed(String),
    LoadFailed(PublicLoadDiagnostic),
    PostCommitFailed(String),
}

impl std::fmt::Display for LifecycleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Draining(identity) => write!(
                f,
                "model {} generation {} is draining; restart the server if it does not recover",
                identity.pool_key, identity.generation
            ),
            Self::DrainTimeout { victims, timeout } => write!(
                f,
                "timed out after {timeout:?} draining model generations: {}",
                victims
                    .iter()
                    .map(|id| format!("{}#{}", id.pool_key, id.generation))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::RegistryPoisoned => write!(f, "model lifecycle registry mutex poisoned"),
            Self::PoolPoisoned => write!(f, "model pool rwlock poisoned"),
            Self::StalePlan {
                expected_revision,
                actual_revision,
            } => write!(
                f,
                "confirmed pool revision is stale: expected {expected_revision}, actual {actual_revision}"
            ),
            Self::VictimPlanChanged => write!(f, "confirmed eviction victim plan changed"),
            Self::PrepareFailed(error) => write!(f, "eviction preparation failed: {error}"),
            Self::ShutdownFailed(error) => write!(f, "victim worker shutdown failed: {error}"),
            Self::LoadFailed(error) => write!(f, "replacement model load failed: {error}"),
            Self::PostCommitFailed(error) => {
                write!(f, "model switch failed after victim removal: {error}")
            }
        }
    }
}

impl std::error::Error for LifecycleError {}

impl LifecycleError {
    /// Whether a failed explicit switch can have crossed the draining or
    /// eviction boundary and therefore requires process restart before the
    /// endpoint can be trusted for further diagnostic activation.
    pub fn requires_restart(&self) -> bool {
        matches!(
            self,
            Self::DrainTimeout { .. }
                | Self::PrepareFailed(_)
                | Self::ShutdownFailed(_)
                | Self::LoadFailed(_)
                | Self::PostCommitFailed(_)
        )
    }
}

impl ModelLifecycleCoordinator {
    pub async fn read_admission(&self) -> OwnedRwLockReadGuard<()> {
        Arc::clone(&self.gate).read_owned().await
    }

    pub async fn write_admission(&self) -> OwnedRwLockWriteGuard<()> {
        Arc::clone(&self.gate).write_owned().await
    }

    /// Acquire a lease for the exact engine generation. Callers hold a
    /// shared admission guard through engine resolution and this call.
    pub fn acquire<E>(&self, engine: &Arc<LoadedEngine<E>>) -> Result<ModelLease, LifecycleError> {
        self.acquire_identity(ModelIdentity::from_engine(engine))
    }

    fn acquire_identity(&self, identity: ModelIdentity) -> Result<ModelLease, LifecycleError> {
        let mut activities = self
            .inner
            .activities
            .lock()
            .map_err(|_| LifecycleError::RegistryPoisoned)?;
        let activity = Arc::clone(activities.entry(identity.clone()).or_insert_with(|| {
            Arc::new(ModelActivity {
                identity,
                phase: AtomicU8::new(SERVING),
                active: AtomicUsize::new(0),
                idle: Notify::new(),
            })
        }));
        if activity.phase.load(Ordering::Acquire) == DRAINING {
            return Err(LifecycleError::Draining(activity.identity.clone()));
        }
        activity.active.fetch_add(1, Ordering::AcqRel);
        Ok(ModelLease {
            activity,
            coordinator: Arc::downgrade(&self.inner),
        })
    }

    /// Mark exact generations draining before waiting. The registry lock
    /// covers creation plus the phase transition, closing the last-lease
    /// drop/removal race.
    pub fn begin_drain(
        &self,
        victims: &[LoadedSummary],
    ) -> Result<Vec<DrainHandle>, LifecycleError> {
        let mut activities = self
            .inner
            .activities
            .lock()
            .map_err(|_| LifecycleError::RegistryPoisoned)?;
        let mut handles = Vec::with_capacity(victims.len());
        for victim in victims {
            let identity = ModelIdentity::from_summary(victim);
            let activity = Arc::clone(activities.entry(identity.clone()).or_insert_with(|| {
                Arc::new(ModelActivity {
                    identity,
                    phase: AtomicU8::new(SERVING),
                    active: AtomicUsize::new(0),
                    idle: Notify::new(),
                })
            }));
            activity.phase.store(DRAINING, Ordering::Release);
            handles.push(DrainHandle { activity });
        }
        Ok(handles)
    }

    pub async fn wait_for_zero(
        &self,
        drains: &[DrainHandle],
        timeout: Duration,
    ) -> Result<(), LifecycleError> {
        let victims = drains
            .iter()
            .map(|handle| handle.activity.identity.clone())
            .collect::<Vec<_>>();
        let wait = async {
            for handle in drains {
                loop {
                    let notified = handle.activity.idle.notified();
                    if handle.activity.active.load(Ordering::Acquire) == 0 {
                        break;
                    }
                    notified.await;
                }
            }
        };
        tokio::time::timeout(timeout, wait)
            .await
            .map_err(|_| LifecycleError::DrainTimeout { victims, timeout })
    }

    /// Forget successfully removed generations. Failure paths deliberately
    /// skip this call, leaving the generation unavailable for new leases.
    pub fn finish_removal(&self, drains: &[DrainHandle]) -> Result<(), LifecycleError> {
        let mut activities = self
            .inner
            .activities
            .lock()
            .map_err(|_| LifecycleError::RegistryPoisoned)?;
        for drain in drains {
            if activities
                .get(&drain.activity.identity)
                .is_some_and(|current| Arc::ptr_eq(current, &drain.activity))
            {
                activities.remove(&drain.activity.identity);
            }
        }
        Ok(())
    }

    /// Execute ADR-047's explicit, revision-bound switch. The exclusive
    /// admission guard is held for the state transition, but request execution
    /// is represented only by leases and therefore drains without deadlock.
    pub async fn switch<E, Shutdown, ShutdownFuture, Load, LoadFuture>(
        &self,
        pool: Arc<std::sync::RwLock<HotSwapManager<E>>>,
        confirmation: SwitchConfirmation,
        drain_timeout: Duration,
        shutdown: Shutdown,
        load: Load,
    ) -> Result<NonEvictingLoad<E>, LifecycleError>
    where
        E: Send + Sync + 'static,
        Shutdown: Fn(Arc<LoadedEngine<E>>) -> ShutdownFuture,
        ShutdownFuture: std::future::Future<Output = anyhow::Result<()>>,
        Load: FnOnce(Arc<std::sync::RwLock<HotSwapManager<E>>>) -> LoadFuture,
        LoadFuture: std::future::Future<Output = Result<NonEvictingLoad<E>, HotSwapError>>,
    {
        let _admission_guard = self.write_admission().await;
        self.validate_switch_confirmation(&pool, &confirmation)?;

        let drains = self.begin_drain(&confirmation.victims)?;
        self.wait_for_zero(&drains, drain_timeout).await?;

        let prepared = {
            let manager = pool.read().map_err(|_| LifecycleError::PoolPoisoned)?;
            manager
                .prepare_evictions(confirmation.expected_revision, &confirmation.victims)
                .map_err(LifecycleError::PrepareFailed)?
        };

        for engine in prepared.engines().cloned().collect::<Vec<_>>() {
            shutdown(engine)
                .await
                .map_err(|error| LifecycleError::ShutdownFailed(format!("{error:#}")))?;
        }

        {
            let mut manager = pool.write().map_err(|_| LifecycleError::PoolPoisoned)?;
            manager
                .commit_prepared(prepared)
                .map_err(LifecycleError::PrepareFailed)?;
        }
        self.finish_removal(&drains).map_err(|error| {
            LifecycleError::PostCommitFailed(format!("activity cleanup failed: {error}"))
        })?;

        match load(Arc::clone(&pool)).await.map_err(|error| {
            tracing::error!(
                error = %crate::serve::load_diagnostic::private_hotswap_diagnostic(&error),
                "explicit model switch replacement load failed"
            );
            LifecycleError::LoadFailed(crate::serve::load_diagnostic::public_hotswap_diagnostic(
                &error,
            ))
        })? {
            NonEvictingLoad::Conflict(_) => Err(LifecycleError::PostCommitFailed(
                "replacement admission conflicted after the confirmed victims were removed"
                    .to_owned(),
            )),
            loaded => Ok(loaded),
        }
    }

    /// Pure preflight for an explicit switch receipt. Callers that need the
    /// result to remain stable while acting must hold the admission write
    /// guard; [`Self::switch`] always re-runs this check under its own guard.
    pub fn validate_switch_confirmation<E>(
        &self,
        pool: &Arc<std::sync::RwLock<HotSwapManager<E>>>,
        confirmation: &SwitchConfirmation,
    ) -> Result<(), LifecycleError> {
        let manager = pool.read().map_err(|_| LifecycleError::PoolPoisoned)?;
        let actual_revision = manager.pool_stats().revision;
        if actual_revision != confirmation.expected_revision {
            return Err(LifecycleError::StalePlan {
                expected_revision: confirmation.expected_revision,
                actual_revision,
            });
        }
        let plan = manager.admission_plan(
            &confirmation.candidate_repo,
            confirmation.candidate_quant,
            confirmation.candidate_bytes,
        );
        let planned_keys = match plan.outcome {
            AdmissionOutcome::WouldEvict { victims, .. } => victims
                .into_iter()
                .map(|victim| victim.repo_id)
                .collect::<Vec<_>>(),
            _ => return Err(LifecycleError::VictimPlanChanged),
        };
        let confirmed_keys = confirmation
            .victims
            .iter()
            .map(|victim| victim.pool_key.clone())
            .collect::<Vec<_>>();
        if planned_keys != confirmed_keys {
            return Err(LifecycleError::VictimPlanChanged);
        }
        let current = manager
            .iter_loaded()
            .filter(|entry| confirmed_keys.contains(&entry.pool_key))
            .collect::<Vec<_>>();
        if current != confirmation.victims {
            return Err(LifecycleError::VictimPlanChanged);
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct SwitchConfirmation {
    pub candidate_repo: String,
    pub candidate_quant: QuantType,
    pub candidate_bytes: u64,
    pub expected_revision: u64,
    pub victims: Vec<LoadedSummary>,
}

/// RAII request lifetime. This type is intentionally non-cloneable: one
/// successful acquire corresponds to one decrement on Drop.
#[derive(Debug)]
pub struct ModelLease {
    activity: Arc<ModelActivity>,
    coordinator: Weak<LifecycleInner>,
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        let previous = self.activity.active.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(previous > 0, "model lease active count underflow");
        if previous != 1 {
            return;
        }
        self.activity.idle.notify_waiters();
        if self.activity.phase.load(Ordering::Acquire) == DRAINING {
            return;
        }
        if let Some(inner) = self.coordinator.upgrade() {
            if let Ok(mut activities) = inner.activities.lock() {
                if activities
                    .get(&self.activity.identity)
                    .is_some_and(|current| Arc::ptr_eq(current, &self.activity))
                {
                    activities.remove(&self.activity.identity);
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct DrainHandle {
    activity: Arc<ModelActivity>,
}

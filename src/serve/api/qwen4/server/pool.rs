//! One resident, never an alias for a quant supported by the ordinary
//! engine. Serialize only admission, queue handoff and eviction, not decode.
use super::{Model, Service};
use crate::serve::{
    api::{
        control::{ModelActivationAction, ModelActivationRequest},
        measurement,
        qwen4::{worker, Job},
    },
    multi_model::{EngineConfig, LoadedHandle, LoadedPool},
    qwen4_admission, startup_progress,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    sync::{atomic::Ordering::Acquire, mpsc::sync_channel},
    thread::{self, JoinHandle},
};
use tokio::sync::mpsc;

struct Owner {
    model: String,
    generation: u64,
    queue: mpsc::Sender<Job>,
    thread: JoinHandle<Result<()>>,
    glp: Option<Value>,
    glp_alpha: Option<f32>,
}

/// Tells the live screen when the worker panics.
struct Fall;

impl Drop for Fall {
    fn drop(&mut self) {
        if thread::panicking() {
            crate::serve::operator_ui::engine_unhealthy("Qwen4 worker stopped: internal error".into());
        }
    }
}

fn join(thread: JoinHandle<Result<()>>) -> Result<()> {
    thread
        .join()
        .map_err(|_| anyhow::anyhow!("Qwen4 worker panicked"))?
}

pub(super) struct Pool {
    entries: LoadedPool,
    owner: Option<Owner>,
    config: EngineConfig,
    generation: u64,
}

impl Pool {
    pub(super) fn new(budget: u64, config: EngineConfig) -> Self {
        Self {
            entries: LoadedPool::with_capacity_and_budget(1, budget),
            owner: None,
            config,
            generation: 0,
        }
    }

    pub(super) fn ready(&self, model: &str) -> bool {
        self.owner
            .as_ref()
            .is_some_and(|w| w.model == model && !w.queue.is_closed())
    }

    pub(super) fn failed(&self) -> bool {
        self.owner.as_ref().is_some_and(|w| w.queue.is_closed())
    }

    pub(super) fn status(&self) -> Value {
        let residents: Vec<_> = self
            .entries
            .iter()
            .map(|entry| {
                json!({
                    "pool_key":entry.repo_id, "quant":entry.quant,
                    "bytes_resident":entry.bytes_resident, "generation":self.generation,
                    "ready":self.ready(&entry.repo_id),
                })
            })
            .collect();
        json!({
            "schema":"hf2q.qwen4exp.pool.v1", "revision":self.entries.revision(),
            "budget_bytes":self.entries.memory_budget_bytes(),
            "committed_bytes":self.entries.total_resident_bytes(), "residents":residents,
        })
    }

    /// The shared diagnostic runtime shape (ADR-047), so `hf2q chat` and any
    /// other control-plane consumer needs no Qwen4 special case. The numbers
    /// are this pool's, named as the shared schema spells them.
    pub(super) fn runtime(&self) -> Value {
        let status = self.status();
        // A worker that failed steers nothing any more.
        let owner = self.owner.as_ref().filter(|w| !w.queue.is_closed());
        json!({
            "schema_version": crate::serve::api::control::HF2Q_RUNTIME_SCHEMA,
            "backend": "mlx-native",
            "capabilities": {
                "model_activation": crate::serve::api::control::HF2Q_ACTIVATION_SCHEMA,
                "non_evicting_load": true,
                "diagnostic_no_evict_header": {
                    "name": crate::serve::api::DIAGNOSTIC_NO_EVICT_HEADER,
                    "value": crate::serve::api::DIAGNOSTIC_NO_EVICT_VALUE,
                },
                "explicit_revision_bound_switch": true,
            },
            "pool": {
                "revision": self.entries.revision(),
                "loaded_count": self.entries.iter().count(),
                "capacity_models": 1,
                "total_resident_bytes": self.entries.total_resident_bytes(),
                "memory_budget_bytes": self.entries.memory_budget_bytes(),
                "resident": status["residents"],
            },
            "measurement_snapshot": owner
                .map(|owner| measurement::glp_snapshot(owner.glp.is_some(), owner.glp_alpha)),
            "glp": owner.and_then(|owner| owner.glp.as_ref()),
            "qwen4exp": status,
        })
    }

    pub(super) fn stop(&mut self) -> Result<()> {
        if let Some(owner) = self.owner.take() {
            drop(owner.queue);
            let result = join(owner.thread);
            self.entries.remove(&owner.model);
            result?;
            crate::serve::resident_memory::await_kernel_reclaim()?;
        }
        Ok(())
    }

    pub(super) fn evict(&mut self, model: &Model, revision: u64) -> Result<()> {
        ensure!(
            revision == self.entries.revision(),
            "stale Qwen4 pool revision"
        );
        let owner = self.owner.as_ref().context("no resident Qwen4 worker")?;
        ensure!(owner.model == model.id, "Qwen4 victim mismatch");
        ensure!(owner.queue.strong_count() == 1, "Qwen4 queue in use");
        self.stop()
    }

    pub(super) fn control(
        &mut self,
        service: &Service,
        model: &Model,
        request: ModelActivationRequest,
    ) -> Result<Value> {
        if let Some(id) = request.candidate_id {
            ensure!(id == model.candidate(), "stale Qwen4 candidate");
        }
        if let Some(revision) = request.expected_revision {
            ensure!(
                revision == self.entries.revision(),
                "stale Qwen4 pool revision"
            );
        }
        if request.action == ModelActivationAction::Switch {
            let [victim] = request.victims.as_slice() else {
                anyhow::bail!("Qwen4 switch requires one exact victim");
            };
            let owner = self.owner.as_ref().context("missing Qwen4 victim")?;
            let entry = self.entries.get(&owner.model).context("missing resident")?;
            ensure!(
                request.expected_revision.is_some()
                    && owner.queue.strong_count() == 1
                    && owner.generation == victim.generation
                    && entry.repo_id == victim.pool_key
                    && entry.quant == victim.quant
                    && entry.bytes_resident == victim.bytes_resident,
                "stale or busy Qwen4 victim"
            );
            qwen4_admission::check_glp(&model.files, &mut self.config)?;
            self.stop()?;
        } else {
            ensure!(request.victims.is_empty(), "unexpected Qwen4 victims");
        }
        if request.action != ModelActivationAction::Probe {
            self.load(service, model)?;
        }
        Ok(json!({"candidate":model.json(self.ready(&model.id)),"pool":self.status()}))
    }

    pub(super) fn load(&mut self, service: &Service, model: &Model) -> Result<mpsc::Sender<Job>> {
        ensure!(!service.shutdown.load(Acquire), "Qwen4 shutting down");
        if let Some(owner) = self.owner.as_ref() {
            ensure!(
                owner.model == model.id,
                "Qwen4 pool occupied; switch or evict explicitly"
            );
            ensure!(
                !owner.queue.is_closed(),
                "Qwen4 worker failed; evict before reload"
            );
            self.entries.touch(&owner.model);
            return Ok(owner.queue.clone());
        }
        let config = self.config.clone();
        let glp_alpha = config.glp_alpha;
        let budget = self.entries.memory_budget_bytes();
        let files = model.files.clone();
        let path = model.path.clone();
        let shutdown = service.shutdown.clone();
        let vocab = service.vocab.clone();
        let (queue, jobs) = mpsc::channel(config.queue_capacity);
        let (send, recv) = sync_channel(64);
        let thread = thread::Builder::new()
            .name("qwen4exp".into())
            .spawn(move || {
                let _fall = Fall;
                let events = send.clone();
                // A slow terminal never holds up the load.
                let _progress = startup_progress::observe_load(move |event| {
                    let _ = events.try_send(worker::Loading::Event(event));
                });
                let runtime = qwen4_admission::activate(files, &path, &config, budget)?;
                worker::run(runtime, &vocab, jobs, send, shutdown)
            })?;
        let loaded = loop {
            match recv.recv() {
                Ok(worker::Loading::Event(event)) => startup_progress::forward(event),
                Ok(worker::Loading::Ready(loaded)) => break Some(loaded),
                Err(_) => break None,
            }
        };
        let Some(worker::Loaded { peak, glp }) = loaded else {
            join(thread)?;
            anyhow::bail!("Qwen4 worker closed during load");
        };
        let publish = (|| -> Result<()> {
            ensure!(
                !service.shutdown.load(Acquire),
                "cancelled Qwen4 activation"
            );
            ensure!(self.entries.is_empty(), "unexpected Qwen4 resident");
            self.entries
                .insert(LoadedHandle::new(&model.id, &model.quant, peak))?;
            Ok(())
        })();
        if let Err(error) = publish {
            drop(queue);
            join(thread)?;
            return Err(error);
        }
        crate::serve::operator_ui::engine_recovered();
        self.generation += 1;
        self.owner = Some(Owner {
            model: model.id.clone(),
            generation: self.generation,
            queue: queue.clone(),
            thread,
            glp,
            glp_alpha,
        });
        Ok(queue)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        if let Err(error) = self.stop() {
            tracing::error!("Qwen4 teardown failed: {error:#}");
        }
    }
}

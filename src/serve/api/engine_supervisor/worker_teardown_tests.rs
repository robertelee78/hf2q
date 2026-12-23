//! The memory reservation of a model follows the teardown of the worker
//! thread that owns it ([`WorkerTeardown`]). Model-free: the worker body, the
//! thread's caches and the flush are stand-ins.

use std::path::Path;
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;

use super::{spawn_supervised_worker, DeferredFlush, EngineSupervisor, WorkerTeardown};
use crate::serve::dflash2_policy::tests::{env, qwen38, Store};
use crate::serve::dflash2_policy::{
    decide, route_upper_bound, HostFacts, Selection, TargetFacts, MEMORY_RESERVE_BYTES,
};
use crate::serve::resident_memory::{Ledger, Reservation};

const GIB: u64 = 1 << 30;
const KV: u64 = 4 * GIB;

/// A host with room for one Qwen3.8 and its whole profile.
struct Host {
    facts: TargetFacts,
    physical: u64,
    one_engine: u64,
    ledger: Arc<Ledger>,
}

impl Host {
    fn new() -> Self {
        let facts = qwen38();
        let route = route_upper_bound(&facts, &env(&[]), &|_| None);
        let one_engine = facts.model_file_bytes + KV + route;
        Self {
            physical: MEMORY_RESERVE_BYTES + one_engine,
            one_engine,
            facts,
            ledger: Ledger::new(),
        }
    }

    /// What `serve::load_engine` does before it loads: decide against what
    /// is resident and reserve the decision, as one transaction.
    fn load(&self) -> (Selection, Reservation) {
        self.ledger
            .admit(Path::new("/second.gguf"), |resident_bytes| {
                let selection = decide(
                    &self.facts,
                    HostFacts {
                        physical_bytes: self.physical,
                        available_bytes: self.physical,
                        kv_budget_bytes: KV,
                        resident_bytes,
                    },
                    &env(&[]),
                    &Store::cached(),
                    &|_| None,
                )?;
                let commitment = selection.commitment;
                anyhow::Ok((selection, commitment))
            })
            .expect("auto never fails")
    }
}

/// Stands for something the worker owns: reports when it is dropped.
struct Owned(&'static str, Sender<&'static str>);

impl Drop for Owned {
    fn drop(&mut self) {
        let _ = self.1.send(self.0);
    }
}

/// Runs one worker to the end of its teardown with the given outcomes and
/// returns the ledger total afterwards.
fn total_after_teardown(
    body_panics: bool,
    release: fn() -> anyhow::Result<()>,
    flush: fn() -> anyhow::Result<()>,
) -> u64 {
    let host = Host::new();
    let (_selection, reservation) = host.load();
    let (events, seen) = channel::<&'static str>();
    let model = Owned("model dropped", events);
    let teardown = WorkerTeardown::new(Some(reservation), move || {
        release()?;
        Ok(Box::new(flush) as DeferredFlush)
    });
    let supervisor = EngineSupervisor::new_with_monitor_start(|_| Ok(()));
    spawn_supervised_worker(
        "teardown-outcome-test",
        supervisor.clone(),
        teardown,
        move |_| {
            let _model = model;
            if body_panics {
                panic!("synthetic worker failure");
            }
        },
    )
    .expect("spawn")
    .join()
    .expect("teardown thread");
    assert_eq!(seen.recv(), Ok("model dropped"));
    assert_eq!(supervisor.is_healthy(), !body_panics);
    let total = host.ledger.total();
    assert!(total == 0 || total == host.one_engine);
    total
}

fn done() -> anyhow::Result<()> {
    Ok(())
}

#[test]
fn a_clean_teardown_releases_the_memory_also_after_the_worker_panicked() {
    assert_eq!(total_after_teardown(false, done, done), 0);
    // The panic unwound the body and dropped the model; the teardown that
    // followed is complete.
    assert_eq!(total_after_teardown(true, done, done), 0);
}

#[test]
fn a_worker_without_a_reservation_tears_down_the_same_way() {
    let (events, seen) = channel::<&'static str>();
    let flush_events = events.clone();
    let teardown = WorkerTeardown::new(None, move || {
        let _ = events.send("thread caches released");
        Ok(Box::new(move || {
            let _ = flush_events.send("flushed");
            Ok(())
        }) as DeferredFlush)
    });
    let supervisor = EngineSupervisor::new_with_monitor_start(|_| Ok(()));
    spawn_supervised_worker("teardown-unreserved-test", supervisor, teardown, |_| {})
        .expect("spawn")
        .join()
        .expect("teardown thread");
    assert_eq!(seen.recv(), Ok("thread caches released"));
    assert_eq!(seen.recv(), Ok("flushed"));
}

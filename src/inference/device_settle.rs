//! Settling the command queue of a Metal device.
//!
//! Two things outlive the handles a thread drops. A dropped buffer only
//! stages its removal from its device's residency set, and the set keeps
//! the allocation until its next commit, which a thread that encodes nothing
//! further never issues. And a command buffer that was committed without a
//! wait (the forward pipeline commits most of its command buffers that way
//! and waits at the next read) keeps every buffer it references until it
//! has completed. [`settle`] ends both for one device: it commits an empty
//! command buffer, which commits the staged removals, and waits for it,
//! which, a queue executing its command buffers in commit order, is after
//! every command committed earlier on that queue.
//!
//! An engine's memory reservation is released only when every queue its
//! model's threads encoded on is settled (`serve::api::engine`,
//! `model_worker_teardown`). A queue belongs to an `MlxDevice`, and the
//! threads of a text engine get their devices in these places and no other
//! (every `MlxDevice::new()` outside test code, 2026-11-13):
//!
//! | Where the device is created | Who encodes on it | Settled by |
//! |---|---|---|
//! | `serve::gpu::GpuContext` (the model owns it: Gemma, DeepSeek-V4, Qwen3-VL) | the forward of those families | the worker's teardown |
//! | `qwen35::forward_gpu`, the thread's GPU weight cache (two entry points, one cache) | the Qwen forward, the drafter, every `with_gpu_cache_mut` user | the worker's teardown; on the loading thread, `serve::load_engine_on_route` |
//! | `qwen35::model::Qwen35Model::load_from_gguf` | canonical main expert preparation/source retirement | finalization before KV/drafter; model-owned device at worker teardown |
//! | `engine_qwen35`: GLP bind, DWQ overlay | nobody: the load creates buffers on them and commits no command | not needed |
//! | `engine_qwen35`: slot KV provisioning | provisioning | [`SettledDevice`], before provisioning reports success |
//! | `engine_qwen35`: the five SerialFifo request functions (unary, soft tokens, vision, stream, embed) | KV allocation, snapshots and restores of that request | `RequestDevice` (`engine_qwen35`), under the engine's supervision, before the request reports success |
//! | `engine_qwen35` and `engine_qwen3vl` load info (`backend_chip`) | nobody: only the device's name is read | not needed |
//!
//! Qwen retains the actual weight-loading device across worker handoff.
//! Canonical main expert finalization completes preparation and retires source
//! registrations before publishing source-free storage. The worker teardown
//! settles that same device after the remaining model buffers are dropped;
//! creating an unrelated device would not flush those staged removals.
//!
//! Earlier guidance recorded 20.4 GiB retained after committing the loading
//! queue versus 0.18 GiB without that commit. That observation is historical,
//! not a current-native reclamation claim. Native 0.23.3 uses per-storage
//! registration ownership, weak pool identity and final-set
//! `removeAllAllocations` plus `commit`. The completed-source witness checks
//! mapped deallocation with the device, pool and unrelated sibling still alive;
//! physical full-model reclamation remains a separate measured gate.
//!
//! The other creation sites belong to no text engine's reservation: the
//! vision tower and its projector, the embedding models, the host probe of
//! `dflash2_policy`, the CLI commands and startup steps of `serve::mod`, the
//! request handler that builds vision soft tokens, and the calibration,
//! quantization and quality tools.
//!
//! A step that succeeds settles its queue explicitly and reports a failure
//! as its own error, before it reports success. A step that fails or
//! unwinds leaves the settle to a destructor, which cannot report. In both
//! cases a settle that fails is recorded for the thread
//! ([`take_thread_unsettled`]), and whoever owns the model on that thread
//! reads the record and fails closed: the reservation is stranded.

use std::cell::RefCell;

use anyhow::{Context, Result};
use mlx_native::MlxDevice;

/// Commit an empty command buffer on `device` and wait for it.
pub(crate) fn settle(device: &MlxDevice) -> Result<()> {
    device
        .command_encoder()
        .context("create the encoder that settles the device")?
        .commit_and_wait()
        .context("commit the staged residency removals and wait for the queue")?;
    Ok(())
}

thread_local! {
    /// Why a queue this thread encoded on could not be settled.
    static UNSETTLED: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Record that a queue this thread encoded on could not be settled. The
/// first reason is kept.
pub(crate) fn record_thread_unsettled(reason: impl Into<String>) {
    UNSETTLED.with(|unsettled| {
        unsettled.borrow_mut().get_or_insert_with(|| reason.into());
    });
}

/// The first failure to settle a queue on this thread since the last call,
/// if there was one. A thread that owns a model asks this before the
/// model's memory is taken to be free.
pub(crate) fn take_thread_unsettled() -> Option<String> {
    UNSETTLED.with(|unsettled| unsettled.borrow_mut().take())
}

/// [`settle`], with a failure also recorded for the thread. For a caller
/// whose own error path may be overtaken by another error before it is
/// reported: the record survives that, and the thread's owner fails closed
/// on it.
pub(crate) fn settle_or_record(device: &MlxDevice) -> Result<()> {
    let settled = settle(device);
    if let Err(error) = &settled {
        tracing::error!(
            reason = %format!("{error:#}"),
            "a device's command queue could not be settled"
        );
        record_thread_unsettled(format!("{error:#}"));
    }
    settled
}

/// A device a load step creates for its own buffers and commands, with a
/// queue that is settled before the step is done.
///
/// A step that succeeds settles it itself, with [`Self::settle`], and
/// reports a failure as its own. A step that fails or unwinds leaves it to
/// the destructor, which cannot report: it records a failure for the thread.
/// Either way a queue that could not be settled is on the thread's record.
pub(crate) struct SettledDevice {
    device: MlxDevice,
    settled: bool,
}

impl SettledDevice {
    pub(crate) fn new() -> mlx_native::Result<Self> {
        MlxDevice::new().map(|device| Self {
            device,
            settled: false,
        })
    }

    /// Settle the queue now. It is not settled a second time when this
    /// returns an error.
    pub(crate) fn settle(mut self) -> Result<()> {
        self.settled = true;
        settle_or_record(&self.device)
    }
}

impl std::ops::Deref for SettledDevice {
    type Target = MlxDevice;

    fn deref(&self) -> &MlxDevice {
        &self.device
    }
}

impl Drop for SettledDevice {
    fn drop(&mut self) {
        if !self.settled {
            // The owner is failing or unwinding: its error is already on its
            // way, and this one goes on the thread's record.
            let _ = settle_or_record(&self.device);
        }
    }
}

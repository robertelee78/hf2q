//! What the drafter has not read yet while a conversation decodes plainly.
//!
//! A plain step leaves its selected layer outputs in buffers that live until
//! the next forward. After the step has completed, the host copies one row per
//! conversation here. Before the next draft the drafter reads them at once.
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use mlx_native::{MlxBuffer, MlxDevice};

use crate::inference::spec_decode::dflash::hidden_capture::DFlashCaptureSession;
use crate::inference::spec_decode::draft_pause::DraftPause;

/// Plain steps kept per conversation, as many as the drafter reads in one pass.
pub(crate) const BACKLOG_ROWS: usize = 32;

pub(crate) struct DrafterBacklog {
    /// `[layers, slots * BACKLOG_ROWS, hidden]`
    pub(crate) features: DFlashCaptureSession,
    tokens: Vec<Vec<u32>>,
    held: Vec<MlxBuffer>,
    recording: bool,
    /// One decision for all writing conversations: they share the step.
    pub(crate) pause: DraftPause,
    writing: Vec<u32>,
    /// Measured plain step per number of writing conversations.
    plain: Vec<Option<(f32, Instant)>>,
    /// The last drafted step's time after its pause decision.
    pub(crate) tail: Duration,
}

impl DrafterBacklog {
    pub(crate) fn new(
        device: &MlxDevice,
        layers: Vec<usize>,
        slots: usize,
        hidden: usize,
    ) -> Result<Self> {
        Ok(Self {
            features: DFlashCaptureSession::new_shared(
                device,
                layers,
                slots * BACKLOG_ROWS,
                hidden,
                false,
            )?,
            tokens: vec![Vec::new(); slots],
            held: Vec::new(),
            recording: false,
            pause: DraftPause::default(),
            writing: Vec::new(),
            plain: vec![None; slots + 1],
            tail: Duration::ZERO,
        })
    }

    /// Milliseconds of a plain step for `lanes` conversations; `None` when it
    /// was not measured in the last two seconds (context and clocks move).
    pub(crate) fn plain_ms(&self, lanes: usize) -> Option<f32> {
        let (ms, at) = (*self.plain.get(lanes)?)?;
        (at.elapsed() < Duration::from_secs(2)).then_some(ms)
    }

    pub(crate) fn observe_plain(&mut self, lanes: usize, time: Duration) {
        let ms = time.as_secs_f32() * 1000.;
        let ms = self.plain_ms(lanes).map_or(ms, |old| old + 0.3 * (ms - old));
        if let Some(cost) = self.plain.get_mut(lanes) {
            *cost = Some((ms, Instant::now()));
        }
    }

    /// Whether this step drafts. Other conversations than in the last step
    /// start a new decision.
    pub(crate) fn drafts(&mut self, slots: impl Iterator<Item = u32>) -> bool {
        let writing = slots.collect::<Vec<_>>();
        if writing != self.writing {
            self.writing = writing;
            self.pause = DraftPause::default();
        }
        self.pause.draft()
    }

    pub(crate) fn record(&mut self, on: bool) {
        self.held.clear();
        self.recording = on;
    }

    pub(crate) fn tokens(&self, slot: usize) -> &[u32] {
        self.tokens.get(slot).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn rows(&self, slot: usize) -> std::ops::Range<usize> {
        let start = slot * BACKLOG_ROWS;
        start..start + self.tokens(slot).len()
    }

    pub(crate) fn clear(&mut self, slot: usize) {
        if let Some(tokens) = self.tokens.get_mut(slot) {
            tokens.clear();
        }
    }

    /// Keep a layer's output rows until the step has completed.
    pub(crate) fn hold(&mut self, layer: usize, output: &MlxBuffer) {
        if self.recording && self.features.capture_index_for(layer).is_some() {
            self.held.push(output.clone());
        }
    }

    /// Copy the held rows; `rows[i]` is the slot and input token of row `i`.
    /// The step's last command must have completed.
    pub(crate) fn store(&mut self, rows: impl Iterator<Item = (u32, u32)>) -> Result<()> {
        if !self.recording {
            return Ok(());
        }
        let (h, width) = (self.features.hidden_size, self.features.seq_len);
        anyhow::ensure!(
            self.held.len() == self.features.target_layer_ids.len(),
            "plain step kept {} of {} drafter layers",
            self.held.len(),
            self.features.target_layer_ids.len()
        );
        for (row, (slot, token)) in rows.enumerate() {
            let tokens = self
                .tokens
                .get_mut(slot as usize)
                .context("drafter backlog slot")?;
            anyhow::ensure!(tokens.len() < BACKLOG_ROWS, "drafter backlog is full");
            let at = slot as usize * BACKLOG_ROWS + tokens.len();
            for (layer, output) in self.held.iter().enumerate() {
                let source = output.as_logical_slice::<f32>()?;
                self.features.hidden_output[(layer * width + at) * h..][..h]
                    .copy_from_slice(&source[row * h..][..h]);
            }
            tokens.push(token);
        }
        self.held.clear();
        Ok(())
    }
}

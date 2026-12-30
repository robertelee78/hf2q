//! `hf2q calibrate` through the lane that serves clients.
use super::worker::Lane;
use crate::{
    calibrate::span::Layered,
    core::qwen4_encoding::Qwen4Tokenizer,
    inference::{
        glp::{flash1017::AdmittedStandard, standard::support::Geometry},
        models::qwen4exp::{cache::Token, forward},
    },
    serve::qwen4_admission::Runtime,
};
use anyhow::{ensure, Context, Result};
use mlx_native::MlxDevice;
use std::sync::atomic::AtomicBool;

struct Reader<'d> {
    lane: Lane<'d>,
    tokenizer: Qwen4Tokenizer,
    geometry: Geometry,
    context: usize,
    stop: AtomicBool,
}

impl Reader<'_> {
    /// Read one chat prompt with thinking off into a cache of its own.
    fn read(&mut self, text: &str, scores: bool) -> Result<Vec<f32>> {
        let ids = self.tokenizer.render(&serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": text}],
            "enable_thinking": false, "add_generation_prompt": true,
        }))?)?;
        ensure!(ids.len() < self.context, "the calibration prompt is too long");
        let tokens: Vec<_> = (0u32..)
            .zip(ids)
            .map(|(at, id)| Token {
                id,
                absolute: at,
                rope: [at; 3],
                segment: 0,
                valid: true,
                media: 0,
            })
            .collect();
        let mut cache = self.lane.conversations.blank(self.lane.device, tokens.len() + 1)?;
        let prompt = forward::Lane {
            slot: &mut cache,
            tokens: &tokens,
            media: forward::Media::default(),
            pending_limit: self.lane.pending,
            proposed: scores.then_some(0),
            draft: 0,
            keep: 0,
            ahead: &[],
        };
        let mut scores = Vec::new();
        self.lane
            .graph
            .step(&mut [prompt], &mut self.lane.table, &self.stop, &mut |_, row| {
                scores = row.to_vec();
                Ok(None)
            })?;
        Ok(scores)
    }
}

impl Layered for Reader<'_> {
    fn states(&mut self, text: &str) -> Result<Vec<Vec<f32>>> {
        self.lane.graph.observe(true);
        let read = self.read(text, false);
        let states = self.lane.graph.observe(false);
        read?;
        ensure!(states.len() + 1 == self.geometry.layers as usize, "missing Qwen4 layer states");
        Ok(states)
    }

    fn logits(&mut self, text: &str, glp: Option<(&[u8], f32)>) -> Result<Vec<f32>> {
        let glp = glp
            .map(|(bytes, dose)| AdmittedStandard::admit(bytes, Some(dose), &self.geometry))
            .transpose()?;
        self.lane.graph.steer(glp.as_ref())?;
        self.read(text, true)
    }
}

pub(in crate::serve) fn calibrate(
    runtime: Runtime,
    tokenizer: Qwen4Tokenizer,
    work: impl FnOnce(&mut dyn Layered) -> Result<()>,
) -> Result<()> {
    let device = MlxDevice::new()?;
    let stop = AtomicBool::new(false);
    let mut reader = Reader {
        geometry: Geometry::of(runtime.source.files().text())?.context("Qwen4 geometry")?,
        lane: Lane::load(&device, &runtime, &stop)?,
        tokenizer,
        context: runtime.context.min(forward::WINDOW),
        stop: AtomicBool::new(false),
    };
    let result = work(&mut reader);
    runtime.reservation.teardown_marker().begin();
    // The lane and the device go before the reservation, as in `worker::run`.
    result
}

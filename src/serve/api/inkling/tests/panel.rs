//! Authenticate with the HTTP parser and use its actual pixels and channel
//! masks. Capture ordered calls as data; never execute a generated tool.
use super::*;
use crate::inference::models::inkling2_loop::vision::Image;

pub(crate) struct PanelRequest(Request, Vec<request::Media>);

impl PanelRequest {
    pub(crate) fn prepare(
        control: &GreedyControl,
        wire: &[u8],
        context: usize,
        prompt: &[u32],
    ) -> Result<Self> {
        let mut req = request::prepare(
            wire,
            context,
            &Defaults::default(),
            &control.0,
            &Default::default(),
        )
        .map_err(|e| anyhow::anyhow!("invalid panel request: {e:?}"))?;
        ensure!(req.prompt == prompt, "S2 and S1 differ on the panel prompt");
        ensure!(
            req.sampling.temperature == 0. || req.sampling.seed.is_some(),
            "sampled panel requires an explicit seed"
        );
        let images = std::mem::take(&mut req.images)
            .into_iter()
            .map(request::EncodedMedia::decode)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| anyhow::anyhow!("invalid panel image: {e:?}"))?;
        Ok(Self(req, images))
    }

    pub(crate) fn prepare_named(
        control: &GreedyControl,
        wire: &[u8],
        context: usize,
        prompt: &[u32],
        model: &str,
    ) -> Result<Self> {
        let mut req = request::prepare_named(
            wire,
            context,
            &Defaults::default(),
            &control.0,
            &Default::default(),
            |name| name == model,
        )
        .map_err(|e| anyhow::anyhow!("invalid recorded request: {e:?}"))?;
        ensure!(
            req.prompt == prompt,
            "recorded native prompt differs from request"
        );
        ensure!(
            req.sampling.temperature == 0. || req.sampling.seed.is_some(),
            "sampled recording requires an explicit seed"
        );
        let images = std::mem::take(&mut req.images)
            .into_iter()
            .map(request::EncodedMedia::decode)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| anyhow::anyhow!("invalid recorded image: {e:?}"))?;
        Ok(Self(req, images))
    }

    pub(crate) fn recovery_limits(&self) -> (usize, usize) {
        (self.0.budget, self.0.sampling.max_tokens)
    }

    pub(crate) fn images(&self) -> impl ExactSizeIterator<Item = (usize, Image<'_>)> {
        self.1.iter().map(|m| (m.start, m.view()))
    }

    pub(crate) fn decode(
        &mut self,
        control: &GreedyControl,
        mut logits: Vec<f32>,
        mut advance: impl FnMut(u32) -> Result<Vec<f32>>,
    ) -> Result<Value> {
        let req = &mut self.0;
        let mut decoder = decode::Decode::new(req, &control.0);
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        let mut error = None;
        let (terminal, finish) = loop {
            decoder.wait_mask()?;
            let step = decoder.step(req, &mut logits, |event| {
                    match event {
                        GenerationEvent::Delta { kind: DeltaKind::Content, text: piece } => text.push_str(&piece),
                        GenerationEvent::Delta { kind: DeltaKind::Reasoning, text: piece } => reasoning.push_str(&piece),
                        GenerationEvent::ToolCallDelta { index, id: Some(id), call_type: Some(kind),
                            name: Some(name), arguments: Some(arguments) } if index == calls.len() => {
                            calls.push(json!({"id":id,"type":kind,"function":{"name":name,"arguments":arguments}}));
                        }
                        _ => anyhow::bail!("unexpected panel event"),
                    }
                    Ok(())
                });
            match step {
                Ok((id, Some(reason))) => break (Some(id), reason),
                Ok((id, None)) => logits = advance(id)?,
                Err(e) => {
                    // A model or constraint failure is a negative observation,
                    // not a reason to discard this arm's fixed-history tape.
                    error = Some(format!("{e:#}"));
                    break (None, "error");
                }
            }
        };
        Ok(json!({
            "finish":finish, "terminal":terminal, "error":error, "ids":decoder.generated,
            "reasoning_tokens":decoder.reasoning, "budget":req.budget, "effort":req.effort,
            "temperature":req.sampling.temperature, "top_p":req.sampling.top_p,
            "seed":req.sampling.seed, "max_tokens":req.sampling.max_tokens,
            "text":text, "reasoning":reasoning, "tool_calls":calls
        }))
    }
}

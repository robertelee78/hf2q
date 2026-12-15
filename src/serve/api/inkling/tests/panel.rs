//! C3 compares actual free completions as well as logits on fixed histories.
//! Accept already authenticated image geometry only in this graph consumer;
//! the public control still takes text alone. Never execute a generated call.
use super::*;
use crate::core::inkling_encoding::ImageSize;

impl GreedyControl {
    pub(crate) fn panel_request(
        &self,
        wire: &[u8],
        context: usize,
        prompt: &[u32],
        images: &[ImageSize],
    ) -> Result<impl FnOnce(Vec<f32>, &mut dyn FnMut(u32) -> Result<Vec<f32>>) -> Result<Value> + '_>
    {
        let mut req = request::prepare_input(wire, context, &Defaults::default(), &self.0, images)
            .map_err(|e| anyhow::anyhow!("invalid panel request: {e:?}"))?;
        ensure!(req.prompt == prompt, "S2 and S1 differ on the panel prompt");
        ensure!(
            req.sampling.temperature == 0. || req.sampling.seed.is_some(),
            "sampled panel requires an explicit seed"
        );
        Ok(
            move |mut logits: Vec<f32>, advance: &mut dyn FnMut(u32) -> Result<Vec<f32>>| {
                let mut decoder = decode::Decode::new(&req, &self.0);
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut calls = Vec::new();
                let mut error = None;
                let (terminal, finish) = loop {
                    let step = decoder.step(&mut req, &mut logits, |event| {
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
            },
        )
    }
}

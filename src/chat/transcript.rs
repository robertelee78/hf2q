use super::sse::CompletedResponse;
use super::wire::Message;

/// Session-only conversation history. A turn is transactional: neither the
/// user message nor its assistant response is retained until the stream ends
/// successfully.
#[derive(Debug)]
pub(crate) struct Transcript {
    system: Option<String>,
    messages: Vec<Message>,
}

impl Transcript {
    pub(crate) fn new(system: Option<String>) -> Self {
        let mut transcript = Self {
            system,
            messages: Vec::new(),
        };
        transcript.reset();
        transcript
    }

    pub(crate) fn pending(&self, user: &str) -> Vec<Message> {
        let mut pending = self.messages.clone();
        pending.push(Message::text("user", user));
        pending
    }

    pub(crate) fn commit(&mut self, user: &str, response: &CompletedResponse) {
        self.messages.push(Message::text("user", user));
        self.messages.push(Message {
            role: "assistant".to_owned(),
            content: (!response.content.is_empty()).then(|| response.content.clone()),
            reasoning_content: (!response.reasoning_content.is_empty())
                .then(|| response.reasoning_content.clone()),
            tool_calls: (!response.tool_calls.is_empty()).then(|| response.tool_calls.clone()),
        });
    }

    pub(crate) fn reset(&mut self) {
        self.messages.clear();
        if let Some(system) = &self.system {
            self.messages.push(Message::text("system", system));
        }
    }

}

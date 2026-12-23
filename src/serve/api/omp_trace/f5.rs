//! Private, response-local F5 evidence. No draft token IDs are retained here.
use crate::inference::models::deepseek4::cache::flash1017::identity::CacheIdentity;
use serde::Serialize;

#[derive(Default, Clone, Copy, Serialize)]
pub(in crate::serve::api) struct F5Counters {
    pub predicted: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub copied: usize,
    pub copy_hits: usize,
    pub plain: usize,
}

impl F5Counters {
    pub(in crate::serve::api) fn record(&mut self, predicted: bool, depth: usize, accepted: usize) {
        if predicted {
            self.predicted += 1;
            self.proposed += depth;
            self.accepted += accepted;
        } else if depth > 0 {
            self.copied += 1;
            self.copy_hits += accepted;
        } else {
            self.plain += 1;
        }
    }
}

#[derive(Serialize)]
pub(in crate::serve::api) struct F5Response<'a> {
    #[serde(flatten)]
    pub counters: &'a F5Counters,
    pub generated_token_ids: &'a [u32],
    pub eos: bool,
    pub masked_draws: usize,
    pub grammar: &'static str,
    pub finish_reason: &'static str,
}

#[derive(Serialize)]
pub(in crate::serve::api) struct F5<'a> {
    #[serde(flatten)]
    response: F5Response<'a>,
    speculation: &'static str,
    route: &'static str,
    glp_sha256: Option<String>,
    graft_sha256: Option<String>,
}

impl<'a> F5<'a> {
    pub(in crate::serve::api) fn new(
        response: F5Response<'a>,
        identity: CacheIdentity,
        route: &'static str,
    ) -> Self {
        Self {
            response,
            speculation: if identity.has_draft() {
                "dspark"
            } else {
                "off"
            },
            route,
            glp_sha256: identity.glp_sha256.map(hex::encode),
            graft_sha256: identity.graft_sha256.map(hex::encode),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::Completion;
    use crate::inference::models::deepseek4::cache::flash1017::identity::{
        AttentionPrecision, DraftPolicy, OutputHead, ReplayPolicy,
    };

    #[test]
    fn completion_serializes_the_f5_consumer_contract_without_proposal_ids() {
        let identity = CacheIdentity {
            model_sha256: [1; 32],
            engram_sha256: [2; 32],
            glp_sha256: Some([0xaa; 32]),
            graft_sha256: Some([0xbb; 32]),
            replay: ReplayPolicy::CedLastWindow,
            attention: AttentionPrecision::F16,
            flash_attention: true,
            stored_dense: false,
            output_head: OutputHead::Q8Group64,
            draft: DraftPolicy::Dspark {
                artifact_sha256: [3; 32], exact_rows: false, adaptive: true, depth: 5,
            },
        };
        let mut counts = F5Counters::default();
        counts.record(true, 2, 1);
        counts.record(false, 0, 0);
        let record = Completion {
            event: "complete",
            response_id: "response-1",
            prompt_token_ids: &[1, 2],
            committed_token_ids: &[1, 2, 7, 8, 9],
            cached_tokens: 0,
            cache_action: "reset",
            restored_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            fingerprint: "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
            f5: Some(F5::new(F5Response {
                counters: &counts, generated_token_ids: &[7, 8, 9, 10], eos: false,
                masked_draws: 4, grammar: "tools", finish_reason: "tool_calls",
            }, identity, "joint")),
        };
        let value = serde_json::to_value(&record).unwrap();
        assert_eq!(value, serde_json::json!({
            "event": "complete", "response_id": "response-1",
            "prompt_token_ids": [1, 2], "committed_token_ids": [1, 2, 7, 8, 9],
            "cached_tokens": 0, "cache_action": "reset",
            "restored_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "fingerprint": "dd".repeat(32),
            "f5": {
                "predicted": 1, "proposed": 2, "accepted": 1,
                "copied": 0, "copy_hits": 0, "plain": 1,
                "generated_token_ids": [7, 8, 9, 10], "eos": false,
                "masked_draws": 4, "grammar": "tools", "finish_reason": "tool_calls",
                "speculation": "dspark", "route": "joint",
                "glp_sha256": "aa".repeat(32), "graft_sha256": "bb".repeat(32),
            },
        }));
        // Legacy completion records keep their existing shape.
        let legacy = Completion { f5: None, ..record };
        let mut expected = value;
        expected.as_object_mut().unwrap().remove("f5");
        assert_eq!(serde_json::to_value(legacy).unwrap(), expected);
    }
}

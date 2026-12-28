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

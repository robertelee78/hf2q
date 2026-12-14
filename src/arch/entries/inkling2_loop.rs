//! ADR-070 C1. Only the H conditional-generation checkpoint is registered.
//! The nested text/vision model types are not aliases for a complete source.

use super::super::registry::CatalogEntry;

pub(crate) const ENTRY: CatalogEntry = CatalogEntry {
    arch: "inkling2_loop",
    hf_architecture: "Inkling2LoopForConditionalGeneration",
    model_type: "inkling2_loop",
    inspect: crate::convert::arch::inkling2_loop::inspect,
};

pub(crate) const REPO: &str = "thinkingmachines/Inkling-2-Mini";
pub(crate) const REVISION: &str = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9";
pub(crate) const EXPERT_ENCODING: &str = "nvfp4_64_amax_divisor_mxfp8_32_v1";

/// A conflicting architecture must not send the source into a different
/// family's converter, even when that family's discriminator comes first.
pub(crate) fn identifies(config: &serde_json::Value) -> bool {
    config["model_type"] == ENTRY.model_type
        || config["text_config"]["model_type"] == "inkling2_loop_text"
        || config["architectures"]
            .as_array()
            .is_some_and(|names| names.iter().any(|name| name == ENTRY.hf_architecture))
}

pub(crate) fn refusal(operation: &str) -> String {
    format!(
        "Inkling 2 Mini (inkling2_loop): {operation} is not admitted on this route; HF2Q_UNSAFE_EXPERIMENTS=1 enables --experimental-catalog inkling2_loop or convert --experimental-family inkling2_loop --quant inkling2-source-preserved"
    )
}

pub(crate) const GLOBAL: [u32; 4] = [5, 11, 17, 23];
pub(crate) const TAPS: [u32; 4] = [5, 23, 41, 48];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Visit {
    pub physical: u32,
    /// One-based inside the core, zero outside it.
    pub pass: u32,
    pub cache_slot: u32,
    pub global: bool,
}

/// Indexed by logical visit, not cache slot. Tap 48 is terminal normalized
/// state, not a 49th application. Slots 18..24 belong to the coda.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct VisitPlan(pub [Visit; 48]);

impl VisitPlan {
    pub(crate) fn reference() -> Self {
        Self(std::array::from_fn(|logical| {
            let i = logical as u32;
            let (physical, pass, cache_slot) = match i {
                0..6 => (i, 0, i),
                6..18 => (i, 1, i),
                18..30 => (i - 12, 2, i + 6),
                30..42 => (i - 24, 3, i + 6),
                _ => (i - 24, 0, i - 24),
            };
            Visit {
                physical,
                pass,
                cache_slot,
                global: GLOBAL.contains(&physical),
            }
        }))
    }
}

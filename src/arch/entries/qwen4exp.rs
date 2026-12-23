//! ADR-069 C1: qwen4exp is a wire name, not an alias for every checkpoint
//! that uses that namespace. Both readers validate the complete geometry.

use crate::arch::registry::CatalogEntry;

pub(crate) const ENTRY: CatalogEntry = CatalogEntry {
    arch: "qwen4exp",
    hf_architecture: "Qwen4MoeForConditionalGeneration",
    model_type: "qwen4_moe",
    inspect: crate::convert::arch::qwen4exp::inspect,
};

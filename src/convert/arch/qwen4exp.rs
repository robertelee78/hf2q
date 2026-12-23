//! ADR-069: the exact Qwen4 checkpoint and source-preserving split output.
//! Conversion is experimental, never runtime registration.

mod catalog;
mod gguf;
mod hf;
mod layout;
mod publication;
mod stream;
pub(crate) use publication::convert;
#[cfg(test)]
mod tests;

use std::path::Path;

use anyhow::{ensure, Result};

use crate::arch::entries::qwen4exp::ENTRY;
use crate::input::config_parser::qwen4::{PART_ROWS, PLE_LAYER, ROTARY_DIM, TABLE_PARTS};
use crate::input::hf_download::qwen4::{REPOSITORY, REVISION};
use catalog::Mapping;

/// Whether a directory holds a Qwen4 mixture-of-experts checkpoint.
pub(crate) fn is_source(root: &Path) -> bool {
    std::fs::read(root.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|config| config["model_type"] == ENTRY.model_type)
}

/// Check a checkpoint directory before converting it. For a GGUF, `hf2q info`
/// without a catalog gives the full answer.
pub(crate) fn inspect(path: &Path, projector: Option<&Path>) -> Result<String> {
    if !path.is_dir() {
        let found = crate::serve::qwen4_admission::open(path, projector)?;
        return Ok(crate::serve::qwen4_admission::describe(&found.files));
    }
    ensure!(projector.is_none(), "HF Qwen4 headers already include vision; --mmproj requires a text GGUF");
    let catalog = hf::inspect(path)?;
    let inspected = "HF config + index + 33 B1 headers (1466 tensors: 1102 text, 31 MTP, 333 vision)";
    let count = |items: &[Mapping]| items.iter().map(|item| item.outputs().len()).sum::<usize>();
    let text = count(&catalog.text);
    let vision = count(&catalog.vision);
    let rows = TABLE_PARTS * PART_ROWS;
    Ok(format!(
        "Experimental catalog: {REPOSITORY}@{REVISION} ({} / {} -> {})\n\
         Validated: {inspected}\n\
         Decoder: 40 blocks (30 DeltaNet, 10 QSA), 4 x 2048 GR, 256 experts/top-8 + shared; MTP: QSA block 40\n\
         RoPE: {ROTARY_DIM} coordinates for both attention and indexer; sections 11/11/10\n\
         PLE: decoder {PLE_LAYER} (HF id 2, ordinal 0), {TABLE_PARTS} parts -> [{rows}, 128], 3 I64 controls -> U64 metadata\n\
         GGUF catalog: {text} text/MTP tensors, {vision} projector tensors",
        ENTRY.hf_architecture, ENTRY.model_type, ENTRY.arch
    ))
}

//! ADR-069: Qwen4 checkpoints and source-preserving split output.
//! Conversion is experimental, never runtime registration.

mod catalog;
mod gguf;
mod hf;
mod layout;
mod publication;
mod stream;
pub(crate) use publication::convert;

use std::path::Path;

use anyhow::{ensure, Result};

use crate::arch::entries::qwen4exp::ENTRY;
use crate::input::config_parser::qwen4::{PART_ROWS, PLE_LAYER, ROTARY_DIM, TABLE_PARTS};
use catalog::Mapping;

/// Check a checkpoint directory before converting it. For a GGUF, `hf2q info`
/// without a catalog gives the full answer.
pub(crate) fn inspect(path: &Path, projector: Option<&Path>) -> Result<String> {
    if !path.is_dir() {
        let found = crate::serve::qwen4_admission::open(path, projector)?;
        return Ok(crate::serve::qwen4_admission::describe(&found.files));
    }
    ensure!(projector.is_none(), "HF Qwen4 headers already include vision; --mmproj requires a text GGUF");
    let source = hf::load(path, catalog::Profile::B1, true)?;
    let catalog = &source.catalog;
    let extra = |there: bool| if there { "included" } else { "not in this source" };
    let count = |items: &[Mapping]| items.iter().map(|item| item.outputs().len()).sum::<usize>();
    let text = count(&catalog.text);
    let vision = count(&catalog.vision);
    let rows = TABLE_PARTS * PART_ROWS;
    Ok(format!(
        "Qwen4 source, experimental ({} / {} -> {})\n\
         Checked: config, tokenizer and the headers of {} weight file(s), {} tensors\n\
         Draft (MTP): {}; vision: {}\n\
         Decoder: 40 blocks (30 DeltaNet, 10 QSA), 4 x 2048 GR, 256 experts/top-8 + shared; MTP: QSA block 40\n\
         RoPE: {ROTARY_DIM} coordinates for both attention and indexer; sections 11/11/10\n\
         PLE: decoder {PLE_LAYER} (HF id 2, ordinal 0), {TABLE_PARTS} parts -> [{rows}, 128], 3 I64 controls -> U64 metadata\n\
         GGUF catalog: {text} text/MTP tensors, {vision} projector tensors",
        ENTRY.hf_architecture, ENTRY.model_type, ENTRY.arch, source.shards.files.len(), source.shards.names().count(),
        extra(catalog.draft), extra(!catalog.vision.is_empty())
    ))
}

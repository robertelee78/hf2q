//! ADR-069: the exact Qwen4 checkpoint and explicit split profiles.
//! Conversion and inspection are experimental, never runtime registration.

mod catalog;
mod gguf;
mod hf;
mod layout;
mod publication;
mod quant;
mod stream;
pub(crate) use catalog::Profile;
#[cfg(test)]
pub(crate) use publication::open_paired;
pub(crate) use publication::{convert, VerifiedSet};
#[cfg(test)]
mod tests;

use std::fs::File;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use anyhow::{ensure, Context, Result};

use crate::arch::entries::qwen4exp::ENTRY;
use crate::input::config_parser::qwen4::{plan, PART_ROWS, PLE_LAYER, ROTARY_DIM, TABLE_PARTS};
use crate::input::hf_download::qwen4::{REPOSITORY, REVISION};
use catalog::{Catalog, Mapping};

fn open(path: &Path) -> Result<File> {
    let file = File::options()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
        .open(path)
        .with_context(|| format!("open {}", path.display()))?;
    ensure!(
        file.metadata()?.is_file(),
        "expected regular file: {}",
        path.display()
    );
    Ok(file)
}

pub(crate) fn inspect(path: &Path, projector: Option<&Path>) -> Result<String> {
    if !path.is_dir() && crate::core::split_artifact::is_split_document_path(path) {
        ensure!(
            projector.is_none(),
            "a Qwen4 split manifest owns its projector; omit --mmproj"
        );
        return publication::inspect(path);
    }
    let (catalog, inspected) = if path.is_dir() {
        ensure!(
            projector.is_none(),
            "HF Qwen4 headers already include vision; --mmproj requires a text GGUF"
        );
        (
            hf::inspect(path)?,
            "HF config + index + 33 B1 headers (1466 tensors: 1102 text, 31 MTP, 333 vision)",
        )
    } else {
        let catalog = Catalog::new(&plan())?;
        gguf::inspect(path, &catalog, false).context("Qwen4 text/MTP GGUF catalog")?;
        let inspected = if let Some(projector) = projector {
            gguf::inspect(projector, &catalog, true).context("Qwen4 vision GGUF catalog")?;
            "GGUF text/MTP + vision headers"
        } else {
            "GGUF text/MTP header only (projector not inspected)"
        };
        (catalog, inspected)
    };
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

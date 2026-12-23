//! Finds the model's own drafter, a separate small file. Without one the
//! model writes a token at a time, and one line says so.
use super::*;
use crate::inference::models::inkling2_loop::forward::draft;
use mlx_native::GgufFile;
use std::path::{Path, PathBuf};

/// The first file beside the model whose tensors are this draft block.
fn beside(model: &Path) -> Option<(PathBuf, GgufFile)> {
    let mut files: Vec<_> = std::fs::read_dir(model.parent()?)
        .ok()?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path != model && path.extension().is_some_and(|x| x == "gguf"))
        .collect();
    files.sort();
    files.into_iter().find_map(|path| {
        let file = GgufFile::open(&path).ok()?;
        draft::matches(&file).then_some((path, file))
    })
}

pub(super) fn attach(model: &Path, targets: &mut [Target<'_>]) {
    let found = beside(model).context("no drafter file beside the model");
    let result = found.and_then(|(path, file)| {
        Target::attach_drafter(targets, &file)?;
        Ok(path)
    });
    match result {
        Ok(path) => eprintln!("Inkling drafter: {}", path.display()),
        Err(error) => eprintln!("Inkling writes without a drafter: {error:#}"),
    }
}

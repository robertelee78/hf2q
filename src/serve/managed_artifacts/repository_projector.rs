//! The projector of a model that is served by its repository name, for every
//! family, for single files and for split sets. The model never waits for it
//! and never depends on it.

use super::*;
use crate::inference::vision::beside;
use crate::input::hf_download::{fetch_companion, find_projector, snapshot_dir};
use mlx_native::gguf::GgufFile;

/// A projector on this machine: next to the model, or among the files of the
/// same revision in the Hub cache.
pub(crate) fn local(
    model: &Path,
    text: &GgufFile,
    repository: &str,
    revision: &str,
) -> Result<Option<PathBuf>> {
    let model = std::path::absolute(model)?;
    let mut dirs = beside::directories(&model);
    let mut next = dirs.len();
    dirs.push(snapshot_dir(repository, revision));
    while let Some(dir) = dirs.get(next).filter(|_| next < 256) {
        let folders = fs::read_dir(dir).into_iter().flatten().flatten();
        let folders = folders.map(|entry| entry.path());
        let folders: Vec<_> = folders.filter(|path| path.is_dir()).collect();
        dirs.extend(folders);
        next += 1;
    }
    match expected(text)?.as_deref() {
        Some(expected) => bound_projector(&dirs, &model, expected),
        None => beside::choose_in(dirs, &model, text),
    }
}

/// The projector of a model: the local one, or else the one its repository
/// has at the same revision, downloaded now.
pub(crate) fn resolve(
    model: &Path,
    text: &GgufFile,
    repository: &str,
    revision: &str,
    progress: &mut StartupProgress<'_>,
) -> Result<PathBuf> {
    if let Some(path) = local(model, text, repository, revision)? {
        return Ok(path);
    }
    let none = || format!("{repository} has no projector (mmproj) for this model");
    if revision.len() != 40 {
        bail!(none());
    }
    // A revision never changes, so its answer is kept: later starts do not ask
    // the Hub again. A newer hf2q may know more projectors and asks once.
    let expected = expected(text)?;
    let wanted = expected
        .clone()
        .or_else(|| Some(beside::text_width(text)?.to_string()))
        .unwrap_or_default();
    let answer = snapshot_dir(repository, revision)
        .join("../../.no_exist")
        .join(revision)
        .join(format!(
            "hf2q-{}-mmproj-{wanted}",
            env!("CARGO_PKG_VERSION")
        ));
    if let Ok(reason) = fs::read_to_string(&answer) {
        bail!(reason);
    }
    let (filename, record) = match find_projector(repository, revision, text, expected.as_deref())?
    {
        Ok(Some(found)) => found,
        unusable => {
            let reason = unusable.map_or_else(|error| format!("{error:#}"), |_| none());
            // Without the note the next start only asks again.
            let _ = fs::create_dir_all(answer.with_file_name(""))
                .and_then(|()| fs::write(&answer, &reason));
            bail!(reason);
        }
    };
    let shown = display_filename(Path::new(&filename));
    progress(StartupEvent::ProjectorPrepare {
        filename: shown.clone(),
        bytes: record.bytes,
    });
    let mut report = |update: crate::input::hf_download::HubTransferProgress| {
        progress(StartupEvent::HostedDownloadProgress {
            filename: shown.clone(),
            completed_bytes: update.completed_bytes,
            total_bytes: update.total_bytes,
            elapsed_ms: update.elapsed_ms,
            estimate: update.estimate,
        })
    };
    Ok(fetch_companion(
        repository,
        revision,
        &filename,
        &record,
        &mut report,
    )?)
}

/// The digest of the one projector that a text file made by hf2q accepts.
fn expected(text: &GgufFile) -> Result<Option<String>> {
    crate::core::provenance::projector_sha256(text).map_err(|error| anyhow!(error))
}

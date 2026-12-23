//! The projector of a model that is served by its repository name, for every
//! family, for single files and for split sets. The model never waits for it
//! and never depends on it.

use super::*;
use crate::core::integrity::ShardIntegrity;
use crate::inference::vision::beside;
use crate::input::hf_download::{fetch_companion, find_projector, snapshot_dir};
use mlx_native::gguf::GgufFile;

pub(crate) enum RepositoryProjector {
    Here(PathBuf),
    Hosted(String, ShardIntegrity),
}

/// Look next to the model, then in its repository: the files of the same
/// revision in the Hub cache, and only without one of those on the Hub.
pub(crate) fn find(
    model: &Path,
    text: &GgufFile,
    repository: &str,
    revision: &str,
) -> Result<Option<RepositoryProjector>> {
    let expected = crate::core::provenance::projector_sha256(text).map_err(|e| anyhow!(e))?;
    let model = std::path::absolute(model)?;
    let snapshot = snapshot_dir(repository, revision);
    let folders = fs::read_dir(&snapshot).into_iter().flatten().flatten();
    let mut dirs = beside::directories(&model);
    dirs.push(snapshot);
    dirs.extend(
        folders
            .map(|entry| entry.path())
            .filter(|path| path.is_dir()),
    );
    let here = match expected.as_deref() {
        Some(expected) => bound_projector(&dirs, &model, expected)?,
        None => beside::choose_in(dirs, &model, text)?,
    };
    if let Some(path) = here {
        return Ok(Some(RepositoryProjector::Here(path)));
    }
    if revision.len() != 40 {
        return Ok(None);
    }
    Ok(
        find_projector(repository, revision, text, expected.as_deref())?
            .map(|(filename, record)| RepositoryProjector::Hosted(filename, record)),
    )
}

impl RepositoryProjector {
    pub(crate) fn fetch(
        self,
        repository: &str,
        revision: &str,
        progress: &mut StartupProgress<'_>,
    ) -> Result<PathBuf> {
        let (filename, record) = match self {
            Self::Here(path) => return Ok(path),
            Self::Hosted(filename, record) => (filename, record),
        };
        let shown = display_filename(Path::new(&filename));
        progress(StartupEvent::ProjectorPrepare {
            filename: shown.clone(),
            bytes: record.bytes,
        });
        Ok(fetch_companion(
            repository,
            revision,
            &filename,
            &record,
            &mut |update| {
                progress(StartupEvent::HostedDownloadProgress {
                    filename: shown.clone(),
                    completed_bytes: update.completed_bytes,
                    total_bytes: update.total_bytes,
                    elapsed_ms: update.elapsed_ms,
                    estimate: update.estimate,
                })
            },
        )?)
    }
}

//! Side-effect-free completion grammar and semantic candidates.
//!
//! Completion must stay a bounded parser-only path: no network, cache creation,
//! model loading, Metal initialization, or diagnostics are allowed here.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use clap::CommandFactory as _;
use clap_complete::CompletionCandidate;

use super::Cli;
use crate::core::split_artifact::is_private_split_directory;
use crate::serve::api::local_artifacts::{
    is_nonfirst_split_shard, is_private_split_path, split_directory_artifacts,
};

const MAX_MODEL_PATH_CANDIDATES: usize = 256;

#[derive(Clone, Copy)]
enum ModelPathKind {
    Decoder,
    Mmproj,
}

/// Build the public completion grammar. Clap's `hide = true` is a help policy,
/// not a reliable completion boundary: AOT generators traverse hidden nodes,
/// and the dynamic engine can retain a hidden-only prefix match. Recursively
/// omitting hidden nodes makes the boundary structural.
pub(crate) fn public_completion_command() -> clap::Command {
    project_public(&Cli::command())
}

fn project_public(source: &clap::Command) -> clap::Command {
    let mut out = clap::Command::new(source.get_name().to_owned())
        .display_order(source.get_display_order())
        .disable_help_flag(source.is_disable_help_flag_set())
        .disable_help_subcommand(source.is_disable_help_subcommand_set())
        .disable_version_flag(source.is_disable_version_flag_set());

    if let Some(value) = source.get_version() {
        out = out.version(value.to_owned());
    }
    if let Some(value) = source.get_long_version() {
        out = out.long_version(value.to_owned());
    }
    if let Some(value) = source.get_about() {
        out = out.about(value.clone());
    }
    if let Some(value) = source.get_long_about() {
        out = out.long_about(value.clone());
    }
    if let Some(value) = source.get_subcommand_help_heading() {
        out = out.subcommand_help_heading(value.to_owned());
    }
    if let Some(value) = source.get_subcommand_value_name() {
        out = out.subcommand_value_name(value.to_owned());
    }
    if let Some(value) = source.get_short_flag() {
        out = out.short_flag(value);
    }
    if let Some(value) = source.get_long_flag() {
        out = out.long_flag(value.to_owned());
    }

    out = out.visible_aliases(source.get_visible_aliases().map(str::to_owned));
    out = out.visible_short_flag_aliases(source.get_visible_short_flag_aliases());
    out = out.visible_long_flag_aliases(source.get_visible_long_flag_aliases().map(str::to_owned));
    // Zsh resolves conflict IDs against the projected command. A public
    // option can conflict with a hidden one (e.g. catalog vs no-clobber).
    let has_hidden = source.get_arguments().any(|arg| arg.is_hide_set());
    out = out.args(
        source
            .get_arguments()
            .filter(|arg| !arg.is_hide_set())
            .map(|arg| {
                if !has_hidden {
                    return arg.clone();
                }
                let conflicts = source.get_arg_conflicts_with(arg);
                if !conflicts.iter().any(|other| other.is_hide_set()) {
                    return arg.clone();
                }
                arg.clone()
                    .conflicts_with(clap::builder::Resettable::Reset)
                    .conflicts_with_all(
                        conflicts
                            .into_iter()
                            .filter(|other| !other.is_hide_set())
                            .map(|other| other.get_id().clone()),
                    )
            }),
    );
    out.subcommands(
        source
            .get_subcommands()
            .filter(|subcommand| !subcommand.is_hide_set())
            .map(project_public),
    )
}

pub(crate) fn quant_names(current: &OsStr) -> Vec<CompletionCandidate> {
    prefixed_candidates(
        current,
        crate::convert::quant_selector::QuantSelector::COMPLETION_NAMES
            .iter()
            .copied(),
    )
}

pub(crate) fn architecture_names(current: &OsStr) -> Vec<CompletionCandidate> {
    prefixed_candidates(
        current,
        crate::arch::ArchRegistry::global()
            .known_arches()
            .into_iter(),
    )
}

/// Complete a decoder-model path from hf2q's managed model directory by default.
/// An explicit path (`/`, `./`, `../`, `~/`, or any value containing a path
/// separator) remains anchored to the caller's filesystem instead.
pub(crate) fn decoder_model_paths(current: &OsStr) -> Vec<CompletionCandidate> {
    complete_model_paths(current, ModelPathKind::Decoder)
}

/// Complete an mmproj path with the same root policy as decoder models, while
/// limiting final file candidates to conventionally named projector GGUFs.
pub(crate) fn mmproj_model_paths(current: &OsStr) -> Vec<CompletionCandidate> {
    complete_model_paths(current, ModelPathKind::Mmproj)
}

fn complete_model_paths(current: &OsStr, kind: ModelPathKind) -> Vec<CompletionCandidate> {
    if is_bare_name(current) {
        if let Some(root) = canonical_model_root() {
            let candidates = complete_from_root(current, &root, &root, kind);
            if !candidates.is_empty() {
                return candidates;
            }
        }
    }

    complete_explicit_path(current, kind)
}

fn canonical_model_root() -> Option<PathBuf> {
    let data_home = std::env::var_os("XDG_DATA_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
                .map(|home| home.join(".local/share"))
        })?;
    Some(data_home.join("hf2q/models"))
}

fn is_bare_name(current: &OsStr) -> bool {
    current != OsStr::new("~")
        && Path::new(current).components().count() <= 1
        && !current
            .as_encoded_bytes()
            .iter()
            .any(|byte| std::path::is_separator(*byte as char))
}

fn complete_explicit_path(current: &OsStr, kind: ModelPathKind) -> Vec<CompletionCandidate> {
    let current_path = Path::new(current);
    let (typed_parent, file_prefix) = if current == OsStr::new("~") {
        (current_path, OsStr::new(""))
    } else {
        split_file_name(current_path)
    };

    let search_root = if typed_parent.is_absolute() {
        typed_parent.to_path_buf()
    } else if typed_parent.iter().next() == Some(OsStr::new("~")) {
        let Some(home) = std::env::var_os("HOME")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
        else {
            return Vec::new();
        };
        home.join(typed_parent.strip_prefix("~").unwrap_or(typed_parent))
    } else {
        let Some(cwd) = std::env::current_dir().ok() else {
            return Vec::new();
        };
        cwd.join(typed_parent)
    };

    complete_from_root(file_prefix, &search_root, typed_parent, kind)
}

fn complete_from_root(
    file_prefix: &OsStr,
    search_root: &Path,
    output_parent: &Path,
    kind: ModelPathKind,
) -> Vec<CompletionCandidate> {
    if is_private_split_path(search_root)
        || search_root
            .canonicalize()
            .ok()
            .is_some_and(|path| is_private_split_path(&path))
    {
        return Vec::new();
    }
    let Ok(entries) = std::fs::read_dir(search_root) else {
        return Vec::new();
    };
    let split = split_directory_artifacts(search_root);

    let mut candidates = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name();
            if is_private_split_directory(&name) {
                return None;
            }
            if !name
                .as_encoded_bytes()
                .starts_with(file_prefix.as_encoded_bytes())
            {
                return None;
            }

            let path = entry.path();
            if entry.file_type().ok().is_some_and(|kind| kind.is_symlink())
                && path.canonicalize().ok().is_some_and(|target| {
                    is_private_split_path(&target)
                        || is_nonfirst_split_shard(&target)
                        || target.parent().is_some_and(|directory| {
                            split_directory_artifacts(directory).governs(&target)
                        })
                })
            {
                return None;
            }
            if split.governs(&path) || is_nonfirst_split_shard(&path) {
                return None;
            }
            let split_document = matches!(kind, ModelPathKind::Decoder)
                && split.bundles.iter().any(|(document, _)| document == &path);
            let mut suggestion = output_parent.join(&name);
            if path.is_dir() {
                suggestion.push("");
            } else if !split_document && !kind.wants_file(&path) {
                return None;
            }

            Some(
                CompletionCandidate::new(suggestion.into_os_string())
                    .hide(name.as_encoded_bytes().starts_with(b".")),
            )
        })
        .collect::<Vec<_>>();
    candidates.sort();
    candidates.truncate(MAX_MODEL_PATH_CANDIDATES);
    candidates
}

impl ModelPathKind {
    fn wants_file(self, path: &Path) -> bool {
        if !path.is_file()
            || !path
                .extension()
                .and_then(OsStr::to_str)
                .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
        {
            return false;
        }

        let is_mmproj = path
            .file_name()
            .and_then(OsStr::to_str)
            .is_some_and(|name| name.to_ascii_lowercase().contains("mmproj"));
        match self {
            Self::Decoder => !is_mmproj,
            Self::Mmproj => is_mmproj,
        }
    }
}

fn split_file_name(path: &Path) -> (&Path, &OsStr) {
    if path_has_name(path) {
        (
            path.parent().unwrap_or_else(|| Path::new("")),
            path.file_name().expect("path with a name"),
        )
    } else {
        (path, OsStr::new(""))
    }
}

fn path_has_name(path: &Path) -> bool {
    path.as_os_str()
        .as_encoded_bytes()
        .last()
        .is_some_and(|byte| !std::path::is_separator(*byte as char))
        && path.file_name().is_some()
}

fn prefixed_candidates<'a>(
    current: &OsStr,
    values: impl IntoIterator<Item = &'a str>,
) -> Vec<CompletionCandidate> {
    let Some(prefix) = current.to_str() else {
        return Vec::new();
    };
    values
        .into_iter()
        .filter(|value| value.starts_with(prefix))
        .take(256)
        .map(CompletionCandidate::new)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_projection_excludes_every_hidden_surface() {
        let projected = public_completion_command();
        projected.clone().debug_assert();
        let rendered = format!("{projected:#?}");
        for hidden in [
            "__standalone-install",
            "__fetch-hub-gguf",
            "__catalog-hub-gguf",
            "__verify-local-gguf",
            "inkling-control",
            "source-teacher",
            "source-teacher-reference",
            "source-teacher-acceptance-verify",
            "chat_parent_lifeline_fd",
            "no_clobber",
            "experimental_qwen4_ple",
            "experimental_qwen4_images",
        ] {
            assert!(
                !rendered.contains(hidden),
                "hidden surface leaked: {hidden}"
            );
        }
    }

    #[test]
    fn quant_candidates_are_exactly_parseable_shipped_names() {
        let values = quant_names(OsStr::new(""));
        assert_eq!(
            values.len(),
            crate::convert::quant_selector::QuantSelector::COMPLETION_NAMES.len()
        );
        for candidate in values {
            let value = candidate.get_value().to_str().expect("ASCII quant");
            crate::convert::quant_selector::QuantSelector::from_name(value)
                .unwrap_or_else(|error| panic!("completion advertised {value:?}: {error}"));
        }
        for reserved in ["dwq", "apex", "apex-custom", "tq1_0", "tq2_0"] {
            assert!(
                !crate::convert::quant_selector::QuantSelector::COMPLETION_NAMES
                    .contains(&reserved)
            );
        }
    }

    #[test]
    fn model_path_candidates_are_globally_sorted_before_truncation() {
        let root = tempfile::tempdir().expect("model root");
        for index in (0..1_100).rev() {
            std::fs::create_dir(root.path().join(format!("model-{index:04}")))
                .expect("model directory");
        }

        let candidates = complete_from_root(
            OsStr::new("model-"),
            root.path(),
            root.path(),
            ModelPathKind::Decoder,
        );
        assert_eq!(candidates.len(), MAX_MODEL_PATH_CANDIDATES);
        assert_eq!(
            candidates.first().unwrap().get_value(),
            root.path().join("model-0000/").as_os_str()
        );
        assert_eq!(
            candidates.last().unwrap().get_value(),
            root.path().join("model-0255/").as_os_str()
        );
    }

    #[test]
    fn split_completion_prunes_private_roots_and_nonfirst_members() {
        use crate::core::split_artifact::{SPLIT_GENERATIONS_DIR, SPLIT_TRANSACTIONS_DIR};
        use crate::serve::api::local_artifacts::split_tests::{
            write_portable_set, write_tiny_gguf, GENERATION_A,
        };
        let root = tempfile::tempdir().unwrap();
        for reserved in [SPLIT_GENERATIONS_DIR, SPLIT_TRANSACTIONS_DIR] {
            let directory = root.path().join(reserved).join("staged");
            write_portable_set(&directory, 2, true, GENERATION_A);
            assert!(decoder_model_paths(directory.join("").as_os_str()).is_empty());
        }
        write_tiny_gguf(&root.path().join("model-00001-of-00002.gguf"));
        write_tiny_gguf(&root.path().join("model-00002-of-00002.gguf"));
        write_tiny_gguf(&root.path().join("legacy.gguf"));
        let values = decoder_model_paths(root.path().join("").as_os_str())
            .into_iter()
            .map(|candidate| candidate.get_value().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(
            values,
            vec![
                root.path().join("legacy.gguf").into_os_string(),
                root.path()
                    .join("model-00001-of-00002.gguf")
                    .into_os_string(),
            ]
        );
    }

    #[test]
    fn portable_completion_emits_only_the_document_and_unrelated_legacy_models() {
        use crate::serve::api::local_artifacts::split_tests::{
            write_portable_set, write_tiny_gguf, GENERATION_A, GENERATION_B,
        };
        let root = tempfile::tempdir().unwrap();
        let manifest = write_portable_set(root.path(), 2, true, GENERATION_A);
        let legacy = root.path().join("legacy.gguf");
        write_tiny_gguf(&legacy);
        let candidates = || {
            decoder_model_paths(root.path().join("").as_os_str())
                .into_iter()
                .map(|candidate| candidate.get_value().to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            candidates(),
            vec![
                legacy.clone().into_os_string(),
                manifest.clone().into_os_string()
            ]
        );
        assert!(mmproj_model_paths(root.path().join("").as_os_str()).is_empty());
        write_portable_set(root.path(), 3, false, GENERATION_B);
        assert_eq!(
            candidates(),
            vec![
                legacy.clone().into_os_string(),
                manifest.clone().into_os_string()
            ]
        );
        std::fs::write(&manifest, b"{").unwrap();
        assert_eq!(candidates(), vec![legacy.clone().into_os_string()]);
        std::fs::remove_file(&manifest).unwrap();
        let outside = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(outside.path(), b"{}").unwrap();
        std::os::unix::fs::symlink(outside.path(), &manifest).unwrap();
        assert_eq!(candidates(), vec![legacy.into_os_string()]);
    }

    #[test]
    fn publication_completion_keeps_one_descriptor_after_generation_changes() {
        use crate::serve::api::local_artifacts::split_tests::{
            write_publication, GENERATION_A, GENERATION_B,
        };
        let root = tempfile::tempdir().unwrap();
        let document = write_publication(root.path(), "model.hf2q.json", 2, true, GENERATION_A);
        let candidates = || {
            decoder_model_paths(root.path().join("").as_os_str())
                .into_iter()
                .map(|candidate| candidate.get_value().to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(candidates(), vec![document.clone().into_os_string()]);
        write_publication(root.path(), "model.hf2q.json", 3, false, GENERATION_B);
        assert_eq!(candidates(), vec![document.into_os_string()]);
    }
}

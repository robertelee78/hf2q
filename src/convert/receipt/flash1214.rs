//! The 1017 and 1214 checkpoints share geometry and vocabulary. Compare the
//! actual source inventory, never the local directory name or display version.
use super::SourceReceipt;
use crate::input::hf_download::gguf_set::B2_LOCK;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use std::sync::LazyLock;

#[derive(serde::Deserialize)]
struct Inventory<'a> {
    #[serde(borrow)]
    hub: Hub<'a>,
}

#[derive(serde::Deserialize)]
struct Hub<'a> {
    #[serde(borrow)]
    official: Checkpoint<'a>,
}

#[derive(serde::Deserialize)]
struct Checkpoint<'a> {
    repo: &'a str,
    revision: &'a str,
    files: BTreeMap<&'a str, File<'a>>,
}

#[derive(serde::Deserialize)]
struct File<'a> {
    size: u64,
    #[serde(borrow)]
    lfs_sha256: Option<&'a str>,
}

static LOCK: LazyLock<serde_json::Result<Inventory<'static>>> =
    LazyLock::new(|| serde_json::from_str(B2_LOCK));

impl SourceReceipt {
    /// The local variant remains a local snapshot, not proof of a Hub origin.
    pub(crate) fn verify_flash1214(&self) -> Result<()> {
        let expected = &LOCK.as_ref().context("invalid B2 inventory")?.hub.official;
        let files = match self {
            Self::Remote(source) => {
                ensure!(
                    source.repository_id == expected.repo && source.revision == expected.revision,
                    "expected {} at {}",
                    expected.repo,
                    expected.revision
                );
                &source.files
            }
            Self::Local(source) => &source.files,
        };
        let mut seen = std::collections::BTreeSet::new();
        for file in files.iter().filter(|f| f.path.ends_with(".safetensors")) {
            ensure!(
                seen.insert(&file.path)
                    && expected.files.get(file.path.as_str()).is_some_and(|locked| {
                        locked.size == file.size && locked.lfs_sha256 == Some(file.sha256.as_str())
                    }),
                "unexpected, repeated or changed Flash-1214 source shard: {}",
                file.path
            );
        }
        ensure!(seen.len() == 48, "expected all 48 Flash-1214 source shards");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::receipt::{LocalSourceKind, LocalSourceReceipt, SourceFileReceipt};

    #[test]
    fn a_matching_directory_name_cannot_substitute_for_the_1214_weights() {
        let lock = &LOCK.as_ref().unwrap().hub.official;
        let mut source = LocalSourceReceipt {
            kind: LocalSourceKind::LocalDirectory,
            root: "DeepSeek-V4.1-Flash-1214".into(),
            snapshot_sha256: "0".repeat(64),
            files: lock
                .files
                .iter()
                .filter(|(k, _)| k.ends_with(".safetensors"))
                .map(|(k, v)| SourceFileReceipt {
                    path: (*k).into(),
                    size: v.size,
                    sha256: v.lfs_sha256.unwrap().into(),
                    hf_lfs_sha256: None,
                })
                .collect(),
        };
        let valid = |s: &LocalSourceReceipt| SourceReceipt::Local(s.clone()).verify_flash1214();
        valid(&source).unwrap();
        let last = source.files.pop().unwrap();
        assert!(valid(&source).is_err());
        source.files.push(source.files[0].clone());
        assert!(valid(&source).is_err());
        source.files.pop();
        source.files.push(last);
        source.files[0].sha256 = "0".repeat(64);
        assert!(valid(&source).is_err());
    }
}

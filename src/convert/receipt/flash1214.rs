//! Which weights are the official Flash-1214 release. The answer only labels a
//! source and guards the native imatrix, which was measured on those weights.
//! It never decides whether a source converts or a converted file runs.
use super::SourceReceipt;
use crate::input::hf_download::gguf_set::B2_LOCK;
use anyhow::{Context, Result};
use std::collections::{BTreeMap, BTreeSet};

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
    #[serde(borrow)]
    files: BTreeMap<&'a str, File<'a>>,
}

#[derive(serde::Deserialize)]
struct File<'a> {
    #[serde(borrow)]
    lfs_sha256: Option<&'a str>,
}

impl SourceReceipt {
    /// Why these are not the official Flash-1214 shards, or `None` when they
    /// are. Shard names and the repository play no part.
    pub(crate) fn flash1214_difference(&self) -> Result<Option<String>> {
        let inventory: Inventory =
            serde_json::from_str(B2_LOCK).context("invalid Flash-1214 inventory")?;
        let mut official: BTreeSet<&str> = inventory.hub.official.files.iter()
            .filter(|(name, _)| name.ends_with(".safetensors"))
            .filter_map(|(_, file)| file.lfs_sha256)
            .collect();
        let files = match self {
            Self::Remote(source) => &source.files,
            Self::Local(source) => &source.files,
        };
        for file in files.iter().filter(|file| file.path.ends_with(".safetensors")) {
            if !official.remove(file.sha256.as_str()) {
                return Ok(Some(format!("{} is not an official shard", file.path)));
            }
        }
        Ok((!official.is_empty())
            .then(|| format!("{} official shards are missing", official.len())))
    }
}

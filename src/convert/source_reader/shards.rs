//! The safetensors files of a checkpoint directory: any number of shards
//! under any names, as its index lists them, or one `model.safetensors`.
//! A damaged file is found here; what the tensors mean is not decided here.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::Deserialize;

use crate::core::bounded_file::{read_bounded_regular_nofollow, StableRegularFile};
use crate::input::integrity::required_weight_shards_from_bytes;

pub(crate) const INDEX: &str = "model.safetensors.index.json";
const SINGLE: &str = "model.safetensors";

/// Downloads in the Hugging Face cache are links to the files.
pub(crate) fn real(path: &Path) -> std::path::PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_owned())
}

#[derive(Deserialize)]
struct Descriptor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct Header {
    #[serde(default, rename = "__metadata__")]
    _metadata: Option<serde_json::Value>,
    #[serde(flatten)]
    tensors: BTreeMap<String, Descriptor>,
}

struct Tensor {
    file: usize,
    start: u64,
    bytes: u64,
    dtype: String,
    shape: Vec<usize>,
}

#[derive(Default)]
pub(crate) struct Shards {
    pub files: BTreeMap<String, StableRegularFile>,
    readers: Vec<File>,
    tensors: BTreeMap<String, Tensor>,
}

impl Shards {
    pub fn open(root: &Path) -> Result<Self> {
        let index = root.join(INDEX);
        let names: BTreeSet<String> = if index.try_exists()? {
            let raw = read_bounded_regular_nofollow(&real(&index), 128 << 20)?
                .with_context(|| format!("{INDEX} is not a regular file of at most 128 MiB"))?;
            required_weight_shards_from_bytes(&raw, &index)?
                .into_iter()
                .collect()
        } else {
            // A checkpoint in one file needs no index. Other weight files,
            // such as a drafter, may lie beside it.
            let mut found = Vec::new();
            for entry in std::fs::read_dir(root)? {
                let name = entry?.file_name().to_string_lossy().into_owned();
                if name.ends_with(".safetensors") {
                    found.push(name);
                }
            }
            for usual in [SINGLE, "model-00001-of-00001.safetensors"] {
                if found.iter().any(|name| name == usual) {
                    found = vec![usual.into()];
                }
            }
            ensure!(
                !found.is_empty(),
                "no {INDEX} or {SINGLE} in {}",
                root.display()
            );
            ensure!(
                found.len() == 1,
                "{} holds {} weight files, but no {INDEX} that lists them",
                root.display(),
                found.len()
            );
            found.into_iter().collect()
        };
        let mut shards = Self::default();
        for name in names {
            shards.add(root, &name)?;
        }
        Ok(shards)
    }

    /// The weight files that hold a wanted tensor, whatever their names and
    /// whether or not an index lists them; and what is wrong with a damaged one.
    pub fn holding(root: &Path, wanted: impl Fn(&str) -> bool) -> Result<(Option<Self>, Option<anyhow::Error>)> {
        let mut names = Vec::new();
        for entry in std::fs::read_dir(root)? {
            let name = entry?.file_name().to_string_lossy().into_owned();
            if name.ends_with(".safetensors") {
                names.push(name);
            }
        }
        names.sort_unstable();
        let (mut found, mut damage) = (Self::default(), None);
        for name in names {
            let mut one = Self::default();
            match one.add(root, &name) {
                Ok(()) if one.names().any(&wanted) => found.add(root, &name)?,
                Ok(()) => {}
                Err(error) => damage = damage.or(Some(error)),
            }
        }
        Ok(((!found.files.is_empty()).then_some(found), damage))
    }

    /// Read one file's header. Every byte after it must belong to one tensor.
    fn add(&mut self, root: &Path, name: &str) -> Result<()> {
        let path = real(&root.join(name));
        let length = std::fs::metadata(&path)
            .with_context(|| format!("{name} is missing in {}", root.display()))?
            .len();
        let source = StableRegularFile::open_exact(&path, length)?
            .with_context(|| format!("{name} is not a regular file, or it is still changing"))?;
        let mut file = source.try_clone()?;
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)
            .with_context(|| format!("{name} is cut off in its header"))?;
        let header = u64::from_le_bytes(prefix);
        ensure!(
            header <= 100_000_000,
            "{name} is damaged: its header claims {header} bytes"
        );
        ensure!(
            header <= length.saturating_sub(8),
            "{name} is cut off in its header"
        );
        let mut bytes = vec![0; header as usize];
        file.read_exact(&mut bytes)?;
        let parsed: Header = serde_json::from_slice(&bytes)
            .with_context(|| format!("{name} is damaged: unreadable safetensors header"))?;
        let mut tensors: Vec<_> = parsed.tensors.into_iter().collect();
        tensors.sort_unstable_by_key(|(_, tensor)| tensor.data_offsets);
        let mut cursor = 0;
        for (key, tensor) in tensors {
            let [start, end] = tensor.data_offsets;
            ensure!(
                start == cursor && end >= start,
                "{name} is damaged: {key} starts at byte {start}, but the data before it ends at {cursor}"
            );
            cursor = end;
            let entry = Tensor {
                file: self.readers.len(),
                start: 8 + header + start,
                bytes: end - start,
                dtype: tensor.dtype,
                shape: tensor.shape,
            };
            ensure!(
                self.tensors.insert(key.clone(), entry).is_none(),
                "{key} is in two files; the second is {name}"
            );
        }
        let data = length - 8 - header;
        ensure!(
            cursor <= data,
            "{name} is cut off: its tensors need {cursor} bytes, but it holds {data}"
        );
        ensure!(
            cursor == data,
            "{name} is damaged: {} bytes follow its last tensor",
            data - cursor
        );
        ensure!(source.is_stable()?, "{name} changed while it was read");
        self.files.insert(name.to_owned(), source);
        self.readers.push(file);
        Ok(())
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Check one tensor against what the architecture has.
    pub fn check(&self, name: &str, dtype: &str, shape: &[usize], bytes: u64) -> Result<()> {
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("the source is incomplete: tensor {name} is missing"))?;
        ensure!(
            tensor.shape == shape,
            "{name} has shape {:?}, but this architecture has {shape:?}",
            tensor.shape
        );
        ensure!(
            tensor.dtype == dtype,
            "{name} is stored as {}; hf2q converts it from {dtype}",
            tensor.dtype
        );
        ensure!(
            tensor.bytes == bytes,
            "{name} is damaged: {} bytes instead of {bytes}",
            tensor.bytes
        );
        Ok(())
    }

    /// Read from byte `offset` of a tensor.
    pub fn read(&self, name: &str, offset: u64, out: &mut [u8]) -> Result<()> {
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("missing source tensor {name}"))?;
        ensure!(
            offset + out.len() as u64 <= tensor.bytes,
            "read past the end of {name}"
        );
        self.readers[tensor.file]
            .read_exact_at(out, tensor.start + offset)
            .with_context(|| {
                // Files are kept in the order of their names.
                let file = self.files.keys().nth(tensor.file).map_or("a source file", String::as_str);
                format!("{file} is cut off or cannot be read ({name})")
            })
    }

    pub fn check_stable(&self) -> Result<()> {
        for (name, file) in &self.files {
            ensure!(file.is_stable()?, "{name} changed during the conversion");
        }
        Ok(())
    }
}

//! A Qwen4 checkpoint directory. What it is follows from its config, tensor
//! names, shapes and types; who published it, its file names and its hashes
//! play no part.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};

use crate::backends::gguf::types::MetaValue as M;
use crate::convert::source_reader::shards::{real, Shards, INDEX};
use crate::core::bounded_file::{read_bounded_regular_nofollow, StableRegularFile};
use crate::core::provenance::source_shard::{compute_source_bundle_sha256, SourceShard};
use crate::core::qwen4_encoding::{gguf_vocabulary, json_vocabulary, EOS};
use crate::core::split_artifact::BundleFileRecord;
use crate::input::config_parser::qwen4;

use super::catalog::{Catalog, Profile};
use super::layout::Fields;

/// The small files that were used, with their hashes for the receipt.
struct Small<'a> {
    root: &'a Path,
    records: Vec<BundleFileRecord>,
}

impl Small<'_> {
    fn read(&mut self, name: &str) -> Result<Option<Vec<u8>>> {
        let path = real(&self.root.join(name));
        if !path.try_exists()? {
            return Ok(None);
        }
        let bytes = read_bounded_regular_nofollow(&path, 128 << 20)?
            .with_context(|| format!("{name} is not a regular file of at most 128 MiB"))?;
        self.records.push(BundleFileRecord {
            name: name.into(),
            bytes: bytes.len() as u64,
            sha256: hex::encode(Sha256::digest(&bytes)),
        });
        Ok(Some(bytes))
    }

    fn need(&mut self, name: &str) -> Result<Vec<u8>> {
        self.read(name)?.with_context(|| format!("{name} is missing in {}", self.root.display()))
    }
}

pub(super) struct Source {
    pub catalog: Catalog,
    pub tokenizer: Fields,
    pub shards: Shards,
    pub small: Vec<BundleFileRecord>,
}

/// Hash the weights. Returns the record of every file that was used and the
/// digest over the weights and the vocabulary that hf2q files carry.
pub(super) fn hash(
    shards: &mut BTreeMap<String, StableRegularFile>, small: &[BundleFileRecord],
) -> Result<(Vec<BundleFileRecord>, String)> {
    let mut records = small.to_vec();
    for (name, file) in &mut *shards {
        let bytes = file.identity().length();
        let sha256 = file.sha256()?.with_context(|| format!("{name} changed while it was read"))?;
        records.push(BundleFileRecord { name: name.clone(), bytes, sha256 });
    }
    let weights = records.iter()
        .filter(|r| shards.contains_key(&r.name) || matches!(r.name.as_str(), "tiktoken.model" | "tokenizer.json"))
        .map(|r| SourceShard {
            filename: r.name.clone(), bytes: r.bytes, sha256: Some(r.sha256.clone()),
            hf_etag: r.sha256.clone(), is_lfs: true, verified_at_secs: 0,
        })
        .collect::<Vec<_>>();
    let digest = compute_source_bundle_sha256(&weights).context("no source digest")?;
    Ok((records, digest))
}

fn tokenizer(small: &mut Small) -> Result<Fields> {
    let text = |bytes: Vec<u8>| Ok::<_, anyhow::Error>(String::from_utf8(bytes)?);
    let config = small.read("tokenizer_config.json")?;
    let ((tokens, types), merges) = if let Some(ranks) = small.read("tiktoken.model")? {
        let config = config.as_deref().context("tokenizer_config.json is missing; it names the special tokens")?;
        let merges = small.read("tokenizer-compat/merges.txt")?.map(text).transpose()?
            .map(|merges| merges.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect());
        (gguf_vocabulary(&text(ranks)?, config)?, merges)
    } else {
        let raw = small.read("tokenizer.json")?
            .context("the source has no tokenizer: neither tiktoken.model nor tokenizer.json")?;
        let (vocabulary, merges) = json_vocabulary(&raw).context("tokenizer.json")?;
        (vocabulary, Some(merges))
    };
    let string = |s: &str| M::String(s.into());
    let mut fields = vec![
        ("tokenizer.ggml.model", string("gpt2")),
        ("tokenizer.ggml.pre", string("qwen4")),
        ("tokenizer.ggml.tokens", M::ArrayString(tokens)),
        ("tokenizer.ggml.token_type", M::ArrayI32(types)),
        ("tokenizer.ggml.eos_token_id", M::U32(EOS[0])),
        ("tokenizer.ggml.padding_token_id", M::U32(EOS[1])),
        ("tokenizer.ggml.add_bos_token", M::Bool(false)),
        ("tokenizer.ggml.add_eos_token", M::Bool(false)),
    ];
    // Other engines read these two from the file; hf2q needs neither.
    match merges {
        Some(merges) => fields.push(("tokenizer.ggml.merges", M::ArrayString(merges))),
        None => eprintln!("hf2q convert: the source has no merges.txt; hf2q does not need it, but other engines cannot open the result"),
    }
    let mut template = small.read("chat_template.jinja")?.map(text).transpose()?;
    if template.is_none() {
        let config = config.map(|raw| serde_json::from_slice::<serde_json::Value>(&raw)).transpose()?;
        template = config.and_then(|config| config["chat_template"].as_str().map(str::to_owned));
    }
    if template.is_none() {
        template = small.read("tokenizer-compat/chat_template.jinja")?.map(text).transpose()?;
    }
    if let Some(template) = template {
        fields.push(("tokenizer.chat_template", M::String(template)));
    }
    Ok(fields.into_iter().map(|(key, value)| (key.into(), value)).collect())
}

pub(super) fn load(root: &Path, p: Profile, vision: bool) -> Result<Source> {
    let mut small = Small { root, records: Vec::new() };
    let config = small.need("config.json")?;
    if p == Profile::B1 {
        qwen4::identify(&config)?;
    }
    small.read(INDEX)?;
    let shards = Shards::open(root)?;
    let mut catalog = Catalog::for_profile(&qwen4::plan(), p)?;
    let unwanted = |name: &str| !vision && name.starts_with("model.visual.");
    catalog.drop_absent(|name| shards.has(name) && !unwanted(name));
    if p == Profile::B1 {
        let missing = qwen4::check(&config, catalog.draft, !catalog.vision.is_empty())?;
        if !missing.is_empty() {
            eprintln!("hf2q convert: config.json does not state {}; using the values of the Qwen4 architecture", missing.join(", "));
        }
    }
    let sources = catalog.sources()?;
    for (key, (shape, dtype)) in &sources {
        let size = shape.iter().product::<usize>() as u64 * if *dtype == "I64" { 8 } else { 2 };
        shards.check(key, dtype, shape, size)?;
    }
    if let Some(extra) = shards.names().find(|name| !sources.contains_key(name) && !unwanted(name)) {
        anyhow::bail!("tensor {extra} is not part of the Qwen4 architecture that hf2q implements");
    }
    drop(sources);
    let tokenizer = tokenizer(&mut small)?;
    Ok(Source { catalog, tokenizer, shards, small: small.records })
}

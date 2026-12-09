//! Tiny real split files and portable/public metadata for CLI consumer cases.
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
fn record(path: &Path) -> serde_json::Value {
    let bytes = std::fs::read(path).unwrap();
    serde_json::json!({"name":path.file_name().unwrap().to_str().unwrap(), "bytes":bytes.len(), "sha256":digest(&bytes)})
}

pub fn split_document(
    root: &Path,
    publication: bool,
    write_set: impl FnOnce(&Path) -> Vec<PathBuf>,
) -> PathBuf {
    let generation = uuid::Uuid::new_v4().to_string();
    let name = "local-lossless.hf2q.json";
    let directory = if publication {
        let mut hash = Sha256::new();
        hash.update(b"hf2q\0split-gguf-publication\0v1\0");
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        root.join(".hf2q-split-generations")
            .join(hex::encode(hash.finalize()))
            .join(&generation)
    } else {
        root.to_owned()
    };
    std::fs::create_dir_all(&directory).unwrap();
    let paths = write_set(&directory);
    let shards: Vec<_> = paths.iter().map(|path| record(path)).collect();
    let mut hash = Sha256::new();
    hash.update(b"hf2q\0split-gguf-set\0v1\0");
    hash.update((shards.len() as u64).to_le_bytes());
    for (index, shard) in shards.iter().enumerate() {
        hash.update((index as u64).to_le_bytes());
        hash.update(shard["bytes"].as_u64().unwrap().to_le_bytes());
        hash.update(hex::decode(shard["sha256"].as_str().unwrap()).unwrap());
    }
    let manifest = serde_json::json!({
        "schema_version":1, "kind":"hf2q.split-gguf.manifest", "generation":generation,
        "profile":"synthetic-consumer", "text":{"architecture":"deepseek41", "embedding_length":5120,
        "identity_sha256":hex::encode(hash.finalize()), "shards":shards}, "companions":[], "evidence":[]
    });
    let manifest_path = directory.join("manifest.hf2q.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    if !publication {
        return manifest_path;
    }
    let descriptor = serde_json::json!({"schema_version":1,"kind":"hf2q.split-gguf.publication",
        "generation":generation,"manifest":record(&manifest_path),"conversion_receipt":null});
    let output = root.join(name);
    std::fs::write(&output, serde_json::to_vec_pretty(&descriptor).unwrap()).unwrap();
    output
}

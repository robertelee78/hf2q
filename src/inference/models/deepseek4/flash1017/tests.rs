use super::*;
use crate::core::split_artifact::resolve_split_bundle;
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};

/// The Python companion authenticates both generations, the original checkpoint
/// and the frozen per-position envelopes. Never substitute generated weights.
#[test]
#[ignore = "requires the converted B3 main checkpoint and Metal; run scripts/adr066_replay/main.py prepare first"]
fn converted_main_logits() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF2Q_G4_REPLAY").context("set HF2Q_G4_REPLAY")?);
    replay(&root, &[])
}

#[test]
#[ignore = "requires Metal and scripts/adr066_replay/mixed.py prepare; run compare on the resulting traces"]
fn converted_mixed_logits() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF2Q_V3_REPLAY").context("set HF2Q_V3_REPLAY")?);
    replay(&root, &[b3_image(&root)?])
}

pub(super) fn b3_image(root: &Path) -> Result<ImageSpan> {
    use safetensors::{Dtype, SafeTensors};
    let bytes = fs::read(root.join("vision.safetensors"))?;
    let data = SafeTensors::deserialize(&bytes)?;
    let embeddings = data.tensor("vision.embeddings")?;
    let types = data.tensor("vision.types")?;
    ensure!(
        embeddings.dtype() == Dtype::BF16
            && embeddings.shape() == [1, 4, 1024]
            && types.dtype() == Dtype::I64
            && types.shape() == [4]
            && types.data() == bytemuck::cast_slice::<i64, u8>(&[0, 1, 2, 3]),
        "expected B3 start, patch, newline and end"
    );
    Ok(ImageSpan {
        start: 0,
        embeddings: embeddings
            .data()
            .chunks_exact(2)
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]))
            .collect(),
    })
}

fn replay(root: &Path, images: &[ImageSpan]) -> Result<()> {
    let bundle =
        resolve_split_bundle(&root.join("model.hf2q.json"))?.context("missing B3 publication")?;
    let tokens: Vec<u32> = serde_json::from_slice(&fs::read(root.join("tokens.json"))?)?;
    let chunks = [3, 2, 3];
    let mut report = json!({"tokens":tokens,"chunks":chunks});
    let text = &bundle.manifest().text;
    ensure!(
        tokens.len() == 8 && text.embedding_length == 1024,
        "expected B3 main"
    );
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    for flash in [false, true] {
        let gguf = GgufFile::open(bundle.first_shard_path())?;
        let table = gguf
            .tensor_info(ENGRAM_TABLE_NAME)
            .context("missing Engram")?;
        let identity = CacheIdentity {
            glp_sha256: None,
            model_sha256: hex::decode(&text.identity_sha256)?
                .try_into()
                .expect("SHA-256"),
            engram_sha256: hex::decode(&text.shards[table.shard_index].sha256)?
                .try_into()
                .expect("SHA-256"),
            replay: ReplayPolicy::Exact,
            attention: AttentionPrecision::Bf16,
            flash_attention: flash,
            output_head: OutputHead::AsLoaded,
            draft: DraftPolicy::Disabled,
        };
        let mut model = Flash1017::load(
            gguf,
            GpuContext::new()?,
            identity,
            tokens.len(),
            tokens.len(),
            None,
        )?;
        let empty = model.cache().snapshot()?;
        for (name, plan) in [
            ("serial", &[1usize; 8][..]),
            (if flash { "flash" } else { "one_shot" }, &[8][..]),
            (if flash { "chunked_flash" } else { "chunked" }, &chunks[..]),
        ] {
            if flash && name == "serial" {
                continue;
            }
            let mut logits = Vec::with_capacity(tokens.len());
            for &count in plan {
                let start = model.cache().position();
                let block = trace::append(
                    &mut model,
                    &tokens[start..start + count],
                    images,
                    &root.join(format!("{name}-{start}.safetensors")),
                )
                .with_context(|| format!("{name} at {start}"))?;
                ensure!(
                    block.shape() == [count, 64] && model.cache().position() == start + count,
                    "wrong {name} output extent or cursor"
                );
                for row in block.as_slice::<f32>()?.chunks_exact(64) {
                    ensure!(row.iter().all(|v| v.is_finite()), "nonfinite {name} logits");
                    logits.push(row.to_vec());
                }
            }
            report[name] = json!(logits);
            model.cache().restore(&empty)?;
        }
    }
    serde_json::to_writer(fs::File::create_new(root.join("logits.json"))?, &report)?;
    Ok(())
}

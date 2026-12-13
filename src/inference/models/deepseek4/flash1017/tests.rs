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

/// C9a diagnostic control, not the served profile. Replay a real coding prefix
/// token by token so each shared-state and HC input has a causal witness.
#[test]
#[ignore = "requires C9a lossless text and DSpark, Q2a capture directory and exclusive Metal"]
fn trained_diagnostic_layers() -> Result<()> {
    use crate::core::split_artifact::SplitCompanionRole;

    let path = |name: &str| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .with_context(|| format!("set {name}"))
    };
    let root = path("HF2Q_Q2A_OUTPUT")?;
    let bundle = resolve_split_bundle(&path("MODEL")?)?.context("missing C9a publication")?;
    let text = &bundle.manifest().text;
    let companion = bundle
        .manifest()
        .companions
        .iter()
        .find(|c| c.role == SplitCompanionRole::DsparkDrafter)
        .context("missing C9a DSpark")?;
    ensure!(
        text.identity_sha256 == "942dc3b67b5cb54db2db160a7ae2244d9472f90ec1a88ae1c529ed317835678b"
            && companion.file.sha256
                == "037cf6505175026d57a42266ce6157c45ba6c4e48a57969d53c41cb712fc727a",
        "not the audited C9a pair"
    );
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
        flash_attention: false,
        output_head: OutputHead::AsLoaded,
        // The observer runs the draft separately, not as a target-cache participant.
        draft: DraftPolicy::Disabled,
    };
    let tokens = [0, 128799, 3476, 477, 277, 5801, 734, 26084];
    fs::create_dir(&root)?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let companion = GgufFile::open(&bundle.generation_dir().join(&companion.file.name))?;
    let (mut model, mut draft) =
        Flash1017::load_dspark(gguf, &companion, GpuContext::new()?, identity, 16, 8, None)?;
    for (pos, &token) in tokens.iter().enumerate() {
        let (logits, taps) = trace::capture_main(
            &mut model,
            &[token],
            &root.join(format!("serial-{pos}.safetensors")),
            Flash1017::forward_with_taps,
        )?;
        ensure!(
            model.cache().position() == pos + 1
                && logits
                    .as_logical_slice::<f32>()?
                    .iter()
                    .all(|x| x.is_finite()),
            "invalid diagnostic result at {pos}"
        );
        let block = trace::capture_draft(
            &root.join(format!("serial-draft-{pos}.safetensors")),
            || draft.forward(&mut model, &taps, 0..1, token),
        )?;
        match block {
            None => ensure!(pos == 0, "missing draft at {pos}"),
            Some(output) => ensure!(
                pos != 0
                    && output.ids.as_logical_slice::<i32>()?[0] == token as i32
                    && output.logits.shape() == [5, 129280]
                    && output
                        .logits
                        .as_logical_slice::<f32>()?
                        .iter()
                        .all(|x| x.is_finite()),
                "invalid DSpark output at {pos}"
            ),
        }
    }
    Ok(())
}

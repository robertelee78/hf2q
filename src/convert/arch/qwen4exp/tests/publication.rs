//! Host proof against the unchanged, separately produced ADR-069 B2 capture.
use std::fs;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mlx_native::gguf::{GgufFile, MetadataValue};
use sha2::{Digest, Sha256};

use super::super::{convert, inspect, open_paired};
use crate::core::qwen4_encoding::{Qwen4Tokenizer, VOCAB};
use crate::core::split_artifact::{resolve_split_bundle, text_set_identity};

fn original() -> Result<PathBuf> {
    Ok(std::env::var_os("HF2Q_QWEN4_B2_SOURCE")
        .context("set HF2Q_QWEN4_B2_SOURCE")?
        .into())
}

fn write(root: &Path, path: &Path, text_only: bool) -> Result<()> {
    convert("qwen4exp-b2", root, "bf16", path, text_only, false)
}

fn flip(path: &Path, offset: u64) -> Result<()> {
    let file = fs::File::options().read(true).write(true).open(path)?;
    let mut byte = [0];
    file.read_exact_at(&mut byte, offset)?;
    byte[0] ^= 1;
    file.write_all_at(&byte, offset)?;
    Ok(())
}

#[test]
#[ignore = "requires original ADR-069 B2 checkpoint and HF2Q_UNSAFE_EXPERIMENTS=1"]
fn b2_round_trip_source_binding_tokenizer_and_controls() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = original()?;
    let output = dir.path().join("paired.hf2q.json");
    convert("qwen4exp-b2", &input, "bf16", &output, false, true)?;
    assert_eq!(dir.path().read_dir()?.count(), 0);
    assert!(convert("qwen4exp", &input, "bf16", &output, false, false).is_err());
    write(&input, &output, false)?;
    let descriptor = fs::read(&output)?;
    assert!(write(&input, &output, true).is_err());
    assert_eq!(fs::read(&output)?, descriptor);
    let bundle = resolve_split_bundle(&output)?.unwrap();
    let manifest = bundle.manifest();
    assert_eq!(manifest.text.shards.len(), 3);
    assert_ne!(
        manifest.text.shards[0].sha256,
        manifest.text.identity_sha256
    );
    assert_eq!(
        manifest.text.identity_sha256,
        text_set_identity(&manifest.text.shards)?
    );
    let (text, projector) = open_paired(bundle.manifest_path())?;
    assert_eq!(projector.metadata_u32("clip.vision.image_size"), Some(64));
    assert_eq!(projector.tensor_count(), 22);
    assert_eq!(
        text.tensor_info("per_layer_token_embd.weight")
            .unwrap()
            .shape,
        [2560, 1]
    );
    assert_eq!(
        text.tensor_info("blk.4.nextn.eh_proj.weight")
            .unwrap()
            .shape,
        [16, 32]
    );
    assert_eq!(
        text.tensor_info("blk.0.ffn_gate_up_exps.weight")
            .unwrap()
            .shape,
        [8, 24, 16]
    );
    assert_eq!(
        text.tensor_info("blk.0.ffn_down_exps.weight")
            .unwrap()
            .shape,
        [8, 16, 12]
    );
    let controls = |name| -> Vec<u64> {
        let Some(MetadataValue::Array(values)) = text.metadata(name) else {
            panic!("missing control")
        };
        values
            .iter()
            .map(|v| match v {
                MetadataValue::Uint64(n) => *n,
                _ => panic!("not U64"),
            })
            .collect()
    };
    assert_eq!(
        controls("qwen4exp.ple.layer_multipliers"),
        [23703573157769, 20109073645365, 8052911324071]
    );
    assert_eq!(
        controls("qwen4exp.ple.head_offsets"),
        [0, 97, 198, 301, 408, 517, 630, 757, 888, 1025, 1164, 1313, 1464, 1621, 1784, 1951]
    );
    let tokenizer = Qwen4Tokenizer::from_gguf(&text)?;
    let mut hash = Sha256::new();
    for id in 0..VOCAB {
        let token = tokenizer.decode_bytes(&[id])?;
        hash.update((token.len() as u32).to_le_bytes());
        hash.update(&token);
    }
    let wire: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../tests/fixtures/qwen4_encoding/wire.json"
    ))?;
    assert_eq!(hex::encode(hash.finalize()), wire["raw_sha256"]);
    for case in wire["prompts"].as_array().unwrap() {
        let chat = serde_json::from_str(&case["request"].to_string())?;
        assert_eq!(serde_json::json!(tokenizer.render(&chat)?), case["ids"]);
    }
    let loose = bundle.first_shard_path();
    assert!(open_paired(loose).is_err());
    let text_only = dir.path().join("text.hf2q.json");
    write(&input, &text_only, true)?;
    assert!(inspect(&text_only, None)?.contains("0 projector tensors"));
    assert!(open_paired(&text_only).is_err());
    assert!(resolve_split_bundle(&text_only)?
        .unwrap()
        .projector_path()
        .is_none());
    Ok(())
}

#[test]
#[ignore = "requires original ADR-069 B2 checkpoint and HF2Q_UNSAFE_EXPERIMENTS=1"]
fn b2_complete_snapshot_rejects_tampered_missing_and_swapped_members() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = original()?;
    let output = dir.path().join("paired.hf2q.json");
    write(&input, &output, false)?;
    let bundle = resolve_split_bundle(&output)?.unwrap();
    let generation = bundle.generation_dir();
    let manifest = bundle.manifest();
    let reject = || assert!(open_paired(&output).is_err());
    let missing = dir.path().join("held");
    for record in manifest.files() {
        let path = generation.join(&record.name);
        fs::rename(&path, &missing)?;
        reject();
        fs::rename(&missing, &path)?;
        flip(&path, record.bytes - 1)?;
        reject();
        flip(&path, record.bytes - 1)?;
    }
    let extra = generation.join("rogue.gguf");
    fs::write(&extra, b"rogue")?;
    reject();
    fs::remove_file(extra)?;
    let alt = dir.path().join("alt.hf2q.json");
    write(&input, &alt, false)?;
    let other = resolve_split_bundle(&alt)?.unwrap();
    let projector = bundle.projector_path().unwrap();
    let original = fs::read(projector)?;
    fs::copy(other.projector_path().unwrap(), projector)?;
    reject();
    fs::write(projector, &original[..original.len() - 1])?;
    reject();
    fs::write(projector, &original)?;
    // Mutate the portable manifest independently of the public descriptor,
    // so we exercise family membership rather than just descriptor hashing.
    let portable = bundle.manifest_path();
    let pristine = fs::read(portable)?;
    for key in [
        "/companions/0/architecture",
        "/text/embedding_length",
        "/profile",
    ] {
        let mut forged: serde_json::Value = serde_json::from_slice(&pristine)?;
        *forged.pointer_mut(key).unwrap() = if key == "/text/embedding_length" {
            forged["companions"][0]["embedding_length"] = 2048.into();
            2048.into()
        } else {
            "qwen4exp-bf16".into()
        };
        fs::write(portable, serde_json::to_vec(&forged)?)?;
        assert!(open_paired(portable).is_err());
    }
    fs::write(portable, pristine)?;
    let head = bundle.first_shard_path();
    let mut metadata = fs::read(head)?;
    let key = b"tokenizer.qwen4.tiktoken_model";
    let payload = metadata
        .windows(key.len())
        .position(|part| part == key)
        .unwrap()
        + key.len()
        + 12;
    metadata[payload] ^= 1;
    fs::write(head, &metadata)?;
    let native = GgufFile::open(head)?;
    assert!(Qwen4Tokenizer::from_gguf(&native).is_err());
    reject();
    metadata[payload] ^= 1;
    fs::write(head, &metadata)?;
    let (restored, _) = open_paired(&output)?;
    assert_eq!(restored.shard_count(), 3);
    Ok(())
}

#[test]
#[ignore = "requires original ADR-069 B2 checkpoint and HF2Q_UNSAFE_EXPERIMENTS=1"]
fn b2_wrong_input_identity_refuses_publication_then_clean_restart_succeeds() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let copy = dir.path().join("input");
    fs::create_dir(&copy)?;
    for entry in fs::read_dir(original()?)? {
        let entry = entry?;
        fs::copy(entry.path(), copy.join(entry.file_name()))?;
    }
    let output = dir.path().join("result.hf2q.json");
    for name in ["config.json", "tiktoken.model", "model.safetensors"] {
        let path = copy.join(name);
        let offset = path.metadata()?.len() - 1;
        flip(&path, offset)?;
        assert!(write(&copy, &output, false).is_err());
        assert!(!output.exists());
        flip(&path, offset)?;
    }
    write(&copy, &output, false)?;
    assert!(inspect(&output, None)?.contains("verified 3 text members"));
    Ok(())
}

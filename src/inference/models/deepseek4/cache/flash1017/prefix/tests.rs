use std::{fs::File, io::Read, sync::Arc};

use flate2::read::GzDecoder;
use mlx_native::MlxDevice;
use sha1::{Digest, Sha1};
use tokenizers::Tokenizer;

use super::super::{hash_config, test_config};
use super::*;
use crate::backends::gguf::writer::GgufWriter;
use crate::core::deepseek_v41_encoding::{
    messages_from_json, Message, ReasoningEffort, V41PromptTokenizer,
};
use crate::inference::models::deepseek4::engram::reader::ENGRAM_TABLE_NAME;
use crate::quantize::ggml_quants::GgmlType;

mod converted;

fn official_tokenizer() -> Result<V41PromptTokenizer> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/deepseek41/tokenizer.json.gz");
    let mut data = Vec::new();
    GzDecoder::new(File::open(path)?).read_to_end(&mut data)?;
    // B2 official tokenizer.json Git blob, not the toy vocabulary or Jinja.
    let mut hash = Sha1::new();
    hash.update(format!("blob {}\0", data.len()));
    hash.update(&data);
    assert_eq!(
        hex::encode(hash.finalize()),
        "6a15814dd25c934028034531da744c689f87ff21"
    );
    let tokenizer = Tokenizer::from_bytes(&data).map_err(anyhow::Error::from_boxed)?;
    Ok(V41PromptTokenizer::new(tokenizer)?)
}

#[test]
#[ignore = "repository-only official 1017 tokenizer fixture"]
fn official_1017_headers_fit_recovery_tail() -> Result<()> {
    let tokenizer = official_tokenizer()?;
    let mut longest = 0;
    for (mode, delimiter) in [
        (ThinkingMode::Chat, 128822),
        (ThinkingMode::Thinking, 128821),
    ] {
        for effort in [1, 75, 100] {
            let mut options = EncodeOptions::new(mode.clone());
            options.reasoning_effort = ReasoningEffort::new(effort)?;
            for mut messages in [
                vec![Message::new("user", "run tests")],
                vec![
                    Message::new("user", "run tests"),
                    Message::new("assistant", "ok"),
                    Message::new("system", "retry"),
                ],
                messages_from_json(
                    r#"[{"role":"user","content":"check"},{"role":"assistant","tool_calls":[{"id":"a","function":{"name":"test","arguments":{}}}]},{"role":"tool","tool_call_id":"a","content":"passed"}]"#,
                )?,
            ] {
                let (_, ids) = tokenizer.encode_messages(&messages, &[], options.clone())?;
                // A later system message can also drop earlier reasoning,
                // so its LCP is not the boundary of the final header.
                // Locate that header directly in the official token stream.
                let end = ids
                    .iter()
                    .rposition(|&id| id == 128804)
                    .context("missing assistant generation header")?;
                assert_eq!(ids[end..], [128804, delimiter]);
                longest = longest.max(ids.len() - end);
                if messages.len() != 1 {
                    continue;
                }
                for (task, id) in [
                    ("action", 128829),
                    ("query", 128830),
                    ("authority", 128831),
                    ("domain", 128832),
                    ("title", 128836),
                    ("read_url", 128845),
                ] {
                    messages[0].task = Some(task.into());
                    let (_, task_ids) =
                        tokenizer.encode_messages(&messages, &[], options.clone())?;
                    let prefix = &ids[..end];
                    assert!(task_ids.starts_with(prefix));
                    let header = &task_ids[prefix.len()..];
                    if task == "action" {
                        assert_eq!(header, [128804, delimiter, id]);
                    } else {
                        assert_eq!(header, [id]);
                    }
                    longest = longest.max(header.len());
                }
            }
        }
    }
    assert_eq!(longest, 3);
    assert!(longest + 1 <= HEADER_TAIL && HEADER_TAIL <= RECOVERY_TAIL_TOKENS);
    Ok(())
}

// Same table name, dimensions and raw payload, changing just the GGUF type
// word. The content fingerprint must include that word, not only row bytes.
fn table(path: &Path, kind: GgmlType) -> Result<GgufFile> {
    let mut writer = GgufWriter::new(File::create(path)?);
    writer.write_header(1, 0)?;
    writer.reserve_tensor_info(ENGRAM_TABLE_NAME, &[256, 30], kind)?;
    writer.pad_to_alignment()?;
    writer.stream_tensor_payload(0, &[0; 256 * 30 * 2])?;
    writer.finalize()?;
    Ok(GgufFile::open(path)?)
}

// Exercise the real G3 storage/section ownership; every append leaves a
// distinct ring and pool value. The converted test below runs the G4 kernels.
fn append(cache: &mut Cache, tokens: &[u32]) -> Result<()> {
    let mut hashes = vec![0; hash_config(&cache.config)?.output_len(tokens.len())?];
    let decoder = cache.position() + tokens.len();
    cache.append(
        tokens,
        None,
        Progress { decoder, draft: 0 },
        &mut hashes,
        |storage, _, _| {
            storage.sections_mut(decoder, false, |_, bytes| {
                bytes.fill(decoder as u8);
                Ok(())
            })
        },
    )
}

fn image(cache: &Cache) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    cache.write_image(&mut bytes)?;
    Ok(bytes)
}

#[test]
fn all_anchors_bind_wire_type_controls_and_three_token_history() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("slot.anchor");
    let a = table(&dir.path().join("a.gguf"), GgmlType::BF16)?;
    let b = table(&dir.path().join("b.gguf"), GgmlType::F16)?;
    let a = disk::identity(&a, false)?;
    let b = disk::identity(&b, false)?;
    assert_ne!(a.engram_sha256, b.engram_sha256);
    let device = MlxDevice::new()?;
    let cfg = Arc::new(test_config());
    let allocate = |identity| Cache::allocate(&device, cfg.clone(), 32, identity);
    let mut cache = allocate(a)?;
    let options = EncodeOptions::new(ThinkingMode::Chat);
    let key = Key::new(&cache, &options);
    let input = [7, 17, 19, 3, 21, 23, 8, 9, 11, 29, 2];
    append(&mut cache, &input[..5])?;
    let recovery = cache.snapshot()?;
    let recovery_image = image(&cache)?;
    append(&mut cache, &input[5..9])?;
    let prompt_image = image(&cache)?;
    let turn = Turn {
        key,
        prompt: cache.snapshot()?,
        recovery: Some(recovery),
    };
    append(&mut cache, &input[9..10])?;
    disk::persist(&cache, &path, &turn)?;
    let live = image(&cache)?;
    let mut other = allocate(b)?;
    let foreign = Key::new(&other, &options);
    for wrong in [
        foreign,
        Key { vision: Some([7; 32]), ..key },
        Key::new(&cache, &EncodeOptions::new(ThinkingMode::Thinking)),
        Key::new(
            &cache,
            &EncodeOptions {
                reasoning_effort: ReasoningEffort::new(1)?,
                ..options.clone()
            },
        ),
    ] {
        // A leading-token hit is not enough, even when IDs happen to be
        // byte-identical (e.g. two effort values rendered in chat mode).
        for end in [11, 10, 9] {
            assert_eq!(turn.resume(&mut cache, &input[..end], wrong)?, None);
        }
        let mut target = if wrong == foreign {
            allocate(b)?
        } else {
            allocate(a)?
        };
        assert_eq!(disk::resume(&mut target, &path, &input, wrong)?, None);
        assert_eq!(target.position(), 0);
    }
    assert_eq!(image(&cache)?, live);
    assert_eq!(
        turn.resume(&mut cache, &input, key)?,
        Some(PrefixSource::Live)
    );
    assert_eq!(cache.mapped_history(), &[13, 11, 9]);
    assert_eq!(
        turn.resume(&mut cache, &input[..10], key)?,
        Some(PrefixSource::Prompt)
    );
    assert_eq!(cache.mapped_history(), &[11, 9, 8]);
    assert_eq!(image(&cache)?, prompt_image);
    assert_eq!(
        turn.resume(&mut cache, &input[..9], key)?,
        Some(PrefixSource::Recovery)
    );
    assert_eq!(cache.mapped_history(), &[5, 3, 3]);
    assert_eq!(image(&cache)?, recovery_image);
    assert!(disk::persist(&cache, &path, &turn).is_err()); // superseded snapshot
    assert_eq!(disk::resume(&mut other, &path, &input, foreign)?, None);
    let mut restart = allocate(a)?;
    let mut edited = input;
    edited[2] += 1;
    assert_eq!(disk::resume(&mut restart, &path, &edited, key)?, None);
    assert_eq!(
        disk::resume(&mut restart, &path, &input, key)?,
        Some(PrefixSource::Disk)
    );
    assert_eq!(restart.mapped_history(), &[11, 9, 8]);
    assert_eq!(image(&restart)?, prompt_image);
    let mut bytes = std::fs::read(&path)?;
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(&path, bytes)?;
    assert_eq!(disk::resume(&mut restart, &path, &input, key)?, None);
    assert_eq!(image(&restart)?, prompt_image);
    Ok(())
}

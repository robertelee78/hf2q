use super::*;
use crate::core::split_artifact::resolve_split_bundle;
use crate::inference::models::deepseek4::cache::flash1017::prefix::Execution;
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
            graft_sha256: None,
            model_sha256: hex::decode(&text.identity_sha256)?
                .try_into()
                .expect("SHA-256"),
            engram_sha256: hex::decode(&text.shards[table.shard_index].sha256)?
                .try_into()
                .expect("SHA-256"),
            replay: ReplayPolicy::Exact,
            attention: AttentionPrecision::Bf16,
            flash_attention: flash,
            stored_dense: false,
            output_head: OutputHead::AsLoaded,
            draft: DraftPolicy::Disabled,
        };
        let mut model = Flash1017::load(
            gguf,
            GpuContext::new()?,
            identity,
            tokens.len(),
            tokens.len(),
            Default::default(),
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

#[test]
#[ignore = "requires C9a lossless text and exclusive M5 Ultra"]
fn served_wide_lead_matches_clear_and_refill() -> Result<()> {
    check_wide_lead(false)
}

#[test]
#[ignore = "requires C9a lossless text, DSpark and exclusive M5 Ultra"]
fn served_wide_lead_matches_dspark_clear_and_refill() -> Result<()> {
    check_wide_lead(true)
}

fn check_wide_lead(with_draft: bool) -> Result<()> {
    use super::super::engram::reader::EngramReadError;
    use crate::core::split_artifact::SplitCompanionRole;
    use sha2::{Digest, Sha256};
    let path = std::env::var_os("MODEL").context("set MODEL")?;
    let bundle = resolve_split_bundle(Path::new(&path))?.context("missing C9a publication")?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let text = &bundle.manifest().text;
    let gguf = GgufFile::open(bundle.first_shard_path())?;
    let table = gguf
        .tensor_info(ENGRAM_TABLE_NAME)
        .context("missing Engram")?;
    let identity = CacheIdentity {
        glp_sha256: None,
        graft_sha256: None,
        model_sha256: hex::decode(&text.identity_sha256)?
            .try_into()
            .expect("SHA-256"),
        engram_sha256: hex::decode(&text.shards[table.shard_index].sha256)?
            .try_into()
            .expect("SHA-256"),
        replay: ReplayPolicy::CedLastWindow,
        attention: AttentionPrecision::F16,
        flash_attention: true,
        stored_dense: false,
        output_head: OutputHead::Q8Group64,
        draft: DraftPolicy::Disabled,
    };
    let (mut model, draft) = if with_draft {
        let info = bundle
            .manifest()
            .companions
            .iter()
            .find(|c| c.role == SplitCompanionRole::DsparkDrafter)
            .context("missing C9a DSpark")?;
        let companion = GgufFile::open(&bundle.generation_dir().join(&info.file.name))?;
        let identity = CacheIdentity {
            draft: DraftPolicy::Dspark {
                artifact_sha256: hex::decode(&info.file.sha256)?.try_into().expect("SHA-256"),
                exact_rows: false,
                adaptive: true,
                depth: 5,
            },
            ..identity
        };
        let (model, draft) = Flash1017::load_dspark(
            gguf,
            &companion,
            GpuContext::new()?,
            identity,
            16384,
            8192,
            Default::default(),
        )?;
        (model, Some(draft))
    } else {
        (
            Flash1017::load(gguf, GpuContext::new()?, identity, 16384, 8192, Default::default())?,
            None,
        )
    };
    let empty = model.cache().snapshot()?;
    // Exercise a shrinking wide Replay with draft taps as well as the
    // minimum legal final span without a draft.
    let replay = if with_draft { 2560 } else { ced::MIN_SPAN };
    let prompt: Vec<u32> = (1000..1000 + 4096 + 8192 + replay as u32).collect();
    let run = |model: &mut Flash1017, wide: bool| -> Result<_> {
        let mut scratch = PromptScratch {
            disable_wide_lead: !wide,
            ..Default::default()
        };
        let mut digest = Sha256::new();
        let mut bytes = [0; 2];
        let mut rest = prompt.as_slice();
        for (i, n) in [4096, 8192].into_iter().enumerate() {
            let (chunk, suffix) = rest.split_at(n);
            rest = suffix;
            scratch.scheduled_rows = n;
            scratch.next = &rest[..rest.len().min(8192)];
            let out = model.prompt_chunk(chunk, &[], rest.len(), draft.as_ref(), &mut scratch)?;
            assert!(scratch.primed && out.is_none());
            assert_eq!(scratch.wide_lead, wide && i == 0);
            model.cache().write_image(&mut digest)?;
            bytes[i] = scratch.pool.free_bytes();
        }
        scratch.scheduled_rows = rest.len();
        if with_draft && !wide {
            scratch.pool.clear();
        }
        let logits = model
            .prompt_chunk(rest, &[], 0, draft.as_ref(), &mut scratch)?
            .context("missing replay logits")?;
        assert!(scratch.pool.free_bytes() <= bytes[1]);
        model.cache().write_image(&mut digest)?;
        let values = logits.as_logical_slice::<f32>()?;
        ensure!(values.iter().all(|x| x.is_finite()));
        digest.update(bytemuck::cast_slice(values));
        if let Some(draft) = &draft {
            let (ids, confidence, _) = draft.predict(model, 1002, None)?;
            let ids = ids.as_logical_slice::<i32>()?;
            let confidence = confidence.as_logical_slice::<f32>()?;
            assert_eq!(ids.len(), 6);
            assert_eq!(ids[0], 1002);
            assert_eq!(confidence.len(), 5);
            assert!(confidence.iter().all(|x| x.is_finite()));
            digest.update(bytemuck::cast_slice(ids));
            digest.update(bytemuck::cast_slice(confidence));
        }
        Ok((digest.finalize(), bytes))
    };
    let (expected, control) = run(&mut model, false)?;
    model.cache().restore(&empty)?;
    model.reader.fail_next_read();
    let err = run(&mut model, true)
        .err()
        .context("failed read accepted")?;
    assert!(matches!(
        err.downcast_ref::<EngramReadError>(),
        Some(EngramReadError::Native(mlx_native::MlxError::IoError(_)))
    ));
    assert!(model.cache().snapshot().is_err());
    model.cache().restore(&empty)?;
    let (actual, reserved) = run(&mut model, true)?;
    assert_eq!(actual, expected);
    assert!(control[0] < reserved[0] && reserved[0] <= control[1]);
    assert_eq!(reserved[1], control[1]);

    // Real tool continuations have no primed gather. Compare both Last and
    // CED Replay to the ordinary single-upload path from the same checkpoint.
    let anchor = model.cache().snapshot()?;
    let suffix = |model: &mut Flash1017, staged: bool| -> Result<_> {
        let mut digest = Sha256::new();
        let mut scratch = PromptScratch::default();
        // Compare compact and widened attention, including both sides of
        // the short vector tail boundary (256 + 17 and 256 + 18).
        for rows in [31, 32, 160, 273, 274, 528, 1] {
            let prior = LEAD_SUBMITTED.get();
            scratch.scheduled_rows = rows;
            DISABLE_LEAD.set(!staged);
            attention::WIDEN_SUFFIX.set(!staged);
            let result = model.prompt_chunk(&prompt[..rows], &[], 0, draft.as_ref(), &mut scratch);
            attention::WIDEN_SUFFIX.set(false);
            DISABLE_LEAD.set(false);
            let logits = result?.context("missing continuation logits")?;
            assert_eq!(LEAD_SUBMITTED.get() - prior, usize::from(staged && rows >= 32));
            let values = logits.as_logical_slice::<f32>()?;
            ensure!(values.iter().all(|x| x.is_finite()));
            digest.update(bytemuck::cast_slice(values));
            model.cache().write_image(&mut digest)?;
            if let Some(draft) = &draft {
                let (ids, confidence, _) = draft.predict(model, 1002, None)?;
                digest.update(bytemuck::cast_slice(ids.as_logical_slice::<i32>()?));
                digest.update(bytemuck::cast_slice(confidence.as_logical_slice::<f32>()?));
            }
        }
        Ok(digest.finalize())
    };
    let ordinary = suffix(&mut model, false)?;
    model.cache().restore(&anchor)?;
    model.reader.fail_next_read();
    let prior = LEAD_SUBMITTED.get();
    let mut scratch = PromptScratch::default();
    scratch.scheduled_rows = 160;
    let err = model
        .prompt_chunk(&prompt[..160], &[], 0, draft.as_ref(), &mut scratch)
        .err()
        .context("staged suffix accepted a failed read")?;
    assert!(matches!(
        err.downcast_ref::<EngramReadError>(),
        Some(EngramReadError::Native(mlx_native::MlxError::IoError(_)))
    ));
    assert_eq!(LEAD_SUBMITTED.get() - prior, 1);
    assert!(model.cache().snapshot().is_err());
    model.cache().restore(&anchor)?;
    assert_eq!(suffix(&mut model, true)?, ordinary);
    Ok(())
}
#[test]
#[ignore = "requires C9a lossless text and exclusive Metal"]
fn served_singleton_recovers_after_reader_failure() -> Result<()> {
    use super::super::cache::flash1017::prefix::PrefixSession;
    use super::super::engram::reader::EngramReadError;
    use crate::core::deepseek_v41_encoding::{EncodeOptions, ThinkingMode};
    use sha2::{Digest, Sha256};

    let path = std::env::var_os("MODEL").context("set MODEL")?;
    let bundle = resolve_split_bundle(Path::new(&path))?.context("missing C9a publication")?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut session, _) = PrefixSession::load(
        GgufFile::open(bundle.first_shard_path())?,
        GpuContext::new()?,
        8192,
        2048,
        Execution::Served,
        Some(bundle.manifest().text.identity_sha256.as_str()),
        Default::default(),
        None,
    )?;
    // Advance beyond the window: a failed append overwrites a live ring row.
    let prompt: Vec<u32> = (1000..1257).collect();
    session.prefill(&prompt, &EncodeOptions::new(ThinkingMode::Chat), None)?;
    let model = session.decode_model()?;
    let anchor = model.cache().snapshot()?;
    let mut before = Sha256::new();
    model.cache().write_image(&mut before)?;
    let expected = model.forward(&[1257])?;
    let mut expected_cache = Sha256::new();
    model.cache().write_image(&mut expected_cache)?;
    model.cache().restore(&anchor)?;
    let mut scratch = PromptScratch::default();
    model.forward_vision(&[3000], &[], &mut scratch)?;
    model.cache().restore(&anchor)?;
    let poison = |scratch: &mut PromptScratch<'_>| -> Result<()> {
        let arena = scratch.embedding.as_mut().context("missing decode embedding")?;
        arena.ids.as_mut_slice::<u32>()?.fill(u32::MAX);
        arena.gathered.as_mut_slice::<f32>()?.fill(f32::NAN);
        arena.state.as_mut_slice::<f32>()?.fill(f32::NAN);
        Ok(())
    };
    poison(&mut scratch)?;
    model.reader.fail_next_read();
    let error = model
        .forward_vision(&[2999], &[], &mut scratch)
        .err()
        .context("accepted a failed read")?;
    assert!(matches!(
        error.downcast_ref::<EngramReadError>(),
        Some(EngramReadError::Native(mlx_native::MlxError::IoError(_)))
    ));
    assert_eq!(model.cache().position(), prompt.len());
    assert!(model.cache().snapshot().is_err());
    model.cache().restore(&anchor)?;
    let mut recovered = Sha256::new();
    model.cache().write_image(&mut recovered)?;
    let before = before.finalize();
    assert_eq!(before, recovered.finalize());

    // Verification launches the readers before layer zero, but joins them
    // only after submission. All six overwritten rows must be recoverable.
    LEAD_SUBMITTED.set(0);
    model.reader.fail_next_read();
    let error = model
        .verify_block(&[2999, 3000, 3001, 3002, 3003, 3004], false, None)
        .err()
        .context("accepted a failed verification read")?;
    assert!(matches!(
        error.downcast_ref::<EngramReadError>(),
        Some(EngramReadError::Native(mlx_native::MlxError::IoError(_)))
    ));
    assert_eq!(LEAD_SUBMITTED.get(), 1);
    assert_eq!(model.cache().position(), prompt.len());
    assert!(model.cache().snapshot().is_err());
    model.cache().restore(&anchor)?;
    let mut recovered = Sha256::new();
    model.cache().write_image(&mut recovered)?;
    assert_eq!(before, recovered.finalize());
    poison(&mut scratch)?;
    let retry = model.forward_vision(&[1257], &[], &mut scratch)?;
    let mut retry_cache = Sha256::new();
    model.cache().write_image(&mut retry_cache)?;
    assert_eq!(expected_cache.finalize(), retry_cache.finalize());
    let logits = expected.as_logical_slice::<f32>()?;
    assert!(logits.iter().all(|x| x.is_finite()));
    assert!(logits
        .iter()
        .map(|x| x.to_bits())
        .eq(retry.as_logical_slice::<f32>()?.iter().map(|x| x.to_bits())));
    Ok(())
}

#[test]
#[ignore = "requires C9a lossless text and exclusive Metal"]
fn served_prompt_drains_layer_zero_on_read_error() -> Result<()> {
    use super::super::cache::flash1017::prefix::PrefixSession;
    use super::super::engram::reader::EngramReadError;
    use crate::core::deepseek_v41_encoding::{EncodeOptions, ThinkingMode};
    use sha2::{Digest, Sha256};

    let path = std::env::var_os("MODEL").context("set MODEL")?;
    let bundle = resolve_split_bundle(Path::new(&path))?.context("missing C9a publication")?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let (mut session, _) = PrefixSession::load(
        GgufFile::open(bundle.first_shard_path())?,
        GpuContext::new()?,
        8192,
        8192,
        Execution::Served,
        Some(bundle.manifest().text.identity_sha256.as_str()),
        Default::default(),
        None,
    )?;
    // Advance beyond the window: a failed append overwrites a live ring row.
    let prompt: Vec<u32> = (1000..1257).collect();
    session.prefill(&prompt, &EncodeOptions::new(ThinkingMode::Chat), None)?;
    let model = session.decode_model()?;
    let anchor = model.cache().snapshot()?;
    let mut before = Sha256::new();
    model.cache().write_image(&mut before)?;
    let before = before.finalize();
    let prompt: Vec<u32> = (1257..5353).collect();
    // Exactly one CED span must remain for the lead to prime the next
    // chunk. A shorter suffix forces immediate replay.
    let suffix: Vec<u32> = (5353..5737).collect();
    let run = |model: &mut Flash1017, ahead: bool| -> Result<_> {
        let mut scratch = PromptScratch::default();
        scratch.scheduled_rows = prompt.len();
        if ahead {
            scratch.next = &suffix;
        }
        let output = model.prompt_chunk(
            &prompt,
            &[],
            if ahead { suffix.len() } else { 0 },
            None,
            &mut scratch,
        )?;
        let logits = if ahead {
            ensure!(scratch.primed && output.is_none());
            scratch.scheduled_rows = suffix.len();
            model.prompt_chunk(&suffix, &[], 0, None, &mut scratch)?
        } else {
            output
        }
        .context("missing replay logits")?;
        let mut digest = Sha256::new();
        model.cache().write_image(&mut digest)?;
        for &f in logits.as_logical_slice::<f32>()? {
            ensure!(f.is_finite());
            digest.update(f.to_le_bytes());
        }
        Ok(digest.finalize())
    };
    for ahead in [false, true] {
        model.cache().restore(&anchor)?;
        DISABLE_LEAD.set(true);
        LEAD_SUBMITTED.set(0);
        let expected = run(model, ahead)?;
        assert_eq!(LEAD_SUBMITTED.get(), 0);
        model.cache().restore(&anchor)?;
        DISABLE_LEAD.set(false);
        model.reader.fail_next_read();
        let e = run(model, ahead).err().context("failed read accepted")?;
        assert!(matches!(
            e.downcast_ref::<EngramReadError>(),
            Some(EngramReadError::Native(mlx_native::MlxError::IoError(_)))
        ));
        assert_eq!(LEAD_SUBMITTED.get(), 1);
        assert_eq!(model.cache().position(), 257);
        assert!(model.cache().snapshot().is_err());
        model.cache().restore(&anchor)?;
        let mut restored = Sha256::new();
        model.cache().write_image(&mut restored)?;
        assert_eq!(restored.finalize(), before);
        let actual = run(model, ahead)?;
        assert_eq!(actual, expected);
        assert_eq!(LEAD_SUBMITTED.get(), 2);
    }
    // Compare the materialized F32 path and direct BF16 gather through two
    // equal-width Encodes and Replay. Reused scratch starts fully poisoned.
    if model.ctx.device().name() == "Apple M5 Ultra" {
        let mut compare = |direct: bool| -> Result<_> {
            model.cache().restore(&anchor)?;
            DISABLE_DIRECT_GATHER.set(!direct);
            let ids: Vec<u32> = (1257..7401).collect();
            let mut scratch = PromptScratch::default();
            let mut digest = Sha256::new();
            for (i, chunk) in ids.chunks_exact(2048).enumerate() {
                let rest = &ids[(i + 1) * 2048..];
                scratch.scheduled_rows = chunk.len();
                scratch.next = &rest[..rest.len().min(2048)];
                let out = model.prompt_chunk(chunk, &[], rest.len(), None, &mut scratch)?;
                assert_eq!(scratch.compact_ids.is_some(), direct);
                model.cache().write_image(&mut digest)?;
                if rest.is_empty() {
                    let out = out.context("missing Replay logits")?;
                    let values = out.as_logical_slice::<f32>()?;
                    assert!(values.iter().all(|v| v.is_finite()));
                    digest.update(bytemuck::cast_slice(values));
                } else {
                    assert!(scratch.primed && out.is_none());
                    if let Some(ids) = &mut scratch.compact_ids {
                        ids.as_mut_slice::<u32>()?.fill(u32::MAX);
                    }
                    let state = scratch
                        .compact_state
                        .as_mut()
                        .context("missing compact state")?;
                    state.as_mut_slice::<u16>()?.fill(0x7fc0);
                }
            }
            Ok(digest.finalize())
        };
        assert_eq!(compare(false)?, compare(true)?);
    }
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
        text.identity_sha256 == crate::inference::glp::flash1017::AUDITED_TEXT
            && companion.file.sha256
                == "ae6dbbff6df18ceebb67d8cdabc64fe47fc3774ea66e5a6327f2cd884cdbe019",
        "not the audited Flash-1214 C9a pair"
    );
    let gguf = GgufFile::open(bundle.first_shard_path())?;
    let table = gguf
        .tensor_info(ENGRAM_TABLE_NAME)
        .context("missing Engram")?;
    let identity = CacheIdentity {
        glp_sha256: None,
        graft_sha256: None,
        model_sha256: hex::decode(&text.identity_sha256)?
            .try_into()
            .expect("SHA-256"),
        engram_sha256: hex::decode(&text.shards[table.shard_index].sha256)?
            .try_into()
            .expect("SHA-256"),
        replay: ReplayPolicy::Exact,
        attention: AttentionPrecision::Bf16,
        flash_attention: false,
        stored_dense: false,
        output_head: OutputHead::AsLoaded,
        // The observer runs the draft separately, not as a target-cache participant.
        draft: DraftPolicy::Disabled,
    };
    let tokens = [0, 128799, 3476, 477, 277, 5801, 734, 26084];
    fs::create_dir(&root)?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let companion = GgufFile::open(&bundle.generation_dir().join(&companion.file.name))?;
    let (mut model, mut draft) =
        Flash1017::load_dspark(gguf, &companion, GpuContext::new()?, identity, 16, 8, Default::default())?;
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

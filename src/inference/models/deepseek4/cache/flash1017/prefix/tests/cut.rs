//! A recovery delta is valid only if it reconstructs the encoder state that
//! an uninterrupted CED prefill would have left immediately before replay.
use super::*;
use crate::core::split_artifact::{resolve_split_bundle, SplitCompanionRole};
use sha2::Sha256;

// BF16 reductions may change with dispatch width (as for retain_verified).
// Run the original width without a checkpoint, then rebuild *every* visible
// encoder slot from the full chronological tensors, not from the ring delta.
fn oracle(model: &mut Flash1017, ids: &[u32], cut: usize) -> Result<()> {
    use super::super::super::storage::Section;
    let views = model.encoder_trace(ids)?;
    let cache = model.cache();
    cache.storage.sections_mut(cut, false, |kind, dst| {
        let (src, count): (&[u8], usize) = match kind {
            Section::Window(layer) => {
                let Some(window) = views.get(&format!("blk.{layer}.window.reconstructed")) else {
                    assert!(dst.iter().all(|&b| b == 0));
                    return Ok(());
                };
                (bytemuck::cast_slice(window.as_logical_slice::<u16>()?), 128)
            }
            Section::PendingKv(layer) | Section::PendingScore(layer) => {
                let plane = if matches!(kind, Section::PendingKv(_)) {
                    "kv"
                } else {
                    "gate"
                };
                let pair = &views[&format!("blk.{layer}.pair_{plane}")];
                (bytemuck::cast_slice(pair.as_logical_slice::<f32>()?), 2)
            }
            Section::DraftWindow(_) => {
                assert!(dst.iter().all(|&b| b == 0));
                return Ok(());
            }
            Section::Compressed(_) | Section::Index(_) => unreachable!(),
        };
        let stride = dst.len() / count;
        assert_eq!(src.len(), ids.len() * stride);
        for (i, row) in src.chunks_exact(stride).take(cut).enumerate() {
            let off = i % count * stride;
            dst[off..off + stride].copy_from_slice(row);
        }
        Ok(())
    })?;
    let mut anchor = cache.snapshot()?;
    anchor.position = cut;
    cache.restore(&anchor)
}

fn state(model: &mut Flash1017) -> Result<Vec<u8>> {
    let cache = model.cache();
    let mut bytes = Vec::new();
    cache.storage.sections(cache.position(), true, |_, data| {
        bytes.extend_from_slice(data);
        Ok(())
    })?;
    Ok(bytes)
}

fn digest(model: &mut Flash1017, draft: &Draft, logits: MlxBuffer) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    model.cache().write_image(&mut hash)?;
    let proposal = draft.check_proposal_scratch(model)?;
    hash.update(bytemuck::cast_slice::<i32, u8>(
        proposal.ids.as_logical_slice()?,
    ));
    for buf in [logits, proposal.logits, proposal.confidence] {
        let values = buf.as_logical_slice::<f32>()?;
        assert!(values.iter().all(|x| x.is_finite()));
        hash.update(bytemuck::cast_slice::<f32, u8>(values));
    }
    Ok(hash.finalize().into())
}

#[test]
#[ignore = "requires lossless Flash-1017 MODEL with DSpark and exclusive Metal"]
fn served_encoder_cut() -> Result<()> {
    let path = std::env::var_os("MODEL").context("set MODEL")?;
    let bundle = resolve_split_bundle(Path::new(&path))?.context("missing Flash-1017")?;
    let meta = bundle.manifest();
    let side = meta
        .companions
        .iter()
        .find(|c| c.role == SplitCompanionRole::DsparkDrafter)
        .context("missing DSpark")?;
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let companion = GgufFile::open(&bundle.generation_dir().join(&side.file.name))?;
    let (mut session, draft) = PrefixSession::load(
        GgufFile::open(bundle.first_shard_path())?,
        GpuContext::new()?,
        8192,
        2048,
        Execution::Served,
        Default::default(),
        Some((&companion, &side.file.sha256)),
    )?;
    let draft = draft.context("missing bound draft")?;
    let opts = EncodeOptions::new(ThinkingMode::Chat);
    let prefill = |s: &mut PrefixSession, ids: &[u32]| {
        s.prefill_with(ids, &opts, None, &Default::default(), |model, chunk, left, scratch| {
            model.prompt_chunk(chunk, &[], left, Some(&draft), scratch)
        })
    };
    // Distinct text at equal widths, then shrink and grow again for replay.
    // The cache, target and next draft must match independent submissions.
    let mut repeated = |reuse: bool, rows: usize| -> Result<[u8; 32]> {
        session.reset()?;
        let model = &mut session.model;
        let mut scratch = PromptScratch::default();
        let mut left = 3 * rows + 384 + 1;
        for (width, id) in [(rows, 3476), (rows, 477), (384, 734), (rows, 5801)] {
            if !reuse {
                scratch = PromptScratch::default();
            }
            left -= width;
            let _ = model.prompt_chunk(&vec![id; width], &[], left, Some(&draft), &mut scratch)?;
        }
        let last = model
            .prompt_chunk(&[128822], &[], 0, Some(&draft), &mut scratch)?
            .context("missing final logits")?;
        digest(model, &draft, last)
    };
    for rows in [512, 2048] {
        assert_eq!(repeated(false, rows)?, repeated(true, rows)?, "rows {rows}");
    }

    // Different pool parities, ring wrap, all header cuts, and the minimum
    // replay. The extra one in each request is the fresh final ID.
    // At 2048 rows, cancel and retry a compact Replay that widens its
    // last 128 rows for DSpark. At 2432, cancel after a wide Encode
    // with a pending 384-row successor.
    for (cut, distance, rows, budget) in [
        // Last, not Replay: minimum capture width and the B6 near-1M tail.
        (130, 1, 513, 1024),
        (254, 1, 513, 1024),
        (511, 2, 513, 1024),
        (512, 1, 128, 1024),
        (639, 3, 384, 1024),
        (509, 2, 1408, 1024),
        (512, 1, 2048, 2048),
        (512, 1, 2432, 2048),
    ] {
        session.reset()?;
        session.max_rows = budget;
        let mut base = vec![0, 128799];
        base.extend(
            [3476, 477, 277, 5801, 734, 26084]
                .into_iter()
                .cycle()
                .take(cut - 2),
        );
        let mut old = base.clone();
        old.extend_from_slice(&[14, 128804, 128822, 128821][..=distance]);
        let mut edited = base;
        edited.extend(
            [989, 20811, 28, 73615, 20255]
                .into_iter()
                .cycle()
                .take(rows),
        );
        edited.push(128822);
        eprintln!("encoder recovery: cut {cut}, distance {distance}, replay {rows}");
        let first = prefill(&mut session, &old)?;
        assert_eq!(first.cached_tokens, 0);
        let original = digest(&mut session.model, &draft, first.logits)?;
        let retry = prefill(&mut session, &old)?;
        assert_eq!(retry.cached_tokens, old.len() - 1);
        assert_eq!(digest(&mut session.model, &draft, retry.logits)?, original);
        let mut restored = Vec::new();
        let failed =
            session.prefill_with(&edited, &opts, None, &Default::default(), |model, chunk, left, scratch| {
                assert_eq!(model.cache().position(), cut);
                assert_eq!(model.cache().progress().decoder, 0);
                restored = state(model)?;
                model.prompt_chunk(chunk, &[], left, Some(&draft), scratch)?;
                anyhow::bail!("cancel after overwrite")
            });
        assert_eq!(failed.err().unwrap().to_string(), "cancel after overwrite");
        let suspended = session.kept.slots[0].turn.as_ref().unwrap();
        let cache = session.model.cache();
        let key = Key::new(cache, &opts, &Default::default());
        assert_eq!(suspended.prompt.position, cut);
        assert!(suspended.probe(cache, &edited[..cut + 128], &key).is_none());
        assert!(suspended.probe(cache, &old, &key).is_none());
        let resumed = prefill(&mut session, &edited)?;
        assert_eq!(resumed.cached_tokens, cut);
        let rebuilt = digest(&mut session.model, &draft, resumed.logits)?;

        session.reset()?;
        let model = &mut session.model;
        let mut scratch = PromptScratch::default();
        if cut == 512 {
            // This aligned case also admits an independent shorter dispatch.
            assert!(model
                .prompt_chunk(&edited[..cut], &[], 384, Some(&draft), &mut scratch)?
                .is_none());
        } else {
            oracle(model, &old[..old.len() - 1], cut)?;
        }
        assert!(restored == state(model)?, "encoder state at cut {cut}");
        let mut run =
            |ids: &[u32], left| model.prompt_chunk(ids, &[], left, Some(&draft), &mut scratch);
        let mut left = rows;
        for chunk in edited[cut..cut + rows].chunks(budget) {
            left -= chunk.len();
            let _ = run(chunk, left)?;
        }
        let last = run(&edited[cut + rows..], 0)?.unwrap();
        assert_eq!(
            rebuilt,
            digest(model, &draft, last)?,
            "cut {cut} rows {rows}"
        );
    }
    Ok(())
}

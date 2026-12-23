//! F4: an anchor authenticates real history, never a substitute donor.
use super::*;
use crate::core::split_artifact::resolve_split_bundle;
use crate::inference::models::deepseek4::flash1017::graft::Bank;
use sha2::Sha256;
use std::path::PathBuf;

fn witness(session: &mut PrefixSession, result: Prefill, ids: &[u32]) -> Result<[u8; 32]> {
    let logits = result.logits.as_logical_slice::<f32>()?;
    assert!(logits.len() > 100_000 && logits.iter().all(|v| v.is_finite()));
    let cache = session.model.cache();
    assert_eq!(cache.committed_tokens(), ids);
    let mut hash = Sha256::new();
    hash.update(bytemuck::cast_slice(logits));
    cache.write_image(&mut hash)?;
    Ok(hash.finalize().into())
}

#[test]
#[ignore = "exclusive M5 Ultra, MODEL=C9a Flash-1214 and KV_GRAFT=trained F3 donor"]
fn trained_graft_prompt_recovery_and_restart() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let descriptor = PathBuf::from(std::env::var_os("MODEL").context("set MODEL")?);
    let donor = PathBuf::from(std::env::var_os("KV_GRAFT").context("set KV_GRAFT")?);
    let bundle = resolve_split_bundle(&descriptor)?.context("missing C9a publication")?;
    let text = &bundle.manifest().text.identity_sha256;
    assert_eq!(
        text,
        "5371cf1051b889895dcae2ef1abea55d74336289daee7ac4daf7b90dfb574dbd"
    );
    let load = |enabled: bool| -> Result<PrefixSession> {
        let graft = if enabled {
            let bank = Bank::read(&donor, 4096)?;
            assert_eq!(
                hex::encode(bank.digest()),
                "ca4c93e9d502017b5b86abe5f7081229d99537afbe86bda2f145a7da95a62b5f"
            );
            Some(bank)
        } else {
            None
        };
        let (session, _) = PrefixSession::load(
            GgufFile::open(bundle.first_shard_path())?,
            GpuContext::new()?,
            4096,
            2048,
            Execution::Served,
            Some(text.as_str()),
            Modifiers { graft, ..Default::default() },
            None,
        )?;
        Ok(session)
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("prompt.anchor");
    let options = EncodeOptions::new(ThinkingMode::Chat);
    // Odd prompt length leaves an incomplete ratio-two compression group.
    let ids: Vec<u32> = (1000..1709).collect();
    let first = &ids[..513];
    let mut original = load(true)?;
    let cold = original.prefill(first, &options, None)?;
    assert_eq!((cold.source, cold.cached_tokens), (PrefixSource::Cold, 0));
    let _ = witness(&mut original, cold, first)?;
    original.commit_token(7, &mut Default::default())?;
    original.persist(&path)?;
    let mut advanced = false;
    let cancelled =
        original.prefill_with(&ids, &options, None, None, |model, chunk, left, scratch| {
            ensure!(!advanced, "cancelled after suffix");
            advanced = true;
            model.prompt_chunk(chunk, &[], left, None, scratch)
        });
    assert_eq!(
        cancelled.err().unwrap().to_string(),
        "cancelled after suffix"
    );
    assert!(original.persist(&path).is_err());
    assert!(original.commit_token(9, &mut Default::default()).is_err());
    let memory = original.prefill(&ids, &options, None)?;
    assert_eq!(
        (memory.source, memory.cached_tokens),
        (PrefixSource::Prompt, first.len())
    );
    let expected = witness(&mut original, memory, &ids)?;
    drop(original);

    let mut restarted = load(true)?;
    let disk = restarted.prefill(&ids, &options, Some(&path))?;
    assert_eq!(
        (disk.source, disk.cached_tokens),
        (PrefixSource::Disk, first.len())
    );
    assert_eq!(witness(&mut restarted, disk, &ids)?, expected);
    eprintln!(
        "grafted prompt and disk, logits + cache {}",
        hex::encode(expected)
    );
    drop(restarted);

    let mut plain = load(false)?;
    let miss = plain.prefill(&ids, &options, Some(&path))?;
    assert_eq!((miss.source, miss.cached_tokens), (PrefixSource::Cold, 0));
    let control = witness(&mut plain, miss, &ids)?;
    plain.reset()?;
    let clean = plain.prefill(&ids, &options, None)?;
    assert_eq!(witness(&mut plain, clean, &ids)?, control);
    Ok(())
}

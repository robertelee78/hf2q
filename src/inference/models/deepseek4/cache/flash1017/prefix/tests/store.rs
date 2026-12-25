use super::cohort::Cohort;
use super::*;
use crate::core::split_artifact::resolve_split_bundle;
use std::path::PathBuf;

#[test]
fn private_store_rejects_shared_paths_and_concurrent_writers() -> Result<()> {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let dir = tempfile::tempdir()?;
    let lease = disk::Store::open(dir.path(), 0)?;
    assert!(disk::Store::open(dir.path(), 0).is_err());
    drop(lease);
    let root = dir.path().join("flash41");
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755))?;
    assert!(disk::Store::open(dir.path(), 0).is_err());
    let second = tempfile::tempdir()?;
    symlink(&root, second.path().join("flash41"))?;
    assert!(disk::Store::open(second.path(), 0).is_err());
    Ok(())
}

#[test]
fn prompt_store_evicts_only_owned_images_and_rejects_wrong_geometry() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let dir = tempfile::tempdir()?;
    let gguf = table(&dir.path().join("model.gguf"), GgmlType::F16)?;
    let identity = disk::identity(&gguf, Execution::Diagnostic { flash: false })?;
    let device = MlxDevice::new()?;
    let cfg = Arc::new(test_config());
    let allocate = || Cache::allocate(&device, cfg.clone(), 32, identity);
    let options = EncodeOptions::new(ThinkingMode::Chat);
    let mut cache = allocate()?;
    let key = Key::new(&cache, &options, &Default::default());
    let schedule = disk::Schedule::Inflight { rows: 8, slots: 4 };
    let ids = [7, 17, 19, 3, 21, 23, 8, 9, 11, 29, 2];
    let mut turn = None;
    append(&mut cache, &ids[..5])?;
    Turn::publish(&mut turn, &mut cache, key.clone(), None)?;
    let mut store = disk::Store::open(dir.path(), 0)?;
    let root = dir.path().join("flash41");
    let unrelated = root.join("unrelated.d41");
    std::fs::write(&unrelated, b"keep")?;
    store.save(&cache, turn.as_ref().unwrap(), schedule)?;
    append(&mut cache, &ids[5..9])?;
    Turn::publish(&mut turn, &mut cache, key.clone(), None)?;
    store.save(&cache, turn.as_ref().unwrap(), schedule)?;
    let mut target = allocate()?;
    assert_eq!(store.resume(&mut target, &ids[..8], &key, schedule, 0)?, None);
    assert_eq!(store.resume(&mut target, &ids[..9], &key, schedule, 0)?, None);
    let mut wrong = ids;
    wrong[3] ^= 1;
    assert_eq!(store.resume(&mut target, &wrong, &key, schedule, 0)?, None);
    for foreign in [
        disk::Schedule::Inflight { rows: 8, slots: 2 },
        disk::Schedule::Inflight { rows: 16, slots: 4 },
    ] {
        assert_eq!(store.resume(&mut target, &ids, &key, foreign, 0)?, None);
    }
    assert_eq!(target.position(), 0);
    drop(store);
    let mut store = disk::Store::open(dir.path(), 0)?;
    assert_eq!(
        store.resume(&mut target, &ids, &key, schedule, 0)?,
        Some(PrefixSource::Disk)
    );
    assert_eq!(image(&target)?, image(&cache)?);
    let files = || {
        std::fs::read_dir(&root)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p != &unrelated)
            .collect::<Vec<_>>()
    };
    let before = files();
    assert_eq!(before.len(), 1);
    let bytes = std::fs::metadata(&before[0])?.len();
    turn.as_mut().unwrap().restore_only = true;
    assert!(store
        .save(&cache, turn.as_ref().unwrap(), schedule)
        .is_err());
    turn.as_mut().unwrap().restore_only = false;
    drop(store);
    let mut store = disk::Store::open(dir.path(), bytes)?;
    append(&mut cache, &ids[9..])?;
    Turn::publish(&mut turn, &mut cache, key.clone(), None)?;
    assert!(store
        .save(&cache, turn.as_ref().unwrap(), schedule)
        .is_err());
    assert_eq!(files(), before);
    cache.reset_text_slot()?;
    append(&mut cache, &wrong[..9])?;
    Turn::publish(&mut turn, &mut cache, key.clone(), None)?;
    std::fs::OpenOptions::new()
        .write(true)
        .open(&before[0])?
        .set_modified(std::time::UNIX_EPOCH)?;
    drop(store);
    let mut store = disk::Store::open(dir.path(), bytes)?;
    store.save(&cache, turn.as_ref().unwrap(), schedule)?;
    assert!(!before[0].exists());
    assert_eq!(store.resume(&mut target, &ids, &key, schedule, 0)?, None);
    assert_eq!(
        store.resume(&mut target, &wrong, &key, schedule, 0)?,
        Some(PrefixSource::Disk)
    );
    assert_eq!(std::fs::read(unrelated)?, b"keep");
    Ok(())
}

#[test]
fn restart_keeps_identical_glp_and_rejects_changed_policy_with_a_graft() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let dir = tempfile::tempdir()?;
    let gguf = table(&dir.path().join("model.gguf"), GgmlType::F16)?;
    let mut identity = disk::identity(&gguf, Execution::Diagnostic { flash: false })?;
    // Policy admission separately proves raw bytes/dose/layers change this
    // key. Exercise the actual persisted-state consumer with distinct keys.
    identity.glp_sha256 = Some([11; 32]);
    identity.graft_sha256 = Some([7; 32]);
    let device = MlxDevice::new()?;
    let cfg = Arc::new(test_config());
    let options = EncodeOptions::new(ThinkingMode::Chat);
    let schedule = disk::Schedule::Inflight { rows: 8, slots: 4 };
    let ids = [7, 17, 19, 3, 21, 23, 8, 9, 11, 29, 2];
    let mut cache = Cache::allocate(&device, cfg.clone(), 32, identity)?;
    let key = Key::new(&cache, &options, &Default::default());
    append(&mut cache, &ids[..9])?;
    let mut turn = None;
    Turn::publish(&mut turn, &mut cache, key.clone(), None)?;
    let mut store = disk::Store::open(dir.path(), 0)?;
    store.save(&cache, turn.as_ref().unwrap(), schedule)?;
    drop(store);
    let store = disk::Store::open(dir.path(), 0)?;
    for policy in [None, Some([12; 32])] {
        let mut foreign = identity;
        foreign.glp_sha256 = policy;
        let mut target = Cache::allocate(&device, cfg.clone(), 32, foreign)?;
        let key = Key::new(&target, &options, &Default::default());
        assert_eq!(store.resume(&mut target, &ids, &key, schedule, 0)?, None);
        assert_eq!(target.position(), 0);
    }
    let mut target = Cache::allocate(&device, cfg, 32, identity)?;
    let key = Key::new(&target, &options, &Default::default());
    assert_eq!(store.resume(&mut target, &ids, &key, schedule, 0)?, Some(PrefixSource::Disk));
    assert_eq!(image(&target)?, image(&cache)?);
    Ok(())
}

#[test]
#[ignore = "requires Metal and converted 128-position B3 main (HF2Q_E8_REPLAY)"]
fn converted_restart_preserves_slot_independence_and_rejects_serial() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let root = PathBuf::from(std::env::var_os("HF2Q_E8_REPLAY").context("set HF2Q_E8_REPLAY")?);
    let bundle =
        resolve_split_bundle(&root.join("model.hf2q.json"))?.context("missing B3 publication")?;
    let dir = tempfile::tempdir()?;
    let load = |slots| -> Result<PrefixSession> {
        let (mut session, _) = PrefixSession::load(
            GgufFile::open(bundle.first_shard_path())?,
            GpuContext::new()?,
            128,
            8,
            Execution::Diagnostic { flash: false },
            Default::default(),
            None,
        )?;
        session.reserve_slots(slots)?;
        session.enable_persistence(dir.path(), 0)?;
        Ok(session)
    };
    let chat = EncodeOptions::new(ThinkingMode::Chat);
    let ids = [7, 17, 19, 3, 21, 23, 8, 9, 11, 29, 2];
    let mut cohort = Cohort::new(load(4)?)?;
    let mut initial = cohort.begin(3, &ids[..8], &chat, &Default::default())?;
    for finished in [false, true] {
        let span = initial.next(8, None);
        cohort.forward(&[(3, &ids[span])])?;
        assert_eq!(cohort.advance(3, &mut initial)?, finished);
    }
    cohort.save_prompt(3)?;
    let mut live = cohort.begin(3, &ids, &chat, &Default::default())?;
    assert_eq!(live.cached_tokens, 8);
    let expected = cohort.forward(&[(3, &ids[live.next(8, None)])])?;
    assert!(cohort.advance(3, &mut live)?);
    let expected = expected[0].as_slice::<f32>()?.to_vec();
    drop(cohort);
    let mut serial = load(1)?;
    assert_eq!(
        serial.prefill(&ids, &chat, None)?.source,
        PrefixSource::Cold
    );
    serial.save_prompt()?;
    drop(serial);
    let mut cohort = Cohort::new(load(4)?)?;
    let mut restored = cohort.begin(1, &ids, &chat, &Default::default())?;
    assert_eq!(
        (restored.source, restored.cached_tokens),
        (PrefixSource::Disk, 8)
    );
    let foreign = cohort.begin(0, &ids, &EncodeOptions::new(ThinkingMode::Thinking), &Default::default())?;
    assert_eq!(
        (foreign.source, foreign.cached_tokens),
        (PrefixSource::Cold, 0)
    );
    let actual = cohort.forward(&[(1, &ids[restored.next(8, None)])])?;
    assert!(cohort.advance(1, &mut restored)?);
    assert_eq!(actual[0].as_slice::<f32>()?, expected);
    assert_eq!(cohort.committed_tokens(1)?, ids);
    assert!(cohort.committed_tokens(0)?.is_empty());
    Ok(())
}

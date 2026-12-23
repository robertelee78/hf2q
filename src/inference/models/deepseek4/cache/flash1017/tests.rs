use super::identity::{AttentionPrecision, DraftPolicy, OutputHead, ReplayPolicy};
use super::storage::Section;
use super::*;
use sha2::{Digest, Sha256};

fn mode() -> CacheIdentity {
    CacheIdentity {
        glp_sha256: None,
        graft_sha256: None,
        model_sha256: [1; 32],
        engram_sha256: [2; 32],
        replay: ReplayPolicy::Exact,
        attention: AttentionPrecision::Bf16,
        flash_attention: false,
        stored_dense: false,
        output_head: OutputHead::AsLoaded,
        draft: DraftPolicy::Dspark {
            artifact_sha256: [3; 32],
            exact_rows: true,
            adaptive: false,
            depth: 5,
        },
    }
}

fn image(cache: &Cache) -> Vec<u8> {
    let mut bytes = Vec::new();
    cache.write_image(&mut bytes).unwrap();
    bytes
}

// Distinct bytes in every ring/pool. Append-only regions get new rows only.
fn fill(cache: &mut Cache, count: usize, value: u8) -> Vec<u64> {
    let cfg = hash_config(&cache.config).unwrap();
    let mut rows = vec![0; cfg.output_len(count).unwrap()];
    let mut mask = vec![true; count];
    if count > 2 {
        mask[count - 2] = false;
    }
    let end = cache.position() + count;
    let progress = Progress {
        decoder: if cache.identity.is_approximate() {
            end / 2
        } else {
            end
        },
        draft: if cache.identity.has_draft() { end } else { 0 },
    };
    cache
        .append(
            &vec![17; count],
            Some(&mask),
            progress,
            &mut rows,
            |s, start, _| {
                let mut i = 0u8;
                s.sections_mut(end, true, |kind, data| {
                    let first = match kind {
                        Section::Compressed(layer) | Section::Index(layer) => {
                            let width = if matches!(kind, Section::Index(_)) {
                                128
                            } else {
                                512
                            };
                            (if layer == 20 { start } else { start / 2 }) * width * 2
                        }
                        _ => 0,
                    };
                    data[first..].fill(value.wrapping_add(i));
                    i += 1;
                    Ok(())
                })
            },
        )
        .unwrap();
    rows
}

#[test]
fn slot_geometry_counts_producers_not_queries_or_consumers() {
    let config = test_config();
    let plan = Plan::new(&config, 1 << 20, false).unwrap();
    let window = 40 * 128 * 512 * 2;
    let pools = 3 * 2 * 2 * 512 * 4;
    let shared = ((3 << 19) + (1 << 20)) * (512 + 128) * 2;
    assert_eq!(plan.bytes(), window + shared + pools);
    let draft = Plan::new(&config, 1 << 20, true).unwrap();
    assert_eq!(draft.bytes() - plan.bytes(), 3 * 128 * 512 * 2);
    assert!(!plan.prefix_compatible(&draft, 1));
    assert!(Plan::new(&config, (1 << 20) + 1, false).is_err());
}

#[test]
fn wrap_partial_group_growth_restart_and_image_boundary_are_exact() {
    let device = MlxDevice::new().unwrap();
    let config = Arc::new(test_config());
    for replay in [ReplayPolicy::Exact, ReplayPolicy::CedLastWindow] {
        let identity = CacheIdentity { replay, ..mode() };
        let mut live = Cache::allocate(&device, config.clone(), 140, identity).unwrap();
        fill(&mut live, 129, 7);
        let anchor = live.snapshot().unwrap();
        assert_eq!(live.mapped_history(), &[1, -1, 1]);
        let saved = image(&live);
        let mut restored = Cache::hydrate(&device, config.clone(), 275, identity, &saved).unwrap();
        assert!(restored.restore(&anchor).is_err());
        assert_eq!(restored.progress(), live.progress());
        assert!(restored.matches_prefix(&live.fingerprint, &live.tokens, &live.images));
        assert!(!restored.matches_prefix(&live.fingerprint, &live.tokens, &[false; 129]));
        assert!(!restored.matches_prefix(&[0; 32], &live.tokens, &live.images));
        live.grow(&device, 275).unwrap();
        assert_eq!(image(&live), image(&restored));
        fill(&mut live, 130, 23);
        let future = live.snapshot().unwrap();
        live.restore(&anchor).unwrap();
        assert_eq!(image(&live), image(&restored));
        assert_eq!(fill(&mut live, 130, 55), fill(&mut restored, 130, 55));
        assert!(live.restore(&future).is_err());
        assert_eq!(image(&live), image(&restored));
        live.restore(&anchor).unwrap();
        assert_eq!(live.position(), 129);
        assert!(live.grow(&device, 128).is_err());
    }
}

#[test]
fn read_ahead_uses_post_append_history_without_publishing_the_suffix() -> Result<()> {
    let device = MlxDevice::new()?;
    let mut cache = Cache::allocate(&device, Arc::new(test_config()), 8, mode())?;
    fill(&mut cache, 3, 21);
    let anchor = cache.snapshot()?;
    let saved = image(&cache);
    let width = hash_config(&cache.config)?.output_len(1)?;
    let mut current = vec![0; width];
    let mut next = vec![0; width * 2];
    let step = Progress { decoder: 4, draft: 4 };
    {
        let mut pending = cache.prepare_append(&[4], None, step, &mut current)?;
        let _ = pending.storage();
        assert!(pending.preview_text(&[7, 9], &mut next[..width]).is_err());
    }
    assert!(cache.snapshot().is_err());
    cache.restore(&anchor)?;
    assert_eq!(image(&cache), saved);

    let pending = cache.prepare_append(&[4], None, step, &mut current)?;
    pending.preview_text(&[7, 9], &mut next)?;
    pending.commit();
    assert_eq!(cache.committed_tokens(), &[17, 17, 17, 4]);
    let mut actual = vec![0; width * 2];
    let end = Progress { decoder: 6, draft: 6 };
    cache.append(&[7, 9], None, end, &mut actual, |_, _, _| Ok(()))?;
    assert_eq!(next, actual);
    Ok(())
}

#[test]
fn failed_writes_require_restore_and_invalid_requests_never_touch_storage() {
    let device = MlxDevice::new().unwrap();
    let mut cache = Cache::allocate(&device, Arc::new(test_config()), 8, mode()).unwrap();
    fill(&mut cache, 3, 21);
    let saved = image(&cache);
    let anchor = cache.snapshot().unwrap();
    let mut rows = vec![0; hash_config(&cache.config).unwrap().output_len(1).unwrap()];
    let step = Progress {
        decoder: 4,
        draft: 4,
    };
    assert!(cache
        .append(&[99], None, step, &mut rows, |_, _, _| unreachable!())
        .is_err());
    assert_eq!(image(&cache), saved);
    let err = cache.append(&[4], None, step, &mut rows, |s, _, _| {
        s.sections_mut(4, false, |_, bytes| {
            bytes.fill(99);
            Ok(())
        })?;
        anyhow::bail!("cancelled")
    });
    assert!(err.is_err());
    assert!(cache.snapshot().is_err());
    assert!(cache.write_image(Vec::new()).is_err());
    assert!(!cache.matches_prefix(&cache.fingerprint, &cache.tokens, &cache.images));
    cache.restore(&anchor).unwrap();
    assert_eq!(image(&cache), saved);
}

#[test]
fn corrupt_or_foreign_snapshots_are_not_admitted_even_with_valid_checksum() {
    let device = MlxDevice::new().unwrap();
    let cfg = Arc::new(test_config());
    let identity = CacheIdentity {
        draft: DraftPolicy::Disabled,
        ..mode()
    };
    let mut cache = Cache::allocate(&device, cfg.clone(), 8, identity).unwrap();
    fill(&mut cache, 3, 6);
    let mut saved = image(&cache);
    let rejects =
        |bytes: &[u8], key| assert!(Cache::hydrate(&device, cfg.clone(), 8, key, bytes).is_err());
    rejects(
        &saved,
        CacheIdentity {
            replay: ReplayPolicy::CedLastWindow,
            ..identity
        },
    );
    rejects(
        &saved,
        CacheIdentity {
            model_sha256: [5; 32],
            ..identity
        },
    );
    rejects(
        &saved,
        CacheIdentity {
            glp_sha256: Some([7; 32]),
            ..identity
        },
    );
    rejects(
        &saved,
        CacheIdentity {
            graft_sha256: Some([7; 32]),
            ..identity
        },
    );
    rejects(&saved, mode());
    rejects(&saved[..saved.len() - 1], identity);
    let body = saved.len() - 32;
    saved[body - 1] ^= 1;
    rejects(&saved, identity);
    saved[body - 1] ^= 1;
    // Decoder cursor, token, image flag, mapped history, section tag, owner, length.
    let first_section = 56 + 3 * 5 + 3 * 4;
    for offset in [
        48,
        56,
        60,
        71,
        first_section,
        first_section + 1,
        first_section + 5,
    ] {
        saved[offset] ^= 0x80;
        let digest = Sha256::digest(&saved[..body]);
        saved[body..].copy_from_slice(&digest);
        rejects(&saved, identity);
        saved[offset] ^= 0x80;
    }
}

#[test]
#[ignore = "exclusive Metal host for paired undo capture timing"]
fn verification_undo_across_ring_boundary() -> Result<()> {
    let device = MlxDevice::new()?;
    let mut cache = Cache::allocate(&device, Arc::new(test_config()), 150, mode())?;
    fill(&mut cache, 125, 7);
    let full = cache.snapshot()?;
    for rows in [2, 3, 4, 5, 6] {
        let undo = cache.verify_anchor(rows)?;
        assert_eq!(
            full.overwrite.len() - undo.saved.overwrite.len(),
            (40 * (128 - rows) + 3 * 128) * 1024
        );
        for pair in 0..=12 {
            for compact in [pair % 2 == 0, pair % 2 != 0] {
                let start = std::time::Instant::now();
                let copy = if compact {
                    cache.verify_anchor(rows)?.saved
                } else {
                    cache.snapshot()?
                };
                let bytes = copy.overwrite.len();
                drop(std::hint::black_box(copy));
                let elapsed = start.elapsed().as_nanos();
                eprintln!("VERIFY_UNDO {rows} {pair} {compact} {bytes} {elapsed}");
            }
        }
    }
    Ok(())
}

#[test]
fn verified_prefix_keeps_original_rows_across_wrap_and_restores_both_pool_slots() -> Result<()> {
    let device = MlxDevice::new()?;
    let mut cache = Cache::allocate(&device, Arc::new(test_config()), 150, mode())?;
    let start = 125;
    fill(&mut cache, start, 7);
    let seed = image(&cache);
    let anchor = cache.snapshot()?;
    let partial = (1..=6).flat_map(|rows| (0..rows).map(move |keep| (rows, keep)));
    for (rows, keep) in partial.chain([1, 2, 4, 14].map(|keep| (15, keep))) {
        let undo = cache.verify_anchor(rows)?;
        if rows <= 6 {
            // The provisional decoder can replace at most `rows` ring
            // entries per layer. Neither draft nor append-only tables copy.
            let mut expected = 0;
            cache.plan().sections(start, false, |kind, size| {
                expected += match kind {
                    Section::Window(_) => rows * 1024,
                    Section::PendingKv(_) | Section::PendingScore(_) => size,
                    Section::DraftWindow(_) => 0,
                    _ => unreachable!(),
                };
                Ok(())
            })?;
            assert_eq!(undo.saved.overwrite.len(), expected);
        }
        let mut hashes = vec![0; hash_config(&cache.config)?.output_len(rows)?];
        let mut pools = Vec::new();
        let mut tokens = vec![17; rows];
        tokens[keep..].fill(18);
        cache.append(
            &tokens,
            None,
            Progress {
                decoder: start + rows,
                draft: start,
            },
            &mut hashes,
            |storage, _, _| {
                storage.sections_mut(start, false, |kind, dst| {
                    match kind {
                        Section::Window(_) => {
                            for i in 0..rows {
                                let offset = (start + i) % 128 * 1024;
                                dst[offset..offset + 1024].fill(100 + i as u8);
                            }
                        }
                        Section::PendingKv(layer) => {
                            let project = |bias: usize| -> Result<MlxBuffer> {
                                let mut data = device.alloc_buffer(
                                    rows * 512 * 4,
                                    mlx_native::DType::F32,
                                    vec![rows, 512],
                                )?;
                                for (i, row) in data
                                    .as_mut_slice::<f32>()?
                                    .chunks_exact_mut(512)
                                    .enumerate()
                                {
                                    row.fill((layer + bias + i) as f32);
                                }
                                Ok(data)
                            };
                            pools.push((layer, [project(100)?, project(200)?]));
                            dst.fill(255);
                        }
                        Section::PendingScore(_) => dst.fill(255),
                        _ => {}
                    }
                    Ok(())
                })
            },
        )?;
        undo.settle(&mut cache, (keep > 0).then_some(keep), rows, pools)?;
        if keep == 0 {
            ensure!(image(&cache) == seed, "cancellation changed cache at {rows}");
            continue;
        }
        assert_eq!(
            cache.progress(),
            Progress {
                decoder: start + keep,
                draft: start
            }
        );
        assert_eq!(cache.committed_tokens(), vec![17; start + keep]);
        let mut original = anchor.overwrite.as_slice();
        cache
            .storage
            .sections(start + keep, false, |kind, actual| {
                let (before, rest) = original.split_at(actual.len());
                original = rest;
                let mut expected = before.to_vec();
                for i in 0..keep {
                    match kind {
                        Section::Window(_) => {
                            let offset = (start + i) % 128 * 1024;
                            expected[offset..offset + 1024].fill(100 + i as u8);
                        }
                        Section::PendingKv(layer) | Section::PendingScore(layer) => {
                            let bias = if matches!(kind, Section::PendingKv(_)) {
                                100
                            } else {
                                200
                            };
                            let offset = (start + i) % 2 * 2048;
                            for v in expected[offset..offset + 2048].chunks_exact_mut(4) {
                                v.copy_from_slice(&((layer + bias + i) as f32).to_ne_bytes());
                            }
                        }
                        _ => {}
                    }
                }
                ensure!(actual == expected, "wrong {kind:?} at {keep}");
                Ok(())
            })?;
        cache.restore(&anchor)?;
        ensure!(image(&cache) == seed, "verification anchor changed");
    }
    Ok(())
}

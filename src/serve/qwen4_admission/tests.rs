use super::*;

pub(super) fn capacity() -> ple::Capacity {
    ple::Capacity {
        physical_bytes: 128 << 30,
        available_bytes: 120 << 30,
        recommended_bytes: 112 << 30,
        allocated_bytes: 0,
        max_buffer_bytes: 16 << 30,
        page: 16384,
        registry: Some(1),
    }
}

fn geometry(tiny: bool) -> Result<cache::Plan> {
    let mut identity = cache::tests::identity();
    identity.native_mtp = Some([5; 32]);
    identity.extensions = plan::extensions();
    if tiny {
        cache::tests::tiny(&identity)
    } else {
        cache::Plan::new(&identity)
    }
}

fn synthetic<'a>(table: &'a ple::Descriptor, cache: &'a cache::Plan) -> Candidate<'a> {
    Candidate {
        profile: Profile {
            weights: Weights {
                body: 14 << 30,
                projector: 1 << 30,
                largest_root: 1 << 30,
            },
            table,
            cache,
            placement: ple::Placement::SsdPrefetch,
            context: 8192,
            slots: 4,
            kv_limit: None,
            spill: 0,
            lcp: 0,
        },
    }
}

fn attempt(
    candidate: &Candidate<'_>,
    ledger: &Arc<Ledger>,
    live: ple::Capacity,
    pool: u64,
) -> Result<(Decision, Reservation)> {
    candidate.reserve(ledger, Path::new("test.hf2q.json"), Some(pool), || Ok(live))
}

fn refused(error: anyhow::Error) -> Result<Decision> {
    Ok(error.downcast::<Refused>()?.decision)
}

#[test]
fn inclusive_limits_full_reservation_competition_and_release() -> Result<()> {
    let table = ple::tests::tiny()?;
    let cache = geometry(true)?;
    let mut candidate = synthetic(&table, &cache);
    let ledger = Ledger::new();
    let live = capacity();
    let (report, reservation) = attempt(&candidate, &ledger, live, u64::MAX)?;
    let terms = report.bytes;
    let peak = terms.peak;
    assert_eq!(ledger.total(), peak);
    drop(reservation);
    assert_eq!(ledger.total(), 0);
    let owner = ledger.reserve(
        Path::new("other"),
        Commitment {
            model_file_bytes: 3 << 30,
            ..Default::default()
        },
    );
    let other = ledger.total();
    let kv = terms.all_slots_committed;
    candidate.profile.kv_limit = Some(kv);
    let exact = ple::Capacity {
        available_bytes: peak + RESERVE + other,
        physical_bytes: peak + RESERVE + other,
        recommended_bytes: peak + other + 123,
        allocated_bytes: 123,
        max_buffer_bytes: terms.largest_buffer,
        ..live
    };
    let (admitted, reservation) = attempt(&candidate, &ledger, exact, peak)?;
    assert_eq!(admitted.bytes.peak, peak);
    assert_eq!(ledger.total(), peak + other);
    let denied = refused(attempt(&candidate, &ledger, exact, peak).unwrap_err())?;
    assert_eq!(
        denied.limits.other_process_commitments,
        peak + other
    );
    drop(reservation);
    assert_eq!(ledger.total(), other);
    for over in [
        ple::Capacity {
            available_bytes: exact.available_bytes - 1,
            ..exact
        },
        ple::Capacity {
            physical_bytes: exact.physical_bytes - 1,
            ..exact
        },
        ple::Capacity {
            allocated_bytes: exact.allocated_bytes + 1,
            ..exact
        },
        ple::Capacity {
            max_buffer_bytes: exact.max_buffer_bytes - 1,
            ..exact
        },
    ] {
        refused(attempt(&candidate, &ledger, over, peak).unwrap_err())?;
        assert_eq!(ledger.total(), other);
    }
    refused(attempt(&candidate, &ledger, exact, peak - 1).unwrap_err())?;
    candidate.profile.kv_limit = Some(kv - 1);
    let error = attempt(&candidate, &ledger, exact, peak).unwrap_err();
    assert!(error.to_string().contains("KV cache budget"));
    candidate.profile.kv_limit = Some(kv + 1);
    let report = refused(attempt(&candidate, &ledger, exact, peak).unwrap_err())?;
    assert_eq!(report.bytes.peak, peak + 1);
    candidate.profile.kv_limit = Some(u64::MAX);
    assert!(attempt(&candidate, &ledger, live, u64::MAX)
        .unwrap_err()
        .to_string()
        .contains("overflow"));
    drop(owner);
    assert_eq!(ledger.total(), 0);
    Ok(())
}

#[test]
fn native_mtp_and_every_qsa_layer_keep_full_context_in_all_lanes() -> Result<()> {
    let table = ple::tests::tiny()?;
    let cache = geometry(false)?;
    let mut candidate = synthetic(&table, &cache);
    candidate.profile.context = 1_048_576;
    let ledger = Ledger::new();
    let report = refused(attempt(&candidate, &ledger, capacity(), u64::MAX).unwrap_err())?;
    let terms = report.bytes;
    let slot = &terms.per_slot;
    // Ten target QSA layers plus the appended native QSA, K and V, two
    // heads of 256 BF16 coordinates. top_k never enters the allocation.
    assert_eq!(slot.full_kv, 11 * 2 * 2 * 256 * 2 * 1_048_576);
    assert_eq!(slot.recurrent_f32, 30 * 32 * 128 * 128 * 4);
    assert_eq!(
        slot.pooled_index_and_raw_tails,
        11 * (262144 * 128 * 2 + 4 * 256 * 2)
    );
    assert_eq!(terms.all_slots_committed, 4 * slot.committed);
    assert_eq!(terms.all_slots_anchors, 4 * slot.anchor);
    // Each mark contains all fixed planes, including codecs and both
    // streams' tails, but only one provisional row per QSA pool.
    let mutable = slot.recurrent_f32
        + slot.convolution
        + slot.draft_and_capture
        + slot.provisional_codecs
        + 11 * (128 * 2 + 4 * 256 * 2)
        + size_of::<cache::Prompt>() as u64;
    assert_eq!(
        slot.anchor,
        2 * mutable.next_multiple_of(capacity().page as u64)
    );
    assert!(terms.all_slots_pending_except_reader >= 4 * 8 * slot.recurrent_f32);
    assert_eq!(ledger.total(), 0);
    Ok(())
}

#[test]
fn placements_own_one_table_and_one_reader_even_with_four_pending_slots() -> Result<()> {
    let table = ple::tests::tiny()?;
    let cache = geometry(true)?;
    let mut candidate = synthetic(&table, &cache);
    let ledger = Ledger::new();
    let mut shared = None;
    for placement in ple::Placement::ALL {
        candidate.profile.placement = placement;
        candidate.profile.slots = 1;
        let (one, reservation) = attempt(&candidate, &ledger, capacity(), u64::MAX)?;
        let one = one.bytes;
        drop(reservation);
        candidate.profile.slots = 4;
        let (four, reservation) = attempt(&candidate, &ledger, capacity(), u64::MAX)?;
        let four = four.bytes;
        let slot = &four.per_slot;
        let additional = slot.committed + slot.pending_except_ple + slot.pending_ple + slot.anchor;
        // Compare like-sized workspaces. The single-lane reader can now
        // consume a wider window, but its table and slot are still unique.
        assert_eq!(one.ple.resident_pages_bytes, four.ple.resident_pages_bytes);
        assert!(one.ple.envelope.tokens > four.ple.envelope.tokens);
        assert!(one.provisional.decode_staging > four.provisional.decode_staging);
        let common = one.peak
            - one.ple.unified_bytes as u64
            - one.provisional.decode_staging
            - one.per_slot.pending_except_ple;
        let four_width = common + four.provisional.decode_staging + slot.pending_except_ple;
        assert_eq!(
            four.peak,
            four_width + four.ple.unified_bytes as u64 + 3 * additional
        );
        assert_eq!(
            four.peak - four.ple.unified_bytes as u64,
            *shared.get_or_insert(four_width + 3 * additional)
        );
        assert_eq!(ledger.total(), four.peak);
        drop(reservation);
    }
    Ok(())
}

#[test]
fn frozen_ceiling_wins_on_larger_hosts_and_competing_admission_resamples() -> Result<()> {
    let table = ple::tests::tiny()?;
    let cache = geometry(true)?;
    let mut candidate = synthetic(&table, &cache);
    let ledger = Ledger::new();
    let live = ple::Capacity {
        physical_bytes: 256 << 30,
        available_bytes: 200 << 30,
        recommended_bytes: 190 << 30,
        ..capacity()
    };
    let (first, reservation) = attempt(&candidate, &ledger, live, u64::MAX)?;
    drop(reservation);
    candidate.profile.weights.body += WORKING_SET_MAX - first.bytes.peak;
    let (exact, reservation) = attempt(&candidate, &ledger, live, u64::MAX)?;
    assert_eq!(exact.bytes.peak, WORKING_SET_MAX);
    drop(reservation);
    let mut competing = None;
    let error = candidate
        .reserve(&ledger, Path::new("a.hf2q.json"), Some(u64::MAX), || {
            competing.get_or_insert_with(|| {
                ledger.reserve(
                    Path::new("b"),
                    Commitment {
                        scratch_bytes: 1,
                        ..Default::default()
                    },
                )
            });
            Ok(live)
        })
        .unwrap_err();
    let report = refused(error)?;
    assert_eq!(
        report.limits.working_set_remaining,
        WORKING_SET_MAX - 1
    );
    assert_eq!(ledger.total(), 1);
    drop(competing);
    assert_eq!(ledger.total(), 0);
    Ok(())
}


#[test]
fn charged_slot_holds_a_real_anchor_and_rollback_at_every_cut() -> Result<()> {
    let table = ple::tests::tiny()?;
    let cache = geometry(true)?;
    let mut candidate = synthetic(&table, &cache);
    candidate.profile.context = 8;
    let ledger = Ledger::new();
    let (report, _reservation) = attempt(&candidate, &ledger, capacity(), u64::MAX)?;
    let terms = report.bytes;
    let slot = terms.per_slot;
    let mut state = cache::Cache::allocate(
        cache.clone(),
        8,
        cache::Backend::Host,
        slot.committed as usize,
    )?;
    let pending = (slot.pending_except_ple + slot.pending_ple) as usize;
    let zero = vec![0_u8; crate::core::qwen4_encoding::VOCAB as usize * 4];
    for retain in [0, 8] {
        let mut tx = state.transaction(state.ticket(), pending)?;
        for absolute in 0..8 {
            let tokens = [cache::Token {
                id: 42,
                absolute,
                rope: [absolute; 3],
                segment: 0,
                valid: true,
            }];
            tx.stage(&tokens, &tokens, |r| {
                Ok(cache::Payload::Host(&zero[..r.rows * r.plane.row_bytes]))
            })?;
        }
        tx.prepare(retain)?.publish();
        assert_eq!(state.progress().target.physical, retain);
        assert_eq!(state.progress().mtp.physical, retain);
    }
    let mut prompt = cache::Prompt::default();
    prompt.save(&state, slot.anchor as usize)?;
    let ticket = state.ticket();
    prompt.rewind(&mut state)?;
    assert_ne!(ticket, state.ticket());
    assert_eq!(state.progress().target.physical, 8);
    assert_eq!(state.progress().mtp.physical, 8);
    assert_eq!(
        cache.prompt_bytes()?.next_multiple_of(capacity().page) as u64,
        slot.anchor
    );
    let full = state.owned().total()? + cache::Anchor::OVERHEAD;
    assert_eq!(state.snapshot(full)?.bytes.len(), full);
    assert!(state.snapshot(full - 1).is_err());
    Ok(())
}

#[test]
fn ordinary_local_name_collision_uses_metadata() -> Result<()> {
    const CHILD: &str = "HF2Q_ADMISSION_NAME_COLLISION_TEST";
    if std::env::var_os(CHILD).is_some() {
        let path = Path::new("Qwen/Qwen4-35B-A3B");
        require_ordinary_document(path)?;
        assert!(ordinary_body_bytes(path)? > 0);
        return Ok(());
    }
    let root = tempfile::tempdir()?;
    std::fs::create_dir(root.path().join("Qwen"))?;
    let path = root.path().join("Qwen/Qwen4-35B-A3B");
    let mut writer = crate::backends::gguf::writer::GgufWriter::new(
        std::fs::File::create(path)?,
    );
    writer.write_header(1, 1)?;
    writer.write_metadata_kv(
        "general.architecture",
        &crate::backends::gguf::types::MetaValue::String("qwen3vlmoe".into()),
    )?;
    let tensor = writer.reserve_tensor_info(
        "body.weight", &[8], crate::quantize::ggml_quants::GgmlType::F32,
    )?;
    writer.pad_to_alignment()?;
    writer.stream_tensor_payload(tensor, &[0; 32])?;
    writer.finalize()?;
    drop(writer);
    // Isolate the relative-path collision without changing the test process's cwd.
    let output = std::process::Command::new(std::env::current_exe()?)
        .args(["--exact", "serve::qwen4_admission::tests::ordinary_local_name_collision_uses_metadata"])
        .env(CHILD, "1")
        .current_dir(root.path())
        .output()?;
    assert!(output.status.success(), "{output:?}");
    Ok(())
}

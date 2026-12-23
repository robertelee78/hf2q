use super::*;
use crate::serve::multi_model::{DefaultModelLoader, HotSwapError, HotSwapManager};
use crate::serve::quant_select::QuantType;
use clap::Parser;
use std::path::PathBuf;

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
        name: "synthetic",
        projector: "synthetic",
        profile: Profile {
            weights: Weights {
                body: 14 << 30,
                shared_embedding_and_head: 1 << 30,
                native_mtp: 512 << 20,
                projector: 1 << 30,
                prepared_planes: 0,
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
) -> Result<(Report, Reservation)> {
    candidate.reserve(ledger, Path::new("test.hf2q.json"), Some(pool), || Ok(live))
}

fn refused(error: anyhow::Error) -> Result<Report> {
    let report = error.downcast::<Report>()?;
    assert!(!report.admitted);
    assert!(report.decision.is_some());
    Ok(report)
}

#[test]
fn inclusive_limits_full_reservation_competition_and_release() -> Result<()> {
    let table = ple::tests::tiny()?;
    let cache = geometry(true)?;
    let mut candidate = synthetic(&table, &cache);
    let ledger = Ledger::new();
    let live = capacity();
    let (report, reservation) = attempt(&candidate, &ledger, live, u64::MAX)?;
    let terms = report.decision.unwrap().bytes;
    let peak = terms.peak;
    assert_eq!(ledger.total(), peak);
    drop(reservation);
    assert_eq!(ledger.total(), 0);

    let tags = live.page as u64;
    candidate.profile.weights.prepared_planes = tags;
    refused(attempt(&candidate, &ledger, live, peak + tags - 1).unwrap_err())?;
    let (report, reservation) = attempt(&candidate, &ledger, live, peak + tags)?;
    assert_eq!(
        report.decision.unwrap().bytes.metal_subset,
        terms.metal_subset + tags
    );
    assert_eq!(ledger.total(), peak + tags);
    drop(reservation);
    candidate.profile.weights.prepared_planes = 0;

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
    assert!(admitted.admitted && !admitted.qualified);
    assert_eq!(ledger.total(), peak + other);
    let denied = refused(attempt(&candidate, &ledger, exact, peak).unwrap_err())?;
    assert_eq!(
        denied.decision.unwrap().limits.other_process_commitments,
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
    let report = refused(attempt(&candidate, &ledger, exact, peak).unwrap_err())?;
    assert!(report.refusal.unwrap().contains("KV cache budget"));
    candidate.profile.kv_limit = Some(kv + 1);
    let report = refused(attempt(&candidate, &ledger, exact, peak).unwrap_err())?;
    assert_eq!(report.decision.unwrap().bytes.peak, peak + 1);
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
    let terms = report.decision.unwrap().bytes;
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
        let one = one.decision.unwrap().bytes;
        drop(reservation);
        candidate.profile.slots = 4;
        let (four, reservation) = attempt(&candidate, &ledger, capacity(), u64::MAX)?;
        let four = four.decision.unwrap().bytes;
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
    candidate.profile.weights.body += WORKING_SET_MAX - first.decision.unwrap().bytes.peak;
    let (exact, reservation) = attempt(&candidate, &ledger, live, u64::MAX)?;
    assert_eq!(exact.decision.unwrap().bytes.peak, WORKING_SET_MAX);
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
        report.decision.unwrap().limits.working_set_remaining,
        WORKING_SET_MAX - 1
    );
    assert_eq!(ledger.total(), 1);
    drop(competing);
    assert_eq!(ledger.total(), 0);
    Ok(())
}

fn args(command: &str, path: &Path, kv: &str) -> cli::Command {
    cli::Cli::try_parse_from([
        "hf2q",
        command,
        "--model",
        path.to_str().unwrap(),
        "--experimental-qwen4-ple",
        "ssd-prefetch",
        "--ctx",
        "8192",
        "--scheduler",
        "inflight-batched",
        "--max-slots",
        "4",
        "--kv-cache-budget",
        kv,
        "--slot-spill-budget",
        "0",
        "--lcp-resume-budget",
        "16MiB",
    ])
    .unwrap()
    .command
}

#[test]
fn charged_slot_holds_a_real_anchor_and_rollback_at_every_cut() -> Result<()> {
    let table = ple::tests::tiny()?;
    let cache = geometry(true)?;
    let mut candidate = synthetic(&table, &cache);
    candidate.profile.context = 8;
    let ledger = Ledger::new();
    let (report, _reservation) = attempt(&candidate, &ledger, capacity(), u64::MAX)?;
    let terms = report.decision.unwrap().bytes;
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
fn local_only_and_conflicting_routes_refuse_before_artifact_or_device_access() -> Result<()> {
    let cli::Command::Info(info) = args("info", Path::new("Qwen/Qwen4-35B-A3B"), "0") else {
        unreachable!()
    };
    let error = super::super::cmd_info(info, None, false).unwrap_err();
    assert!(error.to_string().contains("local .hf2q.json"));
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.hf2q.json");
    std::fs::write(&path, b"{}")?;
    let config = EngineConfig {
        experimental_qwen4_ple: Some(ple::Placement::Cpu),
        dwq_overlay_path: Some(dir.path().join("overlay")),
        ..Default::default()
    };
    let error = super::super::load_engine(&path, &config).err().unwrap();
    let report = error.downcast::<Report>()?;
    assert!(report.refusal.unwrap().contains("overlays"));
    assert!(report.decision.is_none());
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

#[test]
fn ordinary_document_and_native_header_refuse_experimental_architecture() -> Result<()> {
    use crate::core::split_artifact::*;
    let root = tempfile::tempdir()?;
    let path = root.path().join("ordinary.gguf");
    let mut writer = crate::backends::gguf::writer::GgufWriter::new(
        std::fs::File::create(&path)?,
    );
    writer.write_header(0, 1)?;
    writer.write_metadata_kv(
        "general.architecture",
        &crate::backends::gguf::types::MetaValue::String(
            crate::arch::entries::qwen4exp::ENTRY.arch.into(),
        ),
    )?;
    writer.pad_to_alignment()?;
    writer.finalize()?;
    drop(writer);
    assert!(ordinary_body_bytes(&path).unwrap_err().to_string().contains(WITHHELD));
    let mut shards = Vec::new();
    for ordinal in 1..=2 {
        let name = format!("ordinary-{ordinal:05}-of-00002.gguf");
        let member = root.path().join(&name);
        std::fs::copy(&path, &member)?;
        shards.push(BundleFileRecord {
            name,
            bytes: std::fs::metadata(&member)?.len(),
            sha256: crate::core::sha256::compute_file_sha256(&member)?,
        });
    }
    let manifest = SplitBundleManifest {
        schema_version: 1,
        kind: MANIFEST_KIND.into(),
        generation: uuid::Uuid::new_v4().to_string(),
        profile: "bf16".into(),
        text: SplitTextSetRecord {
            architecture: crate::arch::entries::qwen4exp::ENTRY.arch.into(),
            embedding_length: 1,
            identity_sha256: text_set_identity(&shards)?,
            shards,
        },
        companions: Vec::new(),
        evidence: Vec::new(),
    };
    let document = root.path().join(SPLIT_MANIFEST_FILE);
    std::fs::write(&document, serde_json::to_vec(&manifest)?)?;
    let error = require_ordinary_document(&document).unwrap_err();
    assert!(error.to_string().contains(WITHHELD), "{error:#}");
    Ok(())
}

fn swap(path: &Path, config: &EngineConfig, budget: u64, non_evicting: bool) -> Result<Report> {
    let mut pool = HotSwapManager::new(
        LoadedPool::with_capacity_and_budget(1, budget),
        Arc::new(DefaultModelLoader),
    );
    let before = pool.pool_stats();
    // This existing key is deliberately unrelated. BF16 must not be resolved
    // through the ordinary quant catalog, even on the non-evicting route.
    let error = if non_evicting {
        pool.load_or_get_non_evicting("existing", QuantType::Q4_K_M, path, config)
            .err()
    } else {
        pool.load_or_get("existing", QuantType::Q4_K_M, path, config)
            .err()
    };
    let Some(HotSwapError::LoaderFailed(error)) = error else {
        anyhow::bail!("Qwen4 admission did not withhold the unqualified runtime")
    };
    assert_eq!(pool.pool_stats().revision, before.revision);
    assert_eq!(pool.pool_stats().loaded_count, before.loaded_count);
    error.downcast::<Report>()
}

#[test]
#[ignore = "isolated Metal host; HF2Q_UNSAFE_EXPERIMENTS=1 and HF2Q_QWEN4_L2_TINY paired B2 document"]
fn verified_consumers_agree_before_mapping_and_rollback() -> Result<()> {
    let path = PathBuf::from(std::env::var("HF2Q_QWEN4_L2_TINY")?);
    let ledger = resident_memory::process();
    assert_eq!(ledger.total(), 0, "run alone");
    for (kv, fits) in [("0", true), ("1", false)] {
        let cli::Command::Info(info) = args("info", &path, kv) else {
            unreachable!()
        };
        let config = resolve(&info.planning, None, info.lcp_resume_budget.as_deref())?;
        assert_eq!(super::super::cmd_info(info, None, false).is_ok(), fits);
        let cli::Command::Serve(mut serve) = args("serve", &path, kv) else {
            unreachable!()
        };
        serve.experimental_qwen4_preflight = true;
        let error = super::super::cmd_serve(serve, cli::LogFormat::Text, None, None).unwrap_err();
        let expected = if fits {
            "official paired BF16"
        } else {
            "aggregate KV"
        };
        assert!(error.to_string().contains(expected), "{error:#}");
        assert_eq!(ledger.total(), 0);
        let report = swap(&path, &config, u64::MAX, !fits)?;
        assert_eq!(report.admitted, fits);
        let decision = report.decision.unwrap();
        assert_eq!((decision.slots, decision.context_per_slot), (4, 8192));
        assert!(decision.bytes.weights.native_mtp > 0 && decision.bytes.weights.projector > 0);
        assert_eq!(decision.bytes.weights.prepared_planes, 0);
        assert_eq!(ledger.total(), 0);
        if fits {
            let smaller = swap(&path, &config, decision.bytes.peak - 1, true)?;
            assert!(smaller.refusal.unwrap().contains("pool budget"));
            assert_eq!(ledger.total(), 0);
        }
    }
    Ok(())
}

#[test]
#[ignore = "isolated Metal host; HF2Q_UNSAFE_EXPERIMENTS=1 and HF2Q_QWEN4_L2_OFFICIAL paired B1 document"]
fn official_hot_swap_receipt() -> Result<()> {
    let path = PathBuf::from(std::env::var("HF2Q_QWEN4_L2_OFFICIAL")?);
    let pool = LoadedPool::configured_budget(ple::Capacity::read(None)?.physical_bytes);
    let exact = 1_033_175_040;
    for (limit, fits) in [(exact, true), (exact - 1, false)] {
        let cli::Command::Info(info) = args("info", &path, &limit.to_string()) else {
            unreachable!()
        };
        let config = resolve(&info.planning, None, info.lcp_resume_budget.as_deref())?;
        assert_eq!(resident_memory::process().total(), 0, "run alone");
        let receipt = swap(&path, &config, pool, !fits)?;
        println!("{receipt}");
        assert_eq!(receipt.admitted, fits, "{receipt}");
        if !fits {
            assert!(receipt
                .refusal
                .as_deref()
                .unwrap()
                .contains("KV cache budget"));
        }
        let terms = &receipt.decision.as_ref().context("missing B1 terms")?.bytes;
        assert_eq!(terms.per_slot.full_kv, 11 * 2 * 2 * 256 * 2 * 8192);
        assert_eq!(terms.all_slots_committed, terms.per_slot.committed * 4);
        assert_eq!(terms.all_slots_committed, exact);
        assert!(terms.weights.prepared_planes > 0);
        assert_eq!(terms.ple.resident_pages_bytes, 0);
        assert!(terms.ple.cached_file_pages_bytes > 0);
        assert!(terms.peak > terms.weights.body + terms.all_slots_committed);
        assert_eq!(receipt.decision.as_ref().unwrap().profile, "qwen4exp-bf16");
        assert_eq!(resident_memory::process().total(), 0);
    }
    Ok(())
}

#[test]
#[ignore = "HF2Q_UNSAFE_EXPERIMENTS=1; incomplete local document must not reach Metal"]
fn incomplete_publication_reaches_no_admission_or_pool_mutation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("qwen4.hf2q.json");
    std::fs::write(&path, b"{}")?;
    let cli::Command::Info(info) = args("info", &path, "0") else {
        unreachable!()
    };
    let config = resolve(&info.planning, None, info.lcp_resume_budget.as_deref())?;
    let report = swap(&path, &config, u64::MAX, true)?;
    assert!(!report.admitted && report.decision.is_none());
    assert!(!report.refusal.unwrap().contains("HF2Q_UNSAFE_EXPERIMENTS"));
    assert_eq!(resident_memory::process().total(), 0);
    Ok(())
}

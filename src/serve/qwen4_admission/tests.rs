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
            media: 512 << 20,
            stash: 0,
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

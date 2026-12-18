use super::super::engram::reader::{EngramReader, EngramReaderConfig, ENGRAM_TABLE_NAME};
use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::quantize::ggml_quants::GgmlType;

fn capacity(recommended: u64, current: u64, physical: u64) -> CapacitySnapshot {
    CapacitySnapshot {
        metal: Some(MetalCapacity {
            recommended_bytes: recommended,
            current_allocated_bytes: current,
        }),
        physical_bytes: Ok(physical),
        other_promises_bytes: 0,
        preserved_own_extra_bytes: 0,
    }
}

// Deliberately tiny, synthetic accounting numbers, never production calibration.
fn plan() -> ResourcePlan {
    ResourcePlan {
        architecture: "deepseek4",
        envelope: ScratchEnvelope {
            context_tokens: 1024,
            slots: 4,
            prefill_rows: 2048,
        },
        resident_body_bytes: 100,
        expanded_norm_bytes: 10,
        planned_kv_bytes: 20,
        prefill_scratch_bytes: Some(30),
        scratch_basis: ScratchBasis::Measured0731 {
            receipt: "unit fixture only",
        },
        engram_staging_bytes: 40,
        excluded_engram_bytes: 9_000_000,
        runtime_reserve_bytes: 5,
        os_reserve_bytes: 7,
        shared_kv: None,
        canonical_bound: None,
        measured_reference: None,
    }
}

#[test]
fn both_limits_are_independent_and_exact_boundary_is_admitted() {
    let plan = plan();
    assert_eq!(plan.known_required_bytes().unwrap(), 205);
    let exact = capacity(216, 11, 212);
    let assessment = plan.assess(&exact).unwrap();
    assert_eq!(assessment.required_physical_bytes, 212);
    assert_eq!(assessment.status, ResourceStatus::Fits);
    assert_eq!(assessment.binding_limit, Some(BindingLimit::Both));
    assert_eq!(assessment.required_working_set_bytes, Some(216));
    plan.require_admission(&exact).unwrap();

    let metal = plan.assess(&capacity(215, 11, 1000)).unwrap();
    assert!(metal.violates_metal && !metal.violates_physical);
    assert_eq!(
        metal.binding_limit,
        Some(BindingLimit::ConfiguredWorkingSet)
    );
    assert!(plan.require_admission(&capacity(215, 11, 1000)).is_err());
    let physical = plan.assess(&capacity(1000, 11, 211)).unwrap();
    assert!(physical.violates_physical && !physical.violates_metal);
    assert_eq!(physical.binding_limit, Some(BindingLimit::PhysicalMemory));
    assert!(plan.require_admission(&capacity(1000, 11, 211)).is_err());
    let both = plan.assess(&capacity(215, 11, 211)).unwrap();
    assert!(both.violates_metal && both.violates_physical);
}

#[test]
fn unknown_measurements_or_actual_capacities_never_become_a_fit() {
    let mut plan = plan();
    plan.prefill_scratch_bytes = None;
    plan.scratch_basis = ScratchBasis::Missing0731Measurement;
    let assessment = plan.assess(&capacity(1000, 11, 1000)).unwrap();
    assert!(!assessment.complete);
    assert_eq!(assessment.status, ResourceStatus::Unavailable);
    assert!(plan.require_admission(&capacity(1000, 11, 1000)).is_err());
    assert_eq!(
        plan.assess(&capacity(100, 11, 1000)).unwrap().status,
        ResourceStatus::Insufficient
    );
    let no_metal = CapacitySnapshot {
        metal: None,
        physical_bytes: Ok(1000),
        other_promises_bytes: 0,
        preserved_own_extra_bytes: 0,
    };
    let report = plan.report(&no_metal, None).unwrap();
    assert!(report.contains("exact source/artifact/envelope-bound 0731 pool measurement required"));
    assert!(report.contains("currentAllocatedSize + 175 + unmeasured scratch"));
    assert_eq!(
        plan.assess(&no_metal).unwrap().status,
        ResourceStatus::Unavailable
    );
    let no_physical = CapacitySnapshot {
        metal: Some(MetalCapacity {
            recommended_bytes: 1000,
            current_allocated_bytes: 0,
        }),
        physical_bytes: Err("injected read failure".into()),
        other_promises_bytes: 0,
        preserved_own_extra_bytes: 0,
    };
    assert_eq!(
        plan.assess(&no_physical).unwrap().status,
        ResourceStatus::Unavailable
    );
    assert!(plan
        .report(&no_physical, None)
        .unwrap()
        .contains("injected read failure"));
}

#[test]
fn overcommitted_limits_and_arithmetic_overflow_fail_closed() {
    let mut plan = plan();
    assert!(plan.assess(&capacity(10, 11, 1000)).unwrap().violates_metal);
    assert!(
        plan.assess(&capacity(1000, 0, 6))
            .unwrap()
            .violates_physical
    );
    plan.resident_body_bytes = u64::MAX;
    assert!(plan.assess(&capacity(u64::MAX, 0, u64::MAX)).is_err());
    plan = self::plan();
    assert!(plan
        .assess(&capacity(u64::MAX, u64::MAX, u64::MAX))
        .is_err());
    assert!(product(&[u64::MAX, 2], "KV slots").is_err());
}

#[test]
fn body_114_gib_names_the_needed_limit_without_tuning_or_lowering_quality() {
    let gib = 1u64 << 30;
    let mut plan = plan();
    plan.architecture = "deepseek41";
    plan.resident_body_bytes = 114 * gib;
    plan.expanded_norm_bytes = gib;
    plan.planned_kv_bytes = 3 * gib;
    plan.prefill_scratch_bytes = Some(4 * gib);
    plan.scratch_basis = ScratchBasis::ProvisionalV41SyntheticCachePlan;
    plan.engram_staging_bytes = gib / 8;
    plan.runtime_reserve_bytes = gib;
    plan.os_reserve_bytes = 4 * gib;
    let capacity = capacity(108 * gib, gib, 128 * gib);
    let assessment = plan.assess(&capacity).unwrap();
    assert_eq!(
        assessment.binding_limit,
        Some(BindingLimit::ConfiguredWorkingSet)
    );
    assert!(assessment.violates_metal && !assessment.violates_physical);
    assert_eq!(
        assessment.required_working_set_bytes,
        Some(124 * gib + gib / 8)
    );
    let report = plan.report(&capacity, None).unwrap();
    assert_eq!(assessment.required_physical_bytes, 127 * gib + gib / 8);
    assert!(report.contains("Binding limit: configured Metal working-set limit"));
    assert!(report.contains("PROVISIONAL V4.1"));
    assert!(report.contains("resource fit does not authorize serving"));
    assert_eq!(plan.envelope.slots, 4);
    assert_eq!(plan.envelope.context_tokens, 1024);
}

fn fixture(exclude_table: bool) -> (tempfile::TempDir, GgufFile) {
    let mut metadata = vec![(
        "general.architecture".into(),
        MetaValue::String("deepseek41".into()),
    )];
    for (key, value) in [
        ("block_count", 4),
        ("context_length", 512),
        ("embedding_length", 4),
        ("attention.head_count", 2),
        ("attention.key_length", 512),
        ("attention.head_count_kv", 1),
        ("attention.value_length", 512),
        ("attention.sliding_window", 128),
        ("attention.indexer.head_count", 2),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 512),
        ("attention.q_lora_rank", 4),
        ("attention.output_lora_rank", 4),
        ("attention.output_group_count", 1),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 4),
        ("expert_shared_count", 1),
        ("hyper_connection.count", 4),
        ("ple.ngram_size", 2),
        ("ple.heads_per_ngram", 1),
        ("engram.pad_token_id", 0),
    ] {
        metadata.push((format!("deepseek41.{key}"), MetaValue::U32(value)));
    }
    for (key, values) in [
        ("attention.compress_ratios", vec![0, 2, 2, 1, 0, 0, 0]),
        ("attention.kv_source_layers", vec![1, 3]),
        ("attention.indexer.source_layers", vec![1, 2, 3]),
        ("ple.layers", vec![1]),
    ] {
        metadata.push((format!("deepseek41.{key}"), MetaValue::ArrayU32(values)));
    }
    for (key, values) in [
        ("ple.layer_multipliers", vec![1, 3]),
        ("ple.head_offsets", vec![0]),
        ("ple.head_vocab_sizes", vec![3]),
    ] {
        metadata.push((format!("deepseek41.{key}"), MetaValue::ArrayU64(values)));
    }
    metadata.push((
        "deepseek41.engram.token_map".into(),
        MetaValue::ArrayI32(vec![0, 1, 2]),
    ));
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("resource.gguf");
    let mut writer = GgufWriter::new(std::fs::File::create(&path).unwrap());
    writer.write_header(3, metadata.len() as u64).unwrap();
    for (key, value) in &metadata {
        writer.write_metadata_kv(key, value).unwrap();
    }
    writer
        .reserve_tensor_info("token_embd.weight", &[4, 4], GgmlType::F32)
        .unwrap();
    writer
        .reserve_tensor_info("output_norm.weight", &[4], GgmlType::BF16)
        .unwrap();
    writer
        .reserve_tensor_info(ENGRAM_TABLE_NAME, &[256, 3], GgmlType::BF16)
        .unwrap();
    writer.pad_to_alignment().unwrap();
    writer.stream_tensor_payload(0, &[0; 64]).unwrap();
    writer.stream_tensor_payload(1, &[0; 8]).unwrap();
    writer.stream_tensor_payload(2, &[0; 1536]).unwrap();
    writer.finalize().unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let gguf = if exclude_table {
        gguf.with_tensor_exclusions(&[ENGRAM_TABLE_NAME]).unwrap()
    } else {
        gguf
    };
    (directory, gguf)
}

fn policy() -> ResourcePolicy {
    ResourcePolicy {
        runtime_reserve_bytes: 128,
        os_reserve_bytes: 256,
        max_prefill_rows: 7,
        engram_workers: 3,
        engram_io_policy: EngramIoPolicy::Buffered,
    }
}

#[test]
fn header_consumer_counts_shared_kv_all_slots_and_exact_off_gpu_staging() {
    let (_directory, gguf) = fixture(true);
    let single = ResourcePlan::from_gguf(&gguf, 129, 1, policy()).unwrap();
    let four = ResourcePlan::from_gguf(&gguf, 129, 4, policy()).unwrap();
    assert_eq!(single.expanded_norm_bytes, 16); // independent F32 norm, original BF16 remains mapped
    assert_eq!(single.excluded_engram_bytes, 1536);
    assert_eq!(
        single.resident_body_bytes,
        crate::inference::gguf_storage::body_bytes(&gguf).unwrap()
    );
    assert_eq!(four.planned_kv_bytes, 4 * single.planned_kv_bytes);
    assert_eq!(
        single.planned_kv_bytes,
        4 * 128 * 512 * 2 + (64 + 129) * (512 + 128) * 2 + 2 * 2 * 512 * 4
    );
    assert_eq!(four.engram_staging_bytes, single.engram_staging_bytes); // aggregate-row owner, not one reader per slot
    let staging = EngramReader::planned_staging(EngramReaderConfig {
        max_selected_rows: 7,
        workers: 3,
        io_policy: EngramIoPolicy::Buffered,
    })
    .unwrap();
    assert_eq!(staging.worker_output_bytes, 9 * 256 * 2); // rounded per-worker capacity is charged
    assert_eq!(staging.worker_stack_reservation_bytes, 3 * 256 * 1024);
    assert_eq!(staging.selected_output_bytes, 7 * 256 * 2);
    assert!(
        single.engram_staging_bytes
            > u64::try_from(staging.including_worker_stacks_bytes()).unwrap()
    );
    let actual = EngramInputs::new(&gguf, 7, 3, EngramIoPolicy::Buffered).unwrap();
    assert_eq!(single.engram_staging_bytes, actual.staging_bytes() as u64);
    assert_eq!(
        single.scratch_basis,
        ScratchBasis::ProvisionalV41SyntheticCachePlan
    );
    assert!(single.prefill_scratch_bytes.is_some());
    let total = single.resident_body_bytes
        + single.expanded_norm_bytes
        + single.planned_kv_bytes
        + single.prefill_scratch_bytes.unwrap()
        + single.engram_staging_bytes
        + single.runtime_reserve_bytes;
    assert_eq!(single.known_required_bytes().unwrap(), total); // the table itself is not added
}

#[test]
fn header_and_staging_error_paths_refuse_before_mapping() {
    let (_directory, gguf) = fixture(false);
    assert!(ResourcePlan::from_gguf(&gguf, 129, 4, policy())
        .unwrap_err()
        .to_string()
        .contains("excluded"));
    let (_directory, gguf) = fixture(true);
    assert!(ResourcePlan::from_gguf(&gguf, 0, 4, policy()).is_err());
    assert!(ResourcePlan::from_gguf(&gguf, 513, 4, policy()).is_err());
    assert!(ResourcePlan::from_gguf(&gguf, 129, 0, policy()).is_err());
    let mut invalid = policy();
    invalid.engram_workers = 0;
    assert!(ResourcePlan::from_gguf(&gguf, 129, 4, invalid).is_err());
    invalid = policy();
    invalid.max_prefill_rows = super::super::engram::MAX_ENGRAM_CHUNK_TOKENS as u64 + 1;
    assert!(ResourcePlan::from_gguf(&gguf, 129, 4, invalid).is_err());
    invalid = policy();
    invalid.runtime_reserve_bytes = u64::MAX;
    let overflow = ResourcePlan::from_gguf(&gguf, 129, 4, invalid).unwrap();
    assert!(overflow.assess(&capacity(u64::MAX, 0, u64::MAX)).is_err());
    for config in [
        EngramReaderConfig {
            max_selected_rows: usize::MAX,
            workers: 1,
            io_policy: EngramIoPolicy::Buffered,
        },
        EngramReaderConfig {
            max_selected_rows: 7,
            workers: 8,
            io_policy: EngramIoPolicy::Buffered,
        },
    ] {
        assert!(EngramReader::planned_staging(config).is_err());
    }
}

#[test]
fn standard_policy_refuses_114_gib_body_on_128_gib_physical_limit() {
    let gib = 1_u64 << 30;
    // Exercise the production standard constructor's pure policy calculation
    // with a resolved window count; do not mutate or depend on process env.
    let policy =
        ResourcePolicy::with_resolved_windows(128 * gib, 128, 16, 4, EngramIoPolicy::Buffered)
            .unwrap();
    assert_eq!(policy.os_reserve_bytes, 27_487_790_695);
    assert_eq!(policy.runtime_reserve_bytes, 2 * gib);
    assert_eq!(128 * gib - policy.os_reserve_bytes, 109_951_162_777);
    let mut plan = plan();
    plan.architecture = "deepseek41";
    plan.resident_body_bytes = 114 * gib;
    plan.expanded_norm_bytes = gib;
    plan.planned_kv_bytes = 3 * gib;
    plan.prefill_scratch_bytes = Some(4 * gib); // synthetic accounting input
    plan.scratch_basis = ScratchBasis::ProvisionalV41SyntheticCachePlan;
    plan.engram_staging_bytes = gib / 8;
    plan.runtime_reserve_bytes = policy.runtime_reserve_bytes;
    plan.os_reserve_bytes = policy.os_reserve_bytes;
    let capacity = capacity(512 * gib, 0, 128 * gib);
    let assessment = plan.assess(&capacity).unwrap();
    assert_eq!(assessment.status, ResourceStatus::Insufficient);
    assert_eq!(assessment.binding_limit, Some(BindingLimit::PhysicalMemory));
    assert!(assessment.violates_physical && !assessment.violates_metal);
    assert_eq!(
        assessment.required_physical_bytes,
        124 * gib + gib / 8 + policy.os_reserve_bytes
    );
    assert!(plan.require_admission(&capacity).is_err());
    let report = plan.report(&capacity, None).unwrap();
    assert!(report.contains("Refusal: physical memory minus OS reserve is insufficient"));
    assert!(report.contains("resource fit does not authorize serving"));
}

#[test]
fn ledger_promises_exclude_no_other_owner_and_preserve_existing_components() {
    let plan = plan();
    let capacity = capacity(300, 11, 296).with_promises(60, 24).unwrap();
    let assessment = plan.assess(&capacity).unwrap();
    assert_eq!(assessment.status, ResourceStatus::Fits);
    assert_eq!(assessment.required_working_set_bytes, Some(300));
    assert_eq!(assessment.required_physical_bytes, 296);
    assert!(plan
        .require_admission(&self::capacity(299, 11, 296).with_promises(60, 24).unwrap())
        .is_err());
    assert!(plan
        .require_admission(&self::capacity(300, 11, 295).with_promises(60, 24).unwrap())
        .is_err());
    assert!(self::capacity(u64::MAX, 0, u64::MAX)
        .with_promises(u64::MAX, 1)
        .is_err());
}

#[test]
fn optional_0731_ownership_never_borrows_the_default_profile_fit() {
    for (glp, graft, persistence) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let mut plan = plan();
        let envelope = plan.envelope;
        plan.bind_profile(glp, graft, persistence).unwrap();
        assert_eq!(
            plan.envelope, envelope,
            "admission must not reduce requested context or slots"
        );
        assert_eq!((plan.resident_body_bytes, plan.planned_kv_bytes), (100, 20));
        assert!(matches!(
            plan.scratch_basis,
            ScratchBasis::Unbound0731Profile { .. }
        ));
        assert_eq!(
            plan.assess(&capacity(1000, 0, 1000)).unwrap().status,
            ResourceStatus::Unavailable
        );
        assert!(plan.require_admission(&capacity(1000, 0, 1000)).is_err());
        assert!(plan
            .report(&capacity(1000, 0, 1000), None)
            .unwrap()
            .contains("existing 0731 admission is not a measured fit claim"));
    }
}

#[test]
fn parsed_header_logical_weights_replace_norm_storage_and_exclude_engram() {
    let (_directory, gguf) = fixture(true);
    let weights = ResidentWeightPlan::from_gguf(&gguf).unwrap();
    // The GGUF has 64 encoded matrix bytes, an 8-byte BF16 norm replaced by
    // 16 F32 bytes, and 1536 CPU-only Engram bytes. Padding is not a weight.
    assert_eq!(weights.logical_resident_bytes, 80);
    assert_eq!(weights.expanded_norm_bytes, 16);
}

#[test]
fn shared_plan_report_requires_all_configured_flash1017_slots() {
    let (_directory, gguf) = fixture(true);
    let plan = ResourcePlan::from_gguf(&gguf, 129, 4, policy()).unwrap();
    let capacity = capacity(1 << 40, 0, 1 << 40);
    let one_slot = plan.planned_kv_bytes / 4;
    for budget in [one_slot - 1, one_slot, plan.planned_kv_bytes - 1] {
        let report = plan.report(&capacity, Some(budget)).unwrap();
        assert!(report.contains("V4.1 reserves all 4 slots at load"));
        assert!(!report.contains("admission remains demand-based"));
    }
    for budget in [None, Some(0), Some(plan.planned_kv_bytes)] {
        let report = plan.report(&capacity, budget).unwrap();
        assert!(!report.contains("Insufficient KV-cache budget"));
    }
    let below_one = plan.report(&capacity, Some(one_slot - 1)).unwrap();
    assert!(below_one.contains("V4.1 shared-source KV bytes per slot"));
    assert!(below_one.contains("resource fit does not authorize serving"));
}

#[test]
fn draft_reserves_each_slots_kv_and_restore_state_but_shares_weights_and_taps() {
    let (_directory, gguf) = fixture(true);
    let rings = 3 * 128 * 512 * 2;
    for (slots, max_prefill_rows) in (1..=4).flat_map(|slots| [(slots, 7), (slots, 2048)]) {
        let limits = ResourcePolicy {
            max_prefill_rows,
            ..policy()
        };
        let mut plan = ResourcePlan::from_gguf(&gguf, 129, slots, limits).unwrap();
        let base = plan.known_required_bytes().unwrap();
        let target = plan.shared_kv.unwrap();
        let per_slot = target.resident_bytes_per_slot + rings;
        let count = u64::from(slots);
        let rows = plan.envelope.prefill_rows.min(129 * count);
        let checkpoint = target.window_bytes + target.compressor_state_bytes + 3 * rings;
        let expected = base
            + 37
            + (rings + checkpoint) * count
            + rows * (3 * 5120 + 4) * 4
            + (count - 1) * (48 << 20)
            + if slots > 1 { count * (128 << 20) } else { 0 };
        plan.include_dspark(per_slot, 37, 5120).unwrap();
        assert_eq!(plan.kv_commitment_bytes().unwrap(), per_slot * count);
        assert_eq!(plan.known_required_bytes().unwrap(), expected);
        plan.require_admission(&capacity(expected, 0, 1 << 40))
            .unwrap();
        assert!(plan
            .require_admission(&capacity(expected, 1, 1 << 40))
            .is_err());
        assert!(plan.include_dspark(per_slot, 37, 5120).is_err());
    }
}

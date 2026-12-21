use super::*;
use half::f16;
use std::path::PathBuf;

struct Fixture {
    _directory: tempfile::TempDir,
    path: PathBuf,
    expected: Vec<bf16>,
}

fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

// A real GGUF v3, not a fabricated tensor source or decoder. Physical dimension
// order is [256, rows]; the public parser owns shape and wire-43 classification.
fn fixture(wire: u32, marker: Option<&str>, rows: &[Vec<u8>], expected: Vec<bf16>) -> Fixture {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("engram.gguf");
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&u64::from(marker.is_some()).to_le_bytes());
    if let Some(marker) = marker {
        string(&mut bytes, "deepseek41.engram.encoding");
        bytes.extend_from_slice(&8u32.to_le_bytes()); // GGUF string metadata
        string(&mut bytes, marker);
    }
    string(&mut bytes, ENGRAM_TABLE_NAME);
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&(ENGRAM_ROW_WIDTH as u64).to_le_bytes());
    bytes.extend_from_slice(&(rows.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&wire.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.resize(bytes.len().div_ceil(32) * 32, 0);
    for row in rows {
        bytes.extend_from_slice(row);
    }
    std::fs::write(&path, bytes).unwrap();
    Fixture {
        _directory: directory,
        path,
        expected,
    }
}

fn bf16_fixture() -> Fixture {
    let mut expected = Vec::new();
    let rows: Vec<_> = (0..5)
        .map(|row| {
            let mut bytes = Vec::new();
            for column in 0..ENGRAM_ROW_WIDTH {
                // Include infinities, signed zeros, subnormals and signaling
                // NaN payloads: BF16 storage is a bit-preserving contract.
                let bits = match column {
                    0 => 0x8000,
                    1 => 0x0001,
                    2 => 0x7f80,
                    3 => 0xff80,
                    4 => 0x7f81 + row,
                    _ => 0x3c00 + row * 256 + column as u16,
                };
                expected.push(bf16::from_bits(bits));
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
            bytes
        })
        .collect();
    fixture(30, None, &rows, expected)
}

fn open(fixture: &Fixture, excluded: bool) -> GgufFile {
    let gguf = GgufFile::open(&fixture.path).unwrap();
    if excluded {
        gguf.with_tensor_exclusions(&[ENGRAM_TABLE_NAME]).unwrap()
    } else {
        gguf
    }
}

fn reader(fixture: &Fixture, workers: usize, capacity: usize) -> EngramReader {
    EngramReader::new(
        &open(fixture, true),
        EngramReaderConfig {
            max_selected_rows: capacity,
            workers,
            io_policy: EngramIoPolicy::Buffered,
        },
    )
    .unwrap()
}

fn bits(values: &[bf16]) -> Vec<u16> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn expected_selection(fixture: &Fixture, rows: &[u64]) -> Vec<u16> {
    rows.iter()
        .flat_map(|&row| {
            let start = row as usize * ENGRAM_ROW_WIDTH;
            fixture.expected[start..start + ENGRAM_ROW_WIDTH]
                .iter()
                .map(|v| v.to_bits())
        })
        .collect()
}

fn install_hook(reader: &mut EngramReader) -> Arc<ReadHook> {
    let hook = Arc::new(ReadHook::default());
    Arc::get_mut(&mut reader.cancellation).unwrap().hook = Some(Arc::clone(&hook));
    hook
}

fn wait_at_boundary(hook: &ReadHook, readers: usize) {
    let (state, _) = hook
        .changed
        .wait_timeout_while(lock(&hook.state), std::time::Duration::from_secs(10), |s| {
            s.entered < readers
        })
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert!(
        state.entered >= readers,
        "only {} readers entered",
        state.entered
    );
}

#[test]
fn singleton_reuses_only_successful_reads_and_retires_before_prefill() {
    let fixture = bf16_fixture();
    let mut reader = reader(&fixture, 3, 8);
    let hook = install_hook(&mut reader);
    let budget = reader.staging_allocation();
    let ids = |r: &EngramReader| r.lanes.iter().filter_map(Lane::id).collect::<Vec<_>>();
    let first = &[0, 1, 2, 3, 4];
    let second = &[4, 3, 1, 3, 2, 0];
    for panic in [false, true] {
        let rows = reader.prefetch_flash1017(first, 1).unwrap().wait().unwrap();
        assert_eq!(bits(rows), expected_selection(&fixture, first));
        let parked = ids(&reader);
        assert_eq!(parked.len(), 3);
        let rows = reader
            .prefetch_flash1017(second, 1)
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(bits(rows), expected_selection(&fixture, second));
        assert_eq!(ids(&reader), parked);
        let block = &[2, 4, 2, 3, 1, 1, 0, 3];
        let rows = reader.prefetch_decode(block).unwrap().wait().unwrap();
        assert_eq!(bits(rows), expected_selection(&fixture, block));
        assert_eq!(ids(&reader), parked);
        assert_eq!(Arc::strong_count(&reader.cancellation), 1);
        {
            let mut state = lock(&hook.state);
            state.fail_next = !panic;
            state.panic_next = panic;
        }
        let err = reader
            .prefetch_flash1017(first, 1)
            .unwrap()
            .wait()
            .unwrap_err();
        if panic {
            assert!(matches!(err, EngramReadError::WorkerPanicked));
        } else {
            assert!(matches!(err, EngramReadError::Native(MlxError::IoError(_))));
        }
        assert!(ids(&reader).is_empty());
        assert_eq!(Arc::strong_count(&reader.cancellation), 1);
        assert!(reader.prepared_rows(first).is_none());
    }
    reader.prefetch_flash1017(first, 1).unwrap().wait().unwrap();
    let rows = reader
        .prefetch_flash1017(second, 2)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(bits(rows), expected_selection(&fixture, second));
    assert!(ids(&reader).is_empty());
    assert_eq!(reader.staging_allocation(), budget);
}

#[test]
fn gated_singleton_readers_exit_on_cancel_drop_or_forgotten_guard() {
    let fixture = bf16_fixture();
    let rows = &[4, 0, 2, 1];
    for action in ["cancel", "drop", "reuse", "destroy"] {
        let mut reader = reader(&fixture, 2, 8);
        let hook = install_hook(&mut reader);
        let cancel = Arc::downgrade(&reader.cancellation);
        reader.prefetch_flash1017(rows, 1).unwrap().wait().unwrap();
        {
            let mut state = lock(&hook.state);
            state.gate = true;
            state.entered = 0;
            state.offsets.clear();
        }
        let pending = reader.prefetch_flash1017(rows, 1).unwrap();
        wait_at_boundary(&hook, 2);
        match action {
            "cancel" => pending.cancel().unwrap(),
            "drop" => drop(pending),
            "reuse" => {
                std::mem::forget(pending);
                assert!(reader.gather(&[]).unwrap().is_empty());
            }
            _ => {
                std::mem::forget(pending);
                drop(reader);
                assert!(cancel.upgrade().is_none());
                continue;
            }
        }
        assert!(reader.lanes.iter().all(|lane| lane.id().is_none()));
        assert!(lock(&hook.state).offsets.is_empty());
        assert!(reader.prepared_rows(rows).is_none());
        assert_eq!(Arc::strong_count(&reader.cancellation), 1);
        lock(&hook.state).gate = false;
        let out = reader.prefetch_flash1017(rows, 1).unwrap().wait().unwrap();
        assert_eq!(bits(out), expected_selection(&fixture, rows));
    }
}

#[test]
fn singleton_partial_spawn_failure_cancels_the_gated_lane() {
    let fixture = bf16_fixture();
    let mut reader = reader(&fixture, 2, 8);
    let hook = install_hook(&mut reader);
    let rows = &[4, 0, 2, 1];
    {
        let mut state = lock(&hook.state);
        state.gate = true;
        state.spawns_left = Some(1);
    }
    assert!(matches!(
        reader.prefetch_flash1017(rows, 1),
        Err(EngramReadError::Io(_))
    ));
    assert!(reader.lanes.iter().all(|lane| lane.id().is_none()));
    assert_eq!(Arc::strong_count(&reader.cancellation), 1);
    assert!(reader.prepared_rows(rows).is_none());
    {
        let mut state = lock(&hook.state);
        assert_eq!(state.entered, 1);
        assert!(state.offsets.is_empty());
        state.gate = false;
    }
    let recovered = reader.prefetch_flash1017(rows, 1).unwrap().wait().unwrap();
    assert_eq!(bits(recovered), expected_selection(&fixture, rows));
}

#[test]
fn verification_extends_only_the_matching_seed_and_reads_each_row_once() {
    let fixture = bf16_fixture();
    let mut reader = reader(&fixture, 3, 8);
    let hook = install_hook(&mut reader);
    let rows = [4, 1, 4, 0, 1, 2, 0, 4];
    let seed = &rows[..3];
    reader.prefetch_decode(seed).unwrap().wait().unwrap();
    assert!(reader.prefetch_after_seed(&[1, 4, 4], 3).is_err());
    let job = reader.prefetch_after_seed(&rows, seed.len()).unwrap();
    assert_eq!(bits(job.wait().unwrap()), expected_selection(&fixture, &rows));
    assert_eq!(lock(&hook.state).offsets.len(), 4);
    assert_eq!(
        bits(reader.prepared_rows(&rows).unwrap()),
        expected_selection(&fixture, &rows)
    );

    for suffix in [&[][..], &[1, 4, 1][..]] {
        reader.prefetch_decode(seed).unwrap().wait().unwrap();
        let block = [seed, suffix].concat();
        let job = reader.prefetch_after_seed(&block, seed.len()).unwrap();
        assert_eq!(
            bits(job.wait().unwrap()),
            expected_selection(&fixture, &block)
        );
        assert_eq!(reader.cancellation.completed_reads.load(Ordering::Acquire), 0);
    }
    reader.prefetch_decode(seed).unwrap().wait().unwrap();
    drop(reader.prefetch_after_seed(&rows, seed.len()).unwrap());
    assert!(reader.prepared_rows(seed).is_none());
    reader.prefetch_decode(seed).unwrap().wait().unwrap();
    lock(&hook.state).fail_next = true;
    let job = reader.prefetch_after_seed(&rows, seed.len()).unwrap();
    assert!(job.wait().is_err());
    assert!(reader.prepared_rows(seed).is_none());
    assert!(reader.prepared_rows(&rows).is_none());
    assert_eq!(
        bits(reader.gather(&rows).unwrap()),
        expected_selection(&fixture, &rows)
    );
}

#[test]
fn sequential_layers_reuse_staging_only_after_a_successful_consumer() {
    let fixture = bf16_fixture();
    let mut reader = reader(&fixture, 2, 4);
    let hook = install_hook(&mut reader);
    let first = [2, 0, 2, 1];
    let next = [4, 3, 4, 3];
    let job = reader.prefetch(&first).unwrap();
    assert!(job.wait_then::<()>(&next, |_| anyhow::bail!("upload")).is_err());
    assert_eq!(lock(&hook.state).offsets.len(), 3);

    let job = reader.prefetch(&first).unwrap();
    let (saved, pending) = job
        .wait_then(&next, |rows| {
            lock(&hook.state).fail_next = true;
            Ok(bits(rows))
        })
        .unwrap();
    assert_eq!(saved, expected_selection(&fixture, &first));
    assert!(pending.wait().is_err());
    assert!(reader.prepared_rows(&next).is_none());

    let job = reader.prefetch(&first).unwrap();
    let (saved, pending) = job.wait_then(&next, |rows| Ok(bits(rows))).unwrap();
    assert_eq!(bits(pending.wait().unwrap()), expected_selection(&fixture, &next));
    assert_eq!(saved, expected_selection(&fixture, &first));
}

#[test]
fn striped_lead_preserves_ragged_repeats_and_next_upload_after_failure() {
    const N: usize = 16 * 1024 + 3;
    let payload = (0..N as u16)
        .map(|i| i.to_le_bytes().repeat(ENGRAM_ROW_WIDTH))
        .collect::<Vec<_>>();
    let fixture = fixture(30, None, &payload, Vec::new());
    let mut reader = reader(&fixture, 16, N + 6);
    let hook = install_hook(&mut reader);
    let mut rows = (0..N as u64).rev().collect::<Vec<_>>();
    rows.extend([0, 1, 2047, 2048, 16386, 16386]);
    lock(&hook.state).fail_next = true;
    assert!(reader.prefetch_lead(&rows).unwrap().wait().is_err());
    assert!(reader.prepared_rows(&rows).is_none());
    lock(&hook.state).offsets.clear();
    let job = reader.prefetch_lead(&rows).unwrap();
    let (_, next) = job
        .wait_then(&[99, 100, 99], |values| {
            assert_eq!(values.len(), rows.len() * ENGRAM_ROW_WIDTH);
            for (&id, row) in rows.iter().zip(values.chunks_exact(ENGRAM_ROW_WIDTH)) {
                assert!(row.iter().all(|value| value.to_bits() == id as u16));
            }
            assert_eq!(lock(&hook.state).offsets.len(), N);
            Ok(())
        })
        .unwrap();
    let actual = next
        .wait()
        .unwrap()
        .chunks_exact(ENGRAM_ROW_WIDTH)
        .map(|row| row[0].to_bits())
        .collect::<Vec<_>>();
    assert_eq!(actual, [99, 100, 99]);
}

#[test]
fn selection_order_duplicates_and_unique_sorted_physical_reads() {
    let fixture = bf16_fixture();
    let mut reader = reader(&fixture, 2, 12);
    let hook = install_hook(&mut reader);
    let rows = [4, 1, 4, 0, 3, 1, 2, 2];
    assert_eq!(
        bits(reader.gather(&rows).unwrap()),
        expected_selection(&fixture, &rows)
    );
    assert_eq!(
        bits(reader.prepared_rows(&rows).unwrap()),
        expected_selection(&fixture, &rows)
    );
    assert!(reader.prepared_rows(&rows[1..]).is_none());
    let mut reordered = rows;
    reordered.swap(0, 1);
    assert!(reader.prepared_rows(&reordered).is_none());
    let mut offsets = lock(&hook.state).offsets.clone();
    let original = offsets.clone();
    offsets.sort_unstable();
    let start = reader.source_range().start;
    let expected: Vec<_> = (0..5).map(|row| start + row * 512).collect();
    assert_eq!(
        offsets, expected,
        "duplicates must not issue duplicate physical reads"
    );
    // Scheduling across workers is deliberately unspecified. Each worker's
    // contiguous partition, however, must issue ascending preads.
    for partition in [&expected[..3], &expected[3..]] {
        let observed: Vec<_> = original
            .iter()
            .filter(|v| partition.contains(v))
            .copied()
            .collect();
        assert_eq!(observed, partition);
    }
    assert!(reader.gather(&[]).unwrap().is_empty());
    assert_eq!(
        bits(reader.gather(&[3]).unwrap()),
        expected_selection(&fixture, &[3])
    );
}

#[test]
fn flash1017_cancelled_bulk_partitions_do_not_leak_into_small_gathers() {
    let fixture = bf16_fixture();
    let mut reader = reader(&fixture, EngramReaderConfig::FLASH1017_WORKERS, 32);
    let hook = install_hook(&mut reader);
    let bulk = [4, 2, 0, 1, 3, 4, 1];
    let budget = reader.staging_allocation();
    for tokens in [2, 7, 2047, 2048, 8192] {
        {
            let mut state = lock(&hook.state);
            state.gate = true;
            state.entered = 0;
        }
        let cancelled = reader.prefetch_flash1017(&bulk, tokens).unwrap();
        // All five distinct rows must reach I/O even if every read stalls.
        wait_at_boundary(&hook, 5);
        drop(cancelled);
        assert!(reader.prepared_rows(&bulk).is_none());
        lock(&hook.state).gate = false;
        for (rows, count) in [(&[2, 1, 2][..], 1), (&bulk[..], tokens), (&[3, 0][..], 1)] {
            let result = reader.prefetch_flash1017(rows, count).unwrap().wait().unwrap();
            assert_eq!(bits(result), expected_selection(&fixture, rows));
        }
        assert_eq!(reader.staging_allocation(), budget);
    }
}

#[test]
fn all_native_layouts_decode_real_gguf_payloads() {
    // Expected scalars below come directly from the hand-constructed storage,
    // not the native decoder or a conversion routine.
    let mut fixtures = Vec::new();
    fixtures.push(bf16_fixture());
    let fp8 = [0x00u8, 0x80, 0x38, 0xb8, 0x01, 0x7e, 0x40, 0xc0];
    let fp8_values = [0.0f32, -0.0, 1.0, -1.0, 1.0 / 512.0, 448.0, 2.0, -2.0];
    let raw: Vec<_> = (0..256).map(|i| fp8[i % fp8.len()]).collect();
    let expected: Vec<_> = (0..256)
        .map(|i| bf16::from_f32(fp8_values[i % fp8.len()]))
        .collect();
    fixtures.push(fixture(
        43,
        Some("f8_e4m3"),
        &[raw.clone()],
        expected.clone(),
    ));
    let mut scaled = Vec::new();
    for chunk in raw.chunks_exact(32) {
        scaled.push(128); // E8M0 exponent +1: scale by two.
        scaled.extend_from_slice(chunk);
    }
    fixtures.push(fixture(
        43,
        Some("mxfp8"),
        &[scaled],
        expected
            .iter()
            .map(|v| bf16::from_f32(v.to_f32() * 2.0))
            .collect(),
    ));
    let mut q8 = Vec::new();
    let mut q8_expected = Vec::new();
    for _ in 0..8 {
        q8.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for i in 0..32i8 {
            let value = i - 16;
            q8.push(value as u8);
            q8_expected.push(bf16::from_f32(value as f32 * 0.5));
        }
    }
    fixtures.push(fixture(8, None, &[q8], q8_expected));
    let iq_values = [
        -127f32, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
        69.0, 89.0, 113.0,
    ];
    let mut iq = Vec::new();
    let mut iq_expected = Vec::new();
    for _ in 0..8 {
        iq.extend_from_slice(&f16::from_f32(0.25).to_le_bytes());
        iq.extend((0..16u8).map(|v| v | ((15 - v) << 4)));
        iq_expected.extend(iq_values.iter().map(|v| bf16::from_f32(v * 0.25)));
        iq_expected.extend(iq_values.iter().rev().map(|v| bf16::from_f32(v * 0.25)));
    }
    fixtures.push(fixture(20, None, &[iq], iq_expected));
    let mut q5 = Vec::new();
    q5.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
    q5.extend_from_slice(&f16::from_f32(0.25).to_le_bytes());
    q5.extend_from_slice(&[1; 8]);
    q5.extend_from_slice(&[0x11; 4]); // all eight scales and minima are one
    q5.extend_from_slice(&[0; 32]); // no fifth quant bits
    q5.extend_from_slice(&[0x21; 128]);
    fixtures.push(fixture(
        13,
        None,
        &[q5],
        (0..256)
            .map(|i| bf16::from_f32(if i % 64 < 32 { 0.25 } else { 0.75 }))
            .collect(),
    ));
    let mut q6 = vec![0x21; 128];
    q6.extend_from_slice(&[0xaa; 64]); // high bits 2: reconstructed values 1, 2
    q6.extend_from_slice(&[1; 16]);
    q6.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
    fixtures.push(fixture(
        14,
        None,
        &[q6],
        (0..256)
            .map(|i| bf16::from_f32(if i % 128 < 64 { 0.5 } else { 1.0 }))
            .collect(),
    ));
    for fixture in fixtures {
        let mut reader = reader(&fixture, 1, 4);
        let rows = [reader.row_count() - 1, 0, reader.row_count() - 1];
        assert_eq!(
            bits(reader.gather(&rows).unwrap()),
            expected_selection(&fixture, &rows)
        );
        assert_eq!(
            bits(reader.prefetch(&rows).unwrap().wait().unwrap()),
            expected_selection(&fixture, &rows)
        );
    }
}

#[test]
fn exclusion_capacity_and_late_invalid_row_refuse_before_io_or_output() {
    let fixture = bf16_fixture();
    assert!(matches!(
        EngramReader::new(&open(&fixture, false), EngramReaderConfig::default()),
        Err(EngramReadError::TableNotExcluded)
    ));
    let mut reader = reader(&fixture, 2, 4);
    let before = bits(reader.gather(&[2, 1]).unwrap());
    let hook = install_hook(&mut reader);
    let allocation = reader.staging_allocation();
    assert!(matches!(
        reader.prefetch(&[0, 1, 2, 3, 4]),
        Err(EngramReadError::Capacity { .. })
    ));
    assert!(matches!(
        reader.prefetch(&[0, 1, u64::MAX]),
        Err(EngramReadError::RowOutOfRange { index: 2, .. })
    ));
    assert!(matches!(
        reader.prefetch(&[4, 5]),
        Err(EngramReadError::RowOutOfRange { index: 1, .. })
    ));
    assert!(lock(&hook.state).offsets.is_empty());
    assert_eq!(bits(&reader.output[..2 * ENGRAM_ROW_WIDTH]), before);
    assert_eq!(reader.staging_allocation(), allocation);
    assert_eq!(
        bits(reader.gather(&[4, 0]).unwrap()),
        expected_selection(&fixture, &[4, 0])
    );
}

#[test]
fn retained_descriptor_survives_parser_drop_replacement_and_unlink() {
    let fixture = bf16_fixture();
    let gguf = open(&fixture, true);
    let mut reader = EngramReader::new(
        &gguf,
        EngramReaderConfig {
            max_selected_rows: 6,
            workers: 2,
            io_policy: EngramIoPolicy::Buffered,
        },
    )
    .unwrap();
    drop(gguf);
    let original = fixture.path.with_extension("retired");
    std::fs::rename(&fixture.path, &original).unwrap();
    std::fs::write(&fixture.path, b"not the original GGUF").unwrap();
    std::fs::remove_file(&original).unwrap();
    assert_eq!(
        bits(reader.gather(&[4, 0, 4]).unwrap()),
        expected_selection(&fixture, &[4, 0, 4])
    );
    std::fs::remove_file(&fixture.path).unwrap();
    assert_eq!(
        bits(reader.prefetch(&[1, 3]).unwrap().wait().unwrap()),
        expected_selection(&fixture, &[1, 3])
    );
}

#[test]
fn overlap_cancel_and_drop_join_every_gated_reader_and_allow_reuse() {
    let fixture = bf16_fixture();
    let mut reader = reader(&fixture, 3, 8);
    let hook = install_hook(&mut reader);
    lock(&hook.state).gate = true;
    let pending = reader.prefetch(&[4, 1, 3, 0, 2, 4]).unwrap();
    wait_at_boundary(&hook, 3);
    // Consumer work remains possible while the exclusive reader job is live.
    let expected = expected_selection(&fixture, &[4, 1, 3, 0, 2, 4]);
    {
        let mut state = lock(&hook.state);
        state.gate = false;
        hook.changed.notify_all();
    }
    assert_eq!(bits(pending.wait().unwrap()), expected);
    for drop_guard in [false, true] {
        {
            let mut state = lock(&hook.state);
            state.gate = true;
            state.entered = 0;
            state.offsets.clear();
        }
        let pending = reader.prefetch(&[4, 1, 3, 0, 2, 4]).unwrap();
        // No sleeps or scheduler races: every worker is held before pread.
        wait_at_boundary(&hook, 3);
        if drop_guard {
            drop(pending);
        } else {
            pending.cancel().unwrap();
        }
        assert!(reader.prepared_rows(&[4, 1, 3, 0, 2, 4]).is_none());
        assert!(
            lock(&hook.state).offsets.is_empty(),
            "cancel must prevent gated preads"
        );
        // Only the reader may retain the cancellation owner after joining.
        assert_eq!(Arc::strong_count(&reader.cancellation), 1);
        lock(&hook.state).gate = false;
        assert_eq!(
            bits(reader.gather(&[2, 4, 2]).unwrap()),
            expected_selection(&fixture, &[2, 4, 2])
        );
    }
}

#[test]
fn io_error_and_worker_panic_join_peers_and_keep_preallocated_reader_reusable() {
    let fixture = bf16_fixture();
    let mut reader = reader(&fixture, 3, 8);
    let hook = install_hook(&mut reader);
    let budget = reader.staging_allocation();
    for panic in [false, true] {
        let before = bits(reader.gather(&[2, 1]).unwrap());
        {
            let mut state = lock(&hook.state);
            state.fail_next = !panic;
            state.panic_next = panic;
        }
        let result = reader.prefetch(&[0, 1, 2, 3, 4]).unwrap().wait();
        if panic {
            assert!(matches!(result, Err(EngramReadError::WorkerPanicked)));
        } else {
            assert!(matches!(
                result,
                Err(EngramReadError::Native(MlxError::IoError(_)))
            ));
        }
        assert_eq!(bits(&reader.output[..2 * ENGRAM_ROW_WIDTH]), before);
        assert!(reader.prepared_rows(&[0, 1, 2, 3, 4]).is_none());
        assert!(reader.prepared_rows(&[2, 1]).is_none());
        assert_eq!(Arc::strong_count(&reader.cancellation), 1);
        assert_eq!(reader.staging_allocation(), budget);
        assert_eq!(
            bits(reader.gather(&[4, 1, 4, 0]).unwrap()),
            expected_selection(&fixture, &[4, 1, 4, 0])
        );
    }
}

#[test]
fn forgotten_prefetch_is_joined_before_owner_drop_or_next_batch() {
    let fixture = bf16_fixture();
    for drop_owner in [false, true] {
        let mut reader = reader(&fixture, 2, 8);
        let hook = install_hook(&mut reader);
        let cancellation = Arc::downgrade(&reader.cancellation);
        lock(&hook.state).gate = true;
        let pending = reader.prefetch(&[4, 0, 2, 1]).unwrap();
        wait_at_boundary(&hook, 2);
        std::mem::forget(pending);
        if drop_owner {
            drop(reader);
            assert!(
                cancellation.upgrade().is_none(),
                "owner drop must join all readers"
            );
        } else {
            // An empty next batch cancels the forgotten work without starting
            // new gated reads, then the same fixed buffers serve real rows.
            assert!(reader.gather(&[]).unwrap().is_empty());
            assert!(lock(&hook.state).offsets.is_empty());
            lock(&hook.state).gate = false;
            assert_eq!(
                bits(reader.gather(&[1, 4]).unwrap()),
                expected_selection(&fixture, &[1, 4])
            );
        }
    }
}

#[test]
fn physical_short_read_returns_no_partial_success_and_joins_before_reuse() {
    let fixture = bf16_fixture();
    let mut reader = reader(&fixture, 3, 8);
    let before = bits(reader.gather(&[1, 0]).unwrap());
    // Same-inode mutation is unsupported input, but a disappearing payload
    // must still produce an I/O error, join all readers and leave the owner
    // reusable for rows whose complete bytes remain in the retained file.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&fixture.path)
        .unwrap()
        .set_len(reader.source_range().end - 256)
        .unwrap();
    assert!(matches!(
        reader.prefetch(&[0, 4, 2, 3]).unwrap().wait(),
        Err(EngramReadError::Native(MlxError::IoError(_)))
    ));
    assert_eq!(bits(&reader.output[..2 * ENGRAM_ROW_WIDTH]), before);
    assert_eq!(
        bits(reader.gather(&[3, 0, 3]).unwrap()),
        expected_selection(&fixture, &[3, 0, 3])
    );
}

#[test]
fn explicit_io_policy_and_fixed_allocation_cover_rounded_worker_capacity() {
    let fixture = bf16_fixture();
    let gguf = open(&fixture, true);
    let config = EngramReaderConfig {
        max_selected_rows: 7,
        workers: 3,
        io_policy: EngramIoPolicy::NoCache,
    };
    #[cfg(target_os = "macos")]
    {
        let mut reader = EngramReader::new(&gguf, config).unwrap();
        assert_eq!(reader.config().io_policy, EngramIoPolicy::NoCache);
        assert_eq!(
            bits(reader.gather(&[3, 0]).unwrap()),
            expected_selection(&fixture, &[3, 0])
        );
        let allocation = reader.staging_allocation();
        assert_eq!(allocation.selected_output_bytes, 7 * 256 * 2);
        assert_eq!(allocation.worker_output_bytes, 9 * 256 * 2);
        assert_eq!(allocation.worker_row_ids_bytes, 9 * 8);
        assert_eq!(
            allocation.native_workspace_bytes,
            3 * size_of::<GgufRowWorkspace>()
        );
    }
    #[cfg(not(target_os = "macos"))]
    assert!(matches!(
        EngramReader::new(&gguf, config),
        Err(EngramReadError::NoCacheUnsupported)
    ));
    for config in [
        EngramReaderConfig {
            max_selected_rows: 0,
            workers: 1,
            io_policy: EngramIoPolicy::Buffered,
        },
        EngramReaderConfig {
            max_selected_rows: 8,
            workers: 0,
            io_policy: EngramIoPolicy::Buffered,
        },
        EngramReaderConfig {
            max_selected_rows: 8,
            workers: 9,
            io_policy: EngramIoPolicy::Buffered,
        },
        EngramReaderConfig {
            max_selected_rows: usize::MAX,
            workers: 1,
            io_policy: EngramIoPolicy::Buffered,
        },
    ] {
        assert!(matches!(
            EngramReader::new(&gguf, config),
            Err(EngramReadError::InvalidConfig(_))
        ));
    }
}

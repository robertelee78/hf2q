use super::super::cache::{self, Backend, Payload, Precision, Request, Stream};
use super::*;
use crate::input::config_parser::qwen4::{IMAGE_ID, VIDEO_ID};
use std::os::unix::fs::FileExt;

fn token(at: usize, id: u32) -> Token {
    Token {
        id,
        absolute: at as u32,
        rope: [at as u32; 3],
        segment: 0,
        valid: true,
    }
}

fn hash(sizes: [u64; HEADS]) -> Hash {
    let mut next = 0;
    let offsets = sizes.map(|size| {
        let start = next;
        next += size;
        start
    });
    Hash {
        multipliers: [23703573157769, 20109073645365, 8052911324071],
        offsets,
        sizes,
    }
}

pub(crate) fn tiny() -> Result<Descriptor> {
    let hash = hash([
        97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
    ]);
    let file = tempfile::tempfile()?;
    let start = 173;
    let rows = 2560;
    let data: Vec<u16> = (0..rows).map(|row| 0x8000 | row as u16).collect();
    file.write_all_at(bytemuck::cast_slice(&data), start)?;
    Ok(Descriptor {
        file,
        start,
        hash,
        rows,
        width: 1,
        codec: GgmlType::BF16,
        identity: [2; 32],
    })
}

#[test]
fn q8_table_strided_preads_round_once_and_charge_packed_bytes() -> Result<()> {
    let mut d = tiny()?;
    d.codec = GgmlType::Q8_0;
    d.width = 128;
    d.rows = 16;
    d.hash = hash([1; HEADS]);
    let cancel = AtomicBool::new(false);
    let e = Envelope {
        tokens: 1,
        boundaries: 1,
        ..envelope()
    };
    for placement in [Placement::Cpu, Placement::Gpu] {
        let error = d.load(placement, e, None, &cancel).err().unwrap();
        assert_eq!(
            error
                .downcast_ref::<admission::UnsupportedPlacement>()
                .unwrap()
                .0,
            placement
        );
    }
    let mut expected = Vec::new();
    let mut encoded = Vec::new();
    for i in 1..=64 {
        let scale = half::f16::from_bits(0x3000 + i);
        encoded.extend(scale.to_le_bytes());
        for q in -16i8..16 {
            encoded.push(q as u8);
            expected.push(half::bf16::from_f32(scale.to_f32() * f32::from(q)).to_bits());
        }
    }
    d.file.write_all_at(&encoded, d.start)?;
    let mut reader = d.load(Placement::SsdPrefetch, e, None, &cancel)?;
    assert_eq!(reader.charge().artifact_bytes, 16 * 136);
    let mut id = cache::tests::identity();
    id.model_set = d.identity;
    id.native_mtp = None;
    id.precision = Precision::Bf16;
    let slot = Cache::allocate(
        cache::tests::isolated(&id, true)?,
        1,
        Backend::Host,
        16 << 20,
    )?;
    let tokens = [token(0, 7)];
    let batch = reader.gather(&slot, &tokens, &cancel, || Ok(()))?;
    assert_eq!(batch.bf16_bits(), expected);
    assert_eq!(batch.timing().selected_bytes, 16 * 256);
    assert_eq!(batch.timing().pread_payload_bytes, 16 * 136);
    d.file
        .write_all_at(&0x7c00u16.to_le_bytes(), d.start + 136)?;
    assert!(reader.gather(&slot, &tokens, &cancel, || Ok(())).is_err());
    Ok(())
}

fn envelope() -> Envelope {
    Envelope {
        budget: Budget {
            unified: 4 << 20,
            metal: 4 << 20,
            buffer: 1 << 20,
            page: 16384,
            registry: None,
        },
        tokens: 24,
        boundaries: 12,
        precision: Precision::Bf16,
    }
}

fn cache() -> Result<Cache> {
    let mut id = cache::tests::identity();
    id.model_set = [2; 32];
    id.native_mtp = None;
    id.packed = true;
    let plan = cache::tests::tiny(&id)?;
    Cache::allocate(plan, 32, Backend::Host, 1 << 20)
}

fn other<'a>(_: usize, request: Request) -> Result<Payload<'a>> {
    Ok(Payload::Host(
        &[0; 8192][..request.rows * request.plane.row_bytes],
    ))
}

#[test]
fn real_primes_reproduce_reviewed_original_media_ids() -> Result<()> {
    let hash = hash([
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223,
        10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
    ]);
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/fixtures");
    let recipe: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("adr069-oracle.json"))?)?;
    let review: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("adr069-oracle-review.json"))?)?;
    let ids: Vec<u32> = serde_json::from_value(recipe["ids"].clone())?;
    let tokens: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| token(i, id))
        .collect();
    let mut rows = vec![[0; HEADS]; ids.len()];
    hash.select(Cursor::default(), &tokens, &mut rows)?;
    for (id, name) in [
        (IMAGE_ID, "first_image_rows"),
        (VIDEO_ID, "first_video_rows"),
    ] {
        let i = ids.iter().position(|&n| n == id).unwrap();
        assert_eq!(serde_json::json!(rows[i]), review["witnesses"][name]);
    }
    Ok(())
}

#[test]
fn invalid_ids_offsets_device_and_unadmitted_storage_are_refused() -> Result<()> {
    let mut d = tiny()?;
    d.hash.offsets[9] += 1;
    assert!(d.hash.extent().is_err());
    d.hash.offsets[9] -= 1;
    let stop = AtomicBool::new(false);
    let mut e = envelope();
    for placement in Placement::ALL {
        let cost = d.charge(placement, e)?;
        if placement == Placement::SsdPrefetch {
            assert_eq!(cost.cached_file_pages_bytes, e.budget.page);
            assert_eq!(
                cost.unified_bytes,
                cost.staging_pages_bytes
                    + cost.worker_stack_and_guard_bytes
                    + cost.file_window_bytes
                    + e.budget.page
            );
        }
        let exact = e.budget.cap(cost.unified_bytes, cost.metal_bytes);
        d.admit(placement, Envelope { budget: exact, ..e })?;
        let short = exact.cap(cost.unified_bytes - 1, cost.metal_bytes);
        assert!(d.admit(placement, Envelope { budget: short, ..e }).is_err());
    }
    assert!(d.load(Placement::Gpu, e, None, &stop).is_err());
    let gpu = d.charge(Placement::Gpu, e)?;
    e.budget.buffer = gpu.max_buffer_bytes - 1;
    assert!(d.admit(Placement::Gpu, e).is_err());
    let mut reader = d.load(Placement::Cpu, e, None, &stop)?;
    let slot = cache()?;
    for ids in [vec![], vec![token(0, 248320)], vec![token(0, 1); 25]] {
        assert!(reader
            .gather(&slot, &ids, &stop, || panic!("invalid input reached layer"))
            .is_err());
    }
    drop(reader);
    d.identity[0] ^= 1;
    let mut foreign = d.load(Placement::Cpu, e, None, &stop)?;
    assert!(foreign
        .gather(&slot, &[token(0, 3)], &stop, || panic!())
        .is_err());
    Ok(())
}

#[test]
fn cached_file_budget_counts_straddling_rows() -> Result<()> {
    let mut d = tiny()?;
    d.width = 128;
    d.rows = 10_000_000;
    let e = envelope();
    let pages = e.tokens * HEADS * e.budget.page;
    for (start, expected) in [(256, pages), (257, 2 * pages)] {
        d.start = start;
        let cost = d.charge(Placement::SsdPrefetch, e)?;
        assert_eq!(cost.cached_file_pages_bytes, expected);
        assert_eq!(cost.file_window_bytes, HEADS * 2 * e.budget.page);
        let per_worker = admission::STACK + e.budget.page;
        assert!(cost.worker_stack_and_guard_bytes >= HEADS * per_worker);
        assert!(d.admit(Placement::SsdPrefetch, e).is_err());
    }
    Ok(())
}

#[test]
fn measured_selection_requires_complete_matched_cells() -> Result<()> {
    let d = tiny()?;
    let e = envelope();
    let mut samples = Vec::new();
    for (p, ns) in [
        (Placement::Cpu, 70),
        (Placement::Gpu, 60),
        (Placement::SsdPrefetch, 80),
    ] {
        samples.push(Measurement {
            charge: d.admit(p, e)?,
            workload: [1; 32],
            calibration_ns: [[ns; 6]; 2],
            combined_ns: [ns; 6],
        });
    }
    assert!(Comparison::measured(&d, e, &samples[..2]).is_err());
    assert_eq!(
        Comparison::measured(&d, e, &samples)?.winner(),
        Some(Placement::Gpu)
    );
    let stop = AtomicBool::new(false);
    for trials in [[60; 6], [40, 70, 40, 70, 40, 70], [40, 50, 40, 50, 40, 50]] {
        samples[2].combined_ns = trials;
        let result = Comparison::measured(&d, e, &samples)?;
        assert_eq!(result.winner(), None);
        assert!(result.load(&d, e, [1; 32], None, &stop).is_err());
    }
    samples[2].combined_ns.fill(40);
    samples[0].calibration_ns[1].fill(72);
    assert_eq!(Comparison::measured(&d, e, &samples)?.winner(), None);
    samples[0].calibration_ns[1].fill(70);
    let result = Comparison::measured(&d, e, &samples)?;
    assert_eq!(result.winner(), Some(Placement::SsdPrefetch));
    assert_eq!(
        result.load(&d, e, [1; 32], None, &stop)?.charge(),
        samples[2].charge
    );
    assert!(result.load(&d, e, [2; 32], None, &stop).is_err());
    samples[0].calibration_ns[0][3] = 0;
    assert!(Comparison::measured(&d, e, &samples).is_err());
    samples[0].calibration_ns[0][3] = 70;
    samples[1].workload[0] ^= 1;
    assert!(Comparison::measured(&d, e, &samples).is_err());
    Ok(())
}

#[test]
fn shifted_lookback_eos_padding_segment_and_rejection_are_independent() -> Result<()> {
    let d = tiny()?;
    let mut slot = cache()?;
    let stop = AtomicBool::new(false);
    let ids = [
        3, IMAGE_ID, VIDEO_ID, 4, EOS, 2, 248046, 19, 7, 6, 9, 14, 21, 33, 8, 3,
    ];
    let mut input: Vec<_> = ids
        .into_iter()
        .enumerate()
        .map(|(i, id)| token(i, id))
        .collect();
    input[12].valid = false;
    input[15].segment = 2;
    let norm: Vec<u16> = (0..ids.len() * 64).map(|i| i as u16 + 1).collect();
    let norm: &[u8] = bytemuck::cast_slice(&norm);
    let mut reader = d.load(Placement::Cpu, envelope(), None, &stop)?;
    let batch = reader.gather(&slot, &input, &stop, || Ok(()))?;
    // Independent per-head direct expansion: no streaming cursor or shared
    // rolling helper. Current EOS retains its past; pad hashes as EOS.
    let mut prior = Vec::new();
    for (i, t) in input.iter().enumerate() {
        if i > 0 && input[i - 1].segment != t.segment {
            prior.clear();
        }
        let id = if t.valid { t.id } else { EOS };
        for h in 0..HEADS {
            let mut mixed = 0u128;
            for j in 0..2 + h / 8 {
                let raw = if j == 0 {
                    id
                } else {
                    prior.iter().rev().nth(j - 1).copied().unwrap_or(EOS)
                };
                mixed ^= u128::from(raw) * u128::from(d.hash.multipliers[j]);
            }
            let expected =
                d.hash.sizes[..h].iter().sum::<u64>() + (mixed % d.hash.sizes[h] as u128) as u64;
            assert_eq!(batch.hashes()[i][h], expected, "token={i} head={h}");
            assert_eq!(batch.bf16_bits()[i * HEADS + h], 0x8000 | expected as u16);
        }
        if id == EOS {
            prior.clear()
        } else {
            prior.push(id)
        }
    }
    let expected = batch.hashes().to_vec();
    batch
        .roll(&slot, norm, &[3, 8, 11, 16])?
        .prepare(&mut slot, &[], 1 << 20, 11, other)?
        .publish();
    assert_eq!(slot.progress().target.lookback, [6, 9]);
    assert_eq!(
        slot.positions(Stream::Target)?
            .collect::<Result<Vec<_>>>()?,
        &input[..11]
    );
    assert_eq!(
        slot.read(Component::PleHashes)?,
        bytemuck::cast_slice::<_, u8>(&expected[..11])
    );
    let tail = slot.read(Component::PleConvolution)?;
    for ch in 0..64 {
        for lag in 0..9 {
            let at = (ch * 9 + lag) * 2;
            let src = ((lag + 2) * 64 + ch) * 2;
            assert_eq!(&tail[at..at + 2], &norm[src..src + 2]);
        }
    }
    let batch = reader.gather(&slot, &input[11..], &stop, || Ok(()))?;
    assert_eq!(batch.hashes(), &expected[11..]);
    batch
        .roll(&slot, &norm[11 * 128..], &[4, 5])?
        .prepare(&mut slot, &[], 1 << 20, 4, other)?
        .publish();
    // Padding consumes a position and hash, never a learned activation.
    let tail = slot.read(Component::PleConvolution)?;
    for (tap, row) in [5, 6, 7, 8, 9, 10, 11, 13, 14].into_iter().enumerate() {
        assert_eq!(&tail[tap * 2..tap * 2 + 2], &norm[row * 128..row * 128 + 2]);
    }
    let batch = reader.gather(&slot, &input[15..], &stop, || Ok(()))?;
    assert!(batch.history(&slot)?.is_empty());
    batch
        .roll(&slot, &norm[15 * 128..], &[1])?
        .prepare(&mut slot, &[], 1 << 20, 1, other)?
        .publish();
    assert_eq!(slot.progress().target.lookback, [EOS, 3]);
    let tail = slot.read(Component::PleConvolution)?;
    for (c, row) in tail.chunks_exact(18).enumerate() {
        assert_eq!(&row[..16], &[0; 16]);
        assert_eq!(&row[16..], &norm[15 * 128 + c * 2..15 * 128 + c * 2 + 2]);
    }
    Ok(())
}

#[test]
fn partial_parallel_table_read_does_not_poison_retry() -> Result<()> {
    let d = tiny()?;
    let mut e = envelope();
    // Five table pages, so neither window splits equally among readers.
    e.budget.page = 1024;
    let cancel = AtomicBool::new(false);
    let mut reader = d.load(Placement::SsdPrefetch, e, None, &cancel)?;
    let slot = cache()?;
    let ticket = slot.ticket();
    let tokens = [token(0, IMAGE_ID), token(1, VIDEO_ID), token(2, 7)];
    let end = d.file.metadata()?.len();
    let mut tail = vec![0u8; (end - d.start) as usize / 2];
    let at = end - tail.len() as u64;
    d.file.read_exact_at(&mut tail, at)?;
    d.file.set_len(at)?;
    for n in [3, 1] {
        assert!(reader
            .gather(&slot, &tokens[..n], &cancel, || Ok(()))
            .is_err());
        assert_eq!(ticket, slot.ticket());
    }
    d.file.write_all_at(&tail, at)?;
    for n in [3, 1] {
        let batch = reader.gather(&slot, &tokens[..n], &cancel, || Ok(()))?;
        for (&id, &bits) in batch.hashes().as_flattened().iter().zip(batch.bf16_bits()) {
            assert_eq!(bits, 0x8000 | id as u16);
        }
    }
    Ok(())
}

#[test]
fn descriptor_survives_replacement_and_cancel_retry_does_not_publish() -> Result<()> {
    let mut d = tiny()?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("table");
    let mut out = File::create(&path)?;
    std::io::copy(&mut d.file, &mut out)?;
    d.file = File::open(&path)?;
    std::fs::remove_file(&path)?;
    std::fs::write(path, [0; 8])?;
    let mut slot = cache()?;
    let before = slot.ticket();
    let cancel = AtomicBool::new(false);
    let tokens = [token(0, IMAGE_ID), token(1, VIDEO_ID)];
    let mut reader = d.load(Placement::SsdPrefetch, envelope(), None, &cancel)?;
    for n in [2, 1] {
        assert!(reader
            .gather(&slot, &tokens[..n], &cancel, || {
                cancel.store(true, Ordering::Release);
                Ok(())
            })
            .is_err());
        cancel.store(false, Ordering::Release);
        assert!(reader
            .gather(&slot, &tokens[..n], &cancel, || anyhow::bail!(
                "failed layer"
            ))
            .is_err());
        assert_eq!(before, slot.ticket());
    }
    let norm = [1; 256];
    for keep in [0, 1] {
        let batch = reader.gather(&slot, &tokens, &cancel, || Ok(()))?;
        for (&id, &bits) in batch.hashes().as_flattened().iter().zip(batch.bf16_bits()) {
            assert_eq!(bits, 0x8000 | id as u16);
        }
        let pending = batch.roll(&slot, &norm, &[1, 2])?;
        let result = pending.prepare(&mut slot, &[], 1 << 20, keep, |step, r| {
            if step == 1 && keep == 0 {
                cancel.store(true, Ordering::Release)
            }
            other(step, r)
        });
        if keep == 0 {
            assert!(result.is_err());
            drop(result);
            assert_eq!(slot.ticket(), before);
            assert!(slot.read(Component::PleConvolution)?.is_empty());
            cancel.store(false, Ordering::Release);
        } else {
            result?.publish()
        }
    }
    assert_eq!(slot.progress().target.lookback, [EOS, IMAGE_ID]);
    Ok(())
}

#[test]
fn wrong_history_foreign_ticket_and_interior_cuts_are_atomic() -> Result<()> {
    let d = tiny()?;
    let mut slot = cache()?;
    let mut sibling = cache()?;
    let ticket = slot.ticket();
    let cancel = AtomicBool::new(false);
    let mut reader = d.load(Placement::Cpu, envelope(), None, &cancel)?;
    let tokens = [token(0, VIDEO_ID), token(1, EOS), token(2, IMAGE_ID)];
    let normalized = [7; 3 * 128];
    for bad in [&[][..], &[0, 3], &[2, 2, 3], &[3, 1], &[1, 2]] {
        let input = reader.gather(&slot, &tokens, &cancel, || Ok(()))?;
        assert!(input.roll(&slot, &normalized, bad).is_err());
    }
    let input = reader.gather(&slot, &tokens, &cancel, || Ok(()))?;
    assert!(input.roll(&slot, &normalized[1..], &[3]).is_err());
    let input = reader.gather(&slot, &tokens, &cancel, || Ok(()))?;
    assert!(input
        .roll(&slot, &normalized, &[3])?
        .prepare(&mut sibling, &[], 1 << 20, 3, other)
        .is_err());
    let input = reader.gather(&slot, &tokens, &cancel, || Ok(()))?;
    assert!(input
        .roll(&slot, &normalized, &[3])?
        .prepare(&mut slot, &[], 1 << 20, 2, other)
        .is_err());
    let input = reader.gather(&slot, &tokens, &cancel, || Ok(()))?;
    assert!(input
        .roll(&slot, &normalized, &[1, 3])?
        .prepare(&mut slot, &[], 1 << 20, 1, |i, r| {
            ensure!(i == 0, "later producer failed");
            other(i, r)
        })
        .is_err());
    assert_eq!(slot.ticket(), ticket);
    assert!(slot.read(Component::PleHashes)?.is_empty());
    assert!(sibling.read(Component::PleConvolution)?.is_empty());
    Ok(())
}

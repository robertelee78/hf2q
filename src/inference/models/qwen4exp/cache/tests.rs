use super::*;
use anyhow::{bail, Result};
use sha2::{Digest, Sha256};

mod archive;

pub(crate) fn identity() -> Identity {
    Identity {
        conversation: [1; 32],
        generation: 7,
        model_set: [2; 32],
        profile: [3; 32],
        tokenizer: [4; 32],
        encoding: [5; 32],
        media: None,
        numerics: [6; 32],
        precision: Precision::Bf16,
        sampling: [7; 32],
        native_mtp: None,
        external_draft: None,
        steering: Vec::new(),
        graft: None,
        extensions: Vec::new(),
        packed: false,
    }
}

// B2 has the same physical C1 layer plan through its first decoder group.
// Use the production planner, allocator, mutation and hydration paths.
pub(crate) fn tiny(binding: &Identity) -> Result<Plan> {
    Plan::build(
        binding,
        plan::Geometry {
            layers: 4,
            kv_heads: 1,
            head: 32,
            index: 16,
            rotary: 8,
            value_heads: 4,
            key_dim: 8,
            value_dim: 8,
            channels: 64,
            streams_width: 64,
        },
    )
}

// Only the actual producers in an isolated real-width probe participate in
// publication. Never manufacture updates for missing layers.
pub(crate) fn isolated(binding: &Identity, with_delta: bool) -> Result<Plan> {
    use Component::*;
    let mut plan = Plan::new(binding)?;
    plan.planes = plan
        .planes
        .iter()
        .copied()
        .filter(|p| match p.component {
            Positions(Stream::Target) | Keys(3) | Values(3) | Pools(3) | RawTail(3) => true,
            PleHashes | PleConvolution | Convolution(1) | Recurrent(1) => with_delta,
            _ => false,
        })
        .collect();
    plan.fingerprint =
        Sha256::digest(serde_json::to_vec(&(plan.fingerprint, plan.planes()))?).into();
    Ok(plan)
}

fn token(i: u32) -> Token {
    Token {
        id: i + 42,
        absolute: i,
        rope: [i; 3],
        valid: true,
        segment: 0,
    }
}

fn allocated(plan: &Plan, rows: usize) -> Result<Cache> {
    Cache::allocate(
        plan.clone(),
        rows,
        Backend::Host,
        plan.bytes(rows, false)?.host,
    )
}

fn payload(request: Request, pattern: &[u8]) -> Result<Payload<'_>> {
    let size = request.rows * request.plane.row_bytes;
    let data = match request.plane.component {
        Component::RawTail(_) | Component::PleHashes => &[0u8; 8192][..size],
        _ => &pattern[..size],
    };
    Ok(Payload::Host(data))
}

fn append(cache: &mut Cache, rows: &[Token], draft: &[Token], byte: u8) -> Result<usize> {
    let data = [byte; 8192];
    let mut tx = cache.transaction(cache.ticket(), usize::MAX)?;
    tx.stage(rows, draft, |r| payload(r, &data))?;
    let n = tx.pending_bytes();
    tx.prepare(rows.len())?.publish();
    Ok(n)
}

#[test]
fn physical_layout_charges_every_decoder_and_native_state() -> Result<()> {
    let mut id = identity();
    let plan = Plan::new(&id)?;
    let rows = 17;
    let state = 30 * (32 * 128 * 128 * 4 + 8192 * 4 * 2) + 8192 * 9 * 2;
    let qsa = 2 * rows * 2 * 256 * 2 + 5 * 128 * 2 + 4 * (128 + 2 * 64) * 2;
    assert_eq!(
        plan.bytes(rows, true)?,
        Bytes {
            host: rows * (28 + 16 * 8),
            device: state + 10 * qsa
        }
    );
    id.native_mtp = Some([22; 32]);
    let native = Plan::new(&id)?;
    assert_eq!(
        native.bytes(rows, true)?,
        Bytes {
            host: rows * (56 + 16 * 8),
            device: state + 11 * qsa + 2 * 8192 * 2
        }
    );
    assert!(native
        .planes()
        .iter()
        .any(|p| p.component == Component::Keys(40) && p.stream == Stream::Mtp));
    assert!(native.bytes(0, false).is_err());
    assert!(native.bytes(1_048_577, false).is_err());
    assert_eq!(
        native.bytes(1_048_576, true)?.device,
        state + 11 * (2 * 1_048_576 * 2 * 256 * 2 + 262144 * 128 * 2 + 4 * 256 * 2) + 2 * 8192 * 2
    );
    Ok(())
}

#[test]
fn packed_padding_original_ids_and_independent_mtp_lengths() -> Result<()> {
    let mut id = identity();
    id.packed = true;
    id.native_mtp = Some([11; 32]);
    let plan = tiny(&id)?;
    let mut slot = allocated(&plan, 8)?;
    let mut rows: Vec<_> = (0..8).map(token).collect();
    rows[0].valid = false;
    rows[1].id = 248056;
    rows[2].id = 248057;
    rows[2].rope = [1, 2, 1];
    rows[3].id = 248044;
    append(&mut slot, &rows[..4], &rows[1..3], 0x31)?;
    let p = slot.progress();
    assert_eq!(p.target.phase(), 3);
    assert_eq!(p.target.complete(), 0);
    assert_eq!(p.target.lookback, [248057, 248044]);
    assert_eq!(p.mtp.lookback, [248056, 248057]);
    assert_eq!(p.mtp.phase(), 2);
    assert_eq!(p.mtp.next_absolute, 3);
    assert_eq!(slot.read(Component::Keys(4))?.len(), 2 * 32 * 2);
    assert_eq!(slot.read(Component::Keys(3))?.len(), 4 * 32 * 2);
    for row in &mut rows[4..] {
        row.segment = 9;
        row.rope = [row.absolute - 4; 3];
    }
    append(&mut slot, &rows[4..], &[], 0x42)?;
    let progress = slot.progress();
    assert_eq!(progress.mtp, p.mtp);
    assert_eq!(progress.target.first_group, 1);
    assert_eq!(progress.target.complete(), 2);
    assert_eq!(progress.target.phase(), 0);
    assert_eq!(progress.target.rope_delta(), -4);
    assert_eq!(slot.read(Component::MtpHidden)?, &[0x31; 128]);
    let image = slot.snapshot(slot.image_bytes()?)?;
    let mut restart = allocated(&plan, 8)?;
    restart.restore(image.key, &image.bytes)?;
    assert_eq!(restart.progress(), progress);
    assert_eq!(
        restart
            .positions(Stream::Target)?
            .collect::<Result<Vec<_>>>()?,
        rows
    );
    assert_eq!(restart.snapshot(usize::MAX)?.bytes, image.bytes);
    Ok(())
}

#[test]
fn hostile_fill_cancel_failure_and_ancestor_rebranch() -> Result<()> {
    let mut binding = identity();
    binding.extensions = [
        Auxiliary::Grammar,
        Auxiliary::Penalties,
        Auxiliary::StopParser,
        Auxiliary::TargetRng,
        Auxiliary::DraftRng,
        Auxiliary::ExternalDraft,
        Auxiliary::Capture,
        Auxiliary::Modifier,
    ]
    .into_iter()
    .enumerate()
    .map(|(i, kind)| Extension {
        kind,
        schema: [i as u8; 32],
        bytes: 13 + i as u32,
    })
    .collect();
    binding.external_draft = Some([8; 32]);
    let plan = tiny(&binding)?;
    let mut slot = allocated(&plan, 6)?;
    for storage in &mut slot.storage {
        storage.write()?.fill(0xed);
    }
    for plane in plan.planes() {
        assert!(slot.read(plane.component)?.is_empty());
    }
    let first = [token(0), token(1), token(2)];
    let charge = append(&mut slot, &first, &[], 0x11)?;
    let ancestor = slot.snapshot(slot.image_bytes()?)?;
    let mut clean = allocated(&plan, 3)?;
    append(&mut clean, &first, &[], 0x11)?;
    assert_eq!(ancestor.bytes, clean.snapshot(usize::MAX)?.bytes);
    assert_eq!(
        charge,
        slot.image_bytes()? - allocated(&plan, 1)?.image_bytes()?
    );
    let ticket = slot.ticket();
    let old = [0x27; 8192];
    let mut tx = slot.transaction(ticket, usize::MAX)?;
    tx.stage(&[token(3)], &[], |r| payload(r, &old))?;
    assert_eq!(tx.committed().snapshot(usize::MAX)?.bytes, ancestor.bytes);
    assert!(tx
        .stage(&[token(4)], &[], |r| {
            if r.plane.component == Component::Extension(Auxiliary::Modifier) {
                bail!("late producer failure");
            }
            payload(r, &old)
        })
        .is_err());
    assert_eq!(tx.progress().target.physical, 4);
    drop(tx);
    assert_eq!(slot.ticket(), ticket);
    assert_eq!(slot.snapshot(usize::MAX)?.bytes, ancestor.bytes);
    let mut branch = slot.fork(5, Backend::Host, usize::MAX)?;
    append(&mut slot, &[token(3), token(4), token(5)], &[], 0x43)?;
    assert!(slot.transaction(ticket, usize::MAX).is_err());
    let descendant = slot.snapshot(usize::MAX)?;
    let divergent = Token {
        id: 100,
        ..token(3)
    };
    append(&mut branch, &[divergent], &[], 0x62)?;
    let other = branch.snapshot(usize::MAX)?;
    assert_eq!(slot.snapshot(usize::MAX)?.bytes, descendant.bytes);
    assert!(slot.restore(ancestor.key, &other.bytes).is_err());
    assert_eq!(slot.snapshot(usize::MAX)?.bytes, descendant.bytes);
    slot.restore(ancestor.key, &ancestor.bytes)?;
    append(&mut slot, &[divergent], &[], 0x62)?;
    assert_eq!(slot.snapshot(usize::MAX)?.bytes, other.bytes);
    for e in binding.extensions {
        assert_eq!(
            slot.read(Component::Extension(e.kind))?,
            vec![0x62; e.bytes as usize]
        );
    }
    Ok(())
}

#[test]
fn wrong_identity_and_resealed_late_corruption_leave_live_state_intact() -> Result<()> {
    let mut id = identity();
    id.media = Some(Media {
        content: [1; 32],
        grids: [2; 32],
        frames: [3; 32],
        projector: [4; 32],
    });
    id.steering.push(Steering {
        layer: 2,
        site: 1,
        mode: 2,
        dose_bits: 0.5f32.to_bits(),
        vector: [9; 32],
    });
    id.graft = Some(Graft {
        slots: 8,
        schema: 1,
        content: [7; 32],
        positions: [6; 32],
    });
    let plan = tiny(&id)?;
    let mut slot = allocated(&plan, 6)?;
    append(&mut slot, &[token(0), token(1)], &[], 3)?;
    let snapshot = slot.snapshot(usize::MAX)?;
    let mutations: &[fn(&mut Identity)] = &[
        |i| i.conversation[0] ^= 1,
        |i| i.generation += 1,
        |i| i.model_set[0] ^= 1,
        |i| i.profile[0] ^= 1,
        |i| i.tokenizer[0] ^= 1,
        |i| i.encoding[0] ^= 1,
        |i| i.media.as_mut().unwrap().frames[0] ^= 1,
        |i| i.media.as_mut().unwrap().grids[0] ^= 1,
        |i| i.media.as_mut().unwrap().content[0] ^= 1,
        |i| i.numerics[0] ^= 1,
        |i| i.precision = Precision::F32,
        |i| i.native_mtp = Some([5; 32]),
        |i| i.steering[0].dose_bits ^= 1,
        |i| i.steering[0].site += 1,
        |i| i.steering[0].mode += 1,
        |i| i.steering[0].vector[0] ^= 1,
        |i| i.graft.as_mut().unwrap().positions[0] ^= 1,
        |i| i.graft.as_mut().unwrap().schema += 1,
        |i| i.graft.as_mut().unwrap().content[0] ^= 1,
    ];
    for change in mutations {
        let mut foreign = id.clone();
        change(&mut foreign);
        let mut peer = allocated(&tiny(&foreign)?, 6)?;
        append(&mut peer, &[token(0)], &[], 7)?;
        let before = peer.snapshot(usize::MAX)?;
        assert!(peer.restore(snapshot.key, &snapshot.bytes).is_err());
        assert!(peer.migrate_from(&slot).is_err());
        assert!(peer.transaction(slot.ticket(), usize::MAX).is_err());
        assert_eq!(peer.snapshot(usize::MAX)?.bytes, before.bytes);
    }
    append(&mut slot, &[token(2)], &[], 8)?;
    let current = slot.snapshot(usize::MAX)?;
    let ticket = slot.ticket();
    for case in 0..6 {
        let mut body = snapshot.bytes[..snapshot.bytes.len() - 32].to_vec();
        match case {
            0 => body[2] ^= 1,
            1 => body[40..44].copy_from_slice(&u32::MAX.to_le_bytes()),
            2 => body[48 + 24] = 2,
            3 => {
                body.pop();
            }
            4 => body.push(0),
            _ => *body.last_mut().unwrap() = 1, // inactive final raw indexer row
        }
        let forged = AnchorKey(Sha256::digest(&body).into());
        body.extend_from_slice(&forged.0);
        assert!(slot.restore(forged, &body).is_err());
        assert_eq!(slot.ticket(), ticket);
        assert_eq!(slot.snapshot(usize::MAX)?.bytes, current.bytes);
    }
    Ok(())
}

#[test]
fn admission_and_cohort_preflight_have_no_partial_publication() -> Result<()> {
    let plan = tiny(&identity())?;
    let mut a = allocated(&plan, 4)?;
    let mut b = allocated(&plan, 4)?;
    let cap = a.owned().total()?;
    assert!(Cache::allocate(plan.clone(), 4, Backend::Host, cap - 1).is_err());
    let tokens = [token(0), token(1)];
    let bytes = append(&mut a, &tokens, &[], 3)?;
    let previous = a.snapshot(usize::MAX)?;
    assert!(a.snapshot(previous.bytes.len() - 1).is_err());
    assert!(a
        .grow(7, Backend::Host, cap + plan.bytes(7, false)?.host - 1)
        .is_err());
    assert_eq!(a.snapshot(usize::MAX)?.bytes, previous.bytes);
    let data = [4; 8192];
    let mut one = a.transaction(a.ticket(), usize::MAX)?;
    one.stage(&[token(2), token(3)], &[], |r| payload(r, &data))?;
    let ready = one.prepare(2)?;
    let mut two = b.transaction(b.ticket(), bytes - 1)?;
    assert!(two
        .stage(&tokens, &[], |_| panic!("must reject before producer"))
        .is_err());
    drop(two);
    drop(ready);
    assert_eq!(a.snapshot(usize::MAX)?.bytes, previous.bytes);
    assert_eq!(b.progress(), Progress::default());
    let mut tx = b.transaction(b.ticket(), bytes)?;
    tx.stage(&tokens, &[], |r| payload(r, &data))?;
    assert!(tx.prepare(1).is_err());
    assert_eq!(b.progress(), Progress::default());
    let mut tx = b.transaction(b.ticket(), bytes)?;
    assert!(tx
        .stage(&tokens, &[], |r| {
            if r.plane.component == Component::Values(3) {
                return Ok(Payload::Host(&data[..1]));
            }
            payload(r, &data)
        })
        .is_err());
    assert_eq!(tx.pending_bytes(), 0);
    Ok(())
}

#[test]
fn paired_rewind_preserves_only_the_shared_ancestor() -> Result<()> {
    let mut binding = identity();
    binding.native_mtp = Some([5; 32]);
    let plan = tiny(&binding)?;
    let budget = plan.prompt_bytes()?;
    let rows: Vec<_> = (0..9).map(token).collect();
    let mut slot = allocated(&plan, rows.len())?;
    let mut earlier = Prompt::default();
    let mut later = Prompt::default();
    let mut future = Prompt::default();
    append(&mut slot, &rows[..3], &rows[..2], 0x11)?;
    earlier.save(&slot, budget)?;
    let expected = slot.snapshot(usize::MAX)?;
    append(&mut slot, &rows[3..7], &rows[2..6], 0x22)?;
    later.save(&slot, budget)?;
    append(&mut slot, &rows[7..], &rows[6..], 0x33)?;
    future.save(&slot, budget)?;
    let mut fork = slot.fork(rows.len(), Backend::Host, usize::MAX)?;
    let mut foreign = Prompt::default();
    foreign.save(&fork, budget)?;
    assert!(later.rewind_preserving(&mut fork, &mut earlier).is_err());
    later.rewind_preserving(&mut slot, &mut earlier)?;
    assert_eq!(earlier.rows(&slot), Some(3));
    assert!(future.rewind(&mut slot).is_err());
    append(&mut slot, &rows[7..], &rows[6..], 0x44)?;
    later.rewind_preserving(&mut slot, &mut earlier)?;
    earlier.rewind_preserving(&mut slot, &mut later)?;
    assert!(later.rewind(&mut slot).is_err());
    earlier.rewind_preserving(&mut slot, &mut foreign)?;
    assert!(foreign.rewind(&mut slot).is_err());
    foreign.rewind(&mut fork)?;
    assert_eq!(slot.snapshot(usize::MAX)?.bytes, expected.bytes);
    Ok(())
}

#[test]
fn prompt_rewinds_open_pools_and_fixed_state_but_not_sibling_histories() -> Result<()> {
    let mut binding = identity();
    binding.native_mtp = Some([5; 32]);
    binding.extensions.push(Extension {
        kind: Auxiliary::Grammar,
        schema: [3; 32],
        bytes: 23,
    });
    let plan = tiny(&binding)?;
    let budget = plan.prompt_bytes()?;
    let rows: Vec<_> = (0..12).map(token).collect();
    let mut prompt = Prompt::default();
    for cut in 0_usize..=8 {
        let mut slot = allocated(&plan, rows.len())?;
        let draft = cut.saturating_sub(1);
        if cut > 0 {
            append(&mut slot, &rows[..cut], &rows[..draft], 0x11)?;
        }
        let expected = slot.snapshot(usize::MAX)?;
        let progress = slot.progress();
        assert!(prompt.save(&slot, budget - 1).is_err());
        prompt.save(&slot, budget)?;
        append(&mut slot, &rows[cut..], &rows[draft..], 0x22)?;
        let mut sibling = Prompt::default();
        sibling.save(&slot, budget)?;
        let descendant = slot.snapshot(usize::MAX)?;
        let mut fork = slot.fork(rows.len(), Backend::Host, usize::MAX)?;
        assert!(prompt.rewind(&mut fork).is_err());
        let old = slot.ticket();
        prompt.rewind(&mut slot)?;
        assert!(slot.transaction(old, usize::MAX).is_err());
        assert_eq!(slot.progress(), progress);
        assert_eq!(slot.snapshot(usize::MAX)?.bytes, expected.bytes);
        prompt.save(&slot, budget)?;
        append(&mut slot, &rows[cut..], &rows[draft..], 0x33)?;
        assert!(sibling.rewind(&mut slot).is_err());
        prompt.rewind(&mut slot)?;
        assert_eq!(slot.snapshot(usize::MAX)?.bytes, expected.bytes);
        slot.restore(descendant.key, &descendant.bytes)?;
        assert!(prompt.rewind(&mut slot).is_err());
        prompt.save(&slot, budget)?;
        slot.migrate_from(&fork)?;
        assert!(prompt.rewind(&mut slot).is_err());
        assert_eq!(slot.snapshot(usize::MAX)?.bytes, descendant.bytes);
    }
    Ok(())
}

#[test]
fn prompt_rewinds_raw_keys_across_block_boundaries() -> Result<()> {
    let plan = tiny(&identity())?;
    let width = plan
        .planes()
        .iter()
        .find(|p| p.component == Component::RawTail(3))
        .unwrap()
        .row_bytes
        / 4;
    let rows: Vec<_> = (0..10).map(token).collect();
    let advance = |slot: &mut Cache, start: usize, end: usize| -> Result<()> {
        let mut tail = vec![0; 4 * width];
        for i in end - end % 4..end {
            let at = i % 4 * width;
            tail[at..at + width].fill((i + 1) as u8);
        }
        let data = [end as u8; 8192];
        let mut tx = slot.transaction(slot.ticket(), usize::MAX)?;
        tx.stage(&rows[start..end], &[], |r| match r.plane.component {
            Component::RawTail(3) => Ok(Payload::Host(&tail)),
            _ => payload(r, &data),
        })?;
        tx.prepare(end - start)?.publish();
        Ok(())
    };
    for cut in [3, 4, 5] {
        let mut slot = allocated(&plan, rows.len())?;
        advance(&mut slot, 0, cut)?;
        let expected = slot.snapshot(usize::MAX)?;
        let mut prompt = Prompt::default();
        prompt.save(&slot, plan.prompt_bytes()?)?;
        for suffix in [1, 5] {
            advance(&mut slot, cut, cut + suffix)?;
            prompt.rewind(&mut slot)?;
            assert_eq!(slot.snapshot(usize::MAX)?.bytes, expected.bytes);
        }
    }
    Ok(())
}

#[test]
fn late_mapping_failure_does_not_replace_earlier_planes() -> Result<()> {
    let plan = tiny(&identity())?;
    let mut a = allocated(&plan, 4)?;
    let mut b = allocated(&plan, 4)?;
    append(&mut a, &[token(0)], &[], 0x15)?;
    let mut prompt = Prompt::default();
    prompt.save(&a, plan.prompt_bytes()?)?;
    append(&mut a, &[token(1)], &[], 0x24)?;
    append(&mut b, &[token(0), token(1)], &[], 0x56)?;
    let before = a.snapshot(usize::MAX)?;
    let source = b.snapshot(usize::MAX)?;
    let ticket = a.ticket();
    // Damage the very last mapping after the other components are valid.
    let last = a.storage.len() - 1;
    let saved = std::mem::replace(&mut a.storage[last], Storage::Host(Vec::new()));
    assert!(a.restore(source.key, &source.bytes).is_err());
    assert!(a.migrate_from(&b).is_err());
    assert!(prompt.rewind(&mut a).is_err());
    let data = [0x56; 8192];
    let mut tx = a.transaction(ticket, usize::MAX)?;
    tx.stage(&[token(2)], &[], |r| payload(r, &data))?;
    assert!(tx.prepare(1).is_err());
    a.storage[last] = saved;
    assert_eq!(a.ticket(), ticket);
    assert_eq!(a.snapshot(usize::MAX)?.bytes, before.bytes);
    Ok(())
}

#[test]
#[ignore = "reserved Metal host required"]
fn qwen4_settled_device_updates_and_bad_last_view() -> Result<()> {
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let plan = tiny(&identity())?;
    let mut slot = Cache::allocate(plan.clone(), 4, Backend::Metal(&device), usize::MAX)?;
    let mut inputs = Vec::new();
    for plane in plan.planes() {
        let Some(precision) = plane.precision else {
            continue;
        };
        let dtype = precision.dtype();
        let width = plane.row_bytes / dtype.size_of();
        let mut src = device.alloc_buffer(plane.row_bytes, dtype, vec![1, width])?;
        let bytes = float_bytes_mut(&mut src)?;
        if matches!(plane.component, Component::RawTail(_)) {
            bytes.fill(0);
            bytes[..plane.row_bytes / 4].fill(0x24);
        } else {
            bytes.fill(0x20 + inputs.len() as u8);
        }
        inputs.push((plane.component, src));
    }
    let tail = inputs.last().unwrap().1.data_byte_len();
    let bad = device.alloc_buffer(tail, DType::BF16, vec![2, tail / 4])?;
    let produce = |r: Request| -> Result<Payload<'_>> {
        if r.plane.component == Component::PleHashes {
            return Ok(Payload::Host(&[0; 128]));
        }
        let (_, input) = inputs
            .iter()
            .find(|(k, _)| *k == r.plane.component)
            .unwrap();
        Ok(Payload::Metal(input))
    };
    let mut tx = slot.transaction(slot.ticket(), usize::MAX)?;
    assert!(tx
        .stage(&[token(0)], &[], |r| {
            if r.plane.component == Component::RawTail(3) {
                return Ok(Payload::Metal(&bad));
            }
            produce(r)
        })
        .is_err());
    assert_eq!(tx.pending_bytes(), 0);
    tx.stage(&[token(0)], &[], produce)?;
    tx.prepare(1)?.publish();
    let host = slot.fork(1, Backend::Host, usize::MAX)?;
    for (key, source) in inputs {
        assert_eq!(host.read(key)?, float_bytes(&source)?);
    }
    Ok(())
}

#[test]
#[ignore = "reserved Metal host required"]
fn recurrent_exchange_preserves_rollback_ownership_and_forks() -> Result<()> {
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let plan = tiny(&identity())?;
    let mut slot = Cache::allocate(plan, 5, Backend::Metal(&device), usize::MAX)?;
    let limit = append(&mut slot, &[token(0)], &[], 0x16)?;
    let original = slot.ticket();
    let mut prompt = Prompt::default();
    prompt.save(&slot, slot.plan.prompt_bytes()?)?;
    let ancestor = slot.snapshot(usize::MAX)?;
    let key = Component::Recurrent(2);
    let active = slot.read(key)?.as_ptr();
    let mut state = device.alloc_buffer(1024, DType::F32, vec![4, 8, 8])?;
    float_bytes_mut(&mut state)?.fill(0x45);
    let staged = state.contents_ptr() as *const u8;
    let mut exchange = [(2, state)];
    fn other<'a>(r: Request) -> Result<Payload<'a>> {
        assert_ne!(r.plane.component, Component::Recurrent(2));
        payload(r, &[0x22; 8192])
    }
    {
        let mut tx = slot
            .transaction(original, limit - 1)?
            .exchange(&mut exchange)?;
        assert!(tx.stage(&[token(1)], &[], other).is_err());
        assert_eq!(tx.pending_bytes(), 0);
    }
    for keep in [0, 1] {
        let mut tx = slot.transaction(original, limit)?.exchange(&mut exchange)?;
        tx.stage(&[token(1)], &[], other)?;
        assert_eq!(tx.pending_bytes(), limit);
        let ready = tx.prepare(keep)?;
        if keep == 0 {
            ready.publish();
        } else {
            drop(ready);
        }
        assert_eq!(slot.ticket(), original);
        assert_eq!(slot.read(key)?.as_ptr(), active);
        assert_eq!(slot.read(key)?, [0x16; 1024]);
        assert_eq!(exchange[0].1.contents_ptr() as *const u8, staged);
    }
    let mut bad = [
        (1, device.alloc_buffer(1024, DType::F32, vec![4, 8, 8])?),
        (2, device.alloc_buffer(512, DType::F32, vec![4, 8, 4])?),
    ];
    let mut tx = slot.transaction(original, limit)?.exchange(&mut bad)?;
    tx.stage(&[token(1)], &[], other)?;
    assert!(tx.prepare(1).is_err());
    assert_eq!(slot.ticket(), original);
    assert_eq!(slot.read(Component::Recurrent(1))?, [0x16; 1024]);
    let mut tx = slot.transaction(original, limit)?.exchange(&mut exchange)?;
    tx.stage(&[token(1)], &[], other)?;
    tx.prepare(1)?.publish();
    assert_eq!(slot.read(key)?.as_ptr(), staged);
    assert_eq!(exchange[0].1.contents_ptr() as *const u8, active);
    assert_eq!(slot.read(Component::Recurrent(1))?, [0x22; 1024]);
    let fork = slot.fork(4, Backend::Host, usize::MAX)?;
    float_bytes_mut(&mut exchange[0].1)?.fill(0x55);
    assert_eq!(slot.read(key)?, [0x45; 1024]);
    let chunk = [token(2), token(3)];
    let ticket = slot.ticket();
    let mut reference = slot.fork(5, Backend::Host, usize::MAX)?;
    let mut tx = reference.transaction(reference.ticket(), usize::MAX)?;
    tx.stage(&chunk, &[], |r| match r.plane.component {
        Component::Recurrent(2) => payload(r, &[0x55; 1024]),
        _ => other(r),
    })?;
    let charge = tx.pending_bytes();
    tx.prepare(chunk.len())?.publish();
    for keep in [0, 1, 2] {
        let mut tx = slot
            .transaction(ticket, usize::MAX)?
            .exchange(&mut exchange)?;
        tx.stage(&chunk, &[], other)?;
        assert!(tx.stage(&[token(4)], &[], other).is_err());
        assert_eq!(tx.pending_bytes(), charge);
        if keep == 1 {
            assert!(tx.prepare(keep).is_err());
        } else {
            tx.prepare(keep)?.publish();
        }
        if keep < chunk.len() {
            assert_eq!(slot.ticket(), ticket);
            assert_eq!(slot.read(key)?.as_ptr(), staged);
            assert_eq!(exchange[0].1.contents_ptr() as *const u8, active);
        }
    }
    assert_eq!(slot.read(key)?.as_ptr(), active);
    for plane in reference.plan.planes() {
        assert_eq!(
            slot.read(plane.component)?,
            reference.read(plane.component)?
        );
    }
    assert_eq!(fork.read(key)?, [0x45; 1024]);
    prompt.rewind(&mut slot)?;
    assert_eq!(slot.snapshot(usize::MAX)?.bytes, ancestor.bytes);
    assert_eq!(fork.read(key)?, [0x45; 1024]);
    Ok(())
}

use super::super::test_config;
use super::*;
use crate::inference::models::deepseek4::compressed_attention::SparseFlashDecodeArena;
use crate::inference::models::deepseek4::ds4_attn_microbench_tests::bf16_buf;
use crate::inference::models::deepseek4::ds4_bench_support::{
    f32_buf, run_once, time_op_reps, Rng,
};
use crate::inference::models::deepseek4::layer_plan::{Route0731, SharedAttention};
use crate::serve::gpu::GpuContext;
use mlx_native::graph::GraphSession;
use mlx_native::ops::deepseek_sparse_attention::{
    dispatch_deepseek_sparse_attention_flash_decode, DeepSeekSparseAttentionParams,
};
use mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy;
use mlx_native::KernelRegistry;

#[test]
fn million_token_plan_charges_one_pair_of_tables_per_kv_source() -> Result<()> {
    let cfg = test_config();
    let context = 1_048_576;
    let plan = Plan::new(&cfg, context, false)?;
    let draft = Plan::new(&cfg, context, true)?;
    assert_eq!(plan.bytes(), 3_360_710_656);
    assert_eq!(draft.bytes(), plan.bytes() + 3 * 128 * 512 * 2);
    let mut total = 0;
    let mut sources = Vec::new();
    let mut pools = Vec::new();
    draft.sections(context, true, |section, len| {
        total += len;
        match section {
            Section::Compressed(source) => sources.push((source, len)),
            Section::PendingScore(source) => pools.push(source),
            _ => {}
        }
        Ok(())
    })?;
    assert_eq!(total, draft.bytes());
    assert_eq!(
        sources,
        [(2, 1 << 29), (8, 1 << 29), (14, 1 << 29), (20, 1 << 30)]
    );
    assert_eq!(pools, [2, 8, 14]);
    assert!(!plan.prefix_compatible(&draft, context));
    Ok(())
}

fn attention(cfg: &mut Deepseek4Config, layer: usize) -> &mut SharedAttention {
    match &mut cfg.layer_plans[layer] {
        LayerPlan::Flash1017 {
            attention: Some(a), ..
        } => a,
        _ => panic!("expected shared attention"),
    }
}

#[test]
fn prefix_checks_the_schedule_not_just_buffer_sizes() -> Result<()> {
    let mut cfg = test_config();
    let short = Plan::new(&cfg, 1, false)?;
    let long = Plan::new(&cfg, 257, false)?;
    assert!(short.prefix_compatible(&long, 1));
    assert!(!short.prefix_compatible(&long, 2));
    assert!(short
        .sections(2, false, |_, _| panic!("visited invalid prefix"))
        .is_err());
    // Publishing new indices at layer 24 is not necessary for allocating
    // keys, but changes the meaning of every following layer's prefix.
    for id in 24..28 {
        attention(&mut cfg, id).index = Source::Reuse(20);
    }
    let different = Plan::new(&cfg, 257, false)?;
    assert_eq!(long.bytes(), different.bytes());
    assert!(!long.prefix_compatible(&different, 257));
    Ok(())
}

#[test]
fn malformed_shared_plans_fail_before_allocating() {
    let mut cfg = test_config();
    for context in [0, 1_048_577, usize::MAX] {
        assert!(Plan::new(&cfg, context, false).is_err());
    }
    for (layer, role) in [(3, Source::Reuse(8)), (9, Source::Reuse(2))] {
        let mut bad = cfg.clone();
        attention(&mut bad, layer).kv = role;
        assert!(Plan::new(&bad, 8, false).is_err());
    }
    let mut bad = cfg.clone();
    attention(&mut bad, 24).candidates = Some(Source::Reuse(14));
    assert!(Plan::new(&bad, 8, false).is_err());
    let mut bad = cfg.clone();
    attention(&mut bad, 24).compressor = Compressor1017::Gated;
    assert!(Plan::new(&bad, 8, false).is_err());
    cfg.layer_plans[0] = LayerPlan::Flash0731(Route0731::Window);
    assert!(Plan::new(&cfg, 8, false).is_err());
}

#[test]
fn first_partial_pair_has_state_but_no_rows_or_zero_length_metal_roots() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let cfg = test_config();
    let mut src = Storage::allocate(&device, &cfg, 1, true)?;
    let mut dst = Storage::allocate(&device, &cfg, 5, true)?;
    let first = src.layer(2, 1)?;
    assert!(first.index.is_none() && first.compressed_offset.is_none());
    assert_eq!(first.compressed_rows, 0);
    assert_eq!(first.attention_kv.shape(), &[1, 6 * 128, 512]);
    for state in first.pending.unwrap() {
        assert_eq!(state.dtype(), DType::F32);
        assert_eq!(state.shape(), &[2, 512]);
    }
    assert!(src.layer(3, 1)?.pending.is_none());
    assert!(src.layer(20, 1)?.pending.is_none());
    assert_eq!(src.layer(20, 1)?.compressed_rows, 1);
    assert_eq!(src.layer(0, 1)?.attention_kv.shape(), &[1, 128, 512]);
    assert!(src.section(Section::Index(24), 1).is_err());
    assert!(src.section(Section::PendingScore(20), 1).is_err());
    assert!(src.draft_window(3).is_err());
    assert_eq!(src.draft_window(2)?.shape(), &[1, 128, 512]);

    let mut sizes = Vec::new();
    src.plan().sections(1, true, |kind, len| {
        sizes.push((kind, len));
        Ok(())
    })?;
    let mut next = 0;
    src.sections_mut(1, true, |kind, bytes| {
        assert_eq!(sizes[next], (kind, bytes.len()));
        assert!(bytes.iter().all(|&b| b == 0));
        next += 1;
        bytes.fill(next as u8);
        Ok(())
    })?;
    assert_eq!(next, sizes.len());
    dst.sections_mut(1, true, |kind, bytes| {
        bytes.copy_from_slice(src.section(kind, 1)?);
        Ok(())
    })?;
    let mut seen = 0;
    dst.sections(5, true, |kind, bytes| {
        let (id, valid) = sizes[seen];
        seen += 1;
        assert_eq!(kind, id);
        assert!(bytes[..valid].iter().all(|&b| b == seen as u8));
        assert!(bytes[valid..].iter().all(|&b| b == 0));
        Ok(())
    })?;
    assert_eq!(seen, sizes.len());
    assert_eq!(dst.section(Section::Compressed(2), 3)?.len(), 1024);
    assert_eq!(dst.section(Section::Index(2), 3)?.len(), 256);
    let producer = dst.layer(2, 3)?;
    let consumer = dst.layer(7, 3)?;
    assert!(std::ptr::eq(producer.attention_kv, consumer.attention_kv));
    assert!(std::ptr::eq(
        producer.index.unwrap(),
        consumer.index.unwrap()
    ));
    assert_eq!(consumer.window_offset, 5 * 128);
    assert_eq!(consumer.compressed_offset, Some(6 * 128));
    assert_eq!(consumer.compressed_rows, 1);
    Ok(())
}

const CONTEXT: usize = 1024;
const TOP_K: usize = WINDOW + 512;

fn indices(device: &MlxDevice, window: usize, compressed: usize) -> Result<MlxBuffer> {
    let mut buf = device.alloc_buffer(4 * TOP_K, DType::I32, vec![1, 1, TOP_K])?;
    for (slot, id) in buf.as_mut_slice::<i32>()?.iter_mut().enumerate() {
        *id = if slot < WINDOW {
            window + slot
        } else {
            // Sparse, sorted and includes the newly appended final row.
            compressed + 2 * (slot - WINDOW) + 1
        } as i32;
    }
    Ok(buf)
}

struct Probe<'a> {
    slab: &'a MlxBuffer,
    slab_indices: MlxBuffer,
    copy: MlxBuffer,
    scratch: SparseFlashDecodeArena,
    output: MlxBuffer,
}

/// One projected row is published once in the group slab, vs once per
/// private window in the duplicated layout. Both controls retain their old
/// rows; the timed work never copies a whole history. Same native gather,
/// same three layers, same logical input, one sparse decode per window.
#[test]
#[ignore = "model-free Metal sparse-layout microbenchmark; run with --ignored --nocapture"]
fn group_slab_sparse_gather_microbench() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut ctx = GpuContext::new()?;
    let device = ctx.device().clone();
    let mut storage = Storage::allocate(&device, &test_config(), CONTEXT, false)?;
    let mut rng = Rng(0x1017);
    storage.sections_mut(CONTEXT, true, |kind, bytes| {
        if matches!(
            kind,
            Section::Window(20 | 24 | 39) | Section::Compressed(20)
        ) {
            for v in bytemuck::cast_slice_mut::<u8, u16>(bytes) {
                *v = half::bf16::from_f32(rng.unit()).to_bits();
            }
        }
        Ok(())
    })?;
    let query = bf16_buf(&device, vec![1, 1, 64, HEAD], 43, 1.0);
    let sinks = f32_buf(&device, vec![64], 56, 0.5);
    let append = bf16_buf(&device, vec![1, HEAD], 71, 1.0);
    let copy_indices = indices(&device, 0, WINDOW)?;
    let mut probes = Vec::new();
    for id in [20, 24, 39] {
        let layer = storage.layer(id, CONTEXT)?;
        let mut copy = Root::Attention(WINDOW + CONTEXT).allocate(&device)?;
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(copy.as_mut_slice::<u16>()?);
        bytes[..WINDOW_BYTES].copy_from_slice(storage.section(Section::Window(id), CONTEXT)?);
        bytes[WINDOW_BYTES..].copy_from_slice(storage.section(Section::Compressed(20), CONTEXT)?);
        probes.push(Probe {
            slab: layer.attention_kv,
            slab_indices: indices(
                &device,
                layer.window_offset,
                layer.compressed_offset.unwrap(),
            )?,
            copy,
            scratch: SparseFlashDecodeArena::new(&device, TOP_K, HEAD)?,
            output: device.alloc_buffer(64 * ROW_BYTES, DType::BF16, vec![1, 1, 64, HEAD])?,
        });
    }
    let encode = |s: &mut GraphSession<'_>,
                  r: &mut KernelRegistry,
                  d: &MlxDevice,
                  grouped: bool|
     -> Result<()> {
        for (i, probe) in probes.iter().enumerate() {
            let (kv, ids) = if grouped {
                (probe.slab, &probe.slab_indices)
            } else {
                (&probe.copy, &copy_indices)
            };
            let rows = kv.shape()[1] as u32;
            if !grouped || i == 0 {
                s.barrier_between(&[&append], &[kv]);
                dispatch_kv_cache_copy(
                    s.encoder_mut(),
                    r,
                    d.metal_device(),
                    &append,
                    kv,
                    rows - 1,
                    HEAD as u32,
                    1,
                    rows,
                    false,
                )?;
            }
            let f = &probe.scratch;
            s.barrier_between(
                &[&query, kv, &sinks, ids],
                &[
                    &f.gathered_kv,
                    &f.mask,
                    &f.invalid_global,
                    &f.invalid_heads,
                    &probe.output,
                ],
            );
            dispatch_deepseek_sparse_attention_flash_decode(
                s.encoder_mut(),
                r,
                d,
                &query,
                kv,
                &sinks,
                ids,
                &f.gathered_kv,
                &f.mask,
                &f.invalid_global,
                &f.invalid_heads,
                &probe.output,
                &DeepSeekSparseAttentionParams {
                    batch: 1,
                    query_len: 1,
                    kv_len: rows,
                    top_k: TOP_K as u32,
                    heads: 64,
                    head_dim: HEAD as u32,
                    scale: 1.0 / (HEAD as f32).sqrt(),
                },
            )?;
        }
        Ok(())
    };
    run_once(&mut ctx, |s, r, d| encode(s, r, d, false));
    let mut expected = Vec::new();
    for p in &probes {
        let output = p.output.as_slice::<u16>()?;
        assert!(output.iter().any(|&v| v != 0));
        expected.push(output.to_vec());
    }
    run_once(&mut ctx, |s, r, d| encode(s, r, d, true));
    for (p, reference) in probes.iter().zip(expected) {
        assert_eq!(p.output.as_slice::<u16>()?, reference);
        let gathered = p.scratch.gathered_kv.as_logical_slice::<u16>()?;
        let copy = p.copy.as_slice::<u16>()?;
        for (row, &index) in gathered
            .chunks_exact(HEAD)
            .zip(copy_indices.as_slice::<i32>()?)
        {
            let start = index as usize * HEAD;
            assert_eq!(row, &copy[start..start + HEAD]);
        }
        assert_eq!(&gathered[(TOP_K - 1) * HEAD..], append.as_slice::<u16>()?);
    }
    for grouped in [false, true] {
        let timing = time_op_reps(&mut ctx, 4, |s, r, d, _| encode(s, r, d, grouped));
        let layout = if grouped {
            "group_slab"
        } else {
            "per_layer_copy"
        };
        eprintln!(
            "V4.1 {layout} context={CONTEXT} layers=20,24,39 top_k={TOP_K} {}",
            timing.fields()
        );
    }
    Ok(())
}

use super::super::test_config;
use super::*;
use crate::inference::models::deepseek4::forward_support::{
    alloc, begin_prefill_pool_layer, end_prefill_pool_layer, release_prefill_scratch,
};

const ROWS: usize = 9;
const CONTEXT: usize = 1_048_576;

// No GPU work is outstanding. Mark every word (including the final row) with
// both a producer ID and a position, independently of the tensor's precision.
fn overwrite(buffer: &MlxBuffer, producer: usize) -> Result<()> {
    let mut words = buffer.view_dtype(DType::U32)?;
    for (i, value) in words.as_mut_slice::<u32>()?.iter_mut().enumerate() {
        *value = ((producer << 16) | i) as u32;
    }
    Ok(())
}

fn check(buffer: &MlxBuffer, producer: usize) -> Result<()> {
    let words = buffer.view_dtype(DType::U32)?;
    for (i, &value) in words.as_slice::<u32>()?.iter().enumerate() {
        assert_eq!(value, ((producer << 16) | i) as u32, "word {i}");
    }
    Ok(())
}

fn identity(mix: &MlxBuffer, rows: usize) -> Result<()> {
    assert_eq!(mix.dtype(), DType::F32);
    assert_eq!(mix.shape(), [rows, 4]);
    for row in mix.as_slice::<f32>()?.chunks_exact(4) {
        assert_eq!(row, [1.0, 0.0, 0.0, 0.0]);
    }
    Ok(())
}

fn churn(device: &MlxDevice) -> Result<()> {
    // Exercise all six physical sizes for both slots through the real layer
    // pool. A scratch handle accidentally issued by that pool gets repainted.
    begin_prefill_pool_layer();
    for _ in 0..2 {
        for width in [16, 16, 1024, 256, 2048, 8192] {
            let mut scratch = alloc(device, DType::U8, vec![ROWS * width], "hostile layer")?;
            scratch.as_mut_slice::<u8>()?.fill(0xa5);
        }
    }
    end_prefill_pool_layer();
    Ok(())
}

fn check_rows(rows: SharedRows<'_>, count: usize, source: usize) -> Result<()> {
    assert_eq!(rows.compressed.dtype(), DType::BF16);
    assert_eq!(rows.compressed.shape(), [1, count, 512]);
    assert_eq!(rows.index_keys.dtype(), DType::BF16);
    assert_eq!(rows.index_keys.shape(), [1, count, 128]);
    check(rows.compressed, source + 200)?;
    check(rows.index_keys, source + 300)
}

#[test]
fn hostile_fill_survives_layer_pool_resets_and_interleaved_slots() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let config = test_config();
    release_prefill_scratch();
    begin_prefill_pool_layer();
    let mut cold = ForwardArena::allocate(&device, &config, ROWS, CONTEXT)?;
    let mut late = ForwardArena::allocate(&device, &config, ROWS, CONTEXT)?;
    end_prefill_pool_layer();
    for arena in [&cold, &late] {
        for plane in [
            &arena.attention_mix,
            &arena.ffn_mix,
            &arena.compressed,
            &arena.keys,
            &arena.top_k,
            &arena.candidates,
        ] {
            plane
                .view_dtype(DType::U8)?
                .as_mut_slice::<u8>()?
                .fill(0xff);
        }
        assert_eq!(arena.candidates.data_byte_len(), ROWS * 2048 * 4);
        assert_eq!(arena.compressed.data_byte_len(), ROWS * 512 * 2);
        assert_eq!(arena.keys.data_byte_len(), ROWS * 128 * 2);
    }
    let mut passes = [
        cold.begin_forward(0, ROWS)?,
        late.begin_forward(CONTEXT - ROWS, ROWS)?,
    ];
    let mut kv_owner = 0;
    let mut index_owner = 0;
    for layer in 0..40 {
        if [2, 8, 14, 20].contains(&layer) {
            kv_owner = layer;
        }
        if [2, 8, 14, 20, 24, 28, 32, 36].contains(&layer) {
            index_owner = layer;
        }
        for (slot, pass) in passes.iter_mut().enumerate() {
            let base = slot * 1000;
            pass.attention_pre_mix(layer, |previous, next| {
                assert_ne!(previous.contents_ptr(), next.contents_ptr());
                if layer == 0 {
                    identity(previous, ROWS)?;
                } else {
                    check(previous, base + 100 + layer - 1)?;
                }
                overwrite(next, base + layer)
            })?;
            if layer < 2 {
                assert!(pass.shared_rows(layer).is_err());
                assert!(pass.top_k(layer).is_err());
                continue;
            }
            if layer == kv_owner {
                assert!(pass.shared_rows(layer).is_err());
                pass.publish_rows(layer, |compressed, keys| {
                    overwrite(compressed, base + layer + 200)?;
                    overwrite(keys.unwrap(), base + layer + 300)
                })?;
            }
            if layer == index_owner {
                assert!(pass.top_k(layer).is_err());
                pass.publish_index(layer, |step| {
                    let count = if layer < 20 { 4 + slot } else { ROWS };
                    check_rows(step.new_rows.unwrap(), count, base + kv_owner)?;
                    match (layer, step.candidates) {
                        (2 | 8 | 14, None) => {}
                        (20, Some(Candidates::Produce(output))) => {
                            let width = if slot == 0 { 2 } else { 2048 };
                            assert_eq!(output.dtype(), DType::I32);
                            assert_eq!(output.shape(), [1, ROWS, width]);
                            assert_eq!(output.data_byte_len(), ROWS * width * 4);
                            overwrite(output, base + 500)?;
                        }
                        (24 | 28 | 32 | 36, Some(Candidates::Reuse(mask))) => {
                            check(mask, base + 500)?;
                        }
                        _ => panic!("incorrect candidate role for layer {layer}"),
                    }
                    assert_eq!(step.top_k.dtype(), DType::I32);
                    assert_eq!(step.top_k.shape(), [1, ROWS, 512]);
                    overwrite(step.top_k, base + layer + 400)
                })?;
            }
        }
        churn(&device)?;
        for (slot, pass) in passes.iter_mut().enumerate() {
            let base = slot * 1000;
            if layer >= 2 {
                let count = if layer < 20 { 4 + slot } else { ROWS };
                check_rows(pass.shared_rows(layer)?.unwrap(), count, base + kv_owner)?;
                check(pass.top_k(layer)?.unwrap(), base + index_owner + 400)?;
            }
            pass.ffn_pre_mix(layer, |previous, next| {
                check(previous, base + layer)?;
                overwrite(next, base + layer + 100)
            })?;
            assert!(pass.top_k(layer).is_err());
        }
    }
    churn(&device)?;
    for (slot, pass) in passes.iter().enumerate() {
        check(pass.head_pre_mix()?, slot * 1000 + 139)?;
    }
    release_prefill_scratch();
    Ok(())
}

fn first_source(arena: &mut ForwardArena, start: usize, rows: usize) -> Result<Forward<'_>> {
    let mut pass = arena.begin_forward(start, rows)?;
    assert!(pass.head_pre_mix().is_err());
    assert!(pass.attention_pre_mix::<()>(1, |_, _| unreachable!()).is_err());
    for layer in 0..=2 {
        pass.attention_pre_mix(layer, |previous, next| {
            if layer == 0 {
                identity(previous, rows)?;
            }
            overwrite(next, layer)
        })?;
        if layer < 2 {
            pass.ffn_pre_mix(layer, |_, next| overwrite(next, 100 + layer))?;
        }
    }
    assert!(pass.shared_rows(2).is_err());
    assert!(pass.top_k(2).is_err());
    assert!(pass.publish_index(2, |_| unreachable!()).is_err());
    Ok(pass)
}

#[test]
fn failed_or_stale_publications_are_inaccessible() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let mut arena = ForwardArena::allocate(&device, &test_config(), ROWS, 64)?;
    for n in [ROWS, 3] {
        let mut pass = first_source(&mut arena, 1, n)?;
        assert!(pass
            .publish_rows(2, |kv, _| {
                overwrite(kv, 777)?;
                bail!("failed before writing keys")
            })
            .is_err());
        assert!(pass.shared_rows(2).is_err());
        pass.publish_rows(2, |kv, keys| {
            overwrite(kv, 202)?;
            overwrite(keys.unwrap(), 302)
        })?;
        assert!(pass.publish_rows(2, |_, _| unreachable!()).is_err());
        assert!(pass
            .publish_index(2, |step| {
                overwrite(step.top_k, 778)?;
                bail!("failed during selection")
            })
            .is_err());
        assert!(pass.top_k(2).is_err());
        assert!(pass.ffn_pre_mix::<()>(2, |_, _| unreachable!()).is_err());
        pass.publish_index(2, |step| {
            assert_eq!(step.top_k.data_byte_len(), n * 512 * 4);
            overwrite(step.top_k, 402)
        })?;
        assert!(pass.publish_index(2, |_| unreachable!()).is_err());
        assert!(pass.top_k(3).is_err());
        pass.ffn_pre_mix(2, |_, next| overwrite(next, 102))?;
        pass.attention_pre_mix(3, |_, next| overwrite(next, 3))?;
        assert!(pass.publish_rows(3, |_, _| unreachable!()).is_err());
        assert!(pass.publish_index(3, |_| unreachable!()).is_err());
        check_rows(pass.shared_rows(3)?.unwrap(), n.div_ceil(2), 2)?;
        check(pass.top_k(3)?.unwrap(), 402)?;
    }
    Ok(())
}

#[test]
fn pending_pair_never_exposes_a_dummy_row_or_hides_prior_keys() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let mut arena = ForwardArena::allocate(&device, &test_config(), 1, 3)?;
    for start in [2, 0] {
        let mut pass = first_source(&mut arena, start, 1)?;
        pass.publish_rows(2, |dummy, keys| {
            assert_eq!(dummy.shape(), [1, 1, 512]);
            assert!(keys.is_none());
            overwrite(dummy, 777)
        })?;
        assert!(pass.shared_rows(2)?.is_none());
        pass.publish_index(2, |step| {
            assert_eq!(start, 2);
            assert!(step.new_rows.is_none());
            overwrite(step.top_k, 402)
        })?;
        if start == 0 {
            assert!(pass.top_k(2)?.is_none());
        } else {
            check(pass.top_k(2)?.unwrap(), 402)?;
        }
    }
    Ok(())
}

#[test]
fn arena_rejects_invalid_shapes_and_spans_before_writing() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let mut config = test_config();
    for (rows, context) in [(0, 1), (2, 1), (1, 0), (1, CONTEXT + 1), (usize::MAX, 1)] {
        assert!(ForwardArena::allocate(&device, &config, rows, context).is_err());
    }
    let mut arena = ForwardArena::allocate(&device, &config, 2, 17)?;
    assert_eq!(arena.candidates.shape(), [1, 2, 3]);
    for (start, rows) in [(0, 0), (0, 3), (16, 2), (usize::MAX, 1)] {
        assert!(arena.begin_forward(start, rows).is_err());
    }
    config.index_top_k = u32::MAX;
    assert!(ForwardArena::allocate(&device, &config, 1, 17).is_err());
    config.index_top_k = 512;
    config.variant = Deepseek4Variant::V4Flash0731;
    assert!(ForwardArena::allocate(&device, &config, 1, 17).is_err());
    Ok(())
}

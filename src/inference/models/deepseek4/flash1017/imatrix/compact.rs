//! A consistent permutation in the two Metal projections could preserve
//! the final product but attribute down statistics to the wrong expert.
use super::*;
use mlx_native::ops::quantized_matmul_id_ggml::served_mxfp4::dispatch_deepseek41_served_experts;

#[test]
fn imatrix_compact_down_operand_matches_cpu_by_token_and_slot() -> Result<()> {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new()?;
    let shape = DeepSeek41Shape::SyntheticMain;
    let h = shape.hidden_dim();
    let n = shape.intermediate_dim();
    let experts = shape.experts();
    // 96 rows per expert selects the staged compact plan even for this
    // small shape. Sparse last-channel products avoid dot-order ambiguity.
    let m = 256;
    let routes = m * K;
    let buf = |dtype, shape| alloc_persistent(&device, dtype, shape, "imatrix oracle");
    let bank = |up: bool| -> Result<MlxBuffer> {
        let stride = n * h / 32 * 17;
        let mut weights = buf(DType::U8, vec![experts * stride])?;
        let bytes = weights.as_logical_mut_slice::<u8>()?;
        bytes.fill(0);
        for id in 0..experts {
            let end = (id + 1) * stride;
            bytes[end - 17] = if up { 127 - (id % 4) as u8 } else { 127 };
            bytes[end - 1] = 0x20;
        }
        Ok(weights)
    };
    let banks = [bank(false)?, bank(true)?, bank(false)?];
    let mut x = buf(DType::BF16, vec![m, h])?;
    let mut ids = buf(DType::U32, vec![m, K])?;
    let mut scores = buf(DType::F32, vec![routes])?;
    let xs = x.as_logical_mut_slice::<bf16>()?;
    let ii = ids.as_logical_mut_slice::<u32>()?;
    let ss = scores.as_logical_mut_slice::<f32>()?;
    xs.fill(bf16::ZERO);
    let mut expected = Vec::with_capacity(routes);
    for token in 0..m {
        let g = 1. + (token % 2) as f32;
        xs[(token + 1) * h - 1] = bf16::from_f32(g);
        for slot in 0..K {
            let route = token * K + slot;
            let expert = (token + 3 * slot) % experts;
            ii[route] = expert as u32;
            let score = (1 + route) as f32 / 2048.;
            ss[route] = score;
            let up = g * 2f32.powi(-((expert % 4) as i32));
            expected.push(bf16::from_f32(g / (1. + (-g).exp()) * up * score));
        }
    }
    let acted = buf(DType::BF16, vec![routes, n])?;
    let result = buf(DType::BF16, vec![routes, h])?;
    let mut enc = device.command_encoder()?;
    dispatch_deepseek41_served_experts(
        &mut enc,
        &mut KernelRegistry::new(),
        &device,
        &x,
        &ids,
        &scores,
        banks.each_ref(),
        &acted,
        &result,
        shape,
    )?;
    enc.commit_and_wait()?;
    for (route, row) in acted
        .as_logical_slice::<bf16>()?
        .chunks_exact(n)
        .enumerate()
    {
        assert_eq!(
            row[n - 1],
            expected[route],
            "wrong activation on route {route}"
        );
        assert!(row[..n - 1].iter().all(|v| *v == bf16::ZERO));
    }
    Ok(())
}

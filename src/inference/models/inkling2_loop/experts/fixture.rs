//! Real-geometry B2 fixtures store only eight expert payloads, not the route.
//! The complete router still executes; a hit outside this bank fails on device.
use super::*;
use safetensors::{Dtype, SafeTensors};

pub(in super::super) fn synthetic(d: &MlxDevice, p: usize, src: &SafeTensors<'_>) -> Result<Layer> {
    let format = Format::layer(p)?;
    let bytes = |key: &str, dtype, shape: &[usize]| -> Result<&[u8]> {
        let name = format!("blk.{p}.{key}");
        let t = src.tensor(&name)?;
        ensure!(
            t.dtype() == dtype && t.shape() == shape,
            "invalid {name} fixture"
        );
        Ok(t.data())
    };
    let mut ids = [0; S];
    for (id, b) in ids
        .iter_mut()
        .zip(bytes("hit_ids", Dtype::I64, &[S])?.chunks_exact(8))
    {
        *id = u32::try_from(i64::from_le_bytes(b.try_into()?))?;
    }
    ensure!(
        ids[S - 1] < E as u32 && ids.windows(2).all(|pair| pair[0] < pair[1]),
        "invalid physical expert map"
    );

    let mut router = alloc(d, DType::BF16, &[E, K])?;
    bytemuck::cast_slice_mut(router.as_mut_slice::<u16>()?).copy_from_slice(bytes(
        "ffn_gate_inp.weight",
        Dtype::BF16,
        &[E, K],
    )?);
    let mut bias = alloc(d, DType::F32, &[E])?;
    bytemuck::cast_slice_mut(bias.as_mut_slice::<f32>()?).copy_from_slice(bytes(
        "ffn_gate_inp.bias",
        Dtype::F32,
        &[E],
    )?);

    // The fixture alternates complete packed gate/up rows, including scales.
    // Split directly into the same physical planes used by the GGUF loader.
    let row = format.packed_row(K);
    let w13 = bytes("packed.13", Dtype::U8, &[S, K, row])?;
    let mut gate = alloc(d, DType::U8, &[S, H, row])?;
    let mut up = alloc(d, DType::U8, &[S, H, row])?;
    for ((g, u), pair) in gate
        .as_mut_slice::<u8>()?
        .chunks_exact_mut(row)
        .zip(up.as_mut_slice::<u8>()?.chunks_exact_mut(row))
        .zip(w13.chunks_exact(2 * row))
    {
        g.copy_from_slice(&pair[..row]);
        u.copy_from_slice(&pair[row..]);
    }
    let shape = [S, K, format.packed_row(H)];
    let mut down = alloc(d, DType::U8, &shape)?;
    down.as_mut_slice::<u8>()?
        .copy_from_slice(bytes("packed.2", Dtype::U8, &shape)?);
    let bank = |weights| -> Result<Bank> {
        let factors = if format == Format::Nv {
            let mut f = alloc(d, DType::F32, &[S])?;
            f.as_mut_slice::<f32>()?.fill(5.0 / 512.0);
            Some(f)
        } else {
            None
        };
        Ok(Bank { weights, factors })
    };
    Ok(Layer {
        format,
        router,
        bias,
        gate_up: bank(gate)?,
        up,
        down: Some(bank(down)?),
        hit_ids: Some(ids),
    })
}

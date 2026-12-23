use super::*;

pub(super) fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

// Eager F32 row reduction carries four vectors of four lanes. A
// 256-element chunk finishes before adding it to the next level. The
// largest normalized axis here is 2304, so a second carry cannot occur.
pub(super) fn normalized_values(x: &[f32]) -> impl Iterator<Item = f32> + '_ {
    let mut sums = [0.; 16];
    for chunk in x.chunks(256) {
        let mut partial = [0.; 16];
        // Expose the independent lanes without reassociating a sum.
        let mut groups = chunk.chunks_exact(16);
        for group in &mut groups {
            for (acc, &v) in partial.iter_mut().zip(group) {
                *acc += v * v;
            }
        }
        for (acc, &v) in partial.iter_mut().zip(groups.remainder()) {
            *acc += v * v;
        }
        for (s, v) in sums.iter_mut().zip(partial) {
            *s += v;
        }
    }
    let squares = (0..4)
        .map(|j| sums[j] + sums[j + 4] + sums[j + 8] + sums[j + 12])
        .sum::<f32>();
    let norm = (squares / x.len() as f32 + 1e-6).sqrt().recip();
    x.iter().map(move |v| v * norm)
}

pub(super) fn rms(x: &[f32]) -> Vec<f32> {
    normalized_values(x).collect()
}

pub(super) fn alloc(d: &MlxDevice, ty: DType, shape: &[usize]) -> Result<MlxBuffer> {
    let size = shape
        .iter()
        .try_fold(ty.size_of(), |v, &n| v.checked_mul(n))
        .context("Inkling tensor extent overflow")?;
    Ok(d.alloc_buffer(size, ty, shape.to_vec())?)
}
pub(super) fn upload(d: &MlxDevice, ty: DType, shape: &[usize], x: &[f32]) -> Result<MlxBuffer> {
    let mut b = alloc(d, ty, shape)?;
    ensure!(
        x.len() == b.element_count(),
        "Inkling upload dimensions {shape:?} vs {}",
        x.len()
    );
    match ty {
        DType::BF16 => {
            for (dest, &src) in b.as_mut_slice::<bf16>()?.iter_mut().zip(x) {
                *dest = bf16::from_f32(src);
            }
        }
        DType::F32 => b.as_mut_slice::<f32>()?.copy_from_slice(x),
        _ => anyhow::bail!("expected a floating activation"),
    }
    Ok(b)
}
pub(super) fn floats(b: &MlxBuffer) -> Result<Vec<f32>> {
    Ok(match b.dtype() {
        DType::BF16 => b
            .as_logical_slice::<bf16>()?
            .iter()
            .map(|v| v.to_f32())
            .collect(),
        DType::F32 => b.as_logical_slice::<f32>()?.to_vec(),
        _ => anyhow::bail!("expected a floating buffer"),
    })
}

pub(super) struct Ops<'a> {
    pub(super) device: &'a MlxDevice,
    pub(super) registry: &'a RefCell<KernelRegistry>,
    pub(super) scratch: moe::Scratch,
}
impl<'a> Ops<'a> {
    pub(super) fn new(worker: &'a Worker<'_>) -> Result<Self> {
        Ok(Self {
            device: worker.device,
            registry: &worker.registry,
            scratch: moe::Scratch::allocate(worker.device, 1)?,
        })
    }
}

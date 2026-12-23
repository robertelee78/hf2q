use super::*;

pub(super) fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

#[cfg(test)]
pub(super) fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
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

// Reduced B2 matrices use four strided accumulators. The last four
// products round before the add; contracting them changes expert codes.
#[cfg(test)]
pub(super) fn short_dot(input: &[f32], weight: &[f32]) -> f32 {
    let mut lanes = [0.0; 4];
    for (i, (&x, &w)) in input.iter().zip(weight).enumerate() {
        let v = &mut lanes[i % 4];
        if i + 4 < input.len() {
            *v = x.mul_add(w, *v);
        } else {
            *v += x * w;
        }
    }
    let [a, b, c, d] = lanes;
    if input.len() == 4 {
        (a + c) + (b + d)
    } else {
        (a + b) + (c + d)
    }
}
pub(super) fn vecs(x: &[Vec<f32>]) -> Vec<f32> {
    x.concat()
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
    pub(super) chain: Vec<sequence::native::chain::Pool>,
    pub(super) overlay_inputs: Option<Box<[MlxBuffer; 3]>>,
}
impl<'a> Ops<'a> {
    pub(super) fn new(worker: &'a Worker<'_>, width: usize) -> Result<Self> {
        Ok(Self {
            device: worker.device,
            registry: &worker.registry,
            scratch: moe::Scratch::new(worker.device, width)?,
            chain: Vec::new(),
            overlay_inputs: None,
        })
    }
    // Same ordered F32 dot for every active row. Pack directly into the
    // device input and let the consumer choose the rounding boundary.
    pub(super) fn matrix<'r>(
        &self,
        weight: &MlxBuffer,
        rows: impl ExactSizeIterator<Item = Result<&'r [f32]>>,
    ) -> Result<MlxBuffer> {
        let &[n, k] = weight.shape() else {
            anyhow::bail!("expected a projection matrix")
        };
        self.project(n, k, rows, |cmd, registry, input, dst| {
            Ok(state::dispatch_ordered_projection(cmd, registry, self.device, input, weight, dst)?)
        })
    }

    pub(super) fn packed_head<'r>(
        &self,
        head: &state::PackedHead,
        rows: impl ExactSizeIterator<Item = Result<&'r [f32]>>,
    ) -> Result<MlxBuffer> {
        self.project(head.columns(), WIDTH, rows, |cmd, registry, input, dst| {
            Ok(head.dispatch(cmd, registry, self.device, input, dst)?)
        })
    }

    pub(super) fn head<'r>(
        &self,
        weights: &Weights,
        rows: impl ExactSizeIterator<Item = Result<&'r [f32]>>,
    ) -> Result<MlxBuffer> {
        if let Some(matrix) = weights.matrices.get("output.weight") {
            let (n, k) = matrix.shape();
            self.project(n, k, rows, |cmd, registry, input, dst| {
                matrix.dispatch(cmd, registry, self.device, input, dst, input)
            })
        } else if let Some(head) = weights.classifier.as_deref() {
            self.packed_head(head, rows)
        } else {
            self.matrix(weights.get("output.weight")?, rows)
        }
    }

    fn project<'r>(
        &self,
        n: usize,
        k: usize,
        rows: impl ExactSizeIterator<Item = Result<&'r [f32]>>,
        dispatch: impl FnOnce(
            &mut mlx_native::CommandEncoder,
            &mut KernelRegistry,
            &MlxBuffer,
            &MlxBuffer,
        ) -> Result<()>,
    ) -> Result<MlxBuffer> {
        let count = rows.len();
        let mut input = alloc(self.device, DType::F32, &[count, k])?;
        for (dest, src) in input
            .as_logical_mut_slice::<f32>()?
            .chunks_exact_mut(k)
            .zip(rows)
        {
            let src = src?;
            ensure!(src.len() == k, "wrong packed projection width");
            dest.copy_from_slice(src);
        }
        let dst = alloc(self.device, DType::F32, &[count, n])?;
        let mut cmd = self.device.command_encoder()?;
        dispatch(&mut cmd, &mut self.registry.borrow_mut(), &input, &dst)?;
        cmd.commit_wait_with_gpu_time()?;
        Ok(dst)
    }

    pub(super) fn linear(&mut self, w: &MlxBuffer, x: &[f32], rounded: bool) -> Result<Vec<f32>> {
        let &[_n, k] = w.shape() else {
            anyhow::bail!("expected a matrix")
        };
        ensure!(k == x.len(), "projection input mismatch {k} vs {}", x.len());
        #[cfg(test)]
        if _n * k < 4096 && k <= 64 {
            let values = floats(w)?;
            return Ok(values
                .chunks_exact(k)
                .map(|row| {
                    let y = short_dot(x, row);
                    if rounded {
                        bf(y)
                    } else {
                        y
                    }
                })
                .collect());
        }
        let dst = self.matrix(w, std::iter::once(Ok(x)))?;
        let mut output = floats(&dst)?;
        if rounded {
            for value in &mut output {
                *value = bf(*value);
            }
        }
        Ok(output)
    }
}

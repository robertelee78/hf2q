//! The dense matrices of a host that keeps them as stored, for long prompt
//! blocks: the GPU restores each one to its checkpoint's values in a workspace
//! right before its products, which then use the same kernels as expanded
//! weights. For a few rows, reading the stored form is faster.
use super::*;
use mlx_native::ops::deepseek41_restore::restores;

/// Fewest rows for which restoring pays.
const RESTORED_ROWS: usize = 512;
/// The largest matrices: query-B and output-B.
pub(crate) const WORKSPACE: usize = 5120 * 8192 * 2;
/// Name and place in the workspace. The shared expert's three lie side by side.
const MATRICES: [(&str, usize); 7] = [
    ("attn_q_a", 0),
    ("attn_q_b", 0),
    ("attn_kv", 0),
    ("attn_output_b", 0),
    ("ffn_gate_shexp", 0),
    ("ffn_up_shexp", 5120 * 2304 * 2),
    ("ffn_down_shexp", 2 * 5120 * 2304 * 2),
];
/// The grouped projection. The Q5_K row kernel reads it as stored; every other
/// width needs its values in the workspace, at place 0.
const GROUPED: &str = "attn_output_a";
/// Rows read to tell a requantized matrix from a fine-tuned one.
const SAMPLE: usize = 64;

pub(in super::super) fn for_rows<'a>(
    stored: &'a Deepseek4Weights,
    restored: &'a Option<Deepseek4Weights>,
    rows: usize,
) -> &'a Deepseek4Weights {
    restored
        .as_ref()
        .filter(|_| rows >= RESTORED_ROWS)
        .unwrap_or(stored)
}

impl Deepseek4Weights {
    /// The same weights, with the restorable matrices in the workspace. A
    /// grouped projection that stayed packed gets its place there in both.
    pub(in super::super) fn restored(
        &mut self,
        gguf: &GgufFile,
        layers: usize,
    ) -> Result<Option<Self>, WeightResidencyError> {
        let failed = |name: &str| {
            let name = name.to_owned();
            move |source| WeightResidencyError::Load { name, source }
        };
        let workspace = self
            ._device
            .alloc_buffer(WORKSPACE, DType::BF16, vec![WORKSPACE / 2])
            .map_err(failed("restored matrices"))?;
        for layer in 0..layers {
            let name = format!("blk.{layer}.{GROUPED}.weight");
            if let Some(t) = self.tensors.get_mut(&name).filter(|t| t.ggml_type == GgmlType::Q5_K) {
                let count = t.shape.iter().product();
                let &k = t.shape.last().expect("a matrix");
                let view = workspace
                    .slice_view(0, count)
                    .with_shape(vec![count / k, k])
                    .map_err(failed(&name))?;
                t.stored = Some(std::mem::replace(&mut t.buffer, view));
                t.ggml_type = GgmlType::BF16;
            }
        }
        let mut tensors: HashMap<_, _> = self
            .tensors
            .iter()
            .map(|(name, t)| {
                let copy = ResidentTensor {
                    role: t.role,
                    encoded_type: t.encoded_type,
                    ggml_type: t.ggml_type,
                    projection_type: t.projection_type,
                    shape: t.shape.clone(),
                    buffer: t.buffer.clone(),
                    decode: None,
                    stored: t.stored.clone(),
                };
                (name.clone(), copy)
            })
            .collect();
        let mut count = 0;
        for layer in 0..layers {
            for (suffix, place) in MATRICES {
                let name = format!("blk.{layer}.{suffix}.weight");
                let Some(t) = tensors.get_mut(&name) else {
                    continue;
                };
                let &[n, k] = t.shape.as_slice() else {
                    continue;
                };
                if !restores(t.ggml_type)
                    || place + n * k * 2 > WORKSPACE
                    || !sampled(gguf, &name).map_err(failed(&name))?
                {
                    continue;
                }
                let view = workspace
                    .slice_view(place as u64, n * k)
                    .with_shape(vec![n, k])
                    .map_err(failed(&name))?;
                t.stored = Some(std::mem::replace(&mut t.buffer, view));
                // As `compact_served` leaves an expanded matrix.
                t.encoded_type = t.ggml_type;
                t.ggml_type = GgmlType::BF16;
                t.projection_type = GgmlType::F32;
                count += 1;
            }
        }
        tracing::info!(count, "V4.1 matrices restored for long prompt blocks");
        Ok((count > 0).then(|| Self {
            tensors,
            resident_bytes: self.resident_bytes,
            file_backed_bytes: self.file_backed_bytes,
            anonymous_bytes: self.anonymous_bytes,
            mapped_segment_count: self.mapped_segment_count,
            matvec: self.matvec,
            _device: self._device.clone(),
        }))
    }

    /// The stored form of a matrix whose values are not in place yet.
    pub(in super::super) fn stored_form(
        &self,
        name: &str,
    ) -> Option<(&MlxBuffer, GgmlType, &MlxBuffer)> {
        let t = self.tensors.get(name)?;
        Some((t.stored.as_ref()?, t.encoded_type, &t.buffer))
    }
}

/// Whether a grouped projection keeps the file's Q5_K blocks on a host without
/// room for expanded matrices: it must come from the checkpoint's grid, since
/// the wider products read restored values.
pub(crate) fn output_stays_packed(gguf: &GgufFile, name: &str) -> mlx_native::Result<bool> {
    let Some(info) = gguf.tensor_info(name) else {
        return Ok(false);
    };
    Ok(name.strip_suffix(".weight").is_some_and(|name| name.ends_with(GROUPED))
        && info.ggml_type == GgmlType::Q5_K
        && matches!(info.shape.as_slice(), [8192, 4096] | [8, 1024, 4096])
        && sampled(gguf, name)?)
}

fn sampled(gguf: &GgufFile, name: &str) -> mlx_native::Result<bool> {
    let source = gguf.tensor_source(name)?;
    let info = source.tensor_info();
    let &k = info.shape.last().expect("a matrix");
    let n = info.shape.iter().product::<usize>() / k;
    let stride = info.byte_len / n;
    let rows = SAMPLE.min(n);
    let mut bytes = vec![0; stride];
    let mut values = vec![0f32; rows * k];
    for (row, out) in values.chunks_exact_mut(k).enumerate() {
        let at = source.range().start + (row * n / rows * stride) as u64;
        source
            .read_exact_at(at, &mut bytes)
            .map_err(|error| MlxError::IoError(format!("read tensor '{name}': {error}")))?;
        mlx_native::gguf::decode_ggml_to_f32(&bytes, info.ggml_type, out)?;
    }
    Ok(near_grid(&values, info.ggml_type, 1))
}

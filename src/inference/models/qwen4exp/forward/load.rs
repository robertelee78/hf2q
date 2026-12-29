use super::super::{
    files::{Descriptor, Files, Gguf, Stored},
    layout::{self, ExpertBank, Matrix, VOCAB},
};
use super::*;
use crate::quantize::ggml_quants::q3_k;
use half::f16;
use mlx_native::{gguf::decode_ggml_to_f32, GgmlType};
use rayon::prelude::*;
use std::{collections::HashMap, ops::Range, path::Path, sync::Arc};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum Refusal {
    #[error("the Qwen4 model does not fit in the memory set aside for it")]
    Placement,
    #[error("invalid or mismatched Qwen4 target history")]
    History,
    #[error("missing or incompatible Qwen4 media substitution")]
    Media,
}

pub struct Source {
    files: Arc<Files>,
    descriptor: Descriptor,
    pub table: ple::Descriptor,
}

/// `rows` rows of `width` in a type that mlx-native multiplies as it is.
pub(super) struct Lin {
    pub data: B,
    pub ty: GgmlType,
    pub rows: usize,
    pub width: usize,
    /// The same numbers in F16 or BF16, for the products of long windows. Only
    /// with memory to spare; see `flat`.
    pub flat: Option<(B, GgmlType)>,
}

impl Lin {
    /// Widen one row.
    pub fn row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        let n = bytes(self.ty, 1, self.width);
        decode_ggml_to_f32(&self.data.as_slice()?[row * n..][..n], self.ty, out)?;
        Ok(())
    }

    /// Some of the rows, as a matrix of their own.
    pub fn part(&self, rows: Range<usize>) -> Self {
        let size = |n| bytes(self.ty, n, self.width);
        let n = size(rows.len()) / self.data.dtype().size_of();
        Self { data: self.data.slice_view(size(rows.start) as u64, n), rows: rows.len(), flat: None, ..*self }
    }

    /// The columns of one residual stream; see `by_stream`.
    pub fn stream(&self, stream: usize) -> Self {
        let size = bytes(self.ty, self.rows, self.width);
        let n = size / self.data.dtype().size_of();
        Self { data: self.data.slice_view((stream * size) as u64, n), flat: None, ..*self }
    }
}

/// One projection of every expert.
pub(super) struct Bank {
    pub data: B,
    pub ty: GgmlType,
    /// Bytes from one expert to the next.
    pub stride: usize,
    pub rows: usize,
    pub width: usize,
    pub count: usize,
}

pub(super) struct Block {
    matrices: HashMap<&'static str, Lin>,
    /// Gate, up and down; none in the output head.
    pub experts: Option<[Bank; 3]>,
    /// How many of them each token uses.
    pub used: usize,
}

impl Block {
    pub fn get(&self, key: &str) -> Result<&Lin> {
        self.matrices
            .get(key)
            .with_context(|| format!("missing Qwen4 weight {key}"))
    }

    pub fn has(&self, key: &str) -> bool {
        self.matrices.contains_key(key)
    }

    pub fn all<const N: usize>(&self, keys: [&str; N]) -> Result<[&Lin; N]> {
        let found = keys.iter().map(|key| self.get(key)).collect::<Result<Vec<_>>>()?;
        Ok(std::array::from_fn(|i| found[i]))
    }
}

/// Vectors are read by the graph's own kernels, which take F32.
fn vector(m: &Matrix) -> bool {
    m.rows == 1 || m.width == 4
}

/// The type the graph runs in: the stored one whenever there is a kernel.
fn run_type(m: &Matrix) -> GgmlType {
    use GgmlType::*;
    let (_, first, _) = &m.parts[0];
    if vector(m) || m.parts.iter().all(|(_, s, _)| matches!(s.ty, F32 | F16)) {
        return F32;
    }
    let native = matches!(
        first.ty,
        BF16 | Q4_0 | Q5_0 | Q5_1 | Q8_0 | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | IQ4_NL | IQ4_XS
    );
    // A single row's kernel reads two blocks of Q5_0 at a time.
    let native = native && (first.ty != Q5_0 || m.width % 64 == 0);
    if native && m.parts.iter().all(|(_, s, _)| s.ty == first.ty && s.plain()) {
        first.ty
    } else {
        BF16
    }
}

fn bytes(ty: GgmlType, rows: usize, width: usize) -> usize {
    rows * width / ty.block_values() as usize * ty.block_bytes() as usize
}

fn mapped(m: &Matrix, ty: GgmlType) -> bool {
    m.parts.len() == 1 && m.parts[0].1.ty == ty && m.parts[0].1.plain()
}

fn dtype(ty: GgmlType) -> DType {
    match ty {
        GgmlType::F32 => DType::F32,
        GgmlType::BF16 => DType::BF16,
        _ => DType::U8,
    }
}

fn runs(bank: &ExpertBank) -> bool {
    use GgmlType::*;
    bank.stored.plain() && !matches!(bank.stored.ty, Q2_0 | MXFP8 | F8_E4M3)
}

fn page() -> Result<usize> {
    // SAFETY: sysconf reads one scalar system parameter; no pointers.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
    ensure!(page.is_power_of_two(), "invalid Qwen4 page size");
    Ok(page)
}

/// Read rows and widen them.
fn widen<T: Send + Copy>(
    stored: &Stored,
    first: usize,
    out: &mut [T],
    put: impl Fn(f32) -> T + Sync,
) -> Result<()> {
    const RUN: usize = 128;
    let width = stored.width;
    out.par_chunks_mut(RUN * width)
        .enumerate()
        .try_for_each(|(i, out)| {
            let mut raw = vec![0; out.len() / width * stored.row_bytes];
            stored.read(first + i * RUN, &mut raw)?;
            let mut wide = vec![0.; out.len()];
            stored.decode(&raw, &mut wide)?;
            for (dst, x) in out.iter_mut().zip(wide) {
                *dst = put(x);
            }
            Ok(())
        })
}

fn matrix(file: &Gguf, device: &MlxDevice, m: &Matrix) -> Result<Lin> {
    let ty = run_type(m);
    let lin = |data| Lin {
        data,
        ty,
        rows: m.rows,
        width: m.width,
        flat: None,
    };
    if mapped(m, ty) {
        return Ok(lin(file.load_tensor_mapped(&m.parts[0].0, device)?));
    }
    let size = bytes(ty, m.rows, m.width);
    let kind = dtype(ty);
    let mut data = device.alloc_buffer(size, kind, vec![size / kind.size_of()])?;
    let mut at = 0;
    for (_, stored, rows) in &m.parts {
        let n = rows * m.width;
        match ty {
            GgmlType::F32 => widen(stored, 0, &mut data.as_logical_mut_slice()?[at..at + n], |x| x)?,
            GgmlType::BF16 => widen(
                stored,
                0,
                &mut data.as_logical_mut_slice()?[at..at + n],
                bf16::from_f32,
            )?,
            _ => {
                let row = stored.row_bytes;
                let first = at / m.width * row;
                stored.read(0, &mut data.as_logical_mut_slice::<u8>()?[first..first + rows * row])?;
            }
        }
        at += n;
    }
    Ok(lin(data))
}

fn bank(file: &Gguf, device: &MlxDevice, b: &ExpertBank) -> Result<Bank> {
    let width = b.stored.width;
    if runs(b) {
        let row = b.stored.row_bytes;
        let whole = file.load_tensor_mapped(&b.name, device)?;
        let first = b.first * row;
        return Ok(Bank {
            data: whole.slice_view(
                first as u64,
                (whole.data_byte_len() - first) / whole.dtype().size_of(),
            ),
            ty: b.stored.ty,
            stride: b.stride * row,
            rows: b.rows,
            width,
            count: b.count,
        });
    }
    let each = b.rows * width;
    let mut data = device.alloc_buffer(b.count * each * 2, DType::BF16, vec![b.count * each])?;
    for (i, out) in data
        .as_logical_mut_slice::<bf16>()?
        .chunks_mut(each)
        .enumerate()
    {
        widen(&b.stored, b.first + i * b.stride, out, bf16::from_f32)?;
    }
    Ok(Bank {
        data,
        ty: GgmlType::BF16,
        stride: each * 2,
        rows: b.rows,
        width,
        count: b.count,
    })
}

/// A matrix that reads all residual streams, as four matrices of one stream
/// each. It takes the place of the stored one.
fn by_stream(device: &MlxDevice, full: Lin) -> Result<Lin> {
    let width = full.width / 4;
    let part = bytes(full.ty, 1, width);
    let size = 4 * full.rows * part;
    let kind = full.data.dtype();
    let mut data = device.alloc_buffer(size, kind, vec![size / kind.size_of()])?;
    let from: &[u8] = full.data.as_slice()?;
    let to = data.as_mut_slice::<u8>()?;
    for (i, part) in from[..size].chunks_exact(part).enumerate() {
        let at = (i % 4 * full.rows + i / 4) * part.len();
        to[at..][..part.len()].copy_from_slice(part);
    }
    Ok(Lin { data, width, ..full })
}

const SKETCH: GgmlType = GgmlType::Q3_K;

/// A small copy of the output matrix. A draft reads it instead of the full
/// one and takes exact scores only for the best tokens it finds.
fn sketch(device: &MlxDevice, full: &Lin) -> Result<Lin> {
    const RUN: usize = 64;
    let size = bytes(SKETCH, full.rows, full.width);
    let mut data = device.alloc_buffer(size, DType::U8, vec![size])?;
    data.as_logical_mut_slice::<u8>()?
        .par_chunks_mut(bytes(SKETCH, RUN, full.width))
        .enumerate()
        .try_for_each(|(i, out)| {
            let first = i * RUN;
            let mut wide = vec![0.; RUN.min(full.rows - first) * full.width];
            for (i, wide) in wide.chunks_mut(full.width).enumerate() {
                full.row(first + i, wide)?;
            }
            out.copy_from_slice(&q3_k::quantize(&wide, full.width, None));
            anyhow::Ok(())
        })?;
    Ok(Lin { data, ty: SKETCH, flat: None, ..*full })
}

/// The type of `flat` for a matrix that long windows multiply. Unpacking Q8_0 in
/// every product took a tenth of its time, and F32 is not a type of the matrix
/// units. The matrices of "q4_lift", of single streams and of the n-gram rows are
/// multiplied by other kernels.
fn flat_type(key: &str, ty: GgmlType, rows: usize, width: usize) -> Option<GgmlType> {
    let own = [ATTN[1], ATTN[2], FFN[1], FFN[2], "ple_key_value"].contains(&key);
    match ty {
        _ if own || rows == 1 || width == 4 => None,
        GgmlType::Q8_0 if width % 256 == 0 => Some(GgmlType::F16),
        GgmlType::F32 => Some(GgmlType::BF16),
        _ => None,
    }
}

fn flat_size(rows: usize, width: usize) -> usize {
    // The kernels read whole tiles of 64 rows.
    rows.next_multiple_of(64) * width * 2
}

/// Exactly the numbers of `w` as `ty`, or none.
fn flat(device: &MlxDevice, w: &Lin, ty: GgmlType) -> Result<Option<(B, GgmlType)>> {
    let n = flat_size(w.rows, w.width) / 2;
    if ty == GgmlType::BF16 {
        let from = &w.data.as_logical_slice::<f32>()?[..w.rows * w.width];
        if !from.iter().all(|x| x.to_bits() & 0xffff == 0) {
            return Ok(None);
        }
        let mut data = device.alloc_buffer(2 * n, DType::BF16, vec![n])?;
        for (to, x) in data.as_logical_mut_slice::<bf16>()?.iter_mut().zip(from) {
            *to = bf16::from_f32(*x);
        }
        return Ok(Some((data, ty)));
    }
    let mut data = device.alloc_buffer(2 * n, DType::F16, vec![n])?;
    let from: &[u8] = w.data.as_slice()?;
    let row = bytes(w.ty, 1, w.width);
    data.as_logical_mut_slice::<f16>()?
        .par_chunks_mut(w.width)
        .zip(from.par_chunks(row))
        .take(w.rows)
        .for_each(|(to, from)| {
            for (to, block) in to.chunks_exact_mut(32).zip(from.chunks_exact(34)) {
                let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
                for (to, x) in to.iter_mut().zip(&block[2..]) {
                    *to = f16::from_f32(f32::from(*x as i8) * scale);
                }
            }
        });
    Ok(Some((data, ty)))
}

/// Bytes of all roots, and of the largest one.
fn measure(files: &Files) -> Result<(usize, usize)> {
    // A mapped root owns its containing pages, including an unaligned prefix.
    let page = page()?;
    let embedding = layout::embedding(files)?;
    let mut sizes = vec![VOCAB * embedding.row_bytes];
    for part in layout::body(files)? {
        sizes.extend(part.matrices.iter().map(|m| bytes(run_type(m), m.rows, m.width)));
        let mut last = "";
        for b in part.experts.iter().flatten() {
            // Gate and up can be rows of one tensor.
            if std::mem::replace(&mut last, &b.name) == b.name && runs(b) {
                continue;
            }
            sizes.push(if runs(b) {
                b.count * b.stride * b.stored.row_bytes
            } else {
                b.count * b.rows * b.stored.width * 2
            });
        }
    }
    let sizes = sizes.iter().map(|n| n.next_multiple_of(page) + page);
    Ok((sizes.clone().sum(), sizes.max().unwrap_or(0)))
}

impl Source {
    pub fn open(path: &Path) -> Result<Self> {
        Self::new(Arc::new(Files::open(path)?))
    }

    pub(crate) fn new(files: Arc<Files>) -> Result<Self> {
        Ok(Self {
            descriptor: files.descriptor().clone(),
            table: ple::Descriptor::from_set(&files)?,
            files,
        })
    }

    pub fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    pub(crate) fn files(&self) -> &Arc<Files> {
        &self.files
    }

    /// What `load` holds on top of `weight_bytes` when the limit has room for
    /// it: the small output matrix. 0 without a draft block, or when the full
    /// one is no larger.
    pub(crate) fn sketch_bytes(&self) -> Result<usize> {
        let body = layout::body(&self.files)?;
        let mut matrices = body.iter().flat_map(|part| &part.matrices);
        let full = matrices.find(|m| m.key == "output.weight").context("missing Qwen4 output head")?;
        let size = bytes(SKETCH, full.rows, full.width);
        if self.files.draft().is_none() || bytes(run_type(full), full.rows, full.width) <= size {
            return Ok(0);
        }
        Ok(size.next_multiple_of(page()?))
    }

    /// What `load` holds on top of those two when the limit has room for it, on
    /// a GPU with matrix units: `flat` of the layers.
    pub(crate) fn flat_bytes(&self) -> Result<usize> {
        let page = page()?;
        let layers = layout::body(&self.files)?;
        let matrices = layers.iter().take(LAYERS).flat_map(|part| &part.matrices);
        Ok(matrices
            .filter(|m| !vector(m) && flat_type(m.key, run_type(m), m.rows, m.width).is_some())
            .map(|m| flat_size(m.rows, m.width).next_multiple_of(page))
            .sum())
    }

    /// Exactly what `load` will hold, known before anything is allocated.
    pub(crate) fn weight_bytes(&self) -> Result<usize> {
        Ok(measure(&self.files)?.0)
    }

    // Unmapping a Metal root can leave its clean file pages on Darwin's
    // active list. The hint is only for a model that is no longer loaded.
    #[cfg(target_os = "macos")]
    pub(crate) fn retire_weights(&self) -> Result<()> {
        let text = self.files.text();
        for index in 0..text.shard_count() {
            let file = text.try_clone_shard_file(index)?;
            let map = memmap2::MmapOptions::new().map_raw_read_only(&file)?;
            // SAFETY: the temporary read-only view is never dereferenced or
            // exported. No Rust references or dirty data can be invalidated.
            unsafe { map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed)? };
        }
        Ok(())
    }

    pub fn load<'d>(&self, device: &'d MlxDevice, limit: usize) -> Result<Graph<'d>> {
        let (mut weight_bytes, largest) = measure(&self.files)?;
        ensure!(
            largest <= device.metal_device().max_buffer_length() as usize && weight_bytes <= limit,
            Refusal::Placement
        );
        let mut blocks = layout::body(&self.files)?
            .iter()
            .map(|part| {
                Ok(Block {
                    matrices: part
                        .matrices
                        .iter()
                        .map(|m| {
                            let lin = matrix(part.file, device, m)?;
                            // No other matrix is that wide, only vectors.
                            let all = m.rows > 1 && m.width == 4 * 2048;
                            Ok((m.key, if all { by_stream(device, lin)? } else { lin }))
                        })
                        .collect::<Result<_>>()?,
                    experts: part
                        .experts
                        .as_ref()
                        .map(|[gate, up, down]| {
                            anyhow::Ok([
                                bank(part.file, device, gate)?,
                                bank(part.file, device, up)?,
                                bank(part.file, device, down)?,
                            ])
                        })
                        .transpose()?,
                    used: part.used,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let used = blocks.iter().map(|b| b.used).max().context("no Qwen4 blocks")?;
        let draft = self.files.draft().is_some().then(|| blocks.pop()).flatten();
        let head = blocks.pop().context("missing Qwen4 output head")?;
        let extra = self.sketch_bytes()?;
        let sketch = if extra != 0 && weight_bytes + extra <= limit {
            weight_bytes += extra;
            Some(sketch(device, head.get("output.weight")?)?)
        } else {
            None
        };
        let gpu = Gpu::new(device);
        let extra = self.flat_bytes()?;
        if matrix_units(device) && weight_bytes + extra <= limit {
            weight_bytes += extra;
            for block in &mut blocks {
                for (key, w) in &mut block.matrices {
                    if let Some(ty) = flat_type(key, w.ty, w.rows, w.width) {
                        w.flat = flat(device, w, ty)?;
                    }
                }
            }
        }
        let embedding = layout::embedding(&self.files)?;
        Ok(Graph {
            gpu,
            scratch: Scratch::new(used),
            beside: Scratch::new(used),
            open: None,
            exact: false,
            parts: false,
            descriptor: self.descriptor.clone(),
            blocks,
            head,
            sketch,
            draft,
            glp: None,
            seen: None,
            table: embedding.map(VOCAB)?,
            embedding,
            weight_bytes,
            paired: self.files.projector().is_some(),
        })
    }
}

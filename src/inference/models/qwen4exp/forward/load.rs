use super::super::{
    files::{Descriptor, Files, Gguf, Stored},
    layout::{self, ExpertBank, Matrix, VOCAB},
};
use super::*;
use crate::quantize::ggml_quants::q3_k;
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
    /// The same numbers in F16, for windows of many rows.
    pub wide: Option<B>,
    pub ty: GgmlType,
    pub rows: usize,
    pub width: usize,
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
        let count = rows.len() * self.width;
        let wide = self.wide.as_ref().map(|w| w.slice_view((rows.start * self.width * 2) as u64, count));
        Self { data: self.data.slice_view(size(rows.start) as u64, n), wide, rows: rows.len(), ..*self }
    }

    /// The columns of one residual stream; see `by_stream`.
    pub fn stream(&self, stream: usize) -> Self {
        let size = bytes(self.ty, self.rows, self.width);
        let n = size / self.data.dtype().size_of();
        let count = self.rows * self.width;
        let wide = self.wide.as_ref().map(|w| w.slice_view((stream * count * 2) as u64, count));
        Self { data: self.data.slice_view((stream * size) as u64, n), wide, ..*self }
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

    pub fn matrices(&mut self) -> impl Iterator<Item = &mut Lin> {
        self.matrices.values_mut()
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
        wide: None,
        ty,
        rows: m.rows,
        width: m.width,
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

/// A matrix that reads several streams of 2048 numbers, as one matrix for each
/// stream. It takes the place of the stored one.
fn by_stream(device: &MlxDevice, full: Lin) -> Result<Lin> {
    let (width, parts) = (2048, full.width / 2048);
    let part = bytes(full.ty, 1, width);
    let size = parts * full.rows * part;
    let kind = full.data.dtype();
    let mut data = device.alloc_buffer(size, kind, vec![size / kind.size_of()])?;
    let from: &[u8] = full.data.as_slice()?;
    let to = data.as_mut_slice::<u8>()?;
    for (i, part) in from[..size].chunks_exact(part).enumerate() {
        let at = (i % parts * full.rows + i / parts) * part.len();
        to[at..][..part.len()].copy_from_slice(part);
    }
    Ok(Lin { data, width, wide: None, ..full })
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
    Ok(Lin { data, ty: SKETCH, wide: None, ..*full })
}

/// Whether `Graph::open_matrices` unpacks a matrix.
pub(super) fn opens(ty: GgmlType, rows: usize, width: usize) -> bool {
    ty == GgmlType::Q8_0 && rows > 1 && width % 256 == 0 && width > 256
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

    /// What `load` holds besides on a GPU with matrix units, when the limit has
    /// room for it: the matrices of long windows, unpacked to F16.
    pub(crate) fn open_bytes(&self) -> Result<usize> {
        let page = page()?;
        let body = layout::body(&self.files)?;
        let blocks = body.iter().filter(|part| part.matrices.iter().all(|m| m.key != "output.weight"));
        let opened = blocks.flat_map(|part| &part.matrices).filter(|m| opens(run_type(m), m.rows, m.width));
        Ok(opened.map(|m| (m.rows * m.width * 2).next_multiple_of(page)).sum())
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

    /// `borrow`: unpack the matrices of long windows beyond the limit, until
    /// `Graph::close_matrices`.
    pub fn load<'d>(&self, device: &'d MlxDevice, limit: usize, borrow: bool) -> Result<Graph<'d>> {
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
                            let all = m.rows > 1 && m.width == 4 * 2048 || m.key == super::trail::INPUT;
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
        let embedding = layout::embedding(&self.files)?;
        let mut graph = Graph {
            gpu: Gpu::new(device),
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
        };
        let extra = self.open_bytes()?;
        if graph.gpu.tensor && extra != 0 && (borrow || weight_bytes + extra <= limit) {
            graph.open_matrices()?;
            graph.weight_bytes += if borrow { 0 } else { extra };
        }
        Ok(graph)
    }
}

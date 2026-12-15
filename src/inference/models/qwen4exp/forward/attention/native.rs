//! B1: native index normalization, pooling, causal selection and sparse GQA.

use super::*;
use mlx_native::ops::qsa::{
    QsaColumns, QsaKernels, QsaPlan, QsaPosition, QsaSequence, SELECTION_WIDTH,
};

const INDEX: usize = 128;
const RECORD: usize = 256;
const HEADS: usize = 16;

fn narrow(dst: &mut [bf16], src: &[f32]) {
    for (out, &x) in dst.iter_mut().zip(src) {
        *out = bf16::from_f32(x);
    }
}

// Writable scratch is disjoint from committed G1 bytes. Only seed live rows:
// never import an old provisional pool or padded rows from the raw tail.
fn bank(
    b: &Block<'_>,
    component: Component,
    shape: &[usize],
    history: usize,
    append: &[f32],
) -> Result<MlxBuffer> {
    let mut buffer = empty(b.device, b.dtype, shape)?;
    let count = history * shape[1..].iter().product::<usize>();
    let (prior, new) = buffer.as_logical_mut_slice::<bf16>()?.split_at_mut(count);
    let seed: &mut [u8] = bytemuck::cast_slice_mut(prior);
    seed.copy_from_slice(&b.cache.read(component)?[..seed.len()]);
    narrow(new, append);
    Ok(buffer)
}

fn save_index(
    b: &mut Block<'_>,
    prefix: usize,
    raw: &MlxBuffer,
    pools: &MlxBuffer,
    copied_pools: usize,
) -> Result<()> {
    let end = prefix + b.tokens.len();
    let open = (end % 4) * RECORD * b.dtype.size_of();
    let records = bytes(raw)?;
    let mut tail = decode(b.dtype, &records[records.len() - open..])?;
    tail.resize(4 * RECORD, 0.);
    let stride = INDEX * b.dtype.size_of();
    let start = copied_pools * stride;
    let count = end / 4 - prefix / 4;
    let changed = &bytes(pools)?[start..start + count * stride];
    let mut next = decode(b.dtype, changed)?;
    if b.qsa_probe {
        b.capture("pools", &next);
        b.capture("tail", &tail);
    }
    // The native plan intentionally writes only completed pools. G1 also
    // stores T's zero-padded provisional entry, never an attention candidate.
    if open != 0 {
        let start = next.len();
        next.resize(start + INDEX, 0.);
        let norm = floats(b.weight("indexer.k_norm.weight")?)?;
        pool(b.dtype, &tail, &norm, &mut next[start..]);
    }
    b.update(Component::Pools(b.layer), &next)?;
    b.update(Component::RawTail(b.layer), &tail)
}

fn probe(
    b: &mut Block<'_>,
    raw: &MlxBuffer,
    index_q: &MlxBuffer,
    pools: &MlxBuffer,
    scores: &MlxBuffer,
    indices: &[i32],
    probabilities: &MlxBuffer,
) -> Result<()> {
    let n = b.tokens.len();
    let records = floats(raw)?;
    for (site, range) in [("raw", 0..128), ("cos", 128..192), ("sin", 192..256)] {
        let field: Vec<_> = records
            .chunks_exact(RECORD)
            .flat_map(|record| &record[range.clone()])
            .copied()
            .collect();
        b.capture(site, &field);
    }
    let queries = floats(index_q)?;
    b.capture("index_q", &queries);
    // real.py records pre-mask scores for every completed group. The native
    // kernel never reads a future pool. Supply those diagnostic entries only,
    // without changing the actual scores consumed by selection.
    let keys = floats(pools)?;
    let mut full = scores.as_logical_slice::<f32>()?.to_vec();
    for (row, q) in queries.chunks_exact(4 * INDEX).enumerate() {
        for group in (row + 1) / 4..n / 4 {
            let key = &keys[group * INDEX..(group + 1) * INDEX];
            full[row * (n / 4) + group] = score(q, key);
        }
    }
    b.capture("scores", &full);
    // Native scratch is [row, head, selected rank] with holes removed. T
    // returns [head, row, physical KV column] including causal zeros.
    let sparse = probabilities.as_logical_slice::<f32>()?;
    let mut weights = vec![0.; HEADS * n * n];
    for (row, selected) in indices.chunks_exact(SELECTION_WIDTH).enumerate() {
        for (rank, &col) in selected.iter().filter(|&&i| i >= 0).enumerate() {
            for head in 0..HEADS {
                weights[(head * n + row) * n + col as usize] =
                    sparse[(row * HEADS + head) * n + rank];
            }
        }
    }
    b.capture("weights", &weights);
    Ok(())
}

pub(super) fn attend(b: &mut Block<'_>, p: &Projections) -> Result<Vec<f32>> {
    let mut enc = b.device.command_encoder()?;
    let pending = encode(b, p, &mut enc)?;
    enc.commit_and_wait()?;
    pending.finish(b)?;
    floats(&pending.work.output)
}

// Prepared buffers, including all inputs and the plan table, must outlive
// submission. The cache never sees the new rows before a successful wait.
pub(in super::super) struct Pending {
    prefix: usize,
    copied: usize,
    copied_pools: usize,
    pub(in super::super) work: Scratch,
    raw: MlxBuffer,
    pools: MlxBuffer,
    k: MlxBuffer,
    v: MlxBuffer,
}

// Intermediate planes never contain committed history. Reuse only within
// one consecutive wide traversal: identical positions, prefix and device.
pub(in super::super) struct Scratch {
    plan: QsaPlan,
    projected: MlxBuffer,
    phase: Option<MlxBuffer>,
    index_q: MlxBuffer,
    scores: MlxBuffer,
    indices: MlxBuffer,
    probabilities: MlxBuffer,
    q: MlxBuffer,
    pub(in super::super) output: MlxBuffer,
}

impl Scratch {
    fn new(b: &Block<'_>, cut: usize, input: &Input<'_>) -> Result<Self> {
        let rows = b.tokens.len();
        let total = cut + rows;
        let complete = (total / 4).max(1);
        let queries: Vec<_> = b
            .tokens
            .iter()
            .map(|t| {
                Some(QsaPosition {
                    absolute: t.absolute,
                    thw: t.rope,
                })
            })
            .collect();
        let plan = QsaPlan::new(
            b.device,
            total,
            complete,
            &[QsaSequence {
                columns: QsaColumns::Contiguous(0),
                pool_start: 0,
                prefix: cut,
                queries: &queries,
            }],
        )?;
        let alloc = |ty, shape: &[usize]| empty(b.device, ty, shape);
        let (q, phase) = match input {
            Input::Host(p) => (upload(b.device, b.dtype, &[rows, HEADS, 256], &p.q)?, None),
            Input::Device(_) => (
                alloc(b.dtype, &[rows, HEADS, 256])?,
                Some(upload(
                    b.device,
                    b.dtype,
                    &[rows, 128],
                    &phases(b.tokens, b.dtype, 64),
                )?),
            ),
        };
        Ok(Self {
            scores: alloc(DType::F32, &[rows, plan.score_width()])?,
            indices: alloc(DType::I32, &[rows, SELECTION_WIDTH])?,
            probabilities: alloc(DType::F32, &[rows, HEADS, plan.probability_width()])?,
            projected: alloc(b.dtype, &[rows, 5 * INDEX])?,
            index_q: alloc(b.dtype, &[rows, 4, INDEX])?,
            output: alloc(b.dtype, &[rows, HEADS, 256])?,
            plan,
            phase,
            q,
        })
    }
}

enum Input<'a> {
    Host(&'a Projections),
    Device(&'a [MlxBuffer; 5]),
}

pub(super) fn encode(
    b: &mut Block<'_>,
    p: &Projections,
    enc: &mut mlx_native::CommandEncoder,
) -> Result<Pending> {
    submit(b, p.prefix, Input::Host(p), enc, None)
}

pub(in super::super) fn heads(
    b: &mut Block<'_>,
    projected: &[MlxBuffer; 5],
    enc: &mut mlx_native::CommandEncoder,
    scratch: Option<Scratch>,
) -> Result<Pending> {
    let prefix = b.cache.read(Component::Keys(b.layer))?.len() / 1024;
    submit(b, prefix, Input::Device(projected), enc, scratch)
}

fn submit(
    b: &mut Block<'_>,
    cut: usize,
    input: Input<'_>,
    enc: &mut mlx_native::CommandEncoder,
    scratch: Option<Scratch>,
) -> Result<Pending> {
    let rows = b.tokens.len();
    let total = cut + rows;
    let mut work = match scratch {
        Some(work) => work,
        None => Scratch::new(b, cut, &input)?,
    };
    let plan = &work.plan;
    let kernels = QsaKernels::new(b.device, b.registry)?;
    let alloc = |ty, shape: &[usize]| empty(b.device, ty, shape);
    // GGUF keeps Q and K split. Interleave projected rows for prepare rather
    // than packing the entire [640,2048] matrix again at each decode.
    let raw = bank(
        b,
        Component::RawTail(b.layer),
        &[plan.raw_rows(), RECORD],
        cut % 4,
        &[],
    )?;
    let pool_prefix = if !b.qsa_probe && measure::variant(measure::POOLS) {
        b.history.cache.qsa_pool_prefix(b.layer, cut)?
    } else {
        None
    };
    let copied_pools = if pool_prefix.is_some() { 0 } else { cut / 4 };
    let pool_rows = (copied_pools + total / 4 - cut / 4).max(1);
    let pools = if pool_prefix.is_some() {
        alloc(b.dtype, &[pool_rows, INDEX])?
    } else {
        bank(
            b,
            Component::Pools(b.layer),
            &[pool_rows, INDEX],
            copied_pools,
            &[],
        )?
    };
    let prefix = if measure::enabled(measure::KV) {
        b.history.cache.qsa_prefix(b.layer, cut)?
    } else {
        None
    };
    let copied = if prefix.is_some() { 0 } else { cut };
    let banks = [copied + rows, 2, 256];
    let (k, v) = match input {
        Input::Host(p) => {
            for ((dst, q), k) in work
                .projected
                .as_logical_mut_slice::<bf16>()?
                .chunks_exact_mut(5 * INDEX)
                .zip(p.index_q.chunks_exact(4 * INDEX))
                .zip(p.index_k.chunks_exact(INDEX))
            {
                narrow(&mut dst[..4 * INDEX], q);
                narrow(&mut dst[4 * INDEX..], k);
            }
            (
                bank(b, Component::Keys(b.layer), &banks, copied, &p.k)?,
                bank(b, Component::Values(b.layer), &banks, copied, &p.v)?,
            )
        }
        Input::Device(planes) => {
            let k = bank(b, Component::Keys(b.layer), &banks, copied, &[])?;
            let v = bank(b, Component::Values(b.layer), &banks, copied, &[])?;
            let tail = |buffer: &MlxBuffer| {
                buffer
                    .slice_view((copied * 1024) as u64, rows * 512)
                    .with_shape(vec![rows, 2, 256])
            };
            enc.memory_barrier();
            kernels.heads(
                enc,
                plan,
                planes,
                b.weight("attn_q_norm.weight")?,
                b.weight("attn_k_norm.weight")?,
                work.phase.as_ref().unwrap(),
                &work.q,
                &tail(&k)?,
                &tail(&v)?,
                &work.projected,
            )?;
            (k, v)
        }
    };
    let Scratch {
        projected,
        index_q,
        scores,
        indices,
        probabilities,
        q,
        output,
        ..
    } = &work;
    let q_norm = b.weight("indexer.q_norm.weight")?;
    let k_norm = b.weight("indexer.k_norm.weight")?;
    if let Some(prior) = pool_prefix {
        measure::mark("pool_suffix", b.layer);
        kernels.index_append(
            enc, plan, projected, q_norm, k_norm, prior, index_q, &raw, &pools, scores,
        )?;
    } else {
        kernels.prepare(enc, plan, projected, q_norm, k_norm, index_q, &raw, &pools)?;
        kernels.score(enc, plan, index_q, &pools, scores)?;
    }
    if let Some(old) = prefix {
        kernels.attention_append(
            enc,
            plan,
            scores,
            q,
            old,
            &k,
            &v,
            indices,
            probabilities,
            output,
        )?;
    } else {
        kernels.attention(enc, plan, scores, q, &k, &v, indices, probabilities, output)?;
    }
    Ok(Pending {
        prefix: cut,
        work,
        copied,
        copied_pools,
        raw,
        pools,
        k,
        v,
    })
}

impl Pending {
    pub(in super::super) fn finish(&self, b: &mut Block<'_>) -> Result<()> {
        let Self {
            prefix,
            raw,
            work:
                Scratch {
                    index_q,
                    scores,
                    indices,
                    probabilities,
                    ..
                },
            pools,
            k,
            v,
            ..
        } = self;
        let selected = indices.as_logical_slice::<i32>()?;
        ensure!(
            selected.iter().all(|&i| i >= -1),
            "invalid Qwen4 index score"
        );
        if b.observer.is_some() {
            b.integers(
                "indices",
                &selected.iter().map(|&i| i64::from(i)).collect::<Vec<_>>(),
            );
        }
        if b.qsa_probe {
            probe(b, raw, index_q, pools, scores, selected, probabilities)?;
        }
        #[cfg(test)]
        if !b.qsa_probe && b.observer.is_some() {
            // Record only what the native selector could read. Scratch stride
            // varies with the schedule; future groups are not observations.
            for (i, row) in scores
                .as_logical_slice::<f32>()?
                .chunks_exact(self.work.plan.score_width())
                .enumerate()
            {
                let visible = (*prefix + i + 1) / 4;
                if visible != 0 {
                    b.capture("scores", &row[..visible]);
                }
            }
        }
        save_index(b, *prefix, raw, pools, self.copied_pools)?;
        let first = self.copied * 2 * 256 * b.dtype.size_of();
        b.update_bytes(Component::Keys(b.layer), &bytes(k)?[first..])?;
        b.update_bytes(Component::Values(b.layer), &bytes(v)?[first..])
    }
}

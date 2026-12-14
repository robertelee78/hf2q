//! Reduced B2 geometry (D32 GQA, D16 indexer, eight-token budget).
//! The native QSA pipelines require D256/D128 and a 2048-token budget.

use super::*;

const INDEX: usize = 16;
const RECORD: usize = 2 * INDEX;
const HEAD: usize = 32;
const BUDGET: usize = 8;
const SLOTS: usize = BUDGET + 3;

fn index(b: &mut Block<'_>, p: &mut Projections, phase: &[f32]) -> Result<Vec<f32>> {
    let dtype = b.dtype;
    let q_norm = floats(b.weight("indexer.q_norm.weight")?)?;
    let k_norm = floats(b.weight("indexer.k_norm.weight")?)?;
    let tail = Component::RawTail(b.layer);
    let carry = (p.prefix % 4) * RECORD * dtype.size_of();
    let mut records = decode(dtype, &b.cache.read(tail)?[..carry])?;
    records.reserve(b.tokens.len() * RECORD);
    for ((queries, key), rope) in p
        .index_q
        .chunks_exact_mut(4 * INDEX)
        .zip(p.index_k.chunks_exact(INDEX))
        .zip(phase.chunks_exact(RECORD - INDEX))
    {
        for head in queries.chunks_exact_mut(INDEX) {
            normalize_rotate(dtype, head, &q_norm, rope);
        }
        records.extend_from_slice(key);
        records.extend_from_slice(rope);
    }
    // Keep only committed complete pools. Recompute the old provisional
    // entry from the raw keys and phase, even when it is still incomplete.
    let component = Component::Pools(b.layer);
    let first = (p.prefix / 4) * INDEX;
    let mut pools = decode(dtype, &b.cache.read(component)?[..first * dtype.size_of()])?;
    let end = p.prefix + b.tokens.len();
    pools.resize(end.div_ceil(4) * INDEX, 0.);
    for (group, dest) in records
        .chunks(4 * RECORD)
        .zip(pools[first..].chunks_exact_mut(INDEX))
    {
        pool(dtype, group, &k_norm, dest);
    }
    b.update(component, &pools[first..])?;
    let mut next = [0.; 4 * RECORD];
    let open = (end % 4) * RECORD;
    next[..open].copy_from_slice(&records[records.len() - open..]);
    b.update(tail, &next)?;
    Ok(pools)
}

fn select(b: &mut Block<'_>, p: &Projections, pools: &[f32]) -> Result<Vec<i64>> {
    let rows = b.tokens.len();
    let width = b.cache.capacity() / 4;
    let mut scores = vec![0.; rows * width];
    let mut indices = vec![-1; rows * SLOTS];
    let mut counts = Vec::with_capacity(rows);
    let mut ranked = Vec::with_capacity((p.prefix + rows) / 4);
    for (row, q) in p.index_q.chunks_exact(4 * INDEX).enumerate() {
        let count = p.prefix + row + 1;
        counts.push(count as i64);
        // Future and incomplete pools remain zero in the fixed-width capture;
        // they do not participate in ranking, even at a zero-score cutoff.
        let visible = &mut scores[row * width..row * width + count / 4];
        for (s, pool) in visible.iter_mut().zip(pools.chunks_exact(INDEX)) {
            *s = score(q, pool);
        }
        ranked.clear();
        ranked.extend(0..visible.len());
        ranked.sort_unstable_by(|&a, &z| visible[z].total_cmp(&visible[a]).then(a.cmp(&z)));
        let dst = &mut indices[row * SLOTS..(row + 1) * SLOTS];
        for (group, &rank) in dst[..BUDGET].chunks_exact_mut(4).zip(&ranked) {
            for (offset, column) in group.iter_mut().enumerate() {
                *column = (rank * 4 + offset) as i64;
            }
        }
        for (slot, column) in dst[BUDGET..].iter_mut().zip(count / 4 * 4..count) {
            *slot = column as i64;
        }
    }
    b.integers("indices", &indices);
    b.integers("counts", &counts);
    b.capture("scores", &scores);
    Ok(indices)
}

fn append(b: &mut Block<'_>, component: Component, new: Vec<f32>) -> Result<Vec<f32>> {
    b.update(component, &new)?;
    let history = b.cache.read(component)?;
    if history.is_empty() {
        return Ok(new);
    }
    let mut all = decode(b.dtype, history)?;
    all.extend_from_slice(&new);
    Ok(all)
}

pub(super) fn attend(b: &mut Block<'_>, mut p: Projections, phase: &[f32]) -> Result<Vec<f32>> {
    let pools = index(b, &mut p, phase)?;
    let indices = select(b, &p, &pools)?;
    let k = append(b, Component::Keys(b.layer), p.k)?;
    let v = append(b, Component::Values(b.layer), p.v)?;
    let dtype = b.dtype;
    let scale = (HEAD as f32).sqrt().recip();
    for (queries, selected) in
        p.q.chunks_exact_mut(4 * HEAD)
            .zip(indices.chunks_exact(SLOTS))
    {
        // Eager attention consumes a physical-column mask, not score order.
        let mut columns = [0; SLOTS];
        let mut n = 0;
        for &column in selected.iter().filter(|&&i| i >= 0) {
            columns[n] = column as usize;
            n += 1;
        }
        let columns = &mut columns[..n];
        columns.sort_unstable();
        for q in queries.chunks_exact_mut(HEAD) {
            let mut logits = [0.; SLOTS];
            let logits = &mut logits[..n];
            for (logit, &col) in logits.iter_mut().zip(columns.iter()) {
                let key = &k[col * HEAD..(col + 1) * HEAD];
                *logit = round(dtype, round(dtype, dot(q, key)) * scale);
            }
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for x in logits.iter_mut() {
                *x = (*x - max).exp();
            }
            let inv = logits.iter().sum::<f32>().recip();
            q.fill(0.);
            for (&mass, &col) in logits.iter().zip(columns.iter()) {
                let prob = round(dtype, mass * inv);
                for (sum, &value) in q.iter_mut().zip(&v[col * HEAD..(col + 1) * HEAD]) {
                    *sum += prob * value;
                }
            }
            for value in q {
                *value = round(dtype, *value);
            }
        }
    }
    Ok(p.q)
}

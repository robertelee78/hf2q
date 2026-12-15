//! Qwen4 ratio-four sparse attention. The indexer and GQA share the mixed
//! input and the rotary phases, not projections, head widths or KV storage.

use super::*;
use std::sync::LazyLock;

mod native;
mod tiny;
pub(super) use native::{heads, Pending, Scratch};

// T:1066–1098. Both admitted layouts interleave T,H,W up to their last
// frequency: 11/11/10 for B1, 2/1/1 for the reduced checkpoint.
static INVERSE: LazyLock<[f32; 32]> =
    LazyLock::new(|| std::array::from_fn(|i| 1.0 / 10_000_000f32.powf(i as f32 / 32.0)));

fn phases(tokens: &[Token], dtype: DType, rotary: usize) -> Vec<f32> {
    let pairs = rotary / 2;
    let mut data = vec![0.; tokens.len() * 2 * rotary];
    for (token, row) in tokens.iter().zip(data.chunks_exact_mut(2 * rotary)) {
        let (cos, sin) = row.split_at_mut(rotary);
        for j in 0..pairs {
            let angle = token.rope[j % 3] as f32 * INVERSE[j * (32 / pairs)];
            let (s, c) = angle.sin_cos();
            cos[j] = round(dtype, c);
            sin[j] = round(dtype, s);
        }
        cos.copy_within(..pairs, pairs);
        sin.copy_within(..pairs, pairs);
    }
    data
}

fn normalize_rotate(dtype: DType, head: &mut [f32], norm: &[f32], phase: &[f32]) {
    let mean = head.iter().map(|x| x * x).sum::<f32>() / head.len() as f32;
    let inv = (mean + 1e-6).sqrt().recip();
    for (x, &w) in head.iter_mut().zip(norm) {
        *x = round(dtype, (*x * inv) * (1. + w));
    }
    // T:1271–1285. Products round independently before the rotate-half sum.
    let (cos, sin) = phase.split_at(phase.len() / 2);
    let pairs = cos.len() / 2;
    for j in 0..pairs {
        let (a, b) = (head[j], head[j + pairs]);
        head[j] = round(dtype, round(dtype, a * cos[j]) - round(dtype, b * sin[j]));
        head[j + pairs] = round(dtype, round(dtype, b * cos[j]) + round(dtype, a * sin[j]));
    }
}

// A group holds up to four [raw index K, cos, sin] records. Missing rows in
// the provisional group are zeros, still counted in the denominator.
fn pool(dtype: DType, group: &[f32], norm: &[f32], dest: &mut [f32]) {
    let width = norm.len();
    let stride = 2 * width;
    for (i, x) in dest.iter_mut().enumerate() {
        let sum = group.chunks_exact(stride).map(|row| row[i]).sum::<f32>();
        *x = round(dtype, sum * 0.25);
    }
    normalize_rotate(dtype, dest, norm, &group[width..stride]);
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn score(q: &[f32], key: &[f32]) -> f32 {
    q.chunks_exact(key.len())
        .map(|head| dot(head, key).max(0.))
        .sum::<f32>()
        / (key.len() as f32).sqrt()
}

struct Projections {
    prefix: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    index_q: Vec<f32>,
    index_k: Vec<f32>,
}

pub(super) fn apply(b: &mut Block<'_>, x: &[f32]) -> Result<Vec<f32>> {
    let projected = [
        b.linear("attn_q.weight", x)?,
        b.linear("attn_k.weight", x)?,
        b.linear("attn_v.weight", x)?,
        b.linear("indexer.q_proj.weight", x)?,
        b.linear("indexer.k_proj.weight", x)?,
    ];
    let y = gated(b, projected)?;
    b.linear("attn_output.weight", &y)
}

// Both the serial one-row and rectangular paths normalize and rotate in
// the same order, and advance the index and KV ledger exactly once.
fn prepare(
    b: &mut Block<'_>,
    q_gate: &[f32],
    mut k: Vec<f32>,
    v: Vec<f32>,
    index_q: Vec<f32>,
    index_k: Vec<f32>,
) -> Result<(Projections, Vec<f32>)> {
    let (heads, kv_heads, dim) = match b.h {
        16 => (4, 1, 32),
        2048 if b.dtype == DType::BF16 => (16, 2, 256),
        _ => anyhow::bail!("unsupported Qwen4 QSA geometry or precision"),
    };
    // Single contiguous slot: count physical KV rows, never absolute or
    // rotary positions. The MTP layer has its own independent planes.
    let prefix =
        b.cache.read(Component::Keys(b.layer))?.len() / (kv_heads * dim * b.dtype.size_of());
    let phase = phases(b.tokens, b.dtype, dim / 4);
    let q_norm = floats(b.weight("attn_q_norm.weight")?)?;
    let k_norm = floats(b.weight("attn_k_norm.weight")?)?;
    let mut q = Vec::with_capacity(q_gate.len() / 2);
    for (row, rope) in phase.chunks_exact(dim / 2).enumerate() {
        let start = row * heads * 2 * dim;
        for pair in q_gate[start..start + heads * 2 * dim].chunks_exact(2 * dim) {
            let offset = q.len();
            q.extend_from_slice(&pair[..dim]);
            normalize_rotate(b.dtype, &mut q[offset..], &q_norm, rope);
        }
        let start = row * kv_heads * dim;
        for head in k[start..start + kv_heads * dim].chunks_exact_mut(dim) {
            normalize_rotate(b.dtype, head, &k_norm, rope);
        }
    }
    let p = Projections {
        prefix,
        q,
        k,
        v,
        index_q,
        index_k,
    };
    if b.qsa_probe {
        let gate: Vec<_> = q_gate
            .chunks_exact(2 * dim)
            .flat_map(|h| &h[dim..])
            .copied()
            .collect();
        b.capture("gate", &gate);
        b.capture("q", &p.q);
        b.capture("k", &p.k);
        b.capture("v", &p.v);
    }
    Ok((p, phase))
}

pub(super) fn enqueue(
    b: &mut Block<'_>,
    [q_gate, k, v, index_q, index_k]: [Vec<f32>; 5],
    enc: &mut mlx_native::CommandEncoder,
) -> Result<Pending> {
    let (p, _) = prepare(b, &q_gate, k, v, index_q, index_k)?;
    native::encode(b, &p, enc)
}

pub(super) fn gated(
    b: &mut Block<'_>,
    [q_gate, k, v, index_q, index_k]: [Vec<f32>; 5],
) -> Result<Vec<f32>> {
    let (p, phase) = prepare(b, &q_gate, k, v, index_q, index_k)?;
    let dim = if b.h == 16 { 32 } else { 256 };
    let mut y = if b.h == 16 {
        tiny::attend(b, p, &phase)?
    } else {
        native::attend(b, &p)?
    };
    for (head, pair) in y.chunks_exact_mut(dim).zip(q_gate.chunks_exact(2 * dim)) {
        for (value, &gate) in head.iter_mut().zip(&pair[dim..]) {
            *value = round(b.dtype, *value * round(b.dtype, sigmoid(gate)));
        }
    }
    Ok(y)
}

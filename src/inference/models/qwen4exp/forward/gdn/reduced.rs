//! B2 geometry: two Q/K heads, four consecutive V heads, width eight.
//! Keep the source's two arithmetic routes: a cold single row is a chunk,
//! whereas a single row continuing a populated state uses the recurrent rule.

use super::*;

const D: usize = 8;
const KEYS: usize = 2;
const VALUES: usize = 4;
const PACKED: usize = 2 * KEYS + VALUES;
const CHANNELS: usize = PACKED * D;
const CHUNK: usize = 64;
type Head = [f32; D];
type Row = [Head; PACKED];

fn initial(d: DType, src: &[u8], len: usize) -> Result<Vec<f32>> {
    if src.is_empty() {
        return Ok(vec![0.; len]);
    }
    ensure!(
        src.len() == len * d.size_of(),
        "wrong reduced DeltaNet cache extent"
    );
    decode(d, src)
}

pub(super) fn gated(b: &mut Block<'_>, x: &[f32]) -> Result<Vec<f32>> {
    let d = b.dtype;
    let conv = Component::Convolution(b.layer);
    let recurrent = Component::Recurrent(b.layer);
    let previous = b.cache.read(recurrent)?;
    let decode_step = !previous.is_empty() && b.tokens.len() == 1;
    let mut state = initial(DType::F32, previous, VALUES * D * D)?;
    let mut history = initial(d, b.cache.read(conv)?, CHANNELS * 4)?;
    let mut packed = b.linear("attn_qkv.weight", x)?;
    let mut z = b.linear("attn_gate.weight", x)?;
    let mut beta = b.linear("ssm_beta.weight", x)?;
    let mut g = b.linear("ssm_alpha.weight", x)?;
    let taps = floats(b.weight("ssm_conv1d.weight")?)?;
    let mut a = floats(b.weight("ssm_a")?)?;
    let bias = floats(b.weight("ssm_dt.bias")?)?;
    let norm = floats(b.weight("ssm_norm.weight")?)?;
    for v in &mut a {
        *v = -v.exp();
    }
    for (i, (g, beta)) in g.iter_mut().zip(&mut beta).enumerate() {
        let h = i % VALUES;
        let dt = *g + bias[h];
        *g = a[h] * if dt > 20. { dt } else { dt.exp().ln_1p() };
        *beta = round(d, sigmoid(*beta));
    }

    convolve(d, &mut packed, &taps, &mut history);
    let (heads, _) = packed.as_chunks_mut::<D>();
    let (rows, _) = heads.as_chunks_mut::<PACKED>();
    for row in &mut *rows {
        for (i, head) in row[..2 * KEYS].iter_mut().enumerate() {
            let inv = (dot(head, head) + 1e-6).sqrt().recip();
            for v in head {
                *v *= inv;
                if i < KEYS {
                    let scale = (D as f32).sqrt();
                    *v = if decode_step {
                        *v / scale
                    } else {
                        *v * scale.recip()
                    };
                }
            }
        }
    }

    let (state_rows, _) = state.as_chunks_mut::<D>();
    let (gated, _) = z.as_chunks_mut::<D>();
    let mut core = [[0.; D]; CHUNK];
    for (n, window) in rows.chunks(CHUNK).enumerate() {
        for (h, carry) in state_rows.chunks_exact_mut(D).enumerate() {
            let start = n * CHUNK * VALUES + h;
            if decode_step {
                let row = &window[0];
                core[0] = step(
                    &row[h / 2],
                    &row[KEYS + h / 2],
                    &row[2 * KEYS + h],
                    g[start],
                    beta[start],
                    carry,
                );
            } else {
                chunk(h, window, &g[start..], &beta[start..], carry, &mut core);
            }
            for (i, &y) in core[..window.len()].iter().enumerate() {
                gate(d, y, &norm, &mut gated[start + i * VALUES]);
            }
        }
    }
    b.update(conv, &history)?;
    b.update(recurrent, &state)?;
    Ok(z)
}

fn convolve(d: DType, packed: &mut [f32], taps: &[f32], history: &mut [f32]) {
    // The cache is channel-major and holds four raw projected positions,
    // including the one just consumed, not just the three needed next time.
    for row in packed.chunks_exact_mut(CHANNELS) {
        for ((v, tail), w) in row
            .iter_mut()
            .zip(history.chunks_exact_mut(4))
            .zip(taps.chunks_exact(4))
        {
            tail.copy_within(1.., 0);
            tail[3] = *v;
            let y = round(d, dot(tail, w));
            *v = round(d, y * sigmoid(y));
        }
    }
}

fn gate(d: DType, core: Head, norm: &[f32], z: &mut Head) {
    let y = core.map(|v| round(d, v));
    let inv = (dot(&y, &y) / D as f32 + 1e-6).sqrt().recip();
    for i in 0..D {
        let scaled = round(d, round(d, y[i] * inv) * norm[i]);
        z[i] = round(d, scaled * sigmoid(z[i]));
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn add_scaled(dst: &mut Head, scale: f32, src: &Head) {
    for j in 0..D {
        dst[j] += scale * src[j];
    }
}

fn read_state(key: &Head, state: &[Head]) -> Head {
    let mut out = [0.; D];
    for (&k, row) in key.iter().zip(state) {
        add_scaled(&mut out, k, row);
    }
    out
}

fn step(q: &Head, k: &Head, v: &Head, g: f32, beta: f32, state: &mut [Head]) -> Head {
    let decay = g.exp();
    for row in &mut *state {
        for s in row {
            *s *= decay;
        }
    }
    let prediction = read_state(k, state);
    let delta = std::array::from_fn(|j| (v[j] - prediction[j]) * beta);
    for (&key, row) in k.iter().zip(&mut *state) {
        add_scaled(row, key, &delta);
    }
    read_state(q, state)
}

// T:296–379. The neutral padded suffix has zero keys, values and log decay;
// omit it from the triangular solves and use the last real cumulative decay.
fn chunk(h: usize, rows: &[Row], g: &[f32], beta: &[f32], state: &mut [Head], out: &mut [Head]) {
    let mut logs = [0.; CHUNK];
    let mut values = [[0.; D]; CHUNK];
    let mut keys = [[0.; D]; CHUNK];
    let mut delta = [[0.; D]; CHUNK];
    let mut sum = 0.0f64;
    for (i, row) in rows.iter().enumerate() {
        // CPU cumsum widens its running accumulator and stores F32 prefixes.
        sum += f64::from(g[i * VALUES]);
        logs[i] = sum as f32;
        let decay = logs[i].exp();
        let rate = beta[i * VALUES];
        let q = &row[h / 2];
        let k = &row[KEYS + h / 2];
        let kb = k.map(|x| x * rate);
        let mut u = row[2 * KEYS + h].map(|x| x * rate);
        let mut w = kb.map(|x| x * decay);
        let mut intra = [0.; D];
        // Forward-substitute both right-hand sides of the same unit-lower
        // system. Earlier corrected values are already available for QK.
        for j in 0..i {
            let prior = &rows[j][KEYS + h / 2];
            let pair = (logs[i] - logs[j]).exp();
            let coeff = dot(&kb, prior) * pair;
            add_scaled(&mut u, -coeff, &values[j]);
            add_scaled(&mut w, -coeff, &keys[j]);
            add_scaled(&mut intra, dot(q, prior) * pair, &delta[j]);
        }
        values[i] = u;
        keys[i] = w;
        let prediction = read_state(&w, state);
        delta[i] = std::array::from_fn(|j| u[j] - prediction[j]);
        add_scaled(&mut intra, dot(q, k), &delta[i]);
        let inter = read_state(&q.map(|x| x * decay), state);
        out[i] = std::array::from_fn(|j| inter[j] + intra[j]);
    }

    // All reads above use the incoming [K,V] state. Apply the chunk's
    // decayed K^T @ delta once, without rounding the carry to graph dtype.
    let end = logs[rows.len() - 1];
    let mut update = [[0.; D]; D];
    for (i, row) in rows.iter().enumerate() {
        let decay = (end - logs[i]).exp();
        for (&k, dst) in row[KEYS + h / 2].iter().zip(&mut update) {
            add_scaled(dst, k * decay, &delta[i]);
        }
    }
    let decay = end.exp();
    for (row, increment) in state.iter_mut().zip(update) {
        for j in 0..D {
            row[j] = row[j] * decay + increment[j];
        }
    }
}

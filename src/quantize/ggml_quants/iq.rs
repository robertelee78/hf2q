//! Native IQ2/IQ3 encoders, ported from ggml-quants.c at
//! 74bca3950054eed1795f525cb9cf06bfe796492d (MIT).
//! Search coordinates and neighbour ordering match the pinned peer; the
//! public Quantizer validates shape and required importance weights.
//!
//! One deliberate difference: the peer gives every exactly-zero weight a plus
//! sign. These grids have no zero, so an MXFP4 source (about 12 % zeros) gets
//! a constant positive offset in every matrix, and the model writes nonsense.
//! Here each zero takes the sign that balances the zeros before it in its
//! row. Matrices without exact zeros give the peer's bytes.

use std::sync::LazyLock;

use half::f16;
use rayon::prelude::*;

use super::common::{make_qp_quants, nearest_int, GROUP_MAX_EPS};
use super::{iq_tables, GgmlType};

struct Grid {
    points: Vec<[u8; 8]>,
    map: Vec<i32>,
    neighbours: Vec<u16>,
    dimensions: usize,
    bits: usize,
}

impl Grid {
    fn new(codes: &[u16], dimensions: usize, bits: usize, shells: usize) -> Self {
        let mut points = Vec::with_capacity(codes.len());
        let mut map = vec![-1; 1 << (dimensions * bits)];
        for (index, &code) in codes.iter().enumerate() {
            let mut point = [0; 8];
            for (i, value) in point[..dimensions].iter_mut().enumerate() {
                *value = 2 * ((code as usize >> (bits * i)) & ((1 << bits) - 1)) as u8 + 1;
            }
            points.push(point);
            map[code as usize] = index as i32;
        }
        let mut neighbours = Vec::new();
        let mut distances = vec![0usize; codes.len()];
        for (code, entry) in map.iter_mut().enumerate() {
            if *entry >= 0 {
                continue;
            }
            // IQ2 searches clamp to 0..2. Coordinates containing 3 can
            // never be consumed; omit their otherwise identical lists.
            if bits == 2 && (0..dimensions).any(|i| (code >> (bits * i)) & 3 == 3) {
                continue;
            }
            let mut histogram = [0usize; 197];
            for (index, point) in points.iter().enumerate() {
                let mut distance = 0;
                for (i, &value) in point[..dimensions].iter().enumerate() {
                    let coordinate = ((code >> (bits * i)) & ((1 << bits) - 1)) as i32;
                    let diff = (value as i32 - 1) / 2 - coordinate;
                    distance += (diff * diff) as usize;
                }
                distances[index] = distance;
                histogram[distance] += 1;
            }
            *entry = -(neighbours.len() as i32 + 1);
            let count_offset = neighbours.len();
            neighbours.push(0);
            let mut found = 0;
            // C sorts by (distance, grid index), including all ties in
            // the first N distinct distance shells. Preserve both ties.
            for (distance, &count) in histogram.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                for (index, &actual) in distances.iter().enumerate() {
                    if actual == distance {
                        neighbours.push(index as u16);
                    }
                }
                found += 1;
                if found == shells {
                    break;
                }
            }
            neighbours[count_offset] = (neighbours.len() - count_offset - 1) as u16;
        }
        Self {
            points,
            map,
            neighbours,
            dimensions,
            bits,
        }
    }

    fn code(&self, levels: &[u8]) -> usize {
        let mut code = 0;
        for (i, &value) in levels[..self.dimensions].iter().enumerate() {
            code |= (value as usize) << (self.bits * i);
        }
        code
    }

    fn select(&self, code: usize, x: &[f32], weight: &[f32], scale: f32) -> usize {
        let entry = self.map[code];
        if entry >= 0 {
            return entry as usize;
        }
        let offset = (-entry - 1) as usize;
        let mut best = f32::MAX;
        let mut selected = 0;
        for &index in &self.neighbours[offset + 1..offset + 1 + self.neighbours[offset] as usize] {
            let point = &self.points[index as usize];
            let mut distance = 0.0;
            for i in 0..self.dimensions {
                let diff = scale * point[i] as f32 - x[i];
                distance += weight[i] * diff * diff;
            }
            if distance < best {
                best = distance;
                selected = index as usize;
            }
        }
        selected
    }

    fn set_levels(&self, index: usize, levels: &mut [u8]) {
        for (i, level) in levels[..self.dimensions].iter_mut().enumerate() {
            *level = (self.points[index][i] - 1) / 2;
        }
    }
}

fn grid(ty: GgmlType) -> &'static Grid {
    static IQ2_XXS: LazyLock<Grid> = LazyLock::new(|| {
        // The native crate owns the canonical CPU/Metal IQ2_XXS
        // magnitudes. Convert 8/25/43 to search coordinates 0/1/2;
        // do not introduce a second copy of its canonical table.
        let mut codes = [0u16; 256];
        for (index, point) in mlx_native::quant::iq_tables::IQ2XXS_GRID.iter().enumerate() {
            for (i, value) in point.to_le_bytes().iter().enumerate() {
                codes[index] |= (((value - 8) / 17) as u16) << (2 * i);
            }
        }
        Grid::new(&codes, 8, 2, 2)
    });
    static IQ2_XS: LazyLock<Grid> = LazyLock::new(|| Grid::new(&iq_tables::IQ2_XS, 8, 2, 2));
    static IQ2_S: LazyLock<Grid> = LazyLock::new(|| Grid::new(&iq_tables::IQ2_S, 8, 2, 1));
    static IQ3_XXS: LazyLock<Grid> = LazyLock::new(|| Grid::new(&iq_tables::IQ3_XXS, 4, 3, 2));
    static IQ3_S: LazyLock<Grid> = LazyLock::new(|| Grid::new(&iq_tables::IQ3_S, 4, 3, 3));
    match ty {
        GgmlType::IQ2_XXS => &IQ2_XXS,
        GgmlType::IQ2_XS => &IQ2_XS,
        GgmlType::IQ2_S => &IQ2_S,
        GgmlType::IQ3_XXS => &IQ3_XXS,
        GgmlType::IQ3_S => &IQ3_S,
        _ => unreachable!("IQ encoder dispatch"),
    }
}

fn sums(x: &[f32], weight: &[f32], levels: &[u8]) -> (f32, f32) {
    let (mut qx, mut q2) = (0.0, 0.0);
    for i in 0..x.len() {
        let q = (2 * levels[i] + 1) as f32;
        qx += weight[i] * x[i] * q;
        q2 += weight[i] * q * q;
    }
    (qx, q2)
}

fn rounded_levels(x: &[f32], inverse: f32, max: i32, levels: &mut [u8]) {
    for (value, level) in x.iter().zip(levels.iter_mut()) {
        *level = nearest_int(0.5 * (inverse * value - 1.0)).clamp(0, max) as u8;
    }
}

/// Signs of a row's exact zeros so far: positive minus negative.
struct ZeroSigns {
    balance: i32,
    /// Sign for a zero while the row is balanced.
    start_negative: bool,
}

impl ZeroSigns {
    fn next_is_negative(&mut self) -> bool {
        let negative = self.balance > 0 || (self.balance == 0 && self.start_negative);
        self.balance += if negative { -1 } else { 1 };
        negative
    }
}

fn write_signs(ty: GgmlType, ib: usize, signs: &[u8; 4], out: &mut [u8]) {
    match ty {
        GgmlType::IQ2_XS => {
            for k in 0..2 {
                out[3 + 2 * (2 * ib + k)] |= signs[k] << 1;
            }
        }
        GgmlType::IQ2_S => out[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&signs[..2]),
        GgmlType::IQ3_S => out[74 + 4 * ib..78 + 4 * ib].copy_from_slice(signs),
        _ => {
            let value = signs[0] as u32
                | ((signs[1] as u32) << 7)
                | ((signs[2] as u32) << 14)
                | ((signs[3] as u32) << 21);
            let offset = if ty == GgmlType::IQ2_XXS {
                6 + 8 * ib
            } else {
                66 + 4 * ib
            };
            out[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
}

fn quantize_block(
    ty: GgmlType,
    grid: &Grid,
    x: &[f32],
    qw: Option<&[f32]>,
    zeros: &mut ZeroSigns,
    out: &mut [u8],
) {
    let xxs2 = ty == GgmlType::IQ2_XXS;
    let iq3 = matches!(ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S);
    let full_signs = matches!(ty, GgmlType::IQ2_S | GgmlType::IQ3_S);
    let group = if xxs2 || iq3 { 32 } else { 16 };
    let dim = grid.dimensions;
    let maxq = if iq3 { 7 } else { 2 };
    let mut sumx2 = 0.0;
    for &value in x {
        sumx2 += value * value;
    }
    let sigma2 = if matches!(ty, GgmlType::IQ2_XXS | GgmlType::IQ2_XS) {
        sumx2 / 256.0
    } else {
        2.0 * sumx2 / 256.0
    };
    let mut scales = [0.0f32; 16];
    let mut weight = [0.0f32; 32];
    let mut waux = [0.0f32; 32];
    let mut xval = [0.0f32; 32];
    let mut levels = [0u8; 32];
    let mut aux = [0u8; 32];
    let mut signs = [0u8; 4];
    let mut on_grid = [true; 8];
    let mut on_aux = [true; 8];
    let mut max_scale = 0.0f32;
    for ib in 0..256 / group {
        let xb = &x[ib * group..(ib + 1) * group];
        for i in 0..group {
            weight[i] = match qw {
                Some(qw) => qw[ib * group + i] * (sigma2 + xb[i] * xb[i]).sqrt(),
                None if ty == GgmlType::IQ2_S => 0.25 * sigma2 + xb[i] * xb[i],
                None => xb[i] * xb[i],
            };
            waux[i] = weight[i].sqrt();
        }
        for k in 0..group / 8 {
            let mut sign = 0u8;
            for i in 0..8 {
                let j = 8 * k + i;
                let negative = if xb[j] == 0.0 {
                    zeros.next_is_negative()
                } else {
                    xb[j] < 0.0
                };
                sign |= (negative as u8) << i;
                xval[j] = xb[j].abs();
            }
            if !full_signs && sign.count_ones() % 2 != 0 {
                let mut imin = 0;
                if let Some(zero) = xb[8 * k..8 * k + 8].iter().position(|&x| x == 0.0) {
                    imin = zero;
                    zeros.balance += if sign & (1 << zero) != 0 { 2 } else { -2 };
                } else {
                    let mut min = weight[8 * k] * xb[8 * k] * xb[8 * k];
                    for i in 1..8 {
                        let j = 8 * k + i;
                        let value = weight[j] * xb[j] * xb[j];
                        if value < min {
                            min = value;
                            imin = i;
                        }
                    }
                }
                xval[8 * k + imin] = -xval[8 * k + imin];
                sign ^= 1 << imin;
            }
            signs[k] = if full_signs { sign } else { sign & 127 };
        }
        if xb.contains(&0.0) {
            // The block's scale also applies to a group skipped below.
            write_signs(ty, ib, &signs, out);
        }
        let mut max = xval[0];
        for &value in &xval[1..group] {
            max = max.max(value);
        }
        levels.fill(0);
        let epsilon = if matches!(ty, GgmlType::IQ3_XXS | GgmlType::IQ2_S) {
            1e-8
        } else {
            GROUP_MAX_EPS
        };
        if (ty == GgmlType::IQ3_S && max == 0.0) || (ty != GgmlType::IQ3_S && max < epsilon) {
            continue;
        }
        let mut scale = max / (2 * maxq + 1) as f32;
        let mut effective_max = max;
        if xxs2 {
            scale = make_qp_quants(32, 4, &xval, &mut levels, &weight);
            effective_max = scale * 3.0;
            if effective_max <= 0.0 {
                continue;
            }
        }
        let attempts = if xxs2 {
            6
        } else if ty == GgmlType::IQ3_XXS {
            15
        } else {
            9
        };
        let step = if iq3 { 0.2 } else { 0.1 };
        let mut best = 0.0;
        on_grid.fill(ty != GgmlType::IQ3_S);
        for attempt in -attempts..=attempts {
            let inverse = ((2 * maxq + 1) as f32 + attempt as f32 * step) / effective_max;
            let this_scale = 1.0 / inverse;
            rounded_levels(&xval[..group], inverse, maxq, &mut aux[..group]);
            for k in 0..group / dim {
                let offset = k * dim;
                let code = grid.code(&aux[offset..]);
                on_aux[k] = grid.map[code] >= 0;
                if !on_aux[k] {
                    let index = grid.select(code, &xval[offset..], &waux[offset..], this_scale);
                    grid.set_levels(index, &mut aux[offset..]);
                }
            }
            let (qx, q2) = sums(&xval[..group], &weight[..group], &aux);
            if q2 > 0.0 && qx * qx > best * q2 {
                scale = qx / q2;
                best = scale * qx;
                levels[..group].copy_from_slice(&aux[..group]);
                on_grid = on_aux;
            }
        }
        if scale > 0.0 && (xxs2 || on_grid[..group / dim].iter().any(|&on| !on)) {
            for k in 0..group / dim {
                if !xxs2 && ty != GgmlType::IQ3_S && on_grid[k] {
                    continue;
                }
                let offset = k * dim;
                rounded_levels(
                    &xval[offset..offset + dim],
                    1.0 / scale,
                    maxq,
                    &mut aux[..dim],
                );
                let code = grid.code(&aux);
                let index = grid.select(code, &xval[offset..], &waux[offset..], scale);
                grid.set_levels(index, &mut levels[offset..]);
            }
            let (qx, q2) = sums(&xval[..group], &weight[..group], &levels);
            if q2 > 0.0 {
                scale = qx / q2;
            }
        }
        if scale < 0.0 {
            scale = -scale;
            for sign in &mut signs[..group / 8] {
                *sign = if full_signs { !*sign } else { !*sign & 127 };
            }
        }
        for k in 0..group / dim {
            let index = grid.map[grid.code(&levels[k * dim..])];
            assert!(index >= 0, "quantized IQ point must be on grid");
            let index = index as usize;
            match ty {
                GgmlType::IQ2_XXS => out[2 + 8 * ib + k] = index as u8,
                GgmlType::IQ2_XS => {
                    let offset = 2 + 2 * (2 * ib + k);
                    out[offset..offset + 2].copy_from_slice(&(index as u16).to_le_bytes());
                }
                GgmlType::IQ2_S => {
                    let i8 = 2 * ib + k;
                    out[2 + i8] = index as u8;
                    out[66 + i8 / 4] |= ((index >> 8) << (2 * (i8 % 4))) as u8;
                }
                GgmlType::IQ3_XXS => out[2 + 8 * ib + k] = index as u8,
                GgmlType::IQ3_S => {
                    let i4 = 8 * ib + k;
                    out[2 + i4] = index as u8;
                    out[66 + i4 / 8] |= ((index >> 8) << (i4 % 8)) as u8;
                }
                _ => unreachable!("IQ encoder dispatch"),
            }
        }
        write_signs(ty, ib, &signs, out);
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        out.fill(0);
        return;
    }
    let d = max_scale / 31.0;
    let fudge = match ty {
        GgmlType::IQ2_S => 0.9875,
        GgmlType::IQ3_XXS => 1.0125,
        GgmlType::IQ3_S => 1.033,
        _ => 1.0,
    };
    out[..2].copy_from_slice(&f16::from_f32(d * fudge).to_le_bytes());
    let inverse = 1.0 / d;
    for (ib, &scale) in scales[..256 / group].iter().enumerate() {
        let level = nearest_int(0.5 * (inverse * scale - 1.0)).clamp(0, 15) as u8;
        match ty {
            GgmlType::IQ2_XXS => out[9 + 8 * ib] |= level << 4,
            GgmlType::IQ3_XXS => out[69 + 4 * ib] |= level << 4,
            GgmlType::IQ2_XS => out[66 + ib / 2] |= level << (4 * (ib % 2)),
            GgmlType::IQ2_S => out[74 + ib / 2] |= level << (4 * (ib % 2)),
            GgmlType::IQ3_S => out[106 + ib / 2] |= level << (4 * (ib % 2)),
            _ => unreachable!("IQ encoder dispatch"),
        }
    }
}

pub(super) fn quantize(
    ty: GgmlType,
    src: &[f32],
    n_per_row: usize,
    imatrix: Option<&[f32]>,
) -> Vec<u8> {
    let grid = grid(ty);
    let block_bytes = ty.type_size();
    let row_bytes = n_per_row / 256 * block_bytes;
    let mut out = vec![0; src.len() / 256 * block_bytes];
    // The caller already sliced the importance vector for this expert.
    // Each row restarts at column zero; keep the search order within a block.
    out.par_chunks_exact_mut(row_bytes)
        .zip(src.par_chunks_exact(n_per_row))
        .for_each(|(dst, row)| {
            // Start opposite to the row's first nonzero weight, so that the
            // first zeros of the rows do not all share one sign either.
            // Known limits: rows with one common pattern and first sign still
            // give their zeros in a column one common sign, and the parity of
            // the XXS and XS types can force the sign of a lone zero.
            let mut zeros = ZeroSigns {
                balance: 0,
                start_negative: row.iter().find(|&&x| x != 0.0).is_some_and(|&x| x > 0.0),
            };
            let blocks = row.chunks_exact(256).zip(dst.chunks_exact_mut(block_bytes));
            for (i, (block, encoded)) in blocks.enumerate() {
                let qw = imatrix.map(|values| &values[i * 256..(i + 1) * 256]);
                quantize_block(ty, grid, block, qw, &mut zeros, encoded);
            }
        });
    out
}

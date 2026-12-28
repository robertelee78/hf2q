//! CPU reference for DeepSeek-V4 Hyper-Connection splitting and Sinkhorn mix.

use thiserror::Error;

#[derive(Clone, Debug, PartialEq)]
pub struct HyperConnectionMix {
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
    /// Row-major `hc_mult × hc_mult` doubly-normalized residual mix.
    pub combination: Vec<f32>,
}

#[derive(Debug, Error, Eq, PartialEq)]
pub enum HyperConnectionError {
    #[error("hc_mult must be greater than zero")]
    Empty,
    #[error("sinkhorn_iters must be greater than zero")]
    NoIterations,
    #[error("expected {expected} mix values, got {actual}")]
    MixCount { expected: usize, actual: usize },
    #[error("expected {expected} base values, got {actual}")]
    BaseCount { expected: usize, actual: usize },
    #[error("Hyper-Connection input contains a non-finite value")]
    NonFinite,
    #[error("expected {expected} state values, got {actual}")]
    StateCount { expected: usize, actual: usize },
    #[error("expected {expected} coefficient values, got {actual}")]
    CoefficientCount { expected: usize, actual: usize },
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn normalize_columns(matrix: &mut [f32], size: usize, eps: f32) {
    for column in 0..size {
        let sum: f32 = (0..size).map(|row| matrix[row * size + column]).sum();
        for row in 0..size {
            matrix[row * size + column] /= sum + eps;
        }
    }
}

fn normalize_rows(matrix: &mut [f32], size: usize, eps: f32) {
    for row in 0..size {
        let offset = row * size;
        let sum: f32 = matrix[offset..offset + size].iter().sum();
        for value in &mut matrix[offset..offset + size] {
            *value /= sum + eps;
        }
    }
}

/// Split `(2 + hc_mult) * hc_mult` learned mix logits into the pre, post,
/// and Sinkhorn-normalized residual combination used by one transformer sublayer.
pub fn split_sinkhorn(
    mixes: &[f32],
    scale: [f32; 3],
    base: &[f32],
    hc_mult: usize,
    sinkhorn_iters: usize,
    eps: f32,
) -> Result<HyperConnectionMix, HyperConnectionError> {
    if hc_mult == 0 {
        return Err(HyperConnectionError::Empty);
    }
    if sinkhorn_iters == 0 {
        return Err(HyperConnectionError::NoIterations);
    }
    let expected = (2 + hc_mult) * hc_mult;
    if mixes.len() != expected {
        return Err(HyperConnectionError::MixCount {
            expected,
            actual: mixes.len(),
        });
    }
    if base.len() != expected {
        return Err(HyperConnectionError::BaseCount {
            expected,
            actual: base.len(),
        });
    }
    if !eps.is_finite()
        || eps < 0.0
        || scale.iter().any(|value| !value.is_finite())
        || mixes.iter().any(|value| !value.is_finite())
        || base.iter().any(|value| !value.is_finite())
    {
        return Err(HyperConnectionError::NonFinite);
    }

    let pre = (0..hc_mult)
        .map(|index| sigmoid(mixes[index] * scale[0] + base[index]) + eps)
        .collect();
    let post = (0..hc_mult)
        .map(|index| {
            let source = hc_mult + index;
            2.0 * sigmoid(mixes[source] * scale[1] + base[source])
        })
        .collect();

    let combination_offset = 2 * hc_mult;
    let mut combination = vec![0.0; hc_mult * hc_mult];
    for row in 0..hc_mult {
        let row_offset = row * hc_mult;
        let row_max = (0..hc_mult)
            .map(|column| {
                let source = combination_offset + row_offset + column;
                mixes[source] * scale[2] + base[source]
            })
            .fold(f32::NEG_INFINITY, f32::max);
        let mut row_sum = 0.0;
        for column in 0..hc_mult {
            let source = combination_offset + row_offset + column;
            let value = (mixes[source] * scale[2] + base[source] - row_max).exp();
            combination[row_offset + column] = value;
            row_sum += value;
        }
        for value in &mut combination[row_offset..row_offset + hc_mult] {
            *value = *value / row_sum + eps;
        }
    }
    normalize_columns(&mut combination, hc_mult, eps);
    for _ in 1..sinkhorn_iters {
        normalize_rows(&mut combination, hc_mult, eps);
        normalize_columns(&mut combination, hc_mult, eps);
    }

    Ok(HyperConnectionMix {
        pre,
        post,
        combination,
    })
}

/// Reduce `tokens × hc_mult × dim` residual streams using per-token `pre`
/// coefficients. This is the exact `hc_pre` reduction after mix projection.
pub fn pre_reduce(
    state: &[f32],
    pre: &[f32],
    tokens: usize,
    hc_mult: usize,
    dim: usize,
) -> Result<Vec<f32>, HyperConnectionError> {
    let expected_state = tokens.saturating_mul(hc_mult).saturating_mul(dim);
    if state.len() != expected_state {
        return Err(HyperConnectionError::StateCount {
            expected: expected_state,
            actual: state.len(),
        });
    }
    let expected_pre = tokens.saturating_mul(hc_mult);
    if pre.len() != expected_pre {
        return Err(HyperConnectionError::CoefficientCount {
            expected: expected_pre,
            actual: pre.len(),
        });
    }
    if state.iter().chain(pre).any(|value| !value.is_finite()) {
        return Err(HyperConnectionError::NonFinite);
    }
    let mut output = vec![0.0; tokens * dim];
    for token in 0..tokens {
        for stream in 0..hc_mult {
            let coefficient = pre[token * hc_mult + stream];
            let source = (token * hc_mult + stream) * dim;
            let target = token * dim;
            for column in 0..dim {
                output[target + column] += coefficient * state[source + column];
            }
        }
    }
    Ok(output)
}

/// Expand one sublayer result back to Hyper-Connection streams:
/// `post * x + sum_source(combination * residual)`.
pub fn post_expand(
    x: &[f32],
    residual: &[f32],
    post: &[f32],
    combination: &[f32],
    tokens: usize,
    hc_mult: usize,
    dim: usize,
) -> Result<Vec<f32>, HyperConnectionError> {
    let expected_x = tokens.saturating_mul(dim);
    if x.len() != expected_x {
        return Err(HyperConnectionError::StateCount {
            expected: expected_x,
            actual: x.len(),
        });
    }
    let expected_residual = tokens.saturating_mul(hc_mult).saturating_mul(dim);
    if residual.len() != expected_residual {
        return Err(HyperConnectionError::StateCount {
            expected: expected_residual,
            actual: residual.len(),
        });
    }
    let expected_post = tokens.saturating_mul(hc_mult);
    if post.len() != expected_post {
        return Err(HyperConnectionError::CoefficientCount {
            expected: expected_post,
            actual: post.len(),
        });
    }
    let expected_combination = tokens.saturating_mul(hc_mult).saturating_mul(hc_mult);
    if combination.len() != expected_combination {
        return Err(HyperConnectionError::CoefficientCount {
            expected: expected_combination,
            actual: combination.len(),
        });
    }
    if x.iter()
        .chain(residual)
        .chain(post)
        .chain(combination)
        .any(|value| !value.is_finite())
    {
        return Err(HyperConnectionError::NonFinite);
    }

    let mut output = vec![0.0; expected_residual];
    for token in 0..tokens {
        for destination in 0..hc_mult {
            let target = (token * hc_mult + destination) * dim;
            for column in 0..dim {
                let mut value = post[token * hc_mult + destination] * x[token * dim + column];
                for source in 0..hc_mult {
                    value += combination[(token * hc_mult + source) * hc_mult + destination]
                        * residual[(token * hc_mult + source) * dim + column];
                }
                output[target + column] = value;
            }
        }
    }
    Ok(output)
}

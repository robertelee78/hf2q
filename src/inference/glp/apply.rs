//! The apply arithmetic for GLP steering (spec/GLP.md).
//!
//! Both operations act on one layer-local activation tensor `h` (any shape —
//! the family hook flattens/reshapes as needed and calls with the width
//! matching the vector):
//!
//! - `project`: `h ← h − α(h·d̂)d̂` — remove the component along d̂.
//!   alpha is NEVER folded into the vector (projection is quadratic in ‖d‖).
//! - `add`: `h ← h + α·v` — llama.cpp control-vector convention.

use super::reader::GlpError;

/// Project `h` onto the orthogonal complement of `direction`, scaled by alpha.
/// `direction` need not be unit-norm; it is normalized in-place cost-free.
pub fn apply_layer_project(
    h: &mut [f32],
    direction: &[f32],
    alpha: f32,
) -> Result<(), GlpError> {
    if h.len() != direction.len() {
        return Err(GlpError::Conformance(format!(
            "activation width {} != direction width {}",
            h.len(),
            direction.len()
        )));
    }
    let norm_sq: f32 = direction.iter().map(|x| x * x).sum();
    if norm_sq <= f32::EPSILON {
        return Err(GlpError::Conformance(
            "project direction is near-zero; cannot normalize".into(),
        ));
    }
    let dot: f32 = h.iter().zip(direction.iter()).map(|(a, b)| a * b).sum();
    let scale = alpha * dot / norm_sq;
    for (hv, dv) in h.iter_mut().zip(direction.iter()) {
        *hv -= scale * dv;
    }
    Ok(())
}

/// Add `alpha * direction` to `h` (additive control-vector convention).
pub fn apply_layer_add(h: &mut [f32], direction: &[f32], alpha: f32) -> Result<(), GlpError> {
    if h.len() != direction.len() {
        return Err(GlpError::Conformance(format!(
            "activation width {} != direction width {}",
            h.len(),
            direction.len()
        )));
    }
    for (hv, dv) in h.iter_mut().zip(direction.iter()) {
        *hv += alpha * dv;
    }
    Ok(())
}

//! Inkling physical-layer consumers. No family dispatch or product admission.
pub mod copy;
pub mod experts;
pub mod forward;

pub mod vision;

/// Of one picture; a larger one is scaled down. All pictures of a
/// conversation together are limited by its context only.
pub(crate) const MAX_IMAGE_TOKENS: usize = 4096;

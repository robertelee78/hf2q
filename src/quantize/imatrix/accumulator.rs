//! Per-tensor activation-importance accumulator.
//!
//! Mirrors `llama-imatrix`'s `Stats` accumulation algorithm.
//!
//! ## Algorithm (per llama-imatrix)
//!
//! For each linear-layer activation tensor `src1` of shape
//! `[n_per_row, n_rows, ...]` (where `n_per_row` is the input dim of the
//! linear being calibrated):
//!
//! ```text
//! e.values[j] += src1[row, j]² for each token row, for each col j
//! e.counts[mat_id] += n_rows / n_mat
//! ```
//!
//! `n_mat` is `1` for ordinary dense linears (`GGML_OP_MUL_MAT`) and
//! `n_experts` for MoE indirect matmuls (`GGML_OP_MUL_MAT_ID`). For MoE,
//! each `e.counts[expert_idx]` records how many tokens routed to that
//! expert during the corpus run; the per-expert `e.values[exp_start..]`
//! slice records the per-column importance for that expert's input
//! activations only.
//!
//! ## Phase A scope
//!
//! Phase A v1 implements the accumulator + a dense-linear `absorb_dense`
//! entry point (for non-MoE linears). MoE per-expert `absorb_moe` is
//! present but stubbed for Phase B's forward-pass driver to wire — the
//! algorithm is identical, only the `expert_id` parameter changes.
//!
//! Per [[feedback-no-loop-suppression-2026-05-17]]: shape mismatches at
//! [`Accumulator::absorb_dense`] surface as a typed error, not a silent
//! clip/skip.

use std::collections::BTreeMap;

use super::error::ImatrixError;

/// Per-tensor accumulator. Mirrors `llama-imatrix`'s `Stats`.
#[derive(Debug, Clone)]
pub struct Accumulator {
    /// Tensor name (e.g. `"blk.0.attn_q.weight"`). Matches the GGUF
    /// tensor name; emitted at write time as `"<name>.in_sum2"` /
    /// `"<name>.counts"`.
    pub name: String,
    /// `n_per_row` = the input dimension of the linear being calibrated.
    /// Fixed at `register` time.
    pub n_per_row: usize,
    /// `n_mat` = 1 for dense tensors, `n_experts` for MoE expert tensors
    /// (`GGML_OP_MUL_MAT_ID`). Fixed at `register` time.
    pub n_mat: usize,
    /// Sum-of-squared-activations, length `n_per_row * n_mat`. Laid out
    /// contiguously per llama-imatrix's convention:
    /// `values[mat_id * n_per_row + j]` is the importance for input
    /// column `j` of matrix `mat_id`.
    pub values: Vec<f32>,
    /// Per-matrix activation count. `counts[mat_id]` is the number of
    /// tokens that routed to matrix `mat_id`. For dense tensors length is
    /// 1; for MoE length is `n_experts`.
    pub counts: Vec<i64>,
}

impl Accumulator {
    /// Construct an empty accumulator for a tensor.
    pub fn new(name: String, n_per_row: usize, n_mat: usize) -> Self {
        Self {
            name,
            n_per_row,
            n_mat,
            values: vec![0.0; n_per_row * n_mat],
            counts: vec![0; n_mat],
        }
    }

    /// Absorb one token's activation row into the dense-tensor
    /// accumulator (i.e. `n_mat == 1`).
    ///
    /// `row` length must equal `n_per_row`. Per
    /// [[feedback-no-loop-suppression-2026-05-17]] a mismatch is a
    /// hard error, not a silent skip.
    ///
    /// Algorithm (imatrix.cpp:380-393):
    /// ```text
    /// e.values[j] += row[j]² for j in 0..n_per_row
    /// e.counts[0] += 1
    /// ```
    pub fn absorb_dense(&mut self, row: &[f32]) -> Result<(), ImatrixError> {
        if self.n_mat != 1 {
            return Err(ImatrixError::CorpusRead {
                path: format!("<accumulator:{}>", self.name),
                detail: format!(
                    "absorb_dense called on MoE-shaped accumulator (n_mat={})",
                    self.n_mat
                ),
            });
        }
        if row.len() != self.n_per_row {
            return Err(ImatrixError::CorpusRead {
                path: format!("<accumulator:{}>", self.name),
                detail: format!(
                    "row length mismatch: got {}, expected {}",
                    row.len(),
                    self.n_per_row
                ),
            });
        }
        // imatrix.cpp:381-382: e.values[j] += x[j] * x[j]
        for (j, &x) in row.iter().enumerate() {
            self.values[j] += x * x;
        }
        // imatrix.cpp:393: e.counts[i] += 1 per absorbed token row
        self.counts[0] += 1;
        Ok(())
    }

    /// Absorb one token's activation row into the MoE-tensor
    /// accumulator at the given expert index.
    ///
    /// `row` length must equal `n_per_row`. `expert_id` must be in
    /// `0..n_mat`.
    ///
    /// Algorithm (imatrix.cpp:310-330):
    /// ```text
    /// e.values[expert_id * n_per_row + j] += row[j]²
    /// e.counts[expert_id] += 1
    /// ```
    pub fn absorb_moe(&mut self, expert_id: usize, row: &[f32]) -> Result<(), ImatrixError> {
        if expert_id >= self.n_mat {
            return Err(ImatrixError::CorpusRead {
                path: format!("<accumulator:{}>", self.name),
                detail: format!(
                    "expert_id={} out of range (n_mat={})",
                    expert_id, self.n_mat
                ),
            });
        }
        if row.len() != self.n_per_row {
            return Err(ImatrixError::CorpusRead {
                path: format!("<accumulator:{}>", self.name),
                detail: format!(
                    "row length mismatch: got {}, expected {}",
                    row.len(),
                    self.n_per_row
                ),
            });
        }
        let e_start = expert_id * self.n_per_row;
        for (j, &x) in row.iter().enumerate() {
            self.values[e_start + j] += x * x;
        }
        self.counts[expert_id] += 1;
        Ok(())
    }

    /// True if at least one token has been absorbed into any matrix.
    pub fn has_data(&self) -> bool {
        self.counts.iter().any(|&c| c > 0)
    }
}

/// Registry of per-tensor accumulators.
///
/// Backed by a `BTreeMap` so the iteration order is deterministic by
/// tensor name (matches `save_imatrix`'s `std::sort` at
/// imatrix.cpp:568).
#[derive(Debug, Default)]
pub struct AccumulatorRegistry {
    inner: BTreeMap<String, Accumulator>,
}

impl AccumulatorRegistry {
    /// New empty registry.
    pub fn new() -> Self {
        Self {
            inner: BTreeMap::new(),
        }
    }

    /// Register a new accumulator. If `name` is already present and the
    /// shape (`n_per_row`, `n_mat`) doesn't match, returns the typed
    /// inconsistent-size error (mirrors imatrix.cpp:367-370).
    pub fn register(
        &mut self,
        name: &str,
        n_per_row: usize,
        n_mat: usize,
    ) -> Result<&mut Accumulator, ImatrixError> {
        // Two-phase borrow to satisfy the borrow checker without an
        // unsafe / `polonius_the_crab` workaround:
        //   1. Check shape compatibility under a short immutable borrow.
        //   2. Insert if absent, then `get_mut` once at the end.
        if let Some(existing) = self.inner.get(name) {
            if existing.n_per_row != n_per_row || existing.n_mat != n_mat {
                return Err(ImatrixError::CorpusRead {
                    path: format!("<accumulator:{name}>"),
                    detail: format!(
                        "inconsistent shape on re-register: existing ({},{}) vs new ({},{})",
                        existing.n_per_row, existing.n_mat, n_per_row, n_mat
                    ),
                });
            }
        } else {
            self.inner.insert(
                name.to_string(),
                Accumulator::new(name.to_string(), n_per_row, n_mat),
            );
        }
        Ok(self
            .inner
            .get_mut(name)
            .expect("entry was just registered or shape-checked"))
    }

    /// Move completed banks into the writer without allocating zeroed
    /// replacements for each multi-megabyte operand.
    pub(crate) fn insert_completed(&mut self, bank: Accumulator) -> Result<(), ImatrixError> {
        if bank.counts.len() != bank.n_mat
            || bank.n_mat.checked_mul(bank.n_per_row) != Some(bank.values.len())
            || self.inner.contains_key(&bank.name)
        {
            return Err(ImatrixError::CorpusRead {
                path: bank.name,
                detail: "duplicate or malformed imatrix bank".into(),
            });
        }
        self.inner.insert(bank.name.clone(), bank);
        Ok(())
    }

    /// Lookup an accumulator by name. Returns `None` if not registered.
    pub fn get(&self, name: &str) -> Option<&Accumulator> {
        self.inner.get(name)
    }

    /// Mutable lookup.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut Accumulator> {
        self.inner.get_mut(name)
    }

    /// Iterate accumulators in deterministic (sorted-by-name) order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Accumulator)> {
        self.inner.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Count of registered tensors.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// True if no tensors registered.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

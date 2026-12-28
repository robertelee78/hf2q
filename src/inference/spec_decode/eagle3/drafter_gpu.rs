//! ADR-037 Phase E4b.10b.3 (2026-05-22) — `GpuDrafter` implementing
//! Phase E4a's [`Drafter`] trait via the full forward chain (E4b.1-
//! E4b.10b.2).
//!
//! `GpuDrafter` owns the GPU resources (config + tensors + device +
//! registry) plus the per-spec-decode-step inputs (target model's
//! multi-aux hidden state + base position + embedding table). Each
//! `predict_topk` call:
//!
//! 1. Walks the parent chain via [`TreeContextView::path_tokens`] to
//!    get the token sequence from root to `node_to_expand`.
//! 2. Looks up embeddings for the path tokens from the CPU embed
//!    table.
//! 3. Uploads embeddings to GPU.
//! 4. Runs the full 14-stage forward chain via the test helper at
//!    `forward::run_full_eagle3_forward` (factored out as a public
//!    `dispatch_eagle3_drafter_forward` for production reuse).
//! 5. Extracts top-K via
//!    [`super::drafter::extract_top_k_from_row_logits`].
//! 6. Returns `Vec<DraftCandidate>` conforming to the Phase E4a
//!    contract (descending, unique, finite).
//!
//! ## Scope of this iteration (E4b.10b.3)
//!
//! Single-token decode per `predict_topk` call. The forward operates
//! on `seq_len=1` (last token of the path) without KV cache reuse.
//! Full prefix re-prefill on every call — correct but slow. KV cache
//! management for incremental decode is Phase E4b.10b.4 (next iter).
//!
//! ## Embed lookup
//!
//! Fixtures may provide an F32 table. Production Qwen shares the target's
//! conversion-emitted native Q4_K table and gathers only the selected row;
//! the drafter never expands or re-quantizes that table.

use super::config::Eagle3DrafterConfig;
use super::drafter::{extract_top_k_from_row_logits, DraftCandidate, Drafter, TreeContextView};
use super::kv_cache::DrafterKvCache;
use super::tensors::Eagle3DrafterTensors;
use crate::serve::forward_mlx_shared::MlxQWeight;
use anyhow::{anyhow, ensure, Result};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

enum DrafterEmbedding<'a> {
    F32(&'a [f32]),
    Native(&'a MlxQWeight),
}

/// GPU drafter implementing Phase E4a's [`Drafter`] trait by running
/// the full Eagle3 forward chain.
///
/// Lifetimes:
/// - `cfg`, `tensors`, `device`, `target_aux`, `embed_table` are
///   borrowed for the lifetime of the drafter.
/// - `registry` is borrowed mutably (compute pipelines may be lazily
///   built on first dispatch).
pub struct GpuDrafter<'a> {
    pub cfg: &'a Eagle3DrafterConfig,
    pub tensors: &'a Eagle3DrafterTensors,
    pub device: &'a MlxDevice,
    pub registry: &'a mut KernelRegistry,
    /// Target model's multi-aux concatenated hidden state for the
    /// current spec-decode step. Shape `[1, num_aux * target_hidden_size]`
    /// F32 (single-token decode in this iteration).
    pub target_aux: &'a MlxBuffer,
    embedding: DrafterEmbedding<'a>,
    /// Absolute position of the root tree-node in the target sequence
    /// (used for RoPE linear-position math: position[i] = base_pos +
    /// depths[i] for tree-aware decoding; for this iteration's
    /// single-token path we use linear positions starting at base_pos).
    pub base_pos: u32,
    /// Optional drafter KV cache (Phase E5b Step 3 + Phase E6 fix).
    ///
    /// When `Some`, `predict_topk` uses the cache-aware forward
    /// (`dispatch_eagle3_drafter_forward_with_kv_cache`) and conditions
    /// on the full root-to-node ancestor chain. Cache grows
    /// monotonically across `predict_topk` calls (no rollback during
    /// tree expansion); tree-aware mask selects ancestors per call.
    ///
    /// When `None`, `predict_topk` falls back to the unbatched
    /// single-token-decode path with the original `path.len() == 1`
    /// guard (Phase E4b.10b.3 behavior preserved for backward
    /// compatibility).
    pub kv_cache: Option<DrafterKvCache>,
    /// Phase E6 tree-mask design (2026-05-22): tree-node-idx →
    /// cache slot index. Set after each `predict_topk` call in cache
    /// mode. Used by subsequent calls to build the tree-aware
    /// attention mask: every ancestor of `node_to_expand` whose
    /// `tree_node_cache_slot` is `Some` becomes an attended position.
    ///
    /// This replaces the buggy rollback-based design (Step 3 + Phase
    /// E6 v1): when expanding A2 (sibling of A1) dropped A1's K/V
    /// from cache, later expansion of A1's child B1 had no way to
    /// recover A1's K/V. The tree-mask design keeps ALL nodes in
    /// cache and uses the per-call mask to scope attention.
    pub tree_node_cache_slot: Vec<Option<usize>>,
}

// Manual Debug — MlxBuffer/MlxDevice don't impl Debug consistently
// in mlx-native; print only the architecturally-relevant fields.
impl<'a> std::fmt::Debug for GpuDrafter<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuDrafter")
            .field("cfg.hidden_size", &self.cfg.hidden_size)
            .field("cfg.vocab_size", &self.cfg.vocab_size)
            .field("base_pos", &self.base_pos)
            .finish()
    }
}

impl<'a> GpuDrafter<'a> {
    /// Construct a new GpuDrafter. Validates the embed_table shape
    /// matches cfg.vocab_size * cfg.hidden_size.
    pub fn new(
        cfg: &'a Eagle3DrafterConfig,
        tensors: &'a Eagle3DrafterTensors,
        device: &'a MlxDevice,
        registry: &'a mut KernelRegistry,
        target_aux: &'a MlxBuffer,
        embed_table: &'a [f32],
        base_pos: u32,
    ) -> Result<Self> {
        Self::new_with_embedding(
            cfg,
            tensors,
            device,
            registry,
            target_aux,
            DrafterEmbedding::F32(embed_table),
            base_pos,
        )
    }

    /// Construct a drafter sharing an exact native target embedding table.
    pub fn new_with_native_embedding(
        cfg: &'a Eagle3DrafterConfig,
        tensors: &'a Eagle3DrafterTensors,
        device: &'a MlxDevice,
        registry: &'a mut KernelRegistry,
        target_aux: &'a MlxBuffer,
        embed_weight: &'a MlxQWeight,
        base_pos: u32,
    ) -> Result<Self> {
        ensure!(
            embed_weight.affine.is_none()
                && embed_weight.info.rows == cfg.vocab_size
                && embed_weight.info.cols == cfg.hidden_size,
            "GpuDrafter::new_with_native_embedding: expected native [{}, {}], got {:?} [{}, {}]",
            cfg.vocab_size,
            cfg.hidden_size,
            embed_weight.info.ggml_dtype,
            embed_weight.info.rows,
            embed_weight.info.cols,
        );
        Self::new_with_embedding(
            cfg,
            tensors,
            device,
            registry,
            target_aux,
            DrafterEmbedding::Native(embed_weight),
            base_pos,
        )
    }

    fn new_with_embedding(
        cfg: &'a Eagle3DrafterConfig,
        tensors: &'a Eagle3DrafterTensors,
        device: &'a MlxDevice,
        registry: &'a mut KernelRegistry,
        target_aux: &'a MlxBuffer,
        embedding: DrafterEmbedding<'a>,
        base_pos: u32,
    ) -> Result<Self> {
        cfg.validate()
            .map_err(|e| anyhow!("GpuDrafter::new: cfg invalid: {e}"))?;
        let expected_embed = cfg
            .vocab_size
            .checked_mul(cfg.hidden_size)
            .ok_or_else(|| anyhow!("GpuDrafter::new: vocab_size * hidden_size overflows usize"))?;
        if let DrafterEmbedding::F32(embed_table) = &embedding {
            ensure!(
                embed_table.len() == expected_embed,
                "GpuDrafter::new: embed_table has {} elements, expected {} (vocab_size {} * hidden_size {})",
                embed_table.len(),
                expected_embed,
                cfg.vocab_size,
                cfg.hidden_size
            );
        }
        ensure!(
            target_aux.dtype() == DType::F32,
            "GpuDrafter::new: target_aux dtype must be F32, got {:?}",
            target_aux.dtype()
        );
        // For this iteration's single-token-per-predict_topk pattern,
        // target_aux is expected to be [1, num_aux * target_hidden].
        let expected_target_aux = cfg.fc_input_size();
        ensure!(
            target_aux.element_count() == expected_target_aux,
            "GpuDrafter::new: target_aux has {} elements, expected {} (1 * fc_input_size {})",
            target_aux.element_count(),
            expected_target_aux,
            cfg.fc_input_size()
        );
        // Codex /cfa E4b.10b.3 Minor (2026-05-22): also validate the
        // shape dimensions match the documented [1, fc_input_size]
        // contract (element_count alone allows [fc_input_size] or
        // [fc_input_size, 1] to pass).
        let shape = target_aux.shape();
        ensure!(
            shape == [1, expected_target_aux],
            "GpuDrafter::new: target_aux shape {:?} != [1, {}]",
            shape,
            expected_target_aux
        );
        // Codex /cfa E4 final-gate Major 1 (2026-05-22, re-review):
        // when draft_vocab_size < vocab_size, the manifest MUST
        // include draft_id_to_target_id (else predict_topk would
        // return draft-space token IDs that downstream consumers
        // treat as target-space). Enforce at constructor instead of
        // silently mis-mapping at predict_topk time.
        if cfg.draft_vocab_size != cfg.vocab_size {
            ensure!(
                tensors.draft_id_to_target_id.is_some(),
                "GpuDrafter::new: draft_vocab_size ({}) != vocab_size ({}) requires \
                 tensors.draft_id_to_target_id to be present (set cfg.include_draft_id_mapping=true \
                 and provide the mapping in the safetensors blob)",
                cfg.draft_vocab_size,
                cfg.vocab_size
            );
        }
        Ok(Self {
            cfg,
            tensors,
            device,
            registry,
            target_aux,
            embedding,
            base_pos,
            kv_cache: None,
            tree_node_cache_slot: Vec::new(),
        })
    }

    /// Attach a pre-allocated drafter KV cache. Cache shape must
    /// match `cfg.num_kv_heads` and `cfg.head_dim`.
    ///
    /// After this call, `predict_topk` uses the cache-aware forward
    /// and accepts paths of arbitrary depth (subject to cache
    /// capacity and the invariant that cache.len() == path.len()-1
    /// at entry of each `predict_topk` call).
    pub fn attach_kv_cache(&mut self, cache: DrafterKvCache) -> Result<()> {
        ensure!(
            cache.num_kv_heads == self.cfg.num_kv_heads,
            "GpuDrafter::attach_kv_cache: cache.num_kv_heads ({}) != cfg.num_kv_heads ({})",
            cache.num_kv_heads,
            self.cfg.num_kv_heads
        );
        ensure!(
            cache.head_dim == self.cfg.head_dim,
            "GpuDrafter::attach_kv_cache: cache.head_dim ({}) != cfg.head_dim ({})",
            cache.head_dim,
            self.cfg.head_dim
        );
        ensure!(
            cache.len() == 0,
            "GpuDrafter::attach_kv_cache: cache must be empty at attach (len={})",
            cache.len()
        );
        self.kv_cache = Some(cache);
        self.tree_node_cache_slot.clear();
        Ok(())
    }

    /// Reset the attached KV cache to empty (no-op if no cache).
    /// Called by the orchestrator at the start of each new spec-decode
    /// step before tree expansion begins. Also clears the tree-node
    /// → cache-slot mapping.
    pub fn clear_kv_cache(&mut self) {
        if let Some(c) = self.kv_cache.as_mut() {
            c.clear();
        }
        self.tree_node_cache_slot.clear();
    }

    /// Rollback the KV cache to keep only the positions in `accepted`
    /// (in accepted-order). Delegates to
    /// [`DrafterKvCache::rollback_to_accepted`]. Errors if no cache
    /// is attached.
    ///
    /// The orchestrator calls this after [`crate::inference::spec_decode::eagle3::tree_walk::walk_tree_accept`]
    /// produces the accepted-node list, to compact the cache for the
    /// next spec-decode step.
    pub fn rollback_kv_cache(&mut self, accepted: &[usize]) -> Result<()> {
        let cache = self
            .kv_cache
            .as_mut()
            .ok_or_else(|| anyhow!("GpuDrafter::rollback_kv_cache: no cache attached"))?;
        cache.rollback_to_accepted(accepted)
    }

    /// Returns the current cache length, or 0 if no cache attached.
    pub fn kv_cache_len(&self) -> usize {
        self.kv_cache.as_ref().map(|c| c.len()).unwrap_or(0)
    }

    /// Build the per-call tree-aware attention mask for expanding
    /// `node_to_expand`. Pure function over `tree`, the
    /// `tree_node_cache_slot` mapping, and `pre_len` (cache length
    /// BEFORE the predict_topk call's K/V append).
    ///
    /// Mask shape: `[1, pre_len + 1]` row-major.
    ///   `mask[0, slot] = ATTENDED` for each ancestor's recorded slot.
    ///   `mask[0, pre_len] = ATTENDED` (self).
    ///   `mask[0, _] = MASKED` otherwise (non-ancestors stored in cache
    ///     from previously expanded sibling/cousin branches).
    ///
    /// Validates every ancestor has a recorded cache slot. Errors
    /// if an ancestor slot is out of range.
    pub fn build_tree_mask_for(
        &self,
        tree: &TreeContextView<'_>,
        node_to_expand: usize,
        pre_len: usize,
    ) -> Result<Vec<f32>> {
        // Bounds check first so we return a typed error instead of
        // panicking on indexing if a malformed TreeContextView is
        // passed in.
        ensure!(
            node_to_expand < tree.parents.len(),
            "GpuDrafter::build_tree_mask_for: node_to_expand {} >= tree.parents.len() {}",
            node_to_expand,
            tree.parents.len(),
        );
        let new_kv_len = pre_len + 1;
        let mut mask: Vec<f32> = vec![super::forward::EAGLE3_TREE_MASK_MASKED; new_kv_len];
        mask[pre_len] = super::forward::EAGLE3_TREE_MASK_ATTENDED;
        let mut cursor = tree.parents[node_to_expand];
        while let Some(idx) = cursor {
            ensure!(
                idx < self.tree_node_cache_slot.len() && self.tree_node_cache_slot[idx].is_some(),
                "GpuDrafter::build_tree_mask_for: ancestor {} of node_to_expand {} \
                 has no recorded cache slot",
                idx,
                node_to_expand,
            );
            let slot = self.tree_node_cache_slot[idx].unwrap();
            ensure!(
                slot < pre_len,
                "GpuDrafter::build_tree_mask_for: ancestor {} slot {} >= pre_len {} \
                 (orchestrator violated monotonic-cache invariant)",
                idx,
                slot,
                pre_len
            );
            mask[slot] = super::forward::EAGLE3_TREE_MASK_ATTENDED;
            cursor = tree.parents[idx];
        }
        Ok(mask)
    }

    /// Gather one target embedding row without changing its stored weight
    /// representation.
    fn lookup_embedding_gpu(&mut self, token: u32) -> Result<MlxBuffer> {
        let t = token as usize;
        ensure!(
            t < self.cfg.vocab_size,
            "GpuDrafter::lookup_embedding: token {} >= vocab_size {}",
            token,
            self.cfg.vocab_size
        );
        let mut output = self
            .device
            .alloc_buffer(
                self.cfg.hidden_size * std::mem::size_of::<f32>(),
                DType::F32,
                vec![1, self.cfg.hidden_size],
            )
            .map_err(|e| anyhow!("GpuDrafter::lookup_embedding_gpu: alloc output: {e}"))?;
        match &self.embedding {
            DrafterEmbedding::F32(embed_table) => {
                let start = t.checked_mul(self.cfg.hidden_size).ok_or_else(|| {
                    anyhow!("GpuDrafter::lookup_embedding_gpu: token offset overflow")
                })?;
                let end = start
                    .checked_add(self.cfg.hidden_size)
                    .ok_or_else(|| anyhow!("GpuDrafter::lookup_embedding_gpu: end overflow"))?;
                ensure!(
                    end <= embed_table.len(),
                    "GpuDrafter F32 embedding table too small"
                );
                output
                    .as_mut_slice::<f32>()
                    .map_err(|e| anyhow!("GpuDrafter::lookup_embedding_gpu: map output: {e}"))?
                    .copy_from_slice(&embed_table[start..end]);
            }
            DrafterEmbedding::Native(weight) => {
                let mut ids = self
                    .device
                    .alloc_buffer(4, DType::U32, vec![1])
                    .map_err(|e| anyhow!("GpuDrafter::lookup_embedding_gpu: alloc ID: {e}"))?;
                ids.as_mut_slice::<u32>()
                    .map_err(|e| anyhow!("GpuDrafter::lookup_embedding_gpu: map ID: {e}"))?[0] =
                    token;
                let mut enc = self
                    .device
                    .command_encoder()
                    .map_err(|e| anyhow!("GpuDrafter::lookup_embedding_gpu: encoder: {e}"))?;
                crate::inference::native_codecs::gather_embedding(
                    &mut enc,
                    self.registry,
                    self.device,
                    weight.info.ggml_dtype,
                    &weight.buffer,
                    [weight.info.rows, weight.info.cols],
                    &ids,
                    &output,
                    1,
                    mlx_native::ops::ActivationPrecision::F32,
                )?;
                enc.commit_and_wait_labeled("eagle3.embedding.native")
                    .map_err(|e| anyhow!("GpuDrafter::lookup_embedding_gpu: completion: {e}"))?;
            }
        }
        Ok(output)
    }
}

/// Phase E6 (2026-05-22) — implement `CacheControlDrafter` so the
/// cache-aware orchestrator (`expand_dynamic_tree_with_cache`) can
/// drive `GpuDrafter` generically.
impl<'a> super::dynamic_tree::CacheControlDrafter for GpuDrafter<'a> {
    fn cache_len(&self) -> usize {
        self.kv_cache_len()
    }
    fn clear_cache(&mut self) {
        self.clear_kv_cache();
    }
}

impl<'a> Drafter for GpuDrafter<'a> {
    fn predict_topk(
        &mut self,
        tree: TreeContextView<'_>,
        node_to_expand: usize,
        top_k: usize,
    ) -> Result<Vec<DraftCandidate>> {
        ensure!(top_k > 0, "GpuDrafter::predict_topk: top_k must be > 0");
        // Walk parent chain → token path from root to node_to_expand.
        let path = tree.path_tokens(node_to_expand);
        ensure!(
            !path.is_empty(),
            "GpuDrafter::predict_topk: empty path from node_to_expand {}",
            node_to_expand
        );
        // Phase E6 tree-mask design (2026-05-22):
        //   cache mode: cache grows monotonically; every ancestor of
        //     node_to_expand whose K/V was previously appended is
        //     looked up via self.tree_node_cache_slot. Mask selects
        //     ancestor slots + the new slot (= cache.len()).
        //   no-cache mode: preserves E4b.10b.3 — only root expansion.
        let has_cache = self.kv_cache.is_some();
        if has_cache {
            // Every ancestor of node_to_expand (excluding node itself)
            // must have a recorded cache slot — i.e., must have been
            // expanded previously. The orchestrator ensures this by
            // expanding parents before children (best-first invariant:
            // a node can only be on the heap after its parent has been
            // expanded).
            let mut cursor = tree.parents[node_to_expand];
            while let Some(idx) = cursor {
                ensure!(
                    idx < self.tree_node_cache_slot.len()
                        && self.tree_node_cache_slot[idx].is_some(),
                    "GpuDrafter::predict_topk (tree-mask cache mode): ancestor {} of \
                     node_to_expand {} has no recorded cache slot (orchestrator must \
                     expand parents before children)",
                    idx,
                    node_to_expand,
                );
                cursor = tree.parents[idx];
            }
        } else {
            // Codex /cfa E4 final-gate Major 2 re-review (2026-05-22):
            // cache-less single-token decode supports root expansion only.
            ensure!(
                path.len() == 1,
                "GpuDrafter::predict_topk (no-cache mode): path length {} != 1 \
                 (only ROOT expansion supported without KV cache — attach a cache \
                 via attach_kv_cache to enable depth>1 path conditioning)",
                path.len()
            );
        }
        // Use the LAST path token as the input embedding (node_to_expand's
        // token). Cache-aware forward conditions on ancestors via the cache;
        // cache-less forward sees only this token.
        let last_token = *path.last().unwrap();
        let embed_gpu = self.lookup_embedding_gpu(last_token)?;

        // Depth-adjusted RoPE position.
        let depth_from_root = path.len() - 1; // node_to_expand's depth
        let depth_u32: u32 = u32::try_from(depth_from_root).map_err(|_| {
            anyhow!(
                "GpuDrafter::predict_topk: depth {} exceeds u32::MAX",
                depth_from_root
            )
        })?;
        let abs_pos = self.base_pos.checked_add(depth_u32).ok_or_else(|| {
            anyhow!(
                "GpuDrafter::predict_topk: base_pos {} + depth {} overflows u32",
                self.base_pos,
                depth_u32
            )
        })?;
        // Dispatch the appropriate forward variant.
        let logits_vec = if self.kv_cache.is_some() {
            // Phase E6: build tree-aware mask BEFORE the cache append.
            // Cache state at entry: cache.len() = N (some non-negative
            // integer, monotonically growing). After append: cache.len()
            // = N+1 with node_to_expand's K/V at slot N.
            //
            // Mask shape [1, N+1]:
            //   mask[0, ancestor_slot] = ATTENDED for each ancestor
            //   mask[0, N]             = ATTENDED (self)
            //   mask[0, _]             = MASKED otherwise
            let pre_len = self.kv_cache.as_ref().unwrap().len();
            let mask = self.build_tree_mask_for(&tree, node_to_expand, pre_len)?;
            // Dispatch with tree-aware mask.
            let cache = self.kv_cache.as_mut().unwrap();
            let result = super::forward::dispatch_eagle3_drafter_forward_with_kv_cache(
                self.device,
                self.registry,
                self.target_aux,
                &embed_gpu,
                self.tensors,
                self.cfg,
                1,
                abs_pos,
                cache,
                Some(&mask),
            )?;
            // Record node_to_expand's cache slot (= pre_len, since
            // cache.append wrote at slot pre_len). Grow vec if needed.
            if node_to_expand >= self.tree_node_cache_slot.len() {
                self.tree_node_cache_slot.resize(node_to_expand + 1, None);
            }
            self.tree_node_cache_slot[node_to_expand] = Some(pre_len);
            result
        } else {
            super::forward::dispatch_eagle3_drafter_forward(
                self.device,
                self.registry,
                self.target_aux,
                &embed_gpu,
                self.tensors,
                self.cfg,
                1, // seq_len = 1
                abs_pos,
            )?
        };

        // Extract top-K from logits row.
        let raw_candidates = extract_top_k_from_row_logits(&logits_vec, top_k)?;
        // Codex /cfa E4 final-gate Major 1 (2026-05-22): when the
        // drafter uses fast-vocab projection (draft_vocab_size <
        // vocab_size), lm_head produces logits over the DRAFT vocab.
        // The returned token IDs must be remapped through
        // `tensors.draft_id_to_target_id` to target-vocab IDs so the
        // tree expansion + KV cache + sampler operate in target's
        // vocabulary space.
        let candidates = if let Some(map) = &self.tensors.draft_id_to_target_id {
            // ADR-038 G4-CFA-5d (2026-05-23): the d2t array (draft→target
            // vocab remap) is NOT guaranteed injective. RedHatAI's published
            // Gemma 4 31B drafter ships a 32K-draft → 262K-target d2t in
            // which distinct draft slots can legitimately map to the same
            // target token (verified empirically: draft positions producing
            // target token 466 collide). Per EAGLE-3 paper semantics
            // (vllm-project/speculators), the right behavior is to dedupe
            // post-remap keeping the highest log_prob entry. Since
            // raw_candidates is sorted descending by log_prob, the FIRST
            // occurrence of each target token wins.
            let mut remapped = Vec::with_capacity(raw_candidates.len());
            let mut seen: std::collections::HashSet<u32> =
                std::collections::HashSet::with_capacity(raw_candidates.len());
            for c in raw_candidates {
                let draft_idx = c.token as usize;
                ensure!(
                    draft_idx < map.len(),
                    "GpuDrafter::predict_topk: draft token {} exceeds draft_id_to_target_id length {}",
                    c.token,
                    map.len()
                );
                let target_id = map[draft_idx];
                ensure!(
                    target_id >= 0 && (target_id as usize) < self.cfg.vocab_size,
                    "GpuDrafter::predict_topk: draft_id_to_target_id[{}] = {} not in [0, vocab_size={})",
                    draft_idx,
                    target_id,
                    self.cfg.vocab_size
                );
                let target_u32: u32 = u32::try_from(target_id).map_err(|_| {
                    anyhow!(
                        "GpuDrafter::predict_topk: target_id {} exceeds u32::MAX",
                        target_id
                    )
                })?;
                if seen.insert(target_u32) {
                    remapped.push(DraftCandidate {
                        token: target_u32,
                        log_prob: c.log_prob,
                    });
                }
            }
            remapped
        } else {
            // No mapping: draft_vocab_size == vocab_size assumed.
            // (Config validation in dispatch_eagle3_lm_head enforces
            // this for the tied-lm-head path; the untied path with
            // draft_vocab < vocab REQUIRES the mapping or downstream
            // consumers would treat draft IDs as target IDs.)
            raw_candidates
        };
        Ok(candidates)
    }
}

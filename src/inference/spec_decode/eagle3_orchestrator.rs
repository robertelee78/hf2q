//! ADR-037 Phase E6 F3 — EAGLE-3 multi-layer tree-verify orchestrator.
//!
//! This module is the bounded-context join between the Qwen35 verifier and
//! the EAGLE-3 drafter. The target model exposes one verifier entry point;
//! this orchestrator owns the speculative loop, dynamic tree, hidden capture,
//! drafter KV cache discipline, and accept-walk bookkeeping.

use anyhow::{anyhow, ensure, Context, Result};
use mlx_native::{DType, MlxBuffer, MlxDevice};

use crate::core::traits::activation_capture::LayerActivations;
use crate::inference::models::qwen35::kv_cache::HybridKvCache;
use crate::inference::models::qwen35::model::Qwen35Model;
use crate::inference::models::qwen35::Qwen35Variant;
use crate::inference::spec_decode::eagle3::config::Eagle3DrafterConfig;
use crate::inference::spec_decode::eagle3::drafter_gpu::GpuDrafter;
use crate::inference::spec_decode::eagle3::dynamic_tree::{
    expand_dynamic_tree_with_cache, DynamicTreeConfig, ExpandedTree,
};
use crate::inference::spec_decode::eagle3::kv_cache::DrafterKvCache;
use crate::inference::spec_decode::eagle3::multi_layer_hidden::Eagle3HiddenCollector;
use crate::inference::spec_decode::eagle3::tensors::Eagle3DrafterTensors;
use crate::inference::spec_decode::eagle3::tree_walk::walk_tree_accept;

/// FFN topology of the Qwen35 target model — determines which per-layer
/// kernel is called inside the EAGLE-3 tree-verify loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnTopology {
    /// All layers use dense SwiGLU FFN (Qwen 3.6 27B). Routes to F2.
    Dense,
    /// All layers use MoE FFN (Qwen 3.6 35B-A3B). Routes to F4.
    Moe,
}

impl FfnTopology {
    /// Infer topology from a loaded `Qwen35Model`.
    pub fn from_model(model: &Qwen35Model) -> Self {
        match model.cfg.variant {
            Qwen35Variant::Moe => FfnTopology::Moe,
            Qwen35Variant::Dense => FfnTopology::Dense,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Eagle3OrchestratorConfig {
    pub dynamic_tree: DynamicTreeConfig,
    pub target_capture_layers: Vec<usize>,
    pub hidden_size: usize,
    pub n_layers: usize,
    pub vocab_size: usize,
    pub max_new_tokens: usize,
    pub eos_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// FFN topology — auto-detected from the model at construction time.
    pub ffn_topology: FfnTopology,
}

impl Eagle3OrchestratorConfig {
    pub fn validate(&self, drafter_cfg: &Eagle3DrafterConfig) -> Result<()> {
        self.dynamic_tree.validate()?;
        ensure!(self.dynamic_tree.budget > 0, "budget must be > 0");
        ensure!(self.dynamic_tree.max_depth > 0, "max_depth must be > 0");
        ensure!(
            self.dynamic_tree.max_depth <= self.dynamic_tree.budget,
            "max_depth cannot exceed budget"
        );
        ensure!(self.max_new_tokens > 0, "max_new_tokens must be > 0");
        ensure!(self.n_layers > 0, "n_layers must be > 0");
        ensure!(self.hidden_size > 0, "hidden_size must be > 0");
        ensure!(self.vocab_size > 0, "vocab_size must be > 0");
        ensure!(
            !self.target_capture_layers.is_empty(),
            "target_capture_layers must be non-empty"
        );
        for &layer in &self.target_capture_layers {
            ensure!(
                layer < self.n_layers,
                "capture_layer {} >= n_layers {}",
                layer,
                self.n_layers
            );
        }
        drafter_cfg
            .validate()
            .map_err(|e| anyhow!("drafter_cfg invalid: {e}"))?;
        ensure!(
            drafter_cfg.num_aux_hidden_states == self.target_capture_layers.len(),
            "drafter num_aux_hidden_states {} != target_capture_layers.len() {}",
            drafter_cfg.num_aux_hidden_states,
            self.target_capture_layers.len()
        );
        ensure!(
            drafter_cfg.fc_input_size() == self.target_capture_layers.len() * self.hidden_size,
            "drafter fc_input_size {} != target_capture_layers.len({}) * hidden_size({})",
            drafter_cfg.fc_input_size(),
            self.target_capture_layers.len(),
            self.hidden_size
        );
        Ok(())
    }

    pub fn qwen35_default(
        model: &Qwen35Model,
        max_new_tokens: usize,
        eos: &[u32],
        ignore_eos: bool,
    ) -> Self {
        Self {
            dynamic_tree: DynamicTreeConfig {
                budget: std::env::var("HF2Q_EAGLE3_TREE_BUDGET")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(10),
                max_depth: std::env::var("HF2Q_EAGLE3_TREE_MAX_DEPTH")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(4),
                top_k: std::env::var("HF2Q_EAGLE3_TOP_K")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(3),
            },
            target_capture_layers: vec![1, 16, 31, 46, 61]
                .into_iter()
                .filter(|&i| i < model.cfg.num_hidden_layers as usize)
                .collect(),
            hidden_size: model.cfg.hidden_size as usize,
            n_layers: model.cfg.num_hidden_layers as usize,
            vocab_size: model.cfg.vocab_size as usize,
            max_new_tokens,
            eos_token_ids: eos.to_vec(),
            ignore_eos,
            ffn_topology: FfnTopology::from_model(model),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Eagle3IterationOutput {
    pub tree: ExpandedTree,
    pub verifier_argmax: Vec<u32>,
    pub accepted: Vec<usize>,
    pub emitted_tokens: Vec<u32>,
    pub prefix_len_after: usize,
}

pub struct Eagle3Orchestrator<'a> {
    pub cfg: Eagle3OrchestratorConfig,
    pub drafter_cfg: &'a Eagle3DrafterConfig,
    pub drafter_tensors: &'a Eagle3DrafterTensors,
    pub kv_cache: HybridKvCache,
    last_token: u32,
    prefix_len: usize,
    last_aux_hidden: Vec<f32>,
}

impl<'a> Eagle3Orchestrator<'a> {
    pub fn new(
        model: &Qwen35Model,
        cfg: Eagle3OrchestratorConfig,
        drafter_cfg: &'a Eagle3DrafterConfig,
        drafter_tensors: &'a Eagle3DrafterTensors,
        max_seq_len: usize,
    ) -> Result<Self> {
        cfg.validate(drafter_cfg)?;
        model
            .ensure_gpu_cache_primed()
            .context("Eagle3Orchestrator::new ensure_gpu_cache_primed")?;
        let kv_cache = model.with_gpu_cache_mut(|device, _| {
            HybridKvCache::new(&model.cfg, device, max_seq_len as u32, 1)
                .context("allocate EAGLE-3 verifier KV cache")
        })?;
        Ok(Self {
            cfg,
            drafter_cfg,
            drafter_tensors,
            kv_cache,
            last_token: 0,
            prefix_len: 0,
            last_aux_hidden: Vec::new(),
        })
    }

    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    pub fn run_iteration(&mut self, model: &Qwen35Model) -> Result<Eagle3IterationOutput> {
        ensure!(self.prefix_len > 0, "run_iteration called before prefill");
        ensure!(
            self.prefix_len + self.cfg.dynamic_tree.budget <= self.kv_cache.max_seq_len as usize,
            "EAGLE-3 verifier cache overflow: prefix_len {} + budget {} > max_seq_len {}",
            self.prefix_len,
            self.cfg.dynamic_tree.budget,
            self.kv_cache.max_seq_len
        );

        let base_pos = u32::try_from(self.prefix_len)
            .context("prefix_len exceeds u32 for drafter base_pos")?;
        let target_aux_host = self.last_aux_hidden.clone();
        let tree = model.with_gpu_cache_mut(|device, registry| {
            let target_aux =
                upload_f32_device(device, &target_aux_host, vec![1, target_aux_host.len()])
                    .context("upload EAGLE-3 target_aux")?;
            let native_embedding = model.token_embd_native.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Qwen EAGLE-3 requires the model's native target embedding table")
            })?;
            let mut drafter = GpuDrafter::new_with_native_embedding(
                self.drafter_cfg,
                self.drafter_tensors,
                device,
                registry,
                &target_aux,
                native_embedding,
                base_pos,
            )
            .context("construct GpuDrafter")?;
            let cache = DrafterKvCache::new(
                device,
                self.drafter_cfg.num_kv_heads,
                self.cfg.dynamic_tree.budget.max(1),
                self.drafter_cfg.head_dim,
            )
            .context("allocate EAGLE-3 drafter KV cache")?;
            drafter.attach_kv_cache(cache)?;
            let tree = expand_dynamic_tree_with_cache(
                self.last_token,
                &mut drafter,
                &self.cfg.dynamic_tree,
            )?;
            Ok(tree)
        })?;

        let tree_mask = tree.build_tree_mask(self.prefix_len)?;
        let positions = positions_for_tree(&tree, self.prefix_len)?;
        let mut collector = Eagle3HiddenCollector::new(
            self.cfg.target_capture_layers.clone(),
            tree.len(),
            self.cfg.hidden_size,
        )?;
        let logits = model.forward_tree_verify_gpu(
            &tree.tokens,
            &tree_mask,
            &positions,
            self.prefix_len,
            &mut self.kv_cache,
            &mut collector,
        )?;
        let verifier_argmax = argmax_rows(&logits, self.cfg.vocab_size)?;
        let accepted = walk_tree_accept(&tree, &verifier_argmax)?;

        let mut emitted_tokens: Vec<u32> = accepted
            .iter()
            .skip(1)
            .map(|&idx| tree.tokens[idx])
            .collect();
        if emitted_tokens.is_empty() {
            emitted_tokens.push(verifier_argmax[0]);
        }

        // ADR-040 §6.1.55 (iter-A4-cont-acceptance-telemetry, 2026-05-30) —
        // emit per-step acceptance metric for the future empirical
        // inflection-point measurement (dossier §1.5 + §6).  Skip-mode
        // / no-telemetry: routes through the no-op
        // [`crate::inference::spec_decode::emit_acceptance_metric`]
        // seam.  Production wiring lands at
        // iter-A4-cont-acceptance-telemetry-prod, gated on the
        // `/metrics` schema extension per dossier §6 + §7.  Pre-A4
        // single-seq path: `SlotId(0)` because the legacy
        // [`Eagle3Orchestrator`] owns a single-seq KV cache (the
        // multi-seq variant rides on a future drafter-dispatcher per
        // iter-A4-cont-drafter-dispatcher).
        let drafted_tokens = tree.len().saturating_sub(1) as u32;
        let accepted_tokens = accepted.len().saturating_sub(1) as u32;
        crate::inference::spec_decode::emit_acceptance_metric(
            crate::inference::spec_decode::SpecDecodeAcceptanceMetric::new(
                crate::serve::multi_seq_kv::SlotId(0),
                accepted_tokens,
                drafted_tokens,
                0,
            ),
        );

        let tail_idx = *accepted.last().unwrap_or(&0);
        self.last_aux_hidden = collector_row(
            collector.concatenated_hidden()?,
            tail_idx,
            collector.fc_input_size(),
        )?;
        self.last_token = *emitted_tokens
            .last()
            .ok_or_else(|| anyhow!("EAGLE-3 iteration emitted no token"))?;
        self.prefix_len += emitted_tokens.len();

        Ok(Eagle3IterationOutput {
            tree,
            verifier_argmax,
            accepted,
            emitted_tokens,
            prefix_len_after: self.prefix_len,
        })
    }

    pub fn generate(
        &mut self,
        model: &Qwen35Model,
        prompt_tokens: &[u32],
        tokenizer: Option<&tokenizers::Tokenizer>,
    ) -> Result<Vec<u32>> {
        ensure!(
            !prompt_tokens.is_empty(),
            "EAGLE-3 prompt must be non-empty"
        );
        let pos = qwen_positions(prompt_tokens.len())?;
        let mut acts = LayerActivations {
            num_layers: self.cfg.n_layers as u32,
            seq_len: prompt_tokens.len() as u32,
            hidden_size: self.cfg.hidden_size as u32,
            layer_inputs: Vec::with_capacity(self.cfg.n_layers),
            layer_outputs: Vec::with_capacity(self.cfg.n_layers),
            target_layer_filter: Some(self.cfg.target_capture_layers.clone()),
        };
        let logits = model
            .forward_gpu_with_capture(prompt_tokens, &pos, &mut self.kv_cache, &mut acts)
            .context("EAGLE-3 initial prefill")?;
        let first = argmax_last_row(&logits, self.cfg.vocab_size)?;
        self.last_aux_hidden = capture_last_token_hidden_from_prefill(
            &acts,
            &self.cfg.target_capture_layers,
            prompt_tokens.len() - 1,
            self.cfg.hidden_size,
        )?;
        self.last_token = first;
        self.prefix_len = prompt_tokens.len();

        let mut out = Vec::with_capacity(self.cfg.max_new_tokens);
        while out.len() < self.cfg.max_new_tokens {
            let iter = self.run_iteration(model)?;
            for tok in iter.emitted_tokens {
                if out.len() >= self.cfg.max_new_tokens {
                    break;
                }
                if let Some(tokz) = tokenizer {
                    if let Ok(s) = tokz.decode(&[tok], false) {
                        print!("{s}");
                    }
                }
                out.push(tok);
                if !self.cfg.ignore_eos && self.cfg.eos_token_ids.contains(&tok) {
                    return Ok(out);
                }
            }
        }
        Ok(out)
    }
}

pub fn default_qwen35_eagle3_drafter_config(model: &Qwen35Model) -> Eagle3DrafterConfig {
    let capture_count = 5usize.min(model.cfg.num_hidden_layers as usize).max(1);
    Eagle3DrafterConfig {
        hidden_size: model.cfg.hidden_size as usize,
        intermediate_size: (model.cfg.hidden_size as usize * 8 / 3).max(256),
        head_dim: 128,
        num_q_heads: (model.cfg.hidden_size as usize / 128).max(1),
        num_kv_heads: ((model.cfg.hidden_size as usize / 128).max(1) / 5).max(1),
        vocab_size: model.cfg.vocab_size as usize,
        draft_vocab_size: model.cfg.vocab_size as usize,
        target_hidden_size: model.cfg.hidden_size as usize,
        num_aux_hidden_states: capture_count,
        rms_norm_eps: model.cfg.rms_norm_eps,
        norm_before_fc: false,
        fc_norm: true,
        use_qk_norm: true,
        attention_bias: false,
        tie_lm_head: false,
        include_draft_id_mapping: true,
        has_own_embed_tokens: true,
        rope_theta: model.cfg.rope_theta as f32,
        rope_dim: 128,
        norm_before_residual: false,
    }
}

fn qwen_positions(seq_len: usize) -> Result<Vec<i32>> {
    let mut out = Vec::with_capacity(seq_len * 4);
    for i in 0..seq_len {
        let p = i32::try_from(i).context("position exceeds i32")?;
        out.extend_from_slice(&[p, p, p, p]);
    }
    Ok(out)
}

fn positions_for_tree(tree: &ExpandedTree, prefix_len: usize) -> Result<Vec<i32>> {
    let mut out = Vec::with_capacity(tree.len() * 4);
    for &depth in &tree.depths {
        let p = prefix_len
            .checked_add(depth)
            .ok_or_else(|| anyhow!("tree position overflow"))?;
        let p = i32::try_from(p).context("tree position exceeds i32")?;
        out.extend_from_slice(&[p, p, p, p]);
    }
    Ok(out)
}

fn argmax_rows(logits: &[f32], vocab: usize) -> Result<Vec<u32>> {
    ensure!(vocab > 0, "argmax_rows: vocab must be > 0");
    ensure!(
        logits.len() % vocab == 0,
        "argmax_rows: logits len {} not divisible by vocab {}",
        logits.len(),
        vocab
    );
    let mut out = Vec::with_capacity(logits.len() / vocab);
    for row in logits.chunks_exact(vocab) {
        out.push(argmax_row(row)?);
    }
    Ok(out)
}

fn argmax_last_row(logits: &[f32], vocab: usize) -> Result<u32> {
    ensure!(
        logits.len() >= vocab,
        "argmax_last_row: logits shorter than vocab"
    );
    argmax_row(&logits[logits.len() - vocab..])
}

fn argmax_row(row: &[f32]) -> Result<u32> {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val || (v == best_val && i < best_idx) {
            best_idx = i;
            best_val = v;
        }
    }
    u32::try_from(best_idx).context("argmax exceeds u32")
}

fn collector_row(buf: &[f32], row: usize, width: usize) -> Result<Vec<f32>> {
    let start = row
        .checked_mul(width)
        .ok_or_else(|| anyhow!("collector row offset overflow"))?;
    let end = start
        .checked_add(width)
        .ok_or_else(|| anyhow!("collector row end overflow"))?;
    ensure!(end <= buf.len(), "collector row out of bounds");
    Ok(buf[start..end].to_vec())
}

pub fn capture_last_token_hidden_from_prefill(
    acts: &LayerActivations,
    target_layers: &[usize],
    last_token_pos: usize,
    hidden_size: usize,
) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(target_layers.len() * hidden_size);
    for &layer_idx in target_layers {
        let slab = acts
            .layer_outputs
            .get(layer_idx)
            .ok_or_else(|| anyhow!("missing prefill capture for layer {layer_idx}"))?;
        let start = last_token_pos
            .checked_mul(hidden_size)
            .ok_or_else(|| anyhow!("prefill hidden offset overflow"))?;
        let end = start
            .checked_add(hidden_size)
            .ok_or_else(|| anyhow!("prefill hidden end overflow"))?;
        ensure!(
            end <= slab.len(),
            "prefill capture layer {} len {} too short for token {} hidden {}",
            layer_idx,
            slab.len(),
            last_token_pos,
            hidden_size
        );
        out.extend_from_slice(&slab[start..end]);
    }
    Ok(out)
}

fn upload_f32_device(device: &MlxDevice, data: &[f32], shape: Vec<usize>) -> Result<MlxBuffer> {
    let bytes = data
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("upload_f32_device byte size overflow"))?;
    let mut buf = device
        .alloc_buffer(bytes, DType::F32, shape)
        .map_err(|e| anyhow!("upload_f32_device alloc: {e}"))?;
    buf.as_mut_slice::<f32>()
        .map_err(|e| anyhow!("upload_f32_device slice: {e}"))?
        .copy_from_slice(data);
    Ok(buf)
}

// ── ADR-038 G4-CFA-4: ModelFamily + Gemma4Eagle3Orchestrator ─────────────────

/// Target model family for EAGLE-3 speculative decoding dispatch.
///
/// Used by [`Gemma4Eagle3Orchestrator`] to identify the model architecture.
/// The Qwen35 path continues to use [`Eagle3Orchestrator`] (no change).
/// Gemma4 orchestration uses [`Gemma4Eagle3Orchestrator`] which calls
/// [`crate::inference::models::gemma4::model::MlxModelWeights::forward_tree_verify_gpu`].
///
/// Trait extraction (ModelFamily → `TreeVerifyTarget` trait) is deferred
/// to a post-SOTA cleanup pass per ADR-038 §3.4.6 risk #5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    /// Qwen 3.5/3.6 dense (27B). Uses `Eagle3Orchestrator`.
    Qwen35Dense,
    /// Qwen 3.6 MoE (35B-A3B). Uses `Eagle3Orchestrator` with `FfnTopology::Moe`.
    Qwen35Moe,
    /// Gemma 4 dense (31B). Uses `Gemma4Eagle3Orchestrator`.
    Gemma4Dense,
}

/// EAGLE-3 orchestrator for the Gemma 4 dense target model.
///
/// Parallel to [`Eagle3Orchestrator`] but calls
/// `MlxModelWeights::forward_tree_verify_gpu_with_cache` (shipped by
/// G4-CFA-5c) instead of `Qwen35Model::forward_tree_verify_gpu`. The
/// Gemma 4 verifier needs persistent per-layer F32 K/V across iterations
/// (heterogeneous shape: sliding 16 KV heads × 256 head_dim, global
/// 2 × 512), so this orchestrator owns the cache as `kv_caches_f32`,
/// allocated lazily once in `prefill` and threaded `&mut` into
/// `run_iteration`. Double-prefill is a hard `ensure!()` error.
///
/// Per ADR-038 §3.4.6 risk #5: this is a deliberate parallel orchestrator
/// (duplication ~200 LOC) to unblock CFA-5/6 without the time cost of
/// full trait extraction. Post-SOTA bench, extract `TreeVerifyTarget`.
///
/// # INV-ORCH-LIFETIME (ADR-038 G4-CFA-5c codex review MED disposition)
///
/// `kv_caches_f32` owns `MlxBuffer` allocations bound to the
/// `MlxDevice` that the caller's `GpuContext` exposes at `prefill`
/// time. The Rust type system does NOT tie the orchestrator's lifetime
/// to that device — callers MUST drop the orchestrator (or at minimum
/// `mem::take` the cache) BEFORE dropping the `GpuContext` it was
/// allocated against. Current call sites (Layer B smoke,
/// `g4_cfa5_redhatai_end_to_end_smoke_2026_05_23`, and the planned
/// CFA-6 bench harness) construct `gpu` before `orch` and drop in
/// reverse stack order, which satisfies the contract by construction.
/// Codex's 2026-05-23 review flagged this as a residual lifetime
/// assumption; queen Phase 3 dispositioned it `document_now`, with
/// hard RAII enforcement deferred to a future cleanup pass once a real
/// drop-ordering incident materializes.
pub struct Gemma4Eagle3Orchestrator<'a> {
    pub cfg: Eagle3OrchestratorConfig,
    pub drafter_cfg: &'a Eagle3DrafterConfig,
    pub drafter_tensors: &'a Eagle3DrafterTensors,
    last_token: u32,
    prefix_len: usize,
    last_aux_hidden: Vec<f32>,
    kv_capacity: usize,
    kv_caches_f32: Vec<(mlx_native::MlxBuffer, mlx_native::MlxBuffer)>,
}

impl<'a> Gemma4Eagle3Orchestrator<'a> {
    pub fn new(
        cfg: Eagle3OrchestratorConfig,
        drafter_cfg: &'a Eagle3DrafterConfig,
        drafter_tensors: &'a Eagle3DrafterTensors,
        kv_capacity: usize,
    ) -> Result<Self> {
        cfg.validate(drafter_cfg)?;
        ensure!(
            kv_capacity > 0,
            "Gemma4Eagle3Orchestrator::new: kv_capacity must be > 0"
        );
        Ok(Self {
            cfg,
            drafter_cfg,
            drafter_tensors,
            last_token: 0,
            prefix_len: 0,
            last_aux_hidden: Vec::new(),
            kv_capacity,
            kv_caches_f32: Vec::new(),
        })
    }

    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    pub fn last_token(&self) -> u32 {
        self.last_token
    }

    pub fn last_aux_hidden(&self) -> &[f32] {
        &self.last_aux_hidden
    }

    /// ADR-038 G4-CFA-5c (2026-05-23): Prefill the orchestrator with a prompt.
    ///
    /// Runs the prompt through
    /// `MlxModelWeights::forward_tree_verify_gpu_with_cache` as a causal-masked
    /// prefix (`prefix_len=0`, mask is the lower-triangular `[N, N]` matrix).
    /// Allocates the per-layer F32 KV cache exactly once on first call via
    /// `model.alloc_tree_verify_kv_caches`; the same cache is reused by all
    /// subsequent `run_iteration()` calls so the verifier retains full KV
    /// context across iterations.
    ///
    /// Captures the LAST token's per-layer aux hidden (concatenated across
    /// `target_capture_layers`) to seed the drafter on the first
    /// `run_iteration()` call. Picks `last_token = argmax(logits[N-1])` as
    /// the first verifier-confirmed token (matches `Eagle3Orchestrator::
    /// generate_with_token_stream` semantics on the Qwen35 path).
    ///
    /// After this call: `prefix_len == prompt.len()`, `last_token == argmax
    /// of the prompt's last logit row`, `last_aux_hidden == aux capture of
    /// position `prompt.len() - 1``. The first new token emitted by
    /// `run_iteration()` will be `last_token` (the orchestrator's contract).
    ///
    /// Calling `prefill` twice on the same orchestrator is a hard error
    /// (ensure!() fires) — re-use requires constructing a new orchestrator.
    pub fn prefill(
        &mut self,
        model: &crate::inference::models::gemma4::model::MlxModelWeights,
        gpu: &mut crate::serve::gpu::GpuContext,
        prompt_tokens: &[u32],
    ) -> Result<()> {
        ensure!(
            !prompt_tokens.is_empty(),
            "Gemma4Eagle3Orchestrator::prefill: prompt_tokens must be non-empty"
        );
        let n = prompt_tokens.len();
        ensure!(
            n <= self.kv_capacity,
            "Gemma4Eagle3Orchestrator::prefill: prompt_tokens.len({}) > kv_capacity({})",
            n,
            self.kv_capacity,
        );
        ensure!(
            self.kv_caches_f32.is_empty(),
            "Gemma4Eagle3Orchestrator::prefill: called twice on the same orchestrator \
             (kv_caches_f32 already allocated — construct a new orchestrator to re-prefill)"
        );

        // Allocate the persistent per-layer F32 KV cache (once, here in prefill).
        // The same Vec is reused by all run_iteration calls via &mut self.kv_caches_f32.
        {
            let device = gpu.device().clone();
            self.kv_caches_f32 = model
                .alloc_tree_verify_kv_caches(&device, self.kv_capacity)
                .context("Gemma4Eagle3Orchestrator::prefill: alloc_tree_verify_kv_caches")?;
        }

        // Build causal mask [N, N]: row r attends to cols 0..=r (ATTENDED=0.0)
        // and -65504.0 for r < col < N. Matches `dynamic_tree::build_tree_mask`'s
        // ATTENDED/MASKED constants and `tree_attention.metal`'s mask semantics.
        const ATTENDED: f32 = 0.0;
        const MASKED: f32 = -65504.0;
        let mut mask = vec![MASKED; n * n];
        for r in 0..n {
            for c in 0..=r {
                mask[r * n + c] = ATTENDED;
            }
        }

        // Positions = 0..N (RoPE positions matching prefix offset).
        let positions: Vec<u32> = (0..n as u32).collect();

        let mut collector = Eagle3HiddenCollector::new(
            self.cfg.target_capture_layers.clone(),
            n,
            self.cfg.hidden_size,
        )?;

        let logits = model
            .forward_tree_verify_gpu_with_cache(
                prompt_tokens,
                &mask,
                &positions,
                /*prefix_len=*/ 0,
                self.kv_capacity,
                gpu,
                &mut self.kv_caches_f32,
                &mut collector,
            )
            .context("Gemma4Eagle3Orchestrator::prefill: forward_tree_verify_gpu_with_cache")?;

        // Last position's argmax = first verifier-confirmed token.
        let vocab = self.cfg.vocab_size;
        ensure!(
            logits.len() == n * vocab,
            "Gemma4Eagle3Orchestrator::prefill: logits len {} != n({}) * vocab({})",
            logits.len(),
            n,
            vocab
        );
        let last_row = &logits[(n - 1) * vocab..n * vocab];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in last_row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        self.last_token = u32::try_from(best_idx)
            .context("Gemma4Eagle3Orchestrator::prefill: argmax exceeds u32")?;

        // Last position's aux hidden = drafter seed for first run_iteration.
        self.last_aux_hidden = collector_row(
            collector.concatenated_hidden()?,
            n - 1,
            collector.fc_input_size(),
        )?;
        self.prefix_len = n;
        Ok(())
    }

    pub fn run_iteration(
        &mut self,
        model: &crate::inference::models::gemma4::model::MlxModelWeights,
        gpu: &mut crate::serve::gpu::GpuContext,
    ) -> Result<Eagle3IterationOutput> {
        ensure!(
            self.prefix_len > 0,
            "Gemma4Eagle3Orchestrator::run_iteration: called before prefill"
        );
        ensure!(!self.kv_caches_f32.is_empty(), "Gemma4Eagle3Orchestrator::run_iteration: kv_caches_f32 uninitialized (called before prefill)");
        ensure!(
            self.prefix_len + self.cfg.dynamic_tree.budget <= self.kv_capacity,
            "Gemma4Eagle3Orchestrator: verifier capacity overflow: prefix_len {} + budget {} > kv_capacity {}",
            self.prefix_len,
            self.cfg.dynamic_tree.budget,
            self.kv_capacity
        );

        let base_pos = u32::try_from(self.prefix_len)
            .context("Gemma4Eagle3Orchestrator: prefix_len exceeds u32 for drafter base_pos")?;

        let target_aux_host = self.last_aux_hidden.clone();

        // Expand the draft tree using device + registry from gpu.split().
        // This block is separate from the verifier call so the borrow on
        // `gpu` is released before `forward_tree_verify_gpu` takes `&mut gpu`.
        let tree = {
            let (exec, registry) = gpu.split();
            let device = exec.device();
            let target_aux =
                upload_f32_device(device, &target_aux_host, vec![1, target_aux_host.len()])
                    .context("Gemma4Eagle3Orchestrator: upload target_aux")?;
            let mut drafter = GpuDrafter::new_with_native_embedding(
                self.drafter_cfg,
                self.drafter_tensors,
                device,
                registry,
                &target_aux,
                &model.embed_weight,
                base_pos,
            )
            .context("Gemma4Eagle3Orchestrator: construct GpuDrafter")?;
            let cache = DrafterKvCache::new(
                device,
                self.drafter_cfg.num_kv_heads,
                self.cfg.dynamic_tree.budget.max(1),
                self.drafter_cfg.head_dim,
            )
            .context("Gemma4Eagle3Orchestrator: allocate drafter KV cache")?;
            drafter.attach_kv_cache(cache)?;
            expand_dynamic_tree_with_cache(self.last_token, &mut drafter, &self.cfg.dynamic_tree)?
        };

        let tree_mask = tree.build_tree_mask(self.prefix_len)?;
        let positions: Vec<u32> = tree
            .depths
            .iter()
            .map(|&d| {
                u32::try_from(self.prefix_len + d)
                    .map_err(|_| anyhow!("Gemma4Eagle3Orchestrator: tree position overflow"))
            })
            .collect::<Result<_>>()?;
        let mut collector = Eagle3HiddenCollector::new(
            self.cfg.target_capture_layers.clone(),
            tree.len(),
            self.cfg.hidden_size,
        )?;
        let logits = model.forward_tree_verify_gpu_with_cache(
            &tree.tokens,
            &tree_mask,
            &positions,
            self.prefix_len,
            self.kv_capacity,
            gpu,
            &mut self.kv_caches_f32,
            &mut collector,
        )?;
        let verifier_argmax = argmax_rows(&logits, self.cfg.vocab_size)?;
        let accepted = walk_tree_accept(&tree, &verifier_argmax)?;

        let mut emitted_tokens: Vec<u32> = accepted
            .iter()
            .skip(1)
            .map(|&idx| tree.tokens[idx])
            .collect();
        if emitted_tokens.is_empty() {
            emitted_tokens.push(verifier_argmax[0]);
        }

        // ADR-040 §6.1.55 (iter-A4-cont-acceptance-telemetry, 2026-05-30) —
        // Gemma 4 EAGLE-3 orchestrator emission mirror.  See the
        // `Eagle3Orchestrator::run_iteration` companion comment + the
        // dossier §1.5 + §6 for the no-op-today / production-deferred
        // rationale.
        let drafted_tokens = tree.len().saturating_sub(1) as u32;
        let accepted_tokens = accepted.len().saturating_sub(1) as u32;
        crate::inference::spec_decode::emit_acceptance_metric(
            crate::inference::spec_decode::SpecDecodeAcceptanceMetric::new(
                crate::serve::multi_seq_kv::SlotId(0),
                accepted_tokens,
                drafted_tokens,
                0,
            ),
        );

        let tail_idx = *accepted.last().unwrap_or(&0);
        self.last_aux_hidden = collector_row(
            collector.concatenated_hidden()?,
            tail_idx,
            collector.fc_input_size(),
        )?;
        self.last_token = *emitted_tokens
            .last()
            .ok_or_else(|| anyhow!("Gemma4Eagle3Orchestrator: iteration emitted no token"))?;
        self.prefix_len += emitted_tokens.len();

        Ok(Eagle3IterationOutput {
            tree,
            verifier_argmax,
            accepted,
            emitted_tokens,
            prefix_len_after: self.prefix_len,
        })
    }

    /// Run prefill → loop `run_iteration` until `max_new_tokens` or EOS.
    ///
    /// Mirrors `Eagle3Orchestrator::generate()` (qwen35 variant at
    /// `eagle3_orchestrator.rs:279`) adapted for the Gemma 4 separate-prefill
    /// API. Streams decoded tokens to stdout via the optional tokenizer.
    pub fn generate(
        &mut self,
        model: &crate::inference::models::gemma4::model::MlxModelWeights,
        gpu: &mut crate::serve::gpu::GpuContext,
        prompt_tokens: &[u32],
        tokenizer: Option<&tokenizers::Tokenizer>,
    ) -> Result<Vec<u32>> {
        ensure!(
            !prompt_tokens.is_empty(),
            "Gemma4Eagle3Orchestrator::generate: prompt_tokens must be non-empty"
        );
        self.prefill(model, gpu, prompt_tokens)
            .context("Gemma4Eagle3Orchestrator::generate: prefill")?;

        // Emit the prefill-confirmed first token (`self.last_token`) so the
        // caller's output stream contains every generated token including the
        // one prefill argmax'd. Mirrors qwen35's `out.push(first)` semantics
        // implicit in its run_iteration loop's emission of `verifier_argmax[0]`.
        let mut out = Vec::with_capacity(self.cfg.max_new_tokens);
        out.push(self.last_token);
        if let Some(tokz) = tokenizer {
            if let Ok(s) = tokz.decode(&[self.last_token], false) {
                print!("{s}");
            }
        }
        if !self.cfg.ignore_eos && self.cfg.eos_token_ids.contains(&self.last_token) {
            return Ok(out);
        }

        while out.len() < self.cfg.max_new_tokens {
            let iter = self
                .run_iteration(model, gpu)
                .context("Gemma4Eagle3Orchestrator::generate: run_iteration")?;
            for tok in iter.emitted_tokens {
                if out.len() >= self.cfg.max_new_tokens {
                    break;
                }
                if let Some(tokz) = tokenizer {
                    if let Ok(s) = tokz.decode(&[tok], false) {
                        print!("{s}");
                    }
                }
                out.push(tok);
                if !self.cfg.ignore_eos && self.cfg.eos_token_ids.contains(&tok) {
                    return Ok(out);
                }
            }
        }
        Ok(out)
    }
}

/// Default `Eagle3DrafterConfig` for the RedHatAI `gemma-4-31B-it-speculator.eagle3`
/// checkpoint (ADR-038 §3.4.2). All 16 knob values match the published schema.
///
/// Caller must supply `target_vocab_size` (262144 for gemma-4-31B-it).
pub fn default_gemma4_eagle3_drafter_config(target_vocab_size: usize) -> Eagle3DrafterConfig {
    Eagle3DrafterConfig {
        // RedHatAI drafter shape (ADR-038 §3.4.2)
        hidden_size: 5376,
        intermediate_size: 21504,
        head_dim: 256,
        // ADR-038 G4-CFA-5 (2026-05-23): published RedHatAI checkpoint uses
        // Llama-style attention where `q_proj_out = num_q_heads * head_dim`
        // is INDEPENDENT of `hidden_size`. From the safetensors header:
        //   layers.0.self_attn.q_proj.weight: [8192, 10752]  (= 32 * 256, 2 * 5376)
        //   layers.0.self_attn.k_proj.weight: [4096, 10752]  (= 16 * 256, 2 * 5376)
        //   layers.0.self_attn.o_proj.weight: [5376, 8192]   (= hidden, q_proj_out)
        // The CFA-4 work-around (num_q_heads=21, num_kv_heads=7) made the
        // shapes match a tight Qwen35-style `q_proj_out == hidden_size`
        // invariant in `Eagle3DrafterConfig::validate()`, but the manifest
        // would then expect `q_proj=[5376, 10752]` which mismatches the
        // real checkpoint at `[8192, 10752]`. G4-CFA-5 relaxes the validate()
        // check (Llama-style q_proj_out independence is now supported — the
        // kernel always was; only validate() was over-tight) and restores
        // the published values 32 / 16 here.
        num_q_heads: 32,
        num_kv_heads: 16,
        vocab_size: target_vocab_size,
        draft_vocab_size: 32000,
        target_hidden_size: 5376,
        num_aux_hidden_states: 3, // capture layers [2, 30, 57]
        rms_norm_eps: 1e-6,
        // Gemma4/RedHatAI schema knobs (all differ from Qwen35 defaults)
        norm_before_fc: false,
        fc_norm: false,
        use_qk_norm: false, // Llama-style model_type — no per-head norms
        attention_bias: false,
        tie_lm_head: false,
        include_draft_id_mapping: true,
        has_own_embed_tokens: true,
        rope_theta: 10000.0, // drafter RoPE base (not target's 1M global theta)
        rope_dim: 256,
        norm_before_residual: true, // RedHatAI checkpoint sets this
    }
}

/// Default `Eagle3OrchestratorConfig` for a Gemma4 target model.
///
/// `target_capture_layers` defaults to `[2, 30, 57]` (60-layer Gemma4 31B-it).
pub fn default_gemma4_eagle3_orchestrator_config(
    n_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
    max_new_tokens: usize,
    eos: &[u32],
    ignore_eos: bool,
) -> Eagle3OrchestratorConfig {
    Eagle3OrchestratorConfig {
        dynamic_tree: DynamicTreeConfig {
            budget: std::env::var("HF2Q_EAGLE3_TREE_BUDGET")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(10),
            max_depth: std::env::var("HF2Q_EAGLE3_TREE_MAX_DEPTH")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4),
            top_k: std::env::var("HF2Q_EAGLE3_TOP_K")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(3),
        },
        target_capture_layers: vec![2, 30, 57]
            .into_iter()
            .filter(|&i| i < n_layers)
            .collect(),
        hidden_size,
        n_layers,
        vocab_size,
        max_new_tokens,
        eos_token_ids: eos.to_vec(),
        ignore_eos,
        ffn_topology: FfnTopology::Dense,
    }
}

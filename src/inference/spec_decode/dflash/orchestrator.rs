//! DFlash spec-decode orchestrator (ADR-030 Phase 4).
//!
//! Wires together:
//! - Drafter model forward ([`super::forward::dispatch_dflash_model_forward`])
//! - Target forward verify (target's `forward_decode_verify_batched`,
//!   to be plumbed in subsequent iter with hidden-state capture)
//! - Accept-prefix logic (existing [`crate::inference::spec_decode::verifier::accept_prefix_argmax`])
//! - KV cache rollback (drafter cache + target cache)
//!
//! ## Phase 4 loop structure
//!
//! Per spec-decode step:
//! 1. **Propose**: drafter generates K candidate tokens. For K=0, skip
//!    drafting entirely (degrades to single-token target decode).
//! 2. **Verify**: target forward on `[last_committed, d_1, …, d_K]` (K+1
//!    positions). Captures hidden states at `target_layer_ids` for the
//!    next round's drafter input. Returns per-position argmaxes.
//! 3. **Accept**: `accept_prefix_argmax(drafts, target_argmaxes)`
//!    returns `(accept_count, model_token)`. The accepted tokens are
//!    `drafts[..accept_count]`; the final token is `model_token`
//!    (target's free continuation at the first mismatch).
//! 4. **Commit**: append `accepted_tokens + [model_token]` to the
//!    output sequence; advance target KV by `accept_count + 1`
//!    positions; advance drafter KV similarly.
//! 5. **Rollback**: target KV by `K - accept_count` positions (the
//!    rejected proposals' KV writes); drafter cache by the same.
//!
//! ## Greedy accept-walk consistency invariant (NOT byte-identity to base)
//!
//! At temperature=0, this orchestrator emits tokens consistent with the
//! spec path's OWN batched-prefill verifier argmax. The mathematical
//! guarantee: `accept_prefix_argmax` only accepts a draft token `d_i`
//! if it equals `argmax(verifier_logits_at_i)`. The "free" token at
//! position `accept_count` is `argmax(verifier_logits_at_accept_count)`.
//! KV rollback after the K-positional verify undoes only the rejected
//! portion.
//!
//! **This is NOT byte-identity to single-token target decode** — the
//! batched-prefill verifier kernel (F16-with-blk, or BF16 prefill_resume
//! when HF2Q_DFLASH_XLEN_SDPA=1) differs from the F32 `flash_attn_vec`
//! single-token decode kernel. Argmax flips on close logits compound
//! across rounds. Empirical at HEAD `6ad9d04c` 2026-05-22 (Gemma 4
//! 26B-A4B-it Q5_K_M, Fibonacci prompt, temp=0 greedy): Option A
//! diverges from base at ~135 tokens (single-token argmax flip
//! `element` → `term`), Option C diverges from token 1. See ADR-034
//! §START HERE G3 row at line 1501 + §3.5b empirical caveat at line
//! 1647 for the full framework-level analysis.
//!
//! Phase 4 first piece (this commit): orchestrator state struct + the
//! pure-math step round (propose → verify result → accept → next-state).
//! Target forward integration + KV rollback wiring land in subsequent
//! commits.

use crate::inference::spec_decode::verifier::accept_prefix_argmax;
use anyhow::Context;

/// Output of one spec-decode round.
#[derive(Debug, Clone, PartialEq)]
pub struct RoundResult {
    /// Tokens to commit to the output sequence for this round.
    /// Always at least one element (the model's "free" token at the
    /// first-mismatch position).
    pub committed_tokens: Vec<u32>,
    /// How many of the proposed drafts were accepted.
    /// `committed_tokens.len() == accept_count + 1`.
    pub accept_count: usize,
    /// True if the model's free token is an EOS marker; orchestrator
    /// should stop generating.
    pub hit_eos: bool,
}

/// EOS-aware [`accept_prefix_argmax`] wrapper.
///
/// Applies the standard greedy accept rule, then:
/// - If any token in `drafts[..accept_count]` is in `eos_token_ids`, truncate
///   acceptance at the first EOS and treat it as the model's free
///   continuation (no further generation).
/// - If `model_token` is in `eos_token_ids`, mark `hit_eos = true`.
pub fn step_round_from_argmaxes(
    drafts: &[u32],
    target_argmaxes: &[u32],
    eos_token_ids: &[u32],
) -> RoundResult {
    let (accept_count, model_token) = accept_prefix_argmax(drafts, target_argmaxes);

    // Check for EOS inside the accepted prefix — if a draft emitted EOS
    // and target agreed, generation stops at that draft.
    let mut effective_accept = accept_count;
    let mut effective_final: u32 = model_token;
    let mut hit_eos = false;
    for (i, &t) in drafts.iter().take(accept_count).enumerate() {
        if eos_token_ids.contains(&t) {
            effective_accept = i;
            effective_final = t;
            hit_eos = true;
            break;
        }
    }
    if !hit_eos && eos_token_ids.contains(&model_token) {
        hit_eos = true;
    }

    let mut committed = drafts[..effective_accept].to_vec();
    committed.push(effective_final);
    RoundResult {
        committed_tokens: committed,
        accept_count: effective_accept,
        hit_eos,
    }
}

/// One target-side spec-decode round: target verify on
/// `[last_committed, d_1, ..., d_K]`, accept-prefix, KV rollback.
///
/// Composes:
/// - `MlxModelWeights::forward_decode_verify_batched` (returns K+1
///   per-position argmaxes)
/// - `step_round_from_argmaxes` (greedy accept-prefix + EOS check)
/// - `MlxModelWeights::rollback_kv` (clears the rejected K/V writes)
///
/// The DRAFTER side — generating the `drafts` slice — is the
/// orchestrator caller's responsibility (they call the drafter via
/// `dispatch_dflash_model_forward` + apply target's lm_head on the
/// drafter's output + argmax per position). This function is the
/// target-side composition.
///
/// # Arguments
///
/// - `target`: MlxModelWeights with NO dflash_capture installed
///   (this function installs/takes its own internal session)
/// - `last_committed_token`: the token most recently committed to the
///   output sequence (becomes verify_input[0])
/// - `drafts`: K candidate tokens proposed by the drafter
/// - `current_seq_pos`: target's current KV write position; verify
///   appends at this offset
/// - `eos_token_ids`: stop conditions
/// - `gpu`: GpuContext (mlx-native exec + registry)
///
/// # Returns
///
/// `RoundResult{ committed_tokens, accept_count, hit_eos }`. Committed
/// tokens = `drafts[..accept_count] + [target_continuation]`. The
/// caller appends these to the output sequence and advances seq_pos
/// by `committed_tokens.len()`.
///
/// # Greedy accept-walk consistency invariant (NOT byte-identity to base)
///
/// At temperature=0 (greedy), this function emits tokens consistent
/// with the spec path's OWN batched-prefill verifier argmax (i.e., what
/// `forward_decode_verify_batched` would emit at each position).
/// `accept_prefix_argmax` only accepts drafts that match those verifier
/// argmaxes, falling through to the verifier's own argmax at the first
/// mismatch.
///
/// **This is NOT byte-identity to single-token target decode** — the
/// batched-prefill verifier kernel (F16/BF16) produces argmax sequences
/// that diverge from the F32 `flash_attn_vec` single-token decode kernel
/// on close logits. Empirical at HEAD `6ad9d04c` 2026-05-22 (Gemma 4
/// 26B-A4B-it Q5_K_M, Fibonacci prompt, HF2Q_FULL_F16_KV=1, 256 tok
/// temp=0 greedy): Option A diverges at ~135 tokens via single-token
/// argmax flip (`element` → `term`), cascading thereafter; Option C
/// (re-prefill) diverges from token 1. See ADR-034 G3 row + §3.5b
/// empirical caveat at line 1654 for the full framework-level analysis.
pub fn dispatch_dflash_spec_decode_round_target_side<T: super::target::DFlashTarget>(
    target: &mut T,
    last_committed_token: u32,
    drafts: &[u32],
    current_seq_pos: usize,
    eos_token_ids: &[u32],
    gpu: &mut crate::serve::gpu::GpuContext,
) -> anyhow::Result<RoundResult> {
    // 1. Build verify input: [last_committed, d_1, …, d_K]
    let mut verify_input = Vec::with_capacity(drafts.len() + 1);
    verify_input.push(last_committed_token);
    verify_input.extend_from_slice(drafts);

    // 2. Target verify: returns per-position argmaxes
    let argmaxes = target
        .forward_decode_verify_batched(&verify_input, current_seq_pos, gpu)
        .map_err(|e| anyhow::anyhow!("spec_decode_round: verify_batched: {e}"))?;

    // 3. Accept-prefix + EOS
    let round = step_round_from_argmaxes(drafts, &argmaxes, eos_token_ids);

    // 4. KV rollback: reject K - accept_count positions
    let rollback = drafts.len().saturating_sub(round.accept_count);
    if rollback > 0 {
        target.rollback_kv(rollback);
    }

    Ok(round)
}

/// THE Phase 4 end-to-end one-round orchestrator.
///
/// Composes all the proven building blocks into one spec-decode round:
///
/// ```text
///   1. embed_tokens([last, mask*K])           → h [block_size, hs] F32
///   2. dispatch_dflash_model_forward(
///        h, target_hidden_concat, drafter ... ) → h_final [block_size, hs] F32
///   3. per_position_argmax_from_hidden_opt(
///        h_final, block_size, false, gpu)     → all_argmaxes [block_size]
///   4. drafts = all_argmaxes[1..]              (Python logits_start=1 — skip pos 0)
///   5. dispatch_dflash_spec_decode_round_target_side(
///        target, last_token, drafts, ...)    → RoundResult (target verify + accept + KV rollback)
///   6. Drafter KV rollback by K - accept_count
/// ```
///
/// Returns the RoundResult; caller appends `committed_tokens` to the
/// output sequence and advances `current_seq_pos` by
/// `committed_tokens.len()`.
///
/// # Greedy accept-walk consistency invariant (NOT byte-identity to base)
///
/// At temperature=0 (no sampler — pure argmax), this function's
/// committed_tokens is consistent with the spec path's OWN batched-
/// prefill verifier argmax (via `step_round_from_argmaxes`).
///
/// **This is NOT byte-identical to single-token target decode**. The
/// batched verifier kernel (F16/BF16) differs from single-token
/// `flash_attn_vec` (F32); argmax flips on close logits compound
/// across rounds. Empirical at HEAD `6ad9d04c` 2026-05-22: Gemma
/// DFlash Option A diverges from base at ~135 tokens; Option C from
/// token 1. See ADR-034 G3 row at line 1501 + §3.5b empirical caveat
/// at line 1654.
///
/// Proof chain (for within-orchestrator accept-walk consistency):
/// - Drafter is consulted but its drafts only commit when they match
///   the VERIFIER's argmax (per step_round_from_argmaxes)
/// - `target.forward_decode_verify_batched` runs the batched-prefill
///   verifier kernel sequence; this is a DIFFERENT kernel sequence
///   from single-token tail decode
/// - target.rollback_kv discards rejected positions
///
/// # Arguments
///
/// - `target`: target's MlxModelWeights, mutable for verify_batched +
///   rollback_kv + capture install
/// - `drafter_tensors`/`drafter_cache`/`drafter_cfg`: drafter state
/// - `last_committed_token`: most recent token in the output sequence
/// - `target_hidden_concat`: pre-computed by caller from a prior
///   target verify's hidden capture (permuted via PrefillCapture)
/// - `ctx_chunk_size`: number of new ctx positions this round (= 1
///   per spec-decode step, or N for the initial prompt forward)
/// - `current_seq_pos`: target's current KV write position
/// - `block_size`: K+1 (drafts K + the warmup last_committed_token slot)
/// - `eos_token_ids`: stop conditions
/// - `gpu`: shared MlxGpu context
pub fn dispatch_dflash_one_round(
    target: &mut crate::inference::models::gemma4::MlxModelWeights,
    drafter_tensors: &super::tensors::DFlashModelTensors,
    drafter_cache: &mut super::kv_cache::DFlashKvCache,
    drafter_cfg: &super::config::DFlashConfig,
    last_committed_token: u32,
    target_hidden_concat: &mlx_native::MlxBuffer,
    ctx_chunk_size: u32,
    current_seq_pos: usize,
    block_size: u32,
    eos_token_ids: &[u32],
    gpu: &mut crate::serve::gpu::GpuContext,
) -> anyhow::Result<RoundResult> {
    if block_size < 2 {
        anyhow::bail!("dispatch_dflash_one_round: block_size must be >= 2; got {block_size}");
    }

    // -------- Step 1: build the draft block --------
    // [last_committed, mask, mask, ..., mask]
    let mut block: Vec<u32> = Vec::with_capacity(block_size as usize);
    block.push(last_committed_token);
    block.extend(std::iter::repeat(drafter_cfg.mask_token_id).take((block_size - 1) as usize));

    // -------- Step 2: embed via target's embed_tokens --------
    let h = target
        .embed_tokens(&block, gpu)
        .map_err(|e| anyhow::anyhow!("one_round: embed_tokens: {e}"))?;

    // -------- Step 3: drafter forward --------
    let h_final = {
        let (exec, reg) = gpu.split();
        let device = exec.device();
        super::forward::dispatch_dflash_model_forward(
            reg,
            device,
            &h,
            target_hidden_concat,
            drafter_tensors,
            drafter_cache,
            drafter_cfg,
            block_size,
            ctx_chunk_size,
        )
        .map_err(|e| anyhow::anyhow!("one_round: drafter forward: {e}"))?
    };

    // -------- Step 4: per-position argmax via target's lm_head --------
    // The drafter applied its own norm; pass apply_final_norm=false.
    let all_argmaxes: Vec<u32> = {
        let h_final_slice: &[f32] = h_final
            .as_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("one_round: h_final slice: {e}"))?;
        let host_copy: Vec<f32> = h_final_slice.to_vec();
        target
            .per_position_argmax_from_hidden_opt(&host_copy, block_size, false, gpu)
            .map_err(|e| anyhow::anyhow!("one_round: per_position argmax: {e}"))?
    };

    // -------- Step 5: drafts = argmaxes at positions 1..block_size --------
    // Position 0 is the embed(last_committed_token) → drafter prediction
    // for position 0, which corresponds to Python's logits_start=1 skip.
    let drafts: Vec<u32> = all_argmaxes[1..].to_vec();

    // -------- Step 6: target-side verify + accept + KV rollback --------
    let round = dispatch_dflash_spec_decode_round_target_side(
        target,
        last_committed_token,
        &drafts,
        current_seq_pos,
        eos_token_ids,
        gpu,
    )?;

    // Step 7: drafter KV cache does NOT roll back (see correctness
    // note in dispatch_dflash_spec_decode_round_target_side above).

    Ok(round)
}

/// Multi-round end-to-end DFlash spec-decode generation.
///
/// Wraps `dispatch_dflash_one_round` in the outer loop that:
/// 1. Runs the initial prompt forward on the TARGET with capture
///    installed at the drafter's `target_layer_ids` (and final layer)
/// 2. Permutes the initial capture into `target_hidden_concat`
/// 3. Loops `dispatch_dflash_one_round` until max_new_tokens or
///    hit_eos. After each round, re-captures target hidden from the
///    verify forward (now done internally by forward_decode_verify_batched)
///    to feed the next round's drafter input.
///
/// Returns the generated token vector `[prompt_tokens..., generated...]`
/// truncated at `max_new_tokens` generated or EOS.
///
/// # Initial-prompt capture
///
/// The first round needs `target_hidden_concat` from BEFORE any
/// spec-decode steps. We get this by installing a capture session
/// targeting `cfg.target_layer_ids` (drafter's = [1, 6, 11, 17, 22, 27])
/// and running `forward_prefill_batched` on the prompt. The capture
/// session's `hidden_output` is then permuted to `target_hidden_concat`.
///
/// # Per-round re-capture
///
/// Inside `dispatch_dflash_one_round`, `forward_decode_verify_batched`
/// installs its OWN capture session (final layer only) for the
/// per-position argmax. That session is consumed and dropped. For the
/// NEXT round, we need a fresh target_hidden_concat capturing the
/// drafter's target_layer_ids at the accepted positions.
///
/// **First cut (this iter)**: handles the first round only using
/// the initial-prompt capture. Multi-round re-capture is iter-53+
/// (requires modifying forward_decode_verify_batched to support
/// the full target_layer_ids list, OR calling forward_prefill_batched
/// directly with the orchestrator's capture session). For now this
/// function runs ONE round and returns; the iter-53+ caller will
/// loop until exhaustion.
pub fn dispatch_dflash_generate_one_round_with_initial_capture(
    target: &mut crate::inference::models::gemma4::MlxModelWeights,
    drafter_tensors: &super::tensors::DFlashModelTensors,
    drafter_cache: &mut super::kv_cache::DFlashKvCache,
    drafter_cfg: &super::config::DFlashConfig,
    prompt_tokens: &[u32],
    block_size: u32,
    eos_token_ids: &[u32],
    gpu: &mut crate::serve::gpu::GpuContext,
) -> anyhow::Result<RoundResult> {
    use super::hidden_capture::{DFlashCaptureSession, PrefillCapture};

    let hs = target.hidden_size;
    let num_target_layers = target.layers.len();

    // -------- Step 1: install capture session for drafter's target_layer_ids --------
    let mut capture_layer_ids: Vec<usize> = drafter_cfg.target_layer_ids.clone();
    capture_layer_ids.sort_unstable();
    capture_layer_ids.dedup();
    for &i in &capture_layer_ids {
        if i >= num_target_layers {
            anyhow::bail!(
                "generate_one_round: target_layer_id {} >= num_target_layers {}",
                i,
                num_target_layers
            );
        }
    }

    let session = DFlashCaptureSession::new(
        capture_layer_ids.clone(),
        prompt_tokens.len(),
        hs,
        false, // no per-position argmaxes needed for the ctx capture
    );
    target.install_dflash_capture(session);

    // -------- Step 2: run initial prompt forward → captures pf_hidden --------
    let last_committed_token = target
        .forward_prefill_batched(prompt_tokens, 0, 0, gpu)
        .map_err(|e| anyhow::anyhow!("generate: initial prompt forward: {e}"))?;

    let captured = target.take_dflash_capture().ok_or_else(|| {
        anyhow::anyhow!("generate: capture session vanished after prompt forward")
    })?;

    // -------- Step 3: permute capture to target_hidden_concat --------
    let concat_vec: Vec<f32> = {
        let view = PrefillCapture {
            target_layer_ids: &captured.target_layer_ids,
            hidden_output: &mut captured.hidden_output.clone(),
            per_position_argmaxes: None,
        };
        view.permute_to_concat(prompt_tokens.len(), hs)
    };
    let target_hidden_concat = {
        let (exec, _reg) = gpu.split();
        let dev = exec.device();
        let mut buf = dev
            .alloc_buffer(
                concat_vec.len() * 4,
                mlx_native::DType::F32,
                vec![prompt_tokens.len(), capture_layer_ids.len() * hs],
            )
            .map_err(|e| anyhow::anyhow!("generate: alloc target_hidden_concat: {e}"))?;
        buf.as_mut_slice::<f32>()
            .map_err(|e| anyhow::anyhow!("generate: target_hidden_concat slice: {e}"))?
            .copy_from_slice(&concat_vec);
        buf
    };

    // -------- Step 4: dispatch one spec-decode round --------
    let current_seq_pos = prompt_tokens.len();
    let round = dispatch_dflash_one_round(
        target,
        drafter_tensors,
        drafter_cache,
        drafter_cfg,
        last_committed_token,
        &target_hidden_concat,
        prompt_tokens.len() as u32,
        current_seq_pos,
        block_size,
        eos_token_ids,
        gpu,
    )?;

    Ok(round)
}

/// Multi-round end-to-end DFlash spec-decode generation.
///
/// Composes ALL Phase 4 building blocks into a complete generation
/// loop. Runs until `max_new_tokens` are emitted OR `hit_eos`.
///
/// # Multi-round invariants (surfaced during iter-58/iter-59 review)
///
/// 1. **Target KV ↔ output lag invariant**: at the start of round N,
///    target's KV ends exactly at `seq_pos`, while `output[seq_pos..]`
///    contains the last committed token (= verify_input[0] for next
///    round, fed back via embed). seq_pos += `n_committed` per round;
///    target's KV grows then truncates to the same end position via
///    `rollback_kv(K - accept_count)`.
///
/// 2. **Drafter ctx trim invariant**: `captured.seq_len` must contain
///    only TARGET-ACCEPTED positions before feeding to drafter's next
///    round (else drafter sees rejected ctx). `trim_capture_to` in
///    step 10 enforces this — mirrors Python `model_mlx.py:567`
///    `hidden = hidden[:, :accepted + 1, :]`.
///
/// 3. **Drafter cache no-rollback invariant**: drafter's `cache.seq_len`
///    only ever holds accepted ctx (consequence of #2). The K+1 prop
///    K/V lives in slack via `write_slack_kv`, never advances seq_len,
///    gets overwritten on next round. Rolling back drafter cache
///    would erroneously truncate REAL accepted ctx state.
///
/// 4. **Captured-hidden permute invariant**: combined capture's
///    `hidden_output` is row-major `[combined_layer, t, dim]`.
///    `extract_drafter_concat` produces `[t, drafter_layer, dim]`
///    flat = `[t, drafter_layer * dim]` 2D-row-major, matching what
///    `dispatch_dflash_fc` expects.
///
/// All four invariants were verified by composition + careful
/// re-reading; #1 and #4 hold by construction; #2 and #3 required
/// explicit fixes (iter-58 + iter-59 commits).
///
/// Per-round, target's forward_prefill_batched is called ONCE with a
/// combined capture session covering drafter's `target_layer_ids` ∪
/// `[final_layer_idx]`. The combined buffer is split into:
/// - drafter's input for NEXT round (via `extract_drafter_concat`)
/// - per-position argmax input for THIS round (via `extract_final_layer_slab`)
///
/// This avoids double target-forward per round.
///
/// # Greedy accept-walk consistency invariant (NOT byte-identity to base)
///
/// At temperature = 0, the output (after `prompt_tokens.len()`) is
/// consistent with the spec path's OWN batched-prefill verifier argmax.
/// Proven by composition: `step_round_from_argmaxes` only accepts
/// drafts that match the verifier's argmax; `target.rollback_kv`
/// discards rejected positions; per-round capture is just additive
/// instrumentation that doesn't change verifier compute.
///
/// **This is NOT byte-identical to what single-token target decode
/// would produce** — the batched-prefill verifier kernel differs from
/// the F32 `flash_attn_vec` single-token decode kernel; argmax flips
/// on close logits compound across rounds. Empirical at HEAD
/// `6ad9d04c` (Gemma): Option A diverges at ~135 tok; Option C from
/// token 1. See module-level docs in this file and ADR-034 G3 row.
///
/// # Arguments
///
/// - `target`: MlxModelWeights for the production target
/// - `drafter_tensors` / `drafter_cache` / `drafter_cfg`: drafter state
/// - `prompt_tokens`: input prompt
/// - `max_new_tokens`: cap on generated token count
/// - `block_size`: K + 1 (drafts K + warmup slot); default 8 for K=7
/// - `eos_token_ids`: stop conditions
/// - `gpu`: shared MlxGpu context
///
/// # Returns
///
/// `Vec<u32>` = `[prompt_tokens..., generated...]`.
pub fn dispatch_dflash_generate(
    target: &mut crate::inference::models::gemma4::MlxModelWeights,
    drafter_tensors: &super::tensors::DFlashModelTensors,
    drafter_cache: &mut super::kv_cache::DFlashKvCache,
    drafter_cfg: &super::config::DFlashConfig,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    block_size: u32,
    eos_token_ids: &[u32],
    gpu: &mut crate::serve::gpu::GpuContext,
) -> anyhow::Result<Vec<u32>> {
    use super::hidden_capture::{
        extract_drafter_concat, extract_final_layer_slab, DFlashCaptureSession,
    };

    if prompt_tokens.is_empty() {
        anyhow::bail!("dispatch_dflash_generate: empty prompt");
    }
    if block_size < 2 {
        anyhow::bail!("dispatch_dflash_generate: block_size must be >= 2");
    }

    let hs = target.hidden_size;
    let final_layer_idx = target.layers.len() - 1;

    // Combined capture: drafter's target_layer_ids ∪ [final_layer_idx]
    let mut combined_capture_ids: Vec<usize> = drafter_cfg.target_layer_ids.clone();
    if !combined_capture_ids.contains(&final_layer_idx) {
        combined_capture_ids.push(final_layer_idx);
    }
    combined_capture_ids.sort_unstable();
    combined_capture_ids.dedup();

    let mut output: Vec<u32> = prompt_tokens.to_vec();

    // ADR-030 iter-76: opt-in cross-length SDPA verify path (Option A).
    // When env flag HF2Q_DFLASH_XLEN_SDPA=1 is set, the orchestrator
    // shrinks verify_input to K+1 tokens at start_pos=output.len()-1,
    // rolls back target's KV cache by (K - accept_count) per round, and
    // grows persistent_captured incrementally.  Coordinated with
    // forward_prefill_batched's resume-SDPA branch (gated on same env).
    // Default OFF for safety; when OFF, behavior is iter-72 path bit-
    // identical.
    let xlen_sdpa = std::env::var("HF2Q_DFLASH_XLEN_SDPA").as_deref() == Ok("1");

    // -------- Initial prompt forward with capture --------
    let session =
        DFlashCaptureSession::new(combined_capture_ids.clone(), prompt_tokens.len(), hs, false);
    target.install_dflash_capture(session);
    // Size full-attention KV cache via max_decode_tokens.  The
    // worst-case write extent across all verify rounds is at the LAST
    // round: seq_pos = prompt_len + max_new_tokens - 1 (writes through
    // seq_pos + block_size - 1).  So we need
    // `linear_capacity ≥ prompt_len + max_new_tokens + block_size - 1`
    // = prompt_len + (max_new_tokens + block_size - 1).
    //
    // `linear_capacity` is computed by forward_prefill_batched as
    // `seq_len + max_decode_tokens`, so passing
    // `max_decode_tokens = max_new_tokens + block_size - 1` gives the
    // right size.  Without this the verify rounds would overflow the
    // dense cache at full-attention layers (iter-63 root-cause: the
    // `kv_capacity (P) < kv_seq_len (P+1)` assertion that the coherence
    // gate originally surfaced).
    let max_decode_for_alloc = max_new_tokens + block_size as usize - 1;
    let first_token = target
        .forward_prefill_batched(prompt_tokens, max_decode_for_alloc, 0, gpu)
        .map_err(|e| anyhow::anyhow!("generate: initial prompt forward: {e}"))?;
    // Keep the initial prompt prefill's capture as round-1's prior_ctx.
    // iter-69: instead of running a SEPARATE prior_ctx prefill each
    // round (which was ~50% of round wall-clock), we use the previous
    // verify's capture (trimmed to the accepted-positions count) as
    // the drafter's input next round.  The initial capture seeds
    // round 1.
    let mut prior_captured = target
        .take_dflash_capture()
        .ok_or_else(|| anyhow::anyhow!("generate: initial capture vanished"))?;
    debug_assert_eq!(prior_captured.seq_len, prompt_tokens.len());

    output.push(first_token);

    if eos_token_ids.contains(&first_token) || max_new_tokens == 0 {
        return Ok(output);
    }

    let mut last_token = first_token;

    // iter-70: per-stage timing (gated on HF2Q_DFLASH_PROFILE=1).  Each
    // stage accumulates total wall-clock across all rounds; printed at
    // function exit.  Production default (env unset) is bit-identical
    // since the closures wrapping each timed region don't allocate any
    // Instants when profile_on is false.
    let profile_on = std::env::var("HF2Q_DFLASH_PROFILE").as_deref() == Ok("1");
    let mut t_embed_ms = 0.0f64;
    let mut t_extract_concat_ms = 0.0f64;
    let mut t_drafter_fwd_ms = 0.0f64;
    let mut t_drafter_argmax_ms = 0.0f64;
    let mut t_verify_prefill_ms = 0.0f64;
    let mut t_target_argmax_ms = 0.0f64;
    let mut t_trim_ms = 0.0f64;
    let mut rounds_count = 0usize;

    // -------- Multi-round loop (Option C + iter-69 single-prefill) --------
    //
    // Architecture:
    // - Re-prefill `[output + drafts]` from start_pos=0 each round.
    //   The SDPA self-attention spans the whole prefix → correct
    //   cross-context attention (bypasses iter-64 Bug 5).
    // - SINGLE prefill per round (iter-69): the verify prefill ALSO
    //   captures all positions [0..output_len + K).  Hidden states for
    //   positions [0..output_len - 1) form next round's prior_ctx;
    //   target argmaxes at positions [output_len - 1 .. output_len - 1
    //   + block_size) form this round's verify result.
    //
    // Drafter cache is reset each round and re-fed the full prior ctx
    // — its work is bounded but the K/V cache lifetime is per-round.
    while output.len() - prompt_tokens.len() < max_new_tokens {
        rounds_count += 1;
        let t0_embed = if profile_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        // 1. Build the drafter's input block: [last_token, mask × K]
        let mut block: Vec<u32> = Vec::with_capacity(block_size as usize);
        block.push(last_token);
        block.extend(std::iter::repeat(drafter_cfg.mask_token_id).take((block_size - 1) as usize));
        let h = target
            .embed_tokens(&block, gpu)
            .map_err(|e| anyhow::anyhow!("generate: embed_tokens: {e}"))?;
        if let Some(t) = t0_embed {
            t_embed_ms += t.elapsed().as_secs_f64() * 1000.0;
        }

        // 2. Drafter's context = prior_captured (= prompt capture in
        //    round 1, OR trimmed verify capture from prior round).
        //    seq_len matches output.len() - 1 (= all committed tokens
        //    EXCEPT last_token, which is drafter's block[0] query).
        let prior_ctx_len = prior_captured.seq_len;
        debug_assert_eq!(
            prior_ctx_len,
            output.len() - 1,
            "prior_captured stale: seq_len={} but output.len()-1={}",
            prior_ctx_len,
            output.len() - 1,
        );

        // 3. Extract NEW drafter_concat rows from the prior capture and
        //    upload to GPU.
        //
        // iter-71: incremental drafter cache.  Instead of resetting the
        // drafter cache each round and re-feeding the FULL prior ctx,
        // we preserve cache state across rounds and append only NEW
        // positions per round (= prior_ctx_len - cached_seq_len).  The
        // drafter's RoPE offsets (prior_offset = cache_layer.seq_len)
        // advance correctly across rounds (see
        // forward.rs:798-849).  At 0% acceptance rate, new_rows=1 per
        // round vs the previous ~P+r rows → ~5-10× faster drafter_fwd.
        let t0_extract = if profile_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let drafter_cached_seq_len = drafter_cache.layers[0].seq_len as usize;
        debug_assert!(
            prior_ctx_len >= drafter_cached_seq_len,
            "drafter cache state regressed: cached={} prior_ctx_len={}",
            drafter_cached_seq_len,
            prior_ctx_len,
        );
        let drafter_new_rows = prior_ctx_len - drafter_cached_seq_len;
        let n_target_layers = drafter_cfg.target_layer_ids.len();
        let row_stride = n_target_layers * hs;
        let drafter_concat_vec_full = extract_drafter_concat(
            &prior_captured.hidden_output,
            &combined_capture_ids,
            &drafter_cfg.target_layer_ids,
            prior_ctx_len,
            hs,
        )?;
        // Take only the LAST drafter_new_rows rows (= positions
        // [drafter_cached_seq_len..prior_ctx_len) in the prior_captured
        // slab).  drafter_concat_vec_full is [prior_ctx_len, row_stride].
        let new_rows_start = drafter_cached_seq_len * row_stride;
        let drafter_concat_new: &[f32] = &drafter_concat_vec_full[new_rows_start..];
        debug_assert_eq!(
            drafter_concat_new.len(),
            drafter_new_rows * row_stride,
            "drafter_concat_new length mismatch",
        );
        let target_hidden_concat = {
            let (exec, _reg) = gpu.split();
            let dev = exec.device();
            let mut buf = dev
                .alloc_buffer(
                    drafter_concat_new.len() * 4,
                    mlx_native::DType::F32,
                    vec![drafter_new_rows.max(1), row_stride],
                )
                .map_err(|e| anyhow::anyhow!("generate: alloc target_hidden_concat: {e}"))?;
            if drafter_new_rows > 0 {
                buf.as_mut_slice::<f32>()
                    .map_err(|e| anyhow::anyhow!("generate: target_hidden_concat slice: {e}"))?
                    .copy_from_slice(drafter_concat_new);
            }
            buf
        };
        if let Some(t) = t0_extract {
            t_extract_concat_ms += t.elapsed().as_secs_f64() * 1000.0;
        }

        // 4. Drafter forward → h_final shape [block_size, hidden]
        let t0_drafter = if profile_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let h_final = {
            let (exec, reg) = gpu.split();
            let device = exec.device();
            super::forward::dispatch_dflash_model_forward(
                reg,
                device,
                &h,
                &target_hidden_concat,
                drafter_tensors,
                drafter_cache,
                drafter_cfg,
                block_size,
                drafter_new_rows as u32,
            )
            .context("generate: drafter forward")?
        };
        if let Some(t) = t0_drafter {
            t_drafter_fwd_ms += t.elapsed().as_secs_f64() * 1000.0;
        }

        // 5. lm_head per position on drafter's h_final → K drafts
        //    (index 0 is for last_token's position which we already
        //    know; we want predictions at positions 1..block_size).
        //    iter-71: route through batched argmax impl (one command
        //    buffer for all block_size positions instead of K+1
        //    separate commit-and-wait syncs). Bit-identical to the
        //    un-batched path at temp=0 WITHIN this orchestrator's own
        //    verifier kernel (verified by the e2e gate's accept-walk
        //    self-consistency, which is what the gate actually
        //    measures — NOT byte-identity to base autoregressive,
        //    which is empirically falsified per ADR-034 G3 row).
        let t0_drafter_argmax = if profile_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let drafts: Vec<u32> = {
            let h_final_slice: &[f32] = h_final
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("generate: h_final slice: {e}"))?;
            let host_copy: Vec<f32> = h_final_slice.to_vec();
            // ADR-030 iter-103 — per-position h_final dump for drafter
            // clustering bisection.  iter-86 observed drafts cluster as
            // [1595]*7 (all identical).  If h_final rows 1..block_size
            // are bit-equal → bug inside drafter forward (per-position
            // transform collapsed).  If rows differ but argmax still
            // clusters → bug in argmax/lm_head path.  Env-gated so
            // production has zero overhead.
            if std::env::var("HF2Q_DFLASH_DRAFTER_DUMP").as_deref() == Ok("1") {
                let bs = block_size as usize;
                let mut max_pairwise_diff = 0.0f32;
                for i in 1..bs {
                    let row_i = &host_copy[i * hs..(i + 1) * hs];
                    let row_im1 = &host_copy[(i - 1) * hs..i * hs];
                    let diff = row_i
                        .iter()
                        .zip(row_im1.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    max_pairwise_diff = max_pairwise_diff.max(diff);
                }
                // iter-104: NaN/Inf detector + per-row max-abs.  Catches
                // the iter-87 "all-pad [0]*7" pattern (degenerate h_final
                // → lm_head argmax falls to vocab token 0).  If
                // nan_count + inf_count > 0 OR all row max_abs ≈ 0 →
                // drafter forward is producing degenerate output rather
                // than clustering in a content-natural way.
                let nan_count = host_copy.iter().filter(|x| x.is_nan()).count();
                let inf_count = host_copy.iter().filter(|x| x.is_infinite()).count();
                let mut row_max_abs = Vec::with_capacity(bs);
                for i in 0..bs {
                    let row = &host_copy[i * hs..(i + 1) * hs];
                    let m = row
                        .iter()
                        .filter(|x| x.is_finite())
                        .map(|x| x.abs())
                        .fold(0.0f32, f32::max);
                    row_max_abs.push(m);
                }
                eprintln!(
                    "[DRAFTER_DUMP round={} block_size={} hs={}]\n  \
                     h_final[pos=0,d=0..8] = {:?}\n  \
                     h_final[pos=1,d=0..8] = {:?}\n  \
                     h_final[pos={},d=0..8] = {:?}\n  \
                     max_adj_pairwise_abs_diff(rows 1..{}) = {:.6e}\n  \
                     nan_count = {} inf_count = {}\n  \
                     per_row_max_abs = {:?}",
                    rounds_count,
                    bs,
                    hs,
                    &host_copy[0..8.min(hs)],
                    &host_copy[hs..hs + 8.min(hs)],
                    bs - 1,
                    &host_copy[(bs - 1) * hs..(bs - 1) * hs + 8.min(hs)],
                    bs,
                    max_pairwise_diff,
                    nan_count,
                    inf_count,
                    row_max_abs,
                );
            }
            let all_argmaxes = target
                .per_position_argmax_from_hidden_batched_impl(&host_copy, block_size, false, gpu)
                .map_err(|e| anyhow::anyhow!("generate: drafter argmax: {e}"))?;
            all_argmaxes[1..].to_vec()
        };
        if let Some(t) = t0_drafter_argmax {
            t_drafter_argmax_ms += t.elapsed().as_secs_f64() * 1000.0;
        }

        // 6. Verify forward — two paths gated on HF2Q_DFLASH_XLEN_SDPA.
        //
        // Option C (default, xlen_sdpa=false): re-prefill
        //   [output + drafts] from start_pos=0.  Verify capture covers
        //   all output_len + K positions; target_argmaxes are the last
        //   block_size rows.  NO target.rollback_kv (start_pos=0 next
        //   round overwrites).  prior_captured = trim(verify_captured,
        //   output.len()-1).
        //
        // Option A (iter-76, xlen_sdpa=true): verify_input = K+1
        //   tokens at start_pos=output.len()-1.  Verify capture covers
        //   just K+1 positions; target_argmaxes = ALL K+1 argmaxes.
        //   target.rollback_kv(K - accept_count) after accept-prefix.
        //   prior_captured = append_capture_positions(prior, verify,
        //   n_committed).  Requires forward_prefill_batched's resume-
        //   SDPA branch (also gated on HF2Q_DFLASH_XLEN_SDPA).
        let (verify_captured, target_argmaxes, verify_seq_len_for_path) = if xlen_sdpa {
            // ── Option A: cross-length verify ───────────────────────
            let verify_input: Vec<u32> = std::iter::once(last_token)
                .chain(drafts.iter().copied())
                .collect();
            let verify_seq_len = verify_input.len(); // = block_size = K+1
            let start_pos = output.len() - 1;
            let verify_session =
                DFlashCaptureSession::new(combined_capture_ids.clone(), verify_seq_len, hs, false);
            target.install_dflash_capture(verify_session);
            let t0_verify = if profile_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            // dense_kvs_vec is fresh-allocated per forward_prefill_batched call
            // with `linear_capacity = seq_len + max_decode_tokens`.  For the
            // xlen verify call, K/V writes go to positions
            // [start_pos..start_pos+seq_len) — so the cap needs to be ≥
            // start_pos + seq_len.  Pass max_decode_tokens = start_pos so
            // cap = seq_len + start_pos exactly.
            let xlen_max_decode = start_pos;
            let _verify_last_argmax = target
                .forward_prefill_batched(&verify_input, xlen_max_decode, start_pos, gpu)
                .map_err(|e| anyhow::anyhow!("generate: verify forward (xlen): {e}"))?;
            let captured = target
                .take_dflash_capture()
                .ok_or_else(|| anyhow::anyhow!("generate: verify capture vanished (xlen)"))?;
            if let Some(t) = t0_verify {
                t_verify_prefill_ms += t.elapsed().as_secs_f64() * 1000.0;
            }

            // target_argmaxes: ALL K+1 positions of the verify capture
            // (verify_input[0] = last_token, so argmax at position 0 =
            // pred-after-last_token; argmax at position i = pred-after-
            // verify_input[i] = compare to draft[i+1] or accept as
            // free-continuation when accept_count == K).
            let t0_target_argmax = if profile_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let final_slab = extract_final_layer_slab(
                &captured.hidden_output,
                &combined_capture_ids,
                final_layer_idx,
                verify_seq_len,
                hs,
            )?;
            let argmaxes = target
                .per_position_argmax_from_hidden_batched_impl(
                    &final_slab,
                    verify_seq_len as u32,
                    true,
                    gpu,
                )
                .map_err(|e| anyhow::anyhow!("generate: target argmax (xlen): {e}"))?;
            if let Some(t) = t0_target_argmax {
                t_target_argmax_ms += t.elapsed().as_secs_f64() * 1000.0;
            }

            (captured, argmaxes, verify_seq_len)
        } else {
            // ── Option C: full-prefix re-prefill (iter-65..iter-72) ──
            let mut verify_prefix: Vec<u32> = output.clone();
            verify_prefix.extend(drafts.iter().copied());
            let verify_prefix_len = verify_prefix.len();
            let verify_session = DFlashCaptureSession::new(
                combined_capture_ids.clone(),
                verify_prefix_len,
                hs,
                false,
            );
            target.install_dflash_capture(verify_session);
            let t0_verify = if profile_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let _verify_last_argmax = target
                .forward_prefill_batched(&verify_prefix, max_decode_for_alloc, 0, gpu)
                .map_err(|e| anyhow::anyhow!("generate: verify forward: {e}"))?;
            let captured = target
                .take_dflash_capture()
                .ok_or_else(|| anyhow::anyhow!("generate: verify capture vanished"))?;
            if let Some(t) = t0_verify {
                t_verify_prefill_ms += t.elapsed().as_secs_f64() * 1000.0;
            }

            let t0_target_argmax = if profile_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let final_slab = extract_final_layer_slab(
                &captured.hidden_output,
                &combined_capture_ids,
                final_layer_idx,
                verify_prefix_len,
                hs,
            )?;
            let verify_start = output.len() - 1;
            let verify_end = verify_start + block_size as usize;
            debug_assert_eq!(verify_end, verify_prefix_len);
            let verify_slab_tail: &[f32] = &final_slab[verify_start * hs..verify_end * hs];
            let argmaxes = target
                .per_position_argmax_from_hidden_batched_impl(
                    verify_slab_tail,
                    block_size,
                    true,
                    gpu,
                )
                .map_err(|e| anyhow::anyhow!("generate: target argmax: {e}"))?;
            if let Some(t) = t0_target_argmax {
                t_target_argmax_ms += t.elapsed().as_secs_f64() * 1000.0;
            }

            (captured, argmaxes, verify_prefix_len)
        };

        // 8. Accept-prefix
        let round = step_round_from_argmaxes(&drafts, &target_argmaxes, eos_token_ids);

        // ADR-030 iter-86 — per-round accept_count log (env-gated).
        if std::env::var("HF2Q_DFLASH_PROFILE").as_deref() == Ok("1") {
            eprintln!(
                "[HF2Q_DFLASH_ACCEPT] round={rounds_count} accept_count={}/{} \
                 drafts={drafts:?} target_argmaxes={target_argmaxes:?} \
                 committed={:?}",
                round.accept_count,
                drafts.len(),
                round.committed_tokens,
            );
        }

        // ADR-030 iter-93 — dump final-layer hidden state used for
        // target_argmax[0] computation.  This is the SAME logical position
        // in BOTH Option A and Option C (position output.len()-1 = last_token's
        // pos in the model).  Comparing across paths localizes the Option A
        // bug to the hidden state computation.
        if std::env::var("HF2Q_DFLASH_HIDDEN_DEBUG").as_deref() == Ok("1") {
            let final_combined_idx = combined_capture_ids
                .iter()
                .position(|&c| c == final_layer_idx)
                .expect("final layer in combined capture set");
            let path = if xlen_sdpa { "OptA" } else { "OptC" };
            let logical_pos = output.len() - 1; // = start_pos in Option A
                                                // Position-in-capture for the target_argmax[0] row:
                                                // - OptA: row 0 of verify_captured (= first verify position)
                                                // - OptC: row (output.len() - 1) of verify_captured (= position of last_token in re-prefilled prefix)
            let capture_row = if xlen_sdpa { 0 } else { logical_pos };
            let capture_seq_len = verify_captured.seq_len;
            let layer_base = final_combined_idx * capture_seq_len * hs;
            let row_base = layer_base + capture_row * hs;
            let row_slice = &verify_captured.hidden_output[row_base..row_base + 8.min(hs)];
            let max_abs = verify_captured.hidden_output
                [layer_base..layer_base + capture_seq_len * hs]
                .iter()
                .fold(0.0f32, |a, &b| a.max(b.abs()));
            eprintln!(
                "[HIDDEN_DEBUG path={} round={} logical_pos={} capture_row={} \
                 hidden_final_layer[d=0..8]={:?} max_abs={:.4e}",
                path, rounds_count, logical_pos, capture_row, row_slice, max_abs,
            );
        }

        // 9. Target rollback (Option A only — Option C re-prefills at
        //    start_pos=0 so no rollback needed).
        if xlen_sdpa {
            let rollback = drafts.len().saturating_sub(round.accept_count);
            if rollback > 0 {
                target.rollback_kv(rollback);
            }
        }

        // 10. Append committed tokens + advance state
        let n_committed = round.committed_tokens.len();
        output.extend(round.committed_tokens.iter().copied());
        last_token = *round.committed_tokens.last().unwrap();

        if round.hit_eos {
            break;
        }
        if output.len() - prompt_tokens.len() >= max_new_tokens {
            break;
        }

        // 11. Update prior_captured for next round.
        let t0_trim = if profile_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        if xlen_sdpa {
            // Option A: persistent_captured grows by n_committed
            // positions per round (the accepted positions from this
            // round's verify capture).  The verify capture covers K+1
            // verify positions; the first n_committed of those are
            // accepted into output and need to be merged into the
            // persistent prior_captured slab.
            prior_captured = super::hidden_capture::append_capture_positions(
                &prior_captured,
                &verify_captured,
                n_committed,
            )?;
        } else {
            // Option C: trim verify_captured to the new output.len()-1
            // (causal masking in the start_pos=0 prefill makes positions
            // [0..N) depend ONLY on tokens [0..N) — independent of
            // drafts at higher positions).
            let mut next_captured = verify_captured;
            let next_prior_ctx_len = output.len() - 1;
            debug_assert!(
                next_prior_ctx_len <= next_captured.seq_len,
                "trim target {} > current {}",
                next_prior_ctx_len,
                next_captured.seq_len
            );
            super::hidden_capture::trim_capture_to(&mut next_captured, next_prior_ctx_len);
            prior_captured = next_captured;
        }
        if let Some(t) = t0_trim {
            t_trim_ms += t.elapsed().as_secs_f64() * 1000.0;
        }
        let _ = verify_seq_len_for_path; // silence unused warning when not branched on
    }

    if profile_on && rounds_count > 0 {
        let n = rounds_count as f64;
        eprintln!(
            "[HF2Q_DFLASH_PROFILE] rounds={} per-round-ms: embed={:.2} extract={:.2} drafter_fwd={:.2} drafter_argmax={:.2} verify_prefill={:.2} target_argmax={:.2} trim={:.2} TOTAL={:.2}",
            rounds_count,
            t_embed_ms / n,
            t_extract_concat_ms / n,
            t_drafter_fwd_ms / n,
            t_drafter_argmax_ms / n,
            t_verify_prefill_ms / n,
            t_target_argmax_ms / n,
            t_trim_ms / n,
            (t_embed_ms + t_extract_concat_ms + t_drafter_fwd_ms + t_drafter_argmax_ms
                + t_verify_prefill_ms + t_target_argmax_ms + t_trim_ms) / n,
        );
    }

    // Truncate to max_new_tokens if we overshot in the last round
    let max_total = prompt_tokens.len() + max_new_tokens;
    if output.len() > max_total {
        output.truncate(max_total);
    }

    Ok(output)
}

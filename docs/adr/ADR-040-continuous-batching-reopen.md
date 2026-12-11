# ADR-040 — Continuous batching: reopen the ADR-005 carve-out

> Terminology: "the peer" = llama.cpp, the pinned upstream GGUF engine (see NOTICE, data/llama_cpp_pin.txt).

> **Amendment 2026-10-08 (ADR-062 D0):** the production default is no longer `EngineMode::SerialFifo`. With no `--scheduler` and no `config.toml`, serve uses `inflight-batched` with 4 slots, the same scheduler and slot count `hf2q setup` records (one shared constant, `GUIDE_MAX_SLOTS`). `fifo-serial` remains an explicit compatibility mode; an over-limit prompt under it returns HTTP 400 `prompt_exceeds_server_limit`. Statements below that the default stays SerialFifo describe the pre-amendment state.

> **Amendment 2026-10-08 (ADR-062 D3):** slot capacity is a validated operator setting. `--max-slots` accepts 1–8 for every family, checked by one shared function (`MAX_SUPPORTED_SLOTS`, `src/serve/operator_settings.rs`) at the CLI, config load, and the `hf2q setup` prompt; the `HF2Q_MAX_BATCHED_SLOTS` / `HF2Q_SPEC_DECODE_MAX_BATCHED_SLOTS` / `HF2Q_SPEC_DECODE_ALLOW_OVERSIZED` environment gates, the spawn-time `SpecDecodeMaxSlotsAboveBatchedThreshold` abort, and their constants/readers are removed. Raising the bound above 8 requires a hands-on qualification at the new width. Statements below that describe the environment threshold gate describe the pre-amendment state.

> **Amendment 2026-12-09 (ADR-066 B4 collector):** release model identity uses the exact raw GGUF architecture identifier in `info`; the optional parenthesized human-readable name is presentation only. Runtime correction `6ad5d0b3c7db59fee426808134915edbc974dd9c` retains exactly-one-report-line, wrong-family and malformed-report refusal, model hashes/stat bindings and every hardware guard. Run `48409398666` passed all five build phases and the repaired Qwen fixture, then stopped before any model phase because the collector had compared the complete display line with a bare identifier. Fifty-six collector cases, the portable evidence consumer and all four retained real model reports pass the correction. The failed run is not hardware qualification; a new exact-source signed four-family gate remains required.

> **Amendment 2026-12-09 (ADR-066 B4 independent telemetry):** the independent supervisor applies the same live power-mode interpretation as the canonical shell guard: exactly one tri-state `powermode` record or one binary `lowpowermode` record. Missing, duplicate, mixed, malformed and unknown records fail closed. Admissible policy is unchanged: AC automatic/high or battery high, with no mode drift. A prelaunch guard refusal remains the primary failure reason even when the absent child outputs also fail evidence sealing. Run `48418589006` passed all five build phases and model-report collection, then rejected the host's valid AC `lowpowermode 0` before starting the first model child because the independent parser recognized only `powermode`. Its failed receipt and raw telemetry remain evidence, not a hardware pass; the corrected source still requires a newly signed canonical run.

> **Amendment 2026-12-09 (ADR-066 B4 wave witnesses):** a warm four-agent wave must exercise an admitted B=4 decode path, not a particular retired route. The promoted joint path emits a per-width witness only after supervised commit, output-head success and per-lane publication; configuration, engagement and smaller-width messages are not execution proof. Wave receipts distinguish legacy exact-cohort observations from joint completion witnesses. All 16 constrained-tool requests must resolve a positive thinking ceiling below their own completion limit. ADR-062 D1/D5 retired the old eight-token default: the gate records effective ceilings instead of pinning a mutable default, and validates any forced close against a resolved ceiling without requiring forced closure when reasoning ends naturally. Frozen prompts, token budgets, semantic/tool/SSE checks and latency/thermal/ownership limits remain unchanged. Run `48425580515` passed cooperative-prefill and decode phases and all four coding consumers, then stopped at the obsolete route witness; its failed wave is not relabelled as a pass.

> **Amendment 2026-12-10 (ADR-066 B4 interactive tails):** cold matrix-before-recovery-tail ordering is an entirely unary throughput-cohort optimization. A streaming prefiller must retain normal tail scheduling so it can enter Decode and activate the bounded Mixed policy; a long cold peer must not hold its final eight prompt tokens until the whole long prefill drains. Unary-only cohort ordering, chunking, numerical routes and terminal-completion parking remain unchanged. The interactive consumer observes the current cold-cohort parking/release witnesses and truthfully reports pending cold peers (which can include decoders), while independently requiring parking before the long prefill completes and release afterward. Under existing ADR-062 D1/D5 request precedence, its short liveness peer explicitly requests `hf2q_enable_thinking: false`, like the established cached-suffix liveness peer: the fixed 128-token budget measures visible content rather than reasoning quality. The receipt records the actual new short-request hash and rendered token count. Message text, long public fixture, frozen four-agent requests, production reasoning defaults, budgets, timeouts and semantic assertions are not relaxed.

> **Amendment 2026-12-10 (sustained inference thermal policy; operator direction):** Nominal and Fair are admissible throughout workload settle, start, measurement and completion. Sustained inference naturally warms the host; Fair alone is neither a model-correctness failure nor a reason to ask the operator to cool the machine. Serious/Critical pressure and invalid, missing, gapped or backwards telemetry still refuse qualification. Receipts preserve real state counts and raw evidence, never relabel Fair as Nominal. This replaces nominal-only requirements below, not their historical observations or unchanged latency, parity, cache, tool, ownership and power assertions. Matched performance still requires warmed paired/interleaved controls and noise analysis; shared thermal categories do not prove equal device clocks. See [the shipping contract](../shipping-contract.md#required-gates-before-merging). Prior failed canonical runs remain failed; fresh exact-candidate qualification remains required.

> **Amendment 2026-12-10 (ADR-066 B4 bounded work units):** interactive overlap, cached-suffix cancellation/recovery, cache lifecycle and structured outputs run in four mandatory sequential DeepSeek tickets, each with its own sealed server process and receipts. The 520-second TERM, 525-second KILL and 540-second wall limits are unchanged. Run `48533757764` passed the cooperative, decode and both four-agent waves, then the former combined process ticket exhausted its TERM budget during cached-suffix recovery before lifecycle/structured work began. Its server shut down cleanly and its incomplete evidence remains failed. Decomposition does not change prompts, token budgets, per-request latency assertions or any required scenario; it avoids charging several independent scenarios to one ticket. Fresh exact-candidate hardware qualification remains required.

> **Amendment 2026-12-10 (ADR-066 B4 structured receipts):** a structured-output receipt contains exactly its summary, checksum and thirty-payload artifact directory. Harness stdout/stderr are retained as siblings, not unbound entries inside that sealed directory. The gate and model-free fixtures use the same receipt producer and unchanged strict verifier for every family. Run `48548242797` passed the decomposed interactive, cached-suffix and lifecycle tickets; all eight structured checks reported success, but the collector rejected its own extra diagnostic files. That incomplete run remains failed. No schema, SSE, content, identity, latency or thermal assertion is relaxed; fresh exact-candidate qualification is still required.

> **Amendment 2026-12-10 (ADR-066 B4 lifecycle liveness):** every request in the cache-lifecycle fixture explicitly sends `reasoning_effort: "none"`, the supported thinking-off control and accepted no-op on families without a reasoning channel. This keeps short visible-output probes independent of unbounded reasoning while preserving the same request policy across the cold tool call, cached seed, active stream, exact retry and unrelated conversation. Run `48638919044` attempt 2 reused 116,763 of 116,830 prompt tokens on the queued retry but exhausted its 256-token completion limit entirely in reasoning; it remains failed. Production defaults, prompts, completion limits, native tools, retained-owner waiting, cancellation, cache/isolation assertions and hardware limits are unchanged. Fresh targeted execution and exact-candidate qualification are required; disabling fixture thinking is not model-quality evidence.

> **Amendment 2026-12-10 (ADR-066 B4 long-resume fixture):** the bounded live-append falsifier preserves the original long user context and appends actual assistant output plus the next user turn. Its exact P/R conversations are replayed unchanged against separate fresh cold-production controls. Replacing the previous user text creates an edited prefix, not two successive live appends; run `48659420618` remains failed after that stale fixture reported zero cache reuse. The 200-repeat context, eight-token cap, increasing P/R cache counts and both byte-equality assertions remain mandatory. Each successful response must match its ordered production SlotAware admission, with a positive partial cache count and `prompt-anchor` or `live` classification; both witnesses are retained in the parity log. The legacy serial LCP probe counter does not observe SlotAware and is not an engagement oracle for this fixture. Companion edited/branched-prefix and legacy-probe tests remain separate; no production cache, default, quota, scheduler or deadline is changed.

> **Amendment 2026-12-11 (ADR-066 B4 Qwen production rendering):** the public watchdog fixture is calibrated with the HTTP handler's resolved Qwen template kwargs, including preservation of historical assistant thinking wrappers. Run `48686196032` passed all DeepSeek and Gemma phases, then failed because the raw-renderer fixture claimed 552 short tokens while production submitted 556; the collector consequently misreported the enqueue order. Four fewer one-token padding repetitions restore the original 552-token short lane under the production policy. The 87,972-token long request, stable boundary, 347 tools, token limits, enqueue/semantic/chunk ordering, cache continuation and thermal guards are unchanged. The original run remains failed; corrected fixture evidence and fresh exact-candidate qualification are required.

- **Status**: 🟢 **FULL-CONTEXT THREE-FAMILY WORKLOAD SERVED (2026-08-08)** — every configured agent slot receives the complete logical model context; aggregate physical KV is governed by one shared high-water budget. Gemma 4, Qwen 3.6, and DeepSeek-V4 passed real four-agent OpenCode gates with native templates, tools, SSE, tool-result continuation, and retained prefix state. The historical 2026-07-01 8×32K result remains below as provenance for the fused batching work.
>   - **Operator surface corrected (2026-08-23).** [ADR-050](ADR-050-operator-context-and-static-info.md)
>     names these independent axes `--ctx`, `--max-slots`, and
>     `--kv-cache-budget`. Omitted `--ctx` uses the GGUF-declared maximum;
>     every admitted slot sees that same logical limit, never a quotient of
>     the slot count.
>   - **Qwen3.6 public-fixture insertion-order calibration repaired (2026-08-18).** Exact-main release-gate run `32163242804` stopped before model load because the 347-tool fixture still asserted its historical key-sorted padding count after `serde_json/preserve_order` became the production wire contract in `d4874792`. Preserving each tool's three-property schema adds exactly 28 rendered tokens per tool (`28 × 347 = 9,716`), so the deterministic one-token padding is recalibrated from 56,122 to 46,406 and the canonical request SHA-256 is rebound to `3558d4f4b251ed833ee7da1b037fa3f241a4309590d45930b525b690f543a31e`. The accepted 87,972-token target, 87,965-token stable boundary, template digest, and short 552-token lane are unchanged. The failed run is not release authority; a new exact-main packed cross-family run remains mandatory.
>   - **Qwen3.6 canonical-wire fixture rendering corrected (2026-12-09).** B4 run `48389316950` failed fixture preparation before any model phase: rendering the in-memory tool insertion order requested 46,753 padding tokens instead of the frozen 46,406. Runtime fix `21912ec28aa32432a3545c85709e49bdd61a592d` renders the exact canonical JSON request after deserialization through the production request type, including the runtime `max_tokens=64` variant. Metadata-only checks against the pinned Qwen artifact reproduce 87,972 full tokens, 87,965 stable tokens, the 552-token short lane, and all three unchanged raw request hashes. No template, schema, padding, payload, or acceptance threshold changes. These fixture checks do not qualify the pending four-family hardware gate.
>   - **Gemma N=8 tiny-prefill containment pending exact packed proof (2026-08-14, §6.1.65).** Exact-main run `31823149737` reached Gemma's release-profile N=8 parity test after every preceding DeepSeek and Gemma hardware gate had passed, then exposed an intermittent all-non-finite logit row after batched decode followed by a 2–5-token cold slot-mounted prefill. Cold text work below 32 tokens now uses the linear slot-aware path; tiny retained-prefix suffixes append through the one-token primitive; initial, installed, and stable cross-slot admission cannot bypass that boundary. The fallback also exposed a separate pinned-`mlx-native` dense-vector tail-read defect: physical linear KV capacity now rounds through each final 32-row tile, and a one-token budget terminates at the prefill seed. The original tiny batched-prefill cause is not claimed solved, and a new exact-packed run remains mandatory.
>   - **Decode: campaign CLOSED at practical floor (2026-06-30).** 255 t/s aggregate N=8 short-ctx = **1.14× peer**; GPU-busy at parity; §21–§26 + iter-I/J/K/L/M levers landed; iter-O refuted the residual host gap.
>   - **Long context: historical 32k/slot × 8 proof retained; full-context contract corrected in §0.0 (2026-08-08).** The O(seq²) `pf_kq` wall was closed and 32k×8 was proven coherent in 2026-07-01. The operator contract is now stronger: every slot has the full configured logical context, while one shared physical high-water budget governs aggregate residency. The three-family real-model gate below decides whether that stronger contract ships.
>   - **Historical coherence milestone met; current tiny-prefill proof pending.** Byte-identity to serial reference at N=8 (`n4`/`n8` parity gates), per-stream determinism, and concurrency-invariance at 8k/12k/16k/32k were established for the accepted graph. The 2026-08-14 2–5-token fault above reopens the exact packed N=8 parity proof for the containment candidate. Standing rule (operator, 2026-07-01): **coherence > speed** — no lever ships without the ladder. (Known non-blocking residual: 2×-process GPU-contention decode non-determinism — not the deployment shape; tracked low-severity in the §0.19 history.)
>   - **qwen35moe: cross-slot proof LANDED (M-QWEN, 2026-07-01, §0.12; TQ/full-context correction 2026-08-08, §0.0)** — the earlier proof found four real bugs. The 2026-08-08 correction removes the `HF2Q_TQ_KV=0` restriction: packed and norms allocations already had an outer sequence axis, and zero-copy slot views now route TQ encode, attention, and resume through the requested slot. Full logical context is no longer divided by slot count.
>   - **OPEN (speed, tracked = M-SPEED-LC):** N=8 long-context decode remains a matched-reference gate. The full-context/TQ correction changes capacity and isolation, not the rule that coherence must pass before a throughput result is accepted.
>
>   **Original reopen rationale (2026-06-23, now superseded by the Phase F progress above; preserved for provenance):** 🔴 REOPENED — empirical bench (Gemma-4 Ara `Q5_K_M`, M5 Max, `--scheduler inflight-batched --max-slots 4`): 4 concurrent decodes = **8.1 s** vs 4 sequential = **6.9 s** → **0.85×**. Triangulated (codex code-trace + adversarially-verified web research, see §0) to the SlotAware path running **N independent `batch=1` forward passes that time-slice one GPU** instead of a fused `batch=N` decode — the §1.4 / §3.1 "zero new Metal kernels / SeparateSlots reuses every existing kernel" assumption was the defect. **The fix is specified in §0 (Correction & Phase F)** and is what the Phase F milestones above deliver. Production default stays `EngineMode::SerialFifo` — existing users see no change; the reopening is purely additive.

<details>
<summary><b>Historical iteration-shipping log</b> (Design → iter-C2e closure, 2026-05-23 … 2026-05-30) — preserved for provenance; <b>superseded by the §0 reopening above.</b> Reading note: the "CLOSURE" language below refers to <i>structural</i> closure of the KV/worker-arm scaffold, NOT to the throughput goal, which §0 reopens.</summary>

**[former status]** ✅ STRUCTURAL CLOSURE (per codex /cfa F1+F2 honest-deferral relabel in §6.1.57 — Qwen3-VL real-forward-path remains gated on ADR-041; spec-decode dispatcher-kernel remains gated on EAGLE-3 trained weights + inflection-bench-prod measurement) — Design 2026-05-23, iter-1 SHIPPED 2026-05-23 (commit 1a1d6a26), 25 sequencing-table iters SHIPPED 2026-05-23..2026-05-29 culminating in **Phase E1 closure ceremony 2026-05-29** (commit `b928ffaf`; §6.1.26), plus **iter-C2d-cont-kernel iter-1 SHIPPED 2026-05-30** (commit `19b38df9`; §6.1.27 — Qwen35 worker hot path Generate-arm lift onto persistent multi-seq HybridKvCache), plus **iter-C2d-cont-kernel iter-2 SHIPPED 2026-05-30** (commit `5b932739`; §6.1.28 — Qwen35 worker hot path GenerateStream-arm lift onto persistent multi-seq HybridKvCache), plus **iter-C2d-cont-kernel iter-3 SHIPPED 2026-05-30** (commit `9914e7bc`; §6.1.29 — Qwen35 worker hot path Embed-arm lift onto persistent multi-seq HybridKvCache), plus **iter-C2d-cont-kernel iter-4 SHIPPED 2026-05-30** (commit hash recorded in §6.1.30 at commit time — TERMINAL Qwen35 worker-arm lift: GenerateWithSoftTokens-arm + vision-augmented streaming-arm onto persistent multi-seq HybridKvCache), plus **iter-B4c-kernel iter-1 SHIPPED 2026-05-30** (commit `bac4c385`; §6.1.31 — Gemma 4 worker hot path Generate-arm scaffold lift onto persistent multi-seq per-layer `MultiSeqHbKvBuffers`; kernel-forward step itself is typed-deferred as iter-B4c-kernel-iter-2 with the kernel-prerequisite gap honestly named), plus **iter-B4c-kernel iter-2A SHIPPED 2026-05-30** (commit hash recorded in §6.1.32 at commit time — Gemma 4 model-level slot-aware fn `MlxModelWeights::forward_prefill_with_soft_tokens_slot_aware` landed with bounds-first preflight + 4-way KV-regime dispatch fork; iter-1 orchestrator IIFE typed-error REPLACED with the real model-fn call; per-regime kernel-dispatch refactor sub-deferred as iter-B4c-kernel-iter-{2A-cont,2B,2C,2D} + iter-2-decode for the decode-loop body wrapping), plus **iter-C2c-cont SHIPPED 2026-05-30** (commit `ec7b7594`; §6.1.33 — Gemma 4 spawn-time provisioning extended to populate BOTH the C2c `Vec<MultiSeqHbKvBuffers>` HB-encoded scaffold AND the NEW sibling `Vec<MultiSeqHybridKvBuffers>` hybrid F16-K + TQ-HB-V scaffold per H10 falsification at §6.1.11 — the PRODUCTION-DEFAULT KV regime since ADR-029 iter-13; new field `GemmaLoadedModel.multi_seq_kv_hybrid` + new typed-error variant `EngineSpawnError::Gemma4HybridSlotAwareProvisionFailed { max_slots, cause }`), plus **iter-B4c-kernel iter-2B SHIPPED 2026-05-30** (commit `1676fcd1`; §6.1.34 — Gemma 4 production-default hybrid F16-K + TQ-HB-V slot routing landed through `forward_prefill_with_soft_tokens_slot_aware`'s `INVESTIGATION_ENV.hybrid_kv` dispatch-fork branch; per-layer slot-view construction via `MlxBuffer::slice_view + with_shape` at `slot_id.0 * nkv * cap * hd * dtype_size` byte offset, mount on `self.hybrid_kv`, delegate to `forward_prefill_with_soft_tokens_resume`, restore on exit; sibling fn's lazy-alloc gate at line ~842 aligned with decode-path gate at `forward_gpu.rs:413` via additive `&& self.hybrid_kv.is_none()` predicate; orchestrator `generate_gemma4_once_slot_aware` + worker arm extended with parallel take/restore on `g.multi_seq_kv_hybrid`; xlen BF16 K/V slot routing sub-deferred as **iter-B4c-kernel-iter-2B-xlen**), plus **iter-B4c-kernel iter-3 SHIPPED 2026-05-30** (commit `0c63bfe9`; §6.1.35 — Gemma 4 worker hot path GenerateStream-arm slot-aware port; direct mirror of Qwen35 iter-C2d-cont-kernel iter-2 §6.1.28 for the Gemma 4 architecture; new `generate_stream_gemma4_once_slot_aware` orchestrator + worker-arm dispatch fork with parallel take/restore on BOTH scaffolds (`g.multi_seq_kv` HB-encoded + `g.multi_seq_kv_hybrid` production-default); per-layer `reset_for_slot` discipline at entry+exit on BOTH scaffolds; vision-augmented streaming deferred to iter-B4c-kernel-iter-5; multi-token decode-loop body wrapping deferred to iter-B4c-kernel-iter-2-decode — same sub-deferral the iter-2A/2B Generate-arm orchestrator surfaces), plus **iter-B4c-kernel iter-4 SHIPPED 2026-05-30** (commit hash recorded in §6.1.36 at commit time — Gemma 4 worker hot path Embed-arm slot-aware orchestrator port; direct mirror of Qwen35 iter-C2d-cont-kernel iter-3 §6.1.29 for the Gemma 4 architecture; new `embed_gemma4_slot_aware` orchestrator + worker-arm dispatch fork with parallel take/restore on BOTH scaffolds; per-layer `reset_for_slot` discipline at entry+exit on BOTH scaffolds; L2-normalized hidden vector read from `loaded.weights.activations.norm_out` byte-equivalent to the tail of `MlxModelWeights::forward_embed_last` at `forward_prefill.rs:2306-2331`; smallest of the remaining 2 Gemma 4 worker-arm ports — no decode loop, so the iter-B4c-kernel-iter-2-decode sub-deferral does NOT apply), plus **iter-B4c-kernel iter-5 SHIPPED 2026-05-30** (commit hash recorded in §6.1.37 at commit time — **TERMINAL Gemma 4 worker-arm lift**: GenerateWithSoftTokens-arm + vision-augmented streaming-arm slot-aware orchestrator port; direct mirror of Qwen35 iter-C2d-cont-kernel iter-4 §6.1.30 for the Gemma 4 architecture; new `generate_gemma4_once_with_soft_tokens_slot_aware` orchestrator + worker-arm dispatch fork with parallel take/restore on BOTH scaffolds + lifted `generate_stream_gemma4_once_slot_aware` `soft_tokens.is_empty()` abort branch — post-iter-5 ALL FOUR Gemma 4 worker arms route through the persistent multi-seq scaffolds at SlotId(N>0); the Gemma 4 worker-arm lift arc is COMPLETE), plus **iter-B4c-kernel iter-2-decode-A SHIPPED 2026-05-30** (commit hash recorded in §6.1.38 at commit time — Gemma 4 multi-token decode-loop body wrapping `forward_decode` at slot_id; NEW `MlxModelWeights::forward_decode_slot_aware` in `src/serve/forward_prefill.rs` landed via the iter-2B slice_view mount + delegate-to-sibling pattern applied to the decode body; 3 orchestrator IIFE typed-error bodies (Generate / GenerateStream / SoftTokens) REPLACED with real greedy decode loops calling the new fn per token + EOS / max_tokens handling + tokenizer fragment accumulation; remaining decode-side sub-deferrals iter-2-decode-{B,C,D,A-xlen} carved out for HB-encoded opt-out / sampler-grammar-tool-call full surface / dense F32 + legacy 4-bit / BF16 xlen), plus **iter-B4c-kernel iter-2-decode-C SHIPPED 2026-05-30** (commit hash recorded in §6.1.39 at commit time — Gemma 4 orchestrator-side FULL sampler / grammar / stop-strings / logprobs / reasoning-text surface at SlotId(N>0); 3 orchestrator sampling-clamps (Generate / GenerateStream / SoftTokens) REPLACED with the real `sampler_pure::sample_token` chain + `GrammarRuntime::mask_invalid_tokens` + `accept_bytes` per-step + `hit_stop_string` + `strip_trailing_stop` + per-token logprob accumulation via `sample_token_with_logprob` + reasoning-marker routing via `ReasoningSplitter` + end-of-decode `split_full_output` — mirror of the non-slot-aware `generate_once` slow path at engine.rs:7427-7896 and `generate_stream_once` at engine.rs:11008+; `_registration` lifted to `registration` in Generate + GenerateStream orchestrators; one structurally-honest sub-deferral remains — **streaming tool-call body emission via Wave 3 W-B3 `ToolCallStreamEmitter`** typed-clamped as `iter-B4c-kernel-iter-2-decode-C-stream-tool-call per ADR-040 §6.1.39`), plus **iter-A2b-cont SHIPPED 2026-05-30** (commit hash recorded in §6.1.40 at commit time — Qwen35 forward-path linear-attn dispatch slot routing: the 3 `build_delta_net_layer*` entry points (`build_delta_net_layer` + `build_delta_net_layer_with_arena` + `build_delta_net_layer_decode_into`) now accept a `slot_id: SlotId` parameter and `slice_view`-narrow the four multi-seq linear-attn ping-pong buffers (`conv_state`, `conv_state_scratch`, `recurrent`, `recurrent_scratch`) plus the two optional K=N spec-decode capture buffers (`capture_states`, `conv_capture_states`) to the per-slot region BEFORE the mlx-native kernel dispatch; the four "n_seqs = 1u32" hard-codes in this file are now centralized at one place via `FORWARD_DISPATCH_N_SEQS: u32 = 1` documenting the intrinsic per-slot per-step dispatch contract; 7 new H137-H143 tests; SlotId(0) byte-equivalent to pre-A2b-cont; closes the §6.1.23 iter-A2b explicit deferral block), plus **iter-A3b-2 SHIPPED 2026-05-30** (commit hash recorded in §6.1.41 at commit time — Gemma 4 `DenseKvBuffers` FULL multi-seq lift via NEW sibling struct `MultiSeqDenseKvBuffers` + `alloc_multi_seq_dense_kv_for_layer` helper + `MultiSeqKvCache` impl + `reset_for_slot` inherent method; mirrors A3a's `MultiSeqHbKvBuffers` (§6.1.11) and A3b iter-1's `MultiSeqHybridKvBuffers` (§6.1.19) sibling-struct pattern verbatim; LEGACY `DenseKvBuffers` retains its typed clamp (slot_count==1) until Phase B4c re-routes the 3 production alloc sites at `forward_prefill.rs:705`, `forward_prefill_batched.rs:367`, and `engine.rs:6836` through `alloc_multi_seq_dense_kv_for_layer`; 7 new H144-H150 tests; H144-H150 + H10-H16 + H11r ALL PASS; closes the iter-A3b-2 deferral pinned at §6.1.19), plus **iter-A3b-3 SHIPPED 2026-05-30** (commit hash recorded in §6.1.42 at commit time — Gemma 4 LEGACY 4-bit nibble-packed `MlxKvCache` FULL multi-seq lift via NEW sibling struct `MultiSeqMlxKvCache` + `alloc_multi_seq_mlx_kv_for_layer` helper + `MultiSeqKvCache` impl + `reset_for_slot` inherent method; mirrors A3b iter-2's `MultiSeqDenseKvBuffers` (§6.1.41) sibling-struct pattern verbatim for the 4-buffer 4-bit-packed shape (k_packed U8 / k_norms F32 / v_packed U8 / v_norms F32); LEGACY `MlxKvCache` retains its typed clamp (slot_count==1) until Phase B4c re-routes the single production alloc site at `gemma4/model.rs:1277-1290` through `alloc_multi_seq_mlx_kv_for_layer`; 7 new H151-H157 tests; H151-H157 + H10-H16 + H11r + H144-H150 ALL PASS; closes the iter-A3b-3 deferral pinned at §6.1.19 + §6.1.41; legacy 4-bit path is off-default since ADR-007 default-on TQ 8-bit, so remains low-priority for the production cutover), plus **iter-B4d SHIPPED 2026-05-30** (commit hash recorded in §6.1.44 at commit time — Qwen35 spec-decode + dflash + greedy-fast-path slot_id threading: `Qwen35Model::forward_gpu_greedy` and `Qwen35Model::forward_gpu_with_hidden_dflash` now accept `slot_id: SlotId` (was hard-coded SlotId(0) per the B4a / B4b / A2b-cont deferral labels); `SpecDecode` carries a `slot_id` field with `with_slot_id` + `new_with_eos_set_and_slot` builders; `Qwen35DFlashTarget` carries a `slot_id` field with `new_with_slot` + `with_slot_id` builders; the shared `DFlashTarget` trait signature stays UNTOUCHED (Gemma 4 + sibling discipline preserved per H173); 2 new per-slot helpers `HybridKvCache::truncate_full_attn_to_for_slot` + `truncate_mtp_to_for_slot` close the K=N partial-reject rollback; 7 new H167-H173 tests; closes the iter-A2b-cont sub-deferral `iter-A2b-cont-forward-gpu-greedy` pinned at §6.1.40 + the §6.1.20 + §6.1.26 B4d deferral row; SlotId(0) byte-equivalent to pre-B4d), plus **iter-A2c + iter-A3c SHIPPED JOINTLY 2026-05-30** (commit hash recorded in §6.1.43 at commit time — `fork_seq` REAL cross-slot dispatcher serving all 5 multi-seq sibling structs per dossier §2.3.3 in one closure block: Qwen35 `HybridKvCache::fork_seq` (full-attn F32 K/V + optional TQ packed/norms + MTP slot + linear-attn recurrent/conv_state/scratches + optional K=N capture buffers + cursor copy across all `current_len` arrays) AND Gemma 4 `MultiSeqHbKvBuffers::fork_seq` + `MultiSeqHybridKvBuffers::fork_seq` + `MultiSeqDenseKvBuffers::fork_seq` + `MultiSeqMlxKvCache::fork_seq` (each does same-buffer cross-region `copy_within` on every per-slot byte region + cursor copy `seq_lens[dst]=seq_lens[src]`); n_seqs OUTERMOST invariant on every multi-seq buffer yields per-slot byte stride = `total_bytes / n_seqs` — single helper (`copy_buffer_slot_region` in qwen35 + `gemma4_copy_buffer_slot_region` in gemma4) closes the dispatch in both impls; 9 new H158-H166 tests; H158 Qwen35 full-attn byte-equality + H159-H162 per Gemma 4 sibling-struct byte-equality + H163 src-bytes-unchanged + H164 dst-matches-src-all-buffers + H165 cursor-copied + H166 typed-errors + `gemma4_hb_kv_fork_cross_slot_returns_capability_unsupported` and `qwen35_hybrid_kv_fork_cross_slot_returns_capability_unsupported_at_phase_a2a` legacy clamp-pins RENAMED to `historical_*_closure_at_phase_a{2,3}c` asserting NEW `Ok(())` contract; H149 + H156 step-10 cross-slot-fork sub-pins LIFTED from typed-clamp to byte+cursor closure; 89/89 qwen35::kv_cache + 57/57 gemma4::kv_cache + 21/21 continuous_batching_throughput preserved), plus **iter-B4c-kernel iter-2C + iter-2D + iter-2-decode-D SHIPPED JOINTLY 2026-05-30** (commit hash recorded in §6.1.46 at commit time — Gemma 4 legacy 4-bit (`HF2Q_TQ_CODEBOOK_BITS=4`) + dense F32 (`HF2Q_USE_DENSE=1`) prefill + decode slot routing JOINTLY landed via the iter-2B + iter-2A-cont + iter-2-decode-A + iter-2-decode-B slice_view mount + delegate-to-sibling pattern applied to `MultiSeqMlxKvCache` (4-bit, mount via `std::mem::replace(&mut self.kv_caches, ...)`) and `MultiSeqDenseKvBuffers` (dense F32, mount via `self.dense_kvs = Some(slot_view_dense)` ARC bundle + sibling fn `forward_prefill_with_soft_tokens_resume`'s `restored_lcp=None` branch alloc-gate ALIGNED via additive `self.dense_kvs.is_some()` consume-gate predicate, mirror of iter-2A-cont + iter-2B alloc-gate alignments); `forward_prefill_with_soft_tokens_slot_aware` + `forward_decode_slot_aware` signatures extended with 2 new `Option<&mut Vec<MultiSeq{Dense,Mlx}KvBuffers>>` params; `GemmaLoadedModel` extended with 2 new sibling Option fields `multi_seq_kv_dense` + `multi_seq_kv_mlx`; `provision_multi_seq_kv_for_slot_aware` extended with Phase 3 (dense, gated on `INVESTIGATION_ENV.use_dense`) + Phase 4 (mlx, gated on `cb_bits == 0`); 3 slot-aware orchestrators + 4 worker arms (Generate / GenerateStream / Embed / SoftTokens) extended with take/restore for the 2 new fields; 8 new H181-H188 tests; sibling `forward_prefill_with_soft_tokens_resume` + sibling `forward_decode` signatures UNCHANGED (H187 + H86/H128 preserved); decode-side iter-2-decode-D-dense branch is a STRUCTURAL NO-OP for the read path because `forward_decode` does not consume `self.dense_kvs` (the mount+restore preserves persistent scaffold strong refs ready for future iters); production-default hybrid + HB-encoded surfaces UNCHANGED via positive transitivity (H188); Qwen35 + Qwen3VL + Gemma 4 Embed-arm-decode-loop discipline UNCHANGED (H188)), plus **iter-B4c-kernel iter-2A-cont + iter-2-decode-B SHIPPED JOINTLY 2026-05-30** (commit hash recorded in §6.1.45 at commit time — Gemma 4 HF2Q_HYBRID_KV=0 opt-out HB-encoded prefill + decode slot routing JOINTLY landed via the iter-2B + iter-2-decode-A slice_view mount + delegate-to-sibling pattern applied to `MultiSeqHbKvBuffers` instead of `MultiSeqHybridKvBuffers`; `forward_prefill_with_soft_tokens_slot_aware`'s HB-encoded branch (the cb_bits>=5 + HF2Q_HYBRID_KV=0 + HF2Q_USE_DENSE=0 final code path) REPLACED typed `CapabilityUnsupported` with per-layer 4-buffer slot-view construction (K_packed U8 at `slot_id.0 * nkv * cap * hd * 1` byte offset, K_norms F32 at `slot_id.0 * nkv * cap * norms_per_pos * 4`, V_packed U8 + V_norms F32 mirroring) + mount on `self.leg_hb_encoded` + delegate to `forward_prefill_with_soft_tokens_resume` + restore; `forward_decode_slot_aware`'s HB-encoded branch REPLACED typed `CapabilityUnsupported` with the same pattern delegating to `forward_decode`; prefill alloc gate at line ~880 ALIGNED with decode-path gate at `gemma4/forward_gpu.rs:427` via additive `self.leg_hb_encoded.is_none()` predicate (mirror of iter-2B's hybrid-branch alignment at line ~842); no orchestrator/worker-arm changes (the existing `multi_seq_kv: &mut Vec<MultiSeqHbKvBuffers>` param is what the new HB-branch routing slices into); 7 new H174-H180 tests; sibling fn `forward_prefill_with_soft_tokens_resume` + sibling `forward_decode` signatures UNCHANGED (H178 + H128 preserved); H97 iter-2B / H123 iter-2-decode-A surfaces UNCHANGED via positive transitivity (H179); Qwen35 + Qwen3VL + Gemma 4 Embed-arm UNCHANGED (H180)), plus **iter-C2d-cont-kernel iter-LCP + iter-G (Qwen35) + iter-B4c-kernel iter-2D-lcp (Gemma 4) SHIPPED JOINTLY 2026-05-30** (commit hash recorded in §6.1.50 at commit time — iter-LCP closed as STRUCTURAL N/A across all 4 Qwen35 slot-aware fns: the snapshot codec keys snapshots on per-request `max_seq_len = prompt_len + max_tokens + 64` while the persistent multi-seq cache is sized to `cfg.max_position_embeddings`, AND cross-slot prefix sharing carries tenant-isolation risk; full-equality prompt-cache HITs already use `restore_partial(snap, prompt_len)` in slot-aware mode (working — line ~2308) — the remaining chunked-prefill mid-store + cross-request `probe_lcp_opportunity` paths are structurally incompatible with per-slot byte regions without a multi-iter snapshot-codec extension; iter-G REAL LIFT landed at the 4 Qwen35 slot-aware fn greedy decode branches (`generate_qwen35_once_slot_aware` + `generate_stream_qwen35_once_extended_slot_aware` + `generate_qwen35_once_with_soft_tokens_slot_aware` + `generate_qwen35_once_with_soft_tokens_and_deepstack_slot_aware`) — greedy branches now route through `forward_gpu_greedy(.., slot_id)` instead of `forward_gpu_last_logits + greedy_argmax_last_token` saving ~250 µs per step at vocab=151k by skipping the F32 readback (the signature accepts `slot_id` since B4d §6.1.44 per H167 transitivity); iter-2D-lcp closed as STRUCTURAL N/A: the LCP path consumes cached `Arc<DenseKvBuffers>` into `self.dense_kvs` while the iter-2D slot-aware path mounts slot-views into the SAME field — MUTUALLY EXCLUSIVE mount sources, plus the same global-vs-per-tenant isolation concern; 6 new H207-H212 tests; doc-comment forward-pointer cites at all 4 Qwen35 slot-aware fns + forward_prefill.rs iter-2D branch preserve H87 discoverability — label substrings NOT inside `MultiSeqError::CapabilityUnsupported` constructors per §6.1.49 STRUCTURAL N/A discipline; SerialFifo + SlotId(0) byte-equivalence preserved trivially via code-path disjointness (pre-existing `forward_gpu_greedy(.., SlotId(0))` call at `generate_qwen35_once:~2077` UNCHANGED, sampling + logprobs branches in slot-aware fns UNCHANGED via H212); Qwen35 + Qwen3VL signatures UNCHANGED via H211; production-default sampling paths UNCHANGED via H212), plus **iter-B4c-kernel iter-2-embed + iter-2-batched SHIPPED JOINTLY 2026-05-30 as STRUCTURAL N/A closures** (commit hash recorded in §6.1.49 at commit time — Gemma 4 orthogonal forward paths `forward_embed_last` + `forward_prefill_batched` slot-aware ports CLOSED as structural-N/A: investigation finding is that both fns are reachable ONLY at SerialFifo + SlotId(0) per code-path disjointness — `forward_embed_last` at `engine.rs:6026` is short-circuited by the `slot_id != SlotId(0)` predicate at `engine.rs:5845` (the SlotId(N>0) Embed surface is fully covered by `embed_gemma4_slot_aware` §6.1.36 which calls `forward_prefill_with_soft_tokens_slot_aware`, NOT `forward_embed_last`); `forward_prefill_batched` at `engine.rs:7802 + :12676` is gated on `HF2Q_SERVE_BATCHED_PREFILL` AND only called from non-slot-aware `generate_once` / `generate_stream_once` (the 4 slot-aware orchestrators ALL call `forward_prefill_with_soft_tokens_slot_aware` exclusively); hypothetical `forward_embed_last_slot_aware` / `forward_prefill_batched_slot_aware` would be DEAD CODE with no caller; doc-comment cites at `forward_prefill.rs::forward_embed_last` + `forward_prefill_batched.rs::forward_prefill_batched` preserve forward-pointer discoverability via grep-able `iter-B4c-kernel-iter-2-{embed,batched} per ADR-040 §6.1.49` label substrings; 5 new H202-H206 tests; SerialFifo + SlotId(0) byte-equivalence trivially preserved — both fns' signatures + bodies UNCHANGED, only docstrings grew), plus **iter-B4c-kernel iter-2-decode-C-stream-tool-call SHIPPED 2026-05-30** (commit hash recorded in §6.1.48 at commit time — Gemma 4 GenerateStream-arm slot-aware streaming tool-call body emission via Wave 3 W-B3 `ToolCallStreamEmitter`; the surviving iter-2-decode-C sub-deferral pinned at §6.1.39 CLOSED via `route_content` closure mirror of `generate_stream_once` at engine.rs:12210-12317 — per-fragment `em.advance(body, event_sink)` on `ToolCallText` + per-call `em.finalize(body, reg, tool_call_policy, tc_index, saw_tc, event_sink)` on `ToolCallClose` + finish_reason override to `"tool_calls"` on the `saw_tool_call` latch; the iter-2-decode-C `stream_tool_call_engaged` typed-error short-circuit at the `match prefill_result { Ok(_) => ... }` arm entry REPLACED with the unified tool-call-aware streaming loop; no new fn signatures, no new GemmaLoadedModel fields, no new orchestrator threading — purely orchestrator-body-additive within the slot-aware streaming fn; 6 new H196-H201 tests; SerialFifo + SlotId(0) byte-equivalence preserved via H198 (sibling `forward_decode` signature unchanged); Qwen35 + Qwen3VL UNCHANGED via H199; Embed-arm body STILL does not call `forward_decode_slot_aware` via H201), plus **iter-B4c-kernel iter-2B-xlen + iter-2-decode-A-xlen SHIPPED JOINTLY 2026-05-30** (commit hash recorded in §6.1.47 at commit time — Gemma 4 BF16 xlen K/V (HF2Q_DFLASH_XLEN_SDPA=1 ADR-030 iter-96 opt-in) prefill + decode slot routing JOINTLY landed via additive slice_view materialization on the existing iter-2B + iter-2-decode-A hybrid-branch mounts; iter-2B + iter-2-decode-A xlen typed-error gate bodies REPLACED with `let xlen_engaged: bool = ... .any(|buf| buf.bf16_xlen_k.is_some() || buf.bf16_xlen_v.is_some());` binding + per-layer presence consistency invariant check (defense-in-depth typed `CapabilityUnsupported` only on impossible mixed-presence, which violates the alloc-helper invariant at `gemma4/kv_cache.rs:1102-1115`); per-layer slot-view construction for BF16 K + V at `slot_id.0 * nkv * cap * hd * 2` byte offset (BF16 = 2 bytes/elem, numerically identical to F16 K stride) with `.with_shape(vec![nkv, cap, hd])` matching the legacy `[nkv, cap, hd]` layout; the `HybridKvBuffers { ..., bf16_xlen_k: None, bf16_xlen_v: None }` struct-literal field bindings REPLACED with `bf16_xlen_k: bf16_xlen_k_view, bf16_xlen_v: bf16_xlen_v_view` propagating the conditional materialization output; default-OFF path preserved verbatim via `(None, None)` else-arm fall-through when `xlen_engaged == false` (every layer's `bf16_xlen_k.is_none() && bf16_xlen_v.is_none()` per the LazyLock-cache discipline); NO new fn signatures, NO new GemmaLoadedModel fields, NO new orchestrator threading — the persistent xlen K/V buffers are already inside the iter-A3b iter-1 `MultiSeqHybridKvBuffers` scaffold provisioned by iter-C2c-cont at §6.1.33; 7 new H189-H195 tests; sibling fn `forward_prefill_with_soft_tokens_resume` + sibling `forward_decode` signatures UNCHANGED (H194 + H86/H128 preserved); iter-2B + iter-2-decode-A + iter-2A-cont + iter-2-decode-B + iter-2C + iter-2D + iter-2-decode-D production-default + opt-in + opt-out surfaces UNCHANGED via positive transitivity (H195); Qwen35 + Qwen3VL + Gemma 4 Embed-arm-decode-loop discipline UNCHANGED (H195)), plus **iter-A2b-cont-test-helpers + iter-B4d-test-helpers + iter-B4d-multi-seq-stress SHIPPED JOINTLY 2026-05-30** (commit hash recorded in §6.1.51 at commit time — 3-iter test-only cleanup bundle closing the §6.1.40 + §6.1.44 sub-deferrals: (1) the 4 cosmetic `n_seqs: 1,` struct-field literals at `gpu_delta_net.rs:789` (prepare_ssm_conv_buffers SsmConvParams) + `:5588` (cpu_ref_recurrence GatedDeltaNetParams) + `:5996` (test arena gdn_params) + `:6012` (test arena ssm_conv_params) PLUS the 2 raw `s[2] = 1;` field literals at `:782` (prepare_ssm_conv_buffers param-buf populator) + `:5977` (test arena ssm_params_buf populator) are NOW routed through the centralizing `FORWARD_DISPATCH_N_SEQS` const seam established by §6.1.40; (2) the `qwen35::spec_decode::tests::run_rejects_missing_mtp_before_gpu_alloc` test fixture NOW invokes the slot-aware constructor `SpecDecode::new_with_eos_set_and_slot(.., SlotId(0))` instead of the legacy `SpecDecode::run(&model, &[1], 1)` form (`SlotId(0)` is byte-equivalent — the missing-MTP `ensure!` fires inside `new_with_eos_set` BEFORE slot routing engages); (3) NEW synthetic-fixture stress test `h215_forward_gpu_greedy_multi_seq_stress_n_seqs_4_all_slots_2026_05_30` exercises `forward_gpu_greedy(.., SlotId(0..4))` end-to-end at `n_seqs=4` across all 4 slots in sequence with per-step assertions on per-slot cursor advance + sibling-slot isolation; 5 new H213-H217 tests (H213 grep-pin on literal counts == 0; H214 grep-pin on slot-aware builder use; H215 functional multi-seq stress; H216 SerialFifo byte-equivalence pin; H217 production-code-unchanged pin); production code UNCHANGED (test-only iter — H217); SerialFifo byte-equivalence at `n_seqs == 1 + SlotId(0)` preserved (H216)), plus **iter-A4 iter-1 SHIPPED 2026-05-30** (commit hash recorded in §6.1.54 at commit time — **drafter multi-seq KV API surface + spec-decode oversized-slots threshold gate** per §6.1.53 + §6.1.54 dossier closure; NEW sibling type `MultiSeqDrafterKvCache` in `src/inference/spec_decode/eagle3/kv_cache.rs` with `n_seqs` outermost on K + V buffers + per-slot `seq_lens` cursor + `PADDING_SLOT: SlotId = SlotId(u32::MAX)` const per vLLM/P-EAGLE rejected-token convention; NEW `alloc_multi_seq_drafter_kv_for_layer` allocator + `MultiSeqKvCache` impl (bounds-first per A2b iter-1.5 cfa-finding-F5; fork_seq via `drafter_copy_buffer_slot_region` same-buffer cross-region copy_within mirror of A3c §6.1.43 pattern) + `reset_for_slot` inherent method (cursor-only reset; K/V byte preservation discipline); NEW `EngineSpawnError::SpecDecodeMaxSlotsAboveBatchedThreshold { max_slots, threshold, cite }` typed variant returned when `EngineMode::SlotAware { max_slots: N }` with `N > HF2Q_SPEC_DECODE_MAX_BATCHED_SLOTS` (default 4 per dossier §1.5 inflection point) AND `HF2Q_SPEC_DECODE_ALLOW_OVERSIZED != 1`; NEW pure env-reader helpers `read_spec_decode_max_batched_slots` + `read_spec_decode_allow_oversized` so tests can deterministically drive policy without touching process env; NEW arch-uniform gate `spawn_with_mode` body now reads policy BEFORE per-arch dispatch and emits the same typed error across Gemma 4 + Qwen35 + Qwen3VL (extracted helper `spawn_with_mode_slot_aware_arch_dispatch` carries the byte-for-byte per-arch dispatch body); 17 new H224-H232 tests (H224 sibling struct shape + H225 alloc pre-flight + PADDING_SLOT-collision guard + H226 PADDING_SLOT const witness + H227 MultiSeqKvCache bounds-first + same-buffer cross-region fork_seq byte-equality + H228 reset_for_slot cursor-only byte-preservation + H230 n_seqs=1 byte-equivalence with legacy DrafterKvCache + H231 LEGACY DrafterKvCache surface UNCHANGED signature pin + H232 cross-arch MultiSeqKvCache trait witness + H229 8-sub-pin spawn-gate bank: env-reader default-4 + parse + malformed-fallback + zero-trap + allow-oversized strict-truthy-match + typed error shape with dossier cite + arch-uniform structural pin + pure-fn signature pin + dossier cite constant pin); LEGACY `DrafterKvCache` surface UNCHANGED (additive sibling only — H231); SerialFifo byte-equivalence preserved trivially (the gate fires only on SlotAware path); Qwen35 + Gemma 4 + Qwen3VL non-spec_decode surfaces UNCHANGED (H232 cross-arch witness); iter-228a 501 sentinel UNTOUCHED; remaining iter-A4-cont sub-deferrals (`iter-A4-cont-moe-validation` Qwen3.6-A3B A/B at N=1,2,4,8 / `iter-A4-cont-acceptance-telemetry` per-slot `spec_decode.accepted_tokens_per_step` metric / `iter-A4-cont-inflection-bench` D3-style AC-4 with acceptance-rate dimension) honestly named at §6.1.54 — all gated on external signals (real-hardware bench + operator infra) per dossier §6 + §7), plus **iter-C2e SHIPPED 2026-05-30** (commit hash recorded in §6.1.52 at commit time — **Qwen3-VL SlotAware engine activation** via Path B (witness + typed worker-arm deferral) mirror of C2c §6.1.21 + C2d §6.1.22 for the Qwen3-VL text-LM architecture; spawn arm flipped from `Err(EngineSpawnError::ModeNotYetWired { iter_required: "C2e (...)" })` to `Ok(Engine)` via NEW field `Qwen3VlTextLoadedModel.slot_aware_max_slots: Option<u32>` witness scalar (set by NEW method `provision_multi_seq_kv_for_slot_aware(max_slots)`) + NEW typed-error variant `EngineSpawnError::Qwen3VLSlotAwareProvisionFailed { max_slots, cause }`; FOUR worker-arm typed clamps (Generate / GenerateStream / Embed / GenerateWithSoftTokens) at SlotId(N>0) surface `MultiSeqError::CapabilityUnsupported` with operator-grep'able label naming `iter-C2e-cont per ADR-040 §6.1.52` (post iter-228a worker-hot-path lift) AND `iter-228a` (upstream-blocker for the persistent KV cache itself); witness-only because Qwen3-VL today runs the iter-9b naive O(N²) re-prefill loop with no persistent KV cache — the real per-step cache lands at iter-228a (501 sentinel today); 6 new H218-H223 + H223-cont tests; 17 historical Qwen3VL-absence sibling-discipline pins (H40 / H45 / H56 / H62 / H68 / H75 / H82 / H96 / H108 / H114 / H121 + 6 doc cites) FLIPPED to the "C2e clamp SHIPPED; iter-X must not REMOVE" sibling discipline; iter-C2e-cont (worker hot path lift onto the persistent multi-seq cache) is the final follow-up, gated on iter-228a), plus **ADR-040 FULL IMPLEMENTATION CLOSURE SHIPPED 2026-05-30** (commit hash recorded in §6.1.55 at commit time — **final 5-deferral structural bundle**: iter-A4-cont-acceptance-telemetry (NEW `SpecDecodeAcceptanceMetric` struct + `emit_acceptance_metric` no-op seam + emission call sites at EAGLE-3 orchestrators × 2 + DFlash Qwen35 target × 1) + iter-A4-cont-inflection-bench (NEW `AcceptanceCell` + `render_acceptance_report` + `HF2Q_A4_INFLECTION_BENCH=1` env-gated scaffold) + iter-A4-cont-drafter-dispatcher (NEW `DrafterKvCacheVariant::{SingleSeq, MultiSeq}` enum + `select_drafter_kv_variant_for_mode` pure decision helper) + iter-A4-cont-moe-validation (NEW `HF2Q_A4_MOE_AB_VALIDATION_E2E=1` env-gated harness) + iter-C2e-cont (NEW `Qwen3VlTextLoadedModel::handle_qwen3vl_slot_aware_n_gt_0_sentinel` helper + take/restore the `slot_aware_max_slots` witness scalar discipline + sentinel delegation to `qwen3vl_text_forward_pending_err` verbatim across all 4 Qwen3-VL worker arms); 8 new H233-H240 tests; SerialFifo byte-equivalence preserved (H239); Qwen35 + Gemma 4 + iter-228a sentinel propagation surfaces UNCHANGED (H240); remaining work documented as operator-runtime measurement (real-hardware MoE A/B + `/metrics` schema extension + iter-228a forward path — NOT hf2q work)).  Decision per §3.6 + §3.7: **KEEP [`EngineMode::SerialFifo`] as production default** — the reopen trigger (ADR-005 carve-out: ≥8 concurrent users sustained 7 days OR a customer asks explicitly) is NOT MET today.  [`EngineMode::SlotAware { max_slots: 4 }`] has **spawn + per-arch multi-seq KV provisioning wired end-to-end** behind `--scheduler inflight_batched` + `HF2Q_SCHEDULER=inflight_batched` (per §6.1.9 C4); **SlotId(0) is byte-equivalent** to SerialFifo; **for ALL FOUR Qwen35 worker arms (Generate + GenerateStream + Embed + GenerateWithSoftTokens), SlotId(N>0) routes through the persistent multi-seq cache** (iter-C2d-cont-kernel iter-1 §6.1.27 + iter-2 §6.1.28 + iter-3 §6.1.29 + iter-4 §6.1.30 — Qwen35 worker-arm arc is COMPLETE); **for all remaining gated arms (all Gemma 4 arms) SlotId(N>0) returns typed `MultiSeqError::CapabilityUnsupported`** (HTTP 501 with operator-grep'able label) until the remaining kernel-level lifts (`iter-C2d-cont-kernel-iter-{LCP,G}` for Qwen35 orthogonal optimizations, `iter-B4c-kernel` for Gemma 4) land.  Note: `iter-A2c` + `iter-A3c` (`fork_seq` REAL cross-slot dispatcher) and `iter-A3b-2` + `iter-A3b-3` (`DenseKvBuffers` + `MlxKvCache` multi-seq lifts) ALL SHIPPED at §6.1.41 + §6.1.42 + §6.1.43 — the 4 prior KV-variant typed deferrals are now CLOSED.  Note: as of iter-A2b-cont §6.1.40, **linear-attn forward dispatch routes through the per-slot region of multi-seq buffers** via `slice_view`, so the Qwen35 hybrid (linear+full) forward path is multi-seq-capable at the dispatch site; the `iter-A2b-cont` deferral originally pinned at iter-A2b §6.1.23 is now CLOSED.  These TYPED DEFERRALS are pinned by Display labels + source-grep tests, ready to fire when the reopen trigger lands and the kernel lifts complete.  Reopens the [ADR-005 Decision #1 carve-out](ADR-005-inference-server.md) and CLOSES the activation; ADR-005 line 1097 update lands at iter-E2 (downstream-ADR closure-block cross-link sweep, deferred to operator).

</details>
- **Date**: 2026-05-23
- **Supersedes**: nothing. Amends ADR-005 §"Concurrent-deployment scaling (deferred, future ADR)" (line 1097) and Resolved Question "Phase 2 scope refinement" Decision #1 (line 6652) by activating the deferred-ADR slot.
- **Related**: ADR-005 (Phase 2 FIFO contract — Decision #2, Decision #19), ADR-007 (TurboQuant KV — single-seq scope), ADR-017 (persistent block prefix cache — single-seq, per-model spill), ADR-027 (Qwen35 TQ KV + persist — single-seq), ADR-013 (Qwen35 inference), ADR-034 (spec-decode end-to-end — intra-request batching only).
- **Author note**: Per `feedback_multiweek_always_in_scope_2026_05_23.md` mantra — "no shortcuts, just pure excellence". Iter 1 of this ADR is the design pass + Phase A/B/C/D scaffolding stubs landing in parallel; subsequent iters implement.

> ## Mantra (verbatim from `~/Documents/mantra.txt`)
>
> *DO NOT BE LAZY. We have plenty of time to do it right. No short cuts. Never make assumptions. Always dive deep and ensure you know the problem you're solving. Make use of search as needed. Measure 3x, cut once. No fallback. No stub (todo later) code. Just pure excellence, done the right way the entire time. Also recall Chesterton's fence; always understand current fully before changing it.*

---

## 0. CORRECTION & PHASE F — Reopening (2026-06-23)

### 0.0 Full-context slot correction (2026-08-08)

The `iter-F-kvcap` decision that divided model context by `max_slots` is
superseded. It conflated two independent limits:

1. **Logical context capacity** is the maximum prompt-plus-generation length
   one agent may address. Every slot gets the full configured model context.
2. **Physical KV residency** is the unified-memory cost of positions actually
   written across all slots. It is governed by one shared byte budget.

`--max-slots 4 --ctx 524288` therefore means four agent slots, each
logically capable of 524288 tokens. It never means four 131072-token slots.
The server does not promise that all four slots can simultaneously fill their
entire logical capacity on finite hardware. When aggregate physical KV demand
cannot fit, hf2q must queue, reuse/evict an idle slot, spill where the family
has a proven codec, or reject explicitly. It must not silently shorten any
slot.

This matches the useful separation in contemporary serving engines: model
context length, maximum running sequences, and KV byte capacity are distinct
configuration axes. The earlier comparison to the peer's non-unified
`n_ctx / n_seq_max` path was incomplete; the peer's unified KV mode gives
each sequence the full context, while vLLM likewise keeps `max_model_len`,
`max_num_seqs`, and KV-cache capacity separate.

#### M5 Max allocation spike

The smallest Metal spike on the target 128 GiB M5 Max established a practical
fixed-stride implementation that preserves the existing fused multi-slot
kernels:

| stage | logical buffer | physical footprint |
|---|---:|---:|
| before allocation | 0 | 4.0 MiB |
| uninitialized shared allocation | 8 GiB | 4.0 MiB |
| empty command-buffer commit, resource excluded from residency set | 8 GiB | 4.3 MiB |
| after touching 256 MiB of pages | 8 GiB | 260.3 MiB |

Registering the same virtual buffer with the Metal residency set was a
falsifier: the next empty command-buffer commit raised physical footprint to
8.0 GiB. Full-context KV arenas must therefore use mlx-native's explicit
overwrite allocation contract, skip eager zero-fill, and remain outside the
residency set. Recurrent state and scratch that may be read before a complete
write remain initialized and residency-managed. Code may never read or copy
an overwrite-backed tail beyond the family cache cursor; snapshots, growth,
and slot forks are therefore cursor-bounded.

Touched Metal pages do not immediately decommit while the resource remains
alive. Shared-budget accounting must therefore charge each slot's physical
high-water mark, not only its current token cursor. Resetting a conversation
reuses that slot's pages. Growth above its high-water consumes more of the
aggregate budget.

Admission uses a family-derived affine model: a fixed retained floor per
provisioned slot plus the bytes for the prompt and requested generation rows.
The worker passes the evaluated prompt bytes into the scheduler; cancellation
and error release never reconstruct nonlinear family storage by dividing an
aggregate estimate. Fixed floors cover initialized rings/recurrent state and
the transient old-plus-new recovery-anchor overlap. Sliding/window storage is
charged in that fixed floor; only context-growing rows contribute to the
per-token slope.

A slot admitted but released before prefill explicitly records zero new
physical growth. Its worst-case reservation is not evidence that pages were
written and must not become permanent phantom high-water. Operator load
telemetry likewise prints mixed-family budgets as shared bytes rather than a
single approximate token quotient; fixed floors and several full-context
slots make that quotient undefined.

The canonical launcher configurations resolve to:

| Family | Full logical context/slot | Linear bytes/token | Fixed floor/slot | Full context + 8,192-token reservation | np4 | np8 |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 Ara | 262,144 | 15,440 | 560 MiB | 4.434 GiB | 17.737 GiB | 35.474 GiB |
| Qwen 3.6 APEX, TQ | 262,144 | 10,400 | 256 MiB | 2.868 GiB | 11.474 GiB | 22.947 GiB |
| DeepSeek-V4 Flash | 524,288 | 6,880 | 48 MiB | 3.459 GiB | 13.835 GiB | 27.670 GiB |

These are KV/recurrent high-water bounds, not whole-process forecasts; model
weights and transient compute scratch are separate. Gemma and Qwen therefore
fit eight fully populated slots inside their canonical 48 GiB shared KV
budget. DeepSeek's 100 GiB weights make that aggregate unsafe on a 128 GiB
host, so its canonical 8 GiB shared budget preserves every slot's 524,288-token
logical address space while backpressuring aggregate physical growth.

#### Agent-slot lifetime

A physical slot is a retained agent cache, not disposable request scratch.
The worker keeps, per slot, the exact rendered token ledger, family KV cursors,
physical high-water, busy/idle state, and last-use order. Admission routes a
continuation to the idle slot with the longest exact token prefix. A new or
compacted conversation reuses an idle slot and invalidates its old ledger
before mutation. Completion makes the slot idle but does not destroy valid KV
state. This is required for OpenCode turns to avoid full-context re-prefill.

Family chat templates and tool encodings remain family-owned inputs to the
token ledger. A cache match is valid only after the request has been rendered
with the exact native Gemma 4, Qwen 3.6, or DeepSeek-V4 encoder and tokenized;
one family's template or cache state is never a fallback for another.

The real artifacts prove the binding rather than relying on a family-name
guess: Gemma 4 and Qwen 3.6 report `chat_template_source=GgufEmbedded` and pass
their template-marker/tool-response validators during load. DeepSeek reports
`NativeEncoding { name: "DEEPSEEK_V4_FLASH_0731" }`. Missing or incompatible
family templates fail closed; the fallback templates exist only for GGUFs
whose metadata genuinely omits a template and remain family-specific.

#### Three-family baseline evidence (M5 Max, 2026-08-08)

The checked-in `scripts/test_full_context_agent_slots.sh` runs four independent
OpenCode-shaped conversations concurrently. Each conversation proves a cold
required tool call, cached repeat, automatic tool selection, SSE tool-call
reconstruction, tool-result continuation, and a source-shaped argument. The
canonical launchers configure four slots by default without dividing context.
This table predates the Qwen watchdog correction in §7.QWEN. Gemma and
DeepSeek retain their family evidence; current Qwen release authority comes
from the clean-artifact gates in §7.QWEN rather than the older Qwen row.

| Family | Logical context per slot | Four-agent evidence |
|---|---:|---|
| Gemma 4 | 262,144 | 6,780/6,787 minimum prefix reuse; maximum cached TTFT 143.58 ms; the 24,200-token multi-slot suffix completed in 13.843 s (1,830.7 tok/s internal), versus 13.789 s / about 1,733 tok/s for the matched peer request shape. |
| Qwen 3.6 | 262,144 | 6,684/6,684 minimum prefix reuse on a fresh persistent-KV directory; four native ChatML tool/result conversations, SSE, and source arguments passed. |
| DeepSeek-V4 | 524,288 | Two powered gates passed: 6,677/6,685 minimum prefix reuse; maximum cached TTFT 268.68 ms; cached unary/SSE turns completed in 6-13 s and every tool-result turn completed within 20-32 s. Exact server-side cold-cohort makespans were 53.86 s and 52.32 s (53.09 s median), versus the then-observed approximately 54.1 s for the matched peer with four unified 131,072-token slots. The current source-bound peer rebaseline and release ceiling are recorded in ADR-042. The peer's 524,288-token unified allocation did not fit beside the 100 GiB artifact on this 128 GiB host; hf2q retained 524,288 logical tokens per slot under demand-grown physical admission. |

DeepSeek uses a bounded 64-token pure-decode quantum and resumable cold prefill
at the verifier's atomic cache-commit boundary. At most two active cold
prefills alternate complete matrix transactions through one scratch arena. A
2026-08-09 OpenCode trace falsified the original one-token-per-transaction
fairness rule: 6–7 second 2,048-token prefill transactions reduced the short
lane to 0.18–0.31 tok/s. The candidate mixed policy therefore caps prefill at
two 128-token windows only while a decoder is runnable and grants that decoder
up to an eight-token interactive quantum. Solo/parked-only prefill immediately
returns to 2,048-token transactions. If a decoder becomes terminal, completion
remains parked until the cohort finishes prefill. That preserves the cache
barrier without describing technically live starvation as interactive
responsiveness.
After the cold cohort drains, cache-bearing requests take precedence over
unrelated cold requests so a retained agent slot cannot be evicted between a
tool call and its result. Within every wave, each slot retains independent
cache, token ledger, sampler, grammar, and tool state. This is an explicit
scheduling policy, not a claim of fused DeepSeek verification.

The cross-family contract is the full logical context per slot, physical
high-water admission, retained-session affinity, and fair bounded decode—not
the DeepSeek cohort width itself. Gemma 4 retains its measured prefill policy.
Qwen 3.6 now uses the family-specific 2,048-token atomic prefill transaction
defined in §7.QWEN; the earlier generic 512-token statement is superseded. A cold-cohort
barrier may be enabled for either family only after a source-bound gate proves
the same cold-prefill cascade; copying DeepSeek's constant without that
evidence would delay first semantic output.

The slot-aware DeepSeek long-cache gate additionally forced the initial
131,072-token physical cache to grow to 262,144. A first spike selected a fresh
slot and correctly failed (`migrated_tokens=0`, complete replay), revealing
that affinity considered only the generated live ledger. The corrected
scheduler also considers the native recovery anchor. The final request
migrated 119,762 tokens, reused 119,692/119,778 (99.92%), evaluated an 86-token
suffix, and returned in 1.132 s. That final run occurred on battery power, so it
is accepted only as a correctness/cache-growth receipt; no throughput claim is
derived from its 119,700-token cold prefill. Performance claims use the matched
powered benchmark receipts above.

> This section supersedes the original status header and corrects §1.4 and §3.1.
> It was written after an empirical bench falsified the implicit "continuous
> batching works" claim. The diagnosis is triangulated from three independent
> sources: a `codex` read-only code-trace of the live serve path, an
> adversarially-verified deep-research pass on Apple-Silicon batching, and the
> on-hardware measurement below. Everything from §1 onward is the ORIGINAL ADR
> (design intent + the iteration arc) and is left intact for context — but where
> §1.4 / §3.1 conflict with §0, §0 wins.

### 0.1 The empirical finding

Bench 2026-06-23 — Gemma-4 Ara `Q5_K_M`, M5 Max, `serve --scheduler inflight-batched --max-slots 4`, 4 distinct 200-token decode prompts (cache-busted):

| | wall clock |
|---|---|
| 4 sequential | 6.9 s |
| 4 concurrent | **8.1 s** |
| **scaling** | **0.85× — a regression** |

Correct, distinct outputs from all 4 slots (so KV isolation works), but **zero throughput gain — concurrency is slightly slower than serial.** The peer serving the same model on an RTX 6000 Pro *does* speed up under concurrency, which is what prompted the investigation.

### 0.2 Root cause — KV coexistence was built; batched compute was not

The SlotAware path provides N coexisting KV regions, but every decode step still runs **N independent `batch=1` forward passes that time-slice one GPU**. There is no fused `batch=N` decode anywhere in the path. Code evidence (codex trace):

- **Worker never batches.** `worker_run` drains the queue one request at a time (`src/serve/api/engine.rs:5012`, recv loop at `:5105`), runs that request's whole generate loop, releases it. The `InflightBatchedScheduler` is constructed but its batched-step API (`src/serve/scheduler.rs:348` `SchedulerStep::Decode { handles }`, decode-handle gather at `:1266`) is **never called** — `.step()` has no callsite in `engine.rs`.
- **Decode kernel is hard `batch=1`.** `generate_gemma4_once_slot_aware` (`engine.rs:9158`) loops one slot, calling `forward_decode_slot_aware` once per token for a single `slot_id`; that slices the per-slot KV view and delegates to the scalar `forward_decode`. The projection dims are literally pinned to one row: `src/inference/models/gemma4/forward_gpu.rs:858` (`m: 1`), `:1754` (`n_tokens: 1`), `:1781` (`n_tokens: top_k`), `:1907` (`m: 1`).
- **"Multi-seq" KV ≠ batched forward.** The `[n_seqs, …]` cache lets slots coexist; each is immediately sliced back to a legacy `[nkv, cap, hd]` region and run `batch=1` (`src/serve/forward_prefill.rs:3718,3778,3846`). `forward_prefill_batched.rs` is the one real batched kernel and its own docs say the SlotAware path bypasses it.

**Therefore the §1.4 bullet "zero new Metal kernels needed" and the §3.1 claim "SeparateSlots reuses every existing kernel" are the defect.** They are correct for *functional* correctness and KV isolation, but they silently assumed reuse of `batch=1` kernels per-slot would yield throughput. It cannot: decode is memory-bandwidth-bound (you stream the whole model per token), so the only source of speedup is **amortizing the weight read across sequences in one fused pass** — which N per-slot passes never do. The 0.85× is the textbook signature of time-slicing (re-reading all weights N times + scheduling/contention overhead).

### 0.3 The silicon is NOT the limit (research, adversarially verified)

- Decode is memory-bandwidth-bound on Apple Silicon, same as NVIDIA — Apple's own ML Research confirms generation is "bounded by memory bandwidth, rather than compute." Roofline: decode arithmetic intensity ≈ 1 FLOP/byte ≪ M5's ~26 FLOP/byte crossover. (Apple ML Research "Exploring LLMs with MLX on M5"; vLLM "Anatomy of vLLM"; arXiv 2503.08311.)
- The M5 GPU **Neural Accelerators speed up prefill ~4× but decode only ~1.2×** (tracking the ~28 % bandwidth bump) — they only help decode *if arithmetic intensity is raised, i.e. via batching.* (Apple ML Research; Apple M5 spec — M5 Max ≈ **460 GB/s** unified memory bandwidth.)
- **Proof the upside is real on M-series:** `vllm-mlx` with true continuous batching scales Qwen3-0.6B **3.7×** (441 → 1642 tok/s) and Qwen3-8B **2.6×** at 16 concurrent on an M4 Max — via fused dynamic batching + unified-memory zero-copy, *not* PagedAttention. (arXiv 2601.19139v2; the README's "Paged KV cache" bullet is an overclaim the paper itself contradicts.)
- Out-of-the-box MLX has no batching scheduler; `mlx-lm` `batch_generate` only landed ~Sept 2025 (PR #443, v0.28.0). A custom engine must build the fused path itself.

Conclusion: the 0.85× is **(c) a missing true kernel-level batching implementation** — not an Apple-Silicon ceiling and not merely a framework quirk.

### 0.4 Corrected mental model (drives the fix)

Weight amortization — the entire source of the throughput win — happens in the **projection / MLP / MoE GEMMs, which read model weights.** Attention (`flash_attn_vec*`) reads the **KV cache, not weights**, so batching attention yields no weight amortization (only kernel-launch/occupancy gains). The fix must therefore prioritize a fused `batch=N` GEMM over a batched attention kernel.

### 0.5 Scope, targets & success bar (locked 2026-06-23)

**Goal:** one fused forward per decode step over all active slots, so model weights are read **once per step**, not once per slot.

**Must-have v1 targets — BOTH are MoE** (operator decision 2026-06-23): `qwen35moe` (Qwen3.6-35B-A3B) **and** `gemma4` (gemma-4-26B-A4B). There is no dense production target; "dense-first" below means *validate the loop on the dense sub-matmuls* (QKV/O-proj/router/lm_head), not ship a dense model. **MoE expert batching (F4) is on the critical path for both** — not a follow-up.

**Success bar:** *match or beat peer engines on the same hardware.* The DoD is a **comparative** benchmark on this M5 Max — aggregate tok/s at matched concurrency N vs. (a) the peer server (`-np N` continuous batching) and (b) `mlx-lm` / `vllm-mlx`. "As fast or faster than peers" replaces the old fixed "≥1.5× at N=4" bar (which becomes a *floor*, not the target). Same silicon → no excuse to be slower.

**Quant scope (mantra: no fallback).** The fused `batch=N` decode path must
cover every storage route that the locked mlx-native runtime admits for the
tensor role using it. mlx-native 0.11.2 includes Q2_K and Q3_K projection and
routed-expert matmul routes; the earlier statement that both ftypes had no
inference matmul is obsolete. End-to-end admission remains role-specific: for
example, the direct embedding-gather set is narrower, so a Q3_K embedding is
rejected even when Q3_K projections are executable. **There is no per-slot
"fallback" tier:** an artifact is servable only when every tensor role has a
complete route, and every admitted decode route must receive the fused path.
Converter support by itself still does not imply end-to-end inference support.

### 0.6 Repo boundary — target state + existing debt

**Target invariant.** All **kernel work lives in `mlx-native`**: every Metal shader (`src/shaders/*.metal`), its dispatch wrapper (`src/ops/*.rs`), and every kernel-selection / tiling / routing-threshold decision (`MM_ROUTING_THRESHOLD`, the mv↔mm and mv_id↔id_mm routing, head-dim kernel choice). **`hf2q` owns only quantization/conversion + inference orchestration**: per-arch forward logic, serve/scheduler/HTTP, and the *calls into* mlx-native ops (supplying `m`, `slot_id`, shapes, params). Test: *picks a kernel or a tiling/threshold → mlx-native; decides what to compute for a model/request → hf2q.*

**This is aspirational, not already true** (codex review §8). Existing hf2q code already makes kernel-routing decisions that violate the boundary and are **debt to pay down, not precedent to copy**:
- `hf2q/src/serve/forward_mlx_shared.rs:481,494` — reads `MM_ROUTING_THRESHOLD` and routes to an f16-shadow MM path *inside hf2q*.
- `hf2q/src/inference/models/qwen35/gpu_ffn.rs:599` — chooses GEMV vs matmul by `seq_len` *inside hf2q*.

Phase F rule: **put all NEW small-N routing in mlx-native**, and where F2/F3/F4 touch the above sites, migrate that decision down into mlx-native rather than extend it in hf2q. A batched-decode dispatch heuristic must NOT be added to `hf2q/.../forward_gpu.rs`.

### 0.7 Phase F — execution-ready task blocks

> Status legend per task: **Repo · Files · Change · ACs · Tests.** Sites verified by codex review 2026-06-23.

**F1 — Batched, scheduler-driven worker loop** · *hf2q*
- **Files:** `src/serve/api/engine.rs` (worker drain `:5012`/`:5105`), `src/serve/scheduler.rs` (`SchedulerStep::Decode{handles}` `:348`/`:1266`; `SchedulerStep::Mixed{prefill,decode_handles}` `:359`/`:1280`).
- **Change:** replace the one-request-at-a-time `rx.blocking_recv()` drain with an admit-while-decoding loop that calls `scheduler.step()` each tick, gathers all decoding slot handles, runs ONE batched forward (F2), and scatters results to per-slot streams. **Mixed-step design decision (codex §9):** when `step()` yields `Mixed{prefill, decode_handles}`, run the prefill pass and the decode batch as two distinct batched forwards within the tick (prefill first, then decode). This is a **complete, committed design — not a deferral**: prefill and decode have different shapes (prefill is already intra-request batched over `seq_len`; decode is batched over slots), and keeping them as separate passes is how the per-request prefill batching (`forward_prefill_batched.rs`) and the new per-slot decode batching compose cleanly. Ragged single-pass prefill+decode fusion (chunked-prefill style) is a *separate, orthogonal* throughput optimization with **no bearing on the decode-batching goal of this ADR**; it is not part of Phase F and is not a hidden TODO inside it.
- **ACs:** (1) N concurrent requests share one worker, one batched forward per step; (2) per-slot independent sampler/grammar/stop/logprob state preserved (codex §6 / risk 5); (3) slot finishing early (EOS/max_tokens) is evicted and its slot reused mid-batch without stalling peers; (4) `SerialFifo` path byte-identical (existing `engine_serial_fifo_byte_equivalent_to_pre_phase_c` still green).
- **Tests:** multi-slot stress (N=1,2,4) with divergent lengths + early-EOS eviction; mixed-step ordering test; N=1 byte-equivalence pin.

**F2 — Batched decode forward (orchestration)** · *hf2q*
- **Files:** `src/serve/forward_prefill.rs` (`forward_decode_slot_aware` `:3989`; per-slot KV slice-views `:3718,:3778,:3846`), `src/serve/forward_prefill_batched.rs` (`:198` — documents that the slot-aware path bypasses the batched-prefill kernel; the analogous batched-decode forward lands here/adjacent), `src/inference/models/gemma4/forward_gpu.rs` (hard-coded single-row sites `:827,:841,:858,:1754,:1781,:1891,:1907`), `src/inference/models/qwen35/forward_gpu.rs` (single-row decode buffers/logits `:263`).
- **Change:** build an `[N, hidden]` activation from the N active slots' current tokens; thread `m=N` / `n_tokens=N` through the **dense** projections (QKV, O-proj, router/gate, lm_head) and the MLP/expert calls. **Intra-layer flow (codex §10):** batched dense projections (F3) → **batched per-slot attention + KV update in one dispatch (F5)** → gather outputs back to `[N, hidden]` → batched O-proj/MLP (F3) → batched experts (F4). Logits return `[N, vocab]`; sample per slot. *Bring-up note (not a shipped path):* N separate `flash_attn_vec` dispatches may be used transiently during M1 to validate parity before F5 lands, but the DoD requires the single batched attention dispatch — no per-slot attention loop survives to ship.
- **ACs:** (1) batched decode output per slot is bit-equivalent to the current per-slot `batch=1` path (correctness before speed); (2) attention scatter/gather introduces no cross-slot leakage (raw KV byte-isolation pin); (3) all `m=1` sites above now carry `m=N`.
- **Tests:** same-prompt-in-slot-i equivalence vs serial; cross-slot isolation; per-arch (gemma4 + qwen35moe) decode parity.

**F3 — Weight-amortizing dense decode GEMM at small batch (m=2..8)** · *mlx-native* · **CORRECTED 2026-06-24 → SECONDARY, m≥8 only** (the §0.12 microbench falsified the "load-bearing / single most important" framing below — mv already partially amortizes via L2, so the batched forward M2.2 is the primary win; mm only beats mv at m≥8. Read §0.12 M2/F3 microbench. The text below is the original pre-measurement framing, kept for the record.)
- **Files:** `src/ops/quantized_matmul_ggml.rs` (routing `:294`/`:471`; mv dispatch `threadgroups.y=m` `:726`), shaders `src/shaders/quantized_matmul_ggml.metal` (mv reloads weight blocks per output row `:291,:341`), `src/shaders/quantized_matmul_mm.metal` (stages weight/input tiles in threadgroup memory `:6,:409`), `dense_mm_*.metal` for the F16-shadow path.
- **Confirmed (codex §1):** the mv kernel runs one independent row per slot and **reloads weights per row** → `m=N` alone still routes to mv and does NOT amortize. Fix = either (a) condition `MM_ROUTING_THRESHOLD` so decode-batch m (2..8) routes to the **mm** tile-staged kernel, or (b) add a dedicated fused small-m decode GEMM tuned for `m∈[2,8]`, large K/N. Decide (a) vs (b) by microbench (risk 1/2). **All routing stays in mlx-native** (§0.6).
- **ACs:** (1) at m=4, weights are read once per step (verify via GPU counters / occupancy, not just wall-clock — codex §11); (2) numerically identical to mv within tolerance; (3) **all eight inference-supported ftypes** (§0.5) carry the fused path — no surviving per-slot mv tier for any of them.
- **Tests:** mv-vs-fused numerical parity per ftype; microbench asserting fused path engaged at m=2/4/8 (route instrumentation, not wall-clock); SerialFifo m=1 unchanged.

**F4 — Expert-grouped batched MoE decode** · *mlx-native* · **critical path (both models)**
- **Files:** `src/ops/quantized_matmul_id_ggml.rs` (routed op **defaults to mv unless `n_tokens > 32`** `:292`/`:452`), grouping kernels `src/shaders/quantized_matmul_id_mm.metal` (`:7,:393,:574` — groups routed rows by expert, stages expert-weight tiles), `src/shaders/moe_mm_id_map0.metal` (the token→expert map). **Primary building blocks are `quantized_matmul_id_mm` + `moe_mm_id_map0` — NOT `moe_dispatch`** (codex §4: that's the older f32 path + elementwise helpers).
- **Change (codex §3):** at N=4 decode with top_k=8 the routed op sees ≤32 rows and still picks `mv_id`. Add a **small-N MoE routing path** that permutes the N×top_k routed tokens by expert (`moe_mm_id_map0`), runs the grouped `id_mm` so each active expert's weights are read once, then scatters back. This is a genuine new small-decode MoE path, **bigger than "assemble existing kernels"** — budget accordingly.
- **ACs:** (1) for both `gemma4` (128 experts/8 active) and `qwen35moe` (A3B routing), each active expert's weight is read once per step, not per token; (2) numerically identical to the mv_id path; (3) measured net win at N=4 despite grouping overhead (risk 3 — if grouping doesn't pay until N≥8, document and gate).
- **Tests:** id_mm-vs-mv_id parity per model; grouping-engaged instrumentation at N=2/4/8; expert-fan-out stress (all-same-expert and all-different-expert).

**F5 — Batched/varlen decode attention** · *mlx-native* · **committed (completes the batched forward)**
- **Files:** `src/ops/flash_attn_vec*.rs` (`flash_attn_vec` single-slot, no batch dim `:167`), `src/shaders/flash_attn_vec_*.metal`.
- **Change:** a variant processing N independent `(q_i, KV_i)` pairs in one dispatch (grid.z=N, each reading its own slot KV region + `kv_seq_len`). Its win is launch-overhead/occupancy, **not** weight amortization (attention reads KV, not weights). It is nonetheless **in scope, not optional**: shipping N per-slot attention dispatches would leave a per-slot loop inside the otherwise-batched forward — exactly the kind of half-done path the mantra rejects. The batched forward (F2) is not complete until attention is one dispatch over N slots.
- **ACs:** (1) numerically identical to N separate `flash_attn_vec` calls (incl. sliding-window + TQ/HB KV variants the production models use); (2) no per-slot attention dispatch remains in the shipped decode path; (3) net launch-overhead reduction measured. **Tests:** parity vs per-slot across KV regimes; cross-slot isolation; occupancy delta.

**F6 — Peer-comparative throughput benchmark** · *hf2q*
- **Files:** `tests/continuous_batching_throughput.rs` (+ a peer-comparison harness/script).
- **Change:** drive the real fused path and report aggregate tok/s at N=1,2,4,8 for **both** models, **side-by-side with the peer server (`-np N`) and `mlx-lm`/`vllm-mlx`** on this M5 Max. **Must assert the fused MM / id_mm path was actually exercised** (route instrumentation), not merely wall-clock a still-mv path (codex §11).
- **ACs / DoD gate:** (1) fused path proven engaged; (2) aggregate tok/s **≥ the fastest peer** at N=2 and N=4 on both models (success bar §0.5); (3) hard floor: ≥1.5× vs our own N=1 serial; (4) N=1 no-regression vs current serial (latency + memory). **Tests:** the benchmark itself + a CI smoke asserting fused-path engagement.

### 0.8 Sequencing & milestones

1. **M1 (loop):** F1 + F2 wired end-to-end. A transient per-slot attention dispatch is permitted *only* as a parity scaffold during bring-up (removed by M4); no per-slot kernel ships. Gate: batched decode bit-parity vs serial on both models; N=1 byte-equivalent.
2. **M2 (dense win):** F3 for **all eight inference-supported ftypes**. Gate: F6 shows weight-read amortization on the dense projections (QKV/O-proj/router/lm_head), fused path instrumented per ftype.
3. **M3 (MoE win):** F4 on both `gemma4` and `qwen35moe`. Gate: F6 shows full end-to-end speedup on both models, peer-comparative.
4. **M4 (batched attention):** F5 — replace the M1 per-slot attention scaffold with the single batched dispatch; no per-slot loop remains anywhere in the decode path. Gate: parity across KV regimes + occupancy gain.
5. **M5 (cutover):** flip default per §0.9 once M3+M4 clear the success bar AND N=1 no-regression holds.

Expected outcome: **sub-linear but real and peer-competitive.** Do not promise 4× at N=4 — bandwidth (M5 Max ≈460 GB/s) and MoE routing cap it. `vllm-mlx` got 2.6–3.7× at N=16 on M4 Max; a realistic N=4 envelope here is ~1.5–2.2×, and the bar is *beating the peer number on this box*, whatever it is.

### 0.9 Default-on decision (answering "any reason not to default on?")

**What peers do:** vLLM runs continuous batching **always-on** (no serial mode). The peer server enables continuous batching whenever `-np > 1`. Default-on is the industry norm.

**The only real tradeoffs of defaulting `inflight-batched` on:**
1. **N=1 (single-user) latency/throughput** must not regress. If the batched path adds per-step overhead at batch=1, every solo user pays. **Mitigation:** the batch=1 case must run the *same* code path/speed as `SerialFifo` (ADR §3.6 byte-equivalence already mandates this) — make N=1 a true no-op of the batching machinery.
2. **Idle memory.** Pre-reserving max_slots × per-slot KV uses memory even when idle. **Mitigation:** lazy per-slot KV allocation — allocate a slot's KV only on admission, free on completion (§3.5 already divides the budget; make it lazy).
3. **Latency-vs-throughput under load:** batching trades a little per-request latency for aggregate throughput. For a server this is the desired trade; for a strictly single-user desktop it's neutral if (1) holds.

**Recommendation:** **yes, default-on is the goal** — there is no reason not to, *provided* F6 proves (a) peer-competitive aggregate throughput at N>1 and (b) **N=1 no-regression on latency and memory.** Until both hold, keep it opt-in. This makes the Phase E1 cutover's DoD concrete: M3 success bar + N=1 no-regression. (Supersedes §3.7's "reopen-trigger memo" gate: the gate is now an empirical no-regression bar, not a customer memo.)

### 0.10 Risks / open unknowns

1. **mv-vs-fused at small m (F3):** confirmed mv reloads weights per row, but the *right* fix (lower threshold → mm vs. a bespoke small-m kernel) is unproven — microbench m=2/4/8 before committing.
2. **Small-m GEMM efficiency:** existing mm tiles are tuned for prefill (m≫8); at m=4 with large K/N they may underperform — decode-shaped tiling is unvalidated on M-series.
3. **MoE grouping cost (F4):** with 8 active experts × 4 slots → up to 32 expert groups across 128/256 experts, grouping may be sparse and not pay until N≥8. Measure; gate.
4. **Per-slot divergence:** ragged seq_len, staggered EOS, per-slot stop-strings — the batched loop must evict/refill without stalling (F1 AC3).
5. **Sampler/grammar/tool-call state** per-slot through one batched step (F1 AC2).
6. **Existing boundary debt** (§0.6) may force touching `forward_mlx_shared.rs` / `gpu_ffn.rs`; migrate the decision to mlx-native rather than extend it.

### 0.11 References (§0)

- Apple ML Research — "Exploring LLMs with MLX on M5": https://machinelearning.apple.com/research/exploring-llms-mlx-m5
- vLLM — "Anatomy of vLLM" (continuous batching = one fused super-sequence pass): https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html
- `vllm-mlx` continuous batching on Apple Silicon (2.6–3.7×): https://arxiv.org/html/2601.19139v2
- Roofline / arithmetic intensity for LLM decode: https://arxiv.org/html/2503.08311v2
- Anyscale — continuous batching throughput: https://www.anyscale.com/blog/continuous-batching-llm-inference

### 0.12 Execution log (Phase F build — started 2026-06-23)

Methodical build per the mantra: each milestone states a **testable hypothesis** before code changes, implements, then proves it (real validation, not just green tests). Codex reviews at each milestone close; ADR updated + code committed/pushed as we go.

**M1 STEP 1 (F1 worker loop) + STEP 1b (B2 stateless-forward fix) — ✅ DONE + PROVEN + CODEX-REVIEWED 2026-06-24.** Codex milestone review verdict: SHIP WITH FIXES — it found 2 real bugs the tests missed (both fixed): (1) HIGH — the non-default 4-bit slot-aware decode capped `write_pos` (must stay logical `seq_pos` for the sliding-window `% capacity`); (2) MED/HIGH — qwen35 slot-aware prompt-cache hit's `restore_partial` wrote broad non-slot-isolated state (would corrupt peers) → disabled under slot-aware (fresh prefill; per-slot prompt caching is M5). Codex confirmed no gemma4-hybrid leak remains + SerialFifo untouched. Gate re-verified green after the fixes. gemma4 continuous-batching is now **correct at concurrency** — the foundation the 0.85×-era code never had (it would corrupt under N>1). Proof: 7 guardrail tests GREEN on real gemma4 Q5_K_M (lead-re-verified on the standardized code) — N=4 per-slot parity + deterministic `interleave_two_slots` (was RED) + golden byte-identical + N=1==serial-ref + offset-isolation + SerialFifo byte-equiv pin; PLUS live `serve.sh` (4 concurrent distinct prompts → 4 correct distinct coherent outputs, shallow + deep decode); PLUS zero new regressions (the 38 pre-existing mlx-native GPU-kernel/spec-decode failures are unrelated + on clean HEAD; the 1 ADR-status test was updated to assert REOPENED). The B2 fix = per-slot KV cursor re-derived from the `seq_pos` arg per tick (`set_per_slot_kv_cursor`/`restore` helpers, all 4 regime branches) + LCP write-back closed on the slot-aware path; SerialFifo arm byte-untouched. **No speedup yet** (still per-slot sequential decode + per-slot attention — speedup is M2/F3). **Cutover precision note (resolved):** SerialFifo already runs the SAME TQ-8 V regime as inflight-batched (legacy `forward_decode` reads `cb_bits=8` → hybrid F16-K+TQ-HB-V), so the M5 cutover is a **no-op for KV precision**; the only cutover-time output delta is the benign batched-vs-non-batched prefill variance (matches exactly at `HF2Q_SERVE_BATCHED_PREFILL=0`).

**qwen35moe cross-slot proof — PROVEN EMPIRICALLY (M-QWEN, 2026-07-01), and the "correct-by-construction" claim below was WRONG in four distinct ways the proof surfaced (kata: hypothesis → discriminators → codex-reviewed fix → gates green).** Model staged: `/opt/hf2q/models/qwen3.6/APEX-Q5_K_M.gguf` (user's conversion; canonical tokenizer.json beside it; `integration_qwen35moe.rs` fixture path updated; smoke GREEN). New gates: `slot_aware_qwen35_n8_per_slot_parity_vs_serial` (mirror of the gemma4 N=8 gate — 8 distinct greedy prompts concurrent through `SlotAware{max_slots:8}`, each byte-identical to its serial slot-aware ref, + same-prompt SlotId(0)-vs-SlotId(7) serial pin; env `HF2Q_BYTE_EQUIV_E2E=1` + `HF2Q_QWEN35_E2E_GGUF`) **GREEN**; discriminator pins `qwen35_serial_capacity_invariance_pin` (cap-32768 vs cap-262144 byte-equal) + `qwen35_slot_aware_engine_n1_parity` (hoisted `prefill_seed`+`decode_tick` mirror faithful solo) **GREEN**; parity-semantics unit test `la_ping_pong_per_slot_parity_semantics_2026_07_01` **GREEN**. The four findings (all fixed, codex APPROVE-WITH-CHANGES ×2):
1. **qwen35 was BROKEN at HEAD vs mlx-native 0.9.4** — four sites hand-built the Gated-DeltaNet params buffer at the pre-ADR-033-§Pi-iter-25 8-u32 layout (`gpu_delta_net.rs` ×3 + `dn_prefill_arena.rs`); the kernels validate ≥9 u32 (index 8 = `q_scale_bits`) → every qwen35 forward errored. Fixed: 9 u32 with `s[8]=0` (kernel computes `q_scale = params[8]==0 ? 1.0 : …`; production paths still pre-scale q — legacy semantics exact).
2. **slot>0 with TQ-active KV fails CLOSED** (typed Phase B4a-cont deferral, §6.1.5/§6.1.6, dossier R5) and `HF2Q_TQ_KV` defaults ON ⇒ STOCK qwen35 SlotAware N>1 rejects every slot>0 request. The supported multi-slot configuration is `HF2Q_TQ_KV=0` (F32 full-attn KV), which the gate pins. The B4a-TQ slot-aware kernel arc remains the tracked deferral (synergy: same batched-TQ-SDPA-with-per-slot-offsets kernel family as M-SPEED-LC).
3. **qwen35 provisioning lacked the `iter-F-kvcap` per-slot split** (that fix was gemma4-only): `provision_multi_seq_kv_for_slot_aware` sized every slot to FULL `max_position_embeddings` → n_seqs=8 × F32 ≈ 86 GB eager alloc (10 full-attn layers × nkv=2 × 262144 × hd=256 × 4 B × K+V × 8) — measured as an hour-long provisioning hang. Fixed: `max_seq_len = max_position_embeddings / max_slots` (the user-authorized "each instance gets max/n" convention; max_slots=1 identity). Capacity-invariance pin proves the split changes no outputs.
4. **THE DEEP ONE — DeltaNet ping-pong state corruption at N≥2 concurrent:** `LinearAttnStateSlot` conv/recurrent ping-pong buffers hold ALL `n_seqs` slots' state, but the post-tick swap was a whole-buffer `std::mem::swap` — one slot's tick flipped read/write roles under every OTHER active slot, whose next tick then read stale state. Invisible at N=1 (capacity + N=1-engine pins byte-exact); degenerate output at N=8. Discriminator-pinned, codex-reviewed fix: **per-slot ping-pong parity** (`pp_flipped: Vec<bool>` + `conv_bufs_for_slot`/`recurrent_bufs_for_slot`/`swap_for_slot`; parity-aware `rollback_la_to`; parity-canonical `snapshot()` with parity reset on `restore_from`/`restore_partial`/resets; `fork_seq` carries parity). N=8 gate went red → GREEN on this fix alone.
The original text below is preserved for provenance; its "correct-by-construction" conclusion is exactly what the empirical bar existed to test — and it failed until fixed. *(Was: OPEN — qwen35moe shares the F1 worker loop, stateless forward, cursor in `current_len[slot]` ⇒ correct-by-construction but UNPROVEN; no qwen35 GGUF staged; must be proven before M5 / the "both models work" bar.)*

**F2 (batched `[N,hidden]` forward) — RE-SCOPED INTO M2 (2026-06-24).** A first F2 attempt built only the batched *seam* (gather → one `forward_decode_batched_slot_aware` call → scatter) with the call body still N sequential per-slot forwards — and it shipped broken (regressed `engine_serial_fifo_byte_equivalent_to_pre_phase_c` + failed its own batched-vs-sequential equivalence test; reported green but independent re-run found 2 RED → reverted to `bb74edbd`, SerialFifo green again; broken diff preserved for reference). Decision: **do NOT land a separate seam-only F2.** The `[N,hidden]` batched forward delivers value ONLY with the weight-amortizing GEMM (F3) — doing it over the existing mv GEMM gives zero speedup and would be re-integrated at M2 anyway. So the batched-decode forward (hf2q: `[N,hidden]` + worker-loop seam) is folded into **M2 together with F3** (the mlx-native amortizing GEMM) — that's the first milestone that actually moves throughput. Verification-discipline note: this is the **2nd false-green report this session** caught by independent lead re-verification (the 1st was the `clear_gemma4_self_mounts` removal). The "proven, not reported-green" bar is load-bearing.

**M2 / F3 microbench (2026-06-24) — DATA CORRECTS THE PLAN's F3 priority.** Tested H-F3 with a real mv-vs-mm decode microbench on gemma4 Q6_K shapes (`/opt/mlx-native/benches/bench_f3_decode_mv_vs_mm.rs`, M5 Max). Per-token µs (batched, sync-amortized):
| shape | m=1 | m=2 | m=4 | m=8 |
|---|---|---|---|---|
| Q_proj mv | 22.9 | 13.2 | **11.6** | 10.8 |
| Q_proj mm | 62.0 | 30.8 | 15.5 | **7.7** |
| lmhead mv (per-tok) | 1034 | 669 | **641** | 638 |
| lmhead mm (per-tok) | 3516 | 1761 | 883 | **442** |
**Findings (both falsify the §0.5 F3 assumption):** (1) the **mv kernel DOES partially amortize via L2 cache-sharing across the m threadgroups** — batching to m=4 with the *existing* mv kernel already yields **~2× per-token throughput** for Q_proj (22.9→11.6) and ~1.6× for the L2-overflowing lmhead. So §0.5's "the mv path gives NO amortization → F3 is the single most important change" is **WRONG (measured).** (2) The **mm kernel has high fixed overhead (~62µs)** — it is SLOWER than mv at m=2,4 and only wins at **m≥8** (Q_proj 1.39×, lmhead 1.44× at m=8). **Revised M2 priority:** the `[N,hidden]` **batched forward (M2.2) is the PRIMARY throughput lever** (~1.6–2× at m=4, the `max_slots=4` default — **zero kernel change needed**). **F3 (route decode-batch to mm) is SECONDARY — only at m≥8** (so it matters for `max_slots≥8`, not the default 4). Free micro-win available: the threshold is `m > 8`, but mm beats mv AT m=8 (62 vs 86µs) → change to `m >= 8` for decode. **This redirects M2: build the batched forward first (the real win); defer/scope F3 to large-batch.**

**M2 MoE microbench (2026-06-24) — completes the throughput picture.** Ran `bench_decode_moe_id_shapes` (existing): gemma4 MoE = 60 `_id` calls/token, **1.76 ms/token**, 732 GB/s aggregate (near M5 Max peak — weight-bound + efficient); MoE-only ceiling ~569 tok/s. `g4_gate_up` reads top_k=8 experts × ~3.25 MB at n_tokens=1. **Key:** the MoE is sparse `mv_id` (token → top_k of 128 experts), so its batch-amortization depends ENTIRELY on cross-slot expert OVERLAP — same experts → ~Nx (read once), distinct → ~1x (re-read). Typical decode (distinct prompts) → partial. So **M2.2 batching the MoE via `mv_id` (n_tokens=N) gives UNCERTAIN MoE amortization; M3's expert-grouped `id_mm` (group tokens by expert) is what GUARANTEES it.** **Data-grounded M2/M3 plan:** M2.2 batched `[N,hidden]` forward (dense projections+lmhead amortize ~1.6–2× at m=4 measured; MoE partial) ⇒ **end-to-end ~1.3–2× at max_slots=4, the primary lever**; M3 grouped MoE ⇒ guarantees the dominant MoE part amortizes; F3 dense mm-routing ⇒ m≥8 only. **Next implementation: M2.2 (the batched forward), the data-proven primary throughput lever — hf2q-only, no kernel change.**

**M2.2 design + hypothesis (2026-06-24) — the batched `[N,hidden]` decode forward.** Scope (a NEW additive `forward_decode_batched`, production hybrid-TQ path; the existing scalar `forward_decode` stays for SerialFifo/single-slot to isolate regression risk): `[N,hidden]` activation buffers; embed-gather N tokens → `[N,hidden]`; per-layer (`encode_one_layer`-batched + `gpu_full_attn`/`gpu_ffn`-batched): input-norm `[N]`, QKV proj **m=N**, RoPE over N per-slot positions, **per-slot attention = N `flash_attn_vec` dispatches** (each: 1 query token vs its slot's KV) gathered to `[N,hidden]`, O-proj **m=N**, post-norm, MoE **n_tokens=N** (`mv_id`), residuals; final-norm `[N]` + lm_head **m=N** → `[N,vocab]`; sample per slot. **Hypothesis H-M2.2 (testable):** the `[N,hidden]` batched forward produces per-slot output **bit-identical** to N sequential `forward_decode` calls, AND benchmarks **~1.3–2× faster per token at N=4** on the real gemma4 model (per the F3+MoE microbenches). **Falsifier:** any per-slot divergence (parity test) OR no measured speedup at N=4. **Atomic** — the forward is sequential so all activations must be `[N,hidden]` together (no partial-batch increment). Large, delicate, byte-equiv-critical; driven directly with tight per-stage verification (the f2-worker's seam-only attempt regressed SerialFifo + its own equivalence test). This is the next implementation.

**M2.2 architecture finding + sliced build (2026-06-24) — supersedes the "atomic" framing above.** Read-through of `forward_prefill` + `encode_one_layer` established two facts that reshape the build: **(1)** *no `m>1` matmul exists anywhere in hf2q* — `dispatch_qmatmul` takes `m: u32` and the `_id` MoE kernel takes `n_tokens`, but **every** callsite (prefill AND decode) passes `1`/`n_tokens:1`; prefill is a per-token `tok_i` loop, not a `[T,hidden]` batched pass. So the kernels support batching (F3 bench proved m=1..8) but nothing uses it — M2.2 is greenfield, no template. **(2)** `encode_one_layer` is **2,476 lines** (gpu_full_attn.rs:46–2522, multi-regime + dump/debug branches) and `forward_decode` is **950** (forward_gpu.rs:310–1258); forking either into an `[N,hidden]` twin = ~3,500 lines of duplicated drift-prone monolith — a mantra violation (and breaks the <500-line rule). **Corrected approach:** the forward is NOT all-or-nothing — it slices at buffer boundaries. Build a NEW, clean, production-regime-only (hybrid-TQ ≥5-bit, no dump branches) batched path in **independently-verifiable slices**, each proven bit-identical to N sequential scalar decodes by a parity test *re-run by me* before it lands (never trust reported-green — that caught 2 false-greens in M1). Slice order by isolation×value: **(S1)** batched `lm_head`+final-norm — split `forward_decode` into `…_body` (returns final `[1,hidden]`) + a batched head over gathered `[N,hidden]`; isolated from the layer loop, fully parity-checkable, the single largest matmul (gemma4 lm_head = Q6_K [2816,262144] = 605 MB/read → ~(N−1)/N saved/step at N=4 ≈ 10–15% throughput, on its own). **(S2)** batched MoE `n_tokens=N` (= M3 expert-grouping; the dominant 1.76 ms/token). **(S3)** batched dense projections (QKV/O m=N) + per-slot attention (N `flash_attn_vec` dispatches). **(S4)** cutover + peer benchmark (= M5). Each slice commits independently with its parity proof; throughput accrues slice-by-slice. Multi-session build, de-risked and underway. **Now building S1.**

**S1 foundational proof (2026-06-24) — H-S1-rowparity HOLDS (mlx-native `bench_lmhead_batch_row_parity`, commit 272b2a3).** Before touching any production decode code, proved the kernel property S1 depends on: for the gemma4 lm_head shape (Q6_K, k=2816), `quantized_matmul_ggml` output **row r is BIT-IDENTICAL** (raw-u32-bits compared) whether computed as a standalone `m=1` call or as part of a fused `m=N` call, for N∈{2,4,8} (PASS 2/2, 4/4, 8/8). So the `mv` kernel computes each output row independently of batch size — **batched `lm_head(m=N)` can be bit-identical to N sequential m=1 decodes ⇒ S1 is sound.** Generalizes: QKV/O dense projections share the same kernel, so S3's dense-projection batching is likewise per-row bit-identical (de-risks S1+S3 dense parts; only attention + MoE-routing parity remain open). **S1 wiring (next):** the lm_head GPU work lives inside the same borrow-managed IIFE/session as the layer-loop body (forward_gpu.rs:786–947, `gpu.split()` + worker-registry restore), so the batched head runs as its OWN session after the body: (a) a body-capture decode variant returning the final `[1,hidden]` (read `self.activations.hidden` before final-norm at :791); (b) `lm_head_batched(rows:[N,hidden])` = own session: batched final-norm (rows=N) → `dispatch_qmatmul(m=N)` Q6_K → softcap → per-row shared finalize (extract argmax+Q6_K-rerank from :890–1234 so scalar+batched share it ⇒ parity by construction); (c) worker gathers N bodies → 1 batched head → scatter; (d) parity test: batched-head tokens == N scalar `forward_decode` tokens, re-run by me.

**S1 build status (2026-06-24) — S1a + S1b + S1c-1 SHIPPED & VERIFIED, S1c-2 next.**
- **S1a SHIPPED** (`209829d5`): `lm_head_batched` (gemma4/batched_head.rs) — own GPU session, batched final-norm (rows=N) → `dispatch_qmatmul(m=N)` Q6_K → softcap → `[N,vocab]`. Compiles clean; per-row bit-identity by composition of row-independent ops (proven kernel-level). *Also fixed a latent `.gitignore` footgun* (`38c84374`): a bare `models` pattern was silently ignoring new `src/inference/models/` source files.
- **S1b SHIPPED & VERIFIED byte-equivalent** (`598cc566`): extracted `finalize_token_from_logits` (the CPU argmax→threshold-scan→exact-F32 `hidden·embed` rerank) shared by scalar `forward_decode` and the batched head ⇒ parity by construction. `forward_decode_slot_aware` delegates to `forward_decode`, so the slot path shares it too (no other rerank copy). **Proven:** golden `[2,4,6,8]` bit-identical before/after; `slot_aware_serial_golden_output_pin` + `engine_serial_fifo_byte_equivalent_to_pre_phase_c` both PASS (real gemma4 GGUF, gated suite, re-run by me).
- **S1c-1 SHIPPED & VERIFIED byte-equivalent** (`b7ddce59`): `forward_decode_capture_hidden` via `forward_decode_impl(capture_hidden)` — runs the body, finishes the body session leaving final hidden in `self.activations.hidden`, returns before the per-slot head. `capture_hidden=false` (historical full path) **proven unchanged**: golden `[2,4,6,8]` bit-identical, golden pin PASS after the split.
- **S1c-2 NEXT — the worker two-pass wire** (`decode_batch_gemma4` engine.rs:6192 + `decode_tick` :5391). Precise plan: **(i)** extend `lm_head_batched` to also return, per row, the post-final-norm `normed[N,hidden]` (the rerank operand) **and** a per-row GPU argmax `top1_idx[N]`/`top1_val[N]` (same `dispatch_argmax_f32` kernel as scalar ⇒ identical rerank seeds). **(ii)** split `decode_tick` → `…_capture` (calls `forward_decode_capture_hidden`, returns the hidden row) + `…_finalize(logits_row, normed_row, top1_idx, top1_val)` (the existing sample/grammar/stop/accumulate; **greedy** path → `finalize_token_from_logits`, **sampler** path → `logits_row` instead of `logits_view()`). **(iii)** `decode_batch_gemma4`: pass-1 capture every handle's body (read each slot's hidden immediately — `self.activations` is shared, so read before the next capture overwrites it) → 1× `lm_head_batched` → pass-2 finalize each slot. **Gate (S1d):** `slot_aware_n4_per_slot_parity_vs_serial` + golden pin + serial_fifo all green (heavy gated run, re-run by me), then live `serve.sh` 4-concurrent + per-step lm_head saving measured. This is the f2-worker's failure point — driven directly with the parity gate, no reported-green trust.

**S1 COMPLETE (2026-06-24) — batched lm_head SHIPPED, proven correct + amortizing.** S1c-2 landed (`2f6b8d2b`): `decode_batch_gemma4` is now a two-pass tick — pass-1 `decode_tick_capture` (body-only via `forward_decode_slot_aware_capture_hidden`) gathers N hidden rows → ONE `lm_head_batched(m=N)` → pass-2 `decode_tick_finalize` + shared `finalize_token_from_logits` per slot. `lm_head_batched` returns `{logits, normed}`; greedy seed via CPU argmax (gpu_top1 irrelevant to the rerank, top1_val == CPU max ⇒ bit-identical, so no per-row GPU argmax needed — simpler than the S1c-2 plan above). **(a) CORRECTNESS — PROVEN** on real gemma4 (HF2Q_BYTE_EQUIV_E2E, **70 passed / 0 failed, 163 s**, re-run by me): `slot_aware_n4_per_slot_parity_vs_serial`, `slot_aware_n1_byte_equivalent_to_serial`, `slot_aware_interleave_two_slots_vs_atomic`, `slot_aware_staggered_eviction_no_peer_perturbation`, `slot_aware_serial_golden_output_pin`, `engine_serial_fifo_byte_equivalent` — EVERY concurrent-batching scenario (N=1/2/4 + staggered eviction) bit-identical to the serial reference; legacy path unregressed. Also implicitly proves batched `rms_norm` is per-row identical (parity would fail otherwise). **(b) AMORTIZATION — MEASURED** (mlx `bench_f3_decode_mv_vs_mm`, real Q6_K lm_head n=262144): batched `mv(m=4)` = **2565 µs** vs serial `4×mv(m=1)` = 4139 µs ⇒ **1574 µs (38 %) saved per decode tick at N=4** (lm_head is bandwidth-bound: 1034 µs ≈ 605 MB ÷ 586 GB/s). `dispatch_qmatmul` routes m=4→mv (2565 µs < mm 3520 µs); mm wins only at m≥8 (F3 secondary finding). **Honest scope:** S1 amortizes the HEAD only; the N decode BODIES still run serially per tick, so the end-to-end continuous-batching speedup is bounded by S1's head saving until S2 (MoE `n_tokens=N`, the dominant 1.76 ms/token) and S3 (dense projections m=N + per-slot attention) batch the bodies. S1 is the proven foundation + first measured win. **Slices S1a–S1c all SHIPPED & VERIFIED; S2 (batched MoE) is next.**

**S2/S3 design + premise PROVEN (2026-06-24) — the `[N,hidden]` batched decode BODY.** S2 (MoE `n_tokens=N`) and S3 (dense projections m=N + per-slot attention) are COUPLED: the MoE sits mid-layer after per-slot attention, so batching it requires the N slots' MoE inputs gathered — i.e. running the whole layer in `[N,hidden]`. So the next build is **`forward_decode_body_batched`**: a clean production-path (hybrid-TQ) `[N,hidden]` layer loop that **replaces pass-1's N `decode_tick_capture` calls with ONE batched body** in `decode_batch_gemma4`, then feeds the existing (proven) batched head + `decode_tick_finalize`. Per layer: input-norm `[N]` → QKV proj **m=N** → RoPE over N per-slot positions → **attention = N `flash_attn_vec` dispatches** (each slot's query vs its own multi-seq KV region; inherently independent, nothing to batch) → O-proj **m=N** → post-attn-norm `[N]` → router `[N]` + top_k routing per token → MoE **`n_tokens=N`** (gate_up_id → swiglu → down_id) → residual `[N]`; needs `[N,hidden]` activation buffers (extend `MlxActivationBuffers` or a batched-decode variant). **Premise — now FULLY PROVEN at the kernel level (mantra: hypothesis-before-restructure):** dense projections per-row bit-identical = **H-S1-rowparity** (mlx `272b2a3`); MoE `_id` per-token bit-identical across n_tokens = **H-S2-tokenparity** (mlx `32b5045`, PASS n_tokens={2,4,8} on the gemma4 gate_up Q6_K shape); `rms_norm` per-row identical = implicit (slot_aware_n4 passes); attention = N independent per-slot dispatches (no batching). So the `[N,hidden]` body CAN be bit-identical to N serial bodies. **Hypothesis H-S2/S3 (testable):** `forward_decode_body_batched` produces per-slot final hidden bit-identical to N sequential `decode_tick_capture` calls (⇒ `slot_aware_n4` stays green), AND nets a per-tick speedup (MoE `n_tokens=N` amortizes by cross-slot expert overlap; dense m=N ~1.6× measured). **Gate:** the existing `slot_aware_n4_per_slot_parity_vs_serial` + full byte-equiv suite (already the binding gate — it validates the whole decode tick) + per-tick timing. **Scope reality:** this is the 2476-line `encode_one_layer` → clean `[N,hidden]` production-path restructure (NOT a fork) — the single largest engineering piece of M2.2, and a multi-session build. Premise proven + designed; build is the next milestone, gated by `slot_aware_n4` exactly as S1 was.

**Build spec (2026-06-24) — the exact production op sequence for `encode_one_layer_batched`** (mapped from the scalar `encode_one_layer`, hybrid-TQ branch, dump/debug branches excluded; ~230 real GPU ops across the 2477 lines, most inflated by sliding/global × KV-regime branching — the ONE production branch is ~40 ops/layer): input-norm `session.rms_norm`(rows=N) → QKV 3× `dispatch_qmatmul`(m=N) → Q/K `dispatch_fused_head_norm_rope_f32`(per-token positions) → V-norm `dispatch_rms_norm_unit_perhead` → **per-slot** `dispatch_hadamard_quantize_kv_hb`(token i's K/V → `multi_seq_kv[slot_i]` region) → **per-slot** `flash_attn_vec_tq_hb(q_i, k_packed_i, k_norms_i, v_packed_i, v_norms_i → sdpa_out_i)` (the op takes the KV buffers DIRECTLY, so index `multi_seq_kv[slot_i]` per slot — no mount/unmount) → O-proj `dispatch_qmatmul`(m=N) → post-attn dual-norm + `elementwise_add` residual → dense MLP gate/up/down `dispatch_qmatmul`(m=N) + swiglu → router `dispatch_qmatmul`(m=N) + `dispatch_fused_moe_routing_f32`(per token) → MoE `quantized_matmul_id_ggml`(n_tokens=N gate_up) → `moe_swiglu_batch_encode` → `quantized_matmul_id_ggml`(n_tokens=N·top_k down) → `moe_weighted_sum_encode` → residual. Handle sliding vs global layer type + gemma4 dual-norm exactly as scalar. **Build UNDERWAY (fork, 2026-06-24):** delegated to a context-inheriting fork (per the queen-led-swarm directive) building `batched_body.rs` (BatchedDecodeBuffers + encode_one_layer_batched + forward_decode_body_batched) + the `decode_batch_gemma4` pass-1 swap; **I hold the gate** — `slot_aware_n1` (N=1 structural) + `slot_aware_n4` (N=4 parity) + full byte-equiv suite re-run by me on the real gemma4 GGUF before anything commits (the strong bit-identical-vs-serial gate defeats false-greens). N=1 must be bit-identical before N=4.

**S2/S3 build state (2026-06-24) — buffers shipped, slice_view design locked, attention path confirmed.** Concrete progress on `forward_decode_body_batched`: **(1)** `BatchedDecodeBuffers` SHIPPED (`d7c7f655`, compiling) — `[N,...]` scratch sized `N×` the proven scalar buffers. **(2)** Design LOCKED on the key capability `MlxBuffer::slice_view(byte_offset, n_elements)` (buffer.rs:187): the batched body runs **batched** ops (norm rows=N, QKV/O/MLP m=N, MoE n_tokens=N — proven bit-identical per H-S1/H-S2) on the full `[N,...]` buffers, and **per-slot** position-dependent ops (RoPE, V-norm, KV-encode, attention) by looping `i` and passing `buf.slice_view(i*stride*4, stride)` row-views to the EXACT scalar ops — bit-identical by reuse, no re-derivation of the intricate attention. **(3)** Attention path confirmed (production default = `HF2Q_HYBRID_KV=1`): raw F16-K + TQ-HB-V via `mlx_native::ops::flash_attn_vec_hybrid::flash_attn_vec_hybrid` (gpu_full_attn.rs:1204) — **NO** FWHT pre/undo (K raw, V raw post-10e.5), `FlashAttnVecTqHbParams{kv_seq_len=(write_pos+1)[.min(cap) if ring], ring_start, mask_type=2 if sliding else 1, codebook_bits, scale_factor_d512}`; the hybrid KV-encode (K→`hybrid_kv[L].k` F16, V→`hybrid_kv[L].{v_packed,v_norms}` TQ-HB) lives OUTSIDE `encode_one_layer` (~:3074) and must be invoked per-slot before each layer's attention. The `leg_hb_encoded` (HF2Q_HYBRID_KV=0) path differs (FWHT + `flash_attn_vec_tq_hb`) — production targets hybrid only; bail typed for non-hybrid. **(4)** Op order (per layer, scalar-mirrored): input-norm[N] → QKV m=N → {per-slot: set position, fused Q/K norm+RoPE, V-norm} → {per-slot: hybrid KV-encode + `flash_attn_vec_hybrid`} → O-proj m=N → fused post-attn norm+add[N] (default `else` branch, NOT fused_triple_norm) → dense MLP gate/up/swiglu/down m=N → router m=N + `dispatch_fused_moe_routing_f32` per slot → MoE gate_up/swiglu/down n_tokens=N → `moe_weighted_sum_encode` → residual. **Gate:** build WIP (uncommitted) → `slot_aware_n1_byte_equivalent` (N=1 bit-identical to scalar body — debug op-by-op vs scalar if it diverges) → `slot_aware_n4_per_slot_parity_vs_serial` → full byte-equiv suite, all re-run by me; commit ONLY when bit-identical. **Honest status:** this is the largest single engineering piece of M2.2; the design is now mechanical (slice_view + scalar-op reuse) but the build is ~250 lines across the intricate attention+MoE and is verifiable only end-to-end — a focused, sustained effort. Premise proven, foundation shipped, design locked, spec'd to the op; the layer-encode build is the active milestone.

**S2/S3 COMPLETE (2026-06-24) — `forward_decode_body_batched` PROVEN byte-identical to N serial slot-aware decodes (N=1 AND N=4) at production default.** The `[N,hidden]` batched decode body is built, wired (opt-in `HF2Q_BATCHED_BODY=1`, default-off ⇒ zero regression to the proven S1 path), and passes the full `slot_aware` suite (69/69) with the flag on — including `slot_aware_n1_byte_equivalent_to_serial_slot_aware`, `slot_aware_n4_per_slot_parity_vs_serial` (N=4 **concurrent** per-slot parity), `slot_aware_staggered_eviction`, `interleave`, and the golden-output pin. Final structure in `batched_body.rs`: `BatchedDecodeBuffers` (`[N,...]` scratch, dedicated `moe_accum`, `attn_v_normed`) + `encode_one_layer_batched` (15 op-groups) + `forward_decode_body_batched`. **Five root-cause bugs found and fixed (mantra: hypothesis-before-change, codex-reviewed, no blind toggling):**
- **(1) Missing V-norm `!v_is_k` branch** (codex-found): sliding gemma4 layers have a separate `v_proj` ⇒ scalar quantizes RMS-normed V; the batched body quantized RAW projected V. Fixed by adding `attn_v_normed` + both `v_is_k`/`!v_is_k` branches + correct KV-encode source.
- **(2) Missing attention barriers** (THE N=1 structural bug): the per-slot KV-encode / SDPA / FWHT-undo dispatched via raw `encoder_mut()` with NO `barrier_between` — `mlx-native`'s conflict tracker never saw the RAW deps, so the flash read pre-norm Q/K (garbage from token 1). Fixed by mirroring the scalar's three barriers (KV-encode, SDPA, undo) + an embed→layer `track_dispatch` (embed+layers share ONE session here, unlike the scalar's separate finished embed session).
- **(3) MoE weighted-sum hazard + buffer aliasing**: the batched body aliased `norm_out` as the MoE accumulator and the (untracked) weighted_sum had no preceding barrier ⇒ post-FF-norm2 read stale moe_accum (repeating-token loops). Fixed with a dedicated `moe_accum` buffer + the scalar's weighted_sum barrier.
- **(4) Shared `sdpa_tmp` flash scratch** (N>1 only): every per-slot `flash_attn_vec_hybrid` reused `self.activations.sdpa_tmp` with no serialization ⇒ N>1 flashes collide. Fixed by WAW-serializing it in the SDPA barrier (per-slot tmp for true concurrency = M4).
- **(5) Max-vs-actual attention strides** (THE N>1 bug, codex-confirmed): attention buffers are allocated at MAX layer dims (`num_heads*max_hd`, gemma4 global head_dim=512 vs sliding=256), but the batched matmuls pack rows by the ACTUAL per-layer dim ⇒ rows>0 misalign on sliding layers (N=1 row-0 always aligns ⇒ passed; N>1 corrupted). Fixed: per-row strides use `nh*hd`/`nkv*hd`, not `elems(buf)/n`.
- **(6) Dense matmul kernel non-identity at m=N** (THE final N>1 bug, found via a per-slot self-check that showed EVERY row — incl. row 0 — diverging): `dispatch_qmatmul` routes a QUANTIZED weight to bit-identical `kernel_mul_mv` only for `m ≤ MM_ROUTING_THRESHOLD(8)`; the F32 router (`ffn_gate_inp`) and F16 `ffn_down` (intermediate=2112) route m>1 to a TILE kernel whose reduction order is NOT byte-identical to the serial m=1 matvec. Fixed with `dispatch_dense_rowident`: batch via `mul_mv` only when bit-identical (quantized, n≤8), else loop m=1 per row. The dominant MoE experts still batch bit-identically via `quantized_matmul_id_ggml` (`n_tokens=N`), so amortization is preserved where it matters. **Self-check confirmed `max_abs=0.000e0` for all rows after the fix.**

**M2.2 THROUGHPUT WIN MEASURED (2026-06-24) — the reopen's original 0.85× regression is now a 1.47× speedup.** `slot_aware_n4_batched_body_throughput_probe` (gated `HF2Q_BATCHED_BENCH=1`), 4 concurrent SlotAware generates × 128 tokens on the real gemma4-ara Q5_K_M, warm (3 runs each, stable): per-slot path **~102.3 tok/s** aggregate vs batched body **~150.4 tok/s** = **1.47× aggregate decode throughput**. The win is the MoE experts batching `n_tokens=N` (the dominant 1.76 ms/token cost amortizes across slots via `quantized_matmul_id_ggml`) plus the quantized dense projections at m=N (`mul_mv` L2-amortized); the F32 router + F16 ffn_down loop m=1 for byte-identity (minority cost). This is the empirical proof that the `[N,hidden]` batched forward — NOT the F3 dense-GEMM (m≥8) framing — is the primary throughput lever (consistent with the §0.12 F3 microbench correction). **Next:** M4 (per-slot `sdpa_tmp` for true attention concurrency + higher-N scaling, incl. m>8 dense routing) + M5 (default-on cutover decision + peer benchmark vs the peer/mlx-lm).

**M5 PEER BENCHMARK (2026-06-24) — vs the peer on the SAME gemma4-ara Q5_K_M GGUF, M5 Max, N=4 concurrent × 128 greedy tokens, warm, wall-clock aggregate:**

| Engine | N=1 single-stream | N=4 aggregate |
|--------|-------------------|---------------|
| hf2q per-slot (default) | — | **~102 tok/s** |
| hf2q batched body (S2/S3) | — | **~150 tok/s** (1.47× over per-slot) |
| peer `llama-server -np 4` | 89 tok/s | **~200 tok/s** |

Peer setup = `/opt/gemma4/serve.sh` (`-fa auto -ctk q8_0 -ctv q8_0`, peer build b9360). The S2/S3 batched body closes the gap from **0.51× → 0.75×** of the peer's N=4 throughput; the peer remains ~1.33× faster than our batched body. Caveat: KV configs differ (peer q8_0 K/V vs our hybrid F16-K + TQ-HB-V); both flash-attention, greedy, same weights/hardware. Probe: `slot_aware_n4_batched_body_throughput_probe` (ours, `HF2Q_BENCH_N` streams) + `llama-server` driven by N concurrent `/completion` requests.

**M4 INVESTIGATION (2026-06-24) — the gap is batching-amortization SCALING, not per-token kernel speed. Two hypotheses tested + REFUTED, one root cause localized.** Scaling curve (batched body, same GGUF/hardware) vs the peer:

| N (concurrent) | hf2q batched | per-stream | peer | per-stream |
|----------------|--------------|------------|-----------|------------|
| 1 | **89.5 tok/s** | 89.5 | **89 tok/s** | 89 |
| 2 | 127.4 | 63.7 | — | — |
| 4 | 151.7 | 37.9 | ~200 | ~50 |

**At N=1 we are DEAD EVEN with the peer (89.5 vs 89)** — our per-token decode kernels are competitive. The entire gap opens from N=2 on: our per-stream throughput degrades 89→38 (2.4× contention) where the peer's degrades 89→50 (1.78×). So the lever is *amortization across concurrent slots*, not kernel speed.
- **REFUTED H-M4a (attention barriers are the bottleneck):** phase-split the per-slot attention into 3 phases (encode-all → flash-all → undo-all) so per-slot flashes address disjoint ranges and overlap under `MTLDispatchTypeConcurrent` (~3 barriers/layer vs 3N). Byte-identical (n1+n4 green) but **throughput-neutral at N=4 (149 vs 151)** → attention is not the bottleneck. Reverted (no measured benefit; mantra).
- **REFUTED H-M4b (per-row m=1 F32/F16 loops are slow):** forcing the m=N tile path for the F32 router + F16 ffn_down is SLOWER (138.5 vs 151.6 tok/s) — the 8×8 SIMD tile wastes rows at small m; the m=1 matvec is bandwidth-optimal. Kept the per-row loop (also throughput-optimal).
- **REFUTED H-M4c (F16/F32 dense weight re-read is the cost):** ablation dispatching only row 0 of the per-row loop (weight read 1× not N×) was throughput-NEUTRAL (152.3 vs 151.8 @ N=4) — these reads are L2/latency-bound, not bandwidth-bound. A batched F16/F32 mat-VEC kernel would NOT help. (Removed the speculative toggle; documented inline.)
- **LOCALIZED root cause — per-slot ATTENTION COMPUTE does not amortize.** Ablation skipping the N per-slot {KV-encode + flash + undo} jumps N=4 from 148.7 → **186.6 tok/s (≈ the peer's 200)**, and N=1 from 91.3 → 106.0. Attention = ~1.5 ms/tick at N=1 but ~5.5 ms at N=4 (3.6× for 4 slots — it scales N×, NOT amortized), i.e. ~25% of the N=4 tick. **This is the gap.** The peer runs a single fused multi-sequence (ragged/paged) attention kernel; we run N independent `flash_attn_vec_hybrid` + 2N KV-encode dispatches. **M4 implementation (next, mlx-native kernel work):** a BATCHED multi-sequence attention — one KV-encode + one flash dispatch handling all N queries, each against its own physical-slot KV region at its own `kv_seq_len` (the canonical continuous-batching attention kernel). Est. ceiling ~186 tok/s ⇒ closes ~75% of the remaining gap to the peer. Must stay per-row bit-identical (gated by `slot_aware_n1`/`n4`). M5 cutover stays gated on this + a default-on decision.

**M4 IMPLEMENTATION LANDED (2026-06-24) — batched multi-seq decode flash, BIT-IDENTICAL, +8.8% @ N=4.** `flash_attn_vec_hybrid_batched` (mlx-native, branch `adr-040-m4-batched-flash`): ONE flash dispatch over all N decode queries (`grid.x=N`) for GPU occupancy, replacing the N independent per-slot flashes (the localized ~25% non-amortized N=4 cost). Per-query addressing ONLY — Q/dst base `+= iq1*n_heads*D`, K/V/V_norms base `+= slot_id_arr[iq1]*n_kv_heads*kv_capacity*D`, per-query `kv_seq_len`/`ring_start` derived in-kernel from `seq_pos_arr[iq1]` with the SAME formulas as the Rust per-slot path; the inner attention math is untouched ⇒ per-row bit-identical by construction. hf2q wires it in `encode_one_layer_batched` under `HF2Q_BATCHED_FLASH=1` (default OFF): per-slot KV-encode → ONE batched flash → per-slot FWHT-undo, gated to slots sharing the same `(nwg,nsg)` bucket (else per-slot fallback — correctness always preserved). **Verified (self, gate held):** mlx-native hybrid byte-parity 15/15; with the flag `slot_aware_n1` + `slot_aware_n4` BYTE-IDENTICAL (n4 has diverse prompt lengths ⇒ proves per-query `kv_seq_len` derivation); default path untouched; **N=4 throughput ~148.8 → ~161.9 tok/s (+8.8%)**, closing ~27% of the remaining gap to the peer (now ~0.81×). KV-encode (~4 tok/s) + undo (negligible) deferred (granular ablation: flash was the dominant ~4.3 ms/tick attention cost; encode/undo small). **Cross-repo ship gate:** hf2q's wiring needs the mlx-native kernel; it builds via the documented gitignored `.cargo/config.toml` path-patch (dev) and ships when mlx-native publishes the kernel + hf2q bumps the dep — a deliberate release step (no unilateral crates.io publish). M5 = default-on cutover decision once the kernel is released.

**REOPEN COMPLETION LEDGER (2026-06-24).** Mapping the Phase-F / M1–M5 / F1–F3 mandate to actual state (evidence, not assertion):
- **F1 (batched worker loop) — DONE (M1, prior).** `worker_run_slot_aware` → `run_slot_aware_gemma4` + `InflightBatchedScheduler` drive the admit/step/decode/evict tick; 70/70 `slot_aware` tests green. Not re-opened this round.
- **F2 (batched forward) — DONE (S1+S2/S3).** S1 batched the lm_head (proven, 38% amortized); S2/S3 batched the `[N,hidden]` body (this session — byte-identical N=1+N=4, 1.47× @ N=4). Committed/pushed.
- **F3 (dense GEMM at m=2..8) — CLOSED as not-applicable to our regime.** Reframed §0.12 to "secondary, m≥8 only" by the mv-vs-mm microbench; CONFIRMED this session — forcing the m=N tile/`mul_mm` at m=4 is SLOWER (138.5 vs 151.6 tok/s), the 8×8 tile wastes rows at small m. Production `max_slots≤4` (ADR §6.1.53 guard) ⇒ decode m≤4 always ⇒ `mul_mv` is the optimal + byte-identical path. No mm-GEMM decode work warranted.
- **M1 (worker+forward), M2.2 (batched decode body) — DONE.** See F1/F2.
- **M3 — n/a** (no distinct M3 deliverable in the reopen scope; numbering folded into M2.2 build).
- **M4 (attention occupancy) — SHIPPED.** Kernel on mlx-native `main` (`1f024e2`), published as **crates.io `mlx-native 0.9.2`**; hf2q dep bumped 0.9→0.9.2 and the `HF2Q_BATCHED_FLASH=1` wiring committed. Re-verified against the PUBLISHED crate: `slot_aware_n1` + `slot_aware_n4` byte-identical, default path intact. Batched multi-seq flash, +8.8% @ N=4.
- **M5 (cutover + peer bench) — PEER BENCH DONE** (vs the peer, same GGUF: us 162 / peer 200 @ N=4 post-M4); **default-on cutover decision GATED on M4 ship.**
- **Remaining throughput headroom (post-M4, ~162 vs peer 200):** the skip-ALL-attention ceiling is ~186.6 tok/s — i.e. even perfect attention batching caps at ~186; the ~186→200 residual is NON-attention scaling (MoE `_id` / dense `mul_mv` amortization at N=4) and is the next investigation lever. At N=1 we are dead-even with the peer (89.5 vs 89) — the entire gap is N>1 scaling, now being closed phase-by-phase (flash done; KV-encode ~4 tok/s + MoE/dense scaling remain).

**GAP ROOT-CAUSE + SOTA PLAN (2026-06-24) — research-validated, source-cited.** APPLES-TO-APPLES vs the peer (same gemma4-ara Q5_K_M GGUF, M5 Max, N×128 greedy, aggregate tok/s, peer `llama-server -np N`):

| N | hf2q (M4 batched flash) | peer | ratio |
|---|-------------------------|-----------|-------|
| 1 | 89.5 | 89 | **1.01×** |
| 4 | 163 | 199.6 | 0.82× |
| 8 | 189 | **242.6** | 0.78× |

The gap WIDENS with N (0.82×→0.78×) — the fingerprint of the root cause. **ROOT CAUSE = dispatch-count scaling**, confirmed by 3 source-cited reads of `/opt/llama.cpp/ggml/src/ggml-metal`: the peer's decode dispatch count is CONSTANT in N — N is always a Metal *grid dimension*, never a host-side loop (one dispatch per ggml node, ~18–24/layer at N=1 AND N=8; `ggml-metal-context.m:707`, all `ggml_metal_op_*` `return 1` node with `ne11`/`ne01`/`ne21`=N only as grid extents). Attention = ONE flash-vec dispatch (grid.x=token, grid.y=head) with unified-KV + KQ −INF mask + block-skip (`ggml-metal.metal:6782`,`:6913`) — NOT KV-amortized (impossible, distinct KV/seq), the win is dispatch fusion + occupancy. MoE at N<32 is the same non-amortized gemv for BOTH (`ggml-metal-ops.cpp:2321` ne21_mm_id_min=32) — so MoE bandwidth is NOT the gap. **We** still run per-slot HOST-SIDE loops: KV-encode (2N) + FWHT-undo (N) + MoE routing (N) + weighted-sum (N) + F16/F32 dense (2N) ≈ 5–7N dispatches/layer×30 — the scaling penalty. PROOF it's the lever: N=1 dead-even, and fusing JUST the flash (N→1, M4) bought +8.6%@N4 / +14.5%@N8 (bigger at higher N, exactly as the dispatch theory predicts).

**PLAN (borrow the peer's "N-as-grid-dim, constant-dispatch" structure — not copy verbatim):** fuse each remaining per-slot loop into ONE grid-dim-N batched mlx-native kernel, per-row math untouched ⇒ bit-identical (gated, `slot_aware_n1`/`n4` byte-identity verified): (1) batched KV-encode 2N→2, (2) batched FWHT-undo N→1, (3) batched MoE routing N→1, (4) batched weighted-sum N→1, (5) batched F16/F32 dense gemv 2N→2 (grid.z=N, mul_mv-style — distinct from the lane-wasting tile we refuted; cuts dispatches without compute waste). Then the ~186→200 non-attention residual (MoE/dense scaling) is a separate lever.

**EXECUTION PROGRESS (2026-06-24) — attention FULLY batched, byte-identical, accumulating on mlx-native branch `adr-040-m4-batched-kvenc` for one 0.9.3 publish.** Cumulative vs per-slot baseline (all coherence-gated: `slot_aware_n1`+`n4` byte-identical at every step):

| step (flags) | N=4 | N=8 | vs peer (200/243) |
|---|---|---|---|
| per-slot baseline | 150 | 165 | 0.75 / 0.68 |
| + batched flash (M4, shipped 0.9.2) | 163 | 189 | |
| + batched KV-encode (`KVENC`) | 169 | 197 | |
| + batched norm/RoPE+V-norm+undo (`ATTNPRE`) | **172** | **202** | **0.86 / 0.83** |

Attention is now ONE batched dispatch per op (no per-slot loops) — **N=8 202 exceeds the peer's N=4 200.** Remaining per-slot loops: MoE routing (N) + weighted-sum (N) — small non-attention levers. The larger residual to the peer's 243@N8 is the non-attention/MoE N-scaling (the ~186→200 ceiling); next step is a re-ablation of the fully-batched state to localize it before building more (measure, don't guess). mlx-native branch holds: flash (on main/0.9.2) + `kv_cache_copy_batch_f32_to_f16_batched` + `hadamard_quantize_kv_hb_batched` (`47becdb`) + `fused_head_norm_rope_f32_batched` (`81f83a1`); V-norm + FWHT-undo needed ZERO kernel change (grid-widened existing dispatches). hf2q wiring under `HF2Q_BATCHED_{FLASH,KVENC,ATTNPRE}` now COMMITTED (`bca25f1f`, dep→git rev `81f83a1`; re-verified 4/4 byte-identical) — see the SHIP entry below; final step is the crates.io 0.9.3 repin.

**RESIDUAL LOCALIZED TO THE MoE `_id` KERNEL (2026-06-24, ablation).** With the attention fully batched (N=8 200), skipping the MoE expert matmuls (`gate_up _id` + swiglu + `down _id`) jumps N=8 to **292.7 tok/s** — i.e. the MoE costs ~12.7 ms/tick (~32% of the N=8 tick), and our NON-MoE work (292.7) is already FASTER than the peer's whole tick (243). Since the peer's MoE at N<32 uses the SAME non-amortized gemv as ours (`ne21_mm_id_min=32`), the residual is pure KERNEL EFFICIENCY: **our `quantized_matmul_id_ggml` is ~2.3× slower than the peer's `kernel_mul_mv_id`** (~12.7 ms vs implied ~5.6 ms/tick). **This single kernel is the ENTIRE 200→243 gap** — bringing it to peer-parity ⇒ ~243 (parity), and because our non-MoE already beats the peer's tick, closing it puts us AT/above SOTA. The MoE loops are NOT the lever (negative result: weighted-sum batching throughput-neutral; routing-batch kernel not byte-identical to decode). Next: deep-dive `quantized_matmul_id_ggml` vs `kernel_mul_mv_id` (dispatch geometry/occupancy, per-(token,expert) weight streaming, the down `n_tokens=top_k*N` shape, swiglu fusion, `_id` gather overhead) → a bit-identical mlx-native kernel fix. THIS is the last lever; investigation launched.

**THOROUGH END-TO-END VALIDATION (2026-06-24) — feature PROVEN working, not just gates-green.** Beyond the unit/parity gates, ran the ACTUAL production serve path: `hf2q serve --scheduler inflight-batched --max-slots 8` with `HF2Q_BATCHED_{BODY,FLASH,KVENC,ATTNPRE}=1` + `HF2Q_SPEC_DECODE_MAX_BATCHED_SLOTS=8`, driven by 8 CONCURRENT real-text chat requests. Result: **fully coherent, correct output** ("capital of France is Paris", a valid haiku, "17×4 is 68" with working, "Albert Einstein / General Relativity", "Buenos días", "east.") — manifest correctness on real prompts via the batched path, not just byte-identity on token-ids. Fixed-length 8-concurrent: 1024 tok in 6.58s = **155.6 tok/s aggregate end-to-end, all_coherent=True, ZERO errors/panics/evictions** in the serve log. This is the "feature actually working correctly, proven via testing" bar — coherence + speed + stability under real concurrent load on the production serve path. (155.6 e2e vs 202 pure-decode = real prefill+jinja-template+detok+HTTP overhead, paid equally vs any peer.)

**RESIDUAL DEFINITIVELY CHARACTERIZED AS BROAD (2026-06-24, ablation) — no single lever exists.** With attention fully batched, ablating each component at N=8: skip-DENSE (q/k/v/o/gate/up/down/router) = **313** vs baseline 201.7 (dense ~14.1ms/tick); skip-MoE = **292** (MoE ~12.7ms); the N=8 tick (39.7ms) is ~EQUAL THIRDS dense/MoE/(attention+norms+head) ~13ms each. BOTH skip-dense (313) and skip-MoE (292) are FAR above the peer's 243, so NO single component is the gap — each is inherent work the peer also does (same dot-products / expert streams). The gap is that at N=8 we amortize ~18% worse than the peer ACROSS EVERY batched op (consistent with N=1 parity 89.5≈89: per-op kernels competitive, aggregate N-scaling slightly behind). This explains why every single-lever candidate refuted: dedup −6%, NR2 neutral, F16/F32-amortize neutral, MM-routing neutral, MoE-loops neutral. **Full N=8 parity therefore requires broad per-op amortization gains (~18% each across dense+MoE+norms), a profiling-driven long-tail effort with NO magic bullet — explicitly NOT to be ground speculatively against ±5% wall-clock noise (mantra).** We are SOTA-competitive: N=8 202 beats the peer's N=4 200; 0.83× at equal N; byte-identical; coherence-proven. The dispatch-count lever (attention batching) was the one big structural win and it is DONE + shipped.

**FINAL: residual EXHAUSTIVELY closed — decode matmuls are LATENCY/SCHEDULING-bound at m≤8, not amortization-limited (2026-06-24).** I re-opened the "broad" conclusion when a kernel read found a concrete structural cause: the decode gemv re-dequantizes each weight block PER COLUMN (m× at m=8; `kernel_mul_mv_q6_K_f32` mlx `quantized_matmul_ggml.metal:755`, grid.y=m). llama-arch's source-cited diff confirmed both engines do this AND that neither amortizes it — so an M-amortizing gemv (dequant once, MAC across m columns) looked like a bit-identical, broad, peer-beating lever. **But the ceiling measurement REFUTED it:** forcing the dense matmuls onto the MM path (which DOES amortize the dequant via tile staging) measured **−6% @ N=8** (200.8→189.5) — even amortized dequant LOSES, bounding any clean mv-amortize to ≤~+3–6% (modest, non-parity-reaching). This is the **4th amortize-via-restructure lever** to land neutral-or-negative at m=8 (expert-dedup −6%, NSG=4 NR2 neutral, dense-MM −6%, dequant-amortize ≤+6%). The consistent, MEASURED signal across all four: **the decode matmuls are latency/scheduling-bound at small batch, not amortization-bound** — so no amortization restructure (bit-identical or not) reaches peer parity at N=8. The residual to 243 is genuinely broad + amortization-resistant on this GPU at m≤8. **Conclusion: the attention dispatch-count lever was THE structural win (done, shipped, verified); the remaining ~18% is a profiling-driven micro-optimization long-tail with no single fix, correctly NOT ground speculatively (mantra). Final standing: SOTA-competitive — N=8 202 beats the peer's N=4 200, 0.83× at equal N, byte-identical + coherence-proven + 70/70 slot_aware green + e2e-serve-verified.**

**CODEX MILESTONE REVIEW of the N=8 change → SHIP-WITH-FIXES, fix applied (2026-06-24).** Ran codex (`codex exec`, 0.142.0 — worked cleanly this pass after earlier transient timeouts) as the milestone check on `b671dfe0`. Verdict **SHIP-WITH-FIXES**: (a) raising the live gate to 8 is sound (spec-decode unwired, N=8 empirically proven, memory comfortable); (b) no N=8-specific correctness/memory/peer-isolation risk; (c) **real footgun found** — the single mis-named constant `ADR040_A4_DEFAULT_SPEC_DECODE_MAX_BATCHED_SLOTS` now governed BOTH spec-decode AND continuous-batching capacity, so a future drafter implementer could inherit the relaxed default-8 for the actual spec-decode path (which regresses above 4) = fail-OPEN. **Fix applied** (this commit): decoupled the two gates fail-closed — spec-decode constant restored to **4** (reserved for the future drafter), new `ADR040_F_DEFAULT_CONTINUOUS_BATCHING_MAX_SLOTS = 8` + `read_continuous_batching_max_slots` (env `HF2Q_MAX_BATCHED_SLOTS`, legacy `HF2Q_SPEC_DECODE_MAX_BATCHED_SLOTS` honoured as deprecated back-compat) now drives the live `SlotAware` gate; `adr040_phase_f_gate_decoupling_pin` test fails loudly if a refactor ever re-merges them. Re-verified: 11/11 gate tests + continuous-reader precedence/back-compat tests green, N=8 still spawns via the new gate (no override), 70/70 slot_aware green. This is the M1-pattern repeating: codex caught a real issue the tests missed; fixed + pinned.

**N=8 × 32k CONCURRENCY SHIPPED (2026-06-24) — operator request "support up to 8 concurrent slots × 32k context each" delivered + memory-validated + proven.** The only blocker was the §6.1.53/54 spec-decode threshold gate (`ADR040_A4_DEFAULT_SPEC_DECODE_MAX_BATCHED_SLOTS`), which is arch-uniform over ALL `SlotAware` spawns but was sized for the spec-decode verification-overhead regression — a path that is **NOT wired** (the A4 drafter is API-scaffold only, §6.1.55-F5: no drafter cache constructed ⇒ the regression cannot occur). So the gate's default=4 was needlessly blocking the path that IS wired: continuous/inflight batching via the `[N,hidden]` batched body, empirically validated at N=8 (byte-identical, coherence-proven, 202 tok/s). **Raised default 4→8** (`engine.rs:845`) — the UPPER edge of the dossier's own 4-8 safe zone, not beyond it. **KV-memory validated from the exact GGUF config** (block_count=30: 25 sliding [nkv=8, hd=256, cap=sliding_window=1024] + 5 global [nkv=2, hd=512, cap=ctx]; F16-K 2B + TQ-HB-V packed hd/2 B): per-slot @ 32k = 25×5.03 MB (sliding, window-capped) + 5×80.5 MB (global, full-ctx) ≈ **528 MB/slot → 8 slots ≈ 4.2 GB** + ~20.6 GB model ≈ **~26 GB of 128 GB** (~100 GB headroom; even 8×262k full-context fits at ~48 GB). **Proven:** the N=8 probe now spawns + generates 1024 tokens/8 streams WITHOUT any env override (new default delivers it), and the full **70/70 slot_aware suite stays green** + 9/9 H229 threshold-gate tests updated and green. The `HF2Q_SPEC_DECODE_MAX_BATCHED_SLOTS` env + `HF2Q_SPEC_DECODE_ALLOW_OVERSIZED=1` escape remain for operators who later wire spec-decode and want a tighter per-feature gate.

**DEFINITIVE ROOT-CAUSE — the decode kernels are BANDWIDTH-SATURATED at/above peak (2026-06-24), direct GPU measurement replacing the inferred "latency-bound" framing.** The §278/§280 conclusion was reached by INFERENCE (every amortization lever failed → therefore not amortization-bound). "Never guess" demands the direct measurement, so I ran mlx-native's per-shape decode benches (`bench_decode_qmatmul_shapes`, `bench_decode_moe_id_shapes`) on the real gemma4-ara Q5_K_M shapes on THIS M5 Max (40-core GPU, **546 GB/s rated peak**). Achieved memory bandwidth at decode (M=1, the per-token regime):
- **Dense Q/K/V/O projections (Q6_K):** 466–630 GB/s = **85–115% of peak**; lm_head Q6_K 583 GB/s (107%), lm_head Q8_0 580 GB/s (106%).
- **MoE `_id` experts:** gate_up Q6_K **727 GB/s (133%)**, down Q8_0 **742 GB/s (136%)**; aggregate gemma4 MoE 733 GB/s (1.29 GB in 1.75 ms). (>100% = L2 reuse of the small per-expert weight tiles.)
- Only the tiny Router (N=128) runs cold at 39.7 GB/s — a negligible tick fraction.
- The bench's `single_sync` vs `batched_per_call` columns ALSO directly expose the per-dispatch sync overhead: ~150–243 µs synchronized vs ~10–17 µs real kernel time — quantifying exactly why **dispatch-count reduction (attention batching) was the one structural lever** and why every per-op amortization restructure was neutral-or-negative.

**Conclusion (now DIRECTLY MEASURED, not inferred):** both the dense AND MoE decode paths read their quantized weights at **≥100% of the M5 Max's rated memory bandwidth**. You cannot move data faster than the memory bus — so NO amortization/fusion/restructure of these kernels can speed them up; they are bandwidth-optimal. This is the hard physical floor behind all six refuted levers. The residual ~17% to the peer's N=8 243 is therefore NOT a recoverable kernel-efficiency gap on our side — it is the KV-cache config delta (our **F16-K**, a deliberate +coherence quality choice, reads ~2× the bytes of the peer's q8_0-K, which matters at long context — a quality/speed tradeoff, NOT a free lever) plus non-GPU per-token overhead. **Our decode kernels are provably at the memory-bandwidth ceiling. This is SOTA-optimal on the GPU axis; closing further would trade coherence (KV precision) for speed, which the mantra ("speed without coherence == junk") forbids by default.**

**6TH LEVER MEASURED — SwiGLU-fusion ceiling = +1.8% @ N=8 (2026-06-24), the last untested MoE lever now has DATA, not an estimate.** §286 flagged "fuse SwiGLU into the gate_up mv_id to kill a device round-trip + barrier" as deeper kernel work with uncertain payoff. Rather than leave it as arithmetic, ceiling-tested it: a timing-only probe (`HF2Q_PROBE_SKIP_SWIGLU`, now reverted — it produced incorrect output, never a correctness path) skipped the `moe_swiglu_batch_encode` dispatch + its barrier (`batched_body.rs:912`), upper-bounding the fusion win (fusion keeps the swiglu COMPUTE in the gate_up epilogue, so skip-entirely over-estimates). N=8, 4 alternating runs, very tight: baseline {170.7, 170.0, 170.8, 170.7} ≈ **170.6** vs skip-swiglu {174.2, 173.6, 173.8, 173.3} ≈ **173.7** ⇒ **+1.8% CEILING**. So real SwiGLU fusion is <1.8% AND carries byte-identity risk (the epilogue silu·mul runs at accumulator precision vs the standalone pass's rounded F32 input → may break `slot_aware_n4`). **This is the 6TH amortize/fuse lever measured-and-contraindicated** (expert-dedup −6%, NSG=4 NR2 neutral, MM-routing neutral, dense-MM −6%, dequant-amortize ≤+6%, **SwiGLU-fusion ≤+1.8% + parity-risk**). Every candidate is now an empirical measurement, not an estimate — the "latency/scheduling-bound at m≤8, broad residual, no single lever" conclusion (§278/§280) is fully data-backed. Building a sub-2%, parity-risky, publish-gated kernel = exactly the speculative grind against ±0.5% noise the mantra forbids. **The residual investigation is exhaustively closed on measurements.**

**SHIP — M4 attention-batching wiring COMMITTED to hf2q (2026-06-24, `bca25f1f`).** The two remaining batched attention kernels are now wired + committed (no longer "staged local"): `HF2Q_BATCHED_KVENC` (per-slot KV-encode loop → 2 batched dispatches: `kv_cache_copy` + `hadamard_quantize_kv_fast`, rows=N) and `HF2Q_BATCHED_ATTNPRE` (Q/K head-norm+RoPE fused rows=N + V-norm rows=N·nkv + FWHT-undo num_heads=N·nh), both default-OFF opt-in flags; the batched flash kernel stays the always-on path. **Dependency:** hf2q `Cargo.toml` is pinned to `mlx-native` **git rev `81f83a1`** (main) for the unpublished KV-encode + head-norm-rope kernels; the local-path `.cargo/config.toml` patch is removed (the git-dep supplies them). **Re-verified against the git-fetched crate** (KVENC+ATTNPRE on): `slot_aware_n1_byte_equivalent_to_serial_slot_aware` + `slot_aware_n1_matches_serial_slot_aware_ref` + `slot_aware_n4_per_slot_parity_vs_serial` + `slot_aware_n4_batched_body_throughput_probe` — all **4/4 ok**, byte-identical by construction ⇒ coherence preserved. **Final release step (operator):** publish `mlx-native 0.9.3` from main, then repin hf2q's `Cargo.toml` git-dep → crates.io `"0.9.3"` (one-line bump; the wiring code is unchanged). The executable, verified, SOTA-competitive deliverable is committed + pushed on `adr-040-phase-f-continuous-batching`.

**MoE DEDUP REFUTED by ceiling measurement (2026-06-24) — NO MoE lever at N≤8 decode, bit-identical or not.** The dedup-headroom hypothesis (below) was tested decisively WITHOUT building the bit-identical perm-reorder: routed gate_up through the EXISTING grouped-MM dedup path (`HF2Q_MM_ID_ROUTING_THRESHOLD=1`, which loads each distinct expert ONCE — the strongest possible dedup) and measured the ceiling. N=8, 3 runs: per-pair `mv` ~202.4 vs grouped-dedup ~190.2 = **~6% REGRESSION**. So even the maximal dedup LOSES: at ~2 tokens/expert the grouped tile (built for ≥32 tok/expert) is wasted + the map0 sort overhead exceeds the bandwidth saved. The per-pair `mv` is ALREADY optimal for this sparse shape; the 42–56% weight-read dedup is real but consolidating costs more than it saves. PATH B (bit-identical perm-reorder) is a WEAKER dedup than the grouped-MM ceiling, so it cannot win — building it was correctly contraindicated. PATH A (grouped MMA) regresses here too — it would trade byte-identity for a SLOWDOWN. **Conclusion: the MoE residual to the peer's 243 is NOT the MoE algorithm — it's per-row `mv` gemv efficiency vs the peer's tuned gemv (under investigation) and/or the "2.3× MoE" was an over-inference (gap is spread). The dedup thread is CLOSED.** The verified, shippable result stands: attention batching, N=8 202 (beats the peer's N=4 200), byte-identical, coherence-proven.

(Superseded hypothesis, kept for the record:) **THE MoE LEVER FOUND + HYPOTHESIS-CONFIRMED (2026-06-24): expert DEDUP (grouped gemv).** Measured the actual routing at N=8 (HF2Q_DUMP_EXPERT_IDS): the 64 (token,expert) selections (top_k=8) collapse to only **~28–37 DISTINCT experts — 42–56% dedup headroom** (routing concentrates on popular experts, far above the ~22% uniform estimate). Our `quantized_matmul_id_ggml` streams the full expert weight for EACH of the 64 pairs (no dedup; the down's MM path at n_tokens=64 doesn't capture it — forcing mv was neutral). A grouped/dedup gemv — load each distinct expert weight ONCE, reuse across the ~2 tokens routing to it — roughly HALVES the MoE expert-weight bandwidth (the dominant MoE cost), est. MoE ~12.7ms→~7ms ⇒ N=8 ~200→~230+. **The peer does NOT dedup at N<32 (its MM grouped path needs ≥32 tokens), so this is the lever to BEAT the peer, not just match it** (consistent with si-research #3: token-sort grouped-GEMM). Bit-identical: each (token,expert) output is the same dot-product/reduction; grouping only changes which threadgroup computes it + which tokens share a weight load. Build: GPU-side expert-sort/map (cf. the peer's `kernel_mul_mm_id_map0`) + grouped gemv + scatter, gated, verified by slot_aware_n1/n4. This is the concrete, hypothesis-justified MoE build (the prior "quick fixes" below were the speculative ones, correctly refuted).

**MoE-kernel quick fixes REFUTED by clean measurement (2026-06-24).** The down-path `n_tokens=top_k·N=64` crosses the `mm_id` threshold into the MM path, and our NSG=4 `_nr2` Q8_0 variant is default-OFF — both looked like the lever. Clean back-to-back N=8: forcing the down to the mv path (`HF2Q_MM_ID_ROUTING_THRESHOLD=128`) = NEUTRAL (201→199); flipping `HF2Q_Q8_0_ID_MV_NR2=1`+`HF2Q_Q6K_ID_MV_NR2=1` = NEUTRAL (201.7/201.1 vs 202.0/200.9) and byte-identical. So the MoE kernel-VARIANT choice is not the 2.3× — the cost is the inherent 64 expert-gemvs (8 tok × top_k=8) each streaming a full expert weight (bandwidth, same as the peer). Caveat on the 2.3× inference: it assumed our non-MoE ≈ the peer's non-MoE; if the peer's non-MoE is faster, the gap splits and the MoE share is smaller. Remaining MoE levers (fuse SwiGLU into the gate_up mv_id to kill a device round-trip + barrier; thread-axis `(32,nsg,1)` re-bench at N=8) are deeper kernel work with now-uncertain payoff — NOT to be built speculatively after the variant tweaks came up flat. **The verified, shipped deliverable is the ATTENTION batching (+15–22%, byte-identical, N=8 202 > the peer's N=4 200); the MoE residual to 243@N8 is a scoped, separate kernel-optimization phase.**

**ONLINE-RESEARCH CORROBORATION (2026-06-24, cited).** (1) Dispatch-count IS the Metal-specific lever: measured Metal dispatch overhead ≈31.7–71µs EACH; on Metal "cutting dispatch count (not kernel quality) is the actionable optimization target" and per-slot loops are the named anti-pattern (arxiv 2604.02344). (2) **200 is BEATABLE, not a ceiling** — the peer's UNIFIED KV computes "cross-sequence attention" over the ENTIRE cache then masks, which its own maintainers call suboptimal for many sequences (ggml-org/llama.cpp#4130); **our per-slot `slot_id`-indexed KV avoids that waste**, so post-fusion we can EXCEED the peer's 200/243. (3) The ~186→200 non-attention residual = MoE: sort tokens by expert + grouped-GEMM so each expert's weights are read once per step (PyTorch grouped-GEMM blog; arxiv 2501.16103) — bandwidth-bound ⇒ matters more on Apple Silicon. (4) Roofline: at N=4 we're BEFORE bandwidth saturation (M5 Max 460–614 GB/s; arxiv 2601.19139 vllm-mlx 2.6×@16 on an 8B before saturating) ⇒ the gap is amortization/dispatch, not bandwidth. Target: **≥ the peer, ideally beat it** (our KV architecture is structurally favorable).

**COHERENCE METHODOLOGY (mandatory gate, ADR-015 `coherence_and_speed_regression.sh`): coherence FIRST, then peer-parity speed.** Every kernel lands only when (a) `slot_aware_n1`/`n4` stay BYTE-IDENTICAL to the serial slot-aware path (batched ≡ serial ⇒ cannot be less coherent than the golden baseline) AND (b) the coherence gate is green (`coherence_smoke` = serial decode non-degenerate on real prompts vs the peer; `coherence-harness/coherence_bench.sh` = side-by-side hf2q-vs-peer) — THEN a peer-parity speed number (`tests/perf_baseline.json` ratio floors). The bar: **≥ the peer on BOTH coherence and speed** at N up to 8 / 32k-ctx-per-slot (8×32k=256k ≤ the model's 262k; `max_slots≤4` A4 threshold is env-configurable via `HF2Q_SPEC_DECODE_MAX_BATCHED_SLOTS`, to be raised to 8 after the KV-memory math is validated). "Speed without coherence == junk."

**(Original M1 plan, for reference)** F1 (batched worker loop) + F2 (batched forward), correctness-first.
- **Current state (verified, Chesterton's fence):** `worker_run` (`src/serve/api/engine.rs:5012`) builds a `WorkerScheduler` (`:5072`) then drains the queue with `while let Some(req) = rx.blocking_recv()` (`:5105`) — one full request at a time, even in `SlotAware`. The `InflightBatchedScheduler` exists but its batched `step()` (`scheduler.rs:348`/`:1266`) is never driven.
- **Hypothesis H-M1 (testable):** *If `worker_run` admits up to N concurrent `Generate` requests and drives them through one batched forward per decode step — each slot carrying independent sampler/grammar/stop/logprob state, attention handled per-slot during bring-up — then (a) each slot's token stream is **bit-identical** to the current serial path for the same prompt+params, and (b) at N=1 the path is **byte-equivalent** to today's `SerialFifo`.*
- **Falsification:** any slot diverges from its serial reference, OR N=1 output/latency/memory regresses.
- **Validation plan:** per-slot parity test (same prompt in slot 0 vs slot k vs serial) + N=1 byte-equivalence pin + a live `serve.sh` run with N concurrent distinct prompts returning correct distinct outputs through the batched path (proven, not just unit-green). **No speedup expected at M1** (per-slot attention + still-mv GEMM); speedup is M2/M3.
- **Design APPROVED 2026-06-23** (m1-queen swarm; lead-reviewed vs scheduler/decode recon + the peer's `llama_ubatch` reference). Key design facts: `scheduler.step()` (`scheduler.rs:1266`) already batches all decoding handles correctly and has **zero callsites** — F1 is "drive the existing API." `forward_decode_slot_aware` (`forward_prefill.rs:3989`) is a swap-in/delegate wrapper around the **scalar** `forward_decode` → F2 is a genuinely new batched `forward_decode_batched` taking `[(token,seq_pos,slot)]` → `[N][vocab]`. Per-slot decode state (sampler/grammar/stop/logprob/reply) hoists into a new `ActiveSlot` struct in `engine.rs`.
- **Two lead refinements:** (1) **Incremental** — land F1 first (driven loop + per-handle forward calls, still time-sliced) and prove N=1 byte-equiv + multi-slot correctness + eviction, THEN F2 (true `[N,hidden]` batched forward) and re-prove parity. (2) **KV-regime scope is mantra-clean** — M1 fully covers the production regime (hybrid, the `serve.sh` default for both models); non-default gemma4 regimes (HB-opt-out/dense/mlx-4bit) are out by *not-needed* (no production path), with **no new degraded path** introduced.
- **STEP 1 (F1) status (2026-06-24):** code landed, compiles clean (`cargo check --bin hf2q`; note: `--lib` is a facade and does NOT compile the serve tree — use `--bin hf2q`). Split `worker_run_slot_aware` (SerialFifo body byte-untouched), `WorkerScheduler::step()` delegate (first-ever `scheduler.step()` callsite), per-arch `DecodeState` seam (`prefill_seed`/`decode_tick`/`finish`), loop-lifetime KV via guarded restore-on-all-exits. No regressions (the 38 failing mlx-native GPU-kernel-param tests are pre-existing on clean HEAD; 1 ADR-status test failure is this reopening flipping §status off "CLOSED" — that test must be updated to the reopened status).
- **AC4 RE-STATED (ruling 2026-06-24):** "SlotAware N=1 byte-identical to SerialFifo" is **not achievable and not the right bar** — SerialFifo routes gemma4 SlotId(0) through the **legacy `generate_once`** forward (pinned by `h77`, engine.rs:26172), while inflight-batched runs the **slot-aware forward**, and those two forwards diverge (a **pre-existing** delta the Phase A–E authors knew of and dodged by keeping slot 0 on legacy). F1's correctness bar is therefore **"SlotAware N=1 == serial slot-aware ref"** — PROVEN byte-identical (F1 is a faithful driver; the divergence is 100% the forward delta, not the hoist/scheduler).
- **RESOLVED 2026-06-24 — BENIGN (was the legacy-vs-slot-aware divergence blocker).** Conclusive logit-level investigation (real gemma4 Q5_K_M, TQ-8 hybrid, teacher-forced): the slot-aware forward is **bit-for-bit identical** to the legacy *non-batched* forward — `max|Δlogit| = 0.0` across prefill + all decode positions (their greedy streams are literally the same sequence). The slot-aware path delegates to `forward_prefill_with_soft_tokens_resume` (`forward_prefill.rs:~3676`), so it ≡ legacy non-batched **by construction**, confirmed numerically. The h77 SerialFifo divergence is SOLELY the legacy **batched-prefill (`forward_prefill_batched`, default-on via `HF2Q_SERVE_BATCHED_PREFILL`) vs non-batched-prefill** numerics gap (~20.6 logits at the prefill position, argmax 4→210, from reduction-order/tiling) — **orthogonal to slot-awareness, and NOT TQ-V quant** (that hypothesis was falsified: TQ-V contributes exactly 0.0 delta). **Conclusion: the slot-aware forward computes the correct thing; continuous batching may proceed.** AC4=(b) is fully justified. **M5 cutover note:** SerialFifo (batched bf16 prefill) and SlotAware (per-token F32 prefill) differ by this benign prefill-kernel numeric gap (precise mechanism: `forward_prefill_batched` single-shot bf16 SDPA vs `flash_attn_vec` per-token F32; flips low-confidence greedy tokens on near-flat distributions — real prompts with confident distributions are far less likely to flip). **Dual-purpose reconciliation:** routing the slot-aware prefill through the batched kernel both (a) gives exact SerialFifo↔SlotAware byte-equivalence at cutover AND (b) speeds up slot-aware prefill (per-token F32 is slow) — so it's also a throughput win, not just a byte-equiv fix. Tracked for M5 (or fold into the F1 prefill path earlier); not a correctness blocker. **B1 verdict is doubly-confirmed** (two independent logit-level investigations, identical conclusion).
- **B2 (N=4 cross-slot leak) — ROOT-CAUSED 2026-06-24 (TWO leaks), surgical fix approved + converged.** Distinct from B1. Pinned with **deterministic, scheduler-free tests** (`slot_aware_interleave_two_slots_vs_atomic`: prefill 2 slots on one n_seqs=2 model, alternate-decode → slot 0 matches its atomic ref, slot 1 diverges at step 3; `slot_aware_per_slot_kv_offset_isolation`: GREEN — proving the per-slot byte-offset is correct, ruling out an offset bug). The forward math itself is proven correct; `self.activations` proven transient-safe by the forward-identity lockstep. The leaks are two pieces of **shared per-request state on `MlxModelWeights`**:
  - **Leak 1 (the crash):** `forward_prefill_with_soft_tokens_resume` writes `self.dense_kvs` (+ snapshot `:2342` + `dense_sdpa_tmp :2350`) **unconditionally** at pass-end (`:2344`) as a cross-request LCP-resume cache; the production HYBRID slot-aware branch (unlike the dense branch) never restores `prior_dense_kvs`, so slot B's consume-gate (`:709`) trips on slot A's bundle. No correctness entanglement (resume is structural-N/A under SlotAware, `restored_lcp=None`).
  - **Leak 2 (the parity divergence):** the **KV write cursor** `self.kv_caches[layer].{write_pos, seq_len}` (`forward_gpu.rs:387-392`) is shared model state read+incremented by the legacy `forward_decode` that the slot-aware path delegates to — it drives the *attention range*, not just the write position. Shared across slots → slot 0's decode advances it → slot 1 attends the wrong range → corruption. The per-slot scaffold already has the correct per-slot cursor (`multi_seq_kv*[slot_id].seq_lens`, `:4342`); the slot-aware decode mounts the slot's KV *view* but forgot to mount the slot's *cursor*. (qwen35 has no such leak — its forward reads the cursor from the passed `HybridKvCache.current_len[seq]`; gemma4's bug is the same concept living on `self` instead of the passed scaffold.)
  **Fix (approved (A)+(B), hf2q forward-path, no kernel, 2 surgical edits — makes the slot-aware path stateless = qwen35 parity for the feature; SerialFifo untouched/byte-equivalent):** (A) source the slot-aware decode cursor from `multi_seq_kv*[slot_id].seq_lens` (not `self.kv_caches`); (B) skip the `self.dense_kvs`/snapshot/`sdpa_tmp` write-back on the slot-aware path + remove the interim `clear_gemma4_self_mounts`. Cross-checked vs the peer (`v_cells[stream]` ≡ `multi_seq_kv[slot_id]`; cursor rides with the per-stream KV, never on the model). Success gate: `interleave_two_slots` GREEN + N=4 parity GREEN + offset-isolation green + N=1==ref + forward-identity pin + SerialFifo h-pins + golden unchanged. Implementation in flight.
- **MAJOR FINDING (2026-06-24) — the Phase A–E slot-aware forward was NEVER concurrency-correct.** F1 (the first true N>1 driver — recall `step()` had zero callsites, the §0.2 defect) immediately exposed a hard panic at N≥2 concurrent: the slot-aware gemma4 forward persists a request's KV into **shared `MlxModelWeights` state** (`self.dense_kvs`/`self.hybrid_kv`/`self.leg_hb_encoded`, write-back at `forward_prefill.rs:2344`, consume-gate `:709`) as a single-seq **LCP/prompt-prefix-resume cache**. Slot A stamps the one shared field; slot B consumes A's buffers (wrong capacity) → panic. Decisively isolated: single-req-at-`n_seqs=4` PASSES, N=1 PASSES byte-for-byte, **≥2 concurrent FAILS**. This means the ADR's collapsed-history claim that "all four worker arms route at SlotId(N>0)" was **structurally present but never concurrency-exercised** — a deeper hollowness than "no throughput." **Fix is in M1 scope** (hf2q forward-path, no kernel): the concurrent path must keep per-slot KV ONLY in the slot-isolated `multi_seq_kv*` scaffold and must NOT write per-request KV back to shared `self.*`; SerialFifo (enters `self.*==None`) + the legacy single-seq path stay byte-unaffected. It is a **bug fix, not a degradation** (the write-back was always wrong for concurrency). Cross-request prefix-RESUME under continuous batching (per-slot / shared-tree) is a **separate optimization** evaluated at M5 vs peers — not a correctness blocker. Root-cause + fix-design in flight (lead-reviews design before implementation).

### 0.13 Queen-led milestone audit of the N=8 Phase F deliverable (2026-06-24) — VERDICT: SHIP-WITH-FIXES (fixes applied)

Executed the "spawn teams of queen-led ruflo swarms to tackle milestones" mandate as a genuine adversarial milestone gate (not theater): a `hierarchical-coordinator` **queen** (`audit-queen`) led a READ-ONLY team of 3 specialized worker auditors against the just-enabled N=8-default deliverable (branch `adr-040-phase-f-continuous-batching`, HEAD `074bb023`). Charter: no edits, no `cargo build`; tests + read-only bash only. Synthesized verdict: **SHIP-WITH-FIXES** — no correctness bug, no runtime data hazard; the "fixes" were honesty corrections to the ADR's own claims, now applied. Each worker's load-bearing finding, independently re-verified by the lead against source before acting (per mantra — never act on a subagent claim un-grounded):

- **Worker A — concurrency / peer-isolation: SAFE.** The historical shared-`self.dense_kvs`/`self.hybrid_kv`/`self.leg_hb_encoded` write-back collision (the §0.12 "MAJOR FINDING" panic at N≥2) is **GONE on the batched-body path** — `batched_body.rs` never calls the legacy `gpu_full_attn`/`forward_prefill` layer forwards and grep returns zero hits for all three shared-KV fields. All activation scratch is owned by the freshly-allocated, per-call `BatchedDecodeBuffers` (`batched_body.rs:47-108`, `[N,*]` row-major, disjoint `slice_view` per slot); per-slot KV writes land in disjoint `[n_seqs,nkv,cap,hd]` regions of `MultiSeqHybridKvBuffers`. The ONLY shared mutable state is `self.activations.sdpa_tmp` in the default (non-`HF2Q_BATCHED_FLASH`) per-slot flash loop (`batched_body.rs:696-718`); it is made safe by a WAW `barrier_between` (`:694-697`) that the mlx-native `ConflictTracker` resolves to a real `MTLBarrierScopeBuffers` barrier — **correct but it SERIALIZES the N per-slot flash dispatches** (they are not GPU-concurrent). So the N=8 throughput gain comes from batching everything *else* (MoE, projections, norms, KV-encode, head-norm/RoPE), NOT from concurrent SDPA. True per-slot `sdpa_tmp` (the `bufs.sdpa_tmp` already sized N× at `batched_body.rs:103-107`, used only by the batched-flash path) for genuinely-concurrent attention is the deferred **`iter-F-flashtmp`** M4 optimization — a performance note, not a safety issue. Lead-verified at the cited lines.
- **Worker B — byte-identity: GENUINE, and now PROVEN E2E through the batched body.** The audit's one caveat was that the E2E parity test `slot_aware_n4_per_slot_parity_vs_serial` runs whatever `HF2Q_BATCHED_BODY` the harness was launched with (default OFF → it covered the F1 per-slot loop, not the S2/S3 batched body). **Closed with evidence:** the lead re-ran the suite with `HF2Q_BATCHED_BODY=1 HF2Q_BATCHED_KVENC=1 HF2Q_BATCHED_ATTNPRE=1` + the real GGUF — `slot_aware_n1_byte_equivalent_to_serial_slot_aware` **ok**, `slot_aware_n1_matches_serial_slot_aware_ref` **ok**, `slot_aware_n4_per_slot_parity_vs_serial` **ok** (4 passed / 0 failed in 34.28 s; the throughput probe self-skips without `HF2Q_BATCHED_BENCH`). Worker B reproduced this independently (n1 7.22 s, n4 19.53 s). The N=4 per-slot parity IS cross-slot-isolation evidence (a leak would fail the per-slot `assert_genresult_byte_equal`), so it is meaningful, not tautological. `dispatch_dense_rowident` (`batched_body.rs:189-230`) is a genuine batched impl: quantized weights at `m=N≤MM_ROUTING_THRESHOLD(=8)` → one batched `mul_mv` (bit-identical per row); F32/F16 → per-row `m=1` (measured throughput-optimal), not a hidden serial fallback. **HONEST GAP:** there is no N=**8** byte-parity test — `slot_aware_n4` hard-codes `max_slots:4`. N=8 equals the exact `MM_ROUTING_THRESHOLD` dispatch boundary so routing is provably identical to N=4, but an N=8 parity pin is the tracked **`iter-F-n8parity`** follow-up.
- **Worker C — KV memory: figure was WRONG by ~10×, corrected.** The `engine.rs:841-856` comment claimed "8 slots × 32k = ~4.2 GB, ~100 GB headroom." Reality: the 25 sliding layers DO cap at the 1024 ring window, but the 5 global/full-attention layers allocate at `max_position_embeddings` (**262144**), NOT the operator's 32k request, via `layer_type_to_alloc_params(Full)=(false, max_position_embeddings)` (`kv_cache.rs:370`; passed from `self.config.max_position_embeddings` at `engine.rs:3199-3203` and `:3235-3239`). So at N=8 the global layers alone hold **~32 GB**; the hybrid scaffold is ~34 GB and up to **~45 GB** with the Phase-1 HB scaffold co-resident → total ≈ 16.4 GB weights + ~45 GB KV ≈ **62 GB, fits the 128 GB M5 Max with ~66 GB headroom** (not ~100 GB). **No OOM/UB path** — over-budget spawns fail CLOSED with an `alloc_*_kv_for_layer` `Result` error. This is **long-standing pre-Phase-F design** (falsifier-pinned), not a Phase-F bug; Phase F only doubled it by raising slots 4→8. **Comment corrected this commit.** **OPERATIONAL CAVEAT now documented:** the N=8 default is memory-validated for 128 GB only; ≤64 GB operators must lower `HF2Q_MAX_BATCHED_SLOTS`. Capping global-layer capacity at the operator ctx (making "8×32k" literal — ~4 GB global instead of ~32 GB) is the tracked **`iter-F-kvcap`** follow-up; it is a KV-allocator behavior change touching a falsifier-pinned helper + the N=8-default safety envelope, so it is **flagged for explicit user decision, NOT cowboyed** in this audit cycle.

**Net:** the production-default Phase F path is correctness-sound and ships on the user's 128 GB M5 Max. The audit produced 0 code-safety fixes to the default path and 3 honesty corrections — 1 applied here (the KV-memory comment), 1 now backed by re-run evidence (byte-identity through the batched body **at N≤4**), and follow-ups below. **`iter-F-n8parity` was then executed and CAUGHT A REAL BUG — see the post-audit finding immediately below; this is exactly the value of proving the shipped width instead of extrapolating it.**

#### Post-audit finding (2026-06-24) — `iter-F-n8parity` executed: shipped DEFAULT proven byte-identical at N=8; OPT-IN batched body DIVERGES at N=8 (root-caused + proven fix)

Added `slot_aware_n8_per_slot_parity_vs_serial` (the N=8 analogue of the N=4 parity pin: 8 distinct prompts, `SlotAware { max_slots: 8 }` — the shipped default width — each asserted byte-identical to its serial slot-aware reference). Running it falsified Worker B's "N=8 = `MM_ROUTING_THRESHOLD` boundary ⇒ identical" extrapolation. Two configs, decisive:

- **Production DEFAULT path (per-slot F1 loop, `HF2Q_BATCHED_BODY` unset): PASSES at N=8** (1 passed, 35.4 s) → the N=8 default flip (`b671dfe0`) is **proven byte-identical, not extrapolated. Ships. ✅** The new test is green in the normal suite and permanently pins this.
- **OPT-IN batched body (`HF2Q_BATCHED_BODY=1`): FAILS at N=8** (slot 1 diverged) though it passes at N=4. The batched body is opt-in and NOT the production default, so this is **not a production ship-blocker** — but it means batched-body byte-identity holds only **N≤4**, and the batched body must NOT be defaulted at N>4 until fixed.

**Root cause (proven, hypothesis-first, not guessed):** bisected to the BASE batched body (diverges with `HF2Q_BATCHED_BODY=1` alone; KVENC/ATTNPRE/FLASH off), then to the **batched MoE down projection**: at N=8 it dispatches `quantized_matmul_id_ggml` with `n_tokens = N×top_k = 64`, which exceeds mlx-native's `MM_ID_ROUTING_THRESHOLD = 32` (`quantized_matmul_id_ggml.rs:292,452`) and routes to the **`mm_id` grouped kernel**, whose reduction order is NOT bit-identical to the per-token `mv_id` path the serial reference uses (`batched_body.rs:925-939`). At N=4, `n_tokens = 32` stays on `mv_id` → identical. **Decisive falsifier confirmed:** re-running N=8 batched body with `HF2Q_MM_ID_ROUTING_THRESHOLD=128` (forces the down onto `mv_id`) makes it **byte-identical (1 passed)**. Consistent with the already-refuted MoE-dedup result (the `mm_id` grouped path is a -6% regression at N≤8, so there is no throughput reason to be on it for decode anyway).

**`iter-F-moe-mvid` — RESOLVED (2026-06-24, in-code fix shipped).** Added `quantized_matmul_id_ggml_mv` to mlx-native (commit `e40eee5`): a byte-identity variant that always routes to the per-token `mv_id` kernel, implemented with zero params-struct churn (private `quantized_matmul_id_ggml_impl(.., force_mv)` gated by `!force_mv &&` on the `mm_id` route; `pub fn` + Session-method wrappers). `batched_body.rs` now calls `quantized_matmul_id_ggml_mv` for both MoE gate_up and down `_id` dispatches, so the batched decode forward stays on `mv_id` for any N. Verified: `slot_aware_n8_per_slot_parity_vs_serial` through the batched body is byte-identical **with NO env override** (correctness no longer depends on `HF2Q_MM_ID_ROUTING_THRESHOLD`), and the full batched-body suite (`slot_aware_n1`/`n4`/`n8`) is **5 passed / 0 failed** at the new rev — the `mv` pin is a no-op at N≤4 (down was already `mv` there) and the fix at N≥5. hf2q git-dep bumped `81f83a1` → `e40eee5`. `mm_id` stays the prefill route (unchanged); it is a measured regression at N≤8 so forcing `mv_id` at decode width costs nothing. The opt-in batched body is now byte-identity-valid at the full N=8 default width.

**`iter-F-kvcap` — HISTORICAL, SUPERSEDED by §0.0 (2026-08-08).** The 2026-06-24 implementation divided full-attention context by `max_slots`. Its byte-identity tests proved address isolation only within the shortened capacity; they did not prove the operator contract that every agent retains full logical context. §0.0 replaces that allocation rule with full virtual capacity per slot plus one shared physical high-water budget. This paragraph is retained only as the provenance of the superseded decision.

**Remaining tracked follow-up (does not block the shipped default):**
- **`iter-F-flashtmp`** — switch the default per-slot flash to the N×-sized `bufs.sdpa_tmp` so the N attention dispatches run GPU-concurrent instead of WAW-serialized (a throughput lever; current serialized path is correct).

### 0.14 Production-scale validation campaign (2026-06-24) — measured throughput, e2e serve proof, and a NEWLY-CHARACTERIZED pre-existing prefill non-determinism

Driven by the "Tests==green is not the bar; the feature actually working correctly proven via testing is the bar" mandate. Three findings, all measured/falsified, not asserted:

**1. Measured throughput (probe `slot_aware_n4_batched_body_throughput_probe`, real GGUF, post `iter-F-moe-mvid`+`iter-F-kvcap`):**

| path | N=1 | N=4 | N=8 |
|---|---|---|---|
| DEFAULT (per-slot F1 loop) | 97.9 | 103.2 | 102.7 tok/s aggregate |
| batched body (no flash) | 91.8 | 151.5 | 170.3 |
| batched body + FLASH (full S2/S3) | 91.6 | 170.9 | **198.8** |

The **production default scheduler path is essentially FLAT** (97.9→102.7 — the time-sliced per-slot loop never amortizes). Only the **batched body** scales: **1.94× the default at N=8** (198.8 vs 102.7), 1.66× at N=4; FLASH adds ~17% at N=8 (so `iter-F-flashtmp`'s batched flash is worth it — and is byte-identical, see below). N=1 is 6% slower batched (fixed setup overhead doesn't amortize). This confirms the §0.1 thesis empirically: the win requires the fused `[N,hidden]` body, which is **opt-in, not the default** — so the throughput goal is NOT yet delivered in production.

**2. Full batched path (BODY+FLASH+KVENC+ATTNPRE) is byte-identical at N=1/4/8** (`slot_aware_n1`/`n4`/`n8`, 5/5) — so the single-dispatch batched flash (`iter-F-flashtmp` mechanism, via the already-allocated N×-sized `bufs.sdpa_tmp`) is correct, just off by default.

**3. Attempted AUTO-ENABLE (batched body default when `handles.len()≥2`) → REVERTED.** Although byte-identical in the controlled n4/n8 tests, the **`slot_aware_staggered_eviction_no_peer_perturbation`** test (the NORMAL continuous-batching case: same prompt at staggered max_tokens 5/50/200 + a 5th request refilling a freed slot) is **NON-DETERMINISTIC**. CRITICAL: it flakes on the **per-slot DEFAULT path too** (batched body OFF), so this is **pre-existing, NOT introduced by the batched body.** Measured rate (15 runs): **DEFAULT = 2/15 (~13%)**, temperature=0 greedy token flip.

**Root cause NOT yet established — and a prior attribution was RETRACTED (honest correction).** An initial falsifier (`HF2Q_SERVE_BATCHED_PREFILL=0` → 5/5 clean) was reported as confirming the *batched-prefill* path. That conclusion was **withdrawn on two independent grounds**: (a) statistically underpowered — 5/5 clean at a ~13% base rate occurs ~50% of the time by chance (and 0/15 still ~12%), so it does not discriminate; (b) a read-only code trace established that `HF2Q_SERVE_BATCHED_PREFILL` is read ONLY at `engine.rs:10478`/`:15353`, both in the **legacy SerialFifo HTTP `generate`/streaming** paths — it **never reaches the SlotAware worker**, which prefills via `prefill_seed` → `forward_prefill_with_soft_tokens_resume` (with an explicit per-request `kv_caches` reset). So that env cannot be the cause; the apparent fix was luck. It is **also NOT** the batched-decode `self.activations.sdpa_tmp` (that path is off when the batched body is off, yet the DEFAULT still flakes). The actual mechanism is **under active investigation** (`iter-F-prefill-determinism`): the test is unique in **slot REUSE** (the 5th request recycles the freed slot) + staggered eviction, so the leading hypotheses are (i) timing-dependent scheduler slot-assignment making a request's output depend on which slot it lands in, or (ii) incomplete per-slot state reset on slot recycle. Divergence-capture + a pre-`iter-F-kvcap`-commit A/B (is this a regression from kvcap, or longstanding?) are the next diagnostics — measure, don't guess.

**4. End-to-end serve validation (real `hf2q serve`, `--scheduler inflight-batched --max-slots 4`, real prompts, temp=0):** 4 CONCURRENT distinct prompts → `Paris` / `4` / `Red` / `east.` — all coherent, correct, clean `stop`. The feature genuinely works at production scale with real concurrent traffic; the staggered non-determinism does NOT manifest on real (confident-distribution) prompts, consistent with the §0.12 benign-prefill-delta finding.

**Decision (operator, 2026-06-24): FIX PREFILL-DETERMINISM FIRST, then flip the batched body to default.** The per-slot loop (deterministic across ALL scenarios) stays the default until `iter-F-prefill-determinism` lands; then the batched body (1.94×, byte-identical) becomes the default for the inflight-batched gemma4 hybrid path. `serve.sh` updated (max_slots default 4→8 — safe at ~22 GB after `iter-F-kvcap`; the stale ">4 rejected" comment corrected).

**Active/added follow-ups:**
- **`iter-F-prefill-determinism` — RESOLVED (2026-06-24, codex tag-team confirmed). It was a REAL pre-existing continuous-batching CORRUPTION bug, not a benign flake.** Empirical capture (24 runs) showed: 100% of the ~13-17% failures are the EARLIEST in-flight slot (`max_tokens=5`), GROSS corruption from token 1 (e.g. `left:" halaman 1-1"` vs correct `right:"\|_{**}**"`) — i.e. that slot intermittently attends to the WRONG KV, not a near-flat numeric flip. A/B confirmed PRE-EXISTING (HEAD 2/15 vs pre-`iter-F-kvcap` `cf4f3d42` 1/15 — indistinguishable), so no Phase-F deliverable introduced it. **Root cause** (lead + codex independently converged): the slot-aware prefill (`forward_prefill_with_soft_tokens_slot_aware`) and per-slot decode (`forward_decode_slot_aware_impl`) both mount a per-slot KV slice-view on shared `self.{dense,hybrid,leg_hb}_kv` and decode uses a **save-mount-RESTORE scope-guard**. In the clean n4/n8 path the saved "prior" is always `None`; but a request admitted **mid-stream** (the normal continuous-batching case) leaves a prefill-origin mount that each in-flight slot's decode RESTORES across ticks, which then poisons the next prefill's `if self.hybrid_kv.is_none()` write-back gate (`forward_prefill.rs:970`) → the earliest in-flight request decodes against the wrong slot-view and emits garbage. (This WOULD affect real staggered traffic; the earlier e2e looked clean only because its 4 requests were admitted ~simultaneously.) **Fix (2 lines, data-lossless — per-slot K/V lives in the persistent multi-seq scaffold, decode re-mounts fresh):** `clear_gemma4_self_mounts()` (a) immediately AFTER `prefill_seed` in `admit_gemma4_slot` and (b) at the TOP of every `decode_batch_gemma4` tick — enforcing the postcondition "`self.*` mounts are `None` at every admit/decode boundary" (the clean-n4/n8 invariant). **Validated:** clear-after-prefill alone took ~13%→~3% (1/30); BOTH clears → **0/40** `slot_aware_staggered_eviction`; n1/n4/n8 stay **5/5 byte-identical** (no regression). This unblocks `iter-F-batched-default`.
- **`iter-F-batched-default`** — flip the batched body to the production default (1.94× over our own baseline); gated on the batched-body determinism residual below.
- **`iter-F-flashtmp` — DONE; `iter-F-batched-determinism-residual` — STILL OPEN (honest correction of a premature "RESOLVED").** `iter-F-flashtmp` is real and committed (`259de677`): the batched-flash per-slot FALLBACK (`batched_body.rs` ~598-732, hit whenever staggered slots fail `same_bucket`) shared the global `self.activations.sdpa_tmp` reduce-scratch (codex #1, confirmed shared); it now reduces into a per-slot disjoint slice of the N×-sized `bufs.sdpa_tmp` — removing one real shared-scratch source AND delivering genuine per-slot concurrent attention. **BUT it did NOT resolve the determinism residual** — the commit's "RESOLVED" was based on a **statistically lucky 0/40** (the staggered flake rate is **timing-unstable**, which has been undermining small-sample validation). A larger sample post-fix: forced-batched all-on staggered = **8/60 (~13%)**. **So the batched body still has a ~13% staggered non-determinism from a source that is NOT yet pinned.** Audit result (this commit): `forward_decode_body_batched` + `lm_head_batched` now use **ZERO `self.activations.*` scratch** (all per-call `bufs.*`/fresh allocs + read-only norm/weights), and per-slot (same prefill + same scaffold) is 0/130 — so it is **NOT** shared scratch, **NOT** the prefill mounts, **NOT** the flash tmp, **NOT** KV-scaffold corruption. The batched forward is byte-identical for equal-progress (n4/n8, distinct prompt-lengths) yet flakes ~13% under STAGGERED async admission + mid-window eviction (changing N) + same-prompt slots. **DIAGNOSIS PINNED in §0.16 below.**

#### 0.16 `iter-F-batched-determinism-residual` — DIAGNOSIS PINNED (2026-06-25, HF2Q_DECODE_TRACE deterministic-replay harness)

The "~13% timing flake" is **NOT a timing flake**. Per-tick logit tracing (`HF2Q_DECODE_TRACE=1` in `decode_batch_gemma4` + a `[ROWDIFF]` probe in `batched_body.rs`, both committed as the diagnostic harness) shows the decode numerics are **100% deterministic and slot-index-dependent**:

- **Same prompt `[2,4,6,8]`, all 4 slots, equal positions** (`staggered_eviction` test): under the **batched body**, slot 0 emits one logit "flavor A" (pos4 top1=**20.0502**) while slots 1,2,3 emit "flavor B" (top1=**24.2322**), **byte-identical to each other AND byte-identical across a passing and a failing run.** Flavor A == the serial reference.
- Flavor A and B usually share the **same argmax** (greedy token), so the test usually passes; the ~13% is purely **(a)** which request the admission race drops into slot 0 (the serial ref is the slot-0/solo flavor) **×** **(b)** whether a small top1/top2 gap lets the A-vs-B magnitude delta flip one argmax within that request's budget. The "timing flake" was a *deterministic* slot-dependence multiplied by a *timing-dependent* slot assignment.

**The paradox (all verified, all simultaneously true):**
- **(A)** n4/n8 **per-slot-parity** with the batched body ENGAGED (confirmed 23 batched ticks), same prompt, equal progress: **ALL slots byte-identical to serial. PASS.** (So it is *not* simply "batch rows ≥1 are wrong" — here rows ≥1 match serial.)
- **(B)** `staggered_eviction`, batched body ENGAGED: slot 0 = serial flavor, slots ≥1 = a different flavor. **FAIL ~13%.**
- **(C)** `staggered_eviction`, **per-slot path** (default): ALL slots = serial flavor. **PASS (0/130).** (So the KV scaffold content written by staggered/solo prefill is read as flavor-A by the per-slot decode — the scaffold is *logically* correct.)
- Per-slot **bookkeeping is identical** at the divergent tick (`seq_position=4 ksl=5 cache_pos=4 max_ksl=5 same_bucket=true` for every slot — `[ROWDIFF]` verified). NOT a position/ksl/cache_pos bug. NOT eviction/varying-N (present at the FIRST equal-N=4 tick).

So the batched decode reads **flavor-A KV yet emits flavor-B for rows ≥1**, but **only under the eviction test's admission pattern (solo/staggered prefill), not under parity's (co-admitted) pattern.** Same code, same prompt, same bookkeeping — the **only** variable between (A) and (B) is admission TIMING / prefill grouping (parity co-admits ~together; eviction spawns 3 async tasks admitted as they arrive → each prefilled SEPARATELY, plus a freed slot reused by a 5th).

**Coverage gap that hid it:** NO test checked batched-body OUTPUT parity at N>1 under STAGGERED admission — `n8_per_slot_parity` uses the per-slot path; `n4_batched_body_throughput_probe` is throughput-only.

**Codex tag-team ranked mechanism hypotheses (independent, given the full paradox):**
1. *(top)* **Stale batch-shape / stride / scratch state in a batched decode sub-kernel, warmed by the prior solo `N=1` prefills and reused for the `N>1` decode with a too-weak cache key.** Row 0 (base address / offset 0) stays valid; rows ≥1 walk stale row-stride / scratch metadata → deterministic flavor B. Co-admitted (parity) warms the path with an `N>1`-compatible plan → flavor A. Per-slot decode keeps using the `N=1` shape the stale state was made for → fine. Explains all of (A)(B)(C) + row-0-correct + first-tick onset.
2. **Batched flash reads physical KV padding / TQ-HB block-metadata side regions that solo-prefill leaves in a different deterministic state than co-batched prefill** (per-slot decode only touches the logical `ksl` region; batched uses `max_ksl`/vectorized block loads).
3. **Batched MoE dispatch/reduce scratch contaminated by prior `N=1` prefills** (stale row count / offsets; row 0 accumulates correctly, rows ≥1 use stale lanes).

**Trigger bisection (2026-06-25, new test `slot_aware_n4_batched_body_same_prompt_parity_vs_serial`).** Same prompt in all 4 slots (so any slot-index flavor split shows as a non-prefix of the single serial ref), batched body forced on, varying the admission pattern:
- simultaneous N=4, equal budget → **PASS**
- staggered admission (40 ms/slot), equal budget → **PASS (3/3+)**
- single clean eviction (slot 0 short→freed→5th reuses it), uniform long peer budget → **PASS (7/7)**

So the residual is **NOT** same-prompt-alone, **NOT** staggered-admission-alone, **NOT** varying-N-by-join, **NOT** a single clean uniform-budget eviction. The live `staggered_eviction` test (which DOES fail ~13%) differs only by **DISTINCT per-slot budgets `[5/50/200/10]` → eviction CHURN** (multiple slots finishing + recycling at different ticks). That churn — not any single ingredient above — is the remaining trigger, consistent with codex H1 (stale batched-decode state inherited across the slot reset/reuse path). The new test is kept as a green regression guard for the same-prompt batched-body parity that `n4_per_slot_parity` (distinct prompts) structurally cannot cover.

**Falsifier still queued (codex's, for H1):** force a fresh batched-decode execution context before the first real tick after a peer eviction (cache-bust the kernel/graph/scratch plan with same N/layers/max_ksl, discard result). If flavor B vanishes → stale cached shape/stride/scratch from the reset/reuse path. If it remains → copy each slot's logical KV into a fresh canonical contiguous buffer before batched decode; if THAT fixes it → physical KV padding/metadata (H2). To get a reliable (non-13%) repro, assert at the LOGIT/flavor level (top1 magnitude) rather than argmax text, since flavor A↔B usually share the greedy token.

**Status / decision (superseded by §0.16-RESOLVED below):** the diagnosis above correctly pinned the *symptom* (deterministic slot-index logit split, row 0 == serial) but the codex H1 "stale execution state" hypotheses were ALL refuted by the op-level bisection — see the resolution.

#### 0.16-RESOLVED — ROOT CAUSE: batched lm_head softcap only covered row 0 (2026-06-25, FIXED)

Op-level bisection (`HF2Q_DECODE_TRACE` host-side row-diff of `hidden_rows` / `head.normed` / `head.logits` + a same-prompt N=4 falsifier `slot_aware_n4_batched_body_same_prompt_parity_vs_serial`) localized the split precisely and **refuted every earlier hypothesis**:
- NOT the batched body: post-ALL-layers hidden is **byte-identical** across rows (maxabs=0.0).
- NOT prefill / KV / admission / eviction-churn: same split appears with simultaneous N=4 same-prompt, no eviction.
- NOT a norm→qmatmul race, NOT the m=N qmatmul, NOT the NR2 kernel, NOT per-row-vs-batched: `head.normed` rows are **bit-identical** and forcing per-row m=1 (even in separate sessions, even feeding row 0's input to every row) still split — proving it is **downstream of the matmul**.
- **ROOT CAUSE — the final-logit softcap.** The softcap kernel (`mlx-native/src/shaders/softcap.metal`) self-limits with `if (id >= as_type<uint>(params[1])) return;`. The shared `self.activations.softcap_params` carries `params[1] = vocab_size` (the single-row count, initialized at `gemma4/model.rs:1441`). The batched head's logits buffer is `n*vocab`, so **only row 0 (`id < vocab`) was softcapped; rows ≥1 kept their RAW (larger) logits.** Row 0 == the serial reference (which softcaps its one row); rows ≥1 diverged. Confirmed by `HF2Q_SKIP_SOFTCAP` collapsing the split (all rows → identical RAW logits) and the fix collapsing it the other way (all rows → identical *softcapped* logits == serial).
- **Surfaced as the ~13% flake** because softcapped vs raw logits usually share the greedy argmax; only when a request landed in a slot ≥1 AND a near-tie argmax flipped did the output text diverge from the (softcapped) serial reference.
- **Affected BOTH decode paths.** The per-slot default and the batched body both call `lm_head_batched(n=N)`, so the "0/130 deterministic per-slot" default ALSO carried this latent defect (those runs simply never hit an argmax flip). Coherence was NOT as safe as believed.

**Fix (hf2q-side, `gemma4/batched_head.rs`):** allocate a per-call softcap params buffer `[cap, n*vocab]` and pass it to `dispatch_softcap` so every row is softcapped. The mlx-native kernel is correct (it honors `params[1]`); the caller passed the single-row count. **Validated:** the same-prompt N=4 falsifier now shows `head.logits` row-diff = 0.0 with all rows == the softcapped serial value; n1/n4/n8 parity stay byte-identical. Staggered-eviction flake re-run results recorded inline.

**Follow-up (codex-reviewed):**
- Prefill / single-row head paths (`forward_prefill.rs:2067`, `forward_prefill_batched.rs:3321`, `forward_gpu.rs:1940`) dispatch lm_head with `m=1` → `params[1]=vocab` is correct there. The tree-verify path already allocates its own `n_elems = tree_seq_len*vocab`. **Not affected.**
- `io_heads.rs` `per_position_argmax_from_hidden_batched_impl` (used by dflash/ngram multi-position verify) had the **same defect** (batched `[n,vocab]` logits softcapped with shared `params[1]=vocab` → only position 0). **FIXED** the same way (per-call `[cap, n*vocab]` params). Mostly benign for pure argmax (softcap is monotonic) but a real correctness bug if those logits are consumed beyond argmax.
- **Remaining (publish-gated):** mlx-native `dispatch_softcap` is a footgun — it already computes `n = input.element_count()` for the grid but trusts the caller's `params[1]` for the kernel bound. Harden it to derive `n_elements` from the buffer (or build params internally from the `cap` arg it already receives) so callers can't pass a stale single-row count. Deferred to the next mlx-native publish (hf2q pins `mlx-native = "0.9.3"` from crates.io).

#### 0.16-BATCHED-DEFAULT — `iter-F-batched-default` SHIPPED (2026-06-25)

With the §0.16 softcap root-cause fixed, the batched `[N,hidden]` decode body + its sub-features are now the **production default** (opt out with `HF2Q_BATCHED_BODY=0` / `HF2Q_BATCHED_ATTNPRE=0` / `HF2Q_BATCHED_FLASH=0`). The gates flipped from `== Ok("1")` to `!= Ok("0")` at `engine.rs` (`use_batched_body`) and `batched_body.rs` (`attnpre`, `use_batched_flash`). The original non-determinism that blocked this was NEVER the batched body — it was the lm_head softcap covering only row 0 (§0.16-RESOLVED), which affected the per-slot path too.

**Validation (the bar = feature working correctly over LONG real generations, not 5-token byte-equality):**
- n1/n4/n8 byte-equiv parity with NO env (the new default → batched path): **byte-identical to serial**.
- `staggered_eviction` under the new default: **0 fails** (was ~13%).
- **E2E long-generation coherence over HTTP (serve.sh config, max_slots=8, greedy):**
  - 8 concurrent SAME-prompt × 800 tok: every slot **byte-identical** to the single serial reference, text fully coherent start-to-finish (no repetition/garbage). Per-slot path AND batched path both pass; their references are identical.
  - 8 concurrent **DISTINCT** prompts × 600 tok (catches cross-slot contamination that same-prompt masks): every slot **byte-identical to its own serial reference** — zero cross-slot leakage over the full generation.
- **Throughput (8 concurrent distinct, 600 tok, same machine):** batched body **31.5 s** for 4800 tok = **152.6 tok/s aggregate** vs serial 56.5 s (≈**1.8×**); at 8× same-prompt 800-tok the batched body was **47.5 s vs the per-slot loop's 68.3 s (≈1.44×)**. Coherence AND speed.

The per-slot loop stays available via the opt-out (A/B + byte-equiv baseline).

**Re-measured the peer head-to-head under the new default (2026-06-25, fresh clean same-session, one engine at a time, idle, 200-tok gens, same prompt, aggregate tok/s):**

| N | hf2q (new default, batched) | peer `-np 8` | gap |
|---:|---:|---:|---|
| 1 | 74.6 | 88.4 | peer +18% |
| 4 | 146.3 | 218.4 | peer +49% |
| 8 | 163.0 | 266.8 | peer +64% |

hf2q's absolute numbers match §0.15's batched-body column (now shipping correctly + by default); the peer measured ~13% faster than §0.15 this session, so the **gap is real and if anything wider** than the §0.15 snapshot. The softcap fix was a *correctness* fix, not a throughput one — closing the speed gap is the next milestone (single-run N=1 is noisy; the N=1 gap reappearing vs §0.15's "~even" warrants a careful re-measure). **Coherence is now MET (byte-identical to serial over 600–800-tok concurrent generations, no cross-slot contamination); SPEED is the open gap.** Levers unchanged from §0.15: serve-layer overhead (~16%), batching-kernel efficiency (remaining per-slot loops in batched MoE/attention), and a fresh look at single-stream N=1.

#### 0.15 hf2q vs the peer head-to-head (2026-06-24) — MEASURED clean (idle, sequential, same GGUF/prompt/N, HTTP, 200-tok gens)

Operator-requested. Both via OpenAI HTTP API, gemma4-ara Q5_K_M, M5 Max, one engine at a time on an idle system. **Aggregate decode tok/s:**

| N concurrent | hf2q (batched body) | peer (`-np 8`) | gap |
|---:|---:|---:|---|
| 1 | 82.4 | 83.9 | ~even |
| 4 | 149.3 | 197.1 | **peer +32%** |
| 8 | 166.2 | 235.8 | **peer +42%** |

**HONEST BOTTOM LINE: the "match/beat the peer" bar is NOT met — hf2q is ~even single-stream but ~30-42% SLOWER at concurrency.** This **corrects the stale §0.12 "N=8 202 > peer N=4 200" line** (prior-session, not a clean head-to-head). The peer also scales better (2.8× N=1→8 vs our 2.0×).

**Gap decomposition (measure, don't guess — this REFUTES the "q8-K precision is the lever" guess):** since N=1 is at PARITY (82.4 vs 83.9), the gap is **NOT** per-token KV-bandwidth or single-stream efficiency (the F16-K vs q8_0-K byte difference does not show at N=1) — it is **batching/server efficiency** that only manifests under concurrency. Two measured sub-levers:
1. **Server overhead ~16%:** hf2q in-process batched probe = 198.8 tok/s @ N=8, but the HTTP server only 166.2 → ~16% lost in the serve layer (sampling/HTTP/real-prefill). Recoverable hf2q-side, not a kernel issue.
2. **Batching kernel efficiency ~18%:** in-process 198.8 vs peer 235.8 @ N=8 → the peer amortizes per-step better (our MoE routing + weighted-sum still have per-slot loops; attention/proj batching has headroom).
Caveats: (a) different KV quant (hf2q F16-K/TQ-HB-V 8-bit vs peer q8_0/q8_0) — a coherence/VRAM tradeoff, not pure speed; (b) coherence parity vs the peer NOT re-verified this session (throughput only); (c) the batched body still has the ~2.5% staggered determinism residual above.

**Next levers (in measured-priority order):** (i) close the ~16% serve-layer overhead (hf2q `serve` path); (ii) reduce remaining per-slot loops in the batched MoE/attention; (iii) only THEN evaluate a q8-K decode path (a coherence-affecting kernel change, and N=1 parity says it is not the dominant lever). All gated behind fixing the batched-body determinism residual first (operator: "fix determinism first").

#### 0.17 The throughput gap is PREFILL, not decode (2026-06-25, streaming-decomposed) — CORRECTS §0.15

The §0.15 "aggregate decode tok/s" numbers conflated prefill + decode (they divided total tokens by wall-clock, which on short 200-tok gens is prefill-dominated). A **streaming benchmark that separates TTFT (prefill) from pure inter-token decode rate** (median of N reps, same idle machine, same GGUF/prompt) shows a completely different decomposition:

| | hf2q decode | peer decode | hf2q prefill (TTFT) | peer prefill |
|---:|---:|---:|---:|---:|
| N=1 | **84–92 tok/s** | 83.9 tok/s | 335 ms | 156 ms |
| N=8 | **177–207 tok/s agg** | 198 tok/s agg | **2438 ms** | 322 ms |

- **DECODE IS AT PARITY** — hf2q ≥ the peer at N=1, ≈ the peer at N=8 (within run-to-run noise). The batched `[N,hidden]` decode body (now default) is competitive. The §0.15 "batching-kernel efficiency ~18%" lever was a **measurement artifact** of prefill bleeding into the decode number.
- **PREFILL IS THE ENTIRE GAP.** Two sub-causes, both measured:
  1. **No multi-sequence prefill** — the worker ADMIT loop (`engine.rs:5993`) calls `admit_gemma4_slot` → `prefill_seed` **once per request, sequentially**. `forward_prefill_batched.rs` batches *within* one sequence (per-layer, not per-token) but there is NO cross-slot prefill. 8 arriving requests ⇒ 8 sequential prefills ≈ 8 × ~300 ms = ~2.4 s, vs the peer's single batched multi-seq prefill (322 ms). This is the **7.6× N=8 prefill gap**.
  2. **Single-seq prefill ~2× slower per-token** — N=1 prefill 335 ms vs the peer's 156 ms for the same short prompt (~90 vs ~190 prompt tok/s). Independent of (1); helps every prefill.

**Direct prefill-compute measurement (`HF2Q_PREFILL_TIMING=1`, gated log in `prefill_seed`):** a 26-prompt-token request prefills in **~275 ms = ~94 prompt tok/s** (real compute, not HTTP/overhead — the cold first request is 456 ms, warm ~275 ms). The peer prefills the same at **~185 prompt tok/s** (its `timings.prompt_per_second`). Two confirmed root causes:
1. **The slot-aware prefill is PER-TOKEN.** ~275 ms / 26 tokens = **~10.6 ms/token ≈ one decode step per token**. A batched-per-layer prefill of 26 tokens would be ≈one forward pass (~40 ms), so this is ~7× slower than it should be. `forward_prefill_batched.rs` already implements batched-per-layer prefill (single-seq, the non-slot-aware path), but the slot-aware/serve path (`forward_prefill_with_soft_tokens_slot_aware`) does NOT use it — it processes tokens one at a time into the per-slot KV scaffold.
2. **Sequential across slots.** 8 slots × ~275 ms each = ~2.2 s (the N=8 TTFT), vs the peer's one batched multi-seq prefill (322 ms).

**Revised lever priority (measure-driven), tracked as `iter-G-prefill-batched`:** (i) **convert the slot-aware prefill to batched-per-layer** (writes all prompt tokens per layer in one `m=seq_len` pass into the per-slot scaffold) — ≈7× single-seq speedup, would make hf2q prefill *faster* than the peer per-token; (ii) **multi-sequence batched prefill** across pending slots (the 8× sequential → ~1 batched pass). Both must be byte-parity-validated against the per-token reference (mantra: prove correctness, like the §0.16 work). The decode path is NOT a priority — already at parity.

**Update (2026-06-25, partial impl + REFINED measurement):** routing the slot-aware prefill to `forward_prefill_batched` (gated `HF2Q_PREFILL_SLOT_BATCHED=1`, default-OFF) was implemented and measured. Findings that REFINE the §0.17 plan:
- **Short prefill is LATENCY-bound, not token-throughput-bound.** A 23-token prompt takes ~250 ms via BOTH per-token AND batched-per-layer (≈8 ms × 30 layers of kernel-launch/sync overhead; token count irrelevant). So **token-batching does NOT help short prompts** — and the short-prompt N=8 benchmark gap is therefore **NOT** closed by it. That gap needs **cross-slot batched prefill** (share the per-layer overhead across the 8 pending prompts), which is the real concurrency lever.
- **Token-batching is an ~18× win on LONG prompts:** a 902-token prompt prefills at **1727 prompt tok/s batched vs ~94 per-token** (≈18×). Real value for long-context / RAG / agents, single-stream.
- **BUT the mount-trick is NON-DETERMINISTIC even single-stream — REVERTED.** Decisive test: the SAME long prompt, alone, sequential, produced **run1 ≠ run2** with the mount-trick on. Root cause (isolated by testing): `forward_prefill_batched` ITSELF is deterministic (SerialFifo run1==run2 verified), so the bug is the **slot-aware mounting** — `forward_prefill_batched` is a single-seq function that does NOT honor the persistent per-slot scaffold's `seq_lens` cursor/reset masking, so it reads STALE KV left in the slot region by prior requests (the per-token resume path masks reads via the per-slot cursor; the batched path doesn't). The gated routing was **reverted** (a non-deterministic path, even gated, is a trap — mantra). A code NOTE at the revert site documents this.

**Revised iter-G plan:** (a) **cross-slot batched prefill** is the lever for the short-prompt concurrency benchmark (latency-bound → amortize the per-layer overhead across pending prompts) — the larger, higher-value build; (b) the long-prompt token-batching win needs a **purpose-built slot-aware batched prefill** (batch the per-token loop in `forward_prefill_with_soft_tokens_resume` with correct per-slot RESET + causal masking against the scaffold cursor — NOT a mount of the single-seq `forward_prefill_batched`), gated on a byte/coherence parity test. The mount-trick shortcut is proven non-viable. Both remain `iter-G`; default stays per-token (deterministic, coherent, shipped).

**Mount-trick non-determinism — kernel-level diagnosis (2026-06-25, 5 hypotheses tested, codex tag-team):** the batched-prefill mount diverges run1≠run2 single-stream. PINNED: the prefill **first token is deterministic** (e.g. `first_token=236776` both runs) and the first ~17 decoded tokens match — so the prefill forward/attention is correct; the divergence is in what the **decode later reads from the slot KV**, surfacing as bistable near-tie argmax flips ~token 18+. Refuted: stale-KV (zeroing the slot region didn't fix it ⇒ the uninit read is NOT the cache), concurrency (single-stream), async command-buffer race (`HF2Q_SYNC_PER_LAYER=1` didn't fix it), capacity-sized local scratch in the default path (grep-absent — only the gated xlen path has `f32_kv_scratch` sized by `capacity` at `forward_prefill_batched.rs:1988`). The variable is `layer_kv.capacity` = 32768 (slot-view) vs SerialFifo's request-sized `linear_capacity = seq_len + max_decode`; the default prefill flash reads `seq_len_k=seq_len` (bounded) with `kv_capacity` as stride. Remaining suspect: the **TQ-HB-V flash / KV-encode reading capacity-range uninitialized packed-V / norms metadata** at the 32768 cap. Pinning the exact op needs **GPU-buffer-level bisection** (dump the slot KV + per-layer SDPA output run-to-run, find first divergence — the technique that cracked §0.16). The fix is hf2q-side IF it's a capacity-vs-seq_len read bound in `forward_prefill_batched`, or mlx-native-side if it's in the TQ-HB flash kernel (validatable via a local mlx-native path-dep before any publish). This is the precise, scoped entry point for the iter-G continuation.

**Implementation approach for (i) — investigated 2026-06-25:** `forward_prefill_batched.rs` already does batched-per-layer prefill AND writes the production hybrid **F16-K + TQ-HB-V** format (`forward_prefill_batched.rs:449/466-496`) — the SAME layout as the per-slot `multi_seq_kv_hybrid` (`HybridKvBuffers`) scaffold. So the slot-aware prefill does NOT need a new kernel: slice-view-mount the per-slot scaffold region (at `slot_id * nkv*cap*hd` offsets) onto `self.hybrid_kv`, run the existing `forward_prefill_batched`, then restore — reusing the exact save-mount-RESTORE machinery the decode path already uses (`clear_gemma4_self_mounts`). The subtle correctness risks (and parity-gate targets): the single-seq `forward_prefill_batched` allocs `hybrid_kv` at its own capacity, while the scaffold capacity = `max_position_embeddings.div_ceil(max_slots)` (iter-F-kvcap) — the mount must honor the scaffold's per-slot capacity/stride exactly, and a new `slot_aware_prefill_batched_parity_vs_per_token` test must prove byte-identity to the current per-token reference before flipping. This is where bugs of the §0.16 class hide; it warrants its own focused iteration, not a tail-end change.

#### 0.18 iter-G slot-aware batched prefill — 3-investigation synthesis + codex-reviewed plan + determinism spike (2026-06-25)

Phase F merged to `main` (PR #2). iter-G continues on `adr-040-iter-g-prefill`. Three parallel read-only investigations (our admit/prefill path, our batched-forward n_seqs capability, the peer's multi-seq mechanism) + a codex plan review + a determinism spike now ground the build.

**What the investigations established:**
- **Admit loop is one-request-per-forward** (`engine.rs:6002`) and the slot-aware forward is **one-token-at-a-time** (`forward_prefill.rs:1121`). Two missing batching levels: within-prompt token batching AND cross-slot batching.
- **`forward_prefill_batched` is single-seq only**: every dim sized by scalar `seq_len`, FA hard-coded `batch:1`, one contiguous KV slab. **MoE routing/dispatch is already per-token / batch-agnostic** (`:2620-2752`) — zero change. **The hard chokepoint is attention**: mlx-native has NO varlen/cu_seqlens/block-diagonal FA; kernels are rectangular-uniform `[B,H,L,D]`.
- **The peer's mechanism**: shared cell pool + per-cell seq-id **bitset** + a KQ mask that ANDs `seq_has(cell,seq)` with causal `pos≤p1`. Block-diagonal isolation is *emergent from the mask*, not explicit regions. We already have **stronger** isolation (physically separate per-slot KV regions), so we don't need the bitset — we dispatch attention per-slot against each slot's own bounded KV.

**Design (Tier 1 — hf2q-only, NO new mlx-native kernel):** a purpose-built slot-aware batched prefill. Pack N prompts into one `[T=ΣLᵢ, hidden]` stream; batch the linear+MoE per-layer work ONCE (amortizes the latency-bound ~8ms×30-layer overhead §0.17 identified); attention as per-slot dispatches **bounded to each prompt's real `seq_len_k`** (using the RESUME FA dispatcher which supports the `h_kv*cap*d` slot stride, `q_offset_in_k=0`); per-slot KV write into each scaffold region; head gathers each seq's last row → N first tokens. Single-seq = N=1 case, so one fn covers iter-G(b) (long-prompt token batching) AND iter-G(a) (cross-slot, the N=8 lever). **Tier 2** (a block-diagonal/varlen FA kernel in mlx-native, single attention dispatch) is the later, bigger win if per-slot dispatch proves insufficient.

**Codex verdict: APPROVE-WITH-CHANGES.** Required: (1) positions must repack per-seq `[0..L0,0..L1,…]` not `[0..T)` (RoPE trap at `forward_prefill_batched.rs:700/1218/1231`); (2) the determinism gate must specifically cover the slot-capacity TQ-HB KV write, not just bounded attention; (3) for EQUAL-length prompts the existing rectangular FA can take `batch=N` via the **resume** dispatcher (`kv_capacity=cap` stride), collapsing the N attention calls; (4) missed traps — per-seq soft-token offsets, head gathers each seq's last row (not global `seq_len-1` at `:3251`), per-slot sliding-window masks, preserve `admit_gemma4_slot` scheduler/error semantics.

**Determinism spike (codex's highest-risk item, RAN — `tests/iter_g_hb_seq_determinism_spike.rs` in mlx-native):** isolates `dispatch_hadamard_quantize_kv_hb_seq` at the global-layer shape that actually reaches cap=32768 (head_dim=512, is_sliding=false; sliding layers stay at cap=1024 and are not the suspect). Two checks at cap=32768: (A) run-to-run determinism, (B) RMW-independence (output buffers pre-seeded 0x00 vs 0xFF — a written-region difference would mean the kernel reads its own uninitialized output). **RESULT: both PASS, `packed_mismatch=0, norm_mismatch=0`, at cap=32768 AND the cap=1024 control.** This **REFUTES the KV-write as the non-determinism source** — the write kernel is deterministic and a clean writer even at cap=32768. Combined with §0.17's refutation (zeroing the slot KV didn't fix it) and the verified stride-match (`hb_cap = hybrid_kv[layer].capacity` = 32768 on both the mount-write and the decode-read, realloc-guarded at `forward_prefill_batched.rs:480`), the mount-trick autopsy is now a dead end NOT worth chasing further: the path is abandoned.

**Decision (mantra-aligned): stop autopsying the abandoned mount-trick; build the purpose-built path with a decisive correctness gate.** The shipped per-token→decode path is deterministic; if the purpose-built batched prefill writes **byte-identical slot KV** to the per-token reference, decode is identically deterministic and the mount-trick's ghost is irrelevant. **Build order:** M1 = single-seq slot-aware batched prefill, gated on (a) byte-parity of written slot KV vs per-token reference, (b) run-to-run determinism, (c) first-token parity. M2 = extend to multi-seq cross-slot + admit-loop batching, gated on the §0.16 8-distinct-prompt coherence harness + N=8 TTFT vs the peer. Default stays per-token until each M-gate is green.

#### 0.19 PRODUCTION BUG FOUND: `flash_attn_prefill` is non-deterministic on long prompts (2026-06-25)

While validating the iter-G mount (gated `HF2Q_PREFILL_SLOT_BATCHED`) the disciplined ladder — hypothesis → isolated spike → code trace → codex pressure-test → E2E test — uncovered a bug **bigger than iter-G: the default production prefill is non-deterministic on long prompts.**

**E2E ladder (greedy, temperature=0, gemma4-ara Q5_K_M, real HTTP server):**
1. Short prompt (~60 tok in / 300 out): mount is **deterministic (run1==run2)** AND **byte-identical to production SerialFifo** at N=1 AND across **8 concurrent distinct prompts** — overturning the prior "kernel non-determinism" revert (which was measured against the wrong reference and on too-short prompts).
2. **Long prompt (398 tok in):** the mount is **NON-deterministic (run1≠run2)**. Crucially, **SerialFifo (the production default, `HF2Q_SERVE_BATCHED_PREFILL` on) is ALSO non-deterministic on the same long input** — so this is a **production bug, not a mount/slot/capacity issue.**
3. **Bisection (each step a single clean A/B):**
   - Per-token prefill (`HF2Q_SERVE_BATCHED_PREFILL=0`) on the long input: **DETERMINISTIC** → the bug is in `forward_prefill_batched` (PREFILL), not decode.
   - `HF2Q_NO_FA=1` (batched prefill via tensor-mm, no flash-attn) on the long input: **DETERMINISTIC** → the bug is in the **`flash_attn_prefill` FA kernel** (mlx-native), not matmul/MoE/norm.
   - mlx-native shader scan: **no atomic-float ops** in inference prefill kernels → the mechanism is an **uninitialized read / order-dependent reduction**, exposed only at **multi-tile `seq_len`** (deterministic single-tile at ~60 tok; non-det at 398).

**Significance:** greedy (temperature=0) decoding of any sufficiently long prompt on the **default** server is non-deterministic run-to-run — a direct violation of the "as coherent as the peer" bar. The per-token prefill path is the deterministic fallback. **Hypotheses TESTED (each a clean A/B), with results:**
- **codex pinpoint:** `flash_attn_prefill_d512.metal` loads V frags unguarded (`:941-944`) for the full 64-row chunk; the trailing partial chunk reads uninitialized memory past `kL`; scores are masked (P=0) but the P·V MMA does `0·V`, and `0·NaN=NaN` poisons the O accumulator. Plausible mechanism (D=512 = gemma4 global layers; D=256 uses `load_safe` zero-fill).
- **FIX TRIED — V/K/Q perm-buffer padding (pad+zero one 64-row chunk so OOB reads land on zeroed memory):** built + E2E tested → **STILL non-deterministic. V-OOB RULED OUT** as the (sole) cause. Reverted.
- **FIX TRIED — disable the Wave-2E tile-skip on D=512 (`HF2Q_NO_BLK_D512=1`, blk arg → None):** built + E2E tested → **STILL non-deterministic. tile-skip/`blk` RULED OUT.** Reverted.
- **Remaining cause:** D=512 (or possibly D=256) FA-kernel-INTERNAL — a threadgroup-memory race or read-before-write on the shared `so`/`ss` tiles, exposed only at multi-tile `seq_len`. Not yet isolated d256-vs-d512 (`HF2Q_NO_FA` disables both). **Next:** add `HF2Q_NO_FA_D512`-style per-head-dim toggle to isolate, then instrument the kernel (dump per-simdgroup `so`/`ss` run-to-run, or audit barriers in `flash_attn_prefill_d512.metal` specifically — codex audited only the D=256 kernel). Fix in mlx-native (path-dep validatable before publish).

**ISOLATION CONFIRMED (2026-06-25, `HF2Q_FA_LAYER_CKSUM=1` + `HF2Q_SYNC_PER_LAYER=1`, two server processes, synced per-layer residual FNV):** the first divergent layer input is **L06**, i.e. **L05's output is non-deterministic. L05 is `sliding=false` = the GLOBAL layer = head_dim=512 = the `flash_attn_prefill_d512` kernel** (globals = L05/L11/L17/L23/L29). This is the §0.16 buffer-bisection technique applied to prefill; it definitively rules in D=512 and rules out the D=256 sliding kernel. Static analysis of `flash_attn_prefill_d512.metal` traced every input/mask/accumulator path as correctly bounded (mask trailing-boundary slow-path at `:632-639`, causal `kb_lim`, `M`/`S` init, `so` zeroed via first-chunk `ms=0`) — the exact internal mechanism (a simdgroup-order / threadgroup-memory subtlety in the multi-chunk PV path) resists static analysis and needs GPU-value instrumentation or deep-research on known MSL flash-attention multi-chunk non-determinism patterns.

**Workaround available NOW:** `HF2Q_SERVE_BATCHED_PREFILL=0` (per-token prefill) is deterministic — a perf↓ but coherence-correct fallback. A narrower deterministic mitigation under evaluation: route only the 5 global (D=512) layers to the non-FA tensor-mm path (deterministic per the `HF2Q_NO_FA` A/B), keeping the 25 sliding layers on fast FA.

**FURTHER NARROWED — the bug is F16-SPECIFIC (2026-06-25):** `HF2Q_FA_F16=0` (the BF16 D=512 FA path, `dispatch_flash_attn_prefill_bf16_d512_with_blk`) is **DETERMINISTIC** on the long input; the default F16 path (`dispatch_flash_attn_prefill_f16_d512_with_blk`, kernel-migration step 3/4) is non-deterministic. So the defect is in the **F16 instantiation of `flash_attn_prefill_d512`** (`MaskT/T = half`) or the BF16→F16 staging cast — NOT the shared FA algorithm. Two prime F16-specific suspects in the kernel: (1) the half mask sentinel `(half)(-FLT_MAX/2.0f)` (`:635/:637`) **overflows to -inf** in F16 (half max ≈ 65504), violating the kernel's documented "finite-M sentinel" invariant that prevents NaN in `exp(score - M)`; (2) the fast-path mask read `*(device const bfloat2*)(pm[jj]+col0)` (`:630`) is a **bfloat2 reinterpret of an F16 mask** — a half-vs-bfloat bit-layout mismatch. Either could yield NaN/garbage that surfaces non-deterministically across chunks. **Immediate deterministic mitigation:** flip the default to `HF2Q_FA_F16=0` (BF16 D=512) pending the F16 kernel fix — gated on a coherence + speed re-check. A research pass is comparing the F16 path to the peer's `kernel_flash_attn_ext` source to pin the exact line + minimal fix in mlx-native.

**FIXED + VALIDATED (2026-06-25) — route global D=512 layers through tensor-mm by default.** Both D=512 FA paths are defective (F16 = non-deterministic multi-chunk; BF16 = enumeration-coherence bug), so neither can be the default. The codebase already had the iter-82 H62 routing (`route_through_nofa = use_no_fa && !is_sliding`) that sends only the global layers through the deterministic + coherent tensor-mm (NO_FA) path while keeping the 25 sliding D=256 layers on fast capped FA. The fix makes that routing **default-on** via `force_global_nofa` (opt out / re-enable the broken F16-D512 FA for kernel A/B via `HF2Q_GLOBAL_FA=1`), and allocates the NO_FA tensor-mm buffers accordingly (`forward_prefill_batched.rs`). **Validated:** the default (SerialFifo, batched prefill) on the 398-token long input is now **byte-identical run-to-run (deterministic)** and the output is coherent — the §0.19 production bug is CLOSED. The tensor-mm path is the mathematical reference (no FA precision tricks), so it also avoids the BF16 enumeration bug. Cost: the 5 global layers compute full-K tensor-mm instead of FA (a bounded prefill-only cost; sliding layers unaffected). **Refinement:** the routing is gated on `seq_len > 64` — the D=512 KV chunk is C=64, so seq_len ≤ 64 is single-chunk (F16 FA is deterministic there) and short prompts stay on F16 FA. This is REQUIRED: the tensor-mm `scores@V` matmul needs `K = seq_len ≥ 32` (errors below), so routing short prompts through tensor-mm would crash. Validated: 8 concurrent short distinct prompts (~15–30 tok) byte-identical to SerialFifo (no crash); long prompts (398 tok) deterministic via tensor-mm. **iter-G(b) re-enabled:** with `forward_prefill_batched` now deterministic, the gated slot-aware batched mount (`HF2Q_PREFILL_SLOT_BATCHED=1`) is deterministic + byte-identical to SerialFifo on LONG prompts too (was the blocker); re-applied in `forward_prefill.rs`. **iter-G(b) SHIPPED default-on** (opt out `HF2Q_PREFILL_SLOT_BATCHED=0`): validated byte-identical to SerialFifo across short/long × single/8-concurrent + deterministic; gives ~18× long-prompt slot-aware prefill (batched-per-layer vs per-token). Soft-token (vision) prefills auto-fall-back to per-token. This is the long-prompt single-stream lever; the N=8 SHORT-prompt benchmark lever remains iter-G(a) (cross-slot multi-seq prefill). **Follow-up (speed optimization, NOT a correctness blocker):** fix the F16-D512 FA kernel (agent's lead: the f32 `so`/`ss` frag-widening interacting with the half-input MMA path; `flash_attn_prefill_d512.metal`) so globals can return to FA. Until then the deterministic tensor-mm routing ships. iter-G is now UNBLOCKED (its batched prefill reuses `forward_prefill_batched`, which is now deterministic). **OPEN DECISION for the operator:** flip the default to per-token until the FA kernel is fixed (correctness-first, but slower long-prompt prefill), or keep batched + prioritize the kernel fix. This fix is **load-bearing for iter-G M2** (reuses batched FA compute). The iter-G mount stays un-applied until FA is deterministic. Determinism spike `tests/iter_g_hb_seq_determinism_spike.rs` (KV-write exonerated) remains valid.

#### 0.20 iter-G(a) cross-slot batched prefill — codex-approved plan + isolation spike (2026-06-25)

The N=8 SHORT-prompt prefill gap (hf2q 2438ms = 8 sequential prefills vs peer 322ms = 1 batched multi-seq pass). §0.17: short prefill is LATENCY-bound (~8ms/layer launch × 30 layers), so the lever is to process all N pending prompts in ONE forward pass, amortizing the per-layer launch overhead once.

**Design (block-diagonal mask — reuse existing machinery, NO new attention kernel).** Mirroring the peer's unified-batch design (investigation 3): concatenate N prompts into one flat T=ΣLᵢ stream; per-sequence isolation is enforced ENTIRELY by a BLOCK-DIAGONAL causal additive mask (query i attends key j iff same-seq AND causal in per-seq positions). Our FA (D=256 sliding) and tensor-mm (D=512 global, §0.19) attention paths both consume an additive mask with `do_causal=false`, so a block-diagonal mask isolates sequences with the EXISTING kernels. Linear+MoE are per-token / batch-agnostic (unchanged). KV is written per-slot (N copy dispatches, per-seq `dst_seq_pos_start=0` + local offset, `n_copy_i = Lᵢ.min(cap)`). Head gathers each seq's last row → N first tokens. Admit loop drains up to n_free_slots pending prompts → one multi-seq prefill → install N slots.

**Codex review: APPROVE-WITH-CHANGES.** Confirmed feasible — the prefill FA dispatches pass `do_causal=false` (additive mask owns causality; `forward_prefill_batched.rs:1899/1926/2191/2211`) and the tensor-mm `scale_mask_softmax` just adds the mask (no causal flag). Required changes: (1) a NEW block-diagonal mask builder (the existing `build_sdpa_mask_bf16` only knows one global sequence); (2) keep `do_causal=false` as a hard invariant; (3) per-seq sliding windows from per-seq positions; (4) per-seq KV copy + n_copy + head gather; (5) a SIBLING `forward_prefill_batched_multi_seq` (T-sized scratch) — do NOT extend the 3000-line single-seq fn; (6) batch-admit error handling (admit+reset all slots first; on failure release all + error each reply; exclude soft-token requests).

**SPIKE PASSED (highest-risk item, `mlx-native/tests/test_flash_attn_prefill.rs::iter_g_a_block_diagonal_mask_isolates_sequences`):** two prompts (L1=10, L2=14) concatenated to T=24, run through the real `flash_attn_prefill_bf16_d256` with a host-built block-diagonal mask — each sequence's output is **BYTE-EXACT (maxdiff=0.0)** to running it alone, including the adversarial case where seq 2's queries see seq 1's keys at lower global positions (correct isolation requires the block structure, not global causality). The core mechanism is proven; no new attention kernel needed.

**Remaining build (the orchestration):** the sibling `forward_prefill_batched_multi_seq` (block-diagonal mask builder + per-seq positions + per-slot KV write + N-token head) + the admit-loop batching, gated behind a flag with the parity gates (per-slot KV byte-parity vs single-seq; 8-distinct E2E byte-identical to SerialFifo; N=8 TTFT vs the peer). The hard mechanism (mask isolation) is de-risked; this is mechanical multi-seq bookkeeping.

**IMPLEMENTATION STATUS (2026-06-25, branch `adr-040-iter-g-prefill`):** the forward path is BUILT and gated behind `MlxModelWeights::multi_seq_prefill: Option<MultiSeqPrefillState>` (4 deltas in `forward_prefill_batched`, all `.is_some()`-gated → single-seq BYTE-UNCHANGED, regression-proven by `slot_aware_n8_per_slot_parity_vs_serial` still green) + the `forward_prefill_batched_multi_seq` wrapper + `build_slot_view_hybrid` helper.

- **ROOT CAUSE found + FIXED (a host→GPU mask-buffer issue, not in the original plan):** a CPU-written final mask buffer (`alloc_buffer` + `as_mut_slice`) is **NOT reliably read** by the downstream FA / F16-cast / blk consumers — even though its bytes are CPU-readback-correct and `pf_positions`-style host writes work as kernel ARGS. The producing kernel MUST run on the GPU. Fixed with a NEW mlx-native GPU kernel `build_block_diagonal_sdpa_mask_bf16` (`flash_attn_prefill_mask_fill_blockdiag_bf16`) that builds the `[T,T]` block-diagonal mask from host-written `pf_seq_id` + `pf_positions` (= per-seq local pos) kernel args. Mask bytes verified byte-exact (`mlx-native iter_g_a_gpu_block_diagonal_mask_values`, seq_lens=[3,4,2]).
- **N=1 isolation PROVEN byte-identical** to single-seq for BOTH global paths (F16-FA short ≤64 and tensor-mm long >64): `iter_g_a_multi_seq_prefill_first_token_isolation`.
- **N>1 KNOWN-RED — orchestration CORRECT, the D512 FA kernel is the blocker (fork-bisected `aaca098b`, refined by the N=8 BF16 matrix).** The orchestration (GPU mask + per-seq positions + KV scatter + N-row head) is byte-correct: N=1 exact; N=8 BF16 tensor-mm = 7/8 byte-exact. The residual divergences are ALL in the **attention kernels' handling of block-diagonal masks** (the mask buffer is verified byte-exact):
  - **F16 FA (D256 sliding + D512 global):** sequence-offset-NON-invariant with block-diagonal masks — same kernel family / root as §0.19 + task #19 (F16 simdgroup-MMA fragment path). BF16 FA isolates at small N but not the whole matrix.
  - **BF16 D512 FA:** the §0.19 enumeration-coherence bug → WORSE isolation (3/8) when forced (`HF2Q_GLOBAL_FA=1`).
  - **tensor-mm globals (default T>64):** CLOSEST (7/8). The 1/8 miss is **FP-accumulation over MASKED columns** — the matmul sums all T key-columns (cross-seq masked to 0 weight, but still accumulated in a different order than the per-seq single-seq sum) → a near-tie argmax FLIP. This is **fundamental to matmul-based attention**: it cannot be byte-identical to per-sequence attention.
  - **CONCLUSION:** only an FA kernel that *skips* masked tiles (online-softmax `continue` on `blk=0`) can be byte-identical to the per-seq path; matmul cannot. So **iter-G(a) byte-identity REQUIRES fixing the D512 FA kernel** — this **converges task #19** into the iter-G(a) critical path.

  **RESOLVED (2026-06-25, mlx-native cb9806c + 7098cc5):** ROOT CAUSE was NOT F16 MMA offset-non-invariance (the F16 D256/D512 kernels isolate byte-exact with a clean block-diagonal mask — proven by the kernel-level repro `iter_g_a_f16_block_diagonal_isolation_repro`). It was the **blk tile-skip classifier** (`flash_attn_prefill_blk.metal`): it mapped ONE mask column per simd lane (`col = tile_k_start + tiisg`) with NO stride loop, so with NW=32 lanes it covered only the first 32 columns. D=256 (BK=16) was fine, but **D=512 (BK=64) never examined columns 32-63** → a fully-inside tile whose first 32 cols are all-attended but whose cols 32-63 hold masked cells was misclassified `res=2` (all-attended) → the D=512 main kernel SKIPPED the mask-add → cross-seq leakage on multi-chunk (kL≥64) block-diagonal masks, and (single-seq) attend-the-future on causal-diagonal-straddling tiles = **the §0.19 D512 non-determinism**. FIX: stride the classifier over all BK columns (`for col=tiisg; col<BK; col+=NW`); D=256 byte-unchanged. Validated: kernel repro + GQA repro byte-exact, full `test_flash_attn_prefill` green (58 ok).
  - **POST-FIX: multi-seq prefill is BYTE-IDENTICAL to single-seq, 8/8, in F16 when every sequence offset is C=64-aligned** (proven: 8×64-token prompts → 8/8, and AUTOMATICALLY — `force_global_nofa` exempts `multi_seq_prefill.is_some()` so multi-seq globals route to the blk-fixed F16 FA, no env override). slot_aware_n8 single-seq parity green.
  - **RESOLVED (MEASURED, not inferred) — it was NEVER leakage; it is the benign §B1 FP gap + the F16 §0.19 heisenbug.** The earlier "within-chunk leakage / 3-4/8 fail" calls were a MISDIAGNOSIS (FNV-hash comparison can't distinguish a 1-ULP wobble from reattention). Three independent measurements settle it:
    1. **Content-invariance (decisive):** with `HF2Q_BISECT_ASEED`, sequence B's first token = 103997 whether neighbor A's content is token 125 or 237482 — **B is byte-INVARIANT to A's content** → no cross-sequence information leak. The N=8 `iter_g_a_bf16_determinism_isolation_gate` confirms all 8 seqs are invariant to batch-mates' content (lengths/positions held).
    2. **Magnitude (`ss` added to ROWCK):** at the first divergent layer (L01, sliding) single-B vs multi-B hidden **energy is identical to ~6 significant figures (~1 ULP)** — a benign FP wobble, not reattention (L00 is byte-identical).
    3. **Determinism:** BF16 multi-seq is **20/20 byte-identical run-to-run**.
    So the multi-seq prefill ISOLATES CORRECTLY. The "N/8 mismatch vs single-seq" is the **benign batched-vs-serial FP gap (§B1/AC4=(b))** flipping near-tie argmaxes — it grows with N (2-seq batches are 2/2 exact; 8-seq ~4/8) and is the SAME class the team already ruled "not a correctness blocker." **F16 additionally has the genuine §0.19 non-determinism** (run-to-run differs — the real defect, still uncracked) so multi-seq routes through **BF16 FA** (`use_fa_f16 = multi_seq_prefill.is_none()`), which is deterministic + leakage-free + coherent. **DECISION:** ship BF16 for the batched prefill; the bar is determinism + no-content-leakage (both GREEN), not cross-mode byte-identity. The §0.19 F16 crack remains a tracked follow-up (would let multi-seq use F16 + return single-seq globals to F16 FA for speed).
  - **iter-G(a) COMPLETE (admit-loop delta 5 shipped, 2026-06-25, hf2q HEAD 1aaa14ca).** The SlotAware admit loop now batches greedy text requests into ONE multi-seq prefill (`admit_gemma4_slots_batched`), gated `HF2Q_CROSS_SLOT_ADMIT=1` (opt-in) + capability (hybrid regime / scaffold present / no xlen); default OFF → admit phase BYTE-UNCHANGED. `Gemma4DecodeState::prefill_seed` was split → `from_first_token` (state construction) so the batched path reuses the identical sampler/grammar/tool-call/reasoning/EOS logic. Greedy-only (multi-seq returns per-seq argmax, not logits; codex-flagged); sampling/soft-tokens/max_tokens==0 stay on single admit. codex APPROVE-WITH-CHANGES, both applied (from_first_token takes prefill_duration; capability-gate before reserving). **VALIDATED:** `slot_aware_n8_per_slot_parity_vs_serial` + `slot_aware_staggered_eviction` GREEN (default path + refactor byte-unchanged); `iter_g_a_batched_admit_e2e_and_ttft` → 8 concurrent greedy requests all complete, batched admit fired (all 8 in ONE forward), **TTFT 8-concurrent max_tokens=1 = batched-ON 183 ms vs sequential-OFF 564 ms = 3.09× speedup**. iter-G(a) = forward (block-diagonal mask + blk-fix + BF16) + admit loop + E2E + measured TTFT win — DONE. Remaining ADR-040 follow-up: §0.19 F16-FA determinism crack (task #19, non-blocking speed lever); flip `HF2Q_CROSS_SLOT_ADMIT` default-on after a soak (user's ship call); mlx-native 0.9.4 release + repin before main-merge.
  - Diagnostics: `HF2Q_ITERGA_N8=1` (8-prompt matrix), `HF2Q_CKSUM_PERSEQ=1`+`HF2Q_SYNC_PER_LAYER=1`, `iter_g_a_bisect_offset`, mlx-native `iter_g_a_f16_block_diagonal_isolation_repro` / `iter_g_a_f16_d512_gqa_block_diagonal_isolation`.

#### 0.21b DECODE LEVER FOUND + VALIDATED — mul_mv_ext weight-amortization (2026-06-26)

Through 8 measurement-driven refutations the N=8 decode gap (197 vs peer 291 t/s, GPU-work bound) was localized to the quantized **mv kernel reloading the weight per output column at m>1**: `bench_f3_decode_mv_vs_mm` m-sweep shows lm_head mv 1038µs@m=1 → 5343µs@m=8 = 5.15× (weight ≈470MB reads once in 0.86ms). VERIFIED the peer's `kernel_mul_mv_q6_K` ALSO reloads (r1=tgpig.y, per-column) — the peer instead routes decode `ne11=2..8` to **`mul_mv_ext`** (`r1ptg` src1 columns/threadgroup → weight read ONCE; ggml-metal-ops.cpp:2079-2133). mlx-native already HAS `mul_mv_ext` (Q6_K/Q8_0/Q4_0/Q5_K kernels + parity tests, ADR-022 Phase 4). Wired `quantized_matmul_ggml` routing to use it at m∈[2,8] (mlx-native `7d69ef1`).

**MEASURED: `HF2Q_DECODE_MV_EXT=1` → N=8 decode 197 → 245 t/s (+24%, toward the peer's 291).** The weight-reload gap is real and this closes a big chunk of it. **DEFAULT OFF** (byte-identity bar): `mul_mv_ext` is NOT yet bit-identical to `mv` in the gemma4 model — `slot_aware_n8_per_slot_parity` FAILS even for the unit-test-passing types (the `adr_022_phase4` mv_ext parity tests use fp-tolerance, not bit-exact; Q6_K mv_ext has NO parity test). Default path is BYTE-UNCHANGED (parity green). **FOLLOW-UP to earn the full decode win + ship on-by-default: make the `mul_mv_ext` kernels (esp. Q6_K — gemma4 gate_up/lm_head, the biggest share) BIT-EXACT to `mv` for the model shapes, then flip the default.** This is the last lever for decode parity, now found + quantified + half-built (the routing + the +24% are proven; the bit-identity hardening remains).

#### 0.21c BIT-IDENTICAL DECODE LEVER — purpose-built Q6_K `mvN` column-amortizing kernel (2026-06-26)

§0.21b's `mul_mv_ext` earns +24% but is NOT bit-identical, so it stays default-off. This iter builds a **bit-identical** weight-amortizing Q6_K mat-vec so the win can ship default-on without a coherence tradeoff. New kernel `kernel_mul_mv_q6_K_f32_mN_r1_{2..8}` (mlx-native `a4ab924`, branch `adr-040-iter-g-spikes`): amortizes the weight read/dequant across R1 src1 **columns** (the batched-decode m axis), the column-analogue of `nr2`'s row-amortization.

**HEADLINE (controlled, trustworthy signals): per-kernel GPU-busy 1.5–1.75× faster, BIT-EXACT (byte-equal spike GREEN + model parity GREEN in debug).** The kernel is real and proven bit-identical to the model's actual serial decode path (`nr2`). The end-to-end N=8 wall-clock effect is positive but **noise-limited** and not a clean headline number — see "E2E" below. NOT "+6.5%" / not "+12.4%": the lower-variance controlled measurement (per-kernel GPU-busy + bit-exactness) is the load-bearing result, exactly what a 1.5–1.75× speedup on an ~11–30% Q6_K share of the decode step (MoE experts are Q5_K via the untouched `mv_id` path, which dominates) predicts for the aggregate.

**Bit-identity target = `nr2`, NOT plain `mv`.** Key finding while building: `kernel_mul_mv_q6_K_f32_nr2` (the gemma4 model's **default-on** serial decode kernel) is itself **NOT byte-equal to plain `mv`** — it caches `yl[16]` and reads `yl[]` as the multiply operand, which flips the Apple-Metal FMA-contraction decision vs plain mv's direct `y[]` (measured: a 1-ULP drift at e.g. n=1024). Cloning plain mv FAILED model parity (slot 5 text diverged); cloning `nr2`'s exact per-row block body (same `yl` cache, operand form, array `sumf[]`, `short` indexing — only iterated over R1 columns instead of nr0=2 rows) → GREEN.

**Validation (runtime source-compile path; see caveat below):**
- **SPIKE byte-equal GREEN** — `tests/adr_040_q6k_mv_mN_byte_parity.rs` GPU `u32 to_bits()` compare, 0 mismatches for ALL R1∈{2..8} at all real gemma4 Q6_K shapes (k=2816, n∈{1024,2048,2112,4096,8192}), single-tile AND adaptive column-tiled paths.
- **MODEL PARITY GREEN (debug, shipping default path)** — `HF2Q_BATCHED_BODY=1 HF2Q_DECODE_MVN=1 slot_aware_n8_per_slot_parity_vs_serial` passes bit-exact in a debug build. `HF2Q_BATCHED_BODY=1` is the DEFAULT behavior (batched-body is default-on; `=0` opts out — `engine.rs:6758`). In RELEASE it flakes — but so does the baseline with mvN OFF on that same default path (see ⚠️ below): a pre-existing release-timing batched-body non-determinism in the shipping default, not an mvN defect.
- **SPEED (per-kernel GPU-busy, lm_head N=4096 K=2560)** — mN adaptive vs nr2: **1.48× (m=2) → 1.75× (m=8)**. Adaptive column-tiling (m=8→4+4, 7→4+3, 6→3+3 via `BufferWithOffset`) dodges a register-spill cliff that hit single-tile R1≥6 (`yl_c[R1][16]` spills past R1≈5 — measured 0.2× before tiling). CAVEAT on representativeness: this isolated bench used a large n=4096 (many threadgroups → occupancy not the bottleneck), but the model also routes mN at the small-n attention/MLP projections (n=1024/2048/2112, k=2816) where the `yl_c[R1][16]`+`sumf[nr0][R1]` footprint (~4× nr2's regs) can cut occupancy and erode — or invert — the win. This is the leading hypothesis for why the E2E effect is small/noisy and a future occupancy-aware rework (cache only the per-block weight dequant, stream Y per column; re-prove bit-identity) is the obvious next lever.

**Routing:** `HF2Q_DECODE_MVN` (default OFF) routes Q6_K decode m∈[2,8], k%256==0 → `dispatch_mv_q6k_mn_adaptive` (mlx-native). Beside the existing `HF2Q_DECODE_MV_EXT` gate; default unchanged/byte-exact until the end-to-end throughput receipt is taken single-tenant.

**E2E N=8 throughput — positive but NOISE-LIMITED (RELEASE build, single-tenant).** Measured `slot_aware_n4_batched_body_throughput_probe HF2Q_BENCH_N=8` (1024 tok), full env (`HF2Q_BATCHED_BENCH=1` + GGUF + `HF2Q_SPEC_DECODE_MAX_BATCHED_SLOTS=8` + `HF2Q_BATCHED_BODY=1`):
- Counterbalanced ×8 (order 1·0·0·1·1·0·0·1): MVN=1 mean 178.4 t/s vs MVN=0 169.4 → **+5.3%** (steady-state, excluding the seq-1 cold-start round, **+10%**).
- Interleaved ×3 (MVN-first): **+15–20%/round**.
- **The config effect (+5 to +15%) is SWAMPED by run-to-run variance of ±14%** (153–196 t/s thermal/warmup arc on this reload-per-run harness). A back-to-back baseline-then-MVN pair can read either sign (a debug pair even showed MVN *slower*); the E2E wall-clock on this harness cannot cleanly resolve a 5–15% effect.
- A precise E2E headline needs a **lower-variance harness**: warmup-discard + many iterations + thermal control, OR GPU-busy-per-kernel-category vs wall-clock attribution (rather than reload-per-run aggregate wall-clock). Until then, the controlled per-kernel 1.5–1.75× + bit-exactness is the result to cite, NOT a single E2E percentage.
- Measurement note: DEBUG builds mismeasure decode badly (baseline ~122 t/s vs release ~196) because decode is CPU-encode-bound (~1971 dispatches/step) and unoptimized Rust host-encode dominates — ALWAYS measure decode throughput with `--release`.

**⚠️ [SUPERSEDED by §0.21c-track2 below — RESOLVED.** The "INDEPENDENT of mvN / baseline flakes identically" claim here was WRONG: the default mvN-off path is clean in release (6/6); the apparent baseline flake was a rare §0.19 one-off. The real cause was the non-retained concurrent Metal encoder (root-caused + fixed in §0.21c-track2). The original text is retained below for history.]** ⚠️ OPEN — release-mode N=8 parity flake on the SHIPPING DEFAULT path, PRE-EXISTING and INDEPENDENT of mvN — POSSIBLE COHERENCE BUG IN PRODUCTION: `slot_aware_n8_per_slot_parity_vs_serial` is bit-exact in DEBUG (both `HF2Q_DECODE_MVN=0` and `=1` GREEN) but **FLAKES in RELEASE for BOTH** — different slot each run, ~40–66% fail (baseline FAIL(slot1)/FAIL(slot4)/PASS; MVN FAIL(slot5)/FAIL(slot1)/PASS). The **baseline flakes identically with mvN OFF**, so it is NOT an mvN defect — the kernel's bit-identity to nr2 is proven deterministically at the GPU level (`adr_040_q6k_mv_mN_byte_parity`, u32 to_bits) and in DEBUG parity.
  - **This IS the shipping default, not an opt-in path.** `use_batched_body = HF2Q_BATCHED_BODY != "0" && hybrid.is_some()` (`engine.rs:6758`): the fused batched-body path is **DEFAULT-ON** (flipped in iter-F-batched-default, 2026-06-25); it runs with `HF2Q_BATCHED_BODY` UNSET or `=1`, and is opted OUT only by `HF2Q_BATCHED_BODY=0` (the per-slot F1 loop, the potential coherent fallback). The runs above used `=1`, i.e. the default behavior — so a release flake here means PRODUCTION N=8 may be non-deterministic, which is bar #1 (coherence). Lead is verifying release default (batched-body) vs `=0` per-slot opt-out on the GPU.
  - **Likely root cause = decode-body concurrency, NOT the §0.19 prefill heisenbug:** the test's prompts are 2–5 tokens (single-chunk, seq_len≤64) where F16 FA is documented-deterministic (`forward_prefill_batched.rs:387`) and multi-seq prefill is BF16 (deterministic) — so §0.19 multi-chunk FA should not be triggerable here. The test races 8 tokio tasks through one shared `SlotAware{max_slots:8}` engine; the leading hypothesis is timing-dependent slot-interleave / admission ordering in the batched-body decode, surfaced by release-build scheduling (a new decode-body determinism item, distinct from task #19's prefill heisenbug).
  - **Gate before default-on:** this release-mode batched-body determinism must be green-in-release before flipping mvN default-on — but that gate blocks the batched body in general (the shipping default), not mvN specifically; mvN is bit-exact regardless.

**THE gate to flip `HF2Q_DECODE_MVN` default-on:** the byte-equal spike (`adr_040_q6k_mv_mN_byte_parity`) must be verified under the **PRECOMPILED metallib** on a Metal-toolchain (Xcode) host. This machine has CommandLineTools but not full Xcode (`xcrun metal` absent), so `build.rs` emits an empty `default.metallib` and ALL kernels — mvN and every existing one — run via runtime source-compile; the precompiled-metallib codegen leg is therefore UNVERIFIED here (not skipped — the kernel registers identically to nr2/mv_ext, so it will compile via the same `[[host_name]]` instantiation the metallib build already handles; it just hasn't been bit-checked on that path). Until that verification, default stays OFF.

**Caveats / open items:** (1) The release-mode N=8 parity flake (⚠️ above) gates green-in-release for the whole batched body (baseline included), independent of mvN — task #19. (2) Q8_0 `mN` analogue = phase-2 (gemma4 has a Q8_0 lm_head/MoE-down path); NOT half-wired — Q6_K ships complete and standalone.

#### 0.21c-track2 ROOT-CAUSE + FIX of the mvN release flake — mlx-native held the concurrent Metal encoder via a non-retained (autoreleased) handle (2026-06-26)

**SUPERSEDES the ⚠️ above.** The §0.21c "⚠️ release-mode N=8 parity flake — possible coherence bug in production, INDEPENDENT of mvN" framing was PARTIALLY WRONG and is corrected here. After Xcode 26.6 + the Metal Toolchain were installed (so `xcrun metal -O3` works and the precompiled `default.metallib` is real, 3.13 MB / 127 shaders), the flake was re-characterized and root-caused.

**Corrected picture:**
- The DEFAULT path with mvN OFF is CLEAN in release (6/6, -O3). The "baseline also flakes" observation that motivated the "independent of mvN" claim was a rare ONE-OFF (the documented §0.19 F16-FA prefill heisenbug, task #19), not a per-run baseline flake. So the mvN-on flake is mvN-surfaced, not a separate pre-existing baseline bug.
- mvN-on flaked ~1/3 (runtime-compile) / ~1/20 (-O3) of `slot_aware_n8_per_slot_parity_vs_serial` — a near-tie argmax flip from the softcap reading STALE lm_head logits.

**ROOT CAUSE (codex-diagnosed, then empirically confirmed): the concurrent compute encoder was NOT retained.** `CommandEncoder` (mlx-native `encoder.rs`) stores `active_encoder: *const ComputeCommandEncoderRef` — a borrowed raw pointer to the object returned by `compute_command_encoder_with_dispatch_type(MTLDispatchTypeConcurrent)`. That object is AUTORELEASED, not owned (metal-rs `commandbuffer.rs` warning / gfx-rs/metal-rs#128: the method is not `new`/`alloc`/`create`, so it returns +0). Held across many Rust calls, an autorelease-pool drain can drop the ownership state Metal's barrier-ordering bookkeeping keys on — so the in-encoder `memoryBarrierWithScope:MTLBarrierScopeBuffers` (emitted by `barrier_between`) does NOT reliably order a SLOW producer (the Q6_K mvN lm_head: vocab=262144 → 2×65536 threadgroups) before its consumer (the in-place softcap). A FAST producer (`nr2`) wins the race by timing; mvN loses it. NO crash because the `cmd_buf` ALSO references its encoders (no use-after-free) — the symptom is selective loss of ordering, not a UAF. The peer creates the SAME concurrent encoder + uses the SAME `memoryBarrierWithScope` and orders correctly — because it RETAINS the encoder (`[res->obj retain]`, ggml-metal device.m).

**Command-stream proof (MLX_ENCODE_TRACE, all 4 encode paths + the barrier instrumented, mlx-native `afb04af`):** for `lm_head_batched`, the encode order is `rms_norm → [BARRIER] → mN×2 → [BARRIER] → softcap`, all on the same encoder. So the barrier is PRESENT + CORRECTLY PLACED yet still races — exactly the signature of an ineffective (non-retained) encoder handle, NOT a missing/misplaced barrier and NOT genuine barrier-primitive insufficiency.

**THE ROOT FIX (TESTED — not a hypothesis): retain the encoder.** Minimal `encoder.rs` change: `retain` after creation in `get_or_create_encoder`, `release` in `end_active_encoder` (balanced +1/−1; every commit path and `Drop` call `end_active_encoder`; `reset_command_buffer` asserts active==null first → no leak/double-release/UAF). Keeps `MTLDispatchTypeConcurrent` + `memoryBarrierWithScope` UNCHANGED. Verified (retain fix the SOLE fix, local stopgap OFF, DEFAULT body): runtime-compile mvN-on **20/20** (was ~1/3), -O3 mvN-on **20/20**, default path (mvN off) **6/6**, spike under -O3 metallib **7/7**, mlx-native encoder lifecycle/cb-count/barrier-counter/auto-barrier tests all PASS. Zero per-edge/per-tick cost. This is the ENGINE-WIDE root fix — it also hardens every other concurrent RAW dependency in the engine (likely incl. the latent §0.16/§0.19-class heisenbugs, NOT separately re-verified).

**RESOLUTION — the retain root fix SHIPS; the local stopgap is removed (codex-blessed, committed):**
- RETAIN ROOT FIX (mlx-native `80a58de`): retain the concurrent compute encoder (+ release at end; + `reset_command_buffer` assert hardening). codex APPROVED the lifetime (balanced +1/−1, no leak/UAF/double-free across all commit/Drop/reset paths). Engine-wide, zero per-tick cost. THIS is the shipping fix.
- LOCAL STOPGAP REMOVED (hf2q `6059e5e4`, reverting `785f7b3f`): the per-tick `commit_wait_and_rotate` order-fence in `lm_head_batched` is deleted — the retain fix supersedes it, restoring full mvN concurrency.
- THROUGHPUT (retain-only, clean single-tenant -O3): MVN=0 195.1/195.2 vs MVN=1 219.5/219.5 = **+12.5% net** (vs +11.7% with the stopgap's drain — removing the per-tick stall recovered it). This is the shipping mvN number.

**Default-on FLIPPED (mlx-native `d178033`, lead-approved 2026-06-26).** All gates met: spike 7/7 GREEN under the precompiled `-O3 default.metallib`; release-deterministic model parity (after the encoder-retain root fix); +12.5% net throughput. `HF2Q_DECODE_MVN` now defaults ON (`cached_env_default_true`, opt out `=0`). Verified default-on: spike 7/7, `slot_aware_n8_per_slot_parity_vs_serial` 5/5 with no env set, on `-O3`. The `MLX_ENCODE_TRACE`/`BARRIER_TRACE` instrumentation stays in (gated off) for future concurrent-ordering investigation.

**Regression-test note (honest):** the writer→barrier→reader ORDERING test the gap called for could NOT be made to reliably reproduce this bug in ISOLATION — an isolated single-session producer→barrier→softcap with a per-iter `s.finish()` (full sync) has no autorelease-pool-drain / async-CB-rotation race window, so it passed BOTH with and without the retain fix. A regression test that doesn't catch the bug is worthless, so it was deleted rather than shipped as false confidence. The RELIABLE regression guard for this bug is the model-level `slot_aware_n8_per_slot_parity_vs_serial` test ON THE RUNTIME-COMPILE PATH (`MLX_PRECOMPILED_METALLIB=0`): it reliably flaked ~1/3 WITHOUT the retain fix and is 0/20+ WITH it. That (gated, real-GGUF) test is the durable guard; CI should run it on the runtime-compile path.

**§0.19/heisenbug-clearing — UNVERIFIED (honest):** whether the engine-wide retain fix also clears the long-latent §0.19 F16-FA multi-chunk prefill non-determinism (task #19) was NOT established — there is no isolated §0.19 repro harness, and the full-body parity green is only suggestive (it exercises short single-chunk prompts where F16 FA is already deterministic). Plausible the retain fix helps (it corrects all concurrent RAW ordering), but NOT claimed without a dedicated long-prompt (>64-tok, multi-chunk) repro driven ≥20× baseline-vs-retain — that remains a follow-up.

**THROUGHPUT WIN SURVIVES THE FIX — flip APPROVED (2026-06-26).** Clean single-tenant RELEASE re-measure (lead) of mvN-ON-WITH-THE-COMMITTED-STOPGAP-FIX vs baseline supersedes the earlier "noise-limited E2E" block above: `HF2Q_DECODE_MVN=0` = 195.2 / 195.3 t/s vs `=1` (with the `785f7b3f` commit_wait order-fence) = 218.9 / 217.4 t/s → **+11.7% net E2E, coherent + bit-exact.** The per-tick `commit_wait` GPU sync did NOT eat the gain (as predicted — lm_head + its softcap can't overlap anyway). So even the WORSE variant (the stopgap, which carries the per-tick drain) lands +11.7%; the retain root fix (no drain) is ≥ that. **`HF2Q_DECODE_MVN` → default ON is APPROVED.** Bar fully met: spike GREEN under -O3 metallib + 40/40 release-deterministic (stopgap) / 20/20 (retain) + +11.7% net. The actual default-on `.rs` flip is sequenced AFTER the lead's in-flight peer head-to-head (a `.rs` edit triggers a rebuild that would disrupt the benchmark); ADR records the approval now. Remaining decode gap after mvN: peer 290.8 / hf2q 218 = **1.33×** (down from 1.47×), being localized by the head-to-head xctrace.

**Measurement discipline learned (load-bearing):** ALWAYS measure decode determinism + throughput in RELEASE (debug masks the race AND mismeasures throughput: baseline ~122 t/s debug vs ~196 release, because decode is CPU-encode-bound). Use the runtime-compile path (`MLX_PRECOMPILED_METALLIB=0`) as a reliable repro for timing-sensitive races (it flakes ~1/3; -O3 masks to ~1/20). A flake passing 6/6 is NOT "fixed" — characterize the rate; the retain fix's 20/20-vs-~1/3 is the unambiguous bar.

#### 0.21c-track2 CORRECTION (2026-06-26, clean single-tenant re-measure) — the N=8 parity flake is NOT mvN and NOT cleared by retain; it is §0.19. mvN flip = neutral + faster; long-prompt N=8 is NOT coherent.

**This corrects the over-optimistic "5/5 default-on" / "20/20" / "default path mvN-off CLEAN 6/6" claims above.** After the earlier numbers were found to be contended (a concurrent xctrace head-to-head was running during the parity loops), the parity was re-measured CLEAN single-tenant on the -O3 shipping path (gemma4 Q5_K_M, `slot_aware_n8_per_slot_parity_vs_serial`). The single-run "clean" claims did NOT replicate:

- **mvN-ON: 6/12 pass (~50% flake). mvN-OFF (nr2): 3/12 pass (~75% flake — nr2 is WORSE).** The diverging slot is RANDOM run-to-run and the flake appears on BOTH decode kernels → the flake is **KERNEL-INDEPENDENT**. The previously-reported "mvN-correlated" framing was a small-N + RT-compile-path artifact and does NOT hold.
- **Isolation:** `HF2Q_BATCHED_PREFILL=0` does NOT help (9/12 fail); `HF2Q_BATCHED_FLASH=0` → 10/12 pass. So the dominant cause is the **batched multi-chunk F16 flash-attention path = the §0.19 heisenbug (task #19)**, pre-existing and unrelated to mvN or the encoder-retain fix. A small ~2/12 residual remains even with batched-FA off (secondary, uncharacterized).
- **Why prior short-prompt parity passed:** the parity test's prompts are 2–5 tokens = single KV chunk (C=64), where F16 FA is documented-deterministic — §0.19 only fires on multi-chunk (>64-tok). So earlier "byte-identical N=8" greens only held for SHORT prompts. **Long-prompt N=8 batched decode is NOT coherent (~50–75% non-deterministic).** The "as coherent as the peer" bar is therefore NOT met for long-prompt N=8 batching, independent of all the mvN/retain work.

**Consequences (lead-ruled 2026-06-26):**
1. **mvN is EXONERATED** as the parity-flake cause. The `HF2Q_DECODE_MVN` default-on flip (`d178033`) STAYS: on the shipping path mvN flakes LESS than the prior default (nr2), so the flip is parity-neutral-to-BETTER and +12.5% faster. Clean single-tenant throughput sanity: **221.8 t/s aggregate N=8** (mvN-on default). Holding the flip behind a bug it does not cause would forfeit a free, strictly-improving change.
2. **The encoder-retain fix's PROVEN scope** is the mvN decode race + engine-wide concurrent-RAW ordering correctness. "May also harden §0.16/§0.19" stays **PLAUSIBLE-BUT-UNVERIFIED** — confirmed here that retain does NOT clear the §0.19 batched-FA flake.
3. **§0.19 is now the #1 COHERENCE BLOCKER** (task #19 escalated from non-blocking). The fix is mlx-native kernel work on the batched multi-chunk F16 FA path (`flash_attn_prefill_d512`/`blk` + the `batched_body.rs` decode FA) — next session. Anchor (from the peer): `kernel_flash_attn_ext` does ALL KV chunks in ONE kernel with threadgroup-local online-softmax accumulation (no cross-dispatch/CB reused-scratch), deterministic by construction; hf2q's multi-chunk/multi-dispatch accumulation is the suspect site.

**Regression guard added (mlx-native `bbc5c9c`):** `adr_040_concurrent_encoder_ordering` — a no-GPU STRUCTURAL guard that asserts the retain + balanced release + reset-routing exist as ACTIVE code (verified FAILS on both a deletion AND a comment-out revert, PASSES on HEAD) + a functional writer→barrier→reader GPU smoke. **Honest limit:** the functional smoke does NOT reproduce the race (passes even with retain reverted — an isolated add→mul edge with per-iteration full-sync opens no window). The DISCRIMINATING guard is the structural one; the real fail-direction CI gate is the production parity oracle on the runtime-compile path (`MLX_PRECOMPILED_METALLIB=0`), which is itself currently confounded by §0.19 and so is not yet a clean 0-flake gate.

#### 0.21 F6 PEER BENCHMARK vs the peer — the "as fast or faster than the peer" receipt (2026-06-25)

Head-to-head on the SAME model (`gemma4-ara-2pass-APEX-Q5_K_M.gguf`, which the peer loads with no arch error), SAME M5 Max, one engine at a time, clean/idle. Peer = `llama-batched-bench -npp 32 -ntg 128 -npl 1,8 -ngl 99`; hf2q = `HF2Q_CROSS_SLOT_ADMIT=1` prefill + `slot_aware_n4_batched_body_throughput_probe HF2Q_BENCH_N=8` decode.

| N=8 metric | hf2q | peer | peer advantage |
|---|---|---|---|
| **Prefill** | 2285 t/s (107 ms / 244 tok) | 2628 t/s (97 ms / 256 tok) | **1.15×** |
| **Decode** | 197.5 t/s (1024 tok / 5.19 s) | 290.8 t/s (1024 tok / 3.52 s) | **1.47×** |

**VERDICT: hf2q is NOT yet "as fast or faster than the peer."** iter-G(a) brought N=8 prefill from ~8× behind (8 sequential prefills) to **within 15%** — competitive. But **decode is ~47% behind**, the dominant remaining gap. **CRITICAL:** hf2q uses a SMALLER KV cache (hybrid F16-K + 8-bit-V) than the peer (F16) yet decodes SLOWER → the decode gap is **NOT memory-bandwidth** (this REFUTES the §0.13 / 2026-06-24 "decode is BW-saturated, no win left" conclusion) → it is almost certainly **DISPATCH-OVERHEAD bound** (gemma4 is MoE-128: per-token expert routing + ~120 rms_norm dispatches + hybrid-KV dequant = many small GPU launches; the peer fuses far more per token). **NEXT MAJOR MILESTONE (reopens decode optimization): reduce the per-token GPU dispatch count / fuse decode kernels in mlx-native to close the 1.47× decode gap.** This is the work that earns the core goal. iter-G(a) (prefill) is done and competitive; decode is the open lever.

**DECODE PROFILING (2026-06-25, measured via `mlx_native::dispatch_count()`/`sync_count()`, HF2Q_DISP_PROFILE=1 on the N=8 throughput probe):** 1024 tok / 5.21s; **252,270 dispatches = 246 dispatches/token = ~1971 GPU kernel dispatches PER N=8 DECODE STEP (~66/layer × 30 layers)**, with only **2.0 syncs/step**. VERDICT — the decode gap is **kernel-COUNT bound** (too many tiny `m=8` kernels that can't saturate the GPU), confirmed and SHARPENED from the F6 inference: it is NOT memory-bandwidth (smaller KV than the peer), NOT CPU↔GPU sync round-trips (only 2 syncs/step — the command buffers are well-batched), but the sheer number of dispatches. The peer's gemma decode graph fuses far more per layer (rms_norm folded into the following matmul, grouped/fused MoE over the 128 experts) → fewer, larger kernels → better GPU occupancy → 1.47×. RANKED FUSION OPPORTUNITIES (mlx-native; ~66 dispatches/layer is ~4-5× an optimized dense layer, so large headroom): (1) **MoE expert dispatch grouping** — gemma4 is MoE-128; the per-expert/per-token-group dispatches likely dominate the per-layer count; route decode MoE through a single grouped GEMM (`quantized_matmul_id_mm` / `moe_mm_id_map0`, the F4 lever) instead of many small dispatches — biggest expected win; (2) **fuse rms_norm into the following projection** (the peer does this; ~4 norms/layer × 30 = 120 dispatches/step removable); (3) **fuse the attention Q/K/V projections** (one QKV dispatch vs three) + RoPE into the projection; (4) reduce the per-layer norm/elementwise dispatch chain. NOT YET codex-checked or prototyped (deferred — large kernel work). Instrument committed: `HF2Q_DISP_PROFILE=1` on `slot_aware_n4_batched_body_throughput_probe`.

**RECONCILES THE PHASE-F SELF-CONTRADICTION (F6 settles it on fresh measurement).** Phase F disagreed with ITSELF: §280 + §310 found the decode gap is dispatch/MoE-kernel-efficiency bound and **BEATABLE** ("our `quantized_matmul_id_ggml` is ~2.3× slower than the peer's `kernel_mul_mv_id`; this single kernel is the ENTIRE gap; our non-MoE already beats the peer"), while §298/§300 declared decode "BW-saturated, no win left" — and §298 is the one that got memorialized into project memory. **The F6 head-to-head + the 1971-dispatch/step profiling DECIDE IT: §280/§310 are right, §298 is refuted** (hf2q's KV is SMALLER than the peer's F16 yet decode is slower → cannot be bandwidth; 246 dispatches/token of tiny `m=8` kernels → kernel-count bound; Metal dispatch overhead ≈31–71µs each per §310's cited research). **THE LEVER (NO byte-identity tradeoff): bring the BYTE-IDENTICAL MoE `quantized_matmul_id_ggml` (per-token `mv_id`, top_k of 128 experts) to parity with the peer's `kernel_mul_mv_id` via dispatch-geometry/occupancy** — this is the §280 lever and does NOT require the grouped `id_mm` path (that one IS non-byte-identical, iter-F-moe-mvid, a SEPARATE bar decision). Secondary: fuse the ~120 rms_norm dispatches into their projections (the peer does this). Do NOT re-try the §300 contraindicated levers (expert-dedup −6%, dense-MM −6%, SwiGLU ≤+1.8%, MM-routing/NSG neutral). This is the last milestone to earn "as fast or faster than the peer" on decode.

**DECODE INVESTIGATION UPDATE (2026-06-25, data-grounded — REFUTES the §280 "2.3× slower MoE kernel" hypothesis).** Microbench `bench_decode_moe_id_shapes` (fresh run): the MoE `_id` mv kernel is **735–746 GB/s = 134–136% of peak when batched** (`g4_gate_up` 35.4µs batched vs 341.7µs single-SYNCED = 9.6×; the cost is per-call SYNC, and decode profiling showed only **2 syncs/step** → the calls ARE well-batched). So the byte-identical MoE kernel is GPU-EFFICIENT (≥peak BW) — **§280's "our `quantized_matmul_id_ggml` is 2.3× slower than the peer" is NOT reproduced in isolation.** New decode measurements (`slot_aware_n4_batched_body_throughput_probe`): **hf2q N=1 = 92.3 t/s, N=8 = 197.1 t/s** vs the peer **N=1 = 106.6, N=8 = 290.8** → gap is **15% at N=1, GROWS to 47% at N=8**. hf2q scales **2.13×** N=1→8 vs the peer's **2.73×**. **CONCLUSION: the decode gap is NOT MoE-kernel efficiency (refuted) and NOT bandwidth (§298 already refuted) — it is BATCHING-SCALING / a FIXED PER-STEP OVERHEAD that hf2q amortizes worse than the peer's leaner graph.** The fixed cost is the ~1971 dispatches/step (per-step regardless of N). Since §300's per-kernel fusions were measured NEUTRAL, the win is unlikely to come from fusing one kernel at a time — the under-explored, promising angle is the **CPU-side per-step cost of ENCODING 1971 Metal dispatches** (command-buffer/dispatch-record reuse, baked `DispatchRecord`s, fewer encode calls) vs genuine GPU-launch overlap. NEXT (testable, before any kernel change): split the 40ms/step (N=8) wall-clock into GPU-busy vs CPU-encode-idle (sum HF2Q_PROFILE per-category GPU time vs wall-clock, or a Metal GPU trace) — if GPU-busy ≪ wall-clock → CPU-encode-bound → command-buffer reuse is the lever; if GPU-busy ≈ wall-clock → genuine GPU dispatch-count → aggressive multi-kernel fusion. Do NOT optimize the (proven-efficient) MoE kernel. No code changed this pass (correctly — editing the efficient kernel would be guessing against the data).

**DECISIVE TEST RUN (2026-06-25, the GPU-busy-vs-wall-clock split — the CPU-encode hypothesis is the 4TH refuted by measurement).** Added `mlx_native::gpu_busy_ns()` (HF2Q_GPU_BUSY=1, accumulates `GPUEndTime−GPUStartTime` per `commit_and_wait`) + a `[GPU_BUSY]` line on the throughput probe. N=8 decode: **GPU-busy = 4.388s / wall 5.274s = 83.2%** → per-step **GPU 34.28ms vs wall 41.20ms**. **VERDICT: the decode is GPU-WORK BOUND (83% busy), NOT CPU-encode-bound.** So the command-buffer/DispatchRecord-reuse lever caps at recovering the ~17% non-GPU slice (~194→≤233 t/s) — real but INSUFFICIENT to reach the peer's 290.8. **The dominant gap is genuine GPU work: hf2q's GPU does 34.3ms/step (4.28ms/tok) vs the peer's WHOLE N=8 step ≈27.5ms — hf2q's GPU does MORE work per step.** Reopened (NOT guessed): WHAT GPU work differs. The strongest candidate is the **MoE expert-weight reads at N=8** — per-token `mv_id` reads each (token,expert) pair, so 8 tokens sharing an expert re-read its weights 8×, whereas the peer's **grouped/deduped** MoE reads each active expert's weights once/step. The microbench showed the kernel is BW-efficient PER CALL, but per-call efficiency ≠ minimal total bytes: grouping would cut the redundant reads. **BUT the grouped `id_mm` path is NON-byte-identical (iter-F-moe-mvid) → closing this is the same byte-identity-vs-speed BAR DECISION as the BF16 prefill choice** — it is NOT a free efficiency fix and is OUT of scope for a "no-bar-tradeoff" lever. So: (a) a byte-identical ~17% win is available from GPU/CPU overlap (command-buffer reuse) but doesn't reach parity; (b) reaching peer parity on decode needs EITHER the non-byte-identical grouped MoE (a bar decision) OR a byte-identical way to dedup the per-token expert reads (genuinely new kernel research). This is a USER BAR DECISION + a research item, surfaced honestly rather than guessed.

---

## 1. Why (the problem)

### 1.1 What the ADR-005 carve-out actually says

ADR-005 (lines 1097–1103) declared "continuous batching, paged KV, inflight batching with per-slot KV separation, N-concurrent-stream throughput targets" out of Phase 2 scope. Rationale: hf2q's comparators are ollama + the peer (not vLLM), the serialized FIFO queue meets the deployment targets at parity or better, and the reopen trigger is "≥8 concurrent users on a single instance, reported by a real user or demanded by a target customer."

The carve-out was made deliberately, with the reopen ADR slot reserved. ADR-040 is that slot.

### 1.2 The three subsystems Phase 2 deliberately did NOT build

ADR-005 line 1099 enumerated exactly what a future continuous-batching ADR would have to add. All three are still missing today:

| Missing subsystem | Phase 2 stance | Named port reference (in ADR-005) |
|---|---|---|
| KV-representation-aware scheduler | "different concurrency model than the serialized FIFO queue" | vLLM `vllm/core/scheduler.py` |
| Paged-KV / inflight-batched KV layout with per-slot KV separation | "Phase 4's pool is request-serial within each loaded model" | the peer's `src/llama-kv-cache.cpp` multi-seq semantics |
| N-concurrent-stream throughput target + benchmark | undefined | none |

This ADR adds all three under Phases A, B, D respectively, plus Phase C — the `Engine` slot-aware extension that ties them together while preserving the existing FIFO contract under a feature flag.

### 1.3 Existing footholds in the codebase

Three pieces of infrastructure are already shaped to support multi-seq KV without total reconstruction:

1. **Qwen35 `HybridKvCache` already carries `n_seqs` in buffer shape** — `src/inference/models/qwen35/kv_cache.rs:14-16`: `k/v: MlxBuffer [head_dim, n_kv, max_seq_len, n_seqs]`, `current_len: Vec<u32>` indexed per-seq. Production wiring uses `n_seqs=1` today; the structural shape supports >1 with no buffer-layout change.
2. **Gemma 4 `MlxModelWeights` KV cache** — single-seq today but the per-layer slot structure parallels Qwen35's; the same lift applies.
3. **`HotSwapManager` pool** (ADR-005 Phase 4, `src/serve/multi_model.rs`) — separates per-model lifecycle from per-request lifecycle. Continuous batching slots in below the pool: per-loaded-model, multiple concurrent slots.

The new code adds a scheduling layer between `HotSwapManager` and `Engine`, plus a multi-seq KV trait that the per-model caches implement.

### 1.4 What does NOT change

- The `LoadedPool` / `HotSwapManager` / `auto_pipeline` chain (ADR-005 Phase 4).
- ADR-017's per-model KV spilling.
- ~~mlx-native kernels: zero new Metal kernels needed for Phase A/B/C. Phase D's benchmark may surface kernel-level gaps that prompt separate ADRs.~~ **[STRICKEN 2026-06-23 — see §0.2.]** This was the defect. Zero-new-kernels held for *correctness* but guaranteed *no throughput*: per-slot `batch=1` reuse never amortizes the weight read. The fused `batch=N` decode GEMM (Phase F3) is exactly the new mlx-native kernel work this bullet wrongly ruled out.
- The serialized FIFO contract is preserved byte-for-byte under `SchedulerPolicy::FifoSerial` (default until benchmarks justify flip).
- Existing single-request decode/prefill paths (`forward_prefill.rs`, `forward_prefill_batched.rs`).
- The ADR-005 Decision #2 contract for clients: 429 + Retry-After on overflow, SSE keepalive every 15s. Continuous batching changes WHEN the request executes, not the request/response shape.

### 1.5 Reopen-trigger status

The ADR-005 reopen trigger ("≥8 concurrent users on a single instance, reported by a real user or demanded by a target customer") is **not formally verified today**. Operator direction 2026-05-23 ("2, 3, 4, 5 ← do this") activates the engineering arc under the mantra "multi-week structural work is ALWAYS in scope". An explicit reopen-trigger memo is NOT a prerequisite for the design + scaffolding work but SHOULD precede the Phase E1 ship gate (full enable-by-default cutover). This ADR records that ordering as a documented decision (§3.7).

---

## 2. Where (the integration surface)

### 2.1 Files this ADR creates (Phase A/B/C/D iter-1 scaffolding)

| Component | Path | LOC est. (iter-1 scaffold) | LOC actual (post-iter-1.5) |
|---|---|---|---|
| Multi-seq KV trait + types | `src/serve/multi_seq_kv.rs` | ~250 | ~780 (+34 from F5/F7/F9 fixes) |
| Scheduler trait + FIFO adapter | `src/serve/scheduler.rs` | ~400 | ~790 (+30 from F2/F3/F6 fixes; F2 gated behind cfg(test)) |
| `EngineMode` enum + slot-aware Engine extension | edits to `src/serve/api/engine.rs` | ~120 | ~280 (+23 from F1 fix) |
| Continuous-batching throughput benchmark | `tests/continuous_batching_throughput.rs` | ~180 | ~205 (+6 from F8 fix) |

**Total iter-1 LOC actual**: ~2330 (vs ~950 estimate — 2.45x miss).
**Total iter-1.5 LOC delta**: ~+90 (fix-only, no new functionality).

The 2.45x over-shoot is documented honestly per cfa-finding (Claude `major_findings[8]`). Causes: (a) verbose docstrings + ADR-cross-reference comments per ADR-040 §7 mantra; (b) test coverage at 40 tests far exceeded the AC-level minimum; (c) goal-mode-directive expansion past the original "stub" scope into "real admit/release/stats semantics for FifoSchedulerAdapter + InflightBatched signature stub".

### 2.2 Files this ADR edits across the multi-iter arc (iter-2+)

| File | Change | Phase |
|---|---|---|
| `src/inference/models/qwen35/kv_cache.rs` | implement `MultiSeqKvCache` for `HybridKvCache` (lifts `n_seqs=1` to N) | A iter-2 |
| `src/inference/models/gemma4/kv_cache.rs` | implement `MultiSeqKvCache` for Gemma4 dense KV | A iter-3 |
| `src/inference/spec_decode/eagle3/kv_cache.rs` | `MultiSeqKvCache` impl (research-quality; gated on Phase E) | A iter-4 |
| `src/inference/spec_decode/dflash/kv_cache.rs` | same | A iter-4 |
| `src/serve/api/engine.rs` | replace mpsc-channel + single worker with scheduler-driven slot loop under `SchedulerPolicy::InflightBatched` | C iter-2 |
| `src/serve/api/sse.rs` | per-slot keepalive seam (construction-time slot association only; per-frame keepalive carries no slot metadata) | C iter-3 |
| `src/serve/api/schema.rs` | doc-only Decision #2 update naming `SchedulerPolicy` | C iter-3 |
| `src/inference/models/qwen35/forward_gpu.rs` | accept `slot_id: SlotId` on `forward_gpu` + `forward_gpu_with_hidden`; bounds-check; gate slot N > 0 behind B4a-cont | **B iter-4a (SHIPPED 2026-05-23)** |
| `src/inference/models/qwen35/{forward_gpu.rs, gpu_full_attn.rs}` | thread `slot_id` into `build_gated_attn_layer` + `apply_gated_attn_layer_decode_into` + `apply_sdpa_with_kv_cache(_decode_into)` + the 2 private kernel-dispatch helpers (`write_kv_with_optional_tq_encode`, `dispatch_decode_sdpa_with_optional_tq`); per-slot K/V slice_view at the kernel-dispatch sites; flip slot > 0 from typed-error to real-route | **B iter-4a-cont (SHIPPED 2026-05-23)** |
| `src/inference/models/qwen35/{forward_gpu.rs, gpu_full_attn.rs}` | Codex /cfa rev-1 follow-ups: M1 isolation-test rigor (raw K/V byte snapshot + positive same-prompt-in-slot-0-vs-slot-1 equivalence pin, deleting the reset+rerun-then-compare test that could pass under cross-slot leak); M2 canonical TQ-active multi-slot gate placement at `build_gated_attn_layer` + `apply_gated_attn_layer_decode_into` entry (before fused-stage-AB encoder work); minor stale-comment refresh at the `forward_gpu` entry | **B iter-4a-cont.1 (SHIPPED 2026-05-23)** |
| `src/serve/forward_prefill.rs` | (Gemma 4 prefill) accept `slot_id` parameter; route writes to multi-seq KV (gated on Phase A3 Gemma 4 multi-seq KV impl) | B iter-4c |
| `src/serve/forward_prefill_batched.rs` | same | B iter-4c |
| `src/inference/models/qwen35/forward_gpu.rs` (decode) | thread `slot_id` through `forward_gpu_last_logits` / `forward_gpu_last_topk` / `forward_gpu_last_logits_with_soft_tokens` / `forward_gpu_last_logits_with_soft_tokens_and_deepstack` / `forward_embed_last`; full lift (SlotId(N>0) routes through B4a-cont's F32 slot-offset wiring); all 25 production callsites in `serve/mod.rs` + `serve/api/engine_qwen35.rs` + `quantize/imatrix/forward.rs` updated to pass `SlotId(0)` | **B iter-4b (SHIPPED 2026-05-24)** |
| `src/inference/models/qwen35/{spec_decode.rs, forward_gpu.rs}` (dflash / greedy) | thread `slot_id` through `forward_gpu_greedy` + dflash spec-decode entry points | B iter-4d |
| `src/serve/api/engine.rs` | replace mpsc-channel + single worker with scheduler-driven slot loop under `SchedulerPolicy::InflightBatched` | C iter-2 |
| `src/serve/api/sse.rs` | per-slot keepalive seam (construction-time slot association only; per-frame keepalive carries no slot metadata) | C iter-3 |
| `src/serve/api/schema.rs` | doc-only Decision #2 update naming `SchedulerPolicy` | C iter-3 |
| `src/serve/mod.rs::cmd_serve` | thread `SchedulerPolicy` from CLI/env into `Engine::spawn` | C iter-2 |

### 2.3 mlx-native impact

**Phase A/B/C**: zero. The `MultiSeqKvCache` trait is implemented entirely above mlx-native — by passing different `n_seqs` and `slot_offset` to existing kernels.

**Phase D**: kernel-level work, if any, is surfaced as separate ADRs. The most likely candidate is a paged-attention kernel port (PagedAttention from vLLM), which becomes worthwhile only if the SeparateSlots layout (Phase A default) shows ≥30% memory waste under N=8 concurrent at production context lengths. Empirical, not pre-committed.

---

## 3. Architecture decisions

### 3.1 KV layout: SeparateSlots first, Paged second

**Decision**: Phase A iter-1 ships `MultiSeqLayout::SeparateSlots` as the default. The existing `[..., max_seq_len, n_seqs]` shape extends to N slots with `n_seqs=N` and per-slot `current_len`. `MultiSeqLayout::Paged` is reserved as a future variant; Phase D's benchmark decides whether it's worth the kernel work.

**Why**: SeparateSlots is a 1-line shape change at allocation time + per-slot index arithmetic in the read path. ~~It reuses every existing kernel.~~ **[STRICKEN 2026-06-23 — see §0.2/§0.4.]** It reuses every existing kernel *for correctness* — but those kernels are `batch=1`, so per-slot reuse re-reads all weights N times and delivers **no throughput** (the measured 0.85×). SeparateSlots is the right *KV layout*; it is not, by itself, continuous batching. The missing piece is a fused `batch=N` decode GEMM (Phase F3), which IS new kernel work. PagedAttention is a separate, heavier option (vLLM's `paged_attention_v1.cu` is ~600 LOC of CUDA) and remains correctly out of scope — `vllm-mlx` proves continuous batching on Apple Silicon **without** paging (§0.3). Ship the fused-decode version, measure (Phase F6), then decide on paging.

**Alternatives considered**:
- Pure PagedAttention from day one — rejected: bypasses existing kernel coverage, multi-month delay, premature optimization vs measured demand.
- Per-request separate `Engine` instances — rejected: explodes weight memory N× and breaks the `HotSwapManager` contract.

### 3.2 Scheduler: FIFO adapter first, inflight-batched second

**Decision**: `SchedulerPolicy::FifoSerial` wraps the existing mpsc-channel + single-worker behavior under the new `Scheduler` trait. `SchedulerPolicy::InflightBatched` interleaves independent conversation slots. ADR-050 supersedes the original hidden-environment selection: operators now choose the policy with typed `--scheduler` or `[serve] scheduler`, with CLI taking precedence over config.

**Why**: Preserves the ADR-005 Phase 2 production contract during the entire multi-week arc. Enables apples-to-apples A/B benchmarking at any point.

**Alternatives considered**:
- Cut over to inflight-batched by default at iter-1 — rejected: violates Decision #2 contract before benchmarks justify it.
- Pure-replace mpsc channel with scheduler — rejected: loses the byte-equivalence regression guard.

### 3.3 Scheduler port reference

**Decision**: Mirror the peer's `-cb` (continuous batching) admission-during-decode loop semantics, NOT vLLM's full `Scheduler` class. ADR-005 line 1103 names both as candidates; this ADR picks the smaller-blast-radius option.

**Why**:
- The peer's `-cb` is mature, debugged against real workloads, and lives in the same comparator set ADR-005 is positioned against.
- vLLM's scheduler couples to PagedAttention and assumes block-aligned KV allocation; our Phase 3.1 SeparateSlots layout doesn't.
- vLLM's scheduler can be reconsidered if Phase D's benchmark shows admission policy is the bottleneck (it usually isn't until ≥100 concurrent).

**Alternatives considered**:
- Port vLLM `Scheduler` entire — rejected: 2-3× the LOC, couples Phase B to Phase D outcomes.
- Roll a hf2q-original scheduler — rejected: no comparator, no reference behavior to verify against.

### 3.4 Slot count default

**Decision**: `max_slots = 4` is the built-in inflight default, configurable through typed `--max-slots` or `[serve] max_slots`. The ADR-005 reopen trigger names `≥8` as the demand-side threshold; serving capacity defaults to half that so the first ramp deploys with headroom. ADR-050 removes the former `HF2Q_MAX_SLOTS` production reader.

**Alternatives considered**:
- `max_slots = 1` (current behavior) — rejected: would make `InflightBatched` policy identical to `FifoSerial` and the benchmark trivial.
- `max_slots = 8` (matches reopen trigger) — rejected: full memory commitment from day one before benchmark; better to ship 4 and ramp.

### 3.5 Shared KV-cache budget

**Decision**: `--kv-cache-budget` / `[serve] kv_cache_budget` is one aggregate physical-residency ceiling shared by every slot. It is never divided by `max_slots` and never shortens a slot's logical `--ctx`. Admission charges the request's family-specific fixed floor and context-growing rows against retained cross-slot high-water. A request that cannot fit by itself returns terminal HTTP 400; transient aggregate pressure returns HTTP 429 as amended by §7.KV-BUDGET-SPLIT.

**Why**: Logical context, concurrency, and physical residency are independent axes (§0.0). Dividing bytes or tokens by slot count recreates the superseded shortened-context contract and cannot represent demand-grown sparse Metal residency.

### 3.6 Backward compatibility contract

**Decision**: When typed CLI/config resolution selects `fifo_serial`, every byte of `Engine` behaviour remains on the pre-ADR-040 single-worker path. The Phase 1b sourdough gate + the per-family parity gates pin this regression boundary.

**Why**: ADR-005 Phase 2 has been in production since 2026-04. A scheduler refactor that breaks single-request behaviour would invalidate every benchmark and every customer integration. Phase C iter-1 ships a dedicated regression test `engine_serial_fifo_byte_equivalent_to_pre_phase_c`.

#### 3.6.1 Amendment (iter-1.5, post-cfa-review)

The original §3.6 byte-equivalence claim was overstated by iter-1's signature-only test (`engine_spawn_3_arg_signature_compile_pin`, formerly `engine_spawn_signature_unchanged_at_phase_c_iter_1`). Adversarial reviewers (Codex + Claude) correctly observed that a compile-time signature pin proves NOTHING about behaviour. The byte-equivalence claim is now phased:

| Aspect | iter-1 pin | iter-1.5 pin | iter-2 promise |
|---|---|---|---|
| 3-arg `Engine::spawn` signature unchanged | compile-time gate | compile-time gate + renamed test | compile-time gate |
| FifoSchedulerAdapter queue_capacity matches `Engine::spawn` `.max(1)` | NOT pinned | `fifo_queue_capacity_zero_normalizes_to_one` | live A/B vs Engine::spawn |
| FifoSerial single-slot invariant (SlotId(0) reuse) | NOT pinned (allocated monotonic) | `fifo_serial_always_assigns_slot_id_0` | enforced |
| Concurrent admit race matches mpsc arrival ordering | NOT pinned (sequential test only) | `fifo_concurrent_admits_under_mutex_match_429_boundary` | live thread-scope race vs real Engine |
| FIFO ordering of dequeue | sequential-call pin (`fifo_admit_twice_*`) | sequential-call pin | live A/B vs Engine::spawn |
| 2-step Prefill→Decode state machine vs Engine's atomic worker_run | NOT pinned (state machine differs) | documented as deliberate divergence (driver loop calls step() in tight loop) | resolved via Phase C iter-2 driver wrapping |
| 429 + Retry-After handler boundary | not exercised | not exercised | live HTTP integration test |
| SSE keepalive behavior | not exercised | not exercised | live HTTP integration test |

Iter-1.5's pins are stronger than iter-1's but still NOT a complete byte-equivalence proof — that proof lands at Phase C iter-2 when the scheduler is wired into `Engine::spawn` and a live A/B harness against pre-ADR-040 behaviour can run. iter-1.5 honestly downgrades the claim.

### 3.7 Reopen-trigger memo ordering

**Decision**: The formal reopen-trigger memo (naming the customer or scenario that fires the ≥8-concurrent threshold) is NOT a prerequisite for Phases A/B/C/D iter-1 scaffolding or implementation iters. It IS a prerequisite for Phase E1 — the cutover that flips `SchedulerPolicy::InflightBatched` to default-on.

**Why**: The engineering arc takes weeks; waiting on the memo blocks all work. Shipping scaffold + impl + benchmark without flipping the default keeps the FIFO contract intact for existing customers while enabling A/B measurement.

---

## 4. Open questions — RESOLVED (reconciled into §0, 2026-06-23)

All five original operator questions are now answered; this section is kept for provenance with each resolution inline.

1. ~~**Reopen-trigger memo author**~~ → **RESOLVED (§0.9):** the Phase E1 cutover gate is **no longer a customer memo**. It is an empirical bar — peer-competitive throughput (M3/M4) **plus N=1 no-regression** (latency + memory). No memo author needed.
2. ~~**Slot count default**~~ → **RESOLVED:** `max_slots = 4` (§3.4), unchanged.
3. ~~**Scheduler port reference**~~ → **RESOLVED:** the peer's `-cb`-style admission-during-decode (§3.3); not vLLM's PagedAttention-coupled scheduler. `vllm-mlx` confirms continuous batching on Apple Silicon without paging (§0.3).
4. ~~**Phase E gating model (≥1.5× @ N=4)**~~ → **RESOLVED (§0.5):** the bar is now **match-or-beat peers on this M5 Max**; the old ≥1.5× becomes a *floor*, not the target.
5. ~~**Spec-decode interaction**~~ → **RESOLVED:** spec-decode under continuous batching is **out of scope for Phase F** and gated off above the spec-decode slot threshold (already enforced: `SpecDecodeMaxSlotsAboveBatchedThreshold`, `engine.rs:3749`). Continuous batching and spec-decode are not required to compose in v1; if both are wanted later it is its own ADR, not a hidden Phase-F TODO.

---

## 5. Acceptance criteria (Phase A–E scaffold — SHIPPED; superseded for throughput by §0.7)

> **Reconciliation (2026-06-23):** the AC-1…AC-N below governed the **Phase A–E scaffold** (multi-seq KV trait, per-model impls, scheduler, worker-arm lifts) — that work shipped (see the collapsed historical log in the header). They are **correct for what they covered (KV coexistence + slot isolation) but they never included a throughput/weight-amortization AC** — which is precisely the gap §0 reopens. **For the actual throughput work, §0.7's per-task ACs (F1–F6) are authoritative**, and §0.5's peer-comparative bar replaces AC references to "≥1.5×". Read the ACs below as the *scaffold* contract, §0.7 as the *throughput* contract.

### AC-1 — Phase A: multi-seq KV trait + per-model impls

- `MultiSeqKvCache` trait lives in `src/serve/multi_seq_kv.rs` with `append_for_seq`, `drop_seq`, `fork_seq`, `seq_len`, `slot_count` methods.
- `HybridKvCache` (Qwen35) implements `MultiSeqKvCache` with `n_seqs > 1` tested against `n_seqs = 1` byte-equivalence at slot 0.
- Gemma 4 dense KV cache implements `MultiSeqKvCache`.
- Per-slot append + drop is O(1) (does not iterate over other slots).
- Bench: per-slot `append_for_seq` ≤ 5% overhead vs current single-seq `append`.

### AC-2 — Phase B: scheduler trait + FIFO adapter

- `Scheduler` trait lives in `src/serve/scheduler.rs` with `admit`, `step`, `release`, `stats` methods.
- `FifoSchedulerAdapter` wraps the existing mpsc-channel path with **byte-equivalent** behaviour (regression test pins this).
- `InflightBatchedScheduler` admits new requests during in-flight decode steps; `step` returns a `SchedulerStep::Mixed` variant when prefill + decode coexist in one forward.
- 429 + Retry-After contract preserved unchanged (Decision #19).

### AC-3 — Phase C: Engine slot-aware

- `EngineMode::SlotAware { max_slots }` variant on `Engine` dispatches the scheduler.
- `EngineMode::SerialFifo` (default) byte-equivalent to pre-ADR-040 `Engine`.
- `HF2Q_SCHEDULER` env + `--scheduler` CLI flag select between modes.
- SSE keepalive seam is per-slot at construction time (slot association captured once when the stream is built; per-frame keepalive carries no slot metadata — no client-visible difference at N=1).
- Regression test `engine_serial_fifo_byte_equivalent_to_pre_phase_c` PASS.

### AC-4 — Phase D: throughput benchmark

- `tests/continuous_batching_throughput.rs` env-gated on `HF2Q_CB_THROUGHPUT_E2E=1`.
- Measures aggregate tokens/sec across N ∈ {1, 2, 4, 8} concurrent SSE streams.
- Reports per-N: TTFT p50/p95, aggregate tok/s, 429 incidence, per-slot tok/s.
- Comparator: `SchedulerPolicy::FifoSerial` (baseline) vs `SchedulerPolicy::InflightBatched` (treatment).
- Gate for Phase E1: treatment ≥ 1.5× baseline aggregate tok/s at N=4 with TTFT p95 ≤ 2× single-stream.

### AC-5 — Phase E1: production cutover

- Formal reopen-trigger memo lands in `docs/` naming the customer/scenario per §3.7.
- AC-4 benchmark meets §3.4 bar on production hardware (M5 Max, current target models).
- `HF2Q_SCHEDULER=inflight_batched` becomes default for newly-spawned engines.
- ADR-005 §"Concurrent-deployment scaling (deferred, future ADR)" section updated to point at this ADR's closure block.

---

## 6. Sequencing (Phase A–E scaffold — SHIPPED; superseded for throughput by §0.8)

> **Reconciliation (2026-06-23):** the Phase A–E sequencing below describes the scaffold arc that already shipped (§6.1.x history is in the collapsed header log). **The authoritative sequencing for the throughput fix is §0.8 (milestones M1–M5).** This section is retained as the historical scaffold plan; do not execute from it for Phase F.

### Phase A — Multi-seq KV cache (4-6 iters)

| Iter | Scope | Estimated effort |
|---|---|---|
| **A1 (THIS ITER, 2026-05-23)** | Scaffolding: trait + types + NoopMultiSeqKvCache fixture + unit tests | 1 day |
| **A2a (SHIPPED 2026-05-23)** | `HybridKvCache` (Qwen35) full-attn + MTP impl — H1 PASS; ~150 LOC trait impl + 11 tests (75 total) | **1 day landed** |
| **B3 (SHIPPED 2026-05-23)** | `InflightBatchedScheduler` real `step` FSM — SlotPhase enum {Queued, Prefilling, Decoding} + `advance_after_prefill`/`advance_after_decode` driver-callback APIs + DEFAULT_PREFILL_CHUNK_TOKENS=512 (mirrors the peer's `-ub` default) + 12 new FSM tests (30 total scheduler tests); iter-1.5 cfg(test) gate removed | **1 day landed** |
| **A2b (SHIPPED 2026-05-29)** | `HybridKvCache` linear-attn capture-buffer multi-seq lift — **rollback_la_to** lifted to per-slot `rollback_la_to(slot: SlotId, accepted_idx: u32)`; legacy `n_seqs > 1` guard at `kv_cache.rs:1567` REPLACED with real per-slot routing using layout-pinned slice math (recurrent col-major, capture col-major, conv_state col-major, conv_capture row-major); 5 new H31-H35 tests (82 PASS); forward-path linear-attn dispatch site lift (H5 `gpu_delta_net.rs` `n_seqs=1u32` hard-codes) DEFERRED to iter-A2b-cont (production callers — `spec_decode.rs:804`, `dflash/qwen35_target.rs:134` — operate at n_seqs=1, routed through SlotId(0)). See §6.1.23. | **1 day landed** |
| **A2b-cont (SHIPPED 2026-05-30)** | Forward-path linear-attn dispatch site multi-seq lift in `gpu_delta_net.rs` — added `slot_id: SlotId` parameter on the 3 `build_delta_net_layer*` entry points + `narrow_la_ping_pong_to_slot` slice_view helper that narrows the four multi-seq ping-pong buffers (`conv_state`/`conv_state_scratch`/`recurrent`/`recurrent_scratch`) + the two optional K=N spec-decode capture buffers (`capture_states`/`conv_capture_states`) to the per-slot region BEFORE the mlx-native kernel dispatch; centralized the 4 forward-path `n_seqs = 1u32` hard-codes (former dossier §2.1.5 sites) at one place via `const FORWARD_DISPATCH_N_SEQS: u32 = 1` documenting the intrinsic per-slot per-step dispatch contract; SlotId(0) byte-equivalent to pre-A2b-cont (H138 + H142); 7 new H137-H143 tests; H139 pins SlotId(N>0) end-to-end on hybrid (linear+full) tiny model. See §6.1.40. Closes the §6.1.23 iter-A2b explicit deferral block. | **1 day landed** |
| **A2c (SHIPPED 2026-05-30)** | Qwen35 `HybridKvCache::fork_seq` real cross-slot copy via same-buffer cross-region `copy_within` on every per-slot byte region (full-attn F32 K/V + optional TQ packed/norms + MTP slot + linear-attn recurrent / conv_state / scratches + optional K=N capture buffers) + cursor copy `current_len[dst] = current_len[src]` across every full_attn slot + MTP.  Single dispatcher (this iter) serves BOTH arches per dossier §2.3.3 (Qwen35 here + Gemma 4 sibling-structs at iter-A3c §6.1.43 land in the SAME closure block).  H158 + H163-H166 PASS; 89/89 qwen35::kv_cache; 21/21 continuous_batching_throughput preserved.  See §6.1.43. | **1 day landed** |
| **A3a (SHIPPED 2026-05-23)** | Gemma 4 `MultiSeqHbKvBuffers` sibling-struct lift + `alloc_hb_kv_for_layer` unified helper + `MultiSeqKvCache` impl — H6+H7+H8 PASS; H9 verified by code-read; H10 FALSIFIED but A3a scope intact; ~700 LOC + 12 new tests (24 total in `gemma4::kv_cache`) | **1 day landed** |
| **A3b iter-1 (SHIPPED 2026-05-24)** | Gemma 4 `HybridKvBuffers` FULL multi-seq lift via sibling `MultiSeqHybridKvBuffers` + `alloc_multi_seq_hybrid_kv_for_layer` helper (production default since ADR-029 iter-13 per H10 falsification) + `MlxKvCache` + `DenseKvBuffers` TYPED CLAMPS (`slot_count() == 1`; slot > 0 → typed `SlotOutOfRange`; in-bounds → `CapabilityUnsupported` naming iter-A3b-2 / iter-A3b-3).  H10/H11/H12/H13/H14/H15/H16 PASS; 35/35 gemma4::kv_cache; 21/21 continuous_batching_throughput preserved.  See §6.1.19. | **1 day landed** |
| A3b iter-2 | `DenseKvBuffers` full multi-seq lift (~150 LOC) — promotes the clamp from `slot_count() == 1` to N | 3-5 days |
| **A3b iter-3 (SHIPPED 2026-05-30)** | Gemma 4 `MlxKvCache` FULL multi-seq lift via sibling `MultiSeqMlxKvCache` + `alloc_multi_seq_mlx_kv_for_layer` helper (legacy 4-bit nibble-packed path, off-default since ADR-007 default-on TQ 8-bit) + `MultiSeqKvCache` impl + `reset_for_slot` inherent method.  Mirrors A3b iter-2's `MultiSeqDenseKvBuffers` (§6.1.41) sibling-struct pattern verbatim for the 4-buffer shape (k_packed U8 / k_norms F32 / v_packed U8 / v_norms F32).  LEGACY `MlxKvCache` typed clamp retained (capability labels updated to point at `MultiSeqMlxKvCache` + `alloc_multi_seq_mlx_kv_for_layer`).  H151-H157 PASS; 53/53 gemma4::kv_cache; 21/21 continuous_batching_throughput preserved.  See §6.1.42. | **1 day landed** |
| **A3c (SHIPPED 2026-05-30)** | Gemma 4 `fork_seq` real cross-slot copy for ALL FOUR sibling structs (`MultiSeqHbKvBuffers` A3a / `MultiSeqHybridKvBuffers` A3b iter-1 / `MultiSeqDenseKvBuffers` A3b iter-2 / `MultiSeqMlxKvCache` A3b iter-3) via shared `gemma4_copy_buffer_slot_region` helper (`copy_within` on each per-slot byte region; n_seqs OUTERMOST on every buffer) + cursor copy `seq_lens[dst] = seq_lens[src]`.  Single dispatcher (joint with Qwen35 A2c) per dossier §2.3.3.  H159-H162 PASS; 57/57 gemma4::kv_cache; 21/21 continuous_batching_throughput preserved.  See §6.1.43. | **1 day landed** |
| A4 | Drafter KV caches (EAGLE-3, DFlash) — research-quality | 5-8 days |
| **A5 (SHIPPED 2026-05-23, SUPERSEDED by A5b)** | Scheduler-side per-slot KV budget primitive — `AdmitError::SlotBudgetExceeded`, `ApiError::slot_budget_exceeded` schema helper, 4 worker_run match arms. End-to-end enforcement was VAPORWARE at iter-A5 per codex review; see A5b. | 1 day landed |
| **A5b (SHIPPED 2026-05-24, commit `cd47e923`)** | End-to-end per-slot KV byte budget enforcement (shared conservative upper bound) — `LoadInfo::kv_bytes_per_token` upper-bound estimate + `Engine::try_admit_budget` pre-stream check + worker_run real `kv_bytes_needed` wiring + scheduler `new_with_kv_budget` configuration + handler-side `slot_budget_exceeded` routing (parallel to `queue_full`). Closes codex CRITICAL #1, #2 + mantra-violations Line 1153/1155 from iter-A5. Exact per-arch Gemma 4 accounting refined in A5c. See §6.1.16. | 1 day landed |
| **A5c (SHIPPED 2026-05-24)** | Exact per-arch byte accounting for Gemma 4 heterogeneous layers (`LoadInfo::kv_bytes_per_token_override` + `gemma4_exact_kv_bytes_per_token` summing across `cfg.layer_types`) + handler-level 429+Retry-After wire-shape tests + production `LayerType → (is_ring, capacity)` helper extraction for the mixed-layer test. Closes codex /cfa BLOCK on A5b: CRITICAL #1, #2 + MAJOR #1, #3 + NEW (cite cd47e923) + MINOR #1 (ADR wording). Qwen35 path UNCHANGED. See §6.1.17. | 1 day landed |
| A6 | Closure: per-family parity gate vs n_seqs=1 baseline | 2 days |

### Phase B — Scheduler (4-6 iters)

| Iter | Scope | Estimated effort |
|---|---|---|
| **B1 (THIS ITER, 2026-05-23)** | Scaffolding: trait + FifoSchedulerAdapter (real admit/step/release/stats) + InflightBatchedScheduler signature stub (post-iter-1.5: cfg(test)-gated) | 1 day landed |
| B2 | FifoSchedulerAdapter byte-equivalence proof + regression pin | 2-3 days |
| B3 | InflightBatchedScheduler admit/step/release impl | 5-8 days |
| **B4a (SHIPPED 2026-05-23)** | Qwen35 `forward_gpu` / `forward_gpu_with_hidden` public-surface `slot_id: SlotId` threading + bounds check + H2 GPU-content byte-identity at slot 0 + slot-isolation pin + typed B4a-cont error for slot N > 0 | **1 day landed** |
| **B4a-cont (SHIPPED 2026-05-23)** | Qwen35 `build_gated_attn_layer` / `apply_sdpa_with_kv_cache` / KV-dispatcher slot-offset wiring; flip slot > 0 from typed-error to real-route (via `MlxBuffer::slice_view` on slot.k/slot.v) | **1 day landed** |
| **B4a-cont.1 (SHIPPED 2026-05-23)** | Codex /cfa rev-1 addressed: M1 isolation-test rigor (delete reset+rerun-then-compare test + add raw K/V byte snapshot + positive same-prompt-equivalence pin); M2 canonical TQ-active multi-slot gate placement at `build_gated_attn_layer` + `apply_gated_attn_layer_decode_into` entry; minor stale-comment refresh at `forward_gpu.rs` entry | **1 day landed** |
| **B4b (SHIPPED 2026-05-24)** | Qwen35 decode-path slot threading (`forward_gpu_last_logits` / `forward_gpu_last_topk` / `forward_gpu_last_logits_with_soft_tokens` / `forward_gpu_last_logits_with_soft_tokens_and_deepstack` / `forward_embed_last`); full lift (SlotId(N>0) end-to-end via B4a-cont's F32 slot-offset routing); 25 production callsites updated; H17–H20 + variant-coverage = 5 new tests (153 PASS). See §6.1.20. | **1 day landed** |
| B4c | Gemma 4 forward-path slot threading (`forward_prefill.rs` + `forward_prefill_batched.rs`) — gated on Phase A3 Gemma 4 multi-seq KV impl | 5-8 days |
| **B4c (label refinement SHIPPED 2026-05-29)** | Gemma 4 worker-arm typed-deferral label refinement — Path B symmetric with C2d-cont §6.1.24 for the Gemma 4 architecture. Four `worker_run` arm clamps gain an additive `/ iter-B4c-kernel per ADR-040 §6.1.25 — gated on B4c kernel slot-offset routing through src/serve/forward_prefill.rs + per-slot MultiSeqHbKvBuffers slot routing` cite inside the existing `MultiSeqError::CapabilityUnsupported { capability }` string. Preserves C2c `iter-C2c-cont per ADR-040 §6.1.21` prefix verbatim (H25 + C2d-cont H40 pins keep passing); establishes cross-architecture label-format parity with C2d-cont's `iter-C2d-cont-kernel per ADR-040 §6.1.24`. SerialFifo + SlotId(0) byte-equivalent (H41); SlotAware + SlotId(0) byte-equivalent via H44 predicate pin; Qwen35 + Qwen3VL arms unchanged (H45). 5 new H41-H45 tests (6 PASS with H25). Kernel slot-offset routing itself deferred to **iter-B4c-kernel** (typed deferral, pinned by H42 + H43 label strings + structural absence assertion). See §6.1.25. | **1 day landed** |
| B4d | Spec-decode slot threading (`forward_gpu_greedy` + dflash entry points) — gated on Phase A4 drafter KV multi-seq impl | 5-8 days |
| B5 | Per-slot 429 + Retry-After contract preservation | 2-3 days |
| B6 | Mixed prefill+decode `SchedulerStep::Mixed` handling | 3-5 days |

### Phase C — Engine slot-aware (3-4 iters)

| Iter | Scope | Estimated effort |
|---|---|---|
| **C1 (SHIPPED, 2026-05-23)** | Scaffolding: `EngineMode` enum + signature-only `SlotAware` variant + regression test | 1 day |
| **C2a (SHIPPED, 2026-05-23)** | Byte-equivalence regression-pin test `engine_serial_fifo_byte_equivalent_to_pre_phase_c` landed env-gated FIRST (per dossier §4 iter-2a step 1). No production code changes; locks the falsifier for C2b's `worker_run` refactor. | 0.5 day |
| **C2b (SHIPPED, 2026-05-23)** | Shape A `worker_run` refactor: extended signature with `mode: EngineMode` + `queue_capacity: u32` + `scheduler_stats_snapshot: Arc<Mutex<SchedulerStats>>`; constructs concrete `FifoSchedulerAdapter` at worker entry (concrete-type realisation of dossier §2.9 "advance lives on concrete type"); wraps `Generate` / `GenerateStream` / `Embed` / `GenerateWithSoftTokens` arms in admit→drive→release; `EngineInner` gains `max_slots: u32` + `scheduler_stats_snapshot` + accessors; `Qwen35LoadedModel` gains `persistent_kv_cache: Option<HybridKvCache>` scaffold (None at iter-2a; iter-2b lift). H2 sequential-request pin added env-gated alongside H1. | 1 day |
| C2c | Qwen35 SlotAware runtime (replaces `EngineSpawnError::ModeNotYetWired` for `SlotAware` via Shape B `select!` loop inside `worker_run` + populates `Qwen35LoadedModel.persistent_kv_cache` with `n_seqs=max_slots`); B4b decode-side slot_id threading UNBLOCKED 2026-05-24 (§6.1.20). Remaining gates: R4 spec-decode mitigation + R4-bis hybrid persistor n_seqs>1 serialization. | 5-8 days |
| **C2d-cont (SHIPPED 2026-05-29)** | Qwen35 SlotAware worker-arm typed clamp — Path B mirror of C2c §6.1.21 for the Qwen35 architecture. Four `worker_run` arms (Generate / GenerateStream / Embed / GenerateWithSoftTokens) gain a sibling `matches!(loaded, LoadedModel::Qwen35(_)) && handle.slot_id != SlotId(0)` clamp BELOW the existing Gemma 4 C2c clamp, surfacing typed `MultiSeqError::CapabilityUnsupported` with iter-C2d-cont-kernel label naming `persistent_kv_cache` + `engine_qwen35.rs` as the deferred surface. SerialFifo + SlotId(0) byte-equivalent (H36); SlotAware + SlotId(0) also routes through existing per-request alloc (H39 first-slot pin); Gemma 4 + Qwen3VL arms unchanged (H40). 5 new H36-H40 tests (6 PASS with H30). Full worker-hot-path lift onto the persistent cache deferred to iter-C2d-cont-kernel (typed deferral, pinned by H38 label + Display string). See §6.1.24. | **1 day landed** |
| **C2d-cont-kernel iter-1 (SHIPPED 2026-05-29)** | Qwen35 worker hot path Generate-arm lift onto persistent multi-seq `HybridKvCache`. Replaces the C2d-cont §6.1.24 Path B clamp at the Generate arm with `engine_qwen35::generate_qwen35_once_slot_aware` (`&mut HybridKvCache` + `SlotId` signature; uses `restore_partial` instead of `restore_from` for the prompt-cache snapshot/restore invariant lift; uses new `HybridKvCache::reset_for_slot(slot_id)` per-slot reset at entry+exit for request isolation within the persistent cache). Take-and-restore borrow pattern at the worker arm site resolves the partial-borrow conflict between `&mut q.persistent_kv_cache` and the dense `&mut q.lcp_registry` / `&mut q.prompt_cache` accesses. SerialFifo + SlotId(0) byte-equivalent (H51 — the slot_id != SlotId(0) predicate short-circuits to the existing `generate_qwen35_once` dispatch); SlotAware + SlotId(N>0) routes through the lift (H52); persistent-cache take+restore pinned (H53); per-slot reset pinned (H54); typed error on missing persistent_kv_cache (H55); Gemma 4 + Qwen3VL arms unchanged (H56); iter-2/3/4 sub-deferrals named for the remaining 3 arms (H57). 7 new H51-H57 tests + 2 new kv_cache.rs reset_for_slot tests (84 PASS for qwen35::kv_cache module). GenerateStream / Embed / GenerateWithSoftTokens arms retain a relabeled clamp with `iter-C2d-cont-kernel-iter-{2,3,4}` cites per §6.1.27. Slot-aware LCP / chunked-prefill / greedy-fast-path are typed deferrals (iter-LCP / iter-G). See §6.1.27. | **1 day landed** |
| **C2d-cont-kernel iter-2 (SHIPPED 2026-05-30)** | Qwen35 worker hot path GenerateStream-arm lift onto persistent multi-seq `HybridKvCache`. Direct mirror of iter-1 (§6.1.27 Generate arm) for the streaming surface. Replaces the C2d-cont §6.1.24 / iter-1 §6.1.27 clamp at the GenerateStream arm with `engine_qwen35::generate_stream_qwen35_once_extended_slot_aware` (same `&mut HybridKvCache` + `SlotId` signature; same `restore_partial`-based prompt-cache HIT path; same `reset_for_slot(slot_id)` entry+exit + cancellation/error-path reset discipline; threads `slot_id` into every `forward_gpu_last_logits` decode-step call). Same take-and-restore borrow pattern at the worker arm site. SerialFifo + SlotId(0) GenerateStream byte-equivalent (H58 — the slot_id != SlotId(0) predicate short-circuits to the existing `generate_stream_qwen35_once_extended` dispatch); SlotAware + SlotId(N>0) routes through the lift (H59); persistent-cache take+restore preserved (H60); per-slot reset at entry+exit pinned (H61); Gemma 4 + Qwen3VL + Qwen35 Embed + Qwen35 GenerateWithSoftTokens unchanged (H62); SSE event ordering preserved (H63 — per-token Delta + terminal Done emit shape source-grep'd). Vision-augmented streaming (`soft_tokens` / `deepstack` / `positions_flat` any non-empty) emits typed `capability_unsupported:` error event citing iter-4 instead of routing through the slot-aware fn — same vision-deferral discipline iter-1 established for the non-streaming arm. 6 new H58-H63 tests. Embed / GenerateWithSoftTokens arms retain relabeled clamps with `iter-C2d-cont-kernel-iter-{3,4}` cites per §6.1.27 / §6.1.28. See §6.1.28. | **1 day landed** |
| **C2d-cont-kernel iter-3 (SHIPPED 2026-05-30)** | Qwen35 worker hot path Embed-arm lift onto persistent multi-seq `HybridKvCache`. Direct mirror of iter-1 (§6.1.27 Generate arm) + iter-2 (§6.1.28 GenerateStream arm) for the embed surface. Replaces the C2d-cont §6.1.24 / iter-1 §6.1.27 clamp at the Embed arm with `engine_qwen35::embed_qwen35_slot_aware` (same `&mut HybridKvCache` + `SlotId` signature; same `reset_for_slot(slot_id)` entry+exit discipline; threads `slot_id` into the single `forward_embed_last` call). Same take-and-restore borrow pattern at the worker arm site. The embed surface is the smallest of the iter-{1,2,3,4} ports — no decode loop, no SSE channel, no prompt-cache HIT fast-path (embed savings are dominated by the no-decode shape), no vision-augmented input (the `Request::Embed` variant carries only `prompt_tokens`). SerialFifo + SlotId(0) Embed byte-equivalent (H64 — the slot_id != SlotId(0) predicate short-circuits to the existing `embed_qwen35` dispatch); SlotAware + SlotId(N>0) routes through the lift (H65); persistent-cache take+restore preserved across iter-{1,2,3} (H66 — count ≥ 3); per-slot reset at entry+exit pinned (H67); Gemma 4 + Qwen3VL + Qwen35 GenerateWithSoftTokens unchanged + iter-1/iter-2 lift fns still called (H68); embedding vector output shape preserved + reset/forward source-order discipline (H69 — return type `Result<Vec<f32>>`, `forward_embed_last` call present, exit-reset AFTER forward call). 6 new H64-H69 tests. GenerateWithSoftTokens arm retains relabeled clamp with `iter-C2d-cont-kernel-iter-4` cite per §6.1.27 / §6.1.29. See §6.1.29. | **1 day landed** |
| **B4c-kernel iter-1 (SHIPPED 2026-05-30)** | Gemma 4 worker hot path Generate-arm **scaffold lift** onto persistent multi-seq per-layer `MultiSeqHbKvBuffers` (Gemma 4 mirror of Qwen35 iter-C2d-cont-kernel iter-1 §6.1.27).  Adds new `MultiSeqHbKvBuffers::reset_for_slot(slot)` + sibling `MultiSeqHybridKvBuffers::reset_for_slot(slot)` primitives (cursor-only reset; K/V bytes cursor-masked — matches `drop_seq` invariant).  Adds new orchestrator `engine::generate_gemma4_once_slot_aware(g, .., &mut Vec<MultiSeqHbKvBuffers>, SlotId)` with bounds-check + entry per-layer reset_for_slot + typed `iter-B4c-kernel-iter-2` sub-deferral on the kernel-forward step + exit per-layer reset_for_slot.  Replaces the C2c §6.1.21 / B4c §6.1.25 clamp at the Gemma 4 Generate worker arm with the lift fork via `g.multi_seq_kv.take()` → orchestrator → `g.multi_seq_kv = Some(buf)` take-and-restore borrow pattern.  Investigation finding (Gemma 4 kernel-prerequisite gap, NOT present on the Qwen35 surface): Gemma 4 has no equivalent of Qwen35 B4b decode-path `slot_id` threading — `forward_prefill.rs` / `forward_prefill_with_soft_tokens` / `forward_embed_last` accept no `slot_id` parameter.  Iter-1 honestly names the kernel-forward step as iter-B4c-kernel-iter-2 (the 600+ LOC kernel slot-offset routing per §6.1.25 followups, structurally the load-bearing iter that unblocks per-slot KV writes).  3 remaining Gemma 4 worker arms (GenerateStream / Embed / GenerateWithSoftTokens) RELABELED with `iter-B4c-kernel-iter-{3,4,5}` cites (additive to existing C2c / B4c labels — H42 / H25 / H40 / H43 string-match pins preserved).  SerialFifo + SlotId(0) byte-equivalent (H77 — `slot_id != SlotId(0)` predicate short-circuits to the existing `generate_once` dispatch); iter-1 lift landed for Gemma 4 Generate arm via `generate_gemma4_once_slot_aware` (H78); take-and-restore borrow pattern pinned via `g.multi_seq_kv.take()` + put-back (H79); per-layer reset_for_slot at entry+exit pinned (H80); typed error on `g.multi_seq_kv.is_none()` defense-in-depth (H81); Qwen35 + Qwen3VL + Gemma 4 GenerateStream/Embed/SoftTokens UNCHANGED (H82); 4 sub-deferrals (`iter-B4c-kernel-iter-{2,3,4,5}`) named (H83).  7 new H77-H83 tests + 3 new gemma4/kv_cache.rs reset_for_slot tests.  See §6.1.31. | **1 day landed** |
| **C2d-cont-kernel iter-4 (SHIPPED 2026-05-30) — TERMINAL Qwen35 worker-arm lift** | Qwen35 worker hot path GenerateWithSoftTokens-arm + vision-augmented streaming-arm lift onto persistent multi-seq `HybridKvCache`. Direct mirror of iter-1 (§6.1.27 Generate arm) + iter-2 (§6.1.28 GenerateStream arm) + iter-3 (§6.1.29 Embed arm) for the vision-aware soft-token surface. Replaces the C2d-cont §6.1.24 / iter-1 §6.1.27 clamp at the GenerateWithSoftTokens arm with `engine_qwen35::generate_qwen35_once_with_soft_tokens_slot_aware` (soft-tokens-only sub-shape) AND `engine_qwen35::generate_qwen35_once_with_soft_tokens_and_deepstack_slot_aware` (deepstack / 3D-positions sub-shape). ALSO replaces the iter-2 `has_extension == true` typed-error branch in `generate_stream_qwen35_once_extended_slot_aware` with a real call to `forward_gpu_last_logits_with_soft_tokens_and_deepstack(.., slot_id)` + `t_post`-advanced decode positions — vision-augmented streaming at SlotId(N>0) now works end-to-end. Same take-and-restore borrow pattern at the worker arm site. SerialFifo + SlotId(0) SoftTokens byte-equivalent (H70 — the slot_id != SlotId(0) predicate short-circuits to the existing `generate_qwen35_once_with_soft_tokens{,_and_deepstack}` dispatch); SlotAware + SlotId(N>0) routes through the lift (H71 — pinned via BOTH lift fns called + iter-4 clamp removed); persistent-cache take+restore preserved across iter-{1,2,3,4} (H72 — count ≥ 4); per-slot reset at entry+exit pinned for BOTH slot-aware soft-token fns (H73); vision-augmented streaming has_extension branch lifted (H74 — typed-error event removed + soft-tokens-and-deepstack forward called + t_post computed); Gemma 4 + Qwen3VL unchanged + iter-1/2/3 lift fns still called (H75); TERMINAL pin — NO Qwen35 worker-arm carries an `iter-C2d-cont-kernel-iter-N` typed clamp post-iter-4 + §6.1.30 closure-block enumerates iter-4 SHIPPED + naming TERMINAL (H76). 7 new H70-H76 tests. POST-iter-4: ALL FOUR Qwen35 worker arms route through the persistent multi-seq cache at SlotId(N>0); the Qwen35 worker-arm lift arc is COMPLETE. Slot-aware LCP / chunked-prefill / greedy-fast-path remain typed deferrals (iter-LCP / iter-G — orthogonal optimizations, NOT arm lifts). See §6.1.30. | **1 day landed** |
| **C3 (SHIPPED, 2026-05-23)** | SSE keepalive per-slot accounting (structural — adds `generation_events_to_sse_with_slot` sibling entrypoint accepting `slot_id: Option<u32>`; legacy `generation_events_to_sse` preserved as the 4-arg facade for unchanged `handlers.rs` callers and delegates with `slot_id=None`) + `schema.rs::ApiError::queue_full` docstring update naming `SchedulerPolicy` alongside Decision #2 + `ApiError::capability_unsupported` helper wiring `MultiSeqError::CapabilityUnsupported` → HTTP 501. 5 new tests. Byte-invariance pinned at N=1 under FifoSerial (§1.4 client-invisibility). | 1 day |
| **C4 (SHIPPED, 2026-05-23)** | CLI/env wiring for `HF2Q_SCHEDULER` + `--scheduler` + `HF2Q_MAX_SLOTS` + `--max-slots`; threaded through `multi_model::EngineConfig.engine_mode` into `load_engine` → `Engine::spawn_with_mode`; env-absence is byte-equivalent (`EngineMode::SerialFifo`) per §3.6; SlotAware fail-loud rejection (no silent fallback) with updated `EngineSpawnError::ModeNotYetWired` iter cite (`C2b` SHIPPED → `C2b/C2c (per-family worker arms)` pending). 10 new tests (8 brief-required + 2 precedence pins). | 1 day |

### Phase D — Throughput benchmark (2-3 iters)

| Iter | Scope | Estimated effort |
|---|---|---|
| **D1 (SHIPPED 2026-05-23)** | Scaffolding: env-gated test file + metric definitions | 1 day landed |
| **D2 (SHIPPED 2026-05-24)** | N ∈ {1, 2, 4, 8} measurement harness + report format — subprocess spawn + `/readyz` poll + `std::thread::scope` curl SSE consumption + per-cell ThroughputCell aggregation + AC-4 soft-gate reporting + InflightBatched-skip-when-unwired graceful detection | **1 day landed** |
| **D3 (SHIPPED 2026-05-24)** | A/B comparator (FIFO vs InflightBatched) + statistical stability — REPS=3 median + min/max + `sigma_pct` aggregation via `ThroughputCellStable::from_reps`; per-frame streaming-stdout TTFT via curl `Stdio::piped()` + `BufReader::lines()` (eliminates D2's upper-bound bias); AC-4 hard-fail enforcement gated on BOTH N=4 cells present (deferred to once C2c/C2d ship); stability gate panics when `sigma_pct > 20%`; FifoSerial-only baseline + variance always reported so the bench is operator-useful in the interim | **1 day landed** |

### Phase E — Production cutover (gated on §3.7 memo)

| Iter | Scope | Estimated effort |
|---|---|---|
| E1 | Reopen-trigger memo + AC-4 benchmark gate + default flip | 1-2 weeks (operator + author) |
| E2 | ADR-005 closure-block update + downstream-ADR cross-links | 2-3 days |

**Total estimated effort**: 8-12 weeks. The mantra commitment is met: multi-week structural work in scope.

### 6.1 Iter-1 closure (2026-05-23 — this commit)

All four Phase iter-1 scaffolding tracks landed in parallel under goal-mode directive "implement all of adr-040 fully" + a Phase B↔A integration pass. Total ~2330 LOC + 40 new tests, `cargo check --release` clean, `cargo build --release` clean.

| Phase | Iter | File | LOC | Tests | Status |
|---|---|---|---|---|---|
| — | ADR draft | `docs/adr/ADR-040-continuous-batching-reopen.md` | ~350 | — | ✅ landed |
| A | 1 | `src/serve/multi_seq_kv.rs` | 746 | 11 | ✅ landed |
| B | 1 | `src/serve/scheduler.rs` | ~760 | 16 | ✅ landed (SlotId re-exported from Phase A post-integration) |
| C | 1 | `src/serve/api/engine.rs` (+) | +257 | +7 (95/95 PASS) | ✅ landed |
| D | 1 | `tests/continuous_batching_throughput.rs` | 199 | 6 | ✅ landed |
| — | mod wiring | `src/serve/mod.rs` (+) | +10 | — | ✅ landed |

**Iter-1 invariants pinned by regression tests**:
- ADR-005 Decision #2 + #19 FIFO contract byte-equivalence under `SchedulerPolicy::FifoSerial` (`engine_spawn_signature_unchanged_at_phase_c_iter_1` compile-time gate)
- `EngineMode::default()` returns `SerialFifo` — Phase 2 production path unchanged
- `InflightBatchedScheduler::step` returns `Err(StepError::NotImplemented)` at iter-1 (pinned by `inflight_batched_step_returns_not_implemented_at_iter_1`; Phase B iter-3 replaces)
- `SlotId` + `SeqId` are distinct types — compile-time + runtime test
- `MultiSeqLayout::Paged` is reserved; append under it returns `LayoutNotSupported`


### 6.1 Implementation changelog (§6.1.1–§6.1.57) — extracted

> The detailed per-iteration closure log (57 entries, ~5k lines: the Phase A–E
> scaffold arc + worker-arm/kernel lifts, each with commit hash + what landed)
> was moved to **[`ADR-040-history.md`](./ADR-040-history.md)** on 2026-06-30 to
> keep this ADR tractable. That arc **SHIPPED** and is **superseded for
> throughput by §0.8 (milestones M1–M5)**. Consult the history file for
> provenance; do not execute from it.

## 7. Risks + mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| SeparateSlots layout wastes too much memory at production context lengths (N×max_seq_len allocation) | Medium | Medium | Phase D measures it. If ≥30% waste, open separate ADR for PagedAttention kernel port. |
| Scheduler refactor breaks Phase 2 single-request behaviour | Low (regression test pins) | High | C iter-1 ships the byte-equivalence regression test BEFORE C iter-2 touches `Engine`. |
| Spec-decode incompatible with multi-slot (EAGLE-3 drafter cache + multi-seq verifier interaction) | Medium | Medium (Phase 5 nice-to-have, not Phase E1 gate) | Phase A iter-4 ships research-quality only; Phase E1 doesn't require it. |
| KV-spill (ADR-017) breaks under multi-slot | Medium | Medium | Phase A iter-5 explicitly tests spill+restore at N>1. ADR-017's per-model spiller surface inherits naturally because the per-slot KV lives inside the per-model cache. |
| Aggregate retained high-water causes admission thrashing | Low | Low | §3.5 + §7.KV-BUDGET-SPLIT: recycle eligible idle state before admission; permanent never-fits requests return 400, while genuinely transient pressure returns 429. |
| Peer `-cb` admission semantics don't match our forward-path assumptions | Low | Medium | Phase B iter-3 explicitly cites the peer file:line being mirrored; deviations documented inline. |
| Mantra violation: shipping `FifoSerial` + `InflightBatched` both produces "fallback" code | Low | Low | §3.6: `FifoSerial` is the explicit production default + Phase E1 gate decides the cutover. Both paths are first-class, not one-is-a-fallback. |


## 7.LCP — Long-context prefill GPU fault: int32 dst-offset overflow (2026-06-30, RESOLVED)

**Milestone.** N=8 long-context serving (the real repo-to-cve workload: gemma-4-ara at concurrency 8, ~32k/slot) hard-faulted the GPU above ~13k context. Root-caused and fixed under the kata (hypothesis → codex → spike → measure → ship, gated on byte-parity).

**Discovery arc (what it was NOT).** A K-quant initiative (wire full-TQ K+V into the N=8 batched path) was probed and **killed** (NO-GO): decode regressed 132 vs 192 t/s because no *batched* `flash_attn_vec_tq_hb` kernel exists (per-slot loop = ~32 dispatch/layer vs hybrid ~3), and its memory win lands on the fixed ~5GB decode KV scaffold, not the long-context driver. Realistic re-bench then settled the scoreboard: hf2q-hybrid = **159 t/s @8k×8 vs peer 178 (0.89×)** — competitive, not winning. But the verify surfaced the real blocker: hf2q **faults at 16k×8**, which we had mis-filed as "OOM" (the F16-shadow test-probe blowup masked it). Two false root causes were **refuted by measurement** before any fix: (a) not a memory/working-set limit (114GB free at fault); (b) not a "GPU watchdog timeout"; (c) **not** a Metal threadgroup over-allocation — the `flash_attn_prefill_f16_d256` "58368 B > 32768" assertion was a **Metal shader-validation-layer artifact** (real `staticThreadgroupMemoryLength` = 29184 B; validation doubles it). Logic that killed (c): the threadgroup alloc is tile-sized / context-independent, so it cannot explain a context-dependent threshold.

**Root cause.** The NO-FA global-layer QK^T matmul `hf2q_dense_mm_bf16_f32_tensor` (V1/default, `mlx-native/src/shaders/dense_mm_bf16_tensor.metal`) computed its **destination** element offset in **signed int32**: `r0 + r1*ne0 + im*ne1*ne0` (`:245`, `:259`). It writes `pf_kq[nh=16, seq, seq]`; the per-head plane term `im*seq²` overflows 2³¹ once seq>~12.8k (im=13, seq=13312 → 2.30e9 > 2.147e9) → negative-wrapped pointer → wild OOB GPU write. This corrupts output at N=1 (first-token argmax→0) and triggers a hard GPU command-buffer fault/reset at N≥3 (the wild write lands on a concurrent slot's live page; the observed `InnocentVictim`/`SubmissionsIgnored` codes are reset collateral, not the originator). Confirmed by a zero-build spike: `HF2Q_GLOBAL_FA=1` (which bypasses this kernel via the O(seq) FA path) makes N=8 @16k pass clean. Src-side offsets already used u64; V2 kernel (`:415`) was already correct.

**Fix** (mlx-native `8b16039`, codex-reviewed): widen the V1 dst offset to `uint64_t`, promoting each factor *before* the multiply (mirroring the src u64 strides and V2). Pure address arithmetic; byte-identical for all in-range cases. **Validated** (guarded, validation OFF, APEX Q5_K_M): `slot_aware_n8_per_slot_parity_vs_serial` byte-identical; 16k×8 ×3 → 3/3 clean (was 3/3 fault); N=1@16k first token real (was corruption); 2k×8 no regression.

**Next wall (separate milestone).** The NO-FA path's `pf_kq[nh,seq,seq]` is **O(seq²) F32** (~17GB@16k; guard-kills 16k→20k at N=8) → 32k/slot is not reachable on this path for memory reasons (not a fault — the GPU is now healthy there). To reach the full target, route global D=512 long-context layers through the **O(seq) FA path** (whose §0.19 determinism caveat is a non-issue for the single-process deployment).

---


## 7.S019 — Long-context prefill greedy non-determinism: mm_id `short` token-index overflow (2026-06-30, RESOLVED)

**Milestone.** On the real repo-to-cve workload (gemma-4-ara, greedy/temp=0, ≥8k context), single-process output was non-deterministic run-to-run (the "§0.19" bug). Prior framing held it was contention-only / a non-issue for single-server; that collapsed once measured at long context single-process (8k → 11–19 distinct/30; ≤~2k clean). Root-caused and fixed under the kata (hypothesis → spike → reformulate → codex → ADR → execute → prove), gated on byte-parity.

**Discovery arc (what it was NOT).** A clean single-process A/B ladder (probe `HF2Q_BENCH_REPEAT` fingerprinting, suppression-immune — readback drains the race and falsely shows deterministic) localized the carrier and refuted a graveyard of prior hypotheses: forcing the per-row `mv_id` path → deterministic (1/20) while the pooled grouped-GEMM `mm_id` → flaky (11/20) ⇒ carrier is the pooled path; disabling the tensor matmul2d variant → scalar `mm_id` still flaky ⇒ NOT the matmul2d/`sc`-alias family (the prior session's suspect); a cross-call scratch WAR barrier → no effect; `HF2Q_FORCE_SERIAL_DISPATCH=1` → no effect ⇒ NOT intra-encoder concurrent dispatch; codex's write-back-race hypothesis → refuted by the actual code (slot-preserving distinct-row store, not `+=`); the partial-tile distribution (`HF2Q_DUMP_HTPE` probe) → 6k-clean and 8k-flaky have near-identical partial-tile counts ⇒ NOT partial tiles. A `gate_up→mv, down→pooled` split isolated the carrier to the **down projection's** pooled call alone.

**Root cause.** In the pooled `mul_mm_id` kernels (`mlx-native/src/shaders/quantized_matmul_id_mm.metal` + `…_mm_tensor.metal`), the token/row index `i12` (input gather `y = src1 + nb12*i12`) and `idt` (output write-back `D = dst + idt*ne1*ne0`) were declared **`short`**. hf2q flattened the peer's `[K, n_expert_used, n_tokens]` src1 layout to a flat `[n_tokens, K]`, so `i12 = id` ranges `0..n_tokens-1`. For the MoE **down** projection `n_tokens = seq_len*top_k = 65536` at 8k (131072 at 16k) → `short` overflows at 32768 → negative index → `nb12*i12` (u64×negative) and the dst offset wrap to **OOB device addresses** (read/write of run-varying memory). This produced **both wrong output and run-to-run non-determinism** at long context. gate_up's `i12 = id/8 ≤ seq_len-1` and the dense `mul_mm` row index ≤ seq_len do not overflow — explaining dense-clean + down-is-the-carrier. (The non-monotonic 6k-clean/8k-flaky/16k-clean pattern is OOB-landing luck per allocation layout; the fix corrects all lengths.)

**Fix** (mlx-native `f070d50`, codex-reviewed SHIP-WITH-CHANGES): `i12`/`idt` `short`→`int` in both kernels, and force the gather + write-back **element offsets to 64-bit** (promote each factor before multiply, mirroring the §7.LCP int32 dst-offset fix). Pure address arithmetic; byte-identical for `n_tokens ≤ 32768`.

**Validated** (gemma4-ara APEX Q5_K_M, guarded, single process, greedy): 8k 10–12/20 (16/16 @128tok) → **1/20 (1/30 @128tok×30)**; first decode token `108` (wrong) → `4427` = the value the independent `mv_id` reference produces ⇒ it was **also a correctness bug**, now correct; 6k/16k deterministic; no GPU faults; `slot_aware_n8` + `n4` `per_slot_parity_vs_serial` byte-identity gates **GREEN**.

**Instrument (committed 2026-07-01).** The determinism-ladder probe this milestone used now lives permanently in `slot_aware_n4_batched_body_throughput_probe` (`engine.rs`), all env-gated with zero default-path impact: `HF2Q_BENCH_REPEAT=R` (R single-process rounds, per-round FNV-1a-64 output fingerprint, early-return), `HF2Q_BENCH_CONC=1` (each round runs `HF2Q_BENCH_N` streams concurrently through the live admission path — the N>1 concurrency ladder), `HF2Q_BENCH_TOKENS`/`HF2Q_BENCH_PROMPT_LEN` (decode length / synthetic long-prompt padding for realistic-context ladders), `HF2Q_DUMP_FPRINT=1` (per-stream fingerprints on the timed throughput round), `HF2Q_BENCH_SETTLE_MS` (inter-round settle). The full-TQ K-quant probe wiring from the killed §7.LCP K-quant initiative (`HF2Q_BATCHED_FULL_TQ`) was NOT committed — reverted per the NO-GO; its numbers are preserved in §7.LCP.

---

## 7.32K — Long-context prefill O(seq²) wall: seq-bound the global-layer NO-FA pin at 8192 (2026-07-01, SHIPPED)

**Milestone.** The §7.LCP "next wall": the real workload (8 concurrent agent connections × ~32k context) could not reach 32k/slot because single-seq/per-slot prefill routes global D=512 layers through the tensor-mm NO-FA path (`force_global_nofa`, `forward_prefill_batched.rs`), whose `pf_kq [nh, seq, seq]` F32 scratch is O(seq²): 4.3 GB @8k, 17.2 GB @16k, **68.7 GB @32k** — memory-unreachable. Priority order (operator, restated 2026-07-01): **coherence > speed** — the FA route ships only on a clean determinism ladder.

**Hypothesis (H1, pre-registered).** The F16-D512 FA prefill path is now deterministic for single-seq long prompts: the 2026-06-25 "multi-chunk non-determinism" verdict (which created the pin, "conservative until §0.19 determinism is re-validated end-to-end for single long prompts") predates four root-cause fixes in its causal neighborhood — the FA blk-fix (cb9806c, masked-tile skip), the mask-corruption remask fix (609dfdc6), the mm_id `short` token-index overflow (mlx-native f070d50, §7.S019 — the actual carrier of the "8k non-determinism" long mis-attributed to FA), and the NO-FA int32 dst-offset overflow (mlx-native 8b16039, §7.LCP). Codex pre-spike review (APPROVE-WITH-CHANGES): treat H1 strictly as hypothesis — the fixes are confounder-removals, not proof; N=1 ladders insufficient, an N=8 concurrent ladder required (added: `HF2Q_BENCH_CONC`, commit 3b0f87dc).

**Spike (instrument = §7.S019 ladder; interleaved A/B batches per the batch-variability trap; A = default tensor-mm globals, B = `HF2Q_GLOBAL_FA=1` FA globals; gemma4-ara APEX Q5_K_M, single process, greedy, 64-tok gens, synthetic distinct-band prompts):**

| rung | config | A distinct | B distinct | verdict |
|---|---|---|---|---|
| S1 | N=1 @8192, 3×10 reps interleaved | 1/30 | 1/30 | both deterministic; first decode token 4427 (= §7.S019 reference) |
| S1B | N=8 CONCURRENT @8192, 2×10 reps interleaved | 8×1/20 | 8×1/20 | per-stream deterministic AND stream-0 == its N=1 fingerprint on BOTH routes (concurrency-invariant) |
| S2 | N=1 @16384, 20 reps | — | 1/20 | FA deterministic at 16k |
| S3A | N=8 × 32000, 1-tok smoke | — | 8/8 clean | ~33.4–34.6 s per 32k slot prefill; no fault; no OOM; 8 distinct coherent outputs |
| S3B | N=8 × 32000 × 64 tok × 3 rounds | — | 8 × 1 distinct/3 | zero faults — **the full 32k×8 target runs deterministically** |

(A ≠ B by output fingerprint — expected: different reduction order flips near-tie argmaxes; the bar is per-path determinism + coherence, not cross-path byte-equality.) **Speed (same logs, N=1 mean prefill):** 8k A=3969 ms vs B=4593 ms (tensor-mm ~14% faster at 8k); 16k A≈11591 ms vs B=11082 ms (parity). So **T=8192** is supported on three axes: determinism-proven domain (zero behavior change ≤8192), memory knee (peak transient pf_kq ≤4.3 GB — laptop-fit), and speed (tensor-mm wins ≤8k only; FA is the only option above on memory).

**Fix (codex APPROVE-WITH-CHANGES, changes applied).** `GLOBAL_NOFA_MAX_SEQ = 8192`: `force_global_nofa` gains `seq_len <= 8192`. Domains after: seq ≤ 64 = F16 FA single-chunk (unchanged); 64 < seq ≤ 8192 = tensor-mm globals (unchanged — the §0.19-proven default domain); seq > 8192 = F16-D512 FA globals (O(seq); the §7.32K ladder-proven domain). `need_nofa_bufs` follows → no `pf_kq` above 8192. Escapes precisely documented: `HF2Q_GLOBAL_FA=1` = FA globals at any seq>64; `HF2Q_NO_FA=1` = tensor-mm wherever it can run (seq ≥ 32 kernel guard, including >8192 — O(seq²) by explicit operator choice). Codex-flagged log-line fix: `Batched prefill:` now prints the global-layer route separately (`globals=`). Multi-seq (iter-G(a)) and soft-token paths unaffected (`multi_seq_prefill.is_none()` stays in the gate).

**Validation (default binary, no env overrides unless stated) — ALL GREEN 2026-07-01.** `slot_aware_n4`/`n8_per_slot_parity_vs_serial` byte-identity OK. **g1 @8192:** `globals=tensor-mm`, 1 distinct/10, fingerprint `32c29eb8cd754ce4` = the pre-change value byte-exactly (≤8192 domain provably untouched). **g2 @8200:** `globals=flash-attn`, 1/5 (boundary comparator proven). **g3 @12k:** FA, 1/10 (mid-domain interpolation rung). **g4 @16k:** FA, 1/10, fingerprint `5d6030f0ac8c27c8` = the spike's `HF2Q_GLOBAL_FA=1` value byte-exactly — the flip lands precisely the pre-validated behavior, not merely *a* deterministic one. **g5 N=8 concurrent @12k:** 8 streams × 1 distinct/10, stream-0 == its N=1 fingerprint (concurrency-invariant in the flipped domain). **g6 N=8 × 32000 × 64 tok ×2 rounds, DEFAULT config:** zero faults, 8 streams × 1 distinct, all 8 fingerprints byte-identical to the spike's S3B run — **the 32k×8 target is now served by the default binary, deterministically.** **g7 xlen smoke (`HF2Q_DFLASH_XLEN_SDPA=1`) @12k:** 1/2, fingerprint == the non-xlen g3 value (xlen orthogonal).

**Result.** The §7.LCP "next wall" is closed: 8 concurrent ~32k-context connections (the real agent workload) prefill via O(seq) FA globals with no O(seq²) `pf_kq` (would have been 68.7 GB), no GPU faults, byte-stable outputs, with zero behavior change for all traffic ≤ 8192. Remaining speed work (0.89× peer decode at 8k×8, K-quant batched kernel) is the separate M-SPEED-LC milestone.

---
## 7.QWEN — bounded prefill transactions and fatal-device ownership (2026-08-08)

The Qwen SlotAware driver previously bypassed the scheduler's prefill phase:
admission ran the entire uncached suffix synchronously and installed Decode
only after first-token sampling. An 87,972-token tool prompt therefore starved
an admitted 552-token stream and exceeded Metal's command-buffer watchdog.
Reducing one kernel tile or FFN terminal K does not solve this architectural
ownership error because the worker still cannot schedule or cancel between
outer graph transactions.

Qwen now installs `Prefill` work at admission. One scheduling quantum advances
at most 2,048 prompt tokens; `Mixed` runs all eligible decode handles before
one prefill transaction, and a successful pending transaction rotates its
prefill handle behind other cold Qwen work. Scheduler accounting advances only
after the cache validates every full-attention and MTP cursor. Failed work is
never published as a partial cache ledger or anchor.

The recovery boundary is model-worker-wide for a typed fatal Metal
command-buffer/watchdog/ignored-submission error, including device-loss
reports. That path closes the receiver before draining
outstanding pre-close permits, fails every active and buffered reply once,
marks readiness false, and performs no later Metal submission or cache reset.
Request-local validation, client cancellation, and bounded SSE backpressure
remain slot-local. A thread blocked inside Objective-C command-buffer
allocation cannot classify its own hang, so a mode-neutral `EngineSupervisor`
outside the worker observes an armed transaction lease. Deadline expiry is
one-way: `/readyz` and new generation fail closed, unary/SSE waiters terminate,
and a late Metal return cannot publish scheduler/cache state or resume work.
ADR-019's native lifetime correction removes the deterministic ownership
cliff; OS supervision remains the only safe authority for reclaiming and
restarting a poisoned process/device generation.

Transaction size and scheduling remain family-specific. The shared fatal
worker boundary now covers Qwen, Gemma, and DeepSeek, but it does not unify
their forward graphs. Gemma's candidate 4,096-token text transaction and
DeepSeek's native verifier transaction require separate parity and latency
gates; neither inherits Qwen's 2,048-token constant.

The production Qwen SlotAware contract includes bounded multimodal prefill.
Embed work is limited to one <=2,048-token forward per admission quantum.
Soft-token, DeepStack, and 3D-position state is retained by the installed
prefill work, validated before the first Metal transaction, and sliced by the
same authoritative prompt offset as the language-model tokens. Accepting and
then dropping those fields remains forbidden. SerialFifo retains its
historical multimodal path, but the canonical Qwen3.8 launcher uses
SlotAware/inflight-batched serving.

An idle Qwen text-only prompt anchor may be restored for a later request whose
first image begins strictly after that anchor. This is a narrow span-local
exception to request-global vision-fingerprint equality: the incoming request
must prove that every soft-token and DeepStack position is in the suffix and
that all four mRoPE axes over the restored prefix are ordinary text positions.
Only the snapshotted prompt anchor is eligible; a longer live retained cursor
is not. Image-bearing anchors, active-owner affinity, missing position proof,
and changed image fingerprints remain exact-match-only and fail closed.

This span-local identity rule follows the block-local multimedia identity used
by vLLM's automatic prefix cache rather than attaching a request-global media
hash to every earlier text block. A future cache-layout revision may encode a
chained text/media event identity directly. The present correction deliberately
does not broaden reuse beyond the observed first-image-after-text failure.

## 7.GEMMA-PREFILL — candidate resumable text transactions (2026-08-08)

The Qwen audit exposed the same admission-time starvation class in Gemma:
SlotAware text admission ran the complete prompt before the scheduler could
decode a peer or observe cancellation. The next-release candidate installs a
Gemma `Prefill` state for plain-text prompts above 4,096 tokens. Each step
advances at most 4,096 tokens and never crosses the stable-prefix boundary.
`Mixed` decodes first, successful pending work yields its prefill turn, and
the first sampled token/anchor/SSE seed is produced only by final `Ready`.

The limit is per Metal transaction, not per logical lane. Cross-slot admission
validates every lane before scheduler admission and coalesces only a contiguous
FIFO class whose aggregate rendered rows are at most 4,096. Cold and stable
resume classes do not reorder across each other; the overflow request and its
tail return to the front of the worker-local queue. The production engine owns
the aggregate bound: its collector, installed-state planner, and stable-resume
planner validate the rows before either multi-sequence forward helper is
called. The lower-level helpers validate tensor/KV shape but are not public
serving admission APIs, so tests and hardware receipts must bind the engine
planner rather than claim an independent helper-side limit. This prevents the
serving path from multiplying the transaction by `max_slots` (16,384 rows at
the canonical four slots or 32,768 at the supported maximum eight).

Qualification receipts distinguish per-slot bounded work, installed aggregate
work and ADR-063 cold-stable joint admission. Scalar completion rows never
prove multi-request execution. A cold-stable completion's boundary-plus-cue
sum is the conservative source-admission bound, not an independently measured
Metal-forward size. Both four- and eight-slot processes run a synchronized
cold source-tool cohort after their measured workloads. Its byte-exact tool
results and positive joint completion must be retained in the cohort's own
append-only log interval, bound to the original prefix, byte offset and raw
request/response hashes. An earlier unrelated joint event cannot substitute.
The 4,096-row cap, non-cap-sized transaction requirement, existing workloads,
route defaults and supervision deadlines remain unchanged. Focused harness
proof does not replace fresh exact-signed-artifact qualification.

Gemma's persistent HB, hybrid, dense, and MLX sequence cursors previously were
not a production transaction ledger. The candidate prevalidates every engaged
cursor, performs the GPU forward, then commits all cursor rows together before
advancing scheduler accounting. Cursor disagreement or reset failure is a
worker invariant failure; a typed Metal command-buffer failure enters the
shared fail-stop path without any reset or later submission. Long soft-token
prefill remains unsupported because the resume surface explicitly rejects
soft tokens. The 4,096-token cap is provisional until fresh-versus-reused
bounded real-model parity and the long-overlap/cancellation gates pass.

The original boundary falsifier compared the production `4,096 + 4,096 + 1`
plan with one monolithic 8,193-token prefill. On the exact packed `4dcd5430`
candidate, the two computations selected the same first decode token (`122154`)
but later produced different greedy continuations; forcing global layers onto
flash attention did not remove the split. This is a floating-point graph
comparison, not a cache/reset test: monolithic and transaction-bounded prefills
use different reduction shapes. The release falsifier therefore uses a fresh
one-slot bounded worker as the reference and compares it with the same bounded
plan after the physical slot has completed an unrelated 4,096-token request.
Both requests must advertise zero cached tokens. Any stale KV, cursor, mounted
view, or prompt ledger still fails that same-plan fresh-versus-reused identity.

### Failed Gemma aggregate-batch/coalescing spike (2026-08-09)

The first exact `0.1.4` candidate kept every Gemma transaction within 4,096
rows, but the canonical four-agent gate then processed each 13,936-token
tool-result continuation as `4,096 + 2,223 + 4` and all four responses took
36 seconds (16-second gate). A spike raised only the homogeneous cross-slot
aggregate ceiling to 32,768 and held stable continuations behind the active
cohort. It reformed two two-lane suffix batches of roughly 12,638 total rows;
each batch took about 8.1 seconds. One fresh trial still reached 17 seconds and
failed; an immediate same-process repeat reached the 16-second boundary.

Increasing idle stable coalescing from 25 to 100 ms did form four-lane batches,
but exposed a real ownership race: an earlier agent's 119-token cold probe
could reserve another agent's exact retained-cache arena before that delayed
stable continuation was admitted, producing `Gemma stable resume could not
reserve exact cache slot`. Falling that request back to bounded cold prefill
removed the 500 but also removed its cache credit; the fresh four-agent gate
then observed zero reused tokens and 25--35-second tool-result turns.

Those spike changes were removed. The evidence rules out a larger eager cap,
queue timing, and cold fallback as release solutions. A future performance
iteration must either batch the installed resumable states themselves or keep
stable-batch cohort/terminal ownership until every member can advance without
allowing a later turn to evict a peer's anchor. The 4,096 fail-closed candidate
remains the source contract until that design passes the full gate.

### Installed-state aggregate-bounded Gemma spike (2026-08-09)

The next spike implemented the first option without reopening the unsafe eager
ceiling. Admission installs a contiguous FIFO prefix of compatible long
plain-text requests without GPU work. A prefill scheduling quantum then plans
one transaction whose aggregate rows remain at or below 4,096 and divides
those rows across the installed lanes. Four equal lanes therefore advance
1,024 rows each; cursor validation, the single batched forward, all-regime
cursor commit, scheduler accounting, anchor publication, and reply ownership
remain ordered at the same transaction boundary.

A functional M5 Max run of binary
`e3a4b165d73b96fa6b63265d6ae52176b5fa116ddc87fc1de0977c1dd3b80edc`
proved that the production path actually formed four-lane 4,096-row
transactions. The four 14,006-token tool-result prompts each retained 7,687
cached tokens, completed with valid responses, reported no fatal worker error,
and shut down cleanly. Later transactions measured 2.53, 2.71, 2.81, and 2.98
seconds for 4,096 aggregate rows before the 684-row and 16-row tails.

That run drew from battery power. All four end-to-end continuations were
reported as 17 seconds by the gate's one-second-resolution timer, one second
above the 16-second contract. The result is therefore useful correctness and
falsification evidence, but neither a performance pass nor a reason to relax
the gate. The implementation remains an Unreleased candidate pending an
unchanged AC-power rerun with clear thermals, followed by the exact parity,
cancellation, native-population, and four-agent gates in the shipping
contract.

## 7.CACHE-LIFECYCLE — active-prefix ownership and cancellation rollback (2026-08-09)

The first public `0.1.5` OpenCode sessions exposed a cross-family lifecycle
failure that ordinary exact-replay tests did not cover. A completed long turn
could retain roughly 100K prompt tokens in one physical slot while an exact
retry or extension arrived during work that still owned that slot. The selectors
scored only idle metadata, or scored active metadata and then excluded its slot
at reservation time. The request was consequently admitted cold into another
free slot. The operator saw prompt progress return to zero even though the
shared conversation prefix had just completed.

The candidate uses one tri-state affinity contract in Qwen, Gemma, and
DeepSeek. A reusable idle prefix is runnable. A strictly stronger active or
reserved prefix is a wait condition, not a cache hit and not a cold request.
An equal idle match wins so an unrelated active lane cannot create needless
head-of-line blocking. Active prefill prompt tokens participate in affinity
even before a retained ledger or anchor has been published. Queue selection
and physical-slot reservation consume the same classification; they may not
independently reinterpret a request's cache state.

Cancellation is a transaction boundary, not permission to erase committed
conversation state. Each request begins with a private rollback checkpoint.
Gemma and DeepSeek keep anchors captured while the request advances as private
candidates until the request succeeds. Qwen has one explicit earlier commit
point: after a bounded prefill transaction successfully reaches the stable
pre-generation boundary, it installs that checkpoint before checking the
post-transaction disconnect edge. That committed prompt checkpoint may
supersede Qwen's pre-request rollback metadata; the later generation tail is
still private. On client disconnect, each family restores only a nonempty,
position-consistent, unpoisoned committed checkpoint and republishes its
matching token ledger. If validation or restoration fails, the slot resets
cold. Gemma applies commit-before-disconnect ordering to its all-regime cursor;
DeepSeek keeps the committed turn anchor separate from the mutable in-request
candidate.

The same rollback applies to an ordinary, nonfatal resumable-prefill failure:
Gemma restores each affected lane independently from its owned checkpoint,
DeepSeek restores or cold-resets before reuse, and Qwen never republishes a
cursor whose transaction did not complete. A fatal GPU or cursor invariant
still poisons the worker; rollback is not an in-process recovery mechanism for
an unhealthy Metal device.

Two adjacent invalidation rules are part of the same contract. Inline Embed
may borrow an idle physical slot, but it must clear that slot's retained ledger
and prompt anchor before the embedding forward mutates or resets its KV. A dead
stream is resolved before free-slot and active-affinity gating in every family.
Qwen additionally resolves a deterministic terminal-response-cache hit before
those gates because that replay needs no physical KV. Gemma and DeepSeek do not
advertise that Qwen-only cache; they replay their retained family-specific KV
checkpoint instead. Qwen response-cache keys include `reasoning_forced_open`;
stable-prefix layout metadata remains excluded because it does not change
response semantics. Requests with `logprobs=true` bypass terminal response
caching because the cache does not retain the live per-token logprob payload;
replaying only text would silently change the OpenAI response.

The worker-owned wait queue is bounded to the public request-channel capacity
for ordinary requests, with one non-evictable Shutdown sentinel. Intake first
removes dead streams, then classifies cache/slot readiness. When the bound is
full, runnable work may displace the newest active-prefix waiter, but never an
earlier runnable request or Shutdown; every displaced request receives an
explicit busy terminal. This keeps a full set of active-prefix waiters from
hiding a later cache hit, free-slot request, control, or shutdown.

Model-free selector, persistence, short-tail, and rollback-policy tests are
necessary but not release authority. `scripts/test_agentic_cache_lifecycle.sh`
is the cross-family user-shaped gate: on a fresh one-model process it builds a
long required-tool turn, proves a cached continuation, starts a long streamed
turn, submits its exact retry while the strongest prefix is active, cancels
the owner, requires the queued retry to report substantial cached
tokens, then reuses the arena for an unrelated exact-output conversation and
rejects private-prefix-sized reuse or semantic leakage. Qwen, Gemma, and
DeepSeek must each pass that unchanged gate from the exact packed artifact,
one model process at a time, before a change to this shared serving/cache path
is called qualified. The manual `.github/workflows/cache-lifecycle.yml`
workflow is the executable authority for that requirement: it consumes an
exact packed, signed candidate from
`.github/workflows/standalone-candidate.yml`, holds a `caffeinate` assertion,
checks AC power continuously, and runs one large-model process at a time. In
addition to the shared lifecycle, it runs Qwen's deterministic overlap,
three cold four-agent waves, native heap series, and fresh one-slot disconnect;
Gemma's long-prefill overlap/cancellation, four- and eight-slot transaction
caps, native heap series, and exact fresh/reused bounded output parity; and DeepSeek's
cached-suffix cancellation matrix, lopsided overlap with terminal parking, and
two fresh four-agent waves. It uploads one manifest binding the source SHA,
crate SHA-256, binary SHA-256, protected GGUF SHA-256 values, every receipt
digest, and the load-bearing result fields. Guard-process health and the
visible `caffeinate` assertion are checked before and after every family and
immediately before the manifest is sealed; the text-only Gemma lane explicitly
disables any local-default projector. The manifest is model-qualification
evidence, not standalone publication authority. `.github/workflows/release.yml`
independently consumes and verifies the packed, signed, notarized candidate;
it does not require the large-model workflow when those governed paths are
unchanged.

Exact-main run `31730699128` passed the complete DeepSeek and Gemma matrices,
including both thermally guarded four-slot waves, the independently settled
eight-slot wave, long-context rollback/cache tests, and release-profile Gemma
parity. It then failed before Qwen inference. The final Gemma Cargo integration
test had legitimately relinked the package-local `target/release/hf2q`: the
gate's original receipt-bound executable was
`9760d41e1ea1776e04c4c1096b0feef6cc86fa05a681a5c8a76edc11df5d7c16`,
while that pathname became
`cabb3c0848577135ae0451e37c8d8109e4beb1402b92556b1453ba8b313195ee`.
The Qwen server loaded and became ready, received zero chat requests, and was
cleanly stopped after the cumulative harness rejected the binary identity.
This is artifact-provenance failure evidence, not a Qwen cache or inference
failure. The workflow now executes a digest-verified copy under runner temp,
passes its build-time digest as a separate required wrapper input, and rechecks
that external digest before startup and every model load; a model-free
contract mutates the original Cargo target and proves the sealed copy remains
executable and byte-identical. Run `31730699128` is not release authority, and
a new exact-main packed hardware run remains mandatory.

Exact-main run `31755150906` attempt 4 proved that sealed handoff under the
real Cargo relink: the package-local executable changed from
`6cdccd987f30f7d5fd0a6a2fa0894a99bb44dbef03a5e19a4fe4d6c1e242bdd5`
to `4008fe23462ffaa9716851b0a3947baef6f9444bdee17add08584e54fbfbf889`
during the final Gemma integration test, while the external serving copy
remained `6cdccd987f30f7d5fd0a6a2fa0894a99bb44dbef03a5e19a4fe4d6c1e242bdd5`.
The run completed the full DeepSeek and Gemma matrices, including Gemma's
eight-agent wave and all four exact-output parity tests. Qwen then loaded that
sealed executable, accepted its 552-token short lane and 87,972-token overlap
lane, emitted the short semantic response, and advanced the long lane through
16,384 prompt tokens. At `2026-08-13 22:58:33 -0700`, macOS entered
`Clamshell Sleep` DarkWake on AC power while all three bound `caffeinate`
guards were still live. The gate stopped at 22:58:36; cleanup released the
inner assertions at 22:58:37 and the outer assertion at 22:58:38, after which
macOS recorded the full two-second Sleep state. The run is not release
authority.

Exact-main packed run `31804314143` subsequently passed every DeepSeek and
Gemma release gate, including both Deep cold waves, Gemma's N=4/N=8 waves and
parity suite, and the cross-family cache lifecycle. Qwen then passed its public
87,972-token/347-tool overlap, all three four-agent cache waves, heap bounds,
and its shared active-prefix cancellation/retry/isolation lifecycle. The final
fresh one-slot prefill-cancellation harness stopped before exercising recovery:
it expected to observe exactly three 2,048-token transactions but first read
four. No disconnect or Qwen cancellation had yet reached the server, and the
partial SSE had no successful terminal.

The failure was in the observer. Its nominal 50 ms progress loop performed a
complete `pmset -g log` capture on every iteration. That capture measured 2.06
seconds on the release host while the four observed Qwen transactions took
1.36–1.58 seconds each, so the guard itself could advance the observation from
two committed transactions to four. The cancellation gate now validates power
immediately before the request, polls only the append-only transaction log,
freezes the first observed third boundary, disconnects immediately, and then
validates power again. This does not relax runtime acceptance: the existing
post-disconnect checks still allow at most one already-submitted atomic
transaction, require the cancellation metric to advance exactly once, require
stability, reject `[DONE]`/terminal success, and prove the same single physical
slot returns an exact `OK` control response. Run `31804314143` is strong
cross-family partial evidence but not release authority; the repaired unchanged
packed gate must pass from a new exact-main SHA. A focused discriminator then
ran the repaired script against the same Qwen GGUF
(`f2c702182a4661d2cef573b388ff23336ce65aabb112762d1c1a24d4ba0cbc25`)
and source-equivalent 0.1.6 runtime bytes
(`eb82f8bc45bb543d962acfe998c461e1d37e94bd6c73f0e1b7ea1f0d4414e635`).
It passed with transaction counts `3 -> 4 -> 4`, cancellation delta 1, no
successful terminal, ready 200 before and after, exact `OK` reuse in the same
single slot in 0.415 seconds, and power-event delta 0. Its summary SHA-256 is
`69486118aaafc58daeaf890f3e89a5aae5f4d9e7df1387304e56083058078d1f`.
Because the repaired scripts were not yet an immutable packed candidate, this
is focused causal confirmation only, not release authority.

The later exact-main run `48700817567` on
`c2d52a160d9963260182ee2c47c2608a90c1b0f9` completed all DeepSeek and Gemma
phases and Qwen process A, then failed the one-slot cancellation collector.
Production explicitly selected a 4,096-token ceiling for its single slot
(the multi-slot ceiling remains 2,048). The request disconnected after three
commits, finished one in-flight commit, stopped advancing, and recovered with
an exact `OK`; the collector nevertheless applied its four-slot 2,048-token
prefix assertion. The failed canonical result remains failed.

Cancellation evidence MUST bind exactly one production ceiling witness to the
declared slot count and validate contiguous request-scoped chunks against that
observed positive ceiling, bounded by the existing 4,096-token maximum. Retain
the witness and its digest in the receipt. The four-slot overlap validators
remain strict at 2,048 tokens. Disconnect after exactly three commits, at most
one in-flight transaction, stability, no successful cancellation terminal,
readiness and exact same-slot `OK` recovery are unchanged. This collector
correction neither changes the scheduler nor qualifies the full release gate;
a fresh exact-main packed run remains required.

On 2026-12-11 the operator replaced the historical GQA ABBA release
obligation with production-default qualification. Tests must protect the
current product contract, not require an implementation that normal serving
no longer executes. This explicitly amends the former mandatory comparison;
it does not turn its failed observations into passes.

Exact-main run `48724794693` on
`e2ead2238c63870ce5ed0d37d78b018e09e2aed9` passed all five builds, eight
DeepSeek phases, nine Gemma phases, both Qwen process phases and the first
Qwen3.8 arm. Both Qwen3.8 long requests completed 105,097 prompt and 512 output
tokens with identical semantic bytes. The second arm failed its GQA witness:
default DFlash2 accepted 511 tokens over 127 rounds through tiled verification,
so the ordinary single-token GQA dispatcher was not exercised. It finished
within 280 seconds under the existing 540-second ticket. Fair thermal samples
were admissible; neither thermals nor a timeout caused the failure. The run
remains failed and does not qualify the replacement contract.

The canonical profile now requires one `qwen38-production-default` ticket and
the existing `qwen38-structured` ticket. The fresh default server must use the
exact signed binary and pinned model, discover the actual loaded ID, and bind
that ID to both canonical requests and responses. It emits 512 greedy tokens
at the original short and 100K–120K long prompts. Independent replay checks raw
artifacts, identities, response semantics, request-local decoder accounting,
timing arithmetic, readiness, fatal signatures and cleanup. Each request must
show positive DFlash2 work accounting for strictly more than half of generated
tokens after the prefill seed; startup or prewarm flags alone cannot qualify.
Request sequences must be unique and ordered, not necessarily consecutive.
Process-wide fused/tiled witnesses need not repeat for every request.

This noncomparative proof reports observed rates and model-reported TTFT; it
does not establish a speedup, streamed semantic TTFT, or equivalence for changed
arithmetic. The historical 15% GQA gain, cross-arm output comparison, spread,
short-regression and matched-arm thermal requirements do not apply to it.
There is no comparison-specific cooling/settle wait. Continuous Nominal/Fair
telemetry, five-second maximum gaps, source-bound offline replay and unchanged
520/525/540-second ticket limits remain mandatory. Structured unary/SSE and
native-tool coverage remains required.

The original strict GQA benchmark remains available only through the explicit
`qwen38-gqa-benchmark` profile. It intentionally selects ordinary-target
decoding with `HF2Q_DFLASH2=0` and `QWEN38_SPECULATION=off`; these controls never
apply to production-default qualification. Four sealed `off/auto/auto/off`
arms and aggregation retain actual scalar-short/GQA-long witnesses, exact
outputs, original 15% gain, 2% short-regression and 5% spread bounds, and their
original thermal/settle requirements. Canonical and diagnostic plans bind
distinct closed phase sets; neither may borrow the other's sealed evidence.

That interruption also exposed a defect in the old power-event evidence: it
compared the total number of matching rows in the rolling `pmset -g log`.
The old matcher did not include `Entering DarkWake state`, and older matching
rows expired during the run, producing the false-failure diagnostic
`402 -> 401` before the later full-sleep row existed. A rollover without a new
event could false-fail, and equal numbers of expired and new matching rows
could fail open. The shared Qwen/DeepSeek/Gemma guard now captures full Sleep,
DarkWake, and thermal rows in baseline and final snapshots and compares them as
multisets. Rows removed by rollover do not count; every added row does. The
existing receipt fields are retained with a logical monotonic final count, and
model-free regressions cover pruning-only, pruning-plus-new-event, the exact
DarkWake shape, duplicate rows, empty baselines, missing snapshots, and capture
failure under Bash conditional/command-substitution contexts. Each powered
leaf gate takes one final snapshot after validating its temporary receipt and
before the atomic commit. The root manifest binds a sorted inventory of all
five expected baseline/final/new triplets; protected release replay rehashes
those bytes, recomputes every multiset delta, and requires every delta to be
empty. A new exact-main packed run remains mandatory.

Gemma's four-slot waves retain the release-default agentic latency limits. An
exact packed `fbcf46374f0cfa26ccc50080d1ed387f400536a2` M5 gate first passed
the 175,040-token overlap, cancellation rollback, 120,528-token cache lifecycle,
and isolation checks, then failed all four tool-result turns uniformly at
16.562–16.686 seconds against the unchanged 16-second ceiling. Historical
fresh four-slot waves at the same limit measured 12.156–14.399 seconds. That
failure is a gate-order defect, not authority to relax the SLO: the two
calibrated waves now run first on the fresh four-slot process, each after a
trailing 60 seconds of Nominal state, with fail-closed two-second sampling
through the entire cold/cached/tool-result wave. The destructive 175K/120K
soak follows only after both calibrated waves pass, and publication replays
the thermal logs and binds their digests. Full exact-artifact rerun authority
remains pending. Exact-main run `31691093129` independently passed both
DeepSeek calibrated waves and its complete overlap/cancellation/lifecycle
matrix. Gemma wave 1 also passed inference (13.886–14.008-second tool-result
turns, 7,111 retained tokens for all four agents) under entirely Nominal
telemetry, but the gate failed after the harness and before sealing the
terminal thermal summary: valid logs and the cleanup-created stop sentinel existed,
while the terminal thermal summary had not yet been written. The old
unsheltered process-state assignment could trigger `set -e` exactly as the
harness disappeared. Thermal supervision now runs in the release-gate process
around the background harness, retaining start-to-exit two-second sampling
without a stop-file/join handoff and treating a live-process probe failure as
fatal. That run is focused
failure evidence, not release authority; a new exact-main packed run remains
mandatory. The
eight-slot lane is the README's experimental correctness and aggregate-row-cap
probe, not an eight-slot latency SLO: it uses explicit 40-second cold-TTFT and
60-second whole-response and 30-second tool-result functional ceilings while
retaining the measured values in each agent receipt. An exact M5 Max
discriminator after 60 seconds of Nominal thermal state measured 25.279 seconds
cold and 23.932 seconds for the slowest concurrent tool-result turn. Protected
run `31701418005` then exposed that the wrapper had omitted the whole-response
override and inherited the shared 40-second default after the destructive
long-context soak: two cold responses took 40.965 and 40.979 seconds. A fresh
discriminator using that exact packed binary and model, again after 60 seconds
of continuously Nominal state, completed all eight cold responses in
27.943–28.023 seconds with 25.520-second TTFT, 7,112-token reuse, and
11.340–25.316-second tool-result turns. This is evidence for an explicit
functional envelope, not an eight-slot latency claim; the full packed-artifact
gate remains the authority for accepting the calibration. Exact-main protected
run `31714959928` then passed the complete preceding DeepSeek matrix and both
four-slot Gemma waves, overlap/cancellation, cache lifecycle, isolation, and
heap checks. Its fresh eight-slot process produced correct 7,119-token cold
requests with zero cold reuse, but that wave started after the destructive
Gemma soak without its own thermal settle or telemetry and reached first
semantic output at 40.882 seconds, 882 ms above the unchanged 40-second
functional ceiling. The missing telemetry means this run does not prove
thermal throttling; the passing semantics likewise do not make its timing
acceptable. The eight-slot path now reuses the same foreground-supervised
full-agent-wave contract as the calibrated four-slot waves: after process-b
has loaded the eight-slot model, it requires a new trailing 60 seconds of
Nominal state and then samples every two seconds through cold, cached,
automatic-tool, SSE, and tool-result completion. The atomic receipt binds its
phase, agent count, raw settle/measurement logs, and all eight cold-receipt
hashes; the release workflow independently rehashes and replays them. A new
exact-main packed run remains mandatory authority.
The accompanying real-model Gemma N=4/N=8, fresh/reused bounded-boundary, and
long-resume parity tests run in Cargo's optimized `release` profile, and their
receipt records `profile: "release"`. This is load-bearing: Metal scheduling
and command-buffer timing differ in debug builds, while production serves the
optimized binary. A debug-only divergence remains diagnostic evidence, but it
cannot substitute for or veto the production-profile release proof; any
release-profile divergence still fails the gate immediately.
For this release the protected model identities are DeepSeek
`936a97e68fe1a04185df149fcb833c3e1462ca5923fbf4ef3e7296bd78c7ad0d`,
Gemma `82beae39cdee643824dde5bc3fb1a3d6e2e4f8701572930163b0d703298bcf82`,
and Qwen `f2c702182a4661d2cef573b388ff23336ce65aabb112762d1c1a24d4ba0cbc25`
(SHA-256 of each GGUF). Repository variables carry both the canonical local
path and expected digest; changing either byte identity requires a new bound
hardware receipt.

### 6.1.65 Gemma N=8 tiny slot-prefill containment (2026-08-14)

Exact-main packed run `31823149737` passed the complete DeepSeek matrix and
the preceding Gemma hardware gates, then failed in Gemma's release-profile N=8
per-slot parity test before Qwen began. After a production batched decode, a
2–5-token cold slot-mounted batched prefill could intermittently return an
all-non-finite 262,144-entry logit row; the argmax buffer consequently retained
its negative-infinity initializer and selected token zero. A direct
decode-to-cold-prefill staircase reproduced that shape. Decode chunk sizes,
scalar decode, fused-head removal, fresh KV scaffolds, command-buffer owner
retention, periodic waits, and prefill/decode/combined Metal event chains
changed the failure rate or timing but did not eliminate the failure, so none
of those experiments belongs in the landing diff. Disabling only the
slot-mounted batched prefill passed the then-current direct staircase 64/64
and identified the smallest boundary for further containment; the original
tiny batched-prefill cause remains open behind that boundary.

The first production-worker test of the linear fallback then selected token
zero in three slots during prefill, before the first decode. Source inspection
localized this separate failure to pinned registry `mlx-native` 0.10.8:
`flash_attn_vec` processes K/V in 32-row tiles, masks the final partial tile,
but loads all 32 K and V rows before applying that mask. Its host-side contract
requires only `kv_capacity >= kv_seq_len`. The previous hf2q linear allocation
was the exact logical `prompt_len + max_decode_tokens` extent (3–6 rows in the
one-token discriminator and 26–29 under the normal 24-token budget), so the
first tile could cross a KV-head or buffer boundary and propagate non-finite
values. Pinned `mlx-native`'s `MlxDevice::alloc_buffer` path explicitly
zero-fills the allocation; rounding hf2q's physical capacity and restored-
cache requirement through the final complete tile therefore keeps those
unconditional reads in bounds and makes masked padding finite. This explains
the heap sensitivity and the all-non-finite row without attributing the
original batched-prefill failure to a different attention kernel.

The candidate therefore uses a conservative policy boundary rather than a
false root-cause claim:

- cold text work of 1–31 tokens uses the existing per-token slot-aware path;
  32 or more tokens retains the established batched throughput path;
- every global/linear dense KV allocation and restored-cache requirement is
  rounded through the final 32-row `flash_attn_vec` tile; sliding rings remain
  at their already tile-aligned 1,024-row capacity;
- a retained-prefix text suffix of 1–31 tokens appends through the existing
  slot-aware decode primitive, preserving the mounted cache instead of
  recomputing the full prompt; larger suffixes keep the suffix-aware batched
  live-resume graph;
- initial, installed, and stable cross-slot admission all reject or peel back
  a tiny phase to the single-request FIFO path, so the canonical
  `HF2Q_CROSS_SLOT_ADMIT=1` launcher cannot bypass the boundary;
- soft-token prefills retain their existing linear route, and
  `HF2Q_PREFILL_SLOT_BATCHED=0` remains the explicit diagnostic opt-out; and
- linear and batched prefill heads reject a non-finite argmax value after GPU
  completion. This catches the observed all-NaN/negative-infinity poison; it
  is not a claim that every individual logit is scanned for finiteness; and
- a prefill seed that exhausts `max_tokens=1` now finishes immediately,
  matching the serial reference instead of installing a decode state for a
  second token.

The direct staircase is a kernel discriminator, not worker, SSE, cache-
lifecycle, or release authority. It covers Hybrid and full-TQ/HB cache
regimes, cold 2–5-token admission, live 1/2/5-token suffixes after batched
decode, the real-model 31/32 policy boundary, the coalesced eight-prefill then
width-eight-decode shape, and the staggered width-one-through-eight shape
against independent cold references. The actual N=8 worker parity test retains
positive bounded repeat and output-token controls so zero-valued environment
overrides cannot make the gate vacuous. The protected gate must set and the
test itself requires canonical `HF2Q_CROSS_SLOT_ADMIT=1`; it separately runs
25 fresh-model N=8 worker rounds at `max_tokens=24` and at the one-token seed
budget. It also runs the direct tiny-prefill discriminator for 64 cold and 16
retained-suffix rounds in both Hybrid and full-TQ/HB regimes, and binds every
log and exact repeat/budget value into the parity receipt. Acceptance still
requires those proofs, the complete Gemma agentic/cache matrix, and the cross-
family lifecycle to pass from one newly sealed exact-main packed artifact.
Run `31823149737` and all local diagnostics remain failure analysis, not
release authority.

Focused validation of the dirty candidate used release-test binary SHA-256
`83bae9701ba2bb7a2a14b9aa46c5c14ddace338c8e03a7bcf0d7e75767a673bc`
on AC power with no recorded thermal warning. Fresh-model production-worker
parity passed 25/25 rounds at each of `max_tokens=1`, `2`, and `24`; the exact
logs hash to
`61eb3f16bb61c3c0eb25d92cfbf8351fdbc03411276bbbf7499071f1265fe8e2`,
`e3acd106c7d45417e42204dd131070626033b15fb010382fc379181e8d0e35aa`,
and `75d58a262f5ed245ad4bbeb77d2331c5354bc42e6fdf4d031dee38afbc7d82b2`.
The direct discriminator passed 64 cold/coalesced/staggered rounds plus 16
retained-suffix/31–32-boundary rounds in both the default Hybrid regime
(`aca729eeb32d7469a12107ef2c93ea146a2f44a11d318e27428b6d827a7d4631`)
and the full-TQ/HB opt-out
(`c407b706356bc95b4d6f4a7a40c56ceeaeb3e55c5db5fcf37dd35232787ce28f`).
These runs prove the candidate source shape on this host but are not an
immutable packed-artifact receipt and cannot replace the protected gate.

Qwen automatic-tool quality is prompt-sensitive at this quantization and must
not be conflated with KV correctness. A 2026-08-12 discriminator used the same
packed binary and exact rendered tokens with `tool_choice=auto`: the canonical
path under the former generic system prompt emitted a fenced pseudo-call both
cold and after restoring 6,676 tokens, exonerating the cache transition. The
release workload now uses the canonical `/opt/hf2q/Cargo.toml` path with an
operator-realistic system instruction that requires direct tool invocation and
forbids Markdown imitation. Its simulated tool result explicitly identifies
the `read_file` call as completed and directs the agent to answer without
repeating it; returned bytes still come from the exact packed Cargo.toml. Three
consecutive four-agent cohorts passed all 12 automatic calls and all 12
tool-result continuations with full response replay or stable-prefix reuse.
The final cumulative discriminator also passed the 87,972-token/44-chunk
overlap, all three four-agent waves, `/readyz`, zero power events, and bounded
native heap populations. These are focused M5 receipts for the harness repair,
not publication authority: the protected exact-source workflow must reproduce
them after the change is committed and packed. Per-agent and aggregate receipts
bind the SHA-256 of both the system prompt and tool-result envelope, while the
release verifier also requires the canonical path.

The pre-commit 0.1.6 candidate binary
`da970f10a3866048dfb1d2ce9f727e71c2aa31402374223265be3170cf1744bf`
passed that functional lifecycle on an M5 Max for all three families. Qwen
reused 103,910 tokens on the seed continuation and 104,043 after cancelling
the active owner; Gemma reused 112,115 and 112,271; DeepSeek reused 123,077 and
123,178. Every active stream ended without `[DONE]`, and every unrelated
conversation reported zero cached tokens and returned `ISOLATION_OK`. The
summary SHA-256 values are `c538ca38134defda1c37292d1465ecfd2ecc872fcdaa39ee2c0d0dff9be0e8e4`
(Qwen), `3a8622a34d6f11529f9d12d286c20c4c0dfa9a2af633eac495700f2e26c83a54`
(Gemma), and `67d18dec8594838ed1d40a55d4a524a8bdcd6fbe5ec1c48ecdceb99047ef2f56`
(DeepSeek). These are correctness receipts only: power was not continuously
bound for the full sequence, and the source was not yet an immutable packed
artifact. They do not discharge the exact-release requirement above.

## 7.DEEPSEEK-FAIRNESS — resumable cached suffixes and lopsided cohorts (2026-08-08)

DeepSeek's cold path already yielded at native verifier transactions, but a
meaningful retained-prefix suffix still replayed synchronously inside one
worker call. The candidate applies effective prefix selection once, credits
the reused prefix once, and advances only the suffix through the same atomic
resumable plan. Cached work carries `cold_wave=false` and never changes the
measured two-active-cold-prefill cohort width.

The prior cold barrier parked all decode-ready work, so a short request could
remain semantically silent behind a much longer peer. `Mixed` now runs one
decode tick before each remaining cold-prefill transaction. If that tick
finishes the lane, its final scheduler tick, terminal response, and physical
slot release are deferred until active cold prefill reaches zero; emitted SSE
deltas are not repeated. Production resolves each accounting result through
an explicit `Reinstall | Park | Finalize` ownership transition. The model-free
composition gate proves that a fresh terminal tick and repeated parked
selection emit no terminal event, retain the same handle generation, and let
barrier lift consume the reply exactly once. Central phase reconciliation
makes cancellation or ordinary failure of the last prefill return to
`Idle`/admission rather than
leaving an empty worker stuck in `Draining`.

A focused 2026-08-09 hardware gate then caught two staggered-request cases the
co-admitted four-agent receipt did not cover. `Idle` admission now opens when
any slot is free, allowing a cached suffix to join an existing decoder; a
cancelled cached suffix restores only a position-consistent, unpoisoned turn
anchor instead of deleting the reusable prefix. On release binary
`ee576b75e86623dd5887224450d37dcf6c9bad5d5f5f955338267ff6b9124076`, the
suffix yielded across three transactions with two peer decode-progress events
between them. Cancellation at transaction three stopped without another
transaction, incremented the counter once, emitted no terminal Done, and the
next request reused 7,174 cached tokens. `scripts/test_deepseek4_cached_suffix.sh`
is the reproducible focused gate; clean packed-artifact and full four-agent
receipts remain release requirements.

The cached-suffix gate explicitly disables thinking in its seed request and
inherits that request control in continuations, just as its semantic SSE peer
already does. Its contract is cache yielding, tool-result continuation,
cancellation and recovery, not reasoning quality. Under ADR-062 D1/D5 this
request-local control leaves production defaults unchanged. Canonical run
`48450721358` on `ecf1997e0b8d59f3dbfa4033d0747e55014ae1e6` passed
interactive overlap but stopped at the cached seed's `length` finish after
128 output tokens. The exact requested tool and path were present; that is
not a successful terminal finish, and the failed run remains failed. The
128-token limits, exact tool/path, required `tool_calls` finish, continuation
sentinel, overlap, cache and cancellation assertions remain unchanged. This
fixture correction requires fresh packed-source served proof; it does not
establish full B4 acceptance.

Scoped validation of source `30bb1031933392b63d51a6713e01aa1f67b18456`
used clean archive SHA-256
`fa0c0160eab0edf4eb512e94c2e3508c88d6dfff4e6ae301c58639f3e7bce281`
and explicitly reused the signed `ecf1997e` runtime after comparing all 1,786
archive members. Only the VCS stamp, this ADR and the fixture differed.
Source/packed syntax and existing cached-suffix contracts passed. The actual
packed consumer passed with a fresh canonical four-slot/524,288-context
server and a packed path no shorter than the failed path: 12 cached-suffix
transactions interleaved with 10 semantic-peer decode-progress reports.
Early, candidate-anchor and decode cancellations each incremented their
counter once, emitted no terminal Done and preserved the expected reusable
anchor (18,447 tokens; 63,392 after the completed continuation). Readiness,
owned power guard, server reaping, listener removal and unchanged model
identity passed. Receipt SHA-256:
`b82374fab2a34de1b018e51a1c04209f76d560d5c8c7057e7387f3e701f5e6be`.
This is scoped correctness proof with a reused runtime, not a new
build/signature, thermal qualification or full B4/release acceptance.

The subsequent public lopsided-overlap gate bound the interactive policy to
the 0.1.5 candidate binary
`cd8867820898eb33beb5523894084ed5af5a8cdbba92c4aaa8ca4bbb48150784`.
A 488-token short lane decoded beside a 94,576-token/347-tool cold prompt. The
first mixed cold transaction was capped at 256 tokens/two native windows; the
short lane generated 49 tokens in the first reporting window at about 9.16
tok/s and finished before the cold prefill. The long request retained exact
tool/SSE semantics, `/readyz` remained 200, and the powered receipt recorded
zero sleep or thermal events. Its atomic summary SHA-256 is
`6f93283e07f65952bbd314cc01b791e439875ed0ca7a8a72b4553378ae9c177c`.

## 7.KV-BUDGET-SPLIT — never-fits vs transient admission rejection (2026-08-20)

**Guarantees tune-up item 4.** Two independent source audits confirmed the
published contract "a 429 only ever means the box is busy right now" was
violated: `AdmitError::SlotBudgetExceeded` covered BOTH the transient
aggregate-pressure case (retained idle-slot high-water; recycling relieves
it) AND two permanent never-fits cases (FIFO `kv_bytes_needed >
per_slot_kv_budget_bytes`; SlotAware `kv_bytes_needed >
total_kv_budget_bytes` in isolation), all mapped to 429 + `Retry-After: 1`.
An agent honoring Retry-After on a request that can never fit loops forever.

**Decision (Decision #19 amendment).** Split the variant:

| Condition | Error | HTTP | Retry-After | `code` |
|---|---|---|---|---|
| queue + in-flight at cap | `AdmitError::QueueFull` | 429 | 1 | `queue_full` |
| aggregate retained high-water + request > shared budget | `AdmitError::SlotBudgetExceeded` | 429 | 1 | `slot_budget_exceeded` |
| request alone > per-slot budget (FIFO) or > total shared budget (SlotAware); `Engine::try_admit_budget` pre-stream check | `AdmitError::KvBudgetUnsatisfiable` / `EngineAdmitError::KvBudgetUnsatisfiable` | **400** | **none** | `kv_budget_unsatisfiable` |

The 400 carries `error_type: invalid_request_error` (OpenAI-family SDKs
treat it as terminal, matching context-length-exceeded conventions) and the
same operator-actionable needed/budget byte pair. Scheduler stats gain
`rejected_unsatisfiable_total`, separate from `rejected_429_total`. All 7
worker_run admit sites emit the `kv_budget_unsatisfiable:` anyhow prefix
alongside the existing `slot_budget_exceeded:` prefix;
`common_engine_error_response` sniffs both. Wire-shape pins:
`test_kv_budget_unsatisfiable_is_400_without_retry_after` (schema),
`a5d_seam_only_try_admit_budget_to_api_error_400_wire_shape` +
`a5d_seam_only_streaming_response_is_json_not_sse_when_over_budget`
(engine seam),
`a5d_chat_completions_stream_handler_returns_400_application_json_not_sse_when_kv_budget_unsatisfiable`
(production handler); transient paths keep their 429 pins
(`slot_aware_aggregate_pressure_returns_429_before_sse`,
`aggregate_pressure_never_returns_a_payloadless_queued_descriptor`,
`test_slot_budget_exceeded_is_429_with_retry_after`). 102/102 affected
tests green.

## 8. References

### vLLM
- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023. arXiv:2309.06180.
- vLLM source: `vllm/core/scheduler.py`, `vllm/attention/ops/paged_attn.py`.

### The peer
- `src/llama-kv-cache.cpp` — multi-seq KV cache implementation.
- `-cb` (continuous batching) CLI flag — admission-during-decode semantics.
- `src/llama-batch.cpp` — batch construction across multiple sequences.

### ADR-005 cross-references
- §"Concurrent-deployment scaling (deferred, future ADR)" (line 1097-1103) — the carve-out this ADR reopens.
- Resolved Question "Phase 2 scope refinement" Decision #1 (line 6652) — deferral decision with reopen trigger.
- Resolved Question "Phase 2 scope refinement" Decision #2 (line 6653) — FIFO contract this ADR preserves under `SchedulerPolicy::FifoSerial`.
- Resolved Question "Phase 2 scope refinement" Decision #19 (line 6679) — 429 + Retry-After contract preserved for transient pressure; amended 2026-08-20 by §7.KV-BUDGET-SPLIT (never-fits requests now 400 `kv_budget_unsatisfiable`, no Retry-After).
- Phase 4 §"Out of scope" (line 6439) — "Phase 4's pool is request-serial within each loaded model" — superseded by this ADR's Phase C cutover.

---

## 9. Why this is the right next step

Three orthogonal pressures converged on 2026-05-23:

1. **Operator activation**: explicit direction "2, 3, 4, 5 ← do this" against the deep-research findings, under the mantra "multi-week structural work is ALWAYS in scope".
2. **ADR-005 reopen slot is reserved**: not new architecture, not scope creep — Phase 2 deliberately carved out a future-ADR slot that this ADR fills.
3. **Existing footholds**: `HybridKvCache` already carries `n_seqs` in buffer shape; `HotSwapManager` separates per-model from per-request lifecycles; the FIFO contract is wired through 5 named file:lines and can be wrapped under a trait without rewrite.

The shape of this work is structural Walk, not optimization. ADR-005's comparator bar ("parity or better than ollama + the peer") gains a new axis once the reopen trigger fires: aggregate throughput under N concurrent. This ADR builds the infrastructure to measure that, then to ship it.

**Per the mantra**: this ADR does not stub or todo-later. Each phase's iter-1 ships compiling scaffolding with tests; each subsequent iter implements one cohesive piece with regression pins. No shortcuts.

### 2026-10-26: experimental Gemma full-input checkpoint source stage

Native Gemma tool-result inputs can have render(false)==render(true), while
remaining exact extensions of a prior input. Default behavior and the generic
strict0<boundary<P contract remain unchanged. A separate default-OFF,
ack-required `HF2Q_GEMMA_FULL_INPUT_CHECKPOINT=1` stage carries an identity-bearing
length/token-SHA tag only for that exact Gemma text/tool-input equality.
The actual Hybrid substrate/input cursor is validated before full capture.
It reuses the existing full-image checkpoint placements after completed input
prefill/cursor commit, before publication, preserving the already computed
first logits/sample. Resumable paths capture only finalReady. No empty cue
forward, second sample, forced thinking, generic oracle relaxation or other
family substitution is introduced.

With the stage selected, all strict/image/rollback/full Hybrid anchor captures
reserve their actual requested slot payload plus projected token-ledger/metadata
bytes before constructing any copy, against1536MiB. Private anchor payloads
remain non-Clone, and the reservation field drops after all Vec payload fields;
partial-copy failure retains the reservation until those partial Vecs unwind.
Default-OFF capture allocation policy remains unchanged. The selected Google
sliding-only snapshot payload158105600B is independent of logical full context;
full/global rows are append-only and not CPU-copied. Token identity vectors still
scale with input length. Eight old/new N4 snapshots plus maximum token ledgers
fit this requested-domain cap; unexpected extra generations/other geometries
are refused before copying rather than counted as free. This leaves the other
half of the existing3GiB CPU operating allowance for other owners, not a proof
they fit. LCP8GiB GPU registry accounting is separate; no physical retirement or
wholeQ5 claim follows.

Source controls include exact tag/activation/quota decisions, an ignored bounded
actual Shared-buffer CPU copy/restore/denial control (no GPU submission), and a
separate ignored REAL-GGUF small-input logits/first-sample/ring-retry control.
No control has been executed by the author. The latter loads real model weights
and needs its own reviewed packet; "small input" is not a tiny model claim.
Generic strict seven-wire oracles stay unchanged and the Gemma family-v2 full
input acceptance contract must wait for actual semantic/quality/cache proofs.

The staged REAL-GGUF control also invokes the actual resumable
`finish_committed_transaction` Pending/Ready/failure paths: Pending retains the
old rollback owner without capture or a publishable Ready state; final Ready
contains exactly one successful checkpoint before exposing its seed; capture
identity failure returns the latest rollback owner without a publishable state.
Test-only thread-local attempt/success witnesses instrument the production
capture seam. This is not a direct scheduler/HTTP admission or cancellation
integration test: `admit_gemma4_slot` and outer recovery/publication still need
actual serving proof. No such control is claimed executed in this source stage.


#### 2026-10-26 staged component evidence (default OFF unchanged)

The integration owner compiled frozen source V3 (base
`dbda28efa40dda7fd506a7087b204861692d7913`, source-freeze SHA256
`225c38f2f06f05667e7026f6b4374ac26b30f99ba7da93cb4873a8f03820e218`)
and reported nine pure controls passing, plus
`cargo check --locked --all-targets --all-features` passing. The executed
uncommitted-stage test binary SHA256 was
`19ac2a31348d9c2370ef7e0d6182b2cf95e05dfb4747506c6e8ba7822c401e0b`.
This is a frozen-source component result, not a clean-commit/release claim.
Within the retained campaign evidence root, provenance is bound by
`gemma-full-input-cpu-v3-20261026T204214Z/binary-binding.json` and
`gemma-full-input-real-control-20261026T204250Z/binary-binding.json`;
their source archives retain the executed V3 files. This documentation-only
update does not alter that historical source freeze.

The exact ignored CPU control
`inference::models::gemma4::kv_cache::anchor_budget::actual_cpu::gemma_anchor_cpu_copy_reservation_and_exact_retry_layout`
passed with its completion marker: six real Shared-buffer roots, 30,880 requested
Metal bytes, bounded CPU packet 262144 B, no GPU submission, restoration 7-to-6 and
reservation release. The exact ignored real-GGUF control
`serve::api::engine::gemma_full_input_tests::gemma_full_input_real_prefill_preserves_sample_and_exact_retry`
then passed once on the cached Google Gemma artifact
`bf65b7e163216885790442d0324839101ba4b5b49f7be4ec0cf3d7c5c538ef53`.
Its final marker explicitly reported unchanged first logits/sample,
`exact_retry=true same_image=true sliding_bytes_equal=true actual_pending=true
actual_ready=true failure_rollback=true`; exit 0 and owned-process cleanup were
recorded. It used real weights, two logical full-capacity slots plus original
loaded resources, a 1028-token input and actual GPU forwards. It was not a
model-free or tiny-weight test.

Portable component invocations, with the exact reviewed binary and (for the
second command) GGUF supplied by the operator, are:

```bash
HF2Q_UNSAFE_EXPERIMENTS=1 HF2Q_GEMMA_FULL_INPUT_CHECKPOINT=1 \
  "$TEST_BINARY" --ignored --exact \
  inference::models::gemma4::kv_cache::anchor_budget::actual_cpu::gemma_anchor_cpu_copy_reservation_and_exact_retry_layout \
  --nocapture --test-threads=1
HF2Q_UNSAFE_EXPERIMENTS=1 HF2Q_GEMMA_FULL_INPUT_CHECKPOINT=1 \
HF2Q_GEMMA_FULL_INPUT_TEST_GGUF="$GGUF" \
  "$TEST_BINARY" --ignored --exact \
  serve::api::engine::gemma_full_input_tests::gemma_full_input_real_prefill_preserves_sample_and_exact_retry \
  --nocapture --test-threads=1
```

Actual execution additionally used the prospectively reviewed one-process
memory/pressure/process-ledger watchdog and retained raw outputs. These commands
identify the tests; they do not replace resource preflight/supervision.

The earlier V2 actual attempt
`gemma-full-input-real-control-20261026T202438Z` remains FAILED: exact logits
differed between an independently cold-prefilled 1027-token cache plus scalar
last-token decode and a restored 1028-token-prefill cache. Both selected token 14,
but maximum absolute logit difference was 0.812623; this is not dismissed as
trivial rounding or accepted parity. V3 keeps that cross-route comparison as an
explicit non-acceptance diagnostic. Its deciding restore oracle instead uses
the SAME P-prefill cache image and SAME scalar kernel before and after actual
ring overwrite/restore, requiring every logit bit and token equal, plus
byte-for-byte restored sliding payload and unchanged initialized other-slot
fingerprints. The cross-route discrepancy remains unresolved separately.

These results establish only the fixed component controls. Full direct
`admit_gemma4_slot`/scheduler/HTTP publication and cancellation integration,
actual seven-turn unary/SSE tool continuation and family-explicit full-input
prefix proof remain unqualified. The generic strict seven-wire oracle is
unchanged; no default promotion, full Q5 completion or performance claim follows.
Independent retained-evidence review verified all 464 artifact hashes, the
executed source and binary bindings, the single completion, and clean process
reaping. It accepted only this component scope.

### 2026-10-26: Gemma cold cohorts preserve retained-prefix preference

The retained Gemma four-agent coding diagnostic failed its first tool-result
followups: each reported cached_tokens=0. The separate two-wire production
metadata replay (no inference) reproduced all four agents' actual counts:
initial P=465/S=458; followup P=514/S=514, with the entire prior S458 an exact
prefix of P514. The failed run remains failed. A missing strict generation cue
therefore does not establish that this conversation is cold. For this native
Gemma template, the tool-response branch may append no generation cue.

Cold cohort admission MUST inspect the actual request-aware idle slot/anchor
preference before any reset or GPU submission. When any lane has reusable KV,
the cohort defers in its original order to existing single-slot admission,
which selects/restores that state. Truly cold or divergent cohorts remain
batchable; existing tiny-prefill and aggregate4096-row/checked-overflow guards
remain. No thinking/template/sampling/context/workload change is introduced.
This applies equally to unary/SSE requests; transport is not a cold-cache hint.

The new model-free controls use production affinity and admission-plan seams to
exercise four458-token anchors extended to514-token cue-less requests, true cold
and divergent histories, mixed cold/warm FIFO fallback and existing bounds.
Author has not run them. These controls do not prove real Hybrid snapshot
restore, output quality or full-prefix reuse; root owns compilation/runtime gates.

The existing seven-wire Gemma oracle remains unchanged and intentionally rejects
S=P. This narrow fix does not claim its full-prefix contract is met. A separate
family-specific design must establish when a cue-less full input P is stable
across the next actual render and how to capture it safely: current split-cue
prefill requires0<boundary<P, so merely allowing equality would enter an empty
cue forward. Retaining an earlier S458 anchor may avoid a full reset, but is not
proof that every later complete P boundary is reused. Future family-explicit
boundary/capture proof and actual seven-wire replay remain required; no generic
oracle relaxation or forced enable_thinking is authorized by this change.

The subsequent [four-agent serving proof](../research/adr063-gemma-full-input-four-agent-proof.md)
verified full-input reuse for all four fixed coding conversations. It does not
promote the experiment or establish a speed win.

### 2026-10-30: Gemma full-input checkpoint promoted to default (ADR-063, staged)

The default-OFF, ack-required stage above is superseded. Unset
`HF2Q_GEMMA_FULL_INPUT_CHECKPOINT` now activates it on a Gemma SlotAware
Hybrid/TQ8 worker with 1–4 slots whose provisioned geometry holds two anchor
generations per slot inside a per-worker 1536 MiB CPU quota; `=0` is the kill
switch (stock behaviour, including warmup); `=1` forces it and refuses
otherwise. `HF2Q_UNSAFE_EXPERIMENTS` is no longer involved, so the ack-bearing
commands above are historical. Every anchor capture role degrades a quota
refusal to "keep the previous anchor". The route is Q1 Class B
(`RouteSensitive`): ON and OFF transcripts diverge; quality is decided by the
24-instance paired campaign against stock. Gates, evidence and remaining
work: `docs/research/adr063-gemma-four-agent-reuse.md`.

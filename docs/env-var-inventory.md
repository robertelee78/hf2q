# HF2Q environment surface inventory

This is the source-bound lexical inventory accepted by ADR-050 on 2026-08-23.
It includes names in production code, embedded test modules, comments, and
regression guards. A name appearing here is not automatically a supported
operator setting.

Regenerate the table with:

```bash
bash scripts/audit_hf2q_env_surface.sh
```

The original ADR-050/ADR-062 removal snapshot contained **353 distinct
names**, down from 363. The table has been extended incrementally; its
occurrence counts are snapshots, not a current whole-tree census. Run the
generator above for exact current names and counts.
Dispositions mean:

- `appropriate-env`: environment is an intentional boundary for a secret,
  XDG-like location, or shell/package integration.
- `promote-or-internalize`: normal or qualified production behavior must move
  to typed CLI/config or an internal family policy; it must not remain hidden
  shell UX.
- `documented-escape`: a safe, technical algorithm escape hatch that is not
  part of the ordinary setup path.
- `development-only`: benchmark, profile, dump, test, fixture, fault-injection,
  unsafe experiment, or unfinished feature control. These do not warrant CLI
  expansion while they remain development surfaces.
- `removed-guard`: only a regression assertion names the removed production
  environment reader.

## Completed in ADR-050

The production readers for scheduler, max slots, shared KV budget, persistent
KV disk budget, DeepSeek context, and the three server behavior defaults were
removed. `HF2Q_KV_PERSIST=0` also no longer defeats an explicit typed serve
path. Their supported replacements are typed CLI/config fields. The late
process mutation behind `generate --kv-bits` was replaced with a typed
in-process override; its legacy environment input remains development-only.

## Completed in ADR-062 D3 (2026-10-08)

The `HF2Q_MAX_BATCHED_SLOTS`, `HF2Q_SPEC_DECODE_MAX_BATCHED_SLOTS`, and
`HF2Q_SPEC_DECODE_ALLOW_OVERSIZED` production readers and their rows are
removed: slot capacity is a validated operator setting (`--max-slots`
accepts 1-8 on every family, checked at the CLI, config load, and the setup
prompt; raising the bound requires a hands-on qualification at the new
width). No `src/` occurrence of the three names remains.

## Completed in #730 (2026-11-06)

The `HF2Q_KV_LCP_RESUME_CAPACITY` production reader is removed. The
in-memory LCP resume registry budget is the typed `serve
--lcp-resume-budget <SIZE>` / `[serve] lcp_resume_budget` setting with a
host-independent built-in default of 8GiB, resolved once at server start; the
former free-memory probe (`available_memory() × 5%`) is gone. Only a
regression guard names the variable, so its row is now `removed-guard`. The
`HF2Q_KV_LCP_RESUME` and `HF2Q_KV_LCP_RESUME_CAPACITY` rows were regenerated
with the audit script for this change (the lexical count of
`HF2Q_KV_LCP_RESUME` includes the longer name); other rows were not.

## Added in ADR-063 S3 (2026-10-30)

- `HF2Q_DEEPSEEK_JOINT_DECODE` (`documented-escape`) is the DeepSeek-V4 joint decode kill switch. It is on by default; `0`/`off`/`false` restores serial per-slot decode.
- `HF2Q_DEEPSEEK_JOINT_DECODE_MAX_ROWS` (`development-only`) sets the joint width, 2..8 with a default of 4. Widths 5–8 have no serving measurement.
- `HF2Q_DEEPSEEK_ROW_EXACT_MATVEC` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`; ADR-063 gap program, 2026-11-06; default on since v0.1.30) is the kill switch of the DeepSeek-V4 row-exact few-row kernel family. Unset or `1`: F16 products at `m = 1` and independent F16 rows, Q8_0 products at `m <= 8` and Q8_0 grouped output-A run mlx-native's `row_exact_matvec_stock`, one dispatch per product whose every row is bitwise the stock one-row kernel's, so both settings produce the same bits; Q8_0 takes it only where the stock route is the NR2 matvec (never under `HF2Q_Q8_0_MV_NR2=0`, only one-row products under `HF2Q_DECODE_MV_EXT=1`) and otherwise keeps the stock route; F16 prefill rows keep the stock tiled kernels. `0`: the routes of v0.1.29. Any other value refuses model load. Read once at model load and reported in the `DeepSeek-V4 default routes resolved` audit line.
- `HF2Q_DEEPSEEK_ROW_EXACT_MATVEC_DEFAULT` (build time) is removed in v0.1.30: the row-exact family is the run-time default, so a harness that strips `HF2Q_*` from the environment runs it from the ordinary binary, and the Q1 endpoint supervisor selects either family from the packet field `matvec_kernels` (absent = `Stock`).
- `HF2Q_DEEPSEEK_TAIL_ROWS_STEP` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`; ADR-063 gap program fix 1, 2026-11-07; default on since v0.1.30) is the kill switch of DeepSeek-V4 rows steps: token-wise prompt work (the 8-token recovery tail and cached suffixes below the 33-token matrix floor) runs as rows steps of up to 8 tokens instead of one-token verifier steps. A rows step is one layer-major transaction on the joint-decode routes with the per-row attention cores in row order on the request's cache, so every row's state and every cache byte equal the one-token steps (Class A). Unset or `1`: rows steps when joint decode is admissible for the artifact and process (otherwise one-token steps, with the reason logged at load); `0`: one-token steps. Any other value refuses model load. Read once at model load.
- `HF2Q_DEEPSEEK_BATCHED_ATTN_CORES` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`; ADR-063 gap program fix B stage 1, 2026-11-06; default on since v0.1.30) is the kill switch of the batched DeepSeek-V4 joint attention cores. Unset or `1`: phase-major, one mlx-native `deepseek_rows` dispatch per op over all joint rows (compressor recurrences, indexer score + top-k, sparse attention; the flash path once per distinct width), each row against its own cache through a fixed binding slot; the compressor/indexer F16 projections become one `row_matmul` over the rows. Every row stays bitwise equal to the per-row cores; layers with a row at position 0 keep the per-row cores. `0`: one row at a time, as in v0.1.29. Serial decode is unaffected. Any other value refuses model load. Read once at model load.
- `HF2Q_GEMMA_FULL_INPUT_CHECKPOINT` (`documented-escape`) is the Gemma 4 full-input checkpoint switch. Unset means on where the worker's substrate and quota plan allow it; `0` is the kill switch (also skips the slot-route warmup); `1` forces it and refuses startup otherwise. It no longer needs `HF2Q_UNSAFE_EXPERIMENTS`.
- `HF2Q_GEMMA_JOINT_WARM_PREFILL` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) is the Gemma 4 joint warm prefill kill switch (ADR-063 Stage 1). Unset or `1`/`on`/`true`: same-step warm tool-turn suffixes share one bitwise-exact transaction; `0`/`off`/`false` restores per-slot warm prefill. Invalid values warn and keep the default. Read once per SlotAware worker; also off when `HF2Q_CROSS_SLOT_ADMIT` is off, `HF2Q_PREFILL_SLOT_BATCHED=0` or `HF2Q_MM_ID_ROUTING_THRESHOLD` is set.
- `HF2Q_GEMMA_WARM_TILED_ATTENTION` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) selects the Gemma 4 warm-prefill attention kernel (ADR-063 Stage 2). Unset or `tensor` (default since v0.1.30, the release-gate route): mlx-native's tensor-API flash attention for single-slot warm prefills, joint warm cohorts and installed long-prompt lanes (suffixes under 32 rows keep vec-hybrid); unset falls back to vec-hybrid, with a logged reason, on a device without the Metal tensor API. `0`/`off`/`false`/`stock`: kill switch, vec-hybrid warm attention. `1`/`on`/`true`: tiled F16 flash attention, which changed agent decisions on the canonical four-agent task and stays opt-in. Any other value refuses the model load. The tensor route bounds its global-layer scratch to the larger of 512 MiB and one sequence's dense K/V of one layer, plus one 64 MiB mask (`docs/operator-env-vars.md`). Read once per model load.
- `HF2Q_GEMMA4_GGUF` (`development-only`) names the official Gemma 4 GGUF for the ignored real-artifact checkpoint/warmup/joint-warm-prefill/warm-tiled-attention tests.
- `HF2Q_GEMMA_WARM_DEPTH_TOKENS`, `HF2Q_GEMMA_WARM_DEPTH_ROWS`, `HF2Q_GEMMA_WARM_DEPTH_LANES` and `HF2Q_GEMMA_WARM_DEPTH_ARMS` (`development-only`) set the history, suffix rows, lane count and arms of the ignored deep-context gate `gemma_warm_tensor_scratch_is_bounded_and_bitwise_at_depth` (defaults 32768, 2048, 1 and `vec,bounded,unbounded`).
- `HF2Q_QWEN_JOINT_DECODE` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) is the Qwen joint decode switch. Unset, it is on for dense (Qwen3.8) and MoE (Qwen3.6) artifacts; `0`/`off`/`false` restores serial per-slot decode, including MTP K3 and history speculation.
- `HF2Q_QWEN_JOINT_DECODE_MAX_ROWS` (`development-only`) sets the Qwen joint width, 2..8 with a default of 4; the padded `mul_mv_ext` mode caps at 4.
- `HF2Q_QWEN_JOINT_FFN_SHARED` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) is the kill switch for the weight-shared dense FFN of the padded Qwen joint mode. Unset or `1`/`on`/`true`: gate and up run as separate width-4 products (weights read once per step) followed by `silu_mul`; `0`/`off`/`false` restores the serial builder's per-row fused gate/up kernel. Exact mode ignores it. Read once at worker start; invalid values warn and keep the default.
- `HF2Q_QWEN_JOINT_MMA` (`development-only`, experimental) is the diagnostic override for the padded Qwen joint mode's Q4_K/Q6_K layer products. `1`/`on`/`true` forces mlx-native's column-invariant few-row MMA kernel instead of `mul_mv_ext`; `0`/`off`/`false` forces `mul_mv_ext`; unset or blank follows `HF2Q_QWEN_JOINT_MTP`. Rows stay independent of the cohort and padding, and the output head is unchanged. This is Q1 Class B against `mul_mv_ext`. Exact mode ignores it. Read once at worker start; invalid values warn and keep the joint-MTP-derived default.
- `HF2Q_QWEN_JOINT_MTP` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) is the production kill switch for the combined joint-MTP candidate on Qwen joint workers: joint MTP verify plus, in padded mode, the column-invariant few-row MMA projection. Dense artifacts with an MTP head, including Qwen3.8, enable it when unset; `0`/`off`/`false` restores serial K3 and canonical projection. MoE artifacts and artifacts without MTP remain off by default; explicit `1`/`on`/`true` enables the route when their other eligibility checks pass. Every eligible decoding lane joins a joint step each turn. A lane with MTP state contributes a window of its pending token plus up to three drafts, at the cap8 depths (a step never exceeds 8 rows: 4 lanes draft 1 each, 3 lanes 2/2/1, 2 lanes 3/3, 1 lane 3). The drafts come from one batched MTP forward per depth. Every verify row is bitwise the spec-off joint row at its position (Class A), and its decision is spec-off's (GPU argmax for greedy requests without logprobs, else the constrained host sampler; forced thinking-budget tokens first). A partial accept replays the accepted DeltaNet rows from the untouched pre-window state, with no capture. All accepted tokens are emitted in the same turn. When active, an unset `HF2Q_QWEN_SPECULATION` resolves to `auto` (MTP prompt catch-up); an explicit `off` keeps the route off; serial K3 rounds and history lookup never run. `HF2Q_QWEN_JOINT_MMA=0` isolates the canonical-projection diagnostic. Read once at worker start (logged as `joint_mtp` and `column_invariant_mma` on the joint decode configuration line, and as `Qwen joint MTP verify route`); invalid values warn and retain the artifact-derived default.
- `HF2Q_QWEN_JOINT_POOLED_OUTPUTS` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) is the allocation-only verifier-output reuse switch. Admitted DFlash2 profiles enable it by default after charging its additional retained bucket capacity; insufficient or unknown capacity keeps the same DFlash2 kernels with fresh outputs and reports the withholding reason. `0`/`off`/`false`, blank or invalid values keep fresh outputs. Explicit `1`/`on`/`true` retains its existing opt-in effect on ordinary joint/MTP layer outputs; their unset defaults stay off. The kernels, sampling, captures and output-head ownership do not change.
- `HF2Q_QWEN_JOINT_SOLO` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) is the kill switch for padded-mode grouping (#717). Unset or `1`/`on`/`true`: when two or more lanes decode, every eligible lane joins a joint group. `0`/`off`/`false` restores the serial forward for lanes beyond the joint width. A turn with one lane runs the serial forward, except under joint MTP. Exact mode and one-slot workers ignore it. Read once at worker start; invalid values warn and keep the default.
- `HF2Q_QWEN_RESUME_ATTN_FAST` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) is the kill switch for the Class A fast path of the resumed Qwen prefill attention route for chunks with a cached prefix and more than 32 queries on TQ-only KV (route (c), the BF16 bridge). The same dispatches run on the same bytes, so outputs are bitwise identical; the route takes its scratch from the prefill's FA arena (allocated once per prefill instead of eight zero-filled allocations per FA layer), encodes the TQ dequant and the bridge in one command buffer, and drops the bridge's host wait (the layer's ops6-7 keeps its own). Paths without the arena (MTP drafts, decode, the source teacher) are unchanged. Unset, blank or `1`/`on`/`true` (default): the fast path; `0`/`off`/`false` restores the previous per-layer allocations and wait. Read once per process; invalid values warn and keep the default (on). `HF2Q_QWEN_RESUME_FAST_PROMPTS` (`development-only`) names the token-id prompts (a JSON array of 1–4 token-id lists) of its ignored real-model gate `qwen38_resume_attn_fast_real_model_exact_equal`, which loads `HF2Q_QWEN38_GGUF`; unset, the gate uses one synthetic 9100-token prompt.
- `HF2Q_QWEN_SPECULATION_ROUTE` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) selects how speculating Qwen SlotAware lanes are routed and gated. Unset or `repeatable`: each tick's route is decided from the request's own state, a speculating lane never joins a joint step, and the proposer gates use fixed round costs instead of wall time. `adaptive`: the phase-1 cohort-dependent route and measured gates. Read once at engine load; invalid values warn and keep the default (`docs/research/adr063-qwen-spec-repeatable.md`).
- `HF2Q_QWEN_LA_GPU_RESTORE` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) selects the ADR-065 P4b DeltaNet capture restore for SlotAware speculative partial rejections. Unset defaults to the qualified GPU route for dense Qwen3.8 and to the host route for Qwen3.6 MoE. `0` forces the previous host copy; `1` forces one GPU command buffer for the parity-aware conv re-index and recurrent blits, bitwise equal to the host route. Read once when the SlotAware cache is provisioned; invalid values fail startup.
- `HF2Q_QWEN_ANCHOR_DEPTH` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) bounds committed slot-local Qwen prompt anchors to 1–8. Unset remains `1`, plus one unpublished pending capture. Successful full-live-prefix reuse preserves an existing single rollback checkpoint; cold or ancestor-resumed completion promotes its pending checkpoint. This does not retain arbitrary rewritten-history forks. Larger values keep their existing promotion policy; `4` remains the separate multi-depth campaign shape. Read once at SlotAware worker startup; malformed or out-of-range values fail startup.
- `HF2Q_QWEN_ANCHOR_BYTES_PER_SLOT_MAX` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) optionally caps committed plus pending anchor-owned bytes for each Qwen slot. The decimal byte limit must be positive. Captures over the limit are skipped without publication; unset has no runtime quota and relies on Q5 admission. Read once at SlotAware worker startup; malformed or zero values fail startup.
- `HF2Q_ADR065_SHADOW_DRAFT` (`development-only`) enables the E3 counterfactual proposer diagnostic for Qwen3.8. Value `1` requires `HF2Q_QWEN_SPECULATION=off`; after the scheduler forms a real joint group, each lane runs request-history and MTP K3 proposals, discards proposer cache mutations before the ordinary target forward, and compares each draft prefix with later committed target decisions. JSON records include slot, cold/warm turn type, context bucket, proposal wall cost and transform eligibility. Unset is allocation-free and leaves prefill/decode unchanged.
- `HF2Q_ADR065_CRITICAL_PATH` (`development-only`) enables the E4 Qwen3.8 critical-path observer. Exact value `1` emits monotonic closed-schema intervals for each prefill slice and each joint or solo decode turn, including slot identities and per-lane counterfactual verify eligibility. Unset adds no timestamp call, allocation or output on the prefill/decode paths.
- `HF2Q_ADR065_EXPERT_UNION` (`development-only`) enables the E5 DeepSeek-V4 joint-step routed-expert diagnostic. Exact value `1` observes width-2 through width-4 joint decode only. Each FFN layer blit-copies its sanitized routed ids into one per-step buffer; the host reads it after the transaction's existing pipeline drain, adding no synchronization. One closed-schema JSON record reports per-layer unique experts, hash versus score routing, and naive versus unique-expert routed weight bytes. Unset adds no allocation or dispatch.
- `HF2Q_ADR065_STAGE_PROFILE` (`development-only`) enables the ADR-065 E1 complete-round observer for Qwen3.8, DeepSeek-V4 and Gemma 4. Unset or any value except the exact strings below is off and retains the normal command-buffer topology. `wall` emits only complete-round wall time on the normal graph. `1` requires `MLX_PROFILE_CB=1`, deliberately splits and waits at diagnostic boundaries, and emits GPU categories (projections, DeltaNet conv/GDN, KV write, attention, FFN/MoE, head, MTP draft/catch-up, Unknown), CPU categories (logit readback, host selection, rollback, per-row arena setup, host gap), and DeepSeek scratch release/reallocation events. Unknown is retained but excluded from decisions. `scripts/four_agent/adr065_stage_profile.py` compares paired `wall`/`1` Q5 receipts and requires ExactTranscripts against the previous default.
- `HF2Q_QWEN_SPEC_COST_MTP` and `HF2Q_QWEN_SPEC_COST_HISTORY` (`development-only`) override the repeatable route's modelled round costs, in ordinary decisions (defaults 1.26 and 1.49). The repeatability gate uses them to force a cost-disabled proposer. Non-positive or invalid values warn and keep the default.
- `HF2Q_QWEN_MOE_BATCHED` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) selects the batched Qwen3.6 MoE decode route. `0`/`off`/`false`: router and shared expert are uploaded as BF16 and every MoE layer runs once per row. Unset or `1`/`on`/`true` (default): they load in GGUF storage (F32 router and gate logit, shared expert in its own type, no BF16 copies) and serial and joint decode both run one batched layer over the step's rows, row-exact (a row's output is the same solo or in a joint step). Read once at model load; invalid values warn and keep the default.
- `HF2Q_QWEN_MOE_STAGED_M8` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) enables the opt-in Apple10 staged-M8 Q4_K/Q6_K expert route. It requires `HF2Q_QWEN_MOE_BATCHED=1`; otherwise startup fails. Model upload prepares quantized gate/up/down planes once. Decode groups live routes once; separate F32 gate and up projections reuse that compact schedule and gathered input, then retain the established F32 SwiGLU and down input. Unset or `0`/`off`/`false` keeps the established native batched expert matvecs. Read once at model load; invalid values or unsupported shapes fail closed.
- `HF2Q_QWEN_MOE_LIVE_TILES` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) enables the opt-in live-tile expert route on the staged-M8 planes. It requires `HF2Q_QWEN_MOE_STAGED_M8=1`. It is resolved with `HF2Q_QWEN_MOE_BATCHED` and `HF2Q_QWEN_MOE_STAGED_M8` before any weight upload: an invalid value or a missing prerequisite fails startup, also when the batched route is off, and the worker logs the route as `moe_experts`. Model upload also prepares the shared expert's planes and probes once whether the device's one- and two-route register path is bitwise its matmul tile (otherwise every expert stays on the matmul). One schedule (verify-row mask, tiles of at most eight routes, the shared expert's tiles) feeds one gather, one gate/up pass (BF16 SwiGLU kept in the schedule's grouped rows) and one down pass, launched over the live tiles only through indirect grids; the shared expert's tiles (one per block of eight rows) ride in the routed experts' dispatches; router and shared-gate logits run on the single-row kernel, the full blocks of eight rows in one dispatch each. A layer the fused stages do not admit (routed and shared planes in different formats or widths, more than 256 experts or routes a step) runs the same arithmetic stage by stage; model upload logs the number of layers on each form once (`Qwen MoE live-tile layers`, `fused_layers` and `stage_layers`). Every row's result is independent of the other rows and lanes of its step, except where an expert product underflows FP32 (the register path and the matmul tile may round it differently; observed on results of magnitude at most 4e-31). Unset or `0`/`off`/`false` keeps the staged-M8 route. Unsupported shapes fail closed.
- `HF2Q_REPACKED_GGUF_M32` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) enables the opt-in prepared dense-FFN route for the active width-32 Qwen3.8 DFlash2 target transaction. Exact value `1` prepares eligible Q4_K/Q6_K gate/up/down weights once and consumes BF16 activation rows directly; unset or any other value keeps the established GGUF kernels. Ordinary prefill, serial decode, vision-language, MoE and other-family products are unchanged. Read once per process.
- `HF2Q_REPACKED_GGUF_M32_PROJ` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) extends the prepared route to the Qwen DeltaNet (qkv, gate, output, and alpha with beta as one fused product) and full-attention (fused Q/gate, K, V, output) projections of the same width-32 joint target transaction. It has effect only with `HF2Q_REPACKED_GGUF_M32=1`; exact value `1` prepares each eligible Q4_K/Q6_K projection once on first use and reads one BF16 copy of the shared activation. Unset or any other value keeps the stock projection kernels. Read once per process.
- `HF2Q_REPACKED_GGUF_M32_HEAD` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) runs the output head of a width-32 joint target step through the prepared route. It has effect only with `HF2Q_REPACKED_GGUF_M32=1`; exact value `1` prepares an eligible Q4_K/Q6_K head once on first use. Unset or any other value keeps the stock head. Read once per process.
- `HF2Q_REPACKED_GGUF_ANY_WIDTH` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) admits the prepared routes of `HF2Q_REPACKED_GGUF_M32`, `HF2Q_REPACKED_GGUF_M32_PROJ` and `HF2Q_REPACKED_GGUF_M32_HEAD` at every tile width of a DFlash2 target verify step instead of only at 32 rows (one width rule, `gpu_ffn::repacked_rows_eligible`). It has effect only with those switches and only inside a DFlash2 verify transaction. Exact value `1`: the dense FFN, the DeltaNet and full-attention projections and the output head of a verify step run the prepared kernels whatever the tile's width (Qwen3.6 verify tiles of 4, 8 and 16 rows), so a verified row's projection bits do not depend on the tile width or on the rows that share its step. Plain joint decode and joint MTP verify steps keep their routes, so an exact-mode joint row stays bitwise its serial one-token forward. Against the stock kernels of the narrower tiles the bits change (Class B), so a token verified by DFlash2 and the same token decoded serially or in a plain joint step are computed by different routes at every tile width, as they already are at 32 rows. Unset or any other value keeps the prepared routes at 32 rows. Needs mlx-native 0.21.8. Read once per process.
- `HF2Q_REPACKED_GGUF_SHARED_HEAD` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) makes the model own one prepared copy of a Q4_K/Q6_K native output head for every prepared consumer. Exact value `1`: the planes are prepared once, in a command buffer of their own, when the first consumer that reads them asks: a staged DFlash2 draft command of 32 draft rows (`HF2Q_DFLASH2_DRAFT_STAGED=1`, four lanes), which then prepares no copy of its own, or the prepared target head (`HF2Q_REPACKED_GGUF_M32_HEAD=1`). With neither consumer nothing is prepared. Logits are bitwise those of the separately prepared copies. Unset or any other value keeps one copy per consumer. Read once per process.
- `HF2Q_DFLASH2` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) is the DFlash2 policy and the kill switch of the default route bundle (ADR-067 D6). Unset is auto: on a SlotAware worker of one to four slots, DFlash2 and the route profile of a pinned Qwen descriptor are selected for a pinned pair (hf2q provenance and the descriptor's target source identity) or a target with the pinned target's architecture and shapes (a fine-tune or another quantization of the same base), and never fail startup. `0`/`off`/`false` keeps the prior promoted route with no drafter and no profile. `1`/`on`/`true` requires DFlash2 and fails startup when it cannot be satisfied. Resolved once per model load in `serve::load_engine`, before weights are read; the `DFlash2 policy resolved` INFO line is the audit record.
- `HF2Q_DFLASH2_CONFIG` and `HF2Q_DFLASH2_WEIGHTS` (`documented-escape`) name an explicit drafter checkpoint and are used only together. Unset, the pinned Hugging Face cache snapshot is used, or downloaded at the pinned revision. A drafter is judged by its configuration values and tensors; only a download is also compared with the published SHA-256 values.
- `HF2Q_DFLASH2_DRAFT_AF4_G64` and `HF2Q_DFLASH2_GPU_TARGET_TOKENS` (`documented-escape`) are rows of the DFlash2 route profile table (`src/inference/spec_decode/dflash2/route_profile.rs`), as are the `HF2Q_REPACKED_GGUF_*`, `HF2Q_DFLASH2_DRAFT_STAGED`, `HF2Q_QWEN_VERIFY_ATTN_TILE`, `HF2Q_QWEN_PREFILL_PREPARED` and `HF2Q_QWEN_MOE_*` switches below and above. Every row (including `HF2Q_DFLASH2_CONTEXT_FIRST`, `HF2Q_QWEN_VERIFY_MIXER_FUSED`, `HF2Q_QWEN_VERIFY_REPLAY_REUSE` and `HF2Q_QWEN_PREFILL_FOLD_CUE`) resolves once per model load: a non-blank environment value wins in either direction; otherwise the profile's value when DFlash2 is selected for that model and the row is not withheld (the switch it requires is off, its kernels do not admit the artifact's storage, or its planes do not fit in memory); otherwise the switch's own default (off, or the descriptor default for the GPU target tokens). The "default off" and "read once per process" statements in the entries of those switches describe a model for which no profile is selected.
- `HF2Q_DFLASH2_DRAFT_STAGED` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) selects the staged DFlash2 draft command for Apple10-class GPUs. It requires `HF2Q_DFLASH2_DRAFT_AF4_G64=1`, a draft hidden size of at least 960, gate/up projections of whole 64-row tiles and a multiple of eight draft rows (lanes times block size); otherwise checkpoint load fails. Exact value `1`: AF4G64 projections of at least 960 outputs run the staged BF16-input tile (gate and up in one pass); an attention with four query heads per KV head, head dimension 128, eight rows per lane and a ring that is a multiple of 128 slots reads the K/V rings in place (any other attention keeps the packed route); and a four-lane Q4_K/Q6_K vocabulary head runs the prepared target tile, repacked by the first draft command. Unset, empty or `0` keeps the register tile, packed attention and stock head. Projection and attention results change within the documented bounds (Class B); each output row is deterministic and independent of the other rows and lanes of its step, and draft proposals can differ from the default route's. Every emitted token remains the target's own decision. On Qwen MoE targets with `HF2Q_DFLASH2_GPU_TARGET_TOKENS` unset (their default) the host selects verify rows from the draft's confidence and the verify tile width follows the row total, so a different draft also changes the target kernels that run and the target's logit bits. Read once at checkpoint load; other values fail load.
- `HF2Q_QWEN_PREFILL_PREPARED` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) routes the Qwen bounded prompt prefill through the prepared Q4_K/Q6_K row-tile MM. `1`/`on`/`true`: inside a prompt-prefill target forward of two or more rows, the eligible dense FFN (gate, up, down), DeltaNet (qkv, gate, output, and alpha with beta as one fused product) and full-attention (fused Q/gate, K, V, output) products read one BF16 copy of their activation and run in 32-row tiles with a partial last tile, sharing the planes of `HF2Q_REPACKED_GGUF_M32` / `HF2Q_REPACKED_GGUF_M32_PROJ`. MTP catch-up, verify windows, decode, vision requests, one-row chunks, the `prefill_seed` path and the SerialFifo prefill keep their kernels. Unset, `0`/`off`/`false` keeps the stock 128-row-tile matmul. Needs mlx-native 0.21.8 (any row count); with 0.21.7 the prepared dispatch rejects a chunk that is not 32 rows. A SlotAware worker validates and logs it when it provisions its slots: an invalid value, or the switch beside the chunk-scan prefill investigation route, stops the server.
- `HF2Q_QWEN_PREFILL_FOLD_CUE` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) folds the generation cue into the last content chunk of a Qwen bounded prompt prefill. `1`/`on`/`true`: a chunk that ends at the stable prompt boundary of a text-only, ungrafted request on the DFlash2 or plain target route runs together with the cue rows behind it (2 to 32) as one forward that takes the boundary checkpoint itself; DeltaNet convolution and recurrence are dispatched per segment, full attention and the MoE FFN are built per segment, and the output head projects the last content row and the last row. The checkpoint, both logit rows, the captured target layers and the slot state are bit-identical to the two-forward path (Class A; `prefill_fold_tests`). It is taken only when every product shared by the two segments runs the prepared kernel, and not for a content chunk of at most 32 rows that the cue would carry past 32; otherwise the two-forward path runs. Validated with the prepared switch at worker start: an invalid value, or this switch without `HF2Q_QWEN_PREFILL_PREPARED`, stops the server. On a MoE model the fold is not taken while `HF2Q_MM_ID_ROUTING_THRESHOLD` is set (any value): a folded forward runs the MoE FFN once over its segments of more than 32 rows, which is exact only at mlx-native's stock route boundary.
- `HF2Q_QWEN_PREFILL_JOINT` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`): Qwen bounded prompt prefill on a multi-slot SlotAware worker; requires `HF2Q_QWEN_PREFILL_PREPARED=1` (the worker refuses to start otherwise, as on an invalid value). `1` runs the pending prefill chunks of slots that wait at the same time as one target forward instead of one forward per slot. Each slot keeps its own chunk boundaries, KV rows, DeltaNet state, checkpoint and DFlash2 lane; they are bit-identical to that slot's own prefill (`prefill_joint_tests`, `joint_capture_tests`, `moe_prefill_rows_tests`, and the real-artifact gate on both Qwen models), so the switch changes when a request is served, never what it computes. Cold slots whose prompts start with the same tokens (a shared system prompt and tool block) have those rows computed once in that forward; each slot receives its own copy and nothing is shared after the forward. Policy, fixed per model kind and logged at worker start as `Qwen joint prompt prefill policy`: (1) which slots join the scheduled one: the waiting slots in FIFO order that the rule below admits and that fit the row ceiling, up to the first one the rule or the ceiling turns away; a waiting slot the forward cannot serve at all (vision input, a graft, MTP catch-up, a one-row segment, a client that has gone) is left out and slots behind it may still join, and because joined slots yield their turn it is scheduled first on the next step. The rule: on a MoE model (Qwen3.6) every waiting slot, because a forward of more than 32 rows streams every expert stack once whatever its row count and the joint forward runs the MoE FFN once over all rows; on a dense-FFN model (Qwen3.8) only a slot whose chunk has at most 32 rows and a first prompt that starts with the scheduled slot's first prompt (at least 32 tokens), because a dense forward costs its rows and a mid-size chunk that joined would only make the first slot wait for the second. (2) Row ceiling of one transaction: the worker's per-transaction ceiling (2,048 rows on a multi-slot worker) while no slot decodes, 512 rows while any slot decodes, a quarter of what one slot's first prompt may run in a transaction. At equal rows a joint forward is not cheaper than one slot's: on Qwen3.6 four lanes of 2,048 rows together took 716-760 ms against 590-645 ms for one 2,048-row lane (attention and short segments are built per lane); on Qwen3.8 the two are equal within 3%. (3) While nothing else runs on the worker and a slot is free, the first prompt of a conversation waits up to 25 ms for other first prompts, once per cohort, so agents started together prefill in one forward; no other request is ever delayed. (4) A scheduler step with decoding and prefilling slots runs the prefill transaction before the decode cycle (off: the cycle first). A decoding slot's cycles and the transactions alternate either way, so its largest gap between tokens is one transaction plus one cycle in both orders; the waiting request gets its first token one decode cycle earlier. A slot that cannot join (vision, graft, MTP catch-up, a one-row segment) runs its own step; a failed joint forward fails its slots as their own failed forwards would. On a MoE model no joint forward is taken while `HF2Q_MM_ID_ROUTING_THRESHOLD` is set (any value): the forward runs the MoE FFN once over all segments of more than 32 rows, which is exact only at mlx-native's stock route boundary; every slot then keeps its own forwards.
- `HF2Q_QWEN_PREFILL_WAIT_LAYERS` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`): default `1`, values `1`..`8`. Qwen text prompt prefill (chunks and joint forwards). By default the layer loop of a forward of more than 32 rows waits for the GPU after every layer, which bounds how long a Metal fault goes unobserved, and under `HF2Q_ENCODER_SESSION=1` every stage of a layer ends in a shared-event fence; the GPU idles about 0.33 ms per layer between those command buffers. With a value above 1, under `HF2Q_ENCODER_SESSION=1` a layer is one command buffer where its stages allow it (a DeltaNet layer's projection stage, recurrence stage and FFN, instead of three; an attention layer's output stage and FFN), each layer's command buffer is committed as soon as it is encoded and without the fence (the command queue's commit order sequences it, as for the command buffers of a forward without the encoder session), and the host waits once per that many layers, so the GPU runs a layer while the host encodes the next. A forward of at most 32 rows is submitted the same way at its `HF2Q_FFN_TERMINAL_K_BATCH` cadence. Without `HF2Q_ENCODER_SESSION=1` the stages of a layer stay separate command buffers, committed as at the default, and the switch only moves the host wait to every N layers. At every value of this switch a multi-row forward keeps the command buffers it commits without a wait (the embedding, every stage command buffer of a layer in both session modes, the joint forward's gather and join, and at a value above 1 whole layers) until its next host wait, which waits for each one and reads each one's status (command buffers of one queue may overlap, so the last one's status says nothing about the others); before it returns either result it settles what is left, a failed command buffer is the forward's error even when the host saw none, and a forward that fails waits for everything it committed before the error leaves it, so its slots can be reset and reused at once. Memory: the worker's scratch pool takes its buffers back only at a host wait, keeps them in exact power-of-two buckets and never shrinks on its own, so layers that do not wait accumulate their scratch. While a forward that skips host waits or a joint forward (`HF2Q_QWEN_PREFILL_JOINT`) runs, and until the pool reset after it, three rules hold for every model geometry, slot count and sequence of forwards. (a) Hard cap, checked before every pooled allocation: the pool never holds more than 3 GiB; a request that could take it over is served by a plain device buffer that is released at the next host wait. (b) A pool reset releases the pool's free buffers when they exceed 2 GiB, and so does the start of such a forward when earlier forwards left the pool larger, before its first capped allocation. (c) A layer that ends with more than 1 GiB of scratch out waits. This is a threshold, not a cap: the layer that crosses it has already allocated, so between two host waits up to 1 GiB plus that one layer's scratch is out; large forwards therefore wait more often than every N layers. Released buffers are allocated again when needed, which costs time, never memory. The scratch one layer requests is derived from the prepared route's request sites for the model's geometry, the forward's rows and its slots, bucket rounding and the per-slot copies of a shared prefix included (`prefill_layer_scratch_bound_bytes` in `prefill_prepared.rs`: 2.31 GiB for four slots and 2,048 forward rows on Qwen3.8, 1.38 GiB on Qwen3.6; 1.52 GiB and 0.72 GiB for a single-slot 4,096-row chunk); every layer is checked against it and a layer over it is reported. What memory admission charges, absolute and not per switch: for `HF2Q_QWEN_PREFILL_JOINT` the 2 GiB of (b), one layer, and the buffers a joint forward allocates for its own life beside the pool, derived in `joint_arena_bound_bytes` (per slot and segment the attention projection and prefill arenas and positions, per slot the dequantized history of a resumed segment over at most the cache's rows and the gathered rows behind a shared prefix, on a MoE model the forward-wide FFN arena and one per short segment, the DeltaNet run scratch), together `joint_scratch_bound_bytes`; for this switch above `1` the 2 GiB of (b), the 1 GiB of (c) and one layer (`wait_layers_scratch_bound_bytes`; a forward that skips host waits allocates no per-forward buffer a waiting forward does not); with both on, the second figure with the joint shape plus the joint arenas covers both. The worker logs them at start (`Qwen prompt prefill scratch bounds`). The derivation covers the prepared route (`HF2Q_QWEN_PREFILL_PREPARED` with every projection of the layer on the prepared kernel), and a forward skips host waits only there: a value above `1` without `HF2Q_QWEN_PREFILL_PREPARED` stops the worker at start, and a forward that a route switch takes off the prepared route (a dump, the dense-Q split profile) keeps its waits. With the growth-limited pool investigation profile, or with `HF2Q_DENSE_Q_ARENA_RESET=0` (no scratch reset at a layer's host wait), the switch keeps the wait after every layer; with that override the cue fold and the joint forward are not taken either. Measured before the caps existed, one forward sequence up to four lanes and 2,900 rows at `8` against `1`: 4.37 against 0.98 GiB in the pool on Qwen3.8, 1.34 against 0.47 GiB on Qwen3.6. A layer whose output the host copies (a DFlash2 target layer) still waits, as does the last layer; forwards with vision input, a steering vector, a recovery capture or a diagnostic dump keep their waits. Dispatches, their order and their operands do not change, so no bit does (`waiting_every_few_layers_leaves_the_bits_of_waiting_every_layer`, `a_joint_prefill_that_waits_every_few_layers_keeps_each_lanes_bits`, both also under the encoder session). Measured on the real artifacts at `8`, model-free of the server: 6-8 ms less per Qwen3.6 forward (49.0 to 41.4 ms at 33 rows, 82.1 to 73.9 ms at 160) and 12-14 ms less per Qwen3.8 forward (116.7 to 104.1 ms at 33 rows, 265.1 to 252.9 ms at 160). An invalid value stops the worker at start.
- `HF2Q_QWEN_PREFILL_KEEP_FRESH` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`): Qwen SlotAware workers. On Apple GPUs a buffer that no command buffer has used for about a second costs time on its next use, in proportion to its size. The decode routes run on prepared copies of some weights (the MoE experts' tile planes, the shared output head planes) while the prompt prefill reads the GGUF blocks of the same weights, so a stretch of decode cycles leaves those blocks unused and the next prompt prefill pays for all of them. `1` makes the worker issue one small command buffer at most every 250 ms between decode cycles: a four-byte read of each such buffer (per MoE layer the routed experts' gate, up and down stacks and, with live tiles, the shared expert's three weights; the GGUF output head) into private scratch, committed without a wait. It changes no model state and no output bit; a failure is logged once and ends the keep-alive without failing a request. An invalid value stops the worker at start.
- `HF2Q_QWEN_VERIFY_ATTN_TILE` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) enables the opt-in tiled TQ full attention of a Qwen DFlash2 target verify step. Exact value `1`: every full-attention layer of the step writes all rows' K/V with one batched TQ encode per side (the serial encode's bytes) and attends each lane's window (up to eight rows) and each KV head's query heads together over the unchanged TQ-HB cache with Metal tensor matmuls (mlx-native `tq_hb_verify_tile`): six dispatches per layer instead of about 225. The attention output differs in bits from the per-row chain (Class B: half matmul operands, per-page online softmax); a row's output does not depend on the other lanes, the window's later rows or the padding. Unset or any other value keeps the per-row chain. Joint decode, MTP verify, serial decode and prefill are unchanged; steps the route does not admit (F32 cache, other codebook widths or head geometries, no Metal tensor API) keep the per-row chain. Read once per process.
- `HF2Q_QWEN_VERIFY_MIXER_FUSED` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) enables the fused mixer stage of a Qwen DFlash2 target verify step. Exact value `1`: the prepared input products of a layer (DeltaNet alpha/beta, qkv and z gate; attention Q/gate, K and V; present with `HF2Q_REPACKED_GGUF_M32_PROJ=1` at 32 rows, and at every tile width of the step with `HF2Q_REPACKED_GGUF_ANY_WIDTH=1`: the wave follows the prepared routes' one width rule) are issued as one wave, one kernel pass each with no split-grid reduce pass or barrier between them, when every product of a layer is prepared its pre-mixer RMS norm writes their BF16 rows itself (no cast dispatch), and the DeltaNet core of every lane window (convolution, Q/K norms, query scale, gates, recurrence, gated norm, and the rows the replay commit retains) runs as one dispatch (mlx-native `gdn_window_fused`) that writes the BF16 rows the output projection reads: 7 dispatches in five serialized stages per DeltaNet layer at four lanes instead of 159 in 14. Output rows, DeltaNet state and retained rows are bitwise the stock route's (Class A, qualified by test on the Apple M5 Max; mlx-native `tests/test_gdn_window_fused.rs` is the gate for any other GPU family); padding rows of the gated output are zero. The core needs DeltaNet head dimension 128, two to nine convolution taps, windows of at most eight rows and a device whose thread and threadgroup-memory limits admit its 256-thread pipeline; otherwise the layer keeps the stock chain. The first use and the first refusal, with its reason, are logged at info level. Unset or any other value keeps the stock route. Decode steps and MTP verify never take it. Read once per process.
- `HF2Q_QWEN_ATTN_ROWS` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) selects the row-batched Qwen TQ full-attention decode core. Unset or `1`/`on`/`true` (default): serial and joint decode run every row's K/V encode, Q rotation, attention and output gate in one pass, and `HF2Q_QWEN_GQA_Q2=auto` uses the measured Qwen3.6 crossovers (KV ≥ 4,096 for one row, ≥ 1,024 for several). `0`/`off`/`false`: the per-row chain and the single 8,192 crossover. Both give the same bits (Class A). Read once; invalid values warn and keep the default.
- `HF2Q_QWEN_VERIFY_REPLAY_REUSE` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) keeps the DeltaNet replay storage of Qwen verify steps (joint MTP and DFlash2) between steps. Unset or any value but the exact `1`: every verify step allocates and zero-fills its own storage (188 MB at four lanes of eight rows on Qwen3.8-27B, 91 MB on Qwen3.6-35B-A3B) and frees it at the step's end. `1`: the worker thread keeps the largest storage a step has used and hands it to the next step uncleared; a larger step allocates a larger one, which replaces it. Every element a step reads from the storage is written earlier in the same step, so outputs and cache state are bitwise the stock route's (Class A; `replay_arena_tests` runs verify and commit over poisoned retained storage at every lane count, accept count and window length). The storage stays allocated while the worker lives and is outside memory admission and every budget, as the per-step allocation was. The worker logs the switch as `verify_replay_reuse` in `Qwen joint decode configuration`. Read once per process.
- `HF2Q_DFLASH2_CONTEXT_FIRST` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) reorders the commit commands of a Qwen DFlash2 step that settles acceptance on the host. Unset or any value but the exact `1`: the DeltaNet replay command is committed and waited for, then the draft-context commit is encoded, committed and waited for. `1`: after the commit's host checks pass, the draft-context commit is submitted without a wait, the replay is encoded, committed and waited for while it runs, and the step then waits for the context command itself. The two commands overlap on the GPU and share no resource (draft rings; target DeltaNet state), so results are bitwise the stock order's (Class A; `context_commit_tests`); the step still makes three host waits, the last of which normally returns at once. A step whose replay fails after the submission advances no lane and clears the draft rings of its lanes; if that cleanup fails the worker stops. Steps with GPU acceptance are unchanged. The worker logs the switch as `dflash2_context_first` in `Qwen joint decode configuration`. Read once per process.
- `HF2Q_DFLASH2_DRAFT_PREFETCH` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) changes when a Qwen DFlash2 step that settles acceptance on the host hands its commit commands and the next step's draft to the GPU. Unset or any value but the exact `1`: the stock or context-first order, and every step issues its own draft. `1`: once the plan exists the step submits the draft-context commit (reading its own copy of the step's row positions and ring slots), commits the DeltaNet replay behind it (the two share nothing and overlap), then commits the next step's draft command (anchors, positions and row limits follow from the plan; the draft rings are tracked buffers bound directly to both commands, so Metal's resource synchronization orders the draft's ring reads behind the context commit's ring writes, while the replay, which shares no resource with either, overlaps them) and waits for the replay and the context command while the draft runs. The draft is committed last because a wait on a command returns only when every command committed before it has completed. The next step adopts the committed draft when its inputs are exactly the ones it would have drafted from (anchors, positions, row limits, lane order, entry point, verify-budget state) and nothing wrote the rings in between; otherwise it waits for that command, drops its outputs and drafts again (a lane that joined or left, a prefill ingest, a cleared lane). A step that runs while another slot is still in prefill does not prefetch, because that prefill's ring append would drop the draft. The step's layer outputs are released after its commit settles instead of behind the output head, which moves a residency-set commit off the path between the head and the draft. Takes precedence over `HF2Q_DFLASH2_CONTEXT_FIRST` for the steps it applies to; steps with GPU acceptance are unchanged. Scheduling only (Class A): draft outputs, rings, lane lengths and target cache state are bitwise the stock order's (`draft_prefetch_tests`). A step that fails after its submissions drops the prefetched draft and clears its lanes' rings. Logged at worker start as `dflash2_draft_prefetch`; the DEBUG `Qwen DFlash2 stage timing` line counts `prefetched_drafts`, `adopted_drafts` and `discarded_drafts`.
- `HF2Q_DFLASH2_GPU_DECISIONS` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) selects how a Qwen DFlash2 verify step decides the rows of lanes that sample on the host (a repetition penalty, a thinking budget, a lazy tool grammar). Unset or any other value: every such row's logits are copied out and the host sampler runs over them. `1`: for a request at temperature zero with no logit bias, top-k, top-p, min-p, seed or logprobs, the output-head command also gathers each row's repetition-window logits, masks those tokens and runs the argmax over the rest; the host finishes the decision from at most 65 candidates with the sampler's own penalty and argmax functions, so no logits tile is copied or scanned. The GPU copies and compares logits and performs no arithmetic on them. A row the candidates cannot decide (a grammar that is constraining, a non-finite logit, a history other than the one the kernel assembled) takes the host sampler over that row's own logits, restored bit for bit; a request the candidates do not represent keeps the host route for its whole window. The plan of every window (emitted tokens, terminal flag, retained rows) is the host sampler's (`verify_decision` and `dflash2_scheduler::decision_tests`). `check`: both routes run for every window and are compared; the host sampler's plan is used and a disagreement is logged at error level with a running count (a diagnostic; it costs the copy and both plans). Logged at worker start as `dflash2_decisions`; the stage-timing line counts `candidate_rows` and `fallback_rows`.
- `HF2Q_DFLASH2_PROPOSAL_REPETITION` (`documented-escape`): the selected Qwen3.8 DFlash2 profile biases draft proposals against the target history's last 64 tokens. The target sampler and verifier are unchanged. `0`/`off`/`false` disables it; other families remain off. Resolved per model through the single route-profile table.
- `HF2Q_DFLASH2_TAIL_BLOCKS` (`development-only`) is a measurement diagnostic for the two switches above: a positive integer `n` applies the switches that are set for `n` DFlash2 cycles, then runs `n` cycles on the stock route, alternating for the life of the process, and marks each cycle `tail_block.on` or `tail_block.off` in the cycle timeline. `scripts/dflash2_cycle_tail.py <timeline> --split tail_block.on` compares the two halves of one run, which is the only way to resolve a per-cycle effect of a few milliseconds on a host whose GPU clock moves between runs. Both switches are bitwise neutral, so the transcript is the unblocked one. Unset, zero or unparsable: off.
- `HF2Q_DFLASH2_CYCLE_TIMELINE` (`development-only`) names a file that receives one JSON line per Qwen DFlash2 verify cycle: host marks of the scheduler step and, for every command buffer committed since the previous line, its host encode start, commit and wait times and Metal's driver-scheduling and GPU-execution intervals, all in seconds of mach absolute time. It turns no commit into a wait and adds nothing to a command; command buffers are held until the cycle's line is written (a cycle that returns early writes an unfinished line). The path must be absolute and the file must not exist: a capture is never truncated. One engine per process. Every line carries the recorder's discard counters. `scripts/dflash2_cycle_timeline.py` reduces the file. Unset or empty is off (one atomic load per commit). Needs mlx-native `command_timeline`.
- `HF2Q_QWEN_JOINT_Q1_PROMPTS`, `HF2Q_QWEN_JOINT_Q1_OUT` and `HF2Q_QWEN_JOINT_Q1_STEPS` (`development-only`) drive the ignored Q1 Class B trace test.
- `HF2Q_QWEN_MOE_Q1_PROMPTS`, `HF2Q_QWEN_MOE_Q1_OUT`, `HF2Q_QWEN_MOE_Q1_STEPS` and `HF2Q_QWEN_MOE_Q1_FORCED` (`development-only`) drive the ignored two-process Q1 trace test of the batched MoE route (`qwen36_moe_route_q1_envelope_trace`).
- `HF2Q_QWEN_MOE_REPLAY_TEXTS`, `HF2Q_QWEN_MOE_REPLAY_OUT`, `HF2Q_QWEN_MOE_REPLAY_STEPS` and `HF2Q_QWEN_MOE_REPLAY_SEGMENTS` (`development-only`) drive the ignored teacher-forced DFlash2 verify replay of the process's MoE expert route (`qwen36_dflash2_verify_moe_route_replay`): a JSON array of one to four texts, the output file of top logits per row, the verify steps of a segment (default 64) and the number of independent restarts along each text (default 1). `scripts/qwen_moe_route_replay_compare.py` compares the files of several routes.
- `HF2Q_QWEN36_GGUF` and `HF2Q_QWEN38_GGUF` (`development-only`) select the official artifacts for the ignored Qwen joint decode hardware gates.
- `HF2Q_PREFILL_PROMPTS` (`development-only`) names the prompt file of the ignored real-artifact measurement `qwen_prepared_vs_stock_on_served_prompts`: a JSON list of `{"agent", "tokens", "spans"}` objects, a conversation's final prompt and the row spans the server ran. Read by that test only.
- `HF2Q_DFLASH2_PROBE_GGUF`, `HF2Q_DFLASH2_PROBE_CONFIG`, `HF2Q_DFLASH2_PROBE_WEIGHTS`, `HF2Q_DFLASH2_PROBE_CONTEXT_ROWS` and `HF2Q_DFLASH2_PROBE_ROUNDS` (`development-only`) drive the ignored per-dispatch draft-command probe (`dflash2_draft_command_dispatch_probe`): the target GGUF, the draft checkpoint, the ring rows filled per lane (default 512) and the measured rounds (default 20).

These rows were added by hand. The rest of this snapshot was not regenerated.

## Added in ADR-063 Q4-GEMMA (2026-11-03)

- `HF2Q_GEMMA_PREFILL_CATSPLIT` (`development-only`) is the Gemma 4 warm-prefill category split for the Q4-GEMMA profile. Only the exact value `1` enables it; it is off by default. In each layer of a warm live-prefix-resume batched prefill it closes GPU-timed command buffers before and after live attention, before the routed MoE and at the layer end (categories `pre_attn`, `attention`, `dense`, `moe`), and the Gemma 4 worker prints one `[PREFILL_CATSPLIT_JSON]` line of lifetime totals at graceful exit. It adds CPU waits but changes no dispatch; `HF2Q_GRAPH_OPT_PREFILL=1` skips it.
- `HF2Q_GEMMA_ROUTING_OVERLAP` (`development-only`) is the ADR-063 Q4-GEMMA-DECODE V2 decode-workload diagnostic. Only the exact value `1` enables it; it is off by default and read once per process. Each `[N,hidden]` batched decode step blit-copies every layer's routed expert ids into a per-step buffer, read after the step's existing final wait, and records each slot's KV length per layer type and whether the step was mixed-bucket. The Gemma 4 worker prints one `[ROUTING_OVERLAP]` JSON line at graceful exit: distinct experts per (layer, width), KV-length histograms (power-of-two and `(nwg, nsg)` bucket) per layer type, and the mixed-bucket share. It adds one blit per layer; untimed runs only.

This row was added by hand.

## Added in ADR-063 Q4-GEMMA-COLD (2026-11-04)

- `HF2Q_GEMMA_JOINT_COLD_PREFILL` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) is the Gemma 4 joint cold prefill kill switch. Unset or `1`/`on`/`true` (default, operator decision D3): simultaneous cold first turns with an exact pre-generation boundary of at least 33 rows (all slots idle, at least two lanes, at most 4,096 rows) prefill in one transaction whose every lane is bitwise equal to its per-slot admission; `0`/`off`/`false` restores per-slot admission. Invalid values warn and keep the default. Read once per SlotAware worker and logged as `Gemma joint cold prefill worker decision`; also off when cross-slot admission or hybrid KV is off, or under `HF2Q_BATCHED_BODY=0`, `HF2Q_PREFILL_SLOT_BATCHED=0`, `HF2Q_MM_ID_ROUTING_THRESHOLD`, `HF2Q_DFLASH_XLEN_SDPA=1`, `HF2Q_FA_F16=0`, `HF2Q_NO_FA` or `HF2Q_GLOBAL_FA`.
- `HF2Q_GEMMA_COLD_TURN0_PROMPTS` (`development-only`) names the JSON file of the four actual turn-0 prompts for the ignored Q4-GEMMA-COLD bitwise gates; `gemma_joint_cold_capture_turn0_prompts` writes it from the recorded run named by `HF2Q_GEMMA_COLD_TURN0_RUN` (`development-only`).
- `HF2Q_GEMMA_COLD_GS3_REPEATS` (`development-only`) sets the timed repeats of the ignored G-S3 harness (`scripts/q4_gemma_cold_gs3.sh`).
- `HF2Q_DUMP_SLIDING_MASK` is removed with the block-diagonal cold multi-sequence mask it dumped (D2 cutover).

## Added in the ADR-063 gap program (2026-11-07)

- `HF2Q_GEMMA_DECODE_ATTN_NE` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) selects the Gemma 4 decode attention head split of d256 (sliding) layers. Unset or `4` (default since v0.1.30, the release-gate route) or `2`: the NE head-split kernels on every decode path (batched cohort dispatch, mixed-bucket per-slot fallback and single-slot decode), which share their per-row math, so a slot's decode stays bitwise the same on each path; layers of any other head dimension keep stock. Class B against stock. `0`/`off`/`false`/`stock` (or `1`, NE 1): kill switch, stock vec-hybrid decode attention. Read once at model load; any other value refuses the load; published as `active_controls.gemma_decode_attn_ne` and bound by the Gemma Q1 packet field `decode_attn_ne`. `serve_gemma4_opencode.sh` forwards `DECODE_ATTN_NE`, and the Gemma Q5 case forwards `HF2Q_Q5_GEMMA_DECODE_ATTN_NE`.

This row was added by hand.

These rows were added by hand.

## Removed after ADR-063 #725 (2026-11-07)

- `HF2Q_GEMMA_TILED_LIVE` is removed with the `Tiled` live attention route it switched, which no serving path selected after #725 and #728; every live resume follows `HF2Q_GEMMA_WARM_TILED_ATTENTION`.

## Added in ADR-063 Q4-GEMMA-DECODE op parity (2026-11-06)

- `HF2Q_GEMMA_DECODE_DENSE` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) selects the kernel of every Gemma 4 decode dense GGUF matmul — attention q/k/v/o, dense FFN gate/up/down and the lm head, in the solo decode, the `[N,hidden]` batched body, the batched/fused lm head, the speculative verify heads and tree-verify layers, and the m=1 prefill first-token head. `stock` (or `0`/`off`/`false`): kill switch, the routes of v0.1.29. Unset (default since v0.1.30, the release-gate route) or `row_exact`: mlx-native's row-exact few-row mat-vec for Q4_K/Q6_K with `K % 256 == 0` (Q4_K also with a 16-byte-aligned weight start) and Q5_0/Q8_0 with `K % 32 == 0`. `mma`: the column-invariant few-row MMA mat-vec for Q4_K/Q6_K/Q5_0 with `K % 64 == 0` (and the block size) and Q8_0 with `K % 32 == 0` (numerics class B). Any other value fails the model load; the switch is read once per process. Admission depends on the weight alone, never on the decode width; products wider than 8 rows run in chunks of at most 8 rows, so each row is bitwise equal at every width. Other weights (F32 router, F16/BF16, affine, other block types) and the other (m > 8) prefill matmuls keep their routes. Published as `measurement_snapshot.active_controls.gemma_decode_dense_kernel` (`Stock` / `RowExact` / `ColumnInvariantMma`) and declared as `decode_dense_kernel` in Gemma Q1 endpoint and localizer packets.

This row was added by hand.

## Added for the native Q5_0 tensor-MM opt-in (2026-11-07)

- `HF2Q_Q5_0_TENSOR_MM` (`documented-escape`, listed in `scripts/audit_hf2q_env_surface.sh`) selects the tensor pipeline for Q5_0 dense and expert matmuls. mlx-native reads it for every family (only `1` is on; its default stays off). For a Gemma 4 model hf2q resolves it itself and freezes the result into that model's kernel registries as the routing-policy field `q5_0_tensor_mm`: unset is on (default since v0.1.30, the release-gate route), `1` on, `0`/`off`/`false`/`stock` the kill switch, and any other value refuses the Gemma 4 load. Other families are unaffected by the Gemma default. hf2q publishes the value the loaded model froze as `/hf2q/v1/runtime` `active_controls.q5_0_tensor_mm` and logs it once at the first Gemma 4 load (`Gemma4 native routing: q5_0_tensor_mm=<true|false> mm_id_schedule=<grid|compact>`); the Gemma launcher and Q5 case forward it (`Q5_0_TENSOR_MM`, `HF2Q_Q5_Q5_0_TENSOR_MM`).
- `HF2Q_Q5_0_TENSOR_MM_TEST_EXPECT` (`development-only`) marks the child processes of the unit tests of that runtime field and of the per-context routing policy.

These rows were added by hand.

## Remaining promotion queue

The inventory deliberately identifies follow-up work without smuggling it into
this release:

1. Finish unifying development-generation persistent-KV activation, cache
   management root selection, LCP memory budget, and writer policy into typed
   persistence config. Serve activation/path and the on-disk budget are typed,
   complete, and fail-loud in this release.
2. Promote the multi-model pool byte ceiling to typed config.
3. Replace hidden cross-slot collection controls with qualified
   scheduler/admission policy. Ordinary operators should not need
   launcher-only admission variables.
4. Make required family policies—TQ KV, hybrid KV, encoder sessions, terminal-K
   batching, qualified LM-head routing, and proven batched serving—qualified
   typed defaults. Keep only explicitly unsafe diagnostic opt-outs.
5. Move Qwen speculation and process-global decode routing into typed backend
   policy. The current load-time environment mutation is order-dependent under
   multi-model serving and cannot be the final architecture.

## Complete snapshot

| Name | Disposition | Source occurrences |
|---|---|---:|
| `HF2Q_A4_INFLECTION_BENCH` | `development-only` | 2 |
| `HF2Q_A4_MOE_AB_VALIDATION_E2E` | `development-only` | 3 |
| `HF2Q_ACTIVATION_SCHEMA` | `development-only` | 14 |
| `HF2Q_ADMIT_COALESCE_US` | `promote-or-internalize` | 2 |
| `HF2Q_AUTH_TOKEN` | `appropriate-env` | 7 |
| `HF2Q_B9_FORCE_SEQUENTIAL` | `development-only` | 2 |
| `HF2Q_BARRIER_NS` | `development-only` | 2 |
| `HF2Q_BATCHED_ATTNPRE` | `development-only` | 4 |
| `HF2Q_BATCHED_BENCH` | `development-only` | 3 |
| `HF2Q_BATCHED_BODY` | `development-only` | 11 |
| `HF2Q_BATCHED_DUMP` | `development-only` | 7 |
| `HF2Q_BATCHED_FLASH` | `development-only` | 6 |
| `HF2Q_BATCHED_KVENC` | `development-only` | 4 |
| `HF2Q_BATCHED_LAYER_SCAN` | `development-only` | 4 |
| `HF2Q_BATCHED_PREFILL` | `documented-escape` | 9 |
| `HF2Q_BATCHED_WSUM` | `development-only` | 2 |
| `HF2Q_BENCH_CONC` | `development-only` | 2 |
| `HF2Q_BENCH_N` | `development-only` | 3 |
| `HF2Q_BENCH_PROMPT_LEN` | `development-only` | 2 |
| `HF2Q_BENCH_REPEAT` | `development-only` | 2 |
| `HF2Q_BENCH_SETTLE_MS` | `development-only` | 2 |
| `HF2Q_BENCH_TOKENS` | `development-only` | 2 |
| `HF2Q_BENCH_TOKIO_THREADS` | `development-only` | 2 |
| `HF2Q_BINARY_NOT_RELEASE` | `development-only` | 6 |
| `HF2Q_BISECT_ALEN` | `development-only` | 2 |
| `HF2Q_BISECT_ASEED` | `development-only` | 2 |
| `HF2Q_BISECT_BLEN` | `development-only` | 2 |
| `HF2Q_BUILD_GIT_SHA` | `development-only` | 2 |
| `HF2Q_BYTE_EQUIV_E2E` | `development-only` | 40 |
| `HF2Q_BYTE_EQUIV_E2E_GGUF` | `development-only` | 30 |
| `HF2Q_C2C_E2E` | `development-only` | 14 |
| `HF2Q_C2C_E2E_GGUF` | `development-only` | 7 |
| `HF2Q_CACHE_DIR` | `appropriate-env` | 15 |
| `HF2Q_CACHE_DIR_ENV` | `development-only` | 2 |
| `HF2Q_CB_THROUGHPUT_MODEL` | `development-only` | 1 |
| `HF2Q_CHUNK_SCAN_PREFILL` | `development-only` | 20 |
| `HF2Q_CKSUM_PERSEQ` | `development-only` | 2 |
| `HF2Q_COMPLETE` | `development-only` | 11 |
| `HF2Q_COMPLETER_PATH_PLACEHOLDER__` | `development-only` | 3 |
| `HF2Q_COMPLETION_STARTUP_FILE` | `appropriate-env` | 1 |
| `HF2Q_COMPLETION_ZDOTDIR_PROBE` | `development-only` | 3 |
| `HF2Q_CROSS_SLOT_ADMIT` | `promote-or-internalize` | 9 |
| `HF2Q_DEBUG_TOKENIZE_ONLY` | `development-only` | 5 |
| `HF2Q_DEBUG_TQ_RMS` | `development-only` | 20 |
| `HF2Q_DECODE_CATSPLIT` | `development-only` | 6 |
| `HF2Q_DECODE_CB_CHUNKS` | `development-only` | 3 |
| `HF2Q_DECODE_EMIT` | `development-only` | 9 |
| `HF2Q_DECODE_EMIT_TOKENS` | `development-only` | 3 |
| `HF2Q_DECODE_INPUT_TOKENS` | `development-only` | 5 |
| `HF2Q_DECODE_MVN` | `promote-or-internalize` | 4 |
| `HF2Q_DECODE_MV_EXT` | `promote-or-internalize` | 9 |
| `HF2Q_DECODE_PROFILE` | `development-only` | 8 |
| `HF2Q_DECODE_SPLIT_CB_AT_LAYER` | `development-only` | 2 |
| `HF2Q_DECODE_TRACE` | `development-only` | 3 |
| `HF2Q_DEEPSEEK4_AGENTIC_CONTRACT_RECEIPT` | `development-only` | 1 |
| `HF2Q_DEEPSEEK4_AGENTIC_PROMPT_CONTRACT` | `development-only` | 1 |
| `HF2Q_DEEPSEEK4_AGENTIC_REQUEST_JSON` | `development-only` | 2 |
| `HF2Q_DEEPSEEK4_COHORT_BENCH_PAIRS` | `development-only` | 2 |
| `HF2Q_DEEPSEEK4_COHORT_RECEIPT` | `development-only` | 2 |
| `HF2Q_DEEPSEEK4_DECODE_COHORT_PHASE_DIR` | `development-only` | 1 |
| `HF2Q_DEEPSEEK4_DECODE_COHORT_RECEIPT` | `development-only` | 1 |
| `HF2Q_DEEPSEEK4_DECODE_COHORT_RUN_UUID` | `development-only` | 1 |
| `HF2Q_DEEPSEEK4_GGUF` | `development-only` | 7 |
| `HF2Q_DEEPSEEK4_PHASE` | `development-only` | 1 |
| `HF2Q_DEEPSEEK4_RENDERED_PROMPT` | `development-only` | 1 |
| `HF2Q_DEEPSEEK4_REQUEST_JSON` | `development-only` | 1 |
| `HF2Q_DEEPSEEK4_TOKENIZER` | `development-only` | 8 |
| `HF2Q_DEEPSEEK4_TOKENIZER_JSON` | `development-only` | 2 |
| `HF2Q_DEEPSEEK_BATCHED_ATTN_CORES` | `documented-escape` | 12 |
| `HF2Q_DEEPSEEK_COMPRESSED_STAGE_PROFILE` | `development-only` | 4 |
| `HF2Q_DEEPSEEK_DUMP_ATTENTION_DIR` | `development-only` | 6 |
| `HF2Q_DEEPSEEK_DUMP_LAYER_DIR` | `development-only` | 5 |
| `HF2Q_DEEPSEEK_ENCODER_STAGES` | `development-only` | 4 |
| `HF2Q_DEEPSEEK_GRAPH_DIAG` | `development-only` | 3 |
| `HF2Q_DEEPSEEK_GRAPH_LAYERS_PER_CB` | `development-only` | 5 |
| `HF2Q_DEEPSEEK_GRAPH_REORDER` | `development-only` | 5 |
| `HF2Q_DEEPSEEK_JOINT_DECODE` | `documented-escape` | 2 |
| `HF2Q_DEEPSEEK_JOINT_DECODE_MAX_ROWS` | `development-only` | 1 |
| `HF2Q_DEEPSEEK_LAYERS_PER_CB` | `development-only` | 5 |
| `HF2Q_DEEPSEEK_MMAP_WEIGHTS` | `development-only` | 3 |
| `HF2Q_DEEPSEEK_PREFILL_TIMING` | `development-only` | 3 |
| `HF2Q_DEEPSEEK_PREFILL_WINDOWS` | `development-only` | 6 |
| `HF2Q_DEEPSEEK_ROW_EXACT_MATVEC` | `documented-escape` | 12 |
| `HF2Q_DEEPSEEK_SEQUENTIAL_PREFILL` | `development-only` | 1 |
| `HF2Q_DEEPSEEK_SKIP_WARMUP` | `development-only` | 1 |
| `HF2Q_DEEPSEEK_SLOT_DECODE_QUANTUM` | `development-only` | 1 |
| `HF2Q_DEEPSEEK_STAGE_PROFILE` | `development-only` | 5 |
| `HF2Q_DEEPSEEK_TAIL_ROWS_STEP` | `documented-escape` | 6 |
| `HF2Q_DENSE_Q_ARENA_RESET` | `development-only` | 6 |
| `HF2Q_DENSE_Q_LEGACY` | `development-only` | 5 |
| `HF2Q_DFLASH2` | `documented-escape` | 43 |
| `HF2Q_DFLASH2_CONFIG` | `documented-escape` | 2 |
| `HF2Q_DFLASH2_CONTEXT_FIRST` | `documented-escape` | 2 |
| `HF2Q_DFLASH2_CYCLE_TIMELINE` | `development-only` | 2 |
| `HF2Q_DFLASH2_DRAFT_AF4_G64` | `documented-escape` | 6 |
| `HF2Q_DFLASH2_DRAFT_PREFETCH` | `documented-escape` | 3 |
| `HF2Q_DFLASH2_DRAFT_STAGED` | `documented-escape` | 4 |
| `HF2Q_DFLASH2_GPU_DECISIONS` | `documented-escape` | 3 |
| `HF2Q_DFLASH2_GPU_TARGET_TOKENS` | `documented-escape` | 7 |
| `HF2Q_DFLASH2_PROBE_CONFIG` | `development-only` | 2 |
| `HF2Q_DFLASH2_PROBE_CONTEXT_ROWS` | `development-only` | 1 |
| `HF2Q_DFLASH2_PROBE_GGUF` | `development-only` | 2 |
| `HF2Q_DFLASH2_PROBE_ROUNDS` | `development-only` | 1 |
| `HF2Q_DFLASH2_PROBE_WEIGHTS` | `development-only` | 2 |
| `HF2Q_DFLASH2_PROPOSAL_REPETITION` | `documented-escape` | 3 |
| `HF2Q_DFLASH2_TAIL_BLOCKS` | `development-only` | 1 |
| `HF2Q_DFLASH2_WEIGHTS` | `documented-escape` | 2 |
| `HF2Q_DFLASH_ACCEPT` | `development-only` | 2 |
| `HF2Q_DFLASH_BATCH_ARGMAX` | `development-only` | 2 |
| `HF2Q_DFLASH_BLOCK_SIZE` | `development-only` | 8 |
| `HF2Q_DFLASH_DRAFTER_DUMP` | `development-only` | 1 |
| `HF2Q_DFLASH_DRAFTER_PATH` | `development-only` | 9 |
| `HF2Q_DFLASH_HIDDEN_DEBUG` | `development-only` | 1 |
| `HF2Q_DFLASH_KV_CPU` | `development-only` | 1 |
| `HF2Q_DFLASH_PROFILE` | `development-only` | 6 |
| `HF2Q_DFLASH_SDPA_CPU` | `development-only` | 2 |
| `HF2Q_DFLASH_XLEN_BF16` | `development-only` | 1 |
| `HF2Q_DFLASH_XLEN_D512_OFF` | `development-only` | 2 |
| `HF2Q_DFLASH_XLEN_DEBUG` | `development-only` | 4 |
| `HF2Q_DFLASH_XLEN_SDPA` | `development-only` | 68 |
| `HF2Q_DISP_PROFILE` | `development-only` | 3 |
| `HF2Q_DUAL_BUFFER` | `development-only` | 4 |
| `HF2Q_DUMP_ALL_CACHE` | `development-only` | 10 |
| `HF2Q_DUMP_BOUNDARY` | `development-only` | 3 |
| `HF2Q_DUMP_CB_COUNT` | `development-only` | 2 |
| `HF2Q_DUMP_COUNTERS` | `development-only` | 7 |
| `HF2Q_DUMP_DIR` | `development-only` | 6 |
| `HF2Q_DUMP_FA_BF16` | `development-only` | 2 |
| `HF2Q_DUMP_FPRINT` | `development-only` | 2 |
| `HF2Q_DUMP_LAYER` | `development-only` | 32 |
| `HF2Q_DUMP_LAYERS` | `development-only` | 7 |
| `HF2Q_DUMP_LAYERS_LIST` | `development-only` | 3 |
| `HF2Q_DUMP_LAYER_ACTIVATIONS` | `development-only` | 5 |
| `HF2Q_DUMP_LAYER_ALL` | `development-only` | 2 |
| `HF2Q_DUMP_LAYER_DETAIL` | `development-only` | 3 |
| `HF2Q_DUMP_LAYER_N` | `development-only` | 5 |
| `HF2Q_DUMP_LOGITS` | `development-only` | 6 |
| `HF2Q_DUMP_NORM_WEIGHT` | `development-only` | 4 |
| `HF2Q_DUMP_PRE_QUANT` | `development-only` | 9 |
| `HF2Q_DUMP_PRE_QUANT_LAYERS` | `development-only` | 3 |
| `HF2Q_DUMP_PRE_QUANT_POSITIONS` | `development-only` | 3 |
| `HF2Q_DUMP_PROMPT_TOKENS` | `development-only` | 6 |
| `HF2Q_DUMP_RENDERED_PROMPT` | `development-only` | 10 |
| `HF2Q_DUMP_RUN_ID` | `development-only` | 2 |
| `HF2Q_DUMP_RUN_NAME` | `development-only` | 9 |
| `HF2Q_DUMP_SDPA_MAX_POS` | `development-only` | 7 |
| `HF2Q_DUMP_SLIDING_LAYER_0` | `development-only` | 9 |
| `HF2Q_DUMP_TQ_STATE` | `development-only` | 4 |
| `HF2Q_EAGLE3_DRAFTER_PATH` | `development-only` | 5 |
| `HF2Q_EAGLE3_EQUIVALENCE_REPETITIONS` | `development-only` | 3 |
| `HF2Q_EAGLE3_TOP_K` | `development-only` | 2 |
| `HF2Q_EAGLE3_TREE_BUDGET` | `development-only` | 2 |
| `HF2Q_EAGLE3_TREE_MAX_DEPTH` | `development-only` | 2 |
| `HF2Q_EMIT_NLL` | `development-only` | 3 |
| `HF2Q_ENCODER_SESSION` | `promote-or-internalize` | 19 |
| `HF2Q_F16_KV` | `development-only` | 17 |
| `HF2Q_F16_SHADOW` | `development-only` | 8 |
| `HF2Q_F32_MATVEC` | `development-only` | 2 |
| `HF2Q_FALSIFIER_EVICT` | `development-only` | 2 |
| `HF2Q_FALSIFIER_STAGGER_MS` | `development-only` | 3 |
| `HF2Q_FA_F16` | `development-only` | 13 |
| `HF2Q_FA_LAYER_CKSUM` | `development-only` | 1 |
| `HF2Q_FA_PEER_PORT` | `development-only` | 7 |
| `HF2Q_FA_PEER_PORT_NWG32` | `development-only` | 3 |
| `HF2Q_FA_TRACE` | `development-only` | 2 |
| `HF2Q_FFN_POOLED_LEGACY` | `development-only` | 2 |
| `HF2Q_FFN_SPLIT` | `development-only` | 6 |
| `HF2Q_FFN_TERMINAL_K_BATCH` | `promote-or-internalize` | 2 |
| `HF2Q_FISH_COMPLETIONS_DIR` | `appropriate-env` | 2 |
| `HF2Q_FORCE_DENSE_SDPA_ON_TQ_KV` | `development-only` | 1 |
| `HF2Q_FULL_F16_KV` | `development-only` | 55 |
| `HF2Q_FUSED_END_OF_LAYER` | `development-only` | 7 |
| `HF2Q_FUSED_GATE_UP_SILU` | `development-only` | 4 |
| `HF2Q_FUSED_MOE_GATE_UP_MM_ID` | `development-only` | 3 |
| `HF2Q_FUSED_MOE_WSUM_END_LAYER_V2` | `development-only` | 5 |
| `HF2Q_FUSED_QKVG` | `development-only` | 5 |
| `HF2Q_FUSED_TRIPLE_NORM` | `development-only` | 3 |
| `HF2Q_FUSE_LMHEAD` | `development-only` | 5 |
| `HF2Q_G4_TREE_VERIFY_NAN_DEBUG` | `development-only` | 2 |
| `HF2Q_GEMMA4_31B_DRAFTER` | `development-only` | 5 |
| `HF2Q_GEMMA4_31B_GGUF` | `development-only` | 8 |
| `HF2Q_GEMMA4_EAGLE3_MIN_ACCEPT` | `development-only` | 2 |
| `HF2Q_GEMMA4_GGUF` | `development-only` | 11 |
| `HF2Q_GEMMA_COLD_GS3_REPEATS` | `development-only` | 2 |
| `HF2Q_GEMMA_COLD_TURN0_PROMPTS` | `development-only` | 5 |
| `HF2Q_GEMMA_COLD_TURN0_RUN` | `development-only` | 1 |
| `HF2Q_GEMMA_DECODE_DENSE` | `documented-escape` | 12 |
| `HF2Q_GEMMA_DECODE_ATTN_NE` | `documented-escape` | 7 |
| `HF2Q_GEMMA_FULL_INPUT_CHECKPOINT` | `documented-escape` | 4 |
| `HF2Q_GEMMA_JOINT_COLD_PREFILL` | `documented-escape` | 4 |
| `HF2Q_GEMMA_JOINT_WARM_PREFILL` | `documented-escape` | 3 |
| `HF2Q_GEMMA_N8_EXPECTED_KV_REGIME` | `development-only` | 3 |
| `HF2Q_GEMMA_N8_PARITY_MAX_TOKENS` | `development-only` | 1 |
| `HF2Q_GEMMA_N8_PARITY_ROUNDS` | `development-only` | 1 |
| `HF2Q_GEMMA_N8_PREFILL_REPEATS` | `development-only` | 1 |
| `HF2Q_GEMMA_N8_RESUME_REPEATS` | `development-only` | 1 |
| `HF2Q_GEMMA_PREFILL_CATSPLIT` | `development-only` | 3 |
| `HF2Q_GEMMA_ROUTING_OVERLAP` | `development-only` | 5 |
| `HF2Q_GEMMA_WARM_DEPTH_ARMS` | `development-only` | 2 |
| `HF2Q_GEMMA_WARM_DEPTH_LANES` | `development-only` | 3 |
| `HF2Q_GEMMA_WARM_DEPTH_ROWS` | `development-only` | 2 |
| `HF2Q_GEMMA_WARM_DEPTH_TOKENS` | `development-only` | 3 |
| `HF2Q_GEMMA_WARM_TILED_ATTENTION` | `documented-escape` | 10 |
| `HF2Q_GLOBAL_FA` | `development-only` | 7 |
| `HF2Q_GPU_BUSY` | `development-only` | 5 |
| `HF2Q_GPU_SAMPLE` | `development-only` | 4 |
| `HF2Q_GQA_EXPAND_LEGACY` | `development-only` | 5 |
| `HF2Q_GRAPH_OPT` | `development-only` | 6 |
| `HF2Q_GRAPH_OPT_PREFILL` | `development-only` | 3 |
| `HF2Q_GROUP_STATS` | `development-only` | 1 |
| `HF2Q_HB_DUAL_LEGACY` | `development-only` | 3 |
| `HF2Q_HOST_PHASES` | `development-only` | 6 |
| `HF2Q_HYBRID_KV` | `promote-or-internalize` | 122 |
| `HF2Q_HYBRID_NWG` | `development-only` | 2 |
| `HF2Q_IMATRIX_CPU_REF` | `development-only` | 4 |
| `HF2Q_IMATRIX_METAL_REF` | `development-only` | 4 |
| `HF2Q_IMATRIX_REAL_REF` | `development-only` | 4 |
| `HF2Q_ITERGA_KRUNS` | `development-only` | 2 |
| `HF2Q_ITERGA_N8` | `development-only` | 2 |
| `HF2Q_KV_DUAL_LEGACY` | `development-only` | 3 |
| `HF2Q_KV_LCP_CAPACITY` | `promote-or-internalize` | 1 |
| `HF2Q_KV_LCP_CHUNKED_PREFILL` | `promote-or-internalize` | 11 |
| `HF2Q_KV_LCP_DELTANET_CHECKPOINT_STRIDE` | `development-only` | 2 |
| `HF2Q_KV_LCP_DISABLE_MID_STORE` | `development-only` | 4 |
| `HF2Q_KV_LCP_LONG_RESUME` | `promote-or-internalize` | 5 |
| `HF2Q_KV_LCP_RESUME` | `promote-or-internalize` | 52 |
| `HF2Q_KV_LCP_RESUME_CAPACITY` | `removed-guard` | 1 |
| `HF2Q_KV_PERSIST` | `promote-or-internalize` | 19 |
| `HF2Q_KV_PERSIST_PATH` | `promote-or-internalize` | 15 |
| `HF2Q_KV_PERSIST_PATH_ENV` | `development-only` | 9 |
| `HF2Q_KV_WRITER_CAPACITY` | `development-only` | 1 |
| `HF2Q_LAYER_POLICY` | `development-only` | 20 |
| `HF2Q_LEGACY_PER_LAYER_CB` | `development-only` | 5 |
| `HF2Q_LEGACY_TQ_SDPA` | `development-only` | 1 |
| `HF2Q_LMHEAD_COMPARE` | `development-only` | 3 |
| `HF2Q_LMHEAD_Q6K` | `promote-or-internalize` | 9 |
| `HF2Q_LMHEAD_Q8` | `documented-escape` | 9 |
| `HF2Q_LMHEAD_RERANK` | `development-only` | 8 |
| `HF2Q_LOAD_TIMING` | `development-only` | 5 |
| `HF2Q_MAX_SLOTS` | `removed-guard` | 1 |
| `HF2Q_METAL_CAPTURE` | `development-only` | 5 |
| `HF2Q_METAL_CAPTURE_LAYERS` | `development-only` | 3 |
| `HF2Q_MLX_KERNEL_PROFILE` | `development-only` | 4 |
| `HF2Q_MLX_PROFILE` | `development-only` | 4 |
| `HF2Q_MLX_TIMING` | `development-only` | 3 |
| `HF2Q_MM_ID_ROUTING_THRESHOLD` | `development-only` | 3 |
| `HF2Q_MTP_PHASE_PROFILE` | `development-only` | 1 |
| `HF2Q_MTP_PROFILE` | `development-only` | 5 |
| `HF2Q_MVN_BARRIER_TRACE` | `development-only` | 1 |
| `HF2Q_MVN_ENCODE_TRACE` | `development-only` | 3 |
| `HF2Q_NETWORK_TESTS` | `development-only` | 7 |
| `HF2Q_NLL` | `development-only` | 8 |
| `HF2Q_NO_COMPLETION_INSTALL` | `appropriate-env` | 5 |
| `HF2Q_NO_FA` | `development-only` | 16 |
| `HF2Q_NO_FUSED_STAGE_AB_VEC` | `development-only` | 3 |
| `HF2Q_NO_RESIDENCY` | `development-only` | 7 |
| `HF2Q_NO_VEC_SMALL_PATH` | `development-only` | 2 |
| `HF2Q_PARALLEL_ENCODE` | `development-only` | 24 |
| `HF2Q_PARALLEL_ENCODE_KV_THRESHOLD` | `development-only` | 2 |
| `HF2Q_PARALLEL_PROFILE` | `development-only` | 2 |
| `HF2Q_PARTIAL_CHAIN_LEGACY` | `development-only` | 3 |
| `HF2Q_PARTIAL_CHAIN_N` | `development-only` | 6 |
| `HF2Q_PER_LAYER_DISP` | `development-only` | 15 |
| `HF2Q_PER_LAYER_GPU_TIME` | `development-only` | 2 |
| `HF2Q_PER_LAYER_PHASE_GPU_TIME` | `development-only` | 4 |
| `HF2Q_PIPELINE_PREWARM` | `development-only` | 3 |
| `HF2Q_PIPELINE_PREWARM_LOG` | `development-only` | 1 |
| `HF2Q_POOL_BUDGET_BYTES` | `promote-or-internalize` | 3 |
| `HF2Q_PREFILL_CROSS_SLOT` | `promote-or-internalize` | 1 |
| `HF2Q_PREFILL_DUMP` | `development-only` | 4 |
| `HF2Q_PREFILL_PROMPTS` | `development-only` | 5 |
| `HF2Q_PREFILL_SLOT_BATCHED` | `promote-or-internalize` | 4 |
| `HF2Q_PREFILL_TIMING` | `development-only` | 2 |
| `HF2Q_PROFILE_BUCKETS` | `development-only` | 10 |
| `HF2Q_PROFILE_DENSE_Q_SPLIT_COMMITS` | `development-only` | 5 |
| `HF2Q_PROFILE_FA` | `development-only` | 5 |
| `HF2Q_PROFILE_GPU_TS` | `development-only` | 4 |
| `HF2Q_PROFILE_LAYERS` | `development-only` | 5 |
| `HF2Q_PROFILE_MM` | `development-only` | 9 |
| `HF2Q_PROFILE_MOE` | `development-only` | 7 |
| `HF2Q_PROFILE_MOE_POST` | `development-only` | 2 |
| `HF2Q_PROFILE_RESIDENCY_ABORT` | `development-only` | 1 |
| `HF2Q_PROFILE_SYNC` | `development-only` | 2 |
| `HF2Q_PROFILE_W5B17` | `development-only` | 5 |
| `HF2Q_PROFILE_W5B22` | `development-only` | 5 |
| `HF2Q_PROFILE_W5B8` | `development-only` | 19 |
| `HF2Q_Q5_0_TENSOR_MM` | `documented-escape` | 18 |
| `HF2Q_Q5_0_TENSOR_MM_TEST_EXPECT` | `development-only` | 2 |
| `HF2Q_Q6K_ID_MV_NR2` | `development-only` | 2 |
| `HF2Q_Q6K_MV_NR2` | `development-only` | 3 |
| `HF2Q_Q8_0_ID_MV_NR2` | `development-only` | 1 |
| `HF2Q_QKV_SPLIT_LEGACY` | `development-only` | 2 |
| `HF2Q_QWEN35_DROP_MTP` | `development-only` | 8 |
| `HF2Q_QWEN35_E2E_GGUF` | `development-only` | 7 |
| `HF2Q_QWEN35_FA_LEGACY` | `development-only` | 2 |
| `HF2Q_QWEN35_PREFILL_SWEEP` | `development-only` | 9 |
| `HF2Q_QWEN35_PREFILL_SWEEP_COMPARE_FULL_LAST` | `development-only` | 1 |
| `HF2Q_QWEN35_PREFILL_SWEEP_FULL_LOGITS` | `development-only` | 1 |
| `HF2Q_QWEN35_PREFILL_SWEEP_TRIALS` | `development-only` | 2 |
| `HF2Q_QWEN35_PREFILL_SWEEP_WARMUPS` | `development-only` | 2 |
| `HF2Q_QWEN35_TOKENIZER` | `development-only` | 3 |
| `HF2Q_QWEN36_AUTOREG` | `development-only` | 2 |
| `HF2Q_QWEN36_GGUF` | `development-only` | 1 |
| `HF2Q_QWEN36_WATCHDOG_FIXTURE_MODEL` | `development-only` | 2 |
| `HF2Q_QWEN36_WATCHDOG_FIXTURE_OUTPUT` | `development-only` | 1 |
| `HF2Q_QWEN36_WATCHDOG_SHORT_FIXTURE_OUTPUT` | `development-only` | 1 |
| `HF2Q_QWEN38_GGUF` | `development-only` | 1 |
| `HF2Q_QWEN3VL_E2E` | `development-only` | 1 |
| `HF2Q_QWEN3VL_LM_LOAD` | `development-only` | 9 |
| `HF2Q_QWEN_ATTN_ROWS` | `documented-escape` | 5 |
| `HF2Q_QWEN_GQA_Q2` | `documented-escape` | 2 |
| `HF2Q_QWEN_ANCHOR_BYTES_PER_SLOT_MAX` | `documented-escape` | 4 |
| `HF2Q_QWEN_ANCHOR_DEPTH` | `documented-escape` | 5 |
| `HF2Q_QWEN_JOINT_DECODE` | `documented-escape` | 1 |
| `HF2Q_QWEN_JOINT_DECODE_MAX_ROWS` | `development-only` | 1 |
| `HF2Q_QWEN_JOINT_FFN_SHARED` | `documented-escape` | 8 |
| `HF2Q_QWEN_JOINT_MMA` | `development-only` | 3 |
| `HF2Q_QWEN_JOINT_MTP` | `development-only` | 2 |
| `HF2Q_QWEN_JOINT_POOLED_OUTPUTS` | `documented-escape` | 36 |
| `HF2Q_QWEN_JOINT_Q1_OUT` | `development-only` | 1 |
| `HF2Q_QWEN_JOINT_Q1_PROMPTS` | `development-only` | 1 |
| `HF2Q_QWEN_JOINT_Q1_STEPS` | `development-only` | 1 |
| `HF2Q_QWEN_LA_GPU_RESTORE` | `documented-escape` | 4 |
| `HF2Q_QWEN_MOE_BATCHED` | `documented-escape` | 21 |
| `HF2Q_QWEN_MOE_LIVE_TILES` | `documented-escape` | 12 |
| `HF2Q_QWEN_MOE_Q1_FORCED` | `development-only` | 2 |
| `HF2Q_QWEN_MOE_Q1_OUT` | `development-only` | 4 |
| `HF2Q_QWEN_MOE_Q1_PROMPTS` | `development-only` | 4 |
| `HF2Q_QWEN_MOE_Q1_STEPS` | `development-only` | 2 |
| `HF2Q_QWEN_MOE_REPLAY_OUT` | `development-only` | 5 |
| `HF2Q_QWEN_MOE_REPLAY_SEGMENTS` | `development-only` | 2 |
| `HF2Q_QWEN_MOE_REPLAY_STEPS` | `development-only` | 1 |
| `HF2Q_QWEN_MOE_REPLAY_TEXTS` | `development-only` | 3 |
| `HF2Q_QWEN_MOE_STAGED_M8` | `documented-escape` | 14 |
| `HF2Q_QWEN_RESUME_ATTN_FAST` | `documented-escape` | 7 |
| `HF2Q_QWEN_RESUME_FAST_PROMPTS` | `development-only` | 3 |
| `HF2Q_QWEN_SPECULATION` | `promote-or-internalize` | 6 |
| `HF2Q_QWEN_VERIFY_ATTN_TILE` | `documented-escape` | 2 |
| `HF2Q_QWEN_VERIFY_REPLAY_REUSE` | `documented-escape` | 2 |
| `HF2Q_QWEN_VERIFY_MIXER_FUSED` | `documented-escape` | 4 |
| `HF2Q_QWEN_VISION_MMPROJ` | `development-only` | 3 |
| `HF2Q_REPACKED_GGUF_M32` | `documented-escape` | 13 |
| `HF2Q_REPACKED_GGUF_M32_PROJ` | `documented-escape` | 4 |
| `HF2Q_REPACKED_GGUF_M32_HEAD` | `documented-escape` | 2 |
| `HF2Q_REPACKED_GGUF_ANY_WIDTH` | `documented-escape` | 13 |
| `HF2Q_REPACKED_GGUF_SHARED_HEAD` | `documented-escape` | 4 |
| `HF2Q_QWEN_PREFILL_PREPARED` | `documented-escape` | 4 |
| `HF2Q_QWEN_PREFILL_FOLD_CUE` | `documented-escape` | 6 |
| `HF2Q_QWEN_PREFILL_JOINT` | `documented-escape` | 14 |
| `HF2Q_QWEN_PREFILL_WAIT_LAYERS` | `documented-escape` | 13 |
| `HF2Q_QWEN_PREFILL_KEEP_FRESH` | `documented-escape` | 6 |
| `HF2Q_RERANK_PROFILE` | `development-only` | 5 |
| `HF2Q_RMS_NORM_V2` | `development-only` | 3 |
| `HF2Q_RUNTIME_SCHEMA` | `development-only` | 2 |
| `HF2Q_S019_CKSUM` | `development-only` | 11 |
| `HF2Q_S019_MAXTOK` | `development-only` | 2 |
| `HF2Q_S019_NO_REMASK` | `development-only` | 4 |
| `HF2Q_S019_NSEQ` | `development-only` | 2 |
| `HF2Q_S019_PROMPT_LEN` | `development-only` | 2 |
| `HF2Q_S019_REPEATS` | `development-only` | 2 |
| `HF2Q_S2C` | `development-only` | 1 |
| `HF2Q_SCALE_FORMULA` | `development-only` | 9 |
| `HF2Q_SCHEDULER` | `removed-guard` | 1 |
| `HF2Q_SERVE_BATCHED` | `promote-or-internalize` | 13 |
| `HF2Q_SERVE_BATCHED_` | `development-only` | 12 |
| `HF2Q_SERVE_BATCHED_PREFILL` | `promote-or-internalize` | 11 |
| `HF2Q_SETUP_ABORT_AT` | `development-only` | 2 |
| `HF2Q_SETUP_CRASH_CHILD` | `development-only` | 1 |
| `HF2Q_SETUP_CRASH_ROOT` | `development-only` | 2 |
| `HF2Q_SETUP_UMASK_CHILD` | `development-only` | 1 |
| `HF2Q_SETUP_UMASK_ROOT` | `development-only` | 2 |
| `HF2Q_SKIP_ATTN_QKV` | `development-only` | 2 |
| `HF2Q_SKIP_DENSE_MLP` | `development-only` | 2 |
| `HF2Q_SKIP_EMBED` | `development-only` | 1 |
| `HF2Q_SKIP_END_OF_LAYER` | `development-only` | 4 |
| `HF2Q_SKIP_END_OF_LAYER_FINAL` | `development-only` | 2 |
| `HF2Q_SKIP_HEAD_NORM_ROPE` | `development-only` | 2 |
| `HF2Q_SKIP_MMPROJ_LOAD` | `development-only` | 4 |
| `HF2Q_SKIP_MOE_EXPERTS` | `development-only` | 2 |
| `HF2Q_SKIP_MOE_SWIGLU` | `development-only` | 2 |
| `HF2Q_SKIP_O_PROJ` | `development-only` | 2 |
| `HF2Q_SKIP_POST_ATTN_NORM` | `development-only` | 2 |
| `HF2Q_SKIP_ROUTING` | `development-only` | 2 |
| `HF2Q_SKIP_TQ_ENCODE` | `development-only` | 5 |
| `HF2Q_SKIP_TQ_SDPA` | `development-only` | 4 |
| `HF2Q_SKIP_VIT_WARMUP` | `development-only` | 4 |
| `HF2Q_SKIP_V_NORM` | `development-only` | 2 |
| `HF2Q_SKIP_WEIGHTED_SUM` | `development-only` | 2 |
| `HF2Q_SPEC_DECODE` | `development-only` | 54 |
| `HF2Q_SPEC_DECODE_K` | `development-only` | 16 |
| `HF2Q_SPEC_DECODE_K1` | `development-only` | 10 |
| `HF2Q_SPEC_DECODE_K1_NO_AMORT` | `development-only` | 3 |
| `HF2Q_SPEC_DECODE_K1_TRACE` | `development-only` | 2 |
| `HF2Q_SPEC_DECODE_K1_TWO_CALLS` | `development-only` | 2 |
| `HF2Q_SPEC_DECODE_KN_HIDDEN_ROW_CAP` | `development-only` | 3 |
| `HF2Q_SPEC_DFLASH` | `development-only` | 30 |
| `HF2Q_SPEC_DFLASH_BLOCK_SIZE` | `development-only` | 1 |
| `HF2Q_SPEC_DFLASH_PHASE` | `development-only` | 1 |
| `HF2Q_SPEC_EAGLE3` | `development-only` | 25 |
| `HF2Q_SPEC_NGRAM` | `development-only` | 22 |
| `HF2Q_SPEC_NGRAM_K` | `development-only` | 4 |
| `HF2Q_SPEC_NGRAM_MAX` | `development-only` | 3 |
| `HF2Q_SPEC_NGRAM_MIN` | `development-only` | 3 |
| `HF2Q_SPEC_NGRAM_PROFILE` | `development-only` | 4 |
| `HF2Q_SPLIT_POSTATTN_NORM` | `development-only` | 1 |
| `HF2Q_SPLIT_POSTFF_NORMADD` | `development-only` | 2 |
| `HF2Q_SPLIT_POSTFF_NORMADDSCALAR` | `development-only` | 1 |
| `HF2Q_SPLIT_TIMING` | `development-only` | 4 |
| `HF2Q_STEP_PROFILE` | `development-only` | 1 |
| `HF2Q_SYNC_PER_LAYER` | `development-only` | 5 |
| `HF2Q_TEST_DESCENDANT_PID_FILE` | `development-only` | 2 |
| `HF2Q_TEST_HELPER_PID_FILE` | `development-only` | 4 |
| `HF2Q_TEST_PROMPT` | `development-only` | 1 |
| `HF2Q_TEST_QWEN38_EXPECT_MV_EXT` | `development-only` | 2 |
| `HF2Q_TEST_QWEN38_EXPECT_Q4K_MVN` | `development-only` | 2 |
| `HF2Q_TEST_QWEN38_EXPECT_Q5_K_M` | `development-only` | 2 |
| `HF2Q_TEST_QWEN38_GGUF` | `development-only` | 3 |
| `HF2Q_TOKENIZER_GGUF_EMBEDDED` | `development-only` | 4 |
| `HF2Q_TQ_CODEBOOK_BITS` | `development-only` | 44 |
| `HF2Q_TQ_FAST_FUSED_KV` | `development-only` | 3 |
| `HF2Q_TQ_FUSE_FWHT_PRE` | `development-only` | 2 |
| `HF2Q_TQ_HB_OUT_FUSED` | `development-only` | 1 |
| `HF2Q_TQ_KV` | `promote-or-internalize` | 26 |
| `HF2Q_UNSAFE_EXPERIMENTS` | `development-only` | 37 |
| `HF2Q_USE_DENSE` | `development-only` | 79 |
| `HF2Q_VERIFIER_NBENCH` | `development-only` | 2 |
| `HF2Q_VIT_DUMP` | `development-only` | 23 |
| `HF2Q_VIT_DUMP_DTYPE_AUDIT` | `development-only` | 6 |
| `HF2Q_VIT_F32_ATTENTION` | `development-only` | 10 |
| `HF2Q_W5B4_DIVERGENCE` | `development-only` | 5 |
| `HF2Q_ZDOTDIR_V1` | `development-only` | 2 |
| `HF2Q_ZSH_COMPLETIONS_DIR` | `appropriate-env` | 2 |
| `HF2Q_ZSH_STARTUP_DIR` | `appropriate-env` | 1 |

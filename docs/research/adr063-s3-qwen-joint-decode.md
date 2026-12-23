# ADR-063 S3 — Qwen joint B-row decode (phase 1)

Status (2026-10-31; Qwen3.6 updated 2026-11-05):
- **Qwen3.8 (dense): default on.** Official-artifact gates passed and the four-agent ABBA A/B passed; see "Measured result".
- **Qwen3.6 (MoE): default on (2026-11-05).** On the declared repair-turn workload (ADR-063 Q4-QWEN36), the complete A/B against `HF2Q_QWEN_JOINT_DECODE=0` passed task quality and cut makespan by a ratio of 0.800, and a same-prefix fork check found joint decode bitwise identical to serial decode. See "Qwen3.6 verdict".
- `HF2Q_QWEN_JOINT_DECODE=0` restores the serial path for every family.
- **Qwen3.8 shared-weight dense FFN (padded mode): default on.** Joint steps no longer re-read the FFN gate/up weights once per packed row; `HF2Q_QWEN_JOINT_FFN_SHARED=0` restores the per-row fused kernel. Hardware gates passed, and the four-agent A/B against the kill switch measured 4.9% less makespan (block-paired 95% CI 2.2–7.6%), well short of the 2.2× bandwidth projection. The 32-step real-prompt Q1 record (2026-10-31) is `WithinDecisionEnvelope` for both FFN routes. The 144-step measurement of 2026-11-07 found the production shared-weight route `RouteSensitive` (max 0.2835 nat); the per-row route stays within. Root recorded that as an updated Class B measurement (below). See "Dense FFN weight sharing (padded mode)".
- **Qwen3.8 task quality against stock: Pass.** On the final binary 38485a23 (joint decode and shared FFN at their defaults) against the same binary with `HF2Q_QWEN_JOINT_DECODE=0`: 22/24 vs 22/24 instances, no discordant pairs (`E/quality-qwen38-exp3848-vs-stock-20261031T061243Z`). The earlier pairing against the peer was 23/24 vs 21/24 at 0b959107.
- **Cancel under joint decode: CancelSmokePass** on Qwen3.8 (`E/s3-cancel-v1/qwen38-20261031T060010Z`). Closing one stream mid-decode left the other three agents finishing with CalibrationPass. All 435 scheduler turns ran joint (width 2: 4, width 3: 199, width 4: 232; no serial lanes).
- All three cohort-invariance gates passed at 0b959107 (`E/qwen-joint-invariance-v1`), and the padded gate passed again on both FFN routes at c25d7ef2 (`E/qwen-ffn-gates-v1`).

## Problem

With four Qwen agents decoding, the SlotAware worker ran one target forward per slot per turn (`decode_batch_qwen35` → `Qwen35DecodeState::decode_tick`). Every slot re-read every weight. The earlier shared-forward spikes shared only the post-attention FFN and head, formed pairs at best, synchronised every layer on the host, and ran pairs on Qwen3.8's plain `Mv` route (no weight reuse). All were slower than serial (NegativeResult docs under `spike-s3-three-la-checked-group`).

## Phase 1 design

One scheduler turn advances every eligible decoding slot (2–4 rows by default) through **one layer-major target forward**, mirroring the DeepSeek-V4 joint decode (`docs/research/adr063-s3-ds4-joint-decode.md`).

**Scheduler** (`src/serve/api/engine/qwen35_joint_decode.rs`):

- **Eligibility.** A handle is eligible when all of these hold; other handles stay on the serial loop in scheduler order:
  - its installed slot matches and it holds decode work;
  - its client is open;
  - its next tick is a target forward (no queued verified speculative output, step bound not reached);
  - its cache cursor equals the committed ledger (prompt + generated − 1), with an equal MTP cursor when it holds MTP state.

  A turn with an active DeltaNet capture is serial.
- **Width.** Lanes are sorted by slot and capped at `HF2Q_QWEN_JOINT_DECODE_MAX_ROWS` (2..8, default 4). The padded `mul_mv_ext` mode caps at 4 whatever the setting, so its packed width is always 4.
  - Exact mode: fewer than two eligible lanes keep the whole turn serial, including MTP K3 and history speculation, and eligible lanes beyond the cap stay serial. Both are bitwise equal to the joint row.
  - Padded mode on workers with two or more slots (#717, `HF2Q_QWEN_JOINT_SOLO`, default on): every eligible lane runs, in scheduler order, in consecutive joint steps of at most the cap. Until v0.1.40 a lone lane ran a one-lane padded step; since then it runs the serial forward (#1374), about twice as fast on low-bit files, and near-tie tokens can again depend on who shares the turn. A lone speculating lane keeps its serial K3 or history round. Design: `docs/research/adr063-qwen-n4-solo-joint-717.md`.
- **Per-lane execution.**
  - Each lane prepares exactly the inputs its serial tick would feed the target (`Qwen35DecodeState::prepare_joint_tick`).
  - The step runs under one supervisor lease.
  - Each lane commits through its serial tick's own commit code (`finish_joint_tick`).
  - Settlement (emit, progress, retained prefix, finish, cancel recovery, error reset) is `settle_qwen35_decode_lane`, extracted from `decode_batch_qwen35` and shared by both paths.
- **Configuration.**
  - The switch and width are read once at worker start. Unset means on for every Qwen artifact that has a joint route (dense and MoE).
  - The worker logs `requested`, `explicit`, `moe`, `max_rows`, `selected`, `mode` and the `unavailable` reason.
  - Every turn re-checks the process routing policy. A turn whose policy no longer satisfies the worker's mode runs serially (logged once); a later turn that satisfies it again runs jointly.

**Speculation in phase 1:** joint rows run the ordinary target.

- Slots without MTP state take `decode_tick`'s ordinary path: thinking-budget forcing, the GPU argmax kernel for greedy rows, constrained sampling otherwise.
- Slots with MTP state take `decode_tick_mtp_warmup`'s coherent path.
  - After the shared target forward they run their own MTP catch-up over the same token (`process_target_batch`).
  - Target and MTP cursors therefore stay equal, and `spec_prefix_candidate` stays valid.
  - A later K3 round resumes drafting.
- Which lanes may join (`HF2Q_QWEN_SPECULATION_ROUTE`; `docs/research/adr063-qwen-spec-repeatable.md`):
  - **`repeatable` (default):** before the partition, each lane plans its tick from its own state (`Qwen35DecodeState::next_tick_kind`: pending output, history drafts, MTP with at least four outputs left and an open gate). Only lanes whose tick is ordinary join; a lane that speculates runs its serial K3 or history round whatever the cohort. The cost gates read a fixed cost model instead of wall time.
  - **`adaptive` (phase 1):** a speculation-capable joint-ready lane joins any group of two or more as an M1 row with drafting suppressed, and runs K3 or history only when alone. The cost controllers observe each lane's wall time from prepare to its own finish as the ordinary baseline.
- History proposals in a joint row are not made. The lookup ledger catches up from the committed tokens when the lane next plans a tick.

Consequence: joint rows commit M1 (one-token target) decisions where stock decode would commit K3 verify-row decisions whenever its cost gate admits K3. "Bitwise" below is therefore per target forward; per-request outputs can differ from stock.

**Graph** (`src/inference/models/qwen35/joint_decode.rs`, `joint_decode_core.rs`):

| Stage | Execution |
|---|---|
| Embedding gather, pre-norms, Q/K head norms, IMROPE (axis-major `[4×B]` positions), fused residual norm, final norm | packed over B rows (row-independent kernels) |
| DeltaNet qkv / z / α / β projections, gated-norm + out projection | packed, or one serial `m = 1` dispatch per row (see routes) |
| DeltaNet conv1d, L2 norms, q scale, gated delta net | per row, against `narrow_la_ping_pong_to_slot(slot)` with that slot's parity; `compute_g_beta` packed |
| Full attention Q+gate / K / V / O projections | packed or per row (see routes) |
| TQ/F32 KV write + SDPA | per row through the serial `apply_sdpa_with_kv_cache_decode_into` at that slot's cursor |
| Sigmoid gate | packed |
| Dense FFN (Qwen3.8) | packed over the padded rows. Padded mode (default): gate and up as separate weight-shared products, `silu_mul`, shared down, residual add (`JointDenseFfnRoute::SharedWeights`). Exact mode, or `HF2Q_QWEN_JOINT_FFN_SHARED=0`: the serial `build_dense_ffn_layer_gpu_q_into` at `seq = width`, whose fused gate/up/SiLU kernel reads the gate and up weights once per row |
| MoE FFN (Qwen3.6) | per row through the serial `build_moe_ffn_layer_gpu_q_into` |
| Output head | packed lm_head (or per row), GPU argmax per greedy row, full logits and post-norm hidden otherwise |
| Command buffers | the serial graph's layer grouping (`HF2Q_PARTIAL_CHAIN_N` / table default), one terminal wait per step |

The serial graphs are unchanged; `joint_decode_core.rs` repeats their dispatch order around the per-row cores. The dense FFN builder takes an explicit gate/up dispatch (`DenseGateUpDispatch`); `build_dense_ffn_layer_gpu_q_into`, used by every serial path, keeps the fused preference. Cursors and ping-pong parities advance at encode time exactly as in the serial graph.

MoE layers run per row for two reasons:
- the router and shared expert are float projections whose packed kernel differs from `m = 1`;
- the routed experts of four rows are mostly distinct, so packing them would trade exactness for little weight reuse.

Qwen3.6's gain in phase 1 therefore comes from the DeltaNet, attention and head projections only.

## Numeric contract (ADR-063 Q1)

The Q1 numeric policy is `docs/research/adr063-q1-numeric-policy.md` (branch `docs/adr063-q1-numeric-policy`, PR #465). `joint_decode_routes.rs` admits a joint step only before any cache write.

**Exact mode** (`HF2Q_DECODE_MV_EXT` not `1`; Qwen3.6, and the Qwen3.8 mvN test arm) is **Q1 Class A per target forward**.
- **What is bitwise.** Every row's logits, post-norm hidden, TQ KV codes and scales, conv and recurrent state, cursor and `pp_flipped` are bitwise those of its serial one-token forward. The row is also bitwise independent of its cohort and packed index (Q1 §3.1 item 2).
- **Packed products.** Admitted only for Q4_0, Q8_0, Q4_K, Q5_K and Q6_K storage, whose `m = 2..=8` routes (`Mv`, the `mvN` K-quant tiles, canonical Q5_K) keep one-row arithmetic.
- **Float storage** (F32/F16/BF16, e.g. small α/β projections) switches from a matvec at `m = 1` to tiled kernels at `m > 1`, so it runs one serial dispatch per row and is gathered.
- **Refused (artifact stays serial, reason logged):** any other block type, a float FFN arm, GLP steering, layer dumps, `HF2Q_LEGACY_PER_LAYER_CB=1` or `MLX_UNRETAINED_REFS=1`.
- **Untested pairing.** The admission checks only `HF2Q_DECODE_MV_EXT`. A non-default `HF2Q_Q5K_CANONICAL_Q4X4=0` pairing is not covered by a test.
- **Serving level.** This is not Class A against stock, because joint rows never speculate (see above).

**Padded `mul_mv_ext` mode** (Qwen3.8 production policy, `HF2Q_DECODE_MV_EXT=1`, dense artifacts only) is a **Q1 Class B route**: batched vs serial where not declared exact (policy §1, §3.2).
- **Pass rule.** Decision error D ≤ 0.25 nat on every logit row over identical frozen real-prompt inputs; otherwise `RouteSensitive`.
- **Arithmetic class.** The route is the same arithmetic class as stock Qwen3.8 serving: stock commits most tokens through width-4 `mul_mv_ext` R4 verify rows (ADR-044). Q1 §2.1 measured M1 vs R4 as `WithinDecisionEnvelope` (D max 0.093 nat). [INFERENCE: same kernel family and width; the recurrent scan length differs.]
- **Padding.** Every step packs exactly 4 rows (joint width is capped at 4) so the packed width never depends on how many tenants share the step. Padding rows replay row 0's token, carry row 0's core outputs, never touch a cache, and are discarded. The cohort-invariance gate checks the bytes.
- **No decision-parity guarantee.** In the A/B, serving transcripts differ from stock in 2 of 114 same-request groups (`q1_decision_policy.py transcripts`: `DivergedTranscripts`; agent-1 turn-2 and agent-3 turn-2). The four joint runs agree with each other and the four serial runs agree with each other. The forks are not yet classified (near-tie or not).
- **Run-to-run determinism at N4 (#717).** Joint width never changes a row's bytes, but leaving or joining the cohort did. Before #717, a step with fewer than two eligible lanes ran the serial one-row forward, which is not bitwise equal to the padded joint forward. Which steps ran serially depended on when the other agents' requests arrived and finished, so near-tie tokens flipped between runs on identical requests. With the solo route, every ordinary decode step runs the padded joint row whatever the cohort; `HF2Q_QWEN_JOINT_SOLO=0` restores the old partition. Lanes with MTP or history state still alternate between joint M1 rows and serial speculative rounds, so speculation `auto` stays timing-dependent. The evidence that established the defect:
  - T-J1-8 (binary 627d152a, `~/.local/state/hf2q/v0130/j1-512/t8/`), policy off: agent-1 turn-4 token 16 was " to" after about 18 joint steps and " and" after about 14.
  - T-J1-8, speculation auto: in every run the diverging turn-6 agent was the first to arrive. Its early steps can run serially or speculate while the speculating turn-4 lane is not joint-eligible.
  - The replay (`~/.local/state/hf2q/v0130/q38-det-inv/campaign-20261105T214953Z/`, fresh text-only servers, recorded bodies, a companion leaving the cohort after k measured joint steps) reproduces case (a) deterministically. Solo and k ≤ 13 give the " and" transcript; k = 17 and all-joint give the " to" transcript. Repeated arms are byte-identical.
  - Token 16 logprobs: solo " and" −0.797 / " to" −0.804; all-joint " to" −0.790 / " and" −0.808. This is a near-tie, well inside the envelope.
  - With speculation off the replay's turn-6 outputs did not depend on arrival order. With speculation auto, agent-0's output depended on whether it arrived first (2/2 each way).
  - Gates on the fix (616dd750; `docs/research/adr063-qwen-n4-solo-joint-717.md`, "Results"): the padded invariance and parity gates pass. The replay's agent-1 turn-4 is byte-identical across solo, k = 13, k = 17 and all-joint with the solo route on, and splits by k with `HF2Q_QWEN_JOINT_SOLO=0`. Four Q5 four-agent runs with speculation off give `ExactTranscripts`.
- MoE artifacts under `HF2Q_DECODE_MV_EXT=1` stay serial.
- **Dense FFN.** The default shared-weight gate/up route (next section) is part of this Class B route. It is not bitwise equal to the per-row fused kernel, so no bitwise gate applies to it; exact mode refuses it before any cache write.

## Dense FFN weight sharing (padded mode)

**Finding (verified from code, mlx-native 0.15.15).** Before this change the joint graph ran the dense FFN through the serial `build_dense_ffn_layer_gpu_q_into` at `seq = 4`. For Q4_K gate/up that builder prefers `fused_gate_up_silu_q4_K` whenever fusion is on (the default; only `HF2Q_FUSED_GATE_UP_SILU=0|false|off` disables it). That kernel's grid is `(ceil(N/2), M, 1)` and the shader indexes the input row by `tgpig.y`, so every packed row streams the whole gate and up matrices: 4 passes per step at the fixed padded width, padding rows included. Every other product of the step goes through `quantized_matmul_ggml` at `m = 4`. Under the Qwen3.8 serving policy (`HF2Q_DECODE_MVN=0 HF2Q_DECODE_MV_EXT=1`) the planner sends Q4_K and Q6_K at `m = 4` to `mul_mv_ext` with `r1ptg = 4` (grid `(N/r0ptg, 1, 1)`): one weight pass for all four rows. With `mvN` on, Q4_K/Q6_K take the single-tile `mvN` route at `m = 4`, also one pass.

**Change.** In the padded mode the joint graph now calls the builder with `DenseGateUpDispatch::Separate`: gate and up are two packed `quantized_matmul_ggml` products on the same width-4 routes as the attention projections, then `silu_mul`, then the unchanged down product and residual add. Serial one-token decode, prefill, MTP and exact mode keep the fused kernel. `HF2Q_QWEN_JOINT_FFN_SHARED=0` (read once at worker start, logged as `dense_ffn`) restores it for A/B.

**Weight bytes per joint step** (official `Qwen3.8-27B-vanilla.gguf`, GGUF header read with the gguf Python reader; 64 decoder layers = 48 DeltaNet + 16 full attention; the `blk.64` MTP layer and the embedding gather are not in the step):

| Product | GGUF type × layers | Shape [K, N] | Bytes per pass | Kernel at width 4 | Passes before | Passes now |
|---|---|---|---:|---|---:|---:|
| DeltaNet `attn_qkv` | Q6_K × 24, Q4_K × 24 | [5120, 10240] | 1,739,980,800 | `mul_mv_ext` | 1 | 1 |
| DeltaNet `attn_gate` (z) | Q4_K × 48 | [5120, 6144] | 849,346,560 | `mul_mv_ext` | 1 | 1 |
| DeltaNet `ssm_alpha` + `ssm_beta` | Q4_K × 48 each | [5120, 48] | 13,271,040 | `mul_mv_ext` | 1 | 1 |
| DeltaNet `ssm_out` | Q4_K × 48 | [6144, 5120] | 849,346,560 | `mul_mv_ext` | 1 | 1 |
| Attention `attn_q` (fused Q+gate) | Q4_K × 16 | [5120, 12288] | 566,231,040 | `mul_mv_ext` | 1 | 1 |
| Attention `attn_k` | Q4_K × 16 | [5120, 1024] | 47,185,920 | `mul_mv_ext` | 1 | 1 |
| Attention `attn_v` | Q6_K × 8, Q4_K × 8 | [5120, 1024] | 57,999,360 | `mul_mv_ext` | 1 | 1 |
| Attention `attn_output` | Q4_K × 16 | [6144, 5120] | 283,115,520 | `mul_mv_ext` | 1 | 1 |
| FFN `ffn_gate` | Q4_K × 64 | [5120, 17408] | 3,208,642,560 | before: fused per row; now: `mul_mv_ext` | **4** | 1 |
| FFN `ffn_up` | Q4_K × 64 | [5120, 17408] | 3,208,642,560 | before: fused per row; now: `mul_mv_ext` | **4** | 1 |
| FFN `ffn_down` | Q6_K × 32, Q4_K × 32 | [17408, 5120] | 3,943,956,480 | `mul_mv_ext` | 1 | 1 |
| Output head `output` | Q6_K × 1 | [5120, 248320] | 1,042,944,000 | `mul_mv_ext` | 1 | 1 |
| **Total per step** | | | 15,810,662,400 | | **35,062,517,760** | **15,810,662,400** |

Gate and up were 25.67 GB of the 35.06 GB the step's kernels read (73%). The change removes 19.25 GB per step (−54.9%), independent of how many of the 4 packed rows are real tenants. A serial one-token forward reads the same 15.81 GB, so the padded joint step now costs one serial forward's weight stream instead of 2.2 of them.

**Exactness class.** Q1 Class B vs stock (unchanged class for the padded mode): `mul_mv_ext` reduces in a different order from the fused kernel, so the new route is not bitwise equal to the old one. Its rows must still be cohort invariant at the fixed width 4, which the Metal gate and the official-artifact invariance gate check.

**Expected saving** [INFERENCE; nothing here is measured]. Decode is weight-bandwidth bound. The repo's planning figure for M5 Max is about 400–410 GB/s (`docs/research/adr040-n4-decode-profile-plan-2026-05-30.md`, `docs/research/omlx-2026-04-30.md`). The S3 A/B is consistent with it: joint per-request decode of 12.2–12.5 tok/s with 4 lanes is about 81 ms per joint turn, and 35.06 GB / 81 ms ≈ 433 GB/s (the turn also includes MTP catch-ups, so this is a rough upper estimate of the weight time).

| Effective bandwidth | Weight time before | Weight time now | Saved per joint step |
|---|---:|---:|---:|
| 400 GB/s | 87.7 ms | 39.5 ms | 48.1 ms |
| 433 GB/s | 81.0 ms | 36.5 ms | 44.5 ms |
| 546 GB/s | 64.2 ms | 29.0 ms | 35.3 ms |

If joint turns were fully bandwidth bound, they would become up to about 2.2× faster. The makespan effect is smaller: it scales with the share of the four-agent makespan spent in joint steps, which is not attributed yet (prefill, tool time, MTP catch-ups and serial turns are unchanged). Two things can shrink the gain. The GPU's system-level cache may already absorb part of the per-row re-reads (a 100 MB gate+up pair per layer is larger than it, so only partial hits are expected). And `mul_mv_ext` at `r1ptg = 4` does four rows of dequantization arithmetic per weight read, so the new products could become partly compute bound.

**Measured result** (`E/qwen-joint-ffn-ab-v1`, branch `c25d7ef2`, same binary, Q5 supervisor, ABBA × 4: `ffn1` = default, `ffn0` = `HF2Q_QWEN_JOINT_FFN_SHARED=0`; `analysis.json`):

| Metric | `ffn0` (per-row fused) | `ffn1` (shared) |
|---|---:|---:|
| Makespan per run (s) | 96.74, 91.50, 91.22, 90.16 | 90.21, 87.32, 88.32, 86.57 |
| Makespan, median | 91.36 s | 87.82 s |
| Per-request decode, median (n = 112 requests per arm) | 12.19 tok/s | 13.21 tok/s (+8.4%) |
| Decode, token-weighted | 12.15 tok/s | 13.04 tok/s (+7.3%) |

- Makespan is 4.9% shorter with the shared route. The unpaired 95% CI is 0.3–9.6%. Every ABBA block favours it (7.2, 4.8, 3.3 and 4.2%), and the block-paired CI is 2.2–7.6%.
- **The 2.2× projection did not hold.** Decode rose 7–8%, not up to 2.2×, so joint turns are not purely weight-bandwidth bound on the old route. [INFERENCE] Some of the per-row re-reads were already served from cache, `mul_mv_ext` at four rows does more arithmetic per weight read, and the non-weight work of a joint turn (per-row DeltaNet recurrence and SDPA, MTP catch-ups, host scheduling) is a larger share than the bytes model assumed. No stage attribution was retained to separate these.
- **Transcripts.** Comparing the two routes, 2 of 114 same-request transcript groups differ. That is expected for a Class B route change and is not yet classified (near-tie or not); the real-prompt envelope below is the numeric gate.

**Root commands.** `E=/Users/robert/.local/state/hf2q/campaigns/adr063-preflight-20261023`, release binary built from this branch.

A/B, same binary, default vs kill switch, ABBA × 4 (8 runs; case copies follow the `E/qwen-joint-ab-v1` pattern; this produced `E/qwen-joint-ffn-ab-v1`):

```sh
AB=$E/qwen-joint-ffn-ab-v1; mkdir -p "$AB"
python3 - "$AB" <<'PY'
import json, sys
case = json.load(open("scripts/four_agent/q5_cases/qwen38.json"))
for arm, extra in (("ffn1", {}), ("ffn0", {"HF2Q_QWEN_JOINT_FFN_SHARED": "0"})):
    c = json.loads(json.dumps(case))
    c["serve"]["env"].update({"RUST_LOG": "info", **extra})
    json.dump(c, open(f"{sys.argv[1]}/qwen38-{arm}.json", "w"), indent=2)
PY
export HF2Q_Q5_HF2Q_BIN=/abs/release/hf2q HF2Q_Q5_MODEL=/Users/robert/.local/share/hf2q/models/qwen38-stock/Qwen3.8-27B-vanilla.gguf
export HF2Q_Q5_CARGO=/abs/cargo HF2Q_Q5_TOOLCHAIN=/abs/toolchain HF2Q_Q5_SANDBOX_PROOF=/abs/sandbox-proof.json HF2Q_Q5_SANDBOX_PROOF_SHA256=<sha256> HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/qwen38-client-approval.json
i=0; for arm in ffn1 ffn0 ffn0 ffn1 ffn1 ffn0 ffn0 ffn1; do i=$((i+1))
  python3 -B scripts/four_agent/q5_calibration.py "$AB/qwen38-$arm.json" \
    --negative-control-receipt "$NC_RECEIPT" --output "$AB/q38-$i-$arm-$(date -u +%Y%m%dT%H%M%SZ)"
done
```

Every run must log `dense_ffn=shared_weights` (ffn1) or `dense_ffn=serial_builder` (ffn0) in `Qwen joint decode engaged`. Report the geometric-mean makespan ratio with its 95% CI, as for `E/qwen-joint-ab-v1`.

Paired task quality against stock (Q1 §3.5). The reference is stock serving: the same binary with joint decode off (`HF2Q_QWEN_JOINT_DECODE=0`, serial per-slot decode with MTP K3 and history speculation). It is not the `ffn0` kill-switch arm, which is itself a Class B joint route.

```sh
python3 - "$AB" <<'PY'
import json, sys
case = json.load(open("scripts/four_agent/q5_cases/qwen38.json"))
case["serve"]["env"].update({"RUST_LOG": "info", "HF2Q_QWEN_JOINT_DECODE": "0"})
json.dump(case, open(f"{sys.argv[1]}/qwen38-stock.json", "w"), indent=2)
PY
python3 -B scripts/four_agent/quality_campaign.py \
  --subject-case "$AB/qwen38-ffn1.json" \
  --reference-case "$AB/qwen38-stock.json" --reference-kind stock-hf2q \
  --instances 24 --negative-control-receipt "$NC_RECEIPT" \
  --output "$E/quality-qwen38-joint-ffn-$(date -u +%Y%m%dT%H%M%SZ)"   # --dry-run first
```

Run every command from the worktree root with the exports above. In its `Qwen joint decode configuration` line, the stock reference worker must log `selected=false` with the reason `disabled by HF2Q_QWEN_JOINT_DECODE`. The subject must log `dense_ffn=shared_weights`.

## Failure semantics

| When | What happens |
|---|---|
| Refusal before lanes are taken: switch off, policy revoked at the turn check, no joint group (exact mode or `HF2Q_QWEN_JOINT_SOLO=0`: fewer than two eligible lanes; padded mode: only a lone speculating lane), active DeltaNet capture | the turn is serial; nothing fails |
| A lane's prepare error | that lane fails (slot reset, request error), as its serial tick would |
| Refusal inside the joint transaction: admission plan, routing policy changed between the turn check and the forward, duplicate or out-of-range slot | refused before any cache write, but the step returns an error, so every prepared row fails and its slot is reset |
| A submitted failure | fails exactly the step's rows: each gets the serial error path (slot reset, request error); rows outside the step are untouched |
| Unhealthy supervisor or fatal command-buffer error | the worker fail-stops, as in serial decode |

In-transaction refusals are unreachable in normal serving: the same checks run on the same thread just before the forward, and an active capture is excluded at partition time.

## Gates (root-run)

Results for the shared-FFN change (branch `c25d7ef2`) are in `E/qwen-ffn-gates-v1/*.log`, with the source identity in `source.txt`.

**Host tests:** `qwen35_joint_decode::tests`, `joint_decode_routes::tests` (kill-switch parsing, exact mode never takes the shared FFN, and the planner's one-pass route for every admitted type at the Qwen3.8 FFN shapes and `m = 4` under both padded-mode policies). **Passed** (12 and 9 tests). The `engine_qwen35` (53), `qwen35_tool` (7) and `deepseek4` (200) suites also passed.

**Metal tests.**
- `qwen35::forward_gpu::joint_decode::tests` (packed vs per-row, bitwise): every admitted block type at `m = 2..4` through the DeltaNet projection helper and the gather path, and the packed serial-builder dense FFN against per-row FFNs. A failing type must leave the admitted set. **Passed** (2).
- `qwen35::joint_decode_ffn_tests` (shared FFN, padded-mode policy frozen on the registry, `mvN` off and on): each row's bytes are identical across packed orders and a full padding replay, and each row is within 1e-3 (relative to the row's max magnitude) of the serial `m = 1` builder. **Passed** (`ffn-metal.log`).

**Official-artifact gates** (`qwen35::real_artifact_joint_decode_tests`, ignored). Four slots with ragged prompts in two identical caches: serial one-token forwards vs joint steps over full and partial cohorts, a lone row, a row that stops while others continue, and a slot reset and re-prefilled before rejoining. Refused steps must write nothing.

- `qwen36_joint_decode_matches_serial_decode_bitwise` (`HF2Q_QWEN36_GGUF`): logits, hidden, greedy tokens, cursors, parities and all KV/state bytes. **Passed** (`E/qwen-joint-exactness-v1`).
- `qwen38_joint_decode_mvn_matches_serial_decode_bitwise` (`HF2Q_QWEN38_GGUF`, `HF2Q_DECODE_MV_EXT` unset): the same bitwise contract on the exact mvN route. **Passed**, and passed again with the shared-FFN change, including the exact-mode refusal of the shared route (`mvn-bitwise.log`).
- `qwen38_joint_decode_padded_mv_ext_keeps_decision_parity` (`HF2Q_QWEN38_GGUF`, `HF2Q_DECODE_MVN=0 HF2Q_DECODE_MV_EXT=1`): teacher-forced top-1 decisions equal independent sequential forwards at every step, cursors and parities equal, then 16 further serial decisions per slot equal. It runs the FFN route `HF2Q_QWEN_JOINT_FFN_SHARED` selects. **Passed** on the per-row fused FFN and again on the shared FFN (`padded-parity.log`). Under Q1 it is diagnostic only (synthetic prompts, top-1).
- Exact mode refuses a valid cohort on the shared FFN route before any cache write (checked inside the bitwise gates).

**Cohort invariance** (`qwen35::real_artifact_joint_decode_invariance_tests`, ignored; **all three passed** at 0b959107, `E/qwen-joint-invariance-v1/{qwen36-exact,qwen38-mvn,qwen38-padded}.log`, source commit in `source.txt`). For each variant, one cache with four identically prefilled slots advances slot 2 for 4 steps inside a different cohort: alone, `{0,2}`, `{2,3}`, `{1,2,3}`, `{2,3,1}`, and `{0,1,3,2}` with slot 2 packed last. Slot 2's logits, hidden, cursor, parity, KV codes/scales and conv/recurrent bytes must be bitwise equal across all variants. The production padded route is therefore cohort-invariant bitwise; against stock it remains Class B (see "Numeric contract").

- `qwen36_joint_decode_rows_are_cohort_invariant_bitwise` (`HF2Q_QWEN36_GGUF`). **Passed** (`q36-invariance.log`).
- `qwen38_joint_decode_mvn_rows_are_cohort_invariant_bitwise` (`HF2Q_QWEN38_GGUF`, `HF2Q_DECODE_MV_EXT` unset). **Passed** at 0b959107 (`E/qwen-joint-invariance-v1/qwen38-mvn.log`).
- `qwen38_joint_decode_padded_mv_ext_rows_are_cohort_invariant_bitwise` (`HF2Q_QWEN38_GGUF`, `HF2Q_DECODE_MVN=0 HF2Q_DECODE_MV_EXT=1`): both dense FFN routes, shared weights first. **Passed** for both routes (`padded-invariance.log`).

Serving path: the "alone" variant runs `forward_gpu_decode_joint` with one row. Before #717, serving never did this. With fewer than two eligible lanes it ran the serial `decode_tick` (one-row forward, or a K3 round under speculation), so the gate said nothing about a slot moving between serial and joint steps. With the padded-mode solo route, a lone ordinary lane runs exactly this one-row joint forward, so the gate now covers every ordinary serving step. In exact mode the switch is covered by `qwen38_joint_decode_mvn_matches_serial_decode_bitwise`.

**Q1 Class B envelope on real prompts** (Qwen3.8 padded mode; `qwen35::real_artifact_joint_decode_q1_tests`).

Measured 2026-10-31 at c25d7ef2 (`E/q1-qwen38-joint-envelope-20261031T*`). Four real turn-2 agent prompts of 1057 tokens each (including the two forked turns), 32 teacher-forced steps, 128 rows:

| Route vs serial | Classification | Max decision error | p95 | Top-1 agree | Flips |
|---|---|---:|---:|---:|---:|
| joint, shared-weight FFN | `WithinDecisionEnvelope` | 0.179 nat | 0.053 nat | 128/128 | 0 |
| joint, per-row fused FFN | `WithinDecisionEnvelope` | 0.107 nat | 0.037 nat | 128/128 | 0 |

Both routes are inside the 0.25 nat route bound, which closes Q-C2b for the earlier route as well.

**Updated measurement, 2026-11-07 (144 steps).** The same four 1057-token prompts (`E/q1-qwen38-prompts-v1`, sha256 `e77a970b…`), 144 teacher-forced steps, 576 rows. Test binary `9b1b7c1b…` at hf2q `a2773167` (local) with native `071d97f`; evidence in `/Users/robert/.local/state/hf2q/v0130/q38-opparity/q1/` (`RESULT-f1.md`, `decisions/`):

| Route | Against | Classification | Max decision error | p95 | Top-1 agree | Flips |
|---|---|---|---:|---:|---:|---:|
| joint, shared-weight FFN | serial | `RouteSensitive` | 0.2835 nat | 0.1040 nat | 576/576 | 0 |
| joint, per-row fused FFN | serial | `WithinDecisionEnvelope` | 0.1538 nat | 0.0763 nat | 576/576 | 0 |
| joint, shared-weight FFN, column-invariant MMA | serial | `RouteSensitive` | 0.2594 nat | 0.1026 nat | 576/576 | 0 |
| joint, shared-weight FFN, column-invariant MMA | joint, shared-weight FFN (`mul_mv_ext`) | `WithinDecisionEnvelope` | 0.0759 nat | 0.0141 nat | 576/576 | 0 |
| joint, shared-weight FFN, pooled outputs | joint, shared-weight FFN | `ExactEqual` | 0 | 0 | 576/576 | 0 |

The shared-weight FFN route has 3 rows over τ, all at absolute row 1160 (agents 0, 1 and 3). Each keeps its top-1, with margins of 0.95–1.04 nat. The cause is the production route itself, not pooling: the pooled arm is `ExactEqual` to it. Root decision of 2026-11-07 (`/Users/robert/.local/state/hf2q/v0130/q38-opparity/q1/RESULT-f1.md`, "Root decision"): this is recorded as an updated Class B measurement of the production padded route, with no localization required. The 32-step table above stays as the earlier record.

The column-invariant MMA route (`HF2Q_QWEN_JOINT_MMA=1`) has 1 row over τ, at row 1160 (agent-1, which keeps its top-1 with a margin of 1.04 nat).

**Admission.** Root admitted the MMA route (F1) on 2026-11-07. The rule: it is at least as close to serial as the shipped production padded route on p95, max, rows over τ and KL max, and it is `WithinDecisionEnvelope` against that route.

| Statistic | MMA | Production |
|---|---:|---:|
| p95 | 0.1026 | 0.1040 |
| max | 0.259 | 0.283 |
| rows over τ | 1 | 3 |
| KL max | 6.7e-3 | 8.1e-3 |

p50 is equal within 1.3e-4 (0.02508 vs 0.02495). GAP-PROGRAM applies the same rule to MoE families. The combined Qwen3.8 candidate's quality campaign decides. The route needs mlx-native ≥ 0.18.0 (`quantized_matmul_ggml_column_invariant_mma`).

`qwen38_joint_decode_q1_envelope_trace` takes 2–4 real agent prompts (`HF2Q_QWEN_JOINT_Q1_PROMPTS`) and requires the padded mode:
- **Input format.** A JSON array where each entry is either the exact rendered chat prompt as token IDs, or the rendered prompt text tokenized with the serving `tokenizer.json` at `HF2Q_QWEN35_TOKENIZER`.
- **Run.** It prefills each prompt into a serial cache and one cache per joint arm, then decodes `HF2Q_QWEN_JOINT_Q1_STEPS` (default 32) teacher-forced steps. Every cache consumes the serial top-1 at every step. Each joint arm's step options are fixed by the test, not read from the switches.
- **Stores** (`hf2q.adr063.invariance.v2`, keyed by agent, absolute row and step):
  - `$OUT/serial/trace.json`: the serial one-token `forward_gpu_last_logits` (stock M1 target route);
  - `$OUT/joint_shared_ffn/trace.json`: `forward_gpu_decode_joint` over all agents with the shared-weight FFN (production default);
  - `$OUT/joint_serial_ffn/trace.json`: the same with the per-row fused FFN (`HF2Q_QWEN_JOINT_FFN_SHARED=0`).
  - `$OUT/joint_shared_ffn_mma/trace.json`: the production FFN route with the packed layer products on the column-invariant MMA kernel (`HF2Q_QWEN_JOINT_MMA=1`).
  - `$OUT/joint_shared_ffn_pooled/trace.json`: the production route with pooled layer outputs (`HF2Q_QWEN_JOINT_POOLED_OUTPUTS=1`, Class A). The test asserts its logits bitwise equal to `joint_shared_ffn` at every step.

**Prepared input.** `/tmp/adr063-qwen38-q1-prompts.json` holds four token-ID prompts, entry N = agent-N. They are the recorded turn-2 requests of `E/qwen-joint-ffn-ab-v1/q38-1-ffn1-20261031T034127Z/client/agent-{0,1,2,3}/turn-2/request.json`; agent-1 and agent-3 turn-2 are the turns that forked in the S3 A/B.
- **Renderer.** They were rendered outside the repo by `/tmp/adr063-q1-render/render.py`. It mirrors `render_chat_prompt_with_tools_generation_prompt`: the GGUF chat template (sha256 `c3cf9e34…`), `enable_thinking=true`, `preserve_thinking=true`, `add_generation_prompt=true`, `strict` dropped from tools, object tool arguments, and serde-style `tojson`.
- **Tokenizer.** Tokenized with the Qwen3.8 source `tokenizer.json` (sha256 `0997f410…`, identical to the file recorded in the GGUF's conversion receipt), without added special tokens.
- **Check.** Each prompt is 1,057 tokens, equal to the server's `usage.prompt_tokens` for that request. The same renderer reproduces `prompt_tokens` for all 28 recorded requests of that run.
- **Retention.** The rendered text and provenance sit beside the prompts file (`.text.json`, `.provenance.json`). Recorded requests carry per-run ids, so these are that run's turn-2 requests, not byte copies of the S3 A/B's forked requests.

Root commands, the test from this branch and `q1_decision_policy.py` from any checkout containing PR #465:

```sh
Q1IN=$E/q1-qwen38-prompts-v1; mkdir -p "$Q1IN"
cp /tmp/adr063-qwen38-q1-prompts.json /tmp/adr063-qwen38-q1-prompts.text.json \
   /tmp/adr063-qwen38-q1-prompts.provenance.json /tmp/adr063-q1-render/render.py "$Q1IN/"
OUT=$E/q1-qwen38-joint-envelope-$(date -u +%Y%m%dT%H%M%SZ)
HF2Q_DECODE_MVN=0 HF2Q_DECODE_MV_EXT=1 \
HF2Q_QWEN38_GGUF=/Users/robert/.local/share/hf2q/models/qwen38-stock/Qwen3.8-27B-vanilla.gguf \
HF2Q_QWEN_JOINT_Q1_PROMPTS=$Q1IN/adr063-qwen38-q1-prompts.json \
HF2Q_QWEN_JOINT_Q1_STEPS=32 \
HF2Q_QWEN_JOINT_Q1_OUT=$OUT \
  cargo test --release --bin hf2q inference::models::qwen35::real_artifact_joint_decode_q1_tests::qwen38_joint_decode_q1_envelope_trace -- --ignored --exact --nocapture --test-threads=1
python3 -B scripts/four_agent/q1_decision_policy.py envelope "$OUT/serial/trace.json" "$OUT/joint_shared_ffn/trace.json"
python3 -B scripts/four_agent/q1_decision_policy.py envelope "$OUT/serial/trace.json" "$OUT/joint_serial_ffn/trace.json"
```

Token-ID entries need no `HF2Q_QWEN35_TOKENIZER`.

The first verdict gates the shared FFN route; the second is Q-C2b for the per-row route that served the S3 A/B. A `WithinDecisionEnvelope` verdict on real prompts closes the respective gate. A `RouteSensitive` verdict requires localization and blocks any "neutral" claim (policy §3.2). The exception is the 144-step `RouteSensitive` result of the production shared-weight route above, which root waived on 2026-11-07: it is recorded as an updated measurement, with no localization. The two forked A/B turns are classified separately with the policy's fork rule.

**Focused root commands** for this change:

```sh
cargo test --release --bin hf2q joint_decode_routes
cargo test --release --bin hf2q qwen35_joint_decode
cargo test --release --bin hf2q joint_decode_ffn_tests -- --test-threads=1
cargo test --release --bin hf2q forward_gpu::joint_decode::tests -- --test-threads=1
HF2Q_DECODE_MVN=0 HF2Q_DECODE_MV_EXT=1 \
HF2Q_QWEN38_GGUF=/Users/robert/.local/share/hf2q/models/qwen38-stock/Qwen3.8-27B-vanilla.gguf \
  cargo test --release --bin hf2q qwen38_joint_decode_padded_mv_ext_rows_are_cohort_invariant_bitwise -- --ignored --exact --nocapture
HF2Q_DECODE_MVN=0 HF2Q_DECODE_MV_EXT=1 \
HF2Q_QWEN38_GGUF=/Users/robert/.local/share/hf2q/models/qwen38-stock/Qwen3.8-27B-vanilla.gguf \
  cargo test --release --bin hf2q qwen38_joint_decode_padded_mv_ext_keeps_decision_parity -- --ignored --exact --nocapture
HF2Q_QWEN38_GGUF=/Users/robert/.local/share/hf2q/models/qwen38-stock/Qwen3.8-27B-vanilla.gguf \
  cargo test --release --bin hf2q qwen38_joint_decode_mvn_matches_serial_decode_bitwise -- --ignored --exact --nocapture
```

## Measured result

**Qwen3.8 27B, four-agent C262144 coding** (Q5 supervisor, ABBA, 4 runs per arm, same binary, `HF2Q_QWEN_JOINT_DECODE=0` vs default; `E/qwen-joint-ab-v1`; joint arm on the per-row fused FFN, before the shared-weight change):

| Metric | Serial | Joint |
|---|---|---|
| Makespan, median | 116.4 s | 90.1 s |
| Makespan, range | 115.8–124.5 s | 87.4–91.4 s |
| Per-request decode, median | 8.9–9.7 tok/s | 12.2–12.5 tok/s |
| Client semantic TTFT, median | 9.0–9.7 s | 7.0–7.5 s |
| Client semantic TTFT, max | 20–24 s | 10.7–11.2 s |
| Outcome | 4/4 `CalibrationPass` | 4/4 `CalibrationPass` |

- The makespan medians give a 22.6% time reduction (1.29× by medians).
- `analysis-qwen38.json` gives a geometric-mean time ratio of 1.316 (95% CI 1.25–1.38).
- The per-request decode and TTFT medians are independent recomputations from the run logs (`analysis-qwen38.json` has a parsing bug in its decode medians).
- Under Q1 §3.5, frozen prompts on a deterministic engine are one sample per agent: no task-quality loss was observed, but this is not a quality verdict.

**Task quality against the peer** (`E/quality-qwen38-peer-exp0b95-20261030T180957Z`, Q1 paired campaign, 24 instances, binary 0b959107):
- Verdict **Pass**. Joint decode (default on) passed 23/24 and the peer 21/24: one subject-only failure, three peer-only failures, one-sided p = 0.94.
- All 24 subject server logs record `selected=true mode="padded_mv_ext"`.
- The reference is the peer, not stock. "Unchanged per-slot quality against stock" still needs Q-C2b or a paired campaign against `HF2Q_QWEN_JOINT_DECODE=0`.

**Q3 primary stage** (`E/q3-campaign-v1/qwen38-n4/verdict.json`; four agents together, 5 blocks, stopped on precision):

| Arm | Makespan, median |
|---|---|
| Experiment (main 897e39a6, joint decode default on) | 88.3 s |
| Stock v0.1.28 | 113.6 s |
| Peer | 122.2 s |

- The experiment is 22.1% faster than stock (95% CI 20.5–23.7%) and 27.1% faster than the peer (95% CI 26.3–28.0%).
- The verdict file reads `Inconclusive` only because the quality campaign above ran on 0b959107, not on the experiment binary.

Still missing: the joint width distribution and decode scratch at B=4. Only the first engagement was logged: no retained run has the per-turn `Qwen joint decode turn` debug lines, because the family launcher passes `-v` and hf2q ignores `RUST_LOG` under `-v`.

**Qwen3.6 verdict: Pass, default on (2026-11-05).** The 2026-10-31 A/B below was incomplete and ran on the canonical
workload, where every engine fails the Qwen3.6 task. The complete A/B ran on the declared repair-turn workload
(ADR-063 Q4-QWEN36) after the mlx-native 0.15.18 RoPE fix and the #686 tool-call newline fix. Its rules were
pre-registered before any run. Evidence is under `~/.local/state/hf2q/v0130/q4-qwen36/joint-ab/` (`PREREG.md`,
`RESULT.txt`, `PREREG-fork.md`, `RESULT-fork.txt`).

- **Binary.** One release binary, origin/main `0d79b965` on rustc 1.99.1 (sha256 `d200b032…`), GGUF `815a22ca…`. The arms
  differ only in `HF2Q_QWEN_JOINT_DECODE` (unset = serial at `0d79b965`, `1` = joint). Every run's server log shows the mode of its
  arm (`selected=true mode="exact"` for joint).
- **Task quality.** A 24-instance paired repair-turn campaign, joint vs serial:
  - verdict **Pass**: joint 19/24, serial 22/24, 4 joint-only and 1 serial-only failures, one-sided p 0.19;
  - in both arms the lost instances are the same failure mode as the peer's (the repair re-emits the failing first
    file, or one agent leaves the workflow after its repair write).
- **Speed.** The canonical repair-turn task, n4. There is one discarded warmup per arm, then 6 ABBA blocks; all 26 runs
  are `CalibrationPass`.
  - Makespan ratio joint/serial **0.800** (95% CI 0.776–0.824).
  - Joint took 49.7–50.3 s on every run; serial took 58.8–66.5 s.
- **Same-prefix fork check.** The 32 recorded repair-turn requests, with logprobs (the speculation-ineligible route),
  were run four ways: serial one at a time; repeated; four at a time on joint rows (2,262 joint turns, all with ≥ 2
  rows); and four at a time with joint off.
  - All four give identical outputs: 32/32, with every chosen-token logprob equal over 9,189 tokens.
  - The copy-vs-fix preference is identical at all 64 same-prefix forks (median Δ 0.000 nat). The pre-registered
    bound was 0.17 nat.
  - Joint decode adds no numeric bias.
  - The quality lean above is consistent with the one route difference that remains with speculation on: serial turns
    commit MTP K3 verify tokens, joint turns commit M1 tokens ("Phase 1 design", Consequence). That difference was not isolated.

The 2026-10-31 record, kept for history:

- **Forward.** The forward is bitwise exact (gate above).
- **A/B coverage.** The four-agent A/B (`E/qwen-joint-ab-v1/q36-*`) was incomplete: 2 joint and 2 serial runs, on the canonical workload.
- **Joint runs.** Both joint runs were `ClientFailed` with the same failure: agent-0 did not follow the initial six-step workflow, and agent-1 also failed.
- **Serial runs.** One was `CalibrationPass`. In both, agent-0 completed the protocol.
- **Transcripts.** `q1_decision_policy.py transcripts` gives `DivergedTranscripts` (6 of 49 groups), including agent-0 turn-0. Stock itself was not repeat-deterministic here (its two runs differ in two groups); the two joint runs were identical.
- **Speed.** Per-request decode rose from about 27.6–28.2 to 35.9–37.4 tok/s; there was no makespan comparison.

## Not in phase 1

- Joint temporal verify (MTP / history proposals inside the joint step).
- Batched MTP catch-up.
- Packed routed experts.
- A native per-sequence DeltaNet dispatch.
- An N=2 measurement. [INFERENCE] A two-row padded step may lose to two serial K3 rounds on Qwen3.8; one N=2 ABBA point would decide whether MTP-capable slots should join only at ≥ 3 eligible rows.

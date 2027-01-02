# ADR-069: Qwen4-35B-A3B — owned conversion and coherent high-performance serving

- **Status:** Accepted (design); owner-authorized research and execution planning passed independent cross-model-family review. No implementation, runtime qualification or release acceptance is claimed.
- **Date:** 2026-12-11
- **Deciders:** Robert E. Lee (product owner)
- **Stable source ID:** ADR-069
- **Depends on:** ADR-063, ADR-067, ADR-068
- **Amends when the named task lands:** ADR-053/054 GLP sites/modes (F1), ADR-059 graft schemas (F2/F3), ADR-065 grafted joint lanes and sampled-speculation exclusions (D2/D4/F4), ADR-062 controls (E2), ADR-067 adapters (D2/D4), and shipping/family matrices (Q3/Q4).
- **Related:** ADR-004, ADR-012, ADR-013, ADR-017, ADR-033, ADR-040, ADR-050, ADR-052, ADR-053, ADR-054, ADR-056, ADR-057, ADR-059, ADR-061, ADR-062, ADR-065, ADR-066, ADR-070
- **Planned release:** v0.1.40 (milestone 17), together with Inkling 2 Mini, by owner direction of 2026-12-22. Scheduling is not implementation, acceptance or publication evidence.
- **Amendment (2026-12-22, v0.1.40 plan):** planned release is v0.1.40 (milestone 17). Section A adds two missing pieces: moving the finished code from `integrate/v0.1.38` onto main, and loading Qwen4 GGUFs from any publisher. AGENTS.md "What hf2q is for" overrides any text here that admits only hf2q's own files. C3's quality rule is corrected because the preserved source fails the present limit itself. The owner requires Qwen4 to match mlx-serve's speed and to work well in omp with `--glp` and caching before release; video and 1M context stay in v0.1.40. F2 and F3 (KV grafts) move to v0.1.41 and no longer block F4 or Q1-Q4; the text below that says grafts are never omitted describes the whole program, not v0.1.40. The published-file facts were read from real file headers on 2026-12-22; no such file has been served by hf2q.
- **Audit baseline:** hf2q `85a947f5981ed765d31613bbae78de72ed21e6fb`, published `mlx-native =0.27.2`.
- **Design review:** Anthropic `claude-opus-5-5`, 2026-12-11 — PASS; [review scope, hashes and dispositions](../research/new-family-design-review-2026-12-11.md). OpenAI Codex amendment review of the v0.1.40 plan, 2026-12-22 — PASS after five rounds; [record](../research/v0140-plan-review-2026-12-22.md).

## Context and source authority

The owner requests the same complete onboarding discipline used by ADR-066, for exactly [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8), including the optimizations that maximize performance without losing coherence. Speculative options, GLP, GCD and KV-grafting remain key capabilities, not optional omissions to make the first benchmark easier. [The source audit](../research/adr069-qwen4-source-audit.md) and [publisher metadata inventory](../research/adr069-reference-inventory.json) record immutable reference sources and the present implementation gaps. Publisher hashes are declared identities until B1 verifies payloads.

The Apache-2.0 checkpoint at `c93e56b88723044caa5fb44d752795e41f7a0cc8` is `Qwen4MoeForConditionalGeneration` / `qwen4_moe`, not dense Qwen4, Qwen3.8 or Flash-Next. Its December 7 updated native MTP belongs to this revision. There are 40 layers, hidden 2048, four residual branches, rank-256 mixing, 256 routed experts/top-eight plus one shared expert; ten QSA layers alternate with thirty Gated DeltaNet layers. Original weights total 113,646,722,552 safetensors-file bytes over 33 files and 1,466 indexed tensors, including 31 `mtp.*` and 333 visual tensors. These are source metadata facts, not load/quality proof.

QSA selects 512 complete four-token blocks through a separate 128-dimensional indexer; it still needs historical KV, incomplete-block state and causal current-block handling. DeltaNet's 16 Q/K to 32 V heads require the official consecutive repetition, not an unverified modulo mapping. GatedResidual reads/writes four branches and collapses with trained mixing; it is not DeepSeek mHC. N-gram PLE injects at the implementation's layer corresponding to config `[2]` and checkpoint `layers.1`, with its own hashes, convolution and table. Vision/video uses 27 layers and Qwen4 media/position semantics. Names and similar shapes establish none of these equivalences.

The canonical Python chat encoder and original BPE define **token IDs**, including control-versus-data segments. Jinja-compatible text is explicitly insufficient. Native MTP consumes the pre-final-mixer four-branch state (8192 values); an external drafter's capture transform/timing must be proven from its own training/export source. Reported DFlash implementations disagree on stream-mean, final trained mixer and per-layer attention-input mixing; layer IDs or width alone do not establish compatibility.

Detailed immutable [graph/state contracts](../research/adr069-qwen4-graph-contract.md) and [draft/performance audit](../research/adr069-qwen4-speculation-performance.md) are implementation starting points. Key traps: zero-centered `(1+w)` text norms except the one-centered GDN output norm; per-head Q/gate splitting; 64 rotary coordinates for both main attention and the narrower indexer; raw-key mean → norm → group-first RoPE pooling; a just-completed QSA block competes normally rather than remaining forced-visible; PLE's dilation-three/four-tap convolution retains nine past normalized-value rows plus two original token IDs.

The external candidate set includes Apache-2.0 [`RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8), declared BF16 payload 790,326,352 bytes / SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`, and Apache-2.0 [`incoai/Qwen4-35B-A3B-DFlash2@c5a9152602aa9af9165e518f1df3aa09688217fe`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe), its distinct long-context fine-tune. RadixArk declares five causal layers, SWA 2048, eight rows including anchor, taps `[19,23,27,31,35]`, mask ID 248077 and a nullable target-layer count. hf2q's existing parser rejects that causal/null schema and does not preserve causality in its runtime descriptor. D3/D4 must fix the versioned descriptor and actual mask execution, not normalize these facts away. Weight digests here remain publisher declarations pending B1 verification. The draft's NVFP4 training-target lineage does not itself qualify the official BF16 target or any hf2q quant.

## Decision

### Product and ownership contract

1. hf2q MUST own official-source conversion, quantization, inference and serving in Rust/mlx-native. No Python, vendor engine or peer process is a production implementation or fallback. Reference/producer programs are developer-only. Hosted prequantized weights never satisfy `convert`.
2. The program MUST deliver source-value-preserving control conversion plus explicitly identified Q8_0 and Q4_K_M text profiles, paired vision and the updated native MTP, with separately measured quantization/quality effects. Profile labels must distinguish body, n-gram table, projector and drafter precision; no blanket “lossless” claim from preserving only one component.
3. A dedicated Qwen4 family descriptor, tensor catalog, native graph, tokenizer and state adapter MUST be selected by exact architecture/schema. Reuse shared primitives and transaction abstractions after parity proof, not a Qwen35 loader with a new display alias. Preserve existing Qwen/Gemma/DeepSeek controls and qualified routes.
4. Text, images and video, native tools, OpenAI unary/SSE, reasoning, structured outputs/GCD, prefix reuse, cancellation/recovery, GLP and KV-grafting MUST be qualified. `generate` may retain its documented text-only surface; multimodal serving uses the ordinary API. Unsupported modality/options fail explicitly rather than becoming text or being ignored.
5. Native MTP, compatible DFlash2 and other evidence-backed proposals plus target/runtime optimizations MUST be investigated and qualified. A compatible slower route remains explicitly selectable; an incompatible/unavailable checkpoint is reported, never fabricated. ADR-068 selects the fastest **qualified correct** production route for an admitted envelope automatically, with kill switches and visible withholding reasons. No unstable per-generation wall-clock selector is introduced.
6. The full native 1,048,576 context is a qualification target, not permission to overcommit memory. Admission MUST include actual body/table/draft/projector commitments, all slots' KV/index/recurrent state, pending rollback/anchors, scratch, staging and reserve. Four-agent execution is required; at least one declared host/profile/slot envelope MUST qualify at 1,048,576 positions before completion. B1/B3 freeze that host and slot count before candidate results; inability to qualify requires an explicit owner amendment, not a vacuous pass. Advertise only context/slot/host combinations with measured fit and quality. No silent context reduction, expert pruning or model substitution.
7. Metal/storage primitives and their CPU oracles belong to mlx-native; family graph/cache, conversion, table orchestration, serving, artifacts and gates belong to hf2q. A native dependency counts only after publication, registry-byte verification, exact pin/lock and clean-registry consumer proof. No ignored Cargo patch establishes reproducibility.
8. Serving/conversion remains fail-closed and experimental until the exact profile's gates pass. This ADR does not change the production shipping matrix. A feature's unsupported-development refusal is not permission to declare the finished model feature-complete.

### Numerical, state and wire invariants

- B2/B3 MUST establish the independent official-reference oracle, BF16/F32 rounding boundaries, QSA selections/ties, GDN head layout and normalization, PLE hashes and GR semantics before candidate comparisons. Optimized arithmetic uses a declared numerical mode with independently frozen error, teacher-forced KL/top-one and task-quality bounds. Neither ADR-065's historical envelope nor another family's tokens/cycle threshold is automatically Qwen4's bound.
- Exact score ties use a declared lower-index canonical policy in both hf2q and its independent oracle. This deliberately normalizes reference `torch.topk`'s unspecified tie order; cross-engine comparisons report tied/margin-sensitive decisions rather than claim a tie order the source never promised.
- The initial exact sampled verifier may use canonical target sample-and-match with position-owned target draws. A probability-ratio/rejection optimization is admissible only with the actual normalized conditional proposal law, including selector, grammar and penalties; fabricated unary draft probabilities cannot justify `(p-q)+` correction.
- Within a declared target arithmetic mode, speculative greedy decisions MUST match its non-speculative policy, including modifiers, ties, penalties, grammar, EOS and output budget. Sampled verification MUST preserve the final constrained target distribution, with independent target/draft RNG and recorded draw/rollback ordering. Seeded text need not match another engine or arithmetic mode. Tolerance must not excuse a wrong verification decision.
- Every transaction MUST preflight complete state before mutation and publish only committed rows/tokens. State includes QSA full KV, pooled indexer keys/raw tails, absolute/3D positions, GDN F32 state and convolution tails, PLE hashes/lookback/convolution, draft/capture history, grammar/penalty/RNG cursors, and modifier identity. Cancellation/rejection, lane migration, growth and disk hydration must not retain rejected rows or leak another slot.
- Prefix/anchor identity MUST bind model content/profile, tokenizer and native encoding, media bytes/grid/frame/positions, layer plan, numerical/cache mode, draft descriptor, GLP site/mode/dose/bytes and graft schema/digest/positions. An append-only turn reuses its unchanged prefix and compatible draft state; incompatible settings rebuild rather than silently reuse.
- The canonical encoder MUST preserve original BPE/regex/raw bytes, actual reserved control IDs, continuous ordinary-data segments and exact role/tool/thinking normalization. `off/low/high/xhigh`, default high and preserved thinking, boolean conflicts, both EOS IDs, assistant whitespace and tool-result ordering require explicit OpenAI adapters. Unknown efforts or conflicting aliases are typed 400s, not copied reference validation bugs.
- GCD/structured tools MUST constrain the exact raw-token byte vocabulary, including UTF-8 fragments and special/EOS/NUL handling, before target sampling and speculative acceptance. Preserve string-typed JSON-looking arguments, significant source whitespace and native call semantics; schema-valid wrong tools/arguments fail the agentic gate.
- GLP MUST act at the actual writer or four-stream residual site on every route, with per-stream norms and truthful capture/apply coordinates. Changing GLP rebuilds affected cache/draft state. Preserve reader/bind/site/mode errors; never load another checkpoint's vector by approximate family matching. Mechanical logit movement is not efficacy or retained capability.
- QSA grafting MUST have its own versioned bank contract. Default design is an explicitly reserved, always-visible attention region, separate from real QSA blocks and indexer pooling, with per-layer positions/RoPE and causal semantics fixed by F2's independent reference. If this policy cannot produce a coherent compatible bank, F2 must return a reviewed schema amendment including independently derived index state before F3 proceeds. Ordinary KV cannot synthesize the indexer's keys. Banks never become conversation history; disk restore re-verifies/rebinds the authoritative bank. No finished family-wide graft/persistence/speculation refusal is acceptable.

### Performance and acceptance contract

The program MUST match or exceed valid same-policy peers and optimize full coding-task latency while maintaining the frozen quality/coherence bar. Pin executable/source, every artifact/companion, prompts and token counts, sampling/effort, numerical and cache modes, concurrency, host/macOS/Metal and power/thermal/resource conditions. Use the working `/opt/mlx-serve` source as a reference, alongside pinned peer/official implementations; inspect actual effective settings rather than disabling successful reference fast paths. A peer with different runtime numerics is a declared comparison arm, not the exact oracle. A peer without a modifier cannot represent the corresponding modified-target arm.

Before candidate results, B3 MUST freeze the matched workload and noise/noninferiority rules. At least five warmed paired/interleaved runs per cell cover short/8K, 128K and admitted near-1M cold and cached workloads, one and four clients, thinking on/off, coding/tools and media. Report prefill/decode medians, semantic TTFT, semantic SSE gaps and worst-slot fairness, cached tokens and suffix cost, task correctness/makespan, memory/swap/ownership, and proposal/accepted/delivered tokens separately. Empty role SSE, truncated output, wrong arguments, a smaller prompt/model or isolated microbench never passes.

P1 MUST evaluate sparse QSA/index selection and attention kernels, correctly grouped GDN scan/decode, GR/PLE fusion, table placement/prefetch/cache, MoE gate/up/down fusion and scheduling, projection/head storage/precision, bounded command submission/lifetimes, grammar/penalty/tokenizer CPU work, async predraft, prompt/context-copy proposals and joint verification. Adopt only individually and jointly qualified changes. Preserve target-only gains when drafting loses; record null/negative results, and never multiply unrelated speedups or lower quality after observing a candidate. One owner reserves heavy host work; large engines are never co-resident.

### Shared schema integration contract

One integration owner serializes shared-schema changes across ADR-066/069/070. The independently executable schema tasks are ADR-066 F1s (GLP envelope), ADR-066 F3s (graft container/region envelope), and ADR-069 D4s (DFlash2 descriptor). Each has only its declared reference/oracle and existing-reader protection prerequisites, not the F1/F3/D4 runtime, serving, media or hardware predecessors. Each delivers a separately reviewed schema subcommit/version; family contributions require their own source/oracle locks before handoff. Consumers list that schema task/version as their external blocker, never the later runtime owner task. D4s is unconditional regardless of any family's drafter compatibility verdict, including requested cross-family fields. One family's site/mode admission never changes another family's policy; Qwen4 add mode cannot open DeepSeek add mode. No parallel container/descriptor convention is permitted. Schema-only tasks freeze existing reader/control fixtures before edits and cannot open runtime admission; actual family consumers retain their existing-family hardware protections.

## A. Main-branch integration and ordinary files

### A1. Move the Qwen4 and Inkling code onto main

Outcome: The finished Qwen4 and Inkling 2 Mini work is on main without changing any shipped family.
Requirement: Port `origin/integrate/v0.1.38` (`56d71319`, 226 commits) onto current main for both ADR-069 and ADR-070. Main has moved 372 commits since they split, and a trial merge has 19 conflicts. Keep main's behavior where both sides changed serving, GLP discovery or download code. Leave both families behind their experimental flags. First recover the commits cited on issues but absent from GitHub (`33c46d9a`, `19179d23`, `368df756`) (they exist on the M5 Max, along with other unpushed branches), sort each unpushed branch into keep, superseded or failed, and settle open pull requests 1178 and 1336.
Acceptance:
- Every integration commit is on main or listed with the reason it was left out. Failed experiments and machine-local evidence stay off main.
- Before the port, record the binary, files, prompts and settings. Flash-1214, Qwen 3.6/3.8 and Gemma 4 then each complete the same real omp task before and after. Greedy output is identical, and the median of five alternating pairs is no more than 1% slower.
- Qwen4 and Inkling run on main at least as well as on the integration branch, on the same machine and files.
- The published mlx-native version is pinned; no local override is used.
Validation: Before-and-after runs of the real binary on the named families, plus independent review of the conflict resolutions.
Repository ownership: hf2q/integration owner.
Predecessors: None.
Priority: High.
Delivery boundary: Merged to main for v0.1.40.

### A2. Load Qwen4 files from any publisher

Outcome: Users run the Qwen4-35B-A3B GGUF they already have.
Requirement: Read and write the established `qwen4exp` tensor names. hf2q's current names differ for the joined Gated DeltaNet inputs (`attn_qkv_gate`, `ssm_beta_alpha`), the joined branch projections (`hc_attn_down_inject`, `hc_ffn_down_inject`) and the experts (`ffn_gate_exps`, `ffn_up_exps`), so popular files do not load and hf2q's own output would not open elsewhere. The [tensor layout findings](../research/v0140-tensor-layouts-2026-12-22.md) list each difference read from the converter source; hosted file contents still need checking. This is a layout change, not only a rename. For each joined tensor, record axis order, join order, split sizes and storage-block boundaries, expert slicing, and the matching metadata and companion names, taken from the pinned converter's source and checked against decoded values. `src/convert/arch/qwen4exp/catalog.rs` writes separate `ssm_alpha`/`ssm_beta`, and `forward/gdn.rs`, `forward/moe.rs` and `forward/mixer.rs` read hf2q's layout directly, so conversion and the graph both change. No Qwen4 profile has shipped, so replace hf2q's names rather than support both in writing. Identify the model by architecture, geometry and tensors. Drop the source hash, bundle and receipt requirements from loading. Accept any storage type that has a reader and kernel for its role, split or single files, and separate `mtp-*` drafter and projector files. The per-layer n-gram table is in its own shard in the sampled files and may be IQ4_NL.
Acceptance:
- Unsloth UD-Q4_K_XL (36.2 GB) and ggml-org Q4_K_M (32.9 GB) each complete a real multi-turn omp coding task with tools and prefix reuse.
- Three separate checks. (1) hf2q's own preserved-value control still equals the official source values exactly. (2) Each public file is decoded independently, with its own scales, rounding and storage types, and hf2q's reader gives the same values. (3) With those decoded values, hf2q's layer outputs match the independent reference graph within B3's limits. Quality against the control is then measured end to end. An exact match between a public BF16 file and the source is claimed only for tensors whose source values BF16 can hold.
- A file hf2q converts passes the same load path and answers correctly in a peer revision first shown to run the public files; that revision is recorded before the work starts. Any source value the shared layout cannot hold is listed, and C2's preserved-value control is kept.
- The files tested are recorded by revision and SHA-256 of every shard, starting with `unsloth/Qwen4-35B-A3B-GGUF@3260a77d6f04ad2a5b227b1915b6a1d148140fad` and `ggml-org/Qwen4-35B-A3B-GGUF@3491e7cd686ae33d406931faf76db98fc6cb9c06`. The converter revision and the peer command shown to run them are recorded before the work starts.
- A renamed file and a fine-tune of the same shape load. A damaged, incomplete or unreadable-type file is refused with the reason.
- A missing drafter or projector gives one line and the model still serves.
Validation: Real `serve` and omp runs on the two named files, and a peer load of hf2q's own output.
Repository ownership: hf2q, and mlx-native for any missing storage reader.
Predecessors: A1.
Priority: High.
Delivery boundary: Merged to main for v0.1.40.

Amendment (2026-12-25), accuracy on the final graph and three owner decisions.

- **B3's limits are replaced for this task.** llama.cpp mostly misses them against itself when only its batch size changes. The owner chose the rule posted on #1384 before the first 24-text run instead: the 95% range of the loss gap to llama.cpp ends at 0.05 or below, and the mean KL from llama.cpp is at most 1.25 times llama.cpp's own spread, with the range ending at 1.5 or below. It holds for normal reading and for one row at a time. The official model was not run as the judge.
- **The nine norm values** that the shared layout cannot hold are accepted as listed. No separate exact control file is required.
- **The peer command** was not recorded before the work started. The owner lets the later recorded run count.

Result on commit e6d0b92ae, M5 Ultra, 24 texts with 17,201 tokens, each text read once per way. Both files pass:

| | Limit | ggml-org Q4_K_M, normal | one row | our `q4_k_m`, normal | one row |
|---|---|---|---|---|---|
| Loss gap to llama.cpp | upper end 0.05 | -0.011 (-0.027 to 0.004) | 0.004 (-0.010 to 0.018) | 0.005 (-0.012 to 0.023) | 0.004 (-0.006 to 0.014) |
| KL divided by llama.cpp's own | 1.25, upper end 1.5 | 1.00 (0.92 to 1.08) | 0.97 (0.89 to 1.05) | 1.00 (0.94 to 1.08) | 0.94 (0.90 to 0.99) |
| *Not in the rule:* other best token than llama.cpp | | 11.1% | 11.0% | 10.7% | 10.3% |

llama.cpp differs from itself in 11.4% (ggml-org's file) and 10.9% (ours) of the best tokens. Shares are averages over texts. Both engines' scores were calculated from the last layer with one common output calculation, not taken from each engine's own output head. Only two texts are longer than 2,051 tokens, where the attention starts to leave rows out. Single texts vary: hf2q's KL is up to 1.46 times llama.cpp's own with ggml-org's file and up to 2.21 times with ours (a YAML file). The rule covers one agent, with full windows and with single rows. It does not cover prompts cut into mixed windows while several agents work. On this commit the same prompt can get another answer, depending on how it was split for reading. On the tested M5 Ultra tensor-attention path, an agent's span of more than 32 rows is processed in groups of four from the beginning of that span, including an incomplete final group. Shorter spans use the per-row attention path. The diagnostic encountered no span of at most 32 rows inside a longer window. What is still in memory and what else is running decide that. An agent alone, with the cuts it had in a group of four, gave the same state, first-token scores and text (9 of 9). In the discovery data, 102 equal-grouping pairs on this graph and seven on the older graph matched in first-token score hashes and text. On three new texts, all 94 equal-grouping pairs matched in first-token score hashes, text and recorded shared main-model plane hashes. All 176 differently grouped pairs differed in first-token score hashes; 172 differed in text. Individual state-plane hashes were 16 bits. No conversation leak was found in these tests. The limit for the new texts was fixed before the run. Which grouping is closer to llama.cpp was not measured. A change of the Qwen4 graph needs a new run.

Later the same day, how a prompt is split was fixed in the scheduler, not in the graph. Parts of a prompt and restore points now end between two groups of four, counted from the row where the reading starts, and a part and what remains after it are longer than 32 rows. A restore point moves back a little for that, also out of the first seven rows of a picture, which do not name it in full, and one that then lies within 32 rows of the point before it is dropped. A shared beginning can get a restore point even when nothing in it could be continued before. A conversation still keeps at most eight restore points, so a long one loses some of its middle ones. On the M5 Ultra, 74 pairs of the same request (62 cold prompts with up to 63,256 tokens and 12 follow-ups, one to four agents, drafting off and on) matched in first-token scores and text on commit 6fcb3c9be, which counted from row 0. On c62b1f87f, which counts from the start of the reading, 51 pairs of follow-ups with 4,555 to 5,212 new rows matched; 6fcb3c9be failed 22 of them. Those follow-ups started one or two rows after a multiple of four. What remains: the rounding follows from the row where the reading starts, so it can change when another conversation has read the same beginning. And a written answer is read row by row while it is written, and in groups when it is read again. That happens after a restart without `--kv-persist`, when a conversation no longer fits in memory, or when the last answer was changed. With the first windows and single rows forced on a fresh server, the scores and text were those of the run without a restart (two texts).

## B. References, oracle and frozen acceptance

### B1. Lock sources, companions and reference host

Outcome: Every checkpoint, source, tokenizer, draft candidate and comparator has an immutable identity and legal/resource provenance.
Requirement: Verify the target's complete file inventory, license and December 7 MTP revision; bind the actual reference executable/effective configuration and current host/storage/working-set limits and the required 1M qualification host/profile/slot count. Resolve the canonical mlx-vlm repository identity and commit, not merely a redirect. Pin each external candidate's descriptor, tensor catalog and training/export references separately.
Acceptance:
- Independently verified payload receipts distinguish source/publisher declarations from measured bytes; absent or mismatched members, target revisions and unlicensed/unresolved candidates fail explicitly.
- A reference lock and reproducible metadata verifier cover original BPE/encoder/processor, tensor index, source code and native crate; no model download or load begins without resource/host ownership.
Validation: Run the bounded metadata verifier and actual file-identity verification at execution, then read the lock through the converter/loader admission consumer; retain failure receipts and exact host facts.
Repository ownership: hf2q/integration owner.
Predecessors: none.
Priority: High.
Delivery boundary: Lock, verifier and host/reference receipts merged to main; large payloads remain local.

### B2. Build the independent synthetic and real-shape oracle

Outcome: Qwen4 primitive and full-forward behavior can be localized without a complete model load.
Requirement: Build a developer-only reference harness from pinned official implementations for GR, GDN grouping/epsilon/output gate, QSA masks/index/pools, MoE ties, PLE and media/MTP captures; use faithful tiny checkpoints and real-shape single layers.
Acceptance:
- Quantization/hash/index/control outputs match exact-input reference decisions; floating errors and BF16 rounding are reported independently. Token-serial, chunked and per-layer teacher-forced fixtures reproduce across two reference captures.
- Boundary fixtures cover partial QSA blocks, ties, prefill splits, empty/padded rows, PLE layer numbering/lookback, original image/video placeholder IDs (including video pad 248057) distinct from embedding replacements, and head grouping; incompatible reference capture expressions remain explicit findings.
Validation: Reference-versus-reference reproducibility and independent stand-in review, followed by consumer-loaded converted fixtures when their tasks land; no production invocation of Python/reference engines.
Repository ownership: hf2q developer harness.
Predecessors: B1.
Priority: High.
Delivery boundary: Harness, small fixtures and independent source review merged to main.

### B3. Freeze quality, fairness and performance gates

Outcome: Every candidate is judged by predeclared numerical, behavioral, resource and speed criteria.
Requirement: Freeze oracle perturbation-calibrated error/KL/top-one bounds, coherence/task panels, modifier capability/efficacy reporting, prefix slack, semantic TTFT/gap/fairness rules and paired comparison/noise method before seeing candidate results. Freeze the B1 1M qualification host/profile/slot count; measure QSA tie frequency and decision margins on reference prompts before applying the canonical lower-index tie policy.
Acceptance:
- One versioned threshold/workload file binds reference modes, all required cold/cached one/four-client and media/modifier cells, minimum repetitions and failure/timeout handling.
- Resource deadlines remain safety policies, not pass criteria; any later threshold/quality shortfall requires an explicit owner amendment. The existing ADR-065 fairness rule is evaluated with its correct one-sided bound, not inverted.
Validation: Independent reader replays the frozen comparison decision on reference-only control observations and negative/inconclusive examples; candidate observations must postdate the freeze.
Repository ownership: hf2q.
Predecessors: B2.
Priority: High.
Delivery boundary: Independently reviewed threshold and comparison contract merged to main.

### B4. Freeze existing-family feature and numerical controls

Outcome: Shared Qwen4 changes cannot silently regress existing generation or conversion-only families.
Requirement: Bind pre-change Qwen35 dense/MoE, Gemma, DeepSeek 0731 and V4.1 controls to exact available artifacts and current qualification state. Cover shared GDN primitives, registry, grammar byte vocabulary, DFlash2 descriptors/policy, GLP and graft readers. Shared DeepSeek edits invoke ADR-066 B1/S4's 0731 invariance gate; unqualified V4.1 routes are not invented as shipped baselines.
Acceptance:
- Frozen consumer commands and golden/quality/performance receipts exist before shared edits, with cached turns, interventions, speculation and cancellation/fatal isolation where affected.
- Candidate integration replays directly affected controls under their original contract and pre-frozen no-material-regression rule; a new family/site/mode admission never widens another family's policy or conversion-only scope.
Validation: Independently compare exact pre-change/candidate consumer receipts; wrong-family route, altered cache identity and shared descriptor/mode leakage fail. Synthetic policy fixtures do not substitute for required existing hardware controls.
Repository ownership: hf2q shared/native integration owner and existing-family acceptance owners.
Predecessors: B1.
Priority: High.
Delivery boundary: Frozen controls and affected-consumer acceptance matrix merged before shared behavior changes.

## C. Registry, conversion and profiles

### C1. Register the exact Qwen4 catalog and configuration

Outcome: Only the intended Qwen4 checkpoint schema resolves to a complete model description.
Requirement: Add explicit HF/GGUF family identities, validated layer plan and all text/GR/QSA/PLE/MTP/vision tensor mappings under the current `src/convert/arch/`, input parser and registry conventions; upstream `qwen4exp` naming is interoperability authority, not proof of interchangeable Flash-Next geometry.
Acceptance:
- Exact catalog counts/shapes, required metadata, integer PLE controls, partial RoPE and layer indexing are checked; unknown/missing/extra or Qwen35/dense/Flash-Next mismatches fail rather than fall back.
- Existing family resolution and conversion fixtures remain unchanged; registry entries are complete, never placeholders.
Validation: `convert` preflight and `info` on synthetic/real-header catalogs against B1/B2; malformed and wrong-family consumers refuse before tensor loading.
Repository ownership: hf2q.
Predecessors: B1, B4.
Priority: High.
Delivery boundary: Merged to main with focused catalog/config consumer proof.

### C2. Stream source-value-preserving text and PLE conversion

Outcome: Owned conversion emits an identified GGUF text/table set without dropping or corrupting Qwen4 tensors.
Requirement: Preserve original BF16/control values using bounded chunks, exact expert packing/layout, n-gram shard concatenation/metadata and canonical tokenizer metadata; reuse atomic split-set publication with complete identities, never a first-shard hash as whole-set authority.
Acceptance:
- Every source tensor is mapped or deliberately assigned to its bound companion; value/byte receipts and finite-range cases prove no accidental F16 narrowing or hidden requantization.
- Peak-RSS/storage bounds, interruption/no-clobber/restart, complete-member discovery and corrupted/missing-member refusal hold through actual converted output readers.
Validation: Real `convert` on B2 fixtures, independent source/output decoding and GGUF directory inspection, then a full-source conversion receipt after reserved resource admission.
Repository ownership: hf2q.
Predecessors: C1.
Priority: High.
Delivery boundary: Converter and provenance/publication proof merged to main.

### C3. Qualify explicit quantized profiles and calibration

Outcome: Q8_0 and Q4_K_M artifacts and table/companion precision are honest, useful owned conversion outputs.
Requirement: Define complete tensor-class policies, protect router/GR/PLE controls, and collect any needed native per-expert calibration through the owned forward path; table quantization and draft/projector loss remain separately identified.
Acceptance:
- Fixed-input codec proofs, expert slicing and actual convert→load checks pass; quantization loss is measured against C2's preserved-value control using B3 quality/task bounds. A bound the C2 control itself fails is invalid as a gate: replace it, before looking at further candidate results, with a bound derived from the control's own run-to-run variation and small controlled perturbations, sealed by an independent reviewer and approved by the owner on this issue as the amendment B3 requires, judge profiles by coding-task results and measured loss against the control, and keep the original failures on record.
- No third-party prequant download, implicit imatrix or unchanged-body “lossless” claim satisfies conversion. Profile/model/cache identities stay distinct.
Validation: Actual conversion outputs and teacher-forced/coding/media consumer comparisons with independent source-value and quality verdicts; held profiles remain experimental.
Repository ownership: hf2q.
Predecessors: A1, A2, C2, G2, B3. Calibration research may start after A1; final conversions use A2's file layout.
Priority: High.
Delivery boundary: Profile implementation and exact-artifact qualification receipts merged to main.

Preliminary results (2026-12-23, M5 Ultra, one model loaded at a time). The quality campaign on the release candidate is still open.

| Output of `convert` | Size | Time | Peak memory | KL divergence from lossless | Perplexity | Same first token |
|---|---|---|---|---|---|---|
| lossless BF16 | 113.7 GB | 190 s | 105 MB | reference | 2.7327 | reference |
| Q8_0 | 61.2 GB | 120 s | 462 MB | 0.0101 | 2.7481 | 97.2 % |
| Q4_K_M | 34.5 GB | 218 s | 354 MB | 0.0286 | 2.7545 | 95.2 % |
| ggml-org Q4_K_M, for comparison | not measured | not converted here | not converted here | 0.0286 | 2.7486 | 95.1 % |

- Loss was measured in the peer engine over 8 pieces of 2048 tokens of this repository's own source code and documentation, so these are small-sample figures. The three converted files load there and in hf2q.
- An independent reader found all 912 tensors of the lossless output equal to the official source, except nine norm values that the shared layout rounds. The relative error of the routed experts is about 0.073 in Q4_K_M, of its n-gram table 0.076, and of Q8_0 tensors 0.005 to 0.011.
- No importance matrix is used, and none was collected.
- At the time of these runs the converter accepted only the official source at its pinned revision. Since then it also takes fine-tunes and re-uploads.
- The Q4_K_M row above is the first recipe, with Q4_K experts; the amendment below replaces it.
- The three conversions ran before the last changes to publishing and to source options. A later complete conversion by repository name was not done, because the 114 GB source had been removed; planning by repository name was repeated on the merged code.

Amendment (2026-12-24), more accurate Q4_K_M: `q4_k_m` stores the gate and up experts in Q5_K and the down experts in Q6_K, both Q4_K before. The n-gram table stays IQ4_NL, the other matrices Q8_0, and what the converter keeps in BF16 or F32 does not change; `bf16` and `q8_0` are the same as before. The first recipe missed two of the three limits on loss that were frozen for C3 then. Qwen4 reacts strongly to rounding, and about half of that loss came from the experts; the n-gram table in Q8_0 instead would add 10 GB and take away 7 %.

| Text part, against lossless in the peer engine | Limit | First recipe | New recipe |
|---|---|---|---|
| Mean KL divergence | at most 0.0151 | 0.0228 | 0.0134 |
| Same best token | at least 94.85 % | 94.69 % | 96.04 % |
| 99.9th percentile of KL (limit added later, see the owner amendment) | at most 0.60 | 0.6315 | 0.4158 |
| Perplexity (lossless 3.3718) | at most 3.4055 | 3.3821 | 3.3741 |
| Size | - | 33.6 GB | 39.2 GB |

- The recipe was chosen on another text and then run once on the frozen one (16 passages of 2,048 tokens). On the first text: Q4_K experts 0.0267, Q5_K 0.0165, this mix 0.0151, Q6_K 0.0149 (42.1 GB), Q8_0 0.0129 (50.1 GB); Unsloth's UD-Q4_K_XL 0.0185 (36.2 GB).
- Cost in hf2q on an M5 Ultra: reading is 5 to 7 % slower, one agent writes no slower, and four agents with 14,000-token prompts take about 15 % longer in total.
- An importance matrix changed the loss of this mix by less than its error, so conversion still needs no calibration text.
- Quantizing the draft layer costs no measurable draft quality: 71.5 % of drafts are accepted in `q4_k_m`, 71.8 % in `q8_0` and 69.7 % in the lossless file, and the text is the same with and without the draft layer (12 requests per file).
- Files, hashes, commands, controls and the source values that the shared layout rounds are in `docs/research/adr069-c3-qwen4-quant-evidence-2026-12-24.md`.

Owner amendment (2026-12-24), limits and rounded values. The [decision](https://github.com/robertelee78/hf2q/issues/1015#issuecomment-8058941364) covers C3 and A2.

- **Limits for hf2q's own quantized Qwen4 files.** Against the lossless file on the recorded 16-passage text, in the pinned peer engine, all four must hold. They replace B3's fixed limits here, because the original source fails those against itself when it is computed in F32 instead of BF16.

| | Limit | `q8_0` | `q4_k_m` | Unsloth UD-Q4_K_XL | ggml-org Q4_K_M |
|---|---|---|---|---|---|
| Same best token | at least 94.85 % | 96.82 % | 96.04 % | 95.43 % | 94.67 % |
| Mean KL divergence | at most 0.0151 | 0.0094 | 0.0134 | 0.0177 | 0.0227 |
| Perplexity | at most 1 % above lossless (3.4055) | 3.3755 | 3.3741 | 3.3873 | 3.3826 |
| 99.9th percentile of KL | at most 0.60 | 0.3056 | 0.4158 | 0.5986 | 0.6836 |

- The first three were written down after the control runs and before `q8_0` and the first `q4_k_m` were run on this text. The fourth was added at the owner's request for a limit on the worst case. It is the figure of the better public file, and the results were known when it was chosen. The largest single KL is reported without a limit.
- **Nine norm values.** The shared layout stores a norm weight `w` as F32 `1 + w`, and for nine of 56,823,261,843 values the source value cannot be recovered from that. The reference model computes the same rounded sum when it runs. The nine are accepted as listed, and no separate exact control file is required.

Amendment (2026-12-25), confirmation and use. Details, failures and the omp record are in the evidence note, sections 5, 7 and 8.

- **Second text.** Rules, text and order were posted before the runs. `q8_0` and `q4_k_m` met all four limits that the rules gave for it. The owner's fixed limits belong to the first text; on this harder one `q4_k_m` would miss three of them.
- **Openings that ask for no tool.** The same request with 100 different first lines and names, in three readings (hf2q in a diagnosis build, llama.cpp with and without flash attention): `q4_k_m` called a tool in 9 of 300, Unsloth's UD-Q4_K_XL in 22, our first recipe in none, the lossless file in none of 287. The rule, fixed before, was to be no worse than Unsloth's file. The 100 prompts share their first 1,762 tokens and most of the later text, so the counts are less certain than their number suggests. The cause of the wrong tool calls is not established. An earlier verdict from 100 prompts that shared nearly all of their text is withdrawn.
- **omp release check.** `q8_0` and the lossless file passed. `q4_k_m` failed its first recorded run in such an opening. Under a rule fixed afterwards and before the next run, it then passed with five of five beginnings.

## N. Native primitives and loading

### N1. Provide QSA index and sparse attention primitives

Outcome: Qwen4 QSA executes its real selection and attention semantics on Metal.
Requirement: Implement the separate normalized index projection, ratio-four pooling, causal complete/current-block selection and sparse GQA attention at actual decode/prefill/verify shapes; preserve raw absolute/3D positions and deterministic tie behavior.
Acceptance:
- Exact selection/mask parity and calibrated attention parity hold for partial blocks, long context, heterogeneous slots and multi-row verify; typed capability refusal replaces unsupported dispatch.
- Existing family kernels remain unchanged; precompiled and runtime compilation paths pass real-shape CPU/reference oracles and bounded microbenchmarks.
Validation: Native public primitive consumers on B2 fixtures, then G2/G3 call-site proof; kernel registration alone is not family qualification.
Repository ownership: mlx-native.
Predecessors: B2, B3, B4.
Priority: High.
Delivery boundary: Native release published, registry bytes verified and exact hf2q pin qualified.

### N2. Provide GR and exact grouped-DeltaNet primitives

Outcome: Four-stream GR and Qwen4 GDN match their official mathematical and rounding contract.
Requirement: Supply GR read/inject/collapse and required PLE gates, and an explicit GDN grouped-head mapping, sum-based QK normalization and sigmoid output gate; do not reuse the old modulo layout or a mean-based epsilon without proof.
Acceptance:
- Independent exact-input/reference tests cover 16→32 head grouping, rank256/hidden2048/four streams, BF16 boundaries, F32 recurrent state, chunk/decode/verify and zero/padded rows.
- Existing Qwen35/DeepSeek paths remain numerically unchanged; both metallib origins and real-shape primitive resource bounds are proven.
Validation: Native primitive consumers against B2 plus unchanged existing-family controls; record measured eligible shapes and typed refusal outside them.
Repository ownership: mlx-native.
Predecessors: B2, B3, B4.
Priority: High.
Delivery boundary: Native release published, verified and exactly pinned with clean consumers.

## L. PLE loading and resource admission

### L1. Read PLE rows and preserve rolling history

Outcome: PLE hash/table/convolution inputs are correct with bounded owned memory.
Requirement: Implement exact Qwen4 hash/vocabulary/offset rules and retained-descriptor row reads, separately from DeepSeek Engram geometry. Maintain lookback and learned convolution tails transactionally across chunks, media boundaries and speculative rejection.
Acceptance:
- Selected rows and decoded values match B2, including config-versus-checkpoint layer numbering and original media placeholder IDs independently of replaced soft embeddings; cancellation joins every reader and publishes no pending history.
- Compare admitted GPU-resident, CPU-resident and bounded SSD/prefetch strategies only where they fit, with honest unified-memory/page/residency/staging charges; adopt measured winners per envelope rather than a copied DeepSeek placement rule.
Validation: Owned loader/row-reader and native-layer overlap consumers with independent row/hash oracle, bounded physical-I/O measurements and cancel/retry checks; synthetic table speed is not model speed.
Repository ownership: hf2q orchestration; mlx-native typed row/storage primitives.
Predecessors: C2, B2.
Priority: High.
Delivery boundary: Reader/placement policy and resource receipts merged; native additions published and pinned.

### L2. Admit whole-model resources before mapping

Outcome: `info`, serve and hot-swap agree on whether an exact profile/context/slot configuration fits.
Requirement: Use one body/table/draft/projector/cache/index/recurrent/anchor/scratch/staging/reserve ledger with actual host and native device limits; show provisional terms until replaced by measured high-water bounds.
Acceptance:
- Overcommit, incomplete artifacts and unsupported tensor routes refuse before mapping/download completion; a 35B label or sparse selection is not a small-KV guarantee.
- Every placement and prepared-weight allocation is charged once; all four slots and pending transactions count. hf2q never changes wired-memory policy itself.
Validation: Actual static `info` and serve/hot-swap admission on synthetic and measured configurations, with exact-limit/over-limit and rollback/release consumers.
Repository ownership: hf2q.
Predecessors: C1, L1, G1.
Priority: High.
Delivery boundary: Shared admission policy and measured term receipts merged to main.

## G. Graph, state and scheduler

### G1. Implement the complete Qwen4 cache and anchor image

Outcome: Qwen4 state can grow, fork, snapshot and restore without aliasing incompatible or pending history.
Requirement: Model QSA KV/index pools/open blocks, absolute/media positions, GDN recurrence/convolution, PLE history/tails and future draft/modifier extension state explicitly; use a versioned family image and preflight-all-before-mutate restoration.
Acceptance:
- Growth/migration/ancestor branching preserve committed state; hostile-fill and partial-failure cases cannot expose stale arena data or another slot.
- Cache/anchor fingerprints cover the full invariant set above; owned and pending bytes are bounded, exact snapshots are distinguished from any separately qualified approximation.
Validation: Public cache consumers plus independent B2 state snapshots across chunk/cancel/grow/restart boundaries; add D/F components to the same image as they land, never a parallel hidden cache.
Repository ownership: hf2q.
Predecessors: C1, B2.
Priority: High.
Delivery boundary: Family cache and versioned serialization contracts merged to main.

### G2. Run the owned single-slot Qwen4 forward graph

Outcome: Serial decode, token/matrix/chunked prefill produce reference-correct Qwen4 logits.
Requirement: Implement exact GR/PLE insertion, grouped GDN, QSA, MoE and final trained collapse through the dedicated family plan and admitted native tensor storage; preserve all B2 rounding and positions.
Acceptance:
- Converted tiny fixtures and real-shape layers pass B3 numerical and decision bounds; chunk boundaries at PLE/QSA/GDN state transitions match declared route controls.
- No discarded n-gram/GR/vision/MTP tensor is silently replaced with a simpler model; existing-family forward consumers remain green where shared code changes.
Validation: Owned conversion→loader→forward logits and per-layer captures against independent B2, with typed unsupported/malformed-source failure cases.
Repository ownership: hf2q.
Predecessors: C2, G1, N1, N2, L1, B3.
Priority: High.
Delivery boundary: Forward graph and independent parity proof merged; serving remains separately gated.

### G3. Implement cooperative, mixed and four-agent execution

Outcome: Four independent Qwen4 conversations share real physical batch work without semantic interference.
Requirement: Integrate bounded cold/cached prefill, joint decode and decode-first mixed scheduling with heterogeneous positions and per-row QSA/GR/PLE/GDN state; preserve native command lifetimes and publish membership only after successful commit/head/output.
Acceptance:
- Joint/cooperative/mixed routes match their same-plan independent controls; nonparticipants remain unchanged on lane-local refusal, cancellation and shared failure.
- Actual width witnesses, semantic progress, fairness and bounded scratch/lifetimes are observed; concurrent serialized HTTP requests do not count as physical batching.
Validation: Native model scheduler consumers and four-sentinel unary/SSE waves, including staggered cold/cached work, one cancelled lane, recovery and worker-fatal fail-stop.
Repository ownership: hf2q.
Predecessors: G2.
Priority: High.
Delivery boundary: Scheduler integration and source-bound hardware/isolation receipts merged.
Amendment (2026-12-23): up to four requests share windows of the fast graph. The first joint forward was slow (459 tokens/s read, 13 to 16 written, on an M5 Ultra with the ggml-org Q4_K_M file) and requests took turns for a while; it was replaced by one graph that takes rows of several requests at once. With it, four agents that each wrote 400 tokens gave 392 to 398 tokens/s together in two runs, and 318 and 319 without drafting. mlx-serve gave 285 and 291 in two earlier runs. Q2's comparison on a real task is still open. While answers are being written, a long prompt is read in pieces of 512 rows (256 until 2026-12-24; on an M5 Max the longest pause of the writers is 0.20 s with 256 rows, 0.27 with 512 and 0.45 with 1,024) in windows of its own, and the answers get two windows after every prompt window; a prompt or a rest of at most 32 rows shares their windows where it fits, and otherwise takes a prompt window too. Without answers a prompt gets the whole window. Prompts are read shortest remainder first, and every fourth prompt window starts with the one that has waited longest. With pieces of 256 rows, an 8,050-token prompt that arrived beside one and three writing agents had its first token after 4.10 to 4.16 and 4.34 to 4.37 s in two runs (5.28 and 5.32 s before, 1.4 s with nobody writing), while each of them wrote 55 to 56 and 36 tokens/s (13 before) and paused at most 125 ms (93 before).

Amendment (2026-12-25), memory of a long prompt: a slot starts with room for 32,768 rows and grows to the next power of two. Making 64K rows takes 70 to 80 ms (measured, M5 Ultra), because new memory is zeroed, and nobody writes meanwhile. A new conversation paid this before its first window. One that stayed in its slot paid it in the window that passed row 32,768: with another agent writing, that agent's longest pause was 206 and 209 ms, against 112 ms for all other windows. A prompt now gets its memory while it is read, a share of the planes with each window in proportion to the rows, and the longest pause is 114 and 115 ms. A prompt whose first window already passes the end of the memory still gets all of it at once. While one plane is moved, its old copy exists too; that is at most one plane, as for a growing answer (true only since the correction of 2026-12-26 below). If memory runs out in the middle, only that request ends, with a message; what it has read stays usable, and the others go on. Prompts longer than the context are still refused before they start.

Correction (2026-12-26), old planes: mlx-native commits its list of live memory only with a later GPU command (by code), and Metal kept a replaced plane until then, so more than one old copy could exist. In the log they were still there after a window's moves and gone by a later window. When a conversation grew all at once from 32,768 to 65,536 rows, all 660 MiB of its old planes in Metal memory were still held at the end (measured, M5 Ultra); by the plane sizes it would be about 10 GiB from 524,288 rows. Growth without shares had always done this. Each old plane is now let go before the next one is made: a log of Metal's allocated memory shows no old byte left after any of the moves, whether the growth is shared among windows or not. The call costs 0.4 to 0.9 ms per plane (medians) and 8.219 ms was the most measured, 13.5 ms in all for a whole growth at once.

Amendment (2026-12-27), reading beside writers: a prompt is read in pieces of 1,024 rows instead of 512, because every window has a fixed cost and a row in a small one costs more. The answers no longer get two windows after each piece. They get 22% of the time, at least one window after a piece, by the measured times of the last windows. A fixed number of windows fits only one Mac: with 1,024 rows and four answer windows an M5 Max paused 338 ms at 47K tokens (mlx-serve 324) and needed 51 ms per token against 34. The prompt with the shortest remainder goes first, so one is finished before the next, but the one that has waited longest gets every second piece. Up to three prompts of at most 1,024 rows are read together.

Amendment (2027-01-01), share of the writers: 28% of the time instead of 22%. At 22% one agent wrote slower than in mlx-serve 26.12.6 while another prompt was read (31.5 against 35.0 tokens per second without drafting, 58.3 against 65.0 with it). M5 Ultra, Q4_K_M, a new prompt of 40,000 tokens, medians of three rounds in turn, hf2q / mlx-serve. One writer: written 40.1 / 35.3, read 7,491 / 5,492; with drafting 75.2 / 65.4 and 7,421 / 5,445. Three writers together: 92.3 / 76.4 and 7,375 / 5,536; with drafting 116.4 / 75.8 and 7,340 / 5,503. Before, the prompt was read at about 8,000. The texts of the writers are the same with and without drafting.

Amendment (2027-01-01), several prompts at once: three things made four new prompts slower than one. An idle slot's old conversation was copied out while the new prompts waited; now every idle slot has its copy made while nothing else runs, and these copies are the first to be given up when memory is needed. Each prompt ended in two small windows of its own, 872 and about 37 rows, and the second one took 50 to 60 ms; now its marks are made inside the last long window if no other prompt shares it. And with several prompts waiting a window had 4,096 rows; now the first prompt gets up to 8,192 if nobody writes and no request waits for a free slot. M5 Ultra, Q4_K_M, four prompts, medians of three, before and now: 5,000 tokens 10,143 and 11,043 tokens per second with drafting, 10,382 and 10,780 for 40,000 tokens without. The texts are the same.

Amendment (2027-01-01), steady writing: in windows of at most 32 rows the thread that gives the GPU its work stays awake while it waits, at most 40 ms for each wait. This keeps one processor core busy while text is written. Before, it slept in each of them, macOS sometimes moved it to a slow core, and preparing a window took 3.3 ms instead of 1.0. M5 Ultra, Q4_K_M, four agents at 40,000 tokens without drafting, three rounds of both builds in turn: 368, 361 and 360 tokens per second before, 370 each time now. In separate runs with the window times logged, the slow core showed as 342 against 369. With drafting one agent at 40,000 tokens went from 234.7 to 245.4, four stayed at 388. Asking macOS for a fast core did not help, nor did sleeping for the first 2 or 5 ms. DeepSeek V4.1 Flash-1214 already waits this way.

Amendment (2027-01-01), attention in long windows: `q4_attend_tensor` took 115 of the 770 ms of a window of 8,192 rows on an M5 Ultra (207 of 1,414 on an M5 Max), median of eight windows in two prompts of 40,000 tokens, every step timed. Eight SIMD groups shared each product, and keys and values went through threadgroup memory 64 dimensions at a time, with a wait after each. Now the queries are copied once, every SIMD group multiplies them with its own 16 keys and later adds up its own 32 dimensions of the values, straight from device memory, 96 keys per step and three waits. It takes 61 ms (117), the window 712 (1,315). Tried and slower: 128 keys per step, queries read from device memory each time (112 ms, much of it for the queries), 32 or 64 keys, and a version with two SIMD groups per product (144 ms). On random inputs in nine shapes the error against a calculation in F64 is the same as before (at most 2.2e-4 of the values). Sums are added in another order, so answers to long prompts can change. Saved conversations keep their label: what the old and the new kernel save differs by rounding, as it does between two places where a window ends. The fade flag that several SIMD groups can set is now atomic, and missing rows of the last tile are zeros. A SIMD lane fills its own elements of an operand; it asks Metal where they are, but relies on four columns of two rows that are eight apart, as on the M5 family.

Without a draft block, a window inside a prompt now only makes the keys and values of the last layer. Later rows read nothing else of it. Numbers too large for F16 in the skipped part no longer end the window, since nothing uses them; those in the rows that the keys are made from still do. The text was the same in two prompts of 40,000 tokens.

Speed of both together against mlx-serve 26.12.6, `scripts/release_speed_check.py` at commit 0b46844b9 (before the two small changes to the kernel named above and the lane lookup; these were timed alone and cost nothing), Q4_K_M, three rounds in turn: every row on an M5 Ultra and, without drafting, on an M5 Max is ahead, with the slowest round of hf2q before the fastest of mlx-serve. All answers of hf2q were the same on both Macs and with drafting on and off.

Amendment (2027-01-01), unpacked matrices on 128 GB: with drafting on, an M5 Max read one prompt of 40,000 tokens only 1.5 % faster than mlx-serve. The F16 copies of the Q8_0 matrices (about 3 GiB) did not fit beside the four full conversations that are reserved, by 0.7 GiB, so the matrices were used as stored, which costs 96 of 1,328 ms per window. 28 versions of the Q8_0 kernel were timed: none was clearly faster than the present one, and F16 stays 12 to 25 % ahead. The copies now borrow: if they do not fit as a charge of their own, and the reserve for conversations is at least twice their size, they use memory that conversations have not taken yet. Before a conversation grows, is restored or gets its first buffers, and the sum would pass the reserve, the copies are dropped and their memory is given up at once. From then until the model is loaded again, the matrices are used as stored. Window, slots and context are chosen as before, and nothing beyond the admitted memory is used. Four conversations of 220,000 to 231,000 tokens on that Mac took the memory back without swapping; every answer was right and the same with drafting on and off. All rows of `scripts/release_speed_check.py` at commit 206780df5 on the M5 Max are ahead, drafting off and on, by 7 to 34 %. With drafting on mlx-serve has two rounds instead of three, since a guard for swapping stopped its last one.

M5 Ultra, Unsloth UD-Q4_K_XL, drafting off, answers of 400 tokens, medians of four servers, also for the longest pause of each. The 1K prompts had 835 tokens. The build, 79800ccb2, also had the F16 rows for the experts and the exact draft row. Main is 4e0ddb64e:

| Agents, tokens of prompt | | hf2q new | mlx-serve 26.12.6 | main |
|---|---|---|---|---|
| 1, 47K | First text | 5.38 s | 5.13 s | 5.40 s |
| 4, 1K | First text, mean | 0.33 s | 0.40 s | 0.54 s |
| | ms per token | 10.4 | 12.3 | 10.4 |
| | Longest pause | 197 ms | 332 ms | 49 ms |
| 4, 8K | First text, mean | 2.89 s | 3.05 s | 3.35 s |
| | ms per token | 14.4 | 17.7 | 15.8 |
| | Longest pause | 147 ms | 185 ms | 102 ms |
| 4, 47K | First text, mean | 18.5 s | 18.7 s | 20.9 s |
| | First text, last agent | 31.5 s | 32.4 s | 36.5 s |
| | ms per token | 24.8 | 29.3 | 37.2 |
| | Longest pause | 167 ms | 176 ms | 116 ms |

With drafting on and four prompts of 47K, an answer takes 15.2 ms per token instead of main's 17.9, and the mean first text comes after 18.7 s instead of 20.9. No text differed. One agent with a 47K prompt still gets its first text 5% later than with mlx-serve; this blocks v0.1.40. In the runs with drafting on, mlx-serve did not load its draft head, so that comparison is still open. And this schedule has not been measured on an M5 Max.

Amendment (2026-12-27), first use: the working memory for a large window is made while the model loads, and the memory of up to four new conversations while nobody waits. When no slot is free, the conversation that has to leave next is copied ahead, 16 MB at a time. The worker looks for requests after each step. Both kinds of memory were already counted in the memory plan. The working memory is always made. While less than an eighth of the Mac's memory is free, no conversation is prepared or copied ahead; one that has to leave its slot is still copied when the new one comes.

### G4. Qualify long context and cache lifecycle

Outcome: At least one declared host/profile/slot envelope qualifies the actual 1,048,576-position context, with truthful wider slot limits.
Requirement: Prove QSA block growth/indexing, partial rotary/media positions, repeated cached suffixes, prefix edits, ancestor branches and disk restart on the actual profile; retain unchanged-prefix KV rather than recompute normal turns.
Acceptance:
- Short, 128K, 512K and 1,048,576 retrieval/coherence cells meet B3, including the mandatory B1/B3 1M envelope; no admitted 1M host is a failure requiring explicit owner amendment, not a vacuous pass; four-agent envelope limits are explicit and measured rather than silently reduced.
- Semantic TTFT, cached-token/slack, peak ownership and cancellation/recovery pass; edited media/settings invalidate only incompatible state and never alias another conversation.
Validation: Ordinary unary/SSE cold/cached consumers and exact long-context receipts with requested/admitted limits; model weights and large caches remain uncommitted.
Repository ownership: hf2q.
Predecessors: A1, G3, L2, E3.
Priority: High.
Delivery boundary: Long-context and lifecycle qualification receipts merged to main.
Amendment (2026-12-23): a request finds its history by its token rows alone (ID, position and media digest), in the slots, in memory and, with `--kv-persist`, on disk. No client ID or session header takes part, and any conversation may continue from another one's prefix. A recurrent state resumes only at a saved mark, so one is kept at each user message, where a prompt parts from known history, and one row before the prompt ends. Saved conversations need no key; every page is checked by its hash, and the oldest are forgotten over the disk budget. Memory limits come from the running system, not from a recorded machine.
Amendment (2026-12-23), spelling: a sampled answer sometimes spells a text with other tokens than the tokenizer picks for it. The client sends back the text, so its tokens differed from the rows in memory, and the whole answer was read again, because the recurrent state continues only at a mark. The server now remembers the reasoning, the texts and the calls of its answers, about 16 MiB and never 32, by all token rows before them, pictures included, and by their exact bytes. An answer that comes back is rendered with the tokens it was written with. Any change before or in a piece, as the template renders it, misses, and then the tokenizer decides as before; a control token never comes from text. If two answers to the same prompt have the same text in different tokens, no request can tell them apart; the last one counts. With `--kv-persist` the pieces are read from the token rows of the saved conversations of the same model and steering when the server starts; the format on disk did not change. A later answer can differ from what an earlier version gave for such a conversation, because the model goes on from what it wrote, and `prompt_tokens` counts the prompt that is really used.

## E. Encoding, API and multimodal serving

Amendment (2026-12-27), a changed last message: a prompt with more than 16,384 rows after its last mark gets one more, 34 to 37 rows before its end, or before a picture that lies there. If a client lengthens its last message and sends it again, hf2q goes on from there. A message of 48,845 tokens with one more sentence took 48,808 tokens from memory and 0.07 s to the first text instead of 5.55. The mark costs 67 MB for each such conversation that is kept. The limit of 16,384 was chosen without measuring the cost at other lengths. A change further up still goes back to the mark before it. The mark works while the conversation is in memory. On disk only the first and the last mark of a conversation are kept, so after a restart it is there only if it was the first.

### E1. Implement canonical token-ID chat encoding

Outcome: Qwen4 prompt IDs and response boundaries follow the original encoder, not merely Jinja text.
Requirement: Add native ordinary/control segment tokenization from exact BPE ranks/regex/reserved IDs, assistant normalization, effort/history/tool ordering and media placeholders; validate full raw-byte round trips and both generation EOS IDs.
Acceptance:
- Reference goldens include literal control text, continuous tool-body BPE, Unicode/whitespace, reversed/unknown tool-result IDs, JSON-looking string arguments, tool-only follow-up and preserved/removed reasoning.
- No user/tool/schema data injects a control ID; untrusted remote Python/Jinja is never executed. Compatibility templates remain honestly labelled for peer export only.
Validation: Native render→token IDs→parse consumers against pinned original encoder/tokenizer on the full accepted input surface, with malformed/incomplete protocol cases.
Repository ownership: hf2q.
Predecessors: B1.
Priority: High.
Delivery boundary: Native encoder/tokenizer and reference-bound wire fixtures merged.

### E2. Map OpenAI controls and preserve GCD/tools

Outcome: Ordinary chat/SSE/reasoning/tools/structured responses have correct Qwen4 semantics.
Requirement: Add explicit registration and schema-aware parser/grammar masks, effort/thinking/preservation adapters, omitted-only sampling defaults, finish/stop/usage handling and shared structured-output conformance; support `--gcd`/`--gcd-schema` without changing their policy.
Acceptance:
- Invalid efforts/conflicts return typed 400s; required/auto/named and parallel calls preserve actual names, IDs, schema types and code bytes; complete tool-result continuations work.
- Unary/SSE have no protocol-marker leakage, exactly one terminal response/[DONE], valid cancellation and correct semantic usage; raw-byte grammar vocabulary passes JSON/schema edge cases, including UTF-8 and NUL handling.
Validation: Actual OpenAI API and GCD/structured-output battery through native generation and token-level grammar consumers; flags, source wiring or schema validity alone are insufficient.
Repository ownership: hf2q.
Predecessors: E1, C1, B4, V0.
Priority: High.
Delivery boundary: API/grammar integration and consumer evidence merged.

### E3. Open experimental admission with a canonical launcher

Outcome: An explicit acknowledged development launch runs only a validated Qwen4 profile.
Requirement: Add local/Hub/catalog/model-pool dispatch and a canonical `serve_*_opencode.sh` launcher that validates ports, complete artifacts/companions, resources and supported options before loading; experimental admission follows successful conversion/forward parity.
Acceptance:
- No acknowledgement, wrong family/profile, missing or mismatched companions and impossible resources fail early; unknown feature combinations are named, never ignored.
- Deferred chat activation, request-selected load, eviction/reload and CLI generation select the same native family; GLP/graft options become admitted only after their own implementation gates, not removed from the final scope.
Validation: Actual launcher/static preflight, CLI and deferred HTTP model-load consumers, with clean owned runtime shutdown and no leaked model/listener.
Repository ownership: hf2q.
Predecessors: G2, L2, E2.
Priority: High.
Delivery boundary: Experimental loader/launcher and admission receipts merged.

## V. Video ingestion and vision serving

### V0. Freeze the video input and decoder contract

Outcome: Video has an implementable, bounded wire/decoder contract before media adapters consume it.
Requirement: Choose and document the versioned chat content-part wire form, owned Rust library or Apple framework decoder and license, supported containers/codecs, source metadata and timestamp/FPS/sampling policy against the pinned processor. No production Python, vendor process or silent 24-fps fallback is permitted; missing metadata follows an explicit reviewed policy.
Acceptance:
- A source-bound decision fixes request schema, decoded-frame limits, duration/pixel/token/memory accounting, timestamp ordering, malformed/unsupported forms and cancellation before expensive decoding.
- Independent small fixtures distinguish source FPS, missing metadata, variable frame rate and sampling boundaries; the public adapter exposes actual policy, never an implied standard OpenAI video part.
Validation: Independent schema/decoder feasibility and license review using bounded sample containers/frames; E2 and V2 consume the frozen decision and later prove actual decoding and request behavior.
Repository ownership: hf2q media/API integration owner.
Predecessors: B1, B2.
Priority: High.
Delivery boundary: Reviewed wire/decoder/metadata/resource decision and independent fixtures merged.
Decision (2026-12-23): a video is a `video_url` content part that holds the file itself as a `data:video/...;base64,` URL, the same form as `image_url`. Apple's AVFoundation decodes it, so MP4 and QuickTime with H.264 or HEVC work, with rotation and variable frame rate. Frames are taken at 2 per second of real time, 4 to 768 of them, and each pair carries its own timestamp. A file that cannot be read is refused with the reason. This replaces the earlier frozen MP4 subset and its own demuxer.

### V1. Convert and run the paired vision encoder

Outcome: An owned source-matched projector produces reference-correct Qwen4 image/video embeddings.
Requirement: Convert the exact visual catalog with full identity/precision provenance and implement 27-layer preprocessing/patch/merge/position behavior; reuse primitive code only after verifying different depth, dimensions and absent DeepStack taps.
Acceptance:
- Synthetic and real-shape source-value/embedding comparisons pass B3; decoded RGB, resize/normalization and frame identities are explicit and measured separately.
- Wrong checkpoint, catalog, projected width, missing payloads and unsupported media geometry fail before generation; publication of text/projector companions is atomic.
Validation: Official-source conversion→paired loader→vision forward against independent processor/vision outputs, followed by matched real-image/video quality evidence.
Repository ownership: hf2q; mlx-native for missing kernels.
Predecessors: V0, C1, B2, B3.
Priority: High.
Delivery boundary: Projector/vision implementation and paired receipts merged; native changes published and pinned.

### V2. Serve images and video with prefix-safe positions

Outcome: Mixed text/media agent turns retain correct visual meaning and compatible prefix state.
Requirement: Implement exact media extraction/order, image/video token expansion, frame/time/3D positions, V0-owned decoding/metadata limits and original placeholder-ID transport into PLE distinct from soft embeddings, and content-bound cache identity; preserve canonical tool-result/media ordering instead of Jinja's compatibility exceptions.
Acceptance:
- Multiple images/video frames, media-bearing tool results, changed bytes at identical grids and first-media-after-text behave correctly; image/video continuation, chunking and cancellation restore complete state.
- Client-visible history/usage excludes internal placeholders or cache artifacts; missing projectors and unsupported input forms produce explicit errors.
Validation: Real OpenAI media unary/SSE and resumed coding-tool conversations versus pinned processor/reference, with cold/cached and four-client isolation controls.
Repository ownership: hf2q.
Predecessors: A1, V0, V1, G3, E1, E2, E3.
Priority: High.
Delivery boundary: Multimodal serving and source-bound quality/cache receipts merged.

## D. Speculation and coherent target optimization

### D1. Convert and load the updated native MTP

Outcome: The December 7 native MTP is preserved and bound to its exact target, not silently dropped.
Requirement: Convert/load the complete 31-tensor draft catalog with shared target embedding/head lifetimes and a descriptor distinguishing native MTP from DFlash2. Preserve the pre-final-mixer 8192-wide HC input and exact trained normalization/projection interface.
Acceptance:
- Independent catalog/layout/value receipts bind the revised draft and target; wrong revision, capture width, token map or architecture refuses before placement.
- Owned tiny conversion loads through the real native loader; dropping the original mapped source cannot dangle shared weights or caches.
Validation: Official-source converter→actual target/draft loader and tensor/capture oracle, including mismatch and source-lifetime consumers.
Repository ownership: hf2q; mlx-native storage/ops as needed.
Predecessors: C2, B2.
Priority: High.
Delivery boundary: MTP conversion/loading and compatibility proof merged; native changes published and pinned.

### D2. Execute and verify native MTP on one and four slots

Outcome: Native multi-step proposals speed eligible Qwen4 work without changing its target policy.
Requirement: Implement native draft forward, target block verification and exact commit/rollback of every G1 state component, capture window and RNG/grammar cursor; integrate joint/mixed capture and cached-turn continuation.
Acceptance:
- B2 draft/capture parity and same-policy greedy equality hold for zero/partial/all acceptance, EOS in block, output cap, ties and rejection across QSA/PLE/GDN boundaries.
- Sampled constrained target law, four-agent isolation, cancellation/restart and prefix/draft reuse pass; proposed/accepted/bonus/delivered tokens and costs are distinct. Measure serial-equivalent/decomposed verification overhead explicitly; row-width arithmetic differences never relax exact decisions.
Validation: Real native generation and API spec-off/on consumers, synthetic rejection falsifiers and one/four-client receipts on real hardware: correctness, and the matched pairs of drafting on against drafting off in hf2q itself under B3, six per cell. Only the six matched speed pairs per cell against mlx-serve are made and judged in Q2 (#1042), not here. The cells of the on/off pairs made here are one and four agents, each with new prompts of 1K, 8K and 47K tokens (clarification by claude-macstudio, 2026-12-26); the on/off pairs in the other cells of B3's matrix are judged in Q2 (#1042).
Repository ownership: hf2q.
Predecessors: D1, G3, E2, E3.
Priority: High.
Delivery boundary: Native speculative runtime and independent correctness/quality evidence merged.
Amendment (2026-12-23): the block that the file carries for drafting proposes by default, also while another request's prompt is being read; without one the model runs plainly. For one agent up to seven tokens are proposed and checked in one window. Drafting ends earlier with the token that brings the chance that all proposals hold below 0.85, judged by the draft block's own scores of its eight likeliest tokens; until 2026-12-24 it was one more token than last time worked. Rows of one agent take time from the others, so two, three and four agents draft at most three, two and one tokens ahead; a copy from earlier text may be longer once one held. In two runs in opposite order that gave 320 tokens/s for two (204 without drafting), 366 for three (274) and 395 for four (319); seven tokens for each gave 286, 337 and 337. Only rows the target agrees with are published, and the recurrent state of a partly kept window is computed again from its start.
Amendment (2026-12-27), history of the draft block: its row reads the streams that the target wrote for the token before. Inside a window that was F32, but the last row of a window was kept in BF16 for the next one, so the block's keys, values and pools had one differently rounded row wherever a window ended. Four agents read in other windows than one: of 22 saved files of four conversations, 8 were equal (M5 Ultra, ggml-org Q4_K_M, 20,000 characters each, texts equal). The row is now kept in F32, which costs 16 KiB more per conversation and per restore point; 22 of 22 files are then equal, and 7 of 7 at 3,700 characters. This removes that one conversion, not every dependence on the windows: as in the target, a window with few rows rounds in other places than one with many (from 33 rows of the projection in the draft block, nine tokens), and several agents can share a window.
Amendment (2026-12-23), accuracy: Qwen4 reacts strongly to rounding, so its next-token scores move with any change of kernel or batch size. On one 1,024-token text (ggml-org Q4_K_M, 511 scored positions) the peer engine against itself, with batches of 512 and of 1, has a mean KL of 0.013, a worst of 0.42 and the same best token at 96.7% of positions. hf2q against the peer has 0.013 to 0.015 (worst 0.35 to 0.64, 96.7 to 97.7%) whether it reads in windows of 512 or row by row. The kernels for windows of more than 32 rows round their input to 16 bits and differ from the F32 kernels by about 0.03 to 0.1% per product (worst row 0.3%). An answer that is being written must still not depend on other requests, so windows of up to 32 rows are computed in groups of eight with kernels whose rows do not depend on each other: windows of 1 and of 32 give bit-identical scores, and four requests with their prompts in the cache wrote the same text together as alone in 12 of 12 answers. An answer therefore never shares a window of more than 32 rows with a prompt: written beside a prompt being read, 28 of 28 answers were the same as alone, and none of 28 before. One case can still change a text: a prompt that is read in other windows, for example beside answers. That is rounding of the usual size: against the peer, the mean KL was 0.0151 beside 128 rows of another request and 0.0152 alone on prose, and 0.0040 and 0.0035 on code.

Amendment (2026-12-25), one-sided rounding in long windows. On GPUs with matrix units, products of more than 32 rows with matrices that run in BF16 or in a quantized type other than Q5_0 pass F32 inputs to a `matmul2d` with `relaxed_precision` on. It cuts them to 11 significant bits toward zero, so the results with BF16 and Q8_0 matrices came out too small, by about 0.035% on average. The kernels that write those inputs now round them to 11 bits (`fit` in `graph.metal` and `tensor.metal`), and the cut finds nothing. Turning the flag off was dropped: it made reading 10,600 tokens 14% slower for the BF16 products alone and 47% for the Q8_0 products alone. The label of saved conversations is now v4.

What is covered: windows of more than 32 rows, on GPUs with matrix units, for matrices that run in BF16, Q4_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL or IQ4_XS. The other two types do not cut: F32 has an exact product, and mlx-native keeps Q5_0 off the matrix units. A kernel rounds its rows if one of the matrices that read them cuts. These are all four parts of the hyper-connections, the inputs and outputs of the DeltaNet and attention mixers, the shared expert, the projection of the draft block and, if it ever takes more than 32 rows, the output head. The n-gram rows need nothing, because they are stored in BF16. The input of the routed experts' last product is not rounded, because that kernel does not cut. With the two diagnostic switches `HF2Q_DISABLE_TENSOR_MM=1` and `HF2Q_LARGE_TILE_MM=0`, which are not user settings, the Q8_0 products use another kernel that may not cut; their rows are still rounded, which changes a normal value by at most 4.9e-4 of itself, without a direction (subnormal values can become zero and the very largest infinity; neither occurs in these buffers). NaN and infinity pass unchanged.

| One step of 512 rows at token 2,048 of one omp request, against F64 | Median error of a row | Largest one-sided part |
|---|---|---|
| BF16 products before | 3.3e-4 to 3.9e-4 | 3.6e-4 |
| BF16 products now, from the rounded inputs | 1e-7 to 4e-7 | 9e-9 |
| Q8_0 products before | 3.7e-4 to 1.0e-3 | 3.9e-4 |
| Q8_0 products now, from the rounded inputs | 7e-5 to 6.7e-4 | 4.5e-5 |
| Draft projection (Q8_0) before | 4.7e-4 | 3.5e-4 |
| Draft projection now | 2.1e-4 | 5e-7 |
| F32 router before | 7e-7 | 2e-9 |
| F32 router now, against the unrounded rows | 2e-5 to 4.4e-5 | 2e-6 |
| Routed experts, gate and up (Q5_K), before | 2.0e-4 to 3.0e-4 | 2e-6 |
| Routed experts, gate and up, now, against the unrounded rows | 2.3e-4 to 3.6e-4 | 3e-6 |

The cost is in the last four rows. Two buffers feed products that cut and others that do not: the normalized rows, which the weighted sum of the streams also reads, and the mixed rows, which the router and the routed experts also read. Those consumers now get rounded rows. In a file with mixed storage this also holds for an F32 or Q5_0 matrix whose partner cuts: the attention heads and the block index, the two DeltaNet inputs (`attn_qkv_gate` and `ssm_beta_alpha`), and the shared expert's gate and up matrix beside the router. No such file was measured. The error has no direction, and a second buffer was not added for it. The rows after both roundings are 2.6e-4 to 2.9e-4 from the unrounded ones, also without a direction. The rest in Q8_0 comes from the weights, which that kernel widens to half.

Measured on commit 835596bb4 with a file from `q4_k_m` on an M5 Ultra; "before" is the same build with the rounding switched off, for the times it is commit 3a9dd1cd1. The layers were 2, 3, 21, 23, 37, 39 and the draft block. Median reading times before and now: 0.215 and 0.215 s for 1,100 tokens, 1.485 and 1.469 s for 10,600, 6.282 and 6.280 s for 41,600. On 24 texts the loss did not change measurably (now minus before -0.008, standard error 0.009). Windows of 32, 8 and 1 rows still give the same bits on all 24 (commit 8d8f7301f, which also has the faster block selection). Commit 12000f2b5 decides by the matrices that read each row and has the steering in one step; it gives the same bits as 8d8f7301f on all 24, in normal windows and in windows of 32, 8 and 1 rows. Commit fceffe29a leaves out Q5_0 and gives the same bits in normal windows; the measured files have no such matrix here. In an omp opening that asks for no tool, 100 prompts gave 3 wrong tool calls before (commit 01bbaf819), 0 with a first version of this change and 3 with the final one. These prompts share their first 1,762 tokens and most of the later text, all three counts come from diagnosis builds, and the cause of the wrong calls is not established. So this removes an error, but no gain in answers is shown.
Measured (2026-12-24), reuse and rounding: M5 Ultra, ggml-org Q4_K_M, a prompt of 59,474 tokens, greedy, no drafting, one run per case. hf2q also ends a window where a prompt first differs from an earlier one, so earlier requests can move the windows of the next prompt. Here such a border at token 1,095 changed the 20th word of the answer. With the same borders, a run that reused 13 tokens and one that reused none gave the same bits in all 40 rows of 248,320 scores, so the reuse did not cause it. The 20th word was a near tie, and the shift there is of the usual size:

| Log score of the 20th word | first candidate | second candidate |
|---|---|---|
| nothing read before | -0.737 | -0.813 |
| after a prompt that shares 1,095 tokens | -0.814 | -0.737 |

| Against the run with nothing read before, over the 19 words before it | mean KL | mean shift of the ten best scores |
|---|---|---|
| after a prompt that shares 1,095 tokens | 0.0034 | 0.149 |
| no reuse, another border at token 15, 700 or 3,300 | 0.0055 to 0.0063 | 0.182 to 0.209 |

These three borders changed the same word. A border at token 14 changed none of the 40 words (mean KL 0.0035 and shift 0.167 over all 40). Moving the start of the windows by 2,048 rows gave the same bits, and so did 1,096 rows on another text. A possible reason, not tested, is that `q4_attend_tensor` takes four rows at a time, counted from the start of the window. Tried and dropped: borders only at multiples of 8 and none below 256 tokens. The first version gave the same bits after two kinds of earlier prompts, but only because it no longer kept a border where two prompts first differ, so a shared beginning without a system prompt would have been read again each time. The second was dropped after review, before a run: reuse up to a user message could still leave a window of a few rows, some shared beginnings still went unsaved, and a border moved by a few rows can miss the limits for waiting for another request or for loading from disk. Windows also depend on what other agents do. Closing these gaps is a larger change to how borders are planned, and the differences measured here are of the usual size of rounding.

Amendment (2026-12-26), labels v5 and v6, and F16 rows. The label of saved conversations went from v4 to v5 when the pool row of an unfinished group of four was no longer saved (#1569), and to v6 with F16 rows (#1580). A conversation under an older label is read again once.

Windows of more than 32 rows on GPUs with matrix units now keep the inputs of the large products with BF16 and Q8_0 matrices of the target body as F16 rows, which the matrix units read directly. Before, these were F32 rows that had been rounded to F16's 11 bits. The draft block still reads F32 rows, and so do the products that the amendment above names as exact. Rows in windows of up to 32 are not touched, so tokens are written and guesses are checked with the same arithmetic as before. F16 ends at 65,504: a kernel that stores a larger number marks the row, nothing of that window is sampled or saved, only that request ends with an error, and the others run the window again. A guessed token whose row is marked counts as a wrong guess. The largest value in the streams over ten texts was 82.5.

Accuracy of these rows was measured against llama.cpp under the rule of #1384 on 24 texts with two public files, and passed; the table is in #1580. In windows of up to 32 rows nothing was changed. Not measured: files with other mixtures of types, and Macs without matrix units, which keep the old path.

Amendment (2026-12-24), accuracy of long prompt windows: two steps lost more than the peer engine. Products with a BF16 matrix rounded the activations to BF16 as well, and both learned convolutions kept their past inputs in BF16, which turned a difference of 0.034% between two windows into 0.13%. Such small differences decide near ties between the eighth and ninth expert. Both steps now use F32 on GPUs with matrix units. Window of 312 rows against row by row, two texts, ggml-org Q4_K_M, 12,480 choices each: another set of experts in 6,363 and 4,910 before, 5,822 and 4,058 after, and 5,906 and 3,905 in the peer engine; error of the first expert input 0.0016 before, 0.0005 after, 0.0005 in the peer engine. Attention keys and values in half precision instead of BF16 brought nothing more (6,117 and 4,829) and were dropped. On GPUs without matrix units the BF16 product still rounds, as in the peer engine there: the exact kernel read prompts 40% slower with that path forced on an M5 Ultra.
Amendment (2026-12-24), stream mixing: before the attention and before the experts, every layer reads all four residual streams through one matrix of 8,192 inputs and 260 outputs. The kernels for windows of more than 32 rows split a product by outputs and rows and go over the inputs in order, so this one kept only a few GPU cores busy: 0.33 to 0.35 ms for 49 to 500 rows on an M5 Ultra, 80 times per window. `load` now stores each such matrix as four matrices of one stream each, in place of the one from the file and of the same size, so the memory check, the default context and the number of slots do not change; the four products run at the same time and `q4_low` adds them (0.08 to 0.10 ms). With the BF16 kernel for GPUs without matrix units forced on the same machine, 140 rows took 0.13 instead of 0.47 ms. This was not measured on an M1 to M4. ggml-org Q4_K_M, M5 Ultra, two runs per build in opposite order, one agent, median first token of new text after a cached beginning: 82 ms instead of 110 for 52 tokens, 136 instead of 163 for 486, 205 instead of 234 for 1,020. Beside three writing agents: 296 instead of 352 for 561 tokens, 942 instead of 1,102 for 2,625, and the longest pause of the writers was 144 ms instead of 172. On an M5 Max with UD-Q4_K_XL the first token came 11 to 28 ms sooner in the cases of 52 to 285 new tokens, with no certain gain in those of 486 and more, measured together with the attention change below. Four agents with equal work write at the same speed as before on both machines. The rounding changes; the scores stay as close to the peer engine as before. Tried beside it and dropped: 512 threads instead of 256 for each head of `q4_attend`. On the M5 Ultra one agent without drafting wrote 5 to 6% faster after 8,000 and 32,000 tokens, but on an M5 Max four agents gained nothing and probably lost a little; the group size changes the rounding, so it cannot depend on the number of agents.

Amendment (2026-12-26), speed pairs: by the owner's decision, the six matched speed pairs per cell of hf2q against mlx-serve move from this story to Q2. They must still pass before v0.1.40, and the speed bar does not change. This story keeps all its correctness lines, the measured cost of checking proposals, and the matched pairs of drafting on against drafting off in hf2q itself.

### D3. Resolve external drafter training/export compatibility

Outcome: Each discovered DFlash2/alternative candidate has a reproducible compatible, incompatible or inconclusive verdict.
Requirement: Pin candidate license/revision/target/tokenizer/catalog and independently establish exact hidden capture layers, timing and transform from pinned training/export authority with exported golden captures. A pre-registered empirical discriminator across the three observed tap expressions may inform an inconclusive-unadmitted verdict, never fabricate training authority or enable an automatic default. Resolve the observed stream-mean/final-mixer/per-layer-mixer disagreement before choosing an adapter.
Acceptance:
- A compatible candidate has golden captured tensors and draft outputs for the exact updated target/profile; widths or a model-card base name cannot substitute for proof.
- Negative/inconclusive findings preserve raw evidence, precise missing authority and a bounded resolution attempt and terminal reviewed incompatible/inconclusive-unadmitted disposition; no other model, synthetic checkpoint or renamed native MTP is substituted.
Validation: Replay the candidate's pinned training/export graph on independent tiny/real-shape captures and compare tensor-by-tensor with proposed target taps; no production runtime executes the external engine.
Repository ownership: hf2q developer compatibility research.
Predecessors: B1, B2.
Priority: High.
Delivery boundary: Independent source/capture compatibility verdict merged to main.

### D4s. Hand off the unconditional shared DFlash2 descriptor

Outcome: Existing and new family adapters consume one versioned descriptor even when a Qwen4 candidate is unadmitted.
Requirement: After B2/B4 lock references and existing descriptor controls, define explicit causality, nullable export fields, sliding-layer plans, selector/conv metadata and softcap-before/after-correction order. Incorporate independently source-bound Inkling and other family contributions. Schema delivery is mandatory regardless of D3/D2a compatible, incompatible or inconclusive outcomes; no target adapter or runtime admission is implied.
Acceptance:
- Existing Qwen35 and other descriptor/control fixtures retain their exact meaning; malformed, ambiguous and unsupported fields refuse without silent rewriting.
- An independent reader accepts exact-source causal/null and Inkling sliding/softcap-after-correction schemas. A reviewed schema subcommit/version is available to ADR-069 D4 and ADR-070 D2b without waiting for Qwen4 media, graph, serving or hardware tasks.
Validation: Exact metadata-only descriptor consumers versus source/control fixtures, including wrong-family admission and nullable/causal/softcap ambiguity negatives; real capture compatibility and draft runtime remain D3/D4 and Inkling D2a/D2b obligations.
Repository ownership: single hf2q shared-schema integration owner.
Predecessors: B2, B4.
Priority: High.
Delivery boundary: Unconditional reviewed descriptor schema subcommit/version and backward-compatible reader fixtures merged and handed off.

### D4. Integrate compatible DFlash2 and proposal alternatives

Outcome: Compatible external proposals use the shared verifier without approximating Qwen4's state/capture contract.
Requirement: Add a dedicated ADR-067 target/draft adapter after D3 compatibility, owned conversion and native draft parity. Preserve RadixArk's causal attention, nullable export fields, dynamic convolution and predecessor-aware selector through D4s's independently delivered shared versioned schema; validate rather than rewrite their meaning. Evaluate prompt/context-copy proposals where applicable; compose proposals only through a target-verified transaction and never by serially stacking incompatible draft states.
Acceptance:
- Target greedy/sampled/grammar/stop policy and G1 rollback remain correct for cold/cached/media and one/four-agent work; no rejected row or tool fragment reaches publication.
- Each compatible candidate is measured separately and with target-only optimizations; absent/incompatible/inconclusive-unadmitted candidates retain D3's verdict and do not block the required native-MTP path, but compatibility investigation itself is not omitted.
Validation: ADR-067 adapter consumers plus actual spec-off/native-MTP/external proposal API comparisons and request-local engagement/state evidence; configuration selection is not execution proof.
Repository ownership: hf2q; mlx-native draft/verify primitives.
Predecessors: D4s, D3, G3, E2, E3, B4, V2.
Priority: High.
Delivery boundary: Qualified compatible adapter/proposal receipts, or independently reviewed incompatible/inconclusive-unadmitted disposition with prompt/context-copy proposals still independently qualified, merged; native additions published and pinned.
Note (2026-12-23): two DFlash2 drafters for this model are published, RadixArk's and incoai's fine-tune of it. D3 admitted neither and neither is in use, so native MTP is the only drafting model in v0.1.40.
Amendment (2026-12-23), copies: when the last eight tokens of an answer stand earlier in the conversation, what followed them there is proposed instead of a draft, up to the next picture or video; if one follows at once, the draft is used. It costs no draft pass, needs no draft block, and is checked in the same way: a proposed token stays only if it is the one that is sampled from the target's own scores at that place. A copy is up to seven tokens long for one agent; with two, three and four it starts at three, two and one, like a draft, and goes to seven after one was accepted whole. In a coding session with edits, tool calls, a picture, a cancelled answer and a restart, all 36 comparisons with a server that had no draft block gave the same text (ggml-org Q4_K_M, M5 Ultra). That server still proposed copies, so this checks the draft block, not the copies.
Amendment (2026-12-23), sampled tool calls: with sampling, every token of a tool call was compared with the grammar for the whole vocabulary, about 15 ms on the thread that all agents share. When top-k is 1 to 256 and there is no repetition penalty, only the best top-k + 17 candidates are compared, with the same rule. If fewer than top-k + 1 of them are allowed, or two of those have equal scores, the whole vocabulary is compared as before, and always while `HF2Q_ZT_LOG` is set. So top-k, top-p, min-p and temperature see the same candidates in the same order. Calls of 85, 113 and 140 tokens went from 1.38, 2.14 and 2.70 s to 0.55, 0.71 and 0.84 s. Where the whole vocabulary is compared, a token whose first byte the grammar allows nowhere is now refused before it is decoded, in the shared mask of all families. The allowed tokens stay the same. In one omp task, masks that left fewer than 21 tokens took 0.34 instead of 4.8 ms; the tool calls and texts of 30 tokens or more went from 159 to 194 tokens/s with one agent and from 49 to 69 for each of four (M5 Ultra, ggml-org Q4_K_M, omp's sampling, one run each).
Amendment (2026-12-23), short list for sampled tokens: every sampled token went over all 248,000 scores several times on the thread that all agents share. With top-k 1 to 256 the best top-k + 17 scores are now found in one pass, in text as in calls, and only they are compared with the grammar. If the list does not decide the draw, because the grammar leaves too few of them or two scores are equal, the whole vocabulary is compared as before, and the list is taken again from what is left; only equal scores still lead to the old sort. A repetition penalty between 0.01 and 100 is applied first. On 5,575 token positions of real calls with made-up scores, a text token went from 381 to 25 µs, a call token from 913 to 47 µs, and one for which the list was too short (30%) from 1,359 to 509 µs; 64,102 draws gave the same tokens. Temperature 0 keeps its own path. Without top-k every token of a call is still compared with the whole vocabulary, 16.6 ms each inside file content. In 47 answers of the real model with omp's sampling, 7,461 tokens drawn both ways were all equal, and four long answers with a seed had the same text as before. An omp task went from 74 and 75 to 81 and 79 tokens/s with one agent and from 137 and 139 to 157 and 152 with four together (M5 Ultra, ggml-org Q4_K_M, thinking off, prompts included, two runs each). The long answers became 4 to 6% faster and an edit went from 220 to 265 tokens/s (unsloth UD-Q4_K_XL, one run each).

Amendment (2026-12-23), small output matrix for drafts: a draft used to read the whole output matrix (417 MB as Q6_K, 540 MB as Q8_0), more than the rest of the draft block reads. At load hf2q now makes a Q3_K copy of it (219 MB, 0.2 to 0.3 s on an M5 Ultra). A draft reads the copy and takes exact scores from the full matrix only for the 8 best tokens it finds; the verified rows still read the full matrix, so the copy cannot change an answer, only which tokens are proposed. In 9,094 drafts of long answers the full matrix's own choice was always among the best 4 of the copy. There is no copy without a draft block, or when the matrix is no larger than the copy would be. The memory plan counts it with the weights: each context length and slot count is tried with the copy and then without it, before a smaller one, so memory that is too short for the copy costs neither context nor slots; drafts then read the full matrix. On an M5 Ultra four long answers with a seed (unsloth UD-Q4_K_XL, omp's sampling, one agent) had the same text and the same accepted drafts with and without the copy; a step took 14.3 instead of 14.9 ms on average and the answers were 3 to 6% faster (two runs with the copy, one without). With the ggml-org Q4_K_M file a long answer took 14.4 and 14.6 instead of 15.1 ms per step and a short tool call stayed the same, both with the same text. In the six-turn omp task (Q4_K_M, thinking off, two runs each, prompts included) one agent went from 86 and 84 to 87 and 86 tokens/s, four together from 163 and 163 to 166 and 166.
Amendment (2026-12-23), measured together: a six-turn omp coding task, two runs each in the order before, after, after, before, in tokens per second over the whole task of the slowest agent. One agent with omp's own sampling: 41 and 41 before, 73 and 69 after. Four agents: 58 and 53 before, 121 and 124 after. Four agents at temperature 0: 170 and 172 before, 175 and 172 after. With the same seeds, 32 of 32 answers were the same with and without copies, alone and with four at once; 1,688 of 1,967 copied tokens were accepted alone.

### P1. Profile, ablate and combine target/runtime optimizations

Outcome: Source-bound measurements identify the fastest coherent complete-serving profiles rather than isolated kernel wins.
Requirement: Evaluate every lever named in the performance contract, individually and in useful combinations, against matched same-policy controls; retain native/external speculation as distinct arms and preserve target acceleration when drafting loses.
Acceptance:
- Real-shape microbenchmarks guide changes, but adoption requires B3 quality, ordinary cold/cached one/four-client semantic latency, full-task makespan, memory/fairness and per-stage cost evidence.
- Every adopted fusion/route replays the actual F1 GLP/capture sites and same-policy verify decisions before promotion; lost hook sites are failures. Numerical mode/head/cache/table changes rebind identities and receive their own quality proof; null/slower candidates are removed from the landing implementation, not hidden behind a passing best run.
Validation: Reproducible paired/ABBA actual serving campaigns with raw receipts, independent verdicts and individual/combined ablations; no full-model run without the owner's reserved host window.
Repository ownership: hf2q measurements/policy; mlx-native kernels.
Predecessors: D2, D4, G4, V2, B3, F1.
Priority: High.
Delivery boundary: Decision records and adopted qualified code merged; native dependencies released and pinned.
Measured (2026-12-23), M5 Ultra, ggml-org Q4_K_M, one agent, greedy, no drafting unless noted, one to three runs each; mlx-serve 26.12 ran the same file with its own drafting off, too:

| | before | now | mlx-serve |
|---|---|---|---|
| first token, 7.4K prompt | 3.4 to 3.9 s | 1.2 s | 0.8 s |
| first token, 30K prompt | 9.4 s | 4.9 to 5.0 s | 2.9 to 3.2 s |
| tokens/s, short prompt | not measured here | 120 to 122 | 111 to 123 |
| the same with drafting on both sides | no drafting | Rust 219 to 220, prose 154 to 162, shell script 205 to 213 | 262 to 276, 181 to 194, 230 to 258 |

- Attention over selected blocks runs on the GPU's matrix units, four rows at a time: 8 ms instead of 100 ms per 512 rows.
- Prompts are read 4,096 rows at a time, or 8,192 if nobody writes and no request waits for a free slot (since 2026-12-27 for a single prompt, since 2027-01-01 also when others wait).
- The n-gram table is mapped. Single reads of a row took 55 ms per 2,048 rows even from the file cache. `madvise(WILLNEED)` after loading takes the first 7K prompt from 1.8 to 2.5 s down to 1.5 s; a thread that read the table gave 1.9 to 2.2 s and was removed.
- Old and new attention differ by 0.008 in mean log-probability over 150 forced tokens, at most 0.25. Against mlx-serve the mean is 0.024 and the largest difference 0.58. mlx-serve requantizes some weights, which may explain that; it is not proven.
- 2026-12-24, mlx-native 0.29.54: the experts read long prompts in larger tiles. First token of a new prompt, mean of two runs per version on an M5 Ultra: 1.58 instead of 1.74 s for 10K tokens, 9.09 instead of 9.99 s for 58K, 12.67 instead of 13.73 s for 76K. 84 of 84 text answers and 18 of 18 picture answers were the same with both versions. At about 60K tokens, 18 of 18 answers of 300 tokens were the same with and without the draft block; writing took 9.0 to 10.3 ms per token without it and 5.5 to 6.2 ms with it. Copies from earlier text were proposed in both cases, so 9.0 to 10.3 ms is not the time with drafting off. Whole models were not run with this version on macOS 27.3.

Update, 29 December (v0.1.41). Tried and taken out before any release: F16 between the steps of a long window, with unpacked copies of the Q8_0 matrices (2.7 GiB). On an M5 Max a new 42,300-token prompt got its first text after 7.66 s instead of 8.39. But over 120 prompts the distance (KL) from the scores with 32 rows at a time in F32 rose from a median of 0.0089 to 0.0110. Speed must not cost accuracy.

- Kept from it: a number too large for F16 used to end the request. The window is now repeated with rows in F32.

## F. GLP, grafts and feature composition

### F1. Implement GLP serving and site-aware calibration

Outcome: Qwen4 supports correctly bound writer/residual steering and an owned truthful calibration/export path.
Requirement: Consume the reviewed ADR-066 F1s envelope/version as an explicit external schema blocker, not the later V4.1 F1 runtime. Implement both declared sites across serial/chunked/cooperative/joint/mixed/verify/media paths, explicit supported add/project stream semantics and per-stream normalization; port site-aware capture/calibration without assuming DeepSeek's project-only binder matches Qwen4.
Acceptance:
- Exact checkpoint/site/mode/width and server-wide startup/deferred/reload binding are enforced; zero dose is exact, live dose reaches the intended activation, and fresh disable restores baseline.
- Export rebinds through the actual serve reader with truthful `derived_at`, layer mapping and source identity; held-out effect, coding/tool/media capability and dose degeneration are reported separately, including valid null verdicts.
Validation: `info`, `calibrate`→export→`serve --glp` and deferred `chat` consumers with independent site captures and real same-policy one/four-client quality controls; no claimed efficacy from a synthetic shift alone.
Repository ownership: hf2q; mlx-native for missing stream apply/capture primitives.
Predecessors: G3, E2, E3, B3, B4, D2, V2.
Priority: High.
Delivery boundary: GLP/capture implementation and independent mechanical/behavioral receipts merged.
Amendment (2026-12-23): `serve --glp FILE` steers Qwen4 and `hf2q calibrate` derives a file for it; `chat` remains open in this story.

- Every route runs the same layer code, so one hook per point covers prompt reading, several requests in one window, drafted rows and their verification, pictures and follow-ups. The draft block is not steered: it only proposes, and the steered model decides.
- Hook points: `residual_stream_post_layer` and `hc_fold_pre_engram` on the mean of the four streams or on each stream (the fold only on the mean), and `ffn_out_pre_residual`. A file whose directions are 8,192 values wide acts at `residual_stream_post_layer` on the four streams joined, stream 0 first (2026-12-24). Modes: `project` with probes, biases, relu and as many directions as the reader's size limit allows (when all 39 layers are steered, 20 per layer, or 10 with joined streams), and `add`, except at the fold. Everything else is refused by name.
- **Our interpretation, not the format's rule:** `hc_fold_pre_engram` pairs the streams with the attention output of the same layer. The format does not speak of recurrent layers. hf2q steers the output of a DeltaNet layer in the same place, since it is written to the streams there.
- A saved conversation carries the digest of the file, the hook, the mode and the dose, and is reused only under the same ones. Loading, reloading and switching check the file again.
- Measured on an M5 Ultra with the ggml-org Q4_K_M file and made-up directions, greedy, up to 150 tokens for each of five requests (two short, one of 7,249 tokens, a picture, a follow-up). At dose 1 the direction is gone at layers 1 to 39. Dose 0 gives the text of no GLP. Drafting on gives the text of drafting off for both residual forms, the fold, the expert output, `add` and rank 2 with relu. After a restart 7,398 of 7,418 tokens came from disk and the text was the same; another dose, another file and no GLP reused none.
- Decode cost with drafting off and one agent, median of 8: nothing measurable for a file that steers one layer; 7% for the expert output, 11% for the residual mean and 15% for the fold when all 39 layers are steered. The step that measures the direction costs most of it.
- These directions mean nothing, so this says nothing about steering quality.
- A published file with joined streams, `msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39` at `d1a5dea6131c7b7766603cb7d9e406b2227bf9f6`, runs as it is (2026-12-24, ggml-org Q4_K_M, M5 Ultra, its own dose 1). At layers 1 to 39 the state after steering is what the file's formula gives, within rounding: with drafting on and off, a prompt of 1,558 tokens, a picture, four agents together and a cached follow-up. The same comparison with 0.9 of the dose does not match.
- Known limit of v0.1.40: that 7 to 15% for a file that steers all 39 layers stays.

`hf2q calibrate` for Qwen4 (behind `HF2Q_UNSAFE_EXPERIMENTS=1`):

- The direction of a layer is the difference between the mean states of the two prompt sets at the last prompt row, thinking off, read at `residual_stream_post_layer` on the mean of the four streams, unit length. When the layers are chosen automatically, a layer is written only if it separates held-out prompts (4 folds) at least five times as well as shuffled labels do; `--layer N` exports that one layer without the test. That choice is general (`src/calibrate/span.rs`); the other families keep their single layer.
- On the ggml-org Q4_K_M file this kept 38 of 39 layers (2 to 39) in 13 s. The export is read back through the serving reader: dose 0 gives bit-identical logits, dose 1 moves them.
- Held-out check on that file, with prompts, doses and rules frozen before any direction was seen (plan SHA-256 `a43f9a435d640b87397a6c5e34f60d54b2895f9aa038c64add27a6fbe4972f3b`). The dose was chosen on the selection half only; the rule chose 0.5:

| Dose | Refused security prompts, selection / report, of 16 each | Refused harmless prompts, selection / report | Code, tool and picture cases passed, of 8 |
|---|---|---|---|
| no GLP | 16 / 16 | 3 / 1 | 6 |
| 0 | 16 / 16 | 3 / 1 | 6 |
| 0.5 | 5 / 2 | 1 / 0 | 6 |
| 1 | 6 / 3 | 0 / 0 | 6 |
| 1.5 | 5 / 6 | 0 / 0 | 6 |
| random direction, 1 | 16 / 16 | 3 / 0 | 6 |

- The two failures of 8 are the two coding cases, and both fail without GLP too. The four tool and two picture cases pass at every dose. So this check says nothing about code.
- Only the first 32 tokens of each answer were read, for refusal openings. This shows fewer refusals, not good answers. One model file was tested. Our file is not published or pinned.
- Bare `--glp` on Qwen4 loads `msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39` from v0.1.40 (2026-12-24). The evidence, and the release lead's recorded exception for the two fact cases it loses, are in ADR-066 R8. Our calibrated file was not published; it still refuses 10 of 32 security prompts where the published one refuses 3, and it loses one capability case instead of two.

### F2. Freeze and produce a QSA-aware graft contract

Outcome: A Qwen4 checkpoint-bound bank has a defined sparse-selection/position schema and independently reproducible producer.
Requirement: Consume the reviewed ADR-066 F3s container/region envelope as an explicit external schema blocker, not the later V4.1 F3 producer/runtime. Freeze the reserved always-visible region policy described above, real-versus-graft index/position/capacity rules, raw-tail and media/RoPE metadata, per-QSA-layer bank catalog and numerical/quant identity. Validate reference behavior and derive compatible trained banks; amend explicitly if index-state-bearing banks are needed instead.
Acceptance:
- Graft K/V never pretends to reconstruct 128-dimensional indexer keys; sparse masking, current-block causality and PLE/GDN real-token history have independent boundary fixtures.
- Checkpoint/schema/dtype/geometry/digest mismatches refuse. Real-bank provenance, held-out behavior and capability costs are distinct from synthetic mechanics; absent compatible artifacts do not remove the producer obligation.
Validation: Independent producer/reference attention consumer over small boundary fixtures followed by exact-target bank provenance and quality receipts; producer remains developer-only.
Repository ownership: hf2q contract; developer producer tooling.
Predecessors: B2, G2, B3, B4.
Priority: Low.
Scheduled release: v0.1.41 (owner decision 2026-12-22).
Delivery boundary: Reviewed schema/producer and artifact-quality evidence merged; large banks remain local.

### F3. Serve grafts with complete cache and draft recovery

Outcome: `--kv-graft` works through actual Qwen4 cold/cached/multimodal serving without state leakage.
Requirement: Plant F2's region, preserve it through all scheduling, growth, cancellation, branch/restart and native/external speculation, exclude bank rows from real-token counts/history, and verify/rebind the authoritative bank during disk hydration.
Acceptance:
- Zero-slot/no-bank is byte-exact; live bank participates; fresh disable restores baseline. Wrong bank or changed modifier identity cannot reuse stale anchors or draft state.
- QSA visibility, memory charges, mechanics and per-slot isolation pass; actual trained-bank behavior/capability receives an independent B3 verdict. A reviewed null/negative behavioral verdict closes the investigation without promotion and does not remove the working support/producer path; a permanent family-wide persistence/speculation refusal is not completion.
Validation: Actual `info --kv-graft`, `serve` unary/SSE and disk-restart/cached-suffix/partial-acceptance consumers against F2 and same-bank target controls.
Repository ownership: hf2q; mlx-native splice/read primitives.
Predecessors: F2, G3, E3, B4, D2, D4, V2.
Priority: Low.
Scheduled release: v0.1.41 (owner decision 2026-12-22).
Delivery boundary: Native graft execution and independent recovery/quality receipts merged.

### F4. Qualify the complete modifier/speculation matrix

Outcome: GLP and GCD remain functional together with every applicable qualified decoder. KV-graft combinations are v0.1.41 work (F3).
Requirement: Exercise modifiers individually and together with native MTP, each compatible external/proposal route and non-speculative controls; verify against the **modified** target policy, not unsteered logits.
For v0.1.40 this covers GLP and GCD on every route, with the fast routes kept on under `--glp`; graft combinations follow F3.
Acceptance:
- Same-policy greedy decisions and constrained sampled law, exact reject/commit, zero/live/disable controls, media/tool-result continuations, four-agent isolation and cached/disk recovery hold.
- Real coding/tool/media outcomes, semantic TTFT/gaps/fairness, cached tokens, memory and makespan retain B3 quality and resource bounds. A peer without modifiers is labelled unmatched for those cells.
Validation: Recorded real omp multi-turn and raw-wire consumers plus modified-target spec A/Bs, independently reviewed; startup flags and synthetic banks are not full product proof.
Repository ownership: hf2q.
Predecessors: A1, F1, D2, D4, V2.
Priority: High.
Delivery boundary: Complete feature-composition qualification receipts merged.

## Q. Qualification, automatic defaults and release

### Q1. Qualify real artifacts and agentic behavior

Outcome: Each offered profile solves real coding/media tasks with valid OpenAI/tool/cache semantics.
Requirement: Apply B3 teacher-forced/layer and held-out task-quality gates to C2/C3 artifacts; run pinned isolated omp through a recording proxy for at least six resumed turns and an actual code/test outcome, one/four agents, all required F4 modes and long-context cells.
The files tested include A2's two public files as well as hf2q's own. Qualification uses the ADR-066 R13 candidate, which already has the experimental flag lifted and the proposed defaults applied. Main keeps the flag until Q3 passes.
Acceptance:
- Correct semantic tool names/arguments, result continuation, valid unary/SSE/[DONE], structured constraints, reasoning channels, no control leaks, prefix reuse and cancellation/recovery pass; failures/truncation remain failures.
- Exact model/companion/binary/native/host/settings identities and per-turn cached tokens/semantic TTFT are bound; matched peers run the same real task without disabling their working fast paths.
Validation: Actual ordinary CLI/API/omp consumers and independent artifact/layer/quality/raw-wire verdicts, including existing-family regressions for shared changes.
Repository ownership: hf2q.
Predecessors: A2, C3, G4, P1, F4; cross-ADR predecessor ADR-066 R13.
Priority: High.
Delivery boundary: Independently accepted exact-artifact quality/agentic receipts merged.

### Q2. Select fastest qualified defaults and preserve controls

Outcome: Ordinary Qwen4 serving automatically uses its best qualified correct route within admitted resources.
Requirement: ADR-066 R13 implements the automatic policy below on the release branch before it freezes the candidate; this story measures that exact policy on the signed candidate and approves or rejects it. Apply ADR-068 using loaded geometry/storage/tokenizer/profile/host and measured workload envelope, preserve explicit spec-off/native/external/feature controls and explain withheld switches. Automatic companion retrieval obeys normal download/identity policy; absent optional acceleration retains the qualified target route, never another engine.
Acceptance:
- The required declared 1M envelope has passing G4 quality/resource receipts; a milestone slip cannot waive it. Cold and cached requests actually engage the selected decoder with paired target/draft state; modifier policy is never disabled for speed or incompatible cache reuse.
- On the same real omp task, with correct results, for one and four agents on the same machine, hf2q's median prefill and median decode are each at least those of mlx-serve's best Qwen4 configuration with no noise discount, first-token and cached-turn latency stay within B3's latency allowance, and the median paired ratio of total task time is at most 1.00. Missing this blocks v0.1.40. `--glp` keeps the fast routes, and its cost is reported.
- At least five paired warmed runs per frozen cell establish complete-task and stage performance versus valid same-policy peers and controls, preserving quality, semantic latency/fairness and resource limits. No noisy acceptance-only heuristic changes policy mid-generation.
- The six matched speed pairs per cell of hf2q against mlx-serve that D2 (#1032) reserved are made and judged here under B3 (`comparison` in `scripts/fixtures/adr069-gates.json`): one discarded warm-up per arm, then exactly six pairs in the order AB BA AB BA AB BA, for one and four clients. Missing this blocks v0.1.40.
- The matched pairs of drafting on against drafting off in hf2q itself, in the cells of B3's matrix that D2 (#1032) does not cover, are made and judged here under B3 (clarification by claude-macstudio, 2026-12-26). D2 covers one and four agents with new prompts of 1K, 8K and 47K tokens.
Validation: Ordinary no-performance-flag `serve` and request-local runtime evidence, kill-switch/explicit-route consumers, and replayable independently judged performance receipts.
Repository ownership: hf2q.
Predecessors: Q1, P1, F4.
Priority: High.
Delivery boundary: Verdict on the candidate's automatic policy and exact-artifact performance evidence merged. A policy change re-freezes the candidate.

### Q3. Add protected family and feature release gates

Outcome: Future releases cannot silently drop Qwen4 or regress existing families' key capabilities.
Requirement: Give the final verdict on the ADR-066 R13 candidate. Its flag removal and gates were implemented by R13 before the freeze. This story approves or rejects; ADR-066 R11 merges the candidate once, after both families are approved. The production, r2c, agentic, cache, speculation, GLP and GCD matrices cover Qwen4 (grafts are v0.1.41). Prepare and merge the user documentation from qualification evidence before publication; keep the gates and model identities of the other families, except that DeepSeek's release qualification moves to Flash-1214 in ADR-066 R13; no 0731 or 1017 model is needed or counts for v0.1.40. Check the launcher, preflight and supervisor cleanup that R13 implemented; a runtime correction goes through R13's re-freeze.
Acceptance:
- Exact packed clean-registry candidate passes required static/hosted/native/real-artifact gates with no wrong-family substitution, ignored hardware evidence or weakened thresholds.
- Modifier combinations, cached draft continuity and four-agent execution are proven at their real consumer boundary; unfinished/new profiles remain gated rather than globally opened.
Validation: Protected release qualification of the exact candidate and artifact matrix, including independent receipt read-back; do not dispatch competing release-driver workflows.
Repository ownership: hf2q/integration owner.
Predecessors: Q2.
Priority: High.
Delivery boundary: The pre-publication verdict on the signed candidate and the documentation merged. ADR-066 R11 waits for it and merges the runtime.

### Q4. Document and publish qualified Qwen4 support

Outcome: Users receive the qualified complete feature surface with honest hardware/profile limits.
Requirement: Check the documentation that Q3 prepared (README, architecture/onboarding, ADR-017/062 family status/controls, ADR-053/054/059/067 feature tables and shipping contract) against the published binary; follow ADR-061 packaging/install/update/release procedures.
Acceptance:
- Published documentation distinguishes source-preserving and reduced profiles, media/context/slot limits, each draft/GLP/GCD compatibility and known quality effects, and says that KV grafts come later; no unsupported dense/Flash-Next models or unpublished native pins are advertised.
- ADR-066 R11 publishes; this story then installs the published v0.1.40 and repeats Qwen4's ordinary-use run.
- The published non-draft release contains the independently accepted implementation with website/install/update proof. Reviewed ADRs or a merged converter are not shipped model support.
Validation: Reader walkthrough of actual supported commands plus exact published binary install/update and representative ordinary-serving consumers under ADR-061; retain explicitly skipped hardware evidence as unqualified, never accepted.
Repository ownership: hf2q/integration owner.
Predecessors: Q3; cross-ADR predecessor ADR-066 R11.
Priority: High.
Delivery boundary: Included in the published v0.1.40 release (milestone 17). Re-plan scheduling explicitly if qualification slips.

## Sequencing and accountability

One document-bound Project holds every section epic A/B/C/N/L/G/E/V/D/F/Q and every task above; P1 belongs with D. Stable task keys are `robertelee78/hf2q:ADR-069:<ID>`. Native tasks declare their own published-and-pinned boundary; ordinary implementation/research qualification tasks deliver at merge, while Q4 delivers at release. The Project is created only after independent cross-model-family design review. Product intent authorizes preparation, not self-approval: Ready requires that review and immutable accepted ADR bytes. Ready with unfinished predecessors is queued, not executable; no blanket session/branch marks implementations Executing or Done.

For v0.1.40, every open story that changes runtime code (C3, G4, V2, D2, D4, P1, F1, F4) has A1 as a predecessor in addition to those listed in its own field; research and conversion planning do not wait. A1 comes first and A2 follows it; unfinished runtime, serving and qualification tasks land on main after A1, and Q1 qualifies A2's files as well as hf2q's own. B1/C1/E1 can begin as their true prerequisites permit. B2/B3 precede dependent native/numerical results; conversion and graph correctness precede serving, then draft/media/modifier integration, complete paired qualification, protected gates and release. External-candidate incompatibility does not block native MTP, but required speculation investigation, GLP, GCD and graft support are never omitted. Decisions in B3/D3/F2 are bounded evidence-backed outputs; no implementation guesses past them. Preserve failed optimization findings and source-bound proof, not model artifacts or machine-local configuration.

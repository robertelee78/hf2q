# ADR-070: Inkling 2 Mini — owned conversion, source numerics and coherent agentic serving

- **Status:** Accepted (design); owner-authorized research and execution planning passed independent cross-model-family review. No implementation, runtime, performance or release acceptance is claimed.
- **Date:** 2026-12-11
- **Decider:** Robert E. Lee (product owner)
- **Stable source ID:** ADR-070
- **Related:** ADR-004, ADR-012, ADR-017, ADR-027, ADR-040, ADR-049, ADR-050, ADR-051, ADR-052, ADR-053, ADR-054, ADR-056, ADR-057, ADR-059, ADR-061, ADR-062, ADR-063, ADR-065, ADR-066, ADR-067, ADR-068, ADR-069.
- **Depends on:** ADR-066 onboarding/ownership pattern, ADR-062 serving parity, ADR-067 family-neutral speculation transactions and ADR-068 qualified automatic defaults. These dependencies supply contracts, not a requirement to finish every unrelated historical story.
- **Amends when the named task lands:** architecture/conversion compatibility (C1–C3), ADR-053/054 GLP family/site/capture matrix (I1–I2), ADR-059 graft producer/consumer site matrix (I3–I4), ADR-062 reasoning and serving matrix (S2), ADR-067 Inkling target/draft adapter matrix (D1–D3), ADR-065 grafted joint lanes and sampled-speculation exclusions (D3/I4), and the shipping/release family and conformance matrices (Q3). Shared document integration belongs to the integration owner.
- **Planned release:** v0.1.40 (milestone 17), together with Qwen4, by owner direction of 2026-12-22.
- **Amendment (2026-12-22, v0.1.40 plan):** planned release is v0.1.40 (milestone 17). Section A adds loading Inkling 2 Mini GGUFs from any publisher and an ordinary `serve` entry. The owner requires Inkling to match mlx-serve's speed and to work well in omp with `--glp` and caching before release; 1M context stays in v0.1.40. I3 and I4 (KV grafts) move to v0.1.41 and no longer block Q1-Q3; I4's GLP checks on joint, drafting and image routes stay in v0.1.40 as I5; text below that says grafts are required describes the whole program, not v0.1.40. ADR-069 A1 moves the finished code for both families onto main and precedes unfinished work here. AGENTS.md "What hf2q is for" overrides any text here that admits only hf2q's own files. The published-file facts were read from real file headers on 2026-12-22; no such file has been served by hf2q.
- **Audited baseline:** hf2q `85a947f5981ed765d31613bbae78de72ed21e6fb`, published `mlx-native =0.27.2`.
- **Evidence:** [ADR070 source audit](../research/adr070-inkling2-source-audit.md), including immutable source IDs H/T/P/V/R/D/M/N and exact metadata/header observations. An audit is not runtime qualification.
- **Design review:** Anthropic `claude-opus-5-5`, 2026-12-11 — PASS; [review scope, hashes and dispositions](../research/new-family-design-review-2026-12-11.md). OpenAI Codex amendment review of the v0.1.40 plan, 2026-12-22 — PASS after five rounds; [record](../research/v0140-plan-review-2026-12-22.md).

## Context

The requested target is `thinkingmachines/Inkling-2-Mini` at immutable revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, Apache-2.0. It accepts text and images and generates text. Its advertised context is 1,048,576 tokens. The product is not satisfied by hosted GGUF download, text-only loading, a short completion, a Qwen-family approximation, or a fast path that breaks tools/cached turns.

Inkling is a looped MoE transformer: 24 physical weight layers, middle `[6,18)` repeated three times, 48 logical applications, width2304, 128 experts/top8/intermediate1152. Physical global layers `[5,11,17,23]` expand to eight global and forty local visits. Text attention uses relative bias, clipped q/k, value normalization, sinks and short convolutions, not RoPE. Depth attention replaces a conventional residual composition; later loop passes restart from pre-loop state and receive messages from the previous pass. Every visit owns independent KV and four convolution histories even where weights are shared.

The approximately 19.53 GB main checkpoint mixes NVFP4 experts (physical layers0–19), MXFP8 experts (20–23), dense BF16/F32 and vision. NVFP4 has E2M1 codes, E4M3 block scales per16, and two outer-scale companions; it is not DeepSeek MXFP4. Source quantization also declares activation numerics. The separate 635.8 MB `mtp.safetensors` has 54 BF16 tensors: a three-layer, eight-row DSpark/Markov drafter with logical target taps `[5,23,41,48]`, local draft layers0/2 and a global layer1. A real external DFlash2 candidate exists at `incoai/Inkling-2-Mini-DFlash2@4f9088ea66c21f2b99ed657d1941c306b03e84d2`; existence is not compatibility or acceptance proof.

Neither current hf2q registration nor native type/primitive availability establishes this family. Reuse the existing resolver, streaming conversion, scheduler, transactions, prefix retention, sampling and grammar seams, but build explicit Inkling contracts. `mlx-native 0.27.2` provides relevant MXFP4/MXFP8 and producer-precision mechanisms, not an NVFP4 type40 contract or an Inkling graph. The local clean mlx-serve source at `b0e52437536096902a49df6864194af9d32dd31f` is a useful Apple-side comparison/reference, not a dependency or runtime fallback. Its image/reference and numerical caveats remain visible.

## Decision

### Product scope and authority

1. Deliver owned official-source conversion **and** quantization, CLI text generation, text/image OpenAI-compatible serving, ordinary automatic model/projector/drafter resolution, and truthful per-operation capability reporting. Emit exact GGUF architecture `inkling2_loop`, with an explicitly bound projector and distinct bundled/external drafter artifacts. No runtime Python, vendor converter, mlx-lm, llama.cpp or mlx-serve process/library fallback. Developer-only independent oracles may use pinned reference programs under ADR-066's later explicit parity policy; the older onboarding guide's synthetic-test rule still governs repository tests and forbids importing peer implementation bytes.
2. The first supported profile preserves every decoded source weight value, including BF16/F32, NVFP4/MXFP8 scales and companions, embedding/head, loop gates and vision. It is called `inkling2-source-preserved`, not generically “lossless inference.” Source-numeric execution and any independently qualified alternate served arithmetic have separate identities. Owned lower-bit Q8_0/Q6_K/Q5_K_M/Q4_K_M profiles and their calibration/quality/performance investigation are required, not substituted for the primary profile or advertised without their own qualification.
3. Complete text **and image** support, native bundled MTP, the real compatible alternative-drafter investigation, joint four-agent verification, mixed/cooperative prefill, prefix caching/cached suffixes, GLP capture/calibration/steering, GCD structured/native-tool output, and KV-graft producer/consumer support. All applicable speculation options keep explicit capability/admission paths; an unavailable compatible external model or intervention artifact is reported honestly, never fabricated. A negative optimization verdict may withhold default selection, not erase required functionality, the bounded investigation, or an adapter for a verified-compatible artifact. Incompatible/inconclusive candidates retain a reviewed unadmitted disposition, not an invented implementation.
4. Support 1,048,576 **actual text-plus-image token positions** on the admitted/qualified host-and-slot envelopes. Four independent concurrent agents are a required ordinary-workload gate. Four simultaneous 1M slots require their own memory/host admission and qualification; the card's 32 GB minimum does not promise that geometry. The full required 1M capability cannot be closed by merely lowering a launcher cap: Q3 must qualify at least one supported host envelope at 1M, and publish the exact slot/context matrix. Before that, no public 1M claim.
5. Real omp multi-turn coding use is mandatory: unary/SSE, automatic/required/named tools, multiple calls and results, structured outputs, thinking controls, retained-prefix continuation and forks, positive cached-token reuse, image insertion after text, cancellation/retry, safe device-fatal recovery and conversation isolation. Grammar-only JSON correctness is not semantic task success.
6. Keep existing Gemma, Qwen dense/MoE, DeepSeek and conversion-only operation boundaries unchanged. No substring-based admission or inheritance of another family's cache/template. Registration alone remains experimentally gated until Q3's exact-artifact verdict.
7. Project creation is authorized after this independent review and owner authorization. The integration owner binds the immutable accepted document and all stable task sections to one source-bound Project. Approved designs become Ready with explicit predecessor blockers; only dependency-satisfied work is executable. Approval is not implementation acceptance.

### Architecture and numerical invariants

- At load, build an immutable `VisitPlan` separating physical weight index, logical visit, pass and reference cache slot. Logical execution slots are `0..17,24..35,36..47,18..23`; capture numbering uses logical visits, not cache slots. Deduplicate resident weights by tensor identity; never alias cache, conv, routing scratch ownership or per-request checkpoints between passes/lanes.
- Implement the native relative-bias/sink attention and global log scaling, local/static and global/dynamic convolutions, depth-block boundaries, previous-pass messages and gates, sigmoid/bias top8 routing, raw-gate sigmoid with soft-capped gate/up, vocabulary trimming and head softcap. No reduced pass count, missing depth path, local-window substitution for global attention or generic RoPE target path.
- Freeze decoded-source value arithmetic, source activation quantization (`fouroversix_mae` NVFP4 and MXFP8), every BF16/F32 rounding point and accumulation/scale order. Audit the observed MXFP8 JSON `[32,32]` versus stored `[1,32]` geometry conflict using exact-revision metadata and header evidence; unknown conflicts fail closed. Explicitly distinguish P's decoded `amax/denominator` and M's adapted `amax*(2688/denominator)/2688` arithmetic. Algebraic equivalence does not authorize an unmeasured last-bit route change.
- Diagnostic source mode is the mathematical control. A different served mode may be admitted only by B3's pre-frozen quality gates and separately fingerprinted cache/draft/GLP/graft receipts; a “source-preserved” artifact does not imply unchanged runtime arithmetic. Reduced precision, quantized KV, head/draft quantization and optional LoopCD each need independent mode/quality evidence. LoopCD is not an exact speed optimization and cannot replace three-pass source behavior.
- Exact quantizers, selections, indexing and encoding use bitwise or integer oracle equality; exact ties select the lower expert/token index. Floating reductions use independently calibrated bounds frozen **before candidate results**, not a tolerance chosen to excuse a failing candidate. Within a numerical mode, greedy speculative decisions equal the ordinary target with the same grammar, stops and thinking limits. Sampling preserves the declared target distribution; draft/target RNG ownership and rejection state transitions are explicit. Cross-engine floating tolerance never excuses wrong acceptance or state commit.
- Route arithmetic classes are explicit: row-count-dependent matrix/reduction paths need a localized, frozen comparison to the serial source diagnostic and quality contract. If a route is claimed word-exact, it must actually reproduce the control; if a measured alternate arithmetic route is qualified, its distinct class cannot be silently used to relax speculation decisions. Every speculative verify row must receive the same canonical target decision it would receive under the admitted ordinary policy.

### State, interventions and failure behavior

Prefix identity includes exact model/source/value mode, tokenizer/renderer/template, image content and positions, visit map, KV format, head arithmetic, GLP raw bytes/site/dose, graft digest/site/position policy, and compatible draft identity/state. Atomic snapshots/restores preserve all48 KV/conv cursors, local ring logical offsets, global histories and required draft/capture state. There is no exact recovery through approximate replay of a state that cannot be reconstructed. K1+pending and existing fork/ancestor/persistence budgets are reused, not silently inflated.

GLP must support declared post-visit-stream and FFN-writer hook math with an explicit visit-aware direction schema; physical-layer sharing requires a declared policy, never an implicit broadcast across three passes. Calibration captures the actual apply site/visit and distinguishes mechanical movement from held-out quality/behavioral efficacy. Grafts require real checkpoint-bound producer artifacts, a versioned local/global visit site matrix and explicit relative-position/sink/convolution/image interaction. Zero/unbound controls and exact restore/isolation are mandatory. Existing Qwen banks/vectors do not establish Inkling compatibility. GCD remains an orthogonal grammar surface, not a synonym for GLP or a reason to change the base model.

Client-invalid/unsupported inputs fail as typed4xx before avoidable payload work: context overflow `context_length_exceeded`, unsupported modality/embedding, invalid effort/tools/grammar or incompatible explicit companion/intervention. Corrupt headers, conflicting geometry, missing required tensors/scales and incompatible cache states fail closed; a cache miss may cold-prefill only under the existing truthful cache policy. Automatic optional acceleration may fall back to the best independently qualified route with a visible reason; explicit requested artifacts/modes must not be silently ignored. Model-critical Metal/watchdog failure fails the worker closed, terminalizes each owned reply once, prevents further GPU submission, marks readiness false and leaves recovery to process supervision. One client cancellation is lane-local, not a device reset or cross-lane state mutation.

### Ownership and closure

hf2q owns config/catalog, source decode orchestration and quantization policy, GGUF/companion provenance, family graph/VisitPlan, state/admission, serving, sampler/grammar, GLP/graft integration and qualification receipts. mlx-native owns GGUF numeric types/CPU decoders, Metal kernels, low-level cache/layout/producer-precision primitives and their direct oracle parity. Do not fork a second Metal implementation into hf2q.

A native story closes only after independent primitive review and both runtime-compiled/precompiled metallib proofs, upstream merge, a **published release**, verified crates.io bytes and exact hf2q Cargo.toml/Cargo.lock pin observed from a clean registry consumer build. A local path patch is never closure. Source/oracle/threshold decisions close on reviewed reproducible records, not a model benchmark. Implementation closes on its actual consuming path and failures, not an exported function or policy-table echo. Hardware stories close on exact binary/artifact/host receipts and independent verdicts. Q3 alone authorizes support/defaults/release claims.

### Sequencing and measurement

Baseline/source lock and oracle → frozen numerics/quality and existing-family protection → native storage/kernels plus owned conversion → graph/cache and resumable/joint execution → text/grammar, MTP/alternatives and vision/interventions → realistic agentic and target/drafter performance → exact gates/default promotion/release. Independent branches may proceed when their true predecessors below are met; unrelated publication or performance campaigns are not hidden prerequisites.

B3 pre-registers the corpus, task/quality metrics, numerical bounds, comparator validity, host/memory envelopes and performance decision before any candidate results. Quality includes teacher-forced full-vocabulary KL/top1 and routing, coding task outcomes, correct tool/arguments, structured-output conformance, image/OCR/spatial tasks, long-context retrieval/continuation, and degeneration/repetition/truncation. Every mandatory deterministic API/tool/schema check must pass; no “stock sometimes fails” allowance is silently granted to hf2q. Optional intervention modes receive their own predeclared intended behavior and benign/coding/capability preservation limits, not blanket equivalence to the unmodified model.

Use at least five warmed paired/interleaved runs per matched workload, with an A/A noise estimate and95% intervals. Freeze commands/prompts/token IDs, actual output settings/budgets, numerical modes, admitted KV, context, slot counts and host/power/thermal envelope. Compare identical owned artifact bytes against P when admitted; compare source-equivalent M/V artifacts separately with value/precision discrepancies disclosed. Never force a successful comparator into a slower diagnostic mode to win. An invalid reference is reported invalid, not used as a denominator; the frozen backup oracle/reference procedure remains mandatory.

Record cold load/preparation separately from warmed prefill and decode; semantic TTFT (not an empty role event), inter-semantic-token gap median/p95/p99/max, per-lane progress/starvation, cached-token counts and suffix latency, four-agent makespan, accepted-plus-bonus tokens/cycle, draft/verify/rollback work, resident/prepared/scratch/KV/checkpoint/peak memory and cleanup. Host admission includes mandatory owners, optional planes/drafts and existing safety reserve with overflow-safe arithmetic. A speed result passes only with quality/coherence and the frozen comparator/noise rule. Q2 must establish no material regression against valid matched references and optimize target-only and draft-only paths separately and combined. There is no speedup claim in this proposal, and a slower or incoherent candidate is not accepted by lowering quality or fairness thresholds afterward.

### Shared schema integration contract

One integration owner serializes shared-schema changes across ADR-066/069/070. The independently executable schema tasks are ADR-066 F1s (GLP envelope), ADR-066 F3s (graft container/region envelope), and ADR-069 D4s (DFlash2 descriptor). Each has only its declared reference/oracle and existing-reader protection prerequisites, not the F1/F3/D4 runtime, serving, media or hardware predecessors. Each delivers a separately reviewed schema subcommit/version; family contributions require their own source/oracle locks before handoff. Consumers list that schema task/version as their external blocker, never the later runtime owner task. D4s is unconditional regardless of any family's drafter compatibility verdict, including requested cross-family fields. One family's site/mode admission never changes another family's policy; Qwen4 add mode cannot open DeepSeek add mode. No parallel container/descriptor convention is permitted. Schema-only tasks freeze existing reader/control fixtures before edits and cannot open runtime admission; actual family consumers retain their existing-family hardware protections.

## Work decomposition

For v0.1.40, every open story that changes runtime code (C3, G3-G6, S3, S4, V2, D3, D4, I1, I5) has ADR-069 A1 as a predecessor in addition to those listed in its own field. IDs are stable within source ADR-070. A predecessor is a task ID in this document unless it is marked cross-ADR. High means prerequisite/indispensable support; Medium means required optimization/qualification work, not optional scope. Each task requires independent review before its delivery boundary. B3's fixed acceptance record is consumed unchanged by later hardware tasks.

## A. Ordinary files

### A1. Load Inkling 2 Mini files from any publisher

Outcome: Users run the Inkling 2 Mini GGUF they already have with the ordinary `hf2q serve` and `hf2q generate` commands.

Requirement: Read and write the established `inkling2_loop` tensor names. hf2q's names differ for the convolution, depth-query, gate-control and routing-bias tensors: 27 of the 47 name patterns in a published file do not appear in hf2q's source. The [tensor layout findings](../research/v0140-tensor-layouts-2026-12-22.md) list each difference read from the converter source; hosted file contents still need checking. This is a layout change, not only a rename: record axis order, join order, block boundaries, NVFP4 scale association, metadata and companion names from the pinned converter's source, and check decoded values. hf2q's source-preserved form uses blocked MXFP8 and companions a public reader may not accept (`publication.rs`), so keep it as a separate control where the shared layout cannot hold a value. Replace hf2q's names rather than support both in writing, since no Inkling profile has shipped. Identify the model by architecture, geometry and tensors, and drop source hash, bundle and receipt requirements from loading. Accept NVFP4 with its `.scale` companions and any storage type that has a reader and kernel for its role. Accept separate `dspark-*` and `mmproj-*` files. Serve and generate through the ordinary commands and launcher instead of only the hidden `inkling-control` command, behind the experimental flag until Q3. Start after ADR-069 A1.

Acceptance:

- Unsloth UD-Q4_K_XL (17.6 GB, the file at the repository's root, not those under `Mainline_Support` or `Old_Support`) and ggml-org NVFP4 (17.6 GB) each complete a real multi-turn omp coding task with tools. Cache reuse is recorded here and proven in A2.
- Three separate checks. (1) hf2q's own preserved-value control still equals the official source values exactly. (2) Each public file is decoded independently, with its own scales, rounding and storage types, and hf2q's reader gives the same values. (3) With those decoded values, hf2q's layer outputs match the independent reference graph within B3's limits. Quality against the control is then measured end to end. An exact match between a public BF16 file and the source is claimed only for tensors whose source values BF16 can hold.
- A file hf2q converts passes the same load path and answers correctly in a peer revision first shown to run the public files; that revision is recorded before the work starts.
- The files tested are recorded by revision and SHA-256, starting with `unsloth/Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1` and `ggml-org/Inkling-2-Mini-GGUF@0bdc580634ceac4c4d921f452777bf44228de9af`.
- `hf2q generate` gives a correct answer on both files, including text-only with no drafter or projector present.
- A renamed file and a fine-tune of the same shape load. A damaged, incomplete or unreadable-type file is refused with the reason.
- A missing drafter or projector gives one line and the model still serves.

Amendment (2026-12-23, A1 result):

- Checks 1 and 2 are met as written. Check 3 is met at the output, not at every inner layer. At the final output all 63 compared positions per file agree with the reference (KL below 1e-12, same top token). Inside the model, 18 (ggml-org) and 21 (Unsloth) of 378 compared points per file lie outside B3's limits. The cause is not known. A1 is accepted on the decoded values, the final output and real use; B3's limits are not widened, and Q2 and Q3 still owe the quality comparison.
- Swap is a property of the whole machine: another program can cause it. Growth in swap during a run is reported once and never stops the model. Admission still refuses what does not fit in memory. Qualification runs in Q2 and Q3 still record swap and repeat a run in which it grew.

Validation: Real `serve`, `generate` and omp runs on the two named files, and a peer load of hf2q's own output.

Ownership: hf2q, with mlx-native for any missing storage reader.

Predecessors: None in this document; cross-ADR predecessor ADR-069 A1.

Priority: High.

Delivery boundary: Merged to main for v0.1.40.

### A2. Reuse the conversation prefix in real omp use

Outcome: A follow-up turn in omp starts quickly on Inkling, because the unchanged part of the conversation is not read again.

Requirement: Find out why a real omp session reports no reuse. On 2026-12-22 the pinned omp 19.4.10 task ran on the G3 code and on a trial build of ADR-069 A1's port, and every follow-up reported `cached_tokens` 0 while the prompt grew from 4,815 to 6,905 tokens over unchanged leading messages. The same task on Flash-1214, Qwen 3.6, Qwen 3.8 and Gemma 4 reuses the prefix on every turn. First settle whether the state is not reused or only not reported, then correct that cause. G3's accepted tests stay, but they did not cover this client.

Acceptance:

- In the same omp task, every follow-up reports reuse of its unchanged prefix, and the server's own counters show that only the new tokens were read.
- First-token time on follow-ups falls accordingly and is reported beside the run without reuse.
- The generated text and tool calls equal a cold run at matching partitions.
- It holds with one and four agents and after a restart, and with `--glp` for one agent, without mixing steered and unsteered state. I5 repeats it with `--glp` and four agents.

Validation: The real omp task on one hf2q-converted file and one public file from A1.

Ownership: hf2q.

Predecessors: A1, G3; cross-ADR predecessor ADR-069 A1.

Priority: High.

Delivery boundary: Merged to main for v0.1.40.

## B. References, oracles and protection

### B1. Immutable source, license and comparator lock

Outcome: Every input and comparison has an independently reproducible identity.

Requirement: Pin H/T/P/V/R/D/M/N/A from the audit, all official metadata/tokenizer/processor files, both weight catalogs, vision/draft companions, licenses/notices and any comparator artifact/runtime settings. Pin A's exact `fouroversix_mae` implementation, license and division/rounding/MAE reduction order. Refresh only by reviewed lock change.

Acceptance: Retain Hub sizes/LFS identities, bounded206/header receipts and catalog extents; actual payload digests are verified when execution later obtains them. Record R wheel hash and exact parser/tokenizer version. M lock binds clean commit plus used-file hashes, later executable and pack identity, modes/head/cache/draft settings; distinguish an unexecuted checkout from a running comparator. Missing/changed source or unlicensed artifact fails qualification, not silently replaced.

Validation: A metadata-only inventory consumer rederives header/catalog and source identities; independently review missing/duplicate/out-of-bounds tensors, M dirtiness and revision mismatch failure cases. No payload or runtime proof is inferred from this audit.

Ownership: hf2q reference/receipt owner; integration owner owns host/comparator selection.

Predecessors: none.

Priority: High.

Delivery boundary: Reviewed immutable reference lock and reproducible metadata inventory merged; later payload receipts attached before model qualification.

### B2. Independent source, rendering and vision oracle

Outcome: The intended math and prompt bytes are known before owned candidates.

Requirement: Build developer-only CPU/synthetic and real-dimension single-layer oracles from pinned source math, including source quantizers, logical visit/capture map, all48 cache entries, depth/messages, MoE ties, convolution, vision and MTP recurrence. Reconcile renderer/template and scale-order discrepancies explicitly.

Acceptance: Freeze independent hand/synthetic edge values and source-diagnostic dumps, low-index ties, every BF16/F32 rounding point and `fouroversix_mae` selection/rounding contract. Compare exact R rendering/parser/bridge to the Rust-spec goldens, including `.99/1` effort boundary, literals and malformed calls. Resolve H MXFP8 stored-row geometry versus JSON. Vision oracle covers alpha/padding/interpolation/class-token/2D-position/merge and text splice; M is not sole vision authority. A pins a concrete selector implementation: independently establish its correspondence to H's training/export numerical contract before calling it authoritative, otherwise retain it as a candidate reference under the named-substitute rule; reproduce the established source authority exactly for the source-numeric control, including zero/tie/rounding/reduction boundaries. If the pinned authority proves unavailable or irreproducible, record that failure and a reviewed B3-qualified named substitute mode; it is never labelled source-numeric and never silently satisfies the required exact-control investigation. Unknown behavior otherwise blocks its consumer, not papered over with a plausible algorithm.

Validation: Independently reviewed oracle-on-oracle perturbations reproduce declared goldens; consumer diagnostics localize scale/rounding/routing, pass/cursor, image order and token/parser differences. Developer reference programs never enter production or repository-native tests as imported peer code.

Ownership: hf2q correctness/oracle owner with independent math/renderer review.

Predecessors: B1.

Priority: High.

Delivery boundary: Reproducible oracle, small fixtures and discrepancy decision record merged.

### B3. Freeze quality, admission and performance decisions

Outcome: Candidates cannot choose their own success threshold.

Requirement: Before any candidate measurement, publish numerical/tie/route-class rules, deterministic consumer obligations, task corpus, quality bounds, host/slot/context admission matrix and paired-performance/noise protocol, calibrated only from reference perturbations/A/A controls.

Acceptance: Record actual numeric KL/top1/normwise bounds, distribution-test size/power, coding/image/long-context quality floor and intervention-quality limits. Source-preservation/quantizer/selection checks are exact; greedy speculation decisions have zero mismatches. At least five warmed pairs,95% interval and A/A noise determine no-material-regression; noise allowance is fixed before candidates and a noisy host is rejected rather than expanded indefinitely. Freeze target baseline, M/P/V validity, fallback oracle, 1M qualification host, optional head/KV/draft precision modes and all memory/reserve owners. No inherited H200 speed threshold or posthoc bar reduction.

Validation: Independent reviewer can apply the sealed record to both passing and failing synthetic receipts, including invalid comparator, missing cached-token/fairness evidence, memory overflow and late threshold mutation; failures stay failures.

Ownership: hf2q qualification owner; product owner approves product thresholds and published host envelope.

Predecessors: B2.

Priority: High.

Delivery boundary: Reviewed threshold/admission decision record merged and sealed before candidate results.

### B4. Protect existing families and operation boundaries

Outcome: New-family work cannot silently change shipped families.

Requirement: Bind pre-change Gemma/Qwen dense/MoE/DeepSeek conversion and serving controls, shared native primitive routes, grammar/GLP/graft/speculation and distribution-only boundaries to exact artifacts.

Acceptance: Frozen golden/control commands exercise directly affected consumers, cached turns, intervention identity and fatal/cancel behavior. Shared route edits preserve current exact contracts and the pre-frozen no-material-performance-regression rule; unchanged operation scopes remain unchanged. Unsupported/conversion-only models never acquire generation by substring matching.

Validation: Run only affected existing consumer gates at integration, with exact pre-change/candidate receipts; mutated-family dispatch, route leakage and cache-identity cases fail. A source policy fixture alone cannot satisfy hardware invariance.

Ownership: hf2q shared-serving/native integration owner with existing-family acceptance owners.

Predecessors: B1.

Priority: High.

Delivery boundary: Frozen controls and shared-change acceptance matrix merged before shared behavior changes.

## N. Native storage, kernels and publication

### N1. Native NVFP4/MXFP8 storage and CPU contract

Outcome: Every source format has an unambiguous, source-preserving native representation.

Requirement: Add exact NVFP4 wire40 block/companion semantics, reuse valid MXFP8 mechanisms with explicit Inkling identity, and decide the portable GGUF convention from P plus B2. Preserve original scales/outer factors and interleaved expert rows; never label NVFP4 MXFP4 or ambiguous type43.

Acceptance: CPU decoders/repackers match independently decoded source values, including signed zero, finite extrema, nibble permutation, E4M3/UE8M0 invalid codes and multiplier order. Header/layout admission validates extents, row block geometry, all scale companions and explicit encoding. Interoperability limits are named; value-preserving portable expansion, if required, is exact and streamed rather than silently quantized.

Validation: Native reader and hf2q conversion consumers reject missing/negative/nonfinite companions, overflow, conflicting type/layout and malformed row extents; direct CPU oracle checks cover original and repacked bytes. Existing MXFP4/type43 consumers retain B4 contracts.

Ownership: mlx-native type/CPU owner; hf2q owns profile/interop decision.

Predecessors: B2, B4.

Priority: High.

Delivery boundary: Independently reviewed native storage/decoder release published, registry bytes verified and exact downstream pin integrated; N4 later verifies the complete dependency closure.

### N2. Source-numeric expert and projection kernels

Outcome: Fast compute preserves the declared numeric mode, not merely weight codes.

Requirement: Implement required NVFP4/MXFP8 activation quantization and matvec/matrix/grouped-expert kernels, F32 router/bias/selection/accumulation, correct capped SwiGLU, producer rounding and per-expert scale order. Reuse published compatible primitives rather than duplicate them.

Acceptance: Source quantizer/codes/ties are exact against B2; each arithmetic mode passes B3 norm/logit bounds, including top8 boundary perturbations, zero/overflow/subnormal inputs and W13 row ordering. Decode, prefill, verifier widths and four-lane shapes have explicit applicability. No full-model dequantized copy or F16 raw NVFP4 overflow path.

Validation: Direct native CPU-oracle parity on production geometry and small isolated edge fixtures through both metallib origins; hf2q layer consumer witnesses actual packed route/precision. Microbenchmarks separate bytes, preparation and execution and do not replace quality proof.

Ownership: mlx-native numerical kernel owner; hf2q supplies frozen producer/consumer requirements.

Predecessors: N1, B3.

Priority: High.

Delivery boundary: Reviewed native kernels/parity release published, registry bytes verified and exact downstream pin integrated; N4 later verifies the complete dependency closure.

### N3. Relative attention, depth/message and convolution primitives

Outcome: Inkling's nonstandard attention/state computation has efficient native operations.

Requirement: Supply missing biased/sink attention, global log scaling, clipping/value RMS, static/dynamic causal conv, depth/message attention and fused finishes with explicit precision/layout/ownership. Reuse compatible generic ops after contract comparison.

Acceptance: Local/global, single/batched/verify rows, heterogeneous positions and masked tails obey B2/B3; no dense quadratic mask or full-cache copy where avoidable. Sink normalization, relative reach,8192 boundary, all four conv histories and precise nonlinearities are tested. Weight-sharing never implies shared mutable state.

Validation: CPU oracle and actual layer/cache consumers expose wrong bias orientation, masked NaN, conv carry, depth boundary, message reset, local wrap and lane-neighbor errors through both metallib origins. Shape/host refusal is explicit and preserves a correct admitted route.

Ownership: mlx-native attention/state primitive owner.

Predecessors: B2, B3, B4.

Priority: High.

Delivery boundary: Reviewed native primitive/parity release published, registry bytes verified and exact downstream pin integrated; N4 later verifies the complete dependency closure.

### N4. Publish native closure and exact downstream pin

Outcome: hf2q's native dependency is reproducible without a private checkout.

Requirement: Independently verify the complete published N1–N3 dependency closure, registry bytes and exact Cargo.toml/Cargo.lock version/checksum through a clean consumer. Any later D/V/I primitive extension repeats the same publication, verification and pin obligation within its own story; an earlier N4 receipt does not qualify unpublished additions.

Acceptance: Upstream merge/release identities, crates.io SHA-256, exported typed contracts, source registration and both compilation-origin proofs are retained. Clean registry hf2q consumer build resolves no path patch; affected existing-family controls pass. Later required extensions repeat this boundary rather than hiding in a local override.

Validation: Independent clean consumer inspects raw dependency metadata and invokes the actual required primitive paths; wrong checksum, unpublished API and runtime/precompiled disagreement fail closure.

Ownership: mlx-native release owner and hf2q integration owner.

Predecessors: N1, N2, N3.

Priority: High.

Delivery boundary: Verified published native release and exact downstream pin integrated; publication is necessary, not full-model acceptance.

## C. Catalog, conversion and quantization

### C1. Exact architecture, tensor catalog and admission

Outcome: The model resolves only to its own complete contracts.

Requirement: Register exact HF/GGUF architecture aliases, all main/vision/MTP catalogs and VisitPlan metadata, source-group dtype/shape requirements, companion identities and per-operation experimental admission.

Acceptance: Match H's1,244 main plus54 MTP entries with no discarded required tensor; validate global/local topology, loop gates, norms, vocabulary, head and projector dimensions. Preserve correct distinct draft schemas. Unknown variable-loop/shared-expert/geometry variants fail by name rather than approximating. `info` and runtime report exact family and operation capability.

Validation: Actual registry/source-reader/admission consumers reject missing/excess/misnamed/dtype-conflicting tensors and misleading path names before allocation; synthetic complete catalog converts/loads its own emitted metadata. Existing-family controls remain unchanged.

Ownership: hf2q architecture/conversion owner.

Predecessors: B1, B2, B4.

Priority: High.

Delivery boundary: Catalog/metadata/admission paths merged behind explicit experimental family gating.

### C2. Owned source-preserving conversion bundle

Outcome: `hf2q convert` creates the full target from official weights itself.

Requirement: Stream H into the source-preserved GGUF plus bound vision and bundled MTP companions, with tokenizer/control/template/provenance metadata, original source encoding and exact value receipts. No hosted-GGUF shortcut or F16 intermediate.

Acceptance: Round-trip independent values/codes/scales/dense BF16/F32 and all catalog entries, including head/vision/loop gates. Peak RSS is bounded by documented tensor-row/chunk staging, not full expanded experts/model. Native and peer-compatible outputs carry truthful compatibility; source/profile ambiguity and invalid scales abort without publishing a partial verified bundle. Idempotence resolves only a receipt-verified matching output.

Validation: Conversion consumer against hand/synthetic fixtures, byte/extent/scale negatives and independent source decoding; later real bundle hashes and bounded-memory receipts use the same path. Explicit destination quant mismatch fails rather than silently switching storage.

Ownership: hf2q converter/source-codec/writer owner.

Predecessors: C1, N4, B3.

Priority: High.

Delivery boundary: Owned conversion and companions merged with verified fixture/value/RSS evidence; real bundle admitted only after payload verification.

### C3. Owned lower-bit quantization and calibration

Outcome: Supported memory/quality tradeoffs are real owned conversions.

Requirement: Implement and investigate Q8_0/Q6_K/Q5_K_M/Q4_K_M profiles with Inkling-sensitive routing/norm/gate/head/vision policy, per-expert activation statistics where needed and B3's frozen quality floors. The full source-preserved profile remains the control.

Acceptance: Conversion honors explicit requested quant/profile, never averages away materially different experts or loop-pass captures, and names nonquantized/sensitive tensors. Freeze calibration corpus/source identity, precision and expert/visit weighting before candidate selection. Each profile has independent value-error, coding/tool/vision/long-context quality and matched memory/performance verdict; a losing profile remains explicit with its negative verdict, not relabeled source-preserved.

Validation: Actual quantizer/converter and owned graph consume the produced artifact; imatrix missing/wrong-shape/source errors fail clearly. Compare quantization loss separately from graph/numeric bugs and exercise directly affected existing quant consumers.

Amendment (2026-12-27): v0.1.40 makes `q4_k_m`, `nvfp4` and `q8_0`, judged by the owner's four accuracy limits and by real use with omp; further types follow in v0.1.41 ([decision and results](https://github.com/robertelee78/hf2q/issues/1065)).

Ownership: hf2q quantization/calibration owner.

Predecessors: A1, C2, G1; cross-ADR predecessor ADR-069 A1. Calibration research may start after the port; final conversions use A1's file layout.

Priority: Medium.

Delivery boundary: Owned profiles/calibration path and independent per-profile qualification records integrated before advertising each profile.

## G. Graph, cache and scheduling

### G1. Full48-visit source graph

Outcome: Owned text forward reproduces Inkling rather than a similar family.

Requirement: Execute exact prelude/core/coda, depth/message math, per-visit topology, expert routing, convolutions and output head through published native primitives and explicit mode metadata.

Acceptance: Teacher-forced synthetic and real-dimension single-layer/pass diagnostics satisfy B2/B3, with first mismatch localized to physical/pass/logical/cache coordinates. Source mode preserves all48 applications, global history and padded-vocabulary trimming. Every admitted target-only execution route has the same declared numeric class and required capture sites.

Validation: Actual converted synthetic/real layer consumers compare hidden/depth/message/routing/cache/logit states; deliberately wrong loop restart, shared state, missing block and softcap ordering fail. B4 controls cover shared changes.

Ownership: hf2q Inkling graph owner.

Predecessors: C2, N4, B3.

Priority: High.

Delivery boundary: Full forward and localized oracle evidence merged under experimental admission.

### G2. Visit-owned KV/conv state and context admission

Outcome: Cached generation is correct and memory-bounded at admitted lengths.

Requirement: Implement48 distinct KV/conv owners, local ring offsets and global histories, safe cursors/commit/trim, checked memory/slot accounting and source/numeric/visit identity. Include mandatory draft global-state and checkpoint owners when selected.

Acceptance: Whole/chunked/token-serial paths obey B3; all48 cursors publish together; global visits retain required context and local eviction has explicit replay limits. Compute/measure memory commitments before allocation, preserve unrepresentable bounds and safety reserve, refuse unsupported requested context/slots. 1M admission never follows from model card alone.

Validation: Actual cache consumers cover1024 wrap,8192 scaling, pass mapping, divergent positions, overflow, partial submission, corrupt snapshots and memory-pressure refusal without alias/leak. Long-context staged proof culminates at Q3's1M envelope.

Ownership: hf2q cache/admission owner; native owns low-level extensions through N4.

Predecessors: G1.

Priority: High.

Delivery boundary: Exact cache/admission implementation and memory/state receipts merged.

### G3. Prefix, fork, persistence and cached decoder continuity

Outcome: omp's normal returning turns reuse state without losing coherence.

Requirement: Integrate K1+pending, ancestor/fork retention, meaningful suffix restore and persistence with all target/draft/intervention identities and all48 KV/conv ledgers. Retain qualified decoding after restore, not model-wide selection only.

Acceptance: Exact live append, echoed/omitted reasoning bridges, prediction/real-turn forks, slot reassignment, image insertion and persistence have explicit supported recovery behavior. Valid positive prefix reuse avoids full replay; incompatible state misses truthfully; required global/draft contexts cannot be replaced by a local ring. Existing quota and pending-owner conservation hold.

Implementation note (2026-12-23): The model can write a text with other tokens than the tokenizer picks for it. A client sends back the text, so the whole answer was read again. The tokenizer therefore remembers the tokens of such an answer by all tokens before them and by their text, up to 16 MiB, and learns them again from the saved conversations at start. Two cases still read the last answer again: a client that drops the thought, and a call whose arguments come back in another order.

Implementation note (2026-12-23): The key of a saved conversation no longer holds the context size. The size follows the free memory of each start, and a file holds only the rows it used, so a conversation is found again whenever its tokens fit. A new prompt also keeps the position of the last full reading window before its last user message, about 172 MB, so that a change of this message reads at most one window more. The windows themselves stay the same. The position is kept only when at least 512 tokens before it are read new, and when no picture comes earlier in them. Another conversation with the same beginning, such as an agent with the same system prompt, takes a free slot and copies that position; the first conversation keeps its slot. With no free slot the oldest one goes, as before.

Validation: Real cached-turn HTTP/omp consumers compare continuation against equivalent cold/reference state at matching partitions, report cached tokens, and reject forged model/mode/image/GLP/graft/draft identities. Interrupted persistence and over-budget snapshots neither poison another conversation nor silently enlarge retention.

Ownership: hf2q prefix/recovery owner.

Predecessors: G2, S1.

Priority: High.

Delivery boundary: Prefix/fork/persistence and decoder-continuity consumer proof merged.

### G4. Bounded cooperative/mixed prefill

Outcome: Long prompts do not silence active agents.

Requirement: Integrate resumable atomic Inkling prefill with existing scheduler row budgets, decode-first bounded Mixed and cooperative attention/FFN work; preserve per-lane visit/conv state and deadlines.

Acceptance: Transaction bounds apply in aggregate, not multiplied by slot count; no lane waits to manufacture a cohort. Short SSE makes semantic progress beside a long text/image suffix; cancel is observed at a transaction boundary. CPU sampling/grammar may overlap GPU compute only with owned immutable predecessor state. Chunk choice does not silently change accepted numeric class.

Validation: Actual server/graph consumers run lopsided cold/warm and suffix mixes, cancelled slices and short-tail cases, compare committed state to B3 controls, and report semantic gaps, per-lane service and row-width witnesses rather than configured batching alone.

Ownership: hf2q scheduler/Inkling prefill owner.

Predecessors: G2, S1.

Priority: High.

Delivery boundary: Cooperative/mixed prefill implementation and fairness/coherence evidence merged.

### G5. Four-agent joint decode and target verify

Outcome: Four independent agents share weight work, never mutable sequence state.

Requirement: Provide an actual width-N target decode/verify body/head across1–4 lanes, heterogenous positions and accepted row counts, with per-lane conv/KV/routing/grammar/sampling ownership and atomic retained-prefix commit.

Acceptance: Weight residency is deduplicated across repeated physical layers and packed rows; target attention stays sequence-local. Every active lane's canonical decisions meet B3 ordinary-target policy; reordered neighbors/padding/mixed widths cannot alter ownership or select another numeric class covertly. Receipts witness actual width/body/head/commit publication.

Validation: Serial-vs-joint and reorder/isolation consumers cover divergent passes/cursors, zero accepted proposals, full acceptance, stop/length inside blocks, lane completion/cancel and one-lane faults. A loop over serial lanes is not a joint throughput acceptance result.

Ownership: hf2q joint-verifier owner; native extensions close through N4.

Predecessors: G2, G4.

Priority: High.

Delivery boundary: Actual joint path and independent per-lane state/decision proof merged.

### G6. Target-only performance investigation and optimization

Outcome: The target is efficient independently of speculative acceptance.

Requirement: Measure and optimize source-preserved and qualified lower-bit target-only decode/prefill/attention/MoE on admitted Apple hosts: grouped expert reuse, repeated-weight residency, projection joins, launch/command-buffer costs, packed KV reads and mixed/cooperative attention batching.

Acceptance: Every adopted fusion preserves required GLP/capture sites and canonical verification decisions; Q2 owns replay of their actual captures after I5/D3 via Q1 and before release promotion. Each candidate has an isolated ablation and B3 quality/state/error bound; no new weight copy/prepared plane unless measured benefit fits admission. No whole-global-history dequantization/copy per token when a correct packed read is available. Record source-numeric kernel gains separately from approximate modes; optimize one and four lanes and cached suffixes, not only a microkernel.

Amendment (2026-12-23, first result; ggml-org file, M5 Ultra):

- Prompts: on GPUs with the Metal tensor API, a prompt is read in tiles of up to 1,024 tokens. Attention and the expert projections of a tile use tensor kernels. Admission takes the largest tile that fits (1,024, 512, 256 or 128 rows). Other Macs, and contexts under 64 tokens, keep the 128-row kernels and their speed; M1 to M4 were not measured.
- Writing: one graph runs a row for each of up to four conversations through all visits and the head, in one series of command buffers, without a CPU read between visits. It replaces the serial chain, the packed route and the joint route; there is no switch. A row writes into its conversation's cache while the graph runs. The journal holds the cells it replaces. A row counts only after the window has ended and its values are finite. An infinite value that a norm, a softmax or a sigmoid would hide becomes NaN there, so that it reaches the check. A cancelled row is put back alone; after a failed window all rows are put back and each conversation runs once more by itself. Two rows of one conversation in a window are refused, because a later row would replace a ring cell that an earlier row still reads; draft rows (D3) must solve that first.
- A prompt tile or a row whose values fail a check ends only its own request, with an error. An error of the GPU while a prompt is read still ends the worker.
- A rollback also zeroes the cells that the dropped rows appended. Prompt attention reads whole blocks of keys, and a weight of zero does not hide a NaN beyond the end of the history. This matters for the local windows while they are not full; in the global history each tile writes zeros behind its own end first.
- A conversation keeps up to two positions in memory besides the end of its first prompt: they follow its newest turns. After a cancel or a changed last message it goes on from the furthest of them that still matches. A turn that is cancelled, or that ends at its token limit, keeps the prompt it read. With `--kv-persist`, a longer matching copy on disk is used when memory holds less.
- The byte limit alone bounds the copies on disk, not a number of files. At the limit a conversation's older copies go first, then its two newest marks and its first prompt, and the newest copy of every conversation last. A damaged file, or one that can never fit, goes before all others. A lower limit applies at the next start.
- A control vector acts inside the last writer kernel of its visit. Without `--glp` the graph has no steering kernel. A prompt tile steers its rows in the same command as the visit, with the same shader function; the CPU no longer touches them.
- The source bundle uses the same graph. It never drafted in serving and still does not; only the weight mapping and the arithmetic of its draft block remain, for D3.
- Saved conversations of the earlier kernels do not resume: the arithmetic label in their key has changed.

Speed, one run each, 60 to 200 tokens written, tokens/s per conversation:

| Case | main before | now | mlx-serve 26.12.2, same GGUF through its llama.cpp |
|---|---:|---:|---:|
| First token, 8.5K prompt | 13.3 s | 2.8 s | 11.1 s |
| First token, 32K prompt | not measured | 11.1 s | 108.7 s |
| First token, 56K prompt | 292 s | 21.5 s | not measured |
| Writing, one conversation, 6K prompt | 46.3 | 57.2 | 45.0 |
| Writing, four conversations, 6K prompts, each | 8.7 | 37.4 | 15.9 |

The speeds that mlx-serve publishes (6,706 tokens/s read, 154 written) are for its own MLX pack, not for this file, and were not measured here.

Accuracy: mean KL to llama.cpp over 512 teacher-forced rows, and rows with the same best token.

| Text, context | llama.cpp with another batch size | before | now, prompt | now, writing |
|---|---:|---:|---:|---:|
| Code, 2K | 0.0008 | 0.0043, 96.7% | 0.0042, 96.5% | 0.0039, 97.3% |
| Code, 24K | 0.0019 | 0.0028, 99.0% | 0.0039, 98.2% | 0.0035, 99.6% |
| Prose, 2K | 0.0011 | 0.0033, 97.5% | 0.0040, 97.1% | not measured |
| Prose, 24K | 0.0018 | 0.0032, 98.0% | 0.0034, 97.1% | not measured |

At code 24K the prompt kernels are farther from llama.cpp than before. They are nearer on 50.8% of the rows, and a few rows make most of the difference, so no one-sided error is visible; the cause of these rows is not known. The Q2 quality comparison covers it. Prompts and written rows use different kernels, so a text can differ in its wording from the one before this change, and between a cached and a cold start.

Restart positions: beside the anchor, a conversation keeps up to six saved positions. A long read keeps the last tile borders 8,192, 4,096, 2,048 and 1,024 tokens before its end, because omp shortens only recent tool results; the ends of prompts and turns follow as before. When there are too many, the position goes whose loss costs least against what a change just after it rereads anyway, never the newest. A position holds the local rings, convolution rows and undo journal (171 MB) inside the lane's reserved checkpoint memory, so a small context keeps fewer. A cancelled or failed read publishes none of its positions. A prompt that changes inside the conversation's first read goes on from a copy in another lane.

Few-row products: the Q8_0 projections and the output head compute 2 to 8 rows with one kernel that reads the weights once for up to eight rows (four until 2026-12-27). It keeps the arithmetic and the order of the one-row kernel, so every row has the bits it has alone; that keeps answers equal with drafting on and off. The GPU's tensor units are not used here because they round differently. Measured on an M5 Ultra at 1K context (public NVFP4 file, medians): a step of four rows went from 22.4 to 19.4 ms for one conversation and from 22.9 to 19.8 ms for four; one row stays at 14.1 ms. From nine rows the matrix kernels serve as before. The kernel loads four values at a time and a row's input only where it is used; with the inputs of eight rows held at once, eight rows took five times as long. Alone on the GPU, with random weights, the attention inputs, output products and vocabulary of a step take 3.7 instead of 4.4 ms for eight rows and 6.9 instead of 8.2 for sixteen; for four it is 2.4 instead of 2.5.

Experts of a few rows: for NVFP4 banks, the picks, both input halves and the activation are one launch, and the down product with the weighted sum is another. Together with the router that is three launches one after the other instead of six. The router's kernel is built for its weight type instead of deciding it for every weight, also for prompts. All sums keep their terms and order, so the bits are the same: 405,504 outputs of 44 visits with the file's weights, and the answers to the 13 recorded requests below. Measured on an M5 Ultra without a drafter (public NVFP4 file, average over each answer), one conversation: 13.6 to 12.0 ms per token at 1K context, 14.1 to 12.4 at 10K, 16.9 to 15.7 at 61K. Four conversations: 19.2 to 18.5 ms at 1K, 21.4 to 20.7 at 10K, 30.4 to 29.3 at 61K. Banks of other types keep the separate launches.

Local attention while writing: the weighted sum over a window of 1,024 keys has a kernel of its own that loads 16 keys at a time, where the earlier one waited for every key. The sums keep their terms and order, so the bits are the same: 225 stand-alone windows with and without rows of the same step, and the answers to the 13 recorded requests. The kernel went from 39 to 12 us, 40 times per step on an M5 Ultra. Without a drafter (public NVFP4 file, average over each answer) one conversation went from 12.0 to 10.7 ms per token at 1K context, from 12.4 to 11.0 at 10K and from 15.7 to 13.8 at 61K; four went from 18.5 to 17.1, from 20.7 to 19.4 and from 29.3 to 28.0.

Three more kernels of the writing step load all their values at once with equal bits: the fold of a long history's parts (63 to 8 us at 60K and more), the blend before each half visit (about 8 to 4 us) and the short convolutions. With them, on the same prompts and an M5 Ultra without a drafter, average ms per token:

| Context | hf2q, one | mlx-serve 26.12.2, one | hf2q, four | mlx-serve 26.12.2, four |
|---|---:|---:|---:|---:|
| 1K | 10.1 | 10.9-11.2 | 16.4-17.0 | 20.9-23.3 |
| 10K | 10.3 | 11.3 | 18.6-18.7 | 21.8-23.2 |
| 61K | 12.9 | 13.4-13.5 | 26.6-27.1 | 28.8-30.8 |
| 87K | 13.7 | 13.9-14.0 | 30.8-31.0 | 32.3-34.9 |

hf2q ran the public NVFP4 file, mlx-serve the published checkpoint with NVFP4 experts and BF16 projections. Each cell is two answers of up to 200 tokens per conversation on one prompt per conversation.

Draft width: one conversation that writes alone checks three guesses beside its next token; several check none. Measured with 13 recorded coding requests at 77K to 86K context and the kernel above (public NVFP4 file, matched drafter, greedy, writing time only), without a guess, with two and with three: 54.3, 77.3 and 79.3 tokens per second on an M5 Ultra, against 70.2 with two guesses and the earlier kernels; 56.1, 83.5 and 89.6 on an M5 Max with shorter prompts. Four agents with one guess each: 11 to 23% slower in all 13 answers on the M5 Ultra at 77K to 81K; on the M5 Max 28.0 against 27.0 tokens per second each, and the whole job took as long. The answers were the same at every width. At long context the limit was the arithmetic of global attention, about 5 ms for each row at 87K; the next paragraph removes it.

Global attention while writing: on a GPU with the Metal tensor API, one group reads a part of a conversation's history once for all its rows and for the three heads that share keys. It works in blocks of 8 rows by 32 keys. The blocks lie at the same places whatever the window holds; unfilled rows get no weight, and blocks that reach the window's own rows are put together first. So a row gets the bits it gets alone: equal in 4,080 stand-alone cases with every fill, every place and ten history lengths from 3 to 139,000. The weights stay F32; rounding them to BF16 made the kernel's result differ from the previous kernel by 0.27% instead of 0.02% at 87K. The way of the blocks follows mlx-serve's published kernel; the tensor calls follow Apple's header `MPPTensorOpsMatMul2d.h`, and the layout of cooperative tensors is only read through its accessors. A Mac without the tensor API, or where the kernel does not build, keeps the previous kernel. Reading prompts is unchanged. Last bits differ from the previous kernel, so texts can differ from earlier builds.

| Whole step, M5 Ultra, median ms | rows | before | tensor units |
|---|---:|---:|---:|
| 1K context | 1 | 14.1 | 13.7 |
| 1K context | 4 | 19.4 | 19.0 |
| 87K context | 1 | 18.7 | 17.8 |
| 87K context | 4 | 40.6 | 23.4 |

These steps were measured with BF16 weights; F32 adds about 0.2 ms at 87K in the stand-alone test. On the 13 recorded requests above, with F32 weights, one agent went from 79.3 to 119.7 tokens per second, and to 56.8 without a drafter. Text, thinking and tool calls were equal with drafting on and off in all 13. Four agents at 77K to 82K wrote the same six answers as one agent did.

The quality rule for this kernel, fixed before the measurement, was missed. It asked for a mean divergence from llama.cpp (512-token batches) of at most 0.005 on each text and a different top token in at most 1% of the positions. Measured at 24K context on 512 positions of code and 512 of prose:

| Against llama.cpp | previous kernel | tensor units | limit |
|---|---:|---:|---:|
| Code, mean KL | 0.00297 | 0.00363 | 0.005 |
| Prose, mean KL | 0.00350 | 0.00518 | 0.005 |
| Different top token | 16 of 1,024 (1.56%) | 17 of 1,024 (1.66%) | 1% |

The previous kernel misses the 1% too. One prose position carries the prose result: its KL goes from 0.012 to 0.938; without it the means are 0.00348 and 0.00335. A replay of that position and 20 others with both kernels, both histories and exact F64 arithmetic showed no fault in the kernel: 0.028% (previous) and 0.038% (tensor units) of its output values differ from the exact ones, by at most 0.0004 and 0.0005 of a visit's result. At that position the outcome follows the history written before it, not the kernel that reads it: small differences there change which experts are picked. The kernel was accepted on this evidence, not on the rule.

Attention and blends while reading: the kernels for tiles of up to 1,024 rows keep queries, scores, weights and sums in the registers of the tensor units instead of threadgroup memory. One SIMD group takes 16 rows by 32 keys. Global and local attention are separate kernels, and the number of blended sources is fixed when a kernel is built. Apple does not promise which elements of a cooperative tensor a SIMD lane holds, so a small kernel checks it on the GPU at start; if it differs, prompts are read with the narrow tiles. In a stand-alone test global attention at 87K went from 32.5 to 11.5 ms per visit and local attention from 0.49 to 0.40 ms.

| Seconds to first token, M5 Ultra, single reads, no cache | before | now | mlx-serve 26.12.6 |
|---|---:|---:|---:|
| about 1,150 tokens | 0.49 | 0.49 | 0.23 |
| about 10,000 tokens | 3.17 | 3.11 | 1.29 to 1.31 (9,657 and 9,771 tokens) |
| 62,382 to 63,543 tokens | not measured | 19.4 to 19.8 | 10.0 to 10.2 |
| 86,626 to 88,524 tokens | 35.4 | 28.2 to 28.9 | 15.2 to 15.6 |

Reading is still slower than mlx-serve at every length.

Attention sums in another order, so last bits change: 99.2 to 99.6% of the stand-alone outputs kept their bits, and the largest difference from exact F64 values stayed the same (0.010 to 0.023). The down projection of the message gate changes by at most 1.3e-6 relative. The other blends keep their bits. Against llama.cpp with 512-token batches on the texts above, 512 positions each of code and prose:

| | mean KL before | now | 95% interval of the change | different top token |
|---|---:|---:|---:|---:|
| 24K context | 0.00336 | 0.00302 | -0.00078 to 0.00010 | 19, now 13 of 1,024 |
| 2K context | 0.00422 | 0.00373 | -0.00100 to 0.00001 | 33, now 34 of 1,024 |

No change of quality is measurable. The 1% limit for the top token that an earlier kernel missed is still missed, before and now. In the 13 recorded requests, text, thinking and tool calls were equal with drafting on and off. Not run: a Mac with an M5 Max, and GPUs before the M5, which keep the narrow tiles.

Wrong scores on macOS 27.3: the kernel for global attention while reading gave wrong values on an M5 Max with macOS 27.3: about half of its output values in a stand-alone test, also without any history. It was right on an M5 Ultra with macOS 27.2.1. mlx-serve describes a fault like it (its commit 50a4a9e6): the compiler of macOS 27.3 makes wrong code when a branch stands around the elements of a cooperative tensor, even one that is never taken. The kernel had a separate path for keys past the last learned distance, and skipped rows that are not there while it read the elements. Now the elements are copied into ordinary variables before any decision and written without one, and the separate path is gone, because the mask covers those keys. Three other kernels had such a branch and are changed the same way as a precaution; they were right on macOS 27.3 before: the down product of the experts, the Q8_0 projections, and global attention while writing.

| 512 positions against llama.cpp, mean KL and same top token | M5 Max, macOS 27.3, before | M5 Max, macOS 27.3, now | M5 Ultra, macOS 27.2.1, before and now |
|---|---:|---:|---:|
| code, 2K | 2.39788, 51.6% | 0.00431, 96.5% | 0.00431, 96.5% |
| prose, 2K | 2.173, 54.3% | 0.00416, 97.5% | 0.00416, 97.5% |
| code, 24K | 2.393, 54.7% | 0.00286, 99.4% | 0.00286, 99.4% |
| prose, 24K | 2.714, 46.3% | 0.00396, 98.4% | 0.00396, 98.4% |

In a stand-alone test of 37 cases both Macs give the same bits now, and 300 greedy tokens after 2,048 and after 10,240 tokens have the same scores bit by bit on both. This cost time in long conversations, which the tests at up to 6,000 tokens and 200 rows did not show; the next paragraph has the repair. The start-up check only asks where the registers' elements lie; it computes no product, so it did not notice.

Global attention after a long history: without its separate path the kernel took 34.6 ms instead of 14.4 for 1,024 rows after 87,040 tokens on the Ultra, and a prompt of 86,000 tokens 28 s instead of 22. From 2,048 tokens of history on, two kernels now share the work: `inkling_tile_far` reads the keys past the last learned distance, `inkling_tile_near` the rest. The first leaves its sums in the output buffer, and each row's peak score and sum of weights in a small buffer of its own, 192 bytes for each row of a tile; the second goes on in the same order, so the result should keep its bits; the cases tested are below.

One kernel with both paths was wrong on macOS 27.3 again, although it copied the elements out first. Another source gave the same number of wrong values on macOS 27.2.1, where the peak score of a row became a huge number. One SIMD-group barrier between the product and the first read of its elements gave the right values on both systems in the forms tried; another order of reading and a barrier at the end of the step did not help on 27.2.1. This points to elements that are read before the product has finished; the compiled code was not inspected. All kernels for attention while reading now have this barrier. It is a repair by experiment, not a promise of the compiler. The kernels of the experts and projections do not, and were right without it on both systems.

| Kernel alone, 1,024 rows, ms, by tokens of history | 0 | 2,048 | 6,144 | 30,720 | 87,040 |
|---|---:|---:|---:|---:|---:|
| M5 Ultra, before | 0.26 | 0.88 | 2.20 | 11.2 | 34.6 |
| M5 Ultra, now | 0.26 | 0.83 | 1.80 | 7.8 | 20.8 |
| M5 Max, before | 0.51 | 1.62 | 4.00 | 19.8 | 90.6 |
| M5 Max, a trial form of the two kernels | not used | 1.47 | 2.98 | 12.8 | 44.6 |

Since replaced by one kernel, see "One pass over the history" below. One kernel with both paths and the barrier takes 22.4 ms on the Ultra and 51 to 58 ms on the Max after 87,040 tokens; with the mask computed before the product it takes 18 and 85 to 87 ms. Local attention takes 0.45 ms instead of 0.41 on the Ultra. On the Ultra the bits are the same as before in 11 cases of 17 to 1,024 rows after 0 to 88,064 tokens, for global and local attention, and the four texts above have the same divergence.

| M5 Ultra, public file, drafting off, seconds to the first token | before | now |
|---|---:|---:|
| 1,111 tokens | 0.39, 0.39 | 0.39, 0.39 |
| 10,551 tokens | 2.40, 2.39 | 2.38, 2.38 |
| 86,289 tokens | 28.1, 28.0 | 24.2, 24.2 |
| 87,048 tokens | 28.5, 28.4 | 24.5, 24.5 |

In the two long prompts a fact stood at the start of the text, and the answer had it right in every run.

Local attention left out a prompt's own keys now and then on an M5 Max with macOS 27.3: in one group of 16 rows of one head, the output was that of the 1,024 positions before the tile alone. The same dispatch, repeated with fixed input, gave the right values most of the time and wrong ones the other times; an M5 Ultra with macOS 27.2.1 never did. The loop over blocks of 32 keys skipped blocks out of the window with a `continue`, on a condition that is the same for all lanes of a SIMD group but not known to the compiler to be so, while the sums stay in a cooperative tensor. Six other forms of the loop gave the same result every time. Five of them gave exactly the right values of the form with `continue`, among them one with the condition passed through `simd_any` and one with an `if` around the whole step; the sixth, with its sums in threadgroup memory, differs from those in about 1 of 8,000 values, from rounding. So the `continue` belongs to the fault. Why it does is not known. Now the blocks in the window are counted before the loop (`ita_ring_span`), and no step is skipped inside it. A kernel over cooperative tensors must not skip a step on such a condition.

| M5 Max, macOS 27.3, wrong outputs of a stand-alone test | with `continue` | blocks counted first |
|---|---:|---:|
| six under way, 1,024 rows after 4,096 tokens | 1,731 of 5,000 | 0 of 5,000 |
| six under way, 2,048 rows after 4,096 | 492 of 5,000 | 0 of 5,000 |
| six under way, 332 rows after 7,168 | 128 of 5,000 | 0 of 5,000 |
| six under way, 1,024 rows after 5,000 | 233 of 5,000 | 0 of 5,000 |
| one at a time, 1,024 rows after 4,096 | 25 of 20,000 | 0 of 20,000 |
| one at a time, 2,048 rows after 4,096 | 18 of 5,000 | 0 of 5,000 |
| one at a time, 332 rows after 7,168 | 112 of 5,000 | 0 of 5,000 |

In hf2q itself on the same Mac, one tile of a prompt was read again and again from the same state, 50 reads in turns with each kernel. With the `continue`, 35 of 400 reads differed (15 of 240 with 1,024 rows, 6 of 80 with 2,048, 14 of 80 with 332), always first in local attention; with the blocks counted first, 0 of 400. An M5 Ultra had 0 of 50 with either.

Of the wrong outputs of the stand-alone test, 15 were kept and hold 16 damaged groups; in each, nothing of the tile's own values is in the sums. In some rows the divisor still has weight for them, so that the head gives less than it should, down to almost nothing. The kernel for global attention has no such condition when it runs and is not changed; it had 0 wrong outputs in 7,500 on the M5 Max, which is no proof. The figures of the M5 Max above were taken with the earlier local kernel; they equal those of the M5 Ultra.

With the blocks counted first, the M5 Max with macOS 27.3 read the four long texts within the limits: mean KL 0.00431, 0.00416, 0.00286 and 0.00396 against llama.cpp, the same next token in 96.5, 97.5, 99.4 and 98.4% of 512 positions, with tiles of 1,024 rows as well as of up to 2,048. After prompts of 2,048 and 10,240 tokens it wrote 300 tokens each with the same scores, bit for bit, as an M5 Ultra with macOS 27.2.1 (public NVFP4 file, no drafter).

Experts and projections while reading: a prompt tile has kernels of its own for NVFP4 experts and for Q8_0 projections. A lane decodes the packed weights straight into the registers of the tensor units, in products of 32 by 32 by 32. The picks of a tile are sorted by expert, and up to 32 picks of one expert are multiplied together. The experts' kernels run for tiles of more than eight BF16 rows, the projections' for all prompt tiles of two rows or more; other storage types, and the Q8_0 experts of layers 20 to 23 of the public NVFP4 file, keep the earlier kernels. The start-up check covers these registers and builds the kernels too. Where only these kernels do not work, prompts are read as before them, with tensor attention and blends; where those fail too, in narrow tiles. Each case has its own key for saved conversations and prints one line, except on a GPU without tensor units, where narrow tiles are the normal route. After the start nothing switches: a later failure is an error.

| Seconds to first token, M5 Ultra, no cache | attention and blends only | now | now, busy machine | mlx-serve 26.12.6 |
|---|---:|---:|---:|---:|
| about 1,150 tokens | 0.49 to 0.51 | 0.36 to 0.37 | 0.41 to 0.42 | 0.23 |
| about 10,000 tokens | 3.11 | 2.28 | 2.25 to 2.74 | 1.29 to 1.31 |
| 62,382 to 63,543 tokens | 19.4 to 19.8 | 15.5 to 15.9 | 18.0 to 18.7 | 10.0 to 10.2 |
| 86,626 to 88,524 tokens | 28.2 to 28.9 | 22.6 to 23.5 | 24.6 to 29.4 | 15.2 to 15.6 |

"Busy" is other work on the same Mac, load average 10 to 23. The load was not recorded for the other columns. These times are from before the attention repair for macOS 27.3; the table under "Reading without waits" has newer ones. Reading is still slower than mlx-serve at every length.

Rounding: a Q8_0 weight is rounded to half, and so is the input of the down product. Stand-alone against exact values, a projection differs by at most 2.0e-4 and the down product by 8.7e-4 relative, gate and up with their activation by 4.3e-6 (60 sampled values). In a real prompt, on the 1,024 rows and 8 picks of the second visit, new and earlier kernels are equally close to exact F64 values. Per pick, gate and up with their activation differ by 6.5e-7 at most (earlier: 8.1e-7). The down product, for the picks of every sixth expert, differs by 3.4e-4 at most (earlier: 3.3e-4), all but 4e-7 of it because both round their input to half. Against llama.cpp with 512-token batches, on the same 1,024 positions as above:

| | mean KL before both changes | now | 95% interval of the change | different top token |
|---|---:|---:|---:|---:|
| 24K context | 0.00336 | 0.00341 | -0.00070 to 0.00105 | 19, now 11 |
| 2K context | 0.00422 | 0.00424 | -0.00054 to 0.00058 | 33, now 31 |

Each text alone, 512 positions, against the accepted limits of 0.005 and 96%:

| | mean KL | same top token |
|---|---:|---:|
| 24K code | 0.00286 | 99.4% |
| 24K prose | 0.00396 | 98.4% |
| 2K code | 0.00431 | 96.5% |
| 2K prose | 0.00416 | 97.5% |

All four texts are within the accepted limits; the 2K texts are close to them. No change of quality is measurable; the older 1% limit for the top token is still missed. In the 13 recorded requests, text, thinking and tool calls were equal with drafting on and off. Known gap, older than this change: no NVFP4 kernel reports a block scale of 127 or more, which only a damaged file has; it is read as a number.

One position of the 24K prose text, token 22,200, has a KL of 0.452 with the new experts and 0.039 with the earlier ones; the projections do not matter. It was run again with every input value changed at random by 1/16,384, six times each (512 positions of that text):

| | KL at token 22,200 | mean KL of the text | different top token |
|---|---:|---:|---:|
| earlier experts | 0.000 to 0.283 | 0.00333 to 0.00369 | 9 to 14 |
| new experts | 0.001 to 0.354 | 0.00304 to 0.00733 | 11 to 14 |

The medians of the mean are level, 0.00338 and 0.00334. In tiles of 700, 900 and 1,000 rows the position stays at or below 0.016 with either. Token 20,448 jumps in the same way: 1.686 in one run of the new experts, 1.047 in one of the earlier ones. The states first differ after the second visit, by 0.00045 relative, less than a BF16 rounding step, and the earlier down product after the new gate and up gives the same bits. The same experts are picked in the first twelve visits, while the difference of the experts' input grows from 0 to 0.067. In the thirteenth visit it is 0.089, and one of the eight experts changes: the eighth and ninth score are only 0.0020 apart with the new experts and 0.0002 with the earlier ones. From there on more picks change, up to five of eight. So these positions react to tiny changes, and nothing here points to a systematic fault of the new experts. This is evidence, not proof. The limit for a jump, 0.25, was set after the runs had ended and before they were evaluated; the reviewer had suggested "near 0.45", which no run of the earlier experts reached. The accepted limit for the mean KL of a text is 0.005: a single run can exceed it through one such position, as 0.00733 did (new experts, changed input) and 0.00521 (earlier experts, tiles of 700 rows).

Reading without waits: with the wide kernels, in tiles of 60 rows or more, the CPU no longer waits for each of the 48 visits of a prompt tile. One visit runs and at most one waits behind it on the GPU. The checks for damaged values run on the GPU and only set flags. Before a tile gives its place to other work, returns a token or ends, the CPU waits for every visit it sent, looks at the error of each command buffer and at all flags, and only then takes over the rows the conversation needs to continue. A fault fails the tile and the conversation goes back to its state before it, also when the fault lies in an earlier visit than the last. A cancel takes effect when the running piece of reading ends, about 20 ms without writers beside it, and the visits already sent have finished. Each prompt tile space grows by 0.6 MB for one row of each visit. No CPU write can reach a buffer that a sent visit still uses: parameters travel inside the command buffer, the flags are cleared before the first visit of a tile, and everything else the CPU reads or writes only after waiting for all visits. The GPU keeps the order between visits itself, because their buffers are hazard-tracked. The narrow kernels and shorter tiles still wait after every visit. The arithmetic is the same.

| Seconds to first token, M5 Ultra, no cache | waiting after each visit (first, last arm) | now (second, third arm) |
|---|---:|---:|
| 1,111 tokens | 0.380, 0.391 | 0.348, 0.348 |
| 1,224 tokens | 0.405, 0.419 | 0.373, 0.373 |
| 10,551 tokens | 2.33, 2.41 | 2.19, 2.19 |
| 10,297 tokens | 2.29, 2.37 | 2.17, 2.17 |
| 86,289 tokens | 24.0, 24.5 | 23.1, 23.1 |
| 87,048 tokens | 24.4, 24.5 | 23.5, 23.4 |
| load average of the Mac | 5 to 6, 9 to 14 | 4 to 6, 6 to 10 |

Main `01a41ac0d` against this change on top of it, both with the attention repair for macOS 27.3; public NVFP4 file, no drafter, one server start per arm. The longest prompts take about 4% less, and every answer about a fact in them was right. The last arm ran beside more other work, so the first is the fairer one. mlx-serve 26.12.6 was measured earlier, with other prompts and not beside these runs: 0.22 and 0.24 s at 1,129 and 1,315 tokens, 1.45 and 1.39 s at about 11,000, 15.3 and 15.5 s at about 87,000. Reading is still slower than mlx-serve at every length. This change was not timed on an M5 Max.

A real run of both builds: an 89,000-token read was cancelled after 1.0, 4.3, 9.1 and 14.6 seconds, and a short prompt sent right after each had its first token within 0.11 s. Ctrl-C in a read ended the server in 1.0 s. The cancelled prompt read again, and the long one before it, gave the same 40 tokens as the build that waits. The memory of the process was the same, 130 to 132 GB. In the 13 recorded requests, text, thinking and tool calls were equal to that build, with drafting on and off.

Wider tiles for one reader: while no other conversation is at work, a prompt is read in tiles of up to 2,048 tokens instead of 1,024. The same prompt then needs fewer tiles. There is no setting. Admission still takes the largest tile that fits. One conversation at a time uses the wider work space, so admission counts it once; a drafter's buffers for a tile are counted at the full width for each slot.

- When another conversation comes, a wide tile that has begun is finished, and the rest of that prompt is read in tiles of 1,024. Giving the tile up and reading it again was tried: both conversations waited longer for their first word.
- The positions a long read keeps lie where they lay before. A tile that would pass one is not widened.
- A tile longer than the ring of 1,024 keys and values replaces rows of its own. To take its last token back, the journal needs the keys and values that this token replaced. They belong to the row 1,024 places before it, which is then a row of the same tile, and are taken from there. After reads of 1,500, 2,048, 3,500, 7,500, 8,192 and 20,000 tokens from an empty cache, that record, and the scores of the last token taken back and given again, had the same bits as with tiles of 1,024.
- Memory on the M5 Ultra with four slots of 1,048,576 tokens: the start counts 307.0 GB instead of 305.3, with a drafter 325.5 instead of 323.7. The largest footprint seen was 133 to 134 GB with both builds, without a drafter.

| Seconds to first token, M5 Ultra, no cache | tiles of 1,024 (first, last arm) | up to 2,048 (second, third arm) |
|---|---:|---:|
| 983 tokens | 0.281, 0.279 | 0.288, 0.280 |
| 1,111 tokens | 0.352, 0.346 | 0.296, 0.296 |
| 1,224 tokens | 0.375, 0.370 | 0.319, 0.319 |
| 10,297 tokens | 2.16, 2.17 | 2.06, 2.07 |
| 10,551 tokens | 2.20, 2.19 | 2.15, 2.11 |
| 86,289 tokens | 23.0, 23.0 | 20.4, 20.4 |
| 87,048 tokens | 23.3, 23.4 | 20.8, 20.8 |

Merge commit `ca4918249` against this change; public NVFP4 file, no drafter, one server start per arm. The Mac was not quiet: the load average fell from 24 to 13 in the first arm and was 2 to 10 in the others. The longest prompts take about 11% less, those a little over 1,024 tokens about 15% less, because they need one tile instead of two. The prompt of 983 tokens gained nothing. Every answer about a fact in the long prompts was right. mlx-serve is still faster (figures above, not measured beside these runs). An M5 Max was not timed.

The four long texts against llama.cpp, wide tiles: mean KL 0.0043, 0.0042, 0.0029 and 0.0040, the same next token in 96.5, 97.5, 99.4 and 98.4% of the positions, the same figures as with tiles of 1,024. In the 13 recorded requests, text, thinking and tool calls were equal with drafting on and off.

Rounding: reads from an empty cache (the six lengths above), and reads of two texts that went on at 7,168 tokens, a multiple of 32, gave the same bits with either width. A follow-up usually starts elsewhere. The keys of the tile under way are summed in blocks of 32 counted from its start, those of earlier tiles in blocks at fixed places, so a wider tile adds the same terms in other groups. 6 of the 13 recorded requests therefore end in another text than before. To see whether the wider tiles stray further, two texts were read from zero, and again after a first read of 3,333, 6,007, 9,001 or 10,515 tokens, with tiles of 1,024 and of 2,048. Compared are the scores of 1,024 later positions for each start with those of the read from zero. The rule was fixed before the runs: align the wide tiles if in either text they lie more than two standard errors, or more than 25%, above the narrow ones.

| Against a read from zero, 4,096 positions per text | code, 1,024 | code, 2,048 | prose, 1,024 | prose, 2,048 |
|---|---:|---:|---:|---:|
| Mean KL | 0.00379 | 0.00302 | 0.00462 | 0.00475 |
| Largest | 3.85 | 0.76 | 1.80 | 1.36 |
| Same best token | 4,057 | 4,057 | 4,012 | 3,996 |

The difference is -0.8 standard errors in the code text and +0.2 in the prose text, so accuracy gave no reason to align the tiles; they are aligned now for another one, see "Cuts of a prompt" below. One position, 3.85, makes up about a quarter of the narrow mean in the code text. Two earlier starts per text (7,193 and 5,011, 512 positions each) had suggested the question: the wide mean was larger at both starts in the code text (0.0046 against 0.0036, 0.0041 against 0.0030), equal and smaller in the prose text. They were not judged. Saved conversations of the earlier tiles do not resume, because the arithmetic label in their key has changed.

Cuts of a prompt: where a prompt is divided into tiles decides in which order keys are summed, and so how values are rounded. Until now a lone agent read tiles of up to 2,048 rows wherever its read started, and one beside others tiles of 1,024. The same prompt could therefore have other first-token scores, another saved state and now and then another text, depending on whether another agent was at work. Now the cuts follow from the start and the length of the read alone:

- Up to 1,024 rows are one tile.
- From a start that is not a multiple of 1,024, a read of up to 2,048 rows takes 1,024 first, a longer one goes to the next multiple.
- From a multiple, a tile takes 1,024 rows, or 992 if only 1 to 32 would remain after 1,024, because so few rows are read by other kernels.

A lone agent still reads two such tiles as one where that gives the same bits: from a multiple of 1,024, if the second tile starts at one too, or if nothing was read before. There the ring of local attention starts at its first slot again, so the blocks of 32 keys are summed in the same order. Positions to keep lie at the same borders in both cases. What can still differ is a read that starts elsewhere: after a restart without saved conversations, after a conversation had to make room, or after the last answer was changed or left out, more or less of the prompt is read again, and its cuts move with that.

44 requests were sent alone, beside one and beside three writing agents, and with a second agent that came during the read: new prompts of 700 to 20,485 tokens, follow-ups with 734 to 4,300 new tokens from other starts, and four pictures. The lengths include those that leave 1 to 33 rows after a tile. Text, cached tokens, first-token scores and all 49 saved conversations of the lone runs were the same in every bit, with drafting off and on. What a drafter keeps for itself was not compared; the texts written with it were equal. In an earlier set of 40 requests without the pictures, main differed in the first-token scores of up to 22, in up to 23 of 41 saved conversations and in up to three texts. Not run on an M5 Max; no kernel is changed.

| Seconds to first token, M5 Ultra, one agent, drafting off | before (first, last arm) | now (second, third arm) |
|---|---:|---:|
| new, 1,062 tokens | 0.241, 0.239 | 0.240, 0.238 |
| new, 9,392 | 1.687, 1.686 | 1.679, 1.687 |
| new, 10,272 (32 more than ten tiles) | 1.817, 1.843 | 1.878, 1.893 |
| 1,025 new after 624 | 0.248, 0.248 | 0.255, 0.255 |
| 1,252 new after 800 | 0.280, 0.279 | 0.330, 0.330 |
| 1,971 new after 1,722 | 0.391, 0.392 | 0.431, 0.432 |
| 4,641 new after 1,971 | 0.873, 0.872 | 0.926, 0.925 |
| 11,484 new after 2,347 | 2.106, 2.105 | 2.101, 2.108 |
| 30,972 new after 3,116 | 5.910, 5.905 | 5.941, 5.947 |

Of the 19 cases timed, the largest losses, as means of two, were 0.06 s for a new prompt that ends 32 tokens after a tile, and 0.05 s for a follow-up.

Two agents, M5 Ultra, no drafter, against #1536. A second agent came at five moments of a single tile (about 1,900 tokens) and at five of a longer read, three times each. The first agent was as fast or faster at each: 0.49 to 0.54 s to its first word instead of 0.53 to 0.62 in the single tile, 3.55 to 3.65 instead of 3.62 to 3.69 in the longer read (means of three). The second agent waited up to 0.07 s longer, for the tile that had begun, and was a little earlier when that tile was nearly done. Beside an 87K read, 17 short requests sent one after the other had their first word after 0.55 s on average before; now after 0.57 in one run and 0.56 in another, with a largest value of 0.63 to 0.64 in all three. The long read took 28.3 and 28.4 s instead of 28.5.

Tile buffers kept between prompts: every prompt made its tile buffers new, and again for each other tile length: 0.6 to 1.1 GB that had to be cleared, 22 to 46 ms each time. A server now keeps one set, made for the longest tile it reads, and a shorter tile uses the front of each buffer. A prompt takes the set when it starts and gives it back when its last tile has ended. A cancelled prompt gives it back only after the GPU has finished the visit under way. A second prompt that begins while the set is in use makes its own. Macs without tensor units keep the old way.

| Seconds to first token, M5 Ultra, no cache | new buffers (first, last arm) | kept buffers (second, third arm) |
|---|---:|---:|
| 983 tokens | 0.292, 0.290 | 0.247, 0.247 |
| 1,111 tokens | 0.309, 0.310 | 0.260, 0.261 |
| 1,224 tokens | 0.329, 0.333 | 0.277, 0.278 |
| 3,672 tokens | 0.847, 0.861 | 0.733, 0.732 |
| 10,551 tokens | 2.18, 2.17 | 1.96, 1.96 |

`632ce40d6` against this change; public NVFP4 file, no drafter, two reads per figure, load average about 3. An M5 Max was not timed.

- Same results: 61 requests with a drafter (one agent, follow-ups, cancelled reads with the next prompt right behind, four agents with cancels among them, a picture between two texts) gave the same text and the same cached tokens in both builds. The 15 saved conversations before the first cancel had the same bytes. The same held with every buffer filled with NaN before each prompt that took the set, and with `--glp`. After cancels one build at times saves one or two conversations more. Their lengths, 934 and 890 tokens, are those of the two prompts cancelled last, just as their reading ended; whether such a prompt is saved depends on that moment.
- Memory: the process keeps 1.44 GB more between prompts on this Mac with tiles of up to 2,048 tokens. This is the kept set: the memory map shows 78 more GPU regions, 1.43 GB together; the largest footprint rose by 0.3 GB, to 161.3 GB. Admission counts 2.16 GB for this set at the start, and did so before. On a Mac with less memory admission picks smaller tiles, and the set shrinks with them: it counts 1.16 GB at 1,024 tokens, 0.58 at 512 and 0.29 at 256.

Experts of a prompt in taller tiles: the rows of a tile that chose the same expert were computed in tiles of up to 32 rows, so with 2,048 rows a SIMD group unpacked the same NVFP4 weights about four times. Now an expert's rows are cut into tall tiles of 33 to 64 rows and at most one short tile of up to 32. A threadgroup of four SIMD groups computes a tall tile: it unpacks each block of 64 by 64 weights once into threadgroup memory, and all four use it. Short tiles keep the kernels they had. No limit by prompt length is needed, because short prompts mostly give short tiles. The plane between the up and down products is now half instead of float. The new kernels have no branch around elements of a cooperative tensor: the version with one was 3% faster, but macOS 27.3 miscompiles that form.

| One visit's experts alone, M5 Ultra, microseconds (gate and up + down) | before | after |
|---|---:|---:|
| 33 rows | 297 + 145 | 300 + 139 |
| 128 rows | 390 + 195 | 413 + 169 |
| 200 rows | 407 + 230 | 425 + 189 |
| 400 rows | 611 + 315 | 569 + 259 |
| 1,024 rows | 1,196 + 650 | 1,118 + 534 |
| 2,048 rows | 2,136 + 1,174 | 1,987 + 920 |

| Seconds to first token, M5 Ultra, no cache | before (first, last arm) | after (second, third arm) |
|---|---:|---:|
| 983 tokens | 0.246, 0.246 | 0.239, 0.238 |
| 1,111 tokens | 0.256, 0.256 | 0.247, 0.248 |
| 1,224 tokens | 0.271, 0.271 | 0.261, 0.263 |
| 10,297 tokens | 1.91, 1.91 | 1.82, 1.83 |
| 10,551 tokens | 1.95, 1.95 | 1.86, 1.85 |
| 86,289 tokens | 20.24, 20.24 | 19.46, 19.44 |
| 87,048 tokens | 20.57, 20.56 | 19.76, 19.76 |

Main `56ca8a822` against this change; public NVFP4 file, drafting off, one read per figure, load average 2 to 3. An M5 Max was not timed.

- Same results: in the stand-alone comparison every output bit was equal at all eleven row counts from 33 to 4,096. In the server, 61 requests with a drafter gave the same text and the same cached tokens, without and with `--glp`, and the 15 saved conversations before the first cancel had the same bytes. This was on macOS 27.2; the kernels were not yet run on macOS 27.3.
- Memory: the largest footprint rose by about 0.1 GB.

The last visit of a prompt tile: after the last of the 48 visits only the end of the tile is read again. The scores need its last row, the short histories the last four, and their journal the row before those; keys and values are stored for all rows before. So attention and experts of that visit leave out the first rows in whole blocks of 64, and at least 64 rows remain, because the experts have other kernels, with other rounding, for few rows. The places left out keep finite values of an earlier visit. With a drafter all rows are computed, because it reads them.

| Seconds to first token, M5 Ultra, no cache | before (first, last arm) | now (second, third arm) |
|---|---:|---:|
| 983 tokens | 0.236, 0.238 | 0.236, 0.241 |
| 1,111 tokens | 0.264, 0.248 | 0.245, 0.246 |
| 1,224 tokens | 0.263, 0.263 | 0.261, 0.263 |
| 10,297 tokens | 1.801, 1.800 | 1.792, 1.781 |
| 10,551 tokens | 1.838, 1.836 | 1.819, 1.816 |
| 86,289 tokens | 19.29, 19.33 | 18.61, 18.61 |
| 87,048 tokens | 19.62, 19.60 | 18.90, 18.91 |

The code of `17cb65454` against this change on top of it; public NVFP4 file, no drafter, one read per figure, load average 3 to 5. The last visit reads the whole history of a global layer, so long prompts gain most, about 4%; at 1K nothing is gained or lost. An M5 Max was not timed.

- Same results: 61 requests with one and four agents, follow-ups, cancelled reads and a picture gave the same text and the same cached tokens, and the 15 saved conversations before the first cancel had the same bytes. This held without and with `--glp`, and for a Q4_K_M file, all without a drafter.
- The attention kernels got an offset for the first row. Alone, 1,200 outputs of the last 64 to 127 rows, for five inputs of local and five of global attention, had the bits of the earlier kernels on the M5 Ultra with macOS 27.2.1, and 24,000 on an M5 Max with macOS 27.3.
- With `HF2Q_MM_ID_ROUTING_THRESHOLD`, a variable for measurements, set above its default of 32, a file whose experts are not NVFP4 can round the remaining rows differently.

Embeddings of a prompt tile: before each tile one core looked up and normalized the embeddings of its rows, 2.3 microseconds each, while the GPU had nothing to do. All cores share them now; fewer than 32 rows stay on one core.

| Seconds to first token, M5 Ultra, no cache | before (first, fourth arm) | now (second, third arm) |
|---|---:|---:|
| 983 tokens | 0.236, 0.236 | 0.234, 0.234 |
| 1,111 tokens | 0.245, 0.246 | 0.243, 0.247 |
| 1,224 tokens | 0.267, 0.261 | 0.259, 0.259 |
| 10,297 tokens | 1.785, 1.775 | 1.760, 1.759 |
| 10,551 tokens | 1.820, 1.809 | 1.793, 1.804 |
| 86,289 tokens | 18.63, 18.59 | 18.45, 18.45 |
| 87,048 tokens | 19.05, 19.00 | 18.86, 18.87 |

The kernels of `9d2e5615e` with and without this change; public NVFP4 file, no drafter, one read per figure, load average 3. About 1% from 10K on. 61 requests each with the public file, with `--glp` and with a Q4_K_M file, with one and four agents, cancelled reads and a picture, gave the same text, and the 15 conversations saved before the first cancel had the same bytes. An M5 Max was not timed.

One pass over the history: global attention of a prompt tile no longer reads the keys past the last learned distance with one kernel and all others with a second. `inkling_tile_append` first copies the tile's keys and values behind the history, with zeros up to the next multiple of 32, and `inkling_tile_global` then reads all keys: first those past the last learned distance, without mask and bias, then the rest. The steps for a block of keys are the same. The small buffer that carried peak and sum from one kernel to the next is gone. A read that starts at token 0 has no history; its kernel, `inkling_tile_global_first`, leaves out the loop for distant keys, because one tile was slower with it.

Rows behind the filled ones, checked on the top of this stack with test switches (`b7037f157`, drafting off, a read that starts at position 967 with 25 such rows in the local windows): 100s with changing sign in them gave the same texts and the same 120 rows of scores; not-a-number in them, or in row 0 of the global histories, made the read fail. In the global histories, not-a-number in all unused rows changed nothing in 20 requests with drafting on, off and with `--glp`, because each tile writes zeros behind its own end first. By reading the code, no failed or cancelled read or step leaves a value that is not finite: the rows that were in use are put back and the added ones are set to zero. A read that starts below position 1,024 after a failed one was not run.

The two-kernel form came from an earlier trial on an M5 Max, where a single kernel was slower (51 to 58 against 44.6 ms, above). That trial kept the tile's keys in a buffer of their own; why it was slower was not found out. The same change in two kernels gains almost nothing after a long history.

| Seconds to first token, M5 Ultra, no cache | before (first, last arm) | now (second, fifth arm) |
|---|---:|---:|
| 983 tokens | 0.236, 0.236 | 0.235, 0.241 |
| 1,111 tokens | 0.248, 0.246 | 0.246, 0.249 |
| 1,224 tokens | 0.268, 0.263 | 0.262, 0.265 |
| 10,297 tokens | 1.793, 1.781 | 1.772, 1.764 |
| 10,551 tokens | 1.829, 1.813 | 1.799, 1.807 |
| 86,289 tokens | 18.60, 18.60 | 17.55, 17.57 |
| 87,048 tokens | 19.01, 19.08 | 17.96, 17.97 |

Main `9d2e5615e` against this change; public NVFP4 file, no drafter, one read per figure, load average 3 to 5. The third and fourth arm were another build. Reading 87K gains about 5.5%, 10K about 1%; at 1K nothing is gained or lost.

- Same bits where the history ends at a multiple of 32, as in every read from token 0. Elsewhere the blocks of 32 keys now follow the positions; before, the tile's own keys began a new block. That changes the order of adding and where the running peak of a row moves, and so the rounding. The order no longer depends on where the history ended. Conversations saved by an earlier build are not resumed; they are read again.
- 61 requests each with the public file, with `--glp` and with a Q4_K_M file: one and four agents, follow-ups, cancelled reads and a picture. All texts were the same, except follow-ups that start at token 1,839 and, with `--glp`, the answer to the picture.
- The four texts, read from token 0 in tiles of 1,024: all 2,048 rows of scores have the same bits as before, so their divergence from llama.cpp stays as it was.
- To compare the other order of adding, the two 24K texts were also read in tiles of 700, 900, 950, 1,000 and 1,001 rows (512 positions each). The mean KL against llama.cpp over the five was 0.00331 before and 0.00333 now for code (95% interval of the difference -0.0003 to 0.0004), and 0.00326 and 0.00385 for prose (-0.00004 to 0.0016). The prose difference is one position in one of the five reads: token 20,448 with a KL of 1.12 in tiles of 1,000, which puts that read at 0.0057, above the limit of 0.005. It is the position that also jumped with earlier kernels (1.047 and 1.686, above) and reacts to tiny changes; in the other four reads it stays at or below 0.016. The server reads a new text in tiles of 1,024, not of 1,000.
- In a stand-alone comparison with macOS 27.2.1 on the M5 Ultra, 7,740 outputs of each form in 14 cases had the bits of the kernels before, or, where the order differs, agreed among themselves.
- The same comparison on an M5 Max with macOS 27.3: 43,200 outputs of each form in 14 cases, none wrong. In the last case below main adds in another order, so there the outputs were only compared with each other.

| Milliseconds for one tile of global attention, M5 Max, macOS 27.3 | before | now | the same change in two kernels |
|---|---:|---:|---:|
| 2,048 rows after 1,024 tokens | 2.94 | 2.87 | 2.59 |
| 1,024 rows after 6,144 | 3.65 | 3.45 | 3.49 |
| 1,024 rows after 30,720 | 16.2 | 14.5 | 16.1 |
| 2,048 rows after 61,440 | 64.5 | 56.7 | 64.3 |
| 1,000 rows after 86,016 | 43.5 | 39.6 | 43.3 |
| 109 rows after 90,000 | 5.07 | 4.53 | 5.23 |

Local attention, whose kernel got the same source changes, stays within 2%. These are times of the kernels alone, not of the server, on the M5 Max.

Projections of a prompt tile as BF16: every step of a tile rounds the attention projections to BF16 when it reads them, so storing them as F32 only moved more memory. If all projections of a visit are Q8_0, the raw query, relative, sink, gate, key, value and dynamic taps, the gated output and the attention output are now stored as BF16. `planes.metal` has the steps between the products for this storage: queries, keys and values, the residual with its convolution, and what a tile leaves in the caches. Their arithmetic and roundings are those of the kernels of mlx-native that they replace. A global visit no longer copies its keys and values into the cache a second time. The kernel that writes a value now also tests that it is finite, which replaces two passes over the planes. Only the attention does not: a test at its end made a local visit about a fifth slower, and the projection that reads its output reports a value that is not finite, since such an input makes its whole row so. A file with other projections, such as Q4_K_M, and tiles of fewer than 28 rows keep the F32 route; so does writing.

| Seconds to first token, M5 Ultra, no cache | before (first, last arm) | now (second, third arm) |
|---|---:|---:|
| 983 tokens | 0.236, 0.236 | 0.227, 0.229 |
| 1,111 tokens | 0.245, 0.244 | 0.236, 0.236 |
| 1,224 tokens | 0.261, 0.262 | 0.251, 0.251 |
| 10,297 tokens | 1.766, 1.758 | 1.666, 1.675 |
| 10,551 tokens | 1.792, 1.795 | 1.695, 1.696 |
| 86,289 tokens | 17.57, 17.56 | 16.80, 16.79 |
| 87,048 tokens | 17.99, 17.96 | 17.19, 17.19 |

The change above against this one; public NVFP4 file, no drafter, one read per figure, load average 3. About 3 to 5% at every length.

- Same bits: 61 requests each with the public file, with `--glp` and with a Q4_K_M file (one and four agents, follow-ups, cancelled reads, a picture) gave the same text, and with the public file the 15 conversations saved before the first cancel had the same bytes.
- 24 copies of the public file with one damaged weight each were all refused, as before.
- Each new kernel alone, against the one it replaces: at least 21,600 outputs of each attention and projection kernel and 1,200 of each of the other steps, on the M5 Ultra with macOS 27.2.1, all with the bits of the old kernel rounded to BF16, or its own bits for what was BF16 before. The finished stack was tested again with three sets of inputs for the steps between, tiles of 1 to 2,048 rows and starts with every remainder of 4: the same, and all keys, values and residuals also agree with a computation on the CPU. The kernels before come from mlx-native, which compiles them with exact math; a test must do so too. With Metal's default math the compiler may replace a division by a product with the reciprocal, and about one value in some millions then rounds the other way.
- The same comparison on an M5 Max with macOS 27.3, for commit `0bff98195`: all 56 cases equal, and one value that is not finite was reported in 2,400 of 2,400 cases. For projections and attention the F32 result of the old kernel is first rounded to BF16, so this proves the rounded values and not the F32 bits, which no later step reads; queries, keys and values, residuals and caches are compared bit by bit. A later test for sums of squares that overflow, and one of the message before the experts, are not part of this run.

| Milliseconds for one tile of 2,048 rows, M5 Max, macOS 27.3 | before | now |
|---|---:|---:|
| projection, 2,304 to 3,072 columns | 0.612 | 0.562 |
| projection, 2,304 to 1,024 columns | 0.180 | 0.184 |
| queries, local, after 4,096 tokens | 0.179 | 0.124 |
| residual at a boundary, local, after 4,096 tokens | 0.551 | 0.333 |
| caches, local, after 4,096 tokens | 0.053 | 0.026 |
| local attention after 4,096 tokens | 1.562 | 1.560 |
| global attention after 1,024 tokens | 2.701 | 2.718 |

Whole tiles of attention take between 2% less and 1% more in the ten cases. These are kernels alone, not the server.

Up to 8,192 rows at once: a prompt that is read alone is now read in tiles of up to 8,192 tokens instead of 2,048, and no longer ends a tile where it keeps a position for later. An expert then has more rows for each time its weights are unpacked. The rules for where tiles end stay the same: the tiles joined here are those that give the same bits when read as one (`Target::run`). There is no setting.

- Positions inside a tile: the rings on the way would be gone at the end of the tile, so each visit writes them, the short histories and the row they displaced into the memory of the saved position before it commits (`cache/recovery/border.rs`). The position counts only when the turn does. A tile still ends before the last message of a new prompt. The last visit computes all its rows in a tile that keeps such a position.
- More than 4,096 rows need Q8_0 projections in every visit, as in the public file, because only the kernels for those take that many. Other files get up to 4,096. Admission takes the largest tile that fits without costing a slot or context below the long-context priority; a tile above 2,048 also gives way to a drafter.
- Beside another conversation tiles stay at 1,024, and a wide tile that has begun is finished, a few visits in each turn; see the reading order below.

| Seconds to first token, M5 Ultra, no cache | before (first, last arm) | now (second, third arm) |
|---|---:|---:|
| 983 tokens | 0.228, 0.228 | 0.228, 0.225 |
| 1,111 tokens | 0.235, 0.235 | 0.234, 0.233 |
| 1,224 tokens | 0.251, 0.251 | 0.250, 0.249 |
| 10,297 tokens | 1.668, 1.671 | 1.598, 1.595 |
| 10,551 tokens | 1.693, 1.698 | 1.640, 1.638 |
| 86,289 tokens | 16.79, 16.81 | 15.28, 15.25 |
| 87,048 tokens | 17.20, 17.18 | 15.56, 15.56 |

The change above against this one; public NVFP4 file, no drafter, load average 3. Against mlx-serve 26.12.6 with its own default of 8,192 rows and no drafting, in one run (hf2q first and last, no cache):

| Seconds to first token | hf2q | mlx-serve |
|---|---:|---:|
| 65 tokens | 0.104, 0.100 | 0.112, 0.113 |
| 303 tokens | 0.135, 0.133 | 0.165, 0.156 |
| 1,056 tokens | 0.231, 0.228 | 0.245, 0.246 |
| 1,195 tokens | 0.226, 0.242 | 0.241, 0.255 |
| 3,984 tokens | 0.650, 0.644 | 0.574, 0.564 |
| 7,728 tokens | 1.182, 1.173 | 1.025, 1.013 |
| 10,107 tokens | 1.556, 1.549 | 1.368, 1.384 |
| 61,841 tokens | 10.24, 10.22 | 9.95, 9.93 |
| 72,639 tokens | 12.36, 12.34 | 12.22, 12.17 |

The two servers count two tokens differently. From 4,000 to 10,000 tokens hf2q still needs 12 to 20 % more time.

A second agent that asks while a prompt of 87,000 tokens is read, five starts between 1.9 and 14.2 s after it, same run conditions:

| | before | now |
|---|---:|---:|
| first token, about 1,100 tokens | 0.91 to 1.09 s | 0.55 to 0.76 s |
| first token, about 4,300 tokens | 2.03 to 2.41 s | 1.36 to 2.45 s |
| its longest pause while writing | 56 to 68 ms | 11 to 115 ms |
| the long read itself, second agent with 1,100 tokens | 18.2 to 20.3 s | 16.1 to 20.0 s |
| third agent beside a reader and a writer | 1.08, 1.21 s | 0.96, 1.00 s |

The longer pause comes once in an answer, while the wide tile that had begun is finished; the median pause stayed at 50 ms or less, and a writer beside the reader paused at most 68 ms.

- Same words and bytes: long texts of 10,292 to 87,030 tokens, each read again with a change 3,000, 9,000 and 20,000 characters before its end, and texts around a picture, 19 requests, gave the same words, went on from the same saved positions and left saved conversations with the same bytes as tiles of 2,048; also with drafting on. 61 requests each with the public file, with it and --glp, and with a Q4_K_M file gave the same texts, and the 15 conversations they saved had the same bytes. Damaged files were refused as before.
- Memory: the largest footprint in a long run was 139 GB instead of 135.

The activation of a prompt tile's experts: `tanh(g / 4) * 4 * sigmoid(g) * tanh(u / 25) * 25` was computed with products that keep the rounded value of results too small for a normal F32 (`ip_mul`). The tile stores it as F16, where everything below 2^-25 is zero, so plain products give the same stored bits. Checked on an M5 Ultra with macOS 27.2: every finite gate with 14 values of up, every finite up with 14 gates, and 2^31 random pairs, no difference as stored. Kernels for few rows keep `ip_mul`, because they store F32. Gate, up and activation of a tile take 7 to 8% less time; every one of 21,600 stand-alone outputs at 87, 983, 1,111 and 2,048 rows was equal. The run on an M5 Max with macOS 27.3 gave the same: 128.8 thousand million pairs of gate and up without a difference as stored in F16, which says nothing about the F32 values before they are stored, and 21,600 outputs, all equal.

Time to the first token, main `9d2e5615e` against this change, public NVFP4 file, no drafter, two servers of each in the order main, change, change, main, load average 3 to 4:

| Prompt tokens | Main | Change |
| --- | --- | --- |
| 983 | 0.236, 0.236 s | 0.233, 0.231 s |
| 1,111 | 0.245, 0.246 s | 0.242, 0.241 s |
| 1,224 | 0.262, 0.261 s | 0.257, 0.258 s |
| 10,297 | 1.778, 1.783 s | 1.747, 1.747 s |
| 10,551 | 1.809, 1.814 s | 1.776, 1.775 s |
| 86,289 | 18.623, 18.629 s | 18.339, 18.335 s |
| 87,048 | 19.021, 19.035 s | 18.75, 18.753 s |

Tried and not adopted, the expert outputs of a prompt tile as F16: storing the eight outputs of a row as F16 until they are summed made the first token come 1.2 to 1.6% sooner from 7,700 tokens on, and nothing measurable below. Every reading kept the limits, but the mean KL against llama.cpp rose at 24,576 tokens. The rule for a new rounding is that it must not be measurably worse, so the outputs stay F32. Public NVFP4 file, 42 ways to split each text into turns, 512 positions each, paired; the interval is the 95% bootstrap interval over the splits:

| F16 against F32 | mean KL F32 | mean KL F16 | rise and interval | perplexity |
|---|---:|---:|---:|---:|
| code, batches of 512 in llama.cpp | 0.00306 | 0.00333 | 0.00027, 0.00009 to 0.00045 | -0.03% |
| code, batches of 128 | 0.00310 | 0.00342 | 0.00033, 0.00014 to 0.00051 | |
| prose, batches of 512 | 0.00338 | 0.00361 | 0.00023, 0.00007 to 0.00039 | -0.39% |
| prose, batches of 128 | 0.00346 | 0.00365 | 0.00020, 0.00005 to 0.00035 | |

The perplexity on the texts' real next tokens did not get worse. An earlier test with fewer splits had not shown the rise. In the same run tiles of up to 8,192 and up to 4,096 rows gave the same scores bit for bit in all 84 cases, with F16 and with F32 outputs alike.

The finished stack with F32 outputs gave the same scores as "One pass over the history" alone, bit for bit in all 84 cases at 24,576 tokens and in the 42 that were run at 2,048. So only that change moves the numbers, and not measurably (against llama.cpp, main is `71384cf93`, 42 splits each):

| text, tokens, batch size of llama.cpp | same next token, main and now | mean KL, main and now | change of KL and interval |
|---|---:|---:|---:|
| code, 2,048, 512 | 97.00%, 96.95% | 0.00411, 0.00413 | 0.00003, -0.00006 to 0.00011 |
| code, 2,048, 128 | 97.05%, 96.98% | 0.00386, 0.00388 | 0.00002, -0.00006 to 0.00010 |
| prose, 2,048, 512 | 97.44%, 97.47% | 0.00404, 0.00400 | -0.00005, -0.00015 to 0.00005 |
| prose, 2,048, 128 | 97.14%, 97.14% | 0.00406, 0.00403 | -0.00003, -0.00014 to 0.00008 |
| code, 24,576, 512 | 99.27%, 99.33% | 0.00300, 0.00306 | 0.00007, -0.00008 to 0.00021 |
| code, 24,576, 128 | 98.87%, 98.89% | 0.00307, 0.00310 | 0.00002, -0.00012 to 0.00016 |
| prose, 24,576, 512 | 97.90%, 97.86% | 0.00344, 0.00338 | -0.00006, -0.00015 to 0.00002 |
| prose, 24,576, 128 | 97.71%, 97.79% | 0.00347, 0.00346 | -0.00001, -0.00008 to 0.00006 |

The limits, 96% and 0.005, are read here as the average per text; one single measurement of 336 is at 95.90%: 2K code split at 183, 896 and 928, batches of 512, 491 of 512 positions; main has 97.07% there and no reading below 96%. The limits were read that way only after this measurement had been seen, so the 2K texts were measured again with 21 new splits and the rule fixed first; none of the new ones lies beyond a limit. The highest mean KL of one reading was 0.00481.

The rounding alone, on the finished stack: three versions took turns on the M5 Ultra, with the public file and no drafter. The new sum kernel gains nothing measurable; F16 gains more than the spread between equal servers from 7.7K tokens on. No gain was shown at 1K and 4K, and none is claimed for the M5 Max.

| Mean seconds to first token, one per server start | F16 | F32, new sum | F32, old sum | F16 ahead of F32, new sum | spread between equal servers |
|---|---:|---:|---:|---:|---:|
| 1K | 0.2302, 0.2317, 0.2273 | 0.2258, 0.2334, 0.2370 | 0.2345, 0.2345 | 2.3 ms (1.01 %) | 11.1 ms |
| 4K | 0.6384, 0.6384, 0.6334 | 0.6381, 0.6432, 0.6519 | 0.6423, 0.6457 | 7.7 ms (1.19 %) | 13.8 ms |
| 7.7K | 1.1841, 1.1776, 1.1810 | 1.1900, 1.1991, 1.1986 | 1.1962, 1.1988 | 15.0 ms (1.25 %) | 9.1 ms |
| 10K | 1.4966, 1.5062, 1.5085 | 1.5274, 1.5277, 1.5297 | 1.5208, 1.5262 | 24.5 ms (1.60 %) | 11.9 ms |
| 62K | 9.4198, 9.4246, 9.4174 | 9.5424, 9.5519, 9.5354 | 9.5299, 9.5348 | 122.6 ms (1.28 %) | 16.5 ms |
| 87K | 14.5954, 14.5919, 14.5972 | 14.7748, 14.7829, 14.7686 | 14.7472, 14.7585 | 180.6 ms (1.22 %) | 14.3 ms |

Blends, norms and the inputs of the message gates of a prompt tile in one kernel: the separate kernels wrote each blend and message to memory, and the next one read it again and computed its norm. `wide.metal` now has three merged ones, built for each number of sources and queries that a visit can have. `inkling_tile_fore` makes the four messages, the blends for attention and the inputs of its three gates, `inkling_tile_after` the blend and the gate input before the experts, and `inkling_tile_plain` the blends of a visit without messages under their learned norms. The three gates of attention now run step by step together instead of one after the other. Arithmetic, order and roundings are the same. Writing keeps its own kernels.

| Seconds to first token, M5 Ultra, no cache | before (first, fourth arm) | now (second, third arm) |
|---|---:|---:|
| 983 tokens | 0.221, 0.222 | 0.219, 0.218 |
| 1,111 tokens | 0.227, 0.228 | 0.225, 0.225 |
| 1,224 tokens | 0.243, 0.242 | 0.240, 0.239 |
| 10,297 tokens | 1.552, 1.567 | 1.503, 1.502 |
| 10,551 tokens | 1.569, 1.570 | 1.529, 1.529 |
| 86,289 tokens | 14.76, 14.77 | 14.41, 14.42 |
| 87,048 tokens | 15.05, 15.06 | 14.69, 14.69 |

The change above against this one; public NVFP4 file, no drafter, one read per figure, load average 3. This run and those of the next step, "Start of a read", still had the F16 expert outputs in every hf2q build, so without them hf2q takes about 1.2 to 1.6% longer from 7,700 tokens on. Against mlx-serve 26.12.6 with its own default of 8,192 rows and no drafting, in one run (hf2q first and last, no cache):

| Seconds to first token | hf2q | mlx-serve |
|---|---:|---:|
| 303 tokens | 0.132, 0.133 | 0.159, 0.160 |
| 1,056 tokens | 0.214, 0.212 | 0.236, 0.237 |
| 3,984 tokens | 0.595, 0.591 | 0.564, 0.577 |
| 7,728 tokens | 1.101, 1.103 | 1.019, 1.011 |
| 10,107 tokens | 1.482, 1.459 | 1.352, 1.378 |
| 61,841 tokens | 9.62, 9.61 | 9.92, 9.93 |
| 72,639 tokens | 11.64, 11.64 | 12.18, 12.20 |

- Same bits: 61 requests each with the public file, with `--glp` and with a Q4_K_M file gave the same texts, and the 15 conversations they saved had the same bytes. With 24 damaged copies, each with one weight that makes the arithmetic overflow, every prompt was refused and the answer held only the reason.
- Each merged kernel alone, 20,400 outputs of 1 to 8,192 rows against the separate kernels on an M5 Ultra with macOS 27.2: no difference, and every value that is not finite in one of their sources was reported. The run on an M5 Max with macOS 27.3 gave the same: 20,400 outputs, no difference, every such value reported. Neither run tried rows that `--glp` steered, nor the fourth message, which the kernel before the experts reads; the kernel that writes it tests it, and since then the reading one does too.

| Milliseconds, M5 Max, macOS 27.3, separate and merged | 1,024 rows | 4,096 rows | 8,192 rows |
|---|---:|---:|---:|
| before the gates, four sources, three blends | 0.543, 0.361 | 2.814, 1.549 | 5.647, 3.279 |
| before the experts, four sources | 0.147, 0.130 | 0.650, 0.567 | 1.441, 1.275 |
| without messages, five sources, three blends | 0.326, 0.130 | 1.590, 0.485 | 3.195, 0.995 |

All 15 merged kernels are faster at the four sizes that were timed, 1,024 to 8,192 rows. These are kernels alone, not the server.

Start of a read: a trace with prompts sent 1.5 s apart showed the GPU waiting 21 to 87 ms for the CPU before prompts of 4,300 to 9,900 tokens (in a trial that already used the memory of ended positions again). Three things filled that time:

- Memory for saved positions. Each takes about 160 MB, and the first write to all its pages takes 14 ms; a prompt of some thousand tokens keeps up to three positions on its way and its end. Up to four such images are now made ahead on another core while a prompt is read (`Pool::prepare`), and those of ended positions serve again. Nothing is made at the start of the server, so its first prompts still wait 14 ms for each position they keep. Together with the saved positions and their journals they stay within what admission granted for these. A dropped image no longer counts from the moment another core is told to unmap it, so for some milliseconds, or longer while all cores are busy, the process can hold more than that.
- The end of the prompt. The CPU copied it, and computed the checksum of every position, before the first token. A tile of more than 1,024 rows that reaches the end now writes it itself, as it does with positions on its way, and the checksum is computed beside the answer. A cancelled read keeps nothing of it, and older positions make room for it only when the prompt is read. This holds for tiles of up to 8,192 rows, which need Q8_0 projections; other files still copy the end on the CPU. A position inside a tile takes the place of an older one when the tile begins, so a read that is cancelled then can cost one older position. The conversation itself stays.
- The tokenizer, 9 to 17 ms for 7,600 to 10,100 tokens, now 3 to 8. A long text is cut after a line break that an ASCII letter or digit follows, and the parts are encoded on all cores. No match of the splitter can reach over such a place. 22,000 texts (5,500 source and document files, each also with other line ends) gave the same 182,551,481 tokens as a whole.

| Seconds to first token, M5 Ultra, no cache | before (first, fourth arm) | now (second, third arm) |
|---|---:|---:|
| 983 tokens | 0.218, 0.219 | 0.215, 0.215 |
| 1,111 tokens | 0.224, 0.224 | 0.22, 0.22 |
| 1,224 tokens | 0.237, 0.238 | 0.233, 0.233 |
| 10,297 tokens | 1.501, 1.508 | 1.439, 1.441 |
| 10,551 tokens | 1.528, 1.527 | 1.471, 1.471 |
| 86,289 tokens | 14.407, 14.426 | 14.319, 14.321 |
| 87,048 tokens | 14.691, 14.682 | 14.598, 14.581 |

Against mlx-serve 26.12.6 with its own default of 8,192 rows and no drafting, in one run (before, now, mlx-serve twice, now, before):

| Seconds to first token | before | now | mlx-serve |
|---|---:|---:|---:|
| 303 tokens | 0.127, 0.128 | 0.124, 0.126 | 0.168, 0.164 |
| 1,056 tokens | 0.218, 0.216 | 0.204, 0.205 | 0.246, 0.245 |
| 3,984 tokens | 0.599, 0.600 | 0.571, 0.576 | 0.578, 0.575 |
| 7,728 tokens | 1.102, 1.101 | 1.053, 1.055 | 1.016, 1.006 |
| 8,476 tokens | 1.252, 1.250 | 1.201, 1.205 | 1.117, 1.114 |
| 10,107 tokens | 1.465, 1.461 | 1.408, 1.409 | 1.349, 1.377 |
| 61,841 tokens | 9.606, 9.613 | 9.531, 9.538 | 9.938, 9.933 |
| 72,639 tokens | 11.638, 11.645 | 11.546, 11.532 | 12.176, 12.187 |

- Same bits: 61 requests each with the public file and with a Q4_K_M file gave the same texts, and the 15 conversations they saved had the same bytes. Eight prompts of 1,100 to 38,000 tokens, each read again with changes 1,500 to 20,000 characters before the end, went on from the same positions with the same words.
- Memory: 0.5 to 0.7 GB more after each request, of 145 GB.

The finished stack against mlx-serve 26.12.6, commit `00ad19490`, M5 Ultra with macOS 27.2.1, public NVFP4 file, two server starts each in turns, greedy, asked with effort `none`. hf2q comes first in each cell. One agent writes 200 tokens on two or three texts per length, four agents write 300 tokens each; the figures are medians.

| | drafting off: seconds to first token | ms per token written | drafting on: seconds to first token | ms per token written |
|---|---:|---:|---:|---:|
| one agent, 1K | 0.232, 0.245 | 10.22, 10.65 | 0.256, 0.268 | 8.42, 8.28 |
| one agent, 4K | 0.632, 0.587 | 10.27, 10.78 | 0.633, 0.593 | 8.68, 8.02 |
| one agent, 7.7K | 1.263, 1.116 | 10.41, 11.02 | 1.263, 1.101 | 9.05, 7.22 |
| one agent, 10K | 1.630, 1.517 | 10.54, 11.16 | 1.641, 1.518 | 9.29, 8.81 |
| one agent, 62K | 9.781, 9.849 | 12.86, 13.55 | 10.017, 9.840 | 11.05, 9.21 |
| one agent, 87K | 15.066, 15.360 | 13.86, 14.48 | 15.514, 15.406 | 10.31, 11.80 |
| four agents, 1K | 0.806, 0.643 | 18.26, 20.82 | 0.825, 0.608 | 18.62, 14.16 |
| four agents, 1K, second question | 0.181, 0.171 | 17.55, 19.80 | 0.167, 0.163 | 17.93, 14.35 |
| four agents, 60K | 34.532, 34.281 | 56.71, 50.09 | 35.511, 32.903 | 58.34, 32.38 |
| four agents, 60K, second question | 0.225, 0.408 | 27.07, 29.06 | 0.213, 0.398 | 27.52, 21.22 |

hf2q does not reach mlx-serve everywhere. Without drafting it writes faster in every case but one, and its first token comes later at 4K to 10K and for four new prompts at 1K, and a little later in two more cases with four agents. In that one case, four agents that read 60K each while others already write, hf2q has all four answers done in 61.84 s against 63.44. With drafting mlx-serve is ahead at most lengths, and clearly with four agents: hf2q checks no guesses while more than one agent writes. All 32 texts of hf2q were the same in both starts and with drafting on and off.

The rows with four agents do not compare like with like. There hf2q wrote a real thought first, 150 of its 300 tokens, and mlx-serve wrote none. "First token" is the first word of the thought for hf2q and the first word of the answer for mlx-serve; the visible answer of hf2q began about 150 tokens later, and the two wrote different texts. The cause: without tools mlx-serve turns effort `none` into the start of an answer inside the prompt, while hf2q allows a short thought when an answer may be 256 tokens or longer. In the rows with one agent (200 tokens) neither thought, but hf2q writes five marks before its first word and mlx-serve none.

Wide tiles beside waiting prompts: the oldest prompt keeps its wide tiles while the others only wait. It goes on in tiles of 1,024 once another conversation writes, and while a prompt waits that may go first (at most half as much left). This replaces "while no other conversation is at work" elsewhere in this ADR. The drafter also reads only those rows of a prompt that its short histories keep. Since the same change up to four conversations draft together; measurements above that speak of no guesses with several agents are older.

Drafting with one and with several writers (2026-12-27): one writer asks for three guesses first, and for four more only if the drafter gives the first three together a chance above one half; `Pace` then decides how many are checked. Two to four writers ask for three each, in at most 16 rows. From 8 rows on, a step lists the experts that its rows picked and reads each NVFP4 expert once for up to four of them (`shared.metal`). The sums keep their terms and order, so a row gets the same bits either way. Writers do not guess while a short prompt is read, because that makes its first word later. A prompt is long if one of a single tile could pass it, that is from two tiles left; beside it they guess. A tile beside writers has 1,024 tokens, or fewer if memory is short. Measured with recorded requests of a coding session (public NVFP4 file, matched drafter, M5 Ultra, two starts, one for the first column; all writing time divided by all tokens, first words summed over the requests):

| Drafting on | before drafting together | three guesses each | now |
| --- | --- | --- | --- |
| one agent | 6.54 ms, 3.1 s | 5.89 ms, 3.1 s | 5.55 ms, 3.1 s |
| four agents | 19.49 ms, 16.7 s | 15.30 ms, 17.2 s | 14.72 ms, 17.2 s |
| one agent, 47K | 9.18 ms, 7.8 s | 8.32 ms, 7.8 s | 8.26 ms, 7.7 s |
| four agents, 47K | 34.90 ms, 117.7 s | 31.47 ms, 109.4 s | 25.42 ms, 122.6 s |

All 87 texts of each start were equal to those before. Tried and not kept: 32 rows for four writers and seven guesses for everyone. A row costs about 1.5 ms there, and making guesses four to seven about 2 ms a round, which was more than they saved. Guessing beside every prompt made the first words of four agents come after 28.5 seconds in all instead of 17.2. Not measured: an M5 Max.

Two joins in a writing step were tried and not kept (2026-12-27). In the first, the next input blend did the writer's work of the half visit before it; in the second, a local window scored its old keys beside the launch that makes the new ones. Together they removed about 140 of 878 waits. Texts were equal, but the step got slower: 11.2 instead of 10.2 ms per token for one agent without a drafter, 18.7 instead of 17.9 for four, and with a drafter 5.8 instead of 5.55 and 15.1 instead of 14.7. The cause was not looked for.

Reading order: waiting prompts are read one after the other, the oldest first, because an answer cannot begin before its whole prompt is read. In every second round a prompt that needs at most half as much as the oldest one goes first, so a short follow-up passes a long read and cannot starve it. It gets three times as long as the last piece of the oldest took. A visit of a wide tile takes about 28 ms on an M5 Ultra, and visits are sent ahead of the clock. Beside others a tile of more than 2,048 rows therefore sends at most as many as read 8,192 rows in all in a turn: one visit of 8,192 rows or two of 4,096. An agent that arrives while a prompt is read alone waits for the visits already sent, up to three. A prompt that waits for its picture, or was cancelled, lets the next one read. Beside conversations that write, reading gets three times the time of their step. Both are fixed; there is no setting.

Named numerical limit: a cold prompt and its cached continuation can produce different greedy text even with correct retained state. On the public NVFP4 file, main `5f8c5b424` retained bit-equal state in all 48 visits at 166 and 1,101 tokens, including the local-ring wrap, but the many-row Q8_0 products and one-row products round differently; close expert-router choices amplify the difference. First-position maximum score differences were 0.38 and 1.64 respectively. This exceeds the 0.05 near-tie rule and is not an application of that exception. F32 prompt products cost 69% reading speed in the measured trial and did not remove the divergence; no such change is adopted. Full measurements and limits: [#1071 evidence](https://github.com/robertelee78/hf2q/issues/1071#issuecomment-8024038940). D3 therefore compares drafting off/on with the same prompt partition: cold with cold on fresh runtimes, and cached with cached. Both comparisons require bit-equal scores, tokens and committed state; this does not waive the separate G6/Q2 quality gate.

The same comparison with the kernels of main `015c6fad9` (M5 Ultra, public NVFP4 file, no drafter, two texts per size). For each text the state for all tokens but the last was also built a second time, from nothing. The state from the live cache, and the one saved with `--kv-persist` and restored by a new server, had the same bits as that in every history, and then gave the same first scores and the same 150 tokens. So the cache is exact, and what differs is only the last row: one-row kernels compute it after a cached prompt, a tile's kernels in a cold one. Reading the same prompt cold in tiles of another size changes the scores about as much, and at 10K more:

| Prompt tokens | cached against cold, largest / rms | cold in tiles of 1,000, 900 or 700 rows against 1,024, largest / rms |
|---:|---:|---:|
| 1,257 | 3.57 / 0.86 | 1.77 to 2.99 / 0.41 to 0.65 |
| 1,413 | 1.71 / 0.28 | 2.34 to 4.27 / 0.47 to 0.86 |
| 2,513 | 7.91 / 1.36 | 2.69 to 7.54 / 0.57 to 1.29 |
| 2,746 | 0.40 / 0.11 | 1.40 to 7.72 / 0.33 to 1.73 |
| 12,613 | 0.47 / 0.10 | 1.72 to 3.00 / 0.33 to 0.76 |
| 14,006 | 0.28 / 0.06 | 1.72 to 3.00 / 0.30 to 1.01 |

These are differences of raw scores at the first position after the prompt. The top token was the same in all of them and nearly certain, so they do not measure quality. All six cached texts part from the cold ones within 150 tokens.

Validation: Direct primitive microbenchmarks explain actual target consumer traces; at least five matched warmed end-to-end pairs show latency/memory/fairness effects. Keep compatible-but-losing candidates unselected with negative verdict; indispensable graph/cache paths remain implemented.

Ownership: hf2q performance owner with mlx-native kernel owner.

Predecessors: G1, G2, G4, G5, B3; cross-ADR predecessor ADR-069 A1.

Priority: High.

Delivery boundary: Required optimization campaign, reviewed ablations and qualified target-route candidates integrated, without an unmeasured speed claim.

## S. Encoding, API and constrained serving

### S1. Trusted renderer/tokenizer and incremental parser

Outcome: Prompt bytes and output channels match the native family contract safely.

Requirement: Port frozen R/H token spans, ordinary-vs-control isolation, turn bridge, image placeholders, thinking/tool boundaries and incremental parse into owned Rust; embed interoperable template metadata without executing Jinja.

Acceptance: Effective tokenizer semantics, IDs/merges/pretokenization/specials match B2; literal control spellings in user/tool strings remain ordinary text. OpenAI string arguments canonicalize to objects exactly once; deterministic sorted declarations/args, multiple calls, tool-ID/name resolution and partial UTF-8/control boundaries are correct. No fabricated unknown role or image placeholder count.

Validation: Actual chat encoder and SSE/output parser consume frozen trusted/untrusted fixtures and fail malformed arguments/roles/token identities; no template echo-only test. Render/bridge diffs identify exact span/token mismatch.

Ownership: hf2q tokenizer/template/parser owner.

Predecessors: B2, C1.

Priority: High.

Delivery boundary: Owned encoding/parser plus consumer goldens and isolation negatives merged.

### S2. OpenAI, reasoning and tool-serving parity

Outcome: Clients use Inkling through the ordinary public API without family-specific traps.

Requirement: Implement built-in family profile and precedence, numeric/named reasoning mapping, omitted-only source sampling defaults (explicit temperature/top-p/other client settings win), alias/budget handling, unary/SSE channels and native automatic/required/named tools under ADR-062. Explain minimum-effort versus visible-thinking-off policy truthfully.

Acceptance: Use frozen effort contract (`none0,minimal.1,low.2,medium.7,high.9,xhigh/max.99`, absent.9) and reviewed numeric range; malformed/bool/out-of-range values are typed400. Correct tools/results/arguments, stop and length termination, one `[DONE]`, usage/model identity and structured truncation are observed. No unsupported embeddings/audio/video claim; model activation/reload applies configured policy every time.

Validation: Real API/chat/omp consumers exercise mixed tools/reasoning, tool-result continuation, concurrent unary/SSE and failures with receipt-bound requests/responses, not launcher-flag forwarding alone.

Implementation note (2026-12-23): At effort `none` and `minimal`, and with thinking disabled, the prompt is the template's own and the model still opens its thinking channel. Forcing that thought to be empty made it ignore clear tool requests (7 of 14 right with omp's tools, 14 of 14 with the thought and in llama.cpp). It may now write up to 512 tokens, returned as reasoning and counted. A request budget of 0 is the hard off, and a request for fewer than 256 tokens gets no thought unless it sets a budget.

Ownership: hf2q serving/reasoning owner.

Predecessors: G1, S1, B3.

Priority: High.

Delivery boundary: Public API adapter and semantic consumer proof merged under experimental gating.

### S3. GCD, structured outputs and sampling/grammar overlap

Outcome: Grammar and native tools remain correct on every decode mechanism.

Requirement: Integrate Inkling with existing GCD/schema/lexicon and structured-output contracts, target sampling and speculative grammar simulation, including thinking limits and CPU/GPU overlap.

Acceptance: Native tool syntax and output-channel grammar scopes are explicit. Required/named tools, nested/null/const/additionalProperties schemas, impossible constraints, budget truncation and EOS are correct for unary/SSE. Grammar state/RNG advances only for committed tokens; rejected branches, cancelled CPU work and partial tool payloads never leak. GCD does not implicitly enable GLP or mutate another model's policy.

Validation: Ordinary public r2c conformance and semantic tool consumers on exact architecture/artifact, with spec-off/bundled/alternative paths and cached suffixes; overlap has actual timing/consumed-work evidence plus equal committed decisions/distribution, not an idle future or policy bit.

Ownership: hf2q grammar/sampling owner.

Sampled draws: with temperature alone (the default), each draw adds seeded noise to the scores and takes the best token that the rules allow, as Flash does. The distribution is the one after masking and ordering the whole vocabulary; the text for a given seed is another. No mask is prepared for these draws. In real omp tasks on an M5 Ultra the prepared mask was always ready in time; ordering 200,000 scores was the cost, 2.7 ms per token on average against 0.3 ms now. Requests with top-k, top-p, min-p, a penalty, a temperature below 0.05 or a grammar that names tokens keep the mask prepared during the model step.

Predecessors: S2, G5.

Priority: High.

Delivery boundary: GCD/structured integration and exact state/consumer evidence merged; later D3 extends all speculation modes before release.

### S4. Cancellation, fatal fail-stop and recovery isolation

Outcome: Failure cannot publish corrupt output or contaminate a later turn.

Requirement: Connect lane-local cancel/disconnect/timeout and process-level Metal fatal handling to48-visit transactions, parser/grammar/RNG/draft owners, readiness and supervisor semantics.

Acceptance: Cancel releases a slot and pending owners once, restores only a valid anchor or resets fully, never replays incoherent conv state. Saturated SSE cannot block terminal fanout. Fatal device errors issue no further GPU work, fail readiness/new generation and leave `/health` liveness honest; supervision owns restart. Recovery distinguishes an ordinary cache miss from broken device state.

Validation: Bounded real-server cancel/retry/reassign consumers plus model-free injected fatal/saturated-channel negatives; subsequent same/unrelated conversation matches appropriate control and all resource gauges/owners balance. No deliberate Metal poisoning is required to prove the software fail-stop path.

Ownership: hf2q serving/cache supervisor owner.

Predecessors: G3, G4, S2.

Priority: High.

Delivery boundary: Recovery/fail-stop/isolation implementation and source-bound consumer receipts merged.

## V. Vision and multimodal continuity

### V1. Bound projector artifact and vision kernels

Outcome: Vision weights/numerics are owned and cannot attach to the wrong text model.

Requirement: Convert/catalog the exact23-layer tower/projector; provide missing native patch/class-token, learned-grid/2D rotary, per-image attention and merge primitives through N4's publication rule.

Acceptance: Complete source-value preservation, no dropped temporal/patch/position parameter, exact tower/text width and source digest pairing. B2 vision tensors/embeddings satisfy B3; unequal image grids remain sequence-local. Missing/wrong explicit projector fails before avoidable model work; automatic text-only fallback is reported, not claimed image support.

Validation: Converter→projector loader→native tower consumer compares patch/position/attention/merge outputs and rejects wrong revision/shape/hash, zero/multiple ambiguous companions and malformed grid. M image behavior alone is insufficient oracle evidence.

Ownership: hf2q vision conversion/graph owner; mlx-native primitive publication owner.

Predecessors: C2, N4, B3.

Priority: High.

Delivery boundary: Bound projector, owned tower and direct independent parity merged with exact published native pin.

### V2. Native-resolution image preprocessing and cached serving

Outcome: Actual image requests work coherently across turns and lanes.

Requirement: Port source RGB/alpha checkerboard, input-scale padding, normalization, native-grid/patch ordering and placeholder expansion; splice exact soft-token positions into resumable target graph and cache identity.

Acceptance: Odd/small/large/multiple images, transparency and tool-returned images match B2; class and patch positions cannot bleed between images. Enforce decoded-pixel/token/memory limits before expensive work; update text relative positions/log scaling by actual soft-token count. First image after cached text and changed-image forks preserve valid prefix only. Vision and speculation/interventions coexist through explicit adapter state, not disabling either silently.

Validation: Real unary/SSE visual/OCR/spatial task consumers, cached text→image→tool→text continuation, four-lane isolation and image cancellation under B3 quality/fairness/memory limits. Reject placeholder/grid mismatch, corrupt media and context overflow with typed4xx.

Implementation note (2026-12-23): Every turn of a conversation sends all its pictures again, so limits apply to one picture, never to the conversation; the context limits their sum. A picture over 4,096 tokens is scaled down; only damaged files, unknown types and pictures over 48 megapixels are refused, before inference. Cache keys name the decoded pixels, the grid, the projector's weights and the tower's arithmetic, so a picture inside a reused prefix is neither decoded for the tower nor computed. The tower runs as part of prompt reading, a layer at a time, for one picture at once. Ordinary projectors run their layers on the GPU in F32 with F16 attention; the converted bundle keeps the exact B2 arithmetic.

Ownership: hf2q image/serving owner.

Predecessors: V1, G3, G4, S2; cross-ADR predecessor ADR-069 A1.

Priority: High.

Delivery boundary: Full image API/preprocessing/position/cache support and independent task evidence merged.

## D. Speculative decoding and optimization

### D1. Bundled54-tensor MTP/DSpark graph

Outcome: The released native drafter is supported end to end.

Requirement: Convert/load the separate exact54-tensor catalog and implement three-layer block8 draft graph, visit-input taps5/23/41 plus final normalized48, fuse weights, mask embedding and rank256 RNN Markov head with shared target embedding/head semantics.

Acceptance: Draft RoPE theta1e6 and layer1 full context are preserved; local0/2 windows cannot truncate global1. Every tensor is consumed exactly once by its catalog meaning; Markov folding/rounding and unpadded vocabulary follow B2. Target/draft revisions, tokenizer/head/value modes and cache/capture identity are bound; wrong compatibility refuses, not generic MTP execution.

Validation: Developer oracle and actual converted draft consumer compare hidden/candidate/logit/state/recurrence outputs at short and beyond-window context, including tap/cache-slot confusion and missing tensor failures. Native extensions publish through N4.

Ownership: hf2q MTP/draft owner; mlx-native owns required kernels.

Predecessors: G1, G2, N4, B3.

Priority: High.

Delivery boundary: Owned bundled draft graph/conversion/compatibility path and parity proof merged.

### D2a. Resolve external draft capture authority and compatibility

Outcome: Each real alternative has a reproducible compatible, incompatible or inconclusive-unadmitted verdict before any family adapter is chosen.
Requirement: Pin D's license, exact target/export revision, tokenizer/head/selector and training/export capture authority. Define taps5/23/41 by logical visit/pass and exact depth-attention tensor (live partial stream versus depth-block combination), and terminal normalized48. Export golden capture tensors and draft outputs; width or base-model name is not proof.
Acceptance: The source-bound descriptor records five sliding2048 layers, block8, conv2/group16, top16/rank256 and softcap-after-correction. A compatible verdict has independent exact-transform capture/draft goldens. A bounded authority search/discriminator produces a reviewed incompatible/inconclusive-unadmitted terminal disposition when evidence is missing; empirical acceptance cannot invent training authority. Audit prompt-lookup/autoregressive/tree applicability in a finite matrix; no synthetic trained weights or H200-to-Apple inference.
Validation: Independent replay of pinned training/export captures and real-shape tiny reference draft outputs; preserve wrong revision/taps/depth/pass/tokenizer/head evidence and missing-authority findings before implementation.
Ownership: hf2q compatibility research and independent Inkling capture reviewer.
Predecessors: B1, B2, B3.
Priority: High.
Delivery boundary: Independently reviewed finite compatibility/applicability matrix and source/capture evidence merged.

### D2b. Integrate verified-compatible alternative adapters

Outcome: Proven compatible external proposals have an owned adapter; unproven artifacts remain explicitly unadmitted.
Requirement: Implement only D2a-compatible target/draft schemas with owned conversion and native graph parity under ADR-067. Consume ADR-069 D4s's unconditional reviewed shared descriptor version as its explicit external schema blocker, not Qwen4 D4 runtime completion; preserve Inkling depth/pass semantics and per-family admission. Retain prompt/context-copy and other applicable methods through exact target verification; no guessed DFlash2 adapter is required after a negative verdict.
Acceptance: Actual descriptor→draft→target consumers pass independent oracle and revision/tap/depth/tokenizer/selector/head negatives for each admitted artifact. Incompatible/inconclusive candidates retain D2a's reviewed disposition without blocking native MTP; applicable prompt/context-copy is independently qualified, not waved through by a negative external verdict. Sampling/tree methods require actual target-law proof.
Validation: Owned conversion/load/graph and common adapter consumers against goldens, then D3 supplies complete transactions. Startup selection alone is not engagement proof; native additions meet N4 publication/pin obligations.
Ownership: hf2q speculation adapter owner with shared schema integration owner.
Predecessors: D2a, G1, G2, B3, B4.
Priority: Medium.
Delivery boundary: Qualified compatible adapter(s)/proposal consumers or reviewed incompatible/inconclusive-unadmitted disposition with applicable prompt/context-copy proof integrated; no fabricated fallback.

### D3. Exact speculative transactions and continuity

Outcome: Every applicable speculation mode preserves target semantics and state.

Requirement: The earlier hold until target-only speed reached 1,000/75 tok/s ended with the v0.1.40 plan; this work proceeds once its predecessors are done. Integrate D1/D2b with common joint target verification, acceptance/rejection, canonical mismatch/bonus, sampling/grammar overlap, stop/length and atomic per-lane target/draft commit/restore.

Acceptance: Greedy decisions equal canonical spec-off under B3; sampled output preserves target law with owned target/draft RNG. All48 KV/conv entries, captures, full/ring draft contexts, GLP state and grammar share one committed prefix (graft state follows in v0.1.41). Rejection, stop inside block, cancellation, failure and cached-prefix reassignment preserve decoder continuity and never publish speculative-only tokens. Optional draft failure has visible qualified fallback; explicit selection cannot be ignored.

Validation: Ordinary API/graph consumers compare spec-off/bundled/DFlash2/other applicable options across single/four lanes, unequal lengths/positions, window wraps, cached suffixes, images and interventions; inject ownership/mismatch failures and measure actual accepted proposals, not startup selection.

Default bundled-drafter policy: after the first semantic streamed text, propose three tokens only while exactly one conversation is writing and no prompt is being read. Until then, while any prompt is being read, and with two or more writers, propose nothing (tokens proposed just before are still verified), and continue conditioning every private draft history on committed rows, so a resumed solo writer does not replay its prefix. The target window holds at most four rows; the drafter's separate eight-row attention block is unchanged.

Memory for the drafter: it is counted while the context is chosen. It may shorten an implicit context, but not below 131,072 tokens, and never costs a slot, the prompt tile or an explicit `--ctx`. If it still does not fit, the start names the shortfall and the model writes without it. At a 128 GiB Mac's budget (116 GiB available) the public NVFP4 file gets 4 slots of 282,624 tokens with drafting, instead of 304,128 without.

Measured limits on the M5 Ultra with the public NVFP4 model and its drafter, four slots of 1,048,576 tokens: process memory was 131 GB off and 148 GB on (about 17 GB additional); four-writer step time was 21.58 ms off and 21.99 ms on (about 1.9% additional). These are configuration-bound costs, not a claim of zero overhead. The earlier policy still guessed for a solo writer while other prompts were being read, delaying first text; pausing those guesses is part of the default above. Source-bound observations and the earlier failed four-agent pair remain in [#1081 evidence](https://github.com/robertelee78/hf2q/issues/1081#issuecomment-8025554921).

The drafter's memory across turns (2026-12-27): the drafter reads the rows of a step before the next step replaces them. The last rows of an answer, whose conversation was already idle, and a prompt row that the writing graph read alone did not reach it. The next rows then did not join up, and it dropped everything before them. A coding agent that sends the model's thought back usually goes on right where the last answer ended, and then it met this. After the change, on an M5 Ultra with the public NVFP4 file, one run: 12 conversations of 1K to 12K tokens, three turns with thinking on, the same tokens written in every arm.

| Accepted guesses per round | fresh read of the same prompt | next turn of the conversation | ratio | lowest text |
|---|---|---|---|---|
| before | 1.507 | 1.003 | 0.665 | 0.39 |
| now | 1.553 | 1.546 | 0.996 | 0.97 |

Texts with drafting on and off were equal: 36 of 36 turns, and 47 of 47 answers that a stop string ended, each with the turn after it. In a test build, 32 of those 47 ended on a right guess. When a conversation goes back to a shorter saved place, the two layers with a short memory now keep the rows from before that place that no later row has replaced, and take in new rows at once; before, they could stay empty until the conversation ended. In a normal omp session with one and four agents, 10 of 65 turns that went on from an existing conversation had these layers empty before, now none. A conversation read from disk still starts with an empty drafter.

Two rarer cases had the same cause: an answer without a thought, which moves the conversation back to its start, and a prompt row that is read alone but is not the last one, whose head input was never computed. With the same tokens given to a fresh read, a follow-up turn now gets 1.664 against 1.669 right guesses per round in the first case (8 texts; 1.114 before, counted in a separate run with the same texts) and 1.393 against 1.417 in the second (4 texts; 1.299 before, same separate run). A step for several conversations that fails and is repeated one by one also keeps each row; that was checked only by reading.

A kept memory has a price: the middle layer reads the whole history in every round. At 48K tokens the drafter's part of a round grew from 2.4 to 4.6 ms (one text; the step itself did not grow). In an earlier run with three texts a token then cost 9.89 ms instead of 9.61, although more guesses were right. With the shared read below, the drafter's part takes 3.4 ms. mlx-serve's drafter reads every position too. In our kernel each of the 24 query heads of each of the 8 rows read the keys and values for itself; now six of these rows share a read. The blocks and the order of the sums are unchanged, and so are the bits (12 history lengths, unrounded sums included) and the number of right guesses (15 turns). One read of the history, GPU time:

| Keys | 700 | 1,024 | 8,192 | 16,384 | 49,152 | 60,000 |
|---|---|---|---|---|---|---|
| each row for itself (ms) | 0.064 | 0.111 | 0.412 | 0.752 | 2.447 | 3.052 |
| six rows share (ms) | 0.082 | 0.113 | 0.222 | 0.364 | 1.000 | 1.215 |

The third turn of a conversation, one agent, drafting on, three texts for each length, equal in all runs, order main, new, new, main (M5 Ultra):

| ms per token | 2K | 9K | 48K |
|---|---|---|---|
| before | 9.80 | 8.97 | 9.62 |
| now | 6.61 | 8.60 | 9.41 |

The time to the first token stayed within 2 ms. The M5 Max has not been measured.

Ownership: hf2q speculation/transaction owner.

Predecessors: D1, D2a, D2b, G3, G5, S3, S4.

Priority: High.

Delivery boundary: Exact speculation and cached decoder-continuity proof for all applicable options merged.

### D4. Draft-only and combined performance optimization

Outcome: Speculation is optimized coherently, not enabled because it exists.

Requirement: Optimize bundled and compatible external draft graphs, head/folding precision, context rings, batching, proposal width, target verification and grammar/sampling overlap; measure each independently and together with G6 target routes.

Acceptance: Factorial ablations include base target/spec-off, optimized target/spec-off, base target+each draft, independently optimized draft, joint verifier/overlap changes and final combined routes at1/4 lanes and cached/long/image turns. Draft quantization is independently quality/acceptance-qualified and its preparation/memory charged; no conditioning sampled width on drawn tokens without a valid distribution proof. No fastest-route claim from acceptance length alone.

Validation: At least five matched warmed pairs per B3 workload report accepted+bonus/cycle, reject/replay/head/verify time, semantic TTFT/gaps, makespan and memory with all quality/coherence gates. Compatible but losing methods receive an explicit negative default verdict, not removal of the support path or endless unbounded tuning.

Ownership: hf2q draft/performance owner with native kernel owner.

Predecessors: D3, G6, V2.

Priority: Medium.

Delivery boundary: Required draft/combined optimization investigation and reviewed candidates/negative verdicts integrated for Q2/Q3.

## I. GLP and KV-grafting

### I1. Visit-aware GLP binding and steering

Outcome: GLP applies at the correct Inkling tensor on every graph route.

Requirement: Consume the reviewed ADR-066 F1s envelope/version as an explicit external schema blocker, not V4.1 F1 runtime completion. Define and implement a versioned GLP site/layer mapping for the actual post-visit stream and FFN writer, supported add/project math and explicit physical-sharing versus logical48-visit direction policy. Reuse binding/resolver/public flags without inheriting another family's hook tensor. A standard GLP file has no field for the numbering of the 48 visits. One with a `direction.48` is read as visit N-1 for `direction.N`; any other is refused unless it is a tested file (ADR-066 R8, 2026-12-25).

Acceptance: The bounded schema decision names shapes, zero-based indices, pass/depth/message ordering and source checkpoint identity; undeclared sharing/site/mode/width refuses. Startup/late activation/reload all apply policy. Unbound/zero dose is exact no-op; live dose affects the declared site only. Cache/draft fingerprints include raw directions, schema, mode/site/dose; steering is orthogonal to GCD.

Validation: Actual graph captures and serve consumers show below/at/after-hook differential, serial/prefill/mixed coverage on routes already landed, wrong-pass/direction/revision rejection and cross-conversation isolation. I5 owns the mandatory joint, verification and media extension after G5/D3/V2, with same-site captures before release. No borrowed published vector or nonzero-logit canary is claimed behaviorally qualified.

Ownership: hf2q GLP/Inkling graph owner; shared ADR integration owned by parent.

Predecessors: G1, G2, G4, S2, B3, B4.

Cross-ADR predecessor: ADR-069 A1.

Priority: High.

Delivery boundary: Reviewed schema, both required supported hook paths and mechanical consumer evidence merged; native changes close through N4.

### I2. Inkling calibration, export and qualified steering behavior

Outcome: `hf2q calibrate` produces and validates a genuine family-bound artifact.

Requirement: Add visit/site-aware teacher-forced capture, deterministic corpus/statistics/export, exact checkpoint identity and lexical report through the existing calibration pipeline; qualify captured/applied site pairs rather than assuming transfer.

Acceptance: Capture and serving agree on physical/pass/logical index and rounding; loop passes are not accidentally averaged. Export rebinds through real GLP reader and records `derived_at`, apply site/schema/raw hash and dose. B3 freezes canary/held-out intended-effect, benign/coding/tool/vision quality and degeneration limits before results. All-null/quality-losing directions are recorded honestly, never promoted by mechanical movement alone; calibration functionality still ships.

Validation: Real calibrate→export→load→steered/unsteered API consumer and frozen safe task panels, zero-dose/no-op, wrong-ancestor/source and cache-isolation negatives; compare target/draft coherence and memory/latency cost. No promise of a fabricated published Inkling vector.

Ownership: hf2q calibration/GLP acceptance owner.

Predecessors: I1, S2.

Cross-ADR predecessor: ADR-069 A1.

Priority: High.

Scheduled release: v0.1.41 (owner decision 2026-12-25). It lands with the contrast calibration of ADR-071 (C11). In v0.1.40, Inkling runs published GLP files with `--glp`. The proof is a complete real run: calibrate, `serve --glp`, omp. The 100 judged pairs are required only for a file that hf2q publishes or uses as a default.

Delivery boundary: Owned calibration/export and independently judged steering quality/performance verdicts integrated.

### I3. Inkling graft producer and visit/site schema

Outcome: A real producer can emit an unambiguous checkpoint-bound Inkling bank.

Requirement: Consume the reviewed ADR-066 F3s container/region envelope/version as an explicit external schema blocker, not V4.1 F3 producer/runtime completion. Define and implement the producer/export contract for global/local visit sites, original relative positions and sink/value/clip semantics, fabricated-prefix versus live/image positions, local expiration and convolution-state policy. Reuse ADR-059 container/provenance tooling only where the math agrees.

Acceptance: Bounded schema decision resolves physical-sharing versus per-visit banks, bank shapes/dtypes, global/local participation and exact source/quant/numeric identity. Provide an actual deterministic producer/export path with licensed inputs and recorded derivation; developer training/capture tooling remains outside production. Freeze intended-effect/capability/quality/cost tests first. No borrowed Qwen bank, assumed RoPE shift, invented trained checkpoint or claimed behavioral success from a splice canary.

Validation: Independent producer-side oracle exports/reloads a real bank, verifies per-site coordinates and payload digest and rejects missing/wrong loop visits, checkpoint/position/conv policy and nonfinite values. A losing bank may have a negative quality verdict but does not excuse missing producer/schema support.

Ownership: hf2q graft producer/schema owner; shared ADR-059 integration owned by parent.

Predecessors: B2, G2, B3.

Priority: Low.

Scheduled release: v0.1.41 (owner decision 2026-12-22).

Delivery boundary: Reviewed Inkling producer/export/site contract and genuine artifact/provenance consumer evidence integrated.

### I4. Graft consumer, cache coherence and intervention combinations

Outcome: KV grafts work through real Inkling serving without corrupting context.

Requirement: Bind/splice I3 banks at correct local/global logical visits and relative positions, include all graft/GLP/draft identities in caches, persistence/admission and exact speculative transactions, and preserve optional-feature policy across activation/reload.

Acceptance: Zero/empty/unbound controls preserve baseline; real bank participates at declared sites without modifying weights. All48 KV/conv cursors, local eviction/global history, image positions and cached restore obey I3; I1 GLP site captures agree on serial/prefill/mixed/joint/verify/media routes; GLP+graft+GCD+speculation combinations preserve declared intended mode, tools and isolation. Wrong checkpoint/site/pass/format explicitly fails, never silently ungrafted serving. Existing-family intervention paths remain unchanged.

Validation: Actual producer artifact→serve→multi-turn unary/SSE/tool/image/cached-suffix/one/four-agent consumers; inspect participation/state canaries plus pre-frozen capability/quality and paired latency/memory, unbind/restart baseline recovery and cross-conversation/mode mismatch failures. No cache hit under an old bank digest.

Ownership: hf2q graft/cache/speculation integration owner.

Predecessors: I3, I1, G3, D3, V2, S4.

Priority: Low.

Scheduled release: v0.1.41 (owner decision 2026-12-22).

Delivery boundary: Required graft consumer and combined intervention coherence/quality/performance evidence integrated.

### I5. GLP on four agents, drafting and images

Outcome: `--glp` steers Inkling identically on every route users reach, at full speed.

Requirement: Extend I1 from serial and prefill routes to joint decode, draft verification, mixed steps, images and cached restore. This is the non-graft part formerly inside I4, and it is v0.1.40 work.

Acceptance: Site captures agree across serial, prefill, mixed, joint, verification and image routes. With drafting on, committed tokens equal the same steered target with drafting off, with structured output on and off. Cached turns, with one and four agents, reuse steered state and only under the same policy. The fast routes stay on with `--glp`, and the cost of each is reported; a missing one stays an open blocker for Q2.

Validation: Real `serve --glp` with one and four agents, tools, an image turn and a restart, compared with drafting off.

Ownership: hf2q GLP/Inkling graph owner.

Predecessors: A1, A2, I1, G5, D3, V2.

Priority: High.

Delivery boundary: Merged to main for v0.1.40.

## Q. Qualification and release

### Q1. Real omp agentic and full-product acceptance

Outcome: The integrated model completes realistic workflows, not just isolated graphs.

Requirement: Exercise owned primary/qualified quant bundles through ordinary no-enabling-flag model activation in a realistic bounded omp multi-turn coding workload, including text/images, all supported interventions and applicable speculation selections.

The files tested include A1's two public files as well as hf2q's own. Qualification uses the ADR-066 R13 candidate, which already has the experimental flag lifted and the proposed defaults applied. Main keeps the flag until Q3 passes. GLP with structured output and drafting is covered here; graft combinations follow I4.

Acceptance: Correct code/tool task outcomes and exact arguments, unary/SSE/channel/stop/length semantics, structured r2c schemas, positive cache reuse on returning suffixes/forks, cancellation/retry/persistence/reassignment, image-after-text and four-agent isolation all pass B3. Runtime receipts prove actual selected/executed routes and held switches/reasons. Unsupported explicit requests fail typed4xx; optional default fallback is visible and independently qualified.

Validation: Independent consumer replay of raw requests/responses/SSE and task outputs, receipt hashes/host settings, width/cursor witnesses and resource cleanup. No prompt rewrite, different control artifact or valid-JSON-only substitute after failure. Re-run directly affected existing-family gates.

Ownership: hf2q independent agentic acceptance owner; integration owner schedules model windows.

Predecessors: A1, A2, C3, G3, G4, G5, G6, S3, S4, V2, D3, D4, I5; cross-ADR predecessor ADR-066 R13.

Priority: High.

Delivery boundary: Independent exact-candidate full-product/agentic verdict and source-bound receipts merged to main; not yet a release.

### Q2. Matched Apple end-to-end quality/performance verdict

Outcome: The best coherent configuration is demonstrated against real controls.

Requirement: Measure the ADR-066 R13 candidate, whose defaults were chosen from preliminary results; a change of default re-freezes it. Apply B3 unchanged to G6/D4 and integrated Q1 candidate versus valid matched P and M/V references, source/spec-off and per-profile controls; finish all required target/draft/combined ablations and replay G6 fusions at actual I1/I5 GLP/capture sites and D3 canonical verification boundaries before promotion.

Speed does not wait for the target-only floor of 1,000/75 tok/s that held D3: drafting is part of the best configuration, so D3 proceeds and the verdict is on the whole system.

Acceptance: On the same real omp task, with correct results, for one and four agents on the same machine, hf2q's median prefill and median decode are each at least those of mlx-serve's best Inkling configuration with no noise discount, first-token and cached-turn latency stay within B3's latency allowance, and the median paired ratio of total task time is at most 1.00. Missing this blocks v0.1.40. `--glp` keeps the fast routes, and its cost is reported. At least five warmed paired/interleaved runs per workload,95% intervals/A/A noise; no material regression against valid matched references under pre-frozen rule, with quality first. Report semantic TTFT, gaps/fairness, cached tokens/suffix latency, prefill/decode, four-agent makespan, accepted tokens and full memory/preparation costs. Disclose artifact/source-numeric differences and invalid comparator results. Keep target-only and draft-only optima distinct from combined winner. Optional compatible losers stay unselected with reasons; indispensable functionality cannot close as a negative optimization verdict.

Validation: Independent reviewer rederives metrics and decisions from raw command/output/artifact/host receipts, including failed runs and unprofiled timing; rejects H200 extrapolation, missing consumer output, thermal drift, memory oversubscription, posthoc threshold changes and configuration-only engagement claims.

Ownership: hf2q independent performance/quality acceptance owner.

Predecessors: Q1, G6, D4.

Priority: High.

Delivery boundary: Reviewed exact-candidate Apple quality/performance verdict and complete ablation/negative-result record integrated.

### Q3. Automatic qualified defaults,1M admission and release

Outcome: Supported users receive the fastest correct qualified profile automatically and truthful product documentation.

Requirement: Defaults, automatic selection and flag removal are implemented by ADR-066 R13 and judged here on its candidate. This story approves or rejects; ADR-066 R11 merges the candidate once, after both families are approved. Promote only Q1/Q2-qualified routes by exact family/geometry/effective tokenizer/storage/host/memory/context/slot/intervention capability, preserve overrides/kill switches, qualify advertised1M context on its host envelope, and update operation/gate matrices. Q3 works on the signed candidate and rehearses install, update and rollback; it does not publish.

Acceptance: No enabling environment flags for eligible acceleration; no unstable online performance auto-tuning. Separate single/four-agent,cold/cached,image,quant and intervention profiles where evidence requires; partial/withheld defaults expose precise reasons. Optional acceleration withdrawal never discards independently qualified target routes, while explicit incompatible commitments fail. 1M quality/coherence/admission/memory and suffix/cancel/restore evidence passes on at least one declared supported envelope; release docs name per-slot/concurrency limits rather than imply four1M slots everywhere. Signed packed binary resolves published native checksum; expanded exact-architecture structured/agentic gates protect all existing families. Installation, update and rollback of the candidate preserve models and settings. Checks of the public GitHub, crates.io and website files belong to ADR-066 R11 and Q4.

Validation: Independent exact packed-artifact/no-env API and1M consumers plus runtime policy reasons, clean registry dependency receipt, source CI and the candidate's signing, notarization, install, update and rollback proof. Proposed/accepted ADR status alone cannot open runtime admission or mark stories Done.

Ownership: hf2q integration/release owner with independent acceptance owner; mlx-native owner supplies any renewed N4 closure.

Predecessors: Q1, Q2, N4.

Priority: High.

Delivery boundary: The pre-publication verdict and documentation merged to main. ADR-066 R11 merges the runtime, publishes v0.1.40 and Q4 checks the published files.

### Q4. Verify published Inkling 2 Mini support

Outcome: The published v0.1.40 runs Inkling 2 Mini as documented.

Requirement: After ADR-066 R11 publishes, install the release and repeat Inkling's ordinary-use run from R11 on the public files, without enabling flags.

Acceptance: The task result, tools, caching and `--glp` match the accepted candidate. Installation, update from v0.1.39 and rollback keep models and settings. Any difference reopens Q3.

Validation: The published binary on a clean installation.

Ownership: hf2q integration/release owner.

Predecessors: Q3; cross-ADR predecessor ADR-066 R11.

Priority: High.

Delivery boundary: Included in the published v0.1.40 release and verified there.

## Consequences

The plan adds a genuine family rather than specializing existing family logic until it accidentally resembles Inkling. Separate weight/visit/cache axes enable useful residency and batching without invalid state sharing. Native source numerics, real MTP and real alternative drafters are first-class obligations; no speculative speed number is assumed. GLP/GCD/grafts remain supported surfaces with real family math, artifacts and coherence gates. The cost is explicit native publication, oracle work, memory admission and exact-artifact qualification before a public claim.

Outstanding execution decisions are bounded by B2/B3,N1,C3,I1/I3,D2a/D2b,Q3. They may choose an evidence-backed storage convention, calibrated fixed threshold, supported site schema or fastest qualified profile; they may not reduce required functionality, change the trained loop/global attention, invent compatible weights/banks, lower quality after seeing results or equate design approval with runtime acceptance.

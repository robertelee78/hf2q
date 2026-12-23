# hf2q Shipping Contract

> Terminology: "the peer" = llama.cpp, the pinned upstream GGUF engine (see NOTICE, data/llama_cpp_pin.txt).

Release line described by this checkout: `v0.1.39`. Treat it as a release
candidate until exact-artifact release proof establishes public availability.

This document defines the public hf2q product surface for `v0.1.39`. It also defines
the policy each environment variable is classified under. Per-variable
effects live in `docs/operator-env-vars.md`; this document sits one level above
and defines *what is supported*.

ADR-068 §D governs the shipped v0.1.32 single-checkpoint cache repair;
§F governs v0.1.33 cached-turn decode continuity. Eligible cached Qwen turns retain
DFlash2 decoding across prediction, cancellation and slot reassignment;
model-wide selection alone does not establish per-request engagement.
§H governs the v0.1.34 candidate's returning-history retention across auxiliary
branches that rewind to an older checkpoint, including shared generation-cue
tokens and a spill copy that cannot fit its existing budget.
The default remains K1+pending. Changed retention requires actual serving
consumers and native/resource proof, not an arbitrary rewritten-history or
full-profile performance claim. The unfinished ADR-063/ADR-067 optimization
campaigns remain independently scheduled work, not a gate or a completed-result
claim for this repair. Normal exact-source CI, signing, notarization, packaged
installation and all three publication channels remain mandatory.

The v0.1.36 correction enables the qualified default eight-row MMA DFlash2
verification route for eligible single-lane Qwen3.8 dense 27B targets with
uniform native Q8_0 matrices, including cached turns, without an opt-in.
Mixed quantizations, other geometries, multiple lanes, Exact mode and explicit
serial-FFN overrides retain their existing routes. This is alternate Class B
arithmetic, not a word-exact guarantee against the old route. Sampling,
thinking limits and cache policy are unchanged. Frozen exact gates remain
mandatory; this scoped correction neither qualifies unfinished campaigns nor
extends DeepSeek serving support.

The owner-approved v0.1.37 minimum release adds the audited
`deepseek41-mxfp4-lossless` Flash-1214 native serving profile, vanilla and with
the verified standard L40 GLP. Four slots × 1,048,576 context tokens per slot
requires the source-bound plan on the 512 GiB M5 Ultra. Ordinary default routes
need no performance opt-in or experimental acknowledgement. Native DSpark
and the verified L40 GLP remain active together at this operating boundary;
a requested policy never silently disappears. Extended modifier, agentic,
matched-performance and hardware qualification moves to v0.1.40; this release
does not claim those campaigns passed.

The v0.1.38 corrective candidate keeps those inference defaults and uses the
working Studio build rather than substituting an independently rebuilt
executable after testing. Real slot activity and loading-stage/count/age
visibility are included. Publication requires meaningful-answer and native
tool-continuation checks on the final signed file; HTTP success or signatures
alone do not establish working inference. User-compiled source binaries are
separate and are not qualified by the standalone result.

The v0.1.39 release streams DeepSeek V4.1 tool calls while the model writes
them, reads tool results in fewer steps, and makes large downloads resumable
and self-repairing. DeepSeek V4.1 serves at most four conversations at once; a
larger saved `max_slots` uses four and says so. GLP remains opt-in through
`--glp`. In v0.1.39, `hf2q convert` for V4.1 accepts only the official
DeepSeek-V4.1-Flash-1214 release. From v0.1.40 it accepts any complete source
with that architecture, including re-sharded and fine-tuned weights.

`hf2q info` and `hf2q serve` make the same check and give the same reason. A
missing or unusable extra, such as a drafter or a chat template, costs one line
and never blocks the model. [storage-types.md](storage-types.md) lists the
storage types each family runs.

**Anything not listed in Category 1, its explicitly named appendices, or
Categories 2–3 below may be removed or relocated without notice** — it is not
part of the supported surface. Support is per operation; conversion support
does not imply native generation or serving support.

---

## Category 1 — Production contract

What the default release binary does with **no environment variables set**.
The exact model-family surface is explicit below; no family inherits another
family's graph, cache, or scheduler contract by approximation.

### Supported family and command matrix

| Family / emitted GGUF architecture | `hf2q convert` | Native runtime surface | Boundary |
|---|---|---|---|
| Gemma 4 (`gemma4`, including source-matched projectors) | Supported | CLI generation and OpenAI-compatible chat, SSE, tools, embeddings, and qualified vision serving | Uses the Gemma graph and cache contract only. |
| Qwen3.5 / Qwen3.6 (`qwen35`, `qwen35moe`) | Supported | Text CLI generation plus OpenAI-compatible chat, SSE, tools, embeddings, retained-prefix reuse, and source-matched paired vision | Uses the shared Qwen35 autoregressive graph. Multimodal requests must pass the Qwen soft-token, DeepStack, 3D-position, and projector-binding checks. |
| Qwen3.8-27B (`qwen35`) | Supported; an ordinary conversion of a multimodal source automatically publishes the bound text GGUF and F16 projector pair | The Qwen35 surface above, including the qualified SlotAware paired-vision, exact-speculation, and long-context decode paths | `hf2q generate` is text-only; paired vision uses `hf2q serve --mmproj` through `scripts/serve_qwen38_opencode.sh`. The text and projector provenance/digests must match. |
| Legacy Qwen 3 MoE (`qwen3moe`) | Supported | None | Conversion-only. It is not silently routed through the `qwen35moe` runtime. |
| Standalone Qwen3-VL dense (`qwen3vl` / `qwen3_vl`) | Supported | None | CLI generation and server startup fail closed before loading weights pending the ADR-041 engine seam. Qwen3-VL MoE conversion/runtime is unsupported. This is distinct from the qualified Qwen3.8 text/projector pair. |
| DeepSeek-V4 (`deepseek4`) | Supported | CLI generation and OpenAI-compatible chat, SSE, tools, and retained-prefix reuse | Uses the DeepSeek-V4 graph and compressed-cache contract only. No embedding path: `/v1/embeddings` against a DeepSeek-V4 serve returns 400 `embeddings_unsupported` (ADR-062 D2) until an embedding path lands. |
| DeepSeek-V4.1-Flash-1214 (`deepseek41`) | Audited `deepseek41-mxfp4-lossless` profile | Text CLI generation on the serving engine and native OpenAI-compatible chat, SSE, tools, retained-prefix reuse and checkpoint-bound standard GLP | Four-slot 1M capacity is source/artifact/hardware-bound. No 0731 fallback or embeddings. Other profiles keep their existing gates. |
| BERT / Nomic-BERT (`bert`, `nomic-bert`) | Supported | OpenAI-compatible `/v1/embeddings` when loaded with `--embedding-model` | Embeddings-only; no chat generation. |
| Llama 3 / MiniMax M2.7 (`llama`, `minimax_m2`) | Supported | None | Conversion-only; no native generation or serving graph. |

Variants and operations absent from this matrix are unsupported and must fail
closed rather than entering an approximately compatible loader, template,
cache, or forward graph.

### Flash-1214 minimum release boundary (ADR-066)

Use the complete owned lossless split generation, including its Engram shard.
`hf2q serve MODEL --ctx 1048576 --max-slots 4` keeps the ordinary native
defaults; add `--glp` to select the pinned checkpoint-correct L40 vector.
An explicit `--glp PATH --glp-alpha DOSE` preserves the chosen artifact and
finite dose. Omit GLP to disable steering. Required missing, corrupt or
incompatible GLP bytes fail before weight allocation, not as unsteered serving.
The L40 capacity profile does not qualify arbitrary standard or native vectors.

`hf2q info` and the canonical `scripts/serve_deepseek41_opencode.sh` use the
same static plan as loading. `CHECK_ONLY=1` inspects without loading; actual
device capacity and the serving ledger are still checked before mapping.
Each configured slot has its own full logical context; four slots do not divide
a single 1M grant. Default route selection and fallback reasons appear under
`measurement_snapshot.active_controls.default_routes` in `/hf2q/v1/runtime`.
Eligible plain serving and the audited L40 GLP composition retain automatic
native DSpark. A missing or unusable drafter or projector does not block the
model; one line says so. GLP retains the generic 2,048-row graph; it does not
inherit the plain route's wide-solo allocation profile.
`HF2Q_DEEPSEEK41_SPECULATION=off` disables drafting only. The exhaustive
composition matrix and DFlash2 are deferred, not passed.

Vision is optional. `--mmproj PATH` names any projector file for this model:
its tensors are checked, not its name or publisher, and its weights may be
BF16, F16, F32 or Q8_0. `HF2Q_DEEPSEEK41_VISION=on` (`VISION_MODE=on` in the
launcher) instead uses the projector an hf2q generation binds. A text model
published without its image routing weights cannot answer image questions, and
the load says so. Drafting stays on with vision. When memory admission has to
drop the drafter, startup prints the reason. Image spans count against context
and oversized requests are rejected.
`hf2q generate` runs one text prompt on the same engine and drafter as `serve`.

### Default route of a DFlash2 target (ADR-067 D6)

With no environment variable set, `hf2q serve` runs the fastest qualified
route of the model it loads. For a Qwen target served SlotAware with one to
four slots that is DFlash2 with the pinned descriptor's route profile, when
the target is a pinned pair (produced by hf2q from the exact source of a
pinned descriptor: Qwen3.8-27B, Qwen3.6-35B-A3B) or has that target's
architecture and shapes (a fine-tune or another quantization of the same
base, with or without hf2q provenance). The drafter is taken from the
Hugging Face cache at its pinned revision, or downloaded into it and
verified before the target is loaded; its identity checks do not depend on
the class. The profile is applied switch by switch: a switch whose kernels
do not admit the artifact's storage, or whose prepared planes do not fit in
memory, keeps its own default and the drafter serves with the rest. A MoE
target qualifies only when its batched MoE verification route is admitted
for its storage (a static rule read from the header; the server never
monitors acceptance or changes route after the load). Every other model
(other shapes, another family, another scheduler, more slots) runs the route
it ran before, bit for bit. Memory-carrying routes are admitted within what
the host reports available at the load once every engine's commitment, the
model file, the KV budget and 8 GiB are set aside, and a host that cannot
run a route's kernels leaves that switch off; a release-gate run must therefore show
`profile=full`, which its Q5 case checks. The default never fails startup
on its own account: a drafter that cannot be obtained or bound, too little
memory for the drafter, and a load that fails with DFlash2 selected each
fall back to the prior route with the reason logged. One INFO line per load,
`DFlash2 policy resolved`, and the `active_controls.dflash2` object of
`/hf2q/v1/runtime` record the policy, the selection and the class
that qualified the target, the descriptor, the target's own source identity,
the drafter source, the withheld switches with their reasons and every
switch with its value and source. `HF2Q_DFLASH2=0` is the kill switch for
the whole bundle; each profile switch remains an individual escape hatch.
The policy, the profile table and the memory formula are in
`docs/operator-env-vars.md` (DFlash2).

### Repository model operands and managed local artifacts

hf2q `v0.1.29` accepts `owner/repository[:QUANT]` as the common
model operand for `convert`, `serve`, and `chat`, as governed by ADR-051.
`serve` and model-targeted `chat` prefer hf2q-bound local authority, then a
unique compatible structural match among manually downloaded or canonical
hf-hub-cache bytes. Structural matching uses catalog quant/size plus bounded
GGUF metadata, tokenizer, tensor layout, and runtime support; it intentionally
does not claim immutable payload identity or hash the full model. They
then use a compatible hosted GGUF and fall back to hf2q-native source
conversion only when the repository has no supported hosted GGUF. An explicit
quant selects exactly that quant; an unqualified request prefers the most
recently used compatible local quant, then the newest compatible local
materialization, then the setup/live hardware recommendation and nearest lower
hosted tier. If no recommended-or-lower hosted artifact exists, it uses the
nearest higher tier that already passed automatic runtime resource admission
before attempting native source conversion.

`convert` never uses a hosted pre-quantized GGUF as its result: it downloads
source weights and executes hf2q's native conversion and quantization. Without
`--output`, remote conversion writes beneath
`${XDG_DATA_HOME:-$HOME/.local/share}/hf2q/models/<owner>/<repository>/<immutable-revision>/`.
The readable owner/repository hierarchy is the only new-write layout;
`v2-<hex(UTF-8 repository)>` and `<owner>__<repository>` remain read-only
legacy compatibility.
The quant suffix and `--quant` are equivalent and conflicting values fail
before payload transfer. A matching receipt-verified hf2q conversion is an idempotent
success.

Hosted GGUF and hosted projector payloads remain in the authenticated standard
Hugging Face cache. After complete size/SHA-256 verification, hf2q publishes a
managed final-leaf symlink to the digest-named cache blob; it does not copy,
clone, hard-link, or move that payload into the managed root. A managed cache
link is reusable only while its sidecar, digest-named repository blob, and
exact-revision snapshot still resolve to the same retained inode. Native-Xet
downloads expose measured completed/total bytes, percentage, transfer rate,
and ETA in interactive startup UI, with bounded stable progress lines for
non-TTY output. Before the first Xet session, Apple Silicon hosts with at least
64 GiB physical memory select upstream high-performance mode unless either
upstream mode variable is explicit; all other hosts retain adaptive defaults.

For a selected supported multimodal text artifact, `serve` and model-targeted
`chat` automatically reuse or retrieve one unambiguous revision-matched
projector and run the existing pair-admission checks. Automatic projector
failure warns and continues text-only; explicit `--mmproj` remains fail-closed.
An explicit local text-GGUF path also auto-loads a valid bound or unambiguous
present sibling projector without contacting the Hub.
`hf2q serve list` and `hf2q chat list` show the read-only local inventory
without Hub traffic or full-payload hashing.

- Batched `forward_prefill_batched` (default-on since ADR-028
  iter-344; per-token `forward_prefill` was 14-45× slower than peer).
  Opt out to per-token via `HF2Q_BATCHED_PREFILL=0` for parity
  diagnostics — see Category 2.
- KV representation is family-specific. The canonical Qwen launcher uses
  TQ-packed 8-bit K/V without an F32 shadow; `HF2Q_TQ_KV=0` is the explicit
  conventional-F32 diagnostic. DeepSeek and Gemma retain their own qualified
  cache contracts rather than inheriting Qwen's representation.
- Default decode (single-buffer or dual-buffer internal tuning; not
  user-configurable).
- **Auto Q8 lm_head** with exact F32 rerank, selected when
  `hidden_size % 32 == 0` **and** F16 lm_head weight > 256 MB;
  otherwise F16.
- **Public by 0.1.6; strengthened through the 0.1.8 release:**
  Qwen3.5/Qwen3.6 and Qwen3.8 generation and OpenAI-compatible
  serving use the shared autoregressive `qwen35`/`qwen35moe` graph by default.
  Slot-aware Qwen prefill
  is bounded and scheduler-yielding; no `HF2Q_QWEN36_AUTOREG` activation is
  required. This default contract is the plain-text unary/SSE chat surface,
  including native tools, reasoning, grammar, and retained-prefix
  continuations. SlotAware multimodal work retains and validates soft-token,
  DeepStack, and 3D-position state and advances prefill in bounded transactions;
  the exact source-matched Qwen3.8 text/projector pair also passed the
  first-image-after-text cache-reuse gate. Unbound projectors and unsupported
  request geometries fail closed. The separate chunk-scan prefill experiment
  remains Category 3.
- **Public by 0.1.6; strengthened in the 0.1.7 release:** long
  plain-text Gemma SlotAware prefill advances in
  at most 4,096-token transactions, split at the stable-prefix boundary. The
  transaction publishes all configured per-layer cache cursors together.
  Compatible installed prefill states may share those 4,096 aggregate rows;
  the bound never multiplies by the number of slots. Long soft-token work
  remains fail-closed until a resumable graph is proven.
- **Public by 0.1.6; strengthened in the 0.1.7 release:** DeepSeek
  meaningful cached suffixes use the same
  atomic resumable verifier transactions as cold prefill. Lopsided cold waves
  use an interactive budget of up to eight decode tokens between prefill slices
  capped at two native windows. When a filling cold cohort still has another
  cold request queued, cold-wave unary decode is deferred through its draining
  phase while any cold prefill remains and full 2,048-token transactions
  resume; unary output could not be delivered before that barrier. Streaming
  and warm decode remain responsive. Without a runnable visible decoder, the
  full prefill transaction is also restored.
  Outside a cold-cohort barrier, staggered warm work may occupy any free
  physical slot. Two to four already-runnable compatible warm matrix suffixes
  may share one layer-local FFN/MoE transaction while attention and cache writes
  remain sequence-local; aggregate rows never exceed 2,048, and no request
  waits or is skipped to form a cohort. Cancellation restores only a valid, position-consistent
  pre-request turn anchor; poisoned or inconsistent state resets fully.
  The 0.1.7 release also pairs large automatic MoE gate/up
  projections through the routing-schedule primitive introduced in
  `mlx-native 0.10.10` and retained by the registry-pinned `mlx-native` dependency.
  Decode-sized and forced diagnostic routes remain independent;
  native microbenchmarks do not replace the exact packed hf2q hardware gates.
- A typed fatal Metal command-buffer/watchdog/ignored-submission error, or an
  independently observed transaction deadline that never returns, fails the
  affected Qwen, Gemma, or DeepSeek worker closed. Every owned reply
  terminates once; saturated SSE consumers cannot block fatal fanout; no cache
  reset or later GPU submission is permitted. `/health` remains process
  liveness while `/readyz` and new generation fail closed. OS process
  supervision, not an in-process slot reset, owns device recovery.

### Required gates before merging

Every Gemma change that could affect the forward pass or lm_head must pass
`scripts/release-check.sh`:

| Gate | Floor |
|---|---|
| `short_hello` exact-byte match vs locked peer reference | ≥ 29 bytes |
| `sourdough` common-byte-prefix with the peer | ≥ 3094 bytes |
| `sliding_wrap` common-byte-prefix with locked hf2q reference | ≥ 700 bytes |
| Decode perf sanity on the sourdough prompt | ≥ 95 tok/s |

Before a Qwen SlotAware serving change merges, it must additionally pass the
applicable gates below from a clean packed artifact that resolves the
published, checksum-pinned `mlx-native` dependency. The resulting evidence is
authority for those model/serving bytes; an unchanged distribution-only
descendant does not rerun it merely to publish the CLI:

| Gate | Contract |
|---|---|
| Hosted model-free gates | Bounded 2,048-token plan, decode-first `Mixed`, cold round-robin, fatal fanout, readiness, request-boundary tests, stable fixture bytes, and the receipt-parser negative matrix pass in CI. |
| Apple-Silicon artifact gates | Cross-layer/MTP cursor-ledger coherence and transaction-boundary cancellation pass against the packed candidate; these require the native cache/model path and are not inferred from hosted scheduler tests. |
| Exact overlap | The deterministic 552-token SSE lane is enqueued immediately before the 87,972-token/347-tool lane; the short lane makes semantic progress while the long lane completes exactly 42×2,048 + 1,956 prompt tokens. |
| Disconnect | Dropping the long SSE is observed at a transaction boundary, releases the same physical slot once, and a following request succeeds. |
| Agentic four-slot gate | Required/automatic tools, unary/SSE, tool-result continuation, exact arguments, and retained-prefix reuse pass for four independent slots. Qwen uses the canonical prompt-visible `/opt/hf2q/Cargo.toml` path, a direct-tool system instruction, and an unambiguous completed-tool-result envelope; their SHA-256 identities are receipt-bound so an ephemeral package path or prompt rewrite cannot silently change the workload. |
| Qwen3.8 exact speculation | `scripts/qwen38_speculation_ab.sh` requires the expected `MODEL_SHA256` and runs fresh one-slot servers in fixed OFF/AUTO/AUTO/OFF order from the same binary and artifact. Each arm executes three deterministic code prompts and three repeat-heavy prompts; all 24 `choices[0]` values must be byte-identical, AUTO must record accepted target-verified proposals, and each workload's six-sample per-mode median throughput must improve by at least 5%. The exact artifact must also pass required-tool unary, tool-result continuation with nonzero retained-prefix reuse, valid SSE plus one `[DONE]`, cancellation recovery, and a four-slot exact-output wave. The four-slot wave is a correctness gate only until a true width-N body/head establishes aggregate throughput; scalar slot interleaving must not be marketed as batched speed. |
| Qwen3.8 production-default short/long decode | The exact packed binary and pinned model run one fresh ordinary one-slot server without route overrides. Both the original short prompt and a 100K–120K prompt must finish 512 greedy output tokens with valid unary responses, correct model identity, request-local decoder accounting, readiness and clean shutdown. DFlash2 must actually engage and accept strictly more than half of the generated tokens after the prefill seed; startup/prewarm selection alone does not qualify. Independently replay raw artifact hashes, response/log timing within two seconds and continuous Nominal/Fair thermal coverage with no gap above five seconds. Required structured unary/SSE/native-tool coverage remains separate. This is noncomparative execution evidence, not a new speedup or streamed semantic-TTFT claim. The operator retired the historical mandatory GQA ABBA comparison on 2026-12-11; its unchanged scalar-short/GQA-long witnesses, exact outputs, 15% gain, 2% short-regression, 5% spread and comparative thermal criteria remain available only through the explicit `qwen38-gqa-benchmark` diagnostic profile, never by disabling production defaults in release qualification. |
| Native lifetime/fatal recovery | Exact-artifact hardware waves keep command-buffer and CFString populations bounded and reject every timeout or ignored-submission signature. Packed model-free fail-stop and supervisor tests inject the fatal return/dead-worker state, prove no post-fatal submission, preserve `/health` as process liveness, and require `/readyz` plus new generation to fail closed. The hardware gate does not intentionally poison Metal. |

The shared cross-family changes additionally require:

Every enabled text-generation runtime architecture MUST have a protected
reference artifact pass the r2c structured-output conformance gate through the
ordinary OpenAI-compatible API using the exact signed binary selected for
publication. The architecture matrix is exactly `gemma4`, `qwen35`,
`qwen35moe`, and `deepseek4`; `qwen35` is exercised by the Qwen3.8 reference
artifact and `qwen35moe` by the Qwen3.6 reference artifact. Dense and MoE
checkpoints that share one GGUF architecture also share the post-logits grammar
runtime; the gate MUST bind and verify each reference artifact's actual
`general.architecture` so a same-branch substitution cannot falsely satisfy
the matrix.

The gate covers empty and nested ReviewLens Stage 6 branches, CWE Stage 9
primary/related/null branches in unary and SSE form, and an adversarial
`const`/`additionalProperties` constraint. Each receipt binds the source,
crate, signed binary, model digest and architecture, requests, raw responses,
and reconstructed stream bytes. The protected release workflow MUST consume
the resulting cross-family manifest before publication. The revision-bound r2c
schemas are conformance test vectors only; hf2q MUST NOT depend on r2c code or
services at build time or runtime. This gate proves request compatibility and
constraint enforcement; it does not promise equal semantic quality from every
third-party checkpoint.

The hardware binary is compiled only from the `.crate` unpacked into a fresh
temporary directory outside the source checkout. That build uses a fresh,
checkout-disjoint `CARGO_HOME` and target directory, clears Rust toolchain,
compiler, documentation, flags, wrapper, target, and profile override
variables, and rejects Cargo config anywhere in the packed root's ancestry.
Release build scripts, proc macros and the final hf2q binary MUST use the
checked-in `strip = "none"` rules in `[profile.release.build-override]` and
`[profile.release]`. Rust's deferred debuginfo stripping can leave the
LINKEDIT string pool only four-byte aligned, which macOS 27 rejects for
helper dylibs; ld64's unstripped output is pointer-aligned. The packed
candidate MUST also prove that every generated dylib and the final hf2q
Mach-O have a LINKEDIT string-pool offset aligned to eight bytes before any
candidate is signed.
Its dependency receipt binds the packed `Cargo.lock` and raw `cargo metadata`
bytes, including the exact registry-pinned `mlx-native` version, source and checksum.
The protected release workflow rehashes and revalidates those downloaded raw
files, then requires its newly packed `Cargo.lock` to be byte-identical before
publishing.

The protected cross-family gate content-hashes a model artifact once for each
stable file identity. It records the exact path, digest, device/inode, size,
modification time, and change time in the self-hosted runner's persistent tool
cache. Later release attempts, child gates, and the terminal manifest boundary
reject a changed or replaced file using that receipt without rereading the
complete GGUF. Standalone harnesses without a parent receipt continue to verify
the full model digest themselves.

The workflow replaces its step shell with a process-group supervisor before
starting the hardware gate. Cancellation terminates that scoped group, so an
in-flight compiler, model runtime, and power helpers cannot survive a canceled
job as orphan processes.

Release performance evidence binds the effective macOS power mode rather than
the presence of an AC cable. Battery execution MUST use High Power Mode; AC
execution MAY use Automatic or High Power Mode. The live numeric mode is
sampled throughout the run and MUST remain unchanged. Low Power Mode and
Battery Automatic mode fail closed. The power source is recorded, but cable
and charge management remain operator responsibilities. Sleep/wake event,
thermal-state, host-contention, and `caffeinate` assertions remain mandatory.

Calibrated macOS gates compile the checked-in Foundation thermal-state helper
once before any model load and reuse that executable for every observation.
They must not launch the Swift interpreter/compiler inside the sampling loop.
The helper source, compiler, executable result, and returned state are
validated fail-closed; cleanup may remove only the exact private probe path.
This implementation rule preserves the existing two-second measurement
cadence, five-second maximum gap, eight-second settle-gap limit and all
product-latency SLOs.

For sustained inference, the accepted workload envelope is **Nominal or Fair**,
including start, trailing settle, measurement and terminal samples. The
operator corrected the former nominal-only policy on 2026-12-10:
[Fair](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum/fair)
means slightly elevated temperature, not a model-correctness failure or a
prerequisite for physical cooling intervention.
[Serious](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum/serious)
and [Critical](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum/critical)
reduce performance and remain outside this qualification envelope. Invalid,
missing, backwards or gapped telemetry still fails closed. A pressure sample
may precede a later valid settle interval; it must remain in the raw log.

Receipts retain actual Fair/non-Nominal/over-limit counts, hashes and phase
alignment; Fair is never relabeled Nominal. Admissible thermal state is not
proof of equal device clocks or comparable performance. Performance claims
still require matched inputs/settings/hardware, warmed paired or interleaved
controls and the governing noise analysis. A thermal qualification refusal
does not itself establish incorrect inference. Earlier failed runs remain
failed; only fresh exact-candidate evidence qualifies the corrected policy.

DeepSeek calibrated phases also sample the host process table at every thermal
observation. The release gate's isolated process group is the ownership
boundary: its sealed server, shell harnesses, and prebuilt test binary are
allowed, while any compiler (`cargo` or `rustc`), any `llama-cli` or
`llama-server` runtime, and every `hf2q` or `hf2q-*` process outside that group
invalidates the measurement. Contention resets the trailing 60-second settle
window and fails an active measurement; the guard never signals foreign work.
Separate settle and measurement logs are content-hashed into the
offline-verifiable receipt and must match the thermal sample timestamps and
phases exactly. This is an evidence-integrity gate, not a load-average
threshold or a latency rebaseline.

DeepSeek interactive overlap, cached-suffix recovery, cache lifecycle and
structured outputs each run in a separate mandatory ticket and fresh server
process. Every ticket retains the 520-second TERM and 540-second wall bounds,
owned cleanup, independent telemetry and its own required raw receipts. All
four must pass; splitting the work does not relax any request-level latency,
token, tool, cache or cancellation assertion.

| Family | Candidate artifact gate |
|---|---|
| Gemma 4 | Fresh-versus-reused bounded output parity at the 4,096 boundary and the non-aligned 8,193-token tail; aggregate cross-slot and installed-state transaction rows remain <=4,096 at both four and eight configured slots; short-SSE/long-prefill overlap; transaction cancellation; existing agentic/cache gate; bounded native object populations. The two four-slot calibrated waves retain the default latency limits, run before the destructive 175K/120K soak, and each require a trailing 60 seconds within Nominal/Fair plus fail-closed two-second sampling through the complete cold/cached/tool-result sequence. The experimental eight-slot correctness/aggregate-cap wave is not a latency SLO, but its 40-second TTFT, 60-second whole-response, and 30-second tool-result functional ceilings are accepted only after the already-loaded eight-slot process receives its own trailing 60-second Nominal/Fair settle and continuous full-wave thermal receipt binding all eight cold requests. The transaction cap is not accepted until this passes. |
| Qwen3.5 / Qwen3.6 / Qwen3.8 | Bounded 2,048-token SlotAware prefill, exact short-SSE/long-prefill overlap, cancellation recovery, four-slot agentic/tool/cache semantics, and native lifetime checks pass. Qwen3.8 additionally requires the production-default short/long and structured-output evidence above; speculation promotion retains its own matched correctness/performance proof, while the historical GQA ABBA is a separate explicit diagnostic. A multimodal candidate also requires a source-matched text/projector receipt, GPU vision execution, correct first-image semantics, nonzero retained-prefix reuse for an image following a text anchor, and a healthy `/readyz` result. |
| DeepSeek-V4 | Cached suffix spanning at least three native transactions with a live decode peer; middle-transaction cancellation and recovery; lopsided cold SSE progress with terminal parking; the four-agent cold/cached/tool gate twice using the immutable `full-context-agentic-v2` prompt contract and its `2c894c9e…b4ef` repository context, exactly 6,684 insertion-ordered prompt tokens per agent, explicit rejection of the 6,685-token legacy key-sorted rendering, zero cold reuse, and the literal 60-second cold bounds. The contract binds all request/render/token hashes, the historical 8,912-byte tool result, the exact 6,676-token recovery anchor, and the 2,798-token continuation suffix. The ceiling remains 9.2 seconds below the current thermally valid matched peer median. Each calibrated wave starts only after at least 60 seconds of Nominal/Fair, process-contention-free samples at five-second cadence with no hf2q/peer model runtime loaded, then remains under fail-closed two-second thermal and host-process sampling until all four atomic cold receipts exist. Four cold prefills may run in one bounded cohort; terminal cold unary lanes publish together, and only a warm 1–8-token recovery suffix may align four compatible decode cursors before cached work. Large tool-result suffixes remain interleavable. The same live caches must finish cached unary/SSE, automatic tool choice, and tool-result continuation under the unchanged 15/15/15/35-second bounds. Before those waves, a prebuilt exact-artifact test binary launched from a minimal clean-environment whitelist must pass B=2/3/4 non-aligned warm-prefix cooperative state/logit/subsequent-token parity and its alternating five-pair N=4 speed benchmark, plus the exact four-lane decode proof across at least 130 steps and ratio-four/ratio-128 boundaries. The sustained cooperative-prefill and decode microbenchmarks each require their own 60-second Nominal/Fair, contention-free settle and remain within Nominal/Fair under continuous two-second telemetry; Serious or Critical thermal samples or forbidden host work fail either qualification gate. The decode proof must show bit-identical per-lane state, logits, cache, and recurrent data; 92-to-23 command-buffer and four-to-one synchronization topology; and a positive alternating-order median. Release independently rehashes the raw timing, test, thermal measurement/settle, and host-contention measurement/settle files, recomputes medians and speedups, and replays both validator families. Each wave's rehashed server log must contain positive post-publication warm-prefill transactions and exact warm B=4 decode selections; cold server completion and client publication must remain cohort-synchronized. The thermal receipt binds the four cold-receipt names and hashes; semantic/tool parity and retained-prefix counts remain unchanged. |
| Gemma 4 + Qwen35 family + DeepSeek-V4 | The generic fail-stop ownership test covers origin, installed, buffered, and pre-close-permitted replies; synthetic dead workers keep `/health` live while `/readyz` and new generation fail with 503. |

---

## Category 2 — Supported operator knobs

User-facing escape hatches. Stable in the contractual sense: we will
not remove or silently change them without an ADR.

ADR-050 removes ordinary serving configuration from this environment table.
Context, scheduler, max active slots, shared KV residency, repetition penalty,
and thinking defaults are typed CLI/config state with CLI precedence. The
complete lexical audit and remaining promotion/internalization queue are in
`docs/env-var-inventory.md`; a canonical-launcher variable is not considered
good operator UX merely because a release script exports it.

| Var | Values | Purpose |
|---|---|---|
| `HF2Q_LMHEAD_Q8` | `1`, `0`, unset | Force Q8 on, force F16, or auto-select. Escape hatch for models the auto heuristic classifies incorrectly. |
| `HF2Q_QWEN_SPECULATION` | `off`, `auto`, unset | Live Qwen SlotAware speculation policy. Unset resolves once per worker: `off` for dense artifacts (Qwen3.8) on SlotAware workers that selected joint decode and have `max_slots` ≥ 4, where ADR-063 D1 measured `auto` slower than `off` (own-output makespan ratio 1.020, 95% CI 1.0095–1.0308; `docs/research/adr063-d1-speculation-qualification.md` §7); `auto` for SerialFifo, fewer than four slots, workers without joint decode and MoE artifacts (the unset default since 2026-08-21). Auto preserves the target sampler/grammar state, requires coherent request-owned cache metadata, and cost-gates history lookup and fixed-K3 MTP independently. Unsupported semantics and runtime failures fail closed to ordinary decode or invalidate the affected slot; invalid values warn and resolve to off. Explicit values always win: `auto` opts in, `off` is the escape hatch. |
| `HF2Q_DECODE_MVN` | `0`, `1` | Exact-tree Q4_K/Q6_K multi-column matvec routing. The default is `1`; a Qwen3.8-identified model resolves `0` for itself at load because its K=3 verifier is qualified on the weight-amortized width-four route. The per-model policy is frozen into that model's kernel registries and the process environment is never written, so other models keep `1` regardless of load order. An explicit value is an operator override for every model in the process. |
| `HF2Q_DECODE_MV_EXT` | `0`, `1` | Weight-amortized multi-column matvec routing. The default is `0`; a Qwen3.8-identified model resolves `1` for itself at load. K-quants route only at widths 4–8; legacy Q4_0/Q8_0 route at widths 2–8. Unlike the byte-exact default-on mvN route, `mul_mv_ext` is not bit-exact, so the default remains Qwen3.8-scoped and per model. An explicit value is an operator override for every model in the process. |
| `HF2Q_QWEN_GQA_Q2` | `auto`/unset, `off`/`0`/`false`, `on`/`1`/`true` | Qwen3.8 long-context TQ-HB selector. Auto uses the bit-exact Q2 cooperative kernel only at KV length ≥8,192 and only for its hard D=256/GQA/no-mask geometry. Off is the supported escape hatch. On cannot bypass geometry checks. Invalid values fail safe to off. |
| `HF2Q_DFLASH2_GPU_TARGET_TOKENS` | unset, `0`/`off`/`false`, `1`/`on`/`true` | DFlash2 proposal-to-target handoff. The pinned dense Qwen3.8 descriptor defaults on after a matched same-binary Q5 pair passed with identical workflows and final source. `0` restores staged host handoff. The Qwen3.6 MoE descriptor defaults off and its route profile sets `1` when DFlash2 is selected; explicit `1` is admitted on both Qwen adapters. Gemma adapters default off and explicit `1` refuses checkpoint load until their dynamic-row transaction is qualified. A blank value is unset; other invalid values refuse load. |
| `HF2Q_DFLASH2` | unset (auto), `0`/`off`/`false`, `1`/`on`/`true` | DFlash2 policy (Category 1 default route above). Unset selects DFlash2 and its route profile for a pinned pair or a target with a pinned target's architecture and shapes, and otherwise keeps the prior route; it never fails startup. `0` is the kill switch: no drafter and no profile, the prior promoted route. `1` requires DFlash2 and fails startup when the target is in neither class or the drafter cannot be obtained. Other values refuse startup. |
| `HF2Q_DFLASH2_CONFIG`, `HF2Q_DFLASH2_WEIGHTS` | paths, unset | Explicit drafter checkpoint, used only when both are set; otherwise the pinned Hugging Face cache snapshot is used or downloaded. The identity checks are the same for either source. |
| `HF2Q_GEMMA_FULL_INPUT_CHECKPOINT` | unset, `0`, `1` | Gemma 4 full-input checkpoint (ADR-063). Unset: on for Gemma Hybrid/TQ8 SlotAware 1–4 when the provisioned geometry holds two CPU anchor generations per slot inside the 1536 MiB quota; otherwise off without refusal. `0` is the kill switch. `1` forces it and refuses startup on an unsupported substrate. Other values refuse startup. Tool-result turns resume from the slot's checkpoint of the previous full input. See `docs/research/adr063-gemma-four-agent-reuse.md`. |
| `HF2Q_GEMMA_JOINT_WARM_PREFILL` | unset/`1`/`on`/`true`, `0`/`off`/`false` | Gemma 4 joint warm prefill (ADR-063 Stage 1). Unset: same-step warm tool-turn suffixes (each longer than 32 tokens, cohort ≤4,096 rows) prefill in one transaction whose every lane is bitwise equal to its per-slot prefill. `0` is the kill switch (per-slot warm prefill). Invalid values warn and keep the default. See `docs/research/adr063-gemma-four-agent-reuse.md`. |
| `HF2Q_GEMMA_JOINT_COLD_PREFILL` | unset/`1`/`on`/`true`, `0`/`off`/`false` | Gemma 4 joint cold prefill (ADR-063 Q4-GEMMA-COLD). Unset: simultaneous cold first turns with an exact pre-generation boundary of at least 33 tokens (all slots idle, two or more lanes, ≤4,096 rows) prefill in one transaction whose every lane is bitwise equal to its per-slot admission. `0` is the kill switch (per-slot admission). Invalid values warn and keep the default. See `docs/research/adr063-q4-gemma-cold-design.md`. |
| `HF2Q_GEMMA_WARM_TILED_ATTENTION` | unset/`tensor`, `0`/`off`/`false`/`stock`, `1`/`on`/`true` | Gemma 4 warm-prefill attention kernel (ADR-063 Stage 2). Unset: the tensor-API flash attention of the Gemma 4 release gate (default since v0.1.30; one sequence per dispatch, suffixes under 32 tokens keep vec-hybrid, joint cohorts stay bitwise equal to per-slot prefill); on a device without the Metal tensor API unset falls back to vec-hybrid without refusal and an explicit `tensor` refuses the model load. Its global-layer scratch is bounded to the larger of 512 MiB and one sequence's dense K/V of one layer (4 KiB per key on 26B-A4B), plus one 64 MiB mask, for any lane count. `0` is the kill switch (vec-hybrid). `1` opts in to tiled F16 flash attention, which changed the code written on the canonical four-agent task. Other values refuse the model load. See `docs/research/adr063-gemma-four-agent-reuse.md`. |
| `HF2Q_GEMMA_DECODE_ATTN_NE` | unset/`4`, `2`, `0`/`off`/`false`/`stock` | Gemma 4 decode attention head split of d256 layers (ADR-063 gap program). Unset: NE 4, the release-gate route (default since v0.1.30; numerics class B against stock, bitwise equal across the three decode paths). `0` is the kill switch (stock kernels). Other head dimensions keep stock. Other values refuse the model load. |
| `HF2Q_GEMMA_DECODE_DENSE` | unset/`row_exact`, `stock`/`0`/`off`/`false`, `mma` | Gemma 4 decode dense kernel (ADR-063 Q4-GEMMA-DECODE). Unset: the row-exact few-row mat-vec of the release gate (default since v0.1.30) for the weights it admits; every other weight keeps its stock route. `stock` is the kill switch. Other values refuse the model load. |
| `HF2Q_Q5_0_TENSOR_MM` | unset, `1`, `0`/`off`/`false`/`stock` | Q5_0 tensor matmul. Unset: on for a Gemma 4 model (default since v0.1.30, frozen into that model's registries), off for every other family (mlx-native's default). `1`: on for every family. `0` is the kill switch. Other values refuse a Gemma 4 model load. |
| `HF2Q_DEEPSEEK_ROW_EXACT_MATVEC` | unset/`1`, `0` | DeepSeek-V4 row-exact few-row products (ADR-063 Q4-DS4-RACE; default since v0.1.30). Bitwise equal to the stock routes; a product the kernel does not reproduce keeps its stock route. `0` is the kill switch. Other values refuse the model load. |
| `HF2Q_DEEPSEEK_TAIL_ROWS_STEP` | unset/`1`, `0` | DeepSeek-V4 rows steps over token-wise prompt work (default since v0.1.30). Bitwise equal to one-token steps; falls back to them while joint decode is unavailable. `0` is the kill switch. Other values refuse the model load. |
| `HF2Q_DEEPSEEK_BATCHED_ATTN_CORES` | unset/`1`, `0` | DeepSeek-V4 batched joint attention cores (default since v0.1.30). Bitwise equal to the per-row cores; a layer with a row at position 0 keeps them. `0` is the kill switch. Other values refuse the model load. |
| `HF2Q_BATCHED_PREFILL` | `0`/`false`/`off`, unset | Opt out of the default batched prefill path (Category 1) back to per-token `forward_prefill`. For parity diagnostics only — per-token is 14-45× slower than peer. Default-on since ADR-028 iter-344; decoupled from the `HF2Q_UNSAFE_EXPERIMENTS` ack at that iter. The remaining `sliding_wrap` long-sequence byte-parity gap is the operator-signed deferral (2026-04-16; see ADR-010), a coherence deferral — not a runtime error. |
| `HF2Q_STREAMING_PHASE3` | `1`, unset | ADR-014 P7 iter-3 production wire-up. Routes all 4 Phase 3 quantize dispatch arms (K-quant codec direct / ImatrixAdaptive / StaticQuantizer / DwqK) and Phase 4.5 quality measurement through the streaming `LazyTensorMap` pipeline (`quantize_via_streaming_borrowed` + `measure_quality_streaming_lazy`). Output is byte-identical to the eager path — every wired arm has a per-arm byte-identity gate. Currently a TEST INTEGRATION channel, not a memory win (wedge clones bytes ~2× peak briefly); actual memory savings land when iter-3 wholesale surgery removes the upstream `materialize_all()` bridge. Default OFF; default behavior unchanged. |

---

## Category 3 — Benchmarking-only (user-triggerable but unsafe)

Documented knobs for controlled measurement. Activating them requires
an explicit acknowledgment: `HF2Q_UNSAFE_EXPERIMENTS=1`.

Unqualified DeepSeek-V4.1 conversion and serving profiles retain this
acknowledgement and their existing refusal checks. The qualified lossless
Flash-1214 profile is described in Category 1; catalog membership or an
experimental acknowledgement never selects the 0731 graph as a fallback.

| Var | Unsafe-ack | Purpose |
|---|---|---|
| `HF2Q_QWEN_POOL_GROWTH_PROFILE=adr063-24g-v1` | **required** | Optional fixed Qwen native scratch-pool creation quota; default legacy unchanged. Requested invalid/unacknowledged/unsupported startup fails rather than serving uncapped. Text/tools only, 1–4 SlotAware slots, one worker/generation. Sticky refusal prevents ordinary replay/reuse. This is an enforcing domain policy, not whole-memory/model/performance admission; see operator-env-vars.md. |
| `HF2Q_LMHEAD_RERANK=0` | **required** | Measure raw Q8 argmax cost. Reintroduces the rare near-tiebreak flip (observed as mid-decode `<pad>` emission). |
| `HF2Q_CHUNK_SCAN_PREFILL=1` | **required** | Wave 5b iter 5 opt-in: route Qwen3.6 prefills at `seq_len > 64` through the mlx-native chunk-parallel delta-rule pipeline (`mlx_native::ops::chunk_gated_delta_rule::dispatch_chunk_gated_delta_rule_fwd`). This is a performance experiment distinct from the production autoregressive path. Decode parity ±5% (AC 5468) and walk-bar parity at pp4096+ (W-5b.3) are required before this experimental kernel can become Category 1. |

---

## Category 4 — Investigation-only (not part of product surface)

Internal scaffolding. Not listed in `docs/operator-env-vars.md` as
operator-facing; loaded through `src/debug/investigation_env.rs`
(centralized), not read ad-hoc in hot paths.

ADR-046's fixed-profile `source-teacher` characterization operator and closed
`source-teacher-acceptance-verify` command are hidden validation surfaces, not
public conversion, serving, or default behavior. Their minimal authenticated
calibration, exact-teacher, source-precision, and base-text-cache chain compiles
in release under ADR-048's reachability rule. The one-time AcceptanceHoldout
execution and comparison-minting routes were removed after their exact receipts
passed and were checked in; the retained verifier performs no Metal model load
and accepts no caller-provided receipt. Copied-execution evidence and trace
capture, exact Dynamic-frontier generation, selector/autoquant activation,
compatibility writers, and replay remain test-only or unavailable.

**Ack-required (known to risk correctness or runtime reliability):**

| Var | Notes |
|---|---|
| `HF2Q_F16_KV` | Known-worse KV cache representation; separate bug vs F32 path. |
| `HF2Q_SKIP_TQ_ENCODE` | Bisection scaffolding; produces garbage output. |
| `HF2Q_SKIP_TQ_SDPA` | Bisection scaffolding; produces garbage output. |

**Warn-on-activation, no ack (ineffective but safe):**

| Var | Notes |
|---|---|
| `HF2Q_GRAPH_OPT` | No measured win; reorder aborts on unannotated dispatches. |
| `HF2Q_LMHEAD_COMPARE` | Keeps both F16 and Q8 resident; inert (not wired into live decode). |
| `HF2Q_DUAL_BUFFER` | Internal perf tuning; default (3) is part of category 1. |

**Silent / read-only diagnostics (no warning, no ack):**

| Var | Notes |
|---|---|
| `HF2Q_WORKER_POOL_CENSUS=1` | Opt-in read-only Qwen owning-worker pool census at successful request completion. Default OFF; no allocator hooks/new waits/resets. HTTP reads last immutable record with age/exclusions; physical residency/external owners/lifetime high-water unavailable. |
| `HF2Q_PREFILL_DUMP`, `HF2Q_BATCHED_DUMP`, `HF2Q_BATCHED_LAYER_SCAN`, `HF2Q_DUMP_LAYERS`, `HF2Q_DUMP_BOUNDARY`, `HF2Q_DUMP_ALL_CACHE`, `HF2Q_DUMP_LAYER_DETAIL`, `HF2Q_DUMP_NORM_WEIGHT`, `HF2Q_DUMP_DIR` | Hidden-state / cache dumps; output-only, cannot affect decode. |
| `HF2Q_DUMP_RENDERED_PROMPT`, `HF2Q_DUMP_PROMPT_TOKENS` | Prompt-path diagnostics. |
| `HF2Q_MLX_TIMING`, `HF2Q_SPLIT_TIMING`, `HF2Q_MLX_KERNEL_PROFILE`, `HF2Q_MLX_PROFILE` | Timing / kernel-attribution diagnostics. |

---

## Classification rule

A toggle requires the `HF2Q_UNSAFE_EXPERIMENTS=1` acknowledgment when
it is **known to risk correctness or runtime reliability** — not
merely because it is experimental or inert. Toggles that are
ineffective-but-safe get a startup warning, not a gate. Toggles that
are read-only diagnostics get neither.

When a new toggle is introduced, classify it by this rule and register
it in `src/debug/investigation_env.rs` (for category 4) or update this
document (for categories 2–3).

---

---

## Category 1 appendix — Qwen conversion acceptance (ADR-012 foundation)

ADR-012 originally accepted `qwen35` (dense 27B) and `qwen35moe` (MoE
35B) as convert-only classes. That historical conversion contract remains
authoritative for emitted artifacts. ADR-013, ADR-027, and ADR-040 now own the
shipped inference, cache, and SlotAware serving contracts; Qwen is no longer
convert-only.

### Acceptance gates for a converted GGUF

| Gate | Criterion |
|---|---|
| Structural validity | File begins with magic `GGUF`, version 3, tensor_count > 0, kv_count > 0 |
| Metadata completeness | Every key in the ADR-012 Decision 7 catalog is present |
| Tensor naming | Every tensor name matches the ADR-012 Decision 8 naming spec |
| Peer load | `llama-cli --model out.gguf -p "Hello" -n 8` exits 0 |
| Sidecar set | `tokenizer.json`, `tokenizer_config.json`, `config.json`, `generation_config.json`, `special_tokens_map.json` (and `chat_template.jinja` when present) are byte-identical copies alongside the GGUF |
| MTP tensors (when `mtp_num_hidden_layers > 0`) | Round-trip integrity gate at `tests/convert_qwen35_mtp_roundtrip.rs` (Decision 19); 4 tensors land at `blk.{num_hidden_layers}.nextn.{enorm,hnorm,embed_tokens,eh_proj}.weight` |
| mmproj (when `--emit-vision-tower` and `vision_config` present) | Pure-Rust emitter at `src/models/vit/`; produces `mmproj-<slug>-F16.gguf` per Decision 18 with three layers of structural / round-trip / spec-driven test coverage |
| Smoke harness | `hf2q smoke --arch <qwen35\|qwen35moe> --quant q4_0` exits 0 with byte-identical transcripts across two fresh runs (Decision 16) |

### DWQ activation-based quantization for qwen35/qwen35moe

**Shipped 2026-04-25** under ADR-012 P9 + P9b (formerly listed as
"out-of-scope" pending ADR-013 P12). The convert pipeline now runs
the full two-pass activation calibration end-to-end:

  1. Emit intermediate F16 GGUF from the in-memory tensor_map
     (`backends::gguf::emit_gguf_from_tensor_map`, P9b.1).
  2. Construct `RealActivationCapture::new(intermediate_gguf, tokenizer)`
     which loads via the ADR-013 `Qwen35Model::load_from_gguf` path
     (P9b.3b).
  3. Run `quantize::dwq_activation::run_dwq_activation_calibration`
     which generates calibration tokens, runs the CPU forward pass
     through the loaded model, computes per-layer sensitivity, and
     produces a derived `MixedBitQuantizer` configured with
     activation-driven sensitive layers (P9b.3a).
  4. Final GGUF is emitted at the user-specified output path. The
     intermediate is dropped via `tempfile::TempDir` RAII (P9b.5).

No weight-space fallback for these architectures (Decision 13).

Real-model artifact production for the four end-deliverable GGUFs
(qwen35/qwen35moe × dwq46/dwq48) is gated only on environment
(HF_TOKEN + ~150 GB disk + Metal-validated peer build).

### Out-of-scope for ADR-012

- Inference coherence (sourdough gate, sliding-window parity) — ADR-013.
- MTP head **inference** (speculative decoding) — ADR-013 P14. ADR-012 P11
  ships the conversion-side tensor round-trip integrity gate; runtime
  draft/accept loops are owned by ADR-013.
- ViT compute path for the converted mmproj — ADR-005 phase 2c. ADR-012 P10
  ships the GGUF emitter; forward-pass execution is ADR-005's deliverable.

### CI integration tests

`tests/convert_qwen35_integration.rs` and
`tests/convert_qwen35moe_integration.rs` run the full convert pipeline on
synthetic tiny models (4 layers, hidden=64, 4 experts) to validate structural
correctness and sidecar behavior without downloading real model weights.

---

## Category 1 appendix — Peer-parity gates (ADR-014 P10)

ADR-014 P10 lands the **8-cell peer-parity benchmark harness**
(`tests/peer_parity_gates.rs`) that compares hf2q's streaming convert
pipeline against `llama.cpp` and `mlx-lm` across the matrix locked in
ADR-014 Decision 15. Closure of ADR-014 (and final P12 doc-refresh)
gates on every cell measuring green.

### The 8-cell matrix

`GateCell { model_id, backend, calibrator_variant, peer_id,
speed_tolerance, rss_tolerance, ppl_tolerance }`, populated **verbatim**
from Decision 15 lines 575–582. The `gate_cells_match_decision_15_verbatim`
smoke test wedges this against a duplicate literal table to catch silent
edits.

| # | Model | Backend | Calibrator | Peer | Speed gate | RSS gate | PPL gate |
|---|---|---|---|---|---|---|---|
| 1 | 27B dense | GGUF | None (`q4_k_m`) | llama.cpp uncalibrated Q4_K_M | ≤ 1.10× | ≤ 1.10× | ≤ 1.02× |
| 2 | 27B dense | GGUF | Imatrix (`imatrix-q4_k_m`) | llama.cpp imatrix Q4_K_M | ≤ 1.10× | ≤ 1.10× | ≤ 1.02× |
| 3 | 27B dense | safetensors | DWQ (`dwq-4-6`) | mlx-lm DWQ | ≤ 1.10× | ≤ 1.10× | ≤ 1.02× |
| 4 | 27B dense | GGUF | DWQ (`dwq-4-6`) | (no peer; vs hf2q current pipeline) | ≤ 1.0× | ≤ 0.50× | ≤ 1.0× |
| 5 | apex MoE | GGUF | None (`q4_k_m`) | llama.cpp uncalibrated Q4_K_M | ≤ 1.10× | ≤ 1.10× | ≤ 1.02× |
| 6 | apex MoE | GGUF | Imatrix (`imatrix-q4_k_m`) | llama.cpp imatrix Q4_K_M | ≤ 1.10× | ≤ 1.10× | ≤ 1.02× |
| 7 | apex MoE | safetensors | DWQ (`dwq-4-6`) | mlx-lm DWQ | ≤ 1.10× | ≤ 1.10× | ≤ 1.02× |
| 8 | apex MoE | GGUF | DWQ (`dwq-4-6`) | (no peer; vs hf2q current pipeline) | ≤ 1.0× | ≤ 0.50× | ≤ 1.0× |

**Tolerance triple semantics:**

- **Speed**: `hf2q_wall ≤ tolerance × peer_wall`. The 1.10× headroom on
  rows 1–3 and 5–7 is the documented "no-regression-vs-peer" budget for
  ADR-014's streaming pipeline.
- **RSS**: `hf2q_peak_rss ≤ tolerance × peer_peak_rss`. Rows 4 and 8
  encode the central correctness/sanity claim of the ADR — streaming
  halves peak resident vs the pre-streaming pipeline (≤ 0.50×).
- **PPL**: `hf2q_ppl ≤ tolerance × peer_ppl`. Wikitext-2 perplexity at
  1.02× headroom on the cross-peer rows; rows 4 and 8 require strict
  PPL parity (≤ 1.0×) against the hf2q current pipeline.

### Verdict surface

```rust
pub enum Verdict {
    Pass,
    Fail { reason: String },
    NotMeasured { reason: String },
}
```

`NotMeasured` is the canonical outcome for cells that cannot run yet
(no real model on disk, peer binary missing, hf2q-side driver pending).
**Distinct from `Pass` and `Fail` so the markdown table surfaces the
deferred state honestly** — no fake-green, no fake-red. The
`reason` field carries the disqualifier so the table reader sees *why*
the cell was deferred.

### Markdown table emitter

`emit_markdown_table(results, hardware_fingerprint, sha) -> String` is a
**pure function** (no I/O) that produces the full markdown document for
a slice of `CellResult`s. Header columns (14 total):

```
Model | Backend | Calibrator | Peer | hf2q wall (s) | peer wall (s) |
speed ratio | hf2q RSS (B) | peer RSS (B) | RSS ratio | Verdict |
hf2q PPL | peer PPL | PPL ratio
```

PPL cells render `f32` to 4 decimal places; un-measured PPLs render as
the em-dash `—` so the deferred state is visually distinct from a real
`0.0000`.

`write_results_to_dated_doc(results, hardware, sha, today, docs_dir)`
writes the table to `docs/peer-parity-results-<YYYY-MM-DD>.md`. The
write is only callable from `#[ignore]`-gated cells so the always-on
test suite does not pollute `docs/`.

### Smoke-vs-full corpus auto-pick (P10 iter-3)

The PPL corpus loader (`load_corpus_tokens` in
`tests/peer_parity_gates.rs`) **auto-picks** between two corpora:

| Corpus | File | Size | When used |
|---|---|---|---|
| **Smoke** | `tests/fixtures/ppl-corpus/wikitext2-smoke.tokens` | 2 KB (512 little-endian u32 tokens, deterministic ramp `(i*17+3) % 32000`) | Committed to the repo; used when the full corpus is missing or fails validation. Default for every `cargo test` run. |
| **Full** | `tests/fixtures/ppl-corpus/wikitext2-full.tokens` | ~700 KB+ on disk (≥ 280 000 tokens) | Generated by `scripts/fetch_wikitext2.sh` (Stephen Merity / Salesforce wikitext-2 raw v1; SHA-256 locked). Gitignored. Used by P11 for parity-grade PPL. |

The fetcher refuses corrupt downloads (SHA mismatch) and undersized
output (`< 280 000` tokens or `< 1 MiB`). The loader logs the selected
corpus to stderr so a CI run that silently falls back to smoke is
diagnosable from the build log alone.

### P11 hardware gate

All 8 cells are `#[ignore]`-gated as of P10 with reasons like:

```
#[ignore = "P11 hardware gate: needs apex MoE GPU + ~150GB disk + Qwen35Model::load_from_gguf for Variant::Moe"]
```

P11 swaps the sentinel `/var/empty/...gguf` paths in
`hf2q_model_path(&cell)` for real model artefacts staged on disk and
runs the harness via `scripts/peer_parity_run.sh` (1 warmup discarded
→ 60 s thermal cooldown → 3 timed runs each wrapped in
`/usr/bin/time -l`; the harness reads the median of 3).

### Calibrator cross-validation gate (P6 close iter-1)

Independent of the speed/RSS/PPL parity matrix, ADR-014 P6 ships a
**byte-equivalent (with documented float tolerance) cross-validation
gate** for the imatrix calibrator:
`src/calibrate/imatrix_xvalidate.rs::cross_validate_imatrix_gguf`.

Given two GGUF v3 imatrix files (the schema landed by the peer's
PR #9400 / commit `90083283` / 2025-07-19), the comparator:

1. Loads both via `ImatrixCollector::load_imatrix_gguf` — the same
   reader the runtime quantize loop uses (load-bearing: a regression
   in the loader breaks both production and the gate, not just one).
2. Diffs the tensor-name set; tensors present in only one side surface
   as `tensors_in_a_only` / `tensors_in_b_only`.
3. For every shared tensor, computes element-wise
   `max(abs(a - b))` and `max(abs(a - b) / max(abs(a), abs(b), 1e-12))`
   over `in_sum2` (the importance vector).
4. Asserts `counts` arrays are byte-equal (counts are exact integer
   token counts; no float-precision leeway).
5. Returns an `XValidationReport` with `is_pass()` predicate.

**Tolerance defaults:** `abs_tolerance = 1e-3`, `rel_tolerance = 1e-2`.
Justification (P7 iter-3x/3y dequant round-trip RMSE bounds): Q4_K
≤ 0.05, Q5_K ≤ 0.025, Q6_K ≤ 0.012 — the gate would still catch a
Q6_K-level regression even if the imatrix port introduced noise at the
Q4_K-precision level. Callers wanting tighter or looser tolerances
pass them explicitly.

The `#[ignore]`-gated cell `xvalidation_vs_llama_imatrix_qwen35_smoke`
(at `tests/imatrix_xvalidation.rs`) wires this comparator against the
external `llama-imatrix` binary on a Qwen3.5-0.6B fixture; that cell
is the pre-P11 close gate proving hf2q's pure-Rust port produces
per-tensor `in_sum2` + `counts` numerically equivalent to the peer's
C++ implementation.

---

## Known out-of-scope

These are deliberately not part of any category:

- Byte-identical batched-prefill parity with the peer at the ~752-byte
  `sliding_wrap` level (see `docs/adr/ADR-010-exact-batched-kernel-parity.md`;
  deferred).
- Standalone Qwen3-VL generation and serving, pending the ADR-041 engine seam.
  Dense conversion is supported, but server startup and CLI generation fail
  closed before weights load; the Qwen3-VL MoE variant is also unsupported.
- Qwen multimodal artifacts or request geometries that have not passed the
  source-pair binding and family-specific soft-token/DeepStack/3D-position
  validation gates. The accepted Qwen3.8 pair does not qualify arbitrary
  Qwen projectors or standalone Qwen3-VL.
- In-process recovery after a fatal Metal command-buffer/watchdog/ignored-
  submission failure or an expired non-returning transaction. The worker and
  HTTP surfaces fail closed, but an OS supervisor must recreate the
  process/device generation.

---

## References

- `docs/operator-env-vars.md` — per-variable effects and defaults.
- `docs/adr/ADR-004-gguf-compatibility.md` — source-bound Qwen3.8 automatic
  pair and first-image cache acceptance evidence.
- `docs/adr/ADR-009-reference-parity-and-coherence-recovery.md` — the
  historical F32-KV and per-token prefill baselines; current family defaults
  are defined above and in the family-specific ADRs.
- `docs/adr/ADR-010-exact-batched-kernel-parity.md` — why batched-prefill
  is now the default and why its `sliding_wrap` byte-parity is deferred.
- `docs/adr/diary/ADR-028-peer-parity-coherence-and-speed.md` — iter-344
  default-flip of batched prefill and ack-decoupling.
- `docs/adr/diary/ADR-012-qwen35moe-conversion.md` — qwen35/qwen35moe convert spec.
- `docs/adr/diary/ADR-013-qwen35-inference.md` — Qwen35 inference graph.
- `docs/adr/ADR-027-qwen35-tq-kv-cache-and-persist-family.md` — Qwen cache
  and persisted-family contract.
- `docs/adr/ADR-040-continuous-batching-reopen.md` — Qwen SlotAware bounded
  text/multimodal prefill and cross-family fatal-device ownership.
- `docs/adr/ADR-041-qwen3vl-text-lm-engine-seam.md` — standalone Qwen3-VL
  runtime blocker and fail-closed boundary.
- `docs/adr/diary/ADR-014-streaming-convert-pipeline.md` — streaming pipeline +
  Decision-15 peer-parity gate matrix (the source of truth for the
  8-cell table above).
- `docs/converting-qwen35.md` — canonical convert commands for Qwen3.5/3.6.
- `docs/converting-a-model.md` — generic convert reference including Gemma.
- `docs/calibrator-onboarding.md` — developer guide for adding new
  Calibrator implementations (Imatrix, DWQ, future ones).
- `scripts/release-check.sh` — the reproducible gate runner.
- `scripts/peer_parity_run.sh` — cold-cache protocol for the peer-parity
  harness (1 warmup discarded → 60 s thermal cooldown → 3 timed runs;
  median read).
- `scripts/fetch_wikitext2.sh` — full wikitext-2 corpus fetcher for the
  PPL gate (smoke fixture is committed; full corpus is gitignored).

### Gemma full-input checkpoint (ADR-063, default on)

The 2026-10-26 experiment is promoted to the Gemma 4 default; it no longer
needs `HF2Q_UNSAFE_EXPERIMENTS=1`. A Gemma SlotAware worker activates it when
the substrate is Hybrid/TQ8 with 1–4 slots and the provisioned geometry holds
two CPU anchor generations per slot at the longest prompt ledger inside the
1536 MiB requested-anchor quota. `HF2Q_GEMMA_FULL_INPUT_CHECKPOINT=0` disables
it; `=1` forces it and refuses startup when it cannot activate. The internal
tag binds the exact nonempty cue-less tool-result token length and SHA256; it
is not a public request override or a generic relaxed cue boundary. On an
active worker every Hybrid CPU anchor constructor (strict, image, rollback,
full input) reserves its requested bytes first. A quota refusal of an
anchor capture (any role) keeps the previous anchor and serves the request
unchanged; each worker owns its quota. The route is Q1 Class B (transcripts
differ from `=0`). An inactive worker keeps the previous capture and allocation
policy. The quota is not a physical-memory or whole-serving admission cap.
Gates and evidence: `docs/research/adr063-gemma-four-agent-reuse.md`.

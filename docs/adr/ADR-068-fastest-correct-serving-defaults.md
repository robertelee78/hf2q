# ADR-068: Fastest correct automatic serving defaults

- **Date:** 2026-12-04
- **Status:** Accepted; defaults, cache/decoder continuity, ancestor-fork retention, bounded verifier-output reuse and actual Q8 slowdown attribution; implementation and release evidence are separate
- **Decider:** Robert E. Lee (product owner), 2026-12-04
- **Updated:** 2026-12-07
- **Amends:** [ADR-067 D6](ADR-067-family-neutral-dflash2.md#d6-promotion), [ADR-063 C1 publication policy](../research/adr063-anchor-state-contract.md#publication-and-restore-protocol)
- **Related:** [ADR-063](ADR-063-apple-silicon-four-agent-speed-coherence.md), [ADR-062](ADR-062-serve-family-parity.md)

## Problem

A published v0.1.30 Qwen3.8-27B Q8_0 server on an M5 Max with 128 GB reported
`policy: auto`, `selected: false`, `profile: none` and no loaded drafter.
The target reached the tokenizer-identity comparison but differed from the
pinned descriptor. Neither the model name nor that hash difference alone
establishes whether tokenization is compatible. The operator observed about
25–30 decode tokens/s; this is not a matched speedup or regression measurement.

The product requirement is that every supported model gets its fastest correct
available serving defaults, without discovering performance environment flags.
DFlash2 is one possible mechanism, not a synonym for the fastest route on every
model, quantization, host or serving configuration.

## Decision and scope

hf2q MUST automatically select the best existing qualified, correct routes for
the loaded model's architecture, geometry, effective tokenizer, storage, host,
memory admission and serving configuration. It MUST NOT require an enabling
flag for an ordinary eligible fast path. Explicit operator overrides and kill
switches remain supported.

This release repairs default selection and its proof. It does not add kernels,
train drafters, add model families, change numerical tolerances or resume the
broader optimization program. The seventeen carried-forward optimization stories
and their epics are scheduled separately from these maintenance fixes. Their live
milestone assignment does not make them prerequisites or declare them accepted.

### A: Compatible target recognition

**Why:** supported external conversions and fine-tunes can lose the entire
Qwen fast profile when metadata identity is mistaken for tokenization identity.

**Outcome:** eligible same-base targets select the appropriate pinned drafter
and applicable profile automatically, while genuinely incompatible targets do
not.

**Design:** compare effective tokenizer semantics and the existing complete
architecture/geometry contract. Preserve token-to-ID mapping, merge order,
pre-tokenization behavior, atomic special tokens and effective special IDs.
Equivalent representations may normalize only according to behavior already
implemented by the tokenizer loader. Model names, quantization labels, a user
hash allowlist or omission of tokenizer checks are not compatibility proofs.
Pinned checkpoint configuration, weights, revision and target binding remain
validated. Correct stale descriptor evidence only from authenticated target
metadata, never by copying the reported failing hash into an exception.

**Acceptance:** the reported Qwen3.8 Q8_0 target, if semantically compatible,
and compatible hf2q/external conversions and fine-tunes are admitted with no
enabling variables. Real vocabulary, merge, pre-tokenizer, special-token or
geometry changes remain refused. Different quantization alone is not a token
identity change. Rejection identifies the failed identity component; a digest
mismatch alone MUST NOT be described as proven semantic incompatibility.
More detailed differences require authenticated reference metadata.

**Validation:** exercise production header-to-policy selection with compatible
and incompatible metadata cases, including Q4/Q8 and effective metadata
defaults. Bind any real-artifact result to its source/header and complete
runtime decision. The actual reported artifact is required before claiming
that particular laptop case fixed; no model-weight download is needed for a
header-only investigation.

### B: Best compatible default profile coverage

**Why:** supporting a model is not sufficient if its ordinary configuration
unnecessarily withholds already-qualified acceleration.

**Outcome:** no-environment serving selects the best existing compatible routes
for Qwen dense/MoE, Gemma 4 and DeepSeek-V4, including supported quantizations
and fine-tunes; a family without a compatible drafter retains its best
qualified non-DFlash2 routes.

**Design:** reuse the existing route and capability tables. Resolve applicability
from loaded model metadata and admitted geometry, never a filename or directory
substring and never process-global mutable state. In particular, renaming a
compatible Qwen3.8 artifact must not remove its ordinary dense decode defaults,
and putting a MoE artifact in a Qwen3.8-named directory must not grant dense
overrides. Do not enable unsupported MoE storage, Metal kernels, prepared planes
or unqualified experimental routes. Preserve independently qualified target
optimizations when no drafter is applicable; do not split a combined-only
qualified profile into a newly promoted target-only configuration without its
own evidence. Preserve memory accounting, reserve and teardown rules; do not
select routes using unstable per-generation timing feedback. Any withheld
route or inability to activate an expected default MUST have a specific visible
startup/runtime reason rather than an unexplained slow configuration. Partial
profiles must report precisely what remains active.

**Acceptance:** default decisions agree with existing qualified capabilities
and known route evidence; supported fast paths need no flags. Explicit off and
other overrides still work. Unsupported host/storage/memory combinations have
specific explanations, do not claim a full profile and do not affect another
loaded model's routes. No compatible drafter means no fabricated DFlash2
support, not blanket loss of independently qualified target acceleration.
Renamed compatible artifacts keep the same default policy; a misleading path
cannot enable a different model's policy.

**Validation:** exercise the real default-policy and published runtime decision
for the supported family/storage/host combinations and explicit kill-switch
controls. Review the resulting matrix against existing route evidence; do not
substitute a test that merely echoes the profile table. Run focused existing
consumer regressions for changed paths and material compatibility/error cases.

### C: Consumer proof and v0.1.31 delivery

**Why:** a configured switch or a passing policy fixture does not prove the
released server actually takes the intended route or preserves agentic use.

**Outcome:** publish the bounded defaults repair as v0.1.31 with source-bound
consumer evidence and truthful default documentation.

**Design:** after A and B, verify the exact integrated candidate without enabling
variables through normal model activation and `/hf2q/v1/runtime`. For changed
serving routes exercise a realistic multi-turn tool call and tool-result
continuation, unary/SSE, cached prefix reuse and cancellation. Compare ordinary
and selected routes on the same artifact, prompt, sampling, context and host;
record decode/prefill rate, semantic TTFT, cached tokens, output correctness and
peak memory. Use short bounded cases, not the deferred four-family campaign.
An unchanged family may retain its existing source-bound runtime evidence;
policy checks alone do not qualify changed model arithmetic or serving.

**Acceptance:** changed defaults actually activate, preserve the approved
correctness contract and have matched evidence supporting the chosen route;
no speculative speedup claim substitutes for that evidence. Update the exact
crate version and operator documentation, pass normal source CI, signing,
notarization, packaged-install and release checks, publish GitHub/crates.io,
activate hf2q.us and verify real installation/update/rollback with preserved
configuration and model data. Close v0.1.31 only from verified delivery; move
no unfinished defaults task out merely to manufacture a completed milestone.

**Validation:** retain candidate identity, actual runtime snapshots, matched
bounded measurements and focused consumer checks; independently review A/B
and their proof before release. Verify published asset digests, clean consumer
installation/update/rollback and supported milestone closure. Historical
measurements are context, not final v0.1.31 qualification.

### D: Single-checkpoint live-prefix fork retention

**Amended in v0.1.40:** the default is no longer one checkpoint. A slot keeps up
to four more, as the memory allows, because agent clients rewrite the end of a
conversation and the first checkpoint was then all that was left
([operating-kv-cache.md](../operating-kv-cache.md)). The design below holds
where the depth is one.

**Why:** an omp background prediction can reuse the entire live conversation,
then replace its sole committed checkpoint. The next divergent real turn loses
that parent and starts cold.

**Outcome:** at the existing one-checkpoint default, a successful full-live-prefix
continuation does not evict the committed parent needed by the next divergent
turn. Publish this bounded correction as v0.1.32 after consumer and release proof.

**Design:** before successful seed-only or ordinary completion replaces the
retained ledger, compare actual admission cached tokens with the previous
retained length. A nonzero equal count identifies full retained-prefix reuse;
an equal-depth anchor represents that same prefix. If K=1 and a committed parent
exists, discard only this request's pending image and keep that parent unchanged.
Cold or strict ancestor-restored success promotes its pending checkpoint.
Validate request/transaction ownership before disposal, release pending owners
before epoch/gauge publication, and do not count a discarded image as committed.
Keep capture, prefill partitions, native arithmetic, quotas, identity checks,
cancellation, poison, pruning and K>1 promotion unchanged. Do not promote K=2,
classify composer prompts, preserve every restored request or add acquisition
infrastructure.

Ordinary live append still uses full KV. A long append chain may retain an older
rollback point and increase suffix work on a later fork. Non-live predictions
that rewrite prior reasoning can still promote a divergent checkpoint and make
the following main turn cold. This is not unlimited history retention or a
cross-slot generation-transplant repair.

**Acceptance:** exercise repeated full-live prediction/main cycles through real
SlotAware admission and both completion paths, unary/SSE, actual tool results,
cancellation and peer isolation. Prove preserved parent identity, positive real
main reuse/restoration, pending-owner release, unchanged false-policy/K>1 behavior,
quota conservation and existing atomic-restore controls. Compare native state
and continuation against the existing recovery/restore operation at the same
checkpoint and suffix partitions; changed transaction histories retain applicable
Class B/quality obligations rather than inheriting a blanket bitwise claim.

**Validation:** distinguish exact echoed-reasoning omp forks, omitted-reasoning
ordinary continuation and the unchanged omitted-reasoning fork diagnostic.
Keep the latter's truthful failures; do not rewrite its inputs to manufacture
qualification. Use bounded actual dense/MoE consumers and the existing resource
admission, not the deferred C2 campaign. C1 ordinary-promotion differential
evidence is not full new-policy equivalence. Historical C2 K1-cold rows, frozen
calibrations, the failed-closed C23 result and its spent budgets stay historical;
no gate is cleared by this repair. Independently accept D before integration,
then apply C's exact-artifact publication/install/rollback obligations to v0.1.32.

### E: Preserve unrepresentable automatic-admission bounds

**Why:** an optional profile whose allocation cannot be bounded must not prevent
automatic activation of an otherwise admissible model. Subtracting the unchanged
file-plus-KV baseline from an unrepresentable total can erase the refusal sentinel
and make the optional profile appear to have a finite incremental commitment.

**Outcome:** automatic admission excludes unrepresentable optional candidates
while retaining a conservative finite partial or prior route when available.
Required routes, explicit operator commitments and mandatory target preparation
remain fail-closed; finite allocation charges do not change.

**Design:** preserve an unrepresentable whole commitment before subtracting its
baseline. Do not replace unknown bytes with zero, discard mandatory owners,
raise a budget or change the existing profile-withdrawal policy.

**Acceptance:** with nonzero baseline bytes, cover an unrepresentable optional
full route with a finite partial route, both optional candidates unavailable
with a finite prior route, required-route refusal, unrepresentable prior or
mandatory commitments, and unchanged representative finite commitments.
The optional-route regression must reach an unrepresentable whole commitment,
not only an earlier drafter-planning error.

**Validation:** exercise the consuming default-admission policy and actual
activation of the affected MoE artifact under existing resource guards, then
renew D's dense/MoE consumer proof on the rebuilt candidate. Retain earlier
refusals and candidate identities. This corrects admission; it does not qualify
new arithmetic, relax resource checks or resume C2. Independently accept E
alongside D before C publishes v0.1.32.

### F: Preserve the eligible decoder across cache restoration

**Why:** a target KV cache hit does not imply that its speculative drafter is
usable. The resident DFlash2 ring can rewind only before its first sliding-window
wrap. A later target-prefix restore clears the incompatible draft lane; suffix
prefill starts at the restored nonzero target cursor and cannot restart that
cleared lane. The dispatcher can then use MTP or ordinary decoding while the
model-wide DFlash2 policy still reports selected.

**Outcome:** a compatible cache hit alone MUST NOT downgrade the default decoder.
For the same eligible model, request semantics and loaded route profile, cold,
live-prefix and checkpoint-restored turns retain the qualified fast route without
recomputing the full target prefix or requiring operator tuning.

**Design:** bind the target checkpoint to the exact bounded drafter state and
token identity needed at that checkpoint's cursor. Capture and restore must
preserve that pair, including a boundary inside a folded prefill chunk, before
suffix work or speculation runs. Keep one committed checkpoint plus one pending
capture per slot; charge all additional owned bytes and preserve quotas, atomic
failure, cancellation, slot reassignment and conversation isolation. Do not add
kernels, change arithmetic, raise resource limits or resume C2. Existing
unsupported request semantics and genuine compatibility refusals remain explicit;
do not satisfy continuity by disabling caching, disabling the qualified fast
route, changing sampling/thinking limits or silently falling back.

**Acceptance:** reproduce the ring-wrap failure in a focused regression. After
the repair, repeated real tool-result and prediction/main cycles beyond the
drafter window preserve cached prefixes and use the same eligible decoder.
Prove exact restored state against the existing checkpoint/reference operation,
correct generated code and tool semantics, valid unary/SSE results, cancellation
and slot isolation. Report actual request-local decoder work and typed refusal
reasons, not a startup-only engagement message or model-wide selected flag.

**Validation:** use bounded matched cold/live/restored cases on the same local
artifact, prompt/settings and host, including a long prefix comparable to the
reported agent history. Record cached tokens, semantic TTFT, prefill/decode rates,
correctness and owned/physical memory under the existing resource supervisor.
Use focused native state and caller tests before actual coding consumers. A
cache hit with an unexplained slower decoder does not pass. Independently approve
the state/ownership design before execution and accept the integrated repair
before publication.

### G: Publish the cached-decoder continuity repair

**Outcome:** publish the accepted F repair as v0.1.33 through GitHub, crates.io and
hf2q.us, without treating unfinished optimization work as delivered.

**Acceptance:** apply C's exact-artifact CI, signing/notarization, actual packaged
consumer, website and installation/update/rollback/data-preservation boundary to
v0.1.33. Renew the actual cached-turn decoder evidence on the released binary.
Keep v0.1.31/v0.1.32 delivery and failed diagnostics historical; startup selection,
previous passing cache checks and unrelated route measurements are not evidence
that the new restored-turn fast path works. F integration is a predecessor;
deferred optimization stories are not.

**Validation:** independently review the released source/artifact/consumer join
and truthful coverage boundaries, then close the milestone only from verified
delivery. Retain any unresolved diagnostic failure without rescoring it.

### H: Preserve a returning conversation across ancestor-restoring forks

**Why:** background title, summary and tool-planning requests can branch from a
stable prompt checkpoint rather than append the complete live answer. Sharing
assistant-cue tokens beyond that checkpoint does not establish that the request
is the original conversation's next turn. Misclassifying such a branch can
overwrite both the live conversation and its only reusable checkpoint.

**Outcome:** after a successful or cancelled ancestor-restoring branch, the
original conversation retains an eligible cached ancestor and its applicable
decoder. A background branch MUST NOT turn the next foreground turn into a full
cold prefill merely because both requests share part of the generation cue.

**Design:** classify displacement from actual token-prefix relationships, not
request titles, shared assistant headers or presumed request ownership. Before
rewinding and publishing a divergent descendant, retain the displaced resumable
ledger in the existing bounded spill store. If that copy cannot be admitted,
protect the existing common committed ancestor through the request-owned
discard-only capture/publication lifecycle instead. Budget refusal is not a
worker error that resets the state being protected. Carry that publication
decision through bounded and fallback capture, seed completion, ordinary
completion and cancellation. A true live extension that replays from an older
paired checkpoint must also preserve its usable parent. Normal checkpoint
advancement remains available when the displaced ledger was retained.

Keep K1 plus pending, existing spill limits, paired target/drafter provenance,
atomic restoration, ownership accounting and conversation isolation. Do not
detect a particular client's title prompt, disable auxiliary requests, increase
depth or quotas, weaken validation, change sampling or alter model arithmetic.
Preserve the other family's deliberate interpretation of the shared spill plan.

**Acceptance:** original-main → ancestor-fork → original-main retains positive
prefix reuse and the same eligible decoder when divergence occurs at the stable
boundary, inside the generation cue or after the cue but before the live tail
ends. Cover admitted spills and zero/undersized spill budgets, successful seed
and ordinary completion, cancellation and paired replay from a target-only
tail. Full-live extensions and unrelated replacement keep their intended
behavior; no pending-owner leak or uncharged checkpoint is introduced.

**Validation:** exercise production reclaim, capture and settlement with bounded
native fixtures, then a real HTTP main/fork/return consumer including the
reported long-prefix shape. Record the actual rendered-prefix relationship,
cached tokens, request-local decoder work and ownership/resource receipts.
Saved client usage alone is not proof of the request's exact token LCP.
Independently approve the design and accept the source-bound repair before merge.

### I: Publish the ancestor-fork retention repair

**Outcome:** publish the independently accepted H repair in the next corrective
patch release, v0.1.34, without declaring deferred optimization work delivered.

**Acceptance:** H is integrated before publication. Apply C/G's normal exact-source
CI, signed/notarized artifact, real registry and standalone consumer, website,
update/rollback and actual data-preservation boundaries. Renew the main/fork/return
proof on the exact released artifact, including the ancestor-restoring branch
shape rather than only the previously qualified full-live append.

**Validation:** independently review the exact source/artifact/consumer join and
actual restored-turn decoder and cache evidence. Close only through verified
native release delivery. Earlier releases and failed diagnostics remain
historical; unrelated unfinished work remains open and is not acceptance evidence.

### J: Qualify reusable target-verifier outputs

**Why:** an actually DFlash2-executing Qwen Q8_0 thinking turn can still spend
host time allocating and zero-initializing target-verifier layer outputs.
The existing step-scoped reusable-output route is off by default. A sampled
allocation hotspot identifies a qualification target, not a measured speedup
or proof that all slow thinking has this cause.

**Outcome:** qualify that existing allocation-only route and make it the ordinary
serving default only when current equivalence, lifetime, resource and matched
bounded performance evidence support promotion. Keep an explicit off switch.

**Design:** preserve the reset-before-forward and settle-before-reuse boundaries,
fully written logical outputs, durable returned hidden state, copied captures
and independently owned replay. Change serving selection, not prefill's output
lifetime or fixture defaults. Do not pool escaping parents, remove waits, change
kernel dispatch/arithmetic, force unsupported prepared products, alter sampling
or thinking limits, or raise cache/spill/resource quotas. Invalid overrides must
have truthful handling consistent with the selected production default.

**Acceptance:** fresh and dirty-reused Q8_0 projection/FFN outputs with residual
are bit-equal at width 32 and applicable smaller widths. Existing capture,
partial/full commit, continuation, replay and owner-error boundaries remain
correct across reuse. A matched seconds-scale native comparison changes only
allocation source, keeps kernels/waits identical and records host/complete time
and retained/high-water pool bytes; fewer sampled allocations alone do not
qualify promotion. Actual no-environment serving selects the qualified route
and explicit off retains fresh outputs.

**Validation:** independently review the design before implementation. Run focused
native equality, lifecycle and failure fixtures, then a fresh approved bounded
changed-default consumer covering real tools/results, unary/SSE, cached reuse
and cancellation with exact candidate/runtime and matched timing/resource
evidence. Smaller-artifact integration is not Q8_0/approximately-40k performance
proof. Keep distortion, unknown costs and unavailable coverage explicit; if
qualification fails or required evidence is unavailable, retain the old default
and leave promotion unaccepted. Independently accept the exact result before
normal merge; do not call profiling alone a completed performance repair.

### K: Attribute and repair the actual Q8 decode slowdown

**Why:** J's matched Q4 consumer rates were flat. Neither its allocation reduction
nor Q4 integration explains the reported Qwen3.8-27B Q8_0 thinking rate around
21–22 tokens/s at approximately 37–40k retained tokens. The sampled target was
executing DFlash2; a model-wide selected flag alone is not sufficient evidence.

**Outcome:** identify the dominant cost per emitted token on the actual Q8 route
and repair a demonstrated avoidable cause. Keep target verification, drafting,
acceptance productivity, retained-history attention and GPU operating state
separate; do not declare the slowdown fixed from a component or different model.

**Design:** use existing asynchronous cycle timestamps and request-local records
to join active lanes, selected/retained/emitted rows, history, replay and prefetch
with target/draft GPU time, host time and observed GPU frequency. Distinguish
first/cached turns and thinking/output without changing their sampling or limits.
Use seconds-scale exact-shape Q8 and attention probes to test the measured
mechanism, not a broad optimization campaign. Synchronous profiling is diagnostic,
not ordinary-serving timing. Prefer local existing artifacts; do not download or
copy full weights. Any in-place remote probe needs its own bounded, isolated,
owned-process/resource frame and must not restart or reconfigure production.

**Qualified default:** native, uniformly Q8_0 dense Qwen3.8 targets use the
existing eight-row column-invariant MMA verifier for one active lane, including
cached turns. Admission checks the complete target-matrix inventory and loaded
numeric geometry, not the filename or tokenizer. Multiple lanes, other storage
classes, Exact mode and an explicit serial-FFN override keep their existing
routes. This introduces no weight conversion, new tuning switch or change to
sampling, thinking limits or cache retention.

The performance claim is the total serving-route effect on the qualified local
M5 Max/128-GiB configuration, including observed frequency and proposal dynamics.
It is not a width-only, matched-clock shader or thinking-only rate claim.

**Acceptance:** preserve actual Q8 identity and raw results, including unfavorable
or incomplete observations. Quantify cycle cost and output productivity before
choosing a correction; source hypotheses and synthetic costs are not attribution
of the reported turn. Independently review the demonstrated cause and bounded
correction before changing dispatch, arithmetic or defaults. A correction needs
focused canonical-output, cache/decoder-continuity and affected consumer proof,
plus matched actual-Q8 evidence supporting its performance claim at the relevant
history and operating state. Do not force unsupported prepared products, change
sampling/thinking budgets, raise quotas or waive native ownership/publication.

**Validation:** review measurement design and resource bounds before execution.
Run only scoped checks and bounded probes; disclose instrumentation distortion,
clock differences, missing counters and unavailable actual-artifact coverage.
If tools cannot reach a required measurement, record the precise blocker and
leave repair acceptance open rather than substitute Q4 evidence. Independently
accept an exact correction before normal integration; publication is separate.

## Execution and delivery

A and B have independent implementation/acceptance boundaries and may proceed
in parallel after technical design approval. Their delivery boundary is reviewed
integration into main; both are scheduled in v0.1.31. C depends on those
integrated results and owns the consumer-proof and published-release boundary.
This avoids making publication depend on predecessors that only publication
could finish; it does not waive C's runtime or release checks. Product
authorization is this operator decision; Ready additionally requires independent
technical review of the design and acceptance boundaries.

D and E are corrective implementation boundaries under the existing defaults
work tree. Their accepted integration and renewed consumer proof precede
v0.1.32 publication; the v0.1.31 A/B delivery history remains intact.

F is the next bounded implementation boundary and G owns its v0.1.33 publication.
Their scope is restored-turn decoder continuity, not the deferred optimization
program. The operator's 2026-12-06 clarification requires the same eligible fast
path on cache hits where possible; technical design approval and runtime proof
remain separate from that product authorization.

H is a separate corrective merge boundary for ancestor-restoring branches that
the full-live append proof did not exercise. I depends on accepted H integration
and owns v0.1.34 publication. The operator's standing maintenance authorization
covers repairing the reported returning-turn miss, not widening the optimization
campaign or waiving independent design, consumer or release evidence.

J is a separately authorized bounded follow-up to the operator's thinking-rate
report. Its delivery boundary is accepted normal integration into main; a later
publication retains C/G/I's exact-artifact obligations. It neither reopens H/I
nor changes the scheduling or acceptance of the deferred optimization stories.

K follows the operator's 2026-12-07 request to keep chasing the actual slowdown.
Its product authorization does not establish a cause or approve a speculative
kernel/default change. It does not reopen J/H/I, move deferred stories or create
a release; any accepted repair has a normal merge boundary and retains the
existing exact-artifact obligations before later publication.

No decision in this ADR claims that every possible workload has one universally
fastest route. New mechanisms or a wider optimization search require their own
bounded design and evidence; they must not silently expand this patch release.

# ADR-068: Fastest correct automatic serving defaults

- **Date:** 2026-12-04
- **Status:** Accepted; operator-authorized v0.1.31 maintenance scope, implementation and release evidence pending
- **Decider:** Robert E. Lee (product owner), 2026-12-04
- **Amends:** [ADR-067 D6](ADR-067-family-neutral-dflash2.md#d6-promotion)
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
broader optimization program. The seventeen carried-forward v0.1.30 stories
and their epics move from v0.1.31 to v0.1.32; they are not prerequisites for
these maintenance fixes and are not declared accepted by this release.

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

## Execution and delivery

A and B have independent implementation/acceptance boundaries and may proceed
in parallel after technical design approval. Their delivery boundary is reviewed
integration into main; both are scheduled in v0.1.31. C depends on those
integrated results and owns the consumer-proof and published-release boundary.
This avoids making publication depend on predecessors that only publication
could finish; it does not waive C's runtime or release checks. Product
authorization is this operator decision; Ready additionally requires independent
technical review of the design and acceptance boundaries.

No decision in this ADR claims that every possible workload has one universally
fastest route. New mechanisms or a wider optimization search require their own
bounded design and evidence; they must not silently expand this patch release.

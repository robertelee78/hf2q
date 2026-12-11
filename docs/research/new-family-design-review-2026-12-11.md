# New-family design approval — 2026-12-11

## Decision and authority

**PASS: design approval and dependency-gated Ready planning only.** Product authority: Robert E. Lee's request for both exact families, feature continuity and execution-ready Projects. Technical reviewer: Anthropic `claude-opus-5-5` (Opus family), independent of the OpenAI GPT/Codex authors. Provider/model identity was observed in the completed review response metadata; review used the complete supplied ADR/research bytes with tools disabled. It did not fetch sources, recompute hashes, run models or independently verify the authors' external-source observations.

The first review requested eleven bounded corrections; follow-up confirmed those resolved and requested independently executable, unconditional schema handoffs. The final delta review below passed F1s/F3s/D4s and the complete amended design. The product owner authorized commit, push, PR and merge after review/checks, milestone scheduling and Project/task creation. No implementation attempt or hardware window is authorized by this design record.

## Exact reviewed and accepted source identities

The reviewed column binds the final proposed design packet. The accepted column binds the same design after the reviewer-authorized status/review-link transitions, ADR-070 Project-authorization sentence, and ADR-066 metadata/coverage naming alignment. No task acceptance, dependency, numeric rule or runtime capability changed after PASS. SHA-256 values were computed by the author from actual local bytes, not attested by the reviewer. Git binds this record and those accepted files together without a self-referential record hash.

| Source | Reviewed SHA-256 | Accepted SHA-256 |
|---|---|---|
| `docs/adr/ADR-066-deepseek-v41-flash.md` | `7facc3c97765fa2d554081a40190e57265930515fc872554f0c3fd7a41a92fa3` | `052737855f2ce9e395fc2f5006f8e07e7f8f5c19fdad02407d5a0ed4ed655d61` |
| `docs/adr/ADR-069-qwen4-support.md` | `cd350c833aa5daf85728bd97e146c4454acf5d57eb5f5b52a2ee2f8e061b4ab5` | `ac2ebc23237dc8989c203063d4dfe04391a483dc09a97b71d1e846710fc25c35` |
| `docs/adr/ADR-070-inkling2-mini.md` | `e281cd7ab5e7c48f8d7e9e39a08ac40dc2bf7a2c616be51e07e2ac8304882674` | `b8e9dd7fa4da7a2c7eee784cb48b54d8dacd89ab9d33b1ca87152a489a5a6205` |
| `docs/research/adr069-qwen4-source-audit.md` | `5fcfaf85eab1786234f678a696f3d556598a1475386e572b4801704416cf6f91` | `5fcfaf85eab1786234f678a696f3d556598a1475386e572b4801704416cf6f91` |
| `docs/research/adr069-qwen4-graph-contract.md` | `7d5e46017afc7c41b4460dbea6ea5db7ce694eccda07555a4d33ff8fc84af4c4` | `7d5e46017afc7c41b4460dbea6ea5db7ce694eccda07555a4d33ff8fc84af4c4` |
| `docs/research/adr069-qwen4-speculation-performance.md` | `7f4235bfacfa243d1a6d8d25ca800a427c3ada1f12e1b2b3259740500b3c5983` | `7f4235bfacfa243d1a6d8d25ca800a427c3ada1f12e1b2b3259740500b3c5983` |
| `docs/research/adr070-inkling2-source-audit.md` | `65f821d332bb5391988c22fde02553e0ad4fde19b2d3e806e14fac5b872e0d52` | `65f821d332bb5391988c22fde02553e0ad4fde19b2d3e806e14fac5b872e0d52` |

The accompanying `adr069-reference-inventory.json` is publisher metadata, not freshly verified weight payloads. No weights, generated model artifacts or machine-local configuration are part of this design.

## Final independent review

# Bounded delta review: ADR-066 amendment, ADR-069 and ADR-070

**Reviewer family:** Anthropic Claude (Opus). The authors are OpenAI GPT/Codex.

**Scope:** This review covers the supplied bytes only. I did not recompute the seven SHA-256 values, fetch anything or execute anything. It approves the design and Ready planning only. It does not accept any implementation, hardware evidence or release.

## Verdict: PASS

Both remaining blockers are resolved, and all ten nonblocking notes are substantively addressed. I re-checked the revised graphs, including the new schema tasks and their consumers, and found no cycles. I found no new blocking defect.

## Blocker disposition

| # | Status | Evidence |
|---|---|---|
| R1. Schema handoff executability | Resolved | Three independently executable tasks now exist: **066 F1s** and **066 F3s** (predecessors B2, B3) and **069 D4s** (predecessors B2, B4). None waits on runtime, serving, media or hardware predecessors. Each delivers a separately reviewed schema subcommit/version and freezes existing reader fixtures before editing. The tasks that consume them name the schema task, not the runtime owner: 066 F1 and F3 as graph predecessors; 069 F1, F2 and D4, and 070 I1, I3 and D2b, in their requirement text, consistent with the stated cross-ADR convention. Each family consumer still keeps its own existing-family hardware protection. The identical contract text in all three ADRs now matches the task graph. |
| R2. Conditional DFlash2 descriptor | Resolved | D4s states that delivery is "mandatory regardless of D3/D2a compatible, incompatible or inconclusive outcomes". Its scope covers causality, nullable fields, sliding-layer plans and softcap-after-correction order. Its acceptance requires an independent reader for the Inkling schema. **070 D2b** consumes D4s directly, so the D2b → D3 → Q1 → Q3 chain no longer depends on Qwen4's verdict. |

## Nonblocking-note disposition

1. **Contract placement (resolved).** The ADR-066 contract is now its own top-level section, outside `## Q`.
2. **Amendment scope (resolved).** The Amendment line enumerates F1s/F3s, F1–F5, Defaults/Feature continuity, Global acceptance, E7a, M3, Q3/Q4, Coverage/sequencing, Execution item 7 and the Successor watchlist.
3. **M3 and DSpark (resolved).** M3 now covers only the applicable modifiers and D5-compatible speculation for that profile. It restates P-6/M6: no DSpark on the M5 Max.
4. **Capture replay owner (resolved).** 070 G6 assigns replay to Q2, after I4/D3 via Q1. Q2's requirement and validation carry it out.
5. **Release wording (resolved).** 070 Q3 now reads "planned milestone is scheduling metadata, not acceptance".
6. **Envelope citations (resolved).** 069 F1/F2 and 070 I1/I3 cite their envelope and name it as an external blocker.
7. **V1 predecessors (resolved).** 069 V1 now lists V0.
8. **Source A authority (resolved).** 070 B2 treats A as a candidate until its correspondence to H is established. The named-substitute rule still applies.
9. **Lagged pre-mix (resolved).** 066 F1 states the no-rewrite rule, pins the order in B3/B6 fixtures and requires matching F2 capture coordinates.
10. **Research wording (resolved).** The research now says "RadixArk-published", the graph contract cites Blaizzy, and 069 B1 resolves the canonical mlx-vlm repository.

## Residual nonblocking notes

None of these gate PASS; fix them opportunistically.

- **a. D4s cross-family timing.** D4s's acceptance needs the Inkling sliding/softcap fields, so it implicitly needs ADR-070 B1's lock of D's config. Its graph lists only ADR-069 B2/B4. State one of two options:
  - D4s may publish versions incrementally (Qwen4 fields first, then Inkling fields as an additive version); or
  - D4s waits on ADR-070 B1.

  The first keeps Qwen4 unblocked.
- **b. ADR-066 header and coverage.** The Status line still says "F1–F5 amendment" while the Amendment line includes F1s/F3s. The Coverage reconciliation sentence also omits F1s/F3s. Align both during the transition edit.
- **c. Amends lines.**
  - ADR-066 should attribute its ADR-053/054 and ADR-059 amendments to F1s and F3s as well.
  - ADR-069 should list D4s against ADR-067's descriptor schema.
- **d. ADR-070 I3 wording.** "Reuse ADR-059 container/provenance tooling only where the math agrees" is now bounded by F3s and the contract's ban on parallel containers. Rewording it to "extend via F3s; no second container" would remove the last ambiguity.
- **e. Research register.** ADR-070 B2 now treats A as a candidate, but the research register entry for A still calls it an "independently inspected algorithm authority". Align that wording when B2 lands.
- **f. Cost of 069 B4.** ADR-069 B4, which gates D4s and therefore all three families' descriptor consumers, may require existing-family hardware receipts. That is legitimate existing-family protection. The integration owner should schedule it early so that schema delivery is not delayed by host-window contention.

## Status-transition approval

I approve the transitions as previously described, conditioned on these exact reviewed bytes:

- **ADR-069 and ADR-070:** Status becomes "Accepted (design)".
- **ADR-066:** Status becomes "Accepted; 2026-12-11 F1s/F3s/F1–F5 amendment accepted (design)". The *Design review* line gains a 2026-12-11 Anthropic cross-family PASS entry.
- **Review-record link in each document.** It binds:
  - the reviewer family and the date;
  - the seven reviewed SHA-256 values listed in the packet.

  Because the transition edits change file hashes, limit them to metadata and links, and record both the reviewed and the post-transition hashes. Note (b) may be folded into the same metadata edit.
- **Text to update on transition:**
  - ADR-070 Decision 7 becomes "Project creation authorized after this review and owner authorization".
  - ADR-069's "Technical approval is pending" becomes "design accepted".
- **Explicitly excluded:**
  - No runtime admission opens.
  - The shipping matrix does not change.
  - No task is marked Done or Executing.
  - Existing ADR-066 accepted tasks, stable keys and delivered evidence stay untouched.
  - The v0.1.38 milestone remains planning metadata.

## Readiness

Once the transition lands and the Project is bound to the accepted bytes, the following tasks may be marked Ready. Ready tasks with unfinished predecessors remain queued, not executable.

| Group | Executable first | Decision/research tasks to run early |
|---|---|---|
| Shared | 066 F1s and F3s (after 066 B2/B3); 069 D4s (after 069 B2/B4) | — |
| ADR-069 | B1, then B2, B4; C1 (after B4); E1 | B3, D3, V0 |
| ADR-070 | B1, then B2, B4 | B3, D2a, N1's storage decision |

All runtime gates remain closed.

## Consumer walkthrough and verification boundary

A task executor starts with the immutable source and its task section, consumes real predecessors, freezes references/oracles/quality before candidates, and obtains independent consumer-bound proof before its actual delivery boundary. New-family B1 tasks start first; shared schema work has its own finite predecessor set and hands off schema versions, not another family's whole runtime qualification. Ready with unfinished predecessors is queued and Blocked, not executable. Existing ADR-066 attempts, delivered evidence and completed stories are retained.

The plans require owned conversion, published/exactly pinned native dependencies, complete text/media/native tools and prefix recovery, actual four-agent execution, mandatory admitted 1M qualification, coherent MTP/compatible alternatives, GLP calibration, GCD and real graft producers/consumers. Native/external/target-only/combined optimization verdicts are separate and quality-first. Incompatible or inconclusive external checkpoints are explicitly unadmitted; no guessed adapter or invented bank qualifies. Null modifier behavior is reported without erasing the functional support path.

Scheduling is v0.1.38 for these two new-family plans; the existing handoff milestone retains its identity under v0.1.39. Families need not ship together; a scheduling slip does not block unrelated releases. Published-release stories remain open until actual publication.

Validation for this documentation change is ADR metadata inspection, exact source/quote/task-graph extraction validation, local Markdown target and JSON checks, and the repository changed-file checker/CI. No Rust build, model load, Metal execution, inference, speculative correctness, model quality, performance or 1M/four-agent runtime gate was run or accepted. Those are explicit execution tasks, not outcomes of this review.

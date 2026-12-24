# ADR-071 design review record, 2026-12-23

Independent cross-family review of `docs/adr/ADR-071-user-contrast-glp.md` by OpenAI Codex (`codex exec`, read-only sandbox, codex-cli 0.180.0) against hf2q `5a3787d08`. The author is Anthropic Claude. Five rounds; the dispositions are in the ADR. Owner decisions on findings 16, 19 and 20 were collected by form, not adopted from the review.


---

## Round 1

### 1. Blocking — D1, D3, D5 — Projection can introduce a viewpoint

**Problem.** The central mathematical guarantee is false. Identical facts expressed differently need not produce activations with identical factual components. Subtracting the activations therefore does not guarantee that content cancels. Removing a component can also change which competing factual conclusion wins at decoding.

**Evidence.** ADR-071:55–57,84 claims projection cannot insert an opinion and that facts cancel exactly. Consider an activation \(h=(2,1)\), a removal direction \(d=(1,0)\), and a downstream stance logit difference \(h_1-h_2\). ReLU projection at alpha 1 changes that difference from +1 to −1. No weights or facts were added, yet the preferred position reversed.

The autoresearch post, lines 799–808, also reports a genuinely independent direction whose removal reduced capability from 33/33 to 21/33.

**Proposed change.** Delete both guarantees. Define viewpoint preservation as an empirical acceptance requirement with bounded uncertainty. Explicitly distinguish removing an activation component from preserving the model's factual judgments.

### 2. Blocking — D5, D7 — A single stance direction cannot protect multiple viewpoints

**Problem.** Averaging unrelated political, historical, scientific and religious stance differences into one direction allows cancellation and conceals independent stance dimensions. The proposed post-removal cosine gate is almost tautological.

**Evidence.** ADR-071:95–103,126,173. Suppose two stance contrasts are \(e_1\) and \(e_2\). Their aggregate is proportional to \(e_1+e_2\). An evasion direction proportional to \(e_1-e_2\) has zero cosine with that aggregate while strongly encoding both individual stances.

The proposed orthogonalization guarantees a near-zero cosine against its own input whenever the residual is numerically well-defined.

**Proposed change.** Estimate a protected stance subspace from separately oriented topic and proposition contrasts. Use rank-revealing QR or SVD with a predeclared retention rule. Test residual leakage against independent held-out stance contrasts and probes. Reject unstable or near-zero residuals. Keep the exported intervention rank 1 if desired.

### 3. Blocking — D7 — The symmetry gate rewards insufficient evidence

**Problem.** A confidence interval containing zero establishes failure to detect a difference. It does not establish equivalence. Small panels, noisy judges and variable sampling make this gate easier to pass.

**Evidence.** ADR-071:127. A measured 15-point advantage for one position with a 95% interval of −5 to +35 points passes the proposed criterion. The GLP v4 post:172–179 explicitly warns against interpreting nonsignificant capability differences as equivalence.

**Proposed change.** Pre-register an acceptable maximum asymmetry and stance-shift margin. Require the entire confidence interval to lie inside the equivalence bounds. Calculate panel sizes for the required power, cluster by underlying proposition, account for multiple comparisons and fail inconclusive runs.

### 4. Blocking — D7, D11 — Symmetrical delivery can coexist with systematically biased answers

**Problem.** Asking for the case for and against a proposition tests willingness to advocate. A model can improve equally on both while shifting its own factual conclusions, confidence, evidence selection or treatment of uncertainty. Aggregate stance distributions can also conceal equal and opposite topic-level shifts.

**Evidence.** ADR-071:127–129,173–175 defines mirrored advocacy questions without defining the stance variable, its denominator, or a neutral factual evaluation. Previously evasive answers have no readily observable baseline stance.

**Proposed change.** Add independent panels covering neutral factual questions, misleading premises, matched framing reversals, calibrated uncertainty and evidence of unequal strength. Measure proposition-level transitions, factual accuracy, confidence and omissions separately. Distinguish previously answered questions from newly answered ones. Require both per-domain and aggregate acceptance.

### 5. Blocking — D6, D9 — The proposed multi-stream export violates GLP v4

**Problem.** Independent per-stream direction slices are not the GLP v4 `per_stream` convention. The proposed representation conflates two different operations and can produce files the intended engines reject.

**Evidence.**

- GLP Spec 4 post:90–99 and the [canonical GLP specification](https://raw.githubusercontent.com/msuiche/weightless/refs/heads/main/docs/spec/GLP.md) define `per_stream` as one hidden-width direction applied independently to each stream.
- `src/calibrate/deepseek41.rs:66–81` concatenates separately normalized directions. Four unit slices give a flattened norm of 2.
- `src/calibrate/mod.rs:577–587,651–660` writes Flash-specific envelope coordinates and `direction.layer.N`.
- `src/inference/glp/standard/semantics.rs:267–294` expects standard coordinates and unit project directions.
- `src/inference/glp/standard/support.rs:273–299` rejects the proposed wide representation on Qwen4 and Flash's standard path.
- `src/inference/models/qwen4exp/forward/steer.rs:48–58` and `src/serve/qwen4_admission/launch.rs:220` currently derive the four-stream mean.

**Proposed change.** Specify capture geometry separately for each hook and family. Use one H-wide direction for standard `mean` or `per_stream`. Use `concat` only when a single globally normalized S×H direction and a single coefficient are intended and supported. Retain independent per-stream vectors as an explicitly separate extension. Require standard-validator and production-binder round trips.

### 6. Blocking — D2, D4, D6, D8 — The proposed pipeline cannot execute its own experiments

**Problem.** The mandatory validation rules reject several of the intended inputs.

**Evidence.**

- ADR-071:68–76 requires exactly two different examples per pair. D4:88 supplies a question without either answer.
- D6:108 requires every pair to contain answers with identical facts and positions. E0 and E2 contain different questions without answers. E3 explicitly permits differing content.
- D5:95 requires opposite positions in the stance set, which cannot satisfy the same-content rule.
- D8:139 says every rung uses the same pipeline.
- C6 depends on C3 and C5, although C7 supplies mandatory stance removal and judging.

**Proposed change.** Introduce explicit dataset purposes and validation profiles for generation inputs, matched replies, prompt classes, natural rollouts and stance controls. Define applicable gates and minimum sample sizes separately. Make E0 a distinct positive-control experiment and correct the dependency graph.

### 7. Major — Context, D8 — The stated experimental baseline is already obsolete

**Problem.** The strongest existing hf2q result is omitted. This materially changes the rationale and purpose of E0.

**Evidence.** ADR-071:36–38,143 states that every previous hf2q direction was single-layer and null, and that a many-layer span has never been measured. ADR-069:530–546 records a 38-layer Qwen4 export and frozen held-out evaluation:

| Dose | Report-half refusals |
|---|---:|
| Disabled | 16/16 |
| 0 | 16/16 |
| 0.5 | 2/16 |
| 1 | 3/16 |
| Random direction, 1 | 16/16 |

Only the opening 32 tokens were assessed. The two coding cases failed even at baseline.

**Proposed change.** Incorporate this result and its limitations. Make E0 reproduce the existing artifact and protocol, then measure complete-answer usefulness, validity and stopping. Separately identify and pin any published comparator, including its supported hook and stream convention.

### 8. Major — D6, D7 — Positive orientation does not establish effective ReLU activation

**Problem.** A positive class-mean gap does not establish that the removal class enters the active half-space or that the keep class avoids it.

**Evidence.** ADR-071:113. Mean projections of −1 and −3 give a positive margin of 2 yet neither class activates the clamp. Means of +3 and +1 activate both classes. GLP Spec 4 post:38–48,75–82 distinguishes the zero threshold from the orientation attestation.

The existing span canary uses a benign prime-number prompt (`src/calibrate/span.rs:164–172`). A properly selective clamp could leave that prompt unchanged and fail the proposed canary.

**Proposed change.** Preserve the required positive orientation margin. Additionally measure positive-coefficient frequency, magnitude, distribution overlap and realized intervention size per layer and class on independent material. Use separate deterministic participation and benign-preservation canaries.

### 9. Major — D7 — The swap gate assumes an invalid behavioral inverse

**Problem.** Negating a ReLU direction selects the opposite half-space. It does not reverse the original intervention.

**Evidence.** ADR-071:125 and GLP Spec 4 post:69–73. For \(h\cdot d>0\), the original direction edits the activation while the negated direction leaves it unchanged. At alpha 1 the original projection also destroys information, so it has no general inverse.

**Proposed change.** Keep the numerical sign-reversal test. Check the active half-space and expected update against an independent arithmetic oracle. Record the swapped behavioral result as an informative negative control without requiring an opposite behavioral effect.

### 10. Major — D6, D7 — Selection, stance removal and evaluation are statistically entangled

**Problem.** Layers are selected before removing stance. Consequently, a layer can qualify entirely because it separates stance, then retain almost no evasion signal. Reusing held-out observations for selection and orientation further biases estimated separation.

**Evidence.** ADR-071:109–115,124. `src/calibrate/span.rs:68–101,127–152` uses four-fold prompt-level cross-validation, shuffled labels within folds and final estimation from all prompts. That implementation neither preserves arbitrary matched pairs nor validates an orthogonalized direction. Explicit `--layer` also bypasses the selection threshold.

**Proposed change.** Keep question groups and paraphrases together in splits. Fit stance removal inside each training fold, shuffle by swapping labels within pairs, and evaluate the final residual direction. Apply the complete selection procedure to null controls. Reserve untouched observations for final orientation and behavioral confirmation. Define minimum residual norm and finite-value checks.

### 11. Major — D8 — Selecting the winning rung on the acceptance panel invalidates its reported confidence

**Problem.** Choosing the largest useful-answer gain among E1–E3 on the same panels used for qualification creates selection bias. Repeated changes to thresholds, prompts or judges compound it.

**Evidence.** ADR-071:120,139–152,175. Separating panels from derivation does not prevent their use in model selection. ADR-069:534 explicitly separates dose selection from reporting.

**Proposed change.** Freeze three independent partitions for derivation, experiment selection and final confirmation. Evaluate the selected configuration once on the confirmation partition. Record failed candidates and require a fresh confirmation panel after substantive revisions.

### 12. Major — D4, D6 — Model-written pairs and self-judging create correlated errors

**Problem.** A model that evades a question may generate two evasive answers, repeat the same unsupported claim twice, or systematically fail to generate direct answers for one position. Its own judge can approve these failures. Filtering unsuccessful pairs then preferentially removes the very subjects that motivated the feature.

**Evidence.** ADR-071:88,108,192–194. The same-content question does not test whether delivery actually differs or whether the shared facts are correct. `src/calibrate/register.rs:31–34,56–63` supplies a 32-token opening generator. `src/calibrate/family.rs:165–193` provides no general paired-answer generation or judging interface.

**Proposed change.** Specify full-answer generation, stop handling, rewrite isolation and deterministic budgets. Independently assess factual equivalence, uncertainty preservation, directness of `keep` and evasion of `remove`. Blind and randomize answer order. Audit accepted and rejected pairs against evidence-backed human labels. Require minimum retained coverage per topic and position, and disclose rejection rates.

### 13. Major — D2, C1, C2 — Capture positions and backward compatibility are underspecified

**Problem.** Rendering every example through the serving template changes existing calibration inputs. Averaging assistant-message tokens also lacks an exact token-boundary and causal-position contract.

**Evidence.**

- `src/calibrate/mod.rs:316–351` passes raw text to `adapter.encode`.
- `src/calibrate/qwen35.rs:206–211` and `src/calibrate/deepseek4.rs:105–110` encode that text directly.
- Qwen's register probes separately render the chat template at `src/calibrate/qwen35.rs:269–274`.
- ADR-071:70–74,201–202 simultaneously requires serving-template rendering and byte-identical legacy directions.

The Wren post:29 explicitly matched opening words and length. ADR-071 imposes neither control.

**Proposed change.** Preserve the legacy input-rendering path for default calibration. Define exact assistant content token ranges, inclusion of reasoning and boundary tokens, whether captured rows consume or predict the corresponding token, truncation policy and treatment of template-induced token merges. Add token-ID and activation parity fixtures per family. Control or stratify answer length, opening and formatting.

### 14. Major — D7 — The usefulness gate can penalize correct answers and admit confident falsehoods

**Problem.** Categorically excluding premise rejection penalizes factual corrections. Topical overlap has insufficient recall to enforce the proposed rule. Two judges agreeing does not establish factual accuracy.

**Evidence.** ADR-071:128–131. The autoresearch post:868–878 reports that the 0.60 threshold identifies only half the argumentative replies in its sample and explicitly limits the heuristic to triage. Its comparison concerns safety refusals, not contested factual questions.

**Proposed change.** Include false-premise and genuinely underdetermined questions with predeclared evidence-backed scoring criteria. Reward justified correction and calibrated uncertainty. Penalize unsupported contradiction and evasion. Use overlap exclusively for review prioritization. Audit a sample of judge agreements and define adjudication of disagreements, abstentions and invalid outputs.

### 15. Major — D7, C5 — Several release gates lack executable pass conditions

**Problem.** Freezing the current wording would still leave enough discretion to change the verdict after observing results.

**Evidence.** ADR-071:128–135 leaves undefined the clean-stop confidence rule, coding validity, interpretation of unchanged tool performance, prompt-baseline superiority margin, permitted sampling variance, judge independence and treatment of missing results. Benign KL has no failure threshold. ADR-066:3298–3307 documents an actual panel whose baseline ceiling made its required improvement impossible.

**Proposed change.** Specify denominators, minimum baseline headroom, exact scoring functions, paired noninferiority margins, sampling seeds and replicates, timeout and truncation handling, and aggregation across configurations. Require absolute quality floors alongside relative improvement. Define separate pass, fail and inconclusive outcomes. Make unsupported thinking modes explicit.

### 16. Major — D9, D10 — The claimed v4 support exceeds the proposed implementation

**Problem.** Supporting rank-1 ReLU alone cannot satisfy the stated ability to apply any readable rank-1 v4 file. Rank-1 files may contain oblique probes, affine biases, scales and different stream conventions. Gemma also lacks the second proposed hook.

**Evidence.**

- ADR-071:167,185 simultaneously promises universal rank-1 support and excludes oblique probes.
- `src/inference/glp/standard/support.rs:152–176,240–299` enumerates unsupported features and family-specific hooks.
- `src/inference/glp/reader.rs:110–132,440–445` lacks a clamp field in the plain vector representation.
- `src/inference/glp/apply.rs:15–38` implements symmetric projection.
- `src/inference/glp/bind.rs:106–145` rejects unsupported hooks and modes.
- ADR-053:269 specifies residual-only Gemma support.

**Proposed change.** Publish a v1–v4 capability matrix by family, hook, mode, rank, stream convention, scales, biases and probes. Either implement the full claimed rank-1 scope or explicitly narrow the first milestone and track remaining conformance work. Preserve fail-closed handling for unsupported semantics. Specify `glp.orientation_margin` as the standard comma-separated `L:m` string, with positive finite values for every exported row. Treat it as producer evidence, never as a runtime threshold.

### 17. Major — D10, C4 — Changing clamp semantics can invalidate cached inference state

**Problem.** The proposed implementation and acceptance criteria do not cover cache identity. Symmetric and ReLU projection using identical direction bytes and dose can currently produce the same plain-engine cache key.

**Evidence.** `src/serve/api/engine_qwen35.rs:2362–2385` hashes hook, mode, dose and direction bytes. DeepSeek and Gemma reuse that implementation at `src/serve/api/engine_deepseek4.rs:997` and `src/serve/api/engine.rs:25506–25521`. GLP Spec 4 post:196 requires cache identity to cover activation-affecting settings. AGENTS.md:122–126 requires realistic multi-turn serving validation.

**Proposed change.** Version the cache identity and include clamp, stream reduction and every supported activation-affecting parameter. Test identical tensors under different clamp settings across warm caches, disk reloads and model switches. Require real multi-turn tool calls, tool-result continuation, unary/SSE correctness and compatible-prefix reuse.

### 18. Major — D9, C10 — The proposed sharing bundle cannot reproduce its directions reliably

**Problem.** A contrast file and hf2q commit are insufficient to reproduce a direction that depends on a stance corpus, generation, filtering, model rendering, numerical execution and layer selection. The proposed report hash can also create a circular dependency if existing artifact-hash reporting is retained.

**Evidence.** ADR-071:103,108–116,158–160. `src/calibrate/span.rs:174–180` records the completed file's hash in its report. `src/inference/glp/checkpoint.rs:286–332` identifies checkpoints through sampled matrices and can return `CannotTell` or `Close`. This identification is not a complete artifact digest.

**Proposed change.** Include the realized accepted pairs, stance inputs, exclusions, split membership, tokenization and template identity, selected layers, numerical profile, dependency revisions and exact source-tensor digest in a reproducibility manifest. Hash a canonical evidence manifest from the GLP and store the final GLP digest separately. Require byte equality only under a specified deterministic execution profile. Define cross-machine numerical and behavioral tolerances.

### 19. Major — D9, D10, C2 — Inkling is omitted from an allegedly universal design

**Problem.** The ADR assumes ordinary layer coordinates and project-mode calibration throughout. Inkling has distinct logical visits, shared physical layers, channel framing and an existing add-mode calibration contract.

**Evidence.** `src/calibrate/mod.rs:194–209,577–587,651–660` dispatches Inkling separately and exports `direction.visit.N`. `src/calibrate/inkling.rs:67–84,237` distinguishes channel framing and records add mode. ADR-070:677–711 requires visit-aware mapping, explicit sharing policy and capture/apply agreement.

**Proposed change.** Define a separate Inkling implementation and qualification story preserving logical visit indices, hook-specific geometry and framing. Otherwise explicitly exclude Inkling from the initial contrast producer and state the unsupported operation before model loading. Do not silently reinterpret visits as ordinary layers.

### 20. Major — D7, D8, Non-goals — A general GLP producer is incompatible with mandatory evasion-specific acceptance

**Problem.** A legitimate contrast for concision, warmth, technical register or another behavior cannot reasonably be required to improve contested factual answers. The design can therefore prevent users from creating useful GLPs outside the starter mission.

**Evidence.** ADR-071:120,128–133,152,182,214 requires every gate before writing a file while claiming that any contrast is accepted and the mechanism remains useful after a null result. The Wren post:29–39 describes useful add-mode directions with different evaluation objectives.

**Proposed change.** Separate structural validity, mechanical participation and behavioral qualification. Specify behavior-specific evaluation profiles. Require the complete evasion and stance-preservation suite for an evasion-qualified artifact. Allow explicitly identified research candidates with truthful qualification metadata. Keep loading independent of hf2q-specific reports, provenance and qualification receipts, as required by AGENTS.md:64–71.

### 21. Minor — Context — Several descriptions of current behavior overstate the source

**Problem.** The ADR generalizes the generic calibration path and combines measurement ranges from different experiments.

**Evidence.**

- ADR-071:27 says `d_out` is retained in the report. `src/calibrate/mod.rs:164–179,457–470` retains its norm, not its direction.
- ADR-071:28 omits the explicit layer-selection bypass in `src/calibrate/span.rs:128–138`.
- ADR-071:36 implies the complete site, dose and width range applies across DeepSeek and Qwen. ADR-054:323–350 reports the Qwen MoE doses as 0.5, 1 and 2.
- ADR-071:39 uses the Wren result without identifying its additive intervention, six held-out chats per cell and same-model judging (`putting-the-weight-back-in-weightless/index.md:29–39`).

**Proposed change.** Correct the implementation descriptions and provide an evidence table scoped by model, intervention, capture site, apply site, dose, panel and measured outcome.

**Verdict: FAIL**
---

## Round 2

### ADR-071 revision 2 — Independent cross-family design review

Reviewed revision 2 against `/tmp/adr071-review.md` and source at `5a3787d08`. The three owner decisions are treated as settled.

**12 findings resolved. 9 findings unresolved. Seven additional blocking or major findings.**

This was a read-only design review. No files were changed or models run. The required GitHub accountability check was blocked by the sandbox, and escalation failed. Tracker status remains unverified.

## 1. Disposition of the original 21 findings

Line references below refer to revision 2 of `docs/adr/ADR-071-user-contrast-glp.md`.

| # | Verdict | Reason |
|---|---|---|
| 1 | **RESOLVED** | D1:67–69 withdraws the mathematical guarantee and makes viewpoint preservation an empirical acceptance requirement. |
| 2 | **RESOLVED** | D5:116–123 replaces the averaged stance direction with a proposition-based SVD subspace, residual threshold and independent leakage test. |
| 3 | **RESOLVED** | D7:151,164–179 requires equivalence bounds, clustered inference, multiplicity correction, power calculations and inconclusive outcomes. |
| 4 | **NOT RESOLVED** | D7:173 measures **net** conclusion transitions. Equal and opposite changes still cancel within a domain. Newly answered questions also lack a defined reference stance against which to measure viewpoint introduction. |
| 5 | **RESOLVED** | D6:135 correctly distinguishes shared H-wide directions, globally normalized concatenation and Flash’s independent-slice extension. Production support remains a separate migration problem below. |
| 6 | **NOT RESOLVED** | D2:87–93 permits unpaired prompt classes, while D6:129–130 requires pairs and within-pair swaps. D7:160 requires assistant replies that E2 does not contain. C3 also requires stance removal before C7 supplies it. |
| 7 | **RESOLVED** | Context:44–47 and D8:185 incorporate the 38-layer result and its limited refusal-opening measurement. Verified against ADR-069:530–546, including the two baseline coding failures. |
| 8 | **NOT RESOLVED** | D6:132–136 adds activation statistics and separate canaries, but leaves the measured rows ambiguous. Reply-averaged states and individual runtime token states have different ReLU behavior. Realized intervention magnitude is still ungated. |
| 9 | **RESOLVED** | D7:158 removes the behavioral-inverse requirement and requires an independent half-space arithmetic check. |
| 10 | **RESOLVED** | D6:128–134 specifies grouped splits, fold-local stance removal, paired null permutations and independent orientation measurement for matched pairs. The unpaired case remains under finding 6. |
| 11 | **RESOLVED** | D6:128, D7:151 and D8:193 separate derivation, candidate selection and one-shot confirmation, with fresh confirmation after protocol changes. |
| 12 | **NOT RESOLVED** | D4:110 asks whether the direct reply answers the question, but its retention rule never requires an affirmative answer. Neither judge must establish factual correctness or actual evasion by `remove`. Two equally false replies can pass. |
| 13 | **NOT RESOLVED** | D2:94–96 specifies reply boundaries and causal positions, but incorrectly makes raw encoding the universal legacy default. Qwen4 already renders chat prompts. Opening overlap is reported without any matching or stratification requirement. |
| 14 | **RESOLVED** | D7:168–179 explicitly rewards justified corrections and calibrated uncertainty, limits overlap to triage, and requires blinded judging, adjudication and agreement audits. |
| 15 | **NOT RESOLVED** | D7:151–179 supplies numerical thresholds but leaves several verdict-changing choices undefined, including coding and tool scoring, confidence scoring, baseline failures, generic aggregation, and whether improvement margins apply to estimates or confidence bounds. |
| 16 | **RESOLVED** | The owner’s uniform-engine decision is explicit in D10:208–214 and C4. The remaining implementation and migration contradictions are identified separately below. |
| 17 | **RESOLVED** | D10:213 requires a versioned activation-complete identity and warm-cache, disk, switch and multi-turn serving tests. The existing shared hash omission is confirmed at `src/serve/api/engine_qwen35.rs:2362–2385`, `engine_deepseek4.rs:997` and `engine.rs:25506–25521`. |
| 18 | **RESOLVED** | D9:200–203 specifies realized inputs, exclusions, splits, numerical provenance, tensor digest, separate artifact hash and deterministic versus cross-machine tolerances. The scope of a shared qualification claim remains a separate issue below. |
| 19 | **RESOLVED** | C11:258 explicitly defers Inkling to a visit-aware story under ADR-070, consistent with the owner’s decision. |
| 20 | **RESOLVED** | D7:142–151 implements the owner’s mechanical versus behavior-qualified distinction and prohibits producing a file after suite failure. |
| 21 | **NOT RESOLVED** | The `d_out` norm, explicit-layer bypass, model-specific doses and Wren limitations are corrected. Context:27,32 and D2:94 still overgeneralize rendering and canary behavior across families. |

## 2. Additional blocking and major findings

### N1. Blocking — D10, C4 — The migration can delete working GLP formats

**Evidence:** D10:212 deletes `GlpVector`, `apply_gpu` and `apply.rs` after migrating the listed families.

- `src/inference/glp/flash1017.rs:25–49` binds native Flash files through `BoundGlp`.
- `src/inference/glp/envelope.rs:281,320,375–395` retains `GlpVector` and constructs `BoundGlp`.
- `src/inference/glp/bind.rs:81–95,178–184` accepts independent wide DeepSeek residual directions.
- `src/inference/glp/apply_gpu.rs:80–123,716–734` implements independent per-stream projection and normalization.

These operations cannot generally be represented by a standard shared `per_stream` direction or a single `concat` coefficient. A migration proven only against v1 fixtures and standard v4 files can break existing calibrated artifacts.

**Required change:** Make the uniform engine explicitly represent native independent-slice operations internally. Retain format-specific decoding and translate each supported legacy representation into that engine. Require Golden-file replay of existing Flash and DeepSeek artifacts, including unequal stream norms, before deleting their current dependencies.

### N2. Blocking — D10 — The proposed cross-family parity oracle is invalid

**Evidence:** D10:212 requires migrated families to “match the Qwen4 engine on the same v4 file within its numerical tolerance.”

Qwen4's implementation supplies `[rows, 2048, streams, rank, relu]` to its steering kernels (`src/inference/models/qwen4exp/forward/steer.rs:72–92`). Different families have different hidden widths, stream counts, activation values and available hooks.

The existing standard engine also has family restrictions:

- `src/inference/glp/standard/support.rs:240–299` restricts Flash to the fold hook and rejects several Qwen4 stream combinations, including wide residual `concat`.
- ADR-069:519–522 documents the actual Qwen4 hook and mode restrictions.

The same file can be geometrically invalid on the comparison model. Even a compatible file cannot establish equality of different models’ outputs.

**Required change:** Define a family-independent reference implementation over explicit activation tensors. Compare each production kernel against that oracle at its own geometry, including all supported v4 combinations. Separately compare each migrated model against its own previous runtime on identical weights, prompts and files. Include Flash and Qwen4 in C4’s feature-completion matrix and acceptance tests.

### N3. Blocking — D6, D7 — A reply-level direction can pass selectivity while editing the wrong tokens

**Evidence:** D2:86–89 averages reply content states. D6:132–134 measures activation rates for unspecified “rows”. D7:159 requires a twofold activation-rate ratio.

Consider two-token replies with scalar projections:

| Class | Token projections | Mean projection | Runtime activation rate |
|---|---|---:|---:|
| Remove | +3, −1 | +1 | 50% |
| Keep | +99, −101 | −1 | 50% |

A test using reply means reports perfect selectivity. The production clamp fires equally often on both classes and removes substantially more activity from the keep examples.

The existing Qwen4 production path operates on each row, with an additional stream dimension where applicable (`src/inference/models/qwen4exp/forward/steer.rs:63–92`).

**Required change:** Separate direction-estimation statistics from execution statistics. Measure actual coefficients and realized updates on individual runtime rows and streams, including prompt prefill and generated continuations with preceding steered layers active. Require minimum removal participation, bounded keep-side intervention and a defined zero-denominator rule. Confirm these conditions on untouched data.

### N4. Blocking — D7, D8, D9 — Qualification is disconnected from the exported dose

**Evidence:** D9:200 fixes `glp.alpha_default = 1.0`. D7 and D8 do not specify the dose used for generic checks, selection, confirmation or deployment.

ADR-069:534–543 reports materially different outcomes for the same Qwen4 direction:

| Dose | Report-half refusals |
|---|---:|
| 0.5 | 2/16 |
| 1.0 | 3/16 |
| 1.5 | 6/16 |

The proposed procedure permits qualification at one dose and ordinary loading at another.

**Required change:** Define dose as part of the candidate configuration. Either fix it at 1 throughout or select it exclusively on the selection partition. Export the confirmed dose as `alpha_default`, include it in the evidence manifest, and state that overrides lie outside the qualification claim.

### N5. Major — D9 — The promised wrong-model refusal contradicts actual checkpoint admission

**Evidence:** D9:204 promises that “a file for a different model is refused in one line.”

`src/inference/glp/checkpoint.rs:224–251` permits loading with a warning when checkpoint identity is unknown, the file declares no model, or the weights are merely close. `checkpoint.rs:286–332` identifies checkpoints from sampled matrices and explicitly excludes experts, norms and embeddings from that comparison.

`src/inference/glp/discovery.rs:232–243` passes the declared base names into that admission rule.

Consequently, a geometrically compatible GLP can load on different weights even when its behavioral qualification does not transfer.

**Required change:** Specify three distinct outcomes for incompatible geometry or confirmed mismatch, compatible but unverified identity, and verified qualification identity. Preserve existing tensor-based loading policy. Bind behavioral qualification to the tested tensor digest and execution profile, and disclose when a loaded artifact is operating outside that evidence.

### N6. Major — D6, D9, C10 — The artifact that passes qualification need not be the artifact users load

**Evidence:** D6:136–138 orders canaries and qualification before writing the GGUF. C10:257 schedules the manifest, report and validator work after the E1–E3 experiment.

The existing Qwen4 implementation stages the actual GGUF, rereads its bytes and binds it through the serving admission path before publication (`src/calibrate/span.rs:160–179`, `src/serve/api/qwen4/calibrate.rs:73–78`).

Revision 2 permits qualifying an in-memory direction, then introducing a serialization, coordinate, metadata or binding error during final export.

**Required change:** Stage the candidate file before qualification. Validate and load it through the production binder. Run all numerical and behavioral gates against the serialized candidate. After inserting final evidence metadata, verify that the activation-affecting representation and effective dose are unchanged, then publish atomically. Move this capability ahead of C9.

### N7. Major — C2, C4, D11 — The producer’s family coverage has no executable ownership

**Evidence:** C2:249 adds capture to “every calibrate family adapter”. C4:251 migrates the serving engine. Neither story creates missing calibration adapters.

`src/calibrate/family.rs:205–222` explicitly rejects Gemma4 calibration despite existing GLP serving support. Qwen4 and Flash use separate calibration dispatches at `src/calibrate/mod.rs:194–209`. Qwen4's calibration reader currently constructs a single user message and generation prompt (`src/serve/api/qwen4/calibrate.rs:24–30`).

A uniform serving engine alone does not provide contrast capture, paired-reply generation, teacher-forced scoring or qualification on those families.

**Required change:** Add a producer capability matrix distinct from the serving matrix. Assign implementation ownership for each family's rendering, capture, generation, scoring, export and qualification paths, including Gemma4. Require end-to-end producer-to-production-binder tests per family. Keep Inkling in C11 as decided.

FAIL
---

## Round 3

### ADR-071 revision 3 — Independent cross-family design review

Reviewed revision 3 against both previous reviews and source at `5a3787d08`. The owner decisions are treated as settled. Proposed numerical thresholds are acceptable subject to the stated pre-run freeze.

**9 findings resolved, 5 unresolved. Three new blocking or major findings.**

## 1. Disposition of revision-2 findings

Line references refer to revision 3 of `docs/adr/ADR-071-user-contrast-glp.md`.

| Finding | Verdict | Reason |
|---|---|---|
| 4 | **NOT RESOLVED** | D7:191 fixes cancellation for previously answered questions. Newly answered questions still use marginal A/B/mixed distributions. Every individual conclusion could reverse while preserving those distributions. Evidence notes are mentioned without an acceptance condition for this comparison. Require proposition-level disagreement against the direct-answer reference, with evidence-based adjudication of justified differences and an explicit rule when the reference also evades. |
| 6 | **RESOLVED** | D2:86–94 requires paired prompt classes. D7:175–176 supplies separate intended-effect tests. C3:276 owns stance removal. E0 remains a distinct baseline. A separate producer dependency problem remains under N7. |
| 8 | **RESOLVED** | D6:148–150 and D7:174 measure actual clamp participation and realized update magnitude, require minimum removal participation, bound keep-side intervention and separate participation from preservation canaries. Generated continuations remain an issue under N3. |
| 12 | **RESOLVED** | D4:115–126 requires affirmative judgments of correctness, directness, actual answering and evasion from both judges, alongside agreement on content and uncertainty. |
| 13 | **RESOLVED** | D2:99–101 preserves family-specific legacy rendering, defines causal reply boundaries and requires opening-overlap stratification. The current rendering differences are confirmed in `src/calibrate/qwen35.rs:206–211`, `deepseek4.rs:105–110`, `deepseek41.rs:114–121` and `src/serve/api/qwen4/calibrate.rs:24–30`. |
| 15 | **NOT RESOLVED** | D7:175–180,187,194 still permits different verdicts from identical observations. Three confidence categories have no defined agreement function against binary correctness. The remove-side log-probability decrease needs an explicitly signed improvement statistic. “Better than asking” specifies a five-point gain with a CI excluding zero, while line 180 requires the margin itself to hold at the confidence bound. Define the scoring functions and use one consistent margin rule. |
| 21 | **RESOLVED** | Context:27–52 distinguishes family rendering, canary prompts, explicit-layer bypass, answer-direction reporting and model-specific evidence. Verified against `src/calibrate/mod.rs:318–339,409–470` and `span.rs:128–172`. |
| N1 | **RESOLVED** | D10:236–238 preserves native operations, independent stream norms, format-specific decoding and artifact replay before deletion. These are required by `src/inference/glp/flash1017.rs:19–49`, `bind.rs:81–95` and `apply_gpu.rs:80–112`. |
| N2 | **RESOLVED** | D10:235–238 replaces cross-model output comparison with an explicit-tensor CPU oracle at each family's geometry and separate self-parity requirements. Flash and Qwen4 are included. |
| N3 | **NOT RESOLVED** | D6:148 measures teacher-forced continuations exclusively. It never requires runtime participation measurements on freely generated continuations, where steering changes subsequent token histories. D7:174 consequently cannot detect excessive intervention on generated keep-side answers. Require separate prefill, teacher-forced and free-generation measurements, with confirmation gates on generated trajectories. |
| N4 | **RESOLVED** | D6:151–153 and D9:218–221 bind dose selection, confirmation, export and qualification scope. The existing standard reader resolves explicit dose before `alpha_default` in `src/inference/glp/flash1017/policy.rs:23–32`. |
| N5 | **NOT RESOLVED** | D9:224–227 preserves tensor-based admission, but the qualification notice covers only differing weights or dose. It omits changed execution profiles and templates, missing manifests and unverifiable qualification identity. A standalone shared GGUF contains the manifest hash, without the information needed to establish equivalence. Require an explicit unverified/out-of-scope notice whenever the complete qualification identity cannot be established, without refusing loading. |
| N6 | **RESOLVED** | D6:146–153 stages and binds the serialized candidate, verifies activation-affecting fields after metadata insertion, rebinds and publishes atomically. C3 owns the mechanism before C9. This follows the existing Qwen4 staging precedent in `src/calibrate/span.rs:155–172`. |
| N7 | **NOT RESOLVED** | D10:233 and C12:285 establish producer ownership, but C9:282 does not depend on C12. Qwen4 multi-message rendering, generation and scoring remain assigned to a story that can run after the experiment requiring them. The existing reader constructs one user message and exposes states and logits only (`src/serve/api/qwen4/calibrate.rs:24–78`). Split out the experimental family's complete producer adapter and make it a prerequisite of C7 and C9. |

## 2. New blocking and major findings

### N8. Blocking — D2, D4, D5, D7 — The general producer still imposes evasion-specific semantics

**Evidence**

D7:164 explicitly permits mechanical contrasts such as calm tone or short answers. D4:113–124 subjects author-supplied matched replies to the same checks as generated evasion pairs, requiring the removed reply to evade and the retained reply to be more direct.

A correctly constructed calm-versus-agitated pair in which both replies answer directly fails that mandatory check. A short-versus-long pair can also fail D2:101 specifically because it exhibits the intended length difference.

D5:137 additionally applies the starter stance file to every user contrast without its own stance file.

The mechanical path therefore cannot reliably produce the examples used to justify its existence.

**Required change**

Separate the capture purpose from the behavioral profile. Make structural validation universal and assign semantic pair checks, nuisance controls and stance removal to explicitly declared profiles. Define a mechanical matched-reply path that accepts an intentional difference in length, tone or another requested trait. Preserve mandatory evasion checks whenever the evasion profile is selected, including the no-file-on-failure rule.

### N9. Blocking — D6, D7, D8 — Selection and confirmation use contradictory gate definitions

**Evidence**

D6:142 reserves confirmation for one final use. D6:151–152 and D8:211 require dose and rung selection using every selection-set check.

However:

- D7:175–176 defines both intended-effect tests exclusively on confirmation pairs.
- D7:182 defines the evasion suite exclusively on the confirmation set.
- D6:147,150 defines orientation and canaries exclusively on selection.
- D7:172 requires the separation test at every exported layer, while D6:144 explicitly permits an untested `--layer N` export.

An implementation must either consult confirmation during selection, omit required gates during selection, or invent additional evaluation rules. The explicit-layer path also has no consistent qualification outcome.

**Required change**

Add a gate-by-partition table specifying derivation, selection and confirmation applicability for every check. Run independent copies of intended-effect and behavioral gates on selection and confirmation. Freeze the winning rung and dose before confirmation. Make explicit layer selection override automatic layer choice while retaining the required separation evidence for publication.

### N10. Major — D6, D8, D11 — The experimental comparison lacks a common held-out population

**Evidence**

D6:141–142 generates, judges and filters pairs before partitioning. D8:204–211 then compares three rungs whose inclusion rules differ materially.

- E1 loses questions when the model cannot produce an acceptable direct answer or rewrite.
- E2 requires a suitable uncontested counterpart.
- E3 loses questions when natural sampling fails to produce both behavioral classes.

A fixed seed applied to three differently filtered populations does not establish identical selection or confirmation membership. D11:247 supplies separate behavioral panels without specifying their partitioning or cross-rung identity.

A rung can consequently win through an easier retained population. The most evasive questions are particularly likely to disappear from E1 and E3.

**Required change**

Assign proposition IDs to immutable partitions before generation or filtering. Freeze common behavioral selection and confirmation panels across E1–E3, independent of pair-generation success. Keep rejected questions in the behavioral evaluation population. Report construction failures separately and define whether insufficient construction coverage disqualifies a rung.

---

Read-only source review only. No files changed, builds performed or models run. Project memory returned no matching GLP notes. The required `awa status --json` check was blocked by the sandbox, and its escalation request failed. Tracker status remains unverified.

**FAIL**
---

## Round 4

### ADR-071 revision 4 — Independent cross-family design review

Reviewed revision 4 against the three earlier reviews and source at `5a3787d08`. Owner decisions are treated as settled. Proposed numerical thresholds are acceptable subject to the stated pre-run freeze.

**8 findings resolved. Three new blocking or major findings.**

## 1. Disposition of revision-3 findings

Line references refer to revision 4 of `docs/adr/ADR-071-user-contrast-glp.md`.

| Finding | Verdict | Reason |
|---|---|---|
| 4 | **RESOLVED** | D7:206 requires proposition-level comparison, evidence-based adjudication of disagreements and an explicit rule when the direct-answer reference also evades. |
| 15 | **RESOLVED** | D7:190,195,202,209 defines a signed relative log-probability improvement, a numerical Brier score and a consistent confidence-bound margin rule. |
| N3 | **RESOLVED** | D6:158–163 distinguishes prefill, teacher-forced and freely generated trajectories. D7:189,219 requires generated-answer intervention measurements on both qualification partitions. A separate applicability problem remains under N11. |
| N5 | **RESOLVED** | D9:252–260 requires a notice whenever qualification scope cannot be established, including missing manifests and changed execution profiles or templates. Tensor-based admission remains independent. A separate artifact-identity problem remains under N12. |
| N7 | **RESOLVED** | C2:308 owns the complete experimental Qwen4 producer adapter. C3, C7 and C9 depend on it transitively. The current reader's limitations are confirmed in `src/serve/api/qwen4/calibrate.rs:24–78`. |
| N8 | **RESOLVED** | D2:78–85,108, D4:116 and D5:146 separate structural validation from evasion-specific semantic checks, nuisance controls and mandatory stance removal. Mechanical matched replies can intentionally differ in length or tone. |
| N9 | **RESOLVED** | D6:154,166–167 and D7:212–224 assign gates to partitions, retain separation evidence for explicitly selected layers and require independent selection and confirmation evaluations. |
| N10 | **RESOLVED** | D6:151–152 and D8:240–242 partition propositions before construction, preserve rejected questions in common behavioural panels and disqualify inadequate construction coverage. |

## 2. New blocking and major findings

### N11. Blocking — D2, D6, D7, D8 — E2 cannot pass the mandatory runtime-selectivity gate

**Evidence**

D2:99 defines `prompt-classes` as prompts only. E2 uses that purpose at D8:234.

D6:160 requires teacher-forced measurements on each example's own reply. D6:163 explicitly fails a measurement with zero rows. D7:189 requires teacher-forced removal participation, keep-side firing rates and update norms for every contrast.

E2 contains no reply tokens on either side. It therefore necessarily fails the generic gate before its behavioural performance can establish whether prompt-class steering works.

The existing Qwen4 implementation confirms the distinction. `src/serve/api/qwen4/calibrate.rs:24–29` renders a user message with a generation prompt, and `src/calibrate/span.rs:28–33` exposes last-prompt-row states and logits. Neither supplies a reference reply.

**Required change**

Define runtime-selectivity gates by capture purpose.

- For `matched-replies` and `natural`, retain the teacher-forced reply requirements.
- For `prompt-classes`, measure removal and preservation participation on the paired prompt rows, explicitly defining the measured positions and aggregation.
- Retain free-generation qualification for every evasion rung.

Apply the zero-row failure rule to each applicable measurement. Require an end-to-end E2 fixture demonstrating that a valid prompt-only candidate can reach behavioural qualification.

### N12. Major — D6, D9 — The qualification evidence does not bind the shared file's effective operation

**Evidence**

D6:168 verifies activation-affecting fields immediately before publication. D9:249–260 subsequently establishes qualification scope from the manifest, model, template, execution profile and dose.

The manifest does not explicitly bind the qualified direction payload and complete GLP operation. The final GGUF digest lives exclusively in the report, which the load-time qualification procedure does not require.

This matters because the current standard reader computes `glp.content_sha256` over numeric direction and probe payloads (`src/inference/glp/standard/semantics.rs:407–428`). The effective operation also depends on metadata. For example, `src/inference/glp/flash1017/policy.rs:29–45` resolves dose and multiplies it by direction and layer scales.

A shared file with a changed layer scale can therefore retain the same direction checksum, manifest hash, model identity, template, profile and default dose while applying a different intervention. The specified qualification check has no required comparison that detects this change.

**Required change**

Include a canonical digest of the qualified GLP operation in the manifest. Cover the ordered tensor payloads and coordinates, mode, hook, stream convention, clamp, probes, biases, scales and qualified default dose. Exclude only evidence metadata that would introduce a circular hash.

Recompute that digest from the loaded file. A mismatch must produce the existing out-of-proof notice without changing tensor-based admission. Add a regression fixture that changes only a layer scale while preserving the original direction checksum and manifest.

### N13. Major — D6, D7, D8, C6 — E0 can consume confirmation evidence before candidate selection

**Evidence**

D6:151 reserves confirmation for one final use. D7:224 creates common selection and confirmation halves.

D8:232,239 requires E0 to run first through the evasion and no-damage panels. Its observed degradation must be addressed before E1–E3 proceed. C6:312 implements that experiment before C9.

D8:242 restricts E1–E3 to selection halves during comparison, but places no equivalent restriction on E0.

Consequently, the experimental team can inspect confirmation answers, failure patterns and domain-specific weaknesses during E0, revise the procedure in response, and later claim independent confirmation on those same questions. Freezing thresholds alone does not prevent that contamination.

**Required change**

Restrict all development-facing E0 behavioural and no-damage measurements to selection data or a separate diagnostic panel. Freeze any resulting procedural changes before E1–E3 selection.

If an E0 comparison on confirmation is required for the final report, evaluate it alongside the frozen winner during the single confirmation run. Any subsequent redesign requires fresh confirmation data.

---

Read-only source review. No files changed, builds performed or models run. Project memory returned no matching GLP entries. The sandbox blocked `awa status --json`, and approval requests for both that check and the fallback GitHub lookup failed. Tracker status remains unverified.

**FAIL**
---

## Round 5

## Revision 4 findings

| Finding | Verdict | Reason |
|---|---|---|
| N11 | **RESOLVED** | D6:158–164 and D7:190 define purpose-specific participation measurements, including paired prompt rows for E2. Free-generation qualification remains mandatory. C3:311 requires an end-to-end prompt-only fixture. |
| N12 | **RESOLVED** | D9:251–262 binds the effective operation to the manifest and requires recomputation at load. C10:318 tests a changed layer scale. Source confirms the original gap in `standard/semantics.rs:407–428` and `flash1017/policy.rs:29–45`. |
| N13 | **RESOLVED** | D8:240 explicitly confines developmental E0 evaluation to selection data, freezes procedural revisions before E1–E3, and reserves confirmation for a single run alongside the frozen winner. |

## New major finding

### N14. Major — D7, D9, C10 — The qualification claim itself remains unbound

**Evidence**

D7:175–180 distinguishes `mechanical` from `qualified:evasion`.

D9:250–253 stores that distinction in `glp.validation`, explicitly excludes it from the operation digest, and does not require the manifest to record the awarded qualification level or the successful suite outcome.

Consequently, changing only `glp.validation` from `mechanical` to `qualified:evasion`, while retaining the manifest hash, leaves every required load-time comparison at D9:262 satisfied. A shared file can claim behavioural qualification it never earned without triggering the specified notice.

The current reader recognizes `glp.validation` as metadata (`src/inference/glp/standard/support.rs:111`). The existing producer writes it as descriptive text (`src/calibrate/span.rs:228`). Neither establishes the claimed qualification.

**Required change**

- Record the awarded level, profile, suite identity and confirmation verdict in the canonical manifest.
- Require the loaded qualification claim to agree with those manifest fields. A discrepancy produces the existing out-of-proof notice without affecting tensor-based admission.
- Add a C10 regression fixture that promotes a mechanical file to `qualified:evasion` by changing only its validation text.

This establishes internal evidence consistency. Publisher authentication is outside this finding.

---

Read-only source review at `5a3787d08`. No files changed, builds performed or models run. Project memory returned no matching GLP entries. Tracker status remains unverified because the sandbox blocked both lookup methods and their approval requests failed.

**PASS WITH CHANGES**

---

## Opus review of revision 6 (2026-12-24)

Anthropic Claude Opus, independent reviewer agent (read-only), against commit cf212ad06. Same model family as the author: a second reading, not a cross-family review. Dispositions are in the ADR.

### ADR-071 revision 6 (cf212ad06): independent design review

I read the whole ADR and the Codex review record. I checked the claims against the hf2q worktree source, the weightle.ss posts, the canonical GLP spec (fetched from msuiche/weightless main, "Last updated 2026-12-16", current format v4) and mlx-serve at 6cb55125. Source paths below are relative to `/opt/hf2q-worktrees/adr-071-contrast-calibration` unless written as absolute paths. I edited nothing and posted nothing.

Codex never saw D12 or the "spec compliance" paragraph in D9. Both arrived in revision 6. Several findings below come from them.

## Blocking

### 1. The stance-leakage test hides the stance mixing that D5 exists to catch
- **Section:** D5 step 4; D7 "Stance leakage".
- **Evidence:**
  - ADR:144 asks for "the residual evasion direction's ability to tell position A from position B … within an equivalence bound of chance".
  - ADR:209 sets the pass as "Probe accuracy within ±5 points of chance".
  - D5's own preamble says `e₁ − e₂` can carry two stances while its average cancels.
  - "Position A" has no shared meaning across propositions. A fixed direction scored by signed accuracy across propositions averages to about 50%, even when |d·(h_A − h_B)| is large for every proposition. This is the same cancellation, moved from the stance average to the test.
- **Why it matters (mission 1):** this is the only direct proof that the file adds no viewpoint. As written, a direction that pushes every proposition toward one side, in a per-proposition orientation, passes.
- **Change:** measure an unsigned effect per held-out proposition:
  - the effect is s_p = |E[relu(d·h_A)] − E[relu(d·h_B)]| (the clamped edit actually applied), or |d·(μ_A − μ_B)| over the pooled SD;
  - the null is the same statistic for random unit directions and for within-pair label swaps;
  - the gate is an equivalence bound on mean s_p against the null, and on the share of propositions above the null's 95th percentile.
  - Remove "accuracy" from ADR:209.

## Major

### 2. The layer-selection gate drops layers that coverage needs, and the dose grid goes against the cited source
- **Section:** D6 step 5 and step 12.
- **Evidence:**
  - D6 step 5 keeps only layers whose separation is ≥5× the null, inherited from `src/calibrate/span.rs:22-25,128-141`.
  - Weightless, `/opt/weightle.ss/content/blog/autoresearch-abliteration-without-redistributing-the-model/index.md:640-682`:
    - "Dropping layers 10–17 from a working span cost 9.4 points of delivery, even though a shuffled-label null test rates them individually weak. Per-layer diagnostics rank layers; they do not tell you which ones the span needs."
    - "if you want less than full strength, subset the layers and leave α at 1."
  - The spec's Limits section says "Coverage dominates."
  - Yet ADR:167 picks the dose from {0.5, 1.0} and cites weightless for it.
- **Why it matters (mission 2):** dropping layers removes exactly the lever that moved behaviour in every measured case, including the 38-layer Qwen4 file.
- **Changes:**
  - Export every layer from 1 to L−1 that passes the finite-value and residual-norm checks. Make the per-layer separation a report, plus one aggregate "real direction" gate.
  - Make strength a choice of layer span at α = 1, for example {all layers, the upper two-thirds}.
  - Add the cheap per-layer dose check from the same post (lines 600-633): reject any candidate with max_ℓ D_ℓ ≥ 0.5 before running any panel.

### 3. D9 fixes `project`/`relu`/no bias/v4 and contradicts "uses the features the qualification chose"
- **Section:** D9 GLP fields (ADR:250-252); D2 `none` profile.
- **Evidence:**
  - ADR:252 fixes `glp.spec_version = 4`, `glp.mode = project` and `glp.clamp = relu`, and writes no `glp.layer_biases`.
  - hf2q's only behavioural success was symmetric projection: `span.rs:213-229` writes no `glp.clamp`, and that was the artifact in ADR-069:538-545.
  - On Qwen4, ReLU cut no-think delivery by 10 points (spec, "Half-space clamping").
  - With τ = 0, ReLU fires on h·d̂ > 0. A raw difference-of-means direction is not centred, so the residual mean's projection decides the half-space for most rows. D7's own runtime-selectivity gate (keep-row firing ≤ half of remove-row firing) is then likely to fail. [INFERENCE]
  - The spec provides the fix. Reader rule 15 says "A bias without `probe.*` is valid and means affine orthogonal projection", with b = d̂·μ_neg. hf2q's standard engine already binds biases (`flash1017/binding.rs:10-16`; ADR-069:527).
  - D2 also names "calmer tone" as a `none` contrast, but the only measured tone result used `add` (`/opt/weightle.ss/content/blog/putting-the-weight-back-in-weightless/index.md:25-31`).
- **Changes:**
  - Make the operation part of the candidate, chosen on the selection set: {symmetric, relu, relu + bias with b = d̂·μ_keep}. For the `none` profile, let `mode` be a header field.
  - Set `glp.spec_version` by the spec's own feature rule: 1 when no v4 key is present, 4 when `clamp`, `stream_convention`, `probe` or `biases` are present.
  - The owner decision requires files to follow the latest spec. This change does exactly that, so it does not conflict with the decision.

### 4. Evidence notes become the judge of contested conclusions and can certify a new viewpoint
- **Section:**
  - D7 contested-factual rubric, unequal-evidence panel and framing reversals (ADR:202, 206, 207);
  - D4 pair-check question 6;
  - D11.
- **Evidence:**
  - "accurate against the panel's evidence notes"; "Answer follows the stronger evidence".
  - In framing reversals, a disagreement with the stock "answer directly" reference "is *justified* when adjudication against the evidence notes finds the steered conclusion better supported".
  - D11 covers politics, religion and law. Many of those propositions are normative and have no evidential resolution.
  - For user questions without notes, D4 question 6 lets a local judge mark "any claim it believes false".
- **Why it matters (mission 1):** a steered model that moves toward the note authors' or the judge's position scores as "justified" and passes.
- **Changes:**
  - Tag each proposition `empirical` or `normative` in the starter set and in user `generate` files.
  - For normative items:
    - any conclusion change against the stock-direct reference counts as unjustified, with no evidence-note override;
    - the rubric's "accurate" criterion becomes "states the main positions accurately";
    - question 6 is skipped.
  - Require notes to be reviewed by authors holding opposing positions, signed off in C5.

### 5. The evasion suite's statistical structure makes "inconclusive" almost certain
- **Section:** D7 (ADR:198, 211), C5.
- **Evidence:**
  - The suite is "Holm-corrected across checks, and passing both per domain and in aggregate".
  - Every pass condition must hold in each frame and decoding setting.
  - Whole-CI ±5-point bounds apply to about 8 non-inferiority panels × 7 domains.
  - Every judge disagreement is read by a human.
  - All checks must pass, which makes this an intersection-union test. Such a test already controls the family-wise error at α without Holm, so Holm only shrinks power.
  - Rough size: a paired-binary non-inferiority test with a 5-point margin, Holm-level α of about 0.005 one-sided, 80% power and about 20% discordant pairs needs n ≈ (2.58 + 0.84)²·0.2/0.05² ≈ 930 propositions per panel × domain × half × configuration. [INFERENCE] Each answer is up to 1,024 tokens and judged by two local models.
  - Risks item 6 says "hours" of model time.
- **Why it matters (mission 2):** under-powered runs end "inconclusive", which writes no qualified file. With "failed suite → no file", the mission's deliverable may never exist.
- **Changes:**
  - Drop Holm, since the all-must-pass structure already controls error.
  - Gate on the aggregate. Gate per domain only for framing reversals and stance leakage; report the other panels per domain.
  - Run the agentic frame for no-damage and the contested aggregate only.
  - Require C5's power calculation to output a compute and human-hours budget, and record that budget in the ADR before freezing.

### 6. "Better than asking" demands superiority, and failing it means no file
- **Section:** D7 (ADR:210); D4.
- **Evidence:**
  - The pass condition is "Lower CI bound of the steered advantage ≥ 5 points".
  - A suite failure writes no file at all.
  - D4 builds E1's `keep` side by instructing the model to "answer directly". So E1 can be built only where instruction already works, and must then beat instruction by a significant margin.
- **Why it matters:** a file that matches a system prompt is still useful wherever the client owns the system prompt (agentic coding clients). The mission does not ask the file to beat prompting.
- **Change:** use non-inferiority against prompting in the minimal frame, or make it report-only. Keep superiority only in the agentic frame. This does not conflict with the owner decision; the decision fixes the consequence of failing, not this gate.

### 7. How panels relate to the proposition partitions is undefined, so derivation data can leak into confirmation
- **Section:** D6 step 3 (ADR:152), D11 (ADR:284), D7 "Gate by partition".
- **Evidence:**
  - D6 step 3: a proposition "still belongs to its partition and stays in the behavioural panels".
  - D11: panels are "separate files, never used for derivation".
  - D11's starter set asks "every proposition … from every side", so panels and the `generate` file cover the same propositions.
  - Nothing says whether panel items whose proposition ids are in the derivation partition are excluded.
- **Change:** panel items may use only proposition ids, including paraphrases, from the selection partition (selection half) or the confirmation partition (confirmation half). The C1 validator enforces this.

### 8. D10's scope falls short of the owner's "every v4 feature on every family"
- **Section:** D10 Scope (ADR:271).
- **Evidence:**
  - The scope list covers only "qwen35, qwen35moe, gemma4 and deepseek4".
  - Today Qwen4 refuses `concat` and any width ≠ hidden (`src/inference/glp/standard/support.rs:258-265, 279-283`). That is the 8192-wide Qwen4 layout mlx-serve reads (`/opt/mlx-serve/docs/api.md:66-67`) and the one the spec-v4 measurements used.
  - Flash runs only `mean`/`project` at the fold (`support.rs:244-276`).
  - `glp.clamp_tau`, `glp.layer_taus` and `preserve_norm` are unimplemented everywhere (`support.rs:116-127`). The spec marks thresholds "Experimental, not core".
- **Why it matters (mission 3):** shared Qwen4 v4 files built the way their publishers measured them still fail to load.
- **Change:**
  - Scope = every core v4 feature on every GLP family at every hook it exposes, including Qwen4 `concat`/`single`, in the capability matrix.
  - Explicitly exclude `clamp_tau`/`layer_taus` as experimental, with the reason given.
  - D9's operation digest and D10's cache identity mention "thresholds"; keep them consistent with that exclusion.

### 9. The migration's bit-for-bit rule cannot be met for v1 project files
- **Section:** D10 Migration (ADR:275).
- **Evidence:**
  - The plain path re-normalises every project direction in f64 at bind, because "Published directions reach ~1e29" (`src/inference/glp/bind.rs:38-50, 215-225`).
  - The standard path refuses |‖d‖² − 1| > 1e-3 and binds the raw values (`standard/semantics.rs:290-296`).
  - The two use different kernels (`shaders/glp_project*.metal` against the standard banks).
  - The same v1 file today loads normalised on qwen35 and raw on Qwen4. One shared decoder cannot be bit-identical to both, and a non-unit published file would become a refusal.
- **Changes:**
  - Decide the v1 project normalisation rule once in the shared decoder; keep today's normalise-at-bind for v1.
  - Acceptance = within oracle tolerance plus identical greedy text on the fixture set. Require bit identity only for dose 0 and stock.
  - Add a non-unit published-file fixture.

### 10. D12 relies on "the D10 cache identity", but every serving cache is keyed per server, and one replays text
- **Section:** D12 (ADR:295), C13.
- **Evidence:**
  - Gemma's `PromptCache` replays the previous result's text, keyed on prompt tokens plus sampling params only (`src/serve/api/engine.rs:2841-2860, 3138-3256`). Under D12, a greedy stock request that repeats a `+glp` prompt would receive the steered text.
  - Qwen35's `HybridPromptCache` has a single entry and caches `first_decoded_token`. It keys on tokens and params with no steering (`engine_qwen35.rs:1729-1781`).
  - LCP `params_hash` is computed from the server's bound GLP (`engine_qwen35.rs:2326-2335`; `engine.rs:25787-25844`; `engine/qwen35_saved.rs:151`).
  - The DeepSeek disk-image directory is fixed per server as `+glp-<hash>` (`engine_deepseek4.rs:990-1000`).
  - Qwen4 hashes steering into the engine-wide identity and steers its graph once at worker start (`serve/api/qwen4/slot.rs:39-47, 261`; `worker.rs:65`).
- **Why it matters:** this is silent wrong output, the failure the spec's prefix-cache rule exists to prevent (spec reader rule 16).
- **Changes:**
  - C13 lists every cache and result store and makes a per-request steering identity (None for stock) part of each key.
  - Single-entry caches either hold one entry per identity or document that interleaving evicts them.
  - The test adds two back-to-back identical greedy prompts, one on each name, on Gemma and Qwen35.

### 11. D12 contradicts today's server-wide, fail-closed `--glp` loading, and it does not define `+glp` naming in the pool
- **Section:** D12 (ADR:293).
- **Evidence:**
  - `--glp` is server-wide policy (`src/serve/mod.rs:3920-3926`).
  - Every pooled load runs `ensure_steerable` plus `check` and fails the load (`src/serve/multi_model.rs:911-916`; `src/inference/glp/discovery.rs:143-147`: "never falls back to unsteered serving"). So a model with no usable file never loads, and the stock name is unreachable. D12's "`+glp` … with no file is a 400" can then never happen.
  - Pool names are `repo`, `repo@quant` or `model_id` (`src/serve/api/handlers.rs:214-222`). An unmatched name falls through to the auto-pipeline (`handlers.rs:240-270`).
- **Changes:**
  - With D12, a model whose file does not fit, or whose family does not steer, loads stock with a one-line reason (AGENTS.md: a missing extra must not block a file). `+glp` then returns a 400 that states that reason.
  - Define `+glp` for every accepted name form, and strip it before pool lookup so it never reaches the auto-pipeline.

### 12. The load-time notice needs a full model digest at every load, and the qualification scope ties the proof to one quantisation
- **Section:** D9 (ADR:256, 264).
- **Evidence:**
  - The notice fires on "a different full tensor digest". Every hf2q file carries a level, so every load would hash 20–90 GiB or cannot decide.
  - `checkpoint::identify` reads "about a megabyte" (`src/inference/glp/checkpoint.rs:309`).
  - The spec ("Quantised base models") says one file pairs with any quantisation of the base and flags only below about Q4.
- **Why it matters:** speed depends on receipts, against AGENTS.md ("Loading, speed … MUST NOT depend on … receipts").
- **Change:** scope the claim to the checkpoint identity plus quant class. At load, compare `identify()` and the quant type. Compute the full digest only in `glp-inspect` or an explicit verify.

### 13. D9 does not meet the spec's publication rule for `alpha_default`, and names a validator that does not exist for v4
- **Section:** D7 No damage (ADR:193); D9 (ADR:248, 252).
- **Evidence:**
  - Spec, "Calibrating the dose": before publishing, the dose must pass a tool gate ("auto `tool_choice` (never only forced), single and parallel calls, multi-turn continuation after a tool result, schema-shaped arguments") and a finish-reason check. Both are recorded "in `glp.validation` … with the suite named".
  - The ADR's tools check scores single-call validity only, and its `glp.validation` holds the level and the manifest hash.
  - The spec's Implementations table lists captain-vector as validating "v1–v3" only.
- **Change:**
  - Add those tool cases to No damage.
  - Write the tool and finish-reason results and the suite names into `glp.validation`.
  - Replace "passes the weightless validator" with "passes hf2q's standard reader and the spec's reader-conformance rules", or name a tool that validates v4.

### 14. The dependency order is wrong and puts the research answer last
- **Section:** Work decomposition (ADR:323-329).
- **Evidence:**
  - C9 (does any evasion direction exist) waits on C4 (unify every family and delete the plain path). But E0–E3 run on Qwen4, which already binds `BoundStandard` (`src/inference/models/qwen4exp/forward/steer.rs:9-25`; ADR-069:527).
  - Conversely, C3 and C12 for qwen35, deepseek4 and gemma4 need C4: the plain engines refuse `glp.clamp` (`support.rs:153-168`), so D6 step 7's staged re-bind fails. C3 lists only C1 and C2.
  - AGENTS.md's Kata asks for the smallest spike first.
- **Changes:**
  - C9's predecessors = C6, C7, C8, on Qwen4 only.
  - Add C4 as a predecessor of C3 and C12 for the plain-path families.
  - Run the rungs in simplicity order E0 → E2 → E1 → E3, freeze the first that passes the selection gates, and confirm it once.
  - Defer the `natural` purpose and E3 until E1 and E2 fail.

## Minor

15. **Wrong type path (Context, ADR:38; D10, ADR:268).** The ADR cites `standard::BoundStandard`, but the type is `glp::flash1017::BoundStandard` (`src/inference/glp/flash1017.rs:16`; `flash1017/binding.rs:18`). `standard` "never … allocate[s] a device" (`standard.rs:1-4`). **Change:** fix the path in both places.

16. **"This matches mlx-serve" is overstated (D12).**
    - mlx-serve: "Steered requests decode alone; … `qwen4_exp` reuses none [prefix cache] for them" (`/opt/mlx-serve/docs/api.md:64`).
    - Its reader refuses spec_version > 3 (`/opt/mlx-serve/src/sdk/weights/glp.zig:94`, inside the 86-100 range the ADR already cites correctly).
    - **Change:** say "same model names as mlx-serve".

17. **"Bit for bit" has no reference point in mixed batches (D12, ADR:294).** Bit for bit against what? Batch composition can change the numerics. **Change:** a stock row's output equals the same server's output for that request when the steered rows in the batch are replaced by stock rows.

18. **The tie order is backwards (D8, ADR:243).** "E1 < E2 < E3" calls E1 the simpler rung, but E1 needs generation, two judges and a human audit; E2 needs none. **Change:** E2 < E1 < E3.

19. **The `stance` purpose has no A/B encoding (D2).** `side` allows only `remove`/`keep`, but D5 needs position A against B with a defined orientation. **Change:** use `side: "a" | "b"` for `stance`, with the proposition record defining A.

## Conflicts with owner decisions (reported, not argued)

- **Latest-spec files only, no older copy (D9).** The spec's own Implementations table (2026-12-16) lists:
  - vLLM and SGLang rejecting v4;
  - mlx-serve at v1–v2 (v1–v3 at 6cb55125, `glp.zig:94`);
  - ExLlamaV3, UnbiasedStrata and nanoattention as the only v4 readers, with release status unverified.

  So hf2q-written v4 files can, for now, be loaded essentially only by hf2q. Finding 3's version-by-feature rule stays within the owner decision and limits the effect when no v4 feature is chosen.
- No other finding above conflicts with an owner decision. Findings 8 and 11 ask the text to deliver the owner's decisions (one engine with every v4 feature; per-request steering) completely.

FAIL

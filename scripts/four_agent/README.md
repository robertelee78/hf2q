# Four-agent campaign identities (ADR-063 F1)

Requires Python 3.11 or newer. `identity.py` checks a locally frozen campaign manifest and hashes every referenced file. It does not run inference, build software, contact an upstream service or certify performance. Invoke it only after release-coordination preflight: hashing large models is host work too.

```sh
python3 scripts/four_agent/identity.py /path/to/campaign.json
python3 -m unittest discover -s scripts/four_agent -p 'test_*.py' -v
```

Paths in the manifest are absolute or relative to the manifest directory. Keep campaign JSON and referenced model/binary/receipt files outside Git. Do not put credentials in version output, settings or receipt files. Every file identity is an object with `path`, positive integer `bytes` and lowercase SHA-256 `sha256`. Files must exist and their actual length and digest must match. There is no skip-hashing option.

The manifest uses schema `hf2q.four-agent-identities.v1` and these required fields:

| Object | Required fields |
| --- | --- |
| Root | `schema`, `campaign_id`, timezone-qualified `frozen_at`, `coordination_ref`, `hardware`, `engines`, `models`, explicit `evidence_files` list and `comparators` |
| Hardware | `chip` = `Apple M5 Max`, `physical_bytes` = 137438953472, `os_version`, `os_build`, `metal_version`, `compiler_version` |
| Engines | Exactly `stock`, `experiment`, `latest_peer` |
| Every engine | 40-character `source_commit`, captured executable `version_output`, `binary` file identity, `build_receipt` file identity, explicit `runtime_dependencies` list of file identities |
| Stock and experiment | `native` object and `dependency_provenance_receipt` file identity |
| Native | 40-character `source_commit`, published `version`, registry `source` = `registry+https://github.com/rust-lang/crates.io-index`, locked `checksum`, downloaded `crate` file identity matching that checksum |
| Experiment | `baseline_commit` equal to stock `source_commit`; explicit `identity_mode: stock_control` if its executable bytes equal stock |
| Latest peer | `resolved_upstream_commit` equal to its built `source_commit`, `upstream_resolution_receipt` file identity |
| Models | Exactly `qwen38`, `deepseek4`, `qwen36`, `gemma4` |
| Every model | `hf_repository`, 40-character `hf_revision`, `variant` = `vanilla`, `quantization`; file identities for `gguf`, `conversion_receipt`, `source_integrity_receipt`, `tokenizer`, `template`, `rendered_tokens`, `production_sampling`; `arms` object |
| Every model's arms | Exactly the three engine arm names, each with `model_sha256` equal to the shared GGUF digest, `matched_settings`, `resolved_production_sampling` and `capability_receipt` file identities, explicit `drafts` list of file identities (empty when no separate draft artifact) |
| Every model's latest peer binding | Additional `peer_best_settings` file identity, separate from matched-settings diagnostics |

The downloaded native archive must also contain a unique regular-file Cargo manifest with the declared package/version and VCS metadata matching the declared clean native source commit; metadata is read without extraction. Stock and experiment can pin different published native versions. Their common baseline is explicit; source ancestry and the exact build inputs must be established by review of build/dependency receipts, not inferred from matching text fields. Different draft artifacts are allowed, but each is hashed and capabilities/settings must justify its use. Models with different GGUF bytes belong in separately labeled native-format diagnostics, not this same-artifact manifest.

A successful result states `offline_file_identities_verified: true` and **always** `campaign_qualified: false`. This distinguishes file integrity from semantic proof. The validator does not authenticate HF ownership, infer conversion settings, parse arbitrary build/provenance receipts, establish Git ancestry, prove upstream recency from a self-declared commit, or execute the recorded version command. Independent review must inspect those hashed receipts. F2/Q2 must additionally bind the frozen manifest to live runtime attestations, exact inputs/settings, memory/thermal and coordination admission, real slot/cohort progress and task/tool outcomes. Q3/Q4 require paired independent four-model speed verdicts.

The existing `scripts/grammar_probe/runtime_identity.py` supplies the live runtime-attestation checks. This module adds the campaign-wide cross-arm/file bindings and does not replace that live check or existing thermal/process guards. Synthetic fixtures in `test_identity.py` exercise rejection paths; their passing result is not model or hardware evidence.

See [SETTINGS.md](SETTINGS.md) for source-bound client wire capture, effective sampling controls, repetition-history differences and the separation between production, matched-diagnostic and peer-best arms. `capture_client.py` provides a model-free localhost capture with an isolated OpenCode profile.

The four GGUF digests must be distinct. Each model's tokenizer, template and rendered-input receipt must have distinct digests, and the peer executable must differ from the hf2q executables. An explicit stock-control experiment is an identity diagnostic, not a candidate speed win.

`rendered_tokens` binds the same aggregate `hf2q.offline-rendered-inputs.v1` receipt for all four models. The validator joins its declared model, effective template and tokenizer hashes to the frozen files, checks each prompt/token sidecar hash, token count and context bound, and requires clean source provenance. DeepSeek must identify its native encoding; other families use GGUF metadata templates. The receipt records implementation, configuration and capture-binary hashes. Those provenance fields still require independent source/build review. Successful validation returns both the canonical manifest digest and checked file observations; the CLI also returns the exact raw manifest-file digest.

The ignored Rust offline capture test shares HTTP tokenization without adding BOS/EOS postprocessor tokens and selects the effective serving template. It accepts a restricted text/tool request subset and rejects unsupported controls and context overflow. It does not load model weights or prove API admission, tool execution or generation quality. Build it from a clean committed tree with `GIT_COMMIT_SHA` set to that commit; retain the exact capture binary and configuration. The checked-in canonical coding requests are synthetic renderer fixtures, not completed coding tasks.

Supporting `evidence_files` are rehashed directly, including help output, frozen build inputs and settings registries. Each engine must declare `runtime_dependencies` explicitly; an empty list requires independent build/linkage review establishing no separately distributed non-system runtime files. A build receipt listing dylib hashes does not substitute for this directly checked list. Platform frameworks remain bound through OS/build identity and explicit linkage review.

`comparators` contains exactly `historical`, `basert`, `kapitsa`, `mlx_release`, `mlx_main`, and `mlx_lm`. Every entry declares nonempty `identity`, `status`, `format_route`, `qualification_limit`, and a nonempty list of directly hashed `evidence_files`. These are explicit inventory dispositions, not inherited runtime capability. Settings contents and completeness still require independent source review. The receipt records the validator's own source SHA-256 so a historical result can be tied to the exact checks it ran.

Canonical render evidence must include `cold` and `tool_round_1` through `tool_round_6` for every family. Additional labeled cases are allowed. Each row's request-file digest must match a directly verified supporting evidence file; a token sidecar without its frozen input bytes is insufficient. The DeepSeek loader-source digest is required alongside the renderer/HTTP/capture source identities. This certifies file bindings only; real-client requests rejected by the schema remain an explicit separate capability failure.

The strict physical parser continues to reject negative residuals. The separate
`retryable_correlated_overcount` classifier recognizes only a fully corroborated
CSV/text negative N-page root whose magnitude exactly matches the category subtotal
above physical capacity. It returns no accounting values or admission credit; no
overcount magnitude becomes admissible. The original single-page classifier remains
available for compatibility with its narrower contract.
An operator supervisor may preserve that rejected observation and request a fresh
reading within its existing attempt/deadline limits. It must not retry a valid
low-memory or pressure reading, and an interrupted campaign remains incomplete.

## Existing finite peer selectors: canonical strict execution

`peer_selection.py` adapts an existing frozen Qwen selector, not a new search
policy. `prepare` binds its exact plan, prepared receipt, selector source and
per-family parent inputs into a fresh external namespace. It preserves the
registered screen order, cases, historical incumbent score, warmup plus three
timed positions, task-only retry limits and exact-winner-only fresh confirmation.
It refuses prior extension spend rather than restarting its allowance.

Original template, approval, executable and source hashes remain immutable.
Only the explicitly bound client toolchain/sandbox substitutions may replace
their original inputs. Execution exclusively claims the original registered
runtime's `RUN-CLAIM`, not just the new preparation directory, and persists each
immutable launched-attempt record before dispatch. A second output namespace
cannot reset screening, retry or confirmation spend. Preparation and reduction
never acquire that execution claim.

Only the original `rank`, nested `configuration` reducer and final selection
control flow are evaluated from the pinned selector. Old private controllers,
guards and harnesses remain historical evidence; they are never executed.
`run` calls canonical `q5_calibration.py` through
`quality_campaign.subprocess_runner`. The existing canonical sampler is reused
for the strict envelope, with normal label **and integer level 1**, exactly zero
positive swap growth, error-free observations and checks through proven cleanup.
The strict 360-second budget starts after the retained power-before gate and
before strict binding/baseline; it never resets at server readiness or client
launch. The independent 450-second owned outer budget includes power-before,
cleanup and power-after. The current canonical release-power helper must accept
both observations, with an unchanged allowed power mode. Expiry never bypasses
Native9 cleanup. Each attempt reacquires the existing shared hostq measurement
lease, with the original 65-second post-cleanup cooldown outside that lease.
Unproven cleanup/sampler shutdown or post-run source drift retains that lease.
Observer-helper lifetime uncertainty is retained as structured Native9 evidence
and makes cleanup unproven, including swallowed thermal-observation errors and
sampler-thread helpers. An ordinary policy rejection with proven helper cleanup
does not imply a leaked process.
The reported final thermal state is the owned power-after observation; replay
requires exact agreement and starts no extra helper after the proof is finalized.

Ordinary Q5 defaults remain critical-only pressure and the existing positive
swap tolerance. Cases opt into strict pressure with `policy.normal_pressure_only`
and zero swap with `policy.swap_growth_tolerance_bytes: 0`.
Q5's optional `--deadline-seconds` charges its own main entry, identities,
baseline and cleanup. The strict callback enforces the earlier encompassing
360-second deadline while Q5 performs those operations.

`reduce --configuration ID --attempts FILE` feeds already captured canonical
receipts through that original configuration reducer without launching anything.
The input is the complete ordered array of attempt records, including failures
and retries, from `campaign.json`'s `attempts` field. It requires outer Native9
ownership, raw strict samples, inner launch/readiness/approval evidence, actual
four-task oracles and trained unary/SSE exercise. A configuration score is **not**
a complete selection. Omitting `--configuration` replays the entire original
finite selection and exact-winner confirmation; missing, extra or out-of-order
attempts refuse a complete result. Every reduction output namespace must be new.
Passing attempts require actual inner server/client launches and raw task/timing
audits. Replay joins each ordinal to the original claim and immutable launched
ledger; dropping or relabeling a failed retry cannot produce a complete result.
Every raw sample and final observation records `monitor_ready_ns`, the predictor
value used for that feed under the readiness/feed lock. Replay uses that captured
boundary, not the earlier timestamp recorded before readiness checks finished.

Preparation/reduction cannot establish operating readiness, Q4 acceptance or
release qualification. The parent owns admission, host serialization, the actual
previous owned cleanup handoff, and a fresh negative control on the final exact
source closure. An old control's latency is never transplanted across closures.

## Owned tool observation

The coding client's `qwen38_n1_process.py` requests tool RSS observations every
20 ms and rejects a gap above 250 ms or owned RSS above 512 MiB. On Darwin it
enumerates PIDs through `libproc` and reads each accessible process's RSS,
parent/group and microsecond kernel start identity in one atomic task/BSD query.
This avoids a new global `ps` process on every poll. Protected foreign discovery
is retained with explicit unknown RSS/identity; an owned unknown cannot become
zero usage, absence or successful cleanup. Other platforms keep their existing
snapshot path. Tool deadlines and file/output quotas are unchanged.

Sandbox capability proofs bind the exact helper source and host/compiler/SDK
identities. Refresh the actual confinement proof and derived approvals after a
helper or OS binary changes; do not patch an old proof's hashes. Before loading
weights, freeze and verify those host inputs as well as the case and executable.
A case dry run checks paths and expansion, not current confinement capability.

## DeepSeek V4.1 Flash-1214: four-agent DSpark comparison (ADR-066 D4)

Use `q5_cases/deepseek41.json` with the **C9a publication descriptor**, not a
single GGUF, a relocated hard link or the 0731 case. The supervisor hashes
three JSON seals and binds the ordered shards and companions to the C9a
audit and file identities. It does not rescan the weight payloads. A change
in the publication invalidates admission and the frozen comparison.

From `scripts/four_agent`, use a fresh private directory `$E` outside Git.
Use a clean checkout and one locked release binary. Before loading a model:

1. `python3 -B q5_sandbox_proof.py --cargo "$CARGO" --output "$E/sandbox"`
   measures the installed macOS coding sandbox. Use the real toolchain
   binary, not the rustup proxy. Review the proof and the resource plan for
   both arms. The coordinator supplies `$CHECKLIST` per
   `deepseek41_approval.py --help`; a proof is not permission to operate.
2. `python3 -B deepseek41_approval.py prepare --authorization "$CHECKLIST" --sandbox-proof "$E/sandbox/proof.json" --template "$E/approval.json"`.
   Use `check` instead of `prepare` to revalidate an existing template.
3. Record a fresh Q5 negative control and `adr065_campaign.py build-receipt`
   for this exact build. Then freeze the local campaign:

```bash
python3 -B deepseek41_campaign.py --authorization "$CHECKLIST" \
  --sandbox-proof "$E/sandbox/proof.json" --template "$E/approval.json" \
  --negative-control "$E/negative/receipt.json" --build-receipt "$E/build.json" \
  --model "$MODEL" --output "$E/frozen"
```

Use `adr065_campaign.py --campaign-file "$E/frozen/campaign.json"` for each
stage. Run `baseline --family deepseek41` first, freeze its `ceilings` before
any candidate, then `ab --family deepseek41 --b-case "$E/frozen/dspark.json" --n1-engages`
with the identical `--binary` and `--commit`. Supply `--qe-identity` and a
fresh `--output` per run; first inspect `--dry-run` and `launch_problems`.
The six paired blocks alternate AB and BA after discarded warmups. Only
`HF2Q_DEEPSEEK41_SPECULATION` changes, from `off` to `dspark`. Analyze with
those frozen ceilings and independently review task quality. This measures
four concurrent agents, not a solo, mixed-phase, or long-context result.
Flash-1214 streams the final summary as well as odd-numbered tool turns:
a complete tool-call frame alone provides no adjacent semantic gap. The
ordinary streamed co-progress check still applies. The driver checks the
DSpark proposal counters against the multiset of per-request prompt and
completion token counts and retains the server log hash. Equal-length
requests cannot be attributed individually by those counters.

## Q5 per-family calibration (ADR-063 Q5)

`q5_calibration.py` runs one supervised four-agent workload per family and writes a receipt. It follows the measured-admission Q5 text: the host must be running only this workload. The receipt records the host baseline, the host-level and process peaks, the deltas, the effective Free+cached floor with its inputs, and the cleanup. Live stops end the run before memory runs out. The supervisor never retries, never picks a favorable sample and makes no speed claim. Every receipt says `independent_review_required: true`.

Every family run has a `run_kind`:
- **`calibration`** (no `--admission-receipt`). It establishes the family's calibrated peak. Its growth cap is the host-level floor.
- **`admitted`** (`--admission-receipt <CalibrationPass receipt>`). It runs only if the current baseline covers the calibrated charge, and it carries the calibrated footprint cap. A pass is `AdmittedRunPass`.

| File | Role |
| --- | --- |
| `q5_calibration.py` | CLI: dry run, preflight, admission, launch, readiness, client, stops, cleanup, receipt |
| `q5_admission.py` | Pure admission charge, mandatory growth cap and floor seeding |
| `q5_artifacts.py` | Model/projector identity from conversion receipts; text-only locator; input hashes |
| `q5_case.py` | Case-file schema `hf2q.q5.calibration-case.v1`, placeholders, argv rules |
| `q5_policy.py` | Pure stop rules, dynamic Free+cached floor, sample aggregation, verdicts |
| `q5_preflight.py` | Detects competing runtimes; checks the port |
| `q5_host.py` | Host observations and kernel-lifetime-owned command helpers |
| `q5_runtime.py` | Native9 launch registration, physical-footprint ledger, 500 ms sampler, stop latch and owned cleanup |
| `q5_negative_control.py` | Bounded synthetic memory-growth child |
| `q5_cases/{qwen38,qwen36,gemma4,deepseek4}.json` | Example family cases |
| `q5_cases/cancel-{deepseek4,qwen38}.json` | S3 cancel smoke: the family server with the joint-turn trace, client `cancel_smoke.py` (see "S3 cancel smoke") |

### What one run does

1. **Preflight.** It reads a native process table and refuses to start if any other runtime is running.
   - It looks only at each process's executable, or at the program an interpreter or `env` runs. It never searches the rest of the command line, so an agent such as omp whose prompt mentions "hf2q" does not count.
   - Matched as runtimes:
     - `hf2q` and `hf2q-*` (including Cargo test binaries).
     - The peer engine's `llama-*` tools, `ollama` and `lms`.
     - Python-hosted peers: `python -m mlx_lm.server` or `python -m mlx_lm server`, `mlx_lm.*` and `mlx_vlm.*` console scripts, `vllm`, `sglang`.
     - A running `serve_*_opencode.sh` launcher.
   - `cargo` and `rustc` count as competing builds.
   - The supervisor's own process and its ancestors are ignored.
   - The port must have no `lsof` listener, and a connection to it must be refused.
2. **Baseline.** It takes six samples, 500 ms apart. Every sample must be observed, pressure must not be critical, and Free+cached must stay above 2 GiB. An admitted run is also refused unless the baseline Free+cached is at least the calibrated charge plus the run's initial effective floor (see below). It also records:
   - `vm_stat`: free, speculative, file-backed, anonymous, compressor and wired pages.
   - `vm.swapusage`.
   - `kern.memorystatus_vm_pressure_level` and `kern.memorystatus_level`.
   - `hw.memsize` and the thermal state.
3. **Launch.** It starts the case's `serve.argv` without a shell, behind an exec gate in a new session. The gate opens only after native root registration. The child's environment is `PATH HOME USER LOGNAME TMPDIR LANG LC_ALL LC_CTYPE SHELL TERM` plus the case's explicit `env`; nothing else passes through. A case with `artifact.text_only_locator: true` serves a hard link of the model from a private `{OUT}/text-model/` directory, which is removed after cleanup (see the case-file notes).
4. **Readiness.** It polls the readiness URL, saves the `record` documents and checks each `checks` entry with strict JSON equality. A mismatch, for example a context length other than 262144, stops the run before the client starts.
5. **Client.** It renders the client approval from the template and runs `client.argv` in its own session.
6. **Sampling.** A separate thread samples every 500 ms. Each sample has host memory plus the native phys_footprint of the registered server root and its kernel-lifetime descendants, including descendants that escaped into another process group. Only a complete, freshly reobserved cohort contributes an aggregate. Samples are written to `samples.jsonl`.
7. **Live stops.** Checked on every sample, in this priority:
   - `pressure_critical`: `kern.memorystatus_vm_pressure_level >= 4`. Warning pressure (level 2) is counted in `pressure_counts` but does not stop the run. On 2026-10-30, warning appeared within 17 s while the 107 GB DeepSeek-V4 artifact faulted in, and 6.6 GB was still reclaimable.
   - `swap_growth`: swap used is more than baseline + 512 MiB.
   - `free_cached_floor`: free + speculative + file-backed pages are below the run's *effective floor* (at least 2 GiB; see "Effective Free+cached floor" below).
   - `footprint_cap`: the server group's phys_footprint is above the run's growth cap. Every run has one (see "Growth cap" below).
   - `sampler_blind`: 3 consecutive blind samples.
   The deciding thread immediately sends kernel-qualified SIGTERM to owned server and client identities. The receipt records the sample→signal→exit latency.
8. **Cleanup.** Every run ends the same way, whether it completed or stopped:
   - Kernel-qualified SIGTERM to owned identities, a 10 s window, then SIGKILL within the following 5 s window.
   - Native parent-lifetime lineage follows descendants across process-group changes. Numeric PIDs and process groups never authorize a signal; mixed groups refuse cleanup proof.
   - The run verifies that owned identities are gone, direct children have been reaped and the port has no listener.
   - It takes one more host sample to record memory recovery.

Host-observation commands also run behind registration gates and retain native
descendant ownership through timeout and cleanup. An unknown observation or
unproven cleanup fails closed; it cannot become a successful calibration.

**Footprint source.**
- Darwin `proc_pid_rusage` (`RUSAGE_INFO_V0.phys_footprint`) supplies each member's measured physical footprint.
- Identity and complete-cohort checks bracket aggregation. A missing member measurement or incoherent cohort invalidates the aggregate; RSS is never a fallback for admission.

**Source-bound admission.** `q5_calibration.source_bindings()` binds the canonical
supervisor closure; `supervisor_sources()` exposes its logical-name receipt map.
C2, quality and speed campaigns validate that same population and Native9
ownership evidence through the shared `quality_campaign.subprocess_runner`.
Historical or foreign-source receipts are not grandfathered into current
admission. This integration is not model, C2 or release qualification.

**Verdicts.**

| Verdict | Meaning | Exit |
| --- | --- | --- |
| `CalibrationPass` | Calibration run. Client succeeded. Pressure was never critical (warning is allowed and recorded), swap growth stayed below 512 MiB, the minimum Free+cached stayed at or above the run's final effective floor, the floor used a measured stop latency, no sample was blind, and cleanup was proven. | 0 |
| `AdmittedRunPass` | The same conditions, for an admitted run. | 0 |
| `Stopped` | A live stop or a supervisor stop ended the run. The stop wins over every other outcome. Supervisor stops: `server_exited`, `readiness_timeout`, `readiness_mismatch`, `client_timeout`, `interrupted`. A stop is a preserved failed case, not a retry trigger. | 1 |
| `ClientFailed` | The client exited nonzero, or `summary.status` is not `success_status`. | 1 |
| `CalibrationFailed` | The client completed, but a pass condition failed. | 1 |
| `PreflightRefused` | Nothing was launched. | 2 |
| `SupervisorError` | The supervisor itself failed. | 1 |

A violation that first appears during the unload after a completed run does not turn the run into `Stopped`. It is recorded as `post_completion_violation`, and it still fails the pass conditions.

### Admission, growth cap and effective floor

**Calibrated host peak.** phys_footprint leaves out file-backed weights. A DeepSeek-V4 receipt shows a 5.3 GiB footprint against a roughly 102 GiB Free+cached drop. So every receipt records `host_peak`:
- `peak_host_used_bytes` = physical − the run's minimum Free+cached.
- `baseline_host_used_bytes` = physical − baseline Free+cached.
- The process `peak_footprint_bytes`.

**Admission** (`--admission-receipt`). The receipt must be a `CalibrationPass` from a calibration run (an admitted-run receipt is refused). It must match this run's family, workload `id`, slots and context, binary sha256, artifact identity (sha256, otherwise size + mtime) and physical memory. Any mismatch means "recalibrate" and refuses the run.
- The charge is `peak_host_used_bytes − baseline_host_used_bytes` from that receipt, which equals its baseline Free+cached minus its minimum Free+cached. Receipts written before this field existed still yield it.
- The run is refused (`PreflightRefused`) unless the current baseline Free+cached ≥ charge + the run's initial effective floor. That floor is computed from the calibration's measured drop rate (below). Receipts that predate the rate record seed nothing, so their initial floor is 2 GiB.
- `receipt.admission` records the charge, the decision and the admission receipt's path and sha256.

**Growth cap.** Every run carries one, recorded as `growth_cap`:
- **Admitted run:** a footprint cap of the calibrated `peak_footprint_bytes × 1.25`. It bounds anonymous growth (caches, scratch, projector) with 25% headroom for run-to-run variation. File-backed weights stay covered by the floor, swap and critical-pressure stops.
- **Calibration run:** the host-level cap. Host used may not exceed physical − the effective floor. This is exactly the `free_cached_floor` stop, and the receipt says so (`growth_cap.bytes` is shown at the 2 GiB minimum).
- **Negative control:** its own footprint cap.

Cases cannot set a footprint cap.

**Effective Free+cached floor** (`receipt.effective_floor`, every run; also `samples.effective_floor`):

```
effective_floor = max(2 GiB, max_post_readiness_drop_rate × (interval + stop latency))
```

- The rate is a running maximum. Each pair of consecutive observed samples whose earlier sample started at or after readiness contributes its Free+cached drop divided by the gap between them. The live stop compares every sample against the current floor, and a sample's own drop raises the floor before that comparison.
- An admitted run starts with its admission receipt's measured rate (`floor_inputs.seed_rate_bytes_per_s`). A calibration run starts from 0, so its floor is 2 GiB until a rate is measured.
- The latency is the `sample_to_exit_ns` of the `--negative-control-receipt`. That argument is required for every family run; the accepted control measured 146 ms. A run that stops also records its own `stop_latency`.
- A pass requires the minimum Free+cached to be at least the final effective floor, and the latency to be measured.
- Replayed on the 2026-10-30 calibrations:
  - DeepSeek-V4: floor 2.00 GiB, minimum 4.09 GiB.
  - Qwen3.8: floor 13.23 GiB (20.5 GiB/s first-request allocation right after readiness), minimum 51.30 GiB.
  - Gemma4: floor 5.33 GiB, minimum 65.87 GiB.
  - All three still pass.
- `max_load_phase_drop_bytes_per_sample` records drops before readiness separately. For example, DeepSeek-V4 page-cached weights becoming wired drop Free+cached by up to about 80 GiB in one sample. No floor can catch that. Load-phase residency is bounded by the artifact's fixed size, which the admission charge already includes.

### Case files and variables

Placeholders are written `{NAME}` and are filled from three sources:
- **Built-ins:** `REPO`, `OUT`, `PYTHON`, `PYTHON_SHA256`, `RUN_ID`, `NONCE32`. `RUN_ID` is derived from the output directory name and matches the client's `[A-Za-z0-9_-]{16,64}` rule. `SERVED_MODEL` is derived: the artifact path, or its hard link in `{OUT}/text-model/` when `artifact.text_only_locator` is true.
- **The case's `variables`.** A `null` value means the variable is required.
- **`HF2Q_Q5_<NAME>` environment overrides.** An override must name a declared variable.

`SERVER_PID`, `CLIENT_APPROVAL` and `CLIENT_APPROVAL_SHA256` exist only after launch and are allowed only in `client`. More rules:
- `argv[0]` must be absolute.
- `env(1)` and shell `-c` strings are refused. A shell is accepted only when its first argument is an absolute script path; the family launchers are run as `/bin/bash <repo>/scripts/serve_<family>_opencode.sh`.
- `client.approval.set` overwrites keys of the operator's approval template after launch. A value that is exactly one placeholder keeps its type, so `server_pid` stays an integer. `{"sha256_of": [paths]}` becomes a `{basename: sha256}` map.

The supervisor receipt records `run_identity` (`run_id`, `nonce32`) even when
readiness fails before client approval exists. Together with the pinned case,
interpreter and environment, it permits exact `plan_sha256` replay without
fabricating an approval packet. This identity is not proof of client execution
or a passing run; stop, sampling and cleanup evidence still require validation.

The example cases follow the existing runners:
- They use the canonical launchers with explicit text-only, four-slot settings.
- They use the checked-in four-agent client `qwen_n4_live_smoke.py`, with `--family qwen`, `gemma4` or `deepseek4`.
- Ports are 18238 (Qwen3.8), 18236 (Qwen3.6), 18244 (Gemma4) and 18240 (DeepSeek-V4).
- **Text-only Qwen3.8 and Gemma4.** No launcher variable disables the projector:
  - `QWEN38_VISION=off`, `VISION_MODE=off` and a nonexistent Gemma `MMPROJ` only omit `--mmproj`.
  - `hf2q serve` then loads a sibling `mmproj*`/`*-mmproj*.gguf` automatically (`src/serve/mod.rs`, automatic local-path projector resolution). Both 2026-10-30 calibrations loaded one (884.6 MiB and 1.1 GiB).
  - These cases therefore set `artifact.text_only_locator: true` and `MODEL={SERVED_MODEL}`. They also add a readiness check that `/hf2q/v1/runtime` `measurement_snapshot.active_controls.vision_projector` is `false`, which Qwen3.6 has as well.
  - The hard link needs the receipt directory on the model's volume. It is the same inode, which is verified.
- **DeepSeek-V4** passes `--ctx 262144` and an 8 GiB shared KV budget. The Qwen and Gemma cases use a 48 GiB shared KV budget.
  - `q5_cases/deepseek4.json` is the case of record for the 2026-10-30 calibration, with the same workload id, argv and env.
  - The one change: the blanket `HF2Q_DEEPSEEK_UNSAFE_MEMORY_OVERRIDE=1` is replaced by the scoped `MAX_COMPRESSOR_USED_GIB=16`. The host's idle compressor holds 9.3–10.0 GiB, above the launcher's 8 GiB default; the launcher's swap and other-process refusals stay active. The justification is in the case notes.
  - It covers the canonical C262144 coding workload only.

Default `HF2Q_BIN` and `MODEL` values are repo-relative placeholders; override them with absolute paths. Required inputs:
- `CARGO`, `TOOLCHAIN`, `SANDBOX_PROOF`, `SANDBOX_PROOF_SHA256`: the client sandbox inputs used by the existing runners.
- `CLIENT_APPROVAL_TEMPLATE`: the family's previous `client-approval.json`, with the same schema, profile, family, `family_controls` and `agent_template`.

The supervisor fills in `server_pid`, `base_url`, `model`, `run_id`, `barrier_token`, `python_sha256` and the fourteen client `sources` digests of the current checkout.

### Peer arm cases (Q3/Q4)

`q5_cases/peer-deepseek4.json`, `peer-gemma4.json`, `peer-qwen38.json` and `peer-qwen36.json` launch the peer server directly as the four-slot benchmark arm. They use the same GGUF and model id as the hf2q case, and run the client with `--engine-kind peer`. `peer-qwen36.json` reproduces the e86 Qwen3.6 peer run's argv exactly, except for the port.
- The server argv is the Qwen3.6 peer run's argv (`peer-qwen36-e86-none-normal-n4-20261027T185853Z/server-launch-command.json`): 4 slots, 262144 tokens per slot, flash attention on, f16 K/V, no context shift, greedy sampling, no speculation, and the reviewed family template.
- `PEER_BIN` defaults to the e86f5fd1 build. Readiness requires `/props` `build_info == PEER_BUILD_INFO`.
- `family_peer.py` holds the DeepSeek-V4 and Gemma 4 adapters. It translates the canonical request into native peer fields and refuses every other field. It also checks `/props` template sha256, sampling and text-only settings. `test_q5_calibration.py` ties each case's flags to the adapter's `CONTROLS`.
- Gemma peer readiness derives the expected template from the GGUF named by the
  supervisor-bound `--model` launch. Fine-tunes such as the production Ara model
  need not share the stock model's template hash. `/props` must still match that
  exact model's native template after the peer lexer's newline normalization;
  a different model's template, a missing bound target, or a non-Gemma GGUF is
  refused. The readiness receipt records the actual embedded-template SHA-256.
  Gemma requires the existing frozen `peer_reference` and Q5-issued
  `peer_supervised_launch`; the unbound historical Gemma readiness path is no
  longer sufficient to claim a matched template.
- **DeepSeek-V4 omits `--kv-unified`.** The peer's DSV4 cache always keeps one stream per sequence. Unified mode would size each stream to the whole 1048576-token pool, about 4× the KV memory (see the case notes).
- `CLIENT_APPROVAL_TEMPLATE` must carry `engine_kind: "peer"`. For DeepSeek-V4 and Gemma 4 it must also carry `family_controls` equal to `family_peer.CONTROLS[family]` and the peer preflight keys from `family_peer.preflight`.
- Run each peer case as its own calibration (no `--admission-receipt`), because the binary differs from the hf2q calibration.

```sh
HF2Q_Q5_MODEL=/abs/DeepSeek-V4-Flash-0731-hf2q-deepseek4-agentic-q2.gguf \
HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/peer-deepseek4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/peer-deepseek4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-peer-deepseek4-$(date -u +%Y%m%dT%H%M%SZ)"
```

`q5_cases/peer-deepseek4-ds4file.json` (ADR-063 Q4-DS4, #661) is the DeepSeek-V4 peer arm on ds4's Flash 0731 file (`DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf`, sha256 `ca22ae2f…`) instead of the hf2q artifact, which runs the peer out of device memory. Everything else equals `peer-deepseek4.json`, including the reviewed hf2q template (the file's embedded template has no `reasoning_effort` tiers and the client refuses it), except the port (18242) and three variables for the best-valid-configuration sweep: `LOAD_MODE` (`auto`, i.e. mmap, or `none`), `UBATCH` (512, 1024, 2048) and `PEER_LOG_VERBOSITY` (4, which adds load-time buffer sizes and per-task prompt-cache/checkpoint lines; never per token). Override them with `HF2Q_Q5_<NAME>`. The defaults are Q4-DS4's provisional best valid configuration, `none`/1024; Q4-DS4-RACE finalizes them after its re-sweep (none/1024, auto/1024, none/512; `docs/research/adr066-iq2xxs-subset-design.md` §7.1). The file is a benchmark comparison artifact, not an hf2q conversion; any comparison against hf2q on its own artifact discloses the artifact difference.

`q5_cases/deepseek4-ds4file.json` (ADR-063 Q4-DS4-RACE, #667) is `deepseek4.json` with the hf2q arm on that same file (`MODEL`, `MODEL_SHA256` `ca22ae2f…61c0`, `MODEL_ID` `DeepSeek V4 Flash`, its own workload id); its admission is a fresh calibration, not the 2026-10-30 receipt. No sidecar receipt accompanies the model file: the case `MODEL_SHA256` is verified by the §6.1 T2 digest. `ds4_file_digest.py FILE --output OUT.json [--expect-sha256 HEX]` (stdlib only) parses the GGUF header and streams the file once in 64 MiB chunks, writing the full-file sha256 and, per tensor, its GGML type, absolute offset, block-geometry byte size and sha256 (`hf2q.adr066.gguf-file-digest.v1`); hf2q's loader parity test compares the bytes it exposes against it. The Q4-DS4-RACE campaigns (a no-stock-arm campaign bound to a stock record, and the same-file ds4 comparison) are in `docs/research/adr063-q3-campaign.md` "No-stock-arm campaigns".

### Gemma 4 peer configuration search and stage profile (ADR-063 Q4-GEMMA)

The method, arm set and commands are in `docs/research/adr063-q4-gemma-profile-method.md`.
- `gemma_peer_spec_arms.py BASE OUT [--drafters drafters.json]` writes one case per speculation type the pinned peer can run on Gemma 4 26B-A4B. Each is `peer-gemma4.json` with only `--spec-type none` replaced. Draft arms bind `DRAFT_MODEL`/`DRAFT_SHA256`, and the runner re-hashes the drafter before launch.
- `gemma_stage_profile.py` reads settled run directories only.
  - `profile` and `compare ROOT --arm NAME=GLOB --base NAME=GLOB` give per-turn and per-run prefill, decode, residual, client and tail times, from the engines' own per-request timing and the client's monotonic clock. `compare` adds deltas with block-paired bootstrap CIs, a warm-prefill cost fit and SSE-gap attribution.
  - `mst` aligns a Metal System Trace export to the request spans.
  - `catsplit` parses hf2q's `[CATSPLIT]` / `[PREFILL_CATSPLIT_JSON]` worker-exit dumps.
- `gemma_mst_capture.py --output DIR -- <q5 command>` runs one calibration under an all-process Metal System Trace. It keeps only credential-scanned GPU-schema XML exports.

### Native-engine registry

`native_peers.py` maps each native-engine kind (`coding_family.NATIVE_KINDS`: `ds4`, `tensorfold`, `omlx`) to its arm module `native_peer_<kind>.py`; no consumer branches on a kind's name. `native_peers.INTERFACE` lists what an arm declares: family and slot scope (`FAMILIES`, the harness families its client runs use, and `Q3_FAMILIES`, its case families; an arm may serve several), request translation and its inverse (`request_controls`, `canonical`), closed reply envelopes (`check_unary`, `check_frame`, `usage`), `readiness`, the optional coordinator `closing` hook (run once every agent finished, outside the makespan), `campaign_identity`, `launch_problems` (which also takes the q5 case), the campaign-mode hook `mode_problems(case, evidence, comparison)`, `label`/`q3_role`, F2 `BASELINES` and the `SAME_FILE_BASELINES` among them (native comparisons on the hf2q artifact itself), the post-run `AUDIT` module, `PROCESSES` for the competing-runtime inventories (`q5_preflight.py`, `q2_capture_preflight.py`), the verdict reasons `SAME_GGUF_UNAVAILABLE`/`NATIVE_COMPARISON` (`None` where the arm cannot run that way) and the Q3 `PEER_CASE_REFUSAL` text. A native case declares its artifact relation in its approval `native_<kind>` block (`artifact_relation`: `different`, the default, or `same_as_hf2q`; `native_peers.artifact_relation`). `quality_campaign.py` accepts `--reference-kind <kind>-native`. A native client run freezes the fourteen client sources plus the arm's `CLIENT_MODULES` (the registry, the arm's client modules and its test); hf2q and same-GGUF peer runs never import the registry.

### Native ds4 arm (DeepSeek-V4, operator decision 2026-10-31)

`q5_cases/native-ds4-deepseek4.json` launches antirez ds4 (`/opt/ds4` at `c97964b8`) as a separately labeled native-engine arm: `ds4 c97964b (native Flash-0731 q2 artifact)`. ds4 serves its own `ds4f-q2` Flash 0731 GGUF (`download_model.sh:16`, about 81 GiB), not the hf2q GGUF; it rejects the hf2q artifact's Q3_K routed experts (`ds4.c:4994`). It is therefore never the same-GGUF peer, and its comparison is task makespan only. The client runs with `--engine-kind ds4` and `native_peer_ds4.py` is the adapter.
- **Request.** The canonical DeepSeek-V4 request becomes `think: true`, `reasoning_effort: "max"`, `temperature: 0`, `top_p: 1.0`, `min_p: 0.0`, `top_k: 0` and `max_completion_tokens: 8192`. Sampling is sent explicitly, because ds4 defaults to temperature 1 and min_p 0.05, and explicit values win with thinking on (`ds4_server.c:13966-13975`; temperature 0 is argmax, `ds4.c:45544`). ds4 has no repetition penalty, which matches hf2q's DeepSeek 1.0. `logprobs` and `parallel_tool_calls` are not ds4 fields (ds4 skips unknown keys), so they are not sent. The reply parser enforces one tool call per response. Every other field refuses.
- **Think Max control.** ds4 renders Think Max only when `--ctx` ≥ 393216; below that it silently uses normal thinking (`ds4.c:424-427, 61096-61100`). `--ctx` is per session. `NATIVE_DS4_CTX` therefore defaults to `393216`, and the adapter refuses lower values. The workload is still 262144 per slot: a turn whose prompt plus 8192 exceeds 262144 refuses on its usage. Four 393216-token sessions cost more KV than 262144 would. The startup line `4 resident sessions request at least X GiB … or Y GiB when the model shares one prefill workspace` is parsed into the client summary (`native_readiness.startup`).
- **Prompt.** ds4 renders DSML and thinking in C, and its prompt differs from the hf2q 0731 template in two ways:
  - it renders the tool schemas before the client system text (`ds4_server.c:3114-3133`), while the template appends them after it (`deepseek-v4-flash-0731.jinja:42-46, 54-60`);
  - its Think Max prefix is the template's `high` text; the template's `max` text has no ds4 counterpart.
  The weaker `high` wording likely shortens ds4's reasoning, which favours ds4 on makespan. Template parity is `Unavailable`.
- **Response.** Unary and SSE envelopes are closed sets: `reasoning_content`, tool-call deltas, `: prefill` keepalives, and finish `stop`/`tool_calls`/`length`. `error` and any unknown field refuse. Usage always carries `prompt_tokens_details.cached_tokens` and the ds4 extension `cache_write_tokens`, recorded as `cache_observation.status: Observed`.
- **Identity and readiness.** q5 readiness is `GET /v1/models` (`object == "list"`); ds4 binds its listener only after the model and all four sessions exist. The client then checks:
  - the `ds4-server` sha256 against `DS4_BIN_SHA256`;
  - the sha256 of all 26 runtime Metal kernel sources (`--chdir {DS4_DIR}`; ds4 reads `metal/*.metal` at startup) against the c97964b pins;
  - the artifact file name, with `MODEL_SHA256` operator-provided and not hashed inline;
  - `/v1/models`: V4 Flash shape, context, `max_completion_tokens` 8192 (`--tokens 8192`);
  - the startup log in `{OUT}/server.stderr`: context, backend `metal`, 4 resident sessions, trace path, listener; and no MTP or disabled DSML replay lines.
- **Trace proof.** `--trace {OUT}/ds4-trace.txt` records each request's raw HTTP body, think mode, sampling, `max_tokens`, token counts and rendered prompt. `native_peer_ds4_audit.py` (called by `q2_run_audit`) refuses a Pass unless:
  - the sha256 multiset of the traced bodies equals the client receipts' `request_sha256`;
  - every request ran `think_mode: max`, greedy sampling and `max_tokens: 8192`, with a rendered prompt starting with BOS plus the ds4 Think Max prefix;
  - each request's `effective_prompt_tokens`/`cached_tokens` equal its replayed usage.
  Trace writes are unbuffered per token piece, a small overhead on this arm.
- **Server-side tool-call recovery.** ds4 can repair an unterminated tool call, or append a model-visible tool error and decode again inside the same request, so the client sees only the second attempt (`ds4_server.c:12627-12639, 14313-14385, 14448-14520`; the hidden tokens count in `completion_tokens`, 14562). The audit counts these trace events per run (`native_trace.recovery_events`). The trace carries no request id, so the count cannot be attributed to a request. The run stays valid, but any non-zero count withholds the Q3 makespan statement.
- **Launch parity.** `--batched-session 4`; no `--mtp`/`--dspark`; no `--kv-disk-dir`, so the disk KV cache is off, like hf2q's DeepSeek `disk_persistence=false` (the `--kv-cache-*` knobs only tune that cache); `--power 100`; `--metal`.
- **Inputs.** `DS4_BIN_SHA256` (the root's c97964b build) and `MODEL_SHA256` are required. `download_model.sh` pins no checksum for this file. `CLIENT_APPROVAL_TEMPLATE` must carry `engine_kind: "ds4"`, `family_controls` equal to `native_peer_ds4.CONTROLS` (`native_ctx_per_session` equal to `NATIVE_DS4_CTX`) and the preflight keys from `native_peer_ds4.preflight`. The supervisor adds `native_ds4` (binary, digests, commit, context, port, log and trace paths) and the seventeen client `sources` digests (the fourteen plus `native_peers.py`, `native_peer_ds4.py` and its test).
- **Q3/Q1.** In `q3_campaign.py` the different-artifact case is a `--peer-case` together with the same-GGUF `--peer-unavailable-evidence`. The plan labels the arm, and the same-model rule exempts it. Launch refuses a native artifact whose file name is not the ds4f-q2 file, or whose sha256 equals the hf2q artifact's.
  - The family verdict stays `Unavailable` (no same-GGUF peer).
  - `verdict.json` `native_peer` reports "finishes the same coding task X% sooner", with token volumes, output tokens/s, the TTFT ratio and per-run recovery counts. The statement is withheld when ds4 is unavailable, when either arm failed, or when any ds4 run shows tool-call recovery.
  - F2 rows use baseline `ds4_native`. They never count as wins: the scoreboard renders them in their own "Native-engine comparisons" section, with the statement and the companion figures. A campaign with a native peer arm emits only these native rows (plus control failure rows), never an experiment-vs-stock row: that effect is of record only in the same-GGUF campaign.
  - **Same file (ADR-063 Q4-DS4-RACE decision D2).** `q5_cases/native-ds4-deepseek4-samefile.json` serves the ds4 file the hf2q arm of `deepseek4-ds4file.json` loads, and declares `artifact_relation: same_as_hf2q` in its approval `native_ds4` block (closed, bound by the case sha256 and the ds4 campaign identity, never a case variable). It runs only with `--native-comparison` (`--peer-unavailable-evidence` refuses, and the different-artifact case refuses `--native-comparison`). Launch needs the native and the hf2q artifact sha256 both present and equal; the file-name check stays. The arm is `ds4 c97964b (same ds4 file)` with F2 baseline `ds4_samefile`; the statement and notes say "same file", task makespan only, never a win, and the scoreboard renders these rows in their own "Native-engine comparisons (same file as the hf2q arm, task makespan only)" section. TensorFold and oMLX cases refuse `same_as_hf2q`.
  - In `quality_campaign.py` it is `--reference-kind ds4-native`.
  - Ambient `HF2Q_Q5_MODEL`/`MODEL_SHA256`/`CLIENT_APPROVAL_TEMPLATE` would also reach this case, so pass its values with `--peer-var`/`--reference-var`.
  - ds4 cohorts are not Q2-certified: `q2_certify.py` refuses every native engine kind and `peer` (only hf2q writes the server phase trace). Q3/Q1 audit them with `q2_run_audit.py`.

```sh
HF2Q_Q5_DS4_BIN_SHA256=<sha256 of /opt/ds4/ds4-server> HF2Q_Q5_MODEL_SHA256=<sha256 of the 0731 q2 GGUF> \
HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/native-ds4-deepseek4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/native-ds4-deepseek4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-native-ds4-deepseek4-$(date -u +%Y%m%dT%H%M%SZ)"
```

### Native TensorFold arm (Qwen3.8, operator decision 2026-10-31)

Two cases launch TensorFold (`/opt/TensorFold` at `1157ea5b`, version 1.2.0) on its own MLX 4-bit checkpoint `TensorFold/Qwen3.8-27B-MLX-4bit@22d8d538` as separately labeled native-engine arms. They are never the same-GGUF peer, and they compare by task makespan only. The client runs with `--engine-kind tensorfold`; `native_peer_tensorfold.py` translates requests and checks replies, and `native_peer_tensorfold_ready.py` checks identity and readiness. Source citations are in both module docstrings and the case notes.

| Case | Label | F2 baseline | ADR-063 D2 arm | Port |
|---|---|---|---|---|
| `q5_cases/native-tensorfold-qwen38.json` | `TensorFold 1157ea5 (native Qwen3.8-27B MLX 4-bit, no drafter)` | `tensorfold_native` | T0 | 18252 |
| `q5_cases/native-tensorfold-qwen38-dflash2.json` | `TensorFold 1157ea5 + DFlash2 (native Qwen3.8-27B MLX 4-bit)` | `tensorfold_dflash2_native` | T2 | 18253 |

- **Launch.** `{TF_BIN} serve {TARGET_DIR} --name qwen3.8-27b --host 127.0.0.1 --port {PORT} --context 262144 --parallel 4 --temperature 0 --max-tokens 8192 --keep-warm 900 --no-update-check`. The DFlash2 case appends `--drafter {DRAFTER_DIR} --drafter-bits 4` and nothing else. The no-drafter case omits `--drafter`; Qwen3.8-27B then "decodes plain" (`README.md:294`). The serve environment is `HF_HUB_OFFLINE=1`, `TENSORFOLD_NO_UPDATE_CHECK=1` and `TENSORFOLD_NO_LIVE=1` (TensorFold's own benchmark child environment, `server/benchmark_server.zig:50-56`), plus `TF_CHECKPOINT_REVISION={TARGET_REVISION}`. Snapshot directories are served directly, so no hub lookup or network access happens.
- **Request.** The canonical Qwen3.8 request (`build_request`) becomes: `temperature: 0`, `top_p: 1.0`, `top_k: 0`, `min_p: 0.0`, `reasoning_effort: "xhigh"`, `chat_template_kwargs: {"enable_thinking": true}`, and `thinking_budget` 2048 on a fresh user turn or 512 on a tool-result continuation (hf2q's Qwen ceilings, reused from `qwen_n4_peer.request_controls`). `logprobs: false` and `max_completion_tokens: 8192` are kept, and `hf2q_overflow_policy` is dropped: TensorFold refuses a prompt that leaves no room for 8192 output tokens (`chat.zig:146-153`). TensorFold ignores unknown fields, so the adapter enforces the closed envelope itself: any other field refuses, and `canonical` refuses native-field drift before the request is sent.
- **Thinking and effort parity.** hf2q renders its Qwen3.8 template with only `preserve_thinking: true` (`handlers.rs:1733-1737`). That template defaults `reasoning_effort` to `xhigh` and injects its xhigh instruction (`rendered-inputs-reviewed/qwen38-*.prompt.txt`). TensorFold's `chat_template.jinja` is the same bytes (sha256 `c3cf9e34…`, git blob `c0c686f9`), so sending `xhigh` explicitly renders the same instruction, and does not depend on a server default. TensorFold never forwards `preserve_thinking` to the template, but the template's undefined default keeps earlier reasoning, the same as hf2q's `true`.
- **`parallel_tool_calls` is not sent.** With `false`, TensorFold keeps the first call and silently drops any others (`openai.zig:333-350`). When the field is omitted, every call is returned, and the client's exactly-one-call rule refuses a second call, so no call is dropped silently.
- **Known differences (recorded, `Unavailable` where they cannot be proven):**
  - TensorFold has no repetition penalty; hf2q's Qwen arm uses 1.05.
  - At the thinking budget, TensorFold forces `"\n</think>\n\n"`; hf2q forces `"\nI need to answer now.</think>"`.
  - TensorFold runs no tool grammar for `strict: false` tools; hf2q charges a lazy grammar.
  - Tool schemas are sent as hf2q renders them: without `strict` and with every object key sorted (`rendered-inputs-reviewed/qwen38-cold.prompt.txt:9-11`); `canonical` restores `strict: false`. Earlier tool calls' arguments cannot be matched: hf2q renders the parsed arguments with sorted keys (`write_file` shows `content` before `path`, `qwen38-tool_round_3.prompt.txt:79-82`), while TensorFold keeps the order the model wrote (`path` first). Rewriting the history's argument strings would break the client transcript lineage, so this difference stays and shows in the token oracle.
  - When an end token arrives inside a tool call, TensorFold closes the call itself and logs nothing (`chat.zig:313-317`). hf2q's grammar prevents that ending.
  - The target's `tokenizer.json` (20 MB) is not the base `Qwen/Qwen3.8-27B` one (12.8 MB) that hf2q's GGUF carries. Per-turn TensorFold token ids are archived for the post-run oracle (below).
- **Replies.** Unary and SSE envelopes are closed sets. They carry `reasoning_content`; the extras `exact_mode`, `tensorfold`, `speculative` and an optional `stop_sequence`; streamed tool-call heads (`call_<24 hex>`) and argument pieces; compact JSON arguments; `: keepalive` comments; and a usage-only `choices: []` chunk (`include_usage`). Usage must carry `cached_tokens` (recorded as `cache_observation.status: Observed`) and `reasoning_tokens`. Finish `cancelled`, `content_filter` and anything unknown refuse. Every reply's runtime extras must say thinking on, effort `xhigh`, engine `qwen27` and sampling `greedy`.
- **Identity and readiness.** q5 readiness is `GET /health` `status == "ok"`; the listener opens only after the engine loaded. The coordinator then checks:
  - `TF_BIN` sha256 against `TF_BIN_SHA256`, with the commit pinned to `1157ea5b` and the version to `1.2.0`. The binary embeds only its version (`build.zig:74-79`), so the commit is operator-declared.
  - the local snapshots: `TARGET_DIR` and `DRAFTER_DIR` must be `<hub>/models--OWNER--NAME/snapshots/<pinned revision>`; `config.json` sha256 must equal `TARGET_CONFIG_SHA256`; `chat_template.jinja` must be the hf2q template bytes; the shards must match the index. Every file's size and cache blob name (the LFS sha256) is recorded; shard bytes are not re-hashed.
  - the server argv (`ps -ww -o args=`), which must equal the approved launch exactly. That rules out prompt-cache, drafter, thinking, loop-guard, learn/recall and KV-precision overrides.
  - `/health`: model `qwen3.8-27b`, `max_batch_size` 4, version 1.2.0, backend `metal`, not warming, with its memory recorded.
  - `/v1/models`: `context_length` and `max_model_len` 262144, thinking on by default, no server effort, and the template's levels `xhigh, medium, low, none`.
  - `/v1/benchmark/manifest`: `model.revision` equal to the pinned target revision, and `config_sha256`/`tokenizer_sha256` equal to the client's recomputation from the local snapshot (`benchmark_model.zig:14,160-189`; this covers `chat_template.jinja`).
  - the startup log (`{OUT}/server.stdout` and `server.stderr`): the serving line (name, listener, `sampling: greedy`, `context: 262144`, and drafts that name `DFlash2 ({DRAFTER_DIR})` exactly when the drafter is on); `Qwen3.8-27B: 4 streams of 262144 tokens`, with `, DFlash2 drafts for one of them` exactly when a drafter loaded (the wording is TensorFold's; every stream drafts); the prompt rows and startup reserve; the loop policy line, `lone loop=plain …` exactly when no drafter loaded (`qwen27_window.zig:86-92`), with its `lane copies` state recorded; and the prompt-cache budget. No idle-unload, Cortheon, over-cap or unsupported-guard line may appear.
- **Rendered-prompt proof.** Once every agent has finished (coordinator `closing`, after the last task-completion clock, so it never overlaps the makespan), the coordinator posts each turn's archived request (messages, tools, `tool_choice`, `reasoning_effort`, `chat_template_kwargs`) to `/tokenize`. It archives `agent-N/turn-N/tensorfold-tokenize.raw` and requires `count == usage.prompt_tokens` (`summary.native_closing.render`). Parity of these ids with hf2q's token ids is `PendingPostOracle`.
- **Post-run audit** (`native_peer_tensorfold_audit.audit_run`, called by `q2_run_audit`). Each client response is bound by its id to TensorFold's own `[tensorfold] done` line (`chat.zig:582-590`). That line's prompt, cached and completion tokens, `thinking=True effort=xhigh`, token sha, finish and `accepted/drafted` counters must equal the replayed reply, and a `done` line no client response claims refuses (a chat request the client did not send). The `/tokenize` archives must equal their proofs. The DFlash2 arm must draft at least once; the no-drafter arm must draft nothing while its policy line says `lane copies=off` (with copies on, copy drafts are recorded). The audit records draft totals, accepted per drafted, tokens per round, and `a slot needs … the request waits` lines (slots that were not resident).
- **Prompt cache and keep-warm.** hf2q reuses prefix KV across turns, so TensorFold's prompt cache stays at its default automatic budget (no `--prompt-cache-gib`), and slot-0 resume stays on. The budget is recorded from the startup log; at 4 × 262144 it is likely 0 GiB. `--keep-warm 900` is the default made explicit.
- **Memory.** Four bf16 262144-token slots take about 64 GiB, on top of about 15 GiB of weights, attention scratch and an 8 GiB margin: about 96–106 GiB against Metal's `maxWorkingSet`. `--parallel 4` is fixed, so a misfit refuses at startup (`--parallel 4 needs X GiB … lower --parallel or --context`) and the q5 run ends with the server exited. Raising `iogpu.wired_limit_mb` is the root's decision, recorded with the run.
- **Inputs.** Pull the pinned snapshots first: `tensorfold pull TensorFold/Qwen3.8-27B-MLX-4bit@22d8d538154e0e5b6f8dcb1fcc74a60a0798104c`, and for T2 `tensorfold pull z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4`. Build `zig build native -Dcpu=apple_m1` (Zig 0.17.0, full Xcode with the Metal toolchain); `TF_BIN` defaults to `/opt/TensorFold/zig-out/native/bin/tensorfold-native`. `TF_BIN_SHA256` and `TARGET_CONFIG_SHA256` (`shasum -a 256 $TARGET_DIR/config.json`) are required. `CLIENT_APPROVAL_TEMPLATE` must carry `engine_kind: "tensorfold"`, family `qwen`, `family_controls` equal to `native_peer_tensorfold.CONTROLS["none"]` or `["dflash2"]` (matching the case), and the preflight keys from `native_peer_tensorfold.preflight`. The supervisor adds `native_tensorfold` (binary, digests, commit, version, snapshot directories and revisions, drafter state, port, log paths) and eighteen `sources` digests: the fourteen, plus `native_peers.py`, `native_peer_tensorfold.py`, `native_peer_tensorfold_ready.py` and `test_native_peer_tensorfold.py`.
- **Q3.** Qwen3.8's same-GGUF peer is runnable, so a TensorFold `--peer-case` runs only in a separate `--native-comparison` campaign. TensorFold's `SAME_GGUF_UNAVAILABLE` is `None`, so `--peer-unavailable-evidence` refuses. In that campaign:
  - `verdict.json` sets `verdict_of_record: false` and `campaign_label: "native-comparison campaign; not the verdict of record"`, and the family verdict is `Unavailable` with that reason. The verdict of record stays the stock/experiment/same-GGUF-peer campaign.
  - `native_peer` reports the task-makespan statement, token volumes, output tokens/s, the TTFT ratio, and per-run acceptance and slot waits. The statement is withheld when TensorFold is unavailable, when either arm failed, or when a TensorFold run lacks its audit.
  - The F2 group is `qwen38-q3-<baseline>`. The campaign emits no experiment-vs-stock row (that effect belongs to the campaign of record); its rows carry the not-of-record label in variant and note. The TensorFold row uses baseline `tensorfold_native` or `tensorfold_dflash2_native` and renders under "Native-engine comparisons" only, never as a win.
  - The stock arm stays by default; `--no-stock-arm --native-comparison` runs the experiment and the native arm only (see "No-stock-arm campaigns" under the Q3 campaign below).
- **ADR-063 D2** (DFlash2 at four slots vs no drafter, #365). Run T0 and T2 as calibrations with the same inputs, then print each run's D2 record:
  `python3 scripts/four_agent/native_peer_tensorfold_audit.py "$Q5_ROOT/q5-native-tensorfold-t0-…" "$Q5_ROOT/q5-native-tensorfold-t2-…"`.
  Compare them in this order:
  1. four-slot task completion (`tasks_passed`, run audit `Pass`);
  2. task quality (`final_source_sha256` into the Q1/patch review);
  3. memory: the Q5 verdict, free-plus-cached floor and swap growth, then TensorFold's startup reserve, prompt-cache budget, `/health` memory at readiness and after the run, and slot waits;
  4. net makespan, with accepted per drafted and tokens per round (rounds are the verify cost) as the explanation, never the criterion.

  Drafted output must equal the plain decode on this engine (`README.md:203-207`), so final sources may legitimately match.

  For D2's long-context requirement, run the same comparison on the [long-context workload](#long-context-workload-adr-063-d2-365), with T0 and T2 cases derived by `coding_long_context.py derive-case`. The D2 command refuses runs whose `workload.variant` differs.

```sh
TF=/opt/TensorFold/zig-out/native/bin/tensorfold-native
HUB=$HOME/.cache/huggingface/hub/models--TensorFold--Qwen3.8-27B-MLX-4bit/snapshots/22d8d538154e0e5b6f8dcb1fcc74a60a0798104c
HF2Q_Q5_TF_BIN_SHA256=$(shasum -a 256 "$TF" | cut -d' ' -f1) \
HF2Q_Q5_TARGET_CONFIG_SHA256=$(shasum -a 256 "$HUB/config.json" | cut -d' ' -f1) \
HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/native-tensorfold-qwen38-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/native-tensorfold-qwen38.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-native-tensorfold-t0-$(date -u +%Y%m%dT%H%M%SZ)"
# T2: the same with q5_cases/native-tensorfold-qwen38-dflash2.json, a dflash2 approval template and a -t2- output.
```

### Native oMLX arm (Qwen3.8, Qwen3.6, Gemma 4; operator decision 2026-10-31)

Three cases launch oMLX (`/opt/omlx` at `6b413c90`, version 0.7.3rc1, an MLX/mlx-lm continuous-batching server) on mlx-community 4-bit checkpoints as separately labeled native-engine arms. They are never the same-GGUF peer, and they compare by task makespan only. The client runs with `--engine-kind omlx`. `native_peer_omlx.py` translates requests and checks replies, `native_peer_omlx_ready.py` generates the launch files and checks identity and readiness, `native_peer_omlx_launch.py` is the q5 serve entry, and `native_peer_omlx_audit.py` is the post-run audit. Source citations are in the module docstrings and the case notes. DeepSeek-V4 is out of scope: no 4-bit conversion fits.

| Case | Harness family | Pinned snapshot | Model id | Label | F2 baseline | Port |
|---|---|---|---|---|---|---|
| `q5_cases/native-omlx-qwen38.json` | `qwen` | `mlx-community/Qwen3.8-27B-4bit@10c35caa` | `Qwen3.8-27B-4bit` | `oMLX 6b413c9 (native Qwen3.8-27B MLX 4-bit)` | `omlx_qwen38_native` | 18254 |
| `q5_cases/native-omlx-qwen36.json` | `qwen` | `mlx-community/Qwen3.6-35B-A3B-4bit@38740b84` | `Qwen3.6-35B-A3B-4bit` | `oMLX 6b413c9 (native Qwen3.6-35B-A3B MLX 4-bit)` | `omlx_qwen36_native` | 18255 |
| `q5_cases/native-omlx-gemma4.json` | `gemma4` | `mlx-community/gemma-4-26b-a4b-it-4bit@0d77464e` | `g4-26b-a4b-it-4bit` | `oMLX 6b413c9 (native Gemma 4 26B-A4B MLX 4-bit)` | `omlx_gemma4_native` | 18256 |

- **Launch.** The serve argv runs `native_peer_omlx_launch.py` with the case variables. It checks the inputs and the identity (below), then:
  - writes `{OUT}/omlx/base/model_settings.json`, generated by `native_peer_omlx_ready.model_settings`;
  - writes `{OUT}/omlx/base/settings.json` with `cache.hot_cache_only: true`;
  - links `{OUT}/omlx/models/<model id>` to `MODEL_DIR`, so the directory name is the served model id (`model_discovery.py:1972-2096`);
  - records `{OUT}/omlx/launch.json` (pid, argv, environment, identity);
  - execs `{OMLX_PY} -I -u -m omlx.cli serve --model-dir {OUT}/omlx/models --base-path {OUT}/omlx/base --host 127.0.0.1 --port {PORT} --headless --no-hf-cache --max-concurrent-requests 4 --paged-ssd-cache-dir {OUT}/omlx/ssd-cache --hot-cache-max-size 16GB --sse-keepalive-mode off --memory-guard aggressive --log-level info` in the same process, so q5's `SERVER_PID` is the server.

  `--no-hf-cache` keeps HF-cache models out of discovery. `--max-concurrent-requests 4` sets `max_num_seqs` and the completion batch (`settings.py:1971-1973`). `--sse-keepalive-mode off` removes the default `{"role":"assistant","content":""}` keepalive chunks. `-I` ignores `PYTHON*` variables, and `-u` keeps the startup prints in `server.stdout`. The serve environment is `HF_HUB_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1`. Any `OMLX_*`, `PYTHON*` or `MLX_*` variable refuses, because oMLX lets the environment override settings (`settings.py:1270-1340`).
- **Model settings.** oMLX takes sampling, context and thinking per model from `model_settings.json`. It drops unknown keys silently and drops a whole record that fails validation (`model_settings.py:631-648, 853-856`), so the file is generated from known fields only. It sets:
  - `max_context_window` 262144 (oMLX checks it against prompt tokens only, `server.py:2436-2452`) and `max_tokens` 8192;
  - greedy sampling (temperature 0, top_p 1, top_k 0, min_p 0), `repetition_penalty` 1.05, presence 0, `force_sampling: false`;
  - Qwen: `enable_thinking`/`preserve_thinking` true; Gemma: `enable_thinking` false;
  - `model_type_override: "llm"` (text engine);
  - MTP, DFlash, VLM-MTP, SpecPrefill, TurboQuant KV, A8 and ANE prefill, expert offload and fp16 activations all off;
  - pinned and default.

  A model with saved settings gets no initial or Lightning-MTP defaults (`engine_pool.py:1624-1660`). The approval binds the file's sha256 (`native_omlx_settings_sha256`), and it must be unchanged at closing.
- **Request.** The canonical request (`build_request`) gains `temperature: 0`, `top_p: 1.0`, `top_k: 0`, `min_p: 0.0`, `presence_penalty: 0.0`, `frequency_penalty: 0.0`, `repetition_penalty: 1.05` and a per-family `repetition_context_size`: 64 for Qwen (hf2q seeds a 64-token window with the prompt tail, `engine_qwen35.rs:4508-4519`) and 8192 for Gemma (hf2q penalizes every token generated in the request, with no window, `engine.rs:7785-7788`, `sampler_pure.rs:557-574`); mlx-lm's default window is 20 (`server.py:5198-5203`). Whether oMLX seeds that history with prompt tokens is not established from source and is recorded as a parity risk. The request values win over the model settings and over oMLX's global defaults of temperature 1.0 and top_p 0.95.
  - Qwen3.8 and Qwen3.6 add `chat_template_kwargs: {"enable_thinking": true, "preserve_thinking": true}` and `thinking_budget` 2048 on a fresh user turn or 512 on a tool-result continuation (hf2q's ceilings, from `qwen_n4_peer.request_controls`). No `reasoning_effort` is sent: hf2q passes none, so the template's default applies on both engines.
  - Gemma 4 adds `chat_template_kwargs: {"enable_thinking": false}` and no budget.
  - `logprobs: false` and `max_completion_tokens: 8192` are kept, and `hf2q_overflow_policy` is dropped. oMLX has no request field for it; the client refuses a turn whose usage leaves no room for 8192 output tokens.
  - pydantic drops unknown request fields silently, so the adapter enforces the closed envelope itself. Any other field refuses, and `canonical` refuses native-field drift before the request is sent.
- **`parallel_tool_calls` is not sent.** oMLX has no such field. It returns every parsed call (`server.py:5433, 7114-7142`), and the client's exactly-one-call rule refuses a second call.
- **Known differences (recorded, `Unavailable` where they cannot be proven):**
  - These are not the hf2q GGUF bits: mlx-community 4-bit affine MLX quantization versus hf2q's Q4_K_M GGUFs.
  - Tokenizer and template: the snapshot's `chat_template.jinja` sha256 is an operator input (`TEMPLATE_SHA256`). Readiness records whether it equals hf2q's reviewed template (`identical_to_hf2q`). The tokenizer is the mlx-community one, not the GGUF-embedded one.
  - Tool schemas: oMLX drops `strict`, sorts keys and injects `"description": ""` into every property schema (`api/tool_calling.py:48-97, 3741-3801`), so no tool grammar runs; hf2q charges a lazy grammar. The Gemma model id avoids the substring `gemma`, which would otherwise rename `description` parameters and add parameter labels (`server.py:4961-4962`).
  - Tool messages keep only `tool_call_id` and `content` (`api/utils.py:1066-1088`), and unary `content` is stripped (`server.py:5445`).
  - At the thinking budget, oMLX forces its close-think sequence (`api/thinking.py:481-520`); hf2q forces `"\nI need to answer now.</think>"`.
  - Whether mlx-lm's BatchGenerator seeds the repetition window with the prompt tail, as hf2q does, is not established from source.
  - Batched argmax at temperature 0 can depend on batch composition (MLX kernels are not batch-invariant) [INFERENCE].
- **Replies.** Unary and SSE envelopes are closed sets (`exclude_none` dumps), with these checks:
  - ids are `chatcmpl-<8 hex>` and call ids `call_<8 hex>`;
  - `reasoning_content` is a field of its own;
  - each tool call arrives complete in one chunk (`index`, `id`, `type`, `function{name, arguments}`), with arguments that are a JSON object;
  - the role chunk carries only the role, `finish_reason` is absent until the final empty-delta chunk, and a `choices: []` usage chunk follows;
  - usage carries `input_tokens`/`output_tokens`, `cached_tokens` (recorded as `cache_observation.status: Observed`, block-granular) and `reasoning_tokens`. The last is a re-tokenization of the cleaned reasoning, not an engine count (`server.py:5434-5438, 7243-7247`);
  - finish `error`, `abort` and anything unknown refuse;
  - an error frame, or a keepalive-led unary error body under a committed 200 (`server.py:3203-3345`), refuses.
- **Identity and readiness.** q5 readiness is `GET /health` `status == "healthy"`; it answers 503 `loading` until the pinned preload ends. The coordinator then checks:
  - `OMLX_DIR`: a detached checkout of `6b413c90` with no tracked-file changes and `omlx/_version.py` 0.7.3rc1;
  - `OMLX_PY`'s venv, from its dist-info: `mlx` 0.32.4, `mlx-lm` @`0d4d3d04`, `mlx-vlm` @`138d7617`, and the editable `omlx` of `OMLX_DIR`. The pip-freeze-equivalent inventory's sha256 is the build identity (`omlx <version> <commit> venv-freeze-sha256 <sha>`);
  - the snapshot: `MODEL_DIR` is `<hub>/models--mlx-community--<name>/snapshots/<pinned revision>`, `config.json` equals `MODEL_CONFIG_SHA256`, `chat_template.jinja` equals `TEMPLATE_SHA256`, the shards match the index, and the tokenizer files are hashed;
  - `launch.json`: its sha256 is in the approval, its pid is `SERVER_PID`, and its argv and inputs are exact. `omlx serve` retitles the process `omlx-server` (`process_title.py`), so `ps` shows the title, which must match;
  - `/api/status`: version 0.7.3rc1, every custom kernel available (otherwise the Qwen paths fall back to slow generic code), one loaded model, zero requests;
  - `/v1/models/status`: the one served model resolves to `MODEL_DIR`, engine `batched`, type `llm`, the pinned `config_model_type`, `max_context_window` 262144, `max_tokens` 8192;
  - `/health`: healthy, default model, no MCP;
  - the re-saved `settings.json`: listener, keepalive off, 4 concurrent requests, hot-only cache, guard tier and HF-cache discovery off;
  - the startup lines: version, base path, memory guard, hot cache, saved CLI arguments, `Loaded settings for 1 models`, and the `llm` override line. A dropped settings record, initial settings, a missing SSD directory or a dropped tool call refuses.
- **Rendered-prompt proof and closing.** Once every agent has finished (outside the makespan), the coordinator posts each turn's archived `model`, `messages`, `tools` and `chat_template_kwargs` to `/v1/tokenize` (`server.py:8327-8434`, the chat path's own rendering). It archives `omlx-tokenize.raw` and requires `count == usage.prompt_tokens`. `/api/status` session counters must then equal the client receipts (request count, prompt and completion tokens), so no hidden request ran, and both settings files must be unchanged.
- **Post-run audit** (`native_peer_omlx_audit.audit_run`, called by `q2_run_audit`). oMLX logs no response id, so the audit matches the multiset of client turns by (transport, prompt tokens, completion tokens, finish, `max_tokens` 8192) against the server's `Chat completion:` lines (`server.py:5337-5343, 7227-7236`). A unary tool call is logged with the engine's `stop`. A missing or extra line refuses. Tool-parser WARNING and INFO lines (`omlx.api.tool_calling`, e.g. `Native tool parser failed …, recovered via XML fallback`, `Remapped namespaced tool call name`) are counted per run; a dropped call (`Dropping …`, `Dropped …`) refuses. Two server-side repairs log nothing: promoting a call found in the reasoning (`api/tool_calling.py:2509-2556`) and recovering a Qwen call missing its closing markup (`:2347-2464`). They cannot be counted, so every audit, `native_peer` section and F2 note carries `recovery_attribution: Unavailable:…`. The `/tokenize` archives must equal their proofs. `python3 scripts/four_agent/native_peer_omlx_audit.py RUN…` prints each run's audit, task, memory and makespan record.
- **Prefix cache.** hf2q reuses prefix KV across turns, so oMLX's paged prefix cache stays on, in RAM only: `hot_cache_only` with a 16 GB hot tier and a fresh per-run directory that receives no SSD I/O (`cache/paged_ssd_cache.py:1795-1799, 1948-1949`). `cached_tokens` is block-granular (256-token blocks).
- **Memory.** Weights are about 16 GB (Qwen3.8), 20 GB (Qwen3.6) and 15–16 GB (Gemma 4, [INFERENCE]). KV is paged and grows with real tokens; at four full 262144-token slots it is about 64 GiB, 20 GiB and 20 GiB. oMLX calls `mx.set_wired_limit` only when `iogpu.wired_limit_mb` is set (`process_memory_enforcer.py:175-347`); raising it is the root's decision, recorded with the run. `/api/status` model memory is recorded at readiness and closing.
- **Inputs.** `MODEL_CONFIG_SHA256` (`shasum -a 256 $MODEL_DIR/config.json`) and `TEMPLATE_SHA256` (`shasum -a 256 $MODEL_DIR/chat_template.jinja`) are required. `CLIENT_APPROVAL_TEMPLATE` must carry `engine_kind: "omlx"`, the case's harness family, `family_controls` equal to `native_peer_omlx.CONTROLS["<q3 family>"]`, and the preflight keys from `native_peer_omlx.preflight`. The supervisor adds:
  - `native_omlx` (the launch inputs and log paths);
  - `native_omlx_settings_sha256` and `native_omlx_launch_sha256` (`sha256_of` the run's files);
  - eighteen `sources` digests: the fourteen, plus `native_peers.py`, `native_peer_omlx.py`, `native_peer_omlx_ready.py` and `test_native_peer_omlx.py`.
- **Q3.** Every oMLX family has a runnable same-GGUF peer, so an oMLX `--peer-case` runs only in a separate `--native-comparison` campaign; `SAME_GGUF_UNAVAILABLE` is `None`. The semantics are TensorFold's:
  - `verdict_of_record: false`, with the not-of-record label;
  - `native_peer` carries the task-makespan statement with token volumes, output tokens/s and the TTFT ratio. It is withheld when oMLX is unavailable, when either arm failed, when a run lacks its audit, or when any run logged tool-parser WARNING/INFO lines; the silent repairs above are disclosed with the statement;
  - F2 group `<family>-q3-omlx-<family>-native`, rendered only under "Native-engine comparisons", never as a win.
- **Qwen3.6 re-test with a different tokenizer and sampler stack.** `quality_campaign.py --subject-case q5_cases/qwen36.json --reference-kind omlx-native --reference-case q5_cases/native-omlx-qwen36.json` runs oMLX as the separately labeled reference arm. oMLX cannot be the subject: `quality_campaign.py` requires an hf2q subject case.
- **Install (root, once; keeps `/opt/omlx` untouched).** `make install` writes `.so`/`.metallib` files into the source tree, so build in a separate clone:

```sh
xcodebuild -downloadComponent MetalToolchain              # once; full Xcode (omlx README.md:83-100)
D=$HOME/.local/share/hf2q/peers/omlx-6b413c9
git clone /opt/omlx "$D" && git -C "$D" checkout --detach 6b413c900352db1382466cf4b7f0825f61a550a9
uv venv --seed --python 3.12 "$D/.venv"                    # --seed: the Makefile calls "$(PYTHON) -m pip"
make -C "$D" install PYTHON="$D/.venv/bin/python"          # pip install -e . then `make kernels` (fails if a kernel does not load)
"$D/.venv/bin/python" -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
"$D/.venv/bin/python" -m omlx.cli --version                # 0.7.3rc1
"$D/.venv/bin/python" -m pip freeze > "$D.freeze.txt"      # kept with the evidence; readiness recomputes the same inventory
# Snapshots into the HF cache (MODEL_DIR is <hub>/models--mlx-community--<name>/snapshots/<revision>):
hf download mlx-community/Qwen3.8-27B-4bit --revision 10c35caafbb80f7dc6a7a432cdd11af10a6d4818
hf download mlx-community/Qwen3.6-35B-A3B-4bit --revision 38740b847e4cb78f352aba30aa41c76e08e6eb46
hf download mlx-community/gemma-4-26b-a4b-it-4bit --revision 0d77464eeb233a2da68ebf9d7dc4edaac7db956d
```

```sh
HUB=$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit/snapshots/38740b847e4cb78f352aba30aa41c76e08e6eb46
HF2Q_Q5_MODEL_CONFIG_SHA256=$(shasum -a 256 "$HUB/config.json" | cut -d' ' -f1) \
HF2Q_Q5_TEMPLATE_SHA256=$(shasum -a 256 "$HUB/chat_template.jinja" | cut -d' ' -f1) \
HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/native-omlx-qwen36-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/native-omlx-qwen36.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-native-omlx-qwen36-$(date -u +%Y%m%dT%H%M%SZ)"
# Qwen3.8 and Gemma 4: the same with native-omlx-qwen38.json / native-omlx-gemma4.json and their snapshot.
```

### Splash peer of record (Qwen3.8, Qwen3.6; operator decisions 2026-11-03/11-04)

Splash (`incoai/splash`, source build `031a25a6`, engine kind `splash`) is a second **same-artifact** peer of record
for the Qwen families. It serves the hf2q GGUF itself: the same path and sha256 as the family's hf2q case. It
decodes with its family's pinned DFlash2 draft. Q3 runs it as its own measured arm `splash` beside `peer`, and for
`qwen38`/`qwen36` a Win needs the amended Q4 gate: at least 5% faster than v0.1.29 and statistical parity (ratio 95% CI upper
bound ≤ 1.00) with every valid peer, the peer and Splash alike; Qwen3.8 follows ADR-063's invalid-Splash amendment. Design: [docs/research/adr063-splash-peer-design.md](../../docs/research/adr063-splash-peer-design.md).

| File | Role |
| --- | --- |
| `native_peer_splash.py` | Adapter: pinned build, families and drafts, configuration knobs and sweep presets, `family_controls`, closed request/response/usage envelopes |
| `native_peer_splash_ready.py` | Launch inputs, build/venv/toolchain/draft identity, per-run model assembly (`model.json` digests), argv template, readiness, closing render proof (`/apply-template` + `/tokenize`), campaign identity |
| `native_peer_splash_launch.py` | q5 serve entry: verifies, prepares `{OUT}/splash/models`, writes `launch.json`, execs the Splash server in the same process |
| `native_peer_splash_audit.py` | Post-run audit (Done/Started lines bound to client turns, render archive, no cancel/error/restart) and `run_record` |
| `splash_sweep.py` | `identity` (the build variables), `derive-case` (one sweep point, optional D6 `--max-memory` cap), `select` (validity from Splash's own runs and the best configuration), `parity-config` (the input of hf2q's `splash_prompt_parity_post_oracle`) |
| `q5_cases/splash-qwen38.json`, `splash-qwen36.json` | Q5 cases; `SPLASH_CONFIG` is the configuration (default: sweep point `s0`) |

- **Build.** Build a clean detached clone of `031a25a6` with `make -j4 && make install-environment`, only while
  `HOST-LOCK` is absent, and record the toolchain the build used (`xcodebuild -version`, `xcrun metal --version`,
  `clang --version`, `xcrun --show-sdk-version`, `sw_vers`) in `toolchain.txt`. Then
  `python3 scripts/four_agent/splash_sweep.py identity --splash-dir DIR --build-toolchain toolchain.txt` prints
  `SPLASH_BIN_SHA256`, `SPLASH_METALLIB_SHA256`, `SPLASH_HOST_STEP_SHA256`, `SPLASH_TOOLCHAIN_SHA256` and
  `SPLASH_VENV_FREEZE_SHA256`, refusing a host toolchain the build did not record. The case requires all five; it
  also requires `MODEL_SHA256`, the hf2q GGUF's.
- **Drafts.** Qwen3.8 uses `z-lab/Qwen3.8-27B-DFlash2@50307d4c`, which is byte-identical to
  `incoai/Qwen3.8-27B-DFlash2@015e7956`. Qwen3.6 uses `incoai/Qwen3.6-35B-A3B-DFlash2@51ef7b69`. Each is an HF
  cache snapshot on the internal disk.
- **Approval template.** `CLIENT_APPROVAL_TEMPLATE` must carry:
  - `engine_kind: "splash"`, family `qwen`;
  - `family_controls` equal to `native_peer_splash.controls("<q3 family>", SPLASH_CONFIG)`;
  - the preflight keys from `native_peer_splash.preflight`.

  The supervisor adds `native_splash` (the launch inputs) and the per-run `native_splash_launch_sha256`.
- **Per run.** Every start digests the GGUF again into a fresh `{OUT}/splash/models`, outside the makespan. The
  campaign identity freezes the build, toolchain, venv, draft, configuration and argv template, never the assembly
  path.
  - Splash's `model.json` must record the hf2q GGUF with `MODEL_SHA256`, the pinned draft weights, and the reviewed
    template as `tokenizer/chat_template.jinja`.
  - `{OUT}` must be on APFS (the internal disk). On the exFAT external drive, Splash's model-directory cleanup stops
    on the `._*` files macOS writes there.
  - The run must add no draft pin to the shared HF cache (`refs/splash`); local sources carry none.
  - `/status` must report the configured KV format and cache dtype and no engine restart, at readiness and closing.
- **Sweep and failed-client evidence.** After every run that archived an actual request, including failed or
  interrupted clients, write `parity-config RUN --template FILE` (default output `RUN/splash-prompt-parity`)
  and run hf2q's `splash_prompt_parity_post_oracle` on it. Closing attempts every archived request and agent
  before reporting ordinary capture errors; hash, usage, endpoint or summary failures still invalidate the run.
  Keep the server available for closing's `/apply-template` and `/tokenize` captures. Missing native renderings
  cannot be reconstructed or omitted to obtain a passing proof.
  - If `client/summary.json` is absent, offline configuration requires the matching archived
    `client/splash-closing-inputs.json` and original `splash/launch.json`, pinned identities, actual request
    models and reviewed template. A present corrupt summary or incomplete/conflicting provenance is refused.
  - The oracle consumer rechecks every actual request, standalone response record, canonical/native rendering,
    template and source digest, and every observation. Subset, duplicate or stale proofs cannot qualify a run.
    Qwen3.8's narrower invalid-Splash exemption still requires all four initial requests.
  - Prompt parity never makes a failed or summaryless client valid. `select` retains its task, audit and memory
    gates; a run stopped before the client is an invalid row of its own.
- **Q3.** `--splash-case` defaults to `q5_cases/splash-<family>.json` for qwen38/qwen36. The arm runs only in the
  `n4` and `n1` stages (D7). `--splash-unavailable-evidence` declares Splash unavailable; the family verdict is
  then `Unavailable`, never a Win against the peer alone. A peer-unavailable campaign requires no Splash arm (its
  verdict is Unavailable already).
  - Launch refuses a campaign whose Splash build, toolchain or venv differs from the case's declared hashes, or
    whose output is not on APFS, before any run.
  - A Splash Q5 memory stop halts the campaign, also before the client starts (load and readiness window): record
    a `--max-memory` cap (D6), re-confirm the configuration and start a new campaign.
- **Quality gate.** Run `quality_campaign.py --reference-kind splash` with a Splash reference case. The F2 tier
  requires a `splash` gate for records that require Splash.
- **Qwen3.6 workload.** The arm runs the declared Qwen3.6 workload (D9): `q5_cases/splash-qwen36-repair1.json` is
  the repair-turn arm (see "Qwen3.6 repair-turn workload"), run beside the hf2q and peer repair cases.

### Root commands

Run the commands from the repository root, one family at a time, with no other runtime loaded. `Q5_ROOT` is a campaign evidence directory outside Git. The supervisor refuses an output directory inside a Git tree or one that already exists.

```sh
export HF2Q_Q5_HF2Q_BIN=/abs/path/release/hf2q          # release build of the source being calibrated
export HF2Q_Q5_CARGO=/abs/cargo HF2Q_Q5_TOOLCHAIN=/abs/toolchain
export HF2Q_Q5_SANDBOX_PROOF=/abs/sandbox-proof.json HF2Q_Q5_SANDBOX_PROOF_SHA256=<sha256>

# Qwen3.8 27B
HF2Q_Q5_MODEL=/abs/Qwen3.8-27B-vanilla.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/qwen38-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/qwen38.json --dry-run
HF2Q_Q5_MODEL=/abs/Qwen3.8-27B-vanilla.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/qwen38-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/qwen38.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-qwen38-$(date -u +%Y%m%dT%H%M%SZ)"

# Gemma4 26B-A4B
HF2Q_Q5_MODEL=/abs/gemma-4-26B-A4B-it-hf2q-q4_k_m.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/gemma4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/gemma4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-gemma4-$(date -u +%Y%m%dT%H%M%SZ)"

# Gemma4 full-input checkpoint A/B: same case, kill-switch arm (alternate ABAB with the default arm)
HF2Q_Q5_GEMMA_FULL_INPUT_CHECKPOINT=0 \
HF2Q_Q5_MODEL=/abs/gemma-4-26B-A4B-it-hf2q-q4_k_m.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/gemma4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/gemma4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-gemma4-ckpt-off-$(date -u +%Y%m%dT%H%M%SZ)"

# Gemma4 joint warm prefill A/B (ADR-063 Stage 1): same case, kill-switch arm (alternate ABAB with the default arm)
HF2Q_Q5_GEMMA_JOINT_WARM_PREFILL=0 \
HF2Q_Q5_MODEL=/abs/gemma-4-26B-A4B-it-hf2q-q4_k_m.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/gemma4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/gemma4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-gemma4-joint-warm-off-$(date -u +%Y%m%dT%H%M%SZ)"

# Gemma4 joint cold prefill A/B (ADR-063 Q4-GEMMA-COLD): same case, kill-switch arm (alternate ABAB with the default arm)
HF2Q_Q5_GEMMA_JOINT_COLD_PREFILL=0 \
HF2Q_Q5_MODEL=/abs/gemma-4-26B-A4B-it-hf2q-q4_k_m.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/gemma4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/gemma4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-gemma4-joint-cold-off-$(date -u +%Y%m%dT%H%M%SZ)"

# Gemma4 tiled F16 warm attention A/B (ADR-063 Stage 2): same case, tiled opt-in arm (alternate ABAB with the default arm,
# which is the tensor route since v0.1.30; HF2Q_Q5_GEMMA_WARM_TILED_ATTENTION=0 is the vec-hybrid kill-switch arm).
# HF2Q_Q5_GEMMA_WARM_ATTENTION_KERNEL names the arm's resolved kernel; readiness requires /hf2q/v1/runtime to report it.
HF2Q_Q5_GEMMA_WARM_TILED_ATTENTION=1 HF2Q_Q5_GEMMA_WARM_ATTENTION_KERNEL=TiledF16 \
HF2Q_Q5_MODEL=/abs/gemma-4-26B-A4B-it-hf2q-q4_k_m.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/gemma4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/gemma4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-gemma4-warm-tiled-on-$(date -u +%Y%m%dT%H%M%SZ)"

# Gemma4 prefill MoE route A/B (ADR-063 Q4-GEMMA-PREFILL-MOE): A arm = previous flattened down call
# (plus HF2Q_Q5_MM_ID_SCHEDULE=grid once the compact native schedule is pinned); B arm = defaults. ABBA order.
HF2Q_Q5_GEMMA_PREFILL_MOE_DOWN=flat \
HF2Q_Q5_MODEL=/abs/gemma-4-26B-A4B-it-hf2q-q4_k_m.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/gemma4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/gemma4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-gemma4-prefill-moe-A-$(date -u +%Y%m%dT%H%M%SZ)"
# Gemma4 Q5_0 tensor matmul (mlx-native #99): on by default for Gemma 4 since v0.1.30. The launcher forwards
# HF2Q_Q5_0_TENSOR_MM=0|1 (0 is the kill-switch arm; anything else refuses); /hf2q/v1/runtime records active_controls.q5_0_tensor_mm.
HF2Q_Q5_Q5_0_TENSOR_MM=0 \
HF2Q_Q5_MODEL=/abs/gemma-4-26B-A4B-it-hf2q-q4_k_m.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/gemma4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/gemma4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-gemma4-q5-0-tensor-mm-off-$(date -u +%Y%m%dT%H%M%SZ)"
# Gemma4 decode dense-kernel A/B: the case and launcher forward only an explicit arm; row_exact is the default since
# v0.1.30 and stock is the kill-switch arm.
HF2Q_Q5_GEMMA_DECODE_DENSE=stock \
HF2Q_Q5_MODEL=/abs/gemma-4-26B-A4B-it-hf2q-q4_k_m.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/gemma4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/gemma4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-gemma4-decode-dense-stock-$(date -u +%Y%m%dT%H%M%SZ)"
# Gemma4 release-gate routes, kill-switch control (v0.1.30): the empty defaults run the gate configuration; this arm is the
# v0.1.29 route set. /hf2q/v1/runtime records the four resolved values and server.stderr the audit line
# "Gemma 4 default routes resolved".
HF2Q_Q5_GEMMA_DECODE_ATTN_NE=0 HF2Q_Q5_GEMMA_DECODE_DENSE=stock HF2Q_Q5_GEMMA_WARM_TILED_ATTENTION=0 HF2Q_Q5_Q5_0_TENSOR_MM=0 \
HF2Q_Q5_MODEL=/abs/gemma-4-26B-A4B-it-hf2q-q4_k_m.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/gemma4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/gemma4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-gemma4-gate-routes-off-$(date -u +%Y%m%dT%H%M%SZ)"
# DeepSeek-V4 release-gate routes, kill-switch control (v0.1.30; deepseek4.json and deepseek4-ds4file.json declare the
# variables with empty defaults, which export nothing): HF2Q_Q5_DEEPSEEK_ROW_EXACT_MATVEC=0
# HF2Q_Q5_DEEPSEEK_TAIL_ROWS_STEP=0 HF2Q_Q5_DEEPSEEK_BATCHED_ATTN_CORES=0 in front of the DeepSeek-V4 command below.
# Either family: the recorded /hf2q/v1/runtime carries measurement_snapshot.active_controls.default_routes, one
# {value, source} per route (source default | env | fallback), so the receipt binds its arm.
# Gemma4 V2 decode-workload diagnostic (ADR-063 Q4-GEMMA-DECODE §7.4; untimed): prints [ROUTING_OVERLAP] at worker exit
HF2Q_Q5_GEMMA_ROUTING_OVERLAP=1 \
HF2Q_Q5_MODEL=/abs/gemma-4-26B-A4B-it-hf2q-q4_k_m.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/gemma4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/gemma4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-gemma4-routing-overlap-$(date -u +%Y%m%dT%H%M%SZ)"

# Qwen3.6 35B-A3B
HF2Q_Q5_MODEL=/abs/Qwen3.6-35B-A3B-vanilla-Q4_K_M.gguf HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/qwen36-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/qwen36.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-qwen36-$(date -u +%Y%m%dT%H%M%SZ)"

# DeepSeek-V4 Flash
HF2Q_Q5_MODEL=/abs/DeepSeek-V4-Flash-0731-hf2q-deepseek4-agentic-q2.gguf \
HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/deepseek4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/deepseek4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-deepseek4-$(date -u +%Y%m%dT%H%M%SZ)"

# Any later (admitted) run of a calibrated family: same case, binary, artifact, context and slots
HF2Q_Q5_MODEL=/abs/DeepSeek-V4-Flash-0731-hf2q-deepseek4-agentic-q2.gguf \
HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/deepseek4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/deepseek4.json \
  --admission-receipt "$Q5_ROOT/<calibration of record>/receipt.json" \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/q5-deepseek4-admitted-$(date -u +%Y%m%dT%H%M%SZ)"
```

`NC_RECEIPT` is the accepted `NegativeControlPass` receipt (for example `$Q5_ROOT/q5-negative-control-20261030T041437Z/receipt.json`).

Run `--dry-run` before every real run; it launches nothing:
- It prints the expanded plan, `missing_variables` and the file checks (binary, artifact, launcher, client and template).
- It exits 2 unless the plan is launchable.

Optional input:
- `HF2Q_Q5_MODEL_SHA256` adds a provided digest. It must agree with the conversion receipt's digest when there is one; a contradiction refuses the run. Without a receipt, it is recorded as operator-provided and unverified.

**Model and projector identity.**
- `receipt.artifact.sha256` comes from the adjacent `<model>.gguf.receipt.json`, field `output.sha256`. It is accepted only when that receipt's `output.size` equals the file size. `sha256_source` cites the receipt path, the field and the receipt's own sha256.
- Otherwise the identity is size + mtime.
- `projectors_beside_artifact`, and for text-only runs `projectors_beside_served_model`, record the same identity for every projector the server could auto-load.
- Models are never hashed inline.

**Negative control.** One run of the bounded synthetic child:

```sh
python3 scripts/four_agent/q5_calibration.py --negative-control --dry-run
python3 scripts/four_agent/q5_calibration.py --negative-control \
  --output "$Q5_ROOT/q5-negative-control-$(date -u +%Y%m%dT%H%M%SZ)"
```

Defaults:
- The child grows by 256 MiB every 0.25 s toward an 8 GiB ceiling, touching every 16 KiB page.
- The footprint stop is set at half the ceiling (4 GiB).

Limits on the child:
- The supervisor refuses a ceiling above `baseline Free+cached − 2 GiB floor − 4 GiB safety`, above the 32 GiB hard maximum, or at or below the cap.
- The child never allocates past its ceiling, exits when its parent changes, and ends after 180 s.
- If no stop fires, it exits 4 after holding the ceiling for 10 s.

`NegativeControlPass` requires all of the following:
- The `footprint_cap` stop fired.
- The peak footprint stayed below the ceiling.
- The child did not exit 4.
- Cleanup was proven.

The receipt also records `peak_over_cap_bytes`, which is the measured overshoot, and the stop latency.

### Assumptions

- Free+cached means `(free + speculative + file-backed pages) × page size` from `vm_stat`. Pressure comes from `kern.memorystatus_vm_pressure_level`: 1 = normal, 2 = warning, 4 = critical. Only a level of 4 or more stops a run or fails a calibration; levels other than 1, 2 and 4 are recorded as `unknown` and fail the pass. Swap is the `used` field of `vm.swapusage`. The baseline swap is the highest value seen in the baseline samples.
- The hf2q footprint is the sum over the server's process group. The launchers `exec` hf2q, so the group leader becomes hf2q.
- RSS is recorded alongside, but RSS does not count the same memory as phys_footprint: earlier DeepSeek receipts show about 1.2 GB RSS for a roughly 100 GB model. When phys_footprint is unavailable, RSS stands in and is labeled as a fallback.
- `ps` arguments are split on whitespace. An executable path that contains spaces cannot be matched by name; current runtimes and launchers have no spaces in their paths.
- The example cases use the canonical N4 coding workload. Q5 requires the *largest declared* four-agent workload, which is an operator declaration. If a family's largest case is a different client (for example the earlier largest-prompt or largest-tool-result clients), copy the case and replace `client`. Recalibrate whenever the artifact, source, context or slot count changes.
- The Qwen launchers pass no `--ctx`. The readiness check therefore requires `/health` `context_length == 262144` and stops the run before the client if the GGUF default differs.
- The approval template's `agent_template`, preflight keys and `family_controls` must match the current client checkout. The dry run checks only that the template file exists.
- Bind `agent_template.sandbox_proof_sha256` to the same actual proof hash passed as `SANDBOX_PROOF_SHA256`. `approval.set` replaces top-level fields only; it does not merge nested template fields. When moving to a new proof, create a new approval template with the matching nested binding rather than reusing the old approval or weakening validation. The existing pure `qwen38_n1_process.validate_proof(path, sha256)` checks the actual proof bytes, process-source identity, twelve confinement cases and cleanup/context without launching a model; it is not a full four-agent bootstrap or quality preflight.
- A client that exits before shared release retains its recorded startup error in the coordinator error. Result-read and final-fixture observation failures are recorded separately as `result_observation_errors` and `fixture_observation_errors`, never replacing an earlier error. A missing or unreadable fixture still fails the run; it is not evidence of completed coding work.
- A blind sample, meaning failed host observation or a missing real footprint while a cap is enforced, never counts as a quiet host. Three blind samples in a row stop the run.
- Thermal state is recorded but never stops a run. It is not an out-of-memory risk.

## Tool-result normalization (ADR-063, operator decision 2026-11-05, from B1)

The model sees the same tool results in every run. `Tools.tests` (`qwen38_n1_tools.py`) hands the model a normalized `run_tests` output:

- the owned tool root (`<output>/agent-N/tools`: the run directory and agent id) becomes `/owned`, so the fixture reads as `/owned/fixture`;
- the cargo working directory (`/private/tmp/hf2q-n1-cargo-*`) becomes `/cargo-cwd`;
- cargo's `Finished … in <duration>` and libtest's `; finished in <duration>` become `0.00s`;
- a panic line's OS thread id (Rust ≥ 1.91: `thread 'name' (37675355) panicked at …`) is dropped, keeping the test name, location and message.

The tool receipt keeps the verbatim output as `raw_output`. Its `result` is what the model saw, and audits that rebuild transcripts from receipts read that field. Compiler error codes, rendered diagnostics and the libtest `test result:` marker are unchanged. `read_file` returns the fixture bytes and `write_file` a content digest, so neither needs normalizing. Tool-call ids stay as each engine assigns them. The hf2q and peer GGUF templates (Qwen3.8, Qwen3.6, Gemma 4, DeepSeek-V4), ds4's own renderer and the oMLX Gemma adapter only use the id to match a result to its call; none prints it into the prompt. Runs recorded before the change keep their raw tool results. Compare transcripts across runs (ExactTranscripts, G-S2, B1) only between runs on the same side of the change. `test_qwen38_n1_tools.py` covers this model-free: two run directories with different timings, and failing tests with different panic thread ids, give byte-identical model-visible results, and error codes and test-pass parsing read as before.

## Long-context workload (ADR-063 D2, #365)

D2's acceptance includes long contexts, and the canonical client tops out near 2.8k prompt tokens per turn. `qwen_n4_live_smoke.py --workload long-context-v1` runs the canonical `parse_port` task with one change: `tests/ports.rs` is the canonical two integration tests followed by [`fixtures/long-context-v1.rs`](fixtures/long-context-v1.rs). That fixture is a 150 KB read-only Rust module, `mod netconf`: the configuration schema of the daemon the port parser feeds. It has 8 sections and 55 settings, each with bounds, a parser, a defaulting reader, a formatter and help text. The module is `#[allow(dead_code)]` and has no `#[test]`. Workflow step (2) reads the file, so every request from turn 2 on carries it.

- **Unchanged.** The prompts and identity line are the canonical ones, so the turn-0 and turn-1 requests are byte-identical to the canonical workload. So are the six-step workflow and its sha256, the tools, the transport matrix, `src/`, the test counts (two per target), grading, the prefix-reuse checks, the 256 KiB wire bound, and the 64 KiB bounds on writes and test output. Only `read_file` gets a 192 KiB bound (`Tools(read_limit=…)`), and only under this variant.
- **Determinism.** `coding_long_context.render()` builds the fixture from its `SCHEMA` table. `FIXTURE_SHA256` pins the committed bytes, and the client refuses drift. To change the fixture, define a new variant id; never re-pin `long-context-v1`.
- **Binding.** The coordinator approval must carry `workload_variant` (equal to `--workload`) and `workload_fixture_sha256`. Its `sources` must also cover `coding_long_context.py` and `test_coding_long_context.py`. A canonical approval that carries either key is refused. The coordinator and every agent summary record `workload_variant: {id, fixture_sha256}`. Aggregation, and therefore `q2_run_audit.py`, refuses an agent from another workload, and the D2 record prints `workload: {id, variant}`.
- **Composition.** `long-context-v1` is N4-only and cannot be combined with `--instance` or `--benchmark-profile`. `--phase-plan` is allowed, so `q3_campaign.py` can derive its controls from a long-context case.
- **Campaigns.** `q3_campaign.py` refuses a plan unless every arm's client `--workload` equals that arm's approval `workload_variant` and all arms select the same variant (or all run the canonical files). `quality_campaign.py` accepts only the separately defined `divergent-edit-v1` variant with instances; it refuses `long-context-v1`. `native_peer_tensorfold_audit.py` refuses D2 runs with different `workload.variant`.
- **Scope.** The fixture covers D2's *long contexts* only. It is generated from one template per setting, so it is deliberately repetitive code: it is not evidence for D2's *nonrepetitive code* item, which needs its own workload.
- **Prompt growth.** `python3 coding_long_context.py estimate` builds the seven actual requests of one agent offline: the real file contents, a canonical fix and about 1 KiB of reasoning per reply. It reports wire bytes / 4 per turn:

  | Turn | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
  |---|---|---|---|---|---|---|---|
  | canonical | 528 | 874 | 1,282 | 1,714 | 2,086 | 2,487 | 2,858 |
  | `long-context-v1` | 528 | 874 | 39,748 | 40,180 | 40,552 | 40,953 | 41,324 |

  The final request is 165,297 bytes, against the 262,144-byte wire bound. Served `prompt_tokens` add the chat template's own text, and Rust tokenizes at about 3–3.5 bytes per token, so served counts from turn 2 on should land around 45–50k (an estimate, not a measurement). That is far inside 262144 tokens per slot.
- **Cases.** `q5_cases/qwen38-long-context.json` and `q5_cases/peer-qwen38-long-context.json` are `derive-case` of `qwen38.json` and `peer-qwen38.json`. They keep the same server, argv and port, and add the client `--workload`, the two approval keys, the two sources and a `-long-context-v1` workload id. Because the workload id differs, Q5 calibrates them separately, and a canonical admission receipt is refused.
- **TensorFold / D2 cases.** Derive T0 and T2 the same way:

  ```sh
  for arm in native-tensorfold-qwen38 native-tensorfold-qwen38-dflash2; do
    python3 scripts/four_agent/coding_long_context.py derive-case \
      scripts/four_agent/q5_cases/$arm.json > "$Q5_ROOT/cases/$arm-long-context.json"
  done
  ```

  Then run them exactly like T0 and T2 above. Keep the derived files outside `q5_cases/`: the campaign tests require ports 18252 and 18253 to appear once each there. Other canonical N4 cases derive the same way; the estimate above is for the Qwen request shape.

## Divergent-edit workload (ADR-063 C2, #360)

`qwen_n4_live_smoke.py --workload divergent-edit-v1` edits request history
immediately before request turns 3 and 5. It replaces the tool-result message
from turn `t-2` with its first 16 lines and the marker pinned in
[`fixtures/divergent-edit-v1.txt`](fixtures/divergent-edit-v1.txt). Earlier
messages, live fixture files, tools, scoring, and all other turns are unchanged.

- `coding_divergent_edit.py estimate` reports every turn's wire bytes and the
  exact target turn, original bytes, edited bytes, and retained line count.
- Approval binds `workload_variant` and `workload_fixture_sha256`; the frozen
  sources include the dispatcher, implementation, and test.
- Unlike `long-context-v1`, this variant composes with `--instance`; the paired
  24-instance C2 quality campaign derives instances from a divergent C2 case.
- `q5_cases/qwen38-c2.json` and `qwen36-c2.json` declare four committed anchors,
  the per-slot reservation for four committed images plus one pending image,
  and the speculation-capture reservation. The Qwen3.6 case uses its declared
  one-repair-turn workload. Their `-divergent` derivatives preserve that
  workload, carry the variant binding, and calibrate separately.

### C2 observation and statistical components

`c2_campaign.py case` derives K1/K4 append or divergent cases from the canonical
Qwen3.8 case or Qwen3.6 repair-one case. Both keep four slots and the full declared
context. Choose the route explicitly: `legacy-off`, `legacy-mtp-auto`, or
`current-default`; speculative cases require source-derived capture bytes rather
than an estimated default. Every case needs a separate, source-matched Q5
calibration before hardware execution.

The opt-in `--c2-server-log` collector requires the coordinator approval's exact
log path and collector hash. It retains HTTP `/metrics` snapshots and the original
server-log byte slice around the owned cohort. Actual joint and serial lane steps
count only turns with at least two decode-ready lanes. Missing counters, altered
logs, unobserved routes, disabled telemetry, profiling, and contradictory route
controls cannot supply passing evidence.
The settled-run auditor replays the declared, pinned divergent transform before
checking transcript continuity; an additional history edit is still refused.
Campaign attempts pass their own arm's fresh calibration into Q5 admission and
retain its actual admission decision and live footprint cap.

`c2_metrics.divergent_metrics(summary)` selects original edited turns 3 and 5,
maximizing within each slot before taking the worst slot.
`c2_metrics.append_metrics(summary)` includes every executed tool interval,
including an exercised repair tail; a missing interval is an error.
`c2_stats.campaign(kind, blocks)` consumes complete paired Williams blocks and
applies the original 5–20-block first-stop, timing, eligibility, anchor-refusal,
and fresh-calibration footprint rules. Slots and turns are not independent samples.

`c2_campaign.py plan` freezes the cases and calibration references.
`run --plan PLAN --output DIRECTORY [--resume]` executes that plan through the
shared Native9-owned campaign runner, preserving the frozen 5–20-block design
and zero-retry attempt budget. Each attempt retains its outer ownership proof
beside stdout, in addition to the inner Q5 receipt. Resume requires unchanged
identities and cannot reuse a consumed attempt.
`evaluate DIRECTORY` replays retained raw observations and statistics.
A component `Pass` is **not** C2 qualification: real-artifact exactness, complete
transcripts, task quality, cancellation, independent review, and the original
release gates remain separate requirements.

## Task-quality campaign (ADR-063 Q1 §3.5)

The canonical four-agent prompts are identical on every run, so repeated cohorts are one sample per agent. The Q1 policy (`hf2q.q1.numeric-policy.v1`) therefore judges task quality over at least 24 distinct, paired task instances.

### Task instances

- `qwen_n4_live_smoke.py --instance N` gives all four agents row `N` of [`fixtures/coding-instances.json`](fixtures/coding-instances.json) (24 rows, ids 0..23). Without `--instance`, nothing changes: the canonical `parse_port` prompts, fixture files and approval are byte-identical to earlier receipts, so existing receipts and prefix oracles stay valid.
- Every row is a different parser of the same difficulty class: another function name, unsigned type, inclusive bounds, reject word and test names. Each row has two explicit bounds (`0 < min < max < T::MAX`), two unit and two integration tests, and the canonical paths, tools, six-step protocol and test counts. `coding_instances.py` renders the prompt, workflow sentence, `src/lib.rs`, `tests/ports.rs` and the initial `src/ports.rs`. It refuses duplicate functions or ranges and rows where a bound would be untested.
- The identity line names the instance (`task instance N`), identically on every arm. The run id is still not part of the prompt.
- The coordinator approval must carry `instance` (an integer equal to `--instance`) and `instance_table_sha256`. Its `sources` must also cover `coding_instances.py` and `test_coding_instances.py`. A canonical approval that carries either key is refused. The coordinator and every agent summary record `instance: {id, table_sha256}`, and aggregation refuses an agent from another instance.
- `--instance` is N4-only and cannot be combined with `--benchmark-profile`.

### Paired campaign driver

`quality_campaign.py` runs instance labels `0..N-1` (default six) of one family on a subject arm (an hf2q Q5 case) and a reference arm (`--reference-kind peer` with a peer case, or `stock-hf2q` with a stock hf2q case). Six labels × four agents produce the frozen 24 paired task instances. Without `--reference-case` the verdict is floor-only.

- **Schedule.** Arms alternate in ABBA blocks: even instances run the subject first, odd instances the reference first. Each run is one `q5_calibration.py` calibration on a derived case (`cases/iNN-<arm>.json`), which is the arm's case plus `--instance N`, the approval `instance`/`instance_table_sha256` and the two instance sources. Runs are sequential, so only one runtime is loaded at a time, and Q5 preflight still refuses competitors.
- **Cooldown.** The frozen plan requires 60 seconds before every new runtime, including after crash-resume. Review-only resume adds no wait or load. Admission verifies the interval from each preceding native cleanup's monotonic `empty_ns` to the next server's native registration; older captures without the declared cooldown cannot qualify a new gate.
- **Variables.** Ambient `HF2Q_Q5_<NAME>` overrides go to each arm whose case declares `<NAME>`; one that neither case declares is refused. `--subject-var NAME=VALUE` and `--reference-var NAME=VALUE` override one arm only, for example the two approval templates. The effective overrides are part of the plan.
- **Outcome per task.** Each agent is scored separately; one failed agent does not fail its three peers. A completed agent must pass the existing identity, cleanup, protocol and raw Q2 replay checks, including unique response IDs and the actual source hash. Partial failed cohorts retain their individually validated successful tasks. After the four-agent release, a failed client, server exit or client timeout fails unfinished tasks. A run that never reached the release is `NotStarted`; a contradictory receipt or another supervisor stop after release is `Invalid`. Task scoring does not qualify a failed Q5 memory envelope or runtime.
- **Halting and resume.** The driver halts at the first run without a task outcome. `--resume` with the same `--output` and an identical plan (cases, overrides, instance table, sources, negative control) continues: a `NotStarted` run gets a new attempt, and a run interrupted by the driver itself is scored from what is on disk. An `Invalid` run is terminal: there are no reruns after the task has started, so start a new campaign.
- **Independent review.** Successful protocol output is not a quality pass. Supply `--patch-review FILE` using the existing `hf2q.adr063.q3-patch-review.v1` document: `verdicts` maps final-source SHA-256 values to `Pass` or `Fail`. Both arms' successful sources need review. Missing reviews leave the campaign `AwaitingPatchReview`, with no paired verdict. Re-run the same command with `--resume --patch-review FILE` to adjudicate the settled captures without launching them again.
- **Outputs and admission.** The v2 `manifest.json` retains the frozen plan, attempt/receipt/summary hashes, per-agent audited outcomes and the review's path/hash. After review it writes `outcomes.json` (`hf2q.q1.paired-task-outcomes.v1`) and the unchanged Q1 verdict: `Insufficient` below 24 tasks; exact one-sided sign-test `Loss`; 75% `BelowFloor`; excess-failure `Inconclusive`; otherwise `Pass`. Q3/F2 consumers re-derive raw agent outcomes, review binding and the paired result rather than trusting a claimed `Pass`. Old cohort-scored manifests cannot qualify a new gate or be resumed as v2.
  Admission also rebuilds each frozen arm's Q5 plan and joins the receipt's case, server configuration, client argv, approval, run/PID and summary location. A distinct copy of another arm's raw tree is not eligible, and a no-client receipt cannot hide a released task before a retry.
- `--dry-run` prints the plan, the ABBA schedule, instance 0's derived client argv and missing variables per arm, and launches nothing.

Qwen3.8 against the peer (needs `q5_cases/peer-qwen38.json` from the peer adapters change). Use the same exports as the Q5 root commands above, plus `NC_RECEIPT` and `Q5_ROOT`:

```sh
export HF2Q_Q5_HF2Q_BIN=/abs/path/release/hf2q HF2Q_Q5_MODEL=/abs/Qwen3.8-27B-vanilla.gguf
export HF2Q_Q5_CARGO=/abs/cargo HF2Q_Q5_TOOLCHAIN=/abs/toolchain
export HF2Q_Q5_SANDBOX_PROOF=/abs/sandbox-proof.json HF2Q_Q5_SANDBOX_PROOF_SHA256=<sha256>
python3 -B scripts/four_agent/quality_campaign.py \
  --subject-case scripts/four_agent/q5_cases/qwen38.json \
  --subject-var CLIENT_APPROVAL_TEMPLATE=/abs/qwen38-client-approval.json \
  --reference-case scripts/four_agent/q5_cases/peer-qwen38.json --reference-kind peer \
  --reference-var CLIENT_APPROVAL_TEMPLATE=/abs/peer-qwen38-client-approval.json \
  --instances 24 --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/quality-qwen38-peer-$(date -u +%Y%m%dT%H%M%SZ)"   # --dry-run first; --resume reuses this exact --output
```

A floor-only family (for example DeepSeek-V4) omits the three `--reference-*` options.

### Qwen3.6 vendor request setup (ADR-063 Q4-QWEN36)

`qwen_n4_live_smoke.py --request-setup qwen36-vendor-coding-v1` replaces the canonical greedy omissions with Qwen's "thinking mode for precise coding tasks" sampling from the model card (`Qwen/Qwen3.6-35B-A3B@995ad96e` README, Best Practices): `temperature` 0.6, `top_p` 0.95, `top_k` 20, `min_p` 0, `presence_penalty` 0 and a repetition penalty of 1.0. `request_setup.py` holds the values and their source.

- **Same on both engines.** Every request carries the six fields explicitly. The peer adapter sends the penalty as `repeat_penalty` and no `reasoning_budget_tokens`; `family_peer.canonical` inverts both at the wire boundary. hf2q does not consume `presence_penalty` or `min_p`, so the setup only sends their zero values.
- **Unchanged.** Thinking stays on, `preserve_thinking` stays true, and every assistant message re-sends its `reasoning_content`. The template, tools, task instances, six-step workflow and the 8192-token output allowance are the canonical ones. Canonical runs never import `request_setup.py`.
- **Launch.** `q5_cases/qwen36-vendor.json` runs the canonical launcher with `REP_PENALTY=1.0` and both default thinking budgets disabled (`THINKING_TOKEN_BUDGET=0`, `TOOL_THINKING_TOKEN_BUDGET=0`). Readiness requires `/hf2q/v1/runtime` to report both budgets as 0. `q5_cases/peer-qwen36-vendor.json` is `peer-qwen36.json` with the same sampling as server defaults and `--reasoning-budget -1`.
- **Binding.** The coordinator and agent approvals must carry `request_setup: "qwen36-vendor-coding-v1"`. The agent template's preflight replaces `greedy_omissions_rep105_thinking2048_512` with `vendor_coding_t06_p095_k20_rep10_unbudgeted_thinking`. Agent summaries and the coordinator summary record the setup; `aggregate` and the Q2 run audit refuse a run whose agents differ from it, and the audit replays each request against the setup's wire.
- The setup is Qwen-only, four-slot only, and limited to hf2q or the same-GGUF peer. It cannot be combined with `--phase-plan` or `--benchmark-profile`. It does work with `--instance`, so `quality_campaign.py` can run both vendor cases as a paired campaign.

### Qwen3.6 repair-turn workload (ADR-063 Q4-QWEN36, operator decision 2026-11-03)

`qwen_n4_live_smoke.py --repair-turns 1` gives each agent one repair cycle. The workload is `qwen38_n1_verdict.Workflow`.

- **Rule.** After a failed `run_tests`, the agent's next two calls must be `write_file src/ports.rs` and `run_tests` on the same target. The six steps then resume after the failed `run_tests`, so a repaired agent makes up to 8 tool calls and 9 requests. Unary and streamed requests still alternate by turn. A failed `run_tests` with no cycle left fails the agent at once.
- **Unchanged.** Prompts, the workflow text, tools, templates, sampling and every other step stay canonical. Without the option, the canonical protocol (`assistant`, `qualify`) is unchanged.
- **Binding.** The case's `client.approval.set.repair_turns` must equal the client option. `q5_case.repair_turns` refuses a mismatch and any family other than `qwen36`. The client admits the grant for engine kinds hf2q, peer and Splash (design decision D9), Splash only with `family_controls.q3_family` `qwen36` (`coding_family.repair_allowed`); ds4, TensorFold and oMLX are refused. The coordinator copies the grant into each agent approval, the child checks it, and agent and coordinator summaries record `repair_turns`. `aggregate` and the Q2 run audit replay every request through the same `Workflow`; on Splash the arm's audit module binds every repaired request to a Done line and its render proof. `quality_campaign.py` and `q3_campaign.py` refuse arms with different grants. The option combines with `--instance`, `--request-setup` and `--phase-plan`, but not with `--benchmark-profile`.
- **Cases.** `q5_cases/qwen36-repair1.json`, `peer-qwen36-repair1.json` and `splash-qwen36-repair1.json` are `qwen36.json`, `peer-qwen36.json` and `splash-qwen36.json` plus the grant. They pin `MODEL_SHA256` to the hf2q-converted GGUF (`815a22ca…`).

### Exact archived Qwen N4 prefix proof

After unloading the owned server, replay every archived wire with the production
renderer and tokenizer without constructing a model or device:

```bash
HF2Q_N4_PREFIX_POST_ORACLE_CONFIG="$CONFIG" cargo test --release --locked --bin hf2q \
  serve::api::handlers::prefix_post_oracle_tests::n4::qwen_n4_exact_prefix_post_oracle \
  -- --exact --ignored
```

The closed config names `tokenizer`, `template`, `health`, `runtime`,
`calibration` and `summary` as `{path, sha256}` records, with absolute paths
and full raw-file SHA256s. Set `template_source` to `GgufEmbedded`; `agents`
maps each of `agent-0` through `agent-3` to every ordered `{request, receipt}`
pair of bound-file records. `output` must be a new file outside a checkout.
The tokenizer JSON must come from the actual GGUF-only serving builder with
truncation disabled, not an assumed-equivalent upstream HF JSON. Both semantic
fingerprints must match the captured runtime without repinning them.

The oracle binds calibration to the actual server, summary and readiness
documents; follows its hash-bound case and coordinator approval; verifies each
captured barrier and agent approval; and rejects duplicated initial histories.
Missing repair grants mean zero, not malformed/null values. All seven canonical
turns, or all nine turns when an authorized repair is used, are covered against
the actual directories, summary and raw receipts for each of the four agents. A
`PassedExactAllArchivedWires` result proves exact prefix/usage acceptance, not
patch quality, model performance or release qualification. The existing dense
seven-turn N1 oracle remains separate and unchanged.

### DFlash2 grammar overlap diagnostic

`HF2Q_DFLASH2_CYCLE_TIMELINE` captures actual proposal work per physical slot
(`hf2q.dflash2.grammar_work.v1`). Repeated lane-contained proposal spans join
awaiting/active grammar state to final invalid, prepared, planning-consumed or
divergence-discarded outcomes. Consumption means matching hypothetical planning,
not advancement of the live output ledger.

```bash
python3 scripts/four_agent/d4_grammar_overlap.py "$TRACE" \
  --expected-sha256 "$ORIGINAL_SHA256" --scope target-verifier-body
```

Use `--scope head` for the output head alone. Declare the scope before a new
model experiment; choosing another scope afterward cannot rescue a failed
registered head test. The analyzer uses actual GPU interval unions, not the
envelope across gaps or CPU-driver `kernel_start/end` fields. Only each active,
actually consumed transition's own preparation span supplies useful-work
interval evidence. Old captures without work metadata stay interval-only.
Malformed or incomplete captures fail closed. Source/binary/model bindings,
registration, ordinary-path runtime parity and unprofiled quality/performance
remain separate requirements; the instrumented recorder is not zero-overhead.

With deterministic sampling, timeline collection also compares each projected
canonical decision against a persistent ordinary semantic state on the same
pristine verifier row. A mismatch fails before window commit. The separate
`grammar_ordinary_checked_rows` array counts successful comparisons by physical
slot; null or missing counters are unclaimed. The analyzer validates matching
work lanes and proposal-plus-anchor bounds, but recorded counts alone do not
authenticate runtime parity. This comparison adds CPU planning work and must
not be used as an unprofiled performance control.

## Three-arm speed campaign (ADR-063 Q3)

`q3_campaign.py` runs the per-family Q3 comparison: stock hf2q (`--stock-bin`, the released binary), experiment hf2q (`--experiment-bin`) and the peer's best valid configuration (`q5_cases/peer-<family>.json`); for Qwen3.8 and Qwen3.6 also Splash's best valid configuration (`--splash-case`, default `q5_cases/splash-<family>.json`; see "Splash peer of record"). A labeled matched-settings peer diagnostic (`--peer-matched-case`) is optional. Every run is one `q5_calibration.py` runtime, run one at a time. The design, estimator, verdict rules and root commands are in [docs/research/adr063-q3-campaign.md](../../docs/research/adr063-q3-campaign.md).

- **Identities.** Binaries (with the peer's sibling dylibs), model, peer `build_info`, argv input files, harness sources and commit, Python and host are frozen at start and re-checked before every run and against every receipt. Any change is a terminal `IdentityDrift`.
- **Stages.** `n4` (primary, all four agents together), then the controls `n1`, `3+1`, `2+2` and `1+3`. Each stage runs one discarded warmup per arm per driver session, then Williams-ordered blocks: 5 to 20 blocks, stopping when every required makespan contrast has a 95% half-width ≤ 2.5 points.
- **Controls-only campaigns.** `--controls-of PRIMARY_VERDICT_JSON` runs only the control stages named in `--workloads`, as controls of that verdict of record (#369 amendment). `n4` and any stage already `Complete` in the record are never re-run. The record must be a `verdict.json` with a `Complete` primary; freeze it before binding. The family, host, Python and arm identities must equal the recorded campaign's: binaries, commits, model, cases, override contents, and the peer build. Harness sources and approval templates may differ, and both source maps are recorded. `verdict.json` is `ControlsOnly`, with `primary: null` and a `primary_of_record` field. `--rows` emits `control_of` rows: `Descriptive` effects of completed controls and `Failure` task rows of controls stopped by an experiment failure. The scoreboard renders them in their own section, never as a win or loss.
- **No-stock-arm campaigns (ADR-063 Q4-DS4-RACE).** `--no-stock-arm` runs without the stock arm, together with exactly one of `--stock-record VERDICT_JSON` or `--native-comparison`; `--stock-record` without `--no-stock-arm` or with `--peer-unavailable-evidence` refuses, and with `--no-stock-arm` so do `--stock-bin`, `--stock-commit`, `--stock-label`, `--stock-var` and `--controls-of`. `--stock-record` (deepseek4 only, exactly one `--family`) binds a same-artifact stock campaign on hf2q's own artifact by the paths and sha256 of its `verdict.json` and `campaign.json`. It refuses a record that is not a complete deepseek4 primary, that is a no-stock or native campaign itself, whose experiment binary is not this campaign's `--experiment-bin` (at launch and, through the frozen identities, before every run), or whose files changed since binding (freeze the record read-only first). The stopping rule waits on the peer; once the peer is unavailable or failed, the stage stops at once (`no_contrast`). The vs-stock effect, fairness, failures (a union) and thermal/memory validity (a conjunction) come from the record, and the rows cite it ("from the same-artifact record … on hf2q's artifact"). A missing or changed record makes the verdict `Pending`. The campaign of record: `q3_campaign.py --family deepseek4 --hf2q-case scripts/four_agent/q5_cases/deepseek4-ds4file.json --peer-case scripts/four_agent/q5_cases/peer-deepseek4-ds4file.json --no-stock-arm --stock-record <record verdict.json> --experiment-bin <candidate> --experiment-commit <40-hex> …`; every root command (the record, this campaign, the same-file ds4 comparison and the `--rows --of-record` merge) is in `docs/research/adr063-q3-campaign.md` "No-stock-arm campaigns".
- **Verdict.** `verdict.json` holds `Win`, `Loss`, `Inconclusive`, `Unavailable`, `Failed` or `Pending`, with effects, CIs and reasons. New v0.1.30 plans default to published v0.1.29 stock and freeze `stock_margin_ratio=0.95` plus `peer_margin_ratio=1.0`; reports preserve older plans' recorded thresholds. `--verdict DIR` recomputes with `--quality-verdict` (a Q1 paired manifest on the experiment binary) and `--patch-review`. `--rows DIR --evidence-root "$E"` prints F2 scoreboard rows (the legacy internal stock-baseline key remains `v0128_stock` for schema compatibility; use the plan's declared stock label as authority). `--rows DIR --of-record` with `--quality-gate REFERENCE=MANIFEST` (repeatable) and `--review FILE` prints a reviewed verdict of record for the F2 "Q3 verdicts of record" tier instead.
- **Failed runs (operator decision 2026-11-12, "strict on us, fair on them").** Any failed experiment run makes the verdict `Failed` at once and is never rerun. A stock, peer or Splash run with outcome `Fail` of kind `task` is kept, counted and rerun immediately in the same block position, at most twice; three failures in one position make that arm `Unavailable` (never `Failed`, never a Win), and it leaves the later blocks. Kind `task` is every failure the client reports after the release with no supervisor stop: the client aborts the run at its first failing agent, so the kind includes a client request, agent or tool deadline, and rerunning such a run works against the candidate, never for it. Nothing else is rerun: not a passing run however slow, and not an out-of-memory failure, memory stop, server exit, supervisor client timeout, unstarted or `Invalid` run, which keep their handling. The rule is frozen in the plan as `comparison_failure_policy` (`--comparison-reruns`, default 2). `--comparison-reruns 0` plans a new campaign under the earlier rule (no reruns; a peer or required-Splash task failure is `Failed`). A campaign planned before this change can only be resumed from the harness commit that started it: this change edits frozen harness sources, so resuming from a later commit is refused or ends the campaign as `IdentityDrift`. Speed is paired on passing runs only. `verdict.json` reports `failure_rule`, `discarded_runs` (receipt, reason, the failing agent's error, time to the abort; a failed run has no makespan), `arm_reliability` (attempts, every post-release failure by kind, failure rate with a Clopper-Pearson 95% interval, per arm) and a descriptive `rerun_sensitivity` per stage. Measured background, counted from the `campaign.json` records of the five Qwen3.6 gate campaigns of November 2026: task failures were stock 4 of 24 runs, the peer 1 of 22, Splash 1 of 20, and the experiment arm of that time 1 of 23; the peer ended `q4-qwen36-dflash2-release-gate-v2` at run 44, and the DeepSeek-V4 ds4-file gate needed four campaigns. The candidate gets no rerun, so establish its pass rate on the campaign's exact case before launching a gate campaign: a repeatable candidate passes that case every time or fails it every time (ADR-067's second combined candidate: 10 of 10 on Qwen3.6, the same 5,322 completion tokens in every run; control 9 of 10). The same holds for the stock arm: one that fails a case repeatably exhausts its reruns.
- **Failure disclosures on the scoreboard.** An exhausted stock arm cannot receive a stock Win label, even when earlier passing pairs retain a precise effect. Those descriptive effects remain visible. `--verify` re-derives the comparison-failure rule and counts from receipts and rejects missing, altered or fabricated disclosures.
- **Halting and resume.** A peer that cannot load or runs out of memory becomes `Unavailable`, and the remaining blocks run without it. `--peer-unavailable-evidence` declares this up front. An experiment task failure ends the campaign as `Failed`. A run that did not start halts the campaign, and `--resume` retries it.
- **Qwen3.8 mechanism (ADR-063 Q4).** New plans freeze `qwen38_mechanism` version 1 and the absolute 5.304 floor. Only Qwen3.8 may use explicit `--splash-unavailable-evidence` for its documented invalid Splash arm instead of requiring Splash parity; Qwen3.6 still requires it. `q3_report.py` reduces every passing measured n4 candidate position, excluding only preregistered warmups: sum of retained `accepted_rows` divided by sum of active lane-cycles. Each `Qwen DFlash2 verified window` DEBUG record is one lane-cycle; optional `stage timing` totals must agree. Capture that progress target on the timing case, without `MLX_PROFILE_CB`. A missing or changed log/receipt, candidate source/binary/model/case/workload mismatch, invalid count or result below 5.304 blocks `Win`. The verdict binds raw hashes and reports pooled counts plus each run's ratio. Retained rows include the bonus/terminal decision, not merely accepted proposals and not HTTP completion usage. Stock, valid-peer, quality, fairness and Q5 gates remain required. Old frozen plans and verdicts retain their old semantics.
  Substitution is limited to ADR-063's exact canonical Qwen3.8 target (SHA256 `cf0eb0103c1ffe7b3702670aa794a669bafbe328b95e892268305dd87c2c30d7`, 16810714976 bytes), n4 workload and pinned Splash source/configurations—not every future Qwen3.8 model or workload. Before any run, `q3_splash_evidence.py` independently reconstructs the complete invalid sweep with the existing `splash_sweep.select`/Q5 audits, validates retained case/actual client/fixture/workflow/source/model/readiness/configuration bindings, and freezes its raw client/parity/log inputs in `qwen38_splash_substitution`. Launch preflight checks the actual candidate artifact; the final report rechecks the same full binding. Junk, valid selections, absent/mutated raw evidence, another artifact/workload and unproved workload-source continuity refuse; no prose or hand-authored pass receipt can substitute. Historical source drift is not itself a semantic-change claim: review the exact byte-bound diff and raw request/workflow markers. A changed canonical first-stream release schedule remains a real evidence gap even with byte-identical initial requests; current matched evidence is required unless the continuity is independently established and reviewed.
  Source continuity has a closed whitelist of the exact pre/post-PR843 peer-only `qwen_n4_live_smoke.py` and `family_peer.py` byte hashes, whose changed readiness/attestation branches do not execute for hf2q/Splash. Unknown source changes and the older canonical stream-gating sources are not whitelisted. Actual archived turn0 requests must match the current canonical messages, workflow, tool schema, sampling and thinking controls, and every retained run needs its bound `PassedByteIdentical` prompt-parity post-oracle. Missing parity is not evidence of invalid quality. Frozen raw inputs also participate in the existing per-position identity-drift check, stopping before another model run when changed.
  Each inspected `client-approval.json` must match the **original** Q5 `--approval` path and `--approval-sha256`; its coordinator/source identities must agree with the original receipt inputs before any continuity whitelist is considered. Rewriting obsolete packet hashes cannot establish continuity. The parity validator reads the actual template, canonical requests and native renderings, rechecks all bound hashes and canonical-wire equality, requires coverage of **every archived request (including failed turns)**, and validates each oracle observation plus the current Rust oracle/handler/renderer source hashes. A marker/config digest alone is not proof.
  Approval `sources` use the production `resolve_set` basename keys; receipt `inputs` retain absolute paths. The exact coordinator argv path must be present in the receipt and match its basename-keyed approval digest. Every applicable source input is reconciled the same way, and duplicate input basenames refuse rather than choosing an alias. Tests generate source maps with the production producer.
  F2 records of these new plans carry a typed `qwen38_mechanism` contract/result/counts/binding summary. Record generation and `--verify` reuse the raw mechanism reducer and reject missing, forged or stale verdict results. The stock cell withholds `Win` for an unresolved/below-floor mechanism even when all stock effects, quality gates and reviews pass; counts/results/reasons remain visible. Historical plans without the frozen contract do not acquire this gate.
  Planning freezes the canonical experiment's empty/default `LOG_FILTER` as `hf2q=info,mlx_native=info,hf2q::serve::api::engine_qwen35::progress=debug` through the existing case override. Valid explicit/custom filters are preserved; an effective filter that disables or cannot prove DEBUG/TRACE progress, a case that does not forward the filter, or a nonempty `MLX_PROFILE_CB` is refused before any run. No product route flag changes, and stock is not given this experiment-only telemetry override.
- **Client phase plans.** The client takes `--phase-plan {1,3+1,2+2,1+3}`. `1` runs `agent-0` alone on the four-slot server. For `K+M`, every first-cohort agent completes unary turn 0 and publishes `barrier/<agent>.first-stream-ready.json` immediately before its first streamed request. The remaining M agents are then released to complete turn-0 prefill and publish the same bound marker. After every active agent is ready and the later cohort has had at least a one-second head start, one clock value in `stream-release-{1,2}.json` starts both cohorts' first streamed turns together. The Q2 audit binds both marker sets to turn-0 receipts, proves later prefill completed before the all-cohort stream release, and still requires observed four-agent decode co-progress. This replaces four measured triggers that were correctly rejected at width 3: all-first-decoded release; first-stream-send release; fixed half-turn-0 head start; and the latter's baseline block-5 recurrence.

| File | Role |
| --- | --- |
| `q3_campaign.py` | CLI and driver: plan, derived cases, schedule, runs, halts, resume, `--dry-run`, `--verdict`, `--rows` |
| `q3_identity.py` | Frozen identities, launch checks, identity diff |
| `q3_metrics.py` | Run outcome classification and per-run metrics from receipts |
| `q3_stats.py` | Williams sequences, paired log-ratio estimator, stopping rule, family verdict |
| `q3_report.py` | Stage effects, `verdict.json`, quality inputs, F2 rows |

## Fixed-count two-arm campaigns (ADR-065 B1)

`adr065_campaign.py` runs ADR-065 measurements from the checked-in campaign file `adr065/campaign-b1.json`, which names, per family, the official artifact and digest, the Q5 case, the approval template, the A/B block count, and the cooldown and run budget. It subclasses the Q3 driver: identities, warmups, settling, the Q2 run audit and resume are unchanged. Design and root commands: [docs/research/adr065-b1-campaign.md](../../docs/research/adr065-b1-campaign.md).

- **`baseline`** runs the phase-1 default binary (arm A only) for a fixed number of runs per workload. That binary is the main build named in the campaign file: source commit, sha256 and size, build receipt and mlx-native pin. **`build-receipt`** writes that receipt from a clean source checkout. **`ceilings DIR`** then writes `ceilings.json`: every run's per-slot p95 semantic TTFT and maximum SSE gap, and the largest value per workload over eligible runs (Pass, Q5 `CalibrationPass`, thermal valid), with the excluded runs listed.
- **`ab`** runs one binary in two arms. B's case differs from the family case only in `serve.env`, the kill switch. Odd blocks run A then B, even blocks B then A. The block count is fixed: 6, or 8/12/16/20 from a `pilot` named with `--pilot-of`. A failed run is kept and the campaign continues. The campaign waits 60 s before every load and halts for good when its attempts exceed the budget.
- **`analyze DIR --ceilings FILE`** writes `analysis.json`. Per stage it holds the paired log-makespan interval and the verdict (Loss, Win, Equivalent or Inconclusive). It also holds Q3's paired fairness regression test (worst-slot TTFT p95 and SSE-gap max, 1.025 neutral band), a per-run safety cap at 1.5 × the ceilings, the n1 control rule, completeness gates, and every run, failed and discarded ones included.

| File | Role |
| --- | --- |
| `adr065_campaign.py` | CLI and driver: plan from the campaign file, launch checks, fixed counts, cooldown, budget, ceilings and analysis files |
| `adr065_stats.py` | Interval, verdicts, ceilings, fairness checks, analysis document (pure) |
| `adr065/campaign-b1.json` | The predeclared B1 campaign file |

## Q2 adversarial controls and run audit

`q2_run_audit.py` re-derives a settled four-agent run from its raw client evidence. Both campaigns call `check_run` on every claimed Pass and turn a contradicted claim into a terminal `Invalid` with the reason. It does not trust the coordinator's status, makespan or timing fields. It checks:

- that every archived `turn-N/request.json` and `response.bin` matches its receipt hash and size, and that the request is the canonical wire;
- each response, replayed through the actual parser, against the receipt usage and event counts;
- v3 timing, recomputed;
- request lineage, plus unique response ids across all agents and turns;
- assistant output for another agent's identity sentence;
- the scoring, by re-running the coordinator `aggregate`;
- owned cleanup;
- the makespan, recomputed from the release and completion clocks;
- phase-cohort membership and triggers;
- client-observed co-progress width.

The co-progress width is the largest set of agents whose streamed requests stay active together: each request runs from its first to its last progress frame (`progress_event_monotonic_ns`, any SSE frame that grew reasoning or semantic output), and the set needs a common window that either lasts at least half of the shortest member's active interval or holds at least three progress frames of every member. No frame alternation is required, so low-frame bursty streams such as hf2q Gemma qualify. Overlapping HTTP lifetimes alone count for nothing. Q3 requires every active agent to be co-active at some point: 4 for `n4` and for `3+1`, `2+2` and `1+3` (the later cohort only exists after its release, and the earlier cohort must still be running then), and only agent-0 for `n1`. A serialized service, or one capped below four slots, is rejected. The width is a client-side lower bound. Physical batch membership and pure prefill/decode phases come from the server phase trace (`f2_trace.py`).

`q2_fake_service.py` is test support only: a model-free OpenAI-compatible loopback service whose fault table injects:

- role-only and reasoning-only SSE;
- an empty final summary;
- wrong or truncated tool arguments;
- reused tool-call or response ids;
- foreign identity text;
- silent truncation (8192 completion tokens under a non-length finish), an inflated output allowance and a `length` finish;
- cache and usage lies;
- a swapped model;
- known delays, and a bursty four-frame stream like hf2q Gemma's;
- one-request-at-a-time serialization, or a cap of N slots.

`test_q2_adversarial_controls.py` runs the control matrix. The live controls use four real client processes, the receipt and summary forgeries go through the audit, and the false wins go through the actual Q3 and quality drivers. Each test asserts the rejection reason. The matrix, live results and the boundary of what client evidence can prove are in [docs/research/adr063-q2-adversarial-controls.md](../../docs/research/adr063-q2-adversarial-controls.md).

| File | Role |
| --- | --- |
| `q2_run_audit.py` | Settled-run audit used by `q3_campaign.py` and `quality_campaign.py` |
| `q2_fake_service.py` | Model-free fake service, honest-run fixtures and live four-process driver (tests only) |
| `test_q2_adversarial_controls.py` | Wire, audit, live-concurrency, injected-delay and campaign controls |

### Q2 raw-cohort certification (`q2_manifest.py`, `q2_certify.py`)

`q2_manifest.py` hashes the retained files of one cohort into `hf2q.q2.cohort.v1`; `q2_certify.py` replays and validates them against an externally frozen `hf2q.q2.expected-plan.v1`. Without an independent QE attestation the best result is `PendingIndependentQE` (exit 2); a hash-bound `hf2q.q2.qe-verdict.v1` that names the exact manifest and auditor sha256 makes it `Qualified` (exit 0). A refused cohort gets a `Rejected` certificate with the reason (exit 2). Certificates are create-new and never inside a Git tree.

- **Inputs.** `server_receipt` and `readiness` are the files `q2_traced_run.py` (or the F2 operating90 supervisor) writes (`receipt.json` with `protocol_complete`/`final_verified`/`cleanup_proved` and a cleanup list; `readiness.json` with `health` and `runtime`). The q5 calibration receipt and its separate `readiness-N.json` files are not certifiable inputs.
- **Server phase trace.** The JSONL file `hf2q serve` writes under `HF2Q_PHASE_TRACE_CONFIG`, one record per line. Its size bound is its own header's metadata quota (`f2_trace.metadata_total_limit`: 256 MiB, or 2/8 GiB for the declared native capture profiles). Each line is at most one trace event (64 KiB). The file is streamed record by record on every pass, and each pass re-checks its frozen sha256, so a multi-GB trace is never loaded whole.
- **`trace_scenario`** (in the expected plan): the `hf2q.f2.trace-expectation.v1` keys `f2_trace.validate_trace` reads (`schema`, `run_id`, `config_sha256`, and when used `metadata_budget_profile`, `forward_witness_manifest`, `forward_demand_policy`), plus the frozen window: `composition`, `arrival_ns` and `population_policy`. `population_policy` is required, with no default: `ready_now_v1`, `forward_demand_v2` (the Q2 item 4 policy) or `queued_forward_demand_v3`. It is passed to `f2_trace.qualify_window` unchanged.
- **Engines.** Only hf2q cohorts carry the server phase trace, so `engine_kind` `peer` is refused (`peer cohort has no hf2q server phase trace: never Q2-certifiable`) and every native engine kind of the `native_peers` registry (ds4, TensorFold) is refused (`closed engine family`). Peer agents can still be dry-audited with `q2_certify.audit_agent`; native-engine runs are audited by `q2_run_audit.py` with the arm's AUDIT module.

`test_q2_certify.py` runs a synthetic N1 cohort (a fake-service agent, stub compile/test receipts, a synthetic native trace) through `q2_manifest.assemble`, `certify_cohort` and `main`, with the refusal reasons and the JSONL trace bounds.

### Q2 traced cohort (`q2_traced_run.py`, `q2_traced_freeze.py`)

`q2_traced_run.py` runs one supervised attempt of a four-slot case on a given hf2q binary with `HF2Q_PHASE_TRACE_CONFIG` set. The default case is `q5_cases/qwen38.json`; `--case q5_cases/deepseek4-ds4file.json` and the other DeepSeek-V4 cases also work. The case's family selects the predeclared witness manifest, i.e. the actual-input sources that family's engine publishes:

- `qwen38`: `qwen35.greedy.actual_tokens`, `qwen35.forward.actual_tokens`, `qwen35.joint_decode.actual_slot_rows`.
- `deepseek4`: `deepseek4.sorted_cache_lane`, `deepseek4.prefill.actual_cooperative_lane`, `deepseek4.prefill.actual_cooperative_pack`, `deepseek4.prefill.actual_cache_span`, `deepseek4.scalar_verifier`.

Readiness requires no vision projector for every family; `/hf2q/v1/runtime` reports it for all of them. Only a case that declares `artifact.text_only_locator` (Qwen3.8) gets the hard-link locator; other cases serve their model path. `q2_traced_freeze.py` (`plan` and `windows`) and q2_certify accept Qwen3.8 traced runs only: scoring DeepSeek-V4 or Gemma windows waits for the F1 multi-owner-epoch rule (ADR-063, Q2 v3). DeepSeek-V4 traces are read with `f2_trace.validate_trace` and `q4_trace_attribution.py`. Their `model_sha256` is the case's declared digest, so cite the full-file digest receipt for it, not a conversion receipt. `--population` is `n4` (the canonical release of all four agents) or a Q3 control (`n1`, `3+1`, `2+2`, `1+3`, passed to the client as `--phase-plan`). It reuses the Q5 preflight, memory sampler, stop latch and owned-group cleanup. It never retries.

- **One identity.** `--identity` is the eight-key q2_certify identity. Before launch it must match the binary sha256, the build receipt (`source`, `sha256`), the client approval template sha256 (`profile_sha256`), the model's conversion-receipt sha256 and the mlx-native pin in `<server_source>:Cargo.lock`. At readiness, the served tokenizer and template sha256 and the server pid must match too.
- **One run id.** The run id is `q2t-<output directory name>`. The client approval and `native-config.json` both carry it, and the trace header must repeat it.
- **Trace.** `native-config.json` uses `native_command_capture_v3`: server budget 6 GiB, client budget 128 MiB, 8,000,000 native events, 16 MiB native metadata, a fresh control nonce and the `target_input_rms_norm` witness manifest. There is no `forward_demand_policy`. The worker-checked arm ACK is read back before the client starts. After cleanup, the trace must end with `end` (`error` null, `dropped_events` 0).
- **Outputs.** The run writes `receipt.json` (`hf2q.q2.traced-run-receipt.v1`, status `TracedCohortCompleteAwaitingQ2Certification` or `FailedOrHeld` with the reason), `readiness.json` (`{health, runtime, readyz}`), `native-arm-readback.json` and `samples.jsonl`. Every active agent's compile receipt and both test executables are read back through `q2_manifest.test_group` and listed under `retained_test_executables`. The client never deletes them. Exit 0 complete, 1 failed or held, 2 refused before launch.

`q2_traced_freeze.py plan` freezes the expected plan and manifest input of an `n4` run. Its window is `(4,0)` at `barrier/release.json`, and the `--population-policy` is recorded in `trace_scenario`. `q2_traced_freeze.py windows` validates the trace once and qualifies each pre-registered window of any population offline: `n4` `(4,0)` at the release and `(0,4)` at the last agent's first turn-1 decoded delta; `n1` `(1,0)`/`(0,1)` likewise; `3+1` `(1,3)`, `2+2` `(2,2)` and `1+3` `(3,1)` at `barrier/release-2.json`. Arrivals are client CLOCK_MONOTONIC instants minus the trace header origin, so they are fixed before any trace body is read. n1 and phase-plan runs are not q2_certify cohorts. `test_q2_traced_run.py` covers the argument, identity, readiness, readback, cleanup and run-id checks.

### Q4-TRACE joint-decode witness (`q4_trace_verdict.py`, `q4_trace_overhead.py`)

The traced-run witness manifest lists `qwen35.joint_decode.actual_slot_rows` beside the two serial Qwen sources (so new runs have a new `config_sha256`). A Qwen joint ordinary decode forward publishes one `forward_input` for that source, one per packed row in matrix order, with `padding_rows` for the owner-less rows of the padded `mul_mv_ext` width (4). Its first DeltaNet pre-norm is the forward's one `forward_witness` with the physical row count. A `forward_input_end` (`scope_watermark`, `end_monotonic_ns`) closes the forward before the per-lane sampling and MTP catch-up of the same epoch. `f2_native_trace.py` binds each joint input to its `joint_ordinary_decode` transaction by record order, with an epoch freshness check at the input and an epoch consistency check at the first following scope. It reports the joint witnesses only under `joint_ordinary_decode` (`transactions`, `witnessed`, `unwitnessed`, `width_histogram` keyed `logical<N>_pad<M>`, and per forward the `forward` and `settle` command spans and `epoch_span_ns`) plus `unmapped_by_operation`. They never enter `submissions`, so every Q2 v2 window and `operator_shared_batch4_observed` are unchanged; under a policy without the joint source the report keys are unchanged. The queued-demand policy still admits only the serial sources, so a queued config naming the joint source is refused.

- `q4_trace_verdict.py acceptance WINDOWS` applies the bound predicate (`unmapped_operator_attempts == 0`, no unwitnessed joint transaction, `witnessed == transactions > 0`) to a `q2_traced_freeze.py windows` output; exit 1 when it fails.
- `q4_trace_verdict.py isolation TRACE --windows WINDOWS [--all-compositions]` runs `f2_trace.qualify_window` on the trace and on its pre-hook shape (joint `forward_input`, `forward_witness` and `forward_input_end` dropped, joint Known scopes relabelled `OpaqueAuxiliary`, joint source removed from the header policy) for `ready_now_v1` and `forward_demand_v2`; every result must be identical.
- `q4_trace_verdict.py classify --t1-o1 J --g1 pass|fail --t0-o0 J --o1-o1d J [--repeat J --repeat-observer J]` applies the pre-registered exactness rule of the design (§5.2, amendment 1) to `q1_decision_policy.py transcripts` outputs. Rows, in order: `HookAttributable` (G1 fail), `Exact`, `ScheduleNondeterministic` (the untraced hook binary diverges run to run, O1 vs O1′), `ObserverAttributable`, then `Unresolved`. After `Unresolved`, the repeat (T1′ O1″ with T0′ O0′) gives `ScheduleNondeterministic`, `ObserverAttributable` or `HookAttributable`.
- `q4_trace_overhead.py T1_TRACE T0_TRACE [--left-windows W] [--left-summary S --right-summary S]` identifies joint epochs in both arms by the first scope after each joint transaction and reports, per logical width, the epoch span (first `Created` to last `CheckedDrain`) median and p95 with bootstrap 95% CIs of the deltas, record counts by kind and trace bytes. Optional: T1's forward/settle split and the descriptive makespan delta.

- **GPU timestamps (ADR-063 Q4-TRACE-GPU-TIMING, opt-in).** `q2_traced_run.py --gpu-timestamps` adds `native_observer.gpu_timestamps: true`, which changes `config_sha256` only when set. mlx-native's per-command GPU timing stream then lands as `native_gpu_timing` records, in the same ordered queue as the native events. With it come one `joint_chain_plan` record (the joint forward's command plan) and a paired host clock sample in `native_arm_ack` and `native_final`. `f2_gpu_timing.py`, used by `f2_native_trace.py`, validates the records:
  - a closed schema with reason-to-cause rules;
  - streaming order: after a status-4 drain, before `Dropped`, exactly one per command;
  - clock-free bounds: per command against its host submit-to-drain bracket, per epoch against its host span, each with a tolerance;
  - timing records are counted in the native event total.

  It reports `gpu_timing` under the flag only. `q4_trace_attribution.py` then adds per-epoch GPU busy time and bubbles, per-chain GPU time for plan-matching joint epochs (others count as `chain_map_refused`), and a launch time bounded by the clock pairs. Design: [docs/research/adr063-q4-trace-gpu-timing-design.md](../../docs/research/adr063-q4-trace-gpu-timing-design.md). Tests: `test_f2_gpu_timing.py`, `test_q4_trace_attribution.py`.
- `q4_trace_attribution.py TRACE [--windows W]` attributes one traced run by phase and by native pipeline. Each transaction's epoch is the epoch of the first scope after it. For joint decode, by logical width, it reports the forward/settle split at the end marker. Per epoch it reports host encode span, completion tail and epoch span. Per pipeline it reports dispatch counts by phase, grid shapes and the first site in a joint forward. GPU time per kernel or per command, and pipeline names, are not in the phase trace; the output says so.

Design: [docs/research/adr063-q4-trace-design.md](../../docs/research/adr063-q4-trace-design.md). Tests: `test_f2_native_trace_joint.py`, `test_q4_trace_overhead.py`, `test_q4_trace_attribution.py`.

### ADR-065 E1 stage attribution (`adr065_stage_profile.py`)

Run each family twice with the same source-stamped binary and Q5 case: `HF2Q_ADR065_STAGE_PROFILE=wall` for the normal graph's complete-round wall control, then `HF2Q_ADR065_STAGE_PROFILE=1 MLX_PROFILE_CB=1` for diagnostic stage splits. Wall records stay in memory until HTTP work drains at graceful shutdown, so receipt output cannot change cohort formation or request decisions. Profile mode deliberately commits and waits at category boundaries. The server emits one `[ADR065_STAGE_PROFILE_JSON]` closed-schema record per complete Qwen3.8, DeepSeek-V4 or Gemma 4 round. GPU categories are projections, DeltaNet conv/GDN, KV write, attention, FFN/MoE, head, MTP draft/catch-up and Unknown. CPU categories are logit readback, host selection, rollback, per-row arena setup and host gap. DeepSeek records scratch release/reallocation events. Unknown labels are retained and excluded from decisions. Unset changes neither command-buffer topology nor output.

`adr065_stage_profile.py --pair FAMILY CONTROL PROFILE PREVIOUS_DEFAULT [--pair ...] [--output REPORT.json]` requires passing Q5 receipts with proven cleanup, the same artifact and same control/profile binary, exact arm environments, and ExactTranscripts between the wall control and previous-default run. It reports category totals by route and width, known/Unknown GPU shares, profile/control complete-round median distortion and Q5 makespan distortion.

### ADR-065 E3 shadow acceptance (`adr065_shadow_acceptance.py`)

Set `HF2Q_ADR065_SHADOW_DRAFT=1` with `HF2Q_QWEN_SPECULATION=off` for the diagnostic arm of a Qwen3.8 four-agent run. Only lanes in an actual joint group propose. Request-history lookup and MTP K3 run counterfactually; MTP draft cache rows are discarded and capture is disarmed before the ordinary target forward. The server emits one `[ADR065_SHADOW_DRAFT_JSON]` record when a proposal mismatches, reaches its full depth or is censored by request completion.

`adr065_shadow_acceptance.py SERVER_LOG... [--output REPORT.json]` validates the closed records and reports accepted-prefix histograms (0–3) by proposer, slot, cold/warm turn type and context bucket, plus the share with no grammar/repetition/forced-thinking/tool-trigger transform and proposal wall cost. Censored proposals are counted but excluded from histograms. Qualification compares the diagnostic arm's served transcripts with an otherwise identical off arm.

### ADR-065 E4 critical path (`adr065_critical_path.py`)

Set `HF2Q_ADR065_CRITICAL_PATH=1` for retained Qwen3.8 Q5 runs. The server emits one `[ADR065_CRITICAL_PATH_JSON]` interval for every prefill slice and joint or solo decode turn on `CLOCK_MONOTONIC`; decode records carry every lane's slot and counterfactual verify eligibility. The observer is exact-value opt-in and otherwise does no timestamp call or allocation.

`adr065_critical_path.py Q5_RUN... [--output REPORT.json]` joins those server intervals to the coordinator's per-turn monotonic timestamps and prompt/cache token counts. It validates passing Q5 receipts and cleanup, derives aggregate queue-depth intervals and every per-agent idle/tool gap, partitions baseline makespan with the precedence engine work → queue → tool gap → idle/unattributed, reports joint widths, and computes $f$ as joint duration weighted by the eligible-lane fraction divided by baseline makespan. Requests with the same prompt/cache signature remain one queue cohort rather than receiving an invented agent-to-slot assignment. Its 95% interval treats each retained run as one independent cluster.

### ADR-065 E5 DeepSeek expert union (`adr065_deepseek_expert_union.py`)

Set `HF2Q_ADR065_EXPERT_UNION=1` for a DeepSeek-V4 four-agent diagnostic run. Width-2 through width-4 joint steps blit-copy each layer's sanitized routed ids into one per-step buffer and read it after the existing pipeline drain. The observer emits one `[ADR065_EXPERT_UNION_JSON]` record per step with hash/score routing class, unique-expert counts and exact routed weight-byte counterfactuals; it adds no synchronization.

`adr065_deepseek_expert_union.py SERVER_LOG... --require-width 2 --require-width 3 --require-width 4 [--output REPORT.json]` validates the closed schema and byte arithmetic, then reports per-width/per-layer unique-expert histograms and naive-versus-unique routed-byte reductions separately for hash and score layers.

## F2 scoreboard rendering

`f2_scoreboard_render.py` renders [docs/research/adr063-f2-scoreboard.md](../../docs/research/adr063-f2-scoreboard.md) from the checked-in rows manifest `docs/research/adr063-f2-scoreboard-rows.json` (schema `hf2q.f2.scoreboard-rows.v1`) plus any `f2_scoreboard_cli.py` outputs. Only those fixed-six outputs can produce Qualified F2 primary results; manifest rows are Descriptive, NegativeResult or Failure receipts and cite `$E/...` receipt paths and extraction keys, never absolute local paths. `--verify` re-reads every Verified row from its receipt and refuses drift:

```sh
python3 scripts/four_agent/f2_scoreboard_render.py --rows docs/research/adr063-f2-scoreboard-rows.json \
  --evidence-root "$E" --verify [--scoreboard qwen38="$E/<run>/scoreboard.json"] \
  --output docs/research/adr063-f2-scoreboard.md
```

**Q3 verdicts of record** (`f2_q3_tier.py` records, `f2_q3_view.py` markdown; F2 closure option B) render above the Descriptive wins, one line per family, from a group `q3_record` and its `q3_of_record` rows (`q3_campaign.py --rows --of-record`, see [adr063-q3-campaign.md](../../docs/research/adr063-q3-campaign.md) "Outputs").
- **Each line shows:** the Q3 verdict; the makespan effect of `hf2q <commit8>` vs v0.1.28 stock; the task-makespan sentence vs the peer (X = 1 − faster/slower on the slower arm's time; a native-engine statement for an Unavailable family); worst-slot TTFT p95 and SSE-gap max ratios; the quality gate per reference and any pending patch reviews; the campaign status with its halt, precision shortfall and measured/unmeasured control stages; and the verdict and review references. A table below gives token volumes and output rate per arm.
- **SSE gaps:** against the peer they are shown as not comparable (different event granularity). One the verdict could not estimate is shown as not measurable and does not gate.
- **Win:** appears only vs stock, and only when the stock contrast, stock fairness, stop, thermal, memory and patch-review conditions hold and the required quality gates (stock plus the peer, or the native stand-in when the peer is unavailable) passed. Otherwise the line lists the gating reasons.
- **Placement:** these rows never enter the comparison, win or gap sections. The record's completed controls render in the Q3 controls section. Validation refuses a row outside the record that cites its receipts, such as the same campaign's default fragment.
- **Extraction:** lives in `f2_rows_extract.py` (`median_of` takes the median of one extract per item, for example per run receipt). `--verify` also re-derives every `q3_record` from its receipts.

## C5 warm frontend timing

`c5_frontend_summary.py` reads `server.stderr` files from runs whose server had `HF2Q_FRONTEND_TIMING=1` and prints a `hf2q.c5.frontend-summary.v1` JSON per family: handler frontend work (render, tokenize, stable-prefix render/tokenize/match, probe render, budget markers, constraint compile, overflow rewrite) against warm semantic TTFT, with the ADR-063 C5 10% gate verdict (`material`, `not_material` or `unmeasured`). The measurement plan and root commands are in [docs/research/adr063-c5-warm-frontend.md](../../docs/research/adr063-c5-warm-frontend.md).

```sh
python3 scripts/four_agent/c5_frontend_summary.py "$RUN/server.stderr"
```

## S3 cancel smoke and joint row widths (ADR-063 S3: S-C1, S-C2)

`cancel_smoke.py run` is a client for an already running hf2q server. It replays four recorded requests, `agent-N/turn-K/request.json` (default turn 2) from a four-agent run's `client/` directory, as four concurrent streams. Each request is sent verbatim except that `stream` is forced to `true` with `stream_options.include_usage`, and its `model` must equal `--model`.

**Cancel pass.** The client closes the `--cancel-agent` stream (default `agent-0`) once it has received `--cancel-after-events` semantic events (default 16: deltas carrying content, reasoning or tool-call text). It closes only while each of the other three streams has at least one event and no `finish_reason`. If that window never opens, the run is `CancelSmokeInvalid`: no claim either way; pick a longer victim or a smaller K.

**Control pass** (`--no-control` skips it). The same four requests run again without a cancel. All four completing shows that the cancelled slot was released.

**`CancelSmokePass` requires all of the following:**
- The three survivors end with valid SSE: HTTP 200 `text/event-stream`; one choice at index 0; a `stop`, `tool_calls` or `length` finish; usage with a consistent total; `[DONE]` last; no error frame or `finish_reason: error`. Tool calls need dense indices, an id, a name and JSON-object arguments, and `tool_calls` is the finish reason exactly when calls exist.
- `/metrics` `hf2q_sse_cancellations` rises by exactly 1 in the cancel pass and by 0 in the control pass.
- The last joint decode turn the server logged before the close has width ≥ 2.
- The run window of the server log has no `ERROR` or `poison` lines, and `/readyz` is ready afterwards.
- Every control-pass stream is valid.

**Reported, not gated.** `control_comparison` records whether each survivor's output (content, reasoning, finish reason, tool-call names and arguments; ids excluded) equals its control output. It also records whether the victim's partial output is a prefix of its control output. Exact equality is expected on bitwise or cohort-invariant routes. The control runs on caches warmed by the cancel pass, so a difference needs diagnosis before it counts against the route.

**Row widths (S-C2).** Width is `lanes` for DeepSeek-V4 and Qwen MTP, `rows` for ordinary Qwen joint decode, and `active_lanes` for Qwen DFlash2, taken from the corresponding per-turn progress line. The receipt histograms them for the whole run, the cancel pass, the part after the close and the control pass. A DeepSeek-V4 turn runs up to `budget` lockstep steps, so `budget_steps_by_width_upper_bound` is an upper bound: lanes that finish mid-turn narrow later steps. `cancel_smoke.py widths --family F --server-log LOG` prints the same histogram for any log, such as a canonical four-agent run.

**Debug lines need `LOG_FILTER`.** hf2q ignores `RUST_LOG` when `-v` is given, and the family launchers pass `-v`. So no retained run has these lines. `serve_deepseek4_opencode.sh` and `serve_qwen36_opencode.sh` (which `serve_qwen38_opencode.sh` execs) take `LOG_FILTER=<filter>`: it replaces `-v` with `RUST_LOG=<filter>`. Empty or unset keeps `-v`. `deepseek4.json` and `qwen38.json` declare `LOG_FILTER` with an empty default; the cancel cases default it to the family's debug filter.

**Receipt.** `<output>/summary.json`, schema `hf2q.s3.cancel-smoke.v1`, with `status`, `reasons`, per-pass per-agent results, the close point (server-log offset and survivor event counts), counter deltas, joint turns around the close, histograms and the comparison. Per-agent request, raw SSE and assembled output are written under `<output>/{cancel,control}/agent-N/`. The exit code is 0 only on `CancelSmokePass`.

**Q5 contract.** The cancel cases reuse the canonical case's launcher, environment, readiness and memory supervision. The client:
- runs with `cwd` at the run directory;
- reads `{OUT}/server.stderr`, which the supervisor writes;
- writes `{OUT}/client/summary.json`, whose `success_status` is `CancelSmokePass`.

There is no client approval or barrier: the client runs no tools, no cargo and no sandbox, and releases its four streams together itself. A cancel run is a calibration-kind Q5 run, so it needs `--negative-control-receipt` and no `--admission-receipt`.

Qwen3.6 C2 cancellation cases replay a completed declared repair-turn workload rather than granting tools or repair cycles to the replay client. Q5 admits only the canonical `cancel_smoke.py run` invocation with the matching family/depth, recorded-client binding, predecessor warmup and control pass. Before replay, the client verifies each source agent's completed `repair_turns=1` summary and the selected request hashes; ordinary Qwen3.6 C2 coding cases still require the explicit repair-turn grant.

Root commands, one family at a time, from the repository root of the binary under test (`E`, `Q5_ROOT` and `NC_RECEIPT` as in the Q5 commands):

```sh
# DeepSeek-V4: S-C1 cancel smoke plus S-C2 widths
HF2Q_Q5_HF2Q_BIN=/abs/target/release/hf2q \
HF2Q_Q5_MODEL=/abs/DeepSeek-V4-Flash-0731-hf2q-deepseek4-agentic-q2.gguf \
HF2Q_Q5_RECORDED_CLIENT="$E/q5-deepseek4-final-20261030T051035Z/client" \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/cancel-deepseek4.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/s3-cancel-deepseek4-$(date -u +%Y%m%dT%H%M%SZ)"

# Qwen3.8
HF2Q_Q5_HF2Q_BIN=/abs/target/release/hf2q HF2Q_Q5_MODEL=/abs/Qwen3.8-27B-vanilla.gguf \
HF2Q_Q5_RECORDED_CLIENT="$E/q5-qwen38-final-20261030T051303Z/client" \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/cancel-qwen38.json \
  --negative-control-receipt "$NC_RECEIPT" \
  --output "$Q5_ROOT/s3-cancel-qwen38-$(date -u +%Y%m%dT%H%M%SZ)"

# S-C2 on the canonical four-agent workload: the family case with the trace arm, then the histogram
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
HF2Q_Q5_LOG_FILTER='hf2q=info,mlx_native=info,hf2q::serve::api::engine_deepseek4::progress=debug' \
HF2Q_Q5_MODEL=/abs/DeepSeek-V4-Flash-0731-hf2q-deepseek4-agentic-q2.gguf \
HF2Q_Q5_CLIENT_APPROVAL_TEMPLATE=/abs/deepseek4-client-approval.json \
  python3 scripts/four_agent/q5_calibration.py scripts/four_agent/q5_cases/deepseek4.json \
  --negative-control-receipt "$NC_RECEIPT" --output "$Q5_ROOT/s3-trace-deepseek4-$STAMP"
python3 scripts/four_agent/cancel_smoke.py widths --family deepseek4 \
  --server-log "$Q5_ROOT/s3-trace-deepseek4-$STAMP/server.stderr"
# Qwen3.8: q5_cases/qwen38.json with HF2Q_Q5_LOG_FILTER='hf2q=info,mlx_native=info,hf2q::serve::api::engine_qwen35::progress=debug', then --family qwen38
```

Standalone, with a server the root starts itself, the client needs only the base URL, the model id and the server's stderr file:

```sh
LOG_FILTER='hf2q=info,mlx_native=info,hf2q::serve::api::engine_deepseek4::progress=debug' \
MODEL=/abs/DeepSeek-V4-Flash-0731-hf2q-deepseek4-agentic-q2.gguf PORT=18240 MAX_SLOTS=4 \
KV_CACHE_BUDGET_BYTES=8589934592 MAX_COMPRESSOR_USED_GIB=16 HF2Q_BIN=/abs/target/release/hf2q \
  scripts/serve_deepseek4_opencode.sh --ctx 262144 2> "$RUN/server.stderr" &
# after http://127.0.0.1:18240/readyz reports ready:
python3 scripts/four_agent/cancel_smoke.py run --base-url http://127.0.0.1:18240/v1 \
  --model 'DeepSeek V4 Flash 0731' --family deepseek4 \
  --requests "$E/q5-deepseek4-final-20261030T051035Z/client" \
  --server-log "$RUN/server.stderr" --output "$RUN/client"
```

Model-free controls are in `test_cancel_smoke.py`. A loopback fake server streams SSE, counts write failures as cancellations and logs joint turns. The tests check:
- the pass path;
- survivor error finishes and malformed tool arguments;
- a missed window;
- an uncounted cancel;
- a missing trace;
- a divergent control (reported, not gated);
- that the case argv matches the CLI.

## Frozen upstream trained-draft reference bindings

`family_peer.py` accepts explicitly source-bound `draft-mtp` and
`draft-dflash2` reference launches. Both require the actual supervised
executable/argv/PID/endpoint and frozen binary/library identity. The coordinator
then checks the hashed raw replies: each transport must provide valid draft
counters and nonzero drafted/accepted totals across both unary and SSE.
Loading a drafter or reporting sampler metadata does not qualify the arm.

Resource-fork sidecars are excluded only when paired with an existing payload
and identified by AppleDouble magic. A filename prefix alone cannot exempt an
unlisted native library from identity checks.

For a newly supported driver, freeze the exact eligible trained checkpoint and
converted reference artifact, then prove current task/memory validity and
include it in best-valid configuration selection. A historical no-speculation
winner is not automatically current best. These are benchmark-only adapters;
they do not activate external inference in hf2q or establish release parity.


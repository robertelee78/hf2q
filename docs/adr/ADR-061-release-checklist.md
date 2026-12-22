# ADR-061: Release checklist: crate, website, and real use

- **Status**: accepted (owner approval in session, 2026-10-07); not yet implemented
- **Reviews**: GLM-5.3 via OpenCode, 2026-10-07: SIGN-OFF WITH NOTES, all ten
  notes applied; record in `docs/research/adr061-review-2026-10-07/`
- **Date**: 2026-10-07
- **Updated**: 2026-12-22 — exact-shipping-artifact acceptance for every standalone release from v0.1.38 onward per ADR-066 Q7/Q8; design review precedes implementation. The crates.io channel carries source identity and the layout-independent native fix, not acceptance of a user-compiled binary.
- **Deciders**: Robert E. Lee (product owner)
- **Tags**: release, crates.io, hf2q.us, qualification
- **Related**: ADR-045 (distribution and `hf2q update`), ADR-058 (release
  tiers), hf2q.us `docs/release-activation.md`

The key words MUST, MUST NOT, SHOULD, and MAY are to be interpreted as
described in RFC 2119.

## Context

A release from this repository has three places users get hf2q from:
the GitHub Release, crates.io, and hf2q.us (which serves the stable record `hf2q update` reads and redirects
the `install.sh` one-liner to the versioned GitHub release asset). v0.1.21 reached only the first. The crate
upload was rejected for size (12.28 MiB against the 10 MiB cap) and
nobody updated hf2q.us, so `hf2q update` could not see the release for 26
days. Separately, the GLP and GCD features in v0.1.21 were never used the
way a user would use them before release, and the owner has since seen
`hf2q chat` hard-lock during decode on the 0.1.21 binary.

Nothing here needs new automation. It needs one checklist that is followed
every time.

## Decision

### D1. `docs/RELEASING.md` is the release checklist

Every release MUST follow it. It has three steps:

1. **Bump and check the crate fits.** Set the new version in `Cargo.toml`
   and refresh `Cargo.lock` on main, then run `cargo package --locked` and
   confirm `target/package/hf2q-<version>.crate` is under 10 MiB.
2. **Accept and release the same candidate.** For every standalone release
   from v0.1.38 onward, first build/sign the sealed standalone candidate.
   Exercise that exact signed executable through the bounded affected-model
   semantic and tool/continuation checks (or the default model named in
   `docs/RELEASING.md` when no specific model is affected), then obtain
   independent acceptance
   bound to its hash. Publication consumes those same bytes and their verified
   evidence; it MUST NOT rebuild after functional proof. Missing, failed or
   mismatched evidence refuses promotion, and `release.yml` itself enforces
   the receipt so a direct workflow dispatch cannot bypass `release.sh`.
   The same-executable guarantee applies to the standalone, `install.sh` and
   `hf2q update` channels; crates.io users compile their own binary and
   receive source identity plus the layout-independent native fix, not
   functional acceptance of their build. Signing, notarization, installation
   and publication-integrity checks remain mandatory. The crates.io credential
   preflight remains in the Release workflow. If a step fails, the release
   MUST NOT be un-drafted by hand; fix and requalify as applicable.
3. **Update the website.** In hf2q.us, follow `docs/release-activation.md`
   for the new version and deploy.

A release is done when the exact accepted standalone bytes are published to
the GitHub Release and `hf2q.us`, the crate is published with source identity,
and a machine on the previous version runs `hf2q update` and gets the new one,
`cargo install hf2q` installs the source, and a fresh `$HOME` install via
`curl -fsSL https://hf2q.us/install.sh | sh` followed by `hf2q --version`
reports the new version. Functional acceptance of a user-compiled crates.io
binary is not claimed.

The full ad hoc QE playbook (D2) is not a step of this checklist. The bounded
exact-artifact semantic acceptance above is a distinct release requirement,
not an exhaustive QE or performance campaign. Ordinary push/PR CI remains
lightweight. A changed executable requires new functional acceptance even
when its source tree and dependency versions match an accepted build.

### D2. Ad hoc QE playbook: the product used as a user would

`docs/qe-playbook.md` is a hands-on QE process that agents run ad hoc, when
the owner asks, against whatever build the owner names. The full playbook is
not a release step and MUST NOT become a CI gate, a workflow step, or a
required check; ordinary CI stays simple and fast. D1's bounded exact-artifact
semantic acceptance is a separate requirement, not this full playbook.
The playbook MUST be written so an agent can follow it
from a single request such as "run the QE pass on this build". Its output is
a short written record: what was run, with which binary and model files,
what happened, and anything that felt wrong even if it did not fail.

The playbook covers at least these journeys, and grows whenever a user-facing
bug escapes:

- **J1 Install.** Fresh `$HOME`: run the candidate's installer, then
  `hf2q setup --accept-defaults`, `hf2q doctor`, `hf2q --version`.
- **J2 Chat.** `hf2q chat` with a real local model: a very short first
  message, ten or more turns, and one reply of 512 or more tokens. Note time
  to first token and decode speed. Any pause over a minute is a failure.
- **J3 Agentic coding.** `hf2q serve` with OpenCode on a small coding task
  that needs tool calls and tool results; the tools and arguments must be
  right and follow-up turns must reuse the cached prefix.
- **J4 API.** One normal and one streaming `/v1/chat/completions` request
  with `curl`; the stream ends with `[DONE]`.
- **J5 Convert.** Convert a Hugging Face model to Q4_K_M, serve it, and check
  that it answers sensibly, not just that it emits tokens.
- **J6 GCD.** `--gcd`, `--gcd-schema` with `examples/recon-opportunities.schema.json`, and
  `--gcd-schema-locked`, through `hf2q chat` and `curl`.
- **J7 GLP.** `--glp` with an artifact that matches the model, with and
  without `--glp-alpha`, then back to baseline.
- **J8 Update and uninstall.** From the previous release: update, confirm the
  new version, `hf2q update --rollback`, update again, `hf2q uninstall
  --yes`, and confirm config and models survive.
- **J9 Vision.** One image turn through `hf2q chat` and one through the API
  using the guide's red-image check.

Problems found during QE are filed as issues and MAY lead to research and
ADR corrections.

GLP and GCD shipped in v0.1.21 without ever being used the way a user would
use them, so they get a dedicated deep ad hoc pass now, beyond J6 and J7. It MUST exercise every GLP and GCD path the guide and README document:
`--gcd` (including its hidden `--uncensor` alias), `--gcd-schema`,
`--gcd-schema-locked`, `--glp` with a local path, `--glp` with an explicit Hub
repository or `huggingface.co` file URL, `--glp` bare auto-discovery, `--glp-alpha`, `--gcd --glp` together, `hf2q calibrate`,
and switching back to baseline. Each is run through `hf2q chat`, the API, and
OpenCode where it applies, on every model family the docs claim for it
(Qwen 3.5/3.6/3.8 and DeepSeek-V4 for GLP application, DeepSeek-V4 only for
`hf2q calibrate`), checking that outputs actually change the way the docs
say; that ordinary chat and tool calling still work while the feature is on,
except under `--gcd-schema-locked`, where requests that replace or defer the
schema are rejected before streaming and requests with tool definitions must
use `tool_choice: "none"`; that unlocked defaults defer to an explicit
`grammar`, `response_format`, `json_schema`, or `structured_outputs` request;
that bad inputs fail with a clear message; and that the documentation matches
what really happens.

Matching GLP artifacts come from `hf2q calibrate --out <file>` (DeepSeek-V4
only) or a published checkpoint-matching artifact. A bind refusal for a
mismatched checkpoint, site, or width and a bare-`--glp` ambiguity rejection
are documented typed failures, not QE findings. GCD and GLP flags on
`hf2q chat` take effect only when chat starts its own server; on a chat
attached with `--url` they do not reconfigure the endpoint, and that is
documented behavior.

### D3. Fix the decode hard-lock before the next release

Reproduce it on the 0.1.21 binary, find the cause, fix it on main, and
confirm a long `hf2q chat` session no longer locks.

### D4. 0.1.21 stays off crates.io

Its tag cannot produce a crate under the size cap. v0.1.22 is the next
release on all three channels and is the first run of the checklist.

### D5. ADR-058 status correction

ADR-058's status line says the tier work is "implemented (v0.1.22)"; v0.1.22
has not shipped. Replace the status line with: "Accepted — implemented on
main, first ships in v0.1.22: host preflight in the qualification workflow,
fast-path tier guard in publish, exact-SHA CI check relaxed to accept
`workflow_dispatch` runs."

## Consequences

- No standalone release from v0.1.38 onward may transfer functional
  acceptance from a local build to an independently rebuilt executable.
  ADR-066 Q8 implements the bounded candidate/promotion interlock; it is not
  an ordinary push/PR model gate or the ad hoc D2 QE campaign.
- Every release gets the crate and website steps that were previously
  forgotten.
- Agents can run a thorough hands-on QE pass whenever the owner asks.
- QE remains ad hoc and outside ordinary CI. The 2026-12-22 exact-artifact
  promotion interlock amends the former blanket exclusion of a required
  semantic release check; it does not reinstate the full qualification gate.

## Links

- Failed v0.1.21 publish run: https://github.com/robertelee78/hf2q/actions/runs/34404507584
- hf2q.us activation steps: `docs/release-activation.md` in the hf2q.us repository

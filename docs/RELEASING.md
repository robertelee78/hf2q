# Releasing hf2q

Users get hf2q from three places: the GitHub Release, crates.io, and hf2q.us
(the stable record that `hf2q update` reads and the `install.sh` one-liner
redirect). A release MUST reach all three. This checklist is the whole
process; ADR-061 records why.

The key words MUST, MUST NOT, SHOULD, and MAY are to be interpreted as
described in RFC 2119.

The full ad hoc QE playbook (`docs/qe-playbook.md`) remains separate. For every
standalone release from v0.1.38 onward, bounded semantic acceptance of the
exact signed shipping executable is mandatory before publication (ADR-061 and
ADR-066 Q8). Same-source local proof is not same-artifact proof. The crates.io
channel carries source identity, not functional acceptance of a user-compiled
binary. When no specific model is affected, the default release model is the
audited `deepseek41-mxfp4-lossless`
Flash-1214 profile with native DSpark and the verified L40 GLP described in
`docs/shipping-contract.md`; a release-preparation commit may instead record a
different named model before the candidate is built.

Normal work is tested locally and reviewed by a cross-family model before it
reaches Release ready. The owner explicitly requests shipping when the milestone
is ready; completing a milestone does not dispatch a release automatically.
Ordinary pushes get quick file checks only. Documentation changes do not need
an artifact build or installation check.

## 1. Bump the version and check the crate fits

On a topic branch from current `main`:

```bash
# Edit the version line in the [package] section of Cargo.toml, e.g. 0.1.22
cargo update --workspace --offline   # refresh the hf2q entry in Cargo.lock
# Move the [Unreleased] notes in CHANGELOG.md under a new [0.1.22] heading
# Update the release line in docs/shipping-contract.md and the README status row
cargo package --locked --allow-dirty --no-verify
ls -l target/package/hf2q-0.1.22.crate   # MUST be under 10 MiB
```

When the published `mlx-native` pin changes, update the one reviewed identity
in `scripts/verify_release_dependency_provenance.sh` together with Cargo.toml and
Cargo.lock. Its `identity` entry checks both the actual manifest requirement and
registry lock version/source/checksum; release/cache/cohort/matched-reference
producers and validators consume that identity. Historical
receipts remain bound to their original source; do not rewrite them for a new
release. A build or installation failure must be corrected, reviewed and merged
before a new explicitly authorized workflow attempt, never retried as the same
source. A failure caused only by infrastructure (a hosted runner never acquired)
or by a dead credential is not a source failure: resume the same run (section 2).

If the crate is 10 MiB or larger, crates.io will reject it with HTTP 413.
Trim it through `exclude` in `Cargo.toml` before going further.

Commit as `chore(release): prepare X.Y.Z`, merge to `main`, and note the
merged commit SHA.

## 2. Build, test, then promote the same bytes

Build and sign once:

```bash
gh workflow run standalone-candidate.yml --ref main \
  -f commit_sha=<sha> -f version=X.Y.Z
```

The build job uses the Studio's known-working SDK 27.3; signing/notarization
stays on hosted macOS and does not recompile. Build-host metadata records
the actual OS, Xcode and SDK; hosted-image fields say `not-applicable` on the
Studio. Wait for **Standalone candidate** to succeed and note its run ID.

Download and verify that candidate on the Studio, then run the short smoke:

```bash
# candidate-<run-id> and smoke-<run-id> must not already exist.
GH_TOKEN="$(gh auth token)" scripts/verify_standalone_candidate.sh \
  <run-id> <sha> X.Y.Z "$PWD/candidate-<run-id>" "$(mktemp)"
python3 scripts/smoke_standalone_candidate.py \
  "$PWD/candidate-<run-id>" <local-Flash-1214-model> "$PWD/smoke-<run-id>"
```

The smoke launches the **downloaded signed executable**, not `target/release`,
with four slots × 1,048,576 context and ordinary native DSpark plus automatic
verified GLP. It checks HF2Q_OK, Paris, structured 17+25 = 42/even, and native
tool invocation/result continuation through unary and SSE. It also runs one
vanilla marker control without GLP. Each server stops before the next loads.
Requests, raw replies, runtime observations and logs stay in the private smoke
directory as ordinary task evidence.

Only after every assertion passes and the executable's hash is unchanged
does the smoke write `tested-artifact.json`: just binary SHA-256, source,
version and candidate run ID. A failed smoke produces no record. Normal
independent task review and explicit owner release authorization remain;
there are no promotion certificates or machine-parsed AWA verdicts.

`scripts/release_speed_check.py` is the only speed test, for builds during
development and for the signed file: the same prompts, the same rows, the same
rule for "faster". A release file MUST NOT be signed before a development build
of the same source is "faster" in every row on each Mac the release names, or
the owner has accepted the row as it is.

Then, on a Mac that does nothing else, run the same downloaded executable
against mlx-serve and through a real omp session. Both MUST be done before the owner is asked to publish, and the
owner MUST see the tables:

```bash
scripts/release_speed_check.py candidate-<run-id>/signed/hf2q-aarch64-apple-darwin <model> --mlx-serve <mlx-serve>
HF2Q_BIN=candidate-<run-id>/signed/hf2q-aarch64-apple-darwin OMP_BIN=<omp> scripts/omp_release_check.py <model> <new-dir>
```

Start every supported model family in a real terminal with that executable, and
look at the screens it prints. They MUST look the same for every family:

```bash
HF2Q_BIN=candidate-<run-id>/signed/hf2q-aarch64-apple-darwin scripts/serve_screen_check.py <model>
```

Do the speed and omp checks for each model family the release changes. The one
exception to measuring the signed file itself: an earlier result of the same test stays valid for a model as long as no code that
this model runs, and no setting or dependency it uses, has changed since; name
the commit it was measured on. A row that is slower than mlx-serve, or a fault
in the omp session, is fixed first or shown to the owner as what it is.

Promote that tested candidate:

```bash
scripts/release.sh "$PWD/smoke-<run-id>/tested-artifact.json"
```

The script dispatches **Release** on `main` and watches it. `release.yml`
itself requires the record, downloads its existing signed candidate and
compares the actual binary hash, source, version and candidate ID **before
either the crate or standalone publishes**. It never rebuilds the executable.
Direct dispatch uses the same required `tested_artifact` JSON input; the
operator script passes the generated file automatically.

All existing signature, notarization, packed-source provenance, crates.io
credential preflight, fresh-home installation, immutable release asset and
public-byte checks remain. The same executable is used by standalone,
`install.sh` and `hf2q update`; crates.io users compile their own binary.

For infrastructure-only failures, `scripts/release.sh --resume <release-run-id>`
retries hosted-runner capacity failures with bounded backoff. Other failures
stop and name the failed step; after correcting credentials, explicitly rerun
failed jobs of that same promotion run. An unchanged tested candidate can be
promoted again while its artifacts remain available (30 days). A new build
needs its own smoke and generated record. Published assets remain immutable;
do not make failed drafts public by hand.

Extended model qualification, kernel campaigns and the full QE playbook
remain separate. No model load is added to ordinary push/PR CI.

### crates.io credential

The publish job exchanges a short-lived crates.io token through Trusted
Publishing (`rust-lang/crates-io-auth-action`) right before `cargo publish`.
One-time setup on crates.io (hf2q → Settings → Trusted Publishing → GitHub):
owner `robertelee78`, repository `hf2q`, workflow filename `release.yml`,
environment `crates-publish`. Restrict that GitHub environment to `main`.
Until it is configured, the exchange fails and publish falls back to the
`CARGO_REGISTRY_TOKEN` secret with a warning. Once a release has published
through Trusted Publishing, delete that secret: while it exists, the promotion
job's preflight fails the release if crates.io rejects it (expired or
revoked). A scoped publish token passes the preflight. The exchanged token
lives until the action's post step revokes it at the end of the publish job.

## 3. Update hf2q.us

In the hf2q.us repository, follow `docs/release-activation.md` → "Future
releases" for the new version: take `install.sh` and
`stable-aarch64-apple-darwin.json` from the exact versioned GitHub release,
update the stable record and its pinned hashes, registry identity and evidence,
run `npm run verify`, deploy the built site, and run the transport verifier.
The version-agnostic `public/install.sh` bootstrap and Apache configuration
stay unchanged during a normal release activation; no Apache reload is needed.

## Done

A release is done when the version is available through the GitHub Release,
crates.io and hf2q.us, including the stable record used by `hf2q update`.
The workflow already installed and started the new standalone artifact once;
do not repeat that check or rebuild from crates.io as a mandatory release ritual.
Changed installer/update behavior is verified locally as part of its task.

If a publication channel is missing, the release is partial. Say which one and
fix delivery; do not describe it as released.

#!/usr/bin/env bash
# Release reliability contract: credential preflight and Trusted Publishing,
# pinned build image, draft-only asset replacement, candidate integrity,
# and the operator retry script.
# Literal source probes intentionally contain unexpanded shell expressions.
# shellcheck disable=SC1003,SC2016
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
RELEASE_WORKFLOW="$ROOT_DIR/.github/workflows/release.yml"
STANDALONE_WORKFLOW="$ROOT_DIR/.github/workflows/standalone-candidate.yml"
CI_WORKFLOW="$ROOT_DIR/.github/workflows/ci.yml"
VERIFY_SCRIPT="$ROOT_DIR/scripts/verify_standalone_candidate.sh"
APPLE_PREFLIGHT="$ROOT_DIR/scripts/preflight_apple_release_credentials.sh"
RELEASE_SCRIPT="$ROOT_DIR/scripts/release.sh"
CRATES_PREFLIGHT="$ROOT_DIR/scripts/preflight_crates_io_credential.sh"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/hf2q-release-reliability.XXXXXX")
trap 'rm -rf "$scratch"' EXIT

fail() {
  echo "release workflow reliability contract: $*" >&2
  exit 1
}

workflow_job() {
  awk -v start="  ${2}:" '
    $0 == start { capture = 1 }
    capture && /^  [A-Za-z0-9_-]+:$/ && $0 != start { exit }
    capture { print }
  ' "$1"
}

bash -n "$APPLE_PREFLIGHT" "$CRATES_PREFLIGHT" "$RELEASE_SCRIPT" "$VERIFY_SCRIPT"
publish_job=$(workflow_job "$RELEASE_WORKFLOW" publish)
build_job=$(workflow_job "$STANDALONE_WORKFLOW" build-release-candidate)
sign_job=$(workflow_job "$STANDALONE_WORKFLOW" sign-release-candidate)

# --- Fix: Trusted Publishing, scoped OIDC, legacy-token fallback only. ---
grep -Eq 'uses: rust-lang/crates-io-auth-action@[0-9a-f]{40} # v' <<<"$publish_job" ||
  fail "crates-io-auth-action is not pinned by full commit SHA"
grep -Fq '      id-token: write' <<<"$publish_job" ||
  fail "publish job lacks the id-token permission Trusted Publishing needs"
[[ $(grep -c 'id-token' "$RELEASE_WORKFLOW") -eq 1 ]] ||
  fail "id-token permission must be granted to the publish job only"
for workflow in "$STANDALONE_WORKFLOW" "$CI_WORKFLOW"; do
  if grep -Fq 'id-token' "$workflow"; then
    fail "OIDC token permission leaked outside the publish job: $workflow"
  fi
done
grep -Fq '    environment: crates-publish' <<<"$publish_job" ||
  fail "publish job is not bound to the crates-publish environment"
auth_line=$(grep -nF 'uses: rust-lang/crates-io-auth-action@' <<<"$publish_job" | cut -d: -f1)
publish_line=$(grep -nF 'cargo publish --locked --no-verify' <<<"$publish_job" | cut -d: -f1)
[[ -n "$auth_line" && -n "$publish_line" && "$auth_line" -lt "$publish_line" ]] ||
  fail "Trusted Publishing exchange does not precede cargo publish"
between=$(sed -n "${auth_line},${publish_line}p" <<<"$publish_job")
[[ $(grep -c -- '- name: ' <<<"$between") -eq 1 ]] ||
  fail "Trusted Publishing exchange is not immediately before the publish step"
grep -Fq 'steps.crates-io-auth.outputs.token' <<<"$publish_job" ||
  fail "publish does not use the Trusted Publishing token"
grep -Fq 'falling back to CARGO_REGISTRY_TOKEN' <<<"$publish_job" ||
  fail "legacy token fallback is not logged"
if grep -Fq -- '--token' <<<"$publish_job"; then
  fail "registry token must not be passed on the cargo command line"
fi
# Defense in depth (not a boundary: `uses:` steps still see the variables).
run_blocks=$(grep -c '^        run: |$' <<<"$publish_job")
unset_lines=$(grep -c '^          unset ACTIONS_ID_TOKEN_REQUEST_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL$' <<<"$publish_job")
[[ "$run_blocks" -gt 0 && "$run_blocks" -eq "$unset_lines" ]] ||
  fail "defense in depth: a publish run step keeps the OIDC request variables ($unset_lines/$run_blocks)"
if grep -E '^        run: [^|]' <<<"$publish_job"; then
  fail "defense in depth: single-line publish run steps cannot drop the OIDC request variables"
fi
grep -Fq 'Residual risk:' <<<"$publish_job" ||
  fail "publish job does not state the residual OIDC risk"

# --- Fix: credential preflight before candidate bytes; build stays secret-free. ---
if grep -Fq 'secrets.' <<<"$build_job"; then
  fail "candidate build job must stay secret-free (ADR-045)"
fi
guard_line=$(grep -nF -- '- name: Require release-reliability tooling in the candidate' <<<"$build_job" | cut -d: -f1)
build_line=$(grep -nF -- '- name: Package and build exact candidate' <<<"$build_job" | cut -d: -f1)
[[ -n "$guard_line" && -n "$build_line" && "$guard_line" -lt "$build_line" ]] ||
  fail "pre-reliability candidate guard does not run before the build"
grep -Fq 'commit predates the release-reliability changes: finish it with scripts/release.sh --resume RUN_ID' <<<"$build_job" ||
  fail "pre-reliability candidate guard lacks the operator instruction"
for required in scripts/preflight_crates_io_credential.sh \
  scripts/preflight_apple_release_credentials.sh \
  scripts/assert_macho_string_pool_aligned.sh \
  "and .schema_version == 2' scripts/verify_standalone_candidate.sh"; do
  grep -Fq -- "$required" <<<"$build_job" ||
    fail "pre-reliability candidate guard does not require: $required"
done
crates_line=$(grep -nF 'bash scripts/preflight_crates_io_credential.sh' <<<"$publish_job" | cut -d: -f1)
candidate_line=$(grep -nF -- '- name: Require exact signed standalone candidate' <<<"$publish_job" | cut -d: -f1)
apple_line=$(grep -nF 'run: bash scripts/preflight_apple_release_credentials.sh' <<<"$sign_job" | cut -d: -f1)
download_line=$(grep -nF -- '- name: Download exact build candidate' <<<"$sign_job" | cut -d: -f1)
[[ -n "$crates_line" && -n "$candidate_line" && -n "$apple_line" && -n "$download_line" &&
  "$crates_line" -lt "$candidate_line" && "$apple_line" -lt "$download_line" ]] ||
  fail "credential preflights do not precede candidate downloads"
if grep -Fq 'CARGO_REGISTRY_TOKEN' <<<"$sign_job"; then
  fail "build/sign-only workflow receives unnecessary crates.io credentials"
fi
for preflight in "$APPLE_PREFLIGHT" "$CRATES_PREFLIGHT"; do
  for forbidden in unsigned candidate-build 'tar -' '--version'; do
    if grep -Fq -- "$forbidden" "$preflight"; then
      fail "credential preflight must not touch candidate bytes: $forbidden ($preflight)"
    fi
  done
done
for required in 'find-identity -v -p codesigning' '-checkend 0' \
  'notarytool history' 'delete-keychain'; do
  grep -Fq -- "$required" "$APPLE_PREFLIGHT" ||
    fail "Apple preflight omits: $required"
done
if grep -Fq 'list-keychains' "$APPLE_PREFLIGHT"; then
  fail "Apple preflight must not modify the user keychain search list"
fi

# crates.io probe classification against a stubbed curl.
mkdir -p "$scratch/bin"
cat >"$scratch/bin/curl" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$@" >"$STUB_DIR/argv"
cat >"$STUB_DIR/stdin"
output=""
while [[ $# -gt 0 ]]; do
  if [[ "$1" == --output ]]; then output=$2; shift; fi
  shift
done
if [[ "$STUB_STATUS" == network ]]; then
  printf '000'
  exit 7
fi
printf '%s' "$STUB_BODY" >"$output"
printf '%s' "$STUB_STATUS"
STUB
chmod +x "$scratch/bin/curl"
probe() {
  STUB_DIR=$scratch STUB_STATUS=$1 STUB_BODY=$2 PATH="$scratch/bin:$PATH" \
    RUNNER_TEMP="$scratch" CARGO_REGISTRY_TOKEN=cio-contract-secret \
    bash "$CRATES_PREFLIGHT" >"$scratch/probe.out" 2>&1
}
probe 400 '{"errors":[{"detail":"cannot use an API token to create a new API token"}]}' ||
  fail "crates.io preflight rejected a working unscoped token"
grep -Fq 'CARGO_REGISTRY_TOKEN authenticates' "$scratch/probe.out" ||
  fail "crates.io preflight did not prove an unscoped token"
if grep -Fq cio-contract-secret "$scratch/argv"; then
  fail "crates.io preflight put the token on curl argv"
fi
grep -Fxq 'Authorization: cio-contract-secret' "$scratch/stdin" ||
  fail "crates.io preflight did not send the token on stdin"
grep -Fxq -- '@-' "$scratch/argv" ||
  fail "crates.io preflight does not read the header from stdin"
probe 403 '{"errors":[{"detail":"this token does not have the required permissions to perform this action"}]}' ||
  fail "crates.io preflight rejected a working scoped token"
grep -Fq 'scoped CARGO_REGISTRY_TOKEN authenticates' "$scratch/probe.out" ||
  fail "crates.io preflight did not prove a scoped token"
if probe 403 '{"errors":[{"detail":"authentication failed"}]}'; then
  fail "crates.io preflight accepted an expired token"
fi
if probe 401 '{"errors":[{"detail":"unauthorized"}]}'; then
  fail "crates.io preflight accepted a 401"
fi
probe network '' || fail "crates.io preflight blocked the release on a network error"
grep -Fq 'HTTP 000' "$scratch/probe.out" ||
  fail "crates.io preflight does not report network errors as HTTP 000"
probe 503 'unavailable' || fail "crates.io preflight blocked on an unrecognized response"
rm -f "$scratch/argv"
PATH="$scratch/bin:$PATH" RUNNER_TEMP="$scratch" CARGO_REGISTRY_TOKEN='' \
  bash "$CRATES_PREFLIGHT" >/dev/null 2>&1 ||
  fail "crates.io preflight failed without a legacy token (Trusted Publishing only)"
[[ ! -e "$scratch/argv" ]] || fail "crates.io preflight probed without a token"

# --- Fix: pinned macOS image, recorded and asserted build host. ---
for workflow in "$RELEASE_WORKFLOW" "$STANDALONE_WORKFLOW"; do
  if grep -Fq 'macos-latest' "$workflow"; then
    fail "release-path workflow still floats on macos-latest: $workflow"
  fi
done
grep -Fq 'runs-on: [self-hosted, macOS, ARM64, hf2q-studio-build]' <<<"$build_job" ||
  fail "candidate does not build on the Studio"
[[ $(grep -c '^    runs-on: macos-26$' "$STANDALONE_WORKFLOW") -eq 1 ]] ||
  fail "candidate signing is not pinned to macos-26"
grep -Fq 'test "$(/usr/bin/xcrun --show-sdk-version)" = 27.3' <<<"$build_job" ||
  fail "Studio build does not require the known-working SDK"
grep -Fq '    runs-on: macos-26' <<<"$publish_job" ||
  fail "publish job is not pinned to macos-26"
grep -Fq 'expected_build_macos_major=27' "$VERIFY_SCRIPT" ||
  fail "candidate verifier does not assert the pinned build macOS major"
for field in macos_product_version macos_build_version xcode_version \
  sdk_version runner_image_os runner_image_version; do
  grep -Fq "$field:\$$field" "$STANDALONE_WORKFLOW" ||
    fail "build receipt does not record $field"
  grep -Fq ".build_host.$field" "$VERIFY_SCRIPT" ||
    fail "candidate verifier does not check build_host.$field"
done
for source in "$STANDALONE_WORKFLOW" "$VERIFY_SCRIPT"; do
  grep -Fq 'schema_version == 2' "$source" ||
    fail "build receipt consumer is not on schema 2: $source"
done
grep -Fq 'schema_version:2,' "$STANDALONE_WORKFLOW" ||
  fail "build receipt producer is not on schema 2"

# --- Fix: published assets are immutable; stale draft assets are replaced. ---
grep -Fq 'gh release delete-asset "$tag" "$name" --yes' "$RELEASE_WORKFLOW" ||
  fail "draft asset replacement is missing"
awk '
  /^          ensure_exact_asset\(\) \{$/ { s = 1 }
  s { sub(/^          /, ""); print }
  s && /^}$/ { exit }
' "$RELEASE_WORKFLOW" >"$scratch/ensure_exact_asset.sh"
grep -q '^}$' "$scratch/ensure_exact_asset.sh" ||
  fail "could not extract ensure_exact_asset"

run_ensure() {
  local draft=$1 remote_content=$2
  local release_dir="$scratch/remote" calls="$scratch/calls"
  rm -rf "$release_dir" "$scratch/tmp"
  mkdir -p "$release_dir" "$scratch/tmp"
  : >"$calls"
  printf 'candidate\n' >"$scratch/asset.bin"
  if [[ -n "$remote_content" ]]; then
    printf '%s\n' "$remote_content" >"$release_dir/asset.bin"
  fi
  RUNNER_TEMP="$scratch/tmp" is_draft=$draft tag=v0.0.0 \
    RELEASE_DIR="$release_dir" CALLS="$calls" \
    bash -c '
      set -euo pipefail
      gh() {
        printf "%s\n" "$*" >>"$CALLS"
        case "$1 $2" in
          "release download")
            [[ -f "$RELEASE_DIR/$5" ]] || return 1
            cp "$RELEASE_DIR/$5" "$7/$5"
            ;;
          "release delete-asset") rm "$RELEASE_DIR/$4" ;;
          "release upload")
            [[ ! -e "$RELEASE_DIR/$(basename "$4")" ]] || return 1
            cp "$4" "$RELEASE_DIR/"
            ;;
          *) return 1 ;;
        esac
      }
      source "$0"
      ensure_exact_asset "$1"
    ' "$scratch/ensure_exact_asset.sh" "$scratch/asset.bin"
}

run_ensure true stale >/dev/null 2>&1 ||
  fail "draft release with a stale asset was not repaired"
cmp -s "$scratch/asset.bin" "$scratch/remote/asset.bin" ||
  fail "draft asset replacement did not upload the candidate bytes"
grep -q '^release delete-asset ' "$scratch/calls" ||
  fail "draft asset replacement did not delete the stale asset first"
if run_ensure false stale >/dev/null 2>&1; then
  fail "published release asset was replaced"
fi
if grep -q '^release \(delete-asset\|upload\) ' "$scratch/calls"; then
  fail "published release refusal still mutated assets"
fi
if run_ensure false "" >/dev/null 2>&1; then
  fail "published release accepted a missing asset"
fi
run_ensure true "" >/dev/null 2>&1 || fail "draft release did not accept an upload"
run_ensure false candidate >/dev/null 2>&1 ||
  fail "published release rejected identical bytes"
if grep -q '^release \(delete-asset\|upload\) ' "$scratch/calls"; then
  fail "identical published asset was rewritten"
fi

# A reused draft can contain stale attachments outside the upload allowlist.
# Exercise both checks, including a late addition after the initial download.
awk '
  /^          expected=\$\(printf / { s = 1 }
  /^          gh release download / { s = 0 }
  s { sub(/^          /, ""); print }
' "$RELEASE_WORKFLOW" >"$scratch/draft-assets.sh"
awk '
  /^          release_json=.*targetCommitish,assets/ { s = 1 }
  /^          test .*targetCommitish/ { s = 0 }
  s { sub(/^          /, ""); print }
' "$RELEASE_WORKFLOW" >"$scratch/publish-assets.sh"
check_assets() {
  GITHUB_ENV="$scratch/env" REMOTE="$2" bash -euo pipefail -c '
    tag=v1
    assets=(stage/hf2q package/hf2q.crate)
    gh() { printf "%s\n" "$REMOTE"; }
    source "$1"
  ' bash "$scratch/$1-assets.sh"
}
clean='{"assets":[{"name":"hf2q.crate"},{"name":"hf2q"}]}'
extra='{"assets":[{"name":"hf2q"},{"name":"hf2q.crate"},{"name":"interim.gguf"}]}'
check_assets draft "$clean" >/dev/null || fail "valid unordered draft rejected"
export EXPECTED_RELEASE_ASSETS
EXPECTED_RELEASE_ASSETS=$(sed -n 's/^EXPECTED_RELEASE_ASSETS=//p' "$scratch/env")
for step in draft publish; do
  check_assets "$step" "$clean" >/dev/null || fail "valid $step assets rejected"
  if check_assets "$step" "$extra" >/dev/null; then
    fail "$step accepted a local model attachment"
  fi
  if check_assets "$step" '{"assets":[{"name":"hf2q"},{"name":"iq2.gguf"}]}' >/dev/null; then
    fail "$step accepted a substituted asset"
  fi
done

# --- Operator retry script. ---
for required in \
  "capacity_marker='not acquired by Runner'" \
  'gh run rerun "$run_id" --repo "$repo" --failed' \
  'check-runs/$job_id/annotations' \
  '--resume' \
  'FAILED step:'; do
  grep -Fq -- "$required" "$RELEASE_SCRIPT" ||
    fail "release.sh omits: $required"
done
if "$RELEASE_SCRIPT" >/dev/null 2>&1; then
  fail "release.sh accepted missing arguments"
fi
if "$RELEASE_SCRIPT" 0.1 deadbeef >/dev/null 2>&1; then
  fail "release.sh accepted a non-canonical version and SHA"
fi

echo "release workflow reliability contract: PASS"

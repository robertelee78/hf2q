#!/usr/bin/env bash
set -euo pipefail

if [[ ${MLX_NATIVE_SKIP_METALLIB+x} ]]; then
  echo "MLX_NATIVE_SKIP_METALLIB is forbidden for exact-artifact release builds" >&2
  exit 2
fi

# Canonical exact-artifact cache release authority. The Python driver owns
# scheduling and immutable attempts; this script alone produces the manifest.
# Every public command delegates before any build or model side effects.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "${1:-}" in
  build|plan|finalize|run|qwen38-gqa-benchmark)
    [[ $# == 1 ]] || { echo "unexpected release-gate arguments" >&2; exit 2; }
    exec python3 "$script_dir/cache_release_orchestrator.py" \
      --script "${BASH_SOURCE[0]}" "$@"
    ;;
  --profile)
    exec python3 "$script_dir/cache_release_orchestrator.py" \
      --script "${BASH_SOURCE[0]}" "$@"
    ;;
  phase)
    [[ $# == 2 ]] || { echo "phase requires exactly one phase ID" >&2; exit 2; }
    exec python3 "$script_dir/cache_release_orchestrator.py" \
      --script "${BASH_SOURCE[0]}" "$@"
    ;;
  _work)
    [[ $# == 2 ]] || { echo "_work requires exactly one work ID" >&2; exit 2; }
    work_id=$2
    ;;
  *)
    echo "usage: $0 [--profile {canonical|qwen38-gqa-benchmark}] {build|plan|phase PHASE_ID|finalize|run|qwen38-gqa-benchmark}" >&2
    exit 2
    ;;
esac
OUT_ROOT=${OUT_ROOT:?OUT_ROOT must be a stable absolute evidence directory}
[[ "$OUT_ROOT" == /* ]] || { echo "OUT_ROOT must be absolute" >&2; exit 2; }
python3 "$script_dir/cache_release_orchestrator.py" authorize "$OUT_ROOT" "$work_id"
release_profile=$(jq -er .profile "${CACHE_RELEASE_INTERNAL_RECEIPT:?authenticated start receipt is required}")
case "$release_profile" in
  canonical|qwen38-gqa-benchmark) ;;
  *) echo "unknown authenticated release profile: $release_profile" >&2; exit 2 ;;
esac
readonly release_profile
cd "$script_dir/.."
case "$work_id" in
  build-probe|build-debug|build-fixtures|finalize|\
  gemma-process-a|gemma-process-b|\
  qwen-process-a|qwen-process-b|qwen38-long-decode-trial-1|\
  qwen38-long-decode-trial-2|qwen38-long-decode-trial-3|\
  qwen38-long-decode-trial-4|qwen38-long-decode-aggregate|\
  qwen38-structured|qwen4-omp|inkling-omp) ;;
  *) echo "unknown internal work ID: $work_id" >&2; exit 2 ;;
esac

EXPECTED_SHA=${EXPECTED_SHA:?EXPECTED_SHA is required}
EXPECTED_VERSION=${EXPECTED_VERSION:?EXPECTED_VERSION is required}
STANDALONE_CANDIDATE_RUN_ID=${STANDALONE_CANDIDATE_RUN_ID:?STANDALONE_CANDIDATE_RUN_ID is required}
CRATE_SHA256=${CRATE_SHA256:?CRATE_SHA256 is required}
DEPENDENCY_PROVENANCE_DIR=${DEPENDENCY_PROVENANCE_DIR:?DEPENDENCY_PROVENANCE_DIR is required}
HF2Q_BIN=${HF2Q_BIN:?HF2Q_BIN is required}
EXPECTED_BINARY_SHA256=${EXPECTED_BINARY_SHA256:?EXPECTED_BINARY_SHA256 is required}
QWEN38_MODEL=${QWEN38_MODEL:?QWEN38_MODEL is required}
QWEN38_MODEL_SHA256=${QWEN38_MODEL_SHA256:?QWEN38_MODEL_SHA256 is required}
release_models=("$QWEN38_MODEL")
release_model_digests=("$QWEN38_MODEL_SHA256")
if [[ "$release_profile" == canonical ]]; then
  GEMMA_MODEL=${GEMMA_MODEL:?GEMMA_MODEL is required}
  QWEN_MODEL=${QWEN_MODEL:?QWEN_MODEL is required}
  GEMMA_MODEL_SHA256=${GEMMA_MODEL_SHA256:?GEMMA_MODEL_SHA256 is required}
  QWEN_MODEL_SHA256=${QWEN_MODEL_SHA256:?QWEN_MODEL_SHA256 is required}
  release_models+=("$GEMMA_MODEL" "$QWEN_MODEL")
  release_model_digests+=("$GEMMA_MODEL_SHA256" "$QWEN_MODEL_SHA256")
fi
OUT_ROOT=${OUT_ROOT:?OUT_ROOT is required}
HF2Q_MODEL_VERIFICATION_CACHE_DIR=${HF2Q_MODEL_VERIFICATION_CACHE_DIR:-$OUT_ROOT/model-verification-cache}
# Source-bound current identity; no independent stale receipt pin.
RELEASE_NATIVE_IDENTITY=$(bash "$script_dir/verify_release_dependency_provenance.sh" identity)
RELEASE_MLX_NATIVE_VERSION=$(jq -er .version <<<"$RELEASE_NATIVE_IDENTITY")
RELEASE_MLX_NATIVE_CHECKSUM=$(jq -er .checksum <<<"$RELEASE_NATIVE_IDENTITY")
readonly RELEASE_NATIVE_IDENTITY RELEASE_MLX_NATIVE_VERSION RELEASE_MLX_NATIVE_CHECKSUM
# shellcheck source=scripts/qwen36_watchdog_validate.sh
source "$script_dir/qwen36_watchdog_validate.sh"
# shellcheck source=scripts/macos_thermal_guard.sh
source "$script_dir/macos_thermal_guard.sh"
# shellcheck source=scripts/cache_release_qwen38_trials.sh
source "$script_dir/cache_release_qwen38_trials.sh"

if [[ ${HF2Q_THERMAL_SWIFTC_BIN+x} || ${HF2Q_THERMAL_PROBE_BIN+x} \
  || ${HF2Q_THERMAL_PROBE_SOURCE+x} ]]; then
  echo "thermal probe overrides are reserved for isolated contract tests" >&2
  exit 2
fi
readonly HF2Q_THERMAL_SWIFTC_BIN=/usr/bin/swiftc
if [[ "$work_id" == build-probe && ! -x "$HF2Q_THERMAL_SWIFTC_BIN" ]]; then
  echo "required system Swift compiler is unavailable: $HF2Q_THERMAL_SWIFTC_BIN" >&2
  exit 2
fi
[[ -x /usr/bin/pgrep ]] || {
  echo "required model-runtime probe is unavailable: /usr/bin/pgrep" >&2
  exit 2
}
for command in awk caffeinate cmp curl diff find grep jq lsof pmset rg sed shasum stat; do
  command -v "$command" >/dev/null || {
    echo "missing required command: $command" >&2
    exit 2
  }
done
[[ "$EXPECTED_SHA" =~ ^[0-9a-f]{40}$ ]] || {
  echo "EXPECTED_SHA must be a full Git SHA" >&2
  exit 2
}
[[ "$EXPECTED_VERSION" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]] || {
  echo "EXPECTED_VERSION must be canonical stable SemVer" >&2
  exit 2
}
[[ "$STANDALONE_CANDIDATE_RUN_ID" =~ ^[1-9][0-9]*$ ]] || {
  echo "STANDALONE_CANDIDATE_RUN_ID must be canonical" >&2
  exit 2
}
[[ "$CRATE_SHA256" =~ ^[0-9a-f]{64}$ ]] || {
  echo "CRATE_SHA256 must be a SHA-256 digest" >&2
  exit 2
}
[[ -x "$HF2Q_BIN" ]] || { echo "hf2q binary not executable: $HF2Q_BIN" >&2; exit 2; }
[[ "$EXPECTED_BINARY_SHA256" =~ ^[0-9a-f]{64}$ ]] || {
  echo "EXPECTED_BINARY_SHA256 must be a lowercase 64-character digest" >&2
  exit 2
}
for model in "${release_models[@]}"; do
  [[ -f "$model" ]] || { echo "model not found: $model" >&2; exit 2; }
done
for digest in "${release_model_digests[@]}"; do
  [[ "$digest" =~ ^[0-9a-f]{64}$ ]] || {
    echo "model SHA-256 values must be lowercase 64-character digests" >&2
    exit 2
  }
done

prepare_dependency_provenance() {
mkdir -p "$OUT_ROOT"
dependency_provenance_evidence="$OUT_ROOT/dependency-provenance"
mkdir -p "$dependency_provenance_evidence"
for evidence_name in Cargo.lock cargo-metadata.json receipt.json; do
  [[ -s "$DEPENDENCY_PROVENANCE_DIR/$evidence_name" \
    && ! -L "$DEPENDENCY_PROVENANCE_DIR/$evidence_name" ]] || {
    echo "dependency provenance input is missing or linked: $evidence_name" >&2
    exit 2
  }
  cp "$DEPENDENCY_PROVENANCE_DIR/$evidence_name" \
    "$dependency_provenance_evidence/$evidence_name"
done
bash "$script_dir/verify_release_dependency_provenance.sh" verify \
  "$dependency_provenance_evidence" "$script_dir/../Cargo.lock"
dependency_provenance_receipt="$dependency_provenance_evidence/receipt.json"
dependency_provenance_receipt_sha=$(shasum -a 256 \
  "$dependency_provenance_receipt" | awk '{print $1}')
}
parent_pid=$$
server_pid=""
power_pid=""
caffeinate_pid=""
release_initial_power_source=""
release_power_mode_code=""
release_power_mode_name=""

require_release_power_policy() {
  qwen36_validate_release_power_policy || return 1
  printf 'sample_utc=%s source=%s mode=%s mode_code=%s\n' \
    "$(date -u +%FT%TZ)" "$QWEN36_POWER_SOURCE" \
    "$QWEN36_POWER_MODE_NAME" "$QWEN36_POWER_MODE_CODE" \
    >> "$power_dir/power.log"
}

initialize_release_power_policy() {
  require_release_power_policy
  release_initial_power_source=$QWEN36_POWER_SOURCE
  release_power_mode_code=$QWEN36_POWER_MODE_CODE
  release_power_mode_name=$QWEN36_POWER_MODE_NAME
  QWEN36_EXPECTED_POWER_MODE_CODE=$release_power_mode_code
  export QWEN36_EXPECTED_POWER_MODE_CODE
}

ensure_guard_health() {
  local assertions=""
  require_release_power_policy
  [[ ! -e "$power_dir/power-policy-failure.txt" ]] || {
    cat "$power_dir/power-policy-failure.txt" >&2
    return 1
  }
  if [[ -z "$power_pid" ]] || ! kill -0 "$power_pid" 2>/dev/null; then
    echo "power-policy monitor is not running" >&2
    return 1
  fi
  if [[ -z "$caffeinate_pid" ]] || ! kill -0 "$caffeinate_pid" 2>/dev/null; then
    echo "caffeinate guard is not running" >&2
    return 1
  fi
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    assertions=$(pmset -g assertions)
    if rg -q "pid ${caffeinate_pid}\\(caffeinate\\):" <<<"$assertions"; then
      printf '%s\n' "$assertions" > "$power_dir/power-assertions.current.txt"
      return 0
    fi
    sleep 1
  done
  echo "caffeinate process has no visible power assertion" >&2
  return 1
}

stop_server() {
  local deadline
  if [[ -z "$server_pid" ]] || ! kill -0 "$server_pid" 2>/dev/null; then
    server_pid=""
    return 0
  fi
  kill -INT "$server_pid" 2>/dev/null || true
  deadline=$((SECONDS + 180))
  while kill -0 "$server_pid" 2>/dev/null && (( SECONDS < deadline )); do
    sleep 1
  done
  if kill -0 "$server_pid" 2>/dev/null; then
    echo "server did not stop within 180 seconds" >&2
    kill -TERM "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=""
    return 1
  fi
  wait "$server_pid"
  server_pid=""
}

cleanup() {
  local cleanup_rc=0
  stop_server || cleanup_rc=1
  if [[ -n "$power_pid" ]]; then
    kill -TERM "$power_pid" 2>/dev/null || true
    wait "$power_pid" 2>/dev/null || true
  fi
  if [[ -n "$caffeinate_pid" ]]; then
    kill -TERM "$caffeinate_pid" 2>/dev/null || true
    wait "$caffeinate_pid" 2>/dev/null || true
  fi
  thermal_cleanup_probe || cleanup_rc=1
  return "$cleanup_rc"
}
on_exit() {
  local original_rc=$?
  trap - EXIT
  if [[ -n "${power_dir:-}" && -n "$THERMAL_PROBE_BIN" ]]; then
    pmset -g assertions >"$power_dir/power-assertions.after.txt" || original_rc=1
    thermal_sample "$power_dir/thermal.log" "$work_id-end" || original_rc=1
  fi
  if ! cleanup && (( original_rc == 0 )); then
    original_rc=1
  fi
  exit "$original_rc"
}
start_guards() {
trap on_exit EXIT
trap 'exit 1' INT TERM

if [[ "$work_id" == build-probe ]]; then
  initialize_release_power_policy
  jq -n --arg initial_source "$release_initial_power_source" \
    --arg mode_name "$release_power_mode_name" \
    --argjson mode_code "$release_power_mode_code" \
    '{initial_source:$initial_source,mode_name:$mode_name,mode_code:$mode_code}' \
    >"$OUT_ROOT/build/power-policy.json"
else
  release_initial_power_source=$(jq -er .initial_source "$OUT_ROOT/build/power-policy.json")
  release_power_mode_code=$(jq -er .mode_code "$OUT_ROOT/build/power-policy.json")
  release_power_mode_name=$(jq -er .mode_name "$OUT_ROOT/build/power-policy.json")
  QWEN36_EXPECTED_POWER_MODE_CODE=$release_power_mode_code
  export QWEN36_EXPECTED_POWER_MODE_CODE
  require_release_power_policy
fi
pmset -g assertions > "$power_dir/power-assertions.before.txt"
if [[ "$work_id" == build-probe ]]; then
  cp "$power_dir/power-assertions.before.txt" "$OUT_ROOT/power-assertions.before.txt"
fi
thermal_sample "$power_dir/thermal.log" "$work_id-start"
caffeinate -dimsu -w "$parent_pid" &
caffeinate_pid=$!
(
  while kill -0 "$parent_pid" 2>/dev/null; do
    if ! require_release_power_policy; then
      printf 'release power policy changed at %s\n' "$(date -u +%FT%TZ)" \
        > "$power_dir/power-policy-failure.txt"
      kill -TERM "$parent_pid" 2>/dev/null || true
      exit 1
    fi
    sleep 5
  done
) &
power_pid=$!
ensure_guard_health
}

wait_ready() {
  local base_url=$1
  local log=$2
  local deadline=$((SECONDS + 360))
  while (( SECONDS < deadline )); do
    if curl --fail --silent --show-error --max-time 2 "$base_url/readyz" >/dev/null 2>&1; then
      return 0
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "server exited before readiness" >&2
      sed -n '1,240p' "$log" >&2
      return 1
    fi
    sleep 1
  done
  echo "server did not become ready within 360 seconds" >&2
  sed -n '1,240p' "$log" >&2
  return 1
}

sha256_file() { shasum -a 256 "$1" | awk '{print $1}'; }

assert_exact_binary() {
  [[ -n "${binary_sha:-}" && -x "$HF2Q_BIN" ]] || {
    echo "release binary is missing or non-executable: $HF2Q_BIN" >&2
    return 1
  }
  "$script_dir/seal_release_binary.sh" --verify "$HF2Q_BIN" "$binary_sha" \
    >/dev/null
}

require_no_model_runtime() {
  local name
  for name in hf2q llama-server llama-cli; do
    if /usr/bin/pgrep -x "$name" >/dev/null 2>&1; then
      echo "calibrated wave requires no existing $name runtime" >&2
      /usr/bin/pgrep -flx "$name" >&2 || true
      return 1
    fi
  done
}

verify_sha256_sidecar() {
  local receipt=$1
  [[ -s "$receipt" ]] || {
    echo "receipt is missing or empty: $receipt" >&2
    return 1
  }
  [[ -s "$receipt.sha256" ]] || {
    echo "receipt checksum sidecar is missing or empty: $receipt.sha256" >&2
    return 1
  }
  shasum -a 256 -c "$receipt.sha256" >/dev/null
}

verify_model() {
  local family=$1
  local model=$2
  local expected=$3
  local expected_architecture=$4
  local model_info="$OUT_ROOT/$family/model-info.txt"
  local architecture architecture_lines
  ensure_guard_health
  assert_exact_binary
  mkdir -p "$OUT_ROOT/$family"
  hf2q_release_prepare_model_verification "$model" "$expected" \
    "$OUT_ROOT/$family/model-verification.json" \
    "$HF2Q_MODEL_VERIFICATION_CACHE_DIR"
  printf '%s  %s\n' "$expected" "$model" > "$OUT_ROOT/$family/model.sha256"
  "$HF2Q_BIN" info --model "$model" >"$model_info"
  architecture_lines=$(grep -Ec '^Architecture: ' "$model_info" || true)
  [[ "$architecture_lines" == 1 ]] || {
    echo "model info does not contain exactly one architecture: $model" >&2
    return 1
  }
  architecture=$(awk '/^Architecture: / {print $2}' "$model_info")
  [[ "$architecture" == "$expected_architecture" ]] || {
    echo "release model architecture mismatch for $family: expected $expected_architecture, got $architecture" >&2
    return 1
  }
}

current_dir=""
current_log=""
current_url=""

start_server() {
  local family=$1
  local phase=$2
  local launcher=$3
  local model=$4
  local port=$5
  local max_slots=$6
  local context_len=${7:-}
  local kv_budget=${8:-}
  local model_sha256 model_verification_receipt
  local -a launcher_env

  # Every phase executes only the immutable release binary sealed outside
  # Cargo's target; native test harnesses are also prebuilt in the build ticket.
  assert_exact_binary
  ensure_guard_health
  case "$family" in
    gemma)
      model_sha256=$GEMMA_MODEL_SHA256
      model_verification_receipt="$OUT_ROOT/gemma/model-verification.json"
      ;;
    qwen)
      model_sha256=$QWEN_MODEL_SHA256
      model_verification_receipt="$OUT_ROOT/qwen/model-verification.json"
      ;;
    qwen38)
      model_sha256=$QWEN38_MODEL_SHA256
      model_verification_receipt="$OUT_ROOT/qwen38/model-verification.json"
      ;;
    *)
      echo "unknown release model family: $family" >&2
      return 1
      ;;
  esac
  hf2q_release_verify_model "$model" "$model_sha256" \
    "$model_verification_receipt"
  current_dir="$OUT_ROOT/$family/$phase"
  current_log="$current_dir/server.log"
  current_url="http://127.0.0.1:$port"
  mkdir -p "$current_dir"
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN 2>/dev/null | rg -q .; then
    echo "release gate port already in use: $port" >&2
    return 1
  fi
  launcher_env=(MODEL="$model" PORT="$port" HF2Q_BIN="$HF2Q_BIN" MAX_SLOTS="$max_slots")
  [[ -z "$kv_budget" ]] || launcher_env+=(KV_CACHE_BUDGET_BYTES="$kv_budget")
  if [[ "$family" == gemma ]]; then
    local disabled_mmproj="$current_dir/mmproj-disabled"
    [[ ! -e "$disabled_mmproj" ]] || return 1
    launcher_env+=(MMPROJ="$disabled_mmproj")
  fi
  if [[ "$family" == qwen38 ]]; then
    launcher_env+=(QWEN38_VISION=off THINKING_TOKEN_BUDGET=0 REP_PENALTY=1.0)
  fi
  if [[ -n "$context_len" ]]; then
    env "${launcher_env[@]}" "$launcher" --ctx "$context_len" >"$current_log" 2>&1 &
  else
    env "${launcher_env[@]}" "$launcher" >"$current_log" 2>&1 &
  fi
  server_pid=$!
  wait_ready "$current_url" "$current_log"
}

finish_server_phase() {
  local ready_file="$current_dir/readyz.json"
  local ready_code
  ready_code=$(curl --silent --show-error --max-time 3 -o "$ready_file" \
    -w '%{http_code}' "$current_url/readyz")
  [[ "$ready_code" == 200 ]] || return 1
  stop_server
  if rg -n 'GPU Timeout|SubmissionsIgnored|engine_unhealthy|panicked at|fatal command.buffer' \
    "$current_log" >"$current_dir/fatal.log"; then
    cat "$current_dir/fatal.log" >&2
    return 1
  fi
  : >"$current_dir/fatal.log"
  sha256_file "$current_log" >"$current_dir/server.log.sha256"
  ensure_guard_health
}

run_lifecycle() {
  local family=$1
  local context_lines=$2
  local out="$OUT_ROOT/$family/lifecycle"
  mkdir -p "$out"
  BASE_URL="$current_url" \
  OUT_DIR="$out" \
  RUN_ID="release-${EXPECTED_SHA:0:12}-$family" \
  CONTEXT_LINES="$context_lines" \
  CURL_MAX_TIME_SECONDS=1800 \
  SEMANTIC_WAIT_SECONDS=300 \
    scripts/test_agentic_cache_lifecycle.sh \
      >"$out/stdout.log" 2>"$out/stderr.log"
  jq -e '.status == "pass"' "$out/summary.json" >/dev/null
  sha256_file "$out/summary.json" >"$out/summary.json.sha256"
}

run_r2c_structured_outputs() {
  local family=$1
  local model_sha256
  local out="$OUT_ROOT/$family/r2c-structured"
  local artifacts="$out/artifacts"
  local harness_summary="$out.stdout"
  case "$family" in
    gemma) model_sha256=$GEMMA_MODEL_SHA256 ;;
    qwen) model_sha256=$QWEN_MODEL_SHA256 ;;
    qwen38) model_sha256=$QWEN38_MODEL_SHA256 ;;
    *) echo "unsupported r2c release-gate family: $family" >&2; return 2 ;;
  esac
  mkdir -p "$out"
  BASE_URL="$current_url" MAX_TOKENS=2048 ARTIFACT_DIR="$artifacts" \
    scripts/test_r2c_structured_outputs.sh \
      >"$harness_summary.tmp" 2>"$out.stderr"
  mv "$harness_summary.tmp" "$harness_summary"
  bash scripts/write_r2c_structured_output_receipt.sh "$out" "$family" \
    "$EXPECTED_SHA" "$EXPECTED_VERSION" "$CRATE_SHA256" "$binary_sha" \
    "$model_sha256" "$harness_summary"
}

prepare_models_and_fixtures() {
if [[ "$release_profile" == qwen38-gqa-benchmark ]]; then
  verify_model qwen38 "$QWEN38_MODEL" "$QWEN38_MODEL_SHA256" qwen35
  mkdir -p "$OUT_ROOT/fixtures"
  return
fi
verify_model gemma "$GEMMA_MODEL" "$GEMMA_MODEL_SHA256" gemma4
verify_model qwen "$QWEN_MODEL" "$QWEN_MODEL_SHA256" qwen35moe
verify_model qwen38 "$QWEN38_MODEL" "$QWEN38_MODEL_SHA256" qwen35

mkdir -p "$OUT_ROOT/fixtures"
HF2Q_QWEN36_WATCHDOG_FIXTURE_MODEL="$QWEN_MODEL" \
HF2Q_QWEN36_WATCHDOG_FIXTURE_OUTPUT="$OUT_ROOT/fixtures/public-347.json" \
HF2Q_QWEN36_WATCHDOG_SHORT_FIXTURE_OUTPUT="$OUT_ROOT/fixtures/public-short.json" \
  "$debug_test_binary" \
    public_347_tool_fixture_renders_to_exact_87972_tokens \
    --ignored --test-threads=1 >"$OUT_ROOT/fixtures/generator.log" 2>&1
test "$(sha256_file "$OUT_ROOT/fixtures/public-347.json")" = \
  "3558d4f4b251ed833ee7da1b037fa3f241a4309590d45930b525b690f543a31e"
test "$(sha256_file "$OUT_ROOT/fixtures/public-short.json")" = \
  "082e435421bc351f97656a2f75cce936aa3e0f8bbddebcb70b7e1bb0de0c457d"

}
work_qwen_process_a() {
  start_server qwen process-a scripts/serve_qwen36_opencode.sh \
    "$QWEN_MODEL" 18081 4
  BASE_URL="$current_url" SERVER_PID="$server_pid" SERVER_LOG="$current_log" \
  BINARY_PATH="$HF2Q_BIN" BINARY_SHA256="$binary_sha" \
  MODEL_PATH="$QWEN_MODEL" MODEL_SHA256="$QWEN_MODEL_SHA256" \
  HF2Q_MODEL_VERIFICATION_RECEIPT="$OUT_ROOT/qwen/model-verification.json" \
  FIXTURE_JSON="$OUT_ROOT/fixtures/public-347.json" \
  SHORT_FIXTURE_JSON="$OUT_ROOT/fixtures/public-short.json" MAX_SLOTS=4 \
  EXPECTED_PATH=/opt/hf2q/Cargo.toml \
  TOOL_RESULT_PATH="$PWD/Cargo.toml" \
  TOOL_RESULT_SUCCESS_PREFIX=$'Result from the completed read_file call. The call succeeded; use this result to answer the user without calling read_file again. File follows:\n' \
  AGENTIC_SYSTEM_PROMPT='You are an agentic coding assistant. Use the provided tools directly whenever they are needed. Never describe, imitate, or wrap a tool call in Markdown or a code fence.' \
  OUT_DIR="$OUT_ROOT/qwen/cumulative" scripts/test_qwen36_cumulative_release.sh \
    >"$OUT_ROOT/qwen/cumulative.stdout" 2>"$OUT_ROOT/qwen/cumulative.stderr"
  verify_sha256_sidecar "$OUT_ROOT/qwen/cumulative/cumulative-release-summary.json"
  run_lifecycle qwen 2800
  run_r2c_structured_outputs qwen
  finish_server_phase
}

work_qwen_process_b() {
  start_server qwen process-b scripts/serve_qwen36_opencode.sh \
    "$QWEN_MODEL" 18081 1
  BASE_URL="$current_url" SERVER_PID="$server_pid" SERVER_LOG="$current_log" \
  BINARY_PATH="$HF2Q_BIN" BINARY_SHA256="$binary_sha" \
  MODEL_PATH="$QWEN_MODEL" MODEL_SHA256="$QWEN_MODEL_SHA256" \
  HF2Q_MODEL_VERIFICATION_RECEIPT="$OUT_ROOT/qwen/model-verification.json" \
  FIXTURE_JSON="$OUT_ROOT/fixtures/public-347.json" \
  SHORT_FIXTURE_JSON="$OUT_ROOT/fixtures/public-short.json" MAX_SLOTS=1 \
  REQUIRE_PROVENANCE=1 OUT_DIR="$OUT_ROOT/qwen/cancellation" \
    scripts/test_qwen36_prefill_cancellation.sh \
      >"$OUT_ROOT/qwen/cancellation.stdout" 2>"$OUT_ROOT/qwen/cancellation.stderr"
  verify_sha256_sidecar "$OUT_ROOT/qwen/cancellation/cancellation-summary.json"
  qwen36_validate_cancellation_transaction_counts \
    "$OUT_ROOT/qwen/cancellation/cancellation-summary.json"
  finish_server_phase
}


work_qwen38_structured() {
  start_server qwen38 structured-outputs scripts/serve_qwen38_opencode.sh \
    "$QWEN38_MODEL" 18083 1
  run_r2c_structured_outputs qwen38
  finish_server_phase
}

work_omp() {
  local family=$1
  require_no_model_runtime
  # Qwen4 and Inkling still ask for this switch; remove it with the switch.
  HF2Q_UNSAFE_EXPERIMENTS=1 python3 "$script_dir/omp_release_check.py" "$family" "$OUT_ROOT/$family/omp"
}

run_gemma_wave() {
  local out="$OUT_ROOT/gemma/wave"
  mkdir -p "$out"
  BASE_URL="$current_url" FAMILY=gemma4 AGENTS=4 \
  WAVE_ID=wave REQUIRE_COLD_FIRST=1 \
  OUT_DIR="$out/agents" scripts/test_full_context_agent_slots.sh \
    >"$out/summary.json.tmp" 2>"$out/harness.stderr"
  jq -e \
    '.status == "pass" and .family == "gemma4" and .concurrent_agents == 4 and .require_cold_first == 1 and all(.agents[]; .cold_cached_tokens == 0)' \
    "$out/summary.json.tmp" >/dev/null
  mv "$out/summary.json.tmp" "$out/summary.json"
}

work_gemma_process_a() {
  # The wave runs first on a fresh server so its cold turns are really cold.
  require_no_model_runtime
  start_server gemma process-a scripts/serve_gemma4_opencode.sh \
    "$GEMMA_MODEL" 18082 4
  run_gemma_wave
  run_r2c_structured_outputs gemma
  finish_server_phase
}

work_gemma_process_b() {
  # The same server, started again.
  start_server gemma process-b scripts/serve_gemma4_opencode.sh \
    "$GEMMA_MODEL" 18082 4
  BASE_URL="$current_url" SERVER_PID="$server_pid" SERVER_LOG="$current_log" \
  BINARY_PATH="$HF2Q_BIN" BINARY_SHA256="$binary_sha" \
  MODEL_PATH="$GEMMA_MODEL" MODEL_SHA256="$GEMMA_MODEL_SHA256" MAX_SLOTS=4 \
  HF2Q_MODEL_VERIFICATION_RECEIPT="$OUT_ROOT/gemma/model-verification.json" \
  CURL_MAX_TIME_SECONDS=1800 CANCELLATION_WAIT_SECONDS=180 \
  OUT_DIR="$OUT_ROOT/gemma/overlap" scripts/test_gemma4_long_short_overlap.sh \
    >"$OUT_ROOT/gemma/overlap.stdout" 2>"$OUT_ROOT/gemma/overlap.stderr"
  verify_sha256_sidecar "$OUT_ROOT/gemma/overlap/summary.json"
  run_lifecycle gemma 2800
  finish_server_phase
}

work_finalize_qwen38_gqa() {
  local out="$OUT_ROOT/qwen38/long-decode/final"
  bash "$script_dir/verify_qwen38_long_decode_receipt.sh" release "$out" \
    "$EXPECTED_SHA" "$CRATE_SHA256" "$binary_sha" "$QWEN38_MODEL_SHA256"
  jq -n \
    --argjson phase_ledger "$phase_ledger" \
    --arg profile "$release_profile" \
    --arg source_sha "$EXPECTED_SHA" --arg version "$EXPECTED_VERSION" \
    --arg standalone_candidate_run_id "$STANDALONE_CANDIDATE_RUN_ID" \
    --arg crate_sha256 "$CRATE_SHA256" --arg binary_sha256 "$binary_sha" \
    --arg power_initial_source "$release_initial_power_source" \
    --arg power_final_source "$release_final_power_source" \
    --arg power_mode_name "$release_power_mode_name" \
    --argjson power_mode_code "$release_power_mode_code" \
    --argjson power_policy_guarded "$power_policy_guarded" \
    --argjson power_guarded_ac "$power_guarded_ac" \
    --arg model_path "$QWEN38_MODEL" --arg model_sha "$QWEN38_MODEL_SHA256" \
    --argjson model_bytes "$(stat -f '%z' "$QWEN38_MODEL")" \
    --arg model_info_sha "$(sha256_file "$OUT_ROOT/qwen38/model-info.txt")" \
    --arg receipt_sha "$(sha256_file "$out/receipt.json")" \
    --arg provenance_sha "$dependency_provenance_receipt_sha" \
    --slurpfile receipt "$out/receipt.json" \
    --slurpfile dependency_provenance "$dependency_provenance_receipt" \
    'if ($receipt | length) != 1 or $receipt[0].status != "pass"
      or ($dependency_provenance | length) != 1
    then error("diagnostic release receipts must contain one passing document")
    else {
      kind:"hf2q.cache-lifecycle-release-manifest",schema_version:3,status:"pass",
      profile:$profile,phase_ledger:$phase_ledger,source_sha:$source_sha,
      version:$version,standalone_candidate_run_id:$standalone_candidate_run_id,
      crate_sha256:$crate_sha256,binary_sha256:$binary_sha256,
      dependency_provenance:$dependency_provenance[0],power_guarded_ac:$power_guarded_ac,
      power_policy:{guarded:$power_policy_guarded,cable_required:false,
        initial_source:$power_initial_source,final_source:$power_final_source,
        mode:{name:$power_mode_name,numeric_canary:$power_mode_code}},
      models:{qwen38:{path:$model_path,bytes:$model_bytes,sha256:$model_sha,
        architecture:"qwen35",model_info_sha256:$model_info_sha}},
      receipt_sha256:{qwen38:{long_decode:$receipt_sha},provenance:{dependency:$provenance_sha}},
      families:{qwen38:{status:"pass",long_decode:$receipt[0]}}
    } end' >"$OUT_ROOT/manifest.json.tmp"
  mv "$OUT_ROOT/manifest.json.tmp" "$OUT_ROOT/manifest.json"
  shasum -a 256 "$OUT_ROOT/manifest.json" >"$OUT_ROOT/manifest.json.sha256"
  jq . "$OUT_ROOT/manifest.json"
}

work_finalize() {
phase_ledger=$(python3 "$script_dir/cache_release_orchestrator.py" verify "$OUT_ROOT")
hf2q_release_verify_model "$QWEN38_MODEL" "$QWEN38_MODEL_SHA256" \
  "$OUT_ROOT/qwen38/model-verification.json"
ensure_guard_health
pmset -g assertions > "$OUT_ROOT/power-assertions.after.txt"
release_final_power_source=$QWEN36_POWER_SOURCE
power_policy_guarded=true
if [[ "$release_initial_power_source" == ac \
  && "$release_final_power_source" == ac ]]; then
  power_guarded_ac=true
else
  power_guarded_ac=false
fi
if [[ "$release_profile" == qwen38-gqa-benchmark ]]; then
  work_finalize_qwen38_gqa
  return
fi
hf2q_release_verify_model "$GEMMA_MODEL" "$GEMMA_MODEL_SHA256" \
  "$OUT_ROOT/gemma/model-verification.json"
hf2q_release_verify_model "$QWEN_MODEL" "$QWEN_MODEL_SHA256" \
  "$OUT_ROOT/qwen/model-verification.json"
power_snapshot_manifest="$OUT_ROOT/power-event-snapshots.sha256"
power_snapshot_prefixes=()
while IFS= read -r prefix; do
  power_snapshot_prefixes+=("$prefix")
done < <(qwen36_release_power_snapshot_prefixes)
qwen36_write_power_snapshot_manifest \
  "$OUT_ROOT" "$power_snapshot_manifest" "${power_snapshot_prefixes[@]}"
qwen36_verify_power_snapshot_manifest \
  "$OUT_ROOT" "$power_snapshot_manifest" "${power_snapshot_prefixes[@]}"
power_snapshot_manifest_sha=$(sha256_file "$power_snapshot_manifest")
gemma_bytes=$(stat -f '%z' "$GEMMA_MODEL")
qwen_bytes=$(stat -f '%z' "$QWEN_MODEL")
qwen38_bytes=$(stat -f '%z' "$QWEN38_MODEL")
qwen36_validate_cancellation_transaction_counts \
  "$OUT_ROOT/qwen/cancellation/cancellation-summary.json"
jq -n \
  --argjson phase_ledger "$phase_ledger" \
  --arg status pass \
  --arg profile "$release_profile" \
  --arg source_sha "$EXPECTED_SHA" \
  --arg version "$EXPECTED_VERSION" \
  --arg standalone_candidate_run_id "$STANDALONE_CANDIDATE_RUN_ID" \
  --arg crate_sha256 "$CRATE_SHA256" \
  --arg binary_sha256 "$binary_sha" \
  --arg dependency_provenance_receipt_sha "$dependency_provenance_receipt_sha" \
  --arg power_event_snapshots_sha256 "$power_snapshot_manifest_sha" \
  --arg power_initial_source "$release_initial_power_source" \
  --arg power_final_source "$release_final_power_source" \
  --arg power_mode_name "$release_power_mode_name" \
  --argjson power_mode_code "$release_power_mode_code" \
  --arg gemma_path "$GEMMA_MODEL" \
  --arg qwen_path "$QWEN_MODEL" \
  --arg qwen38_path "$QWEN38_MODEL" \
  --arg gemma_sha "$GEMMA_MODEL_SHA256" \
  --arg qwen_sha "$QWEN_MODEL_SHA256" \
  --arg qwen38_sha "$QWEN38_MODEL_SHA256" \
  --arg gemma_model_info_sha "$(sha256_file "$OUT_ROOT/gemma/model-info.txt")" \
  --arg qwen_model_info_sha "$(sha256_file "$OUT_ROOT/qwen/model-info.txt")" \
  --arg qwen38_model_info_sha "$(sha256_file "$OUT_ROOT/qwen38/model-info.txt")" \
  --arg gemma_lifecycle_sha "$(sha256_file "$OUT_ROOT/gemma/lifecycle/summary.json")" \
  --arg gemma_r2c_sha "$(sha256_file "$OUT_ROOT/gemma/r2c-structured/summary.json")" \
  --arg gemma_overlap_sha "$(sha256_file "$OUT_ROOT/gemma/overlap/summary.json")" \
  --arg gemma_wave_sha "$(sha256_file "$OUT_ROOT/gemma/wave/summary.json")" \
  --arg qwen_lifecycle_sha "$(sha256_file "$OUT_ROOT/qwen/lifecycle/summary.json")" \
  --arg qwen_r2c_sha "$(sha256_file "$OUT_ROOT/qwen/r2c-structured/summary.json")" \
  --arg qwen_cumulative_sha "$(sha256_file "$OUT_ROOT/qwen/cumulative/cumulative-release-summary.json")" \
  --arg qwen_cancellation_sha "$(sha256_file "$OUT_ROOT/qwen/cancellation/cancellation-summary.json")" \
  --arg qwen38_r2c_sha "$(sha256_file "$OUT_ROOT/qwen38/r2c-structured/summary.json")" \
  --argjson power_policy_guarded "$power_policy_guarded" \
  --argjson power_guarded_ac "$power_guarded_ac" \
  --argjson gemma_bytes "$gemma_bytes" \
  --argjson qwen_bytes "$qwen_bytes" \
  --argjson qwen38_bytes "$qwen38_bytes" \
  --slurpfile gemma_lifecycle "$OUT_ROOT/gemma/lifecycle/summary.json" \
  --slurpfile gemma_r2c "$OUT_ROOT/gemma/r2c-structured/summary.json" \
  --slurpfile gemma_overlap "$OUT_ROOT/gemma/overlap/summary.json" \
  --slurpfile gemma_wave "$OUT_ROOT/gemma/wave/summary.json" \
  --slurpfile qwen_lifecycle "$OUT_ROOT/qwen/lifecycle/summary.json" \
  --slurpfile qwen_r2c "$OUT_ROOT/qwen/r2c-structured/summary.json" \
  --slurpfile qwen_cumulative "$OUT_ROOT/qwen/cumulative/cumulative-release-summary.json" \
  --slurpfile qwen_cancellation "$OUT_ROOT/qwen/cancellation/cancellation-summary.json" \
  --slurpfile qwen38_r2c "$OUT_ROOT/qwen38/r2c-structured/summary.json" \
  --arg qwen4_omp_sha "$(sha256_file "$OUT_ROOT/qwen4/omp/summary.json")" \
  --arg inkling_omp_sha "$(sha256_file "$OUT_ROOT/inkling/omp/summary.json")" \
  --slurpfile qwen4_omp "$OUT_ROOT/qwen4/omp/summary.json" \
  --slurpfile inkling_omp "$OUT_ROOT/inkling/omp/summary.json" \
  --slurpfile dependency_provenance "$dependency_provenance_receipt" \
  'if (($qwen_cancellation | length) != 1
      or ($gemma_r2c | length) != 1
      or ($qwen_r2c | length) != 1
      or ($qwen38_r2c | length) != 1) then
    error("required release receipt must contain exactly one JSON document")
  else {
    kind: "hf2q.cache-lifecycle-release-manifest",
    schema_version: 3,
    phase_ledger: $phase_ledger,
    status: $status,
    profile: $profile,
    source_sha: $source_sha,
    version: $version,
    standalone_candidate_run_id: $standalone_candidate_run_id,
    crate_sha256: $crate_sha256,
    binary_sha256: $binary_sha256,
    dependency_provenance: $dependency_provenance[0],
    power_guarded_ac: $power_guarded_ac,
    power_policy: {
      guarded: $power_policy_guarded,
      cable_required: false,
      initial_source: $power_initial_source,
      final_source: $power_final_source,
      mode: {name: $power_mode_name, numeric_canary: $power_mode_code}
    },
    power_event_snapshots_sha256: $power_event_snapshots_sha256,
    models: {
      gemma: {path: $gemma_path, bytes: $gemma_bytes, sha256: $gemma_sha,
        architecture:"gemma4",model_info_sha256:$gemma_model_info_sha},
      qwen: {path: $qwen_path, bytes: $qwen_bytes, sha256: $qwen_sha,
        architecture:"qwen35moe",model_info_sha256:$qwen_model_info_sha},
      qwen38: {path: $qwen38_path, bytes: $qwen38_bytes, sha256: $qwen38_sha,
        architecture:"qwen35",model_info_sha256:$qwen38_model_info_sha}
    },
    receipt_sha256: {
      gemma:{lifecycle:$gemma_lifecycle_sha,structured_outputs:$gemma_r2c_sha,overlap:$gemma_overlap_sha,wave:$gemma_wave_sha},
      qwen:{lifecycle:$qwen_lifecycle_sha,structured_outputs:$qwen_r2c_sha,cumulative:$qwen_cumulative_sha,cancellation:$qwen_cancellation_sha},
      qwen38:{structured_outputs:$qwen38_r2c_sha},
      omp:{qwen4:$qwen4_omp_sha,inkling:$inkling_omp_sha},
      provenance:{dependency:$dependency_provenance_receipt_sha}
    },
    families: {
      gemma: {status:"pass",structured_outputs:$gemma_r2c[0],lifecycle:$gemma_lifecycle[0],overlap_and_cancellation:$gemma_overlap[0],agent_wave:$gemma_wave[0]},
      qwen: {status:"pass",structured_outputs:$qwen_r2c[0],lifecycle:$qwen_lifecycle[0],cumulative:$qwen_cumulative[0],cancellation:$qwen_cancellation[0]},
      qwen38: {status:"pass",structured_outputs:$qwen38_r2c[0]}
    },
    omp:{qwen4:$qwen4_omp[0],inkling:$inkling_omp[0]}
  } end' > "$OUT_ROOT/manifest.json.tmp"
mv "$OUT_ROOT/manifest.json.tmp" "$OUT_ROOT/manifest.json"
shasum -a 256 "$OUT_ROOT/manifest.json" >"$OUT_ROOT/manifest.json.sha256"
jq --arg mlx_native_version "$RELEASE_MLX_NATIVE_VERSION" --arg mlx_native_checksum "$RELEASE_MLX_NATIVE_CHECKSUM" -e '
  (.power_event_snapshots_sha256 | test("^[0-9a-f]{64}$"))
  and .power_policy.guarded == true
  and .power_policy.cable_required == false
  and (.power_policy.initial_source == "ac"
    or .power_policy.initial_source == "battery")
  and (.power_policy.final_source == "ac"
    or .power_policy.final_source == "battery")
  and ((.power_policy.mode.name == "high"
      and .power_policy.mode.numeric_canary == 2)
    or (.power_policy.mode.name == "automatic"
      and .power_policy.mode.numeric_canary == 0
      and .power_policy.initial_source == "ac"
      and .power_policy.final_source == "ac"))
  and (.power_guarded_ac == (.power_policy.initial_source == "ac"
    and .power_policy.final_source == "ac"))
  and .models.gemma.architecture == "gemma4"
  and .models.qwen.architecture == "qwen35moe"
  and .models.qwen38.architecture == "qwen35"
  and all(.models.gemma,.models.qwen,.models.qwen38;
    .model_info_sha256 | test("^[0-9a-f]{64}$"))
  and all(.receipt_sha256[][]; test("^[0-9a-f]{64}$"))
  and all(.families.gemma,.families.qwen,.families.qwen38;
    .structured_outputs.status == "pass"
    and .structured_outputs.harness.stage6_review_lens_unary_valid == true
    and .structured_outputs.harness.stage6_nested_refs_oneof_unary_valid == true
    and .structured_outputs.harness.stage9_cwe_unary_valid == true
    and .structured_outputs.harness.stage9_cwe_sse_valid == true
    and .structured_outputs.harness.stage9_related_cwe_unary_valid == true
    and .structured_outputs.harness.stage9_null_conditional_unary_valid == true
    and .structured_outputs.harness.stage9_null_conditional_sse_valid == true
    and .structured_outputs.harness.adversarial_const_additional_properties_enforced == true)
  and .dependency_provenance.schema_version == 1
  and .dependency_provenance.status == "pass"
  and .dependency_provenance.package.source == "packed-crate"
  and .dependency_provenance.package.crate_sha256 == .crate_sha256
  and .dependency_provenance.build.cargo_target_checkout_disjoint == true
  and .dependency_provenance.build.rust_build_override_env_cleared == true
  and .dependency_provenance.dependency.name == "mlx-native"
  and .dependency_provenance.dependency.version == $mlx_native_version
  and .dependency_provenance.dependency.source
    == "registry+https://github.com/rust-lang/crates.io-index"
  and .dependency_provenance.dependency.checksum
    == $mlx_native_checksum
' "$OUT_ROOT/manifest.json" >/dev/null
jq . "$OUT_ROOT/manifest.json"
}

load_thermal_probe() {
  local evidence
  if [[ "$work_id" == build-* ]]; then
    evidence=$(jq -ec . "$OUT_ROOT/build/thermal-probe.json")
  else
    evidence=$(jq -ec .thermal_probe "$OUT_ROOT/build/inventory.json")
  fi
  THERMAL_PROBE_BIN=$(jq -er .path <<<"$evidence")
  THERMAL_PROBE_SOURCE=$(jq -er .source <<<"$evidence")
  THERMAL_PROBE_COMPILER=$(jq -er .compiler <<<"$evidence")
  THERMAL_PROBE_COMPILER_VERSION=$(jq -er .compiler_version <<<"$evidence")
  THERMAL_PROBE_OWNED_DIR=""
  [[ "$THERMAL_PROBE_BIN" == "$OUT_ROOT/build/macos-thermal-probe" \
    && -x "$THERMAL_PROBE_BIN" && ! -L "$THERMAL_PROBE_BIN" ]]
  test "$(sha256_file "$THERMAL_PROBE_BIN")" = "$(jq -er .sha256 <<<"$evidence")"
  test "$(sha256_file "$THERMAL_PROBE_SOURCE")" = "$(jq -er .source_sha256 <<<"$evidence")"
  test "$(sha256_file "$THERMAL_PROBE_COMPILER")" = "$(jq -er .compiler_sha256 <<<"$evidence")"
}

load_test_binary() {
  local role=$1
  local evidence path
  if [[ "$work_id" == build-* ]]; then
    evidence=$(jq -ec . "$OUT_ROOT/build/$role.json")
  else
    evidence=$(jq -ec --arg role "$role" \
      '.test_binaries[] | select(.role == $role)' "$OUT_ROOT/build/inventory.json")
  fi
  path=$(jq -er .path <<<"$evidence")
  [[ "$path" == "$OUT_ROOT/build/"* && -x "$path" && ! -L "$path" ]]
  test "$(sha256_file "$path")" = "$(jq -er .sha256 <<<"$evidence")"
  printf '%s\n' "$path"
}

work_build_probe() {
  trap on_exit EXIT
  trap 'exit 1' INT TERM
  require_no_model_runtime
  thermal_prepare_probe
  cp "$THERMAL_PROBE_BIN" "$OUT_ROOT/build/macos-thermal-probe"
  chmod 555 "$OUT_ROOT/build/macos-thermal-probe"
  jq -n --arg path "$OUT_ROOT/build/macos-thermal-probe" \
    --arg sha256 "$(sha256_file "$OUT_ROOT/build/macos-thermal-probe")" \
    --arg source "$THERMAL_PROBE_SOURCE" \
    --arg source_sha256 "$(sha256_file "$THERMAL_PROBE_SOURCE")" \
    --arg compiler "$THERMAL_PROBE_COMPILER" \
    --arg compiler_sha256 "$(sha256_file "$THERMAL_PROBE_COMPILER")" \
    --arg compiler_version "$THERMAL_PROBE_COMPILER_VERSION" \
    '{path:$path,sha256:$sha256,source:$source,source_sha256:$source_sha256,
      compiler:$compiler,compiler_sha256:$compiler_sha256,compiler_version:$compiler_version}' \
    >"$OUT_ROOT/build/thermal-probe.json"
  thermal_cleanup_probe
  load_thermal_probe
  start_guards

  # Source-bound release_gate_preflight.sh predicates, using the one persisted
  # probe rather than compiling a second probe outside the build ticket.
  local swap_used free_line free_pct
  swap_used=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
  if awk -v s="$swap_used" 'BEGIN { exit !(s + 0 > 0.5) }'; then
    echo "preflight: swap in use (${swap_used}M); reboot before running the gate" >&2
    return 1
  fi
  free_line=$(memory_pressure -Q 2>/dev/null | tail -1)
  free_pct=${free_line##*: }
  free_pct=${free_pct%\%}
  [[ "$free_pct" =~ ^[0-9]+$ ]] || {
    echo "preflight: cannot read system-wide free memory percentage" >&2; return 1;
  }
  (( free_pct >= 90 )) || {
    echo "preflight: free memory ${free_pct}% (< 90%); close applications or reboot" >&2
    return 1
  }
  thermal_read_state
  thermal_require_workload_state preflight || return 1
  printf 'preflight: host clean (no runtimes, %sM swap, %s%% free, thermal %s)\n' \
    "$swap_used" "$free_pct" "$THERMAL_STATE" >"$OUT_ROOT/build/preflight.log"
  chmod 444 "$OUT_ROOT/build/thermal-probe.json" "$OUT_ROOT/build/power-policy.json"
}

build_test_binary() {
  local role=$1
  local destination=$2
  local target_name=$3
  shift 3
  local build_log="$OUT_ROOT/build/$role.jsonl"
  local executable
  require_no_model_runtime
  command -v cargo >/dev/null
  cargo test --locked --no-run --message-format=json "$@" >"$build_log"
  executable=$(jq -rs --arg target_name "$target_name" '
    [.[] | select(.reason == "compiler-artifact" and .profile.test == true
      and .target.name == $target_name) | .executable]
    | map(select(type == "string" and length > 0)) | last // empty
  ' "$build_log")
  [[ -n "$executable" && -x "$executable" ]] || {
    echo "failed to resolve prebuilt $role test executable" >&2; return 1;
  }
  cp "$executable" "$destination"
  chmod 555 "$destination"
  jq -n --arg role "$role" --arg path "$destination" \
    --arg sha256 "$(sha256_file "$destination")" \
    --arg build_log "$build_log" --arg build_log_sha256 "$(sha256_file "$build_log")" \
    '{role:$role,path:$path,sha256:$sha256,build_log:$build_log,
      build_log_sha256:$build_log_sha256}' >"$OUT_ROOT/build/$role.json"
  chmod 444 "$build_log" "$OUT_ROOT/build/$role.json"
}

work_build_fixtures() {
  require_no_model_runtime
  prepare_dependency_provenance
  debug_test_binary=$(load_test_binary debug-bin)
  prepare_models_and_fixtures
  local fixtures
  fixtures=$(
    find "$OUT_ROOT/fixtures" -type f -print | LC_ALL=C sort |
    while IFS= read -r path; do
      jq -n --arg path "$path" --arg sha256 "$(sha256_file "$path")" \
        '{path:$path,sha256:$sha256}'
    done | jq -s .
  )
  jq -n --slurpfile debug "$OUT_ROOT/build/debug-bin.json" \
    --slurpfile thermal_probe "$OUT_ROOT/build/thermal-probe.json" \
    --argjson fixtures "$fixtures" \
    --arg binary_path "$HF2Q_BIN" --arg binary_sha256 "$binary_sha" \
    '{schema_version:1,test_binaries:[$debug[0]],
      thermal_probe:$thermal_probe[0],fixtures:$fixtures,
      release_binary:{path:$binary_path,sha256:$binary_sha256}}' \
    >"$OUT_ROOT/build/inventory.json"
  chmod 444 "$OUT_ROOT/build/inventory.json"
}

# Only authenticated helper-owned tickets reach this dispatch. No model phase
# prepares a compiler, builds a harness, or regenerates a fixture.
export OUT_ROOT HF2Q_BIN HF2Q_MODEL_VERIFICATION_CACHE_DIR
binary_sha=$EXPECTED_BINARY_SHA256
assert_exact_binary
dependency_provenance_evidence="$OUT_ROOT/dependency-provenance"
dependency_provenance_receipt="$dependency_provenance_evidence/receipt.json"
if [[ "$work_id" == build-* ]]; then
  power_dir="$OUT_ROOT/build/$work_id"
else
  power_dir="$OUT_ROOT/phases/$work_id"
fi
mkdir -p "$OUT_ROOT/build" "$power_dir"
if [[ "$work_id" == build-probe ]]; then
  work_build_probe
  exit
fi
load_thermal_probe
start_guards
case "$work_id" in
  build-debug)
    build_test_binary debug-bin "$OUT_ROOT/build/hf2q-debug-tests" hf2q --bin hf2q
    exit ;;
  build-fixtures)
    work_build_fixtures
    exit ;;
esac
dependency_provenance_receipt_sha=$(sha256_file "$dependency_provenance_receipt")
case "$work_id" in
  gemma-process-a) work_gemma_process_a ;;
  gemma-process-b) work_gemma_process_b ;;
  qwen-process-a) work_qwen_process_a ;;
  qwen-process-b) work_qwen_process_b ;;
  qwen38-long-decode-trial-1) run_qwen38_long_decode_trial 1 ;;
  qwen38-long-decode-trial-2) run_qwen38_long_decode_trial 2 ;;
  qwen38-long-decode-trial-3) run_qwen38_long_decode_trial 3 ;;
  qwen38-long-decode-trial-4) run_qwen38_long_decode_trial 4 ;;
  qwen38-long-decode-aggregate) run_qwen38_long_decode_aggregate ;;
  qwen38-structured) work_qwen38_structured ;;
  qwen4-omp) work_omp qwen4 ;;
  inkling-omp) work_omp inkling ;;
  finalize) work_finalize ;;
esac

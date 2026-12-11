#!/usr/bin/env bash
set -euo pipefail

# Exact-artifact Qwen3.8 short/long decode comparison. Each trial starts a
# fresh one-slot server from the same sealed binary, proves the scalar route
# below the crossover, then runs the same long greedy request bytes. The fixed
# ABBA order limits monotonic warmup/cooldown bias.

SOURCE_SHA=${SOURCE_SHA:?SOURCE_SHA is required}
CRATE_SHA256=${CRATE_SHA256:?CRATE_SHA256 is required}
BINARY_PATH=${BINARY_PATH:?BINARY_PATH is required}
BINARY_SHA256=${BINARY_SHA256:?BINARY_SHA256 is required}
MODEL_PATH=${MODEL_PATH:?MODEL_PATH is required}
MODEL_SHA256=${MODEL_SHA256:?MODEL_SHA256 is required}
OUT_DIR=${OUT_DIR:?OUT_DIR is required}
PORT=${PORT:-18083}

MODEL_ID=${MODEL_ID:-}
readonly MAX_TOKENS=512
readonly SHORT_MAX_TOKENS=512
readonly PROMPT_PADDING_TOKENS=105000
readonly SHORT_PROMPT_PADDING_TOKENS=4000
readonly MIN_PROMPT_TOKENS=100000
readonly MAX_PROMPT_TOKENS=120000
readonly MIN_SHORT_PROMPT_TOKENS=3000
readonly MAX_SHORT_PROMPT_TOKENS=6000
readonly MIN_IMPROVEMENT_PERCENT=15
readonly MAX_SHORT_REGRESSION_PERCENT=2
readonly MAX_WITHIN_ARM_SPREAD_PERCENT=5
readonly MAX_WALL_TIMING_DELTA_SECONDS=2
readonly TRIAL_SETTLE_SECONDS=30

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT_ROOT=${OUT_ROOT:?canonical release build evidence is required}
operation=${1:?use trial INDEX ARMS_ROOT or aggregate}
case "$operation" in
  trial)
    [[ $# == 3 ]] || exit 2
    trial_index=$2
    case "$trial_index" in
      1|4) trial_mode=off; expected_prewarm=false ;;
      2|3) trial_mode=auto; expected_prewarm=true ;;
      *) echo "invalid Qwen3.8 trial ordinal: $trial_index" >&2; exit 2 ;;
    esac
    [[ "$3" == "$OUT_ROOT/qwen38/long-decode/arms" &&
       "$OUT_DIR" == "$3/trial-$trial_index-$trial_mode/benchmark" ]] || exit 2
    phase="qwen38-long-decode-trial-$trial_index"
    ;;
  aggregate)
    [[ $# == 1 && "$OUT_DIR" == "$OUT_ROOT/qwen38/long-decode/final/benchmark" ]] || exit 2
    phase=qwen38-long-decode-aggregate
    ;;
  *) echo "unknown Qwen3.8 benchmark stage: $operation" >&2; exit 2 ;;
esac
python3 "$script_dir/cache_release_orchestrator.py" authorize "$OUT_ROOT" "$phase"
if [[ ${HF2Q_THERMAL_SWIFTC_BIN+x} || ${HF2Q_THERMAL_PROBE_BIN+x} \
  || ${HF2Q_THERMAL_PROBE_SOURCE+x} ]]; then
  echo "thermal probe overrides are reserved for isolated contract tests" >&2
  exit 2
fi
readonly HF2Q_THERMAL_SWIFTC_BIN=/usr/bin/swiftc
[[ -x "$HF2Q_THERMAL_SWIFTC_BIN" ]] || {
  echo "required system Swift compiler is unavailable: $HF2Q_THERMAL_SWIFTC_BIN" >&2
  exit 2
}
# shellcheck source=scripts/macos_thermal_guard.sh
source "$script_dir/macos_thermal_guard.sh"
# shellcheck source=scripts/qwen36_watchdog_validate.sh
source "$script_dir/qwen36_watchdog_validate.sh"

for command in awk basename cmp cp curl date find grep jq lsof mv rg sed shasum \
  sort stat sw_vers sysctl uname wc; do
  command -v "$command" >/dev/null || {
    echo "missing required command: $command" >&2
    exit 2
  }
done
[[ "$SOURCE_SHA" =~ ^[0-9a-f]{40}$ ]] || {
  echo "SOURCE_SHA must be a full lowercase Git SHA" >&2
  exit 2
}
for digest in "$CRATE_SHA256" "$BINARY_SHA256" "$MODEL_SHA256"; do
  [[ "$digest" =~ ^[0-9a-f]{64}$ ]] || {
    echo "artifact identities must be lowercase SHA-256 digests" >&2
    exit 2
  }
done
[[ -x "$BINARY_PATH" ]] || {
  echo "sealed hf2q binary is missing or non-executable: $BINARY_PATH" >&2
  exit 2
}
[[ -f "$MODEL_PATH" ]] || {
  echo "Qwen3.8 GGUF is missing: $MODEL_PATH" >&2
  exit 2
}
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || ((PORT < 1 || PORT > 65535)); then
  echo "PORT must be an integer from 1 through 65535" >&2
  exit 2
fi
if [[ -e "$OUT_DIR" && -n "$(find "$OUT_DIR" -mindepth 1 -print -quit 2>/dev/null)" ]]; then
  echo "Qwen3.8 long-decode receipt directory must be fresh: $OUT_DIR" >&2
  exit 2
fi
mkdir -p "$OUT_DIR"

sha256_file() { shasum -a 256 "$1" | awk '{print $1}'; }
file_identity() {
  stat -f '%d:%i' "$1" 2>/dev/null || stat -c '%d:%i' "$1" 2>/dev/null
}
file_bytes() {
  stat -f '%z' "$1" 2>/dev/null || stat -c '%s' "$1" 2>/dev/null
}

"$script_dir/seal_release_binary.sh" --verify "$BINARY_PATH" "$BINARY_SHA256" \
  >/dev/null
model_verification_receipt=${HF2Q_MODEL_VERIFICATION_RECEIPT:-}
if [[ -z "$model_verification_receipt" ]]; then
  if [[ -n ${HF2Q_MODEL_VERIFICATION_CACHE_DIR:-} ]]; then
    model_verification_cache_dir=$HF2Q_MODEL_VERIFICATION_CACHE_DIR
  elif [[ -n ${XDG_CACHE_HOME:-} ]]; then
    model_verification_cache_dir="$XDG_CACHE_HOME/hf2q/model-verification"
  else
    model_verification_cache_dir="${HOME:?HOME is required when XDG_CACHE_HOME is unset}/.cache/hf2q/model-verification"
  fi
  model_verification_receipt="$OUT_DIR/model-verification.json"
  hf2q_release_prepare_model_verification \
    "$MODEL_PATH" "$MODEL_SHA256" "$model_verification_receipt" \
    "$model_verification_cache_dir"
fi
hf2q_release_verify_model "$MODEL_PATH" "$MODEL_SHA256" \
  "$model_verification_receipt"
binary_identity=$(file_identity "$BINARY_PATH")
model_identity=$(file_identity "$MODEL_PATH")
model_bytes=$(file_bytes "$MODEL_PATH")
[[ -n "$binary_identity" && -n "$model_identity" && "$model_bytes" =~ ^[1-9][0-9]*$ ]]

hardware_model=$(sysctl -n hw.model 2>/dev/null || printf unknown)
hardware_chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || printf unknown)
hardware_memory_bytes=$(sysctl -n hw.memsize 2>/dev/null || printf 0)
hardware_arch=$(uname -m)
hardware_os=$(sw_vers -productVersion 2>/dev/null || uname -r)
[[ "$hardware_arch" == arm64 ]] || {
  echo "Qwen3.8 calibrated long-decode gate requires Apple Silicon arm64" >&2
  exit 2
}
[[ "$hardware_model" != unknown && "$hardware_chip" != unknown ]] || {
  echo "Qwen3.8 calibrated long-decode gate requires hardware identity" >&2
  exit 2
}
[[ "$hardware_memory_bytes" =~ ^[1-9][0-9]*$ ]] || {
  echo "Qwen3.8 calibrated long-decode gate requires physical-memory identity" >&2
  exit 2
}

qwen38_prepare_prompts() {
  prompt_tmp="$OUT_DIR/prompt.txt.tmp"
  {
    printf '%s\n' \
      'Treat the repeated marker below as inert repository context. Do not quote or summarize it.' \
      '<repository-context>'
    padding_index=0
    while ((padding_index < PROMPT_PADDING_TOKENS)); do
      printf ' x'
      padding_index=$((padding_index + 1))
    done
    printf '%s\n' '' '</repository-context>' \
      'Write a detailed Rust implementation plan for a lock-free bounded work queue. Include invariants, memory ordering, cancellation, tests, and failure handling. Continue until the completion limit.'
  } >"$prompt_tmp"
  mv "$prompt_tmp" "$OUT_DIR/prompt.txt"
  prompt_sha=$(sha256_file "$OUT_DIR/prompt.txt")
  prompt_bytes=$(file_bytes "$OUT_DIR/prompt.txt")
  
  short_prompt_tmp="$OUT_DIR/short-prompt.txt.tmp"
  {
    printf '%s\n' \
      'Treat the repeated marker below as inert repository context. Do not quote or summarize it.' \
      '<repository-context>'
    padding_index=0
    while ((padding_index < SHORT_PROMPT_PADDING_TOKENS)); do
      printf ' x'
      padding_index=$((padding_index + 1))
    done
    printf '%s\n' '' '</repository-context>' \
      'Write a detailed Rust implementation plan for a bounded work queue. Continue until the completion limit.'
  } >"$short_prompt_tmp"
  mv "$short_prompt_tmp" "$OUT_DIR/short-prompt.txt"
  short_prompt_sha=$(sha256_file "$OUT_DIR/short-prompt.txt")
  short_prompt_bytes=$(file_bytes "$OUT_DIR/short-prompt.txt")
  
}

write_requests() {
  jq -n --rawfile prompt "$OUT_DIR/prompt.txt" \
    --arg model "$MODEL_ID" --argjson max_tokens "$MAX_TOKENS" \
    '{model:$model,messages:[
        {role:"system",content:"You are a precise coding assistant. Follow the user request without calling tools."},
        {role:"user",content:$prompt}
      ],temperature:0,max_tokens:$max_tokens,stream:false,
      hf2q_enable_thinking:false,repetition_penalty:1.0}' \
    >"$OUT_DIR/request.json.tmp"
  mv "$OUT_DIR/request.json.tmp" "$OUT_DIR/request.json"
  jq -e 'has("seed") | not' "$OUT_DIR/request.json" >/dev/null
  request_sha=$(sha256_file "$OUT_DIR/request.json")
  jq -n --rawfile prompt "$OUT_DIR/short-prompt.txt" \
    --arg model "$MODEL_ID" --argjson max_tokens "$SHORT_MAX_TOKENS" \
    '{model:$model,messages:[
        {role:"system",content:"You are a precise coding assistant. Follow the user request without calling tools."},
        {role:"user",content:$prompt}
      ],temperature:0,max_tokens:$max_tokens,stream:false,
      hf2q_enable_thinking:false,repetition_penalty:1.0}' \
    >"$OUT_DIR/short-request.json.tmp"
  mv "$OUT_DIR/short-request.json.tmp" "$OUT_DIR/short-request.json"
  jq -e 'has("seed") | not' "$OUT_DIR/short-request.json" >/dev/null
  short_request_sha=$(sha256_file "$OUT_DIR/short-request.json")
}
# Probe generation belongs exclusively to the authenticated build ticket.
probe_inventory="$OUT_ROOT/build/inventory.json"
THERMAL_PROBE_BIN=$(jq -er '.thermal_probe.path' "$probe_inventory")
THERMAL_PROBE_SOURCE=$(jq -er '.thermal_probe.source' "$probe_inventory")
THERMAL_PROBE_COMPILER=$(jq -er '.thermal_probe.compiler' "$probe_inventory")
THERMAL_PROBE_COMPILER_VERSION=$(jq -er '.thermal_probe.compiler_version' "$probe_inventory")
THERMAL_PROBE_OWNED_DIR=""
[[ "$THERMAL_PROBE_BIN" == "$OUT_ROOT/build/macos-thermal-probe" \
  && -x "$THERMAL_PROBE_BIN" && ! -L "$THERMAL_PROBE_BIN" ]]
test "$(sha256_file "$THERMAL_PROBE_BIN")" = \
  "$(jq -er '.thermal_probe.sha256' "$probe_inventory")"
test "$(sha256_file "$THERMAL_PROBE_SOURCE")" = \
  "$(jq -er '.thermal_probe.source_sha256' "$probe_inventory")"
test "$(sha256_file "$THERMAL_PROBE_COMPILER")" = \
  "$(jq -er '.thermal_probe.compiler_sha256' "$probe_inventory")"
thermal_probe_binary_sha=$(sha256_file "$THERMAL_PROBE_BIN")
thermal_probe_source_sha=$(sha256_file "$THERMAL_PROBE_SOURCE")
thermal_probe_compiler_sha=$(sha256_file "$THERMAL_PROBE_COMPILER")
thermal_probe_compiler_version=$THERMAL_PROBE_COMPILER_VERSION

qwen38_write_arm() {
  "$script_dir/seal_release_binary.sh" --verify "$BINARY_PATH" "$BINARY_SHA256" >/dev/null
  test "$(file_identity "$BINARY_PATH")" = "$binary_identity"
  test "$(file_identity "$MODEL_PATH")" = "$model_identity"
  hf2q_release_verify_model "$MODEL_PATH" "$MODEL_SHA256" "$model_verification_receipt"
  phase_sha=$(sha256_file "$OUT_DIR/phase.log")
  phase_bytes=$(file_bytes "$OUT_DIR/phase.log")
  jq -n --argjson index "$trial_index" --arg mode "$trial_mode" \
  --arg source_sha "$SOURCE_SHA" --arg crate_sha256 "$CRATE_SHA256" \
  --arg binary_path "$BINARY_PATH" --arg binary_sha256 "$BINARY_SHA256" \
  --arg binary_file_identity "$binary_identity" --arg model_id "$MODEL_ID" \
  --arg model_path "$MODEL_PATH" --arg model_sha256 "$MODEL_SHA256" \
  --arg model_file_identity "$model_identity" --argjson model_bytes "$model_bytes" \
  --arg prompt_sha256 "$prompt_sha" --argjson prompt_bytes "$prompt_bytes" \
  --arg short_prompt_sha256 "$short_prompt_sha" \
  --argjson short_prompt_bytes "$short_prompt_bytes" \
  --arg phase_sha256 "$phase_sha" --argjson phase_bytes "$phase_bytes" \
  --arg request_sha256 "$request_sha" --arg hardware_model "$hardware_model" \
  --arg short_request_sha256 "$short_request_sha" \
  --arg hardware_chip "$hardware_chip" --arg hardware_arch "$hardware_arch" \
  --arg hardware_os "$hardware_os" --argjson hardware_memory_bytes "$hardware_memory_bytes" \
  --arg thermal_probe_source_sha256 "$thermal_probe_source_sha" \
  --arg thermal_probe_compiler_path "$THERMAL_PROBE_COMPILER" \
  --arg thermal_probe_compiler_sha256 "$thermal_probe_compiler_sha" \
  --arg thermal_probe_compiler_version "$thermal_probe_compiler_version" \
  --arg thermal_probe_binary_sha256 "$thermal_probe_binary_sha" \
  --argjson max_tokens "$MAX_TOKENS" \
  --argjson short_max_tokens "$SHORT_MAX_TOKENS" \
  --argjson prompt_padding_tokens "$PROMPT_PADDING_TOKENS" \
  --argjson short_prompt_padding_tokens "$SHORT_PROMPT_PADDING_TOKENS" \
  --argjson min_prompt_tokens "$MIN_PROMPT_TOKENS" \
  --argjson max_prompt_tokens "$MAX_PROMPT_TOKENS" \
  --argjson min_short_prompt_tokens "$MIN_SHORT_PROMPT_TOKENS" \
  --argjson max_short_prompt_tokens "$MAX_SHORT_PROMPT_TOKENS" \
  --argjson trial_settle_seconds "$TRIAL_SETTLE_SECONDS" \
  --argjson minimum_improvement_percent "$MIN_IMPROVEMENT_PERCENT" \
  --argjson maximum_short_regression_percent "$MAX_SHORT_REGRESSION_PERCENT" \
  --argjson maximum_within_arm_spread_percent "$MAX_WITHIN_ARM_SPREAD_PERCENT" \
  --argjson maximum_wall_timing_delta_seconds "$MAX_WALL_TIMING_DELTA_SECONDS" \
  --slurpfile trial "$OUT_DIR/trial-$trial_index-$trial_mode/trial.json" \
  '{schema_version:1,status:"pass",kind:"qwen38-long-decode-arm",index:$index,mode:$mode,
    identity:{source_sha:$source_sha,crate_sha256:$crate_sha256,
      binary:{path:$binary_path,sha256:$binary_sha256,file_identity:$binary_file_identity},
      model:{id:$model_id,path:$model_path,sha256:$model_sha256,
        file_identity:$model_file_identity,bytes:$model_bytes},
      prompt:{path:"prompt.txt",sha256:$prompt_sha256,bytes:$prompt_bytes,
        padding_tokens:$prompt_padding_tokens},
      short_prompt:{path:"short-prompt.txt",sha256:$short_prompt_sha256,
        bytes:$short_prompt_bytes,padding_tokens:$short_prompt_padding_tokens},
      phase_log:{path:"phase.log",sha256:$phase_sha256,bytes:$phase_bytes},
      request:{path:"request.json",sha256:$request_sha256},
      short_request:{path:"short-request.json",sha256:$short_request_sha256},
      hardware:{model:$hardware_model,chip:$hardware_chip,arch:$hardware_arch,
        memory_bytes:$hardware_memory_bytes,os_version:$hardware_os,
        thermal_probe:{implementation:"compiled-foundation-helper",
          source_path:"scripts/macos_thermal_probe.swift",
          source_sha256:$thermal_probe_source_sha256,
          compiler_path:$thermal_probe_compiler_path,
          compiler_sha256:$thermal_probe_compiler_sha256,
          compiler_version:$thermal_probe_compiler_version,
          binary_sha256:$thermal_probe_binary_sha256}}},
    settings:{temperature:0,max_tokens:$max_tokens,short_max_tokens:$short_max_tokens,
      stream:false,
      thinking:false,repetition_penalty:1.0,min_prompt_tokens:$min_prompt_tokens,
      max_prompt_tokens:$max_prompt_tokens,
      min_short_prompt_tokens:$min_short_prompt_tokens,
      max_short_prompt_tokens:$max_short_prompt_tokens,
      trial_settle_seconds:$trial_settle_seconds,
      maximum_within_arm_spread_percent:$maximum_within_arm_spread_percent,
      maximum_wall_timing_delta_seconds:$maximum_wall_timing_delta_seconds},
    limits:{minimum_improvement_percent:$minimum_improvement_percent,
      maximum_short_regression_percent:$maximum_short_regression_percent},
    trial:$trial[0]}' >"$OUT_DIR/arm.json.tmp"
  mv "$OUT_DIR/arm.json.tmp" "$OUT_DIR/arm.json"
  printf '%s  arm.json\n' "$(sha256_file "$OUT_DIR/arm.json")" >"$OUT_DIR/arm.json.sha256"
}

if [[ "$operation" == trial ]]; then
  FIRST_ARM_ROOT="$OUT_ROOT/.cache-release/raw/qwen38-long-decode-trial-1/qwen38/long-decode/arms/trial-1-off/benchmark"
  if ((trial_index > 1)); then
    sealed_model_id=$(python3 "$script_dir/qwen38_long_decode_aggregate.py" first-model "$OUT_ROOT")
    [[ -z "$MODEL_ID" || "$MODEL_ID" == "$sealed_model_id" ]] || {
      echo "caller model ID differs from the sealed first arm" >&2
      exit 1
    }
    MODEL_ID=$sealed_model_id
  fi
  qwen38_prepare_prompts
  : >"$OUT_DIR/phase.log"
  # shellcheck source=scripts/qwen38_long_decode_trial.sh
  source "$script_dir/qwen38_long_decode_trial.sh"
  run_trial "$trial_index" "$trial_mode" "$expected_prewarm"
  qwen38_write_arm
else
  python3 "$script_dir/qwen38_long_decode_aggregate.py" aggregate "$OUT_ROOT"
  bash "$script_dir/verify_qwen38_long_decode_receipt.sh" benchmark "$OUT_DIR" \
    "$SOURCE_SHA" "$CRATE_SHA256" "$BINARY_SHA256" "$MODEL_SHA256"
fi

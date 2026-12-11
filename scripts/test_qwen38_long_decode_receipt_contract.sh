#!/usr/bin/env bash
set -euo pipefail

root_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
verifier="$root_dir/scripts/verify_qwen38_long_decode_receipt.sh"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hf2q-qwen38-contract.XXXXXX")
cleanup_contract() { rm -rf "$tmp"; }
trap cleanup_contract EXIT

# shellcheck source=scripts/fixtures/qwen38_long_decode_receipt_fixture.sh
source "$root_dir/scripts/fixtures/qwen38_long_decode_receipt_fixture.sh"

expect_rejected() {
  local fixture=$1
  local label=$2
  if bash "$verifier" release "$fixture" "$source_sha" "$crate_sha" \
    "$binary_sha" "$model_sha" >/dev/null 2>&1; then
    echo "Qwen3.8 verifier accepted invalid synthetic evidence: $label" >&2
    exit 1
  fi
}

expect_benchmark_rejected() {
  local fixture=$1
  local label=$2
  if bash "$verifier" benchmark "$fixture/benchmark" "$source_sha" "$crate_sha" \
    "$binary_sha" "$model_sha" >/dev/null 2>&1; then
    echo "Qwen3.8 verifier accepted invalid benchmark evidence: $label" >&2
    exit 1
  fi
}

rehash_trial_into_summary() {
  local fixture=$1
  local trial_index=$2
  local trial_dir=$3
  local trial_json="$trial_dir/trial.json"
  local summary="$fixture/benchmark/summary.json"
  local artifact
  for artifact in request.json response.json semantic.json curl.metrics server.log \
    short-request.json short-response.json short-semantic.json short-curl.metrics \
    short-server.log readyz.json models.json environment.txt settle.log; do
    jq --arg name "$artifact" --arg sha "$(sha256_file "$trial_dir/$artifact")" '
      .artifacts |= map(if .name == $name then .sha256 = $sha else . end)
    ' "$trial_json" >"$trial_json.tmp"
    mv "$trial_json.tmp" "$trial_json"
  done
  jq --argjson index "$trial_index" --slurpfile trial "$trial_json" '
    .trials[$index] = $trial[0]
  ' "$summary" >"$summary.tmp"
  mv "$summary.tmp" "$summary"
  printf '%s  summary.json\n' "$(sha256_file "$summary")" >"$summary.sha256"
}

refresh_thermal_envelope() {
  local fixture=$1
  jq --arg benchmark_sha "$(sha256_file "$fixture/benchmark/summary.json")" \
    --arg measurement_sha "$(sha256_file "$fixture/thermal/measurement.log")" \
    --arg settle_sha "$(sha256_file "$fixture/thermal/settle.log")" '
    .benchmark_summary_sha256 = $benchmark_sha
    | .measurement_log_sha256 = $measurement_sha
    | .settle_log_sha256 = $settle_sha
  ' "$fixture/thermal/summary.json" >"$fixture/thermal/summary.tmp"
  mv "$fixture/thermal/summary.tmp" "$fixture/thermal/summary.json"
  jq -n --slurpfile benchmark "$fixture/benchmark/summary.json" \
    --slurpfile thermal "$fixture/thermal/summary.json" \
    '{schema_version:1,status:"pass",benchmark:$benchmark[0],thermal:$thermal[0]}' \
    >"$fixture/receipt.json"
  python3 "$root_dir/scripts/fixtures/qwen38_trial_thermal_fixture.py" "$fixture"
}

valid="$tmp/valid"
build_fixture "$valid"
bash "$verifier" release "$valid" "$source_sha" "$crate_sha" \
  "$binary_sha" "$model_sha"

fine_tune="$tmp/fine-tune"
build_fixture "$fine_tune" 0 0 0 0 'Qwen3.8 27B Abliterated SFT'
bash "$verifier" release "$fine_tune" "$source_sha" "$crate_sha" \
  "$binary_sha" "$model_sha"

empty_model_id="$tmp/empty-model-id"
cp -R "$valid" "$empty_model_id"
jq '.identity.model.id = ""' "$empty_model_id/benchmark/summary.json" \
  >"$empty_model_id/benchmark/summary.tmp"
mv "$empty_model_id/benchmark/summary.tmp" "$empty_model_id/benchmark/summary.json"
printf '%s  summary.json\n' \
  "$(sha256_file "$empty_model_id/benchmark/summary.json")" \
  >"$empty_model_id/benchmark/summary.json.sha256"
expect_benchmark_rejected "$empty_model_id" empty-model-id

duplicate_loaded_model="$tmp/duplicate-loaded-model"
cp -R "$valid" "$duplicate_loaded_model"
jq '.data += .data' "$duplicate_loaded_model/benchmark/trial-2-auto/models.json" \
  >"$duplicate_loaded_model/benchmark/trial-2-auto/models.tmp"
mv "$duplicate_loaded_model/benchmark/trial-2-auto/models.tmp" \
  "$duplicate_loaded_model/benchmark/trial-2-auto/models.json"
rehash_trial_into_summary "$duplicate_loaded_model" 1 \
  "$duplicate_loaded_model/benchmark/trial-2-auto"
expect_benchmark_rejected "$duplicate_loaded_model" duplicate-loaded-model

# Fair is valid at initial/final measurement and throughout both settle levels.
# Nominal remains valid without relabeling any Fair observation.
nominal="$tmp/nominal"
cp -R "$valid" "$nominal"
for log in "$nominal/thermal/settle.log" "$nominal/thermal/measurement.log" \
  "$nominal"/benchmark/trial-*/settle.log; do
  sed 's/fair/nominal/g' "$log" >"$log.tmp"
  mv "$log.tmp" "$log"
done
trial_index=0
for mode in off auto auto off; do
  trial_index=$((trial_index + 1))
  rehash_trial_into_summary "$nominal" "$((trial_index - 1))" \
    "$nominal/benchmark/trial-$trial_index-$mode"
done
jq '.non_nominal_measurement_samples = 0 | .fair_measurement_samples = 0' \
  "$nominal/thermal/summary.json" >"$nominal/thermal/summary.tmp"
mv "$nominal/thermal/summary.tmp" "$nominal/thermal/summary.json"
refresh_thermal_envelope "$nominal"
bash "$verifier" release "$nominal" "$source_sha" "$crate_sha" \
  "$binary_sha" "$model_sha"

# Earlier over-limit settle evidence is retained, not erased or accepted as
# measurement: only the complete trailing acceptable interval qualifies.
recovered_settle="$tmp/recovered-settle"
cp -R "$valid" "$recovered_settle"
{ printf '995\tserious\tqwen38-long-decode-settle\n'
  cat "$recovered_settle/thermal/settle.log"
} >"$recovered_settle/thermal/settle.tmp"
mv "$recovered_settle/thermal/settle.tmp" "$recovered_settle/thermal/settle.log"
jq '.settle_samples = 14' "$recovered_settle/thermal/summary.json" \
  >"$recovered_settle/thermal/summary.tmp"
mv "$recovered_settle/thermal/summary.tmp" "$recovered_settle/thermal/summary.json"
refresh_thermal_envelope "$recovered_settle"
bash "$verifier" release "$recovered_settle" "$source_sha" "$crate_sha" \
  "$binary_sha" "$model_sha"

wrong_probe_source="$tmp/wrong-probe-source"
cp -R "$valid" "$wrong_probe_source"
jq '.identity.hardware.thermal_probe.source_sha256 =
  "0000000000000000000000000000000000000000000000000000000000000000"' \
  "$wrong_probe_source/benchmark/summary.json" \
  >"$wrong_probe_source/benchmark/summary.tmp"
mv "$wrong_probe_source/benchmark/summary.tmp" \
  "$wrong_probe_source/benchmark/summary.json"
printf '%s  summary.json\n' \
  "$(sha256_file "$wrong_probe_source/benchmark/summary.json")" \
  >"$wrong_probe_source/benchmark/summary.json.sha256"
expect_benchmark_rejected "$wrong_probe_source" wrong-thermal-probe-source

wrong_probe_compiler="$tmp/wrong-probe-compiler"
cp -R "$valid" "$wrong_probe_compiler"
jq '.identity.hardware.thermal_probe.compiler_path = "/tmp/swiftc"' \
  "$wrong_probe_compiler/benchmark/summary.json" \
  >"$wrong_probe_compiler/benchmark/summary.tmp"
mv "$wrong_probe_compiler/benchmark/summary.tmp" \
  "$wrong_probe_compiler/benchmark/summary.json"
printf '%s  summary.json\n' \
  "$(sha256_file "$wrong_probe_compiler/benchmark/summary.json")" \
  >"$wrong_probe_compiler/benchmark/summary.json.sha256"
expect_benchmark_rejected "$wrong_probe_compiler" wrong-thermal-probe-compiler

missing_probe_binary="$tmp/missing-probe-binary"
cp -R "$valid" "$missing_probe_binary"
jq 'del(.identity.hardware.thermal_probe.binary_sha256)' \
  "$missing_probe_binary/benchmark/summary.json" \
  >"$missing_probe_binary/benchmark/summary.tmp"
mv "$missing_probe_binary/benchmark/summary.tmp" \
  "$missing_probe_binary/benchmark/summary.json"
printf '%s  summary.json\n' \
  "$(sha256_file "$missing_probe_binary/benchmark/summary.json")" \
  >"$missing_probe_binary/benchmark/summary.json.sha256"
expect_benchmark_rejected "$missing_probe_binary" missing-thermal-probe-binary

stale_probe_shape="$tmp/stale-probe-shape"
cp -R "$valid" "$stale_probe_shape"
jq '.schema_version = 1 | .identity.hardware.thermal_probe =
  {path:"/usr/bin/swift",sha256:
  "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"}' \
  "$stale_probe_shape/benchmark/summary.json" \
  >"$stale_probe_shape/benchmark/summary.tmp"
mv "$stale_probe_shape/benchmark/summary.tmp" \
  "$stale_probe_shape/benchmark/summary.json"
printf '%s  summary.json\n' \
  "$(sha256_file "$stale_probe_shape/benchmark/summary.json")" \
  >"$stale_probe_shape/benchmark/summary.json.sha256"
expect_benchmark_rejected "$stale_probe_shape" stale-thermal-probe-schema

seeded="$tmp/seeded"
build_fixture "$seeded" 1
expect_rejected "$seeded" seeded-request

wrong_order="$tmp/wrong-order"
cp -R "$valid" "$wrong_order"
jq '.trial_order = ["off","auto","off","auto"]' \
  "$wrong_order/benchmark/summary.json" >"$wrong_order/benchmark/summary.tmp"
mv "$wrong_order/benchmark/summary.tmp" "$wrong_order/benchmark/summary.json"
printf '%s  summary.json\n' \
  "$(sha256_file "$wrong_order/benchmark/summary.json")" \
  >"$wrong_order/benchmark/summary.json.sha256"
if bash "$verifier" benchmark "$wrong_order/benchmark" "$source_sha" "$crate_sha" \
  "$binary_sha" "$model_sha" >/dev/null 2>&1; then
  echo "Qwen3.8 verifier accepted a non-ABBA trial order" >&2
  exit 1
fi

tampered="$tmp/tampered"
cp -R "$valid" "$tampered"
printf 'tamper\n' >>"$tampered/benchmark/trial-2-auto/server.log"
expect_rejected "$tampered" tampered-raw-artifact

wrong_loaded_model="$tmp/wrong-loaded-model"
cp -R "$valid" "$wrong_loaded_model"
printf '{"object":"list","data":[{"id":"downloaded-shadow","loaded":true}]}\n' \
  >"$wrong_loaded_model/benchmark/trial-2-auto/models.json"
rehash_trial_into_summary "$wrong_loaded_model" 1 \
  "$wrong_loaded_model/benchmark/trial-2-auto"
expect_benchmark_rejected "$wrong_loaded_model" wrong-loaded-model

download_fallback="$tmp/download-fallback"
cp -R "$valid" "$download_fallback"
printf 'INFO auto-pipeline: downloading from HF Hub repo="Qwen/Qwen3.8-27B"\n' \
  >>"$download_fallback/benchmark/trial-2-auto/server.log"
rehash_trial_into_summary "$download_fallback" 1 \
  "$download_fallback/benchmark/trial-2-auto"
expect_benchmark_rejected "$download_fallback" auto-pipeline-download

slow="$tmp/slow"
build_fixture "$slow" 0 1
expect_rejected "$slow" below-fifteen-percent

noisy="$tmp/noisy"
build_fixture "$noisy" 0 0 1
expect_benchmark_rejected "$noisy" excessive-within-arm-spread

short_regression="$tmp/short-regression"
build_fixture "$short_regression" 0 0 0 1
expect_benchmark_rejected "$short_regression" excessive-short-context-regression

premature_q2="$tmp/premature-q2"
cp -R "$valid" "$premature_q2"
printf 'INFO kv_seq_len=4100 Qwen TQ-HB decode selected GQA-cooperative Q2 attention\n' \
  >>"$premature_q2/benchmark/trial-2-auto/short-server.log"
rehash_trial_into_summary "$premature_q2" 1 \
  "$premature_q2/benchmark/trial-2-auto"
expect_benchmark_rejected "$premature_q2" premature-short-context-q2-selection

wall_inconsistent="$tmp/wall-inconsistent"
cp -R "$valid" "$wall_inconsistent"
printf 'http_code=200\ntotal_seconds=60\n' \
  >"$wall_inconsistent/benchmark/trial-2-auto/curl.metrics"
jq '.wall_total_seconds = 60' \
  "$wall_inconsistent/benchmark/trial-2-auto/trial.json" \
  >"$wall_inconsistent/benchmark/trial-2-auto/trial.tmp"
mv "$wall_inconsistent/benchmark/trial-2-auto/trial.tmp" \
  "$wall_inconsistent/benchmark/trial-2-auto/trial.json"
rehash_trial_into_summary "$wall_inconsistent" 1 \
  "$wall_inconsistent/benchmark/trial-2-auto"
expect_benchmark_rejected "$wall_inconsistent" inconsistent-independent-wall-clock

stream_mode="$tmp/stream-mode"
cp -R "$valid" "$stream_mode"
sed 's/mode=unary/mode=stream/' \
  "$stream_mode/benchmark/trial-2-auto/server.log" \
  >"$stream_mode/benchmark/trial-2-auto/server.tmp"
mv "$stream_mode/benchmark/trial-2-auto/server.tmp" \
  "$stream_mode/benchmark/trial-2-auto/server.log"
rehash_trial_into_summary "$stream_mode" 1 \
  "$stream_mode/benchmark/trial-2-auto"
expect_benchmark_rejected "$stream_mode" wrong-decode-telemetry-mode

missing_decode="$tmp/missing-decode"
cp -R "$valid" "$missing_decode"
grep -v 'Qwen35 decode complete' \
  "$missing_decode/benchmark/trial-2-auto/server.log" \
  >"$missing_decode/benchmark/trial-2-auto/server.tmp"
mv "$missing_decode/benchmark/trial-2-auto/server.tmp" \
  "$missing_decode/benchmark/trial-2-auto/server.log"
rehash_trial_into_summary "$missing_decode" 1 \
  "$missing_decode/benchmark/trial-2-auto"
expect_benchmark_rejected "$missing_decode" missing-decode-telemetry

duplicate_decode="$tmp/duplicate-decode"
cp -R "$valid" "$duplicate_decode"
decode_line=$(grep 'Qwen35 decode complete' \
  "$duplicate_decode/benchmark/trial-2-auto/server.log" | tail -n 1)
printf '%s\n' "$decode_line" \
  >>"$duplicate_decode/benchmark/trial-2-auto/server.log"
[[ "$(grep -c 'Qwen35 decode complete' \
  "$duplicate_decode/benchmark/trial-2-auto/server.log")" == 3 ]]
rehash_trial_into_summary "$duplicate_decode" 1 \
  "$duplicate_decode/benchmark/trial-2-auto"
expect_benchmark_rejected "$duplicate_decode" duplicate-decode-telemetry

wrong_generated="$tmp/wrong-generated"
cp -R "$valid" "$wrong_generated"
sed 's/generated_tokens=512/generated_tokens=511/' \
  "$wrong_generated/benchmark/trial-2-auto/server.log" \
  >"$wrong_generated/benchmark/trial-2-auto/server.tmp"
mv "$wrong_generated/benchmark/trial-2-auto/server.tmp" \
  "$wrong_generated/benchmark/trial-2-auto/server.log"
rehash_trial_into_summary "$wrong_generated" 1 \
  "$wrong_generated/benchmark/trial-2-auto"
expect_benchmark_rejected "$wrong_generated" mismatched-generated-token-count

wrong_elapsed="$tmp/wrong-elapsed"
cp -R "$valid" "$wrong_elapsed"
sed 's/elapsed_ms=[^ ]*/elapsed_ms=42676.666667/' \
  "$wrong_elapsed/benchmark/trial-2-auto/server.log" \
  >"$wrong_elapsed/benchmark/trial-2-auto/server.tmp"
mv "$wrong_elapsed/benchmark/trial-2-auto/server.tmp" \
  "$wrong_elapsed/benchmark/trial-2-auto/server.log"
rehash_trial_into_summary "$wrong_elapsed" 1 \
  "$wrong_elapsed/benchmark/trial-2-auto"
expect_benchmark_rejected "$wrong_elapsed" mismatched-decode-elapsed

wrong_tps="$tmp/wrong-tps"
cp -R "$valid" "$wrong_tps"
sed 's/tokens_per_second=[^ ]*/tokens_per_second=13/' \
  "$wrong_tps/benchmark/trial-2-auto/server.log" \
  >"$wrong_tps/benchmark/trial-2-auto/server.tmp"
mv "$wrong_tps/benchmark/trial-2-auto/server.tmp" \
  "$wrong_tps/benchmark/trial-2-auto/server.log"
rehash_trial_into_summary "$wrong_tps" 1 \
  "$wrong_tps/benchmark/trial-2-auto"
expect_benchmark_rejected "$wrong_tps" mismatched-decode-throughput

wrong_semantic="$tmp/wrong-semantic"
cp -R "$valid" "$wrong_semantic"
jq '.choices[0].message.content = "different output"' \
  "$wrong_semantic/benchmark/trial-2-auto/response.json" \
  >"$wrong_semantic/benchmark/trial-2-auto/response.tmp"
mv "$wrong_semantic/benchmark/trial-2-auto/response.tmp" \
  "$wrong_semantic/benchmark/trial-2-auto/response.json"
jq -S '{model,choices,usage}' \
  "$wrong_semantic/benchmark/trial-2-auto/response.json" \
  >"$wrong_semantic/benchmark/trial-2-auto/semantic.json"
jq --arg sha "$(sha256_file "$wrong_semantic/benchmark/trial-2-auto/semantic.json")" \
  '.semantic_sha256 = $sha' \
  "$wrong_semantic/benchmark/trial-2-auto/trial.json" \
  >"$wrong_semantic/benchmark/trial-2-auto/trial.tmp"
mv "$wrong_semantic/benchmark/trial-2-auto/trial.tmp" \
  "$wrong_semantic/benchmark/trial-2-auto/trial.json"
rehash_trial_into_summary "$wrong_semantic" 1 \
  "$wrong_semantic/benchmark/trial-2-auto"
expect_benchmark_rejected "$wrong_semantic" cross-arm-semantic-mismatch

wrong_short_semantic="$tmp/wrong-short-semantic"
cp -R "$valid" "$wrong_short_semantic"
jq '.choices[0].message.content = "different short output"' \
  "$wrong_short_semantic/benchmark/trial-2-auto/short-response.json" \
  >"$wrong_short_semantic/benchmark/trial-2-auto/short-response.tmp"
mv "$wrong_short_semantic/benchmark/trial-2-auto/short-response.tmp" \
  "$wrong_short_semantic/benchmark/trial-2-auto/short-response.json"
jq -S '{model,choices,usage}' \
  "$wrong_short_semantic/benchmark/trial-2-auto/short-response.json" \
  >"$wrong_short_semantic/benchmark/trial-2-auto/short-semantic.json"
jq --arg sha "$(sha256_file "$wrong_short_semantic/benchmark/trial-2-auto/short-semantic.json")" \
  '.short.semantic_sha256 = $sha' \
  "$wrong_short_semantic/benchmark/trial-2-auto/trial.json" \
  >"$wrong_short_semantic/benchmark/trial-2-auto/trial.tmp"
mv "$wrong_short_semantic/benchmark/trial-2-auto/trial.tmp" \
  "$wrong_short_semantic/benchmark/trial-2-auto/trial.json"
rehash_trial_into_summary "$wrong_short_semantic" 1 \
  "$wrong_short_semantic/benchmark/trial-2-auto"
expect_benchmark_rejected "$wrong_short_semantic" cross-arm-short-semantic-mismatch

fatal_log="$tmp/fatal-log"
cp -R "$valid" "$fatal_log"
printf 'ERROR GPU Timeout during synthetic trial\n' \
  >>"$fatal_log/benchmark/trial-2-auto/server.log"
rehash_trial_into_summary "$fatal_log" 1 \
  "$fatal_log/benchmark/trial-2-auto"
expect_benchmark_rejected "$fatal_log" fatal-runtime-signature

# Re-seal tampered evidence so rejection must come from raw policy/telemetry
# validation, not a stale digest or an over-limit metadata admission.
for state in serious critical unknown; do
  invalid_state="$tmp/measurement-$state"
  cp -R "$valid" "$invalid_state"
  sed "2s/fair/$state/" "$invalid_state/thermal/measurement.log" \
    >"$invalid_state/thermal/measurement.tmp"
  mv "$invalid_state/thermal/measurement.tmp" "$invalid_state/thermal/measurement.log"
  if [[ "$state" == unknown ]]; then
    jq '.measurement_samples = 141
      | .non_nominal_measurement_samples = 141
      | .fair_measurement_samples = 141' \
      "$invalid_state/thermal/summary.json" >"$invalid_state/thermal/summary.tmp"
    mv "$invalid_state/thermal/summary.tmp" "$invalid_state/thermal/summary.json"
  fi
  refresh_thermal_envelope "$invalid_state"
  expect_rejected "$invalid_state" "measurement-$state"
done
for state in serious critical; do
  invalid_settle="$tmp/settle-$state"
  cp -R "$valid" "$invalid_settle"
  sed "13s/fair/$state/" "$invalid_settle/thermal/settle.log" \
    >"$invalid_settle/thermal/settle.tmp"
  mv "$invalid_settle/thermal/settle.tmp" "$invalid_settle/thermal/settle.log"
  refresh_thermal_envelope "$invalid_settle"
  expect_rejected "$invalid_settle" "unsettled-$state"
done
for mutation in \
  '.non_nominal_measurement_samples = 141' \
  '.fair_measurement_samples = 141' \
  '.non_nominal_measurement_samples = 141 | .fair_measurement_samples = 141' \
  '.over_limit_measurement_samples = 1' \
  '.required_start_state = "nominal"' \
  'del(.thermal_status)'; do
  tampered_summary="$tmp/tampered-summary"
  rm -rf "$tampered_summary"
  cp -R "$valid" "$tampered_summary"
  jq "$mutation" "$tampered_summary/thermal/summary.json" \
    >"$tampered_summary/thermal/summary.tmp"
  mv "$tampered_summary/thermal/summary.tmp" "$tampered_summary/thermal/summary.json"
  refresh_thermal_envelope "$tampered_summary"
  expect_rejected "$tampered_summary" "$mutation"
done
for mutation in gap backwards missing; do
  invalid_telemetry="$tmp/telemetry-$mutation"
  cp -R "$valid" "$invalid_telemetry"
  case "$mutation" in
    gap)
      awk -F '\t' '$1 != 2000 && $1 != 2002' \
        "$invalid_telemetry/thermal/measurement.log" \
        >"$invalid_telemetry/thermal/measurement.tmp"
      ;;
    backwards)
      sed '2s/^2000/1997/' "$invalid_telemetry/thermal/measurement.log" \
        >"$invalid_telemetry/thermal/measurement.tmp"
      ;;
    missing) : >"$invalid_telemetry/thermal/measurement.tmp" ;;
  esac
  if [[ "$mutation" == gap ]]; then
    jq '.measurement_samples = 140
      | .non_nominal_measurement_samples = 140
      | .fair_measurement_samples = 140' \
      "$invalid_telemetry/thermal/summary.json" >"$invalid_telemetry/thermal/summary.tmp"
    mv "$invalid_telemetry/thermal/summary.tmp" "$invalid_telemetry/thermal/summary.json"
  fi
  mv "$invalid_telemetry/thermal/measurement.tmp" "$invalid_telemetry/thermal/measurement.log"
  refresh_thermal_envelope "$invalid_telemetry"
  expect_rejected "$invalid_telemetry" "telemetry-$mutation"
done

mismatched_envelope="$tmp/mismatched-envelope"
cp -R "$valid" "$mismatched_envelope"
awk -F '\t' 'BEGIN { OFS="\t" }
  $1 >= 2018 && $1 <= 2074 { $2="nominal" }
  { print }
' "$mismatched_envelope/thermal/measurement.log" \
  >"$mismatched_envelope/thermal/measurement.tmp"
mv "$mismatched_envelope/thermal/measurement.tmp" \
  "$mismatched_envelope/thermal/measurement.log"
jq --arg sha "$(sha256_file "$mismatched_envelope/thermal/measurement.log")" '
  .measurement_log_sha256 = $sha
  | .non_nominal_measurement_samples = 113
  | .fair_measurement_samples = 113
' "$mismatched_envelope/thermal/summary.json" \
  >"$mismatched_envelope/thermal/summary.tmp"
mv "$mismatched_envelope/thermal/summary.tmp" \
  "$mismatched_envelope/thermal/summary.json"
jq -n --slurpfile benchmark "$mismatched_envelope/benchmark/summary.json" \
  --slurpfile thermal "$mismatched_envelope/thermal/summary.json" \
  '{schema_version:1,status:"pass",benchmark:$benchmark[0],thermal:$thermal[0]}' \
  >"$mismatched_envelope/receipt.json"
expect_rejected "$mismatched_envelope" mismatched-decode-thermal-envelope

echo "Qwen3.8 long-decode receipt contract tests passed" >&2

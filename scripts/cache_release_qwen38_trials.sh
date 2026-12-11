#!/usr/bin/env bash

# Sourced by the canonical release gate; authorization and process ownership
# remain with its controller and guards.
qwen38_run_benchmark() (
  local benchmark_dir=$1
  shift
  exec env SOURCE_SHA="$EXPECTED_SHA" CRATE_SHA256="$CRATE_SHA256" \
    BINARY_PATH="$HF2Q_BIN" BINARY_SHA256="$binary_sha" \
    MODEL_PATH="$QWEN38_MODEL" MODEL_SHA256="$QWEN38_MODEL_SHA256" \
    HF2Q_MODEL_VERIFICATION_RECEIPT="$OUT_ROOT/qwen38/model-verification.json" \
    OUT_DIR="$benchmark_dir" PORT=18083 \
    scripts/qwen38_long_decode_ab.sh "$@"
)

qwen38_write_thermal_summary() {
  local thermal_dir=$1 phase=$2 scope=$3 settle_seconds=$4 bindings=$5
  local measurement_samples measurement_duration_seconds
  local non_nominal_measurement_samples fair_measurement_samples
  local over_limit_measurement_samples telemetry_gaps
  local settle_samples=0 settle_duration_seconds=0 settle_telemetry_gaps=0
  local non_nominal_settle_samples=0 fair_settle_samples=0 over_limit_settle_samples=0
  local settle_log_sha256=null

  thermal_validate_fair_or_better_measurement_log "$thermal_dir/measurement.log" 5
  measurement_samples=$THERMAL_LOG_SAMPLES
  measurement_duration_seconds=$THERMAL_LOG_DURATION_SECONDS
  non_nominal_measurement_samples=$THERMAL_LOG_NON_NOMINAL_SAMPLES
  fair_measurement_samples=$THERMAL_LOG_FAIR_SAMPLES
  over_limit_measurement_samples=$THERMAL_LOG_OVER_LIMIT_SAMPLES
  telemetry_gaps=$THERMAL_LOG_GAPS
  if ((settle_seconds > 0)); then
    thermal_validate_settle_log "$thermal_dir/settle.log" "$settle_seconds" 8
    settle_samples=$THERMAL_LOG_SAMPLES
    settle_duration_seconds=$THERMAL_LOG_DURATION_SECONDS
    settle_telemetry_gaps=$THERMAL_LOG_GAPS
    non_nominal_settle_samples=$THERMAL_LOG_NON_NOMINAL_SAMPLES
    fair_settle_samples=$THERMAL_LOG_FAIR_SAMPLES
    over_limit_settle_samples=$THERMAL_LOG_OVER_LIMIT_SAMPLES
    settle_log_sha256=$(jq -n --arg sha "$(sha256_file "$thermal_dir/settle.log")" '$sha')
  fi

  jq -n --arg phase "$phase" --arg scope "$scope" \
    --argjson bindings "$bindings" \
    --argjson settle_log_sha256 "$settle_log_sha256" \
    --arg measurement_log_sha256 "$(sha256_file "$thermal_dir/measurement.log")" \
    --argjson settle_seconds "$settle_seconds" \
    --argjson settle_duration_seconds "$settle_duration_seconds" \
    --argjson settle_samples "$settle_samples" \
    --argjson measurement_samples "$measurement_samples" \
    --argjson measurement_duration_seconds "$measurement_duration_seconds" \
    --argjson non_nominal_measurement_samples "$non_nominal_measurement_samples" \
    --argjson fair_measurement_samples "$fair_measurement_samples" \
    --argjson over_limit_measurement_samples "$over_limit_measurement_samples" \
    --argjson non_nominal_settle_samples "$non_nominal_settle_samples" \
    --argjson fair_settle_samples "$fair_settle_samples" \
    --argjson over_limit_settle_samples "$over_limit_settle_samples" \
    --argjson settle_telemetry_gaps "$settle_telemetry_gaps" \
    --argjson telemetry_gaps "$telemetry_gaps" \
    '{status:"pass",phase:$phase,thermal_status:"fair_or_better",
      required_start_state:"nominal_or_fair",maximum_measurement_state:"fair",
      runtime_preflight:"pass",measurement_scope:$scope,
      settle_seconds:$settle_seconds,settle_duration_seconds:$settle_duration_seconds,
      settle_samples:$settle_samples,measurement_samples:$measurement_samples,
      measurement_duration_seconds:$measurement_duration_seconds,
      sample_interval_seconds:2,maximum_sample_gap_seconds:5,
      settle_sample_interval_seconds:5,maximum_settle_sample_gap_seconds:8,
      non_nominal_measurement_samples:$non_nominal_measurement_samples,
      fair_measurement_samples:$fair_measurement_samples,
      over_limit_measurement_samples:$over_limit_measurement_samples,
      non_nominal_settle_samples:$non_nominal_settle_samples,
      fair_settle_samples:$fair_settle_samples,
      over_limit_settle_samples:$over_limit_settle_samples,
      settle_telemetry_gaps:$settle_telemetry_gaps,telemetry_gaps:$telemetry_gaps,
      settle_log_sha256:$settle_log_sha256,
      measurement_log_sha256:$measurement_log_sha256} + $bindings' \
    >"$thermal_dir/summary.json.tmp"
  mv "$thermal_dir/summary.json.tmp" "$thermal_dir/summary.json"
}

qwen38_write_release_receipt() {
  local out=$1 benchmark=$2
  jq -n --slurpfile benchmark "$benchmark" \
    --slurpfile thermal "$out/thermal/summary.json" \
    '{schema_version:1,status:"pass",benchmark:$benchmark[0],thermal:$thermal[0]}' \
    >"$out/receipt.json.tmp"
  mv "$out/receipt.json.tmp" "$out/receipt.json"
}

run_qwen38_long_decode_trial() {
  local trial_index=$1 mode settle_seconds=0
  case "$trial_index" in
    1|4) mode=off ;;
    2|3) mode=auto ;;
    *) echo "invalid Qwen3.8 trial ordinal: $trial_index" >&2; return 2 ;;
  esac
  local arms_root="$OUT_ROOT/qwen38/long-decode/arms"
  local out="$arms_root/trial-$trial_index-$mode"
  local benchmark_dir="$out/benchmark" thermal_dir="$out/thermal"
  local marker="qwen38-trial-$trial_index-$mode"
  local harness_rc=0 thermal_rc=0 arm_sha256 bindings

  mkdir -p "$out" "$thermal_dir"
  ensure_guard_health
  require_no_model_runtime
  if ((trial_index == 1)); then
    settle_seconds=60
    thermal_wait_for_workload_ready "$thermal_dir/settle.log" \
      qwen38-long-decode-settle 60 900 5
  fi
  : >"$thermal_dir/measurement.log"
  thermal_sample "$thermal_dir/measurement.log" "$marker-measurement-start"
  thermal_require_workload_state "$marker-measurement-start"
  qwen38_run_benchmark "$benchmark_dir" trial "$trial_index" "$arms_root" \
    >"$out/benchmark.stdout" 2>"$out/benchmark.stderr" &
  wave_harness_pid=$!
  set +e
  thermal_monitor_fair_or_better_while_pid "$thermal_dir/measurement.log" \
    "$marker-measurement" "$wave_harness_pid" 2
  thermal_rc=$?
  if ((thermal_rc != 0)); then
    kill -TERM "$wave_harness_pid" 2>/dev/null || true
  fi
  wait "$wave_harness_pid"
  harness_rc=$?
  wave_harness_pid=''
  set -e
  ((thermal_rc == 0)) || {
    echo "Qwen3.8 trial $trial_index thermal supervision failed" >&2
    return 1
  }
  ((harness_rc == 0)) || return "$harness_rc"
  thermal_sample "$thermal_dir/measurement.log" "$marker-measurement-end"
  thermal_require_workload_state "$marker-measurement-end"
  require_no_model_runtime
  ensure_guard_health

  arm_sha256=$(sha256_file "$benchmark_dir/arm.json")
  grep -qx "$arm_sha256  arm.json" "$benchmark_dir/arm.json.sha256"
  bindings=$(jq -n --argjson trial_index "$trial_index" --arg mode "$mode" \
    --arg arm_sha256 "$arm_sha256" \
    '{trial_index:$trial_index,mode:$mode,arm_sha256:$arm_sha256}')
  qwen38_write_thermal_summary "$thermal_dir" \
    "qwen38-long-decode-trial-$trial_index" single-trial-benchmark \
    "$settle_seconds" "$bindings"
  qwen38_write_release_receipt "$out" "$benchmark_dir/arm.json"
}

run_qwen38_long_decode_aggregate() {
  local out="$OUT_ROOT/qwen38/long-decode/final"
  local benchmark_dir="$out/benchmark" thermal_dir="$out/thermal"
  local trial_index=0 mode source_root source retained arm_sources='[]' binding
  local arm_sha256 receipt_sha256 thermal_summary_sha256 measurement_log_sha256

  mkdir -p "$out" "$thermal_dir/arms"
  ensure_guard_health
  require_no_model_runtime
  # The runner verifies sealed predecessor identities and reconstructs the full
  # benchmark without starting a server. Never consume mutable live arm roots.
  qwen38_run_benchmark "$benchmark_dir" aggregate \
    >"$out/benchmark.stdout" 2>"$out/benchmark.stderr"
  : >"$thermal_dir/measurement.log"
  for mode in off auto auto off; do
    trial_index=$((trial_index + 1))
    source_root=".cache-release/raw/qwen38-long-decode-trial-$trial_index/qwen38/long-decode/arms/trial-$trial_index-$mode"
    source="$OUT_ROOT/$source_root"
    retained="arms/trial-$trial_index-$mode"
    cp -R "$source/thermal" "$thermal_dir/$retained"
    cp "$source/benchmark/arm.json" "$thermal_dir/$retained/arm.json"
    cp "$source/receipt.json" "$thermal_dir/$retained/receipt.json"
    cat "$source/thermal/measurement.log" >>"$thermal_dir/measurement.log"
    if ((trial_index == 1)); then
      cp "$source/thermal/settle.log" "$thermal_dir/settle.log"
    fi
    arm_sha256=$(sha256_file "$source/benchmark/arm.json")
    receipt_sha256=$(sha256_file "$source/receipt.json")
    thermal_summary_sha256=$(sha256_file "$source/thermal/summary.json")
    measurement_log_sha256=$(sha256_file "$source/thermal/measurement.log")
    binding=$(jq -n --argjson trial_index "$trial_index" --arg mode "$mode" \
      --arg source_root "$source_root" --arg thermal_root "$retained" \
      --arg arm_sha256 "$arm_sha256" --arg receipt_sha256 "$receipt_sha256" \
      --arg thermal_summary_sha256 "$thermal_summary_sha256" \
      --arg measurement_log_sha256 "$measurement_log_sha256" \
      '{trial_index:$trial_index,mode:$mode,source_root:$source_root,
        thermal_root:$thermal_root,arm_sha256:$arm_sha256,
        receipt_sha256:$receipt_sha256,thermal_summary_sha256:$thermal_summary_sha256,
        measurement_log_sha256:$measurement_log_sha256}')
    arm_sources=$(jq -n --argjson sources "$arm_sources" --argjson source "$binding" \
      '$sources + [$source]')
  done
  # Validation of the exact concatenation also enforces the <=5s ticket bridges.
  binding=$(jq -n --argjson arm_sources "$arm_sources" \
    --arg benchmark_summary_sha256 "$(sha256_file "$benchmark_dir/summary.json")" \
    '{benchmark_summary_sha256:$benchmark_summary_sha256,arm_sources:$arm_sources}')
  qwen38_write_thermal_summary "$thermal_dir" qwen38-long-decode \
    full-abba-benchmark 60 "$binding"
  qwen38_write_release_receipt "$out" "$benchmark_dir/summary.json"
  require_no_model_runtime
  ensure_guard_health
  bash scripts/verify_qwen38_long_decode_receipt.sh release "$out" \
    "$EXPECTED_SHA" "$CRATE_SHA256" "$binary_sha" "$QWEN38_MODEL_SHA256"
}

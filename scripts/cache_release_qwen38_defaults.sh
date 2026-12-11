#!/usr/bin/env bash

# Sourced by the release gate; the controller authorizes the work and owns
# deadlines, process groups and immutable evidence.
run_qwen38_production_default() {
  local out="$OUT_ROOT/qwen38/production-default"
  local benchmark_dir="$out/benchmark" thermal_dir="$out/thermal"
  local marker=qwen38-production-default
  local harness_rc=0 thermal_rc=0 bindings

  mkdir -p "$out" "$thermal_dir"
  ensure_guard_health
  require_no_model_runtime
  assert_exact_binary
  hf2q_release_verify_model "$QWEN38_MODEL" "$QWEN38_MODEL_SHA256" \
    "$OUT_ROOT/qwen38/model-verification.json"
  : >"$thermal_dir/measurement.log"
  thermal_sample "$thermal_dir/measurement.log" "$marker-start"
  thermal_require_workload_state "$marker-start"
  env SOURCE_SHA="$EXPECTED_SHA" CRATE_SHA256="$CRATE_SHA256" \
    BINARY_PATH="$HF2Q_BIN" BINARY_SHA256="$binary_sha" \
    MODEL_PATH="$QWEN38_MODEL" MODEL_SHA256="$QWEN38_MODEL_SHA256" \
    HF2Q_MODEL_VERIFICATION_RECEIPT="$OUT_ROOT/qwen38/model-verification.json" \
    OUT_ROOT="$OUT_ROOT" OUT_DIR="$benchmark_dir" PORT=18083 \
    bash "$script_dir/qwen38_production_default.sh" \
    >"$out/benchmark.stdout" 2>"$out/benchmark.stderr" &
  wave_harness_pid=$!
  set +e
  thermal_monitor_fair_or_better_while_pid "$thermal_dir/measurement.log" \
    "$marker-measure" "$wave_harness_pid" 2
  thermal_rc=$?
  if ((thermal_rc != 0)); then
    kill -TERM "$wave_harness_pid" 2>/dev/null || true
  fi
  wait "$wave_harness_pid"
  harness_rc=$?
  wave_harness_pid=''
  set -e
  ((thermal_rc == 0)) || {
    echo "Qwen3.8 production-default thermal supervision failed" >&2
    return 1
  }
  ((harness_rc == 0)) || return "$harness_rc"
  # The raw probe uses whole seconds; include the collector's fractional-second
  # terminal timestamp in the measured interval, without a cooling settle.
  sleep 1
  thermal_sample "$thermal_dir/measurement.log" "$marker-end"
  thermal_require_workload_state "$marker-end"
  require_no_model_runtime
  ensure_guard_health
  assert_exact_binary
  hf2q_release_verify_model "$QWEN38_MODEL" "$QWEN38_MODEL_SHA256" \
    "$OUT_ROOT/qwen38/model-verification.json"

  bindings=$(jq -n \
    --arg benchmark_summary_sha256 "$(sha256_file "$benchmark_dir/summary.json")" \
    --argjson thermal_probe "$(jq -ec .thermal_probe "$OUT_ROOT/build/inventory.json")" \
    '{benchmark_summary_sha256:$benchmark_summary_sha256,thermal_probe:$thermal_probe}')
  qwen38_write_thermal_summary "$thermal_dir" "$marker" \
    production-default-benchmark 0 "$bindings"
  qwen38_write_release_receipt "$out" "$benchmark_dir/summary.json"
  python3 "$script_dir/verify_qwen38_production_default.py" release "$out" \
    "$EXPECTED_SHA" "$CRATE_SHA256" "$binary_sha" "$QWEN38_MODEL_SHA256"
}

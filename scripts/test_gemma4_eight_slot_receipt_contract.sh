#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FILTER="$ROOT_DIR/scripts/gemma4_eight_slot_receipt.jq"
tmp=$(mktemp -d)
cleanup_contract() {
  rm -rf "$tmp"
}
trap cleanup_contract EXIT

jq -n '
  def agent($n): {
    status:"pass",agent:$n,prompt_tokens:7119,cold_cached_tokens:0,
    cached_tokens:7112,auto_cached_tokens:7112,continuation_cached_tokens:7112,
    cold_ttft_ms:(25000 + $n),cold_semantic_response_ms:(28000 + $n),
    tool_result_response_ms:(20000 + $n)};
  [range(1;9) | agent(.)] as $agents |
  {
    status:"pass",family:"gemma4",wave_id:"eight-slots",
    concurrent_agents:8,require_cold_first:1,agents:$agents,
    maximum_cold_ttft_ms:($agents | map(.cold_ttft_ms) | max),
    maximum_cold_semantic_response_ms:
      ($agents | map(.cold_semantic_response_ms) | max),
    maximum_tool_result_ms:($agents | map(.tool_result_response_ms) | max),
    thermal:{
      status:"pass",phase:"gemma-eight-slots",concurrent_agents:8,
      thermal_status:"fair_or_better",required_start_state:"nominal_or_fair",
      maximum_measurement_state:"fair",measurement_scope:"full-agent-wave",
      settle_seconds:60,settle_duration_seconds:60,settle_samples:13,
      measurement_samples:3,measurement_duration_seconds:4,
      sample_interval_seconds:2,maximum_sample_gap_seconds:5,
      settle_sample_interval_seconds:5,maximum_settle_sample_gap_seconds:8,
      non_nominal_measurement_samples:0,fair_measurement_samples:0,
      over_limit_measurement_samples:0,settle_telemetry_gaps:0,
      telemetry_gaps:0,
      cold_receipts:[range(1;9) | {
        name:("agent-" + (.|tostring) + ".cold.json"),
        sha256:("a" * 64)}]
    }
  }
' >"$tmp/valid.json"

jq -e -f "$FILTER" "$tmp/valid.json" >/dev/null

# This is the structural gate; the wave verifier separately revalidates these
# counters against raw logs, including Fair at the start and end of measurement.
jq '.thermal.non_nominal_measurement_samples = 3 |
    .thermal.fair_measurement_samples = 3' \
  "$tmp/valid.json" >"$tmp/fair.json"
jq -e -f "$FILTER" "$tmp/fair.json" >/dev/null

assert_rejected() {
  local name=$1
  local filter=$2
  jq "$filter" "$tmp/valid.json" >"$tmp/$name.json"
  if jq -e -f "$FILTER" "$tmp/$name.json" >/dev/null 2>&1; then
    echo "Gemma N=8 validator accepted tamper: $name" >&2
    exit 1
  fi
}

assert_rejected missing-agent '.agents |= .[0:7]'
assert_rejected string-timing '.agents[0].cold_ttft_ms = "1"'
assert_rejected forged-aggregate \
  '.agents[0].cold_ttft_ms = 40001 | .maximum_cold_ttft_ms = 0'
assert_rejected missing-thermal 'del(.thermal)'
assert_rejected wrong-phase '.thermal.phase = "gemma-wave-1"'
assert_rejected missing-cold-binding '.thermal.cold_receipts |= .[0:7]'
assert_rejected legacy-policy \
  'del(.thermal.thermal_status,.thermal.required_start_state,
       .thermal.maximum_measurement_state,.thermal.fair_measurement_samples,
       .thermal.over_limit_measurement_samples) |
   .thermal.required_state = "nominal"'
assert_rejected missing-policy 'del(.thermal.thermal_status)'
assert_rejected nominal-only-status '.thermal.thermal_status = "nominal"'
assert_rejected wrong-start-policy '.thermal.required_start_state = "nominal"'
assert_rejected serious-policy '.thermal.maximum_measurement_state = "serious"'
assert_rejected critical-policy '.thermal.maximum_measurement_state = "critical"'
assert_rejected obsolete-policy '.thermal.required_state = "nominal"'
assert_rejected missing-fair-counter 'del(.thermal.fair_measurement_samples)'
assert_rejected missing-over-limit-counter 'del(.thermal.over_limit_measurement_samples)'
assert_rejected over-limit '.thermal.over_limit_measurement_samples = 1'
assert_rejected false-non-nominal '.thermal.non_nominal_measurement_samples = 1'
assert_rejected false-fair '.thermal.fair_measurement_samples = 1'
assert_rejected negative-counters \
  '.thermal.non_nominal_measurement_samples = -1 |
   .thermal.fair_measurement_samples = -1'
assert_rejected fractional-counters \
  '.thermal.non_nominal_measurement_samples = 0.5 |
   .thermal.fair_measurement_samples = 0.5'
assert_rejected string-counters \
  '.thermal.non_nominal_measurement_samples = "0" |
   .thermal.fair_measurement_samples = "0"'

echo "Gemma eight-slot receipt contract passed"

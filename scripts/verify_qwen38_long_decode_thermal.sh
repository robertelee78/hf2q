#!/bin/bash
# Independent replay of the four retained arm thermal records.
qwen38_match_thermal_metrics() {
  local file=$1 scope=$2
  jq -e --arg scope "$scope" \
    --argjson samples "$THERMAL_LOG_SAMPLES" \
    --argjson duration "$THERMAL_LOG_DURATION_SECONDS" \
    --argjson non_nominal "$THERMAL_LOG_NON_NOMINAL_SAMPLES" \
    --argjson fair "$THERMAL_LOG_FAIR_SAMPLES" \
    --argjson over_limit "$THERMAL_LOG_OVER_LIMIT_SAMPLES" \
    --argjson gaps "$THERMAL_LOG_GAPS" '
      .[$scope + "_samples"] == $samples
      and .[$scope + "_duration_seconds"] == $duration
      and .["non_nominal_" + $scope + "_samples"] == $non_nominal
      and .["fair_" + $scope + "_samples"] == $fair
      and .["over_limit_" + $scope + "_samples"] == $over_limit
      and .[if $scope == "measurement" then "telemetry_gaps"
            else "settle_telemetry_gaps" end] == $gaps
  ' "$file" >/dev/null
}

qwen38_verify_arm_thermals() {
  local receipt_root=$1 benchmark_dir=$2 summary=$3 scratch=$4
  local thermal_dir="$receipt_root/thermal" final_thermal="$receipt_root/thermal/summary.json"
  local index=0 mode retained marker expected_source arm_metadata arm_receipt arm_thermal
  local arm_sha receipt_sha thermal_sha measurement_sha phase_rows
  jq -e '.arm_sources | type == "array" and length == 4' "$final_thermal" >/dev/null
  [[ ! -L "$thermal_dir" && ! -L "$thermal_dir/arms" ]] || return 1
  : >"$scratch/concatenated-measurement.log"
  for mode in off auto auto off; do
    index=$((index + 1))
    retained="$thermal_dir/arms/trial-$index-$mode"
    marker="qwen38-trial-$index-$mode-measurement"
    expected_source=".cache-release/raw/qwen38-long-decode-trial-$index/qwen38/long-decode/arms/trial-$index-$mode"
    [[ -d "$retained" && ! -L "$retained" ]] || return 1
    [[ -z "$(find "$retained" -type l -print -quit)" ]] || return 1
    for artifact in arm.json receipt.json summary.json measurement.log; do
      [[ -s "$retained/$artifact" && -f "$retained/$artifact" ]] || return 1
    done
    arm_metadata="$retained/arm.json"
    arm_receipt="$retained/receipt.json"
    arm_thermal="$retained/summary.json"
    for artifact in "$arm_metadata" "$arm_receipt" "$arm_thermal"; do
      jq -se 'length == 1 and (.[0] | type == "object")' "$artifact" >/dev/null
    done
    arm_sha=$(sha256_file "$arm_metadata")
    receipt_sha=$(sha256_file "$arm_receipt")
    thermal_sha=$(sha256_file "$arm_thermal")
    measurement_sha=$(sha256_file "$retained/measurement.log")
    jq -e --argjson index "$index" --arg mode "$mode" \
      --arg source "$expected_source" --arg thermal_root "arms/trial-$index-$mode" \
      --arg arm_sha "$arm_sha" --arg receipt_sha "$receipt_sha" \
      --arg thermal_sha "$thermal_sha" --arg measurement_sha "$measurement_sha" '
        .arm_sources[$index - 1] == {
          trial_index:$index,mode:$mode,source_root:$source,thermal_root:$thermal_root,
          arm_sha256:$arm_sha,receipt_sha256:$receipt_sha,
          thermal_summary_sha256:$thermal_sha,measurement_log_sha256:$measurement_sha}
    ' "$final_thermal" >/dev/null
    phase_rows="$scratch/arm-$index-phase.log"
    awk -F '\t' -v ordinal="$index" '$2 == ordinal' "$benchmark_dir/phase.log" >"$phase_rows"
    jq -e --argjson index "$index" --arg mode "$mode" \
      --arg phase_sha "$(sha256_file "$phase_rows")" \
      --argjson phase_bytes "$(file_bytes "$phase_rows")" \
      --slurpfile benchmark "$summary" \
      --slurpfile trial "$benchmark_dir/trial-$index-$mode/trial.json" '
        .schema_version == 1 and .status == "pass"
        and .kind == "qwen38-long-decode-arm" and .index == $index and .mode == $mode
        and (.identity | del(.phase_log)) == ($benchmark[0].identity | del(.phase_log))
        and .identity.phase_log == {path:"phase.log",sha256:$phase_sha,bytes:$phase_bytes}
        and .settings == $benchmark[0].settings and .trial == $trial[0]
        and .limits == {minimum_improvement_percent:15,maximum_short_regression_percent:2}
    ' "$arm_metadata" >/dev/null
    awk -F '\t' '
      FNR == NR {
        if ($4 == "trial-start") { start=$1; starts++ }
        if ($4 == "trial-end") { end=$1; ends++ }
        next
      }
      FNR == 1 { first=$1 }
      { last=$1 }
      END {
        if (starts != 1 || ends != 1 || first > start || last < end) exit 1
      }
    ' "$phase_rows" "$retained/measurement.log"
    jq -e --slurpfile arm "$arm_metadata" --slurpfile thermal "$arm_thermal" '
      .schema_version == 1 and .status == "pass"
      and .benchmark == $arm[0] and .thermal == $thermal[0]
    ' "$arm_receipt" >/dev/null
    jq -e --argjson index "$index" --arg mode "$mode" --arg arm_sha "$arm_sha" \
      --arg measurement_sha "$measurement_sha" '
        .status == "pass" and .phase == ("qwen38-long-decode-trial-" + ($index | tostring))
        and .trial_index == $index and .mode == $mode and .arm_sha256 == $arm_sha
        and .thermal_status == "fair_or_better" and .required_start_state == "nominal_or_fair"
        and .maximum_measurement_state == "fair" and .runtime_preflight == "pass"
        and .measurement_scope == "single-trial-benchmark"
        and .sample_interval_seconds == 2 and .maximum_sample_gap_seconds == 5
        and .settle_sample_interval_seconds == 5 and .maximum_settle_sample_gap_seconds == 8
        and .measurement_log_sha256 == $measurement_sha
    ' "$arm_thermal" >/dev/null
    thermal_validate_fair_or_better_measurement_log "$retained/measurement.log" 5
    qwen38_match_thermal_metrics "$arm_thermal" measurement
    awk -F '\t' -v marker="$marker" '
      NR == 1 && $3 != marker "-start" { exit 1 }
      NR > 1 && $3 != marker && $3 != marker "-end" { exit 1 }
      $3 == marker "-end" { ends++; end_line=NR }
      END { if (NR < 2 || ends != 1 || end_line != NR) exit 1 }
    ' "$retained/measurement.log"
    cat "$retained/measurement.log" >>"$scratch/concatenated-measurement.log"
    if ((index == 1)); then
      cmp "$retained/settle.log" "$thermal_dir/settle.log"
      jq -e --arg sha "$(sha256_file "$retained/settle.log")" '
        .settle_seconds == 60 and .settle_log_sha256 == $sha
      ' "$arm_thermal" >/dev/null
      thermal_validate_settle_log "$retained/settle.log" 60 8
      qwen38_match_thermal_metrics "$arm_thermal" settle
    else
      [[ ! -e "$retained/settle.log" ]] || return 1
      jq -e '.settle_seconds == 0 and .settle_samples == 0
        and .settle_duration_seconds == 0 and .settle_telemetry_gaps == 0
        and .non_nominal_settle_samples == 0 and .fair_settle_samples == 0
        and .over_limit_settle_samples == 0 and .settle_log_sha256 == null' \
        "$arm_thermal" >/dev/null
    fi
  done
  cmp "$scratch/concatenated-measurement.log" "$thermal_dir/measurement.log"
}

qwen38_verify_release_thermal() (
  local receipt_root=$1 summary=$2 benchmark_dir=$3 tmp=$4
  qwen38_verify_arm_thermals "$receipt_root" "$benchmark_dir" "$summary" "$tmp"
  envelope="$receipt_root/receipt.json"
  thermal_summary="$receipt_root/thermal/summary.json"
  measurement_log="$receipt_root/thermal/measurement.log"
  settle_log="$receipt_root/thermal/settle.log"
  for artifact in "$envelope" "$thermal_summary" "$measurement_log" "$settle_log"; do
    [[ -s "$artifact" ]] || {
      echo "Qwen3.8 release receipt is missing thermal evidence: $artifact" >&2
      exit 1
    }
  done
  jq -e --slurpfile benchmark "$summary" --slurpfile thermal "$thermal_summary" '
    .schema_version == 1 and .status == "pass"
    and .benchmark == $benchmark[0]
    and .thermal == $thermal[0]
  ' "$envelope" >/dev/null
  jq -e --arg benchmark_sha256 "$(sha256_file "$summary")" '
    .status == "pass"
    and .phase == "qwen38-long-decode"
    and .thermal_status == "fair_or_better"
    and .required_start_state == "nominal_or_fair"
    and (has("required_state") | not)
    and .maximum_measurement_state == "fair"
    and .runtime_preflight == "pass"
    and .measurement_scope == "full-abba-benchmark"
    and .benchmark_summary_sha256 == $benchmark_sha256
    and .settle_seconds == 60
    and .settle_duration_seconds >= .settle_seconds
    and .settle_samples > 0
    and .measurement_samples >= 2
    and .measurement_duration_seconds > 0
    and .sample_interval_seconds == 2
    and .maximum_sample_gap_seconds == 5
    and .settle_sample_interval_seconds == 5
    and .maximum_settle_sample_gap_seconds == 8
    and .non_nominal_measurement_samples >= 0
    and .fair_measurement_samples >= 0
    and .over_limit_measurement_samples == 0
    and .non_nominal_measurement_samples == .fair_measurement_samples
    and .settle_telemetry_gaps == 0
    and .telemetry_gaps == 0
    and (.settle_log_sha256 | test("^[0-9a-f]{64}$"))
    and (.measurement_log_sha256 | test("^[0-9a-f]{64}$"))
  ' "$thermal_summary" >/dev/null
  test "$(sha256_file "$measurement_log")" = \
    "$(jq -er .measurement_log_sha256 "$thermal_summary")"
  test "$(sha256_file "$settle_log")" = \
    "$(jq -er .settle_log_sha256 "$thermal_summary")"
  thermal_validate_fair_or_better_measurement_log "$measurement_log" 5
  test "$THERMAL_LOG_SAMPLES" = "$(jq -er .measurement_samples "$thermal_summary")"
  test "$THERMAL_LOG_DURATION_SECONDS" = \
    "$(jq -er .measurement_duration_seconds "$thermal_summary")"
  test "$THERMAL_LOG_NON_NOMINAL_SAMPLES" = \
    "$(jq -er .non_nominal_measurement_samples "$thermal_summary")"
  test "$THERMAL_LOG_FAIR_SAMPLES" = \
    "$(jq -er .fair_measurement_samples "$thermal_summary")"
  test "$THERMAL_LOG_OVER_LIMIT_SAMPLES" = \
    "$(jq -er .over_limit_measurement_samples "$thermal_summary")"
  test "$THERMAL_LOG_GAPS" = "$(jq -er .telemetry_gaps "$thermal_summary")"
  decode_state_ranks=()
  trial_index=0
  for mode in off auto auto off; do
    trial_index=$((trial_index + 1))
    request_end=$(awk -F '\t' -v trial="$trial_index" -v mode="$mode" '
      $2 == trial && $3 == mode && $4 == "request-end" { print $1 }
    ' "$benchmark_dir/phase.log")
    decode_seconds=$(jq -er .decode_seconds \
      "$benchmark_dir/trial-${trial_index}-${mode}/trial.json")
    decode_start=$(awk -v end="$request_end" -v seconds="$decode_seconds" \
      'BEGIN { print int(end - seconds - 2) }')
    decode_end=$((request_end + 2))
    decode_rank=$(awk -F '\t' -v start="$decode_start" -v end="$decode_end" '
      function rank(state) {
        if (state == "nominal") return 0
        if (state == "fair") return 1
        if (state == "serious") return 2
        if (state == "critical") return 3
        return 4
      }
      $1 >= start && $1 <= end {
        value = rank($2)
        if (value > maximum) maximum = value
        samples++
      }
      END {
        if (samples < 2 || maximum > 1) exit 1
        print maximum
      }
    ' "$measurement_log")
    decode_state_ranks+=("$decode_rank")
  done
  [[ ${#decode_state_ranks[@]} == 4 ]]
  test "${decode_state_ranks[0]}" = "${decode_state_ranks[1]}"
  test "${decode_state_ranks[0]}" = "${decode_state_ranks[2]}"
  test "${decode_state_ranks[0]}" = "${decode_state_ranks[3]}"
  thermal_validate_settle_log "$settle_log" 60 8
  test "$THERMAL_LOG_SAMPLES" = "$(jq -er .settle_samples "$thermal_summary")"
  test "$THERMAL_LOG_DURATION_SECONDS" = \
    "$(jq -er .settle_duration_seconds "$thermal_summary")"
  test "$THERMAL_LOG_GAPS" = "$(jq -er .settle_telemetry_gaps "$thermal_summary")"
  awk -F '\t' '$3 != "qwen38-long-decode-settle" { exit 1 }' "$settle_log"
)

#!/bin/bash
# Sourced by the authenticated bounded Qwen38 runner.
record_phase() {
  local trial_index=$1
  local mode=$2
  local event=$3
  printf '%s\t%s\t%s\t%s\n' "$(date +%s)" "$trial_index" "$mode" "$event" \
    >>"$OUT_DIR/phase.log"
}

server_pid=''
request_pid=''
stop_server() {
  local waited=0
  [[ -n "$server_pid" ]] || return 0
  if kill -0 "$server_pid" 2>/dev/null; then
    kill -INT "$server_pid" 2>/dev/null || true
    while kill -0 "$server_pid" 2>/dev/null && ((waited < 30)); do
      sleep 1
      waited=$((waited + 1))
    done
    if kill -0 "$server_pid" 2>/dev/null; then
      kill -TERM "$server_pid" 2>/dev/null || true
      waited=0
      while kill -0 "$server_pid" 2>/dev/null && ((waited < 10)); do
        sleep 1
        waited=$((waited + 1))
      done
    fi
    if kill -0 "$server_pid" 2>/dev/null; then
      echo "Qwen3.8 trial server ignored bounded shutdown; killing exact child PID $server_pid" >&2
      kill -KILL "$server_pid" 2>/dev/null || true
    fi
  fi
  wait "$server_pid" 2>/dev/null || true
  server_pid=''
}
cleanup() {
  local cleanup_rc=0
  if [[ -n "$request_pid" ]] && kill -0 "$request_pid" 2>/dev/null; then
    kill -TERM "$request_pid" 2>/dev/null || true
    wait "$request_pid" 2>/dev/null || true
  fi
  request_pid=''
  stop_server || cleanup_rc=1
  thermal_cleanup_probe || cleanup_rc=1
  return "$cleanup_rc"
}
on_exit() {
  local original_rc=$?
  trap - EXIT
  if ! cleanup && ((original_rc == 0)); then
    original_rc=1
  fi
  exit "$original_rc"
}
trap on_exit EXIT
trap 'exit 1' INT TERM

wait_ready() {
  local log_path=$1
  local deadline=$((SECONDS + 600))
  while ((SECONDS < deadline)); do
    if curl --fail --silent --show-error --max-time 2 \
      "http://127.0.0.1:$PORT/readyz" >/dev/null 2>&1; then
      return 0
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "Qwen3.8 trial server exited before readiness" >&2
      sed -n '1,240p' "$log_path" >&2
      return 1
    fi
    sleep 1
  done
  echo "Qwen3.8 trial server did not become ready within 600 seconds" >&2
  sed -n '1,240p' "$log_path" >&2
  return 1
}

resolve_loaded_model_id() {
  local loaded_model_id
  loaded_model_id=$(jq -er '
    if .object != "list" then error("expected model list") else
      [.data[] | select(.loaded == true)]
      | if length == 1 and (.[0].id | type == "string" and length > 0)
        then .[0].id else error("expected exactly one named loaded model") end
    end
  ' "$1") || return 1
  if [[ -z "$MODEL_ID" ]]; then
    MODEL_ID=$loaded_model_id
  elif [[ "$loaded_model_id" != "$MODEL_ID" ]]; then
    echo "Qwen3.8 loaded model identity drifted: expected=$MODEL_ID actual=$loaded_model_id" >&2
    return 1
  fi
}

run_trial() {
  local trial_index=$1
  local mode=$2
  local expected_prewarm=$3
  local trial_dir="$OUT_DIR/trial-${trial_index}-${mode}"
  local response="$trial_dir/response.json"
  local server_log="$trial_dir/server.log"
  local short_response="$trial_dir/short-response.json"
  local short_server_log="$trial_dir/short-server.log"
  local decode_line log_generated log_elapsed_ms log_tps
  local prompt_tokens completion_tokens decode_seconds decode_tps finish_reason
  local response_total_seconds wall_total_seconds
  local short_decode_line short_log_generated short_log_elapsed_ms short_log_tps
  local short_prompt_tokens short_completion_tokens short_decode_seconds short_decode_tps
  local short_finish_reason short_response_total_seconds short_wall_total_seconds
  local short_semantic_sha
  local semantic_sha ready_code
  local artifacts_json

  mkdir -p "$trial_dir"
  printf 'HF2Q_QWEN_GQA_Q2=%s\nHF2Q_PIPELINE_PREWARM_LOG=1\nQWEN38_VISION=off\nHF2Q_DFLASH2=0\nQWEN38_SPECULATION=off\n' \
    "$mode" >"$trial_dir/environment.txt"
  thermal_wait_for_workload_ready "$trial_dir/settle.log" \
    "qwen38-trial-${trial_index}-${mode}-settle" \
    "$TRIAL_SETTLE_SECONDS" 900 5
  record_phase "$trial_index" "$mode" trial-start

  "$script_dir/seal_release_binary.sh" --verify "$BINARY_PATH" "$BINARY_SHA256" \
    >/dev/null
  test "$(file_identity "$BINARY_PATH")" = "$binary_identity"
  test "$(file_identity "$MODEL_PATH")" = "$model_identity"
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | rg -q .; then
    echo "Qwen3.8 benchmark port is already in use: $PORT" >&2
    return 1
  fi

  env MODEL="$MODEL_PATH" PORT="$PORT" HF2Q_BIN="$BINARY_PATH" MAX_SLOTS=1 \
    QWEN38_VISION=off THINKING_TOKEN_BUDGET=0 REP_PENALTY=1.0 \
    HF2Q_DFLASH2=0 QWEN38_SPECULATION=off \
    HF2Q_QWEN_GQA_Q2="$mode" HF2Q_PIPELINE_PREWARM_LOG=1 \
    "$script_dir/serve_qwen38_opencode.sh" >"$server_log" 2>&1 &
  server_pid=$!
  wait_ready "$server_log"

  curl --fail --silent --show-error --connect-timeout 5 --max-time 10 \
    "http://127.0.0.1:$PORT/v1/models" -o "$trial_dir/models.json"
  resolve_loaded_model_id "$trial_dir/models.json"
  write_requests
  if ((trial_index > 1)); then
    for input in prompt.txt request.json short-prompt.txt short-request.json; do
      cmp "$FIRST_ARM_ROOT/$input" "$OUT_DIR/$input"
    done
  fi
  cp "$OUT_DIR/request.json" "$trial_dir/request.json"
  cp "$OUT_DIR/short-request.json" "$trial_dir/short-request.json"

  record_phase "$trial_index" "$mode" short-request-start
  curl --fail-with-body --silent --show-error --connect-timeout 5 --max-time 900 \
    -H 'Content-Type: application/json' \
    --data-binary "@$trial_dir/short-request.json" \
    -o "$short_response" \
    -w 'http_code=%{http_code}\ntotal_seconds=%{time_total}\n' \
    "http://127.0.0.1:$PORT/v1/chat/completions" \
    >"$trial_dir/short-curl.metrics" &
  request_pid=$!
  wait "$request_pid"
  request_pid=''
  record_phase "$trial_index" "$mode" short-request-end
  grep -qx 'http_code=200' "$trial_dir/short-curl.metrics"
  short_wall_total_seconds=$(sed -n 's/^total_seconds=//p' "$trial_dir/short-curl.metrics")
  [[ "$short_wall_total_seconds" =~ ^[0-9]+([.][0-9]+)?$ ]]
  jq -e --arg model "$MODEL_ID" --argjson max_tokens "$SHORT_MAX_TOKENS" \
    --argjson min_prompt "$MIN_SHORT_PROMPT_TOKENS" \
    --argjson max_prompt "$MAX_SHORT_PROMPT_TOKENS" '
      .model == $model
      and (.choices | type) == "array" and (.choices | length) == 1
      and .choices[0].finish_reason == "length"
      and .choices[0].message.role == "assistant"
      and (.choices[0].message.content | type) == "string"
      and (.choices[0].message.content | length) > 0
      and (.usage.prompt_tokens >= $min_prompt)
      and (.usage.prompt_tokens <= $max_prompt)
      and .usage.completion_tokens == $max_tokens
      and .usage.total_tokens == (.usage.prompt_tokens + .usage.completion_tokens)
      and (.x_hf2q_timing.decode_time_secs | type) == "number"
      and .x_hf2q_timing.decode_time_secs > 0
      and (.x_hf2q_timing.decode_tokens_per_sec | type) == "number"
      and .x_hf2q_timing.decode_tokens_per_sec > 0
      and (.x_hf2q_timing.total_time_secs | type) == "number"
      and .x_hf2q_timing.total_time_secs > 0
    ' "$short_response" >/dev/null
  jq -S '{model,choices,usage}' "$short_response" >"$trial_dir/short-semantic.json"
  short_prompt_tokens=$(jq -er '.usage.prompt_tokens' "$short_response")
  short_completion_tokens=$(jq -er '.usage.completion_tokens' "$short_response")
  short_decode_seconds=$(jq -er '.x_hf2q_timing.decode_time_secs' "$short_response")
  short_decode_tps=$(jq -er '.x_hf2q_timing.decode_tokens_per_sec' "$short_response")
  short_response_total_seconds=$(jq -er '.x_hf2q_timing.total_time_secs' "$short_response")
  short_finish_reason=$(jq -er '.choices[0].finish_reason' "$short_response")
  short_semantic_sha=$(sha256_file "$trial_dir/short-semantic.json")
  awk -v wall="$short_wall_total_seconds" -v response="$short_response_total_seconds" \
    -v tolerance="$MAX_WALL_TIMING_DELTA_SECONDS" '
      BEGIN {
        delta = wall - response
        if (delta < 0) delta = -delta
        exit !(wall > 0 && response > 0 && delta <= tolerance)
      }
    '
  cp "$server_log" "$short_server_log"
  [[ "$(rg -c 'Qwen35 decode complete' "$short_server_log")" == 1 ]]
  short_decode_line=$(rg 'Qwen35 decode complete' "$short_server_log")
  short_log_generated=$(sed -n 's/.*generated_tokens=\([^ ]*\).*/\1/p' <<<"$short_decode_line")
  short_log_elapsed_ms=$(sed -n 's/.*elapsed_ms=\([^ ]*\).*/\1/p' <<<"$short_decode_line")
  short_log_tps=$(sed -n 's/.*tokens_per_second=\([^ ]*\).*/\1/p' <<<"$short_decode_line")
  [[ "$short_log_generated" == "$short_completion_tokens" ]]
  [[ "$short_log_elapsed_ms" =~ ^[0-9]+([.][0-9]+)?$ ]]
  [[ "$short_log_tps" =~ ^[0-9]+([.][0-9]+)?$ ]]
  awk -v observed="$short_decode_tps" -v logged="$short_log_tps" \
    'BEGIN { delta=observed-logged; if (delta<0) delta=-delta; exit !(delta <= 0.2) }'
  if rg -Fq 'Qwen TQ-HB decode selected GQA-cooperative Q2 attention' \
    "$short_server_log"; then
    echo "Qwen3.8 short trial crossed into the GQA Q2 candidate" >&2
    return 1
  fi

  record_phase "$trial_index" "$mode" request-start
  curl --fail-with-body --silent --show-error --connect-timeout 5 --max-time 1800 \
    -H 'Content-Type: application/json' \
    --data-binary "@$trial_dir/request.json" \
    -o "$response" \
    -w 'http_code=%{http_code}\ntotal_seconds=%{time_total}\n' \
    "http://127.0.0.1:$PORT/v1/chat/completions" \
    >"$trial_dir/curl.metrics" &
  request_pid=$!
  wait "$request_pid"
  request_pid=''
  record_phase "$trial_index" "$mode" request-end
  grep -qx 'http_code=200' "$trial_dir/curl.metrics"
  wall_total_seconds=$(sed -n 's/^total_seconds=//p' "$trial_dir/curl.metrics")
  [[ "$wall_total_seconds" =~ ^[0-9]+([.][0-9]+)?$ ]]
  ready_code=$(curl --silent --show-error --max-time 3 \
    -o "$trial_dir/readyz.json" -w '%{http_code}' \
    "http://127.0.0.1:$PORT/readyz")
  [[ "$ready_code" == 200 ]]
  stop_server
  record_phase "$trial_index" "$mode" trial-end

  jq -e --arg model "$MODEL_ID" --argjson max_tokens "$MAX_TOKENS" \
    --argjson min_prompt "$MIN_PROMPT_TOKENS" \
    --argjson max_prompt "$MAX_PROMPT_TOKENS" '
      .model == $model
      and (.choices | type) == "array" and (.choices | length) == 1
      and .choices[0].finish_reason == "length"
      and .choices[0].message.role == "assistant"
      and (.choices[0].message.content | type) == "string"
      and (.choices[0].message.content | length) > 0
      and (.usage.prompt_tokens >= $min_prompt)
      and (.usage.prompt_tokens <= $max_prompt)
      and .usage.completion_tokens == $max_tokens
      and .usage.total_tokens == (.usage.prompt_tokens + .usage.completion_tokens)
      and (.x_hf2q_timing.decode_time_secs | type) == "number"
      and .x_hf2q_timing.decode_time_secs > 0
      and (.x_hf2q_timing.decode_tokens_per_sec | type) == "number"
      and .x_hf2q_timing.decode_tokens_per_sec > 0
      and (.x_hf2q_timing.total_time_secs | type) == "number"
      and .x_hf2q_timing.total_time_secs > 0
    ' "$response" >/dev/null
  jq -S '{model,choices,usage}' "$response" >"$trial_dir/semantic.json"

  prompt_tokens=$(jq -er '.usage.prompt_tokens' "$response")
  completion_tokens=$(jq -er '.usage.completion_tokens' "$response")
  decode_seconds=$(jq -er '.x_hf2q_timing.decode_time_secs' "$response")
  decode_tps=$(jq -er '.x_hf2q_timing.decode_tokens_per_sec' "$response")
  response_total_seconds=$(jq -er '.x_hf2q_timing.total_time_secs' "$response")
  finish_reason=$(jq -er '.choices[0].finish_reason' "$response")
  semantic_sha=$(sha256_file "$trial_dir/semantic.json")
  awk -v wall="$wall_total_seconds" -v response="$response_total_seconds" \
    -v tolerance="$MAX_WALL_TIMING_DELTA_SECONDS" '
      BEGIN {
        delta = wall - response
        if (delta < 0) delta = -delta
        exit !(wall > 0 && response > 0 && delta <= tolerance)
      }
    '

  [[ "$(rg -c 'Qwen35 decode complete' "$server_log")" == 2 ]]
  decode_line=$(rg 'Qwen35 decode complete' "$server_log" | tail -n 1)
  log_generated=$(sed -n 's/.*generated_tokens=\([^ ]*\).*/\1/p' <<<"$decode_line")
  log_elapsed_ms=$(sed -n 's/.*elapsed_ms=\([^ ]*\).*/\1/p' <<<"$decode_line")
  log_tps=$(sed -n 's/.*tokens_per_second=\([^ ]*\).*/\1/p' <<<"$decode_line")
  [[ "$log_generated" == "$completion_tokens" ]]
  [[ "$log_elapsed_ms" =~ ^[0-9]+([.][0-9]+)?$ ]]
  [[ "$log_tps" =~ ^[0-9]+([.][0-9]+)?$ ]]
  awk -v observed="$decode_tps" -v logged="$log_tps" \
    'BEGIN { delta=observed-logged; if (delta<0) delta=-delta; exit !(delta <= 0.2) }'
  rg -Fq "+ gqa_q2=$expected_prewarm " "$server_log"
  if [[ "$mode" == auto ]]; then
    rg -Fq 'Qwen TQ-HB decode selected GQA-cooperative Q2 attention' "$server_log"
  elif rg -Fq 'Qwen TQ-HB decode selected GQA-cooperative Q2 attention' \
    "$server_log"; then
    echo "Qwen3.8 off trial selected the GQA Q2 candidate" >&2
    return 1
  fi
  if grep -Eiq 'GPU Timeout|SubmissionsIgnored|Command buffer error|Generation error|engine_unhealthy|panicked at|worker-fatal' "$server_log"; then
    echo "Qwen3.8 long-decode trial observed a fatal runtime signature" >&2
    return 1
  fi
  if rg -Fq 'auto-pipeline: downloading from HF Hub' "$server_log"; then
    echo "Qwen3.8 long-decode trial escaped the sealed loaded-model path" >&2
    return 1
  fi

  artifacts_json=$(
    for name in request.json response.json semantic.json curl.metrics server.log \
      short-request.json short-response.json short-semantic.json short-curl.metrics \
      short-server.log readyz.json models.json environment.txt settle.log; do
      jq -n --arg name "$name" --arg sha256 "$(sha256_file "$trial_dir/$name")" \
        '{name:$name,sha256:$sha256}'
    done | jq -s .
  )
  jq -n --argjson index "$trial_index" --arg mode "$mode" \
    --arg status pass --arg binary_sha256 "$BINARY_SHA256" \
    --arg binary_file_identity "$binary_identity" \
    --arg model_sha256 "$MODEL_SHA256" --arg model_file_identity "$model_identity" \
    --arg request_sha256 "$request_sha" --arg semantic_sha256 "$semantic_sha" \
    --arg short_request_sha256 "$short_request_sha" \
    --arg short_semantic_sha256 "$short_semantic_sha" \
    --arg finish_reason "$finish_reason" --argjson prompt_tokens "$prompt_tokens" \
    --argjson completion_tokens "$completion_tokens" \
    --argjson decode_seconds "$decode_seconds" --argjson decode_tps "$decode_tps" \
    --argjson response_total_seconds "$response_total_seconds" \
    --argjson wall_total_seconds "$wall_total_seconds" \
    --arg short_finish_reason "$short_finish_reason" \
    --argjson short_prompt_tokens "$short_prompt_tokens" \
    --argjson short_completion_tokens "$short_completion_tokens" \
    --argjson short_decode_seconds "$short_decode_seconds" \
    --argjson short_decode_tps "$short_decode_tps" \
    --argjson short_response_total_seconds "$short_response_total_seconds" \
    --argjson short_wall_total_seconds "$short_wall_total_seconds" \
    --argjson artifacts "$artifacts_json" \
    '{index:$index,mode:$mode,status:$status,binary_sha256:$binary_sha256,
      binary_file_identity:$binary_file_identity,model_sha256:$model_sha256,
      model_file_identity:$model_file_identity,request_sha256:$request_sha256,
      semantic_sha256:$semantic_sha256,prompt_tokens:$prompt_tokens,
      completion_tokens:$completion_tokens,finish_reason:$finish_reason,
      decode_seconds:$decode_seconds,decode_tokens_per_second:$decode_tps,
      response_total_seconds:$response_total_seconds,
      wall_total_seconds:$wall_total_seconds,
      short:{request_sha256:$short_request_sha256,
        semantic_sha256:$short_semantic_sha256,prompt_tokens:$short_prompt_tokens,
        completion_tokens:$short_completion_tokens,finish_reason:$short_finish_reason,
        decode_seconds:$short_decode_seconds,
        decode_tokens_per_second:$short_decode_tps,
        response_total_seconds:$short_response_total_seconds,
        wall_total_seconds:$short_wall_total_seconds},
      artifacts:$artifacts}' >"$trial_dir/trial.json.tmp"
  mv "$trial_dir/trial.json.tmp" "$trial_dir/trial.json"
}


#!/usr/bin/env bash
# One fresh canonical launcher; no route controls and no comparative claims.
set -euo pipefail
[[ $# == 0 ]] || { echo 'production-default collector takes no arguments' >&2; exit 2; }
: "${SOURCE_SHA:?}" "${CRATE_SHA256:?}" "${BINARY_PATH:?}" "${BINARY_SHA256:?}"
: "${MODEL_PATH:?}" "${MODEL_SHA256:?}" "${OUT_ROOT:?}" "${OUT_DIR:?}"
PORT=${PORT:-18083}
[[ $PORT == 18083 ]] || { echo 'canonical production-default port must be 18083' >&2; exit 2; }
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# An explicitly inherited policy is not the ordinary product default, even if
# its current value happens to match. Never silently unset an operator control.
while IFS= read -r variable; do
  case "$variable" in
    HF2Q_BIN|HF2Q_MODEL_VERIFICATION_RECEIPT|HF2Q_MODEL_VERIFICATION_CACHE_DIR) ;;
    HF2Q_*|MLX_*|QWEN38_SPECULATION|LOG_FILTER)
      echo "inherited route override is forbidden: $variable" >&2; exit 2 ;;
  esac
done < <(compgen -e)
for variable in MAX_SLOTS THINKING_TOKEN_BUDGET REP_PENALTY QWEN38_VISION HOST; do
  case "$variable" in
    MAX_SLOTS) expected=1 ;; THINKING_TOKEN_BUDGET) expected=0 ;;
    REP_PENALTY) expected=1.0 ;; QWEN38_VISION) expected=off ;; HOST) expected=127.0.0.1 ;;
  esac
  if [[ ${!variable+x} && ${!variable} != "$expected" ]]; then
    echo "inherited workload override is forbidden: $variable" >&2; exit 2
  fi
done
[[ $SOURCE_SHA =~ ^[0-9a-f]{40}$ ]] || { echo 'invalid source identity' >&2; exit 2; }
for digest in "$CRATE_SHA256" "$BINARY_SHA256" "$MODEL_SHA256"; do
  [[ $digest =~ ^[0-9a-f]{64}$ ]] || { echo 'invalid digest identity' >&2; exit 2; }
done
python3 - "$OUT_DIR" <<'PY'
import sys
from pathlib import Path
path = Path(sys.argv[1]).absolute()
if any(parent.is_symlink() for parent in (path, *path.parents)):
    raise SystemExit('linked output directory is forbidden')
if path.exists() and not path.is_dir():
    raise SystemExit('output directory is not a directory')
PY
python3 "$script_dir/cache_release_orchestrator.py" authorize "$OUT_ROOT" qwen38-production-default
source "$script_dir/qwen36_watchdog_validate.sh"
[[ -n ${HF2Q_MODEL_VERIFICATION_RECEIPT:-} ]] || { echo 'validated model verification receipt required' >&2; exit 2; }
[[ -x $BINARY_PATH && -f $MODEL_PATH && ! -L $BINARY_PATH && ! -L $MODEL_PATH ]]
[[ ! -e $OUT_DIR || -z $(find "$OUT_DIR" -mindepth 1 -print -quit) ]] || { echo 'output directory is not empty' >&2; exit 2; }
mkdir -p "$OUT_DIR"
sha256_file() { shasum -a 256 "$1" | awk '{print $1}'; }
file_identity() { stat -f '%d:%i' "$1" 2>/dev/null || stat -c '%d:%i' "$1"; }
verify_inputs() {
  "$script_dir/seal_release_binary.sh" --verify "$BINARY_PATH" "$BINARY_SHA256" >/dev/null
  hf2q_release_verify_model "$MODEL_PATH" "$MODEL_SHA256" "$HF2Q_MODEL_VERIFICATION_RECEIPT"
}
verify_inputs
binary_identity=$(file_identity "$BINARY_PATH")
model_identity=$(file_identity "$MODEL_PATH")
bash "$script_dir/verify_release_dependency_provenance.sh" verify "$OUT_ROOT/dependency-provenance" "$script_dir/../Cargo.lock"
bash "$script_dir/verify_release_dependency_provenance.sh" identity >"$OUT_DIR/native.json"
cp "$OUT_ROOT/dependency-provenance/receipt.json" "$OUT_DIR/dependency.json"
cp "$OUT_ROOT/build/inventory.json" "$OUT_DIR/inventory.json"
# Revalidate only the small compiled probe and source/compiler artifacts. Never
# copy/read model payloads after the wrapper's verified model snapshot.
probe=$(jq -er .thermal_probe.path "$OUT_DIR/inventory.json")
[[ "$probe" == "$OUT_ROOT/build/macos-thermal-probe" && -x "$probe" && ! -L "$probe" ]]
for component in binary source compiler; do
  case "$component" in
    binary) path=$probe; key=sha256 ;;
    source) path=$(jq -er .thermal_probe.source "$OUT_DIR/inventory.json"); key=source_sha256 ;;
    compiler) path=$(jq -er .thermal_probe.compiler "$OUT_DIR/inventory.json"); key=compiler_sha256 ;;
  esac
  [[ $(sha256_file "$path") == $(jq -er ".thermal_probe.$key" "$OUT_DIR/inventory.json") ]]
done
server_pid=''
request_pid=''
stop_server() {
  local forced=0 waited=0 rc=0
  [[ -n $server_pid ]] || return 0
  if kill -0 "$server_pid" 2>/dev/null; then
    kill -INT "$server_pid" 2>/dev/null || true
    while kill -0 "$server_pid" 2>/dev/null && ((waited < 15)); do sleep 1; waited=$((waited + 1)); done
    if kill -0 "$server_pid" 2>/dev/null; then
      forced=1; kill -TERM "$server_pid" 2>/dev/null || true; waited=0
      while kill -0 "$server_pid" 2>/dev/null && ((waited < 5)); do sleep 1; waited=$((waited + 1)); done
      if kill -0 "$server_pid" 2>/dev/null; then kill -KILL "$server_pid" 2>/dev/null || true; fi
    fi
  fi
  wait "$server_pid" || rc=$?
  server_pid=''
  ((forced == 0 && rc == 0))
}
cleanup() {
  local original=$?
  trap - EXIT INT TERM
  if [[ -n $request_pid ]]; then
    local waited=0
    kill -TERM "$request_pid" 2>/dev/null || true
    while kill -0 "$request_pid" 2>/dev/null && ((waited < 2)); do sleep 1; waited=$((waited + 1)); done
    if kill -0 "$request_pid" 2>/dev/null; then kill -KILL "$request_pid" 2>/dev/null || true; fi
    wait "$request_pid" 2>/dev/null || true
    request_pid=''
  fi
  stop_server || original=1
  exit "$original"
}
trap cleanup EXIT
trap 'exit 1' INT TERM
phase() {
  python3 - "$OUT_DIR/phase.log" "$1" "$OUT_DIR/server.log" <<'PY'
import sys, time
from pathlib import Path
log = Path(sys.argv[3])
offset = log.stat().st_size if log.exists() else 0
with open(sys.argv[1], 'a') as f:
    f.write(f'{time.time():.6f}\t{sys.argv[2]}\t{offset}\n')
PY
}
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | grep -q .; then
  echo 'production-default port already owned' >&2; exit 1
fi
phase start
env MODEL="$MODEL_PATH" HF2Q_BIN="$BINARY_PATH" PORT="$PORT" HOST=127.0.0.1 MAX_SLOTS=1 \
  QWEN38_VISION=off THINKING_TOKEN_BUDGET=0 REP_PENALTY=1.0 \
  "$script_dir/serve_qwen38_opencode.sh" >"$OUT_DIR/server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" >"$OUT_DIR/server.pid"
deadline=$((SECONDS + 90))
while ! curl --fail --silent --show-error --max-time 2 "http://127.0.0.1:$PORT/readyz" \
    -o "$OUT_DIR/ready-before.json" 2>/dev/null; do
  kill -0 "$server_pid" 2>/dev/null && ((SECONDS < deadline)) || { echo 'server failed readiness' >&2; exit 1; }
  sleep 1
done
curl --fail --silent --show-error --max-time 5 "http://127.0.0.1:$PORT/v1/models" -o "$OUT_DIR/models.json"
phase ready
export binary_identity model_identity
PYTHONPATH="$script_dir" python3 - "$OUT_DIR" <<'PY'
import os, platform, subprocess, sys
from pathlib import Path
import verify_qwen38_production_default as v
root = Path(sys.argv[1])
models = v.obj(root, 'models.json')
v.require(models['object'] == 'list' and len(models['data']) == 1 and models['data'][0]['loaded'] is True, 'one loaded model required')
model = models['data'][0]['id']
for short in (True, False):
    prefix = 'short-' if short else ''
    (root / (prefix + 'prompt.txt')).write_text(v.prompt(short))
    (root / (prefix + 'request.json')).write_bytes(v.request_bytes(model, short))
def sysctl(key):
    return subprocess.check_output(['/usr/sbin/sysctl', '-n', key], text=True).strip()
identity = dict(source_sha=os.environ['SOURCE_SHA'], crate_sha256=os.environ['CRATE_SHA256'],
    binary=dict(path=os.environ['BINARY_PATH'], sha256=os.environ['BINARY_SHA256'], file_identity=os.environ['binary_identity']),
    model=dict(id=model, path=os.environ['MODEL_PATH'], sha256=os.environ['MODEL_SHA256'],
               file_identity=os.environ['model_identity'], bytes=Path(os.environ['MODEL_PATH']).stat().st_size),
    hardware=dict(model=sysctl('hw.model'), chip=sysctl('machdep.cpu.brand_string'), arch=platform.machine(),
                  memory_bytes=int(sysctl('hw.memsize')), os_version=platform.mac_ver()[0]),
    native=v.obj(root, 'native.json'), thermal_probe=v.obj(root, 'inventory.json')['thermal_probe'])
(root / 'identity.json').write_bytes(v.canonical(identity))
(root / 'environment.json').write_bytes(v.canonical(dict(MAX_SLOTS=1, QWEN38_VISION='off',
    THINKING_TOKEN_BUDGET=0, REP_PENALTY=1.0, route_overrides={})))
PY
for label in short long; do
  prefix=''; limit=360
  if [[ $label == short ]]; then prefix=short-; limit=60; fi
  kill -0 "$server_pid" 2>/dev/null
  phase "$label-start"
  curl --fail-with-body --silent --show-error --connect-timeout 5 --max-time "$limit" \
    -H 'Content-Type: application/json' --data-binary "@$OUT_DIR/${prefix}request.json" \
    -o "$OUT_DIR/${prefix}response.json" -w 'http_code=%{http_code}\ntotal_seconds=%{time_total}\n' \
    "http://127.0.0.1:$PORT/v1/chat/completions" >"$OUT_DIR/${prefix}curl.metrics" &
  request_pid=$!
  request_rc=0
  wait "$request_pid" || request_rc=$?
  request_pid=''
  ((request_rc == 0)) || exit "$request_rc"
  phase "$label-end"
done
curl --fail --silent --show-error --max-time 3 "http://127.0.0.1:$PORT/readyz" -o "$OUT_DIR/ready-after.json"
stop_server
phase end
verify_inputs
[[ $(file_identity "$BINARY_PATH") == "$binary_identity" && $(file_identity "$MODEL_PATH") == "$model_identity" ]]
cmp "$OUT_ROOT/build/inventory.json" "$OUT_DIR/inventory.json"
cmp "$OUT_ROOT/dependency-provenance/receipt.json" "$OUT_DIR/dependency.json"
[[ $(sha256_file "$probe") == $(jq -er .thermal_probe.sha256 "$OUT_DIR/inventory.json") ]]
PYTHONPATH="$script_dir" python3 - "$OUT_DIR" "$SOURCE_SHA" "$CRATE_SHA256" "$BINARY_SHA256" "$MODEL_SHA256" <<'PY'
import sys
from pathlib import Path
import verify_qwen38_production_default as v
root = Path(sys.argv[1])
for prefix in ('short-', ''):
    response = v.obj(root, prefix + 'response.json')
    semantic = {k: response[k] for k in ('model', 'choices', 'usage')}
    (root / (prefix + 'semantic.json')).write_bytes(v.canonical(semantic))
summary = v.replay(root, sys.argv[2:])
raw = v.canonical(summary)
(root / 'summary.json').write_bytes(raw)
(root / 'summary.json.sha256').write_text(v.sha(raw) + '  summary.json\n')
PY
python3 "$script_dir/verify_qwen38_production_default.py" benchmark "$OUT_DIR" \
  "$SOURCE_SHA" "$CRATE_SHA256" "$BINARY_SHA256" "$MODEL_SHA256"

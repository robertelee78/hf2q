#!/usr/bin/env bash
# Experimental ordinary Inkling GGUF; optional vision and drafter stay separate.
# Rust binds the listener before placing weights and retains it through startup.
set -euo pipefail

fail() { printf 'Inkling: %s\n' "$*" >&2; exit 2; }
[[ ${HF2Q_UNSAFE_EXPERIMENTS:-} == 1 ]] || fail 'requires HF2Q_UNSAFE_EXPERIMENTS=1'
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bin=${HF2Q_BIN:-$root/target/release/hf2q}
port=${PORT:-8081}
ctx=${CTX:-}
slots=${MAX_SLOTS:-}
scheduler=${SCHEDULER:-}
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || fail 'PORT must be 1..65535'
if [[ -n $ctx ]]; then
    [[ $ctx =~ ^[1-9][0-9]{0,6}$ ]] && (( ctx <= 1048576 )) || fail 'CTX must be 1..1048576'
fi
case "$scheduler" in
    ''|fifo-serial|inflight-batched) ;;
    *) fail 'SCHEDULER must be fifo-serial or inflight-batched' ;;
esac
[[ -z $slots || $slots =~ ^[1-8]$ ]] || fail 'MAX_SLOTS must be 1..8'
[[ $scheduler != fifo-serial || -z $slots || $slots == 1 ]] || fail 'use fifo-serial with one slot'
[[ -n ${MODEL:-} && -f $MODEL && -r $MODEL ]] || fail 'MODEL must be a readable GGUF file'
[[ -f $bin && -x $bin ]] || fail "no executable HF2Q_BIN at $bin"
[[ -z ${KV_GRAFT:-} && -z ${DWQ_OVERLAY:-} ]] || fail 'KV_GRAFT and DWQ_OVERLAY are not supported on Inkling'
args=(serve --model "$MODEL" --host "${HOST:-127.0.0.1}" --port "$port"
      --overflow-policy reject --operator-ui plain)
[[ -z $ctx ]] || args+=(--ctx "$ctx")
[[ -z $scheduler ]] || args+=(--scheduler "$scheduler")
[[ -z $slots ]] || args+=(--max-slots "$slots")
if [[ -n ${MMPROJ:-} ]]; then
    [[ -f $MMPROJ && -r $MMPROJ ]] || fail 'MMPROJ must be a readable projector GGUF'
    args+=(--mmproj "$MMPROJ")
fi
if [[ -n ${GLP:-} ]]; then args+=(--glp "$GLP"); fi
while (( $# )); do
    case $1 in
        --gcd|--gcd-schema-locked|--quiet) args+=("$1") ;;
        --state-root|--kv-persist|--gcd-schema|--queue-capacity|--kv-cache-budget|--default-thinking-token-budget|--default-tool-thinking-token-budget|--default-repetition-penalty|--glp-alpha|--auth-token)
            (( $# >= 2 )) || fail "$1 requires a value"
            args+=("$1" "$2"); shift ;;
        *) fail "unsupported option: $1" ;;
    esac
    shift
done
exec "$bin" "${args[@]}"

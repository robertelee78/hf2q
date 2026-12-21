#!/usr/bin/env bash
# Experimental paired Qwen4 BF16; no automatic acknowledgement or downloads.
# MODEL is the public .hf2q.json descriptor, not a shard. --preflight binds
# the real socket and checks companions and the whole-model ledger, then exits.
set -euo pipefail

fail() { printf 'Qwen4: %s\n' "$*" >&2; exit 2; }
[[ ${HF2Q_UNSAFE_EXPERIMENTS:-} == 1 ]] || fail 'requires HF2Q_UNSAFE_EXPERIMENTS=1'
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bin=${HF2Q_BIN:-$root/target/release/hf2q}
port=${PORT:-8081}
ctx=${CTX:-8192}
ple=${QWEN4_PLE:-ssd-prefetch}
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || fail 'PORT must be 1..65535'
[[ $ctx =~ ^[1-9][0-9]{0,6}$ ]] && (( ctx <= 1048576 )) || fail 'CTX must be 1..1048576'
slots=${MAX_SLOTS:-1}
scheduler=${SCHEDULER:-fifo-serial}
case "$scheduler:$slots" in
    fifo-serial:1|inflight-batched:[1-4]) ;;
    *) fail 'use fifo-serial with one slot or inflight-batched with 1..4 slots' ;;
esac
case "$ple" in cpu|gpu|ssd-prefetch) ;; *) fail 'QWEN4_PLE must be cpu, gpu or ssd-prefetch' ;; esac
[[ -z ${MMPROJ:-} && -z ${GLP:-} && -z ${KV_GRAFT:-} && -z ${DWQ_OVERLAY:-} ]] ||
    fail 'MMPROJ, GLP, KV_GRAFT and DWQ_OVERLAY are not admitted'
[[ ${MODEL:-} == *.hf2q.json && -f $MODEL && -r $MODEL && ! -L $MODEL ]] ||
    fail 'MODEL must be a readable regular .hf2q.json descriptor'
[[ -f $bin && -x $bin ]] || fail "no executable HF2Q_BIN at $bin"
args=(serve --model "$MODEL" --host "${HOST:-127.0.0.1}" --port "$port" --ctx "$ctx"
      --scheduler "$scheduler" --max-slots "$slots" --overflow-policy reject
      --slot-spill-budget 0 --lcp-resume-budget 16MiB
      --experimental-qwen4-ple "$ple" --operator-ui plain)
while (( $# )); do
    case $1 in
        --preflight) args+=(--experimental-qwen4-preflight) ;;
        --experimental-qwen4-images|--gcd|--gcd-schema-locked|--quiet) args+=("$1") ;;
        --gcd-schema|--queue-capacity|--kv-cache-budget|--kv-persist|--kv-persist-budget|--default-thinking-token-budget|--default-tool-thinking-token-budget|--default-repetition-penalty)
            (( $# >= 2 )) || fail "$1 requires a value"
            args+=("$1" "$2"); shift ;;
        *) fail "unsupported option: $1" ;;
    esac
    shift
done
# Rust holds the bound port through admission; no lsof/check-then-bind race.
exec "$bin" "${args[@]}"

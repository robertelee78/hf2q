#!/usr/bin/env bash
# Serve a Qwen4-35B-A3B GGUF (first shard, or a .hf2q.json bundle) for a coding
# agent. hf2q fits context and slots to memory; CTX and MAX_SLOTS fix them.
# --preflight binds the socket and checks memory, then exits.
set -euo pipefail

fail() { printf 'Qwen4: %s\n' "$*" >&2; exit 2; }
[[ ${HF2Q_UNSAFE_EXPERIMENTS:-} == 1 ]] || fail 'requires HF2Q_UNSAFE_EXPERIMENTS=1'
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bin=${HF2Q_BIN:-$root/target/release/hf2q}
[[ -f ${MODEL:-} && -r $MODEL ]] || fail 'MODEL must be a readable Qwen4 GGUF or .hf2q.json file'
[[ -f $bin && -x $bin ]] || fail "no executable HF2Q_BIN at $bin"
args=(serve --model "$MODEL" --host "${HOST:-127.0.0.1}" --port "${PORT:-8081}" --operator-ui plain)
[[ -z ${CTX:-} ]] || args+=(--ctx "$CTX")
[[ -z ${MAX_SLOTS:-} ]] || args+=(--max-slots "$MAX_SLOTS")
[[ -z ${SCHEDULER:-} ]] || args+=(--scheduler "$SCHEDULER")
[[ -z ${QWEN4_PLE:-} ]] || args+=(--experimental-qwen4-ple "$QWEN4_PLE")
[[ -z ${MMPROJ:-} ]] || args+=(--mmproj "$MMPROJ")
[[ ${1:-} != --preflight ]] || { args+=(--experimental-qwen4-preflight); shift; }
# hf2q holds the bound port through loading and names any option it refuses.
exec "$bin" "${args[@]}" "$@"

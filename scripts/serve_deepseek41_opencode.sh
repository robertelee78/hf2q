#!/usr/bin/env bash
# Experimental DeepSeek-V4.1-Flash-1214, lossless text by default. Supply MODEL
# (local GGUF, first shard or split document) and HF2Q_UNSAFE_EXPERIMENTS=1.
# CHECK_ONLY=1 runs the same host/header checks without initializing Metal.
# Default: SCHEDULER=inflight-batched MAX_SLOTS=4 (1–4 independent slots).
# SCHEDULER=fifo-serial selects the single-slot fallback. Flags override env.
# Native info and serve select served execution and DSpark on qualified
# Flash-1214 profiles. HF2Q_DEEPSEEK41_SPECULATION=off keeps target acceleration;
# dspark requires the bound drafter and sufficient capacity. DSPARK alone inspects.
# HF2Q_DEEPSEEK41_EXECUTION=diagnostic keeps full forward. Joint DSpark needs served.
# VISION_MODE=on loads only this generation's deepseek41v projector.
# MMPROJ or --mmproj may assert its path but never enable image serving.
# GLP=auto or bare --glp selects the pinned checkpoint-bound standard vector;
# GLP=PATH or --glp PATH overrides it. GLP_ALPHA or --glp-alpha
# overrides its dose. CHECK_ONLY validates the same binding without activation.
# KV_GRAFT or --kv-graft PATH requires served execution and matching --ctx.
# KV_PERSIST or --kv-persist DIR enables private text prompt checkpoints.
# KV_PERSIST_BUDGET or --kv-persist-budget SIZE limits retained disk bytes.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/hf2q_process_guard.sh"

fail() {
    echo "$2" >&2
    exit "$1"
}

[[ ${HF2Q_UNSAFE_EXPERIMENTS:-} == 1 ]] ||
    fail 3 'deepseek41 experimental serving requires HF2Q_UNSAFE_EXPERIMENTS=1'

HF2Q_BIN=${HF2Q_BIN:-/opt/hf2q/target/release/hf2q}
HOST=${HOST:-127.0.0.1}
PORT=${PORT-8081}
CHECK_ONLY=${CHECK_ONLY-0}
CONTEXT_TOKENS=8192
SCHEDULER=${SCHEDULER-inflight-batched}
while (( $# )); do
    case "$1" in
        --ctx)
            (( $# >= 2 )) || fail 3 '--ctx requires a token count'
            CONTEXT_TOKENS=$2
            shift 2 ;;
        --ctx=*) CONTEXT_TOKENS=${1#*=}; shift ;;
        --scheduler)
            (( $# >= 2 )) || fail 3 '--scheduler requires a policy'
            SCHEDULER=$2
            shift 2 ;;
        --scheduler=*) SCHEDULER=${1#*=}; shift ;;
        --max-slots)
            (( $# >= 2 )) || fail 3 '--max-slots requires a slot count'
            MAX_SLOTS=$2
            shift 2 ;;
        --max-slots=*) MAX_SLOTS=${1#*=}; shift ;;
        --mmproj)
            (( $# >= 2 )) && [[ -n $2 ]] || fail 3 '--mmproj requires a path'
            MMPROJ=$2
            shift 2 ;;
        --mmproj=*)
            MMPROJ=${1#*=}
            [[ -n $MMPROJ ]] || fail 3 '--mmproj requires a path'
            shift ;;
        --glp)
            if (( $# >= 2 )) && [[ $2 != --* ]]; then
                GLP=$2
                shift 2
            else
                GLP=auto
                shift
            fi ;;
        --glp=*) GLP=${1#*=}; shift ;;
        --glp-alpha)
            (( $# >= 2 )) || fail 3 '--glp-alpha requires a dose'
            GLP_ALPHA=$2
            shift 2 ;;
        --glp-alpha=*) GLP_ALPHA=${1#*=}; shift ;;
        --kv-graft)
            (( $# >= 2 )) || fail 3 '--kv-graft requires a path'
            KV_GRAFT=$2
            shift 2 ;;
        --kv-graft=*) KV_GRAFT=${1#*=}; shift ;;
        --kv-persist)
            (( $# >= 2 )) && [[ $2 != --* ]] || fail 3 '--kv-persist requires a directory'
            KV_PERSIST=$2
            shift 2 ;;
        --kv-persist=*) KV_PERSIST=${1#*=}; shift ;;
        --kv-persist-budget)
            (( $# >= 2 )) && [[ $2 != --* ]] || fail 3 '--kv-persist-budget requires a size'
            KV_PERSIST_BUDGET=$2
            shift 2 ;;
        --kv-persist-budget=*) KV_PERSIST_BUDGET=${1#*=}; shift ;;
        *) fail 3 "unsupported launcher argument: $1; usage: $0 [--ctx TOKENS] [--scheduler POLICY] [--max-slots N] [--mmproj PATH] [--glp [PATH|auto] [--glp-alpha DOSE]] [--kv-graft PATH] [--kv-persist DIR [--kv-persist-budget SIZE]]" ;;
    esac
done
case "${HF2Q_DEEPSEEK41_EXECUTION+x}:${HF2Q_DEEPSEEK41_EXECUTION-}" in
    :|x:served|x:diagnostic) ;;
    *) fail 3 'HF2Q_DEEPSEEK41_EXECUTION must be diagnostic or served' ;;
esac
[[ $CHECK_ONLY == 0 || $CHECK_ONLY == 1 ]] || fail 3 'CHECK_ONLY must be 0 or 1'
[[ $PORT =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) ||
    fail 3 'PORT must be an integer from 1 through 65535'
[[ $CONTEXT_TOKENS =~ ^[1-9][0-9]{0,6}$ ]] && (( CONTEXT_TOKENS >= 128 && CONTEXT_TOKENS <= 1048576 )) ||
    fail 3 '--ctx must be 128 through 1048576 and within the declared GGUF context'
case "$SCHEDULER" in
    inflight-batched)
        MAX_SLOTS=${MAX_SLOTS-4}
        [[ $MAX_SLOTS =~ ^[1-4]$ ]] ||
            fail 3 'capability_unsupported: deepseek41 --scheduler inflight-batched requires --max-slots 1 through 4' ;;
    fifo-serial)
        MAX_SLOTS=${MAX_SLOTS-1}
        [[ $MAX_SLOTS == 1 ]] ||
            fail 3 'capability_unsupported: --scheduler fifo-serial requires --max-slots 1' ;;
    *) fail 3 '--scheduler must be inflight-batched or fifo-serial' ;;
esac
VISION_MODE=${VISION_MODE-${HF2Q_DEEPSEEK41_VISION-off}}
case "$VISION_MODE" in
    on|off) ;;
    *) fail 3 'VISION_MODE must be on or off' ;;
esac
case "${HF2Q_DEEPSEEK41_VISION-$VISION_MODE}" in
    on|off) ;;
    *) fail 3 'HF2Q_DEEPSEEK41_VISION must be on or off' ;;
esac
[[ ${HF2Q_DEEPSEEK41_VISION-$VISION_MODE} == "$VISION_MODE" ]] ||
    fail 3 'VISION_MODE and HF2Q_DEEPSEEK41_VISION disagree'
export HF2Q_DEEPSEEK41_VISION=$VISION_MODE
[[ -n ${MODEL:-} && -f $MODEL && -r $MODEL ]] || fail 3 'MODEL must name a readable local GGUF or split document'
[[ -f $HF2Q_BIN && -x $HF2Q_BIN ]] || fail 3 "hf2q binary not executable: $HF2Q_BIN"

PLAN=(--model "$MODEL" --ctx "$CONTEXT_TOKENS" --scheduler "$SCHEDULER" --max-slots "$MAX_SLOTS")
if [[ -n ${KV_CACHE_BUDGET_BYTES:-} ]]; then
    [[ $KV_CACHE_BUDGET_BYTES =~ ^[0-9]+$ ]] || fail 3 'KV_CACHE_BUDGET_BYTES must be a non-negative integer'
    PLAN+=(--kv-cache-budget "$KV_CACHE_BUDGET_BYTES")
fi
if [[ -n ${MMPROJ:-} ]]; then
    [[ -f $MMPROJ && -r $MMPROJ ]] || fail 3 "mmproj GGUF not readable: $MMPROJ"
    [[ $VISION_MODE == on ]] || fail 3 'MMPROJ requires VISION_MODE=on'
    PLAN+=(--mmproj "$MMPROJ")
fi
if [[ ${GLP+x} ]]; then
    [[ -n $GLP ]] || fail 3 'GLP requires auto or a local path'
    if [[ $GLP != auto ]]; then
        [[ -f $GLP && -r $GLP ]] || fail 3 "GLP GGUF not readable: $GLP"
    fi
    PLAN+=("--glp=$GLP")
fi
if [[ ${GLP_ALPHA+x} ]]; then
    [[ -n ${GLP:-} ]] || fail 3 'GLP_ALPHA requires GLP'
    [[ -n $GLP_ALPHA ]] || fail 3 '--glp-alpha requires a dose'
    PLAN+=("--glp-alpha=$GLP_ALPHA")
fi
if [[ ${KV_GRAFT+x} ]]; then
    [[ -n $KV_GRAFT && $KV_GRAFT != auto ]] || fail 3 'KV_GRAFT requires an explicit local path'
    [[ -f $KV_GRAFT && -r $KV_GRAFT ]] || fail 3 'KV graft GGUF not readable'
    PLAN+=("--kv-graft=$KV_GRAFT")
fi
if [[ ${KV_PERSIST+x} ]]; then
    [[ -n $KV_PERSIST && $KV_PERSIST != auto ]] || fail 3 'KV_PERSIST requires an explicit directory'
    [[ ! -e $KV_PERSIST || -d $KV_PERSIST ]] || fail 3 'KV_PERSIST is not a directory'
    PLAN+=("--kv-persist=$KV_PERSIST")
fi
if [[ ${KV_PERSIST_BUDGET+x} ]]; then
    [[ -n ${KV_PERSIST:-} ]] || fail 3 'KV_PERSIST_BUDGET requires KV_PERSIST'
    [[ -n $KV_PERSIST_BUDGET ]] || fail 3 '--kv-persist-budget requires a size'
    PLAN+=("--kv-persist-budget=$KV_PERSIST_BUDGET")
fi
INSPECT=(info "${PLAN[@]}")
if [[ -n ${DSPARK:-} ]]; then
    [[ -f $DSPARK && -r $DSPARK ]] || fail 3 "DSpark GGUF not readable: $DSPARK"
    INSPECT+=(--dspark "$DSPARK")
fi

# Refuse before touching any model when the listener or host is occupied.
if command -v lsof >/dev/null 2>&1; then
    if listener=$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN 2>&1); then
        fail 2 "$HOST:$PORT is already in use — refusing before model load"
    elif [[ $? != 1 || -n $listener ]]; then
        fail 2 "could not check port $PORT: $listener"
    fi
elif command -v nc >/dev/null 2>&1; then
    if nc -z "$HOST" "$PORT" >/dev/null 2>&1; then
        fail 2 "$HOST:$PORT is already in use — refusing before model load"
    fi
else
    fail 2 'cannot check port: lsof or nc is required'
fi
for tool in pgrep ps; do
    command -v "$tool" >/dev/null || fail 3 "cannot check competing model runtimes: $tool is required"
done
[[ -z $(hf2q_active_serve_pids) ]] || fail 1 'another hf2q server is already running — refusing before model load'
if pgrep -x 'llama-server|llama-cli' >/dev/null; then
    fail 1 'another inference runtime is already running — refusing before model load'
elif [[ $? != 1 ]]; then
    fail 1 'could not check competing inference runtimes'
fi

# Native info resolves every shard and the excluded Engram table, validates
# optional companions and compares the exact cache plan with host capacity.
# Its last line is authoritative: a generic "ready" from another family (or
# a name embedded in untrusted metadata) must never launch a different graph.
if ! report=$("$HF2Q_BIN" "${INSPECT[@]}"); then
    printf '%s\n' "$report"
    exit 3
fi
printf '%s\n' "$report"
support=text-only
if [[ $VISION_MODE == on ]]; then
    support='text + vision'
fi
[[ ${report##*$'\n'} == "Serve support: experimental (deepseek41; HF2Q_UNSAFE_EXPERIMENTS=1 acknowledged; $support; Metal admission pending)" ]] ||
    fail 3 "expected acknowledged experimental deepseek41 $support support from hf2q info"
if ! awk '
    /^Model storage bytes: [1-9][0-9]*$/ { storage++ }
    /^Resident body bytes: [1-9][0-9]*$/ { body++ }
    /^Engram storage bytes: [1-9][0-9]* \(excluded from Metal residency\)$/ { engram++ }
    /^Planned KV for configured context and slots bytes: [1-9][0-9]*$/ { kv++ }
    /^Total required load bytes: [1-9][0-9]*$/ { total++ }
    /^Physical hw.memsize=[1-9][0-9]* / { host++ }
    /^Refusal:/ { refused++ }
    END { exit !(storage == 1 && body == 1 && engram == 1 && kv == 1 && total == 1 && host == 1 && !refused) }
' <<<"$report"; then
    fail 4 'missing, ambiguous or refused native storage/Engram/resource plan'
fi
if [[ $CHECK_ONLY == 1 ]]; then
    exit 0
fi
[[ -z ${DSPARK:-} || ${HF2Q_DEEPSEEK41_SPECULATION-off} == dspark ]] ||
    fail 3 'DSPARK alone is inspection-only; set HF2Q_DEEPSEEK41_SPECULATION=dspark to serve'

# The serving factory checks actual Metal headroom before mapping weights.
if [[ -n ${LOG_FILTER:-} ]]; then
    export RUST_LOG="$LOG_FILTER"
    VERBOSITY=(serve)
else
    VERBOSITY=(-v serve)
fi
exec "$HF2Q_BIN" "${VERBOSITY[@]}" "${PLAN[@]}" --host "$HOST" --port "$PORT" --overflow-policy reject

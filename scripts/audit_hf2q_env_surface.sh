#!/usr/bin/env bash
# Emit the complete lexical HF2Q_* inventory under src/ with the product
# disposition accepted in ADR-050. This is intentionally a lexical audit:
# names in regression tests and documentation strings are included so a
# removed production reader cannot disappear from review.
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"

classify() {
    case "$1" in
        HF2Q_SCHEDULER|HF2Q_MAX_SLOTS|HF2Q_KV_PERSIST_BUDGET_BYTES|\
        HF2Q_KV_LCP_RESUME_CAPACITY)
            printf '%s' 'removed-guard'
            ;;
        HF2Q_AUTH_TOKEN|HF2Q_CACHE_DIR|HF2Q_NO_COMPLETION_INSTALL|\
        HF2Q_COMPLETION_STARTUP_FILE|HF2Q_FISH_COMPLETIONS_DIR|\
        HF2Q_ZSH_COMPLETIONS_DIR|HF2Q_ZSH_STARTUP_DIR)
            printf '%s' 'appropriate-env'
            ;;
        HF2Q_KV_PERSIST|HF2Q_KV_PERSIST_PATH|\
        HF2Q_KV_LCP_CAPACITY|HF2Q_KV_LCP_CHUNKED_PREFILL|\
        HF2Q_KV_LCP_LONG_RESUME|HF2Q_KV_LCP_RESUME|\
        HF2Q_POOL_BUDGET_BYTES|\
        HF2Q_CROSS_SLOT_ADMIT|HF2Q_ADMIT_COALESCE_US|\
        HF2Q_PREFILL_CROSS_SLOT|HF2Q_PREFILL_SLOT_BATCHED|\
        HF2Q_SERVE_BATCHED|HF2Q_SERVE_BATCHED_PREFILL|\
        HF2Q_TQ_KV|HF2Q_HYBRID_KV|HF2Q_ENCODER_SESSION|\
        HF2Q_FFN_TERMINAL_K_BATCH|HF2Q_LMHEAD_Q6K|HF2Q_QWEN_SPECULATION|\
        HF2Q_DECODE_MVN|HF2Q_DECODE_MV_EXT)
            printf '%s' 'promote-or-internalize'
            ;;
        HF2Q_LMHEAD_Q8|HF2Q_QWEN_GQA_Q2|HF2Q_BATCHED_PREFILL|\
        HF2Q_STREAMING_PHASE3|HF2Q_DEEPSEEK_JOINT_DECODE|\
        HF2Q_QWEN_JOINT_DECODE|HF2Q_QWEN_JOINT_FFN_SHARED|HF2Q_QWEN_JOINT_MTP|HF2Q_QWEN_JOINT_SOLO|\
        HF2Q_QWEN_JOINT_POOLED_OUTPUTS|\
        HF2Q_QWEN_LA_GPU_RESTORE|HF2Q_QWEN_ANCHOR_DEPTH|HF2Q_QWEN_ANCHOR_BYTES_PER_SLOT_MAX|HF2Q_QWEN_SPECULATION_ROUTE|\
        HF2Q_QWEN_RESUME_ATTN_FAST|HF2Q_QWEN_MOE_BATCHED|HF2Q_QWEN_MOE_STAGED_M8|HF2Q_QWEN_MOE_LIVE_TILES|HF2Q_QWEN_ATTN_ROWS|HF2Q_REPACKED_GGUF_M32|HF2Q_REPACKED_GGUF_M32_PROJ|HF2Q_REPACKED_GGUF_M32_HEAD|HF2Q_REPACKED_GGUF_ANY_WIDTH|HF2Q_REPACKED_GGUF_SHARED_HEAD|HF2Q_QWEN_PREFILL_PREPARED|HF2Q_QWEN_VERIFY_ATTN_TILE|\
        HF2Q_DFLASH2|HF2Q_DFLASH2_CONFIG|HF2Q_DFLASH2_WEIGHTS|\
        HF2Q_DFLASH2_DRAFT_AF4_G64|HF2Q_DFLASH2_DRAFT_STAGED|HF2Q_DFLASH2_GPU_TARGET_TOKENS|\
        HF2Q_DFLASH2_CONTEXT_FIRST|HF2Q_QWEN_VERIFY_REPLAY_REUSE|HF2Q_QWEN_VERIFY_MIXER_FUSED|HF2Q_QWEN_PREFILL_FOLD_CUE|\
        HF2Q_DFLASH2_DRAFT_PREFETCH|HF2Q_DFLASH2_GPU_DECISIONS|HF2Q_DFLASH2_PROPOSAL_REPETITION|\
        HF2Q_QWEN_PREFILL_KEEP_FRESH|HF2Q_QWEN_PREFILL_WAIT_LAYERS|HF2Q_QWEN_PREFILL_JOINT|\
        HF2Q_GEMMA_JOINT_WARM_PREFILL|HF2Q_GEMMA_WARM_TILED_ATTENTION|\
        HF2Q_GEMMA_JOINT_COLD_PREFILL|\
        HF2Q_GEMMA_DECODE_ATTN_NE|HF2Q_GEMMA_DECODE_DENSE|HF2Q_Q5_0_TENSOR_MM|\
        HF2Q_DEEPSEEK_ROW_EXACT_MATVEC|HF2Q_DEEPSEEK_TAIL_ROWS_STEP|\
        HF2Q_DEEPSEEK_BATCHED_ATTN_CORES)
            printf '%s' 'documented-escape'
            ;;
        *)
            printf '%s' 'development-only'
            ;;
    esac
}

printf '%s\n' '| Name | Disposition | Source occurrences |'
printf '%s\n' '|---|---|---:|'
while IFS= read -r name; do
    count=$(rg -o "$name" src --glob '*.rs' | wc -l | tr -d ' ')
    printf '| `%s` | `%s` | %s |\n' "$name" "$(classify "$name")" "$count"
done < <(rg -o 'HF2Q_[A-Z0-9_]+' src --glob '*.rs' \
    | sed 's/.*://' \
    | sort -u)

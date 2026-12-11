#!/bin/bash
# Build B1's exact token vectors through the canonical GGUF tokenizer.
# This opens metadata only; it does not load weights or run inference.
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 PREBUILT_TEST_BINARY CANONICAL_GGUF NEW_CORPUS_JSON" >&2
  exit 2
fi
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
BINARY=$1
MODEL=$2
OUTPUT=$3
[[ -f "$BINARY" && -x "$BINARY" ]] || { echo "test binary is not executable" >&2; exit 2; }
[[ -f "$MODEL" && -r "$MODEL" ]] || { echo "canonical GGUF is not readable" >&2; exit 2; }
[[ ! -e "$OUTPUT" && ! -L "$OUTPUT" ]] || { echo "corpus output already exists" >&2; exit 2; }
command -v jq >/dev/null || { echo "jq is required" >&2; exit 2; }
CONTRACT="$ROOT/scripts/fixtures/deepseek4-agentic-prompt-contract-v2.json"
CONTEXT="$ROOT/scripts/fixtures/deepseek4-agentic-repo-context.txt"
REQUEST=$(mktemp "${TMPDIR:-/tmp}/hf2q-b1-request.XXXXXX")
trap 'rm -f "$REQUEST"' EXIT
jq -n \
  --arg model "$(jq -er '.request.model' "$CONTRACT")" \
  --arg expected_path "$(jq -er '.request.expected_path' "$CONTRACT")" \
  --arg run_id "$(jq -er '.agents[0].run_id' "$CONTRACT")" \
  --arg sentinel "$(jq -er '.agents[0].sentinel' "$CONTRACT")" \
  --arg system_prompt 'You are an agentic coding assistant. Use the provided tool to inspect files before answering.' \
  --argjson max_tokens "$(jq -er '.request.max_tokens' "$CONTRACT")" \
  --rawfile repo "$CONTEXT" \
  -f "$ROOT/scripts/deepseek4_agentic_request.jq" > "$REQUEST"
HF2Q_DEEPSEEK4_GGUF="$MODEL" \
HF2Q_B1_AGENTIC_REQUEST="$REQUEST" \
HF2Q_B1_CORPUS_OUTPUT="$OUTPUT" \
  "$BINARY" --exact \
  inference::models::deepseek4::golden_corpus::official_artifact_prepare_b1_corpus \
  --ignored --test-threads=1 --nocapture

#!/usr/bin/env bash
# Canonical structured-output receipt assembly, shared by the gate and its
# model-free consumer fixtures. Diagnostics stay outside the sealed directory.
set -euo pipefail

if [[ $# -ne 8 ]]; then
  echo "usage: $0 RECEIPT_DIR FAMILY SOURCE_SHA VERSION CRATE_SHA256 BINARY_SHA256 MODEL_SHA256 HARNESS_SUMMARY" >&2
  exit 2
fi

receipt_dir=$1
family=$2
source_sha=$3
version=$4
crate_sha256=$5
binary_sha256=$6
model_sha256=$7
harness_summary=$8
artifacts="$receipt_dir/artifacts"
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)

sha256_file() { shasum -a 256 "$1" | awk '{print $1}'; }
file_bytes() {
  stat -f '%z' "$1" 2>/dev/null || stat -c '%s' "$1" 2>/dev/null
}

artifacts_json=$(
  for name in \
    stage6-request.json stage6-response.json stage6-content.json \
    stage6-nested-request.json stage6-nested-response.json stage6-nested-content.json \
    stage9-request.json stage9-response.json stage9-content.json \
    stage9-stream-request.json stage9-response.headers stage9-response.status \
    stage9-response.sse stage9-response.jsonl stage9-streamed-content.json \
    stage9-related-request.json stage9-related-response.json stage9-related-content.json \
    stage9-null-request.json stage9-null-response.json stage9-null-content.json \
    stage9-null-stream-request.json stage9-null-response.headers stage9-null-response.status \
    stage9-null-response.sse stage9-null-response.jsonl stage9-null-streamed-content.json \
    adversarial-request.json adversarial-response.json adversarial-content.json; do
    [[ -s "$artifacts/$name" ]] || {
      echo "r2c structured-output artifact is missing: $name" >&2
      exit 1
    }
    jq -n --arg path "$name" \
      --arg sha256 "$(sha256_file "$artifacts/$name")" \
      --argjson bytes "$(file_bytes "$artifacts/$name")" \
      '{path:$path,sha256:$sha256,bytes:$bytes}'
  done | jq -s .
)
jq -nS \
  --arg family "$family" \
  --arg source_sha "$source_sha" \
  --arg version "$version" \
  --arg crate_sha256 "$crate_sha256" \
  --arg binary_sha256 "$binary_sha256" \
  --arg model_sha256 "$model_sha256" \
  --argjson artifacts "$artifacts_json" \
  --slurpfile harness "$harness_summary" \
  '{kind:"hf2q.r2c-structured-output-receipt",schema_version:2,
    status:"pass",family:$family,
    identity:{source_sha:$source_sha,version:$version,
      crate_sha256:$crate_sha256,binary_sha256:$binary_sha256,
      model_sha256:$model_sha256},
    harness:$harness[0],artifacts:$artifacts}' >"$receipt_dir/summary.json.tmp"
mv "$receipt_dir/summary.json.tmp" "$receipt_dir/summary.json"
(
  cd "$receipt_dir"
  shasum -a 256 summary.json >summary.json.sha256
)
bash "$script_dir/verify_r2c_structured_output_receipt.sh" "$receipt_dir" "$family" \
  "$source_sha" "$version" "$crate_sha256" "$binary_sha256" "$model_sha256"

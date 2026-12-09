#!/usr/bin/env bash
# Developer-only: generate ADR-066 C6 fixtures from an explicitly built peer.
# No model loads, CMake build, downloads, or production runtime dependencies.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
: "${LLAMA_CPP_DIR:?Set LLAMA_CPP_DIR to the extracted data/llama_cpp_pin.txt peer}"
LIB=${LLAMA_CPP_LIB_DIR:-"$LLAMA_CPP_DIR/build/bin"}
OUT=${1:-"$ROOT/tests/fixtures/ggml_quants"}
PIN=74bca3950054eed1795f525cb9cf06bfe796492d
[[ $(tr -d '[:space:]' < "$ROOT/data/llama_cpp_pin.txt") == "$PIN" ]] || { echo 'peer pin changed' >&2; exit 1; }
python3 - "$LLAMA_CPP_DIR" <<'PY'
import hashlib, pathlib, sys
peer = pathlib.Path(sys.argv[1])
expected = {
    'ggml/src/ggml-quants.c': '5574a2dccf7c07e75b143733e04a5412d3d8c819e7945f5217a7b83a2b2ff8ab',
    'ggml/src/ggml-common.h': '0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c',
    'ggml/include/ggml.h': '2b4dd92fa992cb4ef484917a6c62fef5097698744160ccc09214fd0c459c92c7',
}
for name, digest in expected.items():
    if hashlib.sha256((peer / name).read_bytes()).hexdigest() != digest:
        raise SystemExit('pinned source mismatch: ' + name)
PY
mkdir -p "$OUT"
SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/hf2q-iq-c6.XXXXXX")
trap 'rm -rf "$SCRATCH"' EXIT
# Keep this explicit, matching the existing thin fixture harness convention.
clang -O2 -ffp-contract=off -std=c11 -Wall -Wextra \
    -I"$LLAMA_CPP_DIR/ggml/include" "$HERE/gen_iq.c" \
    -L"$LIB" -lggml -lggml-cpu -lggml-base -lm \
    -Wl,-rpath,"$LIB" -o "$SCRATCH/gen_iq"
DYLD_LIBRARY_PATH="$LIB${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" "$SCRATCH/gen_iq" "$OUT"
python3 - "$LLAMA_CPP_DIR" "$LIB" "$HERE" "$OUT" "$PIN" <<'PY'
import hashlib, json, pathlib, subprocess, sys
peer, lib, here, out = map(pathlib.Path, sys.argv[1:5])
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
files = sorted(out.glob('*_c6_*.bin'))
sources = ['ggml/src/ggml-quants.c', 'ggml/src/ggml-common.h', 'ggml/include/ggml.h']
manifest = {
    'schema': 'hf2q-iq-c6-fixtures-v1',
    'peer_pin': sys.argv[5],
    'license': 'MIT',
    'n_per_row': 512, 'n_rows': 4, 'n_experts': 2, 'rows_per_expert': 2,
    'compiler': subprocess.check_output(['clang', '--version'], text=True).strip(),
    'flags': ['-O2', '-ffp-contract=off', '-std=c11', '-Wall', '-Wextra'],
    'peer_sources_sha256': {name: digest(peer / name) for name in sources},
    'reference_libraries_sha256': {name: digest(lib / name) for name in
        ['libggml.dylib', 'libggml-cpu.dylib', 'libggml-base.dylib']},
    'generator_sha256': {name: digest(here / name) for name in ['gen_iq.c', 'generate_iq.sh']},
    'fixtures_sha256': {path.name: digest(path) for path in files},
}
(out / 'iq_c6_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY

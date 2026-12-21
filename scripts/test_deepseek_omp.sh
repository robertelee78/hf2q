#!/usr/bin/env bash
# ADR-066 E6. No model load, credential discovery or server ownership.
# Start the canonical -v, four-slot server with HF2Q_DEEPSEEK_OMP_TRACE set to
# a new absolute file in a private directory. Use its PID, same trace path,
# OMP_BIN (official 19.4.10), ADR066_RUST_TOOLCHAIN_BIN and a fresh OUT_DIR.
set -euo pipefail
umask 077
exec python3 -E -s -B "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/deepseek_omp.py" "$@"

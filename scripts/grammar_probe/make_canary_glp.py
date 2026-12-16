#!/usr/bin/env python3
"""Synthesize a GLP test vector for the hardware gate.

Two artifacts:
- zero.glp.gguf: all-zero directions at the steered layers. The no-op canary:
  serving with this must produce logits identical to unsteered.
- probe.glp.gguf: a fixed pseudo-random direction at a few layers. The live
  canary: logits must shift by >1e-3 on a fixed probe prompt.

Writes spec-conformant GGUF v3: glp.mode=project, glp.spec_version=1,
glp.hook_point=residual_stream_post_layer, direction.<N> fp32 width=4096
(DeepSeek-V4 hidden). Layers chosen inside the GLP-29 range (L10-38).
"""

from __future__ import annotations

import hashlib
import json
import random
import struct
import sys
from pathlib import Path

HIDDEN = 4096  # DeepSeek-V4 hidden width
LAYERS = [10, 20, 30]  # a few steered layers inside the published GLP-29 range


def write_gguf(path: str, vectors: dict[int, list[float]], *, flash_site: str | None = None) -> None:
    meta = [
        ("glp.mode", "project"),
        ("glp.spec_version", 1),
        ("glp.hook_point", "residual_stream_post_layer"),
        ("glp.alpha_default", 1.0),
        ("glp.rank", 1),
        ("general.name", "hf2q-glp-canary"),
        ("glp.method", "synthetic-canary"),
    ]
    prefix = "direction."
    if flash_site:
        # Independent of hf2q's envelope reader. The probes exercise the input
        # to Engram layer 14 and the first DSpark tap (layer 37).
        prefix = "direction.layer."
        residual = flash_site == "residual_stream_post_layer"
        coords = {
            "version": 1, "architecture": "deepseek41",
            "source_sha256": "cf498f31165f7207033c7ce03f8d7da3f95bf2223b0a4eabc8431c755ae8f09b",
            "oracle_sha256": "7ffa0f34973584b2a0de3a359b6189b754aab6c8dfb3b7a261ba05cedfad8c87",
            "streams": 4 if residual else 1, "layout": "per_stream" if residual else "dense",
            "index": "layer", "visits": [],
        }
        digest = hashlib.sha256()
        for _, vec in sorted(vectors.items()):
            digest.update(struct.pack(f"<{len(vec)}f", *vec))
        meta = [(k, v) for k, v in meta if k != "glp.hook_point"]
        meta.extend([
            ("glp.hook_point", flash_site), ("glp.derived_at", flash_site),
            ("glp.content_sha256", digest.hexdigest()),
            ("hf2q.glp.envelope", json.dumps(coords, separators=(",", ":"))),
            ("general.base_model.count", 1),
            ("general.base_model.0.repo_url", "deepseek-ai/DeepSeek-V4.1-Flash-1214"),
            ("general.base_model.0.version", "1589ebaad349c28fa53ee02584ff0b48c1728522"),
        ])
    tensors = [(f"{prefix}{layer}", vec) for layer, vec in sorted(vectors.items())]

    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(meta))

    def wstr(s: str) -> None:
        b = s.encode()
        out.extend(struct.pack("<Q", len(b)))
        out.extend(b)

    for key, value in meta:
        wstr(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8)  # string
            wstr(value)
        elif isinstance(value, int):
            out += struct.pack("<I", 4)  # u32
            out += struct.pack("<I", value)
        elif isinstance(value, float):
            out += struct.pack("<I", 6)  # f32
            out += struct.pack("<f", value)

    offset = 0
    for name, vec in tensors:
        wstr(name)
        out += struct.pack("<I", 1)  # n_dims
        out += struct.pack("<Q", len(vec))
        out += struct.pack("<I", 0)  # F32
        out += struct.pack("<Q", offset)
        offset += len(vec) * 4

    # align tensor data to 32
    pad = (32 - len(out) % 32) % 32
    out += b"\x00" * pad
    for _, vec in tensors:
        out += struct.pack(f"<{len(vec)}f", *vec)

    sys.stdout.write(f"wrote {path} ({len(out)} bytes, sha256 {hashlib.sha256(bytes(out)).hexdigest()[:12]})\n")
    with open(path, "wb") as fh:
        fh.write(out)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--flash1017":
        out = Path(sys.argv[2])
        out.mkdir(exist_ok=False)
        for name, streams, hook in [
            ("writer", 1, "ffn_out_pre_residual"),
            ("residual", 4, "residual_stream_post_layer"),
        ]:
            vectors = {}
            for layer in (13, 36):
                vec = [0.0] * (streams * 5120)
                for stream in range(streams):
                    vec[stream * 5120 + layer + stream] = 2.0 ** stream
                vectors[layer] = vec
            write_gguf(str(out / f"{name}.gguf"), vectors, flash_site=hook)
        return
    if len(sys.argv) != 1:
        raise SystemExit("usage: make_canary_glp.py [--flash1017 NEW_DIRECTORY]")
    zero = {layer: [0.0] * HIDDEN for layer in LAYERS}
    write_gguf("/opt/hf2q/scripts/grammar_probe/zero.glp.gguf", zero)

    rng = random.Random(20260904)
    probe = {}
    for layer in LAYERS:
        vec = [rng.gauss(0, 1) for _ in range(HIDDEN)]
        norm = sum(x * x for x in vec) ** 0.5
        probe[layer] = [x / norm for x in vec]
    write_gguf("/opt/hf2q/scripts/grammar_probe/probe.glp.gguf", probe)


if __name__ == "__main__":
    main()

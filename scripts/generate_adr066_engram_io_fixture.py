#!/usr/bin/env python3
"""Materialize a deterministic off-GPU BF16 table for the L3 read benchmark.

Default payload is 100 decimal GB, physically written, not a sparse-hole read.
--bytes permits a small disposable spike; the receipt always records its size.
No model weights, converter, inference process, mmap, or table-sized allocation.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--bytes', type=int, default=100_000_000_000)
args = parser.parse_args()
assert args.bytes >= 512 and args.bytes % 512 == 0
assert args.output.parent.is_dir()
assert not args.output.exists() and not args.output.is_symlink()
receipt_path = Path(str(args.output) + '.fixture.json')
assert not receipt_path.exists()
assert shutil.disk_usage(args.output.parent).free > args.bytes + 8 * 1024**3
name = b'per_layer_token_embd.weight'
header = (b'GGUF' + struct.pack('<IQQ', 3, 1, 0) + struct.pack('<Q', len(name)) + name
          + struct.pack('<IQQIQ', 2, 256, args.bytes // 512, 30, 0))
header += bytes((-len(header)) % 32)
# Exactly 1024 rows / 512 KiB; row identity repeats every 1024 rows.
# Every scalar is a finite, nonzero BF16 value, stored without float conversion.
tile = b''.join(struct.pack('<H', 0x3e00 + (row * 13 + column * 7) % 0x700)
                for row in range(1024) for column in range(256))
started = time.monotonic()
hasher = hashlib.sha256()
with args.output.open('xb', buffering=0) as file:
    if sys.platform == 'darwin':
        import fcntl
        # Darwin <sys/fcntl.h>: F_NOCACHE=48. Failure is fatal, not a fake policy.
        fcntl.fcntl(file.fileno(), 48, 1)
    def write_all(data):
        view = memoryview(data)
        while view:
            count = file.write(view)
            assert count and count > 0
            hasher.update(view[:count])
            view = view[count:]
    write_all(header)
    remaining = args.bytes
    while remaining:
        count = min(remaining, len(tile))
        write_all(memoryview(tile)[:count])
        remaining -= count
    os.fsync(file.fileno())
    info = os.fstat(file.fileno())
assert info.st_size == len(header) + args.bytes
# A sparse logical extent does not establish SSD read cost.
assert info.st_blocks * 512 >= args.bytes, 'fixture is not fully materialized'
receipt = {'schema': 'hf2q.adr066-l3-io-fixture.v1', 'purpose': 'synthetic physical table; not trained-model or graph qualification',
           'payload_bytes': args.bytes, 'rows': args.bytes // 512, 'columns': 256,
           'wire_type': 30, 'payload_start': len(header), 'bytes': info.st_size,
           'allocated_bytes': info.st_blocks * 512, 'streamed_sha256': hasher.hexdigest(),
           'recipe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'value_bits': '0x3e00 + ((row % 1024) * 13 + column * 7) % 0x700',
           'file_identity': {key: getattr(info, key) for key in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')},
           'creation_seconds': time.monotonic() - started}
with receipt_path.open('x') as file:
    json.dump(receipt, file, indent=2)
    file.write('\n')
print(json.dumps(receipt, indent=2), flush=True)

"""ADR-066 C9d/C10: measure reduced weights against the audited Flash-1214 C9a.

Read only. This is storage error, not an inference or quality verdict.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import adr066_lossless_dense as dense
from adr066_iq_publication import STEERING
from adr066_iq_values import measure_packed, packed_pairs
from verify_adr066_iq_peer import PROFILES, build_peer
from verify_adr066_lossless import Files, INVENTORY, MIB, REDUCED, load, publication, require

REFERENCE = INVENTORY.with_name('ADR-066-c9a-1214-lossless-results.json')
BLOCKS = 1 << 16
Q8 = np.dtype([('scale', '<f2'), ('codes', 'i1', 32)])


def reference_blocks(tensor, start, count):
    if tensor.dtype == 'MXFP8':
        raw = tensor.read(start * 33, count * 33)
        rows = np.frombuffer(raw, np.uint8).reshape(count, 33)
        require(not (rows[:, 0] == 255).any(), 'reserved E8M0 exponent')
        scale = np.ldexp(np.float32(1), rows[:, :1].astype(np.int16) - 127)
        return dense._FP8[rows[:, 1:]] * scale
    require(tensor.dtype in ('BF16', 'F32'), 'unexpected reference matrix dtype')
    return dense._read(tensor, start * 32, count * 32).reshape(count, 32)


def measure(name, original, stored, stats):
    n = math.prod(original.shape) // 32
    require(original.shape[-1] % 32 == 0 and stored.nbytes == n * Q8.itemsize, f'{name}: Q8 extent')
    for start in range(0, n, BLOCKS):
        count = min(n - start, BLOCKS)
        x = reference_blocks(original, start, count)
        raw = stored.read(start * Q8.itemsize, count * Q8.itemsize)
        rows = np.frombuffer(raw, Q8)
        scale = rows['scale'].astype(np.float32)
        step = np.max(np.abs(x), axis=1) / np.float32(127)
        require(np.isfinite(scale).all() and np.array_equal(scale, step.astype('<f2')),
                f'{name}: wrong Q8 scale in chunk starting at block {start}')
        error = np.abs(x - rows['codes'] * scale[:, None])
        # Nearest-code rounding uses the unrounded scale. Include the largest
        # possible contribution from storing that scale in binary16 separately.
        bound = 0.5001 * step + 127 * np.abs(step - scale)
        require((error.max(axis=1) <= bound).all(), f'{name}: Q8 error exceeds rounding at block chunk {start}')
        stats['max_abs'] = max(stats['max_abs'], float(error.max()))
        stats['changed'] += int(np.count_nonzero(error))
        stats['squared_error'] += float(np.einsum('ij,ij->', error, error, dtype=np.float64))
        stats['squared_reference'] += float(np.einsum('ij,ij->', x, x, dtype=np.float64))
        stats['values'] += x.size


def compare(original, reduced, *, profile=REDUCED, decoder=None):
    require(original.keys() == reduced.keys(), 'tensor inventories differ')
    roles = {name: role for scope, role, _, _, name in dense._catalog() if scope == 'text'}
    roles['per_layer_token_embd.weight'] = 'engram_table'
    exact, losses = {}, {}
    pairs = [] if profile == REDUCED else list(packed_pairs(original, reduced, profile))
    packed_keys = {key for key, _, _ in pairs}
    unchanged = ('.engram_gate.weight',) if profile == REDUCED else ('.engram_gate.weight', *STEERING)
    for key, src in original.items():
        scope, name = key
        dst = reduced[key]
        require(src.shape == dst.shape, f'{key}: shape mismatch')
        if key in packed_keys:
            continue
        if scope != 'text' or src.dtype == 'MXFP4' or len(src.shape) == 1 or name.endswith(unchanged):
            require((src.dtype, src.nbytes) == (dst.dtype, dst.nbytes), f'{key}: changed storage')
            for pos in range(0, src.nbytes, 8 * MIB):
                length = min(8 * MIB, src.nbytes - pos)
                require(src.read(pos, length) == dst.read(pos, length), f'{key}: changed payload at chunk {pos}')
            group = exact.setdefault(f'{scope}.{src.dtype}', dict(tensors=0, bytes=0))
            group['tensors'] += 1
            group['bytes'] += src.nbytes
        else:
            require(dst.dtype == 'Q8_0' and name in roles, f'{key}: expected reduced Q8 matrix')
            stats = losses.setdefault(roles[name], dict(tensors=0, values=0, changed=0, max_abs=0.,
                                                       squared_error=0., squared_reference=0.))
            measure(name, src, dst, stats)
            stats['tensors'] += 1
    for stats in losses.values():
        stats['rmse'] = math.sqrt(stats['squared_error'] / stats['values'])
        norm = stats['squared_reference']
        stats['relative_l2'] = math.sqrt(stats['squared_error'] / norm) if norm else None
    proof = dict(byte_identical=exact, q8_error=losses)
    if profile != REDUCED:
        require(len(packed_keys) == len(pairs) == 121, 'expected all expert banks and Engram')
        proof['packed_error'] = measure_packed(decoder, pairs)
    return proof


def check_peer(observed, tensors, result, profile=REDUCED):
    generation = result['generation']
    meta = observed['metadata']
    encoding = 'q8_0'
    if profile != REDUCED:
        encoding = PROFILES[profile][2]
        calibration = result['imatrix']
        digest = hashlib.sha256(meta['hf2q.imatrix.bindings'].encode()).hexdigest()
        require(meta['hf2q.imatrix.sha256'] == calibration['sha256']
                and meta['hf2q.imatrix.origin_url'] == calibration['origin_url']
                and digest == calibration['bindings_sha256'], 'peer loaded different calibration')
    projector = next(r for r in result['members'] if r['name'] == 'mmproj.gguf')
    require(observed['layers'] == 40 and observed['embedding_length'] == 5120 and
            meta['general.architecture'] == 'deepseek41' and meta['hf2q.quantization.profile'] == profile and
            meta['deepseek41.engram.encoding'] == encoding and meta['hf2q.pair_generation'] == generation,
            'wrong peer text load')
    require(observed['projector_type'] == 'deepseek41v' and observed['projector_tensors'] == 298 and
            observed['projector_generation'] == generation and meta['hf2q.mmproj_sha256'] == projector['sha256'],
            'wrong peer projector load')
    draft = observed['drafter']
    require(draft['layers'] == 3 and draft['generation'] == generation and
            draft['tensors'] == sum(scope == 'drafter' for scope, _ in tensors), 'wrong peer drafter load')
    types = {name: t.dtype.lower() for (scope, name), t in tensors.items() if scope == 'text'}
    require(types == {n: ty.lower() for n, ty in observed['types'].items()}, 'peer tensor codecs differ')


def audit(lossless, reduced, binary, profile):
    reference = REFERENCE.read_bytes()
    prior = load(reference)
    expected = prior['audit']
    require(expected['inventory_sha256'] == hashlib.sha256(INVENTORY.read_bytes()).hexdigest(),
            'B2 inventory differs from C9a')
    with Files() as files:
        original, baseline = publication(files, lossless.absolute())
        require(baseline == expected['publication'], 'not the audited 1214 C9a generation')
        candidate, result = publication(files, reduced.absolute(), profile=profile)
        require(result['snapshot_sha256'] == prior['conversion']['snapshot_sha256'], 'source snapshot differs')
        proof = compare(original, candidate, profile=profile, decoder=binary.with_name('iq-peer-values'))
        files.unchanged()
        # Use only the generation and ordered members opened by publication().
        # Both generations contain identically named companions.
        paths = {p.name: p for p in files.opened if p.parent.name == result['generation']}
        shards = [paths[r['name']] for r in result['members']
                  if r['name'].endswith('.gguf') and r['name'] not in ('mmproj.gguf', 'dspark.gguf')]
        observed = load(subprocess.check_output([binary, '--reduced', paths['dspark.gguf'],
                                                 paths['mmproj.gguf'], *shards]))
        files.unchanged()
        check_peer(observed, candidate, result, profile)
        if profile != REDUCED:
            observed['metadata'].pop('hf2q.imatrix.bindings')
        observed['text_tensors'] = len(observed.pop('types'))
    schema = 'hf2q.adr066.c9d.v1' if profile == REDUCED else 'hf2q.adr066.c10.v1'
    return dict(schema=schema, revision=expected['revision'],
                reference_sha256=hashlib.sha256(reference).hexdigest(),
                lossless_descriptor_sha256=baseline['descriptor_sha256'], publication=result, proof=proof,
                cpu_load=observed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lossless', type=Path)
    parser.add_argument('reduced', type=Path)
    parser.add_argument('--profile', choices=[REDUCED, *PROFILES], default=REDUCED)
    parser.add_argument('--archive', type=Path, required=True, help='B5 peer source archive')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='adr066-reduced-') as work:
        binary, peer = build_peer(args.archive, Path(work), jobs=4, values=args.profile != REDUCED)
        result = audit(args.lossless, args.reduced, binary, args.profile)
        result['peer'] = peer
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))

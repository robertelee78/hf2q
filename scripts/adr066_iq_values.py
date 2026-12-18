"""Measure every C10 expert and Engram block against audited C9a (storage, not inference)."""
import math
import subprocess

import adr066_lossless_packed as packed
from verify_adr066_iq_peer import PROFILES
from verify_adr066_lossless import load, require


def packed_pairs(original, candidate, profile):
    gate, down, table = PROFILES[profile]
    for key, source_type, shape, _ in packed._groups():
        if key[0] != 'text':
            continue
        name = key[1]
        codec = table if name == 'per_layer_token_embd.weight' else down if '.ffn_down_exps.' in name else gate
        src, dst = original[key], candidate[key]
        require(src.shape == dst.shape == shape and src.dtype == source_type and dst.dtype == codec.upper(),
                f'wrong storage or dimensions for {name}')
        yield key, src, dst


def summarize(lines, pairs):
    metrics = {}
    for i, (line, (key, src, dst)) in enumerate(zip(lines, pairs, strict=True)):
        rec = load(line)
        require(type(rec['index']) is int and rec['index'] == i and type(rec['values']) is int
                and rec['values'] == math.prod(src.shape) and type(rec['changed']) is int
                and 0 <= rec['changed'] <= rec['values'], f'wrong value count or order: {key}')
        for field in ('max_abs', 'squared_error', 'squared_reference'):
            value = rec[field]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f'bad {field}: {key}')
        totals = metrics.setdefault(dst.dtype, dict(tensors=0, values=0, changed=0, max_abs=0.,
                                                   squared_error=0., squared_reference=0.))
        totals['tensors'] += 1
        totals['max_abs'] = max(totals['max_abs'], rec['max_abs'])
        for field in ('values', 'changed', 'squared_error', 'squared_reference'):
            totals[field] += rec[field]
    for stats in metrics.values():
        stats['rmse'] = math.sqrt(stats['squared_error'] / stats['values'])
        norm = stats['squared_reference']
        stats['relative_l2'] = math.sqrt(stats['squared_error'] / norm) if norm else None
    return metrics


def measure_packed(binary, pairs):
    # Inherit only the verified, still-open data files. No path reopen or suffix search.
    payload = []
    descriptors = set()
    for i, (_, src, dst) in enumerate(pairs):
        payload.append(f'{i} {src.fd} {src.start} {src.dtype} {dst.fd} {dst.start} {dst.dtype} {math.prod(src.shape)}\n')
        descriptors.update((src.fd, dst.fd))
    result = subprocess.check_output([binary], input=''.join(payload).encode(), pass_fds=sorted(descriptors))
    return summarize(result.splitlines(), pairs)

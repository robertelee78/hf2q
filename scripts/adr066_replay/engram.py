"""Bind B3's layer-local hash rows to the actual padded, concatenated GGUF table."""
from contextlib import ExitStack
from itertools import accumulate
import struct

import numpy as np

from adr066_replay.extract_candidates import require
from verify_adr066_lossless import Header, gguf, safe_tensors


def check_metadata(path, expected):
    actual = {}
    with path.open('rb') as f:
        header = Header(f)
        require(header.take(8) == b'GGUF\x03\0\0\0' and header.number() == 0, 'expected GGUF metadata shard')
        for _ in range(header.number()):
            key = header.string().removeprefix('deepseek41.')
            if not isinstance(expected.get(key), list):
                value = header.value()
            else:
                require(header.number('I') == 9, key)
                code, count = header.codes[header.number('I')], header.number()
                require(count == len(expected[key]), key)
                value = [header.number(code) for _ in range(count)]
            if key in expected:
                require(key not in actual and value == expected[key], f'{key}: {value} != {expected[key]}')
                actual[key] = value
    require(actual.keys() == expected.keys(), f'missing GGUF metadata: {expected.keys() - actual.keys()}')


def check_table(shards, source, layers):
    # One E8M0 scale followed by the original 32 E4M3 codes for every row,
    # including each layer's unused capacity. Check both halves independently.
    index = source.json('checkpoint/model.safetensors.index.json')['weight_map']
    outputs = {}
    with ExitStack() as stack:
        for shard in shards:
            gguf(stack.enter_context(shard.open('rb')), 'text', outputs)
        table = outputs['text', 'per_layer_token_embd.weight']
        require(table.dtype == 'MXFP8' and table.shape == (512, 32), 'Engram table layout')
        for slot, layer in enumerate(layers):
            name = f'model.layers.{layer}.engram.embed.weight'
            tensors = {}
            with source.file('checkpoint/' + index[name]).open('rb') as f:
                safe_tensors(f, index, tensors)
                blocks = np.frombuffer(table.read(slot * 256 * 33, 256 * 33), dtype=np.uint8).reshape(256, 33)
                require(blocks[:, 0].tobytes() == tensors[name + '_scale_inv'].read(0, 256), name + ' scales')
                require(blocks[:, 1:].tobytes() == tensors[name].read(0, 256 * 32), name + ' codes')


def verify(shards, source, tokens, token_map, *, image_prefix=0):
    # Pinned engram.py: the first eight unused primes starting at 17. The
    # oracle's second table starts at local row zero, not at sum(primes[:4]).
    layers = [1, 5]
    primes = [17, 19, 23, 29, 31, 37, 41, 43]
    offsets, multipliers = [], []
    bound = ((2**63 - 1) // len(set(token_map))) // 2
    # A leading DEAD span pads both the current position and any lookback
    # through it. There is no earlier live text to cross in this fixture.
    history = [token_map[2]] * (2 + image_prefix) + [token_map[t] for t in tokens[image_prefix:]]
    local = [[] for _ in tokens]
    for slot, layer in enumerate(layers):
        rng = np.random.default_rng(10007 * layer)
        weights = (rng.integers(0, bound, 3, dtype=np.int64) * 2 + 1).tolist()
        multipliers.extend(weights)
        sizes = primes[slot * 4:slot * 4 + 4]
        starts = list(accumulate(sizes[:-1], initial=0))
        offsets.extend(slot * 256 + offset for offset in starts)
        for pos, row in enumerate(local):
            pair = history[pos + 2] * weights[0] ^ history[pos + 1] * weights[1]
            triple = pair ^ history[pos] * weights[2]
            for value, size, offset in zip((pair, pair, triple, triple), sizes, starts):
                row.append(offset + value % size)
    for pos, row in enumerate(local):
        key = f'position.{pos:05d}.module.engram_hash.call.0000.outputs'
        require(source.tensor('oracle.safetensors', key, 'I64', [1, 1, 2, 4]) == struct.pack('<8q', *row), key)
    metadata = {'ple.layers': layers, 'ple.ngram_size': 3, 'ple.heads_per_ngram': 2,
                'ple.head_offsets': offsets, 'ple.head_vocab_sizes': primes, 'ple.layer_multipliers': multipliers,
                'engram.token_map': token_map, 'engram.pad_token_id': 2, 'engram.table_rows_per_layer': [256, 256],
                'embedding_length_per_layer_input': 32}
    check_metadata(shards[0], metadata)
    check_table(shards, source, layers)
    return {'metadata': metadata, 'oracle_local_rows': local, 'mxfp8_rows_byte_identical': 512}

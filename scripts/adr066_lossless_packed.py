"""C9a: compare official V4.1-Flash packed weights to the actual GGUF blocks."""

import hashlib
import math

import numpy as np


# Pinned text_config, not counts inferred from the candidate output.
_STACKS = (('text', 'layers', 40, 384), ('drafter', 'mtp', 3, 128))
_PROJECTIONS = (('w1', 'gate', 2304, 5120), ('w2', 'down', 5120, 2304),
                ('w3', 'up', 2304, 5120))
_TABLES = ((1, 384006168), (14, 384016682))
_TABLE_WIDTH = 256
_CHUNK_BLOCKS = 1 << 19  # at most 16 MiB of original codes per read


def _prove_decode(dtype):
    """Exhaust both decoders' finite domains once, then compare their inputs everywhere.

    All products are exact dyadics in binary64, even at E8M0 0 and 254.
    Table order is unsigned code (excluding E4M3FN NaNs), then scale 0..254.
    """
    fp4 = dtype == 'MXFP4'
    sign, fraction_bits, bias = (8, 1, 1) if fp4 else (128, 3, 7)
    codes = np.arange(2 * sign, dtype=np.int32)
    if not fp4:
        codes = codes[(codes & 127) != 127]
    scales = np.arange(255, dtype=np.int32)

    # HF E2M1FN / E4M3FN: integer significand with an implicit bit for normals.
    exponent = (codes & (sign - 1)) >> fraction_bits
    unit = 1 << fraction_bits
    significand = (codes & (unit - 1)) + (exponent != 0) * unit
    signed = np.where(codes & sign, -1.0, 1.0) * significand
    power = np.maximum(exponent, 1) - bias - fraction_bits
    source = np.ldexp(signed[:, None], power[:, None] + scales - 127)

    # GGUF: the MXFP4 doubled-magnitude lookup, or lift fork MXFP8 normal
    # fields into IEEE binary32 and decode its subnormals in units of 2^-9.
    if fp4:
        lookup = np.array([0, 1, 2, 3, 4, 6, 8, 12, -0.0, -1, -2, -3, -4, -6, -8, -12]) / 2
    else:
        magnitude = codes & 127
        bits = (magnitude << 20) + ((127 - 7) << 23)
        lookup = np.where(magnitude < 8, magnitude / 512, bits.view(np.float32))
        lookup[codes >= 128] *= -1
    # Put the E8M0 exponent directly into binary64 (including 2^-127).
    factors = ((scales.astype(np.uint64) + (1023 - 127)) << 52).view(np.float64)
    stored = lookup[:, None] * factors
    if not np.array_equal(source.view(np.uint64), stored.view(np.uint64)):
        raise ValueError(f'{dtype}: decoded code/scale table mismatch')
    return {
        'finite_codes': int(codes.size), 'valid_scales': int(scales.size),
        'code_scale_pairs': int(source.size),
        'decoded_f64le_sha256': hashlib.sha256(source.astype('<f8', copy=False)).hexdigest(),
    }


def _groups():
    """Each output and its source matrices in logical row order."""
    for scope, root, layers, experts in _STACKS:
        for layer in range(layers):
            for role, name, rows, width in _PROJECTIONS:
                key = scope, f'blk.{layer}.ffn_{name}_exps.weight'
                matrices = ((f'{root}.{layer}.ffn.experts.{i}.{role}', rows) for i in range(experts))
                yield key, 'MXFP4', (experts, rows, width), matrices
    tables = ((f'layers.{layer}.engram.embed', rows) for layer, rows in _TABLES)
    shape = sum(rows for _, rows in _TABLES), _TABLE_WIDTH
    yield ('text', 'per_layer_token_embd.weight'), 'MXFP8', shape, tables


def _require(tensors, key, dtype, shape, nbytes):
    tensor = tensors.get(key)
    if tensor is None:
        raise ValueError(f'missing packed tensor {key}')
    actual = tensor.dtype, tensor.shape, tensor.nbytes
    if actual != (dtype, shape, nbytes):
        raise ValueError(f'{key}: expected {dtype} {shape} {nbytes} bytes, got {actual}')


def _read(tensor, offset, size, name):
    data = tensor.read(offset, size)
    if len(data) != size:
        raise ValueError(f'{name}: short read at byte {offset}: expected {size}, got {len(data)}')
    return data


def _same_codes(original, packed):
    if original.shape[1] == 32:
        return np.array_equal(original.view(np.uint64), packed.view(np.uint64))

    # HF byte j holds lanes 2j,2j+1. GGUF byte j holds lanes j,j+16.
    # Process eight HF bytes at a time; the masks keep every shift byte-local.
    first, second = original.view(np.uint64).T
    low = np.uint64(0x0F0F0F0F0F0F0F0F)
    even = (first & low) | ((second & low) << 4)
    odd = ((first >> 4) & low) | (second & ~low)
    return (np.array_equal(even.view(np.uint8).reshape(-1, 8), packed[:, ::2]) and
            np.array_equal(odd.view(np.uint8).reshape(-1, 8), packed[:, 1::2]))


def _compare_chunk(weight, scale, output, name, start, count, output_start):
    size = 16 if output.dtype == 'MXFP4' else 32
    scales = _read(scale, start, count, name + '.scale')
    if 255 in scales:
        raise ValueError(f'{name}: reserved E8M0 scale in chunk at block {start}')
    codes = _read(weight, start * size, count * size, name + '.weight')
    if size == 32 and (127 in codes or 255 in codes):
        raise ValueError(f'{name}: E4M3FN NaN in chunk at block {start}')
    data = _read(output, (output_start + start) * (size + 1), count * (size + 1), f'{name} GGUF')
    blocks = np.frombuffer(data, dtype=np.uint8).reshape(count, size + 1)
    if not np.array_equal(np.frombuffer(scales, dtype=np.uint8), blocks[:, 0]):
        raise ValueError(f'{name}: E8M0 scale mismatch in chunk at block {start}')
    if not _same_codes(np.frombuffer(codes, dtype=np.uint8).reshape(count, size), blocks[:, 1:]):
        raise ValueError(f'{name}: {output.dtype} code mismatch in chunk at block {start}')


def verify(source, outputs) -> tuple[set[str], set[tuple[str, str]], dict]:
    """Verify every 32-lane group; no sampling or floating-point tolerance."""
    consumed = set()
    checked = set()
    classes = {}
    regions = []
    # Preflight all names, shapes, extents and concatenations before large reads.
    for key, dtype, shape, matrices in _groups():
        fp4 = dtype == 'MXFP4'
        width = shape[-1]
        stride = 17 if fp4 else 33
        nblocks = math.prod(shape) // 32
        _require(outputs, key, dtype, shape, nblocks * stride)
        checked.add(key)
        counts = classes.setdefault(f'{key[0]}_{dtype}', {
            'source_tensors': 0, 'output_tensors': 0, 'source_bytes': 0, 'output_bytes': 0,
            'scales_checked': 0, 'codes_checked': 0, 'decoded_values_checked': 0,
        })
        counts['output_tensors'] += 1
        counts['output_bytes'] += outputs[key].nbytes
        offset = 0
        for base, rows in matrices:
            weight, scale = base + '.weight', base + '.scale'
            blocks = rows * (width // 32)
            _require(source, weight, 'I8' if fp4 else 'F8_E4M3',
                     (rows, width // 2 if fp4 else width), blocks * (stride - 1))
            _require(source, scale, 'F8_E8M0', (rows, width // 32), blocks)
            consumed.update((weight, scale))
            regions.append((base, source[weight], source[scale], outputs[key], offset))
            counts['source_tensors'] += 2
            counts['source_bytes'] += source[weight].nbytes + source[scale].nbytes
            offset += blocks
        if offset != nblocks:
            raise ValueError(f'{key}: sources cover {offset} blocks, expected {nblocks}')
        counts['scales_checked'] += offset
        counts['codes_checked'] += offset * 32
        counts['decoded_values_checked'] += offset * 32

    for name in source:
        if ('.ffn.experts.' in name or '.engram.embed.' in name) and name not in consumed:
            raise ValueError(f'unexpected packed source {name}')
    for key, tensor in outputs.items():
        if tensor.dtype in ('MXFP4', 'MXFP8') and key not in checked:
            raise ValueError(f'unexpected packed output {key}')

    proofs = {dtype: _prove_decode(dtype) for dtype in ('MXFP4', 'MXFP8')}
    for base, weight, scale, output, offset in regions:
        for start in range(0, scale.nbytes, _CHUNK_BLOCKS):
            count = min(_CHUNK_BLOCKS, scale.nbytes - start)
            _compare_chunk(weight, scale, output, base, start, count, offset)

    return consumed, checked, {
        'method': 'exact logical codes and E8M0 scales plus exhaustive decoded pair equivalence',
        'codebooks': proofs, 'classes': classes,
        'source_tensors': len(consumed), 'output_tensors': len(checked),
        'source_bytes': sum(c['source_bytes'] for c in classes.values()),
        'output_bytes': sum(c['output_bytes'] for c in classes.values()),
        'decoded_values_checked': sum(c['decoded_values_checked'] for c in classes.values()),
    }

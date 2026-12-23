"""Bitwise CPU proof. Stage at most one H expert or one dense chunk per worker."""
from hashlib import sha256
import math

import numpy as np

from adr070_oracle.quant import E2, E4
from verify_adr066_lossless import require

DENSE_BYTES = 4 << 20
# H: the independent B2 magnitude tables. GGUF: construct E4M3FN normal
# exponents directly in binary32, subnormals in units of 2^-9.
SOURCE_E2 = np.concatenate((E2, -E2))
SOURCE_E4 = np.concatenate((E4, [np.nan], -E4, [np.nan])).astype('f')
SOURCE_UE8 = np.ldexp(np.float32(1), np.arange(-127, 128, dtype='i'))
WIRE_E2 = np.array([0, 1, 2, 3, 4, 6, 8, 12, -0., -1, -2, -3, -4, -6, -8, -12], 'f') / 2
_mag = np.arange(128, dtype='I')
_wire = ((_mag << 20) + (120 << 23)).view('f')
_wire[:8] = _mag[:8] / 512
_wire[127] = np.nan
WIRE_E4 = np.concatenate((_wire, -_wire))
WIRE_UE8 = (np.arange(255, dtype='I') << 23).view('f')
WIRE_UE8[0] = 2.0 ** -127


def compare_rows(label, source, wire, rows, split):
    # Compare in H order without copying whole planes back into interleaved rows.
    if split:
        left = source.reshape(rows // 2, 2, -1)
        right = wire.reshape(2, rows // 2, -1).swapaxes(0, 1)
    else:
        left, right = source.reshape(rows, -1), wire.reshape(rows, -1)
    if not np.array_equal(left, right):
        i = int(np.argmax(left != right))
        row, col = divmod(i, left.shape[-1])
        raise ValueError(f'{label}: source row {row} column {col}: {left.flat[i]:#x} != {right.flat[i]:#x}')


def compare_expert(packed, scales, wire, rows, split, source_ratio=None, wire_ratio=None):
    """Input byte views are one expert, in each file's physical order."""
    nv = source_ratio is not None
    if nv:
        # Low-even/high-odd H bytes; GGUF puts lanes 0..7 in the low half
        # and 8..15 in the high half, with four scale bytes per superblock.
        src = np.empty((packed.size, 2), 'u1')
        src[:, 0], src[:, 1] = packed & 15, packed >> 4
        blocks = wire.reshape(-1, 36)
        factors = blocks[:, :4].reshape(-1)
        pairs = blocks[:, 4:].reshape(-1, 4, 8)
        dst = np.empty((*pairs.shape[:-1], 16), 'u1')
        dst[..., :8], dst[..., 8:] = pairs & 15, pairs >> 4
        require(scales.max() < 127 and factors.max() < 127, 'invalid NVFP4 E4M3 scale')
    else:
        blocks = wire.reshape(-1, 33)
        src, dst, factors = packed, blocks[:, 1:], blocks[:, 0]
        require(scales.max() < 255 and factors.max() < 255, 'invalid MXFP8 UE8M0 scale')
        require((src & 127).max() < 127 and (dst & 127).max() < 127, 'invalid MXFP8 E4M3 code')
    compare_rows('block scale', scales, factors, rows, split)
    compare_rows('code', src, dst, rows, split)
    with np.errstate(over='raise', invalid='raise'):
        if nv:
            left = SOURCE_E2[src].reshape(-1, 16)
            left *= E4[scales, None]
            left *= source_ratio
            right = WIRE_E2[dst].reshape(-1, 16)
            right *= WIRE_E4[factors, None]
            right *= wire_ratio
        else:
            left = SOURCE_E4[src].reshape(-1, 32)
            left *= SOURCE_UE8[scales, None]
            right = WIRE_E4[dst]
            right *= WIRE_UE8[factors, None]
    compare_rows('decoded F32 bits', left.view('I'), right.view('I'), rows, split)
    return left


def read_floats(tensor):
    return np.frombuffer(tensor.read(0, tensor.nbytes), '<f4')


def ratios(amax, divisor, output):
    a, d, stored = map(read_floats, (amax, divisor, output))
    require(np.isfinite(a).all() and (a >= 0).all() and np.isfinite(d[0]) and d[0] > 0,
            'invalid amax or denominator')
    with np.errstate(over='raise', invalid='raise'):
        expected = a / d[0]
    compare_rows('amax / denominator F32 bits', expected.view('I'), stored.view('I'), len(a), False)
    return expected, stored


class Stats:
    def __init__(self):
        self.negative_zero = 0
        self.low, self.high = math.inf, -math.inf

    def observe(self, values):
        lo, hi = float(values.min()), float(values.max())
        require(math.isfinite(lo) and math.isfinite(hi), 'nonfinite decoded value')
        self.low, self.high = min(lo, self.low), max(hi, self.high)
        self.negative_zero += int(np.count_nonzero(values.view('I') == 0x80000000))


def compare_tensor(key, names, source, outputs):
    member, name = key
    out = outputs[key]
    digest, stats = sha256(), Stats()
    row = dict(member=member, name=name, sources=names, absolute_offset=out.start, bytes=out.nbytes,
               dtype=out.dtype, shape=out.shape, values=math.prod(out.shape))
    if out.dtype in ('NVFP4', 'MXFP8'):
        code, scale = (source[k] for k in names)
        code_hash, scale_hash = sha256(), sha256()
        count, rows, _ = out.shape
        split = '.w13_' in names[0]
        if out.dtype == 'NVFP4':
            expected, stored = ratios(source[names[0] + '_amax'], source[names[0] + '_outer_scale_denominator'],
                                      outputs[member, name.removesuffix('weight') + 'scale'])

        def chunk(tensor, index, h):
            size = tensor.nbytes // count
            data = tensor.read(index * size, size)
            h.update(data)
            return np.frombuffer(data, 'u1')

        for i in range(count):
            factors = (expected[i], stored[i]) if out.dtype == 'NVFP4' else ()
            try:
                stats.observe(compare_expert(chunk(code, i, code_hash), chunk(scale, i, scale_hash),
                                             chunk(out, i, digest), rows, split, *factors))
            except (ValueError, FloatingPointError) as exc:
                raise ValueError(f'expert {i}: {exc}') from exc
        row.update(code_sha256=code_hash.hexdigest(), block_scale_sha256=scale_hash.hexdigest(),
                   block_scales=scale.nbytes, row_order='gate_then_up' if split else 'unchanged')
    elif len(names) == 2:
        expected, stored = ratios(source[names[0]], source[names[1]], out)
        digest.update(stored)
        stats.observe(expected)
        row['denominator'] = float(read_floats(source[names[1]])[0])
    else:
        src = source[names[0]]
        for offset in range(0, out.nbytes, DENSE_BYTES):
            size = min(DENSE_BYTES, out.nbytes - offset)
            original, stored = src.read(offset, size), out.read(offset, size)
            if original != stored:
                lane = int(np.argmax(np.frombuffer(original, 'u1') != np.frombuffer(stored, 'u1')))
                raise ValueError(f'byte {offset + lane}: {original[lane]:#x} != {stored[lane]:#x}')
            digest.update(stored)
            if out.dtype == 'BF16':
                words = np.frombuffer(original, '<u2').astype('<u4')
                words <<= 16
                stats.observe(words.view('<f4'))
            else:
                stats.observe(np.frombuffer(original, '<f4'))
    row.update(sha256=digest.hexdigest(), minimum=stats.low, maximum=stats.high, negative_zero=stats.negative_zero)
    return row

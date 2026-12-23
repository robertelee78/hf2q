"""Independent CPU decode (P) and activation candidate (A); no training parity claim."""
import numpy as np

F = np.float32
MAX = np.finfo(F).max
E2 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=F)
_c = np.arange(127)
E4 = np.ldexp(np.where(_c < 8, _c, 8 + _c % 8).astype(F), np.maximum(1, _c // 8) - 10)


def nearest(x, table):
    """Saturated nearest even, including underflow to signed zero."""
    mid = (table[:-1] + table[1:]) * F(.5)
    i = np.searchsorted(mid, abs(x)).astype(np.uint8)
    tie = abs(x) == mid[np.minimum(i, len(mid) - 1)]
    i += tie & (i % 2 == 1) & (i < len(mid))
    return i | (np.signbit(x).astype(np.uint8) * (8 if table is E2 else 128))


def signed(code, table):
    sign = 8 if table is E2 else 128
    return np.where(code & sign, F(-1), F(1)) * table[code & (sign - 1)]


def check_rows(packed, scales, nv):
    if packed.dtype != np.uint8 or scales.dtype != np.uint8 or not scales.size or (
            packed.shape != (*scales.shape[:-1], scales.shape[-1] * (8 if nv else 32))):
        raise ValueError('invalid packed row / scale extent')
    if nv and (scales >= 127).any():
        raise ValueError('invalid E4M3 block scale')
    if not nv and ((scales == 255).any() or ((packed & 127) == 127).any()):
        raise ValueError('invalid UE8M0 or E4M3 value')


def decode(packed, scales, *, amax=None, denominator=None):
    """One expert, any whole rows. Components are raw uint8, not FP16 intermediates."""
    nv = amax is not None
    check_rows(packed, scales, nv)
    with np.errstate(over='raise', invalid='raise'):
        if nv:
            a, d = F(amax), F(denominator)
            if not (np.isfinite(a) and np.isfinite(d) and a >= 0 and d > 0):
                raise ValueError('invalid NVFP4 outer companion')
            codes = np.empty((*scales.shape, 16), np.uint8)
            pairs = packed.reshape(*scales.shape, 8)
            codes[..., ::2], codes[..., 1::2] = pairs & 15, pairs >> 4
            x = signed(codes, E2)
            x *= E4[scales][..., None]
            x *= a / d
        else:
            if denominator is not None:
                raise ValueError('unexpected outer companion')
            x = signed(packed, E4).reshape(*scales.shape, 32)
            x *= np.ldexp(F(1), scales.astype(np.int32) - 127)[..., None]
    return x.reshape(*scales.shape[:-1], -1)


def wire40(packed, scales):
    check_rows(packed, scales, True)
    if scales.shape[-1] % 4:
        raise ValueError('partial superblock')
    out = np.empty((*scales.shape[:-1], scales.shape[-1] // 4, 36), np.uint8)
    out[..., :4] = scales.reshape(*out.shape[:-1], 4)
    # Keep the superblock axis: the four scale bytes between payloads make
    # flattening across blocks a copy, leaving the output codes unwritten.
    raw = packed.reshape(*out.shape[:-1], 4, 8)
    qs = out[..., 4:].reshape(*out.shape[:-1], 4, 8)
    qs[..., ::2] = (raw[..., :4] & 15) | (raw[..., 4:] << 4)
    qs[..., 1::2] = (raw[..., :4] >> 4) | (raw[..., 4:] & 240)
    return out


def pair_sum(x):
    while x.shape[-1] > 1:
        x = x[..., ::2] + x[..., 1::2]
    return x[..., 0]


def activation(rows, nv):
    """A's F32 operations in source order. Inputs have already crossed the BF16 producer."""
    size = 16 if nv else 32
    if rows.dtype != F or not rows.size or rows.shape[-1] % size or not np.isfinite(rows).all():
        raise ValueError('invalid activation row')
    x = rows.reshape(*rows.shape[:-1], -1, size)
    peak = abs(x).max(axis=-1)
    if not nv:
        raw = peak * F(1 / 448)
        exponent = (raw.view(np.uint32) + 0x007fffff) >> 23
        scales = np.where(raw <= F(2**-127), 0, np.minimum(254, exponent)).astype(np.uint8)
        scale = np.ldexp(F(1), scales.astype(np.int32) - 127)[..., None]
        codes = nearest(x * (F(1) / scale), E4)
        result = dict(scales=scales, codes=codes, values=signed(codes, E4) * scale)
    else:
        amax = peak.max(axis=-1, keepdims=True)
        # A clamps a reciprocal of zero or a subnormal to the largest finite F32.
        with np.errstate(divide='ignore', over='ignore'):
            encoder = np.minimum(F(1536) / amax, MAX)
        decoder = F(1) / encoder
        outer = amax * F(1 / 1536)
        result = dict(amax=amax, encoder=encoder, decoder=decoder, outer=outer)

        def trial(k):
            code = nearest(np.minimum(peak * (encoder * F(1 / k)), F(448)), E4)
            scale = E4[code]
            with np.errstate(divide='ignore', over='ignore'):
                inverse = np.minimum(F(1) / (scale * decoder), MAX)
            rounded = nearest(x * inverse[..., None], E2)
            packed = rounded[..., ::2] | (rounded[..., 1::2] << 4)
            values = signed(rounded, E2) * scale[..., None] * outer[..., None]
            result[f'inverse{k}'] = inverse
            result[f'error{k}'] = pair_sum(abs(values - x))
            return code, packed, values

        six, four = trial(6), trial(4)
        select = result['error4'] < result['error6']
        result.update(choose4=select, scales=np.where(select, four[0], six[0]),
                      codes=np.where(select[..., None], four[1], six[1]),
                      values=np.where(select[..., None], four[2], six[2]))
    for name in ('values', 'codes'):
        result[name] = result[name].reshape(*rows.shape[:-1], -1)
    if not np.isfinite(result['values']).all():
        raise ValueError('nonfinite activation reconstruction')
    return result

"""Pinned ggml scalar codecs only, compiled in a private scratch directory."""
import ctypes
from pathlib import Path
import subprocess
import tempfile

import torch

from .controls import exact
from .reference import require

# P ggml-quants.c needs only these layouts, macros and IEEE half conversions.
HEADER = b'''
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#define QK_K 256
#define QK8_0 32
#define GGML_RESTRICT restrict
#define MAX(a,b) ((a)>(b)?(a):(b))
#define MIN(a,b) ((a)<(b)?(a):(b))
#define GGML_FP32_TO_FP16(x) ((_Float16)(x))
#define GGML_FP16_TO_FP32(x) ((float)(x))
typedef struct { _Float16 d; int8_t qs[32]; } block_q8_0;
typedef struct { _Float16 d, dmin; uint8_t scales[12], qs[128]; } block_q4_K;
_Static_assert(sizeof(block_q8_0)==34 && sizeof(block_q4_K)==144, "wrong ABI");
'''


def capture(source, out):
    lines = source.splitlines(keepends=True)
    program = HEADER + b''.join(b''.join(lines[start-1:end]) for start, end in
                                ((273, 296), (556, 570), (630, 635), (808, 896), (1467, 1561)))
    # Include signed ties, constant blocks, wide BF16 range and subnormal controls.
    x = torch.arange(-128, 128, dtype=torch.float32) / 16
    x[:32] = 0
    x[32:64] = -2
    x[64:96] = torch.arange(-16, 16) + 0.5
    x[64] = 127
    out['codec.input'] = x
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / 'scalar.so'
        subprocess.run(['clang', '-std=c11', '-ffp-contract=off', '-shared', '-fPIC', '-x', 'c', '-',
                        '-o', str(lib), '-lm'], input=program, check=True)
        scalar = ctypes.CDLL(str(lib))
        for label, size in (('q4_K', 144), ('q8_0', 272)):
            encoded = torch.empty(size, dtype=torch.uint8)
            decoded = torch.empty_like(x)
            for func, src, dst in ((f'quantize_row_{label}_ref', x, encoded),
                                   (f'dequantize_row_{label}', encoded, decoded)):
                run = getattr(scalar, func)
                run.argtypes, run.restype = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64), None
                run(src.data_ptr(), dst.data_ptr(), x.numel())
            out[f'codec.{label}.bytes'] = encoded
            out[f'codec.{label}.decoded'] = decoded
            check_codec(label, x, encoded, decoded)
    f = torch.tensor([1., -0., 2**-130, 1e20, -1e20, 1 + 2**-8, 1 + 3*2**-8, -1 - 3*2**-8])
    bits = f.view(torch.int32).long() & 0xffffffff
    rne = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).short()
    exact(f.bfloat16().view(torch.int16), rne, 'BF16 nearest-even bits')
    out.update({'codec.f32': f, 'codec.bf16_bits': rne})


def check_codec(label, x, encoded, decoded):
    if label == 'q8_0':
        rows = x.view(-1, 32)
        d = rows.abs().amax(1, keepdim=True) / 127
        scaled = rows * torch.where(d == 0, 0., d.reciprocal())
        q = (scaled.sign() * (scaled.abs() + 0.5).floor()).to(torch.int8)
        expected = torch.cat([d.half().view(torch.uint8), q.view(torch.uint8)], 1)
        exact(encoded, expected.flatten(), 'Q8_0 scale and signed round-away codes')
        rebuilt = q * d.half().float()
    else:
        # Unpack each 6-bit scale/min and each nibble independently of P's decoder.
        d, m = encoded[:4].view(torch.float16).float()
        packed = encoded[4:16].long()
        lo = packed[:8] & 63
        hi = torch.cat([packed[8:] & 15, packed[8:] >> 4]) | ((packed[:8] >> 6) << 4)
        scale, minimum = torch.cat([lo[:4], hi[:4]]) * d, torch.cat([lo[4:], hi[4:]]) * m
        codes = encoded[16:].view(4, 32)
        codes = torch.stack((codes & 15, codes >> 4), 1).view(8, 32)
        used = scale != 0
        decision = ((x.view(8, 32)[used] + minimum[used, None]) / scale[used, None]).round().clamp(0, 15)
        exact(codes[used], decision.byte(), 'Q4_K rounded nibbles')
        require(not codes[~used].any(), 'nonzero constant-block codes')
        rebuilt = codes * scale[:, None] - minimum[:, None]
    exact(decoded, rebuilt.flatten(), label + ' independent decode')

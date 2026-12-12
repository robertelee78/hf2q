"""Small offline C9a comparisons with independently assembled HF and GGUF bytes."""
import hashlib
import math
import struct
import unittest
from unittest.mock import patch

import adr066_lossless_packed as verifier


class Tensor:
    def __init__(self, dtype, shape, data):
        self.dtype = dtype
        self.shape = shape
        self.data = data
        self.nbytes = len(data)

    def read(self, offset, size):
        return bytes(self.data[offset:offset + size])


GATE = ('text', 'blk.0.ffn_gate_exps.weight')
DOWN = ('drafter', 'blk.0.ffn_down_exps.weight')
TABLE = ('text', 'per_layer_token_embd.weight')


class PackedTests(unittest.TestCase):
    def setUp(self):
        # Four blocks per expert; the 3+1 split cuts a row. The two tables
        # cover both a partial final chunk and an exact multiple of three.
        geometry = patch.multiple(
            verifier, _CHUNK_BLOCKS=3, _TABLE_WIDTH=64, _TABLES=((1, 2), (14, 3)),
            _STACKS=(('text', 'layers', 1, 2), ('drafter', 'mtp', 1, 1)),
            _PROJECTIONS=(('w1', 'gate', 2, 64), ('w2', 'down', 4, 32), ('w3', 'up', 2, 64)),
        )
        geometry.start()
        self.addCleanup(geometry.stop)
        self.source = {}
        self.outputs = {}
        for scope, prefix, experts in [('text', 'layers', 2), ('drafter', 'mtp', 1)]:
            for number, role in enumerate(('gate', 'down', 'up')):
                rows, width = (4, 32) if role == 'down' else (2, 64)
                wire = bytearray()
                for expert in range(experts):
                    base = f'{prefix}.0.ffn.experts.{expert}.w{number + 1}'
                    codes = bytearray()
                    scales = bytearray([0, 254, 127, 1])
                    for block, scale in enumerate(scales):
                        seed = 8 + expert + number * 3 + block + (scope == 'drafter') * 7
                        lanes = [(seed + i + 3 * (i // 16)) % 16 for i in range(32)]
                        codes.extend(a + 16 * b for a, b in zip(lanes[::2], lanes[1::2]))
                        wire.append(scale)
                        wire.extend(a + 16 * b for a, b in zip(lanes[:16], lanes[16:]))
                    self.source[base + '.weight'] = Tensor('I8', (rows, width // 2), codes)
                    self.source[base + '.scale'] = Tensor('F8_E8M0', (rows, width // 32), scales)
                key = (scope, f'blk.0.ffn_{role}_exps.weight')
                self.outputs[key] = Tensor('MXFP4', (experts, rows, width), wire)

        wire = bytearray()
        for layer, rows in [(1, 2), (14, 3)]:
            base = f'layers.{layer}.engram.embed'
            scales = bytearray([0, 254, 2, 127, 128, 245][:rows * 2])
            codes = bytearray()
            for block, scale in enumerate(scales):
                lanes = [(layer + block * 32 + i) % 254 for i in range(32)]
                body = bytes(x if x < 127 else x + 1 for x in lanes)
                codes.extend(body)
                wire.append(scale)
                wire.extend(body)
            self.source[base + '.weight'] = Tensor('F8_E4M3', (rows, 64), codes)
            self.source[base + '.scale'] = Tensor('F8_E8M0', (rows, 2), scales)
        self.outputs[TABLE] = Tensor('MXFP8', (5, 64), wire)

    def reject(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            verifier.verify(self.source, self.outputs)

    def test_all_regions_and_decoded_values(self):
        used, checked, report = verifier.verify(self.source, self.outputs)
        self.assertEqual(used, set(self.source))
        self.assertEqual(checked, set(self.outputs))
        self.assertEqual(report['source_bytes'], 36 * 17 + 10 * 33)
        self.assertEqual(report['output_bytes'], report['source_bytes'])
        self.assertEqual(report['decoded_values_checked'], 46 * 32)
        for kind, blocks in [('text_MXFP4', 24), ('drafter_MXFP4', 12), ('text_MXFP8', 10)]:
            self.assertEqual(report['classes'][kind]['scales_checked'], blocks)
            self.assertEqual(report['classes'][kind]['codes_checked'], blocks * 32)

        # Scalar oracle for the receipt, including both zero signs, subnormals
        # and extreme products that cannot be represented in binary32.
        fp4 = [0., .5, 1., 1.5, 2., 3., 4., 6.]
        fp8 = [i / 512 for i in range(8)]
        fp8.extend((1 + (i % 8) / 8) * 2 ** (i // 8 - 7) for i in range(8, 127))
        for dtype, magnitudes in [('MXFP4', fp4), ('MXFP8', fp8)]:
            digest = hashlib.sha256()
            for sign in (1, -1):
                for value in magnitudes:
                    row = (math.ldexp(sign * value, power) for power in range(-127, 128))
                    digest.update(struct.pack('<255d', *row))
            self.assertEqual(report['codebooks'][dtype]['decoded_f64le_sha256'], digest.hexdigest())

    def test_nibble_order_and_negative_zero(self):
        wire = self.outputs[GATE].data
        first = wire[1]
        wire[1] = (first >> 4) | ((first & 15) << 4)
        self.reject('MXFP4 code mismatch')
        wire[1] = first & 0xf0  # replace lane zero's E2M1 -0 with +0
        self.reject('MXFP4 code mismatch')

    def test_expert_order(self):
        tensor = self.outputs[GATE]
        edge = 4 * 17
        tensor.data = tensor.data[edge:] + tensor.data[:edge]
        self.reject('MXFP4 code mismatch')

    def test_table_order(self):
        tensor = self.outputs[TABLE]
        edge = 4 * 33
        tensor.data = tensor.data[edge:] + tensor.data[:edge]
        self.reject('MXFP8 code mismatch')

    def test_corruption_at_chunk_and_concatenation_edges(self):
        for key, offset, kind in [(DOWN, 3 * 17, 'scale'), (DOWN, -1, 'code'),
                                  (GATE, 4 * 17 + 1, 'code'), (TABLE, 4 * 33, 'scale'),
                                  (TABLE, 7 * 33 + 1, 'code'), (TABLE, -1, 'code')]:
            with self.subTest(key=key, offset=offset):
                data = self.outputs[key].data
                data[offset] ^= 0x80
                self.reject(f'{kind} mismatch')
                data[offset] ^= 0x80

    def test_reserved_scales_fail_even_when_identical(self):
        for name, key in [('mtp.0.ffn.experts.0.w2.scale', DOWN), ('layers.1.engram.embed.scale', TABLE)]:
            with self.subTest(name=name):
                self.source[name].data[0] = self.outputs[key].data[0] = 255
                self.reject('reserved E8M0')
                self.source[name].data[0] = self.outputs[key].data[0] = 0

    def test_both_engram_nan_signs_fail_even_when_identical(self):
        for code in (127, 255):
            with self.subTest(code=code):
                self.source['layers.14.engram.embed.weight'].data[-1] = self.outputs[TABLE].data[-1] = code
                self.reject('E4M3FN NaN')

    def test_truncated_reads_despite_valid_headers(self):
        for tensor in (self.source['layers.14.engram.embed.scale'],
                       self.source['mtp.0.ffn.experts.0.w2.weight'], self.outputs[GATE]):
            with self.subTest(dtype=tensor.dtype), patch.object(tensor, 'data', tensor.data[:-1]):
                self.reject('short read')

    def test_same_size_wrong_geometry_or_type(self):
        with patch.object(self.outputs[DOWN], 'shape', (1, 2, 64)):
            self.reject('expected MXFP4')
        with patch.object(self.source['layers.14.engram.embed.scale'], 'shape', (2, 3)):
            self.reject('expected F8_E8M0')
        with patch.object(self.outputs[TABLE], 'dtype', 'F8_E4M3'):
            self.reject('expected MXFP8')

    def test_incomplete_or_extra_coverage(self):
        with patch.dict(self.source):
            del self.source['mtp.0.ffn.experts.0.w3.scale']
            self.reject('missing packed tensor')
        with patch.dict(self.outputs):
            del self.outputs[GATE]
            self.reject('missing packed tensor')
        with patch.dict(self.outputs, {('projector', 'extra'): self.outputs[GATE]}):
            self.reject('unexpected packed output')
        with patch.dict(self.source, {'layers.3.engram.embed.weight': self.source['layers.1.engram.embed.weight']}):
            self.reject('unexpected packed source')


if __name__ == '__main__':
    unittest.main()

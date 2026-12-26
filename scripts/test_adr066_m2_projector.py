"""Small physical sparse GGUF fixtures; no model data, GPU, or full-file hashing.

The public reader enforces all real Flash-1214 dimensions, so fixture files have
large sparse logical extents but only their ~18 KiB headers and selected rows are
written/read. The all-zero expected SHA is explicitly an UNVERIFIED test input,
not a claimed digest or a download/qualification receipt.
"""
from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from adr066_m2_projector import MAX_DECODE_BYTES, ProjectorReader


def string(value):
    raw = value.encode()
    return struct.pack('<Q', len(raw)) + raw


def fixture_specs():
    # Separate wire fixture description, including real F16 as well as BF16.
    specs = []
    for layer, width in ((1, 9216), (2, 5120)):
        specs.extend([(f'mm.{layer}.weight', (5120, width), 30),
                      (f'mm.{layer}.bias', (5120,), 0)])
    specs.extend([
        ('v.patch_embd.weight', (1024, 3, 14, 14), 0),
        ('v.patch_embd.bias', (1024,), 0), ('v.post_ln.weight', (1024,), 0),
        ('v.token_embd.img_start', (5120,), 0), ('v.token_embd.img_end', (5120,), 0),
        ('v.image_newline', (5120,), 0),
    ])
    for layer in range(32):
        for suffix, shape, tag in [
            ('attn_qkv.weight', (3072, 1024), 1 if layer == 0 else 30),
            ('attn_qkv.bias', (3072,), 0), ('attn_out.weight', (1024, 1024), 30),
            ('attn_out.bias', (1024,), 0), ('ffn_gate.weight', (2816, 1024), 30),
            ('ffn_up.weight', (2816, 1024), 30), ('ffn_down.weight', (1024, 2816), 30),
            ('ln1.weight', (1024,), 0), ('ln2.weight', (1024,), 0),
        ]:
            specs.append((f'v.blk.{layer}.{suffix}', shape, tag))
    return specs


def write_fixture(path, *, metadata=(('general.alignment', 32),)):
    specs, offsets, end = fixture_specs(), {}, 0
    for name, shape, tag in specs:
        end = (end + 31) // 32 * 32
        offsets[name] = end
        end += math.prod(shape) * (4 if tag == 0 else 2)
    header = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(specs), len(metadata)))
    for key, value in metadata:
        header += string(key) + struct.pack('<II', 4, value)
    fields = {}
    # Reverse descriptor order to ensure it is not confused with physical order.
    for name, shape, tag in reversed(specs):
        header += string(name)
        name_pos = len(header) - len(name)
        header += struct.pack('<I', len(shape))
        dims_pos = len(header)
        header += struct.pack('<' + 'Q' * len(shape), *shape[::-1])
        tag_pos = len(header)
        header += struct.pack('<IQ', tag, offsets[name])
        fields[name] = dict(name=name_pos, dimensions=dims_pos, tag=tag_pos, offset=tag_pos + 4)
    base = (len(header) + 31) // 32 * 32
    with path.open('wb') as f:
        f.write(header)
        f.truncate(base + end)
    return base, offsets, fields, base + end


class ProjectorReaderTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.path = self.root / 'arbitrary-no-precision-label.gguf'
        self.base, self.offsets, self.fields, self.size = write_fixture(self.path)
        self.start_bits = [0, 0x80000000, 0x3f800000, 0xc0200000, 1, 0x7f800000, 0xff800000, 0x7fc01234]
        self.put('v.token_embd.img_start', 0, struct.pack('<8I', *self.start_bits))
        self.put('v.blk.0.attn_qkv.weight', 2 * 1024 * 2,
                 struct.pack('<8H', 0, 0x8000, 0x3c00, 0xc100, 0x0400, 1, 0x7c00, 0xfc00))
        self.put('mm.1.weight', 5 * 9216 * 2,
                 struct.pack('<8H', 0, 0x8000, 0x3f80, 0xc020, 0x0080, 1, 0x7f80, 0xff80))
        self.patch = np.arange(588, dtype='<f4') + 128
        self.put('v.patch_embd.weight', 588 * 4, self.patch.tobytes())
        self.put('v.blk.0.ffn_gate.weight', 1024 * 2, struct.pack('<H', 0x4010) * 1024)
        self.put('v.blk.0.ffn_up.weight', 1024 * 2, struct.pack('<H', 0xc060) * 1024)

    def put(self, name, offset, raw):
        with self.path.open('r+b') as f:
            f.seek(self.base + self.offsets[name] + offset)
            f.write(raw)

    def reader(self, **kwargs):
        args = dict(expected_sha256='0' * 64, expected_bytes=self.size)
        args.update(kwargs)
        return ProjectorReader(self.path, **args)

    def test_actual_f32_f16_bf16_values_bits_and_row_order(self):
        with self.reader() as reader:
            start = reader.decode_rows('v.token_embd.img_start', 0, 1)
            np.testing.assert_array_equal(start.view('<u4')[0, :8], self.start_bits)
            self.assertEqual(start.shape, (1, 5120))
            half = reader.decode_rows('v.blk.0.attn_qkv.weight', 2, 1)
            expected_half = np.array([0., -0., 1., -2.5, 2. ** -14, 2. ** -24, np.inf, -np.inf], dtype='<f4')
            np.testing.assert_array_equal(half[0, :8].view('<u4'), expected_half.view('<u4'))
            bf = reader.decode_rows('mm.1.weight', 5, 1)
            expected_bf = np.array([0., -0., 1., -2.5, 2. ** -126, 2. ** -133, np.inf, -np.inf], dtype='<f4')
            np.testing.assert_array_equal(bf[0, :8].view('<u4'), expected_bf.view('<u4'))
            self.assertEqual(reader.catalog()['v.blk.0.attn_qkv.weight'].codec, 'F16')
            self.assertEqual(reader.catalog()['mm.1.weight'].codec, 'BF16')
            for result in (start, half, bf):
                self.assertTrue(result.flags.owndata and result.flags.writeable and result.flags.c_contiguous)
            bf[0, 2] = 99
            self.assertEqual(reader.decode_rows('mm.1.weight', 5, 1)[0, 2], 1.)

    def test_patch_rgb_reshape_and_swiglu_disjoint_official_halves(self):
        with self.reader() as reader:
            patch = reader.decode_rows('v.patch_embd.weight', 42, 42)
            np.testing.assert_array_equal(patch.reshape(3, 14, 14), self.patch.reshape(3, 14, 14))
            np.testing.assert_array_equal(reader.decode_rows('v.patch_embd.weight', 42 + 28, 1)[0],
                                          self.patch[392:406])
            entry = reader.catalog()['v.patch_embd.weight']
            self.assertEqual((entry.shape, entry.official_shape, entry.transform),
                             ((1024, 3, 14, 14), (1024, 588), 'reshape'))
            self.assertEqual(entry.official_name, 'vision.patch_embed.proj.weight')
            mapped_rows = {}
            for half, value, destination_row in [('gate', 2.25, 1), ('up', -3.5, 2817)]:
                name = f'v.blk.0.ffn_{half}.weight'
                entry = reader.catalog()[name]
                self.assertEqual(entry.official_name, 'vision.blocks.0.mlp.w1.weight')
                self.assertEqual(entry.official_shape, (5632, 1024))
                mapped_rows[entry.official_element_offset // 1024 + 1] = reader.decode_rows(name, 1, 1)
                np.testing.assert_array_equal(mapped_rows[destination_row], np.full((1, 1024), value))
            self.assertEqual(set(mapped_rows), {1, 2817})
            for name in ('v.token_embd.img_start', 'v.token_embd.img_end', 'v.image_newline'):
                self.assertIn(reader.catalog()[name].official_name, ('image_start', 'image_end', 'image_newline'))

    def test_all_stored_pieces_cover_exact_official_domains(self):
        with self.reader() as reader:
            catalog = reader.catalog()
            self.assertEqual(len(catalog), 298)
            domains = defaultdict(list)
            for entry in catalog.values():
                domains[entry.official_name].append(entry)
            self.assertEqual(len(domains), 266)
            for name, pieces in domains.items():
                end = 0
                for piece in sorted(pieces, key=lambda e: e.official_element_offset):
                    self.assertEqual(piece.official_element_offset, end, name)
                    end += math.prod(piece.shape)
                self.assertEqual(end, math.prod(pieces[0].official_shape), name)
            self.assertEqual(catalog['mm.1.weight'].official_shape, (5120, 9216))
            self.assertEqual(catalog['v.blk.31.attn_qkv.weight'].official_name,
                             'vision.blocks.31.attn.wqkv.weight')
            self.assertEqual(catalog['v.blk.31.ln2.weight'].official_name, 'vision.blocks.31.norm2.weight')

    def test_provenance_observes_only_selected_ranges_and_header(self):
        with self.reader() as reader:
            name = 'v.blk.0.ffn_up.weight'
            values = reader.decode_rows(name, 1, 1)
            proof = reader.provenance()
            self.assertFalse(proof['full_payload_sha256_verified'])
            self.assertEqual(proof['expected_full_payload_sha256'], '0' * 64)
            self.assertIn('NOT hashed', proof['payload_identity_status'])
            self.assertLess(proof['header']['header_bytes'], 32768)
            access = proof['accesses'][0]
            self.assertEqual(access['packed_bytes'], 2048)
            self.assertEqual(access['packed_offset'], self.base + self.offsets[name] + 2048)
            self.assertEqual(access['packed_sha256'], hashlib.sha256(struct.pack('<H', 0xc060) * 1024).hexdigest())
            self.assertEqual(access['decoded_f32le_sha256'], hashlib.sha256(values).hexdigest())
            self.assertEqual(access['official_element_offset'], (2816 + 1) * 1024)
            proof['catalog'].clear()
            proof['accesses'].clear()
            self.assertEqual(len(reader.catalog()), 298)
            self.assertEqual(len(reader.provenance()['accesses']), 1)

    def test_invalid_ranges_fail_before_materializing_large_matrix(self):
        with self.reader() as reader:
            cases = [(-1, 1), (0, 0), (5120, 1), (0, MAX_DECODE_BYTES // (9216 * 4) + 1), (True, 1)]
            for first, count in cases:
                with self.subTest(first=first, count=count), self.assertRaises(ValueError):
                    reader.decode_rows('mm.1.weight', first, count)
            with self.assertRaisesRegex(ValueError, 'unknown projector'):
                reader.decode_rows('invented.weight', 0, 1)
            self.assertEqual(reader.provenance()['accesses'], [])
        with self.assertRaisesRegex(ValueError, 'not open'):
            reader.catalog()

    def test_missing_duplicate_unknown_shape_codec_and_layout_fail(self):
        cases = [
            (8, '<Q', 297, 'all 298'),
            (self.fields['mm.1.weight']['dimensions'], '<Q', 9217, 'shape'),
            (self.fields['mm.1.weight']['tag'], '<I', 19, 'storage tag'),
            (self.fields['mm.1.bias']['offset'], '<Q', 0, 'overlap/gap/alignment'),
            (self.fields['mm.1.bias']['offset'], '<Q', self.offsets['mm.1.bias'] + 32, 'overlap/gap/alignment'),
        ]
        for pos, fmt, value, error in cases:
            with self.subTest(error=error, value=value):
                with self.path.open('r+b') as f:
                    f.seek(pos)
                    old = f.read(struct.calcsize(fmt))
                    f.seek(pos)
                    f.write(struct.pack(fmt, value))
                try:
                    with self.assertRaisesRegex(ValueError, error), self.reader():
                        pass
                finally:
                    with self.path.open('r+b') as f:
                        f.seek(pos)
                        f.write(old)
        for replacement in ('v.blk.0.ln1.weight', 'v.blk.1.ln0.weight'):
            pos = self.fields['v.blk.1.ln1.weight']['name']
            with self.path.open('r+b') as f:
                f.seek(pos)
                f.write(replacement.encode())
            with self.assertRaisesRegex(ValueError, 'unknown/duplicate'), self.reader():
                pass
            with self.path.open('r+b') as f:
                f.seek(pos)
                f.write(b'v.blk.1.ln1.weight')

    def test_header_allocation_bounds_duplicate_metadata_and_tail_extent(self):
        for raw, error in [
            (struct.pack('<4sIQQQ', b'GGUF', 3, 298, 1, 1 << 30), 'oversized GGUF header string'),
            (struct.pack('<4sIQQ', b'GGUF', 3, 298, 1) + string('array') +
             struct.pack('<IIQ', 9, 0, 2 << 20), 'header overflow'),
        ]:
            with self.subTest(error=error):
                with self.path.open('r+b') as f:
                    f.write(raw)
                with self.assertRaisesRegex(ValueError, error), self.reader():
                    pass
        _, _, _, size = write_fixture(self.path, metadata=(('general.alignment', 32), ('general.alignment', 32)))
        with self.assertRaisesRegex(ValueError, 'duplicate GGUF metadata'), self.reader(expected_bytes=size):
            pass
        _, _, _, size = write_fixture(self.path, metadata=(('general.alignment', 3),))
        with self.assertRaisesRegex(ValueError, 'invalid GGUF alignment'), self.reader(expected_bytes=size):
            pass
        write_fixture(self.path)
        with self.path.open('r+b') as f:
            f.truncate(self.size + 32)
        with self.assertRaisesRegex(ValueError, 'payload length'), self.reader(expected_bytes=self.size + 32):
            pass

    def test_changed_replaced_symlink_size_and_expected_identity_rejected(self):
        with self.assertRaisesRegex(ValueError, 'changed:'), self.reader() as reader:
            with self.path.open('r+b') as f:
                f.seek(-1, 2)
                f.write(b'x')
            reader.decode_rows('mm.1.bias', 0, 1)
        with self.assertRaisesRegex(ValueError, 'changed:'), self.reader() as reader:
            old = self.path.with_suffix('.held')
            self.path.rename(old)
            with self.path.open('wb') as f:
                f.truncate(self.size)
            reader.provenance()
        self.path.unlink()
        self.path.symlink_to(old)
        with self.assertRaisesRegex(ValueError, 'unsafe member'), self.reader():
            pass
        self.path.unlink()
        old.rename(self.path)
        with self.assertRaisesRegex(ValueError, 'wrong size'), self.reader(expected_bytes=self.size - 1):
            pass
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.reader(expected_sha256='not-a-digest')
        with self.assertRaisesRegex(ValueError, 'positive artifact size'):
            self.reader(expected_bytes=True)


if __name__ == '__main__':
    unittest.main()

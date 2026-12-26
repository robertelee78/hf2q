"""Consumer-visible sparse M1-size fixtures; no model bytes or GPU execution.

Requires ADR066_ISTA_DECODER pointing to the real built ista-peer-rows helper.
Missing/unbuilt decoders FAIL rather than skip or substitute a fake decoder.
The six sparse files retain locked sizes, but are explicitly synthetic fixtures;
no full payload hash or production acceptance is asserted by these tests.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from adr066_ista_reader import IstaReader, INVENTORY, MAX_DECODE_BYTES


def string(text):
    encoded = text.encode()
    return struct.pack('<Q', len(encoded)) + encoded


def extent(shape, tag):
    block, size = {0: (1, 4), 1: (1, 2), 8: (32, 34), 19: (256, 50),
                   20: (32, 18), 30: (1, 2)}[tag]
    return math.prod(shape) // block * size


def metadata(items):
    result = b''
    for key, value in items:
        result += string(key) + struct.pack('<II', 4, value)
    return result


def member(path, size, specs, *, meta=()):
    """Write headers and sparse extents only; return actual wire field offsets."""
    specs = [*specs, (f'fixture.padding.{path.stem}', (1,), 0)]
    kv = metadata(meta)
    prefix = struct.pack('<4sIQQ', b'GGUF', 3, len(specs), len(meta)) + kv
    desc, fields, offsets, end = bytearray(), {}, {}, 0
    for name, shape, tag in specs:
        end = (end + 31) // 32 * 32
        offsets[name] = end
        start = len(prefix) + len(desc)
        desc += string(name) + struct.pack('<I', len(shape))
        dimensions = start + len(string(name)) + 4
        desc += struct.pack('<' + 'Q' * len(shape), *shape[::-1])
        tag_pos = len(prefix) + len(desc)
        desc += struct.pack('<IQ', tag, end)
        fields[name] = dict(dimensions=dimensions, tag=tag_pos, offset=tag_pos + 4)
        end += extent(shape, tag)
    base = (len(prefix) + len(desc) + 31) // 32 * 32
    filler = specs[-1][0]
    remaining = size - base - offsets[filler]
    assert remaining > 0 and remaining % 4 == 0
    wire = bytearray(prefix + desc)
    struct.pack_into('<Q', wire, fields[filler]['dimensions'], remaining // 4)
    with path.open('wb') as f:
        f.write(wire)
        f.truncate(size)
    return base, offsets, fields, filler


def put(path, base, offsets, name, row, width, tag, raw):
    with path.open('r+b') as f:
        f.seek(base + offsets[name] + extent((row, width), tag))
        f.write(raw)


def iq1(scale, negative_delta=False):
    # Upstream index zero has eight -1 entries; delta is +/-1/8.
    return struct.pack('<e', scale) + bytes(32) + struct.pack('<8H', *([0x8000 if negative_delta else 0] * 8))


def iq4(scale):
    # Low code 0 -> -127, high code 15 -> +113, per 16+16 lanes.
    return struct.pack('<e', scale) + bytes([0xf0]) * 16


class IstaReaderTest(unittest.TestCase):
    def test_grouped_output_rows_match_official_einsum_view_without_permutation(self):
        from types import SimpleNamespace
        import torch
        from adr066_m2_oracle.weights import Weights
        values = np.arange(6 * 32, dtype='<f4').reshape(6, 32) / 16
        put(self.body, self.base, self.offsets, 'blk.0.attn_output_a.weight', 0, 32, 0, values.tobytes())
        model = SimpleNamespace(world_size=1, rank=0)
        args = SimpleNamespace(o_groups=2, o_lora_rank=3, n_heads=4, head_dim=16)
        with IstaReader(self.members, decoder=self.decoder) as reader:
            weights = Weights(reader, model, args, expert_cache_bytes=0)
            actual = weights.named_values('layers.0.attn.wo_a.weight', (6, 32))
            np.testing.assert_array_equal(actual.numpy(), values)
            x = torch.arange(64, dtype=torch.float32).reshape(1, 1, 2, 32) / 8
            expected = torch.stack([x[:, :, i] @ torch.from_numpy(values[i * 3:(i + 1) * 3]).T
                                    for i in range(2)], dim=2)
            observed = torch.einsum('bsgd,grd->bsgr', x, actual.view(2, 3, 32))
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'shape differs'):
                weights.named_values('layers.0.attn.wo_a.weight', (3, 64))
            args.o_groups = 1
            with self.assertRaisesRegex(ValueError, 'grouped output projection'):
                weights.named_values('layers.0.attn.wo_a.weight', (6, 32))
    @classmethod
    def setUpClass(cls):
        value = os.environ.get('ADR066_ISTA_DECODER')
        if not value:
            raise RuntimeError('ADR066_ISTA_DECODER must name the real built ista-peer-rows; no decoder skip')
        cls.decoder = Path(value).resolve(strict=True)
        cls.pack = json.loads(INVENTORY.read_bytes())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.members = {name: self.root / name for name in self.pack['files']}
        first = self.members[self.pack['body'][0]]
        size = self.pack['files'][first.name]['size']
        prefix = struct.pack('<4sIQQ', b'GGUF', 3, 0, 1) + string('fixture.padding') + struct.pack('<I', 8)
        with first.open('wb') as f:
            f.write(prefix + struct.pack('<Q', size - len(prefix) - 8))
            f.truncate(size)
        self.body = self.members[self.pack['body'][1]]
        self.specs = [
            ('token_embd.weight', (129280, 5120), 0),
            ('output.weight', (129280, 5120), 1),
            ('output_norm.weight', (5120,), 30),
            ('blk.0.ffn_gate_exps.weight', (384, 2304, 5120), 19),
            ('blk.0.ffn_up_exps.weight', (384, 2304, 5120), 20),
            ('blk.0.ffn_down_exps.weight', (384, 5120, 2304), 1),
            ('blk.1.engram_gate.weight', (4, 2), 0),
            ('fixture.q8', (2, 32), 8),
            ('blk.0.attn_output_a.weight', (2, 3, 32), 0),
        ]
        self.base, self.offsets, self.fields, self.filler = member(
            self.body, self.pack['files'][self.body.name]['size'], self.specs)
        for name in self.pack['body'][2:]:
            member(self.members[name], self.pack['files'][name]['size'], [])
        self.engram = self.members[self.pack['engram']]
        self.ebase, self.eoffsets, _, _ = member(self.engram, self.pack['files'][self.engram.name]['size'],
                                               [('per_layer_token_embd.weight', (768022850, 256), 20)])
        self.embedding = (np.arange(2 * 5120, dtype='<f4').reshape(2, 5120) - 19) / 16
        put(self.body, self.base, self.offsets, 'token_embd.weight', 2, 5120, 0, self.embedding.tobytes())
        self.head = np.full((2, 5120), 1.5, dtype='<f2')
        self.head[1] *= -2
        put(self.body, self.base, self.offsets, 'output.weight', 4, 5120, 1, self.head.tobytes())
        norm = np.tile(np.array([0x3f80, 0xc020], dtype='<u2'), 2560)
        put(self.body, self.base, self.offsets, 'output_norm.weight', 0, 5120, 30, norm.tobytes())
        put(self.body, self.base, self.offsets, 'blk.0.ffn_gate_exps.weight', 3 * 2304 + 4, 5120, 19,
            iq1(1) * 20 + iq1(.5, True) * 20)
        put(self.body, self.base, self.offsets, 'blk.0.ffn_up_exps.weight', 5 * 2304 + 1, 5120, 20,
            iq4(1.5) * 160)
        self.down = np.full((2, 2304), -.25, dtype='<f2')
        self.down[1] *= -8
        put(self.body, self.base, self.offsets, 'blk.0.ffn_down_exps.weight', 7 * 5120 + 3, 2304, 1,
            self.down.tobytes())
        put(self.body, self.base, self.offsets, 'fixture.q8', 1, 32, 8,
            struct.pack('<e', 2) + np.arange(-16, 16, dtype='i1').tobytes())
        put(self.engram, self.ebase, self.eoffsets, 'per_layer_token_embd.weight', 384006168, 256, 20,
            iq4(2) * 8)

    def reader(self, **kwargs):
        return IstaReader(self.members, decoder=kwargs.pop('decoder', self.decoder), **kwargs)

    def test_dense_rows_scalar_norm_and_independent_buffers(self):
        with self.reader() as reader:
            actual = reader.decode_rows('token_embd.weight', 2, 2)
            np.testing.assert_array_equal(actual, self.embedding)
            self.assertTrue(actual.flags.c_contiguous and actual.flags.writeable and actual.flags.owndata)
            actual[0, 0] = 999
            np.testing.assert_array_equal(reader.decode_rows('token_embd.weight', 2, 2), self.embedding)
            np.testing.assert_array_equal(reader.decode_rows('output.weight', 4, 2), self.head.astype('<f4'))
            norm = reader.decode_rows('output_norm.weight', 0, 1)
            np.testing.assert_array_equal(norm, np.tile([1., -2.5], 2560).reshape(1, 5120))
            np.testing.assert_array_equal(reader.decode_rows('fixture.q8', 1, 1),
                                          (np.arange(-16, 16) * 2).reshape(1, 32))

    def test_expert_projection_selection_and_combined_engram_offset(self):
        with self.reader() as reader:
            gate = reader.decode_rows('blk.0.ffn_gate_exps.weight', 4, 2, expert=3)
            np.testing.assert_array_equal(gate[0], np.full(5120, -.875))
            np.testing.assert_array_equal(gate[1], np.full(5120, -.5625))
            expected = np.tile([-190.5] * 16 + [169.5] * 16, 160).reshape(1, 5120)
            np.testing.assert_array_equal(reader.decode_rows('blk.0.ffn_up_exps.weight', 1, 1, expert=5), expected)
            np.testing.assert_array_equal(reader.decode_rows('blk.0.ffn_down_exps.weight', 3, 2, expert=7),
                                          self.down.astype('<f4'))
            engram = reader.decode_rows('per_layer_token_embd.weight', 384006168, 1)
            np.testing.assert_array_equal(engram, np.tile([-254.] * 16 + [226.] * 16, 8).reshape(1, 256))
            entry = reader.catalog()['per_layer_token_embd.weight']
            self.assertEqual(entry.partitions, ((1, 0, 384006168), (14, 384006168, 384016682)))
            self.assertEqual(reader.catalog()['blk.0.ffn_down_exps.weight'].shape, (384, 5120, 2304))
            product = reader.catalog()['blk.1.engram_gate.weight']
            self.assertEqual(product.role, 'engram_gate_product')
            self.assertIn('q_weight*k_weight', product.official_name)

    def test_scattered_rows_keep_order_duplicates_and_independent_owned_values(self):
        with self.reader() as reader:
            indices = np.array([3, 2, 3], dtype='>i8')
            actual = reader.decode_selected_rows('token_embd.weight', indices)
            np.testing.assert_array_equal(actual, self.embedding[[1, 0, 1]])
            self.assertTrue(actual.flags.c_contiguous and actual.flags.writeable and actual.flags.owndata)
            indices[:] = 0
            proof = reader.provenance()['accesses'][-1]
            self.assertEqual(proof['row_indices'], [3, 2, 3])
            self.assertEqual(proof['row_indices_u64le_sha256'],
                             hashlib.sha256(np.array([3, 2, 3], dtype='<u8')).hexdigest())
            actual[:] = 999
            np.testing.assert_array_equal(reader.decode_selected_rows('output.weight', [5, 4]),
                                          self.head[[1, 0]].astype('<f4'))
            np.testing.assert_array_equal(
                reader.decode_selected_rows('blk.0.ffn_down_exps.weight', [4, 3, 4], expert=7),
                self.down[[1, 0, 1]].astype('<f4'))
            engram = reader.decode_selected_rows('per_layer_token_embd.weight', [384006168, 0, 384006168])
            expected = np.tile([-254.] * 16 + [226.] * 16, 8)
            np.testing.assert_array_equal(engram[0], expected)
            np.testing.assert_array_equal(engram[1], np.zeros(256))
            np.testing.assert_array_equal(engram[2], expected)

    def test_real_decoded_embedding_cache_and_global_engram_partition(self):
        import torch
        from adr066_m2_oracle.weights import RowEmbedding

        with self.reader() as reader:
            embedding = RowEmbedding(reader, 'token_embd.weight', 0, 129280, 5120, cache_rows=2)
            output = embedding(torch.tensor([[3, 2, 3]], dtype=torch.int64))
            expected = torch.from_numpy(self.embedding[[1, 0, 1]]).to(torch.bfloat16)
            self.assertTrue(torch.equal(output[0], expected))
            output.fill_(999)
            reread = embedding(torch.tensor([[3, 0, 2, 1]], dtype=torch.int64))
            self.assertTrue(torch.equal(reread[0, 0], expected[0]))
            self.assertTrue(torch.equal(reread[0, 2], expected[1]))
            self.assertTrue(torch.equal(reread[0, 1], torch.zeros(5120, dtype=torch.bfloat16)))
            engram = RowEmbedding(reader, 'per_layer_token_embd.weight', 384006168, 384016682, 256)
            actual = engram(torch.tensor([[0, 0]], dtype=torch.int64)).float().numpy()
            values = np.tile([-254.] * 16 + [226.] * 16, 8)
            np.testing.assert_array_equal(actual[0], np.stack([values, values]))

    def test_invalid_scatter_inputs_fail_before_decode(self):
        with self.reader() as reader:
            for indices in ([], [True], [2, False], [2.0], [-1], [129280],
                            np.array([[2]]), np.array([2.0]), np.array([-1]),
                            list(range(MAX_DECODE_BYTES // (5120 * 4) + 1))):
                with self.subTest(kind=type(indices)), self.assertRaises(ValueError):
                    reader.decode_selected_rows('token_embd.weight', indices)
            self.assertEqual(reader.provenance()['accesses'], [])

    def test_range_hash_provenance_is_not_a_full_payload_hash(self):
        with self.reader() as reader:
            decoded = reader.decode_rows('token_embd.weight', 2, 2)
            proof = reader.provenance()
            access = proof['accesses'][0]
            self.assertEqual(access['packed_sha256'], hashlib.sha256(self.embedding.tobytes()).hexdigest())
            self.assertEqual(access['decoded_f32le_sha256'], hashlib.sha256(decoded.tobytes()).hexdigest())
            self.assertEqual(access['packed_offset'], self.base + 2 * 5120 * 4)
            self.assertEqual(access['packed_bytes'], 2 * 5120 * 4)
            self.assertIn('NOT hashed', proof['payload_identity_status'])
            self.assertIn('sources_sha256', proof['decoder'])
            proof['accesses'].clear()
            self.assertEqual(len(reader.provenance()['accesses']), 1)

    def test_invalid_ranges_and_bank_expansion_fail_before_decode(self):
        with self.reader() as reader:
            for first, count in [(-1, 1), (0, 0), (129280, 1), (0, MAX_DECODE_BYTES // (5120 * 4) + 1)]:
                with self.subTest(first=first, count=count), self.assertRaises(ValueError):
                    reader.decode_rows('token_embd.weight', first, count)
            for expert, first, count in [(None, 0, 1), (384, 0, 1), (-1, 0, 1), (2, 2303, 2)]:
                with self.subTest(expert=expert), self.assertRaises(ValueError):
                    reader.decode_rows('blk.0.ffn_gate_exps.weight', first, count, expert=expert)
            with self.assertRaisesRegex(ValueError, 'non-expert'):
                reader.decode_rows('output_norm.weight', 0, 1, expert=0)
            self.assertEqual(reader.provenance()['accesses'], [])
        with self.assertRaisesRegex(ValueError, 'not open'):
            reader.decode_rows('output_norm.weight', 0, 1)

    def test_malformed_header_extent_codec_and_duplicate_are_rejected(self):
        cases = [
            ('tag', 'output.weight', 0xffffffff, 'storage tag'),
            ('offset', 'output.weight', 0, 'overlap/gap/alignment'),
            ('dimensions', self.filler, 1, 'payload length'),
        ]
        for field, name, value, error in cases:
            with self.subTest(field=field):
                pos = self.fields[name][field]
                fmt = '<I' if field == 'tag' else '<Q'
                with self.body.open('r+b') as f:
                    f.seek(pos)
                    old = f.read(struct.calcsize(fmt))
                    f.seek(pos)
                    f.write(struct.pack(fmt, value))
                try:
                    with self.assertRaisesRegex(ValueError, error), self.reader():
                        pass
                finally:
                    with self.body.open('r+b') as f:
                        f.seek(pos)
                        f.write(old)
        duplicate = [('fixture.same', (32,), 0), ('fixture.same', (32,), 0)]
        member(self.body, self.pack['files'][self.body.name]['size'], duplicate)
        with self.assertRaisesRegex(ValueError, 'duplicate tensor'), self.reader():
            pass
        member(self.body, self.pack['files'][self.body.name]['size'], [],
               meta=[('general.alignment', 32), ('general.alignment', 32)])
        with self.assertRaisesRegex(ValueError, 'duplicate metadata'), self.reader():
            pass

    def test_changed_or_replaced_held_member_is_not_accepted(self):
        for replace in (False, True):
            with self.subTest(replace=replace):
                path = self.members[self.pack['body'][3]]
                with self.assertRaisesRegex(ValueError, 'changed:'), self.reader() as reader:
                    if replace:
                        saved = path.with_suffix('.held')
                        path.rename(saved)
                        with path.open('wb') as f:
                            f.truncate(self.pack['files'][path.name]['size'])
                    else:
                        with path.open('r+b') as f:
                            f.seek(-1, 2)
                            f.write(b'x')
                    reader.provenance()
                # Restore a valid sparse member for the next subcase.
                member(path, self.pack['files'][path.name]['size'], [])

    def test_inventory_set_symlink_size_and_geometry_are_rejected(self):
        missing = dict(self.members)
        missing.pop(self.pack['engram'])
        with self.assertRaisesRegex(ValueError, 'six M1'), IstaReader(missing, decoder=self.decoder):
            pass
        alternate = self.root / 'inventory.json'
        alternate.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'locked M1'), self.reader(inventory=alternate):
            pass
        path = self.members[self.pack['body'][4]]
        real = path.with_suffix('.real')
        path.rename(real)
        path.symlink_to(real)
        with self.assertRaisesRegex(ValueError, 'unsafe member'), self.reader():
            pass
        path.unlink()
        real.rename(path)
        with path.open('r+b') as f:
            f.truncate(self.pack['files'][path.name]['size'] - 1)
        with self.assertRaisesRegex(ValueError, 'wrong size'), self.reader():
            pass
        member(path, self.pack['files'][path.name]['size'], [])
        wrong = [('blk.0.ffn_gate_exps.weight', (383, 2304, 5120), 19)]
        member(self.body, self.pack['files'][self.body.name]['size'], wrong)
        with self.assertRaisesRegex(ValueError, 'expert geometry'), self.reader():
            pass

    def test_decoder_changes_and_bad_transport_fail_closed(self):
        copied = self.root / 'ista-peer-rows'
        shutil.copy2(self.decoder, copied)
        with self.assertRaisesRegex(ValueError, 'changed decoder'), self.reader(decoder=copied) as reader:
            os.utime(copied, ns=(1, 1))
            reader.catalog()
        # These are real decoder failures, not a fake process or stub.
        for args, raw in [(['19', '256'], bytes(49)), (['20', '32'], bytes(19)),
                          (['20', '31'], bytes(18)), (['9999', '32'], bytes(18))]:
            result = subprocess.run([str(self.decoder), '--decode', *args], input=raw,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
            self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()

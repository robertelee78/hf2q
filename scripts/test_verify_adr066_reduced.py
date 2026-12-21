"""Small independent C9d witnesses, including byte and numerical corruption."""
import hashlib
import json
import math
import struct
import tempfile
import unittest

from adr066_iq_values import summarize
from test_verify_adr066_lossless import string
from verify_adr066_lossless import REDUCED, Tensor, check_reduced_receipt, gguf
from verify_adr066_reduced import check_peer, compare


class ReducedAudit(unittest.TestCase):
    def tensor(self, dtype, raw, shape=(1, 32)):
        f = tempfile.TemporaryFile()
        self.addCleanup(f.close)
        f.write(raw)
        f.flush()
        return Tensor(f.fileno(), 0, len(raw), dtype, shape)

    def test_conversion_v3_binds_the_v1_manifest_instead_of_sharing_its_version(self):
        manifest = dict(sha256='f' * 64, bytes=3241)
        output = dict(sha256=manifest['sha256'], size=manifest['bytes'])
        receipt = dict(schema_version=3, quant_selector=REDUCED, output=output)
        check_reduced_receipt(receipt, manifest)
        for change in [dict(schema_version=1), dict(quant_selector='deepseek41-mxfp4-lossless'),
                       dict(output=dict(output, size=3242)), dict(output=dict(output, sha256='0' * 64))]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'conversion receipt'):
                check_reduced_receipt({**receipt, **change}, manifest)

    def test_q8_is_text_only_and_not_allowed_for_lossless(self):
        meta = string(b'split.no') + struct.pack('<IH', 2, 1)
        t = string(b'weight') + struct.pack('<IQQIQ', 2, 32, 2, 8, 0)
        blob = struct.pack('<4sIQQ', b'GGUF', 3, 1, 1) + meta + t
        with tempfile.TemporaryFile() as f:
            f.write(blob.ljust((len(blob) + 31) // 32 * 32, b'\0') + bytes(68))
            for scope, kwargs in [('text', {}), ('drafter', {'profile': REDUCED}),
                                  ('projector', {'profile': REDUCED})]:
                f.seek(0)
                with self.assertRaisesRegex(ValueError, 'GGUF type'):
                    gguf(f, scope, {}, **kwargs)
            f.seek(0)
            outputs = {}
            gguf(f, 'text', outputs, profile=REDUCED)
            self.assertEqual(outputs['text', 'weight'].nbytes, 68)

    def test_dense_and_packed_signed_lanes_and_zero_block(self):
        dense = 'text', 'output.weight'
        table = 'text', 'per_layer_token_embd.weight'
        # 127, -2.25 and padding; and E4M3FN 1, -0.5 times E8M0 2.
        original = {dense: self.tensor('BF16', struct.pack('<HH', 0x42fe, 0xc010) + bytes(60)),
                    table: self.tensor('MXFP8', bytes([128, 0x38, 0xb0]) + bytes(63), (2, 32))}
        reduced = {dense: self.tensor('Q8_0', struct.pack('<ebb', 1, 127, -2) + bytes(30)),
                   table: self.tensor('Q8_0', struct.pack('<ebb', 2 / 127, 127, -64) + bytes(64), (2, 32))}
        stats = compare(original, reduced)['q8_error']
        self.assertEqual(stats['head']['changed'], 1)
        self.assertEqual(stats['head']['max_abs'], .25)
        self.assertAlmostEqual(stats['head']['rmse'], .25 / math.sqrt(32))
        scale = struct.unpack('<e', struct.pack('<e', 2 / 127))[0]
        self.assertAlmostEqual(stats['engram_table']['relative_l2'], math.hypot(127 * scale - 2, 64 * scale - 1) / math.sqrt(5))
        self.assertEqual(stats['engram_table']['values'], 64)

    def test_reject_wrong_scale_lane_and_reserved_exponent(self):
        key = 'text', 'token_embd.weight'
        original = {key: self.tensor('F32', struct.pack('<f', 127) + bytes(124))}
        for scale, code in [(1., -127), (2., 127), (math.nan, 127)]:
            reduced = {key: self.tensor('Q8_0', struct.pack('<eb', scale, code) + bytes(31))}
            with self.subTest(scale=scale, code=code), self.assertRaisesRegex(ValueError, 'Q8'):
                compare(original, reduced)
        table = 'text', 'per_layer_token_embd.weight'
        with self.assertRaisesRegex(ValueError, 'E8M0'):
            compare({table: self.tensor('MXFP8', b'\xff' + bytes(32))}, {table: self.tensor('Q8_0', bytes(34))})

    def test_peer_cannot_mix_generations_or_report_a_different_codec(self):
        tensors = {('text', 'output.weight'): self.tensor('Q8_0', bytes(34)),
                   ('drafter', 'fc.weight'): self.tensor('BF16', bytes(64))}
        publication = dict(generation='new', members=[dict(name='mmproj.gguf', sha256='projector')])
        report = dict(layers=40, embedding_length=5120, projector_type='deepseek41v',
                      projector_generation='new', projector_tensors=298, types={'output.weight': 'q8_0'},
                      drafter=dict(generation='new', layers=3, tensors=1),
                      metadata={'general.architecture': 'deepseek41', 'hf2q.quantization.profile': REDUCED,
                                'hf2q.pair_generation': 'new', 'hf2q.mmproj_sha256': 'projector',
                                'deepseek41.engram.encoding': 'q8_0'})
        check_peer(report, tensors, publication)
        for change in [dict(types={'output.weight': 'bf16'}), dict(projector_generation='old'),
                       dict(drafter=dict(report['drafter'], generation='old')),
                       dict(metadata={**report['metadata'], 'hf2q.pair_generation': 'old'})]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_peer({**report, **change}, tensors, publication)

    def test_peer_must_load_the_same_iq_bindings(self):
        generation = 'new'
        tensors = {('text', 'per_layer_token_embd.weight'): self.tensor('Q5_K', bytes(176), (1, 256))}
        publication = dict(generation=generation, members=[dict(name='mmproj.gguf', sha256='projector')],
                           imatrix=dict(sha256='native', origin_url='origin',
                                        bindings_sha256=hashlib.sha256(b'[1]').hexdigest()))
        meta = {'general.architecture': 'deepseek41', 'hf2q.quantization.profile': 'deepseek41-iq2',
                'hf2q.pair_generation': generation, 'hf2q.mmproj_sha256': 'projector',
                'deepseek41.engram.encoding': 'q5_k', 'hf2q.imatrix.sha256': 'native',
                'hf2q.imatrix.origin_url': 'origin', 'hf2q.imatrix.bindings': '[1]'}
        report = dict(layers=40, embedding_length=5120, projector_type='deepseek41v',
                      projector_generation=generation, projector_tensors=298,
                      types={'per_layer_token_embd.weight': 'q5_k'},
                      drafter=dict(generation=generation, layers=3, tensors=0), metadata=meta)
        check_peer(report, tensors, publication, 'deepseek41-iq2')
        for field in ['hf2q.imatrix.bindings', 'hf2q.imatrix.sha256', 'hf2q.imatrix.origin_url']:
            changed = dict(report, metadata={**meta, field: 'other'})
            with self.assertRaisesRegex(ValueError, 'calibration'):
                check_peer(changed, tensors, publication, 'deepseek41-iq2')

    def test_iq_error_summary_requires_exact_coverage_and_finite_values(self):
        src = self.tensor('MXFP4', bytes(136), (1, 256))
        dst = self.tensor('IQ2_XXS', bytes(66), (1, 256))
        pairs = [('gate', src, dst), ('up', src, dst)]
        row = dict(index=0, values=256, changed=4, max_abs=1., squared_error=4., squared_reference=16.)
        second = dict(row, index=1)
        stats = summarize(map(json.dumps, [row, second]), pairs)['IQ2_XXS']
        self.assertEqual(stats['relative_l2'], .5)
        self.assertAlmostEqual(stats['rmse'], math.sqrt(8/512))
        for rows in [[row], [row, row], [row, second, second], [row, dict(second, values=128)],
                     [row, dict(second, max_abs=math.inf)], [row, dict(second, squared_error=-1)]]:
            with self.assertRaises(ValueError):
                summarize(map(json.dumps, rows), pairs)

    def test_passthrough_payload_and_topology_are_not_approximate(self):
        for key, ty, size in [(('text', 'blk.0.ffn_gate_exps.weight'), 'MXFP4', 17),
                              (('text', 'blk.1.engram_gate.weight'), 'F32', 128),
                              (('drafter', 'fc.weight'), 'BF16', 64),
                              (('projector', 'mm.1.weight'), 'F16', 64)]:
            original = {key: self.tensor(ty, bytes(size))}
            for altered in [{}, {key: self.tensor(ty, bytes(size - 1) + b'\x01')},
                            {key: self.tensor(ty, bytes(size), (32,))}]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    compare(original, altered)

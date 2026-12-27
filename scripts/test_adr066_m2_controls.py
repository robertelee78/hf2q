"""Offline native probability/readout controls; no model, GPU or server."""
import copy
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import adr066_m2_controls as controls
import adr066_m2_peer as peer
from test_adr066_m2_peer import fixture, make_output


class ProbabilityControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = os.environ.get('ADR066_M2_PROBABILITIES')
        if not value or not Path(value).is_file():
            raise RuntimeError('Build adr066-m2-probabilities and set ADR066_M2_PROBABILITIES')
        cls.binary = Path(value)

    def stock(self, directory, document):
        probabilities, _ = controls.raw_probabilities(directory / 'case.f32', self.binary)
        case = document['cases'][0]
        rows = [dict(position=position, token_id=actual['argmax'],
                     prefix_u32le_sha256=prefix, top_logprobs=actual['top_logprobs'])
                for position, prefix, actual in zip(case['positions'], peer.prefix_hashes(case), probabilities)]
        repeat = dict(cases=[dict(name=case['name'], rows=rows)])
        return dict(schema='hf2q/adr066-m2-peer-server-probabilities-v1', binding=document['binding'],
                    repetitions=[copy.deepcopy(repeat), copy.deepcopy(repeat)])

    def test_float_pipeline_keeps_native_normalization_and_rejects_bad_rows(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'row.f32'
            data = bytearray(struct.pack('<f', -100.) * peer.VOCAB)
            struct.pack_into('<f', data, 7 * 4, 100.)
            struct.pack_into('<f', data, 8 * 4, 90.)
            path.write_bytes(data)
            native = subprocess.run([str(self.binary), str(path), '2'], capture_output=True, check=True)
            row = peer.load_json(native.stdout)['rows'][0]
            lib = ctypes.CDLL(None)
            lib.expf.argtypes = lib.logf.argtypes = [ctypes.c_float]
            lib.expf.restype = lib.logf.restype = ctypes.c_float
            second = lib.expf(-10.)
            denominator = ctypes.c_float(1. + second).value
            expected = [lib.logf(ctypes.c_float(value / denominator).value) for value in (1., second)]
            self.assertEqual(row['argmax'], 7)
            self.assertEqual(row['top_logprobs'], [dict(id=7, logprob=expected[0]), dict(id=8, logprob=expected[1])])
            for invalid in (bytes(data[:-1]), struct.pack('<f', float('nan')) + data[4:]):
                path.write_bytes(invalid)
                result = subprocess.run([str(self.binary), str(path), '20'], capture_output=True)
                self.assertNotEqual(result.returncode, 0)

    def test_per_row_measured_spread_is_not_an_extra_tolerance(self):
        with tempfile.TemporaryDirectory() as root:
            directory, document = Path(root), fixture()
            make_output(directory, document)
            stock = self.stock(directory, document)
            value = stock['repetitions'][0]['cases'][0]['rows'][1]['top_logprobs'][0]['logprob']
            stock['repetitions'][0]['cases'][0]['rows'][1]['top_logprobs'][0]['logprob'] = value - 0.0001
            stock['repetitions'][1]['cases'][0]['rows'][1]['top_logprobs'][0]['logprob'] = value + 0.0001
            result = controls.probability_control(directory, stock, self.binary, binding=document['binding'])
            self.assertTrue(result['passed'])
            stock['repetitions'][0]['cases'][0]['rows'][1]['top_logprobs'][0]['logprob'] = value + 0.00005
            result = controls.probability_control(directory, stock, self.binary, binding=document['binding'])
            self.assertFalse(result['passed'])
            self.assertEqual([(item['position'], item['kind']) for item in result['differences']], [(5, 'logprob')])

    def test_other_prefix_or_single_stock_repeat_cannot_supply_a_spread(self):
        with tempfile.TemporaryDirectory() as root:
            directory, document = Path(root), fixture()
            make_output(directory, document)
            stock = self.stock(directory, document)
            stock['repetitions'][1]['cases'][0]['rows'][1]['prefix_u32le_sha256'] = 'different-prefix'
            with self.assertRaisesRegex(ValueError, 'same forced prefix'):
                controls.probability_control(directory, stock, self.binary, binding=document['binding'])
            stock['repetitions'].pop()
            with self.assertRaisesRegex(ValueError, 'two stock repetitions'):
                controls.probability_control(directory, stock, self.binary, binding=document['binding'])


class RepeatControlTests(unittest.TestCase):
    def test_one_changed_finite_f32_row_is_not_bit_equal(self):
        with tempfile.TemporaryDirectory() as root:
            first, second = Path(root) / 'first', Path(root) / 'second'
            first.mkdir()
            second.mkdir()
            document = fixture()
            provenance = dict(binaries_sha256={'collector': 'same'}, adapter_sha256='same',
                              build_identity_sha256='same', libraries={'engine': 'same'})
            for directory in (first, second):
                manifest = make_output(directory, document)
                manifest['observed_provenance'] = provenance
                (directory / 'manifest.json').write_bytes(peer.canonical(manifest))
            self.assertTrue(controls.repeat_control(first, second, binding=document['binding'])['passed'])
            raw = second / 'case.f32'
            data = bytearray(raw.read_bytes())
            struct.pack_into('<f', data, peer.ROW_BYTES + 4 * 9, 2.75)
            raw.write_bytes(data)
            manifest = peer.load_json((second / 'manifest.json').read_bytes())
            manifest['cases'][0]['raw_sha256'] = peer.file_sha(raw)
            manifest['cases'][0]['rows'][1]['sha256'] = peer.sha(data[peer.ROW_BYTES:])
            (second / 'manifest.json').write_bytes(peer.canonical(manifest))
            result = controls.repeat_control(first, second, binding=document['binding'])
            self.assertFalse(result['passed'])
            self.assertEqual(result['differences'], ['short'])


if __name__ == '__main__':
    unittest.main()

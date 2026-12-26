"""Tiny original-source prefix/checkpoint consumers, not real-model acceptance."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from adr066_m2_oracle import prefix, text
from adr066_m2_oracle.compiled import Kernel, build
from adr066_oracle.graft_donor import tensor_sha
from adr066_oracle.reference import reference
from test_adr066_m2_batch import TracedWeights
from test_adr066_m2_serial import TinyWeights, _args, _serial

SOURCE = os.environ.get('ADR066_OFFICIAL_SOURCE')


class BoundaryWeights(TinyWeights):
    def __init__(self, model, args, requested):
        super().__init__(model, args)
        self.requested = requested

    def block(self, layer, layout):
        block = super().block(layer, layout)
        if layer == 3:
            def request_stop(module, inputs, output):
                self.requested[0] = True
            block.register_forward_hook(request_stop)
        return block


@unittest.skipUnless(SOURCE, 'set ADR066_OFFICIAL_SOURCE to authenticated original1214 files')
class CanonicalArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.native = tempfile.TemporaryDirectory(prefix='adr066-m2-prefix-')
        library = build(Path(cls.native.name) / 'native')
        cls.kernels = {n: Kernel(library, threads=n) for n in (1, 8)}

    @classmethod
    def tearDownClass(cls):
        for kernel in cls.kernels.values():
            kernel.close()
        cls.native.cleanup()

    def read_rows(self, report, count):
        return np.fromfile(report['file'], dtype='<f4').reshape(count, 64)

    def compare(self, length, threads, image=False):
        ids = [(p * 7 + 3) % 64 for p in range(length)]
        positions = sorted(set(p for p in (1, 2, 63, 64, 65, 126, 127, 128, 129, 254, 255, 256, 257, length)
                               if p <= length))
        with tempfile.TemporaryDirectory() as folder, reference(SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            args = _args(model)
            args.window_size, args.max_seq_len = 128, length + 8
            expected_weights = TracedWeights(model, args)
            types, initial = None, None
            if image:
                types = torch.full((1, length), -1, dtype=torch.int64)
                types[:, 63:66] = torch.tensor([0, 1, 3])
                initial = expected_weights.embedding()(torch.tensor([ids])).detach()
                initial[:, 63:66].add_(0.5)
            text._configure(1)
            expected, hashes, caches = _serial(expected_weights, ids, positions, self.kernels[1], types, initial)
            # A second independent pass context must not reset inter-op threads
            # after actual Torch work, or change the fixed arithmetic outputs.
            text._configure(1)
            actual_weights = TracedWeights(model, args)
            actual = prefix.prefill(actual_weights, ids, positions, folder,
                binding={'case': 'canonical-archive'}, kernel=self.kernels[threads],
                query_byte_budget=65536, initial_hidden=initial, token_types=types, capture_positions=[length])
            np.testing.assert_array_equal(self.read_rows(actual, len(positions)).view('<u4'), expected.view('<u4'))
            self.assertEqual(actual['initial']['hash_ids_i64_sha256'], hashes)
            for name, value in caches.items():
                self.assertEqual(actual['layers'][-1]['outputs'][name], value)
            for key in actual_weights.trace:
                dim = 0 if key[1] == 'gate' else 1
                self.assertEqual(tensor_sha(torch.cat(actual_weights.trace[key], dim)),
                                 tensor_sha(torch.cat(expected_weights.trace[key], dim)), key)
            for layer in range(args.n_layers):
                manifest = json.loads((Path(folder) / 'layers' / f'{layer:02}' / 'manifest.json').read_text())
                self.assertEqual(manifest['next_layer'], layer + 1)
                self.assertEqual(len(manifest['trace']), layer + 1)
                self.assertEqual(manifest['tensors']['residual']['shape'], [1, length, args.hc_mult, args.dim])
            self.assertEqual(len(list((Path(folder) / actual['captures']).glob('*.safetensors'))), args.n_layers * 2)
            class NoBlockReplay(TinyWeights):
                def block(self, layer, layout):
                    raise AssertionError('completed archive replayed a model block')
            rescored = prefix.prefill(NoBlockReplay(model, args), ids, positions, folder,
                binding={'case': 'canonical-archive'}, kernel=self.kernels[threads],
                query_byte_budget=65536, initial_hidden=initial, token_types=types)
            self.assertEqual(actual['logits_f32_sha256'], rescored['logits_f32_sha256'])

    def test_empty_compressed_banks_and_small_pruning_trajectory_match_serial(self):
        self.compare(1, 1)
        self.compare(13, 8)

    def test_all_traced_sites_routes_and_ring_boundaries_match_scalar(self):
        self.compare(259, 8)

    def test_image_hash_reset_and_vl_routing_survive_archived_prefix(self):
        self.compare(131, 8, image=True)

    def pause_after_candidate(self, folder, model, args, ids):
        requested = [False]
        with self.assertRaises(text.Paused):
            prefix.prefill(BoundaryWeights(model, args, requested), ids, [2, len(ids)], folder,
                binding={'case': 'boundary-stop'}, kernel=self.kernels[8], query_byte_budget=65536,
                stop=lambda: requested[0])
        manifests = sorted((Path(folder) / 'layers').glob('*/manifest.json'))
        self.assertEqual([json.loads(p.read_text())['next_layer'] for p in manifests], [1, 2, 3, 4])
        producer = json.loads(manifests[-1].read_text())
        candidate = producer['runtime']['candidates']['record']
        self.assertTrue((Path(candidate['directory']) / 'manifest.json').is_file())
        return producer

    def test_boundary_stop_publishes_complete_producer_and_reopens_for_consumers(self):
        ids = list(range(13))
        with tempfile.TemporaryDirectory() as folder, reference(SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            args = _args(model)
            expected, _, _ = _serial(TinyWeights(model, args), ids, [2, len(ids)], self.kernels[1])
            self.pause_after_candidate(folder, model, args, ids)
            resumed = prefix.prefill(TinyWeights(model, args), ids, [2, len(ids)], folder,
                binding={'case': 'boundary-stop'}, kernel=self.kernels[8], query_byte_budget=65536)
            np.testing.assert_array_equal(self.read_rows(resumed, 2).view('<u4'), expected.view('<u4'))
            self.assertEqual(len(resumed['layers']), 6)

    def test_changed_execution_or_corrupt_published_archive_never_falls_back(self):
        ids = list(range(13))
        with tempfile.TemporaryDirectory() as folder, reference(SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            args = _args(model)
            producer = self.pause_after_candidate(folder, model, args, ids)
            with self.assertRaisesRegex(ValueError, 'binding mismatch'):
                prefix.prefill(TinyWeights(model, args), ids, [2, len(ids)], folder,
                    binding={'case': 'boundary-stop'}, kernel=self.kernels[8], query_byte_budget=131072)
            manifest_path = Path(folder) / 'layers/03/manifest.json'
            original_manifest = manifest_path.read_bytes()
            producer['runtime']['kv_owner'] = 1
            manifest_path.write_text(json.dumps(producer))
            with self.assertRaisesRegex(ValueError, 'owner does not match'):
                prefix.prefill(TinyWeights(model, args), ids, [2, len(ids)], folder,
                    binding={'case': 'boundary-stop'}, kernel=self.kernels[8], query_byte_budget=65536)
            manifest_path.write_bytes(original_manifest)
            active = Path(folder) / 'layers/03' / producer['state']['file']
            with active.open('r+b') as stream:
                stream.seek(-1, 2)
                byte = stream.read(1)
                stream.seek(-1, 2)
                stream.write(bytes([byte[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                prefix.prefill(TinyWeights(model, args), ids, [2, len(ids)], folder,
                    binding={'case': 'boundary-stop'}, kernel=self.kernels[8], query_byte_budget=65536)


if __name__ == '__main__':
    unittest.main()

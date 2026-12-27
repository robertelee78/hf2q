"""Tiny original-source prefix/checkpoint consumers, not real-model acceptance."""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from adr066_m2_oracle import batch, prefix, text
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


class ScalarProducerWeights(TinyWeights):
    """Read completed logical producer rows from independent scalar forwards."""
    def __init__(self, model, args, length):
        super().__init__(model, args)
        self.length = length
        self.producers, self.candidate_rows = {}, []

    def block(self, layer, layout):
        block = super().block(layer, layout)
        topk_rows = []

        def capture(module, inputs, output):
            position = inputs[1]
            shared = self.model.shared_attn
            owners = [source for source in self.args.index_source_layers if source <= layer]
            if owners:
                ratio = self.args.compress_ratios[owners[-1]]
                width = min(self.args.index_topk, self.length // ratio)
                row = torch.full((1, 1, width), -1, dtype=torch.int32)
                original = shared.topk_idxs
                offset = 1 if position == 0 else self.args.window_size
                row[:, :, :original.shape[-1]] = torch.where(
                    original < 0, original, original - offset + self.length)
                topk_rows.append(row)
            if layer == self.args.candidate_source_layer:
                ratio = self.args.compress_ratios[layer]
                width = self.length // ratio
                visible = (position + 1) // ratio
                row = torch.zeros((1, 1, width), dtype=torch.bool)
                row[:, :, :visible] = shared.candidates
                # Original scalar masks omit the pinned partial block's future
                # bits. Preserve those bits when expressing the full-key row.
                if visible and row[0, 0, visible - 1]:
                    end = min(width, ((visible - 1) // self.args.candidate_block_size + 1) *
                              self.args.candidate_block_size)
                    row[:, :, visible:end] = True
                self.candidate_rows.append(row)
            if position + 1 != self.length:
                return
            values = {}
            owners = [source for source in self.args.kv_source_layers if source <= layer]
            if owners:
                width = self.length // self.args.compress_ratios[owners[-1]]
                for name in ('compress_kv', 'index_k'):
                    values[name] = tensor_sha(getattr(shared, name)[:, :width])
            if topk_rows:
                values['topk_idxs'] = tensor_sha(torch.cat(topk_rows, dim=1))
            self.producers[layer] = values

        block.register_forward_hook(capture)
        return block


class CohortWeights(TinyWeights):
    def __init__(self, model, args):
        super().__init__(model, args)
        self.decoded, self.forwards, self.heads = [], [], 0
        self.resident = None

    def block(self, layer, layout):
        if self.resident is not None:
            raise AssertionError('two resident source blocks')
        block = super().block(layer, layout)
        self.decoded.append(layer)
        self.resident = layer

        def observe(module, inputs, output):
            if self.resident != layer:
                raise AssertionError('resident block/expert cache released between passes')
            self.forwards.append((layer, inputs[0].shape[1]))

        block.register_forward_hook(observe)
        return block

    def release_block(self):
        self.resident = None

    def head(self):
        self.heads += 1
        return super().head()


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
            actual = prefix.prefill(actual_weights, [prefix.PrefixInput(
                ids, positions, folder, {'case': 'canonical-archive'}, args.max_seq_len,
                initial_hidden=initial, token_types=types, capture_positions=[length])],
                kernel=self.kernels[threads], query_byte_budget=65536)[0]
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
            rescored = prefix.prefill(NoBlockReplay(model, args), [prefix.PrefixInput(
                ids, positions, folder, {'case': 'canonical-archive'}, args.max_seq_len,
                initial_hidden=initial, token_types=types)],
                kernel=self.kernels[threads], query_byte_budget=65536)[0]
            self.assertEqual(actual['logits_f32_sha256'], rescored['logits_f32_sha256'])

    def test_empty_compressed_banks_and_small_pruning_trajectory_match_serial(self):
        self.compare(1, 1)
        self.compare(13, 8)

    def test_all_traced_sites_routes_and_ring_boundaries_match_scalar(self):
        self.compare(259, 8)

    def test_image_hash_reset_and_vl_routing_survive_archived_prefix(self):
        self.compare(131, 8, image=True)

    def cohort_inputs(self, folder, model):
        physical = replace(_args(model), max_seq_len=32)
        requests, controls = [], []
        for index, (length, context) in enumerate(((13, 17), (9, 21))):
            ids = [(p * (7 + index * 4) + 3 + index) % 64 for p in range(length)]
            positions = [1, 2, length - 1, length]
            types, initial = None, None
            logical = replace(physical, max_seq_len=context)
            weights = ScalarProducerWeights(model, logical, length)
            if index == 0:
                types = torch.full((1, length), -1, dtype=torch.int64)
                types[:, 3:6] = torch.tensor([0, 1, 3])
                initial = weights.embedding()(torch.tensor([ids])).detach()
                initial[:, 3:6].add_(0.5)
            rows, hashes, _ = _serial(weights, ids, positions, self.kernels[1], types, initial)
            controls.append(dict(rows=rows, hashes=hashes, producers=weights.producers,
                                 candidates=torch.cat(weights.candidate_rows, dim=1)))
            requests.append(prefix.PrefixInput(ids, positions, Path(folder) / str(index),
                {'case': f'independent-{index}'}, context, capture_positions=(length,),
                initial_hidden=initial, token_types=types))
        return physical, requests, controls

    def assert_cohort_result(self, result, request, control):
        np.testing.assert_array_equal(
            self.read_rows(result, len(request.positions)).view('<u4'), control['rows'].view('<u4'))
        self.assertEqual(result['initial']['hash_ids_i64_sha256'], control['hashes'])
        self.assertEqual(result['execution']['model_args']['max_seq_len'], request.context)
        self.assertEqual(result['execution']['physical_max_seq_len'], 32)
        for layer, expected in control['producers'].items():
            for name, digest in expected.items():
                self.assertEqual(result['layers'][layer]['outputs'][name], digest, (layer, name))
        manifest = json.loads((request.directory / 'layers/03/manifest.json').read_text())
        record = manifest['runtime']['candidates']['record']
        with ExitStack() as resources:
            candidates = batch.CandidateRows.open(record, resources)
            actual = candidates(0, len(request.ids), len(request.ids))
            self.assertEqual(tensor_sha(actual), tensor_sha(control['candidates']))
        captures = request.directory / result['captures']
        self.assertEqual(len(list(captures.glob('*.safetensors'))), 12)

    def test_two_independent_logical_contexts_share_blocks_without_cache_or_image_leaks(self):
        for order in ((0, 1), (1, 0)):
            with self.subTest(order=order), tempfile.TemporaryDirectory() as folder, reference(
                    SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
                physical, requests, controls = self.cohort_inputs(folder, model)
                shared = model.shared_attn
                weights = CohortWeights(model, physical)
                publications, completed = [], []

                def on_layer(index, next_layer):
                    request = requests[order[index]]
                    manifest = json.loads((request.directory / 'layers' /
                                           f'{next_layer - 1:02}' / 'manifest.json').read_text())
                    self.assertEqual(manifest['next_layer'], next_layer)
                    publications.append((index, next_layer))

                def on_result(index, result):
                    self.assert_cohort_result(result, requests[order[index]], controls[order[index]])
                    completed.append(index)

                results = prefix.prefill(weights, [requests[index] for index in order],
                    kernel=self.kernels[8], query_byte_budget=65536, on_layer=on_layer, on_result=on_result)
                self.assertEqual(weights.decoded, list(range(physical.n_layers)))
                self.assertEqual(weights.forwards, [(layer, len(requests[index].ids))
                    for layer in range(physical.n_layers) for index in order])
                self.assertEqual(weights.heads, 1)
                self.assertEqual(publications, [(index, layer + 1)
                    for layer in range(physical.n_layers) for index in range(2)])
                self.assertEqual(completed, [0, 1])
                for index, result in zip(order, results):
                    self.assert_cohort_result(result, requests[index], controls[index])
                self.assertIs(model.shared_attn, shared)
                self.assertTrue(all(getattr(shared, name) is None for name in text._SHARED))
                self.assertIsNone(weights.resident)

    def test_stop_after_first_producer_resumes_uneven_passes_without_replay(self):
        with tempfile.TemporaryDirectory() as folder, reference(
                SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            physical, requests, controls = self.cohort_inputs(folder, model)
            shared = model.shared_attn
            requested = [False]
            weights = CohortWeights(model, physical)

            def on_layer(index, next_layer):
                if (index, next_layer) == (0, 4):
                    requested[0] = True

            with self.assertRaises(text.Paused):
                prefix.prefill(weights, requests, kernel=self.kernels[8], query_byte_budget=65536,
                    stop=lambda: requested[0], on_layer=on_layer)
            self.assertEqual(weights.forwards, [(layer, len(request.ids))
                for layer in range(3) for request in requests] + [(3, len(requests[0].ids))])
            self.assertIs(model.shared_attn, shared)
            self.assertTrue(all(getattr(shared, name) is None for name in text._SHARED))
            self.assertIsNone(weights.resident)
            producer = requests[0].directory / 'layers/03/manifest.json'
            published = producer.read_bytes()
            self.assertFalse((requests[1].directory / 'layers/03').exists())
            # The interrupted producer stream is already closed and verifiable.
            manifest = json.loads(published)
            with ExitStack() as resources:
                candidates = batch.CandidateRows.open(manifest['runtime']['candidates']['record'], resources)
                self.assertEqual(tensor_sha(candidates(0, 13, 13)), tensor_sha(controls[0]['candidates']))
            resumed_weights = CohortWeights(model, physical)
            completed = []
            results = prefix.prefill(resumed_weights, requests, kernel=self.kernels[8],
                query_byte_budget=65536, on_result=lambda index, result: completed.append(index))
            self.assertEqual(resumed_weights.decoded, [3, 4, 5])
            self.assertEqual(resumed_weights.forwards, [(3, len(requests[1].ids))] +
                [(layer, len(request.ids)) for layer in (4, 5) for request in requests])
            self.assertEqual(resumed_weights.heads, 1)
            self.assertEqual(producer.read_bytes(), published)
            self.assertEqual(completed, [0, 1])
            for result, request, control in zip(results, requests, controls):
                # Resumed diagnostics cover only newly executed layers.
                np.testing.assert_array_equal(
                    self.read_rows(result, len(request.positions)).view('<u4'), control['rows'].view('<u4'))
                self.assertEqual(result['initial']['hash_ids_i64_sha256'], control['hashes'])
                for layer, expected in control['producers'].items():
                    for name, digest in expected.items():
                        self.assertEqual(result['layers'][layer]['outputs'][name], digest, (layer, name))
            self.assertIs(model.shared_attn, shared)
            self.assertTrue(all(getattr(shared, name) is None for name in text._SHARED))
            self.assertIsNone(resumed_weights.resident)

    def test_logical_context_is_enforced_and_physical_capacity_is_bound_on_resume(self):
        with tempfile.TemporaryDirectory() as folder, reference(
                SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            physical = replace(_args(model), max_seq_len=32)
            request = prefix.PrefixInput(list(range(13)), [2, 13], folder, {'case': 'context'}, 12)
            weights = CohortWeights(model, physical)
            with self.assertRaisesRegex(ValueError, 'prefix exceeds oracle context'):
                prefix.prefill(weights, [request], kernel=self.kernels[8], query_byte_budget=65536)
            self.assertEqual(weights.decoded, [])
            with self.assertRaisesRegex(ValueError, 'logical context exceeds physical capacity'):
                prefix.prefill(weights, [replace(request, context=33)],
                    kernel=self.kernels[8], query_byte_budget=65536)
            request = replace(request, context=17)
            prefix.prefill(weights, [request], kernel=self.kernels[8], query_byte_budget=65536)
            for changed_weights, changed_request in (
                    (CohortWeights(model, replace(physical, max_seq_len=40)), request),
                    (CohortWeights(model, physical), replace(request, context=18))):
                with self.assertRaisesRegex(ValueError, 'binding mismatch'):
                    prefix.prefill(changed_weights, [changed_request],
                        kernel=self.kernels[8], query_byte_budget=65536)
                self.assertEqual(changed_weights.decoded, [])

    def pause_after_candidate(self, folder, model, args, ids):
        requested = [False]
        with self.assertRaises(text.Paused):
            prefix.prefill(BoundaryWeights(model, args, requested), [prefix.PrefixInput(
                ids, [2, len(ids)], folder, {'case': 'boundary-stop'}, args.max_seq_len)],
                kernel=self.kernels[8], query_byte_budget=65536, stop=lambda: requested[0])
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
            resumed = prefix.prefill(TinyWeights(model, args), [prefix.PrefixInput(
                ids, [2, len(ids)], folder, {'case': 'boundary-stop'}, args.max_seq_len)],
                kernel=self.kernels[8], query_byte_budget=65536)[0]
            np.testing.assert_array_equal(self.read_rows(resumed, 2).view('<u4'), expected.view('<u4'))
            self.assertEqual(len(resumed['layers']), 6)

    def test_changed_execution_or_corrupt_published_archive_never_falls_back(self):
        ids = list(range(13))
        with tempfile.TemporaryDirectory() as folder, reference(SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            args = _args(model)
            producer = self.pause_after_candidate(folder, model, args, ids)
            with self.assertRaisesRegex(ValueError, 'binding mismatch'):
                prefix.prefill(TinyWeights(model, args), [prefix.PrefixInput(
                    ids, [2, len(ids)], folder, {'case': 'boundary-stop'}, args.max_seq_len)],
                    kernel=self.kernels[8], query_byte_budget=131072)
            manifest_path = Path(folder) / 'layers/03/manifest.json'
            original_manifest = manifest_path.read_bytes()
            producer['runtime']['kv_owner'] = 1
            manifest_path.write_text(json.dumps(producer))
            with self.assertRaisesRegex(ValueError, 'owner does not match'):
                prefix.prefill(TinyWeights(model, args), [prefix.PrefixInput(
                    ids, [2, len(ids)], folder, {'case': 'boundary-stop'}, args.max_seq_len)],
                    kernel=self.kernels[8], query_byte_budget=65536)
            manifest_path.write_bytes(original_manifest)
            active = Path(folder) / 'layers/03' / producer['state']['file']
            with active.open('r+b') as stream:
                stream.seek(-1, 2)
                byte = stream.read(1)
                stream.seek(-1, 2)
                stream.write(bytes([byte[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                prefix.prefill(TinyWeights(model, args), [prefix.PrefixInput(
                    ids, [2, len(ids)], folder, {'case': 'boundary-stop'}, args.max_seq_len)],
                    kernel=self.kernels[8], query_byte_budget=65536)


if __name__ == '__main__':
    unittest.main()

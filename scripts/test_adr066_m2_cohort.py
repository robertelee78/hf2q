"""One-core source trajectories and injected row fault; no real-model acceptance."""
import copy
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import torch
from safetensors.torch import load_file

from adr066_m2_oracle import cohort, prefix, text
from adr066_m2_oracle.compiled import Kernel, build
from adr066_m2_oracle.resume import StateCheckpoint
from adr066_m2_oracle.weights import RoutedExpert
from adr066_oracle.reference import reference
from test_adr066_m2_serial import TinyWeights, _args

SOURCE = os.environ.get('ADR066_OFFICIAL_SOURCE')


class LazyWeights(TinyWeights):
    """Tiny exact operands, loaded through the real uncached RoutedExpert path."""
    def __init__(self, model, args):
        super().__init__(model, args)
        self.loaded, self.blocks = [], []
        self.resident = None
        self._active_layer = None
        self._expert_cache = {}

    def block(self, layer, layout):
        self._active_layer = layer
        self.blocks.append(layer)
        block = super().block(layer, layout)
        for index, original in enumerate(block.ffn.experts):
            def factory(original=original):
                loaded = copy.deepcopy(original)
                # Parameter deepcopy intentionally drops custom attributes;
                # real decoding explicitly binds each source storage class.
                for name, parameter in loaded.named_parameters():
                    parameter._adr066_source_dtype = original.get_parameter(name)._adr066_source_dtype
                return loaded
            block.ffn.experts[index] = RoutedExpert(self, factory, (), {}, layer, index)
        return block

    def _materialize_expert(self, factory, shape, options, layer, index):
        if self.resident is not None and self.resident() is not None:
            raise AssertionError('two decoded experts resident')
        if layer != self._active_layer:
            raise AssertionError('expert outside resident layer')
        value = factory(*shape, **options)
        self.resident = weakref.ref(value)
        self.loaded.append((layer, index))
        return value

    def expert(self, *args):
        raise AssertionError('expert-outer execution populated or used the LRU')

    def release_block(self):
        if self.resident is not None and self.resident() is not None:
            raise AssertionError('decoded expert survived the layer')
        self._active_layer = None


@unittest.skipUnless(SOURCE, 'set ADR066_OFFICIAL_SOURCE to original1214 files')
class ExpertCohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temporary = tempfile.TemporaryDirectory(prefix='adr066-m2-expert-cohort-')
        cls.kernel = Kernel(build(Path(cls.temporary.name) / 'native'), threads=1)

    @classmethod
    def tearDownClass(cls):
        cls.kernel.close()
        cls.temporary.cleanup()

    def requests(self, folder, model):
        args = replace(_args(model), max_seq_len=32)
        result = []
        for index, length in enumerate((13, 9)):
            ids = [(p * (7 + index * 4) + 3 + index) % 64 for p in range(length)]
            types, initial = None, None
            if index == 1:
                types = torch.full((1, length), -1, dtype=torch.int64)
                types[:, 3:6] = torch.tensor([0, 1, 3])
                initial = TinyWeights(model, args).embedding()(torch.tensor([ids])).detach()
                initial[:, 3:6].add_(0.5)
            result.append(prefix.PrefixInput(ids, [1, 2, length - 1, length],
                Path(folder) / str(index), {'case': index}, 21 + index,
                capture_positions=(1, length), initial_hidden=initial, token_types=types))
        return args, result

    def run_prefix(self, weights, requests, *, expert_outer, **options):
        return prefix.prefill(weights, requests, kernel=self.kernel,
                              query_byte_budget=65536, expert_outer=expert_outer, **options)

    def assert_bytes_equal(self, a, b, requests_a, requests_b, *, captures=True):
        for old, new, old_request, new_request in zip(a, b, requests_a, requests_b, strict=True):
            self.assertEqual(Path(old['file']).read_bytes(), Path(new['file']).read_bytes())
            self.assertEqual(old['initial'], new['initial'])
            for la, lb in zip(old['layers'], new['layers'], strict=True):
                self.assertEqual(la['outputs'], lb['outputs'])
                sa = StateCheckpoint(la['archive'], binding=old['execution']).load()
                sb = StateCheckpoint(lb['archive'], binding=new['execution']).load()
                self.assertEqual(sa['next_layer'], sb['next_layer'])
                self.assertEqual(sa['tensors'].keys(), sb['tensors'].keys())
                for name in sa['tensors']:
                    self.assertTrue(torch.equal(sa['tensors'][name].reshape(-1).view(torch.uint8),
                                                sb['tensors'][name].reshape(-1).view(torch.uint8)), name)
            if captures:
                old_dir = old_request.directory / old['captures']
                new_dir = new_request.directory / new['captures']
                names = sorted(p.name for p in old_dir.glob('*.safetensors'))
                self.assertEqual(names, sorted(p.name for p in new_dir.glob('*.safetensors')))
                for name in names:
                    ta, tb = load_file(old_dir / name), load_file(new_dir / name)
                    self.assertEqual(ta.keys(), tb.keys())
                    for key in ta:
                        self.assertTrue(torch.equal(ta[key].reshape(-1).view(torch.uint8),
                                                    tb[key].reshape(-1).view(torch.uint8)))

    def test_all_layer_kinds_image_producers_and_single_expert_residency_are_byte_equal(self):
        with tempfile.TemporaryDirectory() as folder, reference(
                SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            args, old_requests = self.requests(Path(folder) / 'old', model)
            _, new_requests = self.requests(Path(folder) / 'new', model)
            old = self.run_prefix(TinyWeights(model, args), old_requests, expert_outer=False)
            weights = LazyWeights(model, args)
            new = self.run_prefix(weights, new_requests, expert_outer=True)
            self.assert_bytes_equal(old, new, old_requests, new_requests)
            self.assertEqual(len(weights.loaded), len(set(weights.loaded)))
            self.assertTrue(all([index for layer, index in weights.loaded if layer == block] ==
                                sorted(index for layer, index in weights.loaded if layer == block)
                                for block in range(args.n_layers)))
            self.assertTrue(all(getattr(model.shared_attn, name) is None for name in text._SHARED))
            self.assertTrue(all(row['execution']['expert_schedule'] == 'expert-outer-v1' for row in new))

    def test_uneven_published_producer_resumes_without_finished_layer_replay(self):
        with tempfile.TemporaryDirectory() as folder, reference(
                SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            args, control_requests = self.requests(Path(folder) / 'control', model)
            _, requests = self.requests(Path(folder) / 'resume', model)
            control = self.run_prefix(LazyWeights(model, args), control_requests, expert_outer=True)
            stopped = [False]
            def on_layer(index, next_layer):
                if (index, next_layer) == (0, 4):
                    stopped[0] = True
            with self.assertRaises(text.Paused):
                self.run_prefix(LazyWeights(model, args), requests, expert_outer=True,
                                on_layer=on_layer, stop=lambda: stopped[0])
            published = requests[0].directory / 'layers/03/manifest.json'
            before = published.read_bytes()
            resumed_weights = LazyWeights(model, args)
            resumed = self.run_prefix(resumed_weights, requests, expert_outer=True)
            self.assertEqual(resumed_weights.blocks, [3, 4, 5])
            self.assertEqual(before, published.read_bytes())
            self.assert_bytes_equal(control, resumed, control_requests, requests, captures=False)

    def test_real_comparison_detects_a_shifted_selected_row_group(self):
        with tempfile.TemporaryDirectory() as folder, reference(
                SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            args, control_requests = self.requests(Path(folder) / 'control', model)
            _, bad_requests = self.requests(Path(folder) / 'fault', model)
            control = self.run_prefix(TinyWeights(model, args), control_requests, expert_outer=False)
            original = cohort._accumulate
            def shifted(expert, prepared, index):
                x = prepared.x
                prepared.x = torch.roll(x, 1, 0)
                try:
                    original(expert, prepared, index)
                finally:
                    prepared.x = x
            with patch.object(cohort, '_accumulate', shifted):
                bad = self.run_prefix(LazyWeights(model, args), bad_requests, expert_outer=True)
            with self.assertRaises(AssertionError):
                self.assert_bytes_equal(control, bad, control_requests, bad_requests)


if __name__ == '__main__':
    unittest.main()

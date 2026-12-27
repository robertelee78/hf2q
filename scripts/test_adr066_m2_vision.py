"""Seconds-only CPU proofs with synthetic operands, NOT real-weight ViT acceptance.

Set ADR066_OFFICIAL1214_SOURCE to the authenticated flat original source directory.
No GPU, LLM, network, tokenizer, or model-sized forward is used.
"""
from dataclasses import replace
import hashlib
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from adr066_m2_oracle.vision import OfficialSource, FrozenImage, Projector, _bind, _prepare
from adr066_m2_projector import ProjectorEntry, ProjectorReader
from test_adr066_m2_projector import write_fixture


SOURCE = os.environ.get('ADR066_OFFICIAL1214_SOURCE')


def png(width, height):
    buffer = io.BytesIO()
    pixels = bytes((index * 37 + 11) % 256 for index in range(width * height * 3))
    Image.frombytes('RGB', (width, height), pixels).save(buffer, format='PNG')
    return buffer.getvalue()


def frozen(start, stop, data):
    return FrozenImage(start, stop, data, hashlib.sha256(data).hexdigest())


class MiniReader:
    """Explicit miniature fixture, not a production ProjectorReader identity."""
    def __init__(self, module):
        self.entries, self.values, self.calls = {}, {}, []
        self.expected = {}
        for index, (name, parameter) in enumerate(module.named_parameters()):
            shape = tuple(parameter.shape)
            values = (torch.arange(parameter.numel(), dtype=torch.float32).reshape(shape) % 17 - 8) / 50
            if 'norm' in name:
                values += 1.002
            else:
                values += (index + 1) / 256
            # Exercise real F16-to-BF16 load boundaries and F32 norm values.
            if parameter.dtype == torch.bfloat16:
                values = values.to(torch.float16).float()
            self.expected[name] = values.to(parameter.dtype)
            if name.endswith('mlp.w1.weight'):
                pieces = [('gate', values[:shape[0] // 2], 0, 'row_slice'),
                          ('up', values[shape[0] // 2:], values.numel() // 2, 'row_slice')]
            elif name == 'vision.patch_embed.proj.weight':
                pieces = [('patch', values.reshape(shape[0], 3, 2, 2), 0, 'reshape')]
            else:
                pieces = [('whole', values, 0, 'identity')]
            for part, value, offset, transform in pieces:
                key = name + '/' + part
                self.entries[key] = ProjectorEntry(key, tuple(value.shape), 'F32', 0, 0,
                                                   value.numel() * 4, 'synthetic-test-only', name,
                                                   shape, offset, transform)
                self.values[key] = value.numpy().astype('<f4')

    def catalog(self):
        return self.entries

    def decode_rows(self, name, first, count):
        values = self.values[name].reshape(-1, self.entries[name].shape[-1])
        self.calls.append((name, first, count, values.shape[-1]))
        return values[first:first + count].copy()

    def unchanged(self):
        pass

    def provenance(self):
        return {'fixture': 'synthetic-miniature-not-real-weights', 'reads': len(self.calls)}


@unittest.skipUnless(SOURCE, 'set ADR066_OFFICIAL1214_SOURCE to local authenticated sources')
class OriginalVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.source = OfficialSource(SOURCE)
        cls.args = replace(cls.source.args, dim=6, vocab_size=32, image_token_id=31,
                           vision_n_layers=1, vision_dim=8, vision_n_heads=1, vision_inter_dim=5,
                           vision_patch_size=2, vision_downsample_ratio=2,
                           vision_min_pixels=0, vision_max_n_token=32)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def projector(self):
        # Invoke the same binder/wrappers on a deliberately tiny official tower.
        # No real-shaped production constructor or actual checkpoint is run.
        module = self.source._container(self.args)
        reader = MiniReader(module)
        binding = _bind(module, reader, max_parameter_bytes=1 << 20, decode_bytes=128)
        result = object.__new__(Projector)
        result.reader, result.module = reader, module
        result.source, result.args, result.binding = self.source, self.args, binding
        return result, reader

    def prompt(self):
        first, second = png(8, 4), png(4, 6)
        # Original grids: 1x2 => five span positions; 2x1 => six.
        first_types = self.source.image.image_token_types(1, 2).tolist()
        second_types = self.source.image.image_token_types(2, 1).tolist()
        ids = [7, 5] + [31] * 5 + [8] + [31] * 6 + [9]
        types = [-1, -1] + first_types + [-1] + second_types + [-1]
        return ids, types, [frozen(2, 7, first), frozen(8, 14, second)]

    def test_original_source_authentication_and_global_context_do_not_leak(self):
        names = ('vision', 'model', 'image_processor', 'adr066_pinned_model',
                 '_adr066_m2_official_vision', '_adr066_m2_official_image',
                 '_adr066_m2_official_image_methods')
        sentinels = {name: object() for name in names}
        old_dtype, old_device = torch.get_default_dtype(), torch.get_default_device()
        with patch.dict(sys.modules, sentinels):
            try:
                torch.set_default_dtype(torch.float64)
                source = OfficialSource(SOURCE)
                module = source._container(self.args)
                self.assertEqual(torch.get_default_dtype(), torch.float64)
                self.assertEqual(torch.get_default_device(), old_device)
                self.assertTrue(all(sys.modules[name] is sentinels[name] for name in names))
                self.assertEqual(module.vision.norm.weight.dtype, torch.float32)
                self.assertEqual(module.aligner.w1.weight.dtype, torch.bfloat16)
                self.assertFalse(hasattr(module, 'embed'))
                self.assertFalse(hasattr(module, 'layers'))
                points = source.provenance['entry_points']
                self.assertEqual(set(points), {'Transformer.encode_image', 'Transformer.merge_image_embeddings'})
                for entry in points.values():
                    self.assertEqual(len(entry['source_sha256']), 64)
                    self.assertEqual(len(entry['ast_sha256']), 64)
            finally:
                torch.set_default_dtype(old_dtype)
        with tempfile.TemporaryDirectory() as root:
            for name in ('vision.py', 'model.py', 'image_processor.py', 'config.json'):
                shutil.copyfile(Path(SOURCE) / name, Path(root) / name)
            with (Path(root) / 'vision.py').open('ab') as target:
                target.write(b'\n')
            with self.assertRaisesRegex(ValueError, 'unauthenticated official source: vision.py'):
                OfficialSource(root)

    def test_binder_places_patch_order_fused_halves_and_original_dtypes_with_bounded_reads(self):
        projector, reader = self.projector()
        self.assertGreater(len(reader.calls), len(reader.entries))
        self.assertTrue(all(count * width * 4 <= 128 for _, _, count, width in reader.calls))
        for name, parameter in projector.module.named_parameters():
            self.assertEqual(parameter.dtype, torch.float32 if 'norm' in name else torch.bfloat16)
            self.assertEqual(parameter.device.type, 'cpu')
            self.assertFalse(parameter.requires_grad)
            torch.testing.assert_close(parameter, reader.expected[name], rtol=0, atol=0)
        mlp = projector.module.vision.blocks[0].mlp
        x = torch.arange(16, dtype=torch.bfloat16).reshape(2, 8) / 7
        gate, up = F.linear(x, reader.expected['vision.blocks.0.mlp.w1.weight']).chunk(2, dim=-1)
        expected = F.linear(F.silu(gate) * up, reader.expected['vision.blocks.0.mlp.w2.weight'])
        torch.testing.assert_close(mlp(x), expected, rtol=0, atol=0)
        module = self.source._container(self.args)
        for budget, decode, message in [(1, 128, 'resident'), (1 << 20, 1, 'row exceeds'),
                                        (1 << 20, (64 << 20) + 1, 'transport budget')]:
            reader = MiniReader(module)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                _bind(module, reader, max_parameter_bytes=budget, decode_bytes=decode)
            self.assertEqual(reader.calls, [])
        reader = MiniReader(module)
        name = next(key for key in reader.entries if key.endswith('/up'))
        reader.entries[name] = replace(reader.entries[name], official_element_offset=0)
        with self.assertRaisesRegex(ValueError, 'shape/gap/overlap'):
            _bind(module, reader, max_parameter_bytes=1 << 20)
        self.assertEqual(reader.calls, [])

    def test_original_pixels_encode_and_merge_preserve_native_span_positions_and_text(self):
        projector, reader = self.projector()
        ids, types, spans = self.prompt()
        with patch.object(self.source.image, 'urlopen', side_effect=AssertionError('network forbidden')):
            prepared = _prepare(self.source, self.args, ids, types, spans)
        self.assertEqual(prepared.input_ids.tolist(), [ids])
        self.assertEqual(prepared.token_types.tolist(), [types])
        for span, image in zip(spans, prepared.images):
            patches, nh, nw, _, _ = self.source.image.load_image({'data': span.data}, self.args)
            self.assertEqual((nh, nw), (image.n_vit_h, image.n_vit_w))
            self.assertTrue(torch.equal(patches, image.patches))
        # Independent direct original modules loaded from fixture reference
        # tensors; no binder, full Transformer, fake image vectors or GPU.
        reference = self.source._container(self.args).to_empty(device='cpu')
        reference.load_state_dict(reader.expected)
        expected_features = tuple(reference.encode_image(image.patches, image.n_vit_h, image.n_vit_w)
                                  for image in prepared.images)
        for actual, expected in zip(projector.encode(prepared), expected_features):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertTrue(actual.isfinite().all().item())
        # These are actual tiny nn.Embedding lookups; the original merge replaces
        # the image slots, leaving only the supplied text lookups untouched.
        embedding = nn.Embedding(self.args.vocab_size, self.args.dim, dtype=torch.bfloat16)
        with torch.no_grad():
            embedding.weight.copy_(torch.arange(32 * 6).reshape(32, 6) / 64)
        hidden = embedding(prepared.input_ids).detach()
        expected, before = hidden.clone(), hidden.clone()
        for image, features in zip(prepared.images, expected_features):
            target = expected[0, image.start:image.start + image.types.numel()]
            for kind, name in [(0, 'image_start'), (2, 'image_newline'), (3, 'image_end')]:
                target[image.types == kind] = reader.expected[name]
            target[image.types == 1] = features
        merged, proof = projector.merge(prepared, hidden)
        self.assertIs(merged, hidden)
        torch.testing.assert_close(merged, expected, rtol=0, atol=0)
        torch.testing.assert_close(merged[0, torch.tensor(types) == -1],
                                   before[0, torch.tensor(types) == -1], rtol=0, atol=0)
        self.assertEqual([entry['start'] for entry in proof['inputs']['images']], [2, 8])
        self.assertEqual(proof['reader']['fixture'], 'synthetic-miniature-not-real-weights')
        self.assertIn('merged_embeddings', proof)
        with self.assertRaisesRegex(ValueError, 'CPU BF16'):
            projector.merge(prepared, hidden.float())
        prepared.images[0].patches[0, 0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            projector.encode(prepared)

    def test_native_span_shape_count_type_order_and_byte_failures_are_not_repaired(self):
        ids, types, spans = self.prompt()
        bad_types = types.copy()
        bad_types[3], bad_types[5] = bad_types[5], bad_types[3]
        bad_ids = ids.copy()
        bad_ids[3] = 4
        cases = [(ids, types[:-1], spans, 'shape'),
                 (ids, types, [replace(spans[0], stop=6), spans[1]], 'token count'),
                 (ids, bad_types, spans, 'token type/reading order'),
                 (bad_ids, types, spans, 'span token IDs'),
                 (ids, types, spans[::-1], 'position/order/overlap'),
                 (ids, types, [replace(spans[0], sha256='0' * 64), spans[1]], 'byte identity'),
                 (ids, types, [replace(spans[0], start=True), spans[1]], 'position/order/overlap'),
                 (ids, [0] + types[1:], spans, 'text positions'),
                 (ids, types, spans[:1], 'trailing text'),
                 (ids, types, [], 'ordered frozen')]
        for native_ids, native_types, native_spans, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                _prepare(self.source, self.args, native_ids, native_types, native_spans)


class PhysicalReaderPlacementTests(unittest.TestCase):
    def test_real_reader_sparse_patch_and_gate_up_domains_bind_without_permutation(self):
        # Full real-sized sparse wire header, but only three selected domains;
        # no real model operands or forward arithmetic are claimed by this test.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root).resolve() / 'synthetic.gguf'
            base, offsets, _, size = write_fixture(path)
            patch_values = np.arange(588, dtype='<f4') / 64
            with path.open('r+b') as target:
                target.seek(base + offsets['v.patch_embd.weight'] + 588 * 4)
                target.write(patch_values.tobytes())
                for half, bits in [('gate', 0x4010), ('up', 0xc060)]:
                    target.seek(base + offsets[f'v.blk.0.ffn_{half}.weight'] + 1024 * 2)
                    target.write(np.full(1024, bits, dtype='<u2').tobytes())
            with torch.device('meta'):
                module = nn.Module()
                module.vision = nn.Module()
                module.vision.patch_embed = nn.Module()
                module.vision.patch_embed.proj = nn.Linear(588, 1024, bias=False, dtype=torch.bfloat16)
                module.vision.blocks = nn.ModuleList([nn.Module()])
                module.vision.blocks[0].mlp = nn.Module()
                module.vision.blocks[0].mlp.w1 = nn.Linear(1024, 5632, bias=False, dtype=torch.bfloat16)
            with ProjectorReader(path, expected_sha256='0' * 64, expected_bytes=size) as reader:
                names = {'v.patch_embd.weight', 'v.blk.0.ffn_gate.weight', 'v.blk.0.ffn_up.weight'}
                subset = SimpleNamespace(catalog=lambda: {key: entry for key, entry in reader.catalog().items()
                                                          if key in names},
                                         decode_rows=reader.decode_rows, unchanged=reader.unchanged)
                report = _bind(module, subset, max_parameter_bytes=16 << 20, decode_bytes=128 << 10)
                torch.testing.assert_close(module.vision.patch_embed.proj.weight[1],
                                           torch.from_numpy(patch_values).to(torch.bfloat16), rtol=0, atol=0)
                self.assertTrue((module.vision.blocks[0].mlp.w1.weight[1] == 2.25).all().item())
                self.assertTrue((module.vision.blocks[0].mlp.w1.weight[2817] == -3.5).all().item())
                self.assertEqual(report['decoded_transport_bytes'], 128 << 10)
                self.assertFalse(reader.provenance()['full_payload_sha256_verified'])


if __name__ == '__main__':
    unittest.main()

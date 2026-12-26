"""Tiny source trajectories, not trained-weight or M2 acceptance evidence."""
from contextlib import ExitStack
import copy
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from adr066_m2_oracle import arithmetic, batch, text
from adr066_m2_oracle.compiled import Kernel, build
from adr066_m2_oracle.stream import SelectionStream
from adr066_oracle.graft_donor import tensor_sha
from adr066_oracle.reference import reference
from test_adr066_m2_serial import TinyWeights, _args, _serial

SOURCE = os.environ.get('ADR066_OFFICIAL_SOURCE')


class TracedWeights(TinyWeights):
    def __init__(self, model, args):
        super().__init__(model, args)
        self.trace = {}

    def block(self, layer, layout):
        block = super().block(layer, layout)

        def capture(name):
            def hook(module, inputs, output):
                values = output if isinstance(output, tuple) else (output,)
                for i, value in enumerate(values):
                    self.trace.setdefault((layer, name, i), []).append(value.detach().clone())
            return hook

        block.register_forward_hook(capture('block'))
        block.ffn.gate.register_forward_hook(capture('gate'))
        block.attn_norm.register_forward_hook(capture('attn_norm'))
        block.ffn_norm.register_forward_hook(capture('ffn_norm'))
        return block


@torch.inference_mode()
def prefix(weights, ids, kernel, directory, query_rows, types=None, initial=None):
    model, args = weights.model, weights.args
    for name in text._SHARED:
        setattr(model.shared_attn, name, None)
    tokens = torch.tensor([ids], dtype=torch.int64)
    mask = None if types is None else types >= 0
    layout = model.EngramLayout.from_args(args)
    state = model.NgramHashState(args, layout, None)
    state.cache.zero_()
    hashes = state(tokens, 0, None if mask is None else ~mask)
    value = weights.embedding()(tokens) if initial is None else initial
    hidden = value.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
    mix = model.make_identity_pre_mix(hidden, args.hc_mult)
    plans = []
    with ExitStack() as resources, arithmetic.arithmetic(model, kernel):
        for layer in range(args.n_layers):
            block = weights.block(layer, layout)
            batch.bind_attention(block.attn, model, args)
            indexer = block.attn.indexer
            if indexer is not None:
                width = len(ids) // indexer.compress_ratio
                heads = args.index_n_heads
                size = indexer.candidate_block_size if indexer.is_candidate_source else 1
                padded = ((width + size - 1) // size) * size
                unit = (4 * heads + 48) * width + 8 * padded + 32 * (padded // size) + 64
                batch.bind_indexer(indexer, model, kernel=kernel,
                    query_byte_budget=unit * query_rows, resources=resources,
                    candidate_directory=Path(directory) / f'candidate-{layer}', binding={'layer': layer})
            if block.engram is not None:
                hidden = block.engram(hidden, hashes[:, :, block.engram.layer_hash_index],
                                      None if mask is None else ~mask)
            hidden, mix = block(hidden, 0, mix, mask)
            if indexer is not None:
                plans.append(indexer._adr066_query_plan)
        norm, head = weights.head()
        rows = head(norm(block.hc_pre(hidden, mix)), full_logits=True)[0].float().numpy()
        caches = {name: tensor_sha(getattr(model.shared_attn, name)[:, :len(ids)])
                  for name in ('compress_kv', 'index_k')}
    return rows, tensor_sha(hashes), caches, plans


@unittest.skipUnless(SOURCE, 'set ADR066_OFFICIAL_SOURCE to authenticated original1214 files')
class CanonicalPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory(prefix='adr066-m2-batch-')
        library = build(Path(cls.directory.name) / 'native')
        cls.kernels = {n: Kernel(library, threads=n) for n in (1, 8)}

    @classmethod
    def tearDownClass(cls):
        for kernel in cls.kernels.values():
            kernel.close()
        cls.directory.cleanup()

    def compare(self, length, threads, query_rows, image=False):
        ids = [(p * 7 + 3) % 64 for p in range(length)]
        with tempfile.TemporaryDirectory() as directory, reference(SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            args = _args(model)
            args.window_size, args.max_seq_len = 128, length + 8
            expected_weights = TracedWeights(model, args)
            types, initial = None, None
            if image:
                # Explicit synthetic image-span rows exercise VL routing and
                # Engram reset only; real projector proof is a separate test.
                types = torch.full((1, length), -1, dtype=torch.int64)
                types[:, 63:66] = torch.tensor([0, 1, 3])
                initial = expected_weights.embedding()(torch.tensor([ids])).detach()
                initial[:, 63:66].add_(0.5)
            expected = _serial(expected_weights, ids, range(1, length + 1), self.kernels[1], types, initial)
            actual_weights = TracedWeights(model, args)
            actual = prefix(actual_weights, ids, self.kernels[threads], directory, query_rows, types, initial)
            np.testing.assert_array_equal(actual[0].view('<u4'), expected[0].view('<u4'))
            self.assertEqual(actual[1:3], expected[1:3])
            self.assertEqual(actual_weights.trace.keys(), expected_weights.trace.keys())
            for key in actual_weights.trace:
                dim = 0 if key[1] == 'gate' else 1
                a = torch.cat(actual_weights.trace[key], dim=dim)
                b = torch.cat(expected_weights.trace[key], dim=dim)
                self.assertEqual(tensor_sha(a), tensor_sha(b), key)
            self.assertTrue(all(plan['query_rows'] == query_rows for plan in actual[3]))
            self.assertTrue(all(plan['query_count'] == length for plan in actual[3]))

    def test_source_blocks_routes_and_end_caches_match_through_second_ring_wrap(self):
        # Includes 63/64/65, 126/127/128/129 and 254/255/256/257.
        self.compare(259, 1, 31)
        self.compare(259, 8, 64)

    def test_masked_span_keeps_vl_routing_and_engram_reset_across_tile_boundary(self):
        self.compare(131, 8, 31, image=True)

    def test_full_candidate_rows_reopen_preserves_future_partial_block_bits(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as resources:
            directory = Path(folder) / 'producer'
            stream = resources.enter_context(SelectionStream.create(directory, length=3, topk=2,
                ratio=1, has_candidates=True, binding={'producer': 3}, candidate_width='full'))
            masks = torch.tensor([[[True, True, False], [True, True, False], [False, False, True]]])
            for p in range(3):
                ids = torch.arange(min(2, p + 1), dtype=torch.int32).reshape(1, 1, -1)
                stream.write(p, ids, masks[:, p:p + 1])
            rows = batch.CandidateRows(stream, directory, {'producer': 3}, 3, 3, stream.finalize())
            record = rows.record()
            reopened = batch.CandidateRows.open(record, resources)
            self.assertTrue(torch.equal(reopened(0, 2, 3), masks[:, :2]))
            observed = reopened(0, 1, 3)
            observed.zero_()
            self.assertTrue(torch.equal(reopened(0, 1, 3), masks[:, :1]))
            changed = copy.deepcopy(record)
            changed['manifest']['candidate_width'] = 'visible'
            with self.assertRaisesRegex(ValueError, 'record geometry'):
                batch.CandidateRows.open(changed, resources)
            with self.assertRaisesRegex(ValueError, 'geometry'):
                reopened(0, 1, 2)


if __name__ == '__main__':
    unittest.main()

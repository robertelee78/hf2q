"""Tiny native-core/source-tail checks; no model weights or real M2 pruning claim."""
import ast
import copy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from adr066_m2_oracle.compiled import Kernel, build
from adr066_m2_oracle.index import RowBlock, iter_rows, query_rows_for_budget
from adr066_oracle import kernels
from adr066_oracle.reference import locked_sources


REFERENCE = Path(os.environ.get('ADR066_REFERENCE',
    '/opt/hf2q-worktrees/.evidence/max273-resumed-20261225/official1214-reference'))


def source_functions():
    # Authenticate the complete locked inventory before compiling these exact
    # source AST nodes. No model import, binding, shared-state mutation or weights.
    locked_sources(REFERENCE)
    tree = ast.parse((REFERENCE / 'model.py').read_text())
    selector = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'select_candidate_blocks')
    indexer = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == 'Indexer')
    forward = next(node for node in indexer.body
                   if isinstance(node, ast.FunctionDef) and node.name == 'forward')
    first = next(i for i, node in enumerate(forward.body)
                 if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and
                    target.id == 'index_score' for target in node.targets))
    wrapper = ast.parse('def source_tail(self, q, index_k, weights, start_pos, offset, shared_attn):\n'
                        '    x = q\n'
                        '    seqlen = q.shape[1]\n'
                        '    ratio = self.compress_ratio\n'
                        '    end_pos = start_pos + seqlen\n').body[0]
    wrapper.body.extend(copy.deepcopy(forward.body[first:]))
    namespace = {'torch': torch, 'F': F, 'world_size': 1}
    module = ast.fix_missing_locations(ast.Module(body=[selector, wrapper], type_ignores=[]))
    exec(compile(module, str(REFERENCE / 'model.py'), 'exec'), namespace)
    return SimpleNamespace(select_candidate_blocks=namespace['select_candidate_blocks'],
                           source_tail=namespace['source_tail'])


def config(ratio=1, role='none', topk=3):
    return SimpleNamespace(compress_ratio=ratio, index_topk=topk,
                           is_candidate_source=role == 'producer', uses_candidates=role == 'consumer',
                           candidate_topk_blocks=1, candidate_block_size=2)


def operands(length, ratio, start_pos=0):
    width = (start_pos + length) // ratio
    values = torch.tensor([-3., -1.5, -.5, 0., .5, 1., 1.5, 2., 4., 6.], dtype=torch.bfloat16)
    q = values[(torch.arange(length * 3 * 4) * 7 % len(values))].reshape(1, length, 3, 4)
    k = values[(torch.arange(width * 4) * 3 % len(values))].reshape(1, width, 4)
    w = values[(torch.arange(length * 3) * 9 % len(values))].reshape(1, length, 3)
    return q, k, w


def collect(indexer, model, q, k, w, kernel, rows, *, start_pos=0, candidates=None, offset=11):
    stages = {}
    spans = []

    def observer(stage, first, stop, value):
        stages.setdefault(stage, []).append(value.clone())
        spans.append((stage, first, stop))

    blocks = list(iter_rows(indexer, model, q, k, w, start_pos=start_pos, offset=offset,
                            kernel=kernel, query_rows=rows, candidates=candidates, observer=observer))
    joined = {stage: torch.cat(parts, dim=1) for stage, parts in stages.items()}
    return blocks, joined, spans


class IndexSliceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='adr066-index-')
        library = build(Path(cls.directory.name) / 'native')
        cls.native = {n: Kernel(library, threads=n) for n in (1, 8)}
        cls.model = source_functions()

    @classmethod
    def tearDownClass(cls):
        for native in cls.native.values():
            native.close()
        cls.directory.cleanup()

    def assert_bits(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        if actual.dtype == torch.bfloat16:
            actual, expected = actual.view(torch.int16), expected.view(torch.int16)
        self.assertTrue(torch.equal(actual, expected), (actual, expected))

    def expected(self, cfg, q, k, w, *, start_pos=0, candidates=None, offset=11):
        weighted = (torch.einsum('bshd,btd->bsht', q, k).relu_() * w.unsqueeze(-1)).sum(dim=2)
        scores = weighted.clone()
        width = k.shape[1]
        lens = ((torch.arange(1, q.shape[1] + 1) // cfg.compress_ratio).unsqueeze(-1)
                if start_pos == 0 else (start_pos + 1) // cfg.compress_ratio)
        if start_pos == 0:
            scores.masked_fill_(torch.arange(width) >= lens, -torch.inf)
        stages = {'weighted_pre_mask': weighted, 'causal_scores': scores}
        if cfg.is_candidate_source:
            stages['candidates'] = self.model.select_candidate_blocks(
                scores, lens, cfg.candidate_topk_blocks, cfg.candidate_block_size)
        elif cfg.uses_candidates:
            stages['candidates'] = candidates
            stages['masked_scores'] = scores.masked_fill(~candidates, -torch.inf)
        state = SimpleNamespace(candidates=candidates)
        stages['topk'] = self.model.source_tail(cfg, q, k, w, start_pos, offset, state)
        if cfg.is_candidate_source:
            self.assert_bits(state.candidates, stages['candidates'])
        return stages

    def test_full_key_stage_bits_prefix_ratios_threads_and_ragged_chunks(self):
        with kernels.stable_selections():
            for ratio in (1, 2):
                q, k, w = operands(13, ratio)
                source = config(ratio, 'producer')
                source_candidates = self.expected(source, q, k, w)['candidates']
                for role in ('none', 'producer', 'consumer'):
                    cfg = config(ratio, role)
                    candidates = source_candidates if role == 'consumer' else None
                    expected = self.expected(cfg, q, k, w, candidates=candidates)
                    for threads, native in self.native.items():
                        for rows in (13, 1, 5, 4):
                            with self.subTest(ratio=ratio, role=role, threads=threads, rows=rows):
                                calls = []

                                def provide(first, stop, width):
                                    calls.append((first, stop, width))
                                    self.assertEqual(width, k.shape[1])
                                    return candidates[:, first:stop]

                                supplied = provide if role == 'consumer' and rows == 5 else candidates
                                blocks, stages, spans = collect(cfg, self.model, q, k, w, native, rows,
                                                                 candidates=supplied)
                                self.assertEqual(set(stages), set(expected))
                                for stage in expected:
                                    self.assert_bits(stages[stage], expected[stage])
                                self.assertEqual([(b.first, b.stop) for b in blocks],
                                                 [(i, min(i + rows, 13)) for i in range(0, 13, rows)])
                                for block in blocks:
                                    self.assertIsInstance(block, RowBlock)
                                    self.assertEqual(block.topk.dtype, torch.int32)
                                    self.assertEqual(block.topk.shape, (1, block.stop - block.first,
                                                                       min(cfg.index_topk, k.shape[1])))
                                    if role == 'producer':
                                        self.assert_bits(block.candidates,
                                                         expected['candidates'][:, block.first:block.stop])
                                    else:
                                        self.assertIsNone(block.candidates)
                                self.assertTrue(all(stop - first <= rows for _, first, stop in spans))
                                if role == 'consumer' and rows == 5:
                                    self.assertEqual(calls, [(i, min(i + 5, 13), k.shape[1])
                                                             for i in range(0, 13, 5)])

    def test_scalar_decode_preserves_full_absolute_key_domain(self):
        with kernels.stable_selections():
            for ratio in (1, 2):
                q, k, w = operands(1, ratio, start_pos=11)
                for role in ('none', 'producer', 'consumer'):
                    cfg = config(ratio, role)
                    candidates = torch.ones((1, 1, k.shape[1]), dtype=torch.bool)
                    candidates[..., 1::2] = False
                    expected = self.expected(cfg, q, k, w, start_pos=11, candidates=candidates)
                    for native in self.native.values():
                        _, stages, _ = collect(cfg, self.model, q, k, w, native, 5,
                                               start_pos=11, candidates=candidates)
                        for stage in expected:
                            self.assert_bits(stages[stage], expected[stage])

    def test_lower_id_ties_newest_pin_future_drop_and_reachable_reentry(self):
        q = torch.zeros((1, 7, 1, 2), dtype=torch.bfloat16)
        k = torch.zeros((1, 7, 2), dtype=torch.bfloat16)
        w = torch.ones((1, 7, 1), dtype=torch.bfloat16)
        with kernels.stable_selections():
            producer = config(role='producer', topk=4)
            _, stages, _ = collect(producer, self.model, q, k, w, self.native[1], 5)
            mask = stages['candidates']
            self.assertEqual(mask[0, 0].tolist(), [True, True, False, False, False, False, False])
            self.assertEqual(mask[0, -1].tolist(), [False] * 6 + [True])
            consumer = config(role='consumer', topk=4)
            _, result, _ = collect(consumer, self.model, q, k, w, self.native[1], 1, candidates=mask)
            # Stable -inf slots can reenter iff causally reachable: do not
            # impose a new post-topk candidate-membership check.
            self.assertEqual(result['topk'][0, -1].tolist(), [11, 12, 13, 17])
            self.assertEqual(result['topk'][0, 0].tolist(), [11, -1, -1, -1])
            scores = torch.tensor([[[9., 9., 1., -torch.inf, -torch.inf]]], dtype=torch.bfloat16)
            selected = self.model.select_candidate_blocks(scores, 3, 2, 1)
            self.assertEqual(selected.tolist(), [[[True, False, True, False, False]]])
            zero_reach = self.model.select_candidate_blocks(torch.full_like(scores, -torch.inf), 0, 4, 1)
            self.assertFalse(zero_reach.any().item())
            # With fewer slots than finite permitted keys, excluded older keys
            # cannot win merely because their original scores are larger.
            q1 = torch.ones((1, 1, 1, 2), dtype=torch.bfloat16)
            k1 = torch.tensor([[[6., 6.], [1., 1.], [.5, .5]]], dtype=torch.bfloat16)
            keep = torch.tensor([[[False, True, True]]])
            _, out, _ = collect(config(role='consumer', topk=1), self.model, q1, k1,
                                 torch.ones((1, 1, 1), dtype=torch.bfloat16), self.native[8], 1,
                                 start_pos=2, candidates=keep)
            self.assertEqual(out['topk'].item(), 12)

    def test_bf16_weighted_stage_not_fused_into_wider_head_sum(self):
        q = torch.ones((1, 1, 3, 1), dtype=torch.bfloat16)
        k = torch.tensor([[[1.5]]], dtype=torch.bfloat16)
        w = torch.tensor([[[1.0078125, 1.0078125, -2.]]], dtype=torch.bfloat16)
        with kernels.stable_selections():
            _, stages, _ = collect(config(topk=1), self.model, q, k, w, self.native[1], 1)
        expected = ((q[..., 0] * 1.5) * w).sum(dim=2).unsqueeze(-1)
        fused = (q[..., 0].double() * 1.5 * w.double()).sum(dim=2).to(torch.bfloat16).unsqueeze(-1)
        self.assert_bits(stages['weighted_pre_mask'], expected)
        self.assertFalse(torch.equal(expected, fused))

    def test_geometry_types_and_candidate_callback_failures(self):
        q, k, w = operands(6, 2)
        base = dict(start_pos=0, offset=0, kernel=self.native[1], query_rows=2)

        def invoke(cfg=config(2), query=q, keys=k, weights=w, **changes):
            return list(iter_rows(cfg, self.model, query, keys, weights, **(base | changes)))

        for changes in ({'query': q.float()}, {'keys': k.float()}, {'weights': w.float()},
                        {'query': q.expand(2, -1, -1, -1)}, {'keys': k[:, :-1]},
                        {'weights': w[:, :-1]}, {'start_pos': 2}, {'query_rows': 0},
                        {'query_rows': True}, {'start_pos': -1}, {'offset': .5},
                        {'query': q.transpose(1, 2)}):
            with self.subTest(changes=tuple(changes)):
                with self.assertRaises((ValueError, TypeError)):
                    invoke(**changes)
        with self.assertRaises(TypeError):
            invoke(query=None)
        consumer = config(2, 'consumer')
        for candidate in (None, torch.ones((1, 6, 3)), torch.ones((1, 6, 2), dtype=torch.bool),
                          lambda a, b, c: torch.ones((1, b - a, c - 1), dtype=torch.bool),
                          lambda a, b, c: None):
            with self.subTest(candidate=type(candidate)):
                with self.assertRaises((ValueError, TypeError)):
                    invoke(cfg=consumer, candidates=candidate)
        with self.assertRaises(ValueError):
            invoke(cfg=config(0))
        with self.assertRaises(ValueError):
            invoke(cfg=config(2, topk=0))
        with self.assertRaises(ValueError):
            invoke(keys=k[:, :0])

    def test_budget_formula_boundaries_and_resident_inputs_excluded(self):
        unit = (4 * 3 + 48) * 17 + 8 * 17 + 32 * 17 + 64
        self.assertEqual(query_rows_for_budget(17, 3, unit, 20), 1)
        self.assertEqual(query_rows_for_budget(17, 3, unit * 5 + unit - 1, 20), 5)
        self.assertEqual(query_rows_for_budget(17, 3, unit * 5, 2), 2)
        with self.assertRaisesRegex(ValueError, 'one query'):
            query_rows_for_budget(17, 3, unit - 1, 20)
        padded_unit = (4 * 3 + 48) * 17 + 8 * 24 + 32 * 3 + 64
        self.assertEqual(query_rows_for_budget(17, 3, padded_unit * 3, 20,
                                              candidate_block_size=8), 3)
        with self.assertRaisesRegex(ValueError, 'one query'):
            query_rows_for_budget(1, 1, 1_000_000, 1, candidate_block_size=1_000_000)
        huge_padding_unit = (4 + 48) + 8 * 1_000_000 + 32 + 64
        self.assertEqual(query_rows_for_budget(1, 1, huge_padding_unit, 1,
                                              candidate_block_size=1_000_000), 1)
        for block_size in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                query_rows_for_budget(17, 3, unit, 2, candidate_block_size=block_size)
        for args in ((0, 3, unit, 2), (17, 0, unit, 2), (17, 3, 0, 2),
                     (17, 3, unit, 0), (17, True, unit, 2), (17, 3, 1.5, 2)):
            with self.assertRaises(ValueError):
                query_rows_for_budget(*args)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

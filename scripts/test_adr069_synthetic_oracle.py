"""Offline controls. Set ADR069_SOURCE to include the pinned upstream CPU cases."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from adr069_oracle import codecs, controls, evidence, reference


class Decisions(unittest.TestCase):
    def test_qsa_completion_drops_current_block_and_skips_left_padding(self):
        scores = torch.tensor([[[1., 50.], [2., 2.], [1., 2.]]])
        counts = torch.tensor([[0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
        selected = controls.physical(scores, counts, 4)
        self.assertEqual(selected.tolist(), [[[2, 3, 4, 5, 6, 7, 8],
                                             [2, 3, 4, 5, -1, -1, -1],
                                             [6, 7, 8, 9, 10, -1, -1]]])

    def test_eos_is_hashed_before_reset_and_pack_start_cuts_history(self):
        embedding = SimpleNamespace(layer_multipliers=torch.tensor([1, 3, 5]), eos_token_id=9,
                                    ngram_heads_vocab_sizes=torch.tensor([101, 103]),
                                    ngram_heads_offsets=torch.tensor([0, 101]))
        ids = torch.tensor([[4, 5, 9, 6, 7, 8]])
        seq = torch.tensor([[0, 0, 0, 0, 1, 1]])
        actual = controls.hash_rows(ids, embedding, seq)
        self.assertEqual(actual[0, 2].tolist(), [9 ^ 15, 101 + (9 ^ 15 ^ 20)])
        self.assertEqual(actual[0, 3].tolist(), [6 ^ 27, 101 + (6 ^ 27 ^ 45)])
        self.assertEqual(actual[0, 4].tolist(), [7 ^ 27, 101 + (7 ^ 27 ^ 45)])
        self.assertEqual(actual[0, 5].tolist(), [8 ^ 21, 101 + (8 ^ 21 ^ 45)])

    def test_tie_swap_rejected_even_when_weights_unchanged(self):
        with self.assertRaisesRegex(ValueError, 'lower-index'):
            controls.router(torch.zeros(1, 4), torch.tensor([[.5, .5]]), torch.tensor([[1, 0]]))

    def test_rounding_does_not_excuse_control_change_on_another_row(self):
        left = {'3.scores': torch.tensor([[1., 2.], [1., 1.]]), '3.indices': torch.tensor([[1], [0]])}
        right = {'3.scores': torch.tensor([[1., 1.], [1., 1.]]), '3.indices': torch.tensor([[0], [1]])}
        with self.assertRaisesRegex(ValueError, 'equal scores'):
            evidence.compare(left, right, rounding=True)

    def test_same_argmax_is_not_identical_distribution(self):
        a = torch.tensor([0., 0.])
        b = torch.tensor([0., -1e-7])
        result = evidence.distribution(a, b)
        self.assertEqual(result['top1_changes'], 0)
        self.assertAlmostEqual(result['max_kl'] / 1e-14, .125, places=6)

    def test_q8_negative_half_tie_is_not_bankers_rounding(self):
        x = torch.zeros(32)
        x[:2] = torch.tensor([127., -.5])
        wrong = torch.cat((torch.tensor([1.], dtype=torch.float16).view(torch.uint8),
                           x.round().to(torch.int8).view(torch.uint8)))
        with self.assertRaisesRegex(ValueError, 'round-away'):
            codecs.check_codec('q8_0', x, wrong, x.round())

    def test_changed_source_refused_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'cache_utils.py').write_bytes(b'raise SystemExit()')
            with self.assertRaisesRegex(ValueError, 'identity mismatch: src/transformers/cache_utils'):
                reference.sources(root)

    def test_capture_comparison_binds_nonlogit_state_and_missing_outputs(self):
        a = {'tiny': '07', 'real': '31', 'cache': '14'}
        for damaged in ({**a, 'cache': '13'}, {'tiny': '07', 'real': '31'}):
            with self.assertRaisesRegex(ValueError, 'capture mismatch: cache'):
                evidence.match(a, damaged)


@unittest.skipUnless(os.environ.get('ADR069_SOURCE'), 'requires fetched B1 sources')
class SourceBound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _ = reference.sources(Path(os.environ['ADR069_SOURCE']))
        cls.engine = reference.load(cls.data)
        controls.canonicalize(cls.engine)

    @torch.no_grad()
    def test_authoritative_boundary_and_head_mapping(self):
        out = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(731)
            controls.boundaries(self.engine, out)
        mask = out['qsa.over.mask'][0]
        self.assertEqual(mask.sum(1).tolist(), [2049, 2050, 2051, 2048, 2049])
        self.assertFalse(mask[3, 2048:].any())
        self.assertFalse(mask[4, 2044:2048].any())
        self.assertTrue(mask[4, 2048:].all())
        self.assertEqual(out['moe.canonical'][0].tolist(), list(range(8)))
        self.assertEqual(out['moe.canonical'][2, -1].item(), 255)
        self.assertFalse(out['qsa.padded.mask'][1].any())
        self.assertEqual(out['qsa.packed.indices'][0, -1, :4].tolist(), [3, 4, 5, 6])

    def test_wrong_nibble_order_disagrees_with_source(self):
        out = {}
        codecs.capture(self.data['ggml-quants.c'], out)
        raw = out['codec.q4_K.bytes'].clone()
        raw[16:] = (raw[16:] >> 4) | (raw[16:] << 4)
        with self.assertRaisesRegex(ValueError, 'Q4_K'):
            codecs.check_codec('q4_K', out['codec.input'], raw, out['codec.q4_K.decoded'])


if __name__ == '__main__':
    unittest.main()

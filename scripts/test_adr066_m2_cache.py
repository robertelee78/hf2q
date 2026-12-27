"""Tiny exact-value exercises for bounded joined-cache reads; no model/GPU."""
import unittest

import torch

from adr066_m2_oracle.cache import CachePair, sparse_query
from adr066_oracle import kernels


class BoundedCacheTests(unittest.TestCase):
    def test_same_order_duplicates_and_mask_across_reduction_tiles(self):
        generator = torch.Generator().manual_seed(2718)
        q = torch.randn((1, 1, 4, 16), generator=generator).to(torch.bfloat16)
        window = torch.randn((1, 128, 16), generator=generator).to(torch.bfloat16)
        compressed = torch.randn((1, 257, 16), generator=generator).to(torch.bfloat16)
        indices = torch.randint(-1, 385, (1, 1, 129), generator=generator, dtype=torch.int32)
        indices[0, 0, :6] = torch.tensor([-1, 127, 128, 0, 384, 128], dtype=torch.int32)
        sink = torch.tensor([-0.5, 0., 0.5, 1.])
        expected = kernels.sparse_attn(q, torch.cat([window, compressed], dim=1), sink, indices, 0.25)
        actual = sparse_query(q, CachePair(window, compressed), sink, indices, 0.25, kernels.sparse_attn)
        self.assertTrue(torch.equal(actual, expected))

    def test_first_position_empty_compressed_prefix_keeps_invalid_slots(self):
        q = torch.tensor([[[[0.5, -1.], [1., 0.5]]]], dtype=torch.bfloat16)
        window = torch.tensor([[[0.25, -0.5]]], dtype=torch.bfloat16)
        compressed = torch.empty((1, 0, 2), dtype=torch.bfloat16)
        indices = torch.tensor([[[0, -1, 0, -1]]], dtype=torch.int32)
        sink = torch.zeros(2)
        expected = kernels.sparse_attn(q, window, sink, indices, 0.5)
        actual = sparse_query(q, CachePair(window, compressed), sink, indices, 0.5, kernels.sparse_attn)
        self.assertTrue(torch.equal(actual, expected))

    def test_invalid_logical_indices_cannot_be_remapped_into_valid_slots(self):
        q = torch.ones((1, 1, 2, 4), dtype=torch.bfloat16)
        pair = CachePair(torch.zeros((1, 2, 4), dtype=torch.bfloat16),
                         torch.zeros((1, 3, 4), dtype=torch.bfloat16))
        for index in (-2, 5):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, 'outside logical'):
                sparse_query(q, pair, torch.zeros(2), torch.tensor([[[index]]], dtype=torch.int32),
                             0.5, kernels.sparse_attn)
        with self.assertRaisesRegex(ValueError, 'one batch and one query'):
            sparse_query(q.expand(1, 2, 2, 4), pair, torch.zeros(2),
                         torch.zeros((1, 2, 1), dtype=torch.int32), 0.5, kernels.sparse_attn)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

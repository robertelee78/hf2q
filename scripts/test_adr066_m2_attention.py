"""Native deterministic products with the source's ordered 64-slot softmax tiles."""
from pathlib import Path
import tempfile
import unittest

import torch

from adr066_m2_oracle.attention import sparse
from adr066_m2_oracle.compiled import build, Kernel
from adr066_oracle import kernels


class DeclaredSparseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory(prefix='adr066-m2-sparse-')
        library = build(Path(cls.directory.name) / 'build')
        cls.one, cls.eight = Kernel(library, threads=1), Kernel(library, threads=8)
        cls.reverse = Kernel(library, threads=8, reduction_order='reverse')

    @classmethod
    def tearDownClass(cls):
        cls.one.close()
        cls.eight.close()
        cls.reverse.close()
        cls.directory.cleanup()

    def test_exact_onehot_witness_preserves_schedule_sensitive_bf16_probability_cast(self):
        q = torch.zeros((1, 1, 64, 512), dtype=torch.bfloat16)
        q[..., 0] = 1
        kv = torch.zeros((1, 128, 512), dtype=torch.bfloat16)
        kv[0, :65, 1], kv[0, 64, 0] = 1, 1.5
        sink = torch.full((64,), -64., dtype=torch.float32)
        prefill = torch.tensor([[list(range(65)) + [-1] * 63]], dtype=torch.int32)
        scalar = torch.tensor([[[-1] * 63 + list(range(65))]], dtype=torch.int32)
        for kernel in (self.one, self.eight):
            a = sparse(q, kv, sink, prefill, 1., kernel=kernel)
            b = sparse(q, kv, sink, scalar, 1., kernel=kernel)
            self.assertTrue((a[..., 1] == 1.).all().item())
            self.assertTrue((b[..., 1] == 0.99609375).all().item())
            self.assertEqual(torch.count_nonzero(a != b).item(), 64)

    def test_reverse_sparse_tiles_matches_independent_original_exact_fixture(self):
        q = torch.zeros((1, 1, 2, 32), dtype=torch.bfloat16)
        q[..., 0] = 1
        kv = torch.zeros((1, 128, 32), dtype=torch.bfloat16)
        kv[0, :65, 1], kv[0, 64, 0] = 1, 1.5
        sink = torch.full((2,), -64., dtype=torch.float32)
        for width in (65, 128, 129):
            indices = torch.full((1, 1, width), -1, dtype=torch.int32)
            indices[0, 0, :65] = torch.arange(65, dtype=torch.int32)
            original = indices.clone()
            with kernels.reduction_order('reverse'):
                expected = kernels.sparse_attn(q, kv, sink, indices, 1.)
            actual = sparse(q, kv, sink, indices, 1., kernel=self.reverse)
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
            self.assertTrue(torch.equal(indices, original))
            forward = sparse(q, kv, sink, indices, 1., kernel=self.one)
            self.assertTrue((actual[..., 1] == 0.99609375).all().item())
            self.assertTrue((forward[..., 1] == 1.).all().item())
            again = sparse(q, kv, sink, indices, 1., kernel=self.one)
            self.assertTrue(torch.equal(again.view(torch.int16), forward.view(torch.int16)))

    def test_row_partition_duplicate_slots_ragged_tiles_and_threads_keep_every_bit(self):
        generator = torch.Generator().manual_seed(16385)
        q = torch.randn((2, 3, 4, 32), generator=generator).to(torch.bfloat16)
        kv = torch.randn((2, 17, 32), generator=generator).to(torch.bfloat16)
        indices = torch.randint(-1, 17, (2, 3, 129), generator=generator, dtype=torch.int32)
        indices[:, :, :5] = torch.tensor([0, -1, 16, 0, -1], dtype=torch.int32)
        sink = torch.tensor([-1., 0., 0.5, 1.], dtype=torch.float32)
        expected = sparse(q, kv, sink, indices, 0.125, kernel=self.one)
        self.assertTrue(expected.isfinite().all().item())
        actual = sparse(q, kv, sink, indices, 0.125, kernel=self.eight)
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
        for b in range(2):
            for p in range(3):
                actual = sparse(q[b:b + 1, p:p + 1], kv[b:b + 1], sink,
                                indices[b:b + 1, p:p + 1], 0.125, kernel=self.eight)
                self.assertTrue(torch.equal(actual.view(torch.int16),
                                            expected[b:b + 1, p:p + 1].view(torch.int16)))

    def test_padded_final_tile_and_all_invalid_source_convention(self):
        q = torch.ones((1, 1, 2, 32), dtype=torch.bfloat16)
        kv = torch.ones((1, 1, 32), dtype=torch.bfloat16)
        sink = torch.zeros(2, dtype=torch.float32)
        one = torch.tensor([[[0]]], dtype=torch.int32)
        padded = torch.full((1, 1, 64), -1, dtype=torch.int32)
        padded[..., 0] = 0
        expected = sparse(q, kv, sink, one, 0.125, kernel=self.one)
        actual = sparse(q, kv, sink, padded, 0.125, kernel=self.eight)
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
        invalid = sparse(q, kv, sink, padded.fill_(-1), 0.125, kernel=self.one)
        self.assertTrue((invalid == 0).all().item())
        self.assertTrue(invalid.isfinite().all().item())

    def test_invalid_physical_cache_ids_are_not_silently_masked(self):
        q = torch.ones((1, 1, 2, 32), dtype=torch.bfloat16)
        kv = torch.ones((1, 1, 32), dtype=torch.bfloat16)
        for index in (-2, 1):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, 'outside cache'):
                sparse(q, kv, torch.zeros(2), torch.tensor([[[index]]], dtype=torch.int32),
                       1., kernel=self.one)


if __name__ == '__main__':
    unittest.main()

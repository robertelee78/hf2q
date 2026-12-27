"""Bound decoded operands to P-5 activation/reduction sites, without a model load."""
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from adr066_m2_oracle import arithmetic
from adr066_m2_oracle.compiled import build, Kernel
from adr066_oracle import kernels


class FusedGateMerge(torch.nn.Module):
    """Small gate/merge consumer: a two-ULP F32 change crosses a BF16 midpoint."""
    def __init__(self):
        super().__init__()
        self.hc_mult, self.dim = 4, 1
        self.q_weight = torch.nn.Parameter(torch.ones((4, 1)))
        self.k_weight = torch.nn.Parameter(torch.ones((4, 1)))

    def forward(self, x, signed_sqrt, token_mask=None):
        weight = self.q_weight.float() * self.k_weight.float()
        gate = torch.sigmoid(signed_sqrt)
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
        return (x.float() + gate.unsqueeze(-1) * weight).to(x.dtype)


class DecodedArithmeticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='adr066-m2-arithmetic-')
        library = build(Path(cls.directory.name) / 'build')
        cls.kernel = Kernel(library, threads=1)
        cls.reverse = Kernel(library, threads=1, reduction_order='reverse')

    @classmethod
    def tearDownClass(cls):
        cls.kernel.close()
        cls.reverse.close()
        cls.directory.cleanup()

    def call(self, x, weight, dtype, kernel=None):
        return arithmetic.linear(x, weight, None, kernel=self.kernel if kernel is None else kernel,
                                 source_dtype=dtype, block_size=32,
                                 scale_fmt='ue8m0', scale_dtype=torch.float8_e8m0fnu)

    def test_original_quantized_kernels_on_exactly_representable_decoded_operands(self):
        generator = torch.Generator().manual_seed(73)
        x = torch.randn((1, 2, 64), generator=generator).to(torch.bfloat16)
        codes, scales = kernels.act_quant(x, 32, 'ue8m0', torch.float8_e8m0fnu)
        packed = kernels.pack_fp4(torch.randint(0, 16, (8, 64), generator=generator, dtype=torch.uint8))
        fp4_scales = torch.ones((8, 2)).to(torch.float8_e8m0fnu)
        fp8 = (torch.randn((8, 64), generator=generator) * 2).to(torch.float8_e4m3fn)
        for order, native in (('forward', self.kernel), ('reverse', self.reverse)):
            with kernels.reduction_order(order):
                expected4 = kernels.fp4_gemm(codes, scales, packed, fp4_scales, act_block_size=32)
                expected8 = kernels.fp8_gemm(codes, scales, fp8,
                                            torch.ones((1, 2)).to(torch.float8_e8m0fnu), block_size=32)
            actual4 = self.call(x, kernels.unpack_fp4(packed), torch.float4_e2m1fn_x2, native)
            actual8 = self.call(x, fp8.float(), torch.float8_e4m3fn, native)
            self.assertTrue(torch.equal(expected4.view(torch.int16), actual4.view(torch.int16)))
            self.assertTrue(torch.equal(expected8.view(torch.int16), actual8.view(torch.int16)))

    def test_decoded_gguf_weight_is_not_reencoded_to_source_fp4_or_fp8(self):
        x, weight = torch.zeros((1, 32), dtype=torch.bfloat16), torch.zeros((1, 32))
        x[0, 0], weight[0, 0] = 1., 1.015625
        for dtype in (torch.float4_e2m1fn_x2, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                output = self.call(x, weight, dtype)
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertEqual(output.item(), 1.015625)

    def test_fused_engram_gate_merge_keeps_scalar_bits_in_long_masked_prefix(self):
        # Reduced from the real layer14 position23/feature1933 failure.
        # No model parameters or large activation fixture is needed.
        signed = torch.tensor([[[-6.341150760650635, -2.4032349586486816,
                                 -2.739078998565674, -2.4963455200195312]]], dtype=torch.float32)
        incoming = torch.full((1, 259, 4, 1), 0.019775390625, dtype=torch.bfloat16)
        mask = torch.ones((1, 259), dtype=torch.bool)
        mask[:, [63, 127]] = False
        merge = FusedGateMerge()
        arithmetic.bind_gate_product(merge, torch.full((4, 1), -0.66796875, dtype=torch.float32))
        expected = torch.cat([merge(incoming[:, p:p + 1], signed, mask[:, p:p + 1])
                              for p in range(259)], dim=1)
        actual = merge(incoming, signed.repeat(1, 259, 1), mask)
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
        self.assertEqual(actual[0, 23, 3, 0].item(), -0.031005859375)
        self.assertTrue(torch.equal(actual[:, [63, 127]], incoming[:, [63, 127]]))

    def test_plain_load_classes_and_invalid_width(self):
        for dtype in (torch.float32, torch.bfloat16):
            weight = arithmetic.parameter(torch.tensor([[0.75, -0.25]]), dtype)
            x = torch.tensor([[1., 2.]], dtype=dtype)
            self.assertTrue(torch.equal(self.call(x, weight, dtype), F.linear(x, weight)))
            self.assertEqual(weight.dtype, dtype)
        with self.assertRaisesRegex(ValueError, 'group32'):
            self.call(torch.ones((1, 31)), torch.ones((2, 31)), torch.float8_e4m3fn)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

"""Bound decoded operands to P-5 activation/reduction sites, without a model load."""
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from adr066_m2_oracle import arithmetic
from adr066_m2_oracle.compiled import build, Kernel
from adr066_oracle import kernels


class DecodedArithmeticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='adr066-m2-arithmetic-')
        cls.kernel = Kernel(build(Path(cls.directory.name) / 'build'), threads=1)

    @classmethod
    def tearDownClass(cls):
        cls.kernel.close()
        cls.directory.cleanup()

    def call(self, x, weight, dtype):
        return arithmetic.linear(x, weight, None, kernel=self.kernel, source_dtype=dtype, block_size=32,
                                 scale_fmt='ue8m0', scale_dtype=torch.float8_e8m0fnu)

    def test_original_quantized_kernels_on_exactly_representable_decoded_operands(self):
        generator = torch.Generator().manual_seed(73)
        x = torch.randn((1, 2, 64), generator=generator).to(torch.bfloat16)
        codes, scales = kernels.act_quant(x, 32, 'ue8m0', torch.float8_e8m0fnu)
        packed = kernels.pack_fp4(torch.randint(0, 16, (8, 64), generator=generator, dtype=torch.uint8))
        fp4_scales = torch.ones((8, 2)).to(torch.float8_e8m0fnu)
        expected = kernels.fp4_gemm(codes, scales, packed, fp4_scales, act_block_size=32)
        actual = self.call(x, kernels.unpack_fp4(packed), torch.float4_e2m1fn_x2)
        self.assertTrue(torch.equal(expected, actual))
        fp8 = (torch.randn((8, 64), generator=generator) * 2).to(torch.float8_e4m3fn)
        expected = kernels.fp8_gemm(codes, scales, fp8, torch.ones((1, 2)).to(torch.float8_e8m0fnu),
                                    block_size=32)
        actual = self.call(x, fp8.float(), torch.float8_e4m3fn)
        self.assertTrue(torch.equal(expected, actual))

    def test_decoded_gguf_weight_is_not_reencoded_to_source_fp4_or_fp8(self):
        x, weight = torch.zeros((1, 32), dtype=torch.bfloat16), torch.zeros((1, 32))
        x[0, 0], weight[0, 0] = 1., 1.015625
        for dtype in (torch.float4_e2m1fn_x2, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                output = self.call(x, weight, dtype)
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertEqual(output.item(), 1.015625)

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

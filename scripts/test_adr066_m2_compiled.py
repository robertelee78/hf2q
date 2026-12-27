"""Seconds-scoped tests; build and exercise the actual native evidence library."""
import ctypes
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

import torch

from adr066_m2_oracle import compiled


def f32(value):
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def f32_bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def bf16_bits(value):
    bits = f32_bits(value)
    if bits & 0x7f800000 == 0x7f800000 and bits & 0x7fffff:
        return (bits >> 16) | 0x40
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) & 0xffff


def quant_reference(codes, weights, scales, *, order='forward'):
    rows = codes.reshape(-1, codes.shape[-1]).tolist()
    scale_rows = scales.reshape(len(rows), -1).tolist()
    result = []
    for row, row_scales in zip(rows, scale_rows):
        for weight in weights.tolist():
            running = 0.0
            groups = range(len(row_scales))
            if order == 'reverse':
                groups = reversed(groups)
            for group in groups:
                scale = row_scales[group]
                dot = 0.0
                for lane in range(32):
                    k = group * 32 + lane
                    dot = dot + float(row[k]) * float(weight[k])
                running = f32(running + f32(f32(dot) * scale))
            result.append(bf16_bits(running))
    return result


def plain_reference(x, weights, bias=None, *, grouped=False, out_dtype=None):
    rows = x.reshape(-1, x.shape[-1]).tolist()
    groups = weights.shape[0] if grouped else 1
    weight_groups = weights.tolist() if grouped else [weights.tolist()]
    result = []
    for index, row in enumerate(rows):
        for output, weight in enumerate(weight_groups[index % groups]):
            dot = 0.0
            for a, b in zip(row, weight):
                dot = dot + float(a) * float(b)
            value = f32(dot)
            if bias is not None:
                value = f32(value + float(bias[output]))
            dtype = x.dtype if out_dtype is None else out_dtype
            result.append(bf16_bits(value) if dtype == torch.bfloat16 else f32_bits(value))
    return result


def tensor_bits(value):
    integer = torch.uint16 if value.dtype == torch.bfloat16 else torch.uint32
    return value.view(integer).reshape(-1).tolist()


class CompiledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='adr066-m2-native-test-')
        cls.library = compiled.build(Path(cls.directory.name) / 'build')
        cls.one = compiled.Kernel(cls.library, threads=1)
        cls.eight = compiled.Kernel(cls.library, threads=8)

    @classmethod
    def tearDownClass(cls):
        cls.one.close()
        cls.eight.close()
        cls.directory.cleanup()

    def assert_bits(self, actual, expected):
        self.assertEqual(tensor_bits(actual), expected)

    def test_fp8_codes_arbitrary_decoded_weights_rows_and_threads(self):
        generator = torch.Generator().manual_seed(646)
        # Genuine E4M3 representable codes (four significant binary bits), not
        # reencoded decoded weights. Weight bits include unrestricted F32 tails.
        raw = torch.randint(-448, 449, (2, 3, 96), generator=generator).float()
        codes = raw.to(torch.float8_e4m3fn).float().contiguous()
        weights = torch.randn(7, 96, generator=generator) * 0.031415927
        scales = torch.tensor([2.0 ** -11, f32(1.0000001192092896), f32(0.000123456789)])
        scales = scales.expand(2, 3, 3).contiguous()
        expected = quant_reference(codes, weights, scales)
        for kernel in (self.one, self.eight):
            actual = kernel.linear(codes, weights, scales)
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertEqual(actual.shape, (2, 3, 7))
            self.assert_bits(actual, expected)
            scalar = torch.stack([kernel.linear(row, weights, scale)
                                  for row, scale in zip(codes.reshape(-1, 96), scales.reshape(-1, 3))])
            self.assertEqual(tensor_bits(actual), tensor_bits(scalar))
            # A nonzero contiguous storage offset is borrowed without a copy.
            self.assert_bits(kernel.linear(codes.reshape(-1, 96)[1:], weights,
                                           scales.reshape(-1, 3)[1:]), expected[7:])

    def test_reverse_outer_groups_preserves_inner_rounding_plain_products_and_threads(self):
        generator = torch.Generator().manual_seed(32768)
        codes = torch.randn(67, 96, generator=generator).to(torch.float8_e4m3fn).float()
        weights = torch.randn(19, 96, generator=generator)
        scales = torch.randn(67, 3, generator=generator) * .031415927
        expected = quant_reference(codes, weights, scales, order='reverse')
        witness = torch.zeros(1, 96)
        witness[0, [0, 32, 64]] = 1
        contributions = torch.zeros(1, 96)
        # At 2**24 the negative-side step is still one; use 2**25 so
        # reverse's 1 - 2**25 rounds to -2**25, while forward retains one.
        contributions[0, [0, 32, 64]] = torch.tensor([2.**25, -(2.**25), 1.])
        self.assert_bits(self.one.linear(witness, contributions, torch.ones(1, 3)), [0x3f80])
        for threads in (1, 8, 12, compiled.os.cpu_count() or 1):
            with compiled.Kernel(self.library, threads=threads, reduction_order='reverse') as kernel:
                self.assertEqual(kernel.reduction_order, 'reverse')
                self.assertEqual(kernel.provenance()['reduction_order'], 'reverse')
                self.assert_bits(kernel.linear(codes, weights, scales), expected)
                pieces = [kernel.linear(codes[a:b], weights, scales[a:b])
                          for a, b in ((0, 1), (1, 34), (34, 67))]
                self.assertEqual(tensor_bits(torch.cat(pieces)), expected)
                self.assert_bits(kernel.linear(witness, contributions, torch.ones(1, 3)), [0])
                # Outer reversal must not reverse lanes inside the sole group.
                inner = torch.zeros(1, 32)
                inner[0, :3] = torch.tensor([2.**60, -(2.**60), 1.])
                self.assert_bits(kernel.linear(torch.ones(32), inner, torch.ones(1)), [0x3f80])
                values = torch.tensor([[-0., 2.**-149] + [0.] * 30])
                self.assert_bits(kernel.linear(torch.ones(32), values, torch.ones(1)),
                                 quant_reference(torch.ones(32), values, torch.ones(1), order='reverse'))
                for dtype in (torch.float32, torch.bfloat16):
                    x = torch.randn(2, 3, 37, generator=generator).to(dtype)
                    w = torch.randn(3, 5, 37, generator=generator).to(dtype)
                    self.assert_bits(kernel.grouped(x, w), plain_reference(x, w, grouped=True))
                    transposed = torch.randn(65, 19, generator=generator).to(dtype).t()
                    plain = torch.randn(67, 65, generator=generator).to(dtype)
                    self.assert_bits(kernel.plain(plain, transposed),
                                     plain_reference(plain, transposed))
                self.assertEqual(self.one.provenance()['reduction_order'], 'forward')

    def test_scale_rounding_and_nonfused_group_accumulation(self):
        codes = torch.zeros(1, 64)
        codes[0, 0] = -1
        codes[0, 32] = 1
        weights = torch.zeros(1, 64)
        weights[0, 0] = 1
        weights[0, 32] = 1 + 2 ** -23
        scales = torch.tensor([[1.0, 1 - 2 ** -23]])
        expected = quant_reference(codes, weights, scales)
        self.assertEqual(expected, [0])
        fused = f32(-1 + (1 + 2 ** -23) * (1 - 2 ** -23))
        self.assertNotEqual(bf16_bits(fused), expected[0])
        for kernel in (self.one, self.eight):
            self.assert_bits(kernel.linear(codes, weights, scales), expected)

    def test_fixed_f64_inner_order_and_f32_dot_boundary(self):
        codes = torch.zeros(32)
        codes[:4] = 1
        weights = torch.zeros(3, 32)
        # Both are exact F32 values. Ordered F64 addition loses the intervening
        # one: this explicitly does NOT assert that every F64 sum is exact.
        weights[0, :3] = torch.tensor([2.0 ** 60, 1.0, -(2.0 ** 60)])
        # Dot is halfway between F32 values and rounds to even before scaling.
        weights[1, :2] = torch.tensor([1.0, 2.0 ** -24])
        weights[2, :4] = torch.tensor([1.0, 2.0 ** -23, 2.0 ** -24, 2.0 ** -40])
        scales = torch.tensor([f32(1.00390625)])
        expected = quant_reference(codes, weights, scales)
        self.assertEqual(expected[0], 0)
        self.assertEqual(expected[1], 0x3f80)
        for kernel in (self.one, self.eight):
            self.assert_bits(kernel.linear(codes, weights, scales), expected)

    def test_bf16_roundties_subnormal_negative_zero_and_overflow(self):
        values = [0.0, -0.0, 2 ** -149, -(2 ** -149), 2 ** -133,
                  -(2 ** -133), 2 ** -134, 3 * 2 ** -134,
                  1 + 2 ** -8, 1 + 3 * 2 ** -8, -(1 + 2 ** -8),
                  f32(3.4028234663852886e38), math.inf, -math.inf]
        codes = torch.zeros(32)
        codes[0] = 1
        weight = torch.zeros(len(values), 32)
        weight[:, 0] = torch.tensor(values)
        scales = torch.ones(1)
        expected = quant_reference(codes, weight, scales)
        for kernel in (self.one, self.eight):
            self.assert_bits(kernel.linear(codes, weight, scales), expected)
        # Gradual underflow and signed zero at the final BF16 boundary.
        self.assertEqual(expected[2:8], [0, 0x8000, 1, 0x8001, 0, 2])
        self.assertEqual(expected[8:11], [0x3f80, 0x3f82, 0xbf80])
        self.assertEqual(expected[11:], [0x7f80, 0x7f80, 0xff80])
        # Finite F32 dot overflow and underflow occur before scale application.
        weight = torch.zeros(2, 32)
        weight[0, :2] = f32(3.4028234663852886e38)
        weight[1, 0] = 2 ** -149
        scales = torch.tensor([0.5])
        self.assert_bits(self.one.linear(codes.fill_(1), weight, scales),
                         quant_reference(codes, weight, scales))

    def test_plain_same_dtype_bias_and_grouped_projection(self):
        generator = torch.Generator().manual_seed(697)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(2, 3, 37, generator=generator).to(dtype)
            weights = torch.randn(5, 37, generator=generator).to(dtype)
            bias = torch.tensor([1.00390625, -0.0, 0.00390625, -1.25, 2 ** -126], dtype=dtype)
            for kernel in (self.one, self.eight):
                for b in (None, bias):
                    out = kernel.plain(x, weights, b)
                    self.assertEqual(out.dtype, dtype)
                    self.assertEqual(out.shape, (2, 3, 5))
                    self.assert_bits(out, plain_reference(x, weights, b))
                    scalar = torch.stack([kernel.plain(row, weights, b) for row in x.reshape(-1, 37)])
                    self.assertEqual(tensor_bits(out), tensor_bits(scalar))
                grouped_x = x.reshape(2, 3, 37)
                grouped_w = torch.randn(3, 4, 37, generator=generator).to(dtype)
                out = kernel.grouped(grouped_x, grouped_w)
                self.assertEqual(out.shape, (2, 3, 4))
                self.assert_bits(out, plain_reference(grouped_x, grouped_w, grouped=True))
                per_group = torch.stack([kernel.plain(grouped_x[row, group], grouped_w[group])
                                         for row in range(2) for group in range(3)])
                self.assertEqual(tensor_bits(out), tensor_bits(per_group))
                self.assert_bits(kernel.grouped(grouped_x[0], grouped_w),
                                 plain_reference(grouped_x[0], grouped_w, grouped=True))

    def test_plain_f32_rounding_bias_and_bf16_direct_decode(self):
        x = torch.ones(1, 4)
        weight = torch.tensor([[1, 2 ** -24, 0, 0], [2 ** 60, 1, -2 ** 60, 0],
                               [2 ** -149, 0, 0, 0], [-2 ** -149, 0, 0, 0]])
        bias = torch.tensor([-(1 + 2 ** -23), -0.0, -0.0, -0.0])
        for kernel in (self.one, self.eight):
            self.assert_bits(kernel.plain(x, weight, bias), plain_reference(x, weight, bias))
            self.assert_bits(kernel.plain(x, weight), plain_reference(x, weight))
            # Bit-defined BF16 storage includes signed zero and smallest BF16.
            bx = torch.tensor([[0x3f80, 0x8000, 0x0001, 0x8001]], dtype=torch.uint16).view(torch.bfloat16)
            bw = torch.tensor([[0x3f81, 0x3f80, 0x3f80, 0xbf80],
                               [0x8000, 0x3f80, 0x3f80, 0x0000]], dtype=torch.uint16).view(torch.bfloat16)
            bb = torch.tensor([0x3b80, 0x8000], dtype=torch.uint16).view(torch.bfloat16)
            self.assert_bits(kernel.plain(bx, bw, bb), plain_reference(bx, bw, bb))

    def test_plain_attention_f32_output_and_transposed_weight_borrow(self):
        generator = torch.Generator().manual_seed(1214)
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.randn(3, 11, generator=generator).to(dtype)
            storage = torch.randn(11, 7, generator=generator).to(dtype)
            weight = storage.t()
            self.assertFalse(weight.is_contiguous())
            bias = torch.randn(7, generator=generator).to(dtype)
            before = storage.clone()
            for kernel in (self.one, self.eight):
                for output in (torch.bfloat16, torch.float32):
                    out = kernel.plain(x, weight, bias, out_dtype=output)
                    self.assertEqual(out.dtype, output)
                    self.assert_bits(out, plain_reference(x, weight, bias, out_dtype=output))
                    self.assertEqual(tensor_bits(out),
                                     tensor_bits(kernel.plain(x, weight.contiguous(), bias, out_dtype=output)))
            self.assertTrue(torch.equal(storage, before))
            # The sparse-attention source consumes BF16 but does not round its
            # accumulator to BF16 at the score GEMM output.
            bx = torch.ones(1, 2, dtype=torch.bfloat16)
            bw = torch.tensor([[1, 2 ** -8]], dtype=torch.bfloat16)
            self.assert_bits(self.one.plain(bx, bw, out_dtype=torch.float32), [0x3f808000])
            self.assert_bits(self.one.plain(bx, bw), [0x3f80])

    def test_contiguous_singleton_strides_and_plain_signed_zero(self):
        # A contiguous tensor may have a noncanonical stride on a singleton.
        codes = torch.ones(32)
        weight = torch.ones(32, 1).t()
        scales = torch.ones(1)
        self.assertTrue(weight.is_contiguous())
        for kernel in (self.one, self.eight):
            self.assert_bits(kernel.linear(codes, weight, scales), quant_reference(codes, weight, scales))
            x = torch.tensor([0.5])
            w = torch.tensor([[-2 ** -149]])
            out = kernel.plain(x, w)
            self.assert_bits(out, [0x80000000])
            bx = torch.ones(1, dtype=torch.bfloat16)
            bw = torch.tensor([[0x8000]], dtype=torch.uint16).view(torch.bfloat16)
            self.assert_bits(kernel.plain(bx, bw), plain_reference(bx, bw))

    def test_invalid_storage_dtypes_and_geometry_fail_closed(self):
        x, w, s = torch.ones(2, 64), torch.ones(3, 64), torch.ones(2, 2)
        cases = [lambda: self.one.linear(x.double(), w, s),
                 lambda: self.one.linear(x, w.bfloat16(), s),
                 lambda: self.one.linear(x, w, s.bfloat16()),
                 lambda: self.one.linear(x[:, ::2], w[:, :32].contiguous(), s[:, :1].contiguous()),
                 lambda: self.one.linear(x, w, s.t()),
                 lambda: self.one.linear(x, w.t(), s),
                 lambda: self.one.linear(x, w, s[:, :1].contiguous()),
                 lambda: self.one.linear(torch.ones(2, 33), torch.ones(3, 33), torch.ones(2, 1)),
                 lambda: self.one.linear(x[:0], w, s[:0]),
                 lambda: self.one.plain(x, w.double()),
                 lambda: self.one.plain(x, w, torch.ones(3, dtype=torch.bfloat16)),
                 lambda: self.one.plain(x, w, torch.ones(1, 3)),
                 lambda: self.one.plain(x, w, out_dtype=torch.float64),
                 lambda: self.one.plain(x[:, :32].contiguous(), w[:, ::2]),
                 lambda: self.one.plain(x.t(), torch.ones(3, 2)),
                 lambda: self.one.plain(torch.tensor(1.0), w),
                 lambda: self.one.plain(x.to('meta'), w),
                 lambda: self.one.plain([1], w),
                 lambda: self.one.grouped(x, torch.ones(2, 3, 32)),
                 lambda: self.one.grouped(x, w),
                 lambda: self.one.grouped(torch.ones(2, 2, 64), torch.ones(3, 4, 64)),
                 lambda: self.one.grouped(torch.ones(2, 2, 64).bfloat16(), torch.ones(2, 4, 64))]
        for operation in cases:
            with self.subTest(operation=operation):
                with self.assertRaises((ValueError, TypeError)):
                    operation()
        for threads in (0, compiled._MAX_THREADS + 1, True, 1.5):
            with self.assertRaises(ValueError):
                compiled.Kernel(self.library, threads=threads)
        for order in ('backward', '', None, True, 1):
            with self.assertRaisesRegex(ValueError, 'reduction_order'):
                compiled.Kernel(self.library, threads=1, reduction_order=order)

    def test_tile_tails_partition_permutation_and_extended_threads(self):
        generator = torch.Generator().manual_seed(1588)
        codes = torch.randn(67, 96, generator=generator).to(torch.float8_e4m3fn).float()
        weight = torch.randn(19, 96, generator=generator)
        scales = torch.randn(67, 3, generator=generator) * .031415927
        expected = quant_reference(codes, weight, scales)
        kernels = [self.one, self.eight]
        with compiled.Kernel(self.library, threads=12) as twelve, \
             compiled.Kernel(self.library, threads=compiled.os.cpu_count() or 1) as all_cores:
            kernels += [twelve, all_cores]
            permutation = torch.randperm(67, generator=generator)
            plain_cases = []
            for dtype in (torch.float32, torch.bfloat16):
                x = torch.randn(2, 17, 3, 37, generator=generator).to(dtype)
                w = torch.randn(3, 9, 37, generator=generator).to(dtype)
                px = torch.randn(67, 65, generator=generator).to(dtype)
                pw = torch.randn(65, 19, generator=generator).to(dtype).t()
                plain_cases.append((x, w, px, pw, plain_reference(x, w, grouped=True),
                                    plain_reference(px, pw, out_dtype=torch.float32)))
            for kernel in kernels:
                self.assert_bits(kernel.linear(codes, weight, scales), expected)
                pieces = [kernel.linear(codes[a:b], weight, scales[a:b])
                          for a, b in ((0, 1), (1, 34), (34, 67))]
                self.assertEqual(tensor_bits(torch.cat(pieces)), expected)
                shuffled = kernel.linear(codes[permutation], weight, scales[permutation])
                self.assertEqual(tensor_bits(shuffled[torch.argsort(permutation)]), expected)
                for x, w, px, pw, grouped_expected, plain_expected in plain_cases:
                    self.assert_bits(kernel.grouped(x, w), grouped_expected)
                    self.assert_bits(kernel.plain(px, pw, out_dtype=torch.float32), plain_expected)

    def test_workspace_does_not_scale_with_weight_output_width(self):
        with compiled.Kernel(self.library, threads=8) as kernel:
            x = torch.ones(65, 64)
            scales = torch.ones(65, 2)
            first = kernel.linear(x, torch.ones(3, 64), scales)
            before = kernel.workspace()
            second = kernel.linear(x, torch.ones(1027, 64), scales)
            self.assertTrue((first == 64).all().item())
            self.assertTrue((second == 64).all().item())
            self.assertGreater(before['current_heap_bytes'], 0)
            self.assertEqual(kernel.workspace(), before)

    def test_lifecycle_exclusivity_and_verified_provenance(self):
        kernel = compiled.Kernel(self.library, threads=2)
        with kernel:
            evidence = kernel.provenance()
            self.assertEqual(evidence['library_sha256'], hashlib.sha256(self.library.read_bytes()).hexdigest())
            self.assertEqual(evidence['binding']['source_sha256'],
                             hashlib.sha256(compiled._SOURCE.read_bytes()).hexdigest())
            self.assertIn('-ffp-contract=off', evidence['command'])
            self.assertIn('-fno-fast-math', evidence['command'])
            self.assertEqual(evidence['threads'], 2)
            evidence['binding']['flags'].clear()
            self.assertTrue(kernel.provenance()['binding']['flags'])
            # Enforce the same guard used by ctypes calls, without a timing race.
            kernel._lock.acquire()
            try:
                with self.assertRaises(RuntimeError):
                    kernel.plain(torch.ones(1), torch.ones(1, 1))
                with self.assertRaises(RuntimeError):
                    kernel.close()
            finally:
                kernel._lock.release()
            self.assert_bits(kernel.plain(torch.ones(1), torch.ones(1, 1)), [0x3f800000])
        kernel.close()
        for operation in (kernel.provenance, kernel.workspace,
                          lambda: kernel.plain(torch.ones(1), torch.ones(1, 1))):
            with self.assertRaises(RuntimeError):
                operation()
        with self.assertRaises(FileNotFoundError):
            compiled.Kernel(Path(self.directory.name) / 'missing.dylib', threads=1)

    def test_changed_library_source_and_metadata_fail_closed(self):
        # Copies are private artifacts; never mutate the real package source or
        # an already-mapped shared library (which can crash unrelated readers).
        with tempfile.TemporaryDirectory(prefix='adr066-m2-binding-') as directory:
            directory = Path(directory)
            library = directory / self.library.name
            metadata = compiled._manifest(library)
            shutil.copy2(self.library, library)
            shutil.copy2(compiled._manifest(self.library), metadata)
            with library.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(RuntimeError):
                compiled.Kernel(library, threads=1)
            shutil.copy2(self.library, library)
            data = json.loads(metadata.read_text())
            data['binding']['source_sha256'] = '0' * 64
            metadata.write_text(json.dumps(data))
            with self.assertRaises(RuntimeError):
                compiled.Kernel(library, threads=1)
            shutil.copy2(compiled._manifest(self.library), metadata)
            source = directory / 'deterministic.c'
            shutil.copy2(compiled._SOURCE, source)
            original = compiled._SOURCE
            try:
                compiled._SOURCE = source
                with compiled.Kernel(library, threads=1) as kernel:
                    source.write_text(source.read_text() + '\n/* changed */\n')
                    with self.assertRaises(RuntimeError):
                        kernel.plain(torch.ones(1), torch.ones(1, 1))
                    with self.assertRaises(RuntimeError):
                        kernel.provenance()
                with self.assertRaises(RuntimeError):
                    compiled.Kernel(library, threads=1)
            finally:
                compiled._SOURCE = original
            shutil.copy2(compiled._manifest(self.library), metadata)
            data = json.loads(metadata.read_text())
            data['command'].append('-ffast-math')
            metadata.write_text(json.dumps(data))
            with self.assertRaises(RuntimeError):
                compiled.Kernel(library, threads=1)
            data = json.loads(compiled._manifest(self.library).read_text())
            data['binding']['flags'].append('-ffast-math')
            metadata.write_text(json.dumps(data))
            with self.assertRaises(RuntimeError):
                compiled.Kernel(library, threads=1)

    def test_explicit_build_no_implicit_overwrite(self):
        with self.assertRaises(FileExistsError):
            compiled.build(self.library.parent)
        with self.assertRaises(ValueError):
            compiled.build(Path(__file__).parent / 'build-should-never-exist')
        with self.assertRaises(FileNotFoundError):
            compiled.build(Path(self.directory.name) / 'missing-compiler', 'adr066-no-such-compiler')

    def test_rounding_environment_restored_and_threads_independent(self):
        # FE_DOWNWARD is 0x400 on Darwin arm64/x86 and glibc x86; obtain
        # supported constants by compiling no extra helper: use platform libc's
        # fegetround plus the native pool's verified default environment.
        libc = ctypes.CDLL(None)
        libc.fegetround.argtypes = []
        libc.fegetround.restype = ctypes.c_int
        libc.fesetround.argtypes = [ctypes.c_int]
        libc.fesetround.restype = ctypes.c_int
        previous = libc.fegetround()
        # Darwin ARM uses 0x800000; Darwin/glibc x86 uses 0x400.
        downward = 0x800000 if compiled.platform.machine() == 'arm64' else 0x400
        if libc.fesetround(downward) != 0:
            self.skipTest('host fenv does not expose the tested downward mode')
        try:
            x = torch.ones(1, 2)
            w = torch.tensor([[1, 2 ** -24]])
            for kernel in (self.one, self.eight):
                self.assert_bits(kernel.plain(x, w), [0x3f800000])
                self.assertEqual(libc.fegetround(), downward)
        finally:
            libc.fesetround(previous)


if __name__ == '__main__':
    unittest.main()

"""Small CPU consumer tests; full seeded proof is a separately reserved run."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file
from adr066_oracle import checkpoint, evidence, kernels
from adr066_oracle.reference import verify_source


class KernelContracts(unittest.TestCase):
    def test_fp4_round_even_and_wire_nibble_order(self):
        halfway = torch.tensor([[.25, .75, 1.25, 1.75, 2.5, 3.5, 5., -0.]], dtype=torch.float32)
        codes = kernels.fp4_codes(halfway)
        self.assertEqual(codes.tolist(), [[0, 2, 2, 4, 4, 6, 6, 8]])
        packed = kernels.pack_fp4(codes)
        self.assertEqual(packed.view(torch.uint8).tolist(), [[32, 66, 100, 134]])
        decoded = kernels.unpack_fp4(packed)
        self.assertEqual(decoded.tolist(), [[0., 1., 1., 2., 2., 4., 4., -0.]])
        self.assertTrue(torch.signbit(decoded[0, -1]))

    def test_fp8_scale_floor_power_boundary_and_noncontiguous_inplace(self):
        x = torch.zeros((2, 64), dtype=torch.bfloat16)[:, ::2]
        x[1, 0] = 448
        q, scale = kernels.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
        self.assertEqual(scale.float().tolist(), [[2.**-22], [1.]])
        expected = q.float() * scale.float().repeat_interleave(32, -1)
        returned = kernels.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu, True)
        self.assertIs(returned, x)
        torch.testing.assert_close(x.float(), expected, rtol=0, atol=0)
        scales = kernels.pow2_ceil(torch.tensor([.5, .50001, 1., 1.00001]))
        self.assertEqual(scales.tolist(), [.5, 1., 1., 2.])

    def test_reciprocal_pow2_and_encoding_boundary_witnesses(self):
        # This exact F32 amax differs by one scale ULP under /448. A decimal
        # random fixture would almost certainly miss the association regression.
        witness = torch.tensor(0.5000002384185791, dtype=torch.float32)
        _, scale = kernels.act_quant(witness.expand(1, 32).contiguous(), 32)
        self.assertEqual(scale.item(), 0.0011160720605403185)
        self.assertNotEqual(scale.item(), (witness / 448.).item())
        powers = torch.tensor([6. * 2.**exponent for exponent in (-120, -9, 0, 9)], dtype=torch.float32)
        maxima = torch.stack((torch.nextafter(powers, torch.zeros_like(powers)), powers,
                              torch.nextafter(powers, torch.full_like(powers, torch.inf))), -1).flatten()
        _, scales = kernels.fp4_act_quant(maxima[:, None].expand(-1, 32).contiguous())
        # Independent IEEE exponent/mantissa construction of ceil power of two.
        products = maxima * torch.tensor(1. / 6., dtype=torch.float32)
        bits = products.view(torch.int32)
        exponents = ((bits >> 23) & 255) - 127 + ((bits & 0x7fffff) != 0).int()
        expected = torch.ldexp(torch.ones_like(maxima), exponents)
        torch.testing.assert_close(scales.float().flatten(), expected, rtol=0, atol=0)
        midpoint = torch.tensor(1.0625, dtype=torch.float32)
        values = torch.zeros((1, 32), dtype=torch.float32)
        values[0, :3] = torch.stack((torch.nextafter(midpoint, torch.tensor(0.)), midpoint,
                                    torch.nextafter(midpoint, torch.tensor(torch.inf))))
        values[0, -1] = 448.
        quant, _ = kernels.act_quant(values, 32, "ue8m0", torch.float8_e8m0fnu)
        self.assertEqual(quant.view(torch.uint8)[0, :3].tolist(), [56, 56, 57])

    def test_fp4_distinct_scale_formats_and_zero_floor(self):
        x = torch.zeros((1, 32), dtype=torch.bfloat16)
        _, mx = kernels.fp4_act_quant(x)
        _, nv = kernels.fp4_act_quant(x, 16, scale_dtype=torch.float8_e4m3fn)
        self.assertEqual(mx.float().item(), 2.**-126)
        self.assertEqual(nv.float().tolist(), [[2.**-9, 2.**-9]])
        x.fill_(5)
        mx_q, mx_s = kernels.fp4_act_quant(x)
        nv_q, nv_s = kernels.fp4_act_quant(x, 16, scale_dtype=torch.float8_e4m3fn)
        self.assertNotEqual(mx_s.float().item(), nv_s.float()[0, 0].item())
        self.assertEqual(kernels.unpack_fp4(mx_q).shape, kernels.unpack_fp4(nv_q).shape)

    def test_fp8_gemm_scales_both_output_and_reduction_blocks(self):
        a = torch.ones((1, 64), dtype=torch.float32).to(torch.float8_e4m3fn)
        b = torch.ones((64, 64), dtype=torch.float32).to(torch.float8_e4m3fn)
        result = kernels.fp8_gemm(a, torch.tensor([[.5, 2.]]), b, torch.tensor([[1., 2.], [3., 4.]]), block_size=32)
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertEqual(result[0, :32].float().tolist(), [144.] * 32)
        self.assertEqual(result[0, 32:].float().tolist(), [304.] * 32)

    def test_fp4_gemm_reuses_activation_scale_across_four_weight_blocks(self):
        a = torch.ones((1, 128), dtype=torch.float32).to(torch.float8_e4m3fn)
        b = kernels.pack_fp4(torch.full((1, 128), 2, dtype=torch.uint8))
        result = kernels.fp4_gemm(a, torch.tensor([[2.]]), b, torch.tensor([[1., 2., 4., 8.]]), act_block_size=128)
        self.assertEqual(result.float().item(), 960.)
        with self.assertRaisesRegex(ValueError, "weight scale shape"):
            kernels.fp4_gemm(a, torch.tensor([[2.]]), b, torch.ones(1, 1))

    def test_deterministic_multirow_fp4_gemm_materializes_byte_tiles(self):
        previous_algorithms = torch.are_deterministic_algorithms_enabled()
        previous_fill = torch.utils.deterministic.fill_uninitialized_memory
        try:
            torch.use_deterministic_algorithms(True)
            torch.utils.deterministic.fill_uninitialized_memory = True
            rows = torch.arange(32) % 3
            codes = torch.tensor([2, 4, 6], dtype=torch.uint8)[rows, None].expand(32, 128)
            weights = kernels.pack_fp4(codes)
            self.assertFalse(weights[:, :16].is_contiguous())
            scales = torch.tensor([[1., 2., 4., 8.], [1., .5, .25, .125], [1., 1., 1., 1.]])[rows]
            activation = torch.ones((2, 128), dtype=torch.float32).to(torch.float8_e4m3fn)
            result = kernels.fp4_gemm(activation, torch.tensor([[2.], [.5]]), weights, scales, act_block_size=128)
            first = torch.tensor([960., 240., 1024.])[rows]
            expected = torch.stack((first, first * .25)).to(torch.bfloat16)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            self.assertTrue(torch.utils.deterministic.fill_uninitialized_memory)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
        finally:
            torch.utils.deterministic.fill_uninitialized_memory = previous_fill
            torch.use_deterministic_algorithms(previous_algorithms)

    def test_sparse_sink_and_empty_row(self):
        q = torch.zeros((1, 2, 1, 2), dtype=torch.bfloat16)
        kv = torch.tensor([[[3., 6.]]], dtype=torch.bfloat16)
        indices = torch.tensor([[[0, -1], [-1, -1]]], dtype=torch.int32)
        result = kernels.sparse_attn(q, kv, torch.tensor([2.]).log(), indices, 1.)
        torch.testing.assert_close(result[0, 0, 0], torch.tensor([1., 2.], dtype=torch.bfloat16), rtol=0, atol=0)
        self.assertEqual(result[0, 1, 0].tolist(), [0., 0.])
        with self.assertRaisesRegex(ValueError, "outside cache"):
            kernels.sparse_attn(q, kv, torch.tensor([0.]), torch.tensor([[[1], [0]]]), 1.)

    def test_sparse_rounds_unnormalized_probability_before_value_dot(self):
        q = torch.tensor([[[[1.]]]], dtype=torch.bfloat16)
        kv = torch.tensor([[[0.], [1.]]], dtype=torch.bfloat16)
        result = kernels.sparse_attn(q, kv, torch.tensor([-.3]), torch.tensor([[[0, 1]]]), 1.)
        probabilities = torch.tensor([-1., 0.]).exp()
        expected = (probabilities.to(torch.bfloat16).float()[1] / (probabilities.sum() + torch.tensor(-1.3).exp())).to(torch.bfloat16)
        self.assertEqual(result.item(), expected.item())

    def test_hc_epsilon_placement_and_column_normalization(self):
        mixes = torch.zeros((1, 1, 24), dtype=torch.float32)
        pre, post, comb = kernels.hc_split_sinkhorn(mixes, torch.ones(3), torch.zeros(24), sinkhorn_iters=1, eps=.01)
        torch.testing.assert_close(pre, torch.full_like(pre, .51), rtol=0, atol=0)
        torch.testing.assert_close(post, torch.ones_like(post), rtol=0, atol=0)
        expected = .26 / (4 * .26 + .01)
        torch.testing.assert_close(comb, torch.full_like(comb, expected), rtol=0, atol=0)

    def test_lower_index_ties_global_shim_restores_both_entry_points(self):
        original_method, original_function = torch.Tensor.topk, torch.topk
        x = torch.tensor([[3., 3., -torch.inf, -torch.inf]])
        with kernels.stable_selections():
            self.assertEqual(x.topk(3, sorted=False).indices.tolist(), [[0, 1, 2]])
            self.assertEqual(torch.topk(x, 2).indices.tolist(), [[0, 1]])
            self.assertEqual(torch.topk(x, 2, largest=False).indices.tolist(), [[2, 3]])
        self.assertIs(torch.Tensor.topk, original_method)
        self.assertIs(torch.topk, original_function)


class ArtifactContracts(unittest.TestCase):
    def test_trained_limits_do_not_cross_compression_or_loosen_encoded_bytes(self):
        from adr066_replay.trained_inventory import ceilings, compare

        def key(pos, layer, expert):
            return (f'position.{pos:05d}.kernel.fp4_gemm.site.layers.{layer}.ffn.experts.'
                    f'{expert}.w2.weight.token_rows.0.call.0000.output')

        limits = ceilings({'floating': {key(0, 4, 3): {'bf16_rounding_units': 1},
                                        key(1, 5, 7): {'bf16_rounding_units': 0}}})
        x, y = torch.tensor([1.]), torch.tensor([1. + 1. / 256.])
        paired, unit = key(3, 14, 91), key(3, 20, 91)
        self.assertTrue(compare({paired: x}, {paired: y}, limits)['passed'])
        self.assertFalse(compare({unit: x}, {unit: y}, limits)['passed'])
        self.assertFalse(compare({paired: x.to(torch.float8_e4m3fn)},
                                 {paired: (-x).to(torch.float8_e4m3fn)}, limits)['passed'])
        with self.assertRaises(ValueError):
            compare({paired: x}, {key(3, 14, 92): x}, limits)

    def test_deterministic_fp4_allocation_is_fully_initialized_and_restored(self):
        previous_algorithms = torch.are_deterministic_algorithms_enabled()
        previous_fill = torch.utils.deterministic.fill_uninitialized_memory
        try:
            torch.use_deterministic_algorithms(True)
            torch.utils.deterministic.fill_uninitialized_memory = True
            with checkpoint.parameter_allocation():
                module = torch.nn.Module()
                module.quant = torch.nn.Module()
                module.quant.weight = torch.nn.Parameter(torch.empty((32, 16), dtype=torch.float4_e2m1fn_x2))
                module.quant.scale = torch.nn.Parameter(torch.empty((32, 1), dtype=torch.float8_e8m0fnu))
            self.assertTrue(torch.utils.deterministic.fill_uninitialized_memory)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            coverage = checkpoint.initialize(module, 576)
            self.assertEqual(coverage["parameter_count"], 2)
            self.assertEqual(coverage["parameter_bytes_written"], 544)
            self.assertTrue(torch.isfinite(kernels.unpack_fp4(module.quant.weight)).all())
            self.assertTrue((module.quant.scale.float() > 0).all())
            trace = evidence.Capture()
            trace.put("fp4", module.quant.weight)
            self.assertEqual(trace.tensors["position.00000.fp4"].dtype, torch.uint8)
            with self.assertRaisesRegex(RuntimeError, "allocation interrupted"):
                with checkpoint.parameter_allocation():
                    raise RuntimeError("allocation interrupted")
            self.assertTrue(torch.utils.deterministic.fill_uninitialized_memory)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
        finally:
            torch.utils.deterministic.fill_uninitialized_memory = previous_fill
            torch.use_deterministic_algorithms(previous_algorithms)

    def test_source_identity_rejects_same_size_corruption(self):
        data = b"official-source"
        identity = {"size": len(data), "git_blob_sha1": hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()}
        verify_source(data, identity, "model.py")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            verify_source(b"Official-source", identity, "model.py")

    def test_checkpoint_requires_exact_membership_and_safe_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save_file({"model.weight": torch.ones(2)}, str(directory / "model.safetensors"))
            index = directory / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"model.other": "model.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "membership"):
                checkpoint.Checkpoint(directory)
            index.write_text(json.dumps({"weight_map": {"model.weight": "../model.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "unsafe"):
                checkpoint.Checkpoint(directory)

    def test_hf_checkpoint_roundtrip_fp4_and_fp8_raw_storage(self):
        class Pair(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.quant = torch.nn.Module()
                self.quant.weight = torch.nn.Parameter(torch.empty((32, 32), dtype=torch.float8_e4m3fn))
                self.quant.scale = torch.nn.Parameter(torch.empty((1, 1), dtype=torch.float8_e8m0fnu))
                self.experts = torch.nn.ModuleList([torch.nn.Module()])
                self.experts[0].weight = torch.nn.Parameter(torch.empty((32, 16), dtype=torch.float4_e2m1fn_x2))
                self.experts[0].scale = torch.nn.Parameter(torch.empty((32, 1), dtype=torch.float8_e8m0fnu))
        source, destination = Pair(), Pair()
        checkpoint.initialize(source, 576)
        # Use a tiny dataclass with the config fields the serializer consumes.
        from dataclasses import make_dataclass
        args = make_dataclass("Args", [("image_token_id", int), ("max_seq_len", int),
                                      ("rope_factor", float), ("beta_fast", int), ("beta_slow", int),
                                      ("original_seq_len", int)])(63, 16, 1., 32, 1, 0)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "checkpoint"
            checkpoint.write_checkpoint(source, args, directory)
            checkpoint.Checkpoint(directory).load(destination)
            for (name, left), (_, right) in zip(source.named_parameters(), destination.named_parameters()):
                self.assertEqual(evidence.tensor_hash(left), evidence.tensor_hash(right), name)
            packed = checkpoint.Checkpoint(directory).tensor("model.experts.0.weight").clone()
            self.assertEqual(packed.dtype, torch.int8)
            self.assertEqual(checkpoint.hf_name("layers.2.attn.wq_b.scale"), "model.layers.2.self_attn.wq_b.weight_scale_inv")
            from safetensors.torch import load_file
            reader = checkpoint.Checkpoint(directory)
            shard = directory / reader.weight_map["model.experts.0.weight"]
            encoded = {name: value.clone() for name, value in load_file(shard).items()}
            encoded["model.experts.0.weight"] = packed.view(torch.uint8)
            save_file(encoded, str(shard))
            with self.assertRaisesRegex(ValueError, "signed packed bytes"):
                checkpoint.Checkpoint(directory).load(destination)
            encoded["model.experts.0.weight"] = packed
            encoded["model.experts.0.weight_scale_inv"] = torch.ones((32, 2), dtype=torch.float32).to(torch.float8_e8m0fnu)
            save_file(encoded, str(shard))
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                checkpoint.Checkpoint(directory).load(destination)

    def test_calibration_accounts_expert_branches_without_excusing_semantic_gaps(self):
        expert = "position.00001.kernel.fp4_gemm.site.mtp.0.ffn.experts."
        fixed = "position.00001.kernel.sparse_attn.site.layers.0.attn.forward.call.0000.output"
        left = {"position.00001.logits": torch.tensor([[1., 0.]]), fixed: torch.ones((1, 2)),
                expert + "1.w1.weight.token_rows.0.output": torch.ones((1, 2)),
                expert + "3.w1.weight.token_rows.0_1.output": torch.ones((2, 2))}
        right = {"position.00001.logits": torch.tensor([[0., 1.]]), fixed: torch.ones((1, 2)),
                 expert + "2.w1.weight.token_rows.0.output": torch.ones((1, 2)),
                 expert + "3.w1.weight.token_rows.0_1.output": torch.ones((1, 2))}
        result = evidence.calibrate(left, right)
        self.assertTrue(result["required_semantic_complete"])
        self.assertEqual(result["accounting"]["baseline_only"], 1)
        self.assertEqual(result["accounting"]["perturbed_only"], 1)
        self.assertEqual(result["accounting"]["incompatible_pairs"], 1)
        self.assertEqual(result["accounting"]["aligned_compatible_tensors"], 2)
        self.assertEqual(result["observed_envelope"]["min_top1_agreement"], 0.)
        self.assertIn(expert + "1.w1.weight.token_rows.0.output", result["topology_disagreements"]["baseline_only"])
        del right[fixed]
        missing = evidence.calibrate(left, right)
        self.assertFalse(missing["required_semantic_complete"])
        self.assertIn(fixed, missing["required_semantic_gaps"])
        right[fixed] = torch.ones((1, 3))
        incompatible = evidence.calibrate(left, right)
        self.assertFalse(incompatible["required_semantic_complete"])
        self.assertIn(fixed, incompatible["required_semantic_gaps"])

    def test_calibration_reports_actual_kl_and_disagreements(self):
        left = {"position.00000.logits": torch.tensor([[1., 0.]]), "route": torch.tensor([0, 1])}
        right = {"position.00000.logits": torch.tensor([[0., 1.]]), "route": torch.tensor([0, 2])}
        result = evidence.calibrate(left, right)
        self.assertAlmostEqual(result["per_position"][0]["kl"], .4621171572600098)
        self.assertEqual(result["observed_envelope"]["min_top1_agreement"], 0.)
        self.assertEqual(result["decisions"]["route"]["different_elements"], 1)
        with self.assertRaisesRegex(ValueError, "non-reproducing"):
            evidence.compare_inventories({"logits": "abc"}, {"logits": "abd"})


if __name__ == "__main__":
    unittest.main()

"""Offline C9a consumer checks using small, independently encoded tensors."""
import unittest
from unittest.mock import patch

import numpy as np

import adr066_lossless_dense as dense


class Tensor:
    def __init__(self, dtype, values):
        # BF16 and FP8 inputs are literal wire codes, not verifier conversions.
        wire = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "F8_E4M3": "u1", "F8_E8M0": "u1"}
        a = np.asarray(values, dtype=wire[dtype])
        self.dtype, self.shape, self.nbytes = dtype, a.shape, a.nbytes
        self.data = a.tobytes()

    def read(self, offset, length):
        return self.data[offset:offset + length]


class DenseComparisonTests(unittest.TestCase):
    def test_fp8_scales_across_columns_and_chunk_boundary(self):
        codes = np.full((64, 64), 0x38)  # +1
        codes[0, 0] = 0x80  # negative zero
        codes[31, 32] = 0x01  # smallest subnormal
        codes[32, 31] = 0xBC  # -1.5
        codes[63, 63] = 0x7E  # +448, not infinity
        source = {"layers.2.attn.wq_b.weight": Tensor("F8_E4M3", codes),
                  "layers.2.attn.wq_b.scale": Tensor("F8_E8M0", [[127, 126], [129, 143]])}
        expected = np.ones((64, 64), dtype=np.float32)
        expected[:32, 32:] = 0.5
        expected[32:, :32] = 4
        expected[32:, 32:] = 65536
        expected[0, 0], expected[31, 32] = -0.0, 1 / 1024
        expected[32, 31], expected[63, 63] = -6, 448 * 65536
        key = ("text", "blk.2.attn_q_b.weight")
        with patch.object(dense, "_CHUNK", 3072):  # room for 1.5 tile rows
            _, _, receipt = dense.verify(source, {key: Tensor("F32", expected)})
            self.assertEqual(receipt["source_bytes"], 4096 + 4)
            self.assertEqual(receipt["values"], 4096)
            expected[-1, -1] = 448
            with self.assertRaisesRegex(ValueError, "value mismatch at 4095"):
                dense.verify(source, {key: Tensor("F32", expected)})

    def test_fp8_invalid_codes_overflow_and_wrong_scale_grid(self):
        outputs = {("text", "blk.1.engram_kv.weight"): Tensor("F32", np.zeros((32, 32)))}
        for code, scales, error in ((0x7F, [[127]], "non-finite"), (0xFF, [[127]], "non-finite"),
                                    (0x7E, [[254]], "non-finite"), (0, [[255]], "invalid E8M0"),
                                    (0, [[127, 127]], "expected")):
            source = {"layers.1.engram.wkv.weight": Tensor("F8_E4M3", np.full((32, 32), code)),
                      "layers.1.engram.wkv.scale": Tensor("F8_E8M0", scales)}
            with self.subTest(code=code, scales=scales), self.assertRaisesRegex(ValueError, error):
                dense.verify(source, outputs)

    def test_dspark_does_not_round_reference_to_bf16(self):
        codes = np.full((32, 32), 0x38)
        source = {"mtp.0.main_proj.weight": Tensor("F8_E4M3", codes),
                  "mtp.0.main_proj.scale": Tensor("F8_E8M0", [[128]])}
        key = ("drafter", "fc.weight")
        _, _, receipt = dense.verify(source, {key: Tensor("BF16", np.full((32, 32), 0x4000))})
        self.assertEqual(receipt["output_bytes"], 2048)
        # The decoded value 2**-9 * 2**-126 is nonzero in F32 but rounds to zero in BF16.
        codes.fill(0)
        codes[0, 1] = 1
        source["mtp.0.main_proj.weight"] = Tensor("F8_E4M3", codes)
        source["mtp.0.main_proj.scale"] = Tensor("F8_E8M0", [[1]])
        with self.assertRaisesRegex(ValueError, "value mismatch at 1"):
            dense.verify(source, {key: Tensor("BF16", np.zeros((32, 32)))})

    def test_engram_gate_is_full_precision_product_of_both_inputs(self):
        source = {"layers.14.engram.q_weight": Tensor("BF16", [[0x4800, 0x3F81]]),
                  "layers.14.engram.k_weight": Tensor("BF16", [[0xC000, 0x3F81]])}
        key = ("text", "blk.14.engram_gate.weight")
        consumed, _, receipt = dense.verify(source, {key: Tensor("F32", [[-262144, (129 / 128) ** 2]])})
        self.assertIn("layers.14.engram.k_weight", consumed)
        self.assertEqual(receipt["values"], 2)
        with self.assertRaisesRegex(ValueError, "value mismatch at 1"):
            dense.verify(source, {key: Tensor("F32", [[-262144, 1.015625]])})
        del source["layers.14.engram.k_weight"]
        with self.assertRaisesRegex(ValueError, "missing dense tensor .*k_weight"):
            dense.verify(source, {key: Tensor("F32", [[131072, 129 / 128]])})

    def test_swiglu_split_requires_both_halves_in_order(self):
        source = {"vision.blocks.4.mlp.w1.weight": Tensor("BF16", [[0x3F80, 0x4000], [0x4040, 0x4080]])}
        gate, up = ("projector", "v.blk.4.ffn_gate.weight"), ("projector", "v.blk.4.ffn_up.weight")
        first, second = Tensor("BF16", [[0x3F80, 0x4000]]), Tensor("BF16", [[0x4040, 0x4080]])
        _, _, receipt = dense.verify(source, {gate: first, up: second})
        self.assertEqual(receipt["source_bytes"], 8)
        self.assertEqual(receipt["output_tensors"], 2)
        with self.assertRaisesRegex(ValueError, "value mismatch"):
            dense.verify(source, {gate: second, up: first})
        with self.assertRaisesRegex(ValueError, "missing dense tensor .*ffn_up"):
            dense.verify(source, {gate: first})

    def test_patch_stem_reshapes_without_reordering_channels(self):
        pixels = np.arange(3 * 14 * 14).reshape(1, 3, 14, 14)
        source = {"vision.patch_embed.proj.weight": Tensor("F16", pixels.reshape(1, -1))}
        key = ("projector", "v.patch_embd.weight")
        _, _, receipt = dense.verify(source, {key: Tensor("F16", pixels)})
        self.assertEqual(receipt["values"], 588)
        with self.assertRaisesRegex(ValueError, "value mismatch"):
            dense.verify(source, {key: Tensor("F16", pixels[:, ::-1])})
        with self.assertRaisesRegex(ValueError, "expected"):
            dense.verify(source, {key: Tensor("F16", pixels.reshape(1, -1))})

    def test_only_draft_vision_bias_is_source_only(self):
        draft = "mtp.0.ffn.gate.bias_vl"
        source = {draft: Tensor("F32", np.zeros(128)),
                  "mtp.0.ffn.gate.bias": Tensor("F32", np.zeros(128)),
                  "layers.0.ffn.gate.bias_vl": Tensor("F32", [1, -1]),
                  "layers.0.ffn.gate.bias": Tensor("F32", [-1, 1])}
        vl, text = ("text", "blk.0.exp_probs_b_vl.bias"), ("text", "blk.0.exp_probs_b.bias")
        outputs = {vl: Tensor("F32", [1, -1]), text: Tensor("F32", [-1, 1])}
        outputs["drafter", "blk.0.exp_probs_b.bias"] = Tensor("F32", np.zeros(128))
        _, _, receipt = dense.verify(source, outputs)
        self.assertEqual([item["name"] for item in receipt["excluded"]], [draft])
        with self.assertRaisesRegex(ValueError, "missing dense tensor .*exp_probs_b_vl"):
            dense.verify(source, {text: outputs[text]})
        with self.assertRaisesRegex(ValueError, "value mismatch"):
            dense.verify(source, {text: outputs[text], vl: outputs[text]})
        source[draft] = Tensor("F32", np.full(128, -0.0))
        with self.assertRaisesRegex(ValueError, "differs from"):
            dense.verify(source, outputs)
        source[draft] = Tensor("F32", np.full(128, np.nan))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            dense.verify(source, outputs)

    def test_head_rejects_matching_infinities_signed_zero_change_and_truncation(self):
        key = ("text", "output.weight")
        inf = Tensor("BF16", [[0x7F80]])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            dense.verify({"head.weight": inf}, {key: inf})
        source = {"head.weight": Tensor("BF16", [[0x8000]])}
        with self.assertRaisesRegex(ValueError, "value mismatch"):
            dense.verify(source, {key: Tensor("BF16", [[0]])})
        short = Tensor("BF16", [[0x8000]])
        short.data = short.data[:-1]
        with self.assertRaisesRegex(ValueError, "short BF16 read"):
            dense.verify(source, {key: short})


if __name__ == "__main__":
    unittest.main()

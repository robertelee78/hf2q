"""Small original-source trajectories; not a real-weight/long-context verdict."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from adr066_m2_oracle import arithmetic, text
from adr066_m2_oracle.compiled import build, Kernel
from adr066_oracle.graft_donor import tensor_sha
from adr066_oracle.reference import reference


SOURCE = os.environ.get('ADR066_OFFICIAL_SOURCE')


def _fill(module, seed):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, value in module.named_parameters():
            # All tiny test operands are BF16/F32, not an approximation to the
            # real artifact's decoded quantized operands.
            data = torch.randn(value.shape, generator=generator, dtype=torch.float32) * 0.05
            if name.endswith('norm.weight'):
                data.add_(1.)
            value.copy_(data)
            setattr(value, '_adr066_source_dtype', value.dtype)
    return module.eval()


class TinyWeights:
    def __init__(self, model, args):
        self.model, self.args = model, args

    def embedding(self):
        return _fill(torch.nn.Embedding(self.args.vocab_size, self.args.dim), 70)

    def block(self, layer, layout):
        block = self.model.Block(layer, self.args, layout)
        if block.engram is not None:
            # The original forward reads identical explicit BF16 rows in both
            # paths; no FP8 storage/decoder claim is made by this fixture.
            block.engram.embed = torch.nn.Embedding(
                layout.num_embeddings[block.engram.layer_hash_index], layout.head_dim)
        return _fill(block, layer + 101)

    def head(self):
        return (_fill(self.model.RMSNorm(self.args.dim, self.args.norm_eps), 201),
                _fill(self.model.ParallelHead(self.args.vocab_size, self.args.dim), 202))

    def release_block(self):
        pass


def _args(model):
    model.default_dtype = torch.bfloat16
    return model.ModelArgs(
        max_batch_size=1, max_seq_len=24, n_layers=6, n_mtp_layers=0,
        dim=32, vocab_size=64, moe_inter_dim=32, expert_dtype=None,
        n_heads=2, head_dim=32, rope_head_dim=8, q_lora_rank=32,
        o_groups=2, o_lora_rank=16, window_size=4, index_n_heads=2,
        index_head_dim=32, index_topk=3, n_routed_experts=3, n_activated_experts=2,
        hc_mult=2, hc_sinkhorn_iters=3, norm_eps=1e-6,
        compress_ratios=(0, 2, 2, 1, 1, 1), kv_source_layers=(1, 3),
        index_source_layers=(1, 3, 5), candidate_source_layer=3,
        candidate_topk_blocks=1, candidate_block_size=2,
        engram_layer_ids=(1, 4), engram_num_embeddings=(256, 256),
        engram_max_ngram_size=3, engram_vocab_size=17, engram_n_heads=2,
        engram_head_dim=32, engram_compressed_vocab_size=32)


@torch.inference_mode()
def _serial(weights, ids, positions, kernel, types=None, initial=None, *,
            position_observer=None, sparse_observer=None):
    model, args = weights.model, weights.args
    for name in text._SHARED:
        setattr(model.shared_attn, name, None)
    layout = model.EngramLayout.from_args(args)
    blocks = [weights.block(layer, layout) for layer in range(args.n_layers)]
    state = model.NgramHashState(args, layout, None)
    state.cache.zero_()
    embedding, (norm, head) = weights.embedding(), weights.head()
    rows, all_hashes = [], []
    with arithmetic.arithmetic(model, kernel, sparse_observer=sparse_observer):
        for p, token in enumerate(ids):
            if position_observer is not None:
                position_observer(p)
            mask = None if types is None else types[:, p:p + 1] >= 0
            hashes = state(torch.tensor([[token]], dtype=torch.int64), p,
                           None if mask is None else ~mask)
            all_hashes.append(hashes)
            value = embedding(torch.tensor([[token]], dtype=torch.int64)) if initial is None else initial[:, p:p + 1]
            hidden = value.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
            mix = model.make_identity_pre_mix(hidden, args.hc_mult)
            for block in blocks:
                if block.engram is not None:
                    hidden = block.engram(hidden, hashes[:, :, block.engram.layer_hash_index],
                                          None if mask is None else ~mask)
                hidden, mix = block(hidden, p, mix, mask)
            if p + 1 in positions:
                value = blocks[-1].hc_pre(hidden, mix)
                rows.append(head(norm(value), full_logits=True)[0, 0])
    final = dict(compress_kv=model.shared_attn.compress_kv[:, :len(ids)],
                 index_k=model.shared_attn.index_k[:, :len(ids)])
    return (torch.stack(rows).float().numpy(), tensor_sha(torch.cat(all_hashes, dim=1)),
            {key: tensor_sha(value) for key, value in final.items()})


@unittest.skipUnless(SOURCE, 'set ADR066_OFFICIAL_SOURCE to authenticated original1214 files')
class SerialTrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory(prefix='adr066-m2-serial-')
        cls.kernel = Kernel(build(Path(cls.directory.name) / 'build'), threads=1)

    @classmethod
    def tearDownClass(cls):
        cls.kernel.close()
        cls.directory.cleanup()

    def test_layer_major_matches_original_serial_through_ring_compression_and_pruning(self):
        ids, positions = list(range(13)), [1, 2, 4, 5, 9, 13]
        with tempfile.TemporaryDirectory() as folder, reference(SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            weights = TinyWeights(model, _args(model))
            expected, hashes, caches = _serial(weights, ids, positions, self.kernel)
            actual = text.prefill(weights, ids, positions, folder, kernel=self.kernel, binding={'case': 'ring-and-pruning'},
                                  capture_positions=[5])
            observed = np.fromfile(actual['file'], dtype='<f4').reshape(len(positions), 64)
            np.testing.assert_array_equal(observed.view('<u4'), expected.view('<u4'))
            self.assertEqual(actual['initial']['hash_ids_i64_sha256'], hashes)
            for key, digest in caches.items():
                self.assertEqual(actual['layers'][-1]['outputs'][key], digest)
            self.assertEqual(len(list((Path(folder) / actual['captures']).glob('*.safetensors'))), 12)

    def test_mid_producer_pause_recovers_last_complete_layer_without_reusing_partial_stream(self):
        ids, positions = list(range(13)), [2, 8, 13]
        with tempfile.TemporaryDirectory() as folder, reference(SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            weights = TinyWeights(model, _args(model))
            expected, _, _ = _serial(weights, ids, positions, self.kernel)
            calls = 0

            def stop():
                nonlocal calls
                calls += 1
                return calls == 20

            with self.assertRaises(text.Paused):
                text.prefill(weights, ids, positions, folder, kernel=self.kernel, binding={'case': 'pause'}, stop=stop)
            manifest = json.loads((Path(folder) / 'checkpoint/manifest.json').read_text())
            self.assertEqual(manifest['next_layer'], 1)
            incomplete = list((Path(folder) / 'selections').iterdir())
            self.assertEqual(len(incomplete), 1)
            self.assertFalse((incomplete[0] / 'manifest.json').exists())
            actual = text.prefill(weights, ids, positions, folder, kernel=self.kernel, binding={'case': 'pause'})
            observed = np.fromfile(actual['file'], dtype='<f4').reshape(len(positions), 64)
            np.testing.assert_array_equal(observed.view('<u4'), expected.view('<u4'))
            self.assertTrue(incomplete[0].is_dir())
            self.assertFalse((incomplete[0] / 'manifest.json').exists())
            # A completed checkpoint may rescore all rows without rerunning or
            # double-collapsing the final residual stream.
            again = text.prefill(weights, ids, positions, folder, kernel=self.kernel, binding={'case': 'pause'})
            self.assertEqual(Path(actual['file']).read_bytes(), Path(again['file']).read_bytes())

    def test_image_mask_resets_official_hash_history_and_engram_gate(self):
        ids, positions = list(range(13)), [2, 5, 6, 13]
        types = torch.tensor([[-1, -1, 0, 1, 3, -1, -1, -1, -1, -1, -1, -1, -1]], dtype=torch.int64)
        with tempfile.TemporaryDirectory() as folder, reference(SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            weights = TinyWeights(model, _args(model))
            initial = weights.embedding()(torch.tensor([ids], dtype=torch.int64)).detach()
            initial[:, 2:5].add_(0.5)
            expected, hashes, _ = _serial(weights, ids, positions, self.kernel, types, initial)
            actual = text.prefill(weights, ids, positions, folder, kernel=self.kernel, binding={'case': 'masked'},
                                  initial_hidden=initial, token_types=types)
            observed = np.fromfile(actual['file'], dtype='<f4').reshape(len(positions), 64)
            np.testing.assert_array_equal(observed.view('<u4'), expected.view('<u4'))
            self.assertEqual(actual['initial']['hash_ids_i64_sha256'], hashes)
            with self.assertRaisesRegex(ValueError, 'binding mismatch'):
                text.prefill(weights, ids, positions, folder, kernel=self.kernel, binding={'case': 'masked'})

    def test_plain_hc_gate_rows_and_native_threads_are_bit_exact_without_global_torch_changes(self):
        with reference(SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            weights = TinyWeights(model, _args(model))
            block = weights.block(3, model.EngramLayout.from_args(weights.args))
            x = torch.randn((1, 17, 2, 32), generator=torch.Generator().manual_seed(126)).to(torch.bfloat16)
            y = model.Block.hc_pre(None, x, model.make_identity_pre_mix(x, 2)).reshape(-1, 32)
            baseline = None
            with Kernel(Path(self.kernel.provenance()['loaded_library']), threads=8) as eight:
                for kernel in (self.kernel, eight):
                    with arithmetic.arithmetic(model, kernel):
                        batch = block.hc_mixes(x, block.hc_attn_fn, block.hc_attn_scale, block.hc_attn_base)
                        pieces = [block.hc_mixes(x[:, p:p + 1], block.hc_attn_fn,
                                                block.hc_attn_scale, block.hc_attn_base)
                                  for p in range(17)]
                        serial = tuple(torch.cat([row[i] for row in pieces], dim=1) for i in range(3))
                        gate = block.ffn.gate(y)
                        gate_rows = [block.ffn.gate(y[p:p + 1]) for p in range(17)]
                        serial_gate = tuple(torch.cat([row[i] for row in gate_rows], dim=0) for i in range(2))
                        for a, b in zip((*batch, *gate), (*serial, *serial_gate)):
                            self.assertEqual(tensor_sha(a), tensor_sha(b))
                        actual = [tensor_sha(value) for value in (*batch, *gate)]
                        if baseline is None:
                            baseline = actual
                        else:
                            self.assertEqual(actual, baseline)
                        # An accidental global monkeypatch would reject these
                        # unrelated Torch F64 products or the different einsum.
                        a = torch.tensor([[1., 2.]], dtype=torch.float64)
                        b = torch.tensor([[3., 4.]], dtype=torch.float64)
                        self.assertEqual(torch.nn.functional.linear(a, b).item(), 11.)
                        self.assertEqual(torch.einsum('ij,kj->ik', a, b).item(), 11.)

    def test_explicit_run_context_rejects_coercions_and_overflow_before_opening_model_files(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'output'
            for context in (True, 0, -1, 1, 2 ** 31, 8192.0):
                with self.subTest(context=context), self.assertRaisesRegex(ValueError, 'explicit context'):
                    text.run(None, None, None, [dict(ids=[1, 2])], output,
                             context=context, expert_cache_bytes=0, kernel=self.kernel)
            self.assertFalse(output.exists())

    def test_out_of_order_prediction_positions_and_out_of_range_physical_topk_are_rejected(self):
        with reference(SOURCE, [i % 32 for i in range(64)]) as (model, _, _):
            args = _args(model)
            for positions in ([2, 1], [1, 1], [0], [3], [True]):
                with self.subTest(positions=positions), self.assertRaises(ValueError):
                    text._input([1, 2], positions, args)
            for value in (-2, 0, 5):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'physical cache'):
                    text._topk(torch.tensor([[[value]]], dtype=torch.int32), 1, 1, args)


    def test_run_rejects_unknown_schedules_and_unused_or_nonintegral_slice_budgets(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'output'
            for schedule, budget in (('unknown', None), ('serial', 1024),
                                     ('canonical-prefix', None), ('canonical-prefix', True),
                                     ('canonical-prefix', 0), ('canonical-prefix', 1024.0)):
                with self.subTest(schedule=schedule, budget=budget), self.assertRaises(ValueError):
                    text.run(None, None, None, [dict(ids=[1, 2])], output,
                             context=8192, expert_cache_bytes=0, kernel=self.kernel,
                             schedule=schedule, query_byte_budget=budget)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()

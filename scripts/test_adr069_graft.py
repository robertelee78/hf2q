"""F2 mechanics, not quality. B2 source + B1 metadata enable two additional reference tests:
python3 scripts/test_adr069_graft.py --source "$SOURCE" --target "$B1"
"""
import argparse
import copy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from adr069_graft import verify_logits, verify_trace
from adr069_oracle import controls, graph, reference
from graft_probe import qwen4_bank as bank, qwen4_panel as panel
from graft_probe.qwen4_teacher import splice, tensor_sha


class Envelope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bank.locks()
        values = torch.arange(2 * bank.ROWS * 256).reshape(2, bank.ROWS, 256)
        cls.planes = {i: ((values+i).bfloat16(), (-values-i).bfloat16()) for i in bank.LAYERS}
        cls.data = bank.export(cls.planes)

    def test_replay_layout_and_identity(self):
        blob = bank.validate(self.data, bank.sha(self.data))
        decoded = bank.reload(blob)
        for i in bank.LAYERS:
            for side in (0, 1):
                self.assertTrue(torch.equal(self.planes[i][side], decoded[i][side]))
        with self.assertRaisesRegex(ValueError, 'digest'):
            bank.validate(self.data, '0'*64)
        with self.assertRaisesRegex(ValueError, 'owner'):
            bank.export(dict(list(self.planes.items())[1:]))

    def test_trace_must_cover_every_learned_plane_in_optimizer_order(self):
        payload = bank.validate(self.data, bank.sha(self.data))
        trace = [dict(layer=i, loss=[0.5]*33, teacher='a'*64, student_query='b'*64, initial='c'*64,
                      final=tensor_sha(torch.stack(self.planes[i]))) for i in bank.LAYERS]
        verify_trace(payload, trace)
        with self.assertRaises(ValueError):
            verify_trace(payload, trace[:-1])
        trace[3]['final'] = trace[4]['final']
        with self.assertRaisesRegex(ValueError, 'wrong learned plane'):
            verify_trace(payload, trace)

    def test_resealed_corruption(self):
        for name, offset in [(bank.REV, 0), (bank.C2, 0), (bank.REVIEW, 0), (bank.MODE, 0),
                             ('always_visible', 0), ('graft.region.9.k', 4), ('graft.region.0.v', 28),
                             ('graft.region.1.positions', 16), ('graft.region.0.real_start', 4)]:
            with self.subTest(name=name):
                data = self.data.copy()
                where = data.index(name.encode()) + (len(name) if offset else 0) + offset
                data[where] ^= 1
                with self.assertRaisesRegex(ValueError, 'incompatible'):
                    bank.validate(data, bank.sha(data))
        for bits in (0x3f800001, 0x7f800000, 0xffc00000):
            payload = self.data[-bank.PAYLOAD:]
            payload[0:4] = bits.to_bytes(4, 'little')
            forged = bank.header(bank.sha(payload)) + payload
            with self.assertRaisesRegex(ValueError, 'lossless'):
                bank.validate(forged, bank.sha(forged))
        data = self.data.copy()
        data[-1] ^= 1
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            bank.validate(data, bank.sha(data))


def scalar_attention(columns, q, k, v, pair):
    """Independent one-head sum; physical real columns are NOT bank-offset."""
    weighted = []
    for keys, values, indices in ((pair[0], pair[1], range(4)), (k, v, columns)):
        for col in indices:
            dot = float(torch.dot(q, keys[col]))
            weighted.append((math.exp(dot / 16), float(values[col, 0])))
    return math.fsum(w * value for w, value in weighted) / math.fsum(w for w, _ in weighted)


class Visibility(unittest.TestCase):
    def test_padding_is_not_a_query(self):
        k = torch.zeros(1, 2, 4, 256)
        mask = torch.full((1, 1, 2, 4), torch.finfo(k.dtype).min)
        mask[:, :, 1, 1] = 0
        self.assertIs(splice(k, k, mask, None)[2], mask)
        extended = splice(k, k, mask, (k[0], k[0]))[2]
        self.assertFalse((extended[0, 0, 0] == 0).any())
        self.assertEqual((extended[0, 0, 1] == 0).nonzero().flatten().tolist(), [0, 1, 2, 3, 5])

    def test_one_softmax_skips_masked_real_rows(self):
        k = torch.zeros(1, 2, 9, 256)
        v = torch.zeros_like(k)
        v[..., 0] = torch.tensor([2, 3, 4, 5, 800, 900, 950, 980, 7])
        q = torch.zeros(1, 2, 1, 256)
        q[..., 0] = 8
        pk, pv = torch.zeros(2, 4, 256), torch.zeros(2, 4, 256)
        pk[..., 0] = torch.arange(4)
        pv[..., 0] = torch.tensor([1, 13, 2, 12])
        selected = [0, 1, 2, 3, 8]
        mask = torch.full((1, 1, 1, 9), -torch.inf)
        mask[..., selected] = 0
        keys, values, bias = splice(k, v, mask, (pk, pv))
        output = ((q @ keys.transpose(-1, -2) / 16 + bias).softmax(-1) @ values)[0, 0, 0, 0]
        expected = scalar_attention(selected, q[0, 0, 0], k[0, 0], v[0, 0], (pk[0], pv[0]))
        self.assertAlmostEqual(output.item(), expected, places=5)


class Quality(unittest.TestCase):
    def test_review_recovers_first_max_and_ignores_only_finished_rows(self):
        from safetensors.torch import save
        scores = torch.zeros((2, 248320), dtype=torch.bfloat16)
        scores[0, 248046] = 1
        scores[1, 5:7] = 1
        last = scores.flip(0)
        a, b = map(tensor_sha, scores)
        item = dict(mass=[[], []], records=[dict(output=[248046], logits=[a]),
                                            dict(output=[5, 248046], logits=[b, a])])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def seal():
                raw = save({'step.0': scores, 'step.1': last})
                (root / 'logits-00.safetensors').write_bytes(raw)
                item['logits_sha256'] = bank.sha(raw)

            seal()
            verify_logits(root, 0, item)
            item['records'][1]['output'][0] = 6
            with self.assertRaisesRegex(ValueError, 'greedy decision'):
                verify_logits(root, 0, item)
            item['records'][1]['output'][0] = 5
            scores[1, 6] = 0
            seal()
            with self.assertRaisesRegex(ValueError, 'wrong row'):
                verify_logits(root, 0, item)
            scores[1, 6] = 1
            last[0, 0] = torch.nan
            seal()
            with self.assertRaisesRegex(ValueError, 'invalid BF16'):
                verify_logits(root, 0, item)

    def test_correct_case_and_terminal_required(self):
        self.assertEqual(panel.blind([2], [3], [3, 248044], True), (True, False, True))
        self.assertEqual(panel.blind([2], [3], [2, 248046], True), (True, True, True))
        for output in ([2], [2, 2, 248046], [4, 248044]):
            self.assertEqual(panel.blind([2], [3], output, True)[:2], (False, False))
        self.assertEqual(panel.sign_test(10, 0), 1/512)
        self.assertEqual(panel.sign_test(0, 0), 1)
        self.assertGreater(panel.sign_test(20, 10), 0.01)

    def test_no_promotion_or_averaging_away_regression(self):
        end = [248045, 74455, 198, 248068, 248069]
        rows = [dict(id=i, group=g, prompt=p, expected=e, ids=[i]+end, answer=[1], alternate=[2],
                     **({'teacher': [i+999]+end} if g == 'train' else {}))
                for i, (g, p, e) in enumerate(panel.cases())]
        raw = []
        for arm, batch in panel.schedule(rows):
            live = arm == 'bank'
            records = [dict(output=[2 if not live and r['group'] == 'comparison' else 1, 248046],
                            logits=[('a' if live else 'b')*64]*2) for r in batch]
            raw.append(dict(arm=arm, ids=[r['id'] for r in batch], records=records,
                            mass=[[0.5]*10 if live else []]*2))
        cost = next(b for b in raw if b['arm'] == 'bank' and rows[b['ids'][0]]['group'] == 'sum')
        cost['records'][0]['output'][0] = 42
        result = panel.score(rows, raw)
        self.assertEqual(result['efficacy']['wins'], 100)
        self.assertEqual(result['capability']['sum']['regressions'], 1)
        self.assertEqual(result['outcome'], 'hold')
        self.assertFalse(result['promotion'])
        for bad in (raw[:-1], raw + raw[:1], raw[::-1]):
            with self.assertRaises(ValueError):
                panel.score(rows, bad)
        duplicate = copy.deepcopy(rows)
        duplicate[16]['ids'] = duplicate[0]['ids']
        with self.assertRaisesRegex(ValueError, 'overlap'):
            panel.score(duplicate, raw)
        raw[2]['records'][0]['logits'][0] = 'c'*64
        with self.assertRaisesRegex(ValueError, 'fresh disabled'):
            panel.score(rows, raw)


class PinnedReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(cls, 'inputs'):
            raise unittest.SkipTest('supply --source and --target for pinned B2 boundary fixtures')
        torch.set_num_threads(1)
        source, directory = cls.inputs
        data, _ = reference.sources(source)
        cls.raw, _, _ = reference.checkpoint_metadata(directory)
        cls.ref = reference.load(data)
        controls.canonicalize(cls.ref)

    def test_competition_and_future_rows(self):
        # T selects indices from actual scores. Only 5 queries; no giant causal matrix.
        ref = self.ref
        cfg = reference.config(self.raw, tiny=False).text_config
        scores = torch.ones(1, 5, 513)
        scores[:, -1, -1] = 2
        columns = ref.select_compression_indices(scores, torch.arange(2054)[None], 2048, 4)
        q = torch.zeros(1, 16, 5, 256)
        q[..., 0] = 4
        k = torch.zeros(1, 2, 2053, 256)
        v = torch.zeros_like(k)
        v[..., 0] = torch.arange(2053) % 17
        v[..., 2048:, 0] = torch.arange(5) * 1000.
        pk = torch.ones(2, 4, 256)
        pv = pk * 4096
        mask = ref.build_attention_mask_from_topk(cfg, topk_indices=columns, query_states=q, kv_length=2053)
        keys, values, mask = splice(k, v, mask, (pk, pv))
        module = SimpleNamespace(num_key_value_groups=8, training=False)
        actual, probs = ref.eager_attention_forward(module, q, keys, values, mask, scaling=1/16)
        for row in range(5):
            # 2049-51: open tail even though this is a multi-row call. At 2052,
            # block 512 loses a tie. At 2053 it wins and block 511 is evicted.
            real = list(range(2048 + (row+1) % 4)) if row < 4 else list(range(2044)) + list(range(2048, 2053))
            allowed = list(range(4)) + [4+i for i in real]
            self.assertEqual(probs[0, 0, row].nonzero().flatten().tolist(), allowed)
            expected = scalar_attention(real, q[0, 0, row], k[0, 0], v[0, 0], (pk[0], pv[0]))
            self.assertAlmostEqual(actual[0, row, 0, 0].item(), expected, delta=0.001)

    @torch.no_grad()
    def test_split_media_raw_tail_and_recurrent_history(self):
        # One 3:1 period isolates history *before* the first intervention.
        # Later GDN values can legitimately change, but never the number of steps.
        ref = self.ref
        cfg = reference.config(self.raw, tiny=True).text_config
        cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.indexer_head_dim = 256, 16, 2, 128
        cfg.rope_parameters = self.raw['text_config']['rope_parameters']
        torch.manual_seed(1038)
        model = ref.Qwen4MoeTextModel(cfg).eval()
        for param in model.parameters():
            param.uniform_(-0.1, 0.1)
        ids = torch.tensor([[248044, 248056, 248057, 78, 11]])
        xyz = torch.tensor([[[0, 1, 1, 4, 5]], [[0, 1, 2, 4, 5]], [[0, 2, 3, 4, 5]]])
        eager = ref.eager_attention_forward
        pair = (torch.zeros(2, 4, 256), torch.ones(2, 4, 256))

        def reserved(module, q, k, v, mask, **kwargs):
            return eager(module, q, *splice(k, v, mask, pair), **kwargs)

        def capture(dispatch):
            ref.eager_attention_forward = dispatch
            cache = reference.cache(ref, cfg)
            state, outputs, raw = {}, [], []
            index = model.layers[3].self_attn.indexer
            hook = index.index_qk_proj.register_forward_hook(lambda _, args, result: raw.append(result[..., -128:]))
            try:
                for i, j in [(0, 3), (3, 4), (4, 5)]:
                    step = model(input_ids=ids[:, i:j], position_ids=xyz[..., i:j], cache=cache)
                    outputs.append(step['last_hidden_state'])
                    graph.snapshot(cache, state, f'{j}.')
                    self.assertEqual(cache.layers[3].keys.size(-2), j)
                    tail = state[f'{j}.3.tail']
                    self.assertEqual(tail.shape, (1, 4, 256))
                    self.assertFalse(tail[:, j % 4:].any())
                    if j % 4:
                        cos, sin = model.rotary_emb(step['last_hidden_state'], xyz[..., j-j%4:j])
                        self.assertTrue(torch.equal(tail[:, :j%4, :128], torch.cat(raw, 1)[:, j-j%4:j]))
                        self.assertTrue(torch.equal(tail[:, :j%4, 128:], torch.cat((cos, sin), -1)))
                self.assertTrue(torch.equal(state['3.1.conv2'], ids[:, 1:3]))
                return state, torch.cat(outputs, 1)
            finally:
                hook.remove()
                ref.eager_attention_forward = eager

        base, a = capture(eager)
        live, b = capture(reserved)
        self.assertFalse(torch.equal(a, b))
        self.assertEqual(base.keys(), live.keys())
        for site in base:
            self.assertTrue(torch.equal(base[site], live[site]), site)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path)
    parser.add_argument('--target', type=Path)
    args, rest = parser.parse_known_args()
    if args.source or args.target:
        if not (args.source and args.target):
            parser.error('need both --source and --target')
        PinnedReference.inputs = (args.source, args.target)
    unittest.main(argv=[__file__, *rest])

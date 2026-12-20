import csv
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

import adr069_profiles as c3


class ProfileEvidence(unittest.TestCase):
    def test_reference_freeze_and_corpus(self):
        self.assertEqual(c3.digest(c3.gates.FREEZE), c3.FREEZE)
        c3.gates.load()
        cases = c3.requests('coding_tools', False)['cases']
        self.assertEqual(len(cases), 31)
        self.assertEqual(len({x['chat']['messages'][-1]['content'] for x in cases[7:]}), 24)

    def test_full_vocabulary_kl_direction_ties_and_zero_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'rows.csv'
            p = np.array([[0., 0., 0.], [2., -1000., 1.]])
            q = p.copy()
            q[0, 2] = math.log(4)
            cases = [dict(ids=[0, 2])]
            result = c3.metrics(p, q, 'control', raw, cases)
            self.assertEqual(result['top1_changes'], 1)
            self.assertAlmostEqual(result['max_kl'], math.log(2)/3)
            self.assertAlmostEqual(result['mean_kl'], math.log(2)/6)
            self.assertEqual(raw.read_text().splitlines()[1].split(',')[:3], ['0', '0', '2'])
            with self.assertRaisesRegex(ValueError, 'zero reference'):
                c3.metrics(p*0, q, 'control', raw.parent / 'zero', cases)
            q[1, 1] = np.nan
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                c3.metrics(p, q, 'control', raw.parent / 'invalid', cases)

    def test_teacher_forcing_crosses_block_not_prompt_boundary(self):
        cases = [dict(ids=[0]*8 + [2]), dict(ids=[1])]
        p = np.zeros((10, 3))
        p[7, 2] = math.log(2)
        q = p.copy()
        q[7, 2] = math.log(4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.csv'
            c3.metrics(p, q, 'control', path, cases)
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[7]['next_input_id'], '2')
            self.assertAlmostEqual(float(rows[7]['reference_nll']), math.log(2))
            self.assertAlmostEqual(float(rows[7]['test_nll']), math.log(1.5))
            self.assertAlmostEqual(float(rows[7]['error_squared_norm']), math.log(2)**2)
            self.assertAlmostEqual(float(rows[7]['max_abs']), math.log(2))
            self.assertEqual((rows[9]['case'], rows[9]['position'], rows[9]['input_id']), ('1', '0', '1'))
            for end in (8, 9):
                for key in ('next_input_id', 'reference_nll', 'test_nll'):
                    self.assertEqual(rows[end][key], '')
            with self.assertRaisesRegex(ValueError, 'case boundaries'):
                c3.metrics(p, q, 'control', path.parent / 'short', cases[:1])

    def test_bf16_tape_signed_order_and_distinct_low_bits(self):
        words = np.array([[0xbf81, 0x8000, 0xbf80], [0x3f81, 0x3f82, 0x3f80]], dtype='<u2')
        expected = np.array([[-1.0078125, -0., -1.], [1.0078125, 1.015625, 1.]], dtype='<f4')
        self.assertEqual(c3.widen(words).tobytes(), expected.tobytes())
        with tempfile.TemporaryDirectory() as tmp:
            row = Path(tmp) / 'rows.csv'
            result = c3.metrics(expected, words, 'control', row, [dict(ids=[2, 1])])
            self.assertEqual(result['max_kl'], 0)
            self.assertEqual(result['top1_changes'], 0)
            self.assertEqual(result['relative_l2'], 0)

    def test_tool_argument_drift_truncation_and_media_order(self):
        case = c3.requests('coding_tools', True)['cases'][0]
        call = {'name': 'read_file', 'arguments': {'path': 'src/ports.rs'}}
        actual = dict(tokens=[1, 248046], valid_utf8=True,
                      assistant=dict(content=None, tool_calls=[call], reasoning_content=None))
        self.assertEqual(c3.consumer('coding_tools', 0, case, actual), 'pass')
        call['arguments']['path'] = 'tests/ports.rs'
        self.assertNotEqual(c3.consumer('coding_tools', 0, case, actual), 'pass')
        actual['assistant'].update(tool_calls=[], content='red,green')
        forward, reversed_pair = c3.requests('image', True)['cases']
        self.assertEqual(c3.consumer('image', 0, forward, actual), 'pass')
        self.assertNotEqual(c3.consumer('image', 1, reversed_pair, actual), 'pass')
        actual['tokens'].pop()
        self.assertNotEqual(c3.consumer('image', 0, forward, actual), 'pass')

    def test_panel_rejects_wrong_key_depth_and_missing_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            req = c3.requests('retrieval', False)
            c3.write(root / 'requests.json', req)
            cases = []
            for depth, case in zip([5, 50, 95], req['cases'], strict=True):
                key, question = case['chat']['messages'][0]['content']
                content = [f'row {j}: basalt\n' for j in range(200)]
                content.insert(depth * 2, key)
                content.append(question)
                cases.append(dict(ids=[9]*1536, windows=[128]*12, positions=[[i]*3 for i in range(1536)],
                                  padded_messages=[dict(role='user', content=content)], media=None, generate=512))
            plan = dict(schema='hf2q.qwen4.c3.panel.v1', panel='retrieval', head='target', cases=cases,
                        requests=c3.digest(root / 'requests.json'), cache='cold-then-contiguous',
                        mask='causal-valid-segment0')
            path = root / 'panel.json'
            c3.write(path, plan)
            c3.panel(root)
            path.unlink()
            content[190], content[191] = content[191], content[190]
            c3.write(path, plan)
            with self.assertRaisesRegex(ValueError, 'wrong padding'):
                c3.panel(root)
            path.unlink()
            cases[0]['ids'].pop()
            c3.write(path, plan)
            with self.assertRaisesRegex(ValueError, 'bad row schedule'):
                c3.panel(root)

    def test_refuses_missing_members_and_changed_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'partial'
            path.write_bytes(b'\0' * 64)
            with self.assertRaisesRegex(ValueError, 'wrong logits'):
                c3.logits(path, 1, c3.digest(path))
            path.write_bytes(b'{"model":"old","model":"new"}')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                c3.load(path)


if __name__ == '__main__':
    unittest.main()

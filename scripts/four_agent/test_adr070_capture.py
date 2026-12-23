import csv
from io import StringIO
import math
import unittest

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from adr070_answers import assess, first_difference, forced, render, shared_text
from adr070_capture import CONTROL, SOURCE, VOCAB, next_token, record
from adr070_terminals import compare, review


class PanelRows(unittest.TestCase):
    def test_rank_breaks_ties_by_id_and_retains_far_tail_loss(self):
        logits = np.array([30, -30, 30, 29], dtype='<f4')
        scratch = np.empty(4, dtype=np.float64)
        rank, nll = next_token(logits, 2, 0, scratch)
        self.assertEqual(rank, 2)
        self.assertAlmostEqual(nll, math.log(2 + math.exp(-1)))
        rank, tail = next_token(logits, 1, 0, scratch)
        self.assertEqual(rank, 4)
        self.assertAlmostEqual(tail, nll + 60)

    def test_next_id_at_cut_and_end_of_each_case(self):
        before = dict(registry=7, swap_used=0, allocated=1, process_footprint=5)
        plan = dict(bundled=False, slots=1, charge=32, capacity=2048, owners=dict(weights=10))
        admission = dict(identity='c2', arithmetic=CONTROL, qualified=False, plan=plan, before=before)
        sample = dict(before, allocated=21, process_footprint=25)
        observed = dict(sample=sample, swap_growth=0, metal_growth=20, footprint_growth=20)
        indexed, actual = [], []
        for n, start, cut, ids in [(3, 0, 1, [6, 3, 2, 1]), (7, 4, 0, [5, 0])]:
            item = dict(case=n, first_row=start, committed=len(ids), prompt=len(ids)-1,
                        continuation=1, restored_at=cut)
            indexed.append(dict(item, ids=ids))
            actual.append(dict(item, restored_key='a'*64 if cut else None, greedy=[0]*len(ids),
                               observation=observed, graph_ns=12, process_peak_rss=30))
        capture = dict(admission=admission, cases=actual)
        index = dict(context=2048, cases=indexed)
        logits = np.zeros(VOCAB, dtype='<f4')
        cases, rows = StringIO(), StringIO()
        record(index, capture, SOURCE, 'c2', 7, csv.writer(cases), csv.writer(rows), iter([logits]*6))
        scores = list(csv.DictReader(cases.getvalue().splitlines()))
        self.assertEqual([(c['correct_answer_ids'], c['first_answer_miss']) for c in scores],
                         [('0', '0'), ('1', '')])
        labels = list(csv.DictReader(rows.getvalue().splitlines()))
        self.assertEqual([(r['partition'], r['next_id'], r['next_rank']) for r in labels], [
            ('prefix', '3', '4'), ('suffix', '2', '3'), ('answer', '1', '2'),
            ('end', '', ''), ('answer', '0', '1'), ('end', '', '')])
        for row in (labels[3], labels[5]):
            self.assertEqual((row['match'], row['next_nll']), ('', ''))
        actual[0]['greedy'][-1] = 1
        with self.assertRaisesRegex(ValueError, 'wrong greedy ID at 3'):
            record(index, capture, SOURCE, 'c2', 7, csv.writer(cases), csv.writer(rows), iter([logits]*6))

    def test_paired_forcing_does_not_cross_a_request_or_count_the_end_as_an_answer(self):
        item = dict(case=7, first_row=19, restored_at=1, prompt=2, continuation=1, ids=[2, 8, 0])
        pairs = []
        for i, (phase, label) in enumerate([('prefix', '8'), ('answer', '0'), ('end', '')]):
            row = dict(case='7', row=str(19 + i), position=str(i), input_id=str(item['ids'][i]),
                       next_id=label, partition=phase, greedy_id='0', next_nll='' if not label else '0.25')
            pairs.append((row, dict(row, greedy_id='2', next_rank='3' if label else '',
                                    next_nll='' if not label else '0.75')))
        result = forced(item, iter(pairs))
        self.assertEqual(result['changes'], {'prefix': 1, 'answer': 1, 'end': 1})
        self.assertEqual(result['first']['answer'], dict(position=1, reference=0, arm=2))
        self.assertEqual((result['reference_hits'], result['arm_hits'], result['answer_tokens'],
                          result['delta_nats']), (1, 0, 1, 0.5))
        self.assertEqual(result['first_miss'], dict(reference=None, arm=dict(
            position=1, kind='payload', expected=0, greedy=2, rank=3)))
        pairs[2][1]['next_id'] = '9'
        with self.assertRaisesRegex(ValueError, 'misaligned'):
            forced(item, iter(pairs))

    def test_shared_frame_miss_does_not_hide_a_payload_loss(self):
        item = dict(case=0, first_row=0, restored_at=0, prompt=1, continuation=3,
                    ids=[render.ROLE['assistant'], render.TEXT, 0, render.END])
        pairs = []
        for i, (label, greedy) in enumerate([(render.TEXT, render.THINK), (0, 0), (render.END, render.END), ('', 2)]):
            row = dict(case='0', row=str(i), position=str(i), input_id=str(item['ids'][i]),
                       next_id=str(label), partition='end' if label == '' else 'answer',
                       greedy_id=str(greedy), next_rank='2' if greedy != label else '1', next_nll='1')
            pairs.append((row, dict(row, greedy_id='9', next_rank='4') if i == 1 else row))
        result = forced(item, iter(pairs))
        miss = dict(position=0, kind='control', expected=render.TEXT, greedy=render.THINK, rank=2)
        self.assertEqual(result['first_miss'], dict(reference=miss, arm=miss))
        self.assertEqual(result['first']['answer'], dict(position=1, reference=0, arm=9))
        self.assertEqual(result['by_label'], dict(control=dict(answer_tokens=2, reference_hits=1, arm_hits=1),
                                                  payload=dict(answer_tokens=1, reference_hits=1, arm_hits=0)))

    def test_no_continuation_has_no_miss_or_loss(self):
        item = dict(case=0, first_row=0, restored_at=0, prompt=1, continuation=0, ids=[8])
        end = dict(case='0', row='0', position='0', input_id='8', next_id='', partition='end', greedy_id='2')
        result = forced(item, iter([(end, end)]))
        self.assertEqual(result['first_miss'], dict(reference=None, arm=None))
        self.assertIsNone(result['delta_nats'])
        self.assertEqual(sum(p['answer_tokens'] for p in result['by_label'].values()), 0)

    def test_kl_keeps_seed_copies_and_separates_answer_from_unlabelled_end(self):
        item = dict(case=2, first_row=6, restored_at=2, prompt=4, continuation=1, ids=[2, 8, 3, 4, 5])
        arm = dict(cases=[{}, dict(reused_text_rows=1)])
        index = dict(cases=[dict(item, case=1), item])
        self.assertEqual(shared_text(index, arm, arm), 1)
        pairs, data = [], []
        for i, phase in enumerate(('prefix', 'prefix', 'suffix', 'answer', 'end')):
            row = dict(row=str(6+i), case='2', position=str(i), input_id=str(item['ids'][i]),
                       partition=phase, next_id=str(item['ids'][i+1]) if i < 4 else '', greedy_id='5', next_nll='1')
            pairs.append((row, dict(row, greedy_id='4', next_rank='2')))
            data.append(dict(row=str(6+i), reference='5', tested_top1='4', tested_kl=str(8-i)))
        totals = {}
        for _ in range(2):
            result = forced(item, iter(pairs), metrics=iter(data), shared=1, totals=totals)
        self.assertEqual({k: v['sum_kl'] for k, v in result['drift'].items()},
                         dict(shared_text=8, prefix=7, suffix=6, answer=5, end=4))
        self.assertEqual(totals['shared_text']['sum_kl'], 16)
        self.assertEqual(totals['answer']['top1_changes'], 2)
        self.assertEqual(totals['suffix']['worst'], dict(case=2, position=2, input_id=3))
        for bad in (dict(reference='7'), dict(tested_top1='1'), dict(row='6'), dict(tested_kl='nan')):
            with self.assertRaisesRegex(ValueError, 'misaligned|invalid KL'):
                forced(item, iter(pairs), metrics=iter(data[:-1] + [dict(data[-1], **bad)]), totals={})
        index['cases'][0]['ids'] = [9, 8, 3, 4, 5]
        with self.assertRaisesRegex(ValueError, 'wrong shared text'):
            shared_text(index, arm, arm)

    def test_free_branch_prefix_is_not_a_complete_match(self):
        self.assertEqual(first_difference([4], [4, 5]), 1)
        self.assertEqual(first_difference([4, 5], [4]), 1)
        self.assertEqual(first_difference([4, 3], [4, 5]), 1)
        self.assertIsNone(first_difference([4], [4]))


class NativeTerminals(unittest.TestCase):
    def test_nonparallel_end_is_not_a_second_token_or_a_sampled_eos(self):
        role = render.ROLE['assistant']
        call = [role, 0, render.CALL, 1, render.END]
        gold = call + [render.EOS]
        ids = [role, render.THINK, render.END] + call
        end = compare(gold, ids, 'tool_calls', render.END)
        self.assertEqual((end['generated'], end['selected'], end['first_difference'],
                          end['first_after_empty_think']), (8, 8, 1, 5))
        self.assertTrue(end['only_forced_eos_after_framing'])
        eos = compare(gold, ids, 'tool_calls', render.EOS)
        self.assertEqual((eos['generated'], eos['selected']), (8, 9))
        self.assertIsNone(eos['first_after_empty_think'])
        for changed in (ids + [render.END], ids[:-2] + [2, render.END]):
            self.assertFalse(compare(gold, changed, 'tool_calls', render.END)['only_forced_eos_after_framing'])
        self.assertFalse(compare(gold, call, 'length', render.END)['only_forced_eos_after_framing'])
        with self.assertRaisesRegex(ValueError, 'terminal'):
            compare(gold, call[:-1], 'tool_calls', render.END)
        with self.assertRaisesRegex(ValueError, 'generated IDs'):
            compare(gold, gold, 'tool_calls', render.EOS)

    def test_trace_must_identify_every_original_prompt(self):
        item = dict(ids=[4, 5, 9, render.EOS], prompt=2, continuation=2)
        pair = [dict(id='a', stage='prompt', ids=[4, 5], terminal=None, cached=0),
                dict(id='a', stage='stop', ids=[9], terminal=render.EOS, cached=0)]
        self.assertIsNone(review(item, {'a': pair}, 1)[0]['first_difference'])
        with self.assertRaisesRegex(ValueError, 'request set'):
            review(item, {'a': pair}, 2)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            review(item, {'a': pair + pair}, 1)
        with self.assertRaisesRegex(ValueError, 'prompt'):
            review(item, {'a': [dict(pair[0], ids=[4, 6]), pair[1]]}, 1)
        with self.assertRaisesRegex(ValueError, 'cache'):
            review(item, {'a': [pair[0], dict(pair[1], cached=1)]}, 1)


class FreeResponses(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer(WordLevel({'read': 0, '{"name":"read","args":{"path":"a"}}': 1, 'ok': 2}))
        self.role = render.ROLE['assistant']
        self.empty_think = [self.role, render.THINK, render.END]
        self.response = dict(ids=self.empty_think + [self.role, render.TEXT, 2, render.END],
                             terminal=render.EOS, finish='stop', error=None, text='ok', reasoning='',
                             budget=0, reasoning_tokens=0, max_tokens=12, tool_calls=[])

    def test_empty_think_can_precede_text_but_cannot_substitute_for_it(self):
        case = dict(expected_answer='ok')
        self.assertEqual(assess(self.tok, case, self.response), 'match')
        self.assertEqual(assess(self.tok, case, dict(self.response, ids=self.empty_think, text='')), 'missing text')
        with self.assertRaisesRegex(ValueError, 'native ID / S2 disagreement'):
            assess(self.tok, case, dict(self.response, text='wrong'))

    def test_tool_end_and_truncation_do_not_require_eos(self):
        call = dict(id='call', type='function', function=dict(name='read', arguments='{"path":"a"}'))
        case = dict(assessment='exact next tool', expected_assistant=dict(tool_calls=[call]))
        ids = [self.role, 0, render.CALL, 1, render.END]
        result = dict(self.response, ids=ids, text='', finish='tool_calls', terminal=render.END, tool_calls=[call])
        self.assertEqual(assess(self.tok, case, result), 'match')
        cut = dict(result, ids=ids[:-1], terminal=1, max_tokens=4, finish='length', tool_calls=[])
        self.assertEqual(assess(self.tok, case, cut), 'truncated')
        with self.assertRaisesRegex(ValueError, 'bad truncation'):
            assess(self.tok, case, dict(cut, max_tokens=5))
        wrong = dict(call, function=dict(name='read', arguments='{"path":"b"}'))
        with self.assertRaisesRegex(ValueError, 'native ID / S2 disagreement'):
            assess(self.tok, case, dict(result, tool_calls=[wrong]))
        self.assertEqual(assess(self.tok, dict(case, expected_assistant=dict(tool_calls=[wrong])), result),
                         'tool mismatch')


if __name__ == '__main__':
    unittest.main()

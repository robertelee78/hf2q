"""Tiny CPU-only construction and refusal cases, not served retrieval evidence."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from adr066_reference_wire import encode
from adr066_replay.glp_panel_wire import read_unary_text

from adr066_replay.long_retrieval import (ATOM, CONTEXTS, FOLLOW_UP, OUTPUT, TOKENIZER, atoms,
                                          plan, prompt, replay_group, verify, vocabulary)
from deepseek_omp_cache import token_hash


class RetrievalEdges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab, cls.controls = vocabulary()
        cls.text, cls.ids, cls.needles, cls.answer = prompt('small', cls.vocab, cls.controls)

    def test_positioned_records_and_permuted_answer_are_not_echoable(self):
        self.assertEqual(len(self.ids) + OUTPUT, CONTEXTS['small'])
        self.assertEqual(self.ids[:2], [0, 128803])
        self.assertEqual(self.ids[-2:], [128804, 128822])
        decoded = {i: text.replace('Ġ', ' ').replace('Ċ', '\n') for text, i in self.vocab.items()}
        self.assertEqual(''.join(decoded[t] for t in self.ids[2:-2]), self.text)
        codes = []
        for name, depth in [('River', 10), ('Forest', 50), ('Lake', 90)]:
            needle = self.needles[name]
            code = needle['code']
            self.assertEqual(self.text.count(code), 1)
            at = len(self.ids) * depth // 100
            self.assertEqual(needle['start_token'], at)
            row = ''.join(decoded[t] for t in self.ids[at:at + 12]).splitlines()[0]
            self.assertEqual(row, f'The secret code for {name} is {code}.')
            codes.append(code)
        self.assertEqual(self.answer.split(), [codes[1], codes[2], codes[0]])
        self.assertNotIn(self.answer, self.text)
        self.assertEqual(prompt('small', self.vocab, self.controls)[:2], (self.text, self.ids))

    def test_isolated_atoms_really_merge_even_at_number_and_line_boundaries(self):
        # Vocabulary membership alone doesn't imply that greedy BPE produces
        # that token. Check the reachable merges for words and all digit groups.
        model = json.loads(gzip.decompress(TOKENIZER.read_bytes()))['model']
        ranks = {tuple(pair.split(' ')): i for i, pair in enumerate(model['merges'])}
        atoms = set(ATOM.findall(self.text + FOLLOW_UP)) | {f'{i:03d}' for i in range(1000)}
        for atom in atoms:
            word = atom.replace(' ', 'Ġ').replace('\n', 'Ċ')
            parts = list(word)
            while len(parts) > 1:
                pairs = list(zip(parts, parts[1:]))
                rank, index = min((ranks.get(pair, len(ranks)), i) for i, pair in enumerate(pairs))
                self.assertLess(rank, len(ranks), atom)
                parts[index:index + 2] = [''.join(pairs[index])]
            self.assertIn(word, self.vocab)

    def setUp(self):
        p = len(self.ids)
        tokens = [self.vocab[atom.replace(' ', 'Ġ')] for atom in ATOM.findall(self.answer)]
        self.reply = {'response_id': 'r', 'content': self.answer, 'tool_fragments': [], 'reasoning': '',
                      'finish_reason': 'stop', 'usage': {'prompt_tokens': p, 'completion_tokens': len(tokens),
                      'total_tokens': p + len(tokens), 'prompt_tokens_details': {'cached_tokens': 0}}}
        self.witness = {'response_id': 'r', 'prompt_token_ids': self.ids, 'committed_token_ids': self.ids + tokens,
                        'cached_tokens': 0, 'cache_action': 'reset', 'restored_sha256': token_hash([]),
                        'fingerprint': 'ab'}
        self.prefill = [{'cached_tokens': 0, 'processed_tokens': p, 'prompt_tokens': p}]

    def check(self):
        return verify(self.reply, self.ids, self.witness, self.prefill, self.answer, self.vocab)

    def test_unary_replays_the_same_prompt_and_rejects_stream_or_ledger_drift(self):
        args = ('small', 'test', None, self.vocab, self.controls, None)
        body, *expected = plan(*args, unary=True)
        stream, *control = plan(*args)
        self.assertEqual(expected, control)
        self.assertNotIn('stream_options', body)
        self.assertEqual(stream, dict(body, stream=True, stream_options={'include_usage': True}))
        payload = encode(body)
        request = (b'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8123\r\nContent-Type: application/json\r\n'
                   b'Content-Length: %d\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n' % len(payload)) + payload
        choice = dict(index=0, finish_reason='stop', message=dict(role='assistant', content=self.answer))
        data = encode(dict(id='r', model='test', object='chat.completion', created=1, choices=[choice],
                           usage=self.reply['usage']))
        response = (b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(data)) + data
        record = dict(route='/v1/chat/completions', complete=True, http_status=200, started_ns=1,
                      send_finished_ns=2, finished_ns=4, reads=[[len(response), 3]])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'request.http').write_bytes(request)
            (root / 'response.http').write_bytes(response)
            (root / 'transport.json').write_bytes(encode(record))
            _, reply, _ = read_unary_text(root, body)
            self.assertEqual(verify(reply, self.ids, self.witness, self.prefill, self.answer,
                                    self.vocab)['committed_tokens'], len(self.witness['committed_token_ids']))
            for changed in [stream, dict(body, seed=1), dict(body, max_tokens=1)]:
                with self.assertRaises(ValueError):
                    read_unary_text(root, changed)
            with self.assertRaisesRegex(ValueError, 'settings drift'):
                read_unary_text(root, body, 8124)
            record['reads'][0][0] -= 1
            (root / 'transport.json').write_bytes(encode(record))
            with self.assertRaisesRegex(ValueError, 'unaccounted response'):
                read_unary_text(root, body)

    def test_only_visible_exact_output_counts(self):
        self.assertEqual(self.check()['cached_tokens'], 0)
        for text in (self.text, 'Here: ' + self.answer, self.answer + ' ' + self.answer, self.answer[:-1]):
            self.reply['content'] = text
            with self.assertRaisesRegex(ValueError, 'retrieval'):
                self.check()
        self.reply.update(content='', reasoning=self.answer)
        with self.assertRaisesRegex(ValueError, 'non-text'):
            self.check()
        self.reply.update(content=self.answer, reasoning='', finish_reason='length')
        with self.assertRaisesRegex(ValueError, 'truncated'):
            self.check()

    def test_correct_text_cannot_hide_truncation_or_wrong_committed_tokens(self):
        usage = self.reply['usage']
        usage['prompt_tokens'] -= 1
        usage['total_tokens'] -= 1
        with self.assertRaisesRegex(ValueError, 'prompt length'):
            self.check()
        usage['prompt_tokens'] += 1
        usage['total_tokens'] += 1
        self.witness['prompt_token_ids'] = self.ids[1:] + self.ids[:1]
        with self.assertRaisesRegex(ValueError, 'rendered prompt'):
            self.check()
        self.witness['prompt_token_ids'] = self.ids
        self.witness['committed_token_ids'][-1] = self.vocab['x']
        with self.assertRaisesRegex(ValueError, 'committed tokens'):
            self.check()

    def test_unfinished_prefill_and_false_cache_hits_fail(self):
        self.prefill[0]['processed_tokens'] -= 1
        with self.assertRaisesRegex(ValueError, 'incomplete prefill'):
            self.check()
        self.prefill[0]['processed_tokens'] += 1
        self.witness['cached_tokens'] = 1
        with self.assertRaisesRegex(ValueError, 'cache count'):
            self.check()
        self.witness.update(cached_tokens=0, restored_sha256=token_hash(self.ids[1:3]))
        with self.assertRaisesRegex(ValueError, 'cold request'):
            self.check()

    def test_reuse_is_verified_against_own_answer_not_just_a_cache_count(self):
        body, ids, _, answer = plan('small', 'test', 2, self.vocab, self.controls, None)
        committed = ids + atoms(answer, self.vocab)
        previous = {'committed_tokens': len(committed), 'committed_sha256': token_hash(committed),
                    'fingerprint': 'ab', 'response': {'content': answer}}
        follow, warm, _, revised = plan('small', 'test', 2, self.vocab, self.controls, previous)
        self.assertEqual(follow['messages'][0], body['messages'][0])
        self.assertEqual(follow['messages'][1], {'role': 'assistant', 'content': answer})
        self.assertEqual(warm[:len(committed) + 2], committed + [1, 128803])
        self.assertEqual(revised.split(), answer.split()[::-1])
        self.assertEqual(len(warm) + follow['max_tokens'], CONTEXTS['small'])
        n, p, c = len(atoms(revised, self.vocab)), len(warm), len(committed)
        self.reply.update(content=revised, usage={'prompt_tokens': p, 'completion_tokens': n, 'total_tokens': p + n,
                                                'prompt_tokens_details': {'cached_tokens': c}})
        self.witness.update(prompt_token_ids=warm, committed_token_ids=warm + atoms(revised, self.vocab),
                            cache_action='live', cached_tokens=c, restored_sha256=token_hash(committed))
        prefill = [{'processed_tokens': p, 'prompt_tokens': p, 'cached_tokens': c}]
        args = (self.reply, warm, self.witness, prefill, revised, self.vocab)
        self.assertEqual(verify(*args, previous)['cached_tokens'], c)
        for change in [{'fingerprint': 'cd'}, {'committed_tokens': c - 1}, {'committed_sha256': token_hash(ids)}]:
            with self.assertRaisesRegex(ValueError, 'restored prefix'):
                verify(*args, {**previous, **change})
        with self.assertRaisesRegex(ValueError, 'cold request'):
            verify(*args)

    def test_replay_rejects_missing_duplicate_and_foreign_witnesses(self):
        event = b'{"event":"complete","response_id":"r"}\n'
        for rows, ids, error in [([event], {'r', 's'}, 'missing'),
                                 ([event, event], {'r', 's'}, 'duplicate'),
                                 ([event], {'s'}, 'unassociated'),
                                 ([event.rstrip()], {'r'}, 'truncated')]:
            with self.assertRaisesRegex(ValueError, error):
                replay_group(iter(rows), ids)


if __name__ == '__main__':
    unittest.main()

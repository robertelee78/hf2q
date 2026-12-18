"""Adverse outcomes for the Flash-1214 production golden."""
import unittest

from deepseek41_golden import observation, panel
from deepseek_omp_cache import token_hash


class ProductionGolden(unittest.TestCase):
    def read(self, **changes):
        sequence = panel()
        next(sequence)
        call = dict(id='live-call', name='read_file', arguments={'path': 'src/config.rs'},
                    raw_arguments='{"path":"src/config.rs"}')
        call.update(changes)
        _, request = sequence.send(dict(content='', calls=[call]))
        return sequence, request['messages']

    def test_continuation_keeps_live_call(self):
        _, messages = self.read()
        tool, = messages[-2]['tool_calls']
        self.assertEqual(tool['id'], 'live-call')
        self.assertEqual(messages[-1]['tool_call_id'], 'live-call')
        self.assertEqual(tool['function']['arguments'], '{"path":"src/config.rs"}')

    def test_wrong_call_or_answer(self):
        for changes in (dict(name='ls'), dict(arguments={'path': 'src/lib.rs'}), dict(id=' ')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.read(**changes)
        with self.assertRaisesRegex(ValueError, 'continuation'):
            self.read()[0].send(dict(finish='stop', content='8123'))
        with self.assertRaisesRegex(ValueError, 'RGB'):
            sequence, _ = self.read()
            sequence.send(dict(finish='stop', content='8173'))
            sequence.send(dict(finish='stop', content='blue red'))

    def test_continuation_requires_actual_restore(self):
        previous = dict(fingerprint='abc', prompt_token_ids=[1], committed_token_ids=[1, 2])
        row = dict(event='complete', fingerprint='abc', prompt_token_ids=[1, 2, 3], committed_token_ids=[1, 2, 3, 4],
                   cache_action='live', cached_tokens=2, restored_sha256=token_hash([1, 2]))
        last = dict(processed_tokens=3, prompt_tokens=3, cached_tokens=2)
        reply = dict(content='8173', finish='stop', prompt_tokens=3, cached_tokens=2, completion_tokens=1, calls=[])
        self.assertEqual(observation(reply, row, last, previous)['lcp'], 2)
        for bad in (dict(fingerprint='def'), dict(restored_sha256=token_hash([2, 1])), dict(cache_action='reset')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                observation(reply, dict(row, **bad), last, previous)
        for bad in (dict(processed_tokens=2), dict(prompt_tokens=4), dict(cached_tokens=1)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'prefill'):
                observation(reply, row, dict(last, **bad), previous)


if __name__ == '__main__':
    unittest.main()

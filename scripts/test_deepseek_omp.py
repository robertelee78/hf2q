"""CPU-only E6 refusal controls; no provider, transcript or gate pass is simulated."""
import unittest

from adr066_reference_wire import encode
from deepseek_omp_cache import check_prefix, check_transaction, token_hash
from deepseek_omp_compare import fairness, limit
from deepseek_omp_task import check_1017_reasoning, cold_cached_bounds, parity, semantic_call
from deepseek_omp_wire import StreamFraming, TaskStream, available_rates
from omp_port_control import compare_reports


class WireEdges(unittest.TestCase):
    head = b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n'

    def test_stream_deadline_is_at_first_semantic_read_not_first_role(self):
        for count, limit in ((1, 10000), (4, 15000)):
            reply = {'timings': {'time_to_first_token_ms': 50}, 'semantic_ttft_ms': limit + 1}
            with self.assertRaisesRegex(ValueError, 'semantic TTFT'):
                cold_cached_bounds(reply, False, count)

    @staticmethod
    def chunk(data):
        return f'{len(data):x}\r\n'.encode() + data + b'\r\n'

    @staticmethod
    def event(delta):
        value = {'id': 'r', 'object': 'chat.completion.chunk', 'model': 'm',
                 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]}
        return b'data: ' + encode(value) + b'\n\n'

    def test_semantic_time_is_the_read_completing_the_event(self):
        stream = TaskStream()
        parser = StreamFraming(stream)
        parser.feed(self.head + self.chunk(self.event({'role': 'assistant'})), 10)
        parser.feed(self.chunk(self.event({'content': ' \n'})), 11)
        parser.feed(self.chunk(self.event({'tool_calls': [{'index': 0, 'id': 'call', 'type': 'function'}]})), 12)
        tool = self.event({'tool_calls': [{'index': 0, 'function': {'name': 'read'}}]})
        parser.feed(self.chunk(tool[:-1]), 20)
        self.assertNotIn('semantic', stream.first)
        parser.feed(self.chunk(tool[-1:]) + self.chunk(self.event({'content': 'x'})), 27)
        self.assertEqual(stream.first['semantic'], 27)
        self.assertEqual(stream.first['tool'], 27)
        with self.assertRaisesRegex(ValueError, 'truncated chunked'):
            parser.finish()

    def test_framing_smuggling_and_truncation_are_fatal(self):
        for malformed in (self.head.replace(b'Transfer', b'Content-Length: 0\r\nTransfer'),
                          self.head + b'0\r\n\r\ntrailing', self.head + b'5\r\nabcdeXX'):
            with self.assertRaises(ValueError):
                StreamFraming().feed(malformed)

    def test_duplicate_terminal_and_mixed_stream_ids(self):
        stream = TaskStream()
        stream.feed(self.event({'role': 'assistant'}), 10)
        with self.assertRaisesRegex(ValueError, 'ID changed'):
            stream.feed(self.event({'content': 'foreign'}).replace(b'"r"', b'"s"'), 11)
        stream.finish = 'stop'
        stream.dispatch('[DONE]', 12)
        with self.assertRaisesRegex(ValueError, 'DONE'):
            stream.dispatch('[DONE]', 13)

    def test_immediate_thinking_close_is_not_a_dropped_reasoning_stream(self):
        # An older turn's delimiter is not a witness for this response.
        prompt = [128822, 12, 128804, 128821]

        def check(ids, count, text):
            row = {'prompt_token_ids': prompt, 'committed_token_ids': prompt + ids}
            usage = {'completion_tokens_details': {'reasoning_tokens': count}}
            check_1017_reasoning(row, {'reasoning': text, 'usage': usage})

        check([128822, 36], 0, '')
        check([671, 3967, 128822, 36], 2, 'reason')
        with self.assertRaisesRegex(ValueError, 'missing generated'):
            check([36], 0, '')
        with self.assertRaisesRegex(ValueError, 'usage disagrees'):
            check([671, 128822, 36], 0, '')
        with self.assertRaisesRegex(ValueError, 'deltas disagree'):
            check([671, 128822, 36], 1, '')
        with self.assertRaisesRegex(ValueError, 'deltas disagree'):
            check([128822, 36], 0, 'spurious')

    def test_semantic_payload_cannot_be_repaired_by_replay(self):
        expected = {'name': 'write', 'arguments': {'path': 'src/lib.rs', 'content': 'Result<()>\n'}}
        parameters = {'type': 'object', 'required': ['path', 'content'],
                      'properties': {'path': {'type': 'string'}, 'content': {'type': 'string'}}}
        body = {'tools': [{'type': 'function', 'function': {'name': 'write', 'parameters': parameters}}]}
        changed = {'name': 'write', 'arguments': {'path': 'src/lib.rs', 'content': 'Result<()>'}}
        with self.assertRaisesRegex(ValueError, 'semantically wrong'):
            semantic_call([changed], body, expected)
        source = {'usage': {'prompt_tokens': 10}, 'finish_reason': 'tool_calls', 'content': '', 'reasoning': '',
                  'calls': [expected]}
        with self.assertRaisesRegex(ValueError, 'unary/SSE tool mismatch'):
            parity(source, {**source, 'calls': [changed]})


class PrefixEdges(unittest.TestCase):
    def check(self, count, *, family='1017', action='live', prompt=None, after_cancel=False, **overrides):
        prior = {'prompt_token_ids': list(range(20)), 'committed_token_ids': list(range(23)), 'fingerprint': 'ac'}
        if prompt is None:
            prompt = list(range(24))
        usage = {'prompt_tokens': len(prompt), 'completion_tokens': 1, 'total_tokens': len(prompt) + 1,
                 'prompt_tokens_details': {'cached_tokens': count}}
        row = {'event': 'complete', 'cache_action': action, 'prompt_token_ids': prompt,
               'committed_token_ids': prompt, 'cached_tokens': count, 'fingerprint': 'ac',
               'restored_sha256': token_hash(prompt[:count]), **overrides}
        return check_prefix(family, usage, row, prior, [], after_cancel=after_cancel)

    def test_append_uses_prior_output_without_overclaim(self):
        self.assertEqual(self.check(22)['lcp'], 23)
        for count in (0, 19, 24):
            with self.assertRaises(ValueError):
                self.check(count)
        with self.assertRaisesRegex(ValueError, 'restored state'):
            self.check(22, restored_sha256=token_hash([1] * 22))
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            self.check(22, fingerprint='01')

    def test_rewrite_is_not_an_append_or_blanket_0731_slack(self):
        prompt = [*range(18), 900, 901]
        self.assertEqual(self.check(17, prompt=prompt)['policy'], 'B6-rewrite')
        with self.assertRaisesRegex(ValueError, 'rewritten tail'):
            self.check(16, prompt=prompt)
        self.assertEqual(self.check(12, family='0731', action='recovery-anchor')['policy'], '0731-native-anchor')
        for count in (11, 13):
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                self.check(count, family='0731', action='recovery-anchor')
        with self.assertRaisesRegex(ValueError, 'append'):
            self.check(12, action='recovery-anchor')

    def test_cancelled_0731_suffix_must_resume_at_the_exact_live_checkpoint(self):
        self.assertEqual(self.check(12, family='0731', after_cancel=True)['cached_tokens'], 12)
        for count in (11, 13, 23):
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                self.check(count, family='0731', after_cancel=True)
        with self.assertRaisesRegex(ValueError, 'append'):
            self.check(12, family='0731')

    def test_same_cursor_is_not_another_transaction(self):
        events = []
        row = {'event': 'prefill', 'response_id': 'x', 'cached_tokens': 10, 'processed_tokens': 20, 'prompt_tokens': 50}
        check_transaction(events, row)
        for changed in (row, {**row, 'processed_tokens': 30, 'response_id': 'other'}):
            with self.assertRaisesRegex(ValueError, 'discontinuous'):
                check_transaction(events, changed)


class MatchedLimits(unittest.TestCase):
    def test_one_slow_reference_cannot_buy_slack(self):
        self.assertEqual(limit([10, 10, 10, 10, 1000])['limit'], 10)
        self.assertAlmostEqual(limit([1, 2, 3, 4, 5])['limit'], 3 * 1.025)

    def test_worst_slot_spike_fails_without_median_regression(self):
        def block(value):
            return {(i, 0): {'semantic_ttft_ms': value if i == 3 else 10} for i in range(4)}
        with self.assertRaisesRegex(ValueError, 'safety cap'):
            fairness([block(10)] * 5, [block(10)] * 4 + [block(16)], 'semantic_ttft_ms')


class PortControlEdges(unittest.TestCase):
    @staticmethod
    def reports(ratios=None):
        # Classifier inputs only, never synthetic task/transport qualification.
        before, after = [], []
        for pair, ratio in enumerate(ratios or [1] * 5, 1):
            for arm, destination in (('before', before), ('after', after)):
                order = (arm == 'after') if pair % 2 else (arm == 'before')
                start = pair * 100 + int(order) * 20
                destination.append({
                    'status': 'observed-needs-five-pair-comparison', 'arm': arm, 'pair': pair,
                    'plan': {'server_settings': {'context': 8192}}, 'sources': {}, 'omp': {},
                    'sampling': {'temperature': 0}, 'thinking': 'off', 'host': {'boot': 'same-boot'},
                    'server': {'pid': pair * 2 + int(arm == 'after')},
                    'fixture': {'verified': True}, 'task_ms': 100 * (ratio if arm == 'after' else 1),
                    'capture_started_ns': start, 'capture_finished_ns': start + 10,
                    'observations': [{'body': {'messages': ['fixed workspace/sentinel/prompt']},
                                      'generated': {'content': 'same'},
                                      'prefix': {'cached_tokens': 0 if not index else 10}}
                                     for index in range(13)]})
        return before, after

    def test_port_control_rejects_mismatched_inputs_and_settings(self):
        for key in ('plan', 'sampling'):
            before, after = self.reports()
            after[2][key] = {'changed': True}
            with self.assertRaisesRegex(ValueError, 'inputs/settings'):
                compare_reports(before, after)
        before, after = self.reports()
        after[0]['observations'][0]['body']['messages'][0] = 'different actual workspace'
        with self.assertRaisesRegex(ValueError, 'request input'):
            compare_reports(before, after)
        before, after = self.reports()
        after[1]['capture_started_ns'] = before[1]['capture_finished_ns'] + 1
        after[1]['capture_finished_ns'] = after[1]['capture_started_ns'] + 10
        with self.assertRaisesRegex(ValueError, 'alternating'):
            compare_reports(before, after)

    def test_port_control_rejects_failed_task_fixture_and_changed_output(self):
        for changed, message in (({'status': 'failed'}, 'failed task'),
                                 ({'fixture': {'verified': False}}, 'failed fixture')):
            before, after = self.reports()
            after[3].update(changed)
            with self.assertRaisesRegex(ValueError, message):
                compare_reports(before, after)
        before, after = self.reports()
        after[4]['observations'][7]['generated'] = {'calls': [{'name': 'write', 'arguments': {'content': 'wrong'}}]}
        with self.assertRaisesRegex(ValueError, 'output/tool arguments'):
            compare_reports(before, after)

    def test_port_control_rejects_missing_prefix_reuse_without_fabricating_rates(self):
        before, after = self.reports()
        after[0]['observations'][12]['prefix']['cached_tokens'] = 0
        with self.assertRaisesRegex(ValueError, 'prefix reuse'):
            compare_reports(before, after)
        self.assertEqual(available_rates(None, 100, 90, 10)['status'], 'unmeasured')
        stream = TaskStream(require_timing=False)
        stream.feed(WireEdges.event({'role': 'assistant', 'content': 'ok'}), 10)
        terminal = {'id': 'r', 'object': 'chat.completion.chunk', 'model': 'm',
                    'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 1, 'total_tokens': 11,
                              'prompt_tokens_details': {'cached_tokens': 0}}}
        stream.feed(b'data: ' + encode(terminal) + b'\n\ndata: [DONE]\n\n', 20)
        self.assertEqual(stream.result({'max_tokens': 2, 'model': 'm'},
                                      {'started_ns': 1, 'finished_ns': 30})['rates']['status'], 'unmeasured')
        strict = TaskStream()
        strict.feed(WireEdges.event({'role': 'assistant', 'content': 'ok'}), 10)
        with self.assertRaisesRegex(ValueError, 'timings'):
            strict.feed(b'data: ' + encode(terminal) + b'\n\n', 20)

    def test_port_control_one_percent_boundary_uses_all_five_pairs(self):
        result = compare_reports(*self.reports([1.01] * 5))
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(len(result['pairs']), 5)
        self.assertEqual(compare_reports(*self.reports([1.010001] * 5))['status'], 'fail')
        self.assertEqual(compare_reports(*self.reports([0.1, 1.02, 1.02, 1.02, 1.02]))['status'], 'fail')
        before, after = self.reports()
        with self.assertRaisesRegex(ValueError, 'all five'):
            compare_reports(before[:1], after[:1])


if __name__ == '__main__':
    unittest.main()

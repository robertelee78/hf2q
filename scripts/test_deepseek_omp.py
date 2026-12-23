"""CPU-only E6 refusal controls; no provider, transcript or gate pass is simulated."""
import copy
import tempfile
from pathlib import Path
import unittest

from adr066_reference_wire import encode
from deepseek_omp_cache import check_prefix, check_transaction, token_hash
from deepseek_omp_compare import fairness, limit
from deepseek_omp_task import check_1017_reasoning, cold_cached_bounds, parity, semantic_call
from deepseek_omp_wire import StreamFraming, TaskStream, available_rates
from omp_port_control import _client_inputs, _replay_coverage, compare_reports
from omp_port_task import task_output, wire_history
from deepseek_omp_task import SETTINGS
from adr066_reference_task_client import FLAGS, PIN, client_config
from adr066_reference_task_fixture import bootstrap_prompt, expected_call, final_content, turn_prompt
from adr066_reference_wire import digest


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
                    'plan': {'server_settings': {'context': 8192}}, 'plan_sha256': 'same-plan',
                    'sources': {}, 'omp': {},
                    'sampling': {'temperature': 0}, 'thinking': 'off', 'host': {'boot': 'same-boot'},
                    'server': {'pid': pair * 2 + int(arm == 'after')},
                    'fixture': {'verified': True}, 'task_completed': True,
                    'frozen_oracle': {'passed': False, 'turns': [{'passed': False, 'error': 'extra tool'}]},
                    'task_ms': 100 * (ratio if arm == 'after' else 1),
                    'capture_started_ns': start, 'capture_finished_ns': start + 10,
                    'observations': [{'body': {'messages': ['fixed workspace/sentinel/prompt']},
                                      'thinking_controls': {'requested_omp_level': 'off',
                                          'hf2q_enable_thinking': False,
                                          'chat_template_kwargs': {'thinking': False, 'enable_thinking': False}},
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
        result = compare_reports(before, after)
        self.assertEqual(result['status'], 'inconclusive-unmatched-input')
        self.assertEqual(result['greedy_comparison']['unmatched_pairs'], [1])
        self.assertTrue(result['task_completed'])
        self.assertEqual(len(result['pairs']), 5)
        self.assertFalse(result['timing']['matched_inputs'])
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
        result = compare_reports(before, after)
        self.assertEqual(result['status'], 'fail')
        self.assertEqual(result['greedy_comparison']['changed_output_pairs'], [5])
        self.assertTrue(result['task_completed'])
        self.assertEqual(len(result['pairs']), 5)

    def test_port_control_records_zero_cache_without_fabricating_rates(self):
        before, after = self.reports()
        for run in before + after:
            for row in run['observations']:
                row['prefix']['cached_tokens'] = 0
        result = compare_reports(before, after)
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(result['cache']['after'][0], [0] * 13)
        self.assertFalse(result['frozen_oracle']['after'][0]['passed'])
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

    def test_variable_request_counts_are_not_zipped_into_false_greedy_pass(self):
        before, after = self.reports()
        after[0]['observations'].append(copy.deepcopy(after[0]['observations'][-1]))
        result = compare_reports(before, after)
        self.assertEqual(result['status'], 'inconclusive-unmatched-input')
        self.assertEqual(result['greedy_comparison']['unmatched_pairs'], [1])
        self.assertEqual(len(result['pairs']), 5)

    def test_fresh_process_policy_and_invalid_cache_still_fail(self):
        before, after = self.reports()
        after[1]['server'] = before[0]['server']
        with self.assertRaisesRegex(ValueError, 'fresh dedicated server'):
            compare_reports(before, after)
        before, after = self.reports()
        after[0]['observations'][1]['prefix']['cached_tokens'] = -1
        with self.assertRaisesRegex(ValueError, 'cache count'):
            compare_reports(before, after)

    def test_replay_coverage_keeps_only_distinct_consumer_paths(self):
        rows = [
            {'turn': -1, 'phase': 'final', 'body': {'messages': [{'role': 'user'}]}},
            {'turn': 0, 'phase': 'tool', 'body': {'messages': [{'role': 'user'}]}},
            {'turn': 0, 'phase': 'final', 'body': {'messages': [{'role': 'tool'}]}},
            {'turn': 1, 'phase': 'tool', 'body': {'messages': [{'role': 'user'}]}},
            {'turn': 1, 'phase': 'tool', 'body': {'messages': [{'role': 'tool'}]}},
            {'turn': 1, 'phase': 'final', 'body': {'messages': [{'role': 'tool'}]}},
        ]
        for index, row in enumerate(rows):
            row.update(index=index, wire=f'proxy/{index:06}')
        coverage = _replay_coverage(rows)
        self.assertEqual([(entry['kind'], entry['index']) for entry in coverage['selected']], [
            ('bootstrap-prose', 0), ('tool-call', 1), ('tool-result-continuation', 2)])
        self.assertEqual(coverage['sse_transactions'], 6)
        self.assertEqual(coverage['not_replayed_indices'], [3, 4, 5])
        with self.assertRaisesRegex(ValueError, 'tool-result-continuation'):
            _replay_coverage(rows[:2])

    def test_port_control_one_percent_boundary_uses_all_five_pairs(self):
        result = compare_reports(*self.reports([1.01] * 5))
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(len(result['pairs']), 5)
        self.assertEqual(compare_reports(*self.reports([1.010001] * 5))['status'], 'fail')
        self.assertEqual(compare_reports(*self.reports([0.1, 1.02, 1.02, 1.02, 1.02]))['status'], 'fail')
        before, after = self.reports()
        with self.assertRaisesRegex(ValueError, 'all five'):
            compare_reports(before[:1], after[:1])


class PortTaskEdges(unittest.TestCase):
    def output(self, mutate=None, *, extra_tool=True, turn=2, mutate_receipt=None):
        """Native print events, not a mocked client or a fabricated benchmark verdict."""
        client = {'model': 'm', 'provider': 'hf2q', 'session_id': 's', 'sentinel': 'sentinel',
                  'workspace': '/fixture/workspace', 'binary': '/omp', 'thinking': 'off',
                  'session_dir': '/fixture/sessions', 'bootstrap_prompt': 'bootstrap',
                  'prompts': ['prompt'] * 6, 'sandbox': {'text': 'policy', 'sha256': 'policy-hash'},
                  'env_sha256': 'env-hash', 'env': {}}
        planned = expected_call(turn, Path(client['workspace']), client['sentinel'])
        calls = [{'id': 'task-1', 'name': planned['name'], 'arguments': planned['arguments']}]
        outputs = ['\n'.join(planned['result_contains'])]
        if extra_tool:
            calls.append({'id': 'test-2', 'name': 'bash', 'arguments': {'command': 'cargo test 2>&1', 'i': 'Testing'}})
            outputs.append('test result: ok. 4 passed')
        events = [{'type': 'session', 'id': 's'}]
        for call, text in zip(calls, outputs):
            events.append({'type': 'message_end', 'message': {
                'role': 'assistant', 'model': 'm', 'provider': 'hf2q', 'stopReason': 'toolUse',
                'content': [dict(call, type='toolCall')]}})
            events.append({'type': 'tool_execution_start', 'toolCallId': call['id'], 'toolName': call['name'],
                           'args': {k: v for k, v in call['arguments'].items() if k != 'i'}})
            content = [{'type': 'text', 'text': text}]
            events.append({'type': 'tool_execution_end', 'toolCallId': call['id'], 'toolName': call['name'],
                           'isError': False, 'result': {'content': content}})
            events.append({'type': 'message_end', 'message': {
                'role': 'toolResult', 'toolCallId': call['id'], 'toolName': call['name'],
                'isError': False, 'content': content}})
        events.append({'type': 'message_end', 'message': {
            'role': 'assistant', 'model': 'm', 'provider': 'hf2q', 'stopReason': 'stop',
            'content': [{'type': 'text', 'text': final_content(turn, 'sentinel')}]}})
        if mutate:
            mutate(events)
        with tempfile.TemporaryDirectory() as temporary:
            stdout = Path(temporary) / 'stdout.bin'
            stdout.write_bytes(b'\n'.join(encode(e) for e in events))
            stdout.with_name('stderr.bin').write_bytes(b'')
            argv = ['/usr/bin/sandbox-exec', '-p', 'policy', '/omp', *FLAGS,
                    '--provider', 'hf2q', '--model', 'm', '--thinking', 'off',
                    '--session-dir', '/fixture/sessions', '--resume', '/fixture/sessions/real.jsonl',
                    '--', 'prompt']
            receipt = {'exit': 0, 'argv': argv, 'env': {}, 'cwd': client['workspace'],
                       'cleanup': {'reaped': True, 'process_group_absent': True, 'signals': []},
                       'confinement': {'policy_sha256': 'policy-hash', 'env_sha256': 'env-hash',
                                       'controls_verified': True}}
            for channel in ('stdout', 'stderr'):
                path = stdout.with_name(channel + '.bin')
                receipt[channel + '_bytes'] = path.stat().st_size
                receipt[channel + '_sha256'] = digest(path)
            if mutate_receipt:
                mutate_receipt(receipt)
            original = copy.deepcopy(receipt)
            result = task_output(receipt, client, turn, stdout)
            self.assertEqual(receipt, original)
            return result

    def test_extra_successful_test_preserves_false_frozen_oracle(self):
        facts = self.output()
        self.assertTrue(facts['valid'])
        self.assertEqual(len(facts['tools']), 2)
        self.assertEqual(facts['frozen_oracle'], {
            'passed': False, 'error': 'client must execute exactly the one requested real tool'})

    def test_completed_sentinel_task_keeps_prose_and_false_exact_marker_oracle(self):
        final = 'The sentinel file contains this isolated client sentinel.\n' + final_content(5, 'sentinel')
        def prose(events):
            events[-1]['message']['content'][0]['text'] = final
        facts = self.output(prose, extra_tool=False, turn=5)
        self.assertTrue(facts['valid'])
        self.assertEqual(facts['final_content'], final)
        self.assertFalse(facts['frozen_oracle']['passed'])
        self.assertEqual(facts['tools']['task-1']['end']['result']['content'],
                         [{'type': 'text', 'text': 'sentinel'}])

    def test_missing_wrong_and_nonterminal_sentinel_markers_are_rejected(self):
        for text in ('The task is complete.', final_content(5, 'other-client'),
                     final_content(4, 'sentinel'), final_content(5, 'sentinel') + '_wrong',
                     final_content(5, 'sentinel') + '\nMore text.',
                     final_content(5, 'other-client') + '\n' + final_content(5, 'sentinel')):
            with self.subTest(text=text):
                def changed(events):
                    events[-1]['message']['content'][0]['text'] = text
                with self.assertRaisesRegex(ValueError, 'final task marker'):
                    self.output(changed, extra_tool=False, turn=5)

    def test_prose_does_not_excuse_process_or_executed_sentinel_failure(self):
        def prose(events):
            events[-1]['message']['content'][0]['text'] = 'Done.\n' + final_content(5, 'sentinel')
        for change in (lambda r: r.update(exit=1), lambda r: r.update(error='timeout'),
                       lambda r: r['cleanup'].update(reaped=False),
                       lambda r: r['cleanup'].update(signals=['SIGTERM'])):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, 'failed/unclean'):
                    self.output(prose, extra_tool=False, turn=5, mutate_receipt=change)
        def wrong_sentinel(events):
            prose(events)
            for event in events:
                if event['type'] == 'tool_execution_end':
                    event['result']['content'][0]['text'] = 'other-client'
                elif event['type'] == 'message_end' and event['message']['role'] == 'toolResult':
                    event['message']['content'][0]['text'] = 'other-client'
        with self.assertRaisesRegex(ValueError, 'requested successful task tool'):
            self.output(wrong_sentinel, extra_tool=False, turn=5)

    def test_failed_extra_tool_is_hard_failure(self):
        def fail(events):
            [e for e in events if e['type'] == 'tool_execution_end'][-1]['isError'] = True
        with self.assertRaisesRegex(ValueError, 'failed/orphan'):
            self.output(fail)

    def test_wrong_model_and_changed_executed_arguments_are_hard_failures(self):
        def model(events):
            events[1]['message']['model'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'wrong model'):
            self.output(model)
        def arguments(events):
            [e for e in events if e['type'] == 'tool_execution_start'][0]['args']['path'] = '/wrong'
        with self.assertRaisesRegex(ValueError, 'executed arguments'):
            self.output(arguments)

    def test_missing_or_altered_native_result_is_hard_failure(self):
        def missing(events):
            events[:] = [e for e in events if not (
                e['type'] == 'message_end' and e['message']['role'] == 'toolResult')]
        with self.assertRaisesRegex(ValueError, 'completion'):
            self.output(missing)
        def altered(events):
            result = [e for e in events if e['type'] == 'message_end' and e['message']['role'] == 'toolResult'][0]
            result['message']['content'] = [{'type': 'text', 'text': 'fabricated result'}]
        with self.assertRaisesRegex(ValueError, 'result mismatch'):
            self.output(altered)


class PortHistoryEdges(unittest.TestCase):
    def bootstrap(self, systems, mutate=None):
        workspace = Path('/fixture/workspace')
        prompt = bootstrap_prompt(workspace, 'sentinel')
        client = {'model': 'm', 'thinking': 'off', 'workspace': str(workspace),
                  'bootstrap_prompt': prompt}
        body = {**SETTINGS, 'model': 'm', 'stream': True, 'stream_options': {'include_usage': True},
                'hf2q_enable_thinking': False,
                'chat_template_kwargs': {'thinking': False, 'enable_thinking': False},
                'tools': [{'type': 'function', 'function': {'name': name}}
                          for name in ('read', 'write', 'bash')],
                'messages': [*({'role': 'system', 'content': text} for text in systems),
                             {'role': 'user', 'content': [
                                 {'type': 'text', 'text': "<system-reminder>\nToday: 2026-12-22; current working directory: '/fixture/workspace'. Do not repeat this information in your reply.\n</system-reminder>"},
                                 {'type': 'text', 'text': prompt}]}]}
        reply = {'response_id': 'bootstrap', 'content': 'ready', 'reasoning': '', 'calls': []}
        receipt = {'assistants': [{'responseId': 'bootstrap', 'stopReason': 'stop',
                                  'content': [{'type': 'text', 'text': 'ready'}]}], 'tools': {}}
        if mutate:
            mutate(body)
        original = copy.deepcopy(body)
        wire_history(client, None, body, reply, -1, 0, receipt, set())
        self.assertEqual(body, original)

    def test_bootstrap_accepts_actual_zero_single_or_multiple_system_messages(self):
        for systems in ([], ['isolated system'], ['isolated system', 'ordered second system']):
            with self.subTest(systems=systems):
                self.bootstrap(systems)

    def test_missing_bootstrap_wrong_sentinel_or_startup_context_are_rejected(self):
        for mutate in (lambda b: b['messages'].pop(),
                       lambda b: b['messages'][-1]['content'].pop(),
                       lambda b: b['messages'][-1]['content'][0].update(text='unconfined startup'),
                       lambda b: b['messages'][-1]['content'][-1].update(
                           text=bootstrap_prompt(Path('/fixture/workspace'), 'other-client')),
                       lambda b: b['messages'][0].update(content=''),
                       lambda b: b['messages'].insert(1, {'role': 'assistant', 'content': 'foreign history'})):
            with self.subTest(mutate=mutate):
                with self.assertRaises(ValueError):
                    self.bootstrap(['isolated system'], mutate)

    def test_changed_model_thinking_and_greedy_limits_still_fail(self):
        for key, value in (('model', 'other'), ('hf2q_enable_thinking', True),
                           ('temperature', 0.5), ('max_tokens', 4096),
                           ('chat_template_kwargs', {'enable_thinking': True})):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    self.bootstrap([], lambda b: b.update({key: value}))

    def test_actual_isolated_config_and_prompts_are_source_bound(self):
        workspace = Path('/fixture/workspace')
        models, settings = client_config(1234, 'm', 'off', SETTINGS, 'hf2q')
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'agent').mkdir()
            paths = {'models.yml': directory / 'agent/models.yml', 'config.yml': directory / 'agent/config.yml'}
            for name, value in (('models.yml', models), ('config.yml', settings)):
                paths[name].write_bytes(encode(value))
            client = {'pin': PIN, 'provider': 'hf2q', 'thinking': 'off', 'model': 'm',
                      'workspace': str(workspace), 'sentinel': 'sentinel',
                      'bootstrap_prompt': bootstrap_prompt(workspace, 'sentinel'),
                      'prompts': [turn_prompt(turn, workspace, 'sentinel') for turn in range(6)],
                      'config_sha256': {name: digest(path) for name, path in paths.items()}}
            _client_inputs(client, directory)
            changed = copy.deepcopy(client)
            changed['bootstrap_prompt'] = bootstrap_prompt(workspace, 'other-client')
            with self.assertRaisesRegex(ValueError, 'bootstrap/task prompts'):
                _client_inputs(changed, directory)
            for change in (lambda: settings['retry'].update(enabled=True),
                           lambda: models['providers']['hf2q']['models'][0]['compat']['extraBody'].update(
                               hf2q_enable_thinking=True)):
                change()
                paths['models.yml'].write_bytes(encode(models))
                paths['config.yml'].write_bytes(encode(settings))
                with self.assertRaisesRegex(ValueError, 'config bytes'):
                    _client_inputs(client, directory)
                client['config_sha256'] = {name: digest(path) for name, path in paths.items()}
                with self.assertRaisesRegex(ValueError, 'source-bound isolated client config'):
                    _client_inputs(client, directory)

    def continuation(self, mutate=None):
        schema = {'type': 'object', 'properties': {'path': {'type': 'string'}}}
        client = {'model': 'm', 'thinking': 'off'}
        body = {**SETTINGS, 'model': 'm', 'stream': True, 'stream_options': {'include_usage': True},
                'hf2q_enable_thinking': False,
                'chat_template_kwargs': {'thinking': False, 'enable_thinking': False},
                'tools': [{'type': 'function', 'function': {'name': name, 'parameters': schema}}
                          for name in ('read', 'write', 'bash')],
                'messages': [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'request'}]}
        call = {'id': 'c', 'name': 'read', 'arguments': {'path': '/fixture/sentinel.txt'}}
        prior_reply = {'content': '', 'calls': [call]}
        current = copy.deepcopy(body)
        current['messages'] += [
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': 'c', 'type': 'function', 'function': {'name': 'read', 'arguments': '{"path":"/fixture/sentinel.txt"}'}}]},
            {'role': 'tool', 'tool_call_id': 'c', 'content': 'actual sentinel\n'}]
        reply = {'response_id': 'response-2', 'content': 'done', 'reasoning': '', 'calls': []}
        receipt = {'assistants': [{}, {'responseId': 'response-2', 'stopReason': 'stop',
                    'content': [{'type': 'text', 'text': 'done'}]}],
                   'tools': {'c': {'end': {'result': {'content': [{'type': 'text', 'text': 'actual sentinel\n'}]}}}}}
        if mutate:
            mutate(current, receipt)
        wire_history(client, (body, prior_reply), current, reply, 2, 1, receipt, {'c'})

    def test_actual_native_tool_result_is_resumed_without_sanitizing(self):
        self.continuation()

    def test_changed_result_text_and_prior_arguments_are_rejected(self):
        def text(body, receipt):
            body['messages'][-1]['content'] = 'normalized sentinel\n'
        with self.assertRaisesRegex(ValueError, 'actual tool result'):
            self.continuation(text)
        def arguments(body, receipt):
            body['messages'][-2]['tool_calls'][0]['function']['arguments'] = '{"path":"/wrong"}'
        with self.assertRaisesRegex(ValueError, 'historical tool arguments'):
            self.continuation(arguments)

    def test_missing_or_rewritten_history_and_unanswered_calls_are_rejected(self):
        mutations = (
            lambda b, r: b['messages'].pop(0),
            lambda b, r: b['messages'][0].update(content='rewritten system instructions'),
            lambda b, r: b['messages'].pop(2),
            lambda b, r: b['messages'].pop(),
            lambda b, r: b['messages'].append({'role': 'user', 'content': 'injected continuation'}),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                with self.assertRaises(ValueError):
                    self.continuation(mutate)

    def test_retry_response_not_present_in_native_history_is_rejected(self):
        def identity(body, receipt):
            receipt['assistants'][1]['responseId'] = 'different-response'
        with self.assertRaisesRegex(ValueError, 'wire/native'):
            self.continuation(identity)


if __name__ == '__main__':
    unittest.main()

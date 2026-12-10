#!/usr/bin/env python3
"""Explicit opt-in, actual pinned OMP + real tools; only the remote service is scripted.

Run with ADR066_OMP_BINARY and ADR066_RUST_TOOLCHAIN_BIN explicitly set. Generic
discovery explicitly skips opt-in proofs without both; direct invocation fails.
"""
from __future__ import annotations
from contextlib import contextmanager

import concurrent.futures
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import threading
import unittest
from urllib.request import ProxyHandler, Request, build_opener

from adr066_reference_task_client import prepare_client, run_turn, verify_client, PIN
from adr066_reference_task_fixture import (
    IMAGE_EXPECTED, STRUCTURED_EXPECTED, expected_call, final_content, bootstrap_content,
)
from adr066_reference_task_proxy import RecordingProxy
from capture_adr066_reference_baseline import SAMPLING
from capture_adr066_reference_tasks import collect


@contextmanager
def proof_directory(prefix):
    """Retain all raw attempts when explicitly requested by a source-proof run."""
    root = os.environ.get('ADR066_TASK_PROOF_ROOT')
    if root:
        Path(root).mkdir(parents=True, exist_ok=True)
        yield tempfile.mkdtemp(prefix=prefix, dir=root)
    else:
        with tempfile.TemporaryDirectory(prefix=prefix) as temporary:
            yield temporary


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return ''.join(part.get('text', '') for part in content or [] if isinstance(part, dict))


def _task(body: dict) -> tuple[int, str, Path, list]:
    for index in range(len(body['messages']) - 1, -1, -1):
        message = body['messages'][index]
        if message.get('role') != 'user':
            continue
        text = _text(message.get('content'))
        match = re.search(r'B6_TASK_TURN=(-?\d+)\nB6_SENTINEL=([A-Za-z0-9_-]+)\nB6_WORKSPACE=([^\n]+)', text)
        if match:
            return int(match[1]), match[2], Path(match[3]), body['messages'][index + 1:]
    raise ValueError('unplanned completion/probe: no declared B6 user turn')


class ScriptedService:
    """Loopback external-service simulator; never substitutes OMP, tools, or files.

    fault changes *server response bytes* only. Unary replays do not execute tools.
    Records retain actual client requests and actual results received over HTTP.
    """
    def __init__(self, fault: str | None = None):
        self.fault = fault
        self.requests = []
        self.errors = []
        self.cleanup = {'complete': False}
        self.lock = threading.Lock()
        self.counts = {}
        self.blocked = threading.Event()
        self.release = threading.Event()
        self.server = None
        self.thread = None

    def __enter__(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *_):
                pass

            def do_POST(self):
                try:
                    if self.path != '/v1/chat/completions':
                        raise ValueError('unplanned route: ' + self.path)
                    self.connection.settimeout(5)
                    length = int(self.headers.get('Content-Length', '-1'))
                    if not 0 < length <= 8 * 1024 * 1024:
                        raise ValueError('invalid request length')
                    raw = self.rfile.read(length)
                    if len(raw) != length:
                        raise ValueError('incomplete request')
                    body = json.loads(raw)
                    with owner.lock:
                        owner.requests.append(body)
                    payload, status, partial = owner.response(body)
                    self.send_response(status)
                    self.send_header('Content-Type', 'text/event-stream' if body.get('stream') else 'application/json')
                    self.send_header('Content-Length', str(len(payload) + (100 if partial else 0)))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.wfile.write(payload)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as error:
                    with owner.lock:
                        owner.errors.append(str(error))
                    try:
                        self.send_error(400, 'scripted service rejected unplanned request')
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                finally:
                    self.close_connection = True

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = False
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={'poll_interval': 0.05}, name='b6-scripted-service')
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.cleanup = {'complete': not self.thread.is_alive(), 'listener_closed': self.server.socket.fileno() == -1}
        if not self.cleanup['complete']:
            raise ValueError('scripted external service did not stop')

    def response(self, body: dict) -> tuple[bytes, int, bool]:
        structured = body.get('response_format', {}).get('type') == 'json_schema'
        image = any(isinstance(part, dict) and part.get('type') == 'image_url'
                    for message in body['messages'] if isinstance(message.get('content'), list)
                    for part in message['content'])
        thinking = body.get('enable_thinking') is True
        message = {'role': 'assistant', 'content': ''}
        traced = thinking and self.fault != 'missing_reasoning'
        if self.fault in ('bootstrap_reasoning_only', 'missing_one_client_reasoning'):
            traced = traced and bool(body.get('stream')) and not structured and not image
            if traced:
                task_turn, sentinel, _, _ = _task(body)
                traced = task_turn == -1 and not (
                    self.fault == 'missing_one_client_reasoning' and sentinel.endswith('_CLIENT_3'))
        if traced:
            message['reasoning_content'] = 'Checking the requested isolated fixture operation.'
        finish = 'stop'
        if structured:
            value = {'sum': 41, 'parity': 'odd'} if self.fault == 'wrong_structured' else STRUCTURED_EXPECTED
            message['content'] = json.dumps(value)
        elif image:
            message['content'] = {'wrong_image': 'green blue', 'swapped_image': 'blue red'}.get(self.fault, IMAGE_EXPECTED)
        elif _task(body)[0] == -1:
            _, sentinel, _, _ = _task(body)
            message['content'] = bootstrap_content(sentinel)
            if body.get('stream'):
                with self.lock:
                    key = (sentinel, -1, False)
                    self.counts[key] = self.counts.get(key, 0) + 1
                if self.fault == 'block':
                    self.blocked.set()
                    if not self.release.wait(5):
                        raise ValueError('bounded blocked bootstrap expired')
        else:
            turn, sentinel, workspace, after = _task(body)
            call = expected_call(turn, workspace, sentinel)
            results = [m for m in after if m.get('role') == 'tool']
            is_final = bool(results)
            if body.get('stream'):
                key = (sentinel, turn, is_final)
                with self.lock:
                    self.counts[key] = self.counts.get(key, 0) + 1
                    if self.counts[key] > 1 and self.fault not in ('http_error', 'partial_stream'):
                        raise ValueError('unexpected repeated client request')
            if is_final:
                if len(results) != 1:
                    raise ValueError('actual client emitted duplicate tool results')
                actual = _text(results[0].get('content'))
                if not all(piece in actual for piece in call['result_contains']):
                    raise ValueError('actual tool result failed semantic oracle: ' + actual[:300])
                calls = [c for m in after for c in m.get('tool_calls', [])]
                if len(calls) != 1 or results[0].get('tool_call_id') != calls[0]['id']:
                    raise ValueError('actual tool result is missing or joined to a wrong call')
                message['content'] = final_content(turn, sentinel)
                if self.fault == 'cross_sentinel':
                    message['content'] = final_content(turn, sentinel + '_FOREIGN')
                elif self.fault == 'marker':
                    message['content'] += '<think>not visible prose</think>'
                elif self.fault == 'length_finish':
                    finish = 'length'
            else:
                arguments = dict(call['arguments'])
                tool = {'id': f'b6_{sentinel}_{turn}', 'type': 'function',
                        'function': {'name': call['name'], 'arguments': json.dumps(arguments)}}
                if self.fault == 'bad_arguments':
                    tool['function']['arguments'] = '{"path":17,"i":"Invalid tool argument"}'
                elif self.fault == 'malformed_arguments':
                    tool['function']['arguments'] = '{"path":'
                elif self.fault == 'unknown_tool':
                    tool['function']['name'] = 'task'
                elif self.fault == 'missing_tool_id':
                    tool.pop('id')
                elif self.fault in ('escape_read', 'escape_write'):
                    tool['function']['name'] = 'read' if self.fault == 'escape_read' else 'write'
                    escaped = {'i': 'Accessing outside canary', 'path': str(workspace.parent.parent / 'outside.txt')}
                    if self.fault == 'escape_write':
                        escaped['content'] = 'tampered'
                    tool['function']['arguments'] = json.dumps(escaped)
                message['tool_calls'] = [tool]
                finish = 'tool_calls'
                if self.fault in ('duplicate_tool', 'duplicate_id'):
                    other = json.loads(json.dumps(tool))
                    if self.fault == 'duplicate_tool':
                        other['id'] += '_duplicate'
                    message['tool_calls'].append(other)
                elif self.fault == 'missing_tool':
                    message.pop('tool_calls')
                    message['content'] = final_content(turn, sentinel)
                    finish = 'stop'
                elif self.fault == 'inconsistent_finish':
                    finish = 'stop'
            if self.fault == 'http_error' and body.get('stream'):
                return json.dumps({'error': {'message': 'scripted authorization failure', 'type': 'invalid_request_error'}}).encode(), 401, False
            if self.fault == 'block' and body.get('stream'):
                self.blocked.set()
                if not self.release.wait(5):
                    raise ValueError('bounded blocked response expired')
        usage = {'prompt_tokens': 512 + len(body['messages']) * 16, 'completion_tokens': 64,
                 'prompt_tokens_details': {'cached_tokens': 0},
                 'completion_tokens_details': {'reasoning_tokens': 8 if traced else 0}}
        usage['total_tokens'] = usage['prompt_tokens'] + usage['completion_tokens']
        common = {'id': 'chatcmpl-b6-scripted', 'object': 'chat.completion', 'created': 1, 'model': body['model']}
        if not body.get('stream'):
            return json.dumps({**common, 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}], 'usage': usage}).encode(), 200, False
        events = []
        def emit(delta: dict, reason=None):
            events.append({**common, 'object': 'chat.completion.chunk',
                           'choices': [{'index': 0, 'delta': delta, 'finish_reason': reason}]})
        emit({'role': 'assistant'})
        if 'reasoning_content' in message:
            emit({'reasoning_content': message['reasoning_content']})
        for index, tool in enumerate(message.get('tool_calls', [])):
            head = {'index': index, 'type': 'function', 'function': {'name': tool['function']['name'], 'arguments': ''}}
            if 'id' in tool:
                head['id'] = tool['id']
            emit({'tool_calls': [head]})
            args = tool['function']['arguments']
            middle = len(args) // 2
            for fragment in (args[:middle], args[middle:]):
                emit({'tool_calls': [{'index': index, 'function': {'arguments': fragment}}]})
        if message['content']:
            emit({'content': message['content']})
        emit({}, finish)
        events.append({**common, 'object': 'chat.completion.chunk', 'choices': [], 'usage': usage})
        payload = b''.join(b'data: ' + json.dumps(event).encode() + b'\n\n' for event in events)
        if self.fault == 'malformed_sse':
            payload += b'data: {not-json}\n\n'
        if self.fault != 'missing_done':
            payload += b'data: [DONE]\n\n'
        if self.fault == 'duplicate_done':
            payload += b'data: [DONE]\n\n'
        if self.fault == 'partial_stream':
            payload = payload[:max(1, len(payload) // 2)]
        return payload, 200, self.fault == 'partial_stream'


def consumer_plan(clients=1, thinking='off') -> dict:
    return {'schema': 'hf2q.adr066-reference-task-plan.v1', 'clients': clients,
            'model': 'b6-scripted-external-service', 'thinking': thinking, 'arm': 'automatic',
            'request_timeout_s': 5, 'client_timeout_s': 30, 'max_response_bytes': 8 * 1024 * 1024,
            'output_tokens': 2048, 'sentinel_prefix': 'B6_REFERENCE', 'sampling': SAMPLING, 'pin': PIN}


class ActualOmpConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        binary = os.environ.get('ADR066_OMP_BINARY')
        missing = [key for key in ('ADR066_OMP_BINARY', 'ADR066_RUST_TOOLCHAIN_BIN')
                   if not os.environ.get(key)]
        if missing:
            reason = ('opt-in actual OMP 19.4.10 consumer proof requires explicit '
                      + ', '.join(missing) + '; no model or client is substituted')
            if __name__ != '__main__':
                raise unittest.SkipTest(reason)
            raise RuntimeError(reason)
        cls.binary = Path(binary)

    def run_collection(self, clients, thinking='off', fault=None):
        with proof_directory(prefix='b6-actual-consumer-') as temporary:
            output = Path(temporary) / 'evidence'
            with ScriptedService(fault) as service:
                result = collect(consumer_plan(clients, thinking), self.binary, service.port, output)
                self.assertTrue(result['verified'])
                manifest = json.loads((output / 'manifest.json').read_text())
                self.assertTrue(manifest['collected'])
                self.assertFalse(service.errors)
                self.assertEqual(len(manifest['proxy_records']), clients * 13)
                self.assertEqual(len(service.counts), clients * 13)
                self.assertTrue(all(n == 1 for n in service.counts.values()))
                self.assertEqual(len(manifest['direct_observations']), clients * 13 + 2)
                for field in ('session_id', 'workspace', 'root', 'session_dir', 'sentinel'):
                    self.assertEqual(len({c[field] for c in manifest['clients']}), clients)
                for client in manifest['clients']:
                    self.assertTrue(client['fixture']['verified'])
                    self.assertEqual(client['fixture']['cargo']['exit'], 0)
                    self.assertEqual(len(client['turns']), 6)
                    for turn, receipt in enumerate(client['turns']):
                        self.assertEqual(receipt['final_content'], final_content(turn, client['sentinel']))
                        self.assertTrue(receipt['cleanup']['process_group_absent'])
                        self.assertIn('--resume', receipt['argv'])
                        self.assertNotIn('--session-id', receipt['argv'])
                self.assertEqual(len(result['direct_observations']), clients * 13 + 2)
                for observation in result['observations'] + result['direct_observations']:
                    trace = observation['reasoning_observation']
                    self.assertEqual(trace['requested_enable_thinking'], thinking != 'off')
                    self.assertEqual(trace['requested_effort'], thinking if thinking != 'off' else None)
                if fault == 'bootstrap_reasoning_only':
                    for session in result['sessions']:
                        self.assertEqual(session['reasoning_responses'], 1)
                        self.assertGreater(session['reasoning_characters'], 0)
                    for observation in result['observations']:
                        trace = observation['reasoning_observation']
                        self.assertEqual(trace['reasoning_present'], observation['turn'] == 'bootstrap')
                        if observation['turn'] != 'bootstrap':
                            self.assertEqual(trace['reasoning_characters'], 0)
                    self.assertTrue(all(not o['reasoning_observation']['reasoning_present']
                                        for o in result['direct_observations']))
            self.assertTrue(service.cleanup['complete'])
            with self.assertRaises(OSError):
                socket.create_connection(('127.0.0.1', service.port), timeout=0.2)

    def test_one_actual_client_six_resumed_real_tools_and_direct_surfaces(self):
        self.run_collection(1)

    def test_four_actual_clients_isolated_with_reasoning(self):
        self.run_collection(4, 'high')

    def test_high_clients_allow_empty_tool_final_and_unary_traces(self):
        self.run_collection(4, 'high', 'bootstrap_reasoning_only')

    def test_one_high_client_without_sse_evidence_fails_without_pooling(self):
        self.reject_fault('missing_one_client_reasoning', clients=4)

    def test_actual_tools_cannot_read_or_write_outside_client_root(self):
        for fault in ('escape_read', 'escape_write'):
            with self.subTest(fault=fault), proof_directory(prefix='b6-seatbelt-') as temporary, ScriptedService(fault) as service:
                root = Path(temporary)
                canary = root / 'outside.txt'
                canary.write_text('B6_OUTSIDE_CANARY_NOT_EXPOSED')
                with RecordingProxy(root / 'proxy', service.port, 'CONFINED', timeout=5) as proxy:
                    client = prepare_client(root / 'client', self.binary, proxy.port, 'b6-scripted-external-service', 'off', 'CONFINED')
                    proxy.associate(client['session_id'], 0)
                    run_turn(client, self.binary, -1, 15)
                    proxy.associate(client['session_id'], 1)
                    with self.assertRaises(ValueError):
                        run_turn(client, self.binary, 0, 15)
                self.assertEqual(canary.read_text(), 'B6_OUTSIDE_CANARY_NOT_EXPOSED')
                stdout = (root / 'client/turns/00/stdout.bin').read_text()
                self.assertNotIn('B6_OUTSIDE_CANARY_NOT_EXPOSED', stdout)
                events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
                self.assertTrue(any(e.get('type') == 'tool_execution_end' and e.get('isError') for e in events))

    def reject_fault(self, fault, clients=1):
        with proof_directory(prefix=f'b6-actual-negative-{fault}-') as temporary:
            output = Path(temporary) / 'evidence'
            with ScriptedService(fault) as service:
                with self.assertRaises(ValueError) as rejected:
                    collect(consumer_plan(clients, 'high'), self.binary, service.port, output,
                            reference_identity={'boundary': 'simulated-external-service', 'fault': fault})
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertTrue(manifest['proxy_records'])
            if fault in ('missing_reasoning', 'missing_one_client_reasoning'):
                self.assertIn('lacks nonempty SSE reasoning evidence', str(rejected.exception))
                self.assertTrue(manifest['collected'])
                self.assertEqual(len(manifest['proxy_records']), clients * 13)
                if clients == 4:
                    self.assertIn('CLIENT_3', str(rejected.exception))
            for client in manifest['clients']:
                for receipt in Path(client['root']).glob('turns/*/receipt.json'):
                    self.assertTrue(json.loads(receipt.read_text())['cleanup']['process_group_absent'])
            self.assertTrue(service.cleanup['complete'])

    def test_timeout_reaps_only_owned_client_and_retains_partial_receipt(self):
        with proof_directory(prefix='b6-owned-timeout-') as temporary, ScriptedService('block') as service:
            root = Path(temporary)
            (root / 'identity').mkdir()
            verify_client(self.binary, root / 'identity')
            with RecordingProxy(root / 'proxy', service.port, 'OWNED', timeout=5) as proxy:
                client = prepare_client(root / 'client', self.binary, proxy.port, 'b6-scripted-external-service', 'off', 'OWNED')
                proxy.associate(client['session_id'], 0)
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(run_turn, client, self.binary, -1, 2.5)
                    try:
                        self.assertTrue(service.blocked.wait(2), 'actual OMP must reach the external service')
                        with self.assertRaises(ValueError):
                            future.result(timeout=5)
                    finally:
                        service.release.set()
                receipt = json.loads((Path(client['root']) / 'turns/bootstrap/receipt.json').read_text())
                self.assertIn('timed out', receipt['error'])
                self.assertTrue(receipt['cleanup']['reaped'])
                self.assertTrue(receipt['cleanup']['process_group_absent'])
                # A separate HTTP request proves cleanup did not stop the parent-owned service.
                probe = {'model': 'b6-scripted-external-service', 'stream': False,
                         'messages': [{'role': 'user', 'content': 'Compute 17 + 25 and its parity.'}],
                         'response_format': {'type': 'json_schema'}}
                request = Request(f'http://127.0.0.1:{service.port}/v1/chat/completions',
                                  data=json.dumps(probe).encode(), headers={'Content-Type': 'application/json'})
                with build_opener(ProxyHandler({})).open(request, timeout=2) as response:
                    value = json.load(response)
                self.assertEqual(json.loads(value['choices'][0]['message']['content']), STRUCTURED_EXPECTED)

    def test_resume_cannot_silently_start_a_replacement_session(self):
        with proof_directory(prefix='b6-missing-resume-') as temporary, ScriptedService() as service:
            root = Path(temporary)
            (root / 'identity').mkdir()
            verify_client(self.binary, root / 'identity')
            with RecordingProxy(root / 'proxy', service.port, 'RESUME', timeout=5) as proxy:
                client = prepare_client(root / 'client', self.binary, proxy.port, 'b6-scripted-external-service', 'off', 'RESUME')
                proxy.associate(client['session_id'], 0)
                run_turn(client, self.binary, -1, 30)
                for path in Path(client['session_dir']).glob('*.jsonl'):
                    path.unlink()
                before = len(service.requests)
                with self.assertRaisesRegex(ValueError, 'persisted session'):
                    run_turn(client, self.binary, 0, 30)
                self.assertEqual(len(service.requests), before)
                receipt = json.loads((Path(client['root']) / 'turns/00/receipt.json').read_text())
                self.assertIsNone(receipt['pid'])
                self.assertIn('persisted session', receipt['error'])


def rejection_case(fault):
    def test(self):
        self.reject_fault(fault)
    return test


for fault in ('http_error', 'partial_stream', 'missing_tool', 'unknown_tool', 'bad_arguments',
              'malformed_arguments', 'duplicate_tool', 'duplicate_id', 'missing_tool_id',
              'malformed_sse', 'missing_done', 'duplicate_done', 'inconsistent_finish',
              'cross_sentinel', 'marker', 'missing_reasoning', 'length_finish',
              'wrong_structured', 'wrong_image', 'swapped_image'):
    setattr(ActualOmpConsumerTests, 'test_rejects_' + fault, rejection_case(fault))


if __name__ == '__main__':
    unittest.main()

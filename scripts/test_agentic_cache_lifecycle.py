#!/usr/bin/env python3
"""Exercise the lifecycle shell consumer over HTTP; not model/cache qualification."""
import http.server
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest

SCRIPT = Path(__file__).with_suffix('.sh')


class LifecycleServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, failure=None):
        super().__init__(('127.0.0.1', 0), LifecycleHandler)
        self.failure = failure
        self.requests = []
        self.cancelled = threading.Event()
        self.retry_waited = False


class LifecycleHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, content, cached, finish='stop', tool_calls=None, reasoning=None):
        message = {'role': 'assistant', 'content': content}
        if tool_calls is not None:
            message['tool_calls'] = tool_calls
        if reasoning is not None:
            message['reasoning_content'] = reasoning
        body = json.dumps({
            'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
            'usage': {'prompt_tokens': 512, 'completion_tokens': 32,
                      'prompt_tokens_details': {'cached_tokens': cached}},
        }).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(request)
        messages = request['messages']
        # D5 thinking-off is valid even on a family with no reasoning channel.
        # An unbounded short probe can exhaust its cap without visible content.
        if request.get('reasoning_effort') != 'none':
            self.reply(None, 500, 'length', reasoning='unbounded reasoning')
            return
        if messages[0]['content'].startswith('This is an unrelated'):
            content = 'ISOLATION_OK'
            if self.server.failure == 'private-leak':
                content += ' lifecycle_probe'
            self.reply(content, 0)
        elif request.get('tool_choice') == 'required':
            nonce = messages[1]['content'].split('Cache lifecycle run ', 1)[1].split('.', 1)[0]
            self.reply(None, 0, 'tool_calls', [{
                'id': 'probe-call', 'type': 'function', 'function': {
                    'name': 'lifecycle_probe', 'arguments': json.dumps({'nonce': nonce})}}])
        elif len(messages) == 5:
            self.reply('CACHE_SEED_READY', 500)
        elif request['stream']:
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            event = json.dumps({'choices': [{'delta': {'content': 'ACTIVE_STREAM_STARTED'}}]})
            try:
                while True:
                    self.wfile.write(('data: ' + event + '\n\n').encode())
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                self.server.cancelled.set()
        else:
            self.server.retry_waited = not self.server.cancelled.is_set()
            if not self.server.cancelled.wait(10):
                self.send_error(504, 'active stream was not cancelled')
                return
            if self.server.failure == 'reasoning-only-retry':
                self.reply(None, 500, 'length', reasoning='ACTIVE_STREAM_STARTED in reasoning only')
            else:
                cached = 0 if self.server.failure == 'cold-retry' else 500
                self.reply('ACTIVE_STREAM_STARTED\nCancellation recovery explanation.', cached, 'length')


class LifecycleConsumerTests(unittest.TestCase):
    def run_lifecycle(self, failure=None):
        with tempfile.TemporaryDirectory() as directory:
            server = LifecycleServer(failure)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                env = dict(os.environ, BASE_URL=f'http://127.0.0.1:{server.server_port}',
                           MODEL='fixture-no-reasoning-channel', RUN_ID='consumer-contract',
                           OUT_DIR=directory, CONTEXT_LINES='1', SEMANTIC_WAIT_SECONDS='5',
                           CURL_MAX_TIME_SECONDS='15', SIBLING_SETTLE_SECONDS='1')
                result = subprocess.run(['bash', str(SCRIPT)], env=env, capture_output=True,
                                        text=True, timeout=20)
                summary = Path(directory, 'summary.json')
                receipt = json.loads(summary.read_text()) if summary.exists() else None
                return result, receipt, server.requests, server.retry_waited, server.cancelled.is_set()
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_cache_only_flow_preserves_exact_retry_and_isolation(self):
        result, receipt, requests, waited, cancelled = self.run_lifecycle()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(receipt['queued_exact_retry_cached_tokens'], 500)
        self.assertEqual(receipt['unrelated_conversation_content'], 'ISOLATION_OK')
        self.assertTrue(waited)
        self.assertTrue(cancelled)
        self.assertEqual([r['max_tokens'] for r in requests], [128, 64, 2048, 256, 64])
        self.assertTrue(all(r.get('reasoning_effort') == 'none' for r in requests))
        active, retry = requests[2:4]
        normalized_active = {k: v for k, v in active.items() if k not in ('stream', 'stream_options', 'max_tokens')}
        normalized_retry = {k: v for k, v in retry.items() if k not in ('stream', 'max_tokens')}
        self.assertEqual(normalized_active, normalized_retry)
        self.assertEqual([r['tool_choice'] for r in requests[:4]], ['required', 'auto', 'auto', 'auto'])
        self.assertTrue(all(r['tools'] == requests[0]['tools'] for r in requests[:4]))

    def test_reasoning_only_retry_is_not_visible_answer_success(self):
        result, receipt, _, _, _ = self.run_lifecycle('reasoning-only-retry')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('queued exact retry returned unexpected content', result.stderr)
        self.assertIsNone(receipt)

    def test_correct_answer_cannot_hide_cold_retry(self):
        result, receipt, _, _, _ = self.run_lifecycle('cold-retry')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('active-prefix sibling went cold', result.stderr)
        self.assertIsNone(receipt)

    def test_unrelated_response_cannot_expose_private_probe(self):
        result, receipt, _, _, _ = self.run_lifecycle('private-leak')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('unrelated conversation returned unexpected content', result.stderr)
        self.assertIsNone(receipt)


if __name__ == '__main__':
    unittest.main()

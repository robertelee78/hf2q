#!/usr/bin/env python3
"""Exercise an already running ADR-070 control. No model load or gate verdict.

Redirect stdout to a fresh JSONL. Rows are joined by run/request; wire fields
are exact base64 HTTP entity bytes (after transport framing), including SSE
comments and incomplete responses. Failures retain requests and received bytes.
--requests accepts this output or one ordinary chat request per line. Replay is
serial, not a timing reproduction. The chat and omp modes use a recording proxy
and real executables; omp reuses the pinned isolated coding fixture and sandbox.
The proxy supplies one explicit x-hf2q-session-id per client run; it does not
test client-side session discovery. Request bodies and response bytes are unmodified.
The choice panel holds instructions and tools fixed across automatic and
required calls. Text is legal for auto but still fails this tool-use task.

HF2Q_UNSAFE_EXPERIMENTS=1 "$HF2Q" inkling-control --model "$C2" --source "$H" --trace "$WORK/ids.jsonl"
In another terminal add --trace "$WORK/ids.jsonl" to any of these commands for native checks:
python3 scripts/adr070_protocol.py --mode smoke --port 8081 > smoke.jsonl
python3 scripts/adr070_protocol.py --mode ordinary > ordinary.jsonl
python3 scripts/adr070_protocol.py --requests ordinary.jsonl > replay.jsonl
python3 scripts/adr070_protocol.py --mode chat --binary "$HF2Q" > chat.jsonl
export ADR066_RUST_TOOLCHAIN_BIN="$(dirname "$(rustup which cargo)")"
python3 scripts/adr070_protocol.py --mode omp --binary "$OMP" --root "$WORK/omp" > omp.jsonl
"""
import argparse
import base64
import concurrent.futures
import hashlib
import http.client
import http.server
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import uuid


CHAT = '/v1/chat/completions'
RUNTIME = '/hf2q/v1/runtime'
ACTIVATE = '/hf2q/v1/models/activate'
MODEL = 'thinkingmachines/Inkling-2-Mini'
TOOLS = [{'type': 'function', 'function': {
    'name': name, 'description': description,
    'parameters': {'type': 'object', 'properties': properties,
                   'required': list(properties), 'additionalProperties': False},
}} for name, description, properties in [
    ('read_file', 'Read a source file', {'path': {'type': 'string'}}),
    ('replace_line', 'Change one source line in the file', {
        'path': {'type': 'string'}, 'line': {'type': 'integer'}, 'code': {'type': 'string'}}),
]]


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def encoded(body):
    return base64.b64encode(body).decode('ascii')


def user(text):
    return {'role': 'user', 'content': text}


def decode(stream, raw, emit):
    """Decode after capture, so a protocol violation cannot discard later bytes."""
    if not stream:
        result = json.loads(raw)
        emit('json', body=result)
        check(result['object'] == 'chat.completion' and len(result['choices']) == 1, result)
        choice = result['choices'][0]
        check(choice['index'] == 0, choice)
        return choice['message'], choice['finish_reason'], result
    message = {}
    calls = []
    terminal = identity = finish = None
    done = False
    for line in raw.splitlines():
        if not line.strip() or line.startswith(b':'):
            continue
        check(line.startswith(b'data:') and not done, line)
        payload = line[5:].strip()
        if payload == b'[DONE]':
            check(terminal is not None, 'missing SSE terminal')
            done = True
            continue
        packet = json.loads(payload)
        emit('chunk', body=packet)
        check(not terminal and packet['object'] == 'chat.completion.chunk', packet)
        key = tuple(packet[k] for k in ('id', 'model', 'created', 'system_fingerprint'))
        identity = identity or key
        check(key == identity and len(packet['choices']) == 1, packet)
        choice = packet['choices'][0]
        check(choice['index'] == 0, choice)
        delta = choice['delta']
        if delta.get('role'):
            check(not message and not calls, 'duplicate or late assistant role')
            message['role'] = delta['role']
        for field in ('content', 'reasoning_content'):
            if delta.get(field):
                message[field] = message.get(field, '') + delta[field]
        for event in delta.get('tool_calls', []):
            index = event['index']
            if index == len(calls):
                calls.append({'id': event['id'], 'type': event['type'],
                              'function': {'name': '', 'arguments': ''}})
            else:
                check(0 <= index < len(calls) and not event.get('id'), event)
            for key in ('name', 'arguments'):
                calls[index]['function'][key] += event.get('function', {}).get(key) or ''
        if choice.get('finish_reason'):
            finish, terminal = choice['finish_reason'], packet
    check(done, 'stream closed before [DONE]')
    if calls:
        message['tool_calls'] = calls
    return message, finish, terminal


class Recorder:
    def __init__(self, args):
        self.args = args
        self.run = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.sequence = itertools.count(1)
        self.activation = None
        self.answers = []
        self.receipts = {}
        self.failures = []

    def log(self, stage, **row):
        with self.lock:
            print(json.dumps(dict(run=self.run, stage=stage, **row), ensure_ascii=True,
                             allow_nan=False), flush=True)

    def exchange(self, path, body=None, expected=200, session=None, proxy=None):
        check(path in (CHAT, RUNTIME, ACTIVATE, '/v1/models', '/v1/embeddings', '/readyz', '/health'), path)
        number = next(self.sequence)
        start = time.monotonic_ns()

        def emit(stage, **fields):
            self.log(stage, request=number, elapsed_ns=time.monotonic_ns() - start, **fields)

        method = 'GET' if body is None else 'POST'
        headers = {'Content-Type': 'application/json'}
        if session:
            headers['x-hf2q-session-id'] = session
        emit('request', method=method, path=path, expected=expected, session=session,
             wire=encoded(body or b''), start_ns=start, sha256=hashlib.sha256(body or b'').hexdigest())
        if body:
            try:
                emit('payload', body=json.loads(body))
            except (UnicodeDecodeError, ValueError) as error:
                emit('malformed_payload', error=repr(error))
        conn = http.client.HTTPConnection('127.0.0.1', self.args.port, timeout=self.args.timeout)
        try:
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            mime = response.getheader('content-type', '')
            emit('headers', status=response.status, headers=response.getheaders())
            if proxy:
                proxy.send_response(response.status)
                proxy.send_header('Content-Type', mime)
                proxy.send_header('Connection', 'close')
                proxy.end_headers()
            raw = bytearray()
            stream = mime.startswith('text/event-stream')
            try:
                while piece := (response.readline() if stream else response.read1(65536)):
                    emit('raw', wire=encoded(piece))
                    raw.extend(piece)
                    if proxy:
                        proxy.wfile.write(piece)
                        proxy.wfile.flush()
            except http.client.IncompleteRead as error:
                if error.partial:
                    emit('raw', wire=encoded(error.partial))
                raise
            emit('received', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            check(not response.length, 'short HTTP body')
            if response.status != 200 or path != CHAT:
                value = json.loads(raw)
                emit('decoded', body=value)
                check(response.status == expected, value)
                if expected == 503:
                    check(value['error']['type'] == 'server_error' and value['error']['code'] == 'engine_failed', value)
                elif expected != 200:
                    check(value['error']['type'] == 'invalid_request_error' and value['error']['param']
                          and value['error']['code'], value)
                return value
            req = json.loads(body)
            answer, finish, packet = decode(stream, raw, emit)
            usage = packet.get('usage')
            settings = json.loads(response.getheader('x-hf2q-inkling-settings'))
            emit('decoded', id=packet['id'], answer=answer, finish=finish, usage=usage, model=packet['model'],
                 activation=packet['system_fingerprint'], settings=settings)
            check(response.status == expected and stream == req.get('stream', False), req)
            check(packet['model'] == req['model'] and packet['system_fingerprint'] == self.activation, packet)
            check(answer['role'] == 'assistant' and finish in ('stop', 'length', 'tool_calls'), answer)
            calls = answer.get('tool_calls', [])
            check(bool(calls) == (finish == 'tool_calls'), answer)
            check(len(set(c['id'] for c in calls)) == len(calls), calls)
            for call in calls:
                fn = call['function']
                check(call['id'] and call['type'] == 'function' and fn['name'] and
                      isinstance(json.loads(fn['arguments']), dict), call)
            if not stream or req.get('stream_options', {}).get('include_usage'):
                n = usage['completion_tokens']
                prompt = usage['prompt_tokens']
                check(n + prompt == usage['total_tokens'] and 0 < n <= settings['max_tokens'], usage)
                check(0 <= usage['prompt_tokens_details']['cached_tokens'] <= prompt, usage)
                if not stream:
                    check(int(response.getheader('x-hf2q-cached-tokens')) ==
                          usage['prompt_tokens_details']['cached_tokens'], usage)
                reasoning = usage['completion_tokens_details']['reasoning_tokens']
                check(0 <= reasoning <= min(n, settings['budget']), usage)
                check(bool(reasoning) == bool(answer.get('reasoning_content')), answer)
            with self.lock:
                check(packet['id'] not in self.receipts, 'duplicate completion ID')
                self.receipts[packet['id']] = finish, usage
            self.answers.append((req, answer, finish))
            return answer, finish, usage, settings
        except Exception as error:
            emit('failure', error=repr(error))
            raise
        finally:
            conn.close()

    def verify_trace(self, path):
        """Join by completion ID even if the client did not request SSE usage."""
        records = {key: [] for key in self.receipts}
        with path.open() as source:
            for row in map(json.loads, source):
                if row['id'] in records:
                    records[row['id']].append(row)
        previous = []
        for key, rows in records.items():
            finish, usage = self.receipts[key]
            prompt, output = rows
            ids, n = prompt['ids'], prompt['cached']
            check(prompt['stage'] == 'prompt' and output['stage'] == finish and
                  output['cached'] == n and 0 <= n < len(ids), key)
            if usage is not None:
                check(usage['prompt_tokens'] == len(ids) and usage['completion_tokens'] == len(output['ids'])
                      and usage['prompt_tokens_details']['cached_tokens'] == n, usage)
            for header in output['headers']:
                i = header['offset']
                check(0 < i < len(output['ids']) and output['ids'][i-1] == 200001 and
                      output['ids'][i] in dict(header['allowed']), header)
            self.log('native', id=key, prompt=len(ids), cached=n, suffix=len(ids)-n,
                     generated=len(output['ids']), terminal=output['terminal'], headers=output['headers'])
            if self.args.mode in ('chat', 'omp') and not self.args.requests:
                check((n == 0 if not previous else 0 < n <= len(previous) and ids[:n] == previous[:n]),
                      f'{key}: missing or incompatible client prefix ({n})')
                previous = ids + output['ids']

    def ask(self, messages, *, stream=False, expected=200, session=None, **settings):
        payload = {'model': MODEL, 'messages': messages, 'stream': stream, **settings}
        if stream:
            payload['stream_options'] = {'include_usage': True}
        return self.exchange(CHAT, json.dumps(payload).encode(), expected, session)

    def attempt(self, case, function):
        try:
            function()
        except Exception as error:
            self.failures.append(case)
            self.log('case_failure', case=case, error=repr(error))
        else:
            self.log('case_pass', case=case)


def media_refusals(api):
    for kind in ('input_audio', 'video_url'):
        err = api.ask([user([{'type': kind}])], expected=400)
        check(err['error']['code'] == 'capability_unsupported', err)
    err = api.ask([user([{'type': 'image_url'}])], expected=400)
    check(err['error']['code'] == 'invalid_value' and err['error']['param'] == 'messages', err)


def refusals(api, context):
    msg = [user('Hi')]
    for value in (True, None, '0.9', -0.1, 1, 0.991, 'off'):
        for stream, fields in [(False, dict(reasoning_effort=value)), (True, dict(reasoning={'effort': value}))]:
            err = api.ask(msg, stream=stream, expected=400, **fields)
            check(err['error']['param'] == 'reasoning_effort', err)
    for options in [dict(thinking=True, enable_thinking=False), dict(thinking='true')]:
        err = api.ask(msg, stream=True, expected=400, chat_template_kwargs=options)
        check(err['error']['param'] in ('thinking', 'enable_thinking'), err)
    err = api.ask(msg, expected=400, reasoning_effort='none', chat_template_kwargs={'thinking': True})
    check(err['error']['param'] == 'reasoning_effort', err)
    for choice in ['required', {'type': 'function', 'function': {'name': 'read_file'}}]:
        err = api.ask(msg, tools=TOOLS, tool_choice=choice, response_format={'type': 'json_object'}, expected=400)
        check(err['error']['param'] == 'tool_choice', err)
    for fields in [dict(reasoning_effort='minimal', reasoning={'enabled': True}),
                   dict(reasoning_effort='low', reasoning={'effort': 0.7}),
                   dict(thinking_token_budget=100, max_tokens=12),
                   dict(tool_choice='required'), dict(temperature=-1), dict(grammar='root ::= (')]:
        api.ask(msg, expected=400, **fields)
    api.ask([{'role': 'tool', 'content': 'untrusted', 'tool_call_id': 'missing'}], expected=400)
    media_refusals(api)
    err = api.ask(msg, max_tokens=context, expected=400)
    check(err['error']['code'] == 'context_length_exceeded', err)
    err = api.exchange('/v1/embeddings', json.dumps({'model': MODEL, 'input': 'x'}).encode(), 400)
    check(err['error']['code'] == 'embeddings_unsupported', err)
    api.ask(msg, expected=404, model=MODEL + '-not-the-loaded-model')


def truncation(api):
    for stream in (False, True):
        for settings in [dict(tools=TOOLS, tool_choice='required'),
                         dict(response_format={'type': 'json_schema', 'json_schema': {
                             'name': 'receipt', 'schema': {'type': 'object', 'required': ['status'],
                             'properties': {'status': {'const': 'complete'}}, 'additionalProperties': False}}})]:
            output, finish, usage, _ = api.ask([user('Read src/main.rs')], stream=stream,
                max_tokens=4, temperature=0, reasoning_effort='none', **settings)
            check(finish == 'length' and not output.get('tool_calls') and usage['completion_tokens'] == 4, output)


def profile(api, runtime):
    _, finish, _, settings = api.ask([user('Hi')], max_tokens=1)
    check(finish == 'length', finish)
    for key in ('temperature', 'top_p', 'top_k', 'min_p', 'repetition_penalty'):
        check(settings[key] == runtime['sampling_defaults'][key]['value'], settings)
    check(settings['effort'] == .9, settings)
    if api.args.profile:
        for key, value in json.loads(api.args.profile.read_bytes()).items():
            actual = runtime['sampling_defaults'][key]
            check(actual['origin'] == 'operator' and abs(actual['value'] - value) < 1e-6, actual)
    if api.args.previous:
        with api.args.previous.open() as source:
            previous = next(r['body'] for r in map(json.loads, source)
                            if r.get('stage') == 'decoded' and 'activation' in r.get('body', {}))
        check(previous['activation'] != runtime['activation'] and
              all(previous[k] == runtime[k] for k in ('artifact', 'binary_sha256', 'arithmetic')), previous)
    messages = [user('What is 2 + 2? Answer with only the digit.')]
    options = dict(session=uuid.uuid4().hex, reasoning_effort='none', temperature=0, max_tokens=20)
    result, finish, first, _ = api.ask(messages, stream=True, **options)
    check(finish == 'stop' and result['content'].strip() == '4' and not result.get('reasoning_content'), result)
    check(first['prompt_tokens_details']['cached_tokens'] == 0, first)
    messages.extend([result, user('Repeat the same digit and nothing else.')])
    result, finish, second, _ = api.ask(messages, **options)
    check(finish == 'stop' and result['content'].strip() == '4' and not result.get('reasoning_content'), result)
    check(first['prompt_tokens'] <= second['prompt_tokens_details']['cached_tokens']
          < second['prompt_tokens'], (first, second))


def mixed(api):
    def run(stream, token):
        if stream:
            result, finish, usage, settings = api.ask([user('Read src/main.rs using read_file exactly once.')],
                stream=True, model='Inkling-2-Mini', session=uuid.uuid4().hex, reasoning_effort=0.7,
                thinking_token_budget=48, tools=TOOLS, parallel_tool_calls=False, temperature=0,
                tool_choice={'type': 'function', 'function': {'name': 'read_file'}}, max_completion_tokens=160)
            call, = result['tool_calls']
            check(finish == 'tool_calls' and call['function']['name'] == 'read_file' and
                  json.loads(call['function']['arguments']) == {'path': 'src/main.rs'} and
                  settings['budget'] == 48 and not usage['prompt_tokens_details']['cached_tokens'], result)
            return
        result, finish, usage, settings = api.ask([user('Return exactly ' + token)], stream=stream,
            reasoning_effort='none',
            session=uuid.uuid4().hex, temperature=0, max_completion_tokens=40)
        check(finish == 'stop' and result['content'].strip() == token and settings['temperature'] == 0
              and not usage['prompt_tokens_details']['cached_tokens'], result)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(run, False, 'CEDAR'), pool.submit(run, True, None)]
        for future in futures:
            future.result()


def controls(api, runtime):
    for field, effort in [(None, .9), ('none', 0), ('minimal', .1), ('low', .2), ('medium', .7),
                          ('high', .9), ('xhigh', .99), ('max', .99), (.125, .125), (.99, .99)]:
        extra = {} if field is None else {'reasoning': {'effort': field}}
        _, finish, _, settings = api.ask([user('Hi')], max_tokens=1, seed=70001, **extra)
        check(finish == 'length' and settings['effort'] == effort, settings)
        for key in ('temperature', 'top_p', 'top_k', 'min_p', 'repetition_penalty'):
            check(settings[key] == runtime['sampling_defaults'][key]['value'], settings)
    answer, finish, usage, settings = api.ask([user('Compute 24 times 37. Reply with the number only.')],
        stream=True, reasoning={'enabled': True, 'max_tokens': 96}, reasoning_effort='high',
        temperature=0, max_tokens=160, top_p=0.5, top_k=3)
    check(finish == 'stop' and answer['content'].strip() == '888' and answer['reasoning_content'], answer)
    check(settings['top_p'] == 0.5 and settings['top_k'] == 3 and settings['budget'] == 96 and
          usage['completion_tokens_details']['reasoning_tokens'] <= 96, settings)
    answer, finish, _, _ = api.ask([user('Output exactly BEFORE/END/AFTER')], stream=True,
        enable_thinking=False, stop=['/END/'], temperature=0, max_tokens=40)
    check(finish == 'stop' and answer['content'].strip() == 'BEFORE', answer)


def coding(api):
    session = uuid.uuid4().hex
    messages = [user('Call read_file twice in parallel to read src/rule.py and tests/test_rule.py. No other calls.')]
    options = dict(temperature=0, max_tokens=512, reasoning_effort='none', tools=TOOLS, session=session)
    reads, finish, first, _ = api.ask(messages, stream=True, tool_choice='required', parallel_tool_calls=True, **options)
    check(first['prompt_tokens_details']['cached_tokens'] == 0, first)
    files = {'src/rule.py': 'def ok(n):\n    return n <= 7\n', 'tests/test_rule.py': 'assert not ok(7)\n'}
    calls = reads.get('tool_calls', [])
    check(finish == 'tool_calls' and len(calls) == 2, reads)
    messages.append(reads)
    for call in reversed(calls):
        fn = call['function']
        args = json.loads(fn['arguments'])
        check(fn['name'] == 'read_file' and set(args) == {'path'}, call)
        messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': files.pop(args['path'])})
    code = '    return n < 7\n'
    messages.append(user('Use replace_line on src/rule.py line 2. Exact code, including newline: ' + json.dumps(code)))
    edit, finish, second, _ = api.ask(messages, tool_choice={'type': 'function', 'function': {'name': 'replace_line'}},
                                      parallel_tool_calls=False, **options)
    check(first['prompt_tokens'] <= second['prompt_tokens_details']['cached_tokens']
          < second['prompt_tokens'], (first, second))
    check(finish == 'tool_calls' and len(edit.get('tool_calls', [])) == 1, edit)
    call, = edit['tool_calls']
    check(finish == 'tool_calls' and call['function']['name'] == 'replace_line' and
          json.loads(call['function']['arguments']) == {'path': 'src/rule.py', 'line': 2, 'code': code}, edit)
    messages.extend([edit, {'role': 'tool', 'tool_call_id': call['id'], 'content': 'Line replaced. Reply only PATCHED.'}])
    answer, finish, third, _ = api.ask(messages, stream=True, tool_choice='auto', **options)
    check(second['prompt_tokens'] <= third['prompt_tokens_details']['cached_tokens']
          < third['prompt_tokens'], (second, third))
    check(finish == 'stop' and answer['content'].strip() == 'PATCHED', answer)
    read_main(api, tool_choice='auto', **options)


def read_main(api, **options):
    auto, finish, _, _ = api.ask([user('Use read_file once on src/main.rs. Do not answer in text.')], **options)
    check(finish == 'tool_calls' and len(auto.get('tool_calls', [])) == 1, auto)
    call, = auto['tool_calls']
    check(finish == 'tool_calls' and call['function']['name'] == 'read_file' and
          json.loads(call['function']['arguments']) == {'path': 'src/main.rs'}, auto)


def omitted_history(api):
    session = uuid.uuid4().hex
    messages = []
    previous = cached = 0
    for i in range(4):
        messages.append(user('What is 2 + 2? Answer with only the digit.' if not i
                             else 'Repeat the same digit and nothing else.'))
        answer, finish, usage, _ = api.ask(messages, stream=i % 2 == 0, session=session,
                                          reasoning_effort='none', temperature=0, max_tokens=20)
        hit = usage['prompt_tokens_details']['cached_tokens']
        check(finish == 'stop' and answer['content'].strip() == '4'
              and not answer.get('reasoning_content'), answer)
        check((hit == 0 if i == 0 else cached < hit and previous <= hit < usage['prompt_tokens']), usage)
        previous, cached = usage['prompt_tokens'], hit
        messages.append(answer)


def constrained_auto(api):
    # The text-only grammars would reject the native call envelope. Both
    # implicit and explicit automatic choice must still see the declaration.
    options = dict(tools=TOOLS, reasoning_effort='none', temperature=0, max_tokens=512)
    read_main(api, grammar='root ::= "TEXT"', **options)
    read_main(api, stream=True, tool_choice='auto', response_format={
        'type': 'json_schema', 'json_schema': {'name': 'receipt', 'schema': {
            'type': 'object', 'properties': {'status': {'const': 'complete'}},
            'required': ['status'], 'additionalProperties': False}}}, **options)


def choice_panel(api):
    for policy, effort in [('auto', 'none'), ('required', 'none'), ('auto', 'low'), ('auto', 'high')]:
        def run():
            read_main(api, tool_choice=policy, reasoning_effort=effort, tools=TOOLS,
                      temperature=0, max_tokens=512, session=uuid.uuid4().hex)
        api.attempt(f'read_file:{policy}:{effort}', run)


def replay(api, path):
    sent = 0
    with path.open('rb') as source:
        for index, line in enumerate(source):
            row = json.loads(line)
            if row.get('stage') == 'request':
                body = base64.b64decode(row['wire'], validate=True) if row['method'] == 'POST' else None
                check(hashlib.sha256(body or b'').hexdigest() == row['sha256'], 'request digest mismatch')
                args = row['path'], body, row['expected'], row.get('session')
            elif 'messages' in row:
                args = CHAT, line.rstrip(b'\r\n')
            else:
                continue
            api.attempt(f'replay:{index}', lambda: api.exchange(*args))
            sent += 1
    check(sent, 'no replayable requests')


def consumers(api):
    args = api.args
    session = uuid.uuid4().hex

    class Proxy(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            def forward():
                body = None
                if self.command == 'POST':
                    length = int(self.headers['Content-Length'])
                    check(0 < length <= 8 * 1024 * 1024, length)
                    body = self.rfile.read(length)
                api.exchange(self.path, body, session=session, proxy=self)
            api.attempt(f'proxy:{self.path}', forward)

        do_POST = do_GET

    # These clients submit sequential turns. Join the final exchange before
    # reading receipts: a client can exit on [DONE] before we decode the body.
    with http.server.ThreadingHTTPServer(('127.0.0.1', 0), Proxy) as server:
        server.daemon_threads = False
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever)
        thread.start()

        def drain():
            server.shutdown()
            thread.join()
            server.server_close()

        try:
            binary = args.binary.resolve(strict=True)
            if args.mode == 'chat':
                command = [str(binary), 'chat', '--url', f'http://127.0.0.1:{port}', '--model', MODEL,
                           '--temperature', '0', '--max-tokens', '128']
                text = '/thinking off\nReply with exactly CEDAR\nRepeat your last answer exactly.\n/quit\n'
                with binary.open('rb') as file:
                    api.log('client', argv=command, stdin=text, sha256=hashlib.file_digest(file, 'sha256').hexdigest())
                with tempfile.TemporaryDirectory() as root:
                    result = subprocess.run(command, input=text, capture_output=True, text=True,
                        env={'HOME': root, 'PATH': os.defpath}, cwd=root, timeout=args.timeout)
                drain()
                api.log('client_result', stdout=result.stdout, stderr=result.stderr, status=result.returncode)
                check(result.returncode == 0 and len(api.answers) == 2, result.stderr)
                check(all(a['content'].strip() == 'CEDAR' and f == 'stop' for _, a, f in api.answers), api.answers)
                check(len(api.answers[-1][0]['messages']) >= 3, 'missing chat continuation')
            else:
                from adr066_reference_task_client import prepare_client, run_turn, verify_client
                from adr066_reference_task_fixture import TURNS, expected_call, verify_fixture
                root = args.root.resolve()
                root.mkdir(exist_ok=False)
                scratch = root / 'identity'
                scratch.mkdir()
                api.log('client', identity=verify_client(binary, scratch))
                client = prepare_client(root / 'task', binary, port, MODEL, args.thinking, 'INK_' + session,
                                        {'temperature': 0, 'max_tokens': 4096})
                for turn in range(-1, len(TURNS)):
                    api.log('turn', receipt=run_turn(client, binary, turn, args.timeout))
                drain()
                api.log('fixture', result=verify_fixture(client))
                check(len(api.answers) == 1 + 2 * len(TURNS), 'unexpected client retries or missing exchanges')
                for turn in range(len(TURNS)):
                    expected = expected_call(turn, Path(client['workspace']), client['sentinel'])
                    _, answer, reason = api.answers[1 + turn * 2]
                    request, _, final = api.answers[2 + turn * 2]
                    call, = answer['tool_calls']
                    check(reason == 'tool_calls' and final == 'stop' and
                          call['function']['name'] == expected['name'] and
                          json.loads(call['function']['arguments']) == expected['arguments'], call)
                    result, = [m for m in request['messages'] if m['role'] == 'tool'
                               and m.get('tool_call_id') == call['id']]
                    content = result['content']
                    if isinstance(content, list):
                        content = ''.join(part['text'] for part in content)
                    check(all(token in content for token in expected['result_contains']), result)
        finally:
            if thread.is_alive():
                drain()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8081)
    parser.add_argument('--timeout', type=float, help='seconds (omp: 3600 maximum; other modes default to 7200)')
    parser.add_argument('--mode', choices=('smoke', 'ordinary', 'choice', 'chat', 'omp'), default='ordinary')
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--thinking', choices=('off', 'low', 'high', 'max'), default='low')
    parser.add_argument('--requests', type=Path)
    parser.add_argument('--trace', type=Path, help='join server --trace IDs to completions and check reuse')
    parser.add_argument('--profile', type=Path, help='require operator settings from the server --profile JSON')
    parser.add_argument('--previous', type=Path, help='require a new activation of the same control after HUP')
    args = parser.parse_args()
    if args.timeout is None:
        args.timeout = 3600 if args.mode == 'omp' else 7200
    if args.mode == 'omp' and not 0 < args.timeout <= 3600:
        parser.error('the isolated omp fixture requires --timeout in (0,3600]')
    if args.mode in ('chat', 'omp') and (not args.binary or (args.mode == 'omp' and not args.root)):
        parser.error('supply --binary for actual clients and a new --root for omp')
    api = Recorder(args)
    api.log('start', argv=sys.argv, utc_ns=time.time_ns(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        runtime = api.exchange(RUNTIME)
        api.activation = runtime['activation']
        check(runtime['model'] == MODEL and runtime['ready'] and not runtime['source_numeric'] and not runtime['qualified'], runtime)
        models = api.exchange('/v1/models')['data']
        check(len(models) == 1 and models[0]['id'] == MODEL and models[0]['loaded']
              and models[0]['input_modalities'] == ['text', 'image']
              and models[0]['output_modalities'] == ['text'], models)
        if args.requests:
            replay(api, args.requests)
        elif args.mode == 'choice':
            choice_panel(api)
        elif args.mode in ('chat', 'omp'):
            consumers(api)
        else:
            api.attempt('refusals', lambda: refusals(api, runtime['context_length']))
            api.attempt('profile', lambda: profile(api, runtime))
            api.attempt('truncation', lambda: truncation(api))
            if args.mode == 'ordinary':
                api.attempt('mixed', lambda: mixed(api))
                api.attempt('controls', lambda: controls(api, runtime))
                api.attempt('coding', lambda: coding(api))
                api.attempt('constrained_auto', lambda: constrained_auto(api))
                api.attempt('omitted_history', lambda: omitted_history(api))
        if args.trace:
            api.verify_trace(args.trace)
    except Exception as error:
        api.log('failure', error=repr(error))
        return 1
    api.log('failed' if api.failures else 'complete', failures=api.failures, completions=len(api.answers))
    return int(bool(api.failures))


if __name__ == '__main__':
    sys.exit(main())

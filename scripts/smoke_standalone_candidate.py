#!/usr/bin/env python3
"""Smoke the downloaded signed Flash candidate; write tested-artifact.json only on pass.

Usage: smoke_standalone_candidate.py VERIFIED_CANDIDATE_DIRECTORY MODEL OUTPUT_DIRECTORY
Output is a new private directory containing ordinary requests, raw replies and server logs.
No build, signing, publication, AWA calls or certificate protocol.
"""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from verify_tested_artifact import candidate, require

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'DeepSeek V4.1 Flash 1214'
FORMAT = {'type': 'json_schema', 'json_schema': {'name': 'arithmetic', 'strict': True, 'schema': {
    'type': 'object', 'additionalProperties': False,
    'properties': {'sum': {'type': 'integer'}, 'parity': {'type': 'string', 'enum': ['even', 'odd']}},
    'required': ['sum', 'parity']}}}


def reply(raw, stream, version):
    if stream:
        frames = raw.replace('\r\n', '\n').split('\n\n')
        require(frames.pop() == '', 'incomplete SSE response')
        events, done = [], False
        for frame in frames:
            require(not done, 'SSE content after DONE')
            lines = [line for line in frame.split('\n') if not line.startswith(':')]
            if not lines:
                continue
            require(len(lines) == 1 and lines[0].startswith('data: '), 'invalid SSE frame')
            if lines[0][6:] == '[DONE]':
                done = True
            else:
                events.append(json.loads(lines[0][6:]))
        require(done and events, 'missing SSE completion')
    else:
        events = [json.loads(raw)]
    content, calls, finish = '', {}, None
    for event in events:
        require(event.get('model') == MODEL and event.get('system_fingerprint') == f'hf2q-{version}-mlx-native',
                'response came from another model/release')
        require('error' not in event and finish is None, 'failed or extra response')
        choice, = event['choices']
        message = choice['delta' if stream else 'message']
        content += message.get('content') or ''
        for index, call in enumerate(message.get('tool_calls') or []):
            item = calls.setdefault(call['index'] if stream else index,
                                    {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
            item['id'] += call.get('id') or ''
            for field in ('name', 'arguments'):
                item['function'][field] += call.get('function', {}).get(field) or ''
        finish = choice.get('finish_reason')
    require(finish in ('stop', 'tool_calls'), 'incomplete generation')
    return {'role': 'assistant', 'content': content, 'tool_calls': list(calls.values())}, finish


def panel(send, vanilla=False):
    common = dict(model=MODEL, temperature=0, max_tokens=256, hf2q_overflow_policy='reject')

    def ask(name, prompt, **options):
        body = dict(common, messages=[{'role': 'user', 'content': prompt}], stream=False, **options)
        return send(name, body)

    message, finish = ask('marker', 'Reply with exactly HF2Q_OK and no other text.')
    require(finish == 'stop' and message['content'].strip() == 'HF2Q_OK', 'incorrect HF2Q_OK answer')
    if vanilla:
        return
    message, finish = ask('capital', 'What is the capital of France? Reply with only the city name.', hf2q_enable_thinking=False)
    require(finish == 'stop' and message['content'].strip() in ('Paris', 'Paris.'), 'incorrect France/capital answer')
    message, finish = ask('arithmetic', 'Compute the sum of 17 and 25 and identify its parity. Return the required schema.',
                          hf2q_enable_thinking=False, response_format=FORMAT)
    require(finish == 'stop' and json.loads(message['content']) == {'sum': 42, 'parity': 'even'}, 'incorrect structured arithmetic')
    tools = [{'type': 'function', 'function': {'name': 'release_sum', 'description': 'Add two integers.',
              'parameters': {'type': 'object', 'properties': {'a': {'type': 'integer'}, 'b': {'type': 'integer'}},
                             'required': ['a', 'b'], 'additionalProperties': False}}}]
    for stream in (False, True):
        label = 'sse' if stream else 'unary'
        body = dict(common, hf2q_enable_thinking=False, tools=tools, stream=stream,
                    messages=[{'role': 'user', 'content': 'Use release_sum to add 17 and 25. After its result, reply with only the sum in digits.'}])
        if stream:
            body['stream_options'] = {'include_usage': True}
        message, finish = send('tool-' + label, body)
        require(finish == 'tool_calls' and len(message['tool_calls']) == 1, 'missing native tool call')
        call, = message['tool_calls']
        require(call['id'] and call['function']['name'] == 'release_sum' and
                json.loads(call['function']['arguments']) == {'a': 17, 'b': 25}, 'incorrect native tool arguments')
        body['messages'] += [message, {'role': 'tool', 'tool_call_id': call['id'], 'content': '{"sum":42}'}]
        message, finish = send('continuation-' + label, body)
        require(finish == 'stop' and message['content'].strip() == '42', 'incorrect tool-result continuation')


def request(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=180) as response:
        raw = response.read(4 * 1024 * 1024 + 1)
    require(len(raw) <= 4 * 1024 * 1024, 'smoke response exceeded 4 MiB')
    return raw.decode()


def run_mode(binary, model, directory, version, glp):
    directory.mkdir()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = {key: os.environ[key] for key in ('HOME', 'PATH', 'USER', 'TMPDIR') if key in os.environ}
    env.update(HF2Q_BIN=str(binary), MODEL=str(model), PORT=str(port), HOST='127.0.0.1')
    if glp:
        env['GLP'] = 'auto'
    command = ['bash', str(ROOT / 'scripts/serve_deepseek41_opencode.sh'), '--ctx', '1048576', '--max-slots', '4']
    (directory / 'launch.json').write_text(json.dumps(command))
    with (directory / 'server.log').open('x') as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 1200
            while True:
                require(process.poll() is None, 'candidate server exited during startup')
                try:
                    runtime = json.loads(request(port, '/hf2q/v1/runtime'))
                    if runtime.get('measurement_snapshot'):
                        break
                except (urllib.error.URLError, TimeoutError):
                    pass
                require(time.monotonic() < deadline, 'candidate startup timeout')
                time.sleep(1)
            (directory / 'runtime.json').write_text(json.dumps(runtime, indent=2))
            snapshot = runtime['measurement_snapshot']
            routes = snapshot['active_controls']['default_routes']
            require(snapshot['process_pid'] == process.pid and runtime['serve']['max_slots'] == 4 and
                    snapshot['engine_config']['requested_context_tokens'] == 1048576 and
                    routes['deepseek41_execution']['value'] == 'served' and routes['deepseek41_speculation']['value'] == 'dspark',
                    'wrong serving process/default DSpark capacity')
            steering = snapshot['active_controls']['glp']
            require(steering['active'] is glp and steering['alpha_override_bits'] in (None, 1065353216), 'wrong GLP mode/dose')

            def send(name, body):
                (directory / (name + '-request.json')).write_text(json.dumps(body, indent=2))
                raw = request(port, '/v1/chat/completions', body)
                (directory / (name + ('-response.sse' if body['stream'] else '-response.json'))).write_text(raw)
                return reply(raw, body['stream'], version)

            panel(send, vanilla=not glp)
        finally:
            for sig, timeout in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
                if process.poll() is not None:
                    break
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    continue
            process.wait(timeout=5)
    require(process.returncode == 0, 'candidate server did not shut down cleanly')


def smoke(root, output, exercise):
    identity = candidate(root)
    output.mkdir(mode=0o700)
    exercise(identity)
    require(candidate(root) == identity, 'candidate changed during smoke')
    with (output / 'tested-artifact.json').open('x') as stream:
        json.dump(identity, stream, indent=2)
        stream.write('\n')


def main():
    require(len(sys.argv) == 4, __doc__)
    root, model, output = (Path(value).resolve() for value in sys.argv[1:])
    require(model.is_file(), 'MODEL must name the local Flash-1214 GGUF/split document')
    binary = root / 'signed/hf2q-aarch64-apple-darwin'
    def exercise(identity):
        for mode, glp in (('dspark-glp', True), ('vanilla', False)):
            run_mode(binary, model, output / mode, identity['version'], glp)
    smoke(root, output, exercise)
    print('PASS: ' + str(output / 'tested-artifact.json'))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as error:
        print('signed candidate smoke: ' + str(error), file=sys.stderr)
        sys.exit(1)

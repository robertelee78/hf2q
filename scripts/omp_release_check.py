#!/usr/bin/env python3
"""Use a model as an omp user does, and judge what the user gets.

omp_release_check.py FAMILY OUT_DIR [--port N] [SERVE OPTIONS]
FAMILY is qwen4, inkling or deepseek41; serve options, such as --glp, go to hf2q.
Set {FAMILY}_MODEL, OMP_BIN and HF2Q_BIN. {FAMILY}_MODEL_SHA256 binds the file;
for a split GGUF it is the hash of all parts joined in order.
One picture question (on deepseek41 only if the server takes pictures), a
six-turn coding task alone, the same task by four agents at once, a restart,
and one more turn in the first conversation.
An unset setting skips the check, unless CACHE_RELEASE_REQUIRE_OMP=1.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from adr066_reference_task_client import FLAGS, _session_path, prepare_client, verify_client
from adr066_reference_task_fixture import (IMAGE_DATA_URL, IMAGE_EXPECTED, IMAGE_PROMPT, TURNS,
    bootstrap_content, confined_command, expected_call, final_content, fixture_files)
from deepseek_omp_task import SETTINGS

PORT = 18084
AFTER_RESTART = 'Without calling a tool, repeat the exact text that sentinel.txt contained. Reply with only that text.'


def require(condition, message):
    if not condition:
        raise SystemExit('FAIL: ' + message)


def model_parts(first):
    split = re.fullmatch(r'(.*)-00001-of-(\d{5})\.gguf', first.name)
    if not split:
        return [first]
    return [first.with_name(f'{split[1]}-{n:05d}-of-{split[2]}.gguf') for n in range(1, int(split[2]) + 1)]


def joined_sha256(parts):
    digest = hashlib.sha256()
    for part in parts:
        with part.open('rb') as stream:
            while block := stream.read(1 << 24):
                digest.update(block)
    return digest.hexdigest()


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    call = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(call, timeout=120 if body else 3) as reply:
        return json.load(reply)


class Server:
    def __init__(self, model, work, log, options):
        binary = os.environ.get('HF2Q_BIN') or Path(__file__).parent.parent / 'target/release/hf2q'
        argv = [str(binary), 'serve', '--model', str(model), '--host', '127.0.0.1', '--port', str(PORT),
                '--state-root', str(work / 'state'), '--kv-persist', str(work / 'conversations'), *options]
        with socket.socket() as probe:
            require(probe.connect_ex(('127.0.0.1', PORT)), f'port {PORT} is in use')
        (work / 'state').mkdir(exist_ok=True)
        self.log = log
        with log.open('xb') as stream:
            self.process = subprocess.Popen(argv, stdout=stream, stderr=stream)

    def __enter__(self):
        while True:
            require(self.process.poll() is None, f'the server stopped while starting; see {self.log.name}')
            try:
                self.model_row = request('/v1/models')['data'][0]
                self.model = self.model_row['id']
                return self
            except OSError:
                time.sleep(0.5)

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
        try:
            self.process.wait(60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise SystemExit('FAIL: the server did not stop within 60 seconds')


def turn(client, name, prompt, expected, evidence, tool=None):
    """One omp run; returns the prompt tokens its first request read and reused."""
    argv = [client['binary'], *FLAGS, '--provider', client['provider'], '--model', client['model'],
            '--thinking', client['thinking'], '--session-dir', client['session_dir']]
    argv += ['--session-id', client['session_id']] if name == 'start' else ['--resume', str(_session_path(client))]
    receipt = confined_command(client, [*argv, '--', prompt], Path(client['root']) / 'turns' / name, 300)
    stdout = Path(receipt['stdout_path']).read_bytes()
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / f'{name}.jsonl').write_bytes(stdout)
    label = f'{evidence.name}, turn {name}'
    require(receipt['exit'] == 0 and not receipt.get('error'), f'{label}: omp failed')
    events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    tools = [e for e in events if e.get('type') == 'tool_execution_end']
    require(not any(e.get('isError') for e in tools), f'{label}: a tool call failed')
    used = [e['toolName'] for e in tools]
    # A model may look at a file once more; that is no fault of hf2q. After the
    # restart it must answer from the conversation, so it may use no tool.
    extra = set() if name == 'restarted' else {'read'}
    require(tool in used if tool else set(used) <= extra, f'{label}: asked for tool {tool}, used {used}')
    replies = [e['message'] for e in events if e.get('type') == 'message_end' and e['message']['role'] == 'assistant']
    require(replies and replies[-1].get('stopReason') == 'stop', f'{label}: the reply did not finish')
    text = ''.join(block.get('text', '') for block in replies[-1]['content'] if block['type'] == 'text')
    # After the restart the code is what counts: only the saved conversation holds it. A small model may
    # repeat its last answer, which contains the code too.
    require(expected in text if name == 'restarted' else text.strip().endswith(expected), f'{label}: expected {expected!r}, got {text[-200:]!r}')
    usage = replies[0]['usage']
    require(name == 'start' or usage['cacheRead'] > usage['input'],
            f'{label}: read {usage["input"]} tokens again and reused only {usage["cacheRead"]}')
    return {'turn': name, 'read': usage['input'], 'reused': usage['cacheRead']}


def coding_task(root, omp, model, thinking, evidence):
    """The six turns, then compare the files the agent left with the ones it was asked for."""
    sentinel = 'gate' + os.urandom(6).hex()
    settings = SETTINGS if thinking == 'off' else {**SETTINGS, 'max_tokens': 8192}
    client = prepare_client(root, omp, PORT, model, thinking, sentinel, settings, hf2q_family='gate')
    began = time.monotonic()
    turns = [turn(client, 'start', client['bootstrap_prompt'], bootstrap_content(sentinel), evidence)]
    for index in range(len(TURNS)):
        turns.append(turn(client, str(index), client['prompts'][index], final_content(index, sentinel), evidence,
                          expected_call(index, Path(client['workspace']), sentinel)['name']))
    seconds = round(time.monotonic() - began, 1)
    for name, wanted in fixture_files(sentinel, final=True).items():
        found = (Path(client['workspace']) / name).read_text()
        require(found.rstrip('\n') == wanted.rstrip('\n'), f'{evidence.name}: {name} is not the requested file')
    return client, {'agent': evidence.name, 'thinking': thinking, 'seconds': seconds, 'turns': turns}


def check(family, model, omp, out, work, options):
    (work / 'omp').mkdir()
    verify_client(omp, work / 'omp')
    with Server(model, work, out / 'server.log', options) as server:
        picture = None
        if family != 'deepseek41' or 'image' in (server.model_row.get('input_modalities') or []):
            reply = request('/v1/chat/completions', {
                'model': server.model, 'temperature': 0, 'max_tokens': 2048, 'messages': [{'role': 'user', 'content': [
                    {'type': 'image_url', 'image_url': {'url': IMAGE_DATA_URL}},
                    {'type': 'text', 'text': IMAGE_PROMPT}]}]})
            # Kept whole: an empty answer is explained only by its thinking, stop reason and token count.
            (out / 'picture.json').write_text(json.dumps(reply, indent=2) + '\n')
            choice = reply['choices'][0]
            picture = choice['message'].get('content') or ''
            require(picture.strip().lower() == IMAGE_EXPECTED,
                    f'picture: expected {IMAGE_EXPECTED!r}, got {picture!r}; stopped by {choice["finish_reason"]} '
                    f'after {reply["usage"]["completion_tokens"]} tokens, see picture.json')
        client, alone = coding_task(work / 'alone', omp, server.model, 'off', out / 'alone')
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(coding_task, work / f'agent{n}', omp, server.model, 'low', out / f'agent{n}')
                    for n in range(1, 5)]
            together = [job.result()[1] for job in jobs]
    with Server(model, work, out / 'server-restarted.log', options):
        restarted = turn(client, 'restarted', AFTER_RESTART, client['sentinel'], out / 'alone')
    return {'picture': picture, 'alone': alone, 'four_agents': together, 'after_restart': restarted}


def main():
    global PORT
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('family', choices=('qwen4', 'inkling', 'deepseek41'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--port', type=int, default=PORT)
    args, options = parser.parse_known_args()
    family, out, PORT = args.family, args.out, args.port
    name = family.upper() + '_MODEL'
    required = os.environ.get('CACHE_RELEASE_REQUIRE_OMP') == '1'
    out.mkdir(parents=True)
    summary = {'family': family, 'serve_options': options}
    needed = [name, 'OMP_BIN', *([name + '_SHA256'] if required else [])]
    missing = [key for key in needed if not os.environ.get(key)]
    if missing:
        require(not required, f'{family}: a release needs {", ".join(missing)}')
        print(f'{family}: skipped, {", ".join(missing)} not set')
        summary |= {'status': 'skipped', 'reason': ', '.join(missing) + ' not set'}
    else:
        model = Path(os.environ[name])
        wanted = os.environ.get(name + '_SHA256')
        digest = joined_sha256(model_parts(model)) if wanted else None
        require(not wanted or wanted == digest, f'{name} has SHA-256 {digest}, not {wanted}')
        if not os.environ.get('ADR066_RUST_TOOLCHAIN_BIN'):
            sysroot = subprocess.check_output(['rustc', '--print', 'sysroot'], text=True).strip()
            os.environ['ADR066_RUST_TOOLCHAIN_BIN'] = sysroot + '/bin'
        work = Path(tempfile.mkdtemp(prefix='hf2q-omp-')).resolve()
        try:
            summary |= {'status': 'pass', 'model_sha256': digest,
                        **check(family, model, Path(os.environ['OMP_BIN']), out, work, options)}
        finally:
            shutil.rmtree(work, ignore_errors=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()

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
STUCK = 300  # seconds without any output; a slow run that still writes goes on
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
    with urllib.request.urlopen(call, timeout=STUCK if body else 3) as reply:
        if body is None:
            return json.load(reply)
        chunks, heard, done = [], time.monotonic(), False
        for line in reply:
            done = done or line.startswith(b'data: [DONE]')
            if line.startswith(b'data: {'):
                chunks.append(json.loads(line[6:]))
                heard = time.monotonic()
            # Keep-alive lines come from the HTTP side, even if the model is stuck.
            require(time.monotonic() - heard < STUCK, f'{path}: no text for {STUCK} seconds')
        require(done and not any('error' in chunk for chunk in chunks), f'{path}: the stream broke off or failed')
        return chunks


class Server:
    def __init__(self, model, work, log, options):
        binary = os.environ.get('HF2Q_BIN') or Path(__file__).parent.parent / 'target/release/hf2q'
        self.argv = [str(binary), 'serve', '--model', str(model), '--host', '127.0.0.1', '--port', str(PORT),
                     '--state-root', str(work / 'state'), '--kv-persist', str(work / 'conversations'), *options]
        with socket.socket() as probe:
            require(probe.connect_ex(('127.0.0.1', PORT)), f'port {PORT} is in use')
        (work / 'state').mkdir(exist_ok=True)
        self.log, self.work, self.process = log, work, None

    def __enter__(self):
        try:
            with self.log.open('xb') as stream:
                self.process = subprocess.Popen(self.argv, stdout=stream, stderr=stream)
            self.watch()
            while True:
                require(self.process.poll() is None, f'the server stopped while starting; see {self.log.name}')
                try:
                    self.model_row = request('/v1/models')['data'][0]
                    self.model = self.model_row['id']
                    return self
                except OSError:
                    self.watch('starting')
        except BaseException:
            # An error or SIGTERM here never reaches __exit__.
            if self.process:
                self.process.kill()
                self.process.wait()
            raise

    def __exit__(self, failed, *_):
        began = time.monotonic()
        try:
            if self.process.poll() is None:
                self.process.send_signal(signal.SIGINT)
            self.watch()
            while self.process.poll() is None:
                self.watch('stopping')
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            self.stop_seconds = round(time.monotonic() - began, 1)
            print(f'the server ended {self.stop_seconds} seconds after it was asked to stop', flush=True)
        require(failed or self.process.returncode == 0,
                f'the server ended with code {self.process.returncode}; see {self.log.name}')

    def watch(self, doing=None):
        """Wait a moment. Fail once a server that is starting or stopping shows no work for STUCK seconds:
        its log, its saved files and its CPU seconds all stay the same."""
        cpu = subprocess.run(['/bin/ps', '-o', 'time=', '-p', str(self.process.pid)],
                             capture_output=True, text=True).stdout.partition('.')[0]
        now = [cpu, self.log.stat().st_size]
        for folder in ('state', 'conversations'):
            for path in (self.work / folder).rglob('*'):
                try:
                    now.append((str(path), path.stat().st_size, path.stat().st_mtime_ns))
                except FileNotFoundError:
                    pass  # a finished file was just renamed
        if doing is None or now != self.seen:
            self.seen, self.moved = now, time.monotonic()
        require(time.monotonic() - self.moved < STUCK,
                f'the server is stuck while {doing}: no work for {STUCK} seconds; see {self.log.name}')
        time.sleep(0.2)


def turn(client, name, prompt, expected, evidence, tool=None):
    """One omp run; returns the prompt tokens its first request read and reused."""
    argv = [client['binary'], *FLAGS, '--provider', client['provider'], '--model', client['model'],
            '--thinking', client['thinking'], '--session-dir', client['session_dir']]
    argv += ['--session-id', client['session_id']] if name == 'start' else ['--resume', str(_session_path(client))]
    receipt = confined_command(client, [*argv, '--', prompt], Path(client['root']) / 'turns' / name,
                               STUCK, silence=True)
    stdout = Path(receipt['stdout_path']).read_bytes()
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / f'{name}.jsonl').write_bytes(stdout)
    label = f'{evidence.name}, turn {name}'
    require(receipt['exit'] == 0 and not receipt.get('error'), f'{label}: omp failed')
    return judge([json.loads(line) for line in stdout.splitlines() if line.strip()], label, name, expected, tool)


def judge(events, label, name, expected, tool=None):
    """Whether the turn went well, from the events that omp printed."""
    tools = [e for e in events if e.get('type') == 'tool_execution_end']
    require(not any(e.get('isError') for e in tools), f'{label}: a tool call failed')
    used = [e['toolName'] for e in tools]
    restarted = name == 'restarted'
    # A model may look at a file once more; that is no fault of hf2q. After the
    # restart it must answer from the conversation, so only one empty command may run.
    if restarted:
        began = [e for e in events if e.get('type') == 'tool_execution_start']
        same = [(e['toolCallId'], e['toolName']) for e in began] == [(e['toolCallId'], e['toolName']) for e in tools]
        calls = [(e['toolName'], e['args'].get('command')) for e in began]
        require(same and calls in ([], [('bash', 'true')]), f'{label}: asked for no tool, used {used}, started {calls}')
    else:
        require(tool in used if tool else set(used) <= {'read'}, f'{label}: asked for tool {tool}, used {used}')
    replies = [e['message'] for e in events if e.get('type') == 'message_end' and e['message']['role'] == 'assistant']
    require(replies and replies[-1].get('stopReason') == 'stop', f'{label}: the reply did not finish')
    text = ''.join(block.get('text', '') for block in replies[-1]['content'] if block['type'] == 'text')
    # After the restart the code is what counts, not the rest of the answer. A small model may
    # repeat its last answer, which contains the code too.
    require(expected in text if restarted else text.strip().endswith(expected), f'{label}: expected {expected!r}, got {text[-200:]!r}')
    usage = replies[0]['usage']
    require(name == 'start' or usage['cacheRead'] > usage['input'],
            f'{label}: read {usage["input"]} tokens again and reused only {usage["cacheRead"]}')
    result = {'turn': name, 'read': usage['input'], 'reused': usage['cacheRead']}
    if restarted:
        # omp sends the whole conversation again, so only this shows that most of it was restored.
        require(usage['cacheRead'] >= 0.9 * (usage['input'] + usage['cacheRead']),
                f'{label}: read {usage["input"]} tokens again and restored only {usage["cacheRead"]}')
        result['extra_tools'] = used
    return result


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
            # Streamed, so that silence shows a stuck server and not a slow one.
            chunks = request('/v1/chat/completions', {
                'model': server.model, 'stream': True, 'stream_options': {'include_usage': True},
                'temperature': 0, 'max_tokens': 2048, 'messages': [{'role': 'user', 'content': [
                    {'type': 'image_url', 'image_url': {'url': IMAGE_DATA_URL}},
                    {'type': 'text', 'text': IMAGE_PROMPT}]}]})
            # Kept whole: an empty answer is explained only by its thinking, stop reason and token count.
            (out / 'picture.json').write_text(json.dumps(chunks, indent=2) + '\n')
            choices = [c for chunk in chunks for c in chunk.get('choices') or []]
            picture = ''.join(c['delta'].get('content') or '' for c in choices)
            stopped = [c['finish_reason'] for c in choices if c.get('finish_reason')]
            tokens = next((c['usage']['completion_tokens'] for c in reversed(chunks) if c.get('usage')), None)
            require(picture.strip().lower() == IMAGE_EXPECTED and stopped == ['stop'],
                    f'picture: expected {IMAGE_EXPECTED!r}, got {picture!r}; stopped by {stopped} '
                    f'after {tokens} tokens, see picture.json')
        client, alone = coding_task(work / 'alone', omp, server.model, 'off', out / 'alone')
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(coding_task, work / f'agent{n}', omp, server.model, 'low', out / f'agent{n}')
                    for n in range(1, 5)]
            try:
                together = [job.result()[1] for job in jobs]
            except BaseException:
                # The pool waits for its agents, also after SIGTERM. Without a server they end soon.
                server.process.kill()
                raise
    with Server(model, work, out / 'server-restarted.log', options) as again:
        restarted = turn(client, 'restarted', AFTER_RESTART, client['sentinel'], out / 'alone')
    return {'picture': picture, 'alone': alone, 'four_agents': together, 'after_restart': restarted,
            'stop_seconds': [server.stop_seconds, again.stop_seconds]}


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

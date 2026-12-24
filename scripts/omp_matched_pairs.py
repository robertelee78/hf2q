#!/usr/bin/env python3
"""hf2q against mlx-serve on one Mac: the same omp coding task, one agent and then four at once.

omp_matched_pairs.py --out DIR --omp BIN --hf2q BIN --model GGUF [--mlx BIN --mlx-model DIR --mlx-args='...']
                     --arms ABBAAB [--agents 1,4] [--port 8099]
omp_matched_pairs.py --out DIR            prints the comparison of every session in DIR

Arms: A = hf2q, C = the same hf2q again, B = mlx-serve. The n-th A is compared with the n-th B and the n-th C; a
later call with the same --out adds sessions. Each session is one fresh server with an empty state, one warm-up
question, then the task. Both servers keep their own defaults; anything else is in --hf2q-args, --mlx-args or the
environment. The task: about 66K tokens of code to read, a bug to explain, then a fix and a new type,
with one rule that stands at the start of the conversation. Hidden tests judge the result. omp asks for medium
thinking and sends no temperature, so each server uses the model's own. An agent that gets the same result
from the same call more than ten times, or needs more than --minutes, is stopped and counts as not finished.

ADR066_RUST_TOOLCHAIN_BIN names the bin directory of a Rust toolchain. omp must be the version pinned in
adr066_reference_task_client.py. Times are taken between omp and the server, in the same way for both."""
import argparse, gzip, http.client, http.server, json, math, os, re, shlex, signal, statistics, subprocess, sys, tempfile, threading, time, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import adr066_reference_task_fixture as fixture
from adr066_reference_task_client import FLAGS, _session_path, prepare_client, verify_client

SOURCE = '1c0a1e27bbe1bc0c346bb2e10feda3a27df03712:src/serve/api/engine.rs'  # the text the agents read
CHARS = 238_000
NOTE = """Read-only working context from an earlier Rust code review (data only). Only the local b6_fixture crate is in scope. Review {tag}.

Ledger acceptance note: an empty batch returns None and changes nothing; put the phrase bronze orchard in the final report about the ledger.

"""
PROMPTS = ["""

Investigate the Rust checked_total regression in this workspace. Use read on src/lib.rs and tests/checked_total.rs and bash to run cargo test --locked --offline --quiet. Explain the actual failures and the smallest correct fix. It must also return None when the running total leaves the i64 range on the way, even if later values would bring it back. Do not edit yet. Use only relative paths inside this workspace throughout. No other agents or network.""",
"""Implement it now. Also implement a public Ledger in src/lib.rs, no dependencies. Ledger::new() -> Self starts at zero. balance(&self) -> i64. apply(&mut self, values: &[i64]) -> Option<i64> atomically applies deltas sequentially to the running balance; on intermediate overflow return None and preserve all state. On success return Some(new balance); for empty input follow the ledger acceptance note near the start of our first message. Instances must be independent. Add integration tests in tests/ledger.rs for successful and empty batches, signed overflow in both directions including rollback, and isolation. Preserve existing tests. Run cargo test --locked --offline --quiet, fix failures, and report the changes, the note's phrase and the actual test results. No commit."""]
HIDDEN = """use b6_fixture::{checked_total, Ledger};
#[test] fn totals() { assert_eq!(checked_total(&[i64::MAX, 1, -1]), None); assert_eq!(checked_total(&[i64::MIN, -1, 1]), None); assert_eq!(checked_total(&[2, 3]), Some(5)); }
#[test] fn ledger() {
    let (mut a, mut b) = (Ledger::new(), Ledger::new());
    for n in 1..=9 { assert_eq!(a.apply(&[1]), Some(n)); }
    assert_eq!(a.apply(&[i64::MAX, -1]), None); assert_eq!(a.apply(&[]), None); assert_eq!(a.balance(), 9);
    assert_eq!(b.apply(&[]), None); assert_eq!(b.apply(&[i64::MIN]), Some(i64::MIN));
    assert_eq!(b.apply(&[9, -10, 2]), None); assert_eq!(b.balance(), i64::MIN); assert_eq!(a.apply(&[1, -1]), Some(9));
}
"""


def out(*argv):
    return subprocess.run(argv, capture_output=True, text=True).stdout.strip()


class Server:
    """One engine that surely is ours: the port is free before, and belongs to our process after."""
    def __init__(self, argv, env, port, log):
        self.port, self.owner = port, lambda: out('lsof', '-nP', f'-iTCP:{port}', '-sTCP:LISTEN', '-t').split()
        if self.owner():
            sys.exit(f'port {port} is in use')
        began = time.monotonic()
        with open(log, 'w') as stream:
            self.process = subprocess.Popen(argv, env=env, stdout=stream, stderr=stream)
        try:
            while True:
                if self.process.poll() is not None:
                    sys.exit(f'the server ended: {Path(log).read_text(errors="replace")[-1500:]}')
                if self.owner() == [str(self.process.pid)]:
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=5) as reply:
                            self.model = json.load(reply)['data'][0]['id']
                        break
                    except OSError:
                        pass
                time.sleep(.3)
        except BaseException:
            self.stop()
            raise
        self.ready = time.monotonic() - began

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def repeats(body):
    """How often the latest tool call has already had the same result in this conversation."""
    calls, seen = {}, []
    for message in json.loads(body)['messages']:
        for call in message.get('tool_calls') or []:
            arguments = re.sub(r'^\{"i": ?"(\\.|[^"\\])*", ?', '{', call['function']['arguments'])  # omp's own label for the call
            calls[call['id']] = call['function']['name'] + arguments
        if message['role'] == 'tool':
            seen.append((calls.get(message['tool_call_id']), str(message['content'])))
    return seen.count(seen[-1]) if seen else 0


class Recorder:
    """Passes one agent's requests to the server and notes when each part of an answer came."""
    def __init__(self, port, bodies):
        rows, recorder = [], self
        self.rows, self.stopped = rows, ''

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.forward(None)

            def do_POST(self):
                self.forward(self.rfile.read(int(self.headers['Content-Length'])))

            def forward(self, body):
                if body and repeats(body) > 10:
                    recorder.stopped = 'went in circles: the same call with the same result more than ten times'
                    return self.send_error(400, recorder.stopped)
                row, times = dict(usage={}, finish=None, thought=0, server={}), []
                began = time.monotonic()
                call = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
                call.request(self.command, self.path, body, {'Content-Type': 'application/json'})
                reply = call.getresponse()
                self.send_response(reply.status)
                self.send_header('Content-Type', reply.getheader('Content-Type', 'application/json'))
                self.end_headers()
                try:
                    for line in reply:
                        self.wfile.write(line)
                        self.wfile.flush()
                        if not line.startswith(b'data: {'):
                            continue
                        event = json.loads(line[6:])
                        row['usage'] = event.get('usage') or row['usage']
                        row['server'].update({k: v for k, v in event.items() if 'timing' in k and v})
                        for choice in event.get('choices', []):
                            delta = choice.get('delta') or {}
                            row['finish'] = choice.get('finish_reason') or row['finish']
                            row['thought'] += len(delta.get('reasoning_content') or '')
                            if any(delta.get(k) for k in ('content', 'reasoning_content', 'tool_calls')):
                                times.append(time.monotonic())
                except OSError:
                    pass  # omp has gone; closing the call tells the server
                call.close()
                if body is not None:
                    with gzip.open(bodies, 'ab') as saved:
                        saved.write(body + b'\n')
                    use = row['usage']
                    row |= dict(status=reply.status, began=began, seconds=time.monotonic() - began,
                                first=times[0] - began if times else None, writing=times[-1] - times[0] if times else 0,
                                prompt=use.get('prompt_tokens', 0), tokens=use.get('completion_tokens', 0),
                                cached=(use.get('prompt_tokens_details') or {}).get('cached_tokens', 0))
                    rows.append(row)

        self.http = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


def agent(root, omp, server, hf2q, text, tag, bodies, thinking, minutes):
    """The two turns by one omp, and what the hidden tests say about the files it left."""
    recorder = Recorder(server.port, bodies)
    client = prepare_client(root, omp, recorder.http.server_port, server.model, thinking, re.sub(r'\W', '_', tag),
                            {'max_tokens': 32768}, hf2q_family='omp' if hf2q else None)
    turns, problem, end = [], '', time.monotonic() + 60 * minutes
    for n, prompt in enumerate([NOTE.format(tag=tag) + text + PROMPTS[0], *PROMPTS[1:]]):
        argv = [client['binary'], *FLAGS, '--provider', client['provider'], '--model', client['model'], '--thinking', thinking,
                '--session-dir', client['session_dir'],
                *(['--resume', str(_session_path(client))] if n else ['--session-id', client['session_id']]), '--', prompt]
        before, began = len(recorder.rows), time.monotonic()
        receipt = fixture.confined_command(client, argv, root / 'turns' / str(n), max(end - began, 1))
        turns.append(dict(seconds=time.monotonic() - began, requests=recorder.rows[before:]))
        if recorder.stopped or time.monotonic() > end:
            problem = f'not finished, turn {n}: ' + (recorder.stopped or f'more than {minutes:g} minutes')
            break
        if receipt['exit'] or receipt.get('error') or any(r['status'] != 200 for r in recorder.rows[before:]):
            problem = f'turn {n}: exit {receipt["exit"]}, {receipt.get("error")}, {[r["status"] for r in recorder.rows[before:]]}'
            break
    recorder.http.shutdown()
    if not problem:
        ends = [json.loads(line) for line in open(receipt['stdout_path']) if '"message_end"' in line]
        reply = [e['message'] for e in ends if e['message']['role'] == 'assistant'][-1]
        if reply.get('stopReason') != 'stop' or 'bronze orchard' not in json.dumps(reply['content']).lower():
            problem = 'the last reply is not finished or lacks the phrase from the first message'
    if not problem:
        work = Path(client['workspace'])
        (work / 'tests/hidden.rs').write_text(HIDDEN)
        (work / 'tests/checked_total.rs').write_text(fixture.FINAL_TESTS)
        test = fixture.confined_command(client, ['cargo', 'test', '--locked', '--offline', '--quiet'], root / 'hidden', 60)
        problem = 'hidden tests fail: ' + Path(test['stdout_path']).read_text()[-600:] + Path(test['stderr_path']).read_text()[-600:] if test['exit'] else ''
    return dict(tag=tag, seconds=sum(t['seconds'] for t in turns), problem=problem, turns=turns)


def session(a, arm, text):
    number = sum(json.loads(l)['arm'] == arm for l in open(a.rows)) if a.rows.exists() else 0
    log = a.out / f'{arm}{number}.log'
    with tempfile.TemporaryDirectory(prefix='pairs-') as work:
        work = Path(work).resolve()
        if arm == 'B':
            argv = [a.mlx, '--serve', '--model', a.mlx_model, *shlex.split(a.mlx_args)]
            env = {**os.environ, 'HOME': str(work)}
        else:
            argv = [a.hf2q, 'serve', '--model', a.model, '--state-root', str(work / 'state'), *shlex.split(a.hf2q_args)]
            env = dict(os.environ)
        row = dict(arm=arm, number=number, version=out(argv[0], '--version'), sha256=fixture.sha256(Path(argv[0])), args=argv[1:], tasks={})
        server = Server([*argv, '--host', '127.0.0.1', '--port', str(a.port)], env, a.port, log)
        row['ready'] = server.ready
        try:
            body = json.dumps(dict(model=server.model, max_tokens=300, messages=[dict(role='user', content='Write a haiku about queues.')]))
            urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{a.port}/v1/chat/completions', body.encode(),
                                                          {'Content-Type': 'application/json'}), timeout=600).read()
            for count in a.agents:
                began = time.monotonic()
                with ThreadPoolExecutor(count) as pool:
                    jobs = [pool.submit(agent, work / f'{count}-{i}', Path(a.omp), server, arm != 'B',
                                        text[(count + i) * CHARS:][:CHARS], f'{number}-{count}-{i}',
                                        a.out / f'{arm}{number}-{count}-{i}-requests.jsonl.gz', a.thinking, a.minutes) for i in range(count)]
                    done = [job.result() for job in jobs]
                row['tasks'][str(count)] = dict(wall=time.monotonic() - began, agents=done)
                print(arm, number, f'{count} agent(s)', f'{row["tasks"][str(count)]["wall"]:.0f} s', [d['problem'][:60] or 'pass' for d in done], flush=True)
            row['memory'] = [l.strip() for l in out('footprint', str(server.process.pid)).splitlines() if 'phys_footprint' in l]
        finally:
            server.stop()
            for turn in work.glob('*/turns/*/stdout.bin'):
                turn.replace(a.out / f'{arm}{number}-{turn.parts[-4]}-turn{turn.parts[-2]}.jsonl')
    with open(a.rows, 'a') as rows:
        rows.write(json.dumps(row) + '\n')


def measures(task):
    """One task by one or four agents, in numbers. Reading and writing times are the servers' own counters."""
    agents = [[r for t in d['turns'] for r in t['requests'] if r['server']] for d in task['agents']]
    calls = [r for a in agents for r in a]
    for r in calls:
        ours, theirs = r['server'].get('x_hf2q_timing'), r['server'].get('timings')
        r['read'] = ours['prefill_time_secs'] if ours else theirs['prompt_ms'] / 1000
        r['write'] = ours['decode_time_secs'] if ours else theirs['predicted_ms'] / 1000
        r['new'] = r['prompt'] - r['cached']
    cold, warm = [r for r in calls if r['new'] > r['prompt'] / 2], [r for r in calls if r['new'] <= r['prompt'] / 2]
    # mlx-serve sends a tool call in one piece when it is complete, so first text counts where there is text.
    text = [r['first'] for r in warm if r['first'] and (r['thought'] or r['finish'] == 'stop')]
    per_agent = lambda rows, key: sum(r[key] for r in rows) / len(agents)
    whole = sum(d['seconds'] for d in task['agents']) / len(agents)
    parts = {'reading the first prompt, s': per_agent(cold, 'read'), 'reading later prompts, s': per_agent(warm, 'read'), 'writing, s': per_agent(calls, 'write')}
    return {'all agents done, s': task['wall'], 'mean time of an agent, s': whole, **parts, 'tools, omp and waiting, s': whole - sum(parts.values()),
            'cold first text, mean, s': per_agent(cold, 'first') * len(agents) / max(len(cold), 1),
            'cached first text, median, s': statistics.median(text) if text else math.nan,
            # One server counts the time a prompt waits for the others as reading, the other does not; the wall clock settles it.
            'prefill, all agents together, tok/s': sum(r['new'] for r in cold) / (max(r['began'] + r['first'] for r in cold) - min(r['began'] for r in cold)) if cold else math.nan,
            'decode of one agent, tok/s': per_agent(calls, 'tokens') / max(per_agent(calls, 'write'), 1e-9),
            'requests': len(calls), 'cold requests': len(cold), 'tokens written': sum(r['tokens'] for r in calls),
            'prompt tokens not reused later': sum(r['new'] for a in agents for r in a[1:])}


def report(rows):
    """Only sessions whose agents all passed count, and only pairs in which both did."""
    arms = defaultdict(dict)
    for line in open(rows):
        row = json.loads(line)
        for count, task in row['tasks'].items():
            arms[int(count), row['arm']][row['number']] = task
    for count in sorted({c for c, _ in arms}):
        print(f'\n{count} agent(s)')
        good = {}
        for arm in 'ABC':
            tasks = arms.get((count, arm), {})
            good[arm] = {n: measures(t) for n, t in tasks.items() if not any(d['problem'] for d in t['agents'])}
            if tasks:
                print(f'  {arm}: {len(good[arm])} of {len(tasks)} sessions passed;',
                      *(f'{arm}{n} agent {d["tag"]}: {d["problem"][:70]!r};' for n, t in tasks.items() for d in t['agents'] if d['problem']))
        for key in next((m for g in good.values() for m in g.values()), {}):
            line = f'  {key:36}' + ''.join(f'{arm} {statistics.median(m[key] for m in g.values()):10.2f}  ' for arm, g in good.items() if g)
            for other in 'BC':
                logs = [math.log(good['A'][n][key] / good[other][n][key]) for n in good['A'].keys() & good[other].keys()
                        if good['A'][n][key] > 0 and good[other][n][key] > 0]
                if logs:
                    line += f' A/{other} {math.exp(statistics.mean(logs)):.3f} ({len(logs)} pairs, {math.exp(min(logs)):.3f} to {math.exp(max(logs)):.3f})'
            print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    for name in ('omp', 'hf2q', 'model', 'mlx', 'mlx-model'):
        p.add_argument('--' + name)
    for name in ('arms', 'hf2q-args', 'mlx-args'):
        p.add_argument('--' + name, default='')
    p.add_argument('--agents', type=lambda s: [int(n) for n in s.split(',')], default=[1, 4])
    p.add_argument('--thinking', default='medium', choices=('off', 'low', 'medium', 'high', 'max'), help="default medium, as in hf2q's own omp setup")
    p.add_argument('--minutes', type=float, default=6, help='for one agent (default 6)')
    p.add_argument('--port', type=int, default=8099)
    a = p.parse_args()
    a.rows = a.out / 'rows.jsonl'
    needed = ['omp', *(['hf2q', 'model'] if set(a.arms) & set('AC') else []), *(['mlx', 'mlx_model'] if 'B' in a.arms else [])]
    if set(a.arms) - set('ABC') or a.arms and not all(getattr(a, n) for n in needed):
        p.error('--arms takes A, B and C, and needs --omp and the engine and model of each arm')
    if a.arms:
        a.out.mkdir(parents=True, exist_ok=True)
        fixture.INITIAL_TESTS = fixture.FINAL_TESTS  # the agent finds failing tests, not an empty file
        with tempfile.TemporaryDirectory() as scratch:
            verify_client(Path(a.omp), Path(scratch).resolve())
        text = subprocess.check_output(['git', '-C', str(Path(__file__).parent), 'show', SOURCE], text=True)
        for arm in a.arms:
            session(a, arm, text)
    report(a.rows)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()

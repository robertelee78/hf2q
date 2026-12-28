#!/usr/bin/env python3
"""Work with omp on a local model as a user does, and list what went wrong for the user.

omp_release_check.py MODEL OUT_DIR [--short] [--port N] [--mlx-serve] [SERVE OPTIONS, such as --glp]
Set OMP_BIN and HF2Q_BIN. omp has its own tools and the provider of docs/getting-started.md. One agent
changes a small Rust project: tests, follow-ups, Esc in the middle of an answer, a new wish, and a picture
if the server takes pictures. Then four agents do so at once, each in its own project; then the server and omp
restart, and the first conversation and one of the four go on. Each step prints one line. --short is the first
agent only.
With --glp the server must also say that it steers.
A fault (exit 1) is what a user would call broken: an error, a hang, an answer cut short or empty, a tool
call omp could not read, control signs, another agent's project, or old text that was read again.
RULE for a wrong solution (exit 3), set before the first run: the project's tests do not pass or were not
added, or the picture is described wrongly. Run it again with --mlx-serve (MLX_SERVE_BIN) and its MODEL:
wrong at the same step there too, it is the model's mistake; right there, it is ours until the cause is known.
"""
import argparse, atexit
from concurrent.futures import ThreadPoolExecutor
import json, os, queue, re, signal, subprocess, sys, tempfile, threading, time, urllib.request
from pathlib import Path

from adr066_reference_task_client import sandbox_policy
from adr066_reference_task_fixture import IMAGE_DATA_URL, isolated_env

STUCK = 300    # seconds without a word for any agent and without work in the server
REREAD = 2048  # tokens of the old conversation that may be read again
UNREADABLE = re.compile(r'Validation failed for tool|Tool [^\n]{0,80}not found|not valid JSON')
CONTROL = re.compile(r'<\|[a-z_]+|<｜|</?tool_call>|<function=|</?think>')
# project: the code, one test, then what the user types: a change and a follow-up
PROJECTS = {
    'ledger': ('pub fn checked_total(values: &[i64]) -> i64 { values.iter().sum() }', 'checked_total(&[2, 3]), 5',
               'Make checked_total return an error on overflow', 'an empty list'),
    'harbor': ('pub fn wait(all: &[u32]) -> u32 { all.iter().sum::<u32>() / all.len() as u32 }', 'wait(&[10, 20]), 15',
               'wait should be the average and panics on an empty list. Make it return an error', 'an overflow'),
    'lantern': ('pub fn brightness(text: &str) -> u8 { text.parse().unwrap() }', 'brightness("40"), 40',
                'brightness panics on bad input. Make it return an error instead', 'anything above 100'),
    'meadow': ("pub fn word(text: &str) -> &str { text.split(' ').max_by_key(|w| w.len()).unwrap() }", 'word("a tree"), "tree"',
               'word finds the longest word. Make it return an error for an empty text', 'a text of only spaces'),
    'cobalt': ("pub fn hours(clock: &str) -> u32 { clock.split_once(':').unwrap().0.parse().unwrap() }", 'hours("12:05"), 12',
               'hours panics on something like "abc". Make it return an error instead', '24 or more')}
STEPS = ('The server starts', 'One agent changes a project', 'Follow-ups, Esc and a new wish', 'A picture',
         'Four agents at once', 'Restart, then two old conversations go on')
faults, wrong, steps = [], [], []


def note(found, who, step, message):
    found.append(f'{who}, {step}: {message}')
    steps[-1]['found'].append(('FAILED' if found is faults else 'WRONG', found[-1]))


def begin():
    """End the step that runs, with its one line, and begin the next one."""
    if steps and 'result' not in steps[-1]:
        end()
    steps.append({'step': STEPS[len(steps)], 'found': [], 'began': time.monotonic()})


def end(result='ok'):
    step = steps[-1]
    step['seconds'] = round(time.monotonic() - step.pop('began'), 1)
    step['result'] = min((kind for kind, _ in step['found']), default=result)
    more = f' (and {len(step["found"]) - 1} more)' if step['found'][1:] else ''
    seen = ': ' + ' '.join(step['found'][0][1].split())[:300] + more if step['found'] else ''
    seen += '; '.join(['', *step.get('known', [])])
    print(f'{step["result"]:<7} {len(steps)}. {step["step"]}, {step["seconds"]} s{seen}', flush=True)


class Server:
    def __init__(self, argv, port, log):
        self.port, self.log, self.work, self.moved = port, log, (0, 0), time.monotonic()
        self.process = subprocess.Popen([*argv, '--host', '127.0.0.1', '--port', str(port)], stdout=log.open('xb'),
                                        stderr=subprocess.STDOUT)
        atexit.register(self.process.kill)

    def __enter__(self):
        while True:
            self.check('the server starts')
            owner = subprocess.run(['/usr/sbin/lsof', '-nP', f'-iTCP:{self.port}', '-sTCP:LISTEN', '-t'],
                                   capture_output=True, text=True).stdout.split()
            if owner == [str(self.process.pid)]:
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/v1/models', timeout=3) as reply:
                        self.model = json.load(reply)['data'][0]
                    return self
                except OSError:
                    pass

    def steers(self):
        with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/hf2q/v1/runtime', timeout=30) as reply:
            return json.load(reply)['measurement_snapshot']['active_controls']['glp']['active']

    def __exit__(self, failed, *_):
        self.moved = time.monotonic()
        self.process.send_signal(signal.SIGINT)
        while self.process.poll() is None:
            self.check('the server stops')
        if not failed and self.process.returncode:
            note(faults, 'server', 'stop', f'it ended with code {self.process.returncode}; see {self.log.name}')

    def check(self, doing):
        """Fail if the server is gone, or once nothing moved for STUCK seconds: no agent got a word, the
        log did not grow and the server used less than three seconds of CPU time. Slow work goes on."""
        time.sleep(0.5)
        clock = subprocess.run(['/bin/ps', '-o', 'time=', '-p', str(self.process.pid)], capture_output=True, text=True)
        cpu = sum(float(part) * 60 ** n for n, part in enumerate(reversed(clock.stdout.split(':'))) if part.strip())
        if cpu >= self.work[0] + 3 or self.log.stat().st_size != self.work[1]:
            self.work, self.moved = (cpu, self.log.stat().st_size), time.monotonic()
        if self.process.poll() is not None and doing != 'the server stops':
            last = (self.log.read_text(errors='replace').strip() or 'no message').splitlines()[-1]
            raise SystemExit(f'the server ended while {doing}; its last words: {last}')
        if time.monotonic() - self.moved > STUCK:
            self.process.kill()  # no agent needs to wait any longer
            raise SystemExit(f'stuck while {doing}: nothing happened for {STUCK} seconds')


# What docs/getting-started.md sets in config.yml: omp then leaves older tool results as they are.
OMP_CONFIG = {'compaction': {'supersedeReads': False, 'dropUseless': False}}


def omp_settings(port):
    """The provider that docs/getting-started.md tells the user to add to models.yml."""
    return {'providers': {'hf2q': {
        'baseUrl': f'http://127.0.0.1:{port}/v1', 'api': 'openai-completions', 'auth': 'none',
        'discovery': {'type': 'openai-models-list'}, 'compat': {'extraBody': {'response_format': {'type': 'text'}}}}}}


class Agent:
    """One omp window on one project. A sandbox keeps the model's commands inside it."""

    def __init__(self, name, work, omp, out):
        self.name, self.root, self.omp, self.out, self.process = name, work / name, omp, out, None
        self.turns, self.before, self.latest, self.tests = [], 0, 0, (1, 1)  # test functions, assertions
        self.folder, self.env = self.root / 'workspace' / name, isolated_env(self.root)
        (self.folder / 'src').mkdir(parents=True)
        (self.root / 'sessions').mkdir()
        (self.folder / 'Cargo.toml').write_text(f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n')
        (self.folder / 'src/lib.rs').write_text(
            PROJECTS[name][0] + '\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn works() {\n'
            f'        assert_eq!({PROJECTS[name][1]});\n    }}\n}}\n')
        for command in ('init -q', 'add -A', '-c user.name=user -c user.email=user@localhost commit -qm Start'):
            subprocess.run(['git', *command.split()], cwd=self.folder, env=self.env, check=True)

    def open(self, server, *options):
        self.server, self.lines = server, queue.Queue()
        (self.root / 'agent/models.yml').write_text(json.dumps(omp_settings(server.port)))
        (self.root / 'agent/config.yml').write_text(json.dumps(OMP_CONFIG))
        self.box = ['/usr/bin/sandbox-exec', '-p', sandbox_policy(self.root, self.omp, self.env, server.port)]
        self.process = subprocess.Popen(
            [*self.box, str(self.omp), '--mode', 'rpc', '--no-ui', '--auto-approve', '--model', 'hf2q/' + server.model['id'],
             '--session-dir', str(self.root / 'sessions'), *options],
            cwd=self.folder, env=self.env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=(self.out / f'{self.name}.stderr').open('a'), start_new_session=True)
        threading.Thread(target=self.listen, args=(self.process.stdout, self.lines), daemon=True).start()
        self.until('start', ('ready',))

    def listen(self, stream, lines):
        with (self.out / f'{self.name}.jsonl').open('a') as kept:
            for line in stream:
                kept.write(line)
                lines.put(json.loads(line))
        lines.put(None)

    def until(self, step, ends):
        """Every event up to the first of a type in `ends`."""
        events = []
        while not events or events[-1]['type'] not in ends:
            try:
                event = self.lines.get(timeout=5)
            except queue.Empty:
                self.server.check(f'{self.name} waits in step "{step}"')
                continue
            if event is None:
                raise SystemExit(f'{self.name}, {step}: omp ended; see {self.name}.stderr')
            self.server.moved = time.monotonic()
            events.append(event)
        return events

    def send(self, command):
        self.process.stdin.write(json.dumps(command) + '\n')
        self.process.stdin.flush()

    def say(self, step, text, picture=None, cancel=False, tests=None, unsaved=False):
        """Type one message and judge the answer. cancel: press Esc once the model writes. tests: run the
        project's tests afterwards; there must be 'more' tests or assertions, or at least 'some' test. unsaved: the
        server is known not to keep this conversation over a restart, so its first request may read all of it again."""
        def fault(message):
            note(faults, self.name, step, message)
        began = time.monotonic()
        self.send({'type': 'prompt', 'message': text, **({'images': [picture]} if picture else {})})
        events = self.until(step, ('message_update', 'prompt_result'))
        first = round(time.monotonic() - began, 2)
        if cancel:
            self.send({'type': 'abort_and_restore_queue'})
        if events[-1]['type'] == 'message_update':
            events += self.until(step, ('prompt_result',))
        result = events[-1]
        if result.get('sessionSettled') is False:
            events += self.until(step, ('session_settled',))
        replies = [e['message'] for e in events if e['type'] == 'message_end' and e['message']['role'] == 'assistant']
        blocks = [block for reply in replies for block in reply['content']]
        words = ''.join(b['text'] for b in (replies[-1]['content'] if replies else []) if b['type'] == 'text')
        if result.get('status') != ('aborted' if cancel else 'completed'):
            fault(f'the answer ended as {result.get("status")}: {json.dumps(result.get("error"))}')
        elif not cancel and (not words.strip() or replies[-1].get('stopReason') != 'stop'):
            fault(f'the answer is empty or cut short ({replies[-1].get("stopReason") if replies else "no answer"})')
        for event in events:
            said = json.dumps(event.get('result'), ensure_ascii=False) if event.get('isError') else ''
            if event['type'] == 'tool_execution_end' and UNREADABLE.search(said):
                fault(f'omp could not use a call of {event["toolName"]}: {said[:300]}')
        shown = ' '.join(b['text'] for b in blocks if b['type'] == 'text')
        for sign in set(CONTROL.findall(shown)):
            fault(f'control signs in the answer: {sign!r}')
        for other in {name for name in PROJECTS if name != self.name and name in json.dumps(blocks)}:
            fault(f'it shows something of the project {other}')
        # After a new message, all that was there before the last message must come from memory; a
        # template may drop the thinking after that. Inside a turn, the whole last request must.
        # An answer stopped by Esc may have no count.
        reads = [(u['input'], u['cacheRead']) for u in (r['usage'] for r in replies) if u['input'] + u['cacheRead']]
        for n, (new, reused) in enumerate(reads):
            old = self.latest if n else self.before
            if reused + REREAD < old and unsaved and not n:
                steps[-1].setdefault('known', []).append(f'{self.name}: read again, known limit ({new} tokens)')
            elif reused + REREAD < old:
                fault(f'the server read {new} tokens; only {reused} of {old} old ones came from memory')
            self.latest = new + reused
        self.before = sum(reads[0]) if reads else self.before
        self.turns.append({'step': step, 'first_words_s': first, 'seconds': round(time.monotonic() - began, 1),
                           'read_and_reused': reads, 'tools': [b['name'] for b in blocks if b['type'] == 'toolCall']})
        if tests:
            self.test(step, tests)
        return words

    def test(self, step, tests):
        done = subprocess.run([*self.box, 'cargo', 'test', '--offline'], cwd=self.folder, env=self.env,
                              capture_output=True, text=True, timeout=STUCK)
        code = [re.sub(r'(?m)^\s*//.*', '', path.read_text()) for path in self.folder.rglob('*.rs')]
        asserts = sum(len(re.findall(r'\bassert\w*!', text.partition('#[cfg(test)]')[2] or text))
                      for text in code if '#[test]' in text)
        before, self.tests = self.tests, (sum(map(int, re.findall(r'(\d+) passed', done.stdout))), asserts)
        if done.returncode or not self.tests[0]:
            note(wrong, self.name, step, 'the tests do not pass: ' + (done.stdout + done.stderr)[-600:])
        elif tests == 'more' and self.tests[0] <= before[0] and self.tests[1] <= before[1]:
            note(wrong, self.name, step, 'no new test: {} tests with {} assertions now, {} with {} before'.format(
                *self.tests, *before))

    def work(self, server, picture=None):
        """The whole session. picture: whether to send one; None for an agent beside others."""
        _, test, change, also = PROJECTS[self.name]
        # Only the first start in a new home tells the model about dozens of cloud models; start it once before.
        self.open(server)
        time.sleep(3)
        self.close()
        self.open(server)
        self.say('change', f'{change}, and add tests for it.', tests='more')
        self.say('run tests', 'Run the tests.')
        if picture is not None:
            begin()
        self.say('follow-up', f'Now also handle {also}: that should be an error too.', tests='some')
        self.say('summary', 'What did you change?')
        self.say('Esc', 'Write a long README that explains every function with examples.', cancel=True)
        self.say('new wish', f'Forget the README. Add a doc comment to {test.partition("(")[0]} instead.', tests='some')
        if picture is not None:
            begin()
        if picture:
            seen = self.say('picture', 'Which two colours do you see in this picture?',
                            {'type': 'image', 'mimeType': 'image/png', 'data': IMAGE_DATA_URL.partition(',')[2]})
            if not ('red' in seen.lower() and 'blue' in seen.lower()):
                note(wrong, self.name, 'picture', f'it is red and blue; the answer: {seen[:300]}')
        self.close()

    def close(self):
        self.process.stdin.close()
        self.process.wait(STUCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument('model')
    parser.add_argument('out', type=Path)
    parser.add_argument('--port', type=int, default=18084)
    parser.add_argument('--mlx-serve', action='store_true')
    parser.add_argument('--short', action='store_true')
    args, options = parser.parse_known_args()
    out, sysroot = args.out.absolute(), subprocess.check_output(['rustc', '--print', 'sysroot'], text=True).strip()
    os.environ.setdefault('ADR066_RUST_TOOLCHAIN_BIN', sysroot + '/bin')
    out.mkdir(parents=True)
    begin()
    with tempfile.TemporaryDirectory(prefix='hf2q-omp-', ignore_cleanup_errors=True) as folder:
        work, omp = Path(folder).resolve(), Path(os.environ['OMP_BIN']).resolve()
        version = subprocess.check_output([omp, '--version'], text=True, env={'HOME': folder}).strip()
        print(version, *args.model.split('/')[-1:], *options, flush=True)
        argv = [os.environ['HF2Q_BIN'], 'serve', '--model', args.model, '--state-root', str(work),
                '--kv-persist', str(work / 'conversations'), *options]
        if args.mlx_serve:
            argv = [os.environ['MLX_SERVE_BIN'], '--serve', '--model', args.model, '--max-concurrent', '4', *options]
        agents = [Agent(name, work, omp, out) for name in list(PROJECTS)[:1 if args.short else None]]
        try:
            with Server(argv, args.port, out / 'server.log') as server:
                if '--glp' in options and not server.steers():
                    note(faults, 'server', 'start', 'it runs without the steering that --glp asks for')
                pictures = 'image' in (server.model.get('input_modalities') or [])
                begin()
                agents[0].work(server, pictures)
                if not pictures:
                    end('none')
                if not args.short:
                    begin()
                    with ThreadPoolExecutor(4) as pool:
                        for job in [pool.submit(agent.work, server) for agent in agents[1:]]:
                            job.result()
            if not args.short:
                begin()
                with Server(argv, args.port, out / 'server-restarted.log') as server:
                    # DeepSeek V4.1 Flash does not save conversations with pictures
                    unsaved = pictures and server.model.get('arch') == 'deepseek41'
                    for agent in agents[:2]:
                        agent.open(server, '--continue')
                        agent.say('after the restart', 'Add one more test, for an input that is refused.', tests='more',
                                  unsaved=unsaved and agent is agents[0])
                        agent.close()
        except (SystemExit, subprocess.TimeoutExpired) as error:
            note(faults, 'the session', 'ended early', error)
        finally:
            for agent in agents:
                if agent.process and agent.process.poll() is None:
                    os.killpg(agent.process.pid, signal.SIGKILL)
    if 'result' not in steps[-1]:
        end()
    status = 'fault' if faults else 'wrong solution' if wrong else 'pass'
    (out / 'summary.json').write_text(json.dumps({
        'status': status, 'omp': version, 'server': argv, 'faults': faults, 'wrong_solutions': wrong,
        'steps': steps, 'turns': {agent.name: agent.turns for agent in agents}}, indent=2) + '\n')
    print(f'{status}; see {out / "summary.json"}')
    sys.exit(1 if faults else 3 if wrong else 0)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()

#!/usr/bin/env python3
"""Is this hf2q faster than mlx-serve? The one speed test for builds during development and for the signed file.

release_speed_check.py HF2Q MODEL --mlx-serve PROGRAM [--mlx-model DIR] [--drafting off,on] [--rounds 3]

Every row gives both programs the same new prompts and lets both write the same number of tokens. Reading is the time
until the first text of a new prompt. Writing is measured apart, with the same prompts sent again. One program at a
time, in turns; the Mac on mains power with nothing else on it. hf2q starts as a user starts it, with no settings.
"faster": the slowest round of hf2q is ahead of the fastest round of mlx-serve, and both read and wrote the same number
of tokens. Everything else ends with exit 1. Read some of the answers (--answers): this does not judge what they say.
"""
import argparse, hashlib, json, os, signal, socket, statistics, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

signal.signal(signal.SIGTERM, lambda *_: sys.exit('stopped'))
cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
cli.add_argument('hf2q')
cli.add_argument('model')
cli.add_argument('--mlx-serve', help='without it only hf2q is measured')
cli.add_argument('--mlx-model', help='if mlx-serve needs another file than hf2q')
cli.add_argument('--drafting', default='off,on')
cli.add_argument('--agents', default='1,4')
cli.add_argument('--sizes', default='5000,40000', help='about how many tokens a prompt has')
cli.add_argument('--writers', default='1,3', help='agents that write while another prompt is read')
cli.add_argument('--questions', type=int, default=12, help='new prompts per row and round')
cli.add_argument('--rounds', type=int, default=3)
cli.add_argument('--rest', type=int, default=30, help='seconds without work before each round')
cli.add_argument('--thinking', action='store_true')
cli.add_argument('--answers', type=Path, help='a new directory for all answers, to read them')
cli.add_argument('--port', type=int, default=8099)
args = cli.parse_args()
numbers = lambda text: [int(x) for x in text.split(',') if x]
base = f'http://127.0.0.1:{args.port}'
repo = Path(__file__).resolve().parent.parent
# Always the same text: the source files of one old release.
git = lambda *a: subprocess.run(['git', '-C', str(repo), *a], check=True, capture_output=True, text=True).stdout
names = [n for n in git('ls-tree', '-r', '--name-only', 'v0.1.41', 'src/serve').split() if n.endswith('.rs')]
TEXT = ''
for name in names:
    if len(TEXT) < 700_000:
        TEXT += git('show', f'v0.1.41:{name}') + '\n'
TASKS = ['Explain this code in detail, function by function.', 'Find three possible bugs in this code and explain each one.',
         'Write a README for this code.', 'Which parts of this code would you refactor first, and why?',
         'List every public function and say what it does.', 'Write a code review of this file with concrete suggestions.',
         'Describe the data flow through this code from input to output.', 'Write a Python script that does a simplified version of this code.',
         'Which error cases does this code handle, and which does it miss?', 'Write a JSON summary of the main types with their fields.',
         'How would you make this code faster? Be specific.', 'Show a diff that improves the error messages of this code.']
WRITE = 500


def ask(who, prompt, tokens, seen=None):
    """The answer with its token count, and when the request and each piece of text came."""
    body = dict(model=who[1], messages=[dict(role='user', content=prompt)], max_tokens=tokens, temperature=0, stream=True,
                stream_options={'include_usage': True})
    if args.thinking:
        body['hf2q_enable_thinking' if who[0] == 'hf2q' else 'enable_thinking'] = True
    else:
        body['chat_template_kwargs'] = {'enable_thinking': False}
    request = urllib.request.Request(base + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    at, text, usage, start = [] if seen is None else seen, '', {}, time.monotonic()  # at: when, and how much text
    with urllib.request.urlopen(request, timeout=3600) as reply:
        for line in reply:
            if line.startswith(b'data: {'):
                event = json.loads(line[6:])
                usage = event.get('usage') or usage
                for choice in event.get('choices', []):
                    delta = choice['delta']
                    piece = (delta.get('reasoning_content') or delta.get('reasoning') or '') + (delta.get('content') or '')
                    if piece:
                        at.append((time.monotonic(), len(piece)))
                        text += piece
    if not at:
        sys.exit('no text came back')
    old = (usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
    return dict(start=start, at=at, text=text, tokens=usage['completion_tokens'], read=usage['prompt_tokens'] - old)


def together(who, prompts, tokens):
    with ThreadPoolExecutor(len(prompts)) as pool:
        return list(pool.map(lambda p: ask(who, p, tokens), prompts))


def written(answers, start, end):
    """Tokens that came between two moments, by their share of the text: one event can bring several tokens."""
    return sum(a['tokens'] * sum(n for t, n in a['at'] if start < t <= end) / len(a['text']) for a in answers)


def prompt(name, place, size, task):
    at = int(place * 0.618 * len(TEXT)) % (len(TEXT) - 4 * size)
    return f'{name}.\n{TEXT[at:at + int(size * 4.2)]}\n\n{task} Write at least 900 words.'


def measure(who, note):
    rows, work = {}, {}
    ask(who, 'Say hello.', 20)
    for agents in numbers(args.agents):
        for size in numbers(args.sizes):
            tokens = seconds = made = spent = total = 0
            for turn in range(0, args.questions, agents):
                prompts = [prompt(f'Question {agents} {size} {i}', i + 1, size, TASKS[i % len(TASKS)]) for i in range(turn, turn + agents)]
                time.sleep(1)
                a = together(who, prompts, 2)
                tokens += sum(x['read'] for x in a)
                seconds += max(x['at'][0][0] for x in a) - min(x['start'] for x in a)
                time.sleep(0.5)
                a = together(who, prompts, WRITE)
                start, end = max(x['at'][0][0] for x in a), min(x['at'][-1][0] for x in a)
                if end <= start:
                    sys.exit('an agent ended before all of them wrote: this row means nothing')
                made += written(a, start, end)
                spent += end - start
                total += sum(x['tokens'] for x in a)
                note(f'{agents}-{size}-{turn}', a)
            what = f"{agents} agent{'s' * (agents > 1)}, {size // 1000}K"
            rows[f'{what}: reading'], rows[f'{what}: writing'] = tokens / seconds, made / spent
            work[f'{what}: reading'], work[f'{what}: writing'] = tokens, total
    for writers in numbers(args.writers):
        tokens = seconds = made = 0
        for turn in range(2):
            prompts = [prompt(f'Writer {writers} {turn} {i}', i + 2, 5000, TASKS[0]) for i in range(writers)]
            together(who, prompts, 2)
            seen = [[] for _ in prompts]
            with ThreadPoolExecutor(writers) as pool:
                jobs = [pool.submit(ask, who, p, 1000 if args.thinking else 3000, s) for p, s in zip(prompts, seen)]
                while any(len(s) < 30 and not j.done() for s, j in zip(seen, jobs)):
                    time.sleep(0.02)
                new = ask(who, prompt(f'Reader {writers} {turn}', turn + 5, 40000, TASKS[0]), 2)
                a = [j.result() for j in jobs]
            read = new['at'][0][0]
            if any(x['at'][-1][0] < read for x in a):
                sys.exit('a writer ended before the prompt was read: this row means nothing')
            tokens, seconds = tokens + new['read'], seconds + read - new['start']
            made += written(a, new['start'], read)
            note(f'writers-{writers}-{turn}', a)
        what = f"40K read while {writers} write{'s' * (writers == 1)}"
        rows[f'{what}: reading'], rows[f'{what}: writing'] = tokens / seconds, made / seconds
        work[f'{what}: reading'] = work[f'{what}: writing'] = tokens
    return rows, work


def serve(name, drafting, turn):
    with socket.socket() as probe:
        if not probe.connect_ex(('127.0.0.1', args.port)):
            sys.exit(f'port {args.port} is in use')
    where = ['--host', '127.0.0.1', '--port', str(args.port)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(('HF2Q_', 'MLX_'))} | {'HF_HUB_OFFLINE': '1'}
    if name == 'hf2q':
        command = [args.hf2q, 'serve', '--model', args.model, *where]
        if drafting == 'off':
            env |= {'HF2Q_QWEN_SPECULATION': 'off', 'HF2Q_DEEPSEEK41_SPECULATION': 'off'}
    else:
        command = [args.mlx_serve, *(['--serve', '--model', args.mlx_model] if args.mlx_model else ['serve', '--mlx-gguf', '--model', args.model]),
                   *where, '--max-concurrent', '4', '--warmup-full', '--prefix-cache-mem', '64GB']
        command += ['--no-mtp', '--no-drafter', '--no-pld'] if drafting == 'off' else [] if args.mlx_model else ['--mtp']
    with tempfile.TemporaryDirectory() as home:
        log = Path(home) / 'log'
        server = subprocess.Popen(command + ['--state-root', home] * (name == 'hf2q'), stdout=log.open('w'), stderr=subprocess.STDOUT, env=env)
        try:
            while True:
                if server.poll() is not None:
                    sys.exit(f'{name} ended: {log.read_text(errors="replace")[-2000:]}')
                try:
                    with urllib.request.urlopen(base + '/v1/models', timeout=3) as reply:
                        model = json.load(reply)['data'][0]['id']
                    break
                except OSError:
                    time.sleep(0.5)
            time.sleep(args.rest)
            whole = hashlib.sha256()

            def note(what, answers):
                for i, a in enumerate(answers):
                    whole.update(a['text'].encode())
                    if args.answers:
                        (args.answers / f'{drafting}-{turn}-{name}-{what}-{i}.txt').write_text(a['text'])
            rows, work = measure((name, model), note)
            print(f'    all answers: {whole.hexdigest()[:8]}', flush=True)
            if name == 'hf2q':
                texts.add(whole.hexdigest())
            return rows, work
        finally:
            server.terminate()
            server.wait()


if args.answers:
    args.answers.mkdir()
print('hf2q file', hashlib.sha256(Path(args.hf2q).read_bytes()).hexdigest(), 'prompts', hashlib.sha256(TEXT.encode()).hexdigest()[:8], flush=True)
texts = set()
programs, behind = ['hf2q'] + ['mlx-serve'] * bool(args.mlx_serve), False
for drafting in args.drafting.split(','):
    found = {name: [] for name in programs}
    for turn in range(args.rounds):
        for name in programs if turn % 2 == 0 else programs[::-1]:
            print(f'drafting {drafting}, round {turn + 1} of {args.rounds}: {name}', flush=True)
            found[name].append(serve(name, drafting, turn))
            print('    ' + ' | '.join(f'{k} {v:.1f}' for k, v in found[name][-1][0].items()), flush=True)
    print(f'\n| drafting {drafting}, tokens/s | ' + ' | '.join(programs) + ' | |\n|' + '---|' * (len(programs) + 2))
    for row in found['hf2q'][0][0]:
        runs = [[r[row] for r, _ in found[name]] for name in programs]
        # Chat templates can differ by a few tokens, so prompts only need to be equal within 1 %.
        done = [work[row] for name in programs for _, work in found[name]]
        same = min(done) >= max(done) * (0.99 if 'read' in row else 1)
        middle, verdict = [statistics.median(r) for r in runs], ''
        if len(runs) == 2:
            clear = same and min(runs[0]) > max(runs[1])
            verdict = ('faster' if clear else 'NOT THE SAME NUMBER OF TOKENS' if not same else 'SLOWER' if middle[0] <= middle[1] else 'NOT CLEAR') + (f' {middle[0] / middle[1] - 1:+.1%}' if middle[1] else '')
            behind |= not clear
        print(f'| {row} | ' + ' | '.join(f'{m:,.0f}' if m >= 1000 else f'{m:.1f}' for m in middle) + f' | {verdict} |')
    print(flush=True)
print('hf2q wrote the same answers in every round' if len(texts) == 1 else f'hf2q wrote {len(texts)} different sets of answers')
sys.exit(1 if behind else 0)

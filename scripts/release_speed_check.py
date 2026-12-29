#!/usr/bin/env python3
"""Is this hf2q faster than mlx-serve for what omp does? Run it on the exact file that will be published.

release_speed_check.py HF2Q MODEL [--mlx-serve PROGRAM [--mlx-model MODEL]] [--turns 3] [--rest 60]
hf2q starts as a user starts it, with no settings; mlx-serve with its drafting on. One server at a time, in turns, each
after a rest, with the Mac on mains power and nothing else on it. Without --mlx-serve only hf2q is measured. The
prompts are source files of this repository. Prints a table of medians; "slower" by more than 3 %, and 0.05 s, ends with exit 1.
"""
import argparse, json, os, signal, socket, statistics, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

signal.signal(signal.SIGTERM, lambda *_: sys.exit('stopped'))
cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
cli.add_argument('hf2q')
cli.add_argument('model')
cli.add_argument('--mlx-serve')
cli.add_argument('--mlx-model', help='if mlx-serve needs another file than hf2q')
cli.add_argument('--turns', type=int, default=3)
cli.add_argument('--rest', type=int, default=60)
cli.add_argument('--port', type=int, default=8099)
args = cli.parse_args()
base = f'http://127.0.0.1:{args.port}'
TEXT = '\n'.join(p.read_text() for p in sorted((Path(__file__).parent.parent / 'src/serve').rglob('[!.]*.rs')))[:900_000]
# What is measured, its unit, and whether more is better.
ROWS = [('short question, first text', 's', False), ('writing', 'tokens/s', True), ('long prompt, first text', 's', False),
        ('writing after it', 'tokens/s', True), ('next message, first text', 's', False),
        ('four agents, last first text', 's', False), ('four agents, writing together', 'tokens/s', True)]


def ask(model, messages, tokens):
    """The answer, when its first text came, when it ended, and how many tokens it has."""
    body = dict(model=model, messages=messages, max_tokens=tokens, temperature=0, stream=True,
                stream_options={'include_usage': True}, chat_template_kwargs={'enable_thinking': False})
    request = urllib.request.Request(base + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    start, first, text, usage = time.monotonic(), None, '', {}
    with urllib.request.urlopen(request, timeout=3600) as reply:
        for line in reply:
            if not line.startswith(b'data: {'):
                continue
            event = json.loads(line[6:])
            usage = event.get('usage') or usage
            piece = ''.join(c['delta'].get('content') or '' for c in event.get('choices', []))
            if piece and first is None:
                first = time.monotonic()
            text += piece
    if first is None:
        sys.exit('no text came back')
    return dict(text=text, start=start, first=first, end=time.monotonic(), tokens=usage['completion_tokens'], prompt=usage['prompt_tokens'])


def measure(model):
    user = lambda text: dict(role='user', content=text)
    rate = lambda a: (a['tokens'] - 1) / (a['end'] - a['first'])
    ask(model, [user('Say hello.')], 20)
    chat = ask(model, [user('Explain in detail how a hash map works, with an example in Rust.')], 500)
    long = [user(TEXT[:170_000] + '\n\nExplain this code in detail.')]
    a = ask(model, long, 300)
    b = ask(model, long + [dict(role='assistant', content=a['text']), user('Which part of it would you test first, and why?')], 300)
    with ThreadPoolExecutor(4) as pool:
        four = list(pool.map(lambda i: ask(model, [user(f'Agent {i}.\n{TEXT[200_000 + i * 170_000:][:140_000]}\n\nExplain this code in detail.')], 300), range(4)))
    start, last = min(x['start'] for x in four), max(x['first'] for x in four)
    print(f"    long prompt: {a['prompt']} tokens", flush=True)
    return [chat['first'] - chat['start'], rate(chat), a['first'] - a['start'], rate(a), b['first'] - b['start'],
            last - start, sum(x['tokens'] for x in four) / (max(x['end'] for x in four) - min(x['first'] for x in four))]


def serve(name, home):
    with socket.socket() as probe:
        if not probe.connect_ex(('127.0.0.1', args.port)):
            sys.exit(f'port {args.port} is in use')
    where = ['--host', '127.0.0.1', '--port', str(args.port)]
    command = ([args.hf2q, 'serve', '--model', args.model, *where, '--state-root', home] if name == 'hf2q' else
               [args.mlx_serve, 'serve', '--mlx-gguf', '--model', args.mlx_model or args.model, *where, '--max-concurrent', '4', '--warmup-full', '--mtp'])
    env = {k: v for k, v in os.environ.items() if not k.startswith(('HF2Q_', 'MLX_'))} | {'HF_HUB_OFFLINE': '1'}
    log = Path(home) / 'log'
    server = subprocess.Popen(command, stdout=log.open('w'), stderr=subprocess.STDOUT, env=env)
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
        return measure(model)
    finally:
        server.terminate()
        server.wait()


names = ['hf2q'] + ['mlx-serve'] * bool(args.mlx_serve)
found = {name: [] for name in names}
for turn in range(args.turns):
    for name in names if turn % 2 == 0 else names[::-1]:
        time.sleep(args.rest)
        print(f'turn {turn + 1} of {args.turns}: {name}', flush=True)
        with tempfile.TemporaryDirectory() as home:
            found[name].append(serve(name, home))
print('\n| | ' + ' | '.join(names) + ' | |\n|' + '---|' * (len(names) + 2))
slower = False
for i, (what, unit, more) in enumerate(ROWS):
    values = [statistics.median(run[i] for run in found[name]) for name in names]
    verdict = ''
    if len(values) == 2:
        gain = values[0] / values[1] if more else values[1] / values[0]
        verdict = f'{abs(gain - 1):.0%} ' + ('faster' if gain >= 1 else 'slower')
        slower |= gain < 0.97 and (more or values[0] - values[1] > 0.05)
    print(f'| {what}, {unit} | ' + ' | '.join(f'{v:.2f}' if unit == 's' else f'{v:.1f}' for v in values) + f' | {verdict} |')
sys.exit(1 if slower else 0)

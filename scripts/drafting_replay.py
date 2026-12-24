#!/usr/bin/env python3
"""Drafting must not change an answer: the same requests with drafting off and on, and again after a restart.

drafting_replay.py FAMILY --hf2q BIN --model GGUF [--off-model GGUF] [--port 8099] [--out FILE] [-- SERVE OPTIONS]

FAMILY is inkling, qwen4 or deepseek41. Qwen4 has no switch for its draft block, so --off-model names the same model
in a folder without the mtp- file. Serve options, such as --glp, go to every server.

Each server gets text, JSON by schema, tool calls, a long prompt, a picture (if the model takes one), follow-ups, an
answer cut by max_tokens, a cancelled request and a sampled answer, from one agent and from four, twice. The follow-ups
repeat the answers of the first server, so that all servers read the same prompts. Saved conversations are on; the last
server starts from what the one before it saved. Ends with 1 if an answer differs, or if a long conversation is
read again after a restart."""
import argparse, json, os, re, signal, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adr066_reference_task_fixture import IMAGE_DATA_URL
from omp_matched_pairs import Server

# How to turn drafting off, and what the server says at the start when it is on and off.
FAMILIES = {'inkling': ({'HF2Q_DFLASH2': '0'}, r'Inkling drafter: /', r'Inkling drafter: off'),
            'deepseek41': ({'HF2Q_DEEPSEEK41_SPECULATION': 'off'}, r'Speed: DSpark drafter', r'HF2Q_DEEPSEEK41_SPECULATION is off'),
            'qwen4': ({}, r'\A(?![\s\S]*Drafting: off)', r'Drafting: off')}
ASK = ['Write a Python LRU cache class with tests.', 'Explain how TCP congestion control works.',
       'Write a Rust function that parses a semantic version string.', 'Explain what a B-tree is and when a database uses one.']
LIBRARY = [f'Describe three functions of a small {x} library.' for x in ('date', 'matrix', 'text wrapping', 'colour')]
TEXT, NAMES = {'type': 'string'}, {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 4}
FUNCTION = {'type': 'object', 'additionalProperties': False, 'required': ['name', 'purpose', 'arguments'],
            'properties': {'name': TEXT, 'purpose': TEXT, 'arguments': NAMES}}
SCHEMA = {'type': 'json_schema', 'json_schema': {'name': 'functions', 'strict': True, 'schema': {
    'type': 'object', 'additionalProperties': False, 'required': ['functions'],
    'properties': {'functions': {'type': 'array', 'minItems': 3, 'maxItems': 3, 'items': FUNCTION}}}}}
TOOL = {'type': 'function', 'function': {'name': 'shelf_lookup', 'description': 'Read a library shelf record by its code.', 'parameters': {
    'type': 'object', 'additionalProperties': False, 'properties': {'code': TEXT}, 'required': ['code']}}}


def say(text, tokens=300, **more):
    return dict(messages=[dict(role='user', content=text)], max_tokens=tokens, temperature=0, hf2q_enable_thinking=False, **more)


def then(body, answer, text):
    return dict(body, max_tokens=200, messages=[*body['messages'], dict(role='assistant', content=answer), dict(role='user', content=text)])


class Client:
    def __init__(self, server):
        self.server = server

    def post(self, body, stop_after=None):
        body = dict(body, model=self.server.model, stream=True, stream_options={'include_usage': True})
        call = urllib.request.Request(f'http://127.0.0.1:{self.server.port}/v1/chat/completions', json.dumps(body).encode(),
                                      {'Content-Type': 'application/json'})
        got, use, parts, first = dict(text='', thought='', calls='', end=None), {}, 0, None
        with urllib.request.urlopen(call, timeout=300) as reply:
            for line in reply:
                if not line.startswith(b'data: {'):
                    continue
                event = json.loads(line[6:])
                if event.get('error'):
                    raise SystemExit(f'FAIL: {event["error"]} for {json.dumps(body)[:600]}')
                use = event.get('usage') or use
                for choice in event.get('choices', []):
                    delta = choice['delta']
                    got['text'] += delta.get('content') or ''
                    got['thought'] += delta.get('reasoning_content') or ''  # Inkling thinks a little even when asked not to
                    got['calls'] += ''.join(str(c['function'].get(k) or '') for c in delta.get('tool_calls') or [] for k in ('name', 'arguments'))
                    got['end'] = choice.get('finish_reason') or got['end']
                    if any(delta.get(k) for k in ('content', 'reasoning_content', 'tool_calls')):
                        parts, first = parts + 1, first or time.monotonic()
                if stop_after and parts >= stop_after:
                    return None  # leaves the connection, as a user does who presses stop
        tokens = use['completion_tokens']
        return dict(got, tokens=tokens, prompt=use['prompt_tokens'], cached=(use.get('prompt_tokens_details') or {}).get('cached_tokens', 0),
                    rate=(tokens - 1) / max(time.monotonic() - (first or 0), 1e-6))

    def replay(self, answers, picture):
        post, cells = self.post, {}
        with ThreadPoolExecutor(4) as four:
            many = lambda bodies: list(four.map(post, bodies))
            cells['text, one agent'] = [post(say(ASK[0]))]
            cells['text, four agents'] = many(say(q) for q in ASK)
            cells['JSON, one agent'] = [post(say(LIBRARY[0], 1000, response_format=SCHEMA))]
            cells['JSON, four agents'] = many(say(q, 1000, response_format=SCHEMA) for q in LIBRARY)
            cells['tool call'] = [post(say(f'Call shelf_lookup once for code {c}. Do not write any prose.', 96, tools=[TOOL], tool_choice='auto'))
                                  for c in ('D-174', 'K-820')]
            answers.setdefault('text', [r['text'] for r in cells['text, four agents']])
            cells['follow-up, one agent'] = [post(then(say(ASK[0]), answers['text'][0], 'Now shorten it.'))]
            cells['follow-up, four agents'] = many(then(say(q), answers['text'][i], 'Name its weakest point.') for i, q in enumerate(ASK))
            long = say('Which commands does this file offer?\n\n' + Path(__file__).read_text(), 200)
            cells['long prompt'] = [post(long)]
            answers.setdefault('long', cells['long prompt'][0]['text'])
            cells['follow-up on the long prompt'] = [post(then(long, answers['long'], 'What does its last line do?'))]
            if picture:
                look = say([{'type': 'image_url', 'image_url': {'url': IMAGE_DATA_URL}},
                            {'type': 'text', 'text': 'Describe this picture in about 100 words.'}], 200)
                cells['picture'] = [post(look)]
                answers.setdefault('picture', cells['picture'][0]['text'])
                cells['follow-up on the picture'] = [post(then(look, answers['picture'], 'Which colour is on the left?'))]
            cells['cut at 37 tokens'] = [post(say(ASK[1], 37))]
            post(say(ASK[2]), stop_after=20)
            cells['after a cancelled request'] = [post(say(ASK[2]))]
        cells['sampled, seed 7'] = [post(dict(say(ASK[3]), temperature=0.8, top_p=0.95, seed=7))]
        return cells


def faults(cells):
    """What is wrong in one pass, whatever the other servers say."""
    def valid(text):
        try:
            found = json.loads(text)['functions']
            return len(found) == 3 and all(set(f) == {'name', 'purpose', 'arguments'} and isinstance(f['name'], str) and isinstance(f['purpose'], str)
                                           and len(f['arguments']) <= 4 and all(isinstance(x, str) for x in f['arguments']) for f in found)
        except (ValueError, KeyError, TypeError):
            return False
    wrong = [f'{k}: {r["end"]}, {r["text"][-120:]!r}' for k in ('JSON, one agent', 'JSON, four agents') for r in cells[k] if not valid(r['text'])]
    last = cells['follow-up on the long prompt'][0]
    wrong += [] if last['cached'] > last['prompt'] * .9 else [f'follow-up on the long prompt: reused only {last["cached"]} of {last["prompt"]}']
    wrong += [f'tool call {c}' for c, r in zip(('D-174', 'K-820'), cells['tool call'])
              if r['end'] != 'tool_calls' or r['calls'].replace(' ', '') != f'shelf_lookup{{"code":"{c}"}}']
    cut = cells['cut at 37 tokens'][0]
    return wrong + ([] if (cut['tokens'], cut['end']) == (37, 'length') else [f'cut at 37 tokens: {cut["tokens"]}, {cut["end"]}'])


def differ(what, left, right, reuse=False):
    """Prints every request whose answer differs, with where; returns how many."""
    count = 0
    for key in left:
        for n, (x, y) in enumerate(zip(left[key], right[key])):
            if key.startswith('sampled') and what.startswith('drafting'):
                continue  # drafting keeps the odds of a sampled answer, not its words
            if any(x[k] != y[k] for k in ('text', 'thought', 'calls', 'end')):
                count += 1
                p, q = x['thought'] + x['text'], y['thought'] + y['text']
                at = next((i for i, (a, b) in enumerate(zip(p, q)) if a != b), min(len(p), len(q)))
                print(f'  DIFFERS, {what}: {key} {n}, character {at}: {p[at:at + 50]!r} / {q[at:at + 50]!r}, {x["calls"]!r} / {y["calls"]!r}')
            if reuse and key == 'follow-up on the long prompt' and y['cached'] < x['cached']:
                count += 1
                print(f'  LESS REUSED, {what}: {key} {n}: {y["cached"]} instead of {x["cached"]} of {x["prompt"]}')
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('family', choices=FAMILIES)
    p.add_argument('--hf2q', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--off-model')
    p.add_argument('--port', type=int, default=8099)
    p.add_argument('--out', type=Path)
    argv = sys.argv[1:]
    cut = argv.index('--') if '--' in argv else len(argv)
    a, options = p.parse_args(argv[:cut]), argv[cut + 1:]
    switch, on_line, off_line = FAMILIES[a.family]
    if not switch and not a.off_model:
        p.error(f'{a.family} needs --off-model')
    results, answers, bad = {}, {}, 0
    with tempfile.TemporaryDirectory(prefix='replay-') as work:
        for name, drafting, passes in (('off', False, ('first', 'again')), ('on', True, ('first', 'again')), ('on', True, ('restarted',))):
            state, log = Path(work) / name, Path(work) / f'{name}-{passes[0]}.log'
            env = {k: v for k, v in os.environ.items() if k not in switch} | ({} if drafting else switch)
            server = Server([a.hf2q, 'serve', '--model', a.model if drafting else a.off_model or a.model, '--host', '127.0.0.1', '--port', str(a.port),
                             '--state-root', str(state), '--kv-persist', str(state / 'saved'), *options], env, a.port, log)
            try:
                said = re.sub(r'\x1b\[[0-9;]*m', '', log.read_text(errors='replace'))
                print(f'drafting {name}, ready in {server.ready:.0f} s:', [l.strip()[:200] for l in said.splitlines() if re.search('GLP|[Dd]raft', l)], flush=True)
                if not re.search(on_line if drafting else off_line, said):
                    raise SystemExit(f'FAIL: the server does not say that drafting is {name}:\n{said[-2000:]}')
                with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/v1/models', timeout=10) as reply:
                    picture = 'image' in (json.load(reply)['data'][0].get('input_modalities') or [])
                for passing in passes:
                    cells = results[name, passing] = Client(server).replay(answers, picture)
                    wrong = faults(cells)
                    bad += len(wrong)
                    print(f'  {passing}:', f'WRONG: {wrong}' if wrong else 'JSON, tools and cut are right;', 'pictures' if picture else 'no pictures')
                    for key, rows in cells.items():
                        print(f'    {key:28} tok/s', *(f'{r["rate"]:.0f}' for r in rows), '| reused', *(f'{r["cached"]}/{r["prompt"]}' for r in rows), flush=True)
                    time.sleep(4)  # lets the server write the conversations to disk
            finally:
                server.stop()
    for passing in ('first', 'again'):
        bad += differ(f'drafting off / on, {passing}', results['off', passing], results['on', passing])
    bad += differ('before / after the restart', results['on', 'again'], results['on', 'restarted'], reuse=True)
    if a.out:
        a.out.write_text(json.dumps({'/'.join(k): v for k, v in results.items()}, indent=1) + '\n')
    print(f'{a.family} {options}:', f'FAIL, {bad} faults' if bad else 'PASS')
    sys.exit(bool(bad))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()

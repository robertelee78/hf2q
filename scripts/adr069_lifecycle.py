#!/usr/bin/env python3
"""Run one frozen G4 retrieval case against a real loopback server. Emits JSONL.

Use a fresh --session per independent trial. For a restart run `prime`, close
that process, then run `restore` with the same session and persisted directory.
The launch owner must retain the independent process, profile and admission
receipts; observing a cache hit alone cannot prove a disk restart.

`branch` tests an edit exactly 128 IDs from the end (the answer is unchanged).
For `key`, pass --alternate DIR SHA256 from the same lane at a different
block. This changes the answer at the selected depth. Report actual prefix
reuse separately from semantic correctness; neither substitutes for the other.
Finish the sequence after a wrong answer or a reuse miss, then exit nonzero
with both failure lists. Invalid transport or token accounting aborts at once.
"""
import argparse
import array
import hashlib
import http.client
import json
from pathlib import Path
import sys

from adr069_schedule import emit, receive, wire
from four_agent.f2_semantic import clock_ns, require, semantic_timing_v3

POLICY = Path(__file__).with_name('fixtures') / 'adr069-gates.json'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(root, expected, depth):
    raw = (root / 'plan.json').read_bytes()
    require(sha(raw) == expected, 'retrieval plan changed')
    plan = json.loads(raw)
    policy = POLICY.read_bytes()
    require(plan['schema'] == 'hf2q.adr069.retrieval.v1' and plan['policy'] == sha(policy), 'retrieval policy')
    gates = json.loads(policy)
    matrix = gates['matrix']
    lock = json.loads((POLICY.parents[2] / 'docs/research/adr069-hub-lock.json').read_bytes())
    require(plan['revision'] == lock['target']['revision'], 'unbound target')
    require(plan['context'] in matrix['contexts'], 'unknown addressed context')
    require(0 <= plan['block'] < gates['comparison']['blocks'] and 0 <= plan['lane'] < 4, 'block or lane')
    case, = [c for c in plan['cases'] if c['depth_percent'] == depth]
    key = 690000 + 100 * plan['block'] + 10 * plan['lane'] + (5, 50, 95).index(depth)
    require(case['key'] == f'K{key}', 'wrong retrieval key')
    n = plan['context'] - 512
    require(case['prompt_tokens'] == n and case['lcp'] == n - 128, 'retrieval geometry')

    def checked(ref):
        require(Path(ref['file']).name == ref['file'], 'invalid fixture name')
        data = (root / ref['file']).read_bytes()
        require(len(data) == ref['bytes'] and sha(data) == ref['sha256'], ref['file'])
        return data

    ledgers = []
    bodies = {}
    for role in ('prime', 'query'):
        body = json.loads(checked(case[role]['request']))
        require(body['max_tokens'] == 512 and body['temperature'] == 0
                and body['chat_template_kwargs'] == {'enable_thinking': False}, 'request mode')
        user, = body['messages']
        content = ''.join(part['text'] for part in user['content'])
        needle = f"The only amber key is {case['key']}.\n"
        require(user['role'] == 'user' and content.count(needle) == content.count('The only amber key is ') == 1
                and content.endswith('Return only the amber key.'), 'retrieval request')
        bodies[role] = body
        ids = array.array('I', checked(case[role]['token_ids_le']))
        require(ids.itemsize == 4 and len(ids) == n, 'short token ledger')
        if sys.byteorder != 'little':
            ids.byteswap()
        ledgers.append(ids)
    left, right = ledgers
    changes = (i for i, (a, b) in enumerate(zip(left, right)) if a != b)
    require(next(changes, None) == case['lcp'] and next(changes, None) is None, 'not an exact suffix fork')
    return plan, case, bodies, right, matrix['prefix_slack_tokens']


def key_edit(primary, alternate):
    plan, case, bodies, ids, _ = primary
    other, edit, turns, changed, _ = alternate
    require(plan['lane'] == other['lane'] and plan['block'] != other['block']
            and plan['context'] == other['context'] and case['depth_percent'] == edit['depth_percent'],
            'key edit must change only the block')
    before = json.dumps(bodies['query'], sort_keys=True)
    after = json.dumps(turns['query'], sort_keys=True)
    require(before.count(case['key']) == 1 and before.replace(case['key'], edit['key']) == after,
            'edits outside the key')
    changes = (i for i, (a, b) in enumerate(zip(ids, changed, strict=True)) if a != b)
    lcp = next(changes, None)
    require(lcp is not None and next(changes, None) is None, 'expected one changed key ID')
    return lcp


def validate(label, text, usage, expected, length, limit, lcp, slack):
    cached = usage['prompt_tokens_details']['cached_tokens']
    answer_ok = text.strip() == expected
    require(usage['prompt_tokens'] == length, (label, text, usage))
    tokens = usage['completion_tokens']
    require(0 < tokens <= limit and usage['total_tokens'] == length + tokens, usage)
    require(usage['completion_tokens_details']['reasoning_tokens'] == 0, 'unexpected reasoning')
    require(type(cached) is int and 0 <= cached <= min(lcp, length - 1), (label, lcp, usage))
    return answer_ok, lcp - cached <= slack


def request_bytes(model, session, body, stream):
    request = dict(body, model=model, user=session, stream=stream)
    if stream:
        request['stream_options'] = {'include_usage': True}
    return json.dumps(request, separators=(',', ':'), allow_nan=False).encode()


def send(args, label, session, body, stream, expected, length, lcp, slack, record, gate):
    data = request_bytes(args.model, session, body, stream)
    record('request', label=label, wire=wire(data), sha256=sha(data), lcp=lcp)
    conn = http.client.HTTPConnection('127.0.0.1', args.port, timeout=7200)
    try:
        if gate:
            gate.wait(timeout=7200)
        start = clock_ns()
        conn.request('POST', '/v1/chat/completions', data, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        record('headers', label=label, status=response.status, headers=response.getheaders(), start_ns=start)
        if response.status != 200:
            record('wire', label=label, data=wire(response.read()), ns=clock_ns())
            raise ValueError((label, response.status))
        key, text, usage, times, end = receive(response, stream, label, args.model, record)
        cached = usage['prompt_tokens_details']['cached_tokens']
        if not stream:
            require(response.getheader('x-hf2q-cached-tokens') == str(cached), 'unary header disagrees')
    finally:
        conn.close()
    answer_ok, reused = validate(label, text, usage, expected, length, body['max_tokens'], lcp, slack)
    record('observed', label=label, expected=expected, text=text, answer_ok=answer_ok,
           cached=cached, lcp=lcp, slack=lcp - cached)
    stage = 'answer_miss' if not answer_ok else 'validated' if reused else 'reuse_miss'
    record(stage, label=label, id=key, text=text, usage=usage, answer_ok=answer_ok, reuse_ok=reused,
           cached=cached, new=length - cached, slack=lcp - cached, start_ns=start, event_ns=times, end_ns=end,
           semantic_timing_v3=semantic_timing_v3(start, times, end, stream, True) if answer_ok else None)
    return answer_ok, reused


def run(args, primary, record=emit, gate=None):
    plan, case, _, _, slack = primary
    n, fork = case['prompt_tokens'], case['lcp']
    require(bool(args.alternate) == (args.phase == 'key'), 'only key requires --alternate DIR SHA256')
    if args.alternate:
        root, digest = args.alternate
        alternate = load(Path(root), digest, args.depth)
        fork = key_edit(primary, alternate)
    record('plan', sha256=args.sha256, phase=args.phase, context=plan['context'], depth=args.depth,
           lane=plan['lane'], block=plan['block'], key=case['key'], qualified=False,
           alternate_sha256=args.alternate and args.alternate[1], fork=fork, max_slack=slack)
    wrong, misses = [], []
    # Never call a unary completion a TTFT measurement. Alternate transports
    # across each branch and independently check a second user with equal IDs.
    def ask(label, role, stream, lcp, session=args.session, source=primary):
        _, target, turns, _, _ = source
        answer_ok, reused = send(args, label, session, turns[role], stream, target['key'], n, lcp, slack, record, gate)
        if not answer_ok:
            wrong.append(label)
        if not reused:
            misses.append(label)

    if args.phase == 'cold':
        ask('cold', 'query', True, 0)
        ask('repeat', 'query', False, n)
    elif args.phase == 'key':
        ask('original', 'query', False, 0)
        ask('changed', 'query', True, fork, source=alternate)
        ask('changed_repeat', 'query', False, n, source=alternate)
        ask('reverted', 'query', True, fork)
        ask('reverted_repeat', 'query', False, n)
    elif args.phase == 'restore':
        ask('restore', 'query', True, fork)
        ask('repeat', 'query', False, n)
    else:
        ask('prime', 'prime', False, 0)
        if args.phase == 'branch':
            ask('append', 'query', True, fork)
            ask('ancestor', 'prime', False, fork)
            ask('rebranch', 'query', True, fork)
            ask('repeat', 'query', False, n)
            ask('isolation', 'query', True, 0, args.session + ':other')
    if wrong or misses:
        record('failed', phase=args.phase, answers=wrong, reuse=misses, qualified=False)
        return False
    record('complete', phase=args.phase, qualified=False)
    return True


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('sha256')
    p.add_argument('phase', choices=('cold', 'branch', 'key', 'prime', 'restore'))
    p.add_argument('--alternate', nargs=2, metavar=('DIR', 'SHA256'))
    p.add_argument('--depth', type=int, choices=(5, 50, 95), required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--session', required=True)
    p.add_argument('--port', type=int, required=True)
    args = p.parse_args()
    if not run(args, load(args.root, args.sha256, args.depth)):
        sys.exit(1)

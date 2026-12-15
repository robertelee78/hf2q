#!/usr/bin/env python3
"""Run one frozen G4 retrieval case against a real loopback server. Emits JSONL.

Use a fresh --session per independent trial. For a restart run `prime`, close
that process, then run `restore` with the same session and persisted directory.
The launch owner must retain the independent process, profile and admission
receipts; observing a cache hit alone cannot prove a disk restart.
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
    matrix = json.loads(policy)['matrix']
    require(plan['context'] in matrix['contexts'], 'unknown addressed context')
    case, = [c for c in plan['cases'] if c['depth_percent'] == depth]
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
        bodies[role] = body
        ids = array.array('I', checked(case[role]['token_ids_le']))
        require(ids.itemsize == 4 and len(ids) == n, 'short token ledger')
        if sys.byteorder != 'little':
            ids.byteswap()
        ledgers.append(ids)
    left, right = ledgers
    changes = (i for i, (a, b) in enumerate(zip(left, right)) if a != b)
    require(next(changes, None) == case['lcp'] and next(changes, None) is None, 'not an exact suffix fork')
    return plan, case, bodies, matrix['prefix_slack_tokens']


def send(args, label, session, body, stream, expected, length, lcp, slack):
    request = dict(body, model=args.model, user=session, stream=stream)
    if stream:
        request['stream_options'] = {'include_usage': True}
    data = json.dumps(request, separators=(',', ':'), allow_nan=False).encode()
    emit('request', label=label, wire=wire(data), sha256=sha(data), lcp=lcp)
    conn = http.client.HTTPConnection('127.0.0.1', args.port, timeout=7200)
    try:
        start = clock_ns()
        conn.request('POST', '/v1/chat/completions', data, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        emit('headers', label=label, status=response.status, headers=response.getheaders(), start_ns=start)
        if response.status != 200:
            emit('wire', label=label, data=wire(response.read()), ns=clock_ns())
            raise ValueError((label, response.status))
        key, text, usage, times, end = receive(response, stream, label, args.model)
        cached = usage['prompt_tokens_details']['cached_tokens']
        if not stream:
            require(response.getheader('x-hf2q-cached-tokens') == str(cached), 'unary header disagrees')
    finally:
        conn.close()
    require(text.strip() == expected and usage['prompt_tokens'] == length, (label, text, usage))
    tokens = usage['completion_tokens']
    require(0 < tokens <= body['max_tokens'] and usage['total_tokens'] == length + tokens, usage)
    require(usage['completion_tokens_details']['reasoning_tokens'] == 0, 'unexpected reasoning')
    require(max(0, lcp - slack) <= cached <= min(lcp, length - 1), (label, lcp, usage))
    emit('validated', label=label, id=key, text=text, usage=usage, cached=cached, new=length - cached,
         slack=lcp - cached, start_ns=start, event_ns=times, end_ns=end,
         semantic_timing_v3=semantic_timing_v3(start, times, end, stream, True))


def run(args):
    plan, case, bodies, slack = load(args.root, args.sha256, args.depth)
    n, fork = case['prompt_tokens'], case['lcp']
    emit('plan', sha256=args.sha256, phase=args.phase, context=plan['context'], depth=args.depth,
         lane=plan['lane'], block=plan['block'], key=case['key'], qualified=False)
    # Never call a unary completion a TTFT measurement. Alternate transports
    # across each branch and independently check a second user with equal IDs.
    def ask(label, role, stream, lcp, session=args.session):
        send(args, label, session, bodies[role], stream, case['key'], n, lcp, slack)

    if args.phase == 'cold':
        ask('cold', 'query', True, 0)
        ask('repeat', 'query', False, n)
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
    emit('complete', phase=args.phase, qualified=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('sha256')
    p.add_argument('phase', choices=('cold', 'branch', 'prime', 'restore'))
    p.add_argument('--depth', type=int, choices=(5, 50, 95), required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--session', required=True)
    p.add_argument('--port', type=int, required=True)
    run(p.parse_args())

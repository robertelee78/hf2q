#!/usr/bin/env python3
"""Pair authentic ADR-070 API/omp receipts with cold requests, or exercise K1.

Use inkling-control with --trace, --archive, --archive-key-file and --archive-bytes. Redirect stdout
into a new JSONL file. Run once without --previous, reload, then point
--previous at that file. For independent cold comparison of protocol client
runs pass --previous client.jsonl --previous-trace its-ids.jsonl. No inference
from generated answer text alone: compare exact native IDs and stop decisions.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import uuid

from adr070_protocol import CHAT, MODEL, RUNTIME, Recorder, check, user


def traces(path):
    result = {}
    with path.open() as source:
        for r in map(json.loads, source):
            result.setdefault(r['id'], []).append(r)
    return result


def signature(pair):
    prompt, output = pair
    check(prompt['stage'] == 'prompt' and output['stage'] in ('stop', 'tool_calls', 'length'), pair[0]['id'])
    return prompt['ids'], output['ids'], output['stage'], output['terminal']


def observed(api, source=None):
    key = next(reversed(api.receipts))
    rows = traces(api.args.trace)[key]
    prompt, output = rows
    receipt = prompt['recovery']
    n = prompt['cached']
    check(receipt == output['recovery'] and receipt['prompt'] == len(prompt['ids']) and
          receipt['cached'] == n and 0 <= n < receipt['prompt'], receipt)
    check((n == 0) == (receipt['source'] == 'cold'), receipt)
    api.log('restore', id=key, receipt=receipt)
    if source:
        check(receipt['source'] == source, (source, receipt))
    return key, signature(rows)


def compare_client(api, rows):
    check(rows[-1]['stage'] == 'complete', 'previous client did not complete')
    sent, replies = {}, {}
    for r in rows:
        if r['stage'] == 'request' and r['path'] == CHAT and r['expected'] == 200:
            sent[r['request']] = r
        if r['stage'] == 'decoded' and 'id' in r:
            replies[r['request']] = r
    check(len(sent) >= 2 and sent.keys() == replies.keys(), 'missing paired conversation')
    previous = traces(api.args.previous_trace)
    hits = 0
    for request, original in sent.items():
        result = replies[request]
        ids = previous[result['id']]
        n = ids[0]['cached']
        check(n == ids[1]['cached'] and ids[0]['recovery']['cached'] == n, 'inconsistent previous hit')
        body = base64.b64decode(original['wire'], validate=True)
        check(hashlib.sha256(body).hexdigest() == original['sha256'], 'changed client input')
        answer, finish, usage, settings = api.exchange(CHAT, body)
        key, actual = observed(api, 'cold')
        equal = actual == signature(ids) and answer == result['answer'] and finish == result['finish'] and settings == result['settings']
        api.log('client_pair', previous=result['id'], id=key, cached=n, equal=equal, sha256=original['sha256'])
        check(equal, (key, result['id']))
        hits += int(n > 0)
    check(hits, 'no actual returning client hit')


def exercise(api, previous, runtime):
    check(runtime['capabilities']['kv_persist'], 'activate persistence for the reload proof')
    root = [user('What is 2 + 2? Answer with only the digit.')]
    options = dict(reasoning_effort='none', temperature=0, max_tokens=24)

    def send(messages, session, expected, source, stream=True):
        answer, finish, _, _ = api.ask(messages, session=session, stream=stream, **options)
        key, sig = observed(api, source)
        check(finish == 'stop' and answer['content'].strip() == expected, answer)
        return answer, key, sig

    if not previous:
        session = uuid.uuid4().hex
        answer, key, initial = send(root, session, '4', 'cold')
        more = root + [answer, user('Repeat the same digit and nothing else.')]
        second, live, sig = send(more, session, '4', None, False)
        # Empty or omitted thinking frames may disappear on re-render.
        # Derive the only valid hit from the IDs actually consumed by stop.
        prior = initial[0] + initial[1]
        lcp = next((i for i, (a, b) in enumerate(zip(prior, sig[0])) if a != b),
                   min(len(prior), len(sig[0])))
        expected = ('live', len(prior)) if lcp == len(prior) else ('ancestor', len(initial[0]))
        receipt = traces(api.args.trace)[live][0]['recovery']
        check(receipt['live_lcp'] == lcp and (receipt['source'], receipt['cached']) == expected
              and lcp - 1 <= receipt['cached'] <= lcp, (receipt, expected, lcp))
        api.log('seed', session=session, activation=api.activation, model=runtime['artifact'],
                binary=runtime['binary_sha256'], arithmetic=runtime['arithmetic'], context=runtime['context_length'],
                messages=more, first=key, live=live, continued=second, signature=sig)
        return
    check(previous[-1]['stage'] == 'complete', 'incomplete seed')
    seed, = [r for r in previous if r['stage']=='seed']
    check(seed['activation'] != api.activation and seed['model'] == runtime['artifact'] and
          seed['arithmetic'] == runtime['arithmetic'] and seed['binary'] == runtime['binary_sha256'] and
          seed['context'] == runtime['context_length'], 'not a matched reload')
    # Full replay of an identical prompt must still produce a head, not
    # substitute the previous sampled token. Cross-session replay must miss.
    more = seed['messages']
    answer, loaded, resumed = send(more, seed['session'], '4', 'disk')
    check(answer == seed['continued'] and list(resumed) == seed['signature'], loaded)
    # Exercise the persisted common root before inserting another session;
    # a four-file archive can legitimately evict it after enough writes.
    fork = more[:2] + [user('Add one to that number and reply with the digit only.')]
    _, first, restored = send(fork, seed['session'], '5', 'disk')
    _, returning, main = send(more, seed['session'], '4', 'disk')
    check(main == resumed and traces(api.args.trace)[returning][0]['cached'] == len(main[0])-1,
          'main lost its prompt across fork')
    api.log('return_pair', before=loaded, after=returning, equal=True)
    answer, other, cold = send(more, uuid.uuid4().hex, '4', 'cold', False)
    check(cold == resumed, 'cold/disk mismatch')
    api.log('disk_pair', restored=loaded, cold=other, equal=True)
    _, second, direct = send(fork, None, '5', 'cold')
    check(direct == restored, 'cold/fork mismatch')
    api.log('fork_pair', restored=first, cold=second, equal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--trace', required=True, type=Path)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--previous-trace', type=Path)
    parser.add_argument('--timeout', type=float, default=7200)
    parser.set_defaults(mode='recovery')
    args = parser.parse_args()
    api = Recorder(args)
    runtime = api.exchange(RUNTIME)
    api.activation = runtime['activation']
    check(runtime['model'] == MODEL and runtime['ready'] and not runtime['qualified'], runtime)
    prior = []
    if args.previous:
        with args.previous.open() as f:
            prior = list(map(json.loads, f))
        check(prior, 'empty previous receipts')
    if args.previous_trace:
        check(prior, '--previous required for client comparison')
        compare_client(api, prior)
    else:
        exercise(api, prior, runtime)
    api.verify_trace(args.trace)
    api.log('complete', completions=len(api.answers), qualified=False)


if __name__ == '__main__':
    main()

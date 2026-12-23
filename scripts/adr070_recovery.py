#!/usr/bin/env python3
"""Pair authentic ADR-070 API/omp receipts with cold requests, or exercise K1.

Use inkling-control with --trace, --archive, --archive-key-file and --archive-bytes. Redirect stdout
into a new JSONL file. Run once without --previous, reload, then point
--previous at that file. Add --image to both for the archived OCR repeat,
changed-image fork and cross-session isolation. For independent cold comparison of protocol client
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

EMPTY_THOUGHT = [200001, 200008, 200010]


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
        answer, finish, usage, settings = api.exchange(CHAT, body, session=uuid.uuid4().hex)
        key, actual = observed(api, 'cold')
        equal = actual == signature(ids) and answer == result['answer'] and finish == result['finish'] and settings == result['settings']
        api.log('client_pair', previous=result['id'], id=key, cached=n, equal=equal, sha256=original['sha256'])
        check(equal, (key, result['id']))
        hits += int(n > 0)
    check(hits, 'no actual returning client hit')


def image_replay(api, previous, runtime):
    from adr070_images import OCR, PATCH, panel, visual

    check(runtime['capabilities']['kv_persist'] and runtime['capabilities']['image'], runtime)
    original, changed = (panel(0, i) for i in range(2))
    binding = {k: runtime[k] for k in ('artifact', 'arithmetic', 'binary_sha256', 'context_length', 'slots')}
    binding['cards'] = [c['sha256'] for c in (original, changed)]

    def send(card, session, source=None, stream=False):
        answer, finish, _, _ = api.ask([visual(OCR, card)], session=session, stream=stream,
                                       reasoning_effort='none', temperature=0, max_tokens=512)
        key, sig = observed(api, source)
        check(finish == 'stop' and answer['content'].strip() == card['digits'], answer)
        return key, sig, traces(api.args.trace)[key][0]['cached']

    if not previous:
        session = uuid.uuid4().hex
        key, sig, _ = send(original, session, 'cold')
        check(sig[1][:3] == EMPTY_THOUGHT, 'missing empty thought witness')
        api.log('image_seed', session=session, activation=api.activation, binding=binding, id=key, signature=sig)
        return

    check(previous[-1]['stage'] == 'complete', 'incomplete image seed')
    seed, = [r for r in previous if r['stage'] == 'image_seed']
    check(seed['activation'] != api.activation and seed['binding'] == binding, 'unmatched image reload')
    session = seed['session']
    key, resumed, cached = send(original, session, 'disk', stream=True)
    check(list(resumed) == seed['signature'] and cached == len(resumed[0]) - 1, (key, cached))
    fork, replaced, reused = send(changed, session, stream=True)
    check(replaced[0] == resumed[0] and replaced[1] != resumed[1] and
          0 < reused <= resumed[0].index(PATCH), (fork, reused))
    other, cold, _ = send(original, uuid.uuid4().hex, 'cold')
    direct, fresh, _ = send(changed, uuid.uuid4().hex, 'cold')
    check(resumed == cold and replaced == fresh, 'image replay or fork differs from cold')
    api.log('image_pair', restored=key, cached=cached, fork=fork, fork_cached=reused,
            cold=other, cold_fork=direct, equal=True)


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
        # Empty thoughts are rolled back to the canonical ASSISTANT cue.
        # Otherwise all recorded IDs were consumed; the unconsumed terminal
        # decision is a separate field, not the last recorded generated ID.
        check(initial[1], 'missing consumed generation')
        consumed = initial[1][:1] if initial[1][:3] == EMPTY_THOUGHT else initial[1]
        prior = initial[0] + consumed
        lcp = next((i for i, (a, b) in enumerate(zip(prior, sig[0])) if a != b),
                   min(len(prior), len(sig[0])))
        if lcp == len(prior):
            expected = ('live', len(prior))
        elif lcp + 1 == len(prior):
            expected = ('predecessor', lcp)
        else:
            expected = ('ancestor', len(initial[0]))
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
    # a bounded archive can legitimately evict it after enough writes.
    fork = more[:2] + [user('Add one to that number and reply with the digit only.')]
    _, first, restored = send(fork, seed['session'], '5', 'disk')
    _, returning, main = send(more, seed['session'], '4', 'disk')
    check(main == resumed and traces(api.args.trace)[returning][0]['cached'] == len(main[0])-1,
          'main lost its prompt across fork')
    api.log('return_pair', before=loaded, after=returning, equal=True)
    answer, other, cold = send(more, uuid.uuid4().hex, '4', 'cold', False)
    check(cold == resumed, 'cold/disk mismatch')
    api.log('disk_pair', restored=loaded, cold=other, equal=True)
    _, second, direct = send(fork, uuid.uuid4().hex, '5', 'cold')
    check(direct == restored, 'cold/fork mismatch')
    api.log('fork_pair', restored=first, cold=second, equal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--trace', required=True, type=Path)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--previous-trace', type=Path)
    parser.add_argument('--image', action='store_true')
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
    if args.image:
        check(not args.previous_trace, '--image cannot compare unrelated client traces')
        image_replay(api, prior, runtime)
    elif args.previous_trace:
        check(prior, '--previous required for client comparison')
        compare_client(api, prior)
    else:
        exercise(api, prior, runtime)
    api.verify_trace(args.trace)
    api.log('complete', completions=len(api.answers), qualified=False)


if __name__ == '__main__':
    main()

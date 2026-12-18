#!/usr/bin/env python3
"""Exercise a dedicated inkling-control --slots 4 server, retaining request wire, semantic
service and schedule witnesses. Not an A/A comparison or speed verdict.

Pass the same --trace and --schedule as the server; redirect stdout
into a fresh .jsonl. Both paths must belong to this activation and start empty.
For --isolation use --slots 1 --context 8192 --request-timeout-seconds 5 without a disk archive.
"""
import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import socket
import threading
import time
import uuid

from adr070_protocol import CHAT, MODEL, RUNTIME, Recorder, check, user


class Service(Recorder):
    def __init__(self, args):
        super().__init__(args)
        self.client = threading.local()
        self.events = defaultdict(list)
        self.ids = {}
        self.start = {}

    def log(self, stage, **row):
        label = getattr(self.client, 'label', None)
        super().log(stage, label=label, **row)
        if label is None:
            return
        if stage == 'request':
            self.start[label] = row['start_ns']
        elif stage == 'decoded':
            self.ids[label] = row['id']
        elif stage == 'raw':
            wire = base64.b64decode(row['wire'])
            if wire.startswith(b'data:') and wire[5:].strip() != b'[DONE]':
                delta = json.loads(wire[5:])['choices'][0]['delta']
                if any(delta.get(k) for k in ('content', 'reasoning_content', 'tool_calls')):
                    self.events[label].append(row['elapsed_ns'])

    def send(self, label, messages, expected, session=None, warm=False):
        self.client.label = label
        answer, finish, usage, _ = self.ask(messages, session=session, stream=True,
            reasoning_effort='none', temperature=0, max_tokens=40)
        cached = usage['prompt_tokens_details']['cached_tokens']
        points = self.events[label]
        check(points and (cached > 0 if warm else cached == 0), (label, points, usage))
        self.log('semantic', id=self.ids[label], first_ns=points[0],
                 gaps_ns=[b-a for a, b in zip(points, points[1:])], cached=cached)
        check(finish == 'stop' and answer['content'].strip() == expected, answer)
        return answer


def schedule_rows(events):
    """Tail complete records: the client can see Done before the owner logs it."""
    deadline = time.monotonic() + 30
    partial = ''
    while time.monotonic() < deadline:
        partial += events.readline()
        if not partial.endswith('\n'):
            time.sleep(.002)
            continue
        yield json.loads(partial)
        partial = ''
    raise TimeoutError('missing scheduler transition')


def cancel(api, messages=None, session=None, phase="prefill"):
    # No timing guess: disconnect while a native slice is still pending.
    payload = json.dumps(dict(model=MODEL, messages=messages or [user(' red' * 500)], stream=True,
                              reasoning_effort='none', temperature=0, max_tokens=20)).encode()
    with api.args.schedule.open() as events:
        events.seek(0, 2)
        conn = http.client.HTTPConnection('127.0.0.1', api.args.port, timeout=api.args.timeout)
        try:
            headers = {'Content-Type': 'application/json'}
            if session:
                headers['x-hf2q-session-id'] = session
            conn.request('POST', CHAT, payload, headers)
            rows = schedule_rows(events)
            key = None
            for row in rows:
                if key is None and row['phase'] == phase and row['pending'] and row['stages']:
                    key = row['id']
                    api.log('disconnect', id=key, wire=base64.b64encode(payload).decode(), slice=row)
                    conn.sock.shutdown(socket.SHUT_RDWR)
                    conn.close()
                elif row['id'] == key and row['cancelled']:
                    check(row['finished'], row)
                    api.log('cancelled', slice=row)
                    return key
        finally:
            conn.close()


def joint_widths(turns):
    """Count actual body stages and heads, not concurrent requests.

    Members are logged consecutively in packed row order. A submission can
    join attention and experts. An expired slice may have packed no work.
    """
    submissions = {name: defaultdict(int) for name in ('attention','experts','head_rows')}
    for rows in turns.values():
        i = 0
        while i < len(rows):
            event = rows[i]['joint']
            if event is None:
                i += 1
                continue
            width, _ = event
            n = width['rows']
            check(2 <= n <= 4, event)
            group = rows[i:i+n]
            check(len({r['slot'] for r in group}) == n, group)
            stages = width['attention'] + width['experts'] + int(width['head_rows'] != 0)
            check(width['attention'] in (0, 1) and width['experts'] in (0, 1), group)
            check(width['head_rows'] in (0, n) and (not width['head_rows'] or stages == 1), group)
            for j, r in enumerate(group):
                check(r['joint'] == [width,j] and r['phase']=='decode' and r['stages']==stages, r)
                check(stages <= r['cap'] <= 2, r)
                check(r['after'] - r['before'] == int(width['head_rows'] == n), r)
            for name, counts in submissions.items():
                if width[name]:
                    counts[n] += 1
            i += n
    return submissions


def report(api):
    turns, lanes = defaultdict(list), defaultdict(list)
    outstanding = set(api.ids.values())
    with api.args.schedule.open() as source:
        for row in schedule_rows(source):
            turns[row['round']].append(row)
            lanes[row['id']].append(row)
            if row['finished']:
                outstanding.discard(row['id'])
                if not outstanding:
                    break
    mixed = 0
    decoders = set()
    widths = defaultdict(int)
    for rows in turns.values():
        phases = [r['phase'] for r in rows]
        check(phases == sorted(phases), rows)  # decode before prefill
        check(all(0 <= r['stages'] <= r['cap'] and r['before'] <= r['after'] for r in rows), rows)
        check(sum(r['stages'] for r in rows) <= 24, rows)
        # A missed deadline can defer prefill to a round with no decode
        # records. The streams are still active at the start of that round.
        if decoders or 'decode' in phases:
            check(all(r['cap'] <= 2 for r in rows if r['phase'] == 'prefill'), rows)
        mixed += int(len(set(phases)) == 2)
        for r in rows:
            if r['finished']:
                decoders.discard(r['id'])
            elif r['generated']:
                decoders.add(r['id'])
        widths[len({r['slot'] for r in rows if r['stages']})] += 1
    api.log('rounds', count=len(turns), mixed=mixed, widths=widths, joint=joint_widths(turns))
    check(mixed and widths[4], 'no actual Mixed or four-lane service')
    with api.args.trace.open() as f:
        traces = defaultdict(list)
        for r in map(json.loads, f):
            traces[r['id']].append(r)
    by_name = {}
    for label, key in api.ids.items():
        rows = lanes[key]
        prompt, output = traces[key]
        by_name[label] = (prompt['ids'], output['ids'], output['terminal'])
        check(rows[-1]['finished'] and not any(r['cancelled'] for r in rows), key)
        check(len({(r['slot'], r['generation']) for r in rows}) == 1, key)
        check(rows[0]['before'] == prompt['cached'], key)
        cursor = prompt['cached']
        stages = 0
        for r in rows:
            remaining = len(prompt['ids']) - cursor
            check(r['before'] == cursor and r['phase'] == ('prefill' if remaining > 0 else 'decode'), r)
            stages += r['stages']
            if r['after'] != cursor:
                block, offset = divmod(cursor, 1024)
                limit = min(128, 1024 // (block + 1))
                cursor += min(remaining, limit, 1024 - offset) if remaining > 0 else 1
                check(cursor == r['after'], r)
                check(stages == (96 if cursor < len(prompt['ids']) else 97), r)
                stages = 0
        check(not stages and cursor == len(prompt['ids']) + len(output['ids']), key)
        api.log('service', name=label, id=key, slot=rows[0]['slot'], generation=rows[0]['generation'],
                slices=len(rows), committed=cursor, max_slice_ns=max(r['elapsed_ns'] for r in rows),
                max_service_gap_ns=max((b['job_ns']-a['job_ns'] for a,b in zip(rows,rows[1:])), default=0))
    for case in ('cold', 'warm'):
        long = lanes[api.ids[case]]
        prefill = [r for r in long if r['phase'] == 'prefill' and r['stages']]
        for i in range(3):
            label = f'{case}.{i}'
            short = lanes[api.ids[label]]
            check(by_name[label] == by_name['alone'], (label, 'short stream drift'))
            check(prefill[0]['round'] <= short[-1]['round'] < prefill[-1]['round'], label)
            check(api.start[label]+api.events[label][0] < api.start[case]+api.events[case][0], label)
    check(by_name['warm'] == by_name['cold_equivalent'], 'cached continuation drift')
    check(by_name['after_cancel'] == by_name['alone'], 'reassigned lane drift')


def isolation(api, cfg):
    """One real slot: two cancellation cuts, a timeout and three generations of reuse."""
    check(cfg['slots'] == 1 and cfg['request_timeout_seconds'] == 5 and
          cfg['context_length'] >= 8192 and not cfg['capabilities']['kv_persist'], cfg)
    check(not cfg['outstanding_requests'], cfg)
    short = [user('Return exactly CEDAR')]
    response = api.send('alone', short, 'CEDAR')
    history = [*short, response, user(' red' * 500 + '\nReturn exactly BLUE')]
    api.send('control', history, 'BLUE')
    session = uuid.uuid4().hex
    api.send('seed', short, 'CEDAR', session)
    cuts = []
    for phase in ('prefill', 'decode'):
        api.client.label = None
        cuts.append(cancel(api, history, session, phase))
        api.send('retry_' + phase, history, 'BLUE', session, warm=True)

    # Test a distinct unary consumer and session. This exceeds five seconds
    # on the qualification host, but fits the admitted 8192-token window.
    api.client.label = None
    payload = json.dumps(dict(model=MODEL, messages=[user(' red' * 7000)],
                              temperature=0, max_tokens=16)).encode()
    with api.args.schedule.open() as events:
        events.seek(0, 2)
        conn = http.client.HTTPConnection('127.0.0.1', api.args.port, timeout=api.args.timeout)
        try:
            conn.request('POST', CHAT, payload, {'Content-Type': 'application/json',
                                                 'x-hf2q-session-id': uuid.uuid4().hex})
            response = conn.getresponse()
            body = json.loads(response.read())
            check(response.status == 500 and body['error']['code'] == 'generation_error' and
                  'timed out' in body['error']['message'], body)
            row = next(r for r in schedule_rows(events) if r['finished'])
            check(row['cancelled'] and row['job_ns'] >= 5_000_000_000, row)
            cuts.append(row['id'])
            api.log('timeout', wire=base64.b64encode(payload).decode(), body=body, slice=row)
        finally:
            conn.close()
    api.send('reassigned', short, 'CEDAR', uuid.uuid4().hex)
    api.client.label = None
    api.verify_trace(api.args.trace)
    traces, lanes = defaultdict(list), defaultdict(list)
    with api.args.trace.open() as f:
        for row in map(json.loads, f):
            traces[row['id']].append(row)
    with api.args.schedule.open() as f:
        for row in schedule_rows(f):
            lanes[row['id']].append(row)
            if row['id'] == api.ids['reassigned'] and row['finished']:
                break
    check(set(lanes) == set(traces) == set(cuts) | set(api.ids.values()), 'unknown request')
    owners = set()
    for key, rows in lanes.items():
        owner = rows[0]['generation']
        check(owner not in owners and all(r['slot'] == 0 and r['generation'] == owner for r in rows), rows[-1])
        owners.add(owner)
        check(rows[-1]['finished'] and sum(r['finished'] for r in rows) == 1, rows[-1])
        check(rows[-1]['cancelled'] == (key in cuts), rows[-1])
        if key in cuts:
            check([r['stage'] for r in traces[key]] == ['prompt'], key)
    def decisions(name):
        prompt, terminal = traces[api.ids[name]]
        return prompt['ids'], terminal['ids'], terminal['terminal']
    for phase, key in zip(('prefill', 'decode'), cuts):
        check(traces[key][0]['ids'] == decisions('control')[0], key)
        check(decisions('retry_' + phase) == decisions('control'), phase)
    check(decisions('alone') == decisions('seed') == decisions('reassigned'), 'reassigned drift')
    final = api.exchange(RUNTIME)
    check(final['activation'] == cfg['activation'] and final['ready'] and not final['outstanding_requests'], final)
    api.log('complete', cancelled=cuts, owners=sorted(owners), qualified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolation', action='store_true', help='check single-slot cancel, timeout and retry')
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--schedule', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--timeout', type=float, default=900)
    parser.set_defaults(mode='schedule')
    api = Service(parser.parse_args())
    cfg = api.exchange(RUNTIME)
    api.activation = cfg['activation']
    check(cfg['scheduler']=='cooperative-control' and not cfg['qualified'], cfg)
    check(not api.args.trace.stat().st_size and not api.args.schedule.stat().st_size, 'fresh trace required')
    if api.args.isolation:
        return isolation(api, cfg)
    check(cfg['slots'] == 4, cfg)
    short = [user('Return exactly CEDAR')]
    api.send('alone', short, 'CEDAR')
    api.client.label = None
    session = uuid.uuid4().hex
    history = []
    with ThreadPoolExecutor(4) as pool:
        for case in ('cold', 'warm'):
            # Multiple full tiles and a ragged suffix keep the long lane
            # in prefill until the three complete short streams finish.
            history.append(user(' red' * 3072 + '\nReturn exactly BLUE'))
            # Submit shorts only once the long suffix is actually in flight.
            with api.args.schedule.open() as events:
                events.seek(0, 2)
                long = pool.submit(api.send, case, history, 'BLUE', session, case == 'warm')
                first = next(r for r in schedule_rows(events)
                             if r['phase'] == 'prefill' and r['pending'] and r['stages'])
                api.log('inflight', name=case, slice=first)
            tails = [pool.submit(api.send, f'{case}.{i}', short, 'CEDAR') for i in range(3)]
            for tail in tails:
                tail.result()
            answer = long.result()
            check(api.ids[case] == first['id'], first)
            if case == 'cold':
                history.append(answer)
    api.send('cold_equivalent', history, 'BLUE')
    api.client.label = None
    cancel(api)
    api.send('after_cancel', short, 'CEDAR')
    api.client.label = None
    api.verify_trace(api.args.trace)
    report(api)
    api.log('complete', qualified=False)


if __name__ == '__main__':
    main()

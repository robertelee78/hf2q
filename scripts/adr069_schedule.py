#!/usr/bin/env python3
"""G3 loopback witness. Use a fresh four-slot Qwen4 activation with
HF2Q_QWEN4_SCHEDULE set to --schedule. Redirect stdout to a new JSONL file.
Stores raw HTTP payloads, semantic times and physical slot receipts, not a
performance verdict. The server trace, not client overlap, establishes width.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import socket
import threading
import time
import uuid

from four_agent.f2_semantic import clock_ns, require, semantic_timing_v3, slot_semantic_summary

SENTINELS = ('CEDAR-1035', 'AMBER-2754', 'BIRCH-4812', 'CORAL-9531')
LOCK = threading.Lock()


def emit(stage, **fields):
    with LOCK:
        print(json.dumps(dict(stage=stage, **fields), allow_nan=False), flush=True)


def wire(data):
    return base64.b64encode(data).decode('ascii')


def events(file, timeout):
    end = time.monotonic() + timeout
    pending = ''
    while time.monotonic() < end:
        pending += file.readline()
        if pending.endswith('\n'):
            yield json.loads(pending)
            pending = ''
        else:
            time.sleep(.005)
    raise TimeoutError('missing worker event')


def receive(response, stream, label, model, record=emit):
    def packets():
        for data in response if stream else (response.read(),):
            now = clock_ns()
            record('wire', label=label, ns=now, data=wire(data))
            yield data, now

    return parse_reply(packets(), stream, label, model)


def parse_reply(packets, stream, label, model):
    """Decode live or recorded packets with their original client timestamps."""
    times = []
    if not stream:
        (data, end), = packets
        obj = json.loads(data)
        choice, = obj['choices']
        require(obj['model'] == model and choice['finish_reason'] == 'stop', obj)
        message = choice['message']
        require(message['role'] == 'assistant' and not message.get('reasoning_content') and not message.get('tool_calls'), message)
        return obj['id'], message['content'], obj['usage'], times, end
    ids, chunks, finishes, usages = set(), [], [], []
    done = None
    for line, now in packets:
        if line.startswith(b':') or not line.strip():
            continue
        require(done is None and line.startswith(b'data:'), (label, line))
        raw = line[5:].strip()
        if raw == b'[DONE]':
            done = now
            continue
        obj = json.loads(raw)
        require(obj['model'] == model and 'error' not in obj, obj)
        ids.add(obj['id'])
        if obj.get('usage') is not None:
            usages.append(obj['usage'])
        if not obj['choices']:
            require(obj.get('usage') is not None, obj)
            continue
        choice, = obj['choices']
        delta = choice['delta']
        require(not delta.get('reasoning_content') and not delta.get('tool_calls'), obj)
        if delta.get('content'):
            require(not finishes, obj)
            times.append(now)
            chunks.append(delta['content'])
        if choice.get('finish_reason') is not None:
            finishes.append(choice['finish_reason'])
    require(done and finishes == ['stop'] and len(ids) == len(usages) == 1, (done, finishes, ids, usages))
    return ids.pop(), ''.join(chunks), usages[0], times, done


def ask(args, label, lane, session, messages, stream, warm=False, gate=None, disconnect=False):
    body = dict(messages=messages, model=args.model, user=session, temperature=0,
                reasoning_effort='off', max_tokens=32, stream=stream)
    if stream:
        body['stream_options'] = {'include_usage': True}
    payload = json.dumps(body, separators=(',', ':')).encode()
    conn = http.client.HTTPConnection('127.0.0.1', args.port, timeout=args.timeout)
    if gate:
        gate.wait(timeout=args.timeout)
    start = clock_ns()
    emit('request', label=label, ns=start, lane=lane, wire=wire(payload))
    try:
        conn.request('POST', '/v1/chat/completions', payload, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        emit('headers', label=label, status=response.status, headers=response.getheaders())
        require(response.status == 200, (label, response.read() if response.status != 200 else None))
        if disconnect:
            for line in response:
                emit('wire', label=label, ns=clock_ns(), data=wire(line))
                if not line.startswith(b'data:'):
                    continue
                event = json.loads(line[5:])
                if event['choices'] and event['choices'][0]['delta'].get('content'):
                    conn.sock.shutdown(socket.SHUT_RDWR)
                    emit('disconnect', label=label, id=event['id'])
                    return event['id']
            raise ValueError('no semantic event for cancellation')
        key, text, usage, times, end = receive(response, stream, label, args.model)
    finally:
        conn.close()
    require(text.strip() == SENTINELS[lane], (label, text))
    cached = usage['prompt_tokens_details']['cached_tokens']
    require((0 < cached < usage['prompt_tokens']) if warm else cached == 0, (label, usage))
    require(usage['completion_tokens'] > 0 and usage['total_tokens'] == usage['completion_tokens'] + usage['prompt_tokens'], usage)
    timing = semantic_timing_v3(start, times, end, stream, True)
    result = dict(label=label, id=key, lane=lane, text=text, usage=usage, semantic_timing_v3=timing,
                  event_ns=times, start_ns=start, end_ns=end)
    emit('validated', **result)
    return result


def check_steps(entries, turns, cancelled=None):
    """Join every physical slot advance to its HTTP usage, including cached rows."""
    done, active, owners = set(), {}, {}
    widths, mixed, decode4 = {}, 0, 0
    expected = set(turns)
    if cancelled is not None:
        expected.add(cancelled)
    for entry in entries:
        if entry['event'] == 'finish':
            key = entry['id']
            require(key in active and key not in done and entry['commit'] == (key != cancelled), entry)
            done.add(key)
            del owners[active[key][0]]
            if cancelled is not None and done == expected:
                break  # Live cancellation campaign tails an open worker trace.
            continue
        require(entry['event'] == 'step', entry)
        lanes, width = entry['lanes'], entry['width']
        n = len(lanes)
        require(1 <= n <= 4 and n == len({v['slot'] for v in lanes}) == width['head_rows'], entry)
        require(width['rows'] == sum(v['count'] for v in lanes) and width['router_layers'] == 40, entry)
        phases = [v['phase'] for v in lanes]
        require(phases == sorted(phases) and set(phases) <= {'decode', 'prefill'}, entry)
        widths[n] = widths.get(n, 0) + 1
        joint = len(set(phases)) == 2
        mixed += joint
        decode4 += phases == ['decode'] * 4
        for v in lanes:
            key = v['id']
            require(key in expected and key not in done and 0 <= v['slot'] < 4, v)
            require(v['count'] > 0 and (v['phase'] != 'decode' or v['count'] == 1), v)
            if joint:
                require(v['count'] <= 4, entry)
            slot, cursor = active.get(key, (v['slot'], v['cached']))
            require((slot, cursor) == (v['slot'], v['start']), v)
            require(owners.setdefault(slot, key) == key, ('overlapping owners', v))
            if key in turns:
                usage = turns[key]
                require(v['cached'] == usage['prompt_tokens_details']['cached_tokens'], v)
                require((cursor < usage['prompt_tokens']) == (v['phase'] == 'prefill'), v)
                if v['phase'] == 'prefill':
                    require(cursor + v['count'] <= usage['prompt_tokens'], v)
            active[key] = (slot, cursor + v['count'])
    require(done == expected, ('missing commit', expected - done))
    for key, usage in turns.items():
        require(active[key][1] == usage['prompt_tokens'] + usage['completion_tokens'], key)
    return widths, mixed, decode4


def verify(args, answers, cancelled):
    turns = {a['id']: a['usage'] for a in answers.values()}
    require(len(turns) == len(answers) and cancelled not in turns, 'reused response ID')
    with args.schedule.open() as file:
        widths, mixed, decode4 = check_steps(events(file, args.timeout), turns, cancelled)
    require(mixed and decode4, (mixed, decode4))
    for lane in range(4):
        emit('semantic', lane=lane, **slot_semantic_summary([v for v in answers.values() if v['lane'] == lane]))
    emit('complete', widths=widths, mixed=mixed, decode4=decode4, responses=len(turns),
         trace_sha256=hashlib.sha256(args.schedule.read_bytes()).hexdigest(), qualified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--schedule', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=7200)
    args = parser.parse_args()
    require(not args.schedule.exists() or not args.schedule.stat().st_size, 'fresh worker trace required')
    emit('start', model=args.model, port=args.port, utc_ns=time.time_ns(), script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    session = [uuid.uuid4().hex for _ in SENTINELS]
    short = [[{'role':'user', 'content':'Reply with exactly this code and nothing else: ' + code}] for code in SENTINELS]
    answers = {}
    for i in range(4):
        label = f'solo.{i}'
        answers[label] = ask(args, label, i, uuid.uuid4().hex, short[i], False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        def wave(name, prompts, stream, warm, stagger=False):
            gate = None if stagger else threading.Barrier(4)
            futures = []
            with args.schedule.open() as log:
                log.seek(0, 2)
                for i, messages in enumerate(prompts):
                    label = f'{name}.{i}'
                    futures.append((label, pool.submit(ask, args, label, i, session[i], messages, stream, warm, gate)))
                    if stagger and i == 0:
                        step = next(x for x in events(log, args.timeout) if x['event'] == 'step')
                        require(len(step['lanes']) == 1 and step['lanes'][0]['phase'] == 'prefill', step)
            for label, future in futures:
                answers[label] = future.result()
            if stagger:
                require(all(answers[f'{name}.{i}']['event_ns'][0] < answers[f'{name}.0']['event_ns'][0] for i in range(1,4)), 'short clients waited behind long prefill')
        wave('unary', short, False, False)
        wave('sse', short, True, True)
        for case in ('unary', 'sse'):
            for i in range(4):
                a, b = answers[f'solo.{i}'], answers[f'{case}.{i}']
                require(a['text'] == b['text'] and a['usage']['total_tokens'] == b['usage']['total_tokens'], (a, b))
        history = [[] for _ in SENTINELS]
        session = [uuid.uuid4().hex for _ in SENTINELS]
        for case in ('cold', 'append'):
            for i in range(4):
                history[i].append({'role':'user', 'content': (' basalt' * 384 + '\n' if i == 0 else '') + short[i][0]['content']})
            wave(case, history, True, case == 'append', True)
            for i in range(4):
                history[i].append({'role':'assistant', 'content':answers[f'{case}.{i}']['text']})
        gate = threading.Barrier(4)
        interrupted = pool.submit(ask, args, 'drop', 0, uuid.uuid4().hex, short[0], True, False, gate, True)
        peers = [pool.submit(ask, args, f'peer.{i}', i, uuid.uuid4().hex, short[i], True, False, gate) for i in range(1,4)]
        cancelled = interrupted.result()
        for i, future in enumerate(peers, 1):
            answers[f'peer.{i}'] = future.result()
        session = [uuid.uuid4().hex for _ in SENTINELS]
        wave('recovery', short, True, False)
    verify(args, answers, cancelled)


if __name__ == '__main__':
    main()

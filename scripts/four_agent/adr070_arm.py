#!/usr/bin/env python3
"""Build a strict Q5 case for a C3 four-slot cold read_file comparison.

Save `case` stdout, pin it before A/A and pass the JSON to q5_calibration.py.
Use the same release test executable for all arms. `client` is invoked by Q5,
never executes tools, and records one warmup and one measured cohort. `replay`
recomputes the CSV from client.stdout and ids.jsonl without a server. No speed
or admission verdict: retain the Q5 receipt, stderr, schedule and all failures.
"""
import argparse
import base64
import concurrent.futures
import re
import csv
import hashlib
import json
from pathlib import Path
import sys
import threading

import q5_case
from adr070_gates import require
from adr070_profiles import CONTROL, OVERLAY, PROFILES, digest, read

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
import adr070_protocol as protocol

SOURCE = 'inkling2-source-preserved'
INDEX = 'e900f6fcbd5a5203463e1b8146be2be6f38eb6ab4765191347f15b8a29c91f21'
REVISION = 'fcd43a4241eb71e9f56f5f4d4bb125438cc613d9'
TEST = 'serve::api::inkling::native::profiles::c3_http_arm'
SETTINGS = dict(effort=0., budget=0, max_tokens=512, temperature=0., top_p=1., top_k=0,
                min_p=0., seed=None, repetition_penalty=1., frequency_penalty=0., presence_penalty=0.)
PHASES = ('warmup', 'measured')
LANES = range(4)


def inputs(index, requests):
    case = read(index, INDEX)['cases'][3]
    raw = requests.read_bytes().splitlines()[case['case']]
    require(hashlib.sha256(raw).hexdigest() == case['request_sha256'], 'wrong read_file wire bytes')
    return case, raw


def calibration(args):
    case, _ = inputs(args.index, args.requests)
    binary = str(args.binary.resolve(strict=True))
    descriptor = str(args.model.resolve(strict=True))
    source = str(args.source.resolve(strict=True))
    overlay = args.profile != SOURCE
    require(overlay == bool(args.overlay) == bool(args.imatrix_sha256), 'wrong overlay inputs')
    require(args.source.is_dir() and args.model.is_file(), 'missing source or descriptor')
    for seal in (args.identity, args.imatrix_sha256) if overlay else (args.identity,):
        require(re.fullmatch('[0-9a-f]{64}', seal), 'invalid artifact or calibration digest')
    server = ['--model', descriptor, '--source', source, '--slots', '4', '--context', '2048',
              '--port', str(args.port), '--trace', '{OUT}/ids.jsonl', '--schedule', '{OUT}/slices.jsonl',
              '--quant', args.profile, '--artifact', args.identity]
    # C2 identity covers the split bundle and is NOT the descriptor's file hash.
    artifact = dict(path=descriptor, sha256=digest(args.model))
    if overlay:
        require(args.overlay.is_file(), 'missing overlay')
        artifact = dict(path=str(args.overlay.resolve()), sha256=args.identity)
        server += ['--overlay', '{SERVED_MODEL}', '--imatrix-sha256', args.imatrix_sha256]
    checks = dict(model=protocol.MODEL, revision=REVISION, slots=4, context_length=2048,
                  artifact=args.identity, value_mode=args.profile, binary_sha256=digest(args.binary),
                  arithmetic=OVERLAY if overlay else CONTROL, scheduler='cooperative-control',
                  source_numeric=False, qualified=False, ready=True)
    url = f'http://127.0.0.1:{args.port}' + protocol.RUNTIME
    workload = dict(id='adr070-c3-read-file-cold-sse', slots=4, context_per_slot=2048,
                    index_sha256=INDEX, request_sha256=case['request_sha256'], settings=SETTINGS,
                    client_sha256=digest(HERE), protocol_sha256=digest(Path(protocol.__file__)),
                    model_sha256=digest(args.model), imatrix_sha256=args.imatrix_sha256, expected=checks)
    argv = ['{PYTHON}', '-B', str(HERE), 'client', '--port', str(args.port), '--out', '{OUT}',
            '--index', str(args.index.resolve()), '--requests', str(args.requests.resolve()),
            '--expected', json.dumps(checks, separators=(',', ':'))]
    return q5_case.validate(dict(schema=q5_case.SCHEMA, family='inkling2', workload=workload,
        binary=binary, artifact=artifact, port=str(args.port),
        serve=dict(argv=[binary, '--exact', TEST, '--ignored', '--nocapture', '--test-threads=1'],
                   env=dict(HF2Q_UNSAFE_EXPERIMENTS='1', HF2Q_INKLING_HTTP_ARGS=json.dumps(server))),
        readiness=dict(url=url, field='ready', equals=True, timeout_seconds=600, record=[url],
                       checks=[dict(url=url, field=k, equals=v) for k, v in checks.items()]),
        client=dict(argv=argv, timeout_seconds=14400, summary='{OUT}/cohort.json', success_status='Complete'),
        policy=dict(normal_pressure_only=True, swap_growth_tolerance_bytes=0, free_cached_floor_bytes=16 << 30)))


def semantic(line):
    if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
        return False
    delta = json.loads(line[5:])['choices'][0]['delta']
    return bool(delta.get('content') or delta.get('reasoning_content') or any(
        call.get('id') or call.get('function', {}).get('name') or call.get('function', {}).get('arguments')
        for call in delta.get('tool_calls', [])))


def measure(rows, native, case, activation):
    request, = [r for r in rows if r['stage'] == 'request']
    received, = [r for r in rows if r['stage'] == 'received']
    headers, = [r for r in rows if r['stage'] == 'headers']
    body = base64.b64decode(request['wire'], validate=True)
    require(request['path'] == protocol.CHAT and request['method'] == 'POST' and
            hashlib.sha256(body).hexdigest() == request['sha256'] == case['request_sha256'], 'wrong request')
    headers_map = {k.lower(): v for k, v in headers['headers']}
    require(headers['status'] == 200 and headers_map['content-type'].startswith('text/event-stream') and
            json.loads(headers_map['x-hf2q-inkling-settings']) == SETTINGS, 'wrong settings or response')
    wire = bytearray()
    times = []
    last = 0
    for row in rows:
        if row['stage'] == 'raw':
            line = base64.b64decode(row['wire'], validate=True)
            wire.extend(line)
            last_ns = row['elapsed_ns']
            require(last < last_ns <= received['elapsed_ns'], 'unordered stream')
            last = last_ns
            if semantic(line):
                times.append(last)
    require(len(wire) == received['bytes'] and hashlib.sha256(wire).hexdigest() == received['sha256'], 'wire changed')
    answer, finish, packet = protocol.decode(True, wire, lambda *a, **kw: None)
    key = packet['id']
    require(packet['system_fingerprint'] == activation and packet['model'] == protocol.MODEL and times,
            'wrong activation or empty stream')
    prompt, output = native[key]
    cut = case['prompt']
    usage = packet['usage']
    require(prompt['stage'] == 'prompt' and prompt['ids'] == case['ids'][:cut] and
            prompt['cached'] == output['cached'] == usage['prompt_tokens_details']['cached_tokens'] == 0 and
            output['stage'] == finish and usage['prompt_tokens'] == cut and
            usage['completion_tokens'] == len(output['ids']) and usage['total_tokens'] == cut + len(output['ids']) and
            usage['completion_tokens_details']['reasoning_tokens'] == 0, 'prompt, cache or usage mismatch')
    calls = answer.get('tool_calls', [])
    quality = (finish == 'tool_calls' and answer.get('role') == 'assistant' and not answer.get('content') and
               not answer.get('reasoning_content') and len(calls) == 1 and bool(calls[0]['id']) and
               calls[0]['type'] == 'function' and calls[0]['function']['name'] == 'read_file' and
               q5_case.loads(calls[0]['function']['arguments']) == {'path': 'src/main.rs'})
    gold = case['ids'][cut:]
    # An empty native THINK frame is legal at zero effort. Do not remove it
    # from the charged tokens, timing, or original raw transcript.
    ids = output['ids'] + [output['terminal']]
    exact = ids == gold or ids == [200001, 200008, 200010] + gold
    gaps = [b - a for a, b in zip(times, times[1:])]
    return dict(session=request['session'], id=key, quality=quality, exact=exact,
                start_ns=request['start_ns'], duration_ns=received['elapsed_ns'],
                prompt=cut, cached=0, generated=len(output['ids']), ttft_ns=times[0],
                sse_gaps=len(gaps), gap_max_ns=max(gaps, default=None), gaps_ns=json.dumps(gaps))


def replay(out, case, expected):
    native, groups = {}, {}
    with (out / 'ids.jsonl').open() as source:
        for row in map(json.loads, source):
            native.setdefault(row['id'], []).append(row)
    with (out / 'client.stdout').open() as source:
        for row in map(json.loads, source):
            groups.setdefault(row['request'], []).append(row)
    runtime = groups.pop(1)
    runtime_wire = b''.join(base64.b64decode(r['wire'], validate=True) for r in runtime if r['stage'] == 'raw')
    received, = [r for r in runtime if r['stage'] == 'received']
    require(hashlib.sha256(runtime_wire).hexdigest() == received['sha256'], 'runtime bytes changed')
    doc = q5_case.loads(runtime_wire)
    require(all(doc[k] == v for k, v in expected.items()), 'runtime mismatch')
    rows = [measure(group, native, case, doc['activation']) for group in groups.values()]
    want = {f'{p}-{i}' for p in PHASES for i in LANES}
    require(len(rows) == len(native) == len(want) and {r['session'] for r in rows} == want and
            {r['id'] for r in rows} == native.keys(), 'lost or repeated cohort member')
    result = {}
    for phase in PHASES:
        cohort = [r for r in rows if r['session'].startswith(phase + '-')]
        start = min(r['start_ns'] for r in cohort)
        ends = [r['start_ns'] + r['duration_ns'] for r in cohort]
        require(max(r['start_ns'] for r in cohort) < min(ends), 'serial clients')
        result[phase] = dict(start_ns=start, end_ns=max(ends), makespan_ns=max(ends)-start,
                             quality=all(r['quality'] for r in cohort), exact=all(r['exact'] for r in cohort))
    require(result['warmup']['end_ns'] < result['measured']['start_ns'], 'overlapping phases')
    return result, sorted(rows, key=lambda r: r['session'])


def client(args, body):
    args.mode, args.timeout = 'c3', 7200
    api = protocol.Recorder(args)
    doc = api.exchange(protocol.RUNTIME)
    require(all(doc[k] == v for k, v in args.expected.items()), 'different active server')
    api.activation = doc['activation']
    barrier = threading.Barrier(4, timeout=30)

    def send(session):
        barrier.wait()
        api.exchange(protocol.CHAT, body, session=session)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for phase in PHASES:
            list(pool.map(send, [f'{phase}-{i}' for i in LANES]))
    # Recorder flushes each event. Its raw logs, not the client's decoded
    # summary or completion order, are authoritative for timing and scoring.
    return args.expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='command', required=True)
    plan = modes.add_parser('case')
    plan.add_argument('--profile', choices=(SOURCE, *PROFILES), required=True)
    plan.add_argument('--binary', type=Path, required=True)
    plan.add_argument('--source', type=Path, required=True)
    plan.add_argument('--model', type=Path, required=True)
    plan.add_argument('--identity', required=True)
    plan.add_argument('--overlay', type=Path)
    plan.add_argument('--imatrix-sha256')
    live = modes.add_parser('client')
    live.add_argument('--expected', type=q5_case.loads, required=True)
    offline = modes.add_parser('replay')
    offline.add_argument('--case', type=Path, required=True)
    offline.add_argument('--case-sha256', required=True)
    for sub in (plan, live, offline):
        sub.add_argument('--index', type=Path, required=True)
        sub.add_argument('--requests', type=Path, required=True)
        if sub != offline:
            sub.add_argument('--port', type=int, required=True)
        if sub != plan:
            sub.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'case':
        print(json.dumps(calibration(args), indent=2))
        return
    case, body = inputs(args.index, args.requests)
    if args.command == 'client':
        expected = client(args, body)
    else:
        expected = read(args.case, args.case_sha256)['workload']['expected']
    result, rows = replay(args.out, case, expected)
    if args.command == 'client':
        with (args.out / 'cohort.json').open('x') as dest:
            passed = all(row['quality'] and row['exact'] for row in result.values())
            json.dump(dict(status='Complete' if passed else 'Failed', **result), dest, indent=2)
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        print(json.dumps(result), file=sys.stderr)


if __name__ == '__main__':
    main()

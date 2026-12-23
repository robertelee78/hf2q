#!/usr/bin/env python3
"""G4: compare live branches to a real process restart. No model downloads.

Supply one --lane DIR PLAN_SHA256 per original adr069_retrieval fixture,
in lane order, and a fresh output directory. Run on an idle host. Capture
stdout (launch and shutdown JSONL) and stderr separately. The private key and
cache live in temporary storage beside, never inside, the evidence directory.
--check-only replays the original HTTP bytes and process receipts without a
server. A complete result is one lifecycle cell, not release qualification.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import tempfile
import threading

from adr069_activation import LAUNCH, ROOT, emit, owned_server, request, sha
from adr069_lifecycle import load, request_bytes, run, sha as payload_sha, validate
from adr069_schedule import check_steps, parse_reply
from four_agent.f2_semantic import require, semantic_timing_v3

PHASES = {'branch': ('prime', 'append', 'ancestor', 'rebranch', 'repeat', 'isolation'),
          'prime': ('prime',), 'restore': ('restore', 'repeat')}
CLIENT = ROOT / 'scripts/adr069_lifecycle.py'


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, allow_nan=False, indent=2)


def read(path):
    return json.loads(path.read_bytes())


def collect(args, fixtures):
    context = fixtures[0][0]['context']
    args.out.mkdir(mode=0o700)
    slots = len(args.lane)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as directory:
        cache = Path(directory) / 'cache'
        key = Path(directory) / 'key'
        with key.open('xb') as f:
            f.write(secrets.token_bytes(32))
        for phase in PHASES:
            root = args.out / phase
            root.mkdir()
            options = []
            env = dict(HF2Q_UNSAFE_EXPERIMENTS='1', HF_HUB_OFFLINE='1', HOST='127.0.0.1',
                       PORT=str(args.port), MODEL=str(args.descriptor), HF2Q_BIN=str(args.binary),
                       MAX_SLOTS=str(slots), CTX=str(context), QWEN4_PLE='ssd-prefetch',
                       SCHEDULER='fifo-serial' if slots == 1 else 'inflight-batched')
            if slots == 4:
                env['HF2Q_QWEN4_SCHEDULE'] = str(root / 'schedule.jsonl')
            if phase != 'branch':
                options = ['--kv-persist', str(cache), '--kv-persist-budget', f'{args.budget_gib}GiB']
            write(root / 'start.json', dict(binary=sha(args.binary), launcher=sha(LAUNCH),
                  inputs={'descriptor': read(args.descriptor), 'client_sha256': sha(CLIENT),
                          'recovery_sha256': sha(Path(__file__)), 'descriptor_sha256': sha(args.descriptor)},
                  env=env, args=[str(LAUNCH), '--kv-cache-budget', '0', *options]))
            # Do not persist the parent's environment or inherit experiment switches.
            env.update(PATH=os.environ['PATH'], HOME=directory, TMPDIR=directory)
            if options:
                env['HF2Q_QWEN4_ARCHIVE_KEY_FILE'] = str(key)
            with owned_server(args, env, options) as (pid, model):
                activated = request(args, '/hf2q/v1/models/activate',
                                    {'model': args.model, 'candidate_id': model['candidate_id']})
                write(root / 'activate.json', activated)
                run_clients(args, fixtures, phase, root)
            write(root / 'exit.json', dict(pid=pid, rc=0, errors=[]))
            if options:
                files = {}
                for path in (cache / 'qwen4-g4-v1').iterdir():
                    stat = path.stat()
                    files[path.name] = [stat.st_ino, stat.st_size, sha(path)]
                write(root / 'files.json', files)


def run_clients(args, fixtures, phase, root):
    # Rendezvous before each POST, not just at launcher startup. Only the
    # worker schedule can establish whether a cohort really ran together.
    lanes = range(len(fixtures))
    gate = threading.Barrier(len(lanes))

    def client(lane):
        options = argparse.Namespace(sha256=args.lane[lane][1], phase=phase, depth=args.depth,
                                     model=args.model, port=args.port, session=f'restart-{lane}', alternate=None)
        try:
            with (root / f'lane-{lane}.jsonl').open('x') as log:
                def record(stage, **fields):
                    print(json.dumps(dict(stage=stage, **fields), allow_nan=False), file=log, flush=True)

                passed = run(options, fixtures[lane], record, gate)
                return lane, int(not passed)
        except BaseException:
            gate.abort()
            raise

    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        outcomes = list(pool.map(client, reversed(lanes) if phase == 'restore' else lanes))
    write(root / 'outcome.json', outcomes)
    # Preserve later branches on an answer/reuse miss. No such run can pass replay.
    emit('clients', phase=phase, outcomes=outcomes)


def replay(path, phase, model, digest, fixture):
    plan, case, turns, _, slack = fixture
    lane = plan['lane']
    n, fork = case['prompt_tokens'], case['lcp']
    with path.open() as f:
        rows = (json.loads(line) for line in f)
        header = next(rows)
        require(header == dict(stage='plan', phase=phase, sha256=digest, context=plan['context'],
                depth=case['depth_percent'], lane=lane, block=plan['block'], key=case['key'],
                qualified=False, alternate_sha256=None, fork=fork, max_slack=slack), 'wrong lifecycle plan')
        results = {}
        for label in PHASES[phase]:
            stream = label in ('append', 'rebranch', 'restore', 'isolation')
            role = 'prime' if label in ('prime', 'ancestor') else 'query'
            lcp = 0 if label in ('prime', 'isolation') else n if label == 'repeat' else fork
            session = f'restart-{lane}' + (':other' if label == 'isolation' else '')
            req, headers = next(rows), next(rows)
            require(req['stage'] == 'request' and req['label'] == label and req['lcp'] == lcp,
                    (label, 'wrong request'))
            payload = base64.b64decode(req['wire'], validate=True)
            require(payload_sha(payload) == req['sha256'] and payload == request_bytes(model, session, turns[role], stream),
                    (label, 'request changed'))
            require(headers['stage'] == 'headers' and headers['label'] == label and headers['status'] == 200,
                    (label, 'response status'))
            packets = []
            row = next(rows)
            while row['stage'] == 'wire':
                require(row['label'] == label, (label, 'interleaved response'))
                packets.append((base64.b64decode(row['data'], validate=True), row['ns']))
                row = next(rows)
            require(packets and row['stage'] == 'observed', (label, 'incomplete response'))
            rid, text, usage, times, end = parse_reply(packets, stream, label, model)
            answer, reuse = validate(label, text, usage, case['key'], n, turns[role]['max_tokens'], lcp, slack)
            cached = usage['prompt_tokens_details']['cached_tokens']
            require(row == dict(stage='observed', label=label, expected=case['key'], text=text,
                    answer_ok=answer, cached=cached, lcp=lcp, slack=lcp-cached), (label, 'incorrect observation'))
            if not stream:
                require(dict(headers['headers'])['x-hf2q-cached-tokens'] == str(cached), 'unary cache header')
            start = headers['start_ns']
            timing = semantic_timing_v3(start, times, end, stream, True)
            result = next(rows)
            require(answer and reuse and result == dict(stage='validated', label=label, id=rid, text=text,
                    usage=usage, answer_ok=True, reuse_ok=True, cached=cached, new=n-cached, slack=lcp-cached,
                    start_ns=start, event_ns=times, end_ns=end, semantic_timing_v3=timing), (label, 'invalid result'))
            results[label] = result
        require(next(rows) == dict(stage='complete', phase=phase, qualified=False) and next(rows, None) is None,
                'incomplete or extra lifecycle turns')
    return results


def inventory(files, slots, budget):
    require(sum(size for _, size, _ in files.values()) <= budget, 'archive exceeds budget')
    pages = {}
    roots = {}
    for name, entry in files.items():
        inode, size, digest = entry
        require(inode > 0 and size > 0 and len(bytes.fromhex(digest)) == 32, name)
        if name == digest + '.page':
            pages[name] = entry
        else:
            require(name in ('0.root', '1.root', '2.root', '3.root'), name)
            roots[name] = bytes.fromhex(digest)
    require(pages and len(roots) == slots and len(set(roots.values())) == slots,
            'missing stable pages or distinct conversation roots')
    return pages, roots


def check_width(path, phase, turns):
    # A four-way repeat is not evidence for the preceding durable append.
    target = {'branch': 'append', 'prime': 'prime', 'restore': 'restore'}[phase]
    cohort = {rid for rid, row in turns.items() if row['label'] == target}
    require(len(cohort) == 4, (phase, 'missing cohort'))
    joint = {'prefill': 0, 'mixed': 0, 'decode': 0}

    def entries(file):
        for step in map(json.loads, file):
            yield step
            if step['event'] == 'step' and {v['id'] for v in step['lanes']} == cohort:
                kinds = {v['phase'] for v in step['lanes']}
                joint['mixed' if len(kinds) > 1 else kinds.pop()] += 1

    with path.open() as file:
        widths, mixed, decode4 = check_steps(entries(file), {k: row['usage'] for k, row in turns.items()})
    require(any(joint.values()), (phase, target, 'no joint four-slot dispatch'))
    emit('width', phase=phase, widths=widths, mixed=mixed, decode4=decode4, target=target, joint=joint)


def analyze(args, fixtures):
    slots = len(fixtures)
    pids, controls, measurements, receipts = [], {}, [], {}
    for phase in PHASES:
        root = args.out / phase
        start, activated, exit_info = (read(root / name) for name in ('start.json', 'activate.json', 'exit.json'))
        pid = exit_info['pid']
        require(pid > 0 and pid not in pids and exit_info['rc'] == 0 and not exit_info['errors'], exit_info)
        pids.append(pid)
        env, model = start['env'], activated['candidate']
        resident, = activated['pool']['residents']
        require(resident['ready'] and resident['pool_key'] == model['id'] and model['loaded']
                and resident['bytes_resident'] == model['peak_bytes'] and model['profile'] == 'qwen4exp-bf16'
                and model['revision'] == fixtures[0][0]['revision'] and model['context_length'] == int(env['CTX'])
                == fixtures[0][0]['context'] and int(env['MAX_SLOTS']) == slots
                and env['SCHEDULER'] == ('fifo-serial' if slots == 1 else 'inflight-batched'), 'wrong activation')
        identity = (start['binary'], start['launcher'], env['MODEL'], env['QWEN4_PLE'], model, start['inputs'])
        command = start['args']
        paths = ['start.json', 'activate.json', 'exit.json', 'outcome.json']
        if phase == 'branch':
            baseline = identity
            require(command[1:] == ['--kv-cache-budget', '0'], 'expected memory-only baseline')
        else:
            require(identity == baseline and command[1:4] == ['--kv-cache-budget', '0', '--kv-persist']
                    and command[5:] == ['--kv-persist-budget', f'{args.budget_gib}GiB'], 'changed launch')
            paths.append('files.json')
            pages, roots = inventory(read(root / 'files.json'), slots, args.budget_gib << 30)
            if phase == 'prime':
                prior_pages, prior_roots, prior_command = pages, roots, command
            else:
                require(command == prior_command and pages == prior_pages, 'archive changed or stable pages rewritten')
                require(roots.keys() == prior_roots.keys() and set(roots.values()).isdisjoint(prior_roots.values()),
                        'restored suffix was not published')
        require(sorted(read(root / 'outcome.json')) == [[i, 0] for i in range(slots)], 'failed client')
        turns = {}
        for lane, fixture in enumerate(fixtures):
            paths.append(f'lane-{lane}.jsonl')
            results = replay(root / paths[-1], phase, model['id'], args.lane[lane][1], fixture)
            for label, row in results.items():
                require(row['id'] not in turns, 'duplicate request ID')
                turns[row['id']] = row
                key = lane, 'append' if label == 'restore' else label
                signature = row['text'], row['usage']
                if phase == 'branch':
                    controls[key] = signature
                else:
                    require(controls[key] == signature, (key, 'live and durable turns disagree'))
                measurements.append(dict(phase=phase, lane=lane, label=label, cached=row['cached'],
                    new=row['new'], text=row['text'], semantic_timing_v3=row['semantic_timing_v3']))
        if slots == 4:
            paths.append('schedule.jsonl')
            check_width(root / 'schedule.jsonl', phase, turns)
        receipts[phase] = {name: sha(root / name) for name in paths}
    emit('complete', qualified=False, pids=pids, binary=baseline[0], model=model, receipts=receipts,
         stable_pages=len(pages), stable_bytes=sum(v[1] for v in pages.values()), turns=measurements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--lane', nargs=2, action='append', required=True, metavar=('DIR', 'PLAN_SHA256'))
    parser.add_argument('--depth', type=int, choices=(5, 50, 95), required=True)
    parser.add_argument('--budget-gib', type=int, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--descriptor', type=Path)
    parser.add_argument('--binary', type=Path, default=ROOT / 'target/release/hf2q')
    parser.add_argument('--port', type=int, default=18469)
    parser.add_argument('--timeout', type=int, default=7200)
    args = parser.parse_args()
    args.out = args.out.absolute()
    require(len(args.lane) in (1, 4) and args.budget_gib > 0, 'expected one or four lanes and positive budget')
    fixtures = [load(Path(path), digest, args.depth) for path, digest in args.lane]
    context, block = fixtures[0][0]['context'], fixtures[0][0]['block']
    for lane, (plan, *_) in enumerate(fixtures):
        require((plan['lane'], plan['context'], plan['block']) == (lane, context, block), 'wrong cohort')
    if not args.check_only:
        require(os.environ.get('HF2Q_UNSAFE_EXPERIMENTS') == '1', 'requires HF2Q_UNSAFE_EXPERIMENTS=1')
        require(not os.environ.get('HF2Q_AUTH_TOKEN'), 'run this loopback proof without HF2Q_AUTH_TOKEN')
        require(args.descriptor and args.descriptor.name.endswith('.hf2q.json') and not args.descriptor.is_symlink()
                and args.descriptor.is_file() and args.timeout > 0 and 1 <= args.port <= 65535, 'invalid launch')
        args.model = args.descriptor.name.removesuffix('.hf2q.json')
        args.descriptor, args.binary = args.descriptor.absolute(), args.binary.absolute()
        collect(args, fixtures)
    analyze(args, fixtures)


if __name__ == '__main__':
    main()

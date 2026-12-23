#!/usr/bin/env python3
"""Family-neutral, real OMP six-turn port control (not B6/E6 qualification).

Parent owns dedicated servers and scheduling. Capture ten independent bundles,
with pair orders before/after, after/before, before/after, after/before,
before/after. No server is launched, stopped, reset, or borrowed here.

Usage:
  python3 scripts/omp_port_control.py capture --plan PLAN.json --arm before \
    --pair 1 --server-pid PID --port PORT --omp-bin OMP --out NEW_DIRECTORY
  python3 scripts/omp_port_control.py compare --before B1 B2 B3 B4 B5 \
    --after A1 A2 A3 A4 A5 --out NEW_RESULT.json

PLAN is frozen before observations. Required fields: family, model, sentinel,
client_root (absolute, absent; reused verbatim each run), server_args (identical
argv excluding executable), server_settings (context, slots, cache, speculation),
cache_policy (literal fresh-server-per-task), warmup_policy (literal none),
binaries ({before,after}: {path,sha256,source_commit}), artifacts (list of
{role,path,sha256}; include weights, tokenizer, template and every extra shard,
projector/drafter/GLP used). SHA256 identities are checked against actual bytes.
Settings are source/command-bound declarations, not invented runtime metadata.
OMP and fixture/toolchain isolation retain the existing official pins. Capture
runs the real tiny fixture's tools and independent tests; compare is offline.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import signal
import statistics
import subprocess
import time

from adr066_reference_task_client import PIN, prepare_client, run_turn, verify_client
from adr066_reference_task_fixture import (TURNS, expected_diff, fixture_files,
    tree_snapshot, verify_fixture)
from adr066_reference_task_validate import loads
from adr066_reference_wire import digest, encode, usage_counts
from capture_adr066_reference_tasks import evidence_files
from deepseek_omp_task import SETTINGS, history, metrics, parity
from deepseek_omp_wire import HF2QProxy, TIMEOUT, read_stream, read_unary, unary
from verify_adr066_reference_lock import require

SCHEMA = 'hf2q.omp-port-control.v1'
SCRIPTS = Path(__file__).resolve().parent


class UnmatchedInput(ValueError):
    """A non-matched observation cannot establish greedy or performance invariance."""


def sources():
    paths = {Path(__file__).resolve(), *SCRIPTS.glob('adr066_reference_*.py'),
             *SCRIPTS.glob('capture_adr066_reference_*.py'), *SCRIPTS.glob('deepseek_omp*.py'),
             *SCRIPTS.glob('verify_adr066_*.py')}
    return {p.name: digest(p) for p in sorted(paths)}


def save(path, value):
    path.write_bytes(encode(value) + b'\n')


def validate_plan(plan):
    require(set(plan) == {'family', 'model', 'sentinel', 'client_root', 'server_args',
            'server_settings', 'cache_policy', 'warmup_policy', 'binaries', 'artifacts'}, 'unexpected plan fields')
    require(all(isinstance(plan[k], str) and plan[k] for k in ('family', 'model', 'sentinel')), 'missing family/model/sentinel')
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,80}', plan['sentinel']), 'invalid sentinel')
    require(plan['family'] not in ('0731', '1017'), 'use the existing identity-bound B6/E6 modes for 0731/1017')
    root = Path(plan['client_root'])
    require(root.is_absolute() and root == root.resolve() and len(root.parts) > 2, 'need canonical absolute client_root')
    require(plan['cache_policy'] == 'fresh-server-per-task' and plan['warmup_policy'] == 'none', 'unmatched cache/warmup policy')
    require(isinstance(plan['server_settings'], dict) and
            {'context', 'slots', 'cache', 'speculation'} <= plan['server_settings'].keys(), 'missing explicit server settings')
    require(isinstance(plan['server_args'], list) and plan['server_args'] and
            plan['server_args'][0] in ('serve', 'inkling-control') and
            all(isinstance(v, str) and v and not any(c in v for c in '\r\n\0') for v in plan['server_args']), 'invalid server argv')
    require(set(plan['binaries']) == {'before', 'after'}, 'need both source-bound binaries')
    for entry in plan['binaries'].values():
        require(set(entry) == {'path', 'sha256', 'source_commit'} and
                re.fullmatch(r'[0-9a-f]{40}', entry['source_commit']), 'missing binary source commit')
    require(isinstance(plan['artifacts'], list) and plan['artifacts'] and
            {'weights', 'tokenizer', 'template'} <= {a['role'] for a in plan['artifacts']}, 'missing model/tokenizer/template identities')
    require(len({(a['path'], a['role']) for a in plan['artifacts']}) == len(plan['artifacts']), 'duplicate model artifact role')
    hashes = {}
    for entry in [*plan['binaries'].values(), *plan['artifacts']]:
        require(isinstance(entry['path'], str) and Path(entry['path']).is_absolute() and
                re.fullmatch(r'[0-9a-f]{64}', entry['sha256']), 'invalid artifact identity')
        require(entry['path'] not in hashes or hashes[entry['path']] == entry['sha256'], 'contradictory artifact hashes')
        hashes[entry['path']] = entry['sha256']


def checked_artifact(entry):
    path = Path(entry['path'])
    require(path.is_file() and not path.is_symlink(), 'artifact must be a regular, non-symlink file')
    def identity():
        info = path.stat()
        return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    before = identity()
    require(digest(path) == entry['sha256'] and identity() == before, 'artifact bytes changed: ' + str(path))
    return before


def listener(pid, port, plan, arm):
    require(pid > 0 and 0 < port < 65536, 'invalid explicitly owned endpoint')
    found = subprocess.check_output(['/usr/sbin/lsof', '-nP', '-a', '-p', str(pid),
        f'-iTCP:{port}', '-sTCP:LISTEN', '-Fp'], text=True, timeout=5)
    require([field for field in found.splitlines() if field.startswith('p')] == [f'p{pid}'],
            'PID is not the dedicated endpoint listener')
    command = subprocess.check_output(['/bin/ps', '-ww', '-p', str(pid), '-o', 'command='], text=True, timeout=5).strip()
    require(command == ' '.join([plan['binaries'][arm]['path'], *plan['server_args']]), 'server binary/argv differs from frozen plan')
    return command


def host_identity():
    def query(*args):
        return subprocess.check_output(args, text=True, timeout=5).strip()
    return {'system': platform.platform(), 'machine': platform.machine(),
            'device': query('/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'),
            'memory_bytes': query('/usr/sbin/sysctl', '-n', 'hw.memsize'),
            'boot': query('/usr/sbin/sysctl', '-n', 'kern.boottime')}


def prefix(reply, first):
    p, c, n = usage_counts(reply['usage'])
    require(p > 0 and n > 0, 'missing prompt/completion counts')
    require(c == 0 if first else c > 0, 'cold cache not empty' if first else 'missing positive follow-up prefix reuse')
    return {'prompt_tokens': p, 'cached_tokens': c, 'completion_tokens': n,
            'source': 'server wire usage; token-prefix ledger unmeasured'}


def semantic(reply):
    return {k: reply[k] for k in ('content', 'reasoning', 'finish_reason')} | {
        'calls': [{'name': c['name'], 'arguments': c['arguments']} for c in reply['calls']]}


def matched_body(body):
    """Only transport tool-call IDs are normalized; prompts/results/settings are exact."""
    result = copy.deepcopy(body)
    ids = {}
    for message in result['messages']:
        for call in message.get('tool_calls') or []:
            ids[call['id']] = f'call-{len(ids)}'
            call['id'] = ids[call['id']]
        if message.get('role') == 'tool':
            message['tool_call_id'] = ids[message['tool_call_id']]
    return result


def inspect_streams(root, client, receipts):
    require(len(receipts) == 7 and len(list((root / 'proxy').iterdir())) == 13, 'expected bootstrap and six tool-result continuations; no retries')
    previous, seen, rows, replay_specs = None, set(), [], []
    ids = set()
    for index in range(13):
        directory = root / 'proxy' / f'{index:06}'
        body, reply, record = read_stream(directory, require_timing=False)
        turn = (index - 1) // 2
        phase = 'bootstrap' if index == 0 else 'call' if index % 2 else 'result'
        receipt = receipts[turn + 1]
        require(record['session_id'] == client['session_id'] and record['turn'] == turn + 1 and
                record['client_id'] == client['sentinel'] and receipt['started_ns'] <= record['started_ns'] <
                record['finished_ns'] <= receipt['finished_ns'], 'wrong task/transaction association')
        require(receipt['exit'] == 0 and not receipt.get('error') and receipt['cleanup']['reaped'] and
                receipt['cleanup']['process_group_absent'] and not receipt['cleanup']['signals'] and
                ('--resume' in receipt['argv']) == (turn >= 0), 'failed/unclean task resume')
        require(reply['response_id'] not in ids, 'duplicate response ID')
        ids.add(reply['response_id'])
        expected, text = history(client, previous, body, reply, turn, phase, receipt, seen)
        cached = prefix(reply, index == 0)
        rows.append({'index': index, 'phase': phase, 'turn': turn, 'prefix': cached,
                     'body': matched_body(body), 'generated': semantic(reply), 'wire': directory.relative_to(root).as_posix(),
                     'measured': metrics(reply)})
        replay_specs.append((body, reply, expected, text))
        previous = body, reply
    require(len(seen) == 6, 'missing real read/write/bash calls or results')
    return rows, replay_specs


def fixture_evidence(root, client):
    """Offline independent contents plus the retained confined test/diff receipts."""
    fixture = loads((root / 'client/fixture-verification/fixture.json').read_bytes())
    require(fixture['passed'] and fixture['verified'] and not fixture.get('error') and
            fixture['diff'] == expected_diff(), 'failed independent fixture')
    wanted = fixture_files(client['sentinel'], final=True)
    inventory = {**client['fixture_initial']['inventory'],
                 **{name: {'type': 'file', 'size': len(text.encode()),
                           'sha256': hashlib.sha256(text.encode()).hexdigest()} for name, text in wanted.items()}}
    tree_snapshot(root / 'client/workspace', inventory)
    for name in ('cargo', 'diff'):
        receipt = loads((root / f'client/fixture-verification/{name}/receipt.json').read_bytes())
        require(receipt['exit'] == 0 and not receipt.get('error') and receipt['cleanup']['process_group_absent'] and
                receipt['confinement']['controls_verified'] and receipt['confinement']['policy_sha256'] == client['sandbox']['sha256'],
                'failed independent fixture process')
        for channel in ('stdout', 'stderr'):
            require(digest(root / f'client/fixture-verification/{name}/{channel}.bin') == receipt[channel + '_sha256'], 'changed fixture process output')
    require('test result: ok. 4 passed' in (root / 'client/fixture-verification/cargo/stdout.bin').read_text(), 'missing four successful fixture tests')
    require((root / 'client/fixture-verification/diff/stdout.bin').read_text() == expected_diff(), 'changed final fixture diff')
    return {'verified': True, 'diff': fixture['diff'], 'sha256': fixture['sha256']}


def capture(args):
    plan = loads(args.plan.read_bytes())
    validate_plan(plan)
    root, output = Path(plan['client_root']), args.out.resolve()
    require(not root.exists() and not root.is_symlink(), 'client_root must be absent; collector never deletes prior evidence')
    require(not output.is_relative_to(root) and not root.is_relative_to(output), 'output and fixed client_root must be disjoint')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    require(root.parent.is_dir() and root.parent.stat().st_dev == output.stat().st_dev,
            'client_root parent must exist on the output filesystem for lossless archival')
    report = {'schema': SCHEMA, 'status': 'failed', 'arm': args.arm, 'pair': args.pair, 'plan': plan,
              'sources': sources(), 'omp': PIN, 'sampling': SETTINGS, 'thinking': 'off',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'capture_started_ns': time.monotonic_ns(),
              'unmeasured': ['generated token IDs', 'server token-prefix ledger', 'peak memory/swap', 'thermal state',
                             'effective runtime metadata (only source/argv-bound settings declared)']}
    proxy = client = None
    try:
        report['host'] = host_identity()
        artifacts = {entry['path']: entry for entry in [plan['binaries'][args.arm], *plan['artifacts']]}
        report['artifacts'] = {path: checked_artifact(entry) for path, entry in artifacts.items()}
        report['server'] = {'pid': args.server_pid, 'port': args.port,
                            'command': listener(args.server_pid, args.port, plan, args.arm)}
        identity = output / 'identity'
        identity.mkdir()
        report['client_identity'] = verify_client(args.omp_bin.resolve(strict=True), identity)
        with HF2QProxy(output / 'proxy', args.port, plan['sentinel'], TIMEOUT) as proxy:
            client = prepare_client(root, args.omp_bin, proxy.port, plan['model'], 'off', plan['sentinel'],
                                    SETTINGS, hf2q_family=plan['family'])
            receipts = []
            report['task_started_ns'] = time.monotonic_ns()
            for turn in range(-1, len(TURNS)):
                proxy.associate(client['session_id'], turn + 1)
                receipts.append(run_turn(client, args.omp_bin, turn, TIMEOUT * 2 + 30))
            report['task_finished_ns'] = time.monotonic_ns()
            report['task_ms'] = (report['task_finished_ns'] - report['task_started_ns']) / 1e6
        report['fixture'] = verify_fixture(client)
        report['observations'], replays = inspect_streams(output, client, receipts)
        for index, (body, reply, expected, text) in enumerate(replays):
            answer = unary(args.port, output / f'unary-{index:02}', body, expected, text, require_timing=False)
            parity(reply, answer)
        require(listener(args.server_pid, args.port, plan, args.arm) == report['server']['command'], 'server changed')
        for path, identity in report['artifacts'].items():
            info = Path(path).stat()
            require([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns] == identity, 'source artifact changed')
        require(digest(args.omp_bin) == PIN['sha256'] and sources() == report['sources'], 'collector/client changed')
        report['status'] = 'observed-needs-five-pair-comparison'
    except BaseException as error:
        report['failure'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if proxy is not None:
            report['proxy_cleanup'] = proxy.cleanup
        if client is not None:
            root.rename(output / 'client')
        elif root.exists():
            report['unarchived_client_root'] = str(root)
        report['capture_finished_ns'] = time.monotonic_ns()
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        report['files'] = evidence_files(output)
        save(output / 'summary.json', report)
        print(json.dumps({'status': report['status'], 'summary': str(output / 'summary.json')}))


def load_bundle(root):
    report = loads((root / 'summary.json').read_bytes())
    require(report['schema'] == SCHEMA and report['status'] == 'observed-needs-five-pair-comparison', 'failed task bundle')
    validate_plan(report['plan'])
    require(report['sources'] == sources() and report['omp'] == PIN and report['sampling'] == SETTINGS and
            report['thinking'] == 'off', 'collector/client/settings mismatch')
    actual = evidence_files(root)
    actual.pop('summary.json', None)
    require(actual == report['files'], 'changed/missing raw evidence')
    require(report['proxy_cleanup']['complete'], 'incomplete proxy cleanup')
    client = loads((root / 'client/client.json').read_bytes())
    require(client['pin'] == PIN and client['workspace'] == str(Path(report['plan']['client_root']) / 'workspace') and
            client['sentinel'] == report['plan']['sentinel'] and client['model'] == report['plan']['model'], 'mismatched task input')
    receipts = [loads((root / 'client/turns' / name / 'receipt.json').read_bytes())
                for name in ['bootstrap', *[f'{i:02}' for i in range(6)]]]
    # Reparse retained actual subprocess outputs, including execution starts/results.
    from adr066_reference_task_client import _validate_output
    for turn, receipt in zip(range(-1, 6), receipts):
        archived = dict(receipt, stdout_path=str(root / 'client/turns' / ('bootstrap' if turn < 0 else f'{turn:02}') / 'stdout.bin'))
        for channel in ('stdout', 'stderr'):
            path = Path(archived['stdout_path']).with_name(channel + '.bin')
            require(digest(path) == receipt[channel + '_sha256'], 'changed real OMP output')
        _validate_output(archived, client, turn)
        events = [loads(line) for line in Path(archived['stdout_path']).read_text().splitlines() if line.strip()]
        if turn >= 0:
            start, = [e for e in events if e.get('type') == 'tool_execution_start']
            end, = [e for e in events if e.get('type') == 'tool_execution_end']
            require(start['toolCallId'] == end['toolCallId'] == receipt['tool_call_id'],
                    'real tool execution result association changed')
    rows, replays = inspect_streams(root, client, receipts)
    require(rows == report['observations'], 'reported output differs from raw wire')
    for index, (body, reply, expected, text) in enumerate(replays):
        parity(reply, read_unary(root / f'unary-{index:02}', body, expected, text, require_timing=False))
    fixture_evidence(root, client)
    require(report['capture_started_ns'] < report['task_started_ns'] <= receipts[0]['started_ns'] and
            receipts[-1]['finished_ns'] <= report['task_finished_ns'] < report['capture_finished_ns'] and
            report['task_ms'] == (report['task_finished_ns'] - report['task_started_ns']) / 1e6, 'whole-task boundary changed')
    return report


def compare_reports(before, after):
    require(len(before) == len(after) == 5, 'need all five pairs')
    common = before[0]
    pairs, chronology = [], []
    server_instances = set()
    for number, (base, candidate) in enumerate(zip(before, after), 1):
        for arm, run in (('before', base), ('after', candidate)):
            require(run['status'] == 'observed-needs-five-pair-comparison', 'failed task outcome')
            require(run['arm'] == arm and run['pair'] == number, 'mismatched pair/arm')
            require(run['capture_started_ns'] < run['capture_finished_ns'], 'invalid capture boundary')
            for key in ('plan', 'sources', 'omp', 'sampling', 'thinking', 'host'):
                if run[key] != common[key]:
                    raise UnmatchedInput('mismatched inputs/settings: ' + key)
            require(run['fixture']['verified'], 'failed fixture')
            require(len(run['observations']) == 13, 'missing calls/results')
            for index, row in enumerate(run['observations']):
                counts = row['prefix']
                require(counts['cached_tokens'] == 0 if not index else counts['cached_tokens'] > 0, 'missing positive follow-up prefix reuse')
            require(type(run['task_ms']) in (int, float) and math.isfinite(run['task_ms']) and run['task_ms'] > 0, 'invalid whole-task time')
            instance = (run['server']['pid'], run['host']['boot'])
            require(instance not in server_instances, 'cache policy requires a fresh dedicated server per task')
            server_instances.add(instance)
        for left, right in zip(base['observations'], candidate['observations']):
            if left['body'] != right['body']:
                raise UnmatchedInput('mismatched request input/settings/history; real tool-result text is never sanitized')
            require(left['generated'] == right['generated'], 'greedy generated output/tool arguments changed')
        ordered = (base, candidate) if number % 2 else (candidate, base)
        chronology.extend(ordered)
        pairs.append({'pair': number, 'order': [r['arm'] for r in ordered],
                      'before_ms': base['task_ms'], 'after_ms': candidate['task_ms'],
                      'ratio': candidate['task_ms'] / base['task_ms']})
    require(all(left['capture_finished_ns'] < right['capture_started_ns'] for left, right in zip(chronology, chronology[1:])),
            'not five complete alternating, nonoverlapping pairs')
    ratio = statistics.median(p['ratio'] for p in pairs)
    return {'schema': SCHEMA, 'status': 'pass' if ratio <= 1.01 else 'fail', 'pairs': pairs,
            'median_after_before_ratio': ratio, 'limit': 1.01,
            'scope': 'matched greedy six-turn OMP whole-task control only; no unmeasured token-ID or model-rate claim'}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='action', required=True)
    collect = commands.add_parser('capture')
    collect.add_argument('--plan', required=True, type=Path)
    collect.add_argument('--arm', required=True, choices=['before', 'after'])
    collect.add_argument('--pair', required=True, type=int, choices=range(1, 6))
    collect.add_argument('--server-pid', required=True, type=int)
    collect.add_argument('--port', required=True, type=int)
    collect.add_argument('--omp-bin', required=True, type=Path)
    collect.add_argument('--out', required=True, type=Path)
    compare = commands.add_parser('compare')
    compare.add_argument('--before', required=True, type=Path, nargs=5)
    compare.add_argument('--after', required=True, type=Path, nargs=5)
    compare.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.action == 'capture':
        def terminate(signum, frame):
            raise KeyboardInterrupt('terminated')
        signal.signal(signal.SIGTERM, terminate)
        capture(args)
    else:
        require(not args.out.exists(), 'comparison output already exists')
        result = {'schema': SCHEMA, 'status': 'fail', 'before': [str(p) for p in args.before], 'after': [str(p) for p in args.after]}
        try:
            result.update(compare_reports([load_bundle(p) for p in args.before], [load_bundle(p) for p in args.after]))
            result['raw_summary_sha256'] = {str(p): digest(p / 'summary.json') for p in [*args.before, *args.after]}
        except UnmatchedInput as error:
            result.update(status='inconclusive-unmatched-input', failure=str(error))
        except (OSError, ValueError, KeyError, TypeError) as error:
            result['failure'] = f'{type(error).__name__}: {error}'
        save(args.out, result)
        print(json.dumps(result))
        if result['status'] != 'pass':
            raise SystemExit(1)


if __name__ == '__main__':
    main()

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

from adr066_reference_task_client import PIN, client_config, prepare_client, verify_client
from omp_port_task import run_task_turn, task_output, wire_history
from adr066_reference_task_fixture import (TURNS, bootstrap_prompt, expected_diff, fixture_files,
    safe_bytes, tree_snapshot, turn_prompt, verify_fixture)
from adr066_reference_task_validate import loads
from adr066_reference_wire import digest, encode, usage_counts
from capture_adr066_reference_tasks import evidence_files
from deepseek_omp_task import SETTINGS, metrics, parity
from deepseek_omp_wire import HF2QProxy, TIMEOUT, read_stream, read_unary, unary
from verify_adr066_reference_lock import require

SCHEMA = 'hf2q.omp-port-control.v2'
SCRIPTS = Path(__file__).resolve().parent
THINKING_SCOPE = 'requested OMP CLI level; actual request/template controls retained per observation'


class UnmatchedInput(ValueError):
    """A non-matched observation cannot establish greedy or performance invariance."""


def sources():
    paths = {Path(__file__).resolve(), SCRIPTS / 'omp_port_task.py', *SCRIPTS.glob('adr066_reference_*.py'),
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
    require(not first or c == 0, 'cold cache not empty')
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


def _client_inputs(client, directory):
    """Bind family-neutral wire validation to the actual isolated, pinned inputs."""
    require(client['pin'] == PIN and client['provider'] == 'hf2q' and client['thinking'] == 'off',
            'changed isolated client identity/thinking')
    workspace = Path(client['workspace'])
    require(client['bootstrap_prompt'] == bootstrap_prompt(workspace, client['sentinel']) and
            client['prompts'] == [turn_prompt(turn, workspace, client['sentinel']) for turn in range(len(TURNS))],
            'changed isolated bootstrap/task prompts')
    models_raw = safe_bytes(directory, 'agent/models.yml')
    settings_raw = safe_bytes(directory, 'agent/config.yml')
    require(client['config_sha256'] == {
        'models.yml': hashlib.sha256(models_raw).hexdigest(),
        'config.yml': hashlib.sha256(settings_raw).hexdigest()}, 'changed isolated client config bytes')
    models, settings = loads(models_raw), loads(settings_raw)
    endpoint = models['providers']['hf2q']['baseUrl']
    match = re.fullmatch(r'http://127\.0\.0\.1:([0-9]+)/v1', endpoint)
    require(match is not None and 0 < int(match[1]) < 65536, 'nonisolated client endpoint')
    require((models, settings) == client_config(int(match[1]), client['model'], 'off', SETTINGS, 'hf2q'),
            'changed source-bound isolated client config')


def inspect_streams(root, client, receipts):
    require(len(receipts) == len(TURNS) + 1 and all(r['valid'] for r in receipts), 'missing/failed task turns')
    directories = sorted((root / 'proxy').iterdir())
    require([p.name for p in directories] == [f'{i:06}' for i in range(len(directories))], 'missing wire transaction')
    previous, rows, replay_specs, ids, seen = None, [], [], set(), set()
    used = [0] * len(receipts)
    for index, directory in enumerate(directories):
        body, reply, record = read_stream(directory, require_timing=False)
        number = record['turn']
        require(type(number) is int and 0 <= number < len(receipts), 'wrong wire turn')
        receipt = receipts[number]
        require(number == 0 if not rows else number in (rows[-1]['turn'] + 1, rows[-1]['turn'] + 2),
                'nonsequential task transactions')
        require(record['session_id'] == client['session_id'] and record['client_id'] == client['sentinel'] and
                receipt['started_ns'] <= record['started_ns'] < record['finished_ns'] <= receipt['finished_ns'],
                'wrong task/transaction association')
        require(reply['response_id'] not in ids, 'duplicate response ID')
        ids.add(reply['response_id'])
        position = used[number]
        require(position < len(receipt['assistants']), 'unexpected retry/wire request')
        thinking = wire_history(client, previous, body, reply, number - 1, position, receipt, seen)
        used[number] += 1
        rows.append({'index': index, 'phase': 'tool' if reply['calls'] else 'final', 'turn': number - 1,
                     'thinking_controls': thinking,
                     'prefix': prefix(reply, index == 0), 'body': matched_body(body),
                     'generated': semantic(reply), 'wire': directory.relative_to(root).as_posix(),
                     'measured': metrics(reply)})
        replay_specs.append((body, reply, None, None))
        previous = body, reply
    require(used == [len(r['assistants']) for r in receipts] and all(used), 'missing native protocol requests')
    require(len(seen) == sum(len(r['tools']) for r in receipts), 'missing real tool calls/results')
    return rows, replay_specs


def _replay_coverage(rows):
    """Choose one actual request for each distinct unary consumer path."""
    predicates = (
        ('bootstrap-prose', lambda row: row['turn'] == -1 and row['phase'] == 'final'),
        ('tool-call', lambda row: row['phase'] == 'tool'),
        ('tool-result-continuation', lambda row: row['body']['messages'][-1]['role'] == 'tool'),
    )
    selected = []
    for kind, matches in predicates:
        row = next((row for row in rows if matches(row)), None)
        require(row is not None, 'missing unary representative path: ' + kind)
        selected.append({'kind': kind, 'index': row['index'], 'wire': row['wire'],
                         'unary': f"unary-{row['index']:02}"})
    indices = {entry['index'] for entry in selected}
    return {'scope': 'representative unary/SSE parity only; every SSE/native tool history validated',
            'sse_transactions': len(rows), 'selected': selected,
            'not_replayed_indices': [row['index'] for row in rows if row['index'] not in indices]}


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
        require(receipt['exit'] == 0 and not receipt.get('error') and receipt['cleanup']['reaped'] and
                receipt['cleanup']['process_group_absent'] and not receipt['cleanup']['signals'] and
                receipt['confinement']['controls_verified'] and receipt['confinement']['policy_sha256'] == client['sandbox']['sha256'],
                'failed independent fixture process')
        for channel in ('stdout', 'stderr'):
            require(digest(root / f'client/fixture-verification/{name}/{channel}.bin') == receipt[channel + '_sha256'], 'changed fixture process output')
    require('test result: ok. 4 passed' in (root / 'client/fixture-verification/cargo/stdout.bin').read_text(), 'missing four successful fixture tests')
    require((root / 'client/fixture-verification/diff/stdout.bin').read_text() == expected_diff(), 'changed final fixture diff')
    return {'verified': True, 'diff': fixture['diff'], 'sha256': fixture['sha256']}


def capture(args):
    plan_bytes = args.plan.read_bytes()
    plan = loads(plan_bytes)
    validate_plan(plan)
    root, output = Path(plan['client_root']), args.out.resolve()
    require(not root.exists() and not root.is_symlink(), 'client_root must be absent; collector never deletes prior evidence')
    require(not output.is_relative_to(root) and not root.is_relative_to(output), 'output and fixed client_root must be disjoint')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    require(root.parent.is_dir() and root.parent.stat().st_dev == output.stat().st_dev,
            'client_root parent must exist on the output filesystem for lossless archival')
    (output / 'plan.json').write_bytes(plan_bytes)
    report = {'schema': SCHEMA, 'status': 'failed', 'arm': args.arm, 'pair': args.pair, 'plan': plan,
              'plan_sha256': hashlib.sha256(plan_bytes).hexdigest(),
              'sources': sources(), 'omp': PIN, 'sampling': SETTINGS, 'thinking': 'off',
              'thinking_scope': THINKING_SCOPE,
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
            _client_inputs(client, root)
            receipts = []
            report['task_started_ns'] = time.monotonic_ns()
            for turn in range(-1, len(TURNS)):
                proxy.associate(client['session_id'], turn + 1)
                receipts.append(run_task_turn(client, args.omp_bin, turn, TIMEOUT * 2 + 30))
            report['task_finished_ns'] = time.monotonic_ns()
            report['task_ms'] = (report['task_finished_ns'] - report['task_started_ns']) / 1e6
        require(proxy.cleanup['complete'], 'incomplete proxy cleanup')
        report['fixture'] = verify_fixture(client)
        report['task_completed'] = bool(report['fixture']['passed'] and report['fixture']['verified'])
        require('test result: ok. 4 passed' in
                (root / 'fixture-verification/cargo/stdout.bin').read_text(), 'missing four successful fixture tests')
        require(report['task_completed'], 'failed independent fixture')
        report['frozen_oracle'] = {'passed': all(r['frozen_oracle']['passed'] for r in receipts),
                                   'turns': [r['frozen_oracle'] for r in receipts]}
        report['observations'], replays = inspect_streams(output, client, receipts)
        report['unary_replay_coverage'] = _replay_coverage(report['observations'])
        for entry in report['unary_replay_coverage']['selected']:
            body, reply, expected, text = replays[entry['index']]
            answer = unary(args.port, output / entry['unary'], body, expected, text, require_timing=False)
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
    require(digest(root / 'plan.json') == report['plan_sha256'] and
            loads((root / 'plan.json').read_bytes()) == report['plan'], 'changed immutable plan')
    require(report['sources'] == sources() and report['omp'] == PIN and report['sampling'] == SETTINGS and
            report['thinking'] == 'off' and report['thinking_scope'] == THINKING_SCOPE,
            'collector/client/settings mismatch')
    actual = evidence_files(root)
    actual.pop('summary.json', None)
    require(actual == report['files'], 'changed/missing raw evidence')
    require(report['proxy_cleanup']['complete'], 'incomplete proxy cleanup')
    client = loads((root / 'client/client.json').read_bytes())
    require(client['pin'] == PIN and client['workspace'] == str(Path(report['plan']['client_root']) / 'workspace') and
            client['sentinel'] == report['plan']['sentinel'] and client['model'] == report['plan']['model'], 'mismatched task input')
    _client_inputs(client, root / 'client')
    receipts = []
    for turn, name in zip(range(-1, len(TURNS)), ['bootstrap', *[f'{i:02}' for i in range(len(TURNS))]]):
        directory = root / 'client/turns' / name
        receipt = loads((directory / 'a1-receipt.json').read_bytes())
        original = loads((directory / 'receipt.json').read_bytes())
        require(digest(directory / 'receipt.json') == receipt['process_receipt_sha256'], 'changed original receipt')
        require(all(receipt[k] == v for k, v in original.items()), 'A1 process receipt mismatch')
        require(receipt['valid'] and receipt['turn'] == turn and receipt['session_id'] == client['session_id'],
                'failed/mismatched A1 receipt')
        facts = task_output(original, client, turn, directory / 'stdout.bin')
        require(all(receipt[k] == v for k, v in facts.items()), 'changed task/oracle facts')
        argv = receipt['argv']
        require(('--resume' in argv) == (turn >= 0), 'wrong task resume')
        require(receipt['session_files_before'] == (receipts[-1]['session_files_after'] if receipts else {}),
                'changed persisted session between turns')
        if turn >= 0:
            require(argv[argv.index('--resume') + 1] == receipts[-1]['session_path'], 'wrong resumed session')
        receipts.append(receipt)
    for name, sha in receipts[-1]['session_files_after'].items():
        relative = Path(name).relative_to(Path(client['root']))
        require(digest(root / 'client' / relative) == sha, 'changed native protocol history')
    require(report['task_completed'] and report['frozen_oracle'] == {
        'passed': all(r['frozen_oracle']['passed'] for r in receipts),
        'turns': [r['frozen_oracle'] for r in receipts]}, 'changed task/oracle verdict')
    rows, replays = inspect_streams(root, client, receipts)
    require(rows == report['observations'], 'reported output differs from raw wire')
    coverage = _replay_coverage(rows)
    require(report['unary_replay_coverage'] == coverage, 'changed/missing unary replay coverage')
    require({p.name for p in root.glob('unary-*')} == {entry['unary'] for entry in coverage['selected']},
            'unexpected/missing representative unary evidence')
    for entry in coverage['selected']:
        body, reply, expected, text = replays[entry['index']]
        parity(reply, read_unary(root / entry['unary'], body, expected, text, require_timing=False))
    fixture_evidence(root, client)
    require(report['capture_started_ns'] < report['task_started_ns'] <= receipts[0]['started_ns'] and
            receipts[-1]['finished_ns'] <= report['task_finished_ns'] < report['capture_finished_ns'] and
            report['task_ms'] == (report['task_finished_ns'] - report['task_started_ns']) / 1e6, 'whole-task boundary changed')
    return report


def compare_reports(before, after):
    require(len(before) == len(after) == 5, 'need all five pairs')
    common = before[0]
    pairs, chronology, unmatched, changed = [], [], [], []
    server_instances = set()
    for number, (base, candidate) in enumerate(zip(before, after), 1):
        for arm, run in (('before', base), ('after', candidate)):
            require(run['status'] == 'observed-needs-five-pair-comparison', 'failed task outcome')
            require(run['arm'] == arm and run['pair'] == number, 'mismatched pair/arm')
            require(run['capture_started_ns'] < run['capture_finished_ns'], 'invalid capture boundary')
            for key in ('plan', 'plan_sha256', 'sources', 'omp', 'sampling', 'thinking', 'host'):
                if run[key] != common[key]:
                    raise UnmatchedInput('mismatched inputs/settings: ' + key)
            require(run['fixture']['verified'], 'failed fixture')
            require(run['task_completed'] and run['observations'], 'missing completed task observations')
            require(all(row['thinking_controls'] == run['observations'][0]['thinking_controls']
                        for row in run['observations']), 'changed thinking dialect within task')
            for index, row in enumerate(run['observations']):
                counts = row['prefix']
                require(type(counts['cached_tokens']) is int and counts['cached_tokens'] >= 0 and
                        (index != 0 or counts['cached_tokens'] == 0), 'invalid observed cache count')
            require(type(run['task_ms']) in (int, float) and math.isfinite(run['task_ms']) and run['task_ms'] > 0, 'invalid whole-task time')
            instance = (run['server']['pid'], run['host']['boot'])
            require(instance not in server_instances, 'cache policy requires a fresh dedicated server per task')
            server_instances.add(instance)
        matched = len(base['observations']) == len(candidate['observations']) and all(
            left['body'] == right['body'] and left['thinking_controls'] == right['thinking_controls']
            for left, right in zip(base['observations'], candidate['observations']))
        if not matched:
            unmatched.append(number)
        elif any(left['generated'] != right['generated'] for left, right in
                 zip(base['observations'], candidate['observations'])):
            changed.append(number)
        ordered = (base, candidate) if number % 2 else (candidate, base)
        chronology.extend(ordered)
        pairs.append({'pair': number, 'order': [r['arm'] for r in ordered],
                      'before_ms': base['task_ms'], 'after_ms': candidate['task_ms'],
                      'ratio': candidate['task_ms'] / base['task_ms']})
    require(all(left['capture_finished_ns'] < right['capture_started_ns'] for left, right in zip(chronology, chronology[1:])),
            'not five complete alternating, nonoverlapping pairs')
    ratio = statistics.median(p['ratio'] for p in pairs)
    return {'schema': SCHEMA, 'status': 'fail' if changed else 'inconclusive-unmatched-input' if unmatched else 'pass' if ratio <= 1.01 else 'fail',
            'pairs': pairs, 'task_completed': True,
            'greedy_comparison': {'status': 'fail' if changed else 'inconclusive' if unmatched else 'pass',
                                  'unmatched_pairs': unmatched, 'changed_output_pairs': changed},
            'timing': {'status': 'pass' if ratio <= 1.01 else 'fail', 'matched_inputs': not unmatched},
            'frozen_oracle': {arm: [r['frozen_oracle'] for r in runs] for arm, runs in (('before', before), ('after', after))},
            'thinking': {'requested_omp_level': common['thinking'], 'scope': THINKING_SCOPE,
                         'observed': {arm: [{
                             'request_controls': run['observations'][0]['thinking_controls'],
                             'native_reasoning_present': any(row['generated'].get('reasoning')
                                                             for row in run['observations'])}
                             for run in runs] for arm, runs in (('before', before), ('after', after))}},
            'cache': {arm: [[row['prefix']['cached_tokens'] for row in r['observations']] for r in runs]
                      for arm, runs in (('before', before), ('after', after))},
            'median_after_before_ratio': ratio, 'limit': 1.01,
            'scope': 'A1 whole-task facts/timing; frozen oracle and observed cache separate; token IDs unmeasured'}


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
    from omp_port_cohort import add_commands, capture_cohort, replay_wave
    from omp_port_restart import resume_cohort
    add_commands(commands)
    args = parser.parse_args()
    if args.action in ('capture', 'capture-cohort', 'resume-cohort', 'replay-wave'):
        def terminate(signum, frame):
            raise KeyboardInterrupt('terminated')
        signal.signal(signal.SIGTERM, terminate)
        {'capture': capture, 'capture-cohort': capture_cohort, 'resume-cohort': resume_cohort,
         'replay-wave': replay_wave}[args.action](args)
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

"""A2 cohort evidence for omp_port_control; parent owns every server lifecycle."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time

import omp_port_control as control
from adr066_reference_task_proxy import _headers, _length
from deepseek_omp_wire import MAX_BYTES, StreamFraming

SCHEMA = 'hf2q.omp-port-cohort.v1'
WAVE_SCHEMA = 'hf2q.omp-port-wave.v1'
require = control.require
save = control.save
loads = control.loads


def _sources():
    helper = Path(__file__).with_name('omp_port_restart.py')
    return {**control.sources(), Path(__file__).name: control.digest(Path(__file__)),
            helper.name: control.digest(helper)}


def _plan(plan, count):
    require(type(count) is int and count in (1, 4), 'need one or four actual clients')
    require('sentinel' not in plan and 'client_root' not in plan and
            isinstance(plan.get('clients'), list) and len(plan['clients']) == count,
            'cohort plan replaces sentinel/client_root with clients[{sentinel,client_root}]')
    require(plan['cache_policy'] == 'fresh-server-per-cohort', 'need fresh-server-per-cohort policy')
    roots, sentinels = [], []
    for rank in plan['clients']:
        require(set(rank) == {'sentinel', 'client_root'}, 'unexpected rank plan fields')
        single = {k: v for k, v in plan.items() if k != 'clients'}
        single.update(rank, cache_policy='fresh-server-per-task')
        control.validate_plan(single)
        roots.append(Path(rank['client_root']))
        sentinels.append(rank['sentinel'])
    require(len(set(roots)) == count and len(set(sentinels)) == count, 'shared root/sentinel')
    require(all(not a.is_relative_to(b) and not b.is_relative_to(a)
                for i, a in enumerate(roots) for b in roots[i + 1:]), 'nested client roots')
    require(all(a not in b and b not in a for i, a in enumerate(sentinels)
                for b in sentinels[i + 1:]), 'ambiguous rank sentinels')
    return roots


def _request(directory):
    raw = (directory / 'request.http').read_bytes()
    require(len(raw) <= MAX_BYTES, 'request exceeds wire budget')
    head, separator, payload = raw.partition(b'\r\n\r\n')
    first, headers = _headers(head)
    require(separator and first == 'POST /v1/chat/completions HTTP/1.1' and
            _length(headers) == len(payload) and 'transfer-encoding' not in headers and
            'expect' not in headers and headers.get('content-encoding', 'identity') == 'identity',
            'unsupported original request framing')
    require('x-hf2q-session-id' not in headers, 'vendor session header forbidden')
    body = loads(payload)
    require(body['stream'] is True, 'need original streaming request')
    return raw, body, {'request_sha256': hashlib.sha256(raw).hexdigest(),
                       'request_json_sha256': hashlib.sha256(payload).hexdigest(),
                       'vendor_session_header_absent': True}


def _native_lines(raw):
    result = []
    for number, line in enumerate(raw.splitlines(), 1):
        try:
            event = loads(line)
        except (ValueError, UnicodeError):
            continue  # Retained verbatim in server.log, including non-tracing startup output.
        if not isinstance(event, dict):
            continue
        fields = event.get('fields', {})
        if not isinstance(fields, dict) or 'inkling_record' not in fields:
            continue
        record = fields['inkling_record']
        if isinstance(record, str):
            record = loads(record)
        require(isinstance(record, dict) and record.get('kind') in ('tokens', 'service', 'commit') and
                isinstance(record.get('id'), str) and record['id'], 'invalid native debug record')
        result.append({'log_line': number, 'record': record})
    return result


def _log_start(path):
    require(path.is_absolute() and path.is_file() and not path.is_symlink(), 'need regular absolute server log')
    with path.open('rb') as stream:
        info = os.fstat(stream.fileno())
        raw = stream.read()
    require(not _native_lines(raw), 'server already served native requests; need a fresh/restarted generation log')
    require(not raw or raw.endswith(b'\n'), 'incomplete server log at admission boundary')
    return {'path': str(path), 'device': info.st_dev, 'inode': info.st_ino,
            'start_offset': len(raw), 'start_sha256': hashlib.sha256(raw).hexdigest()}


def _log_finish(output, start):
    path = Path(start['path'])
    with path.open('rb') as stream:
        info = os.fstat(stream.fileno())
        raw = stream.read()
    require([info.st_dev, info.st_ino] == [start['device'], start['inode']] and
            hashlib.sha256(raw[:start['start_offset']]).hexdigest() == start['start_sha256'],
            'server log replaced/truncated/rewritten')
    require(raw.endswith(b'\n'), 'incomplete server log at export boundary')
    (output / 'server.log').write_bytes(raw)
    records = _native_lines(raw)
    require(records, 'missing native inkling_record debug JSON; enable --log-format json --log-level debug')
    (output / 'native-records.jsonl').write_bytes(b''.join(control.encode(row) + b'\n' for row in records))
    return records, {**start, 'end_offset': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
                     'snapshot': 'server.log', 'records': 'native-records.jsonl'}


def _retain_log(output, report, log):
    if log is not None and not (output / 'server.log').exists():
        try:
            _, report['server_log'] = _log_finish(output, log)
        except (OSError, ValueError, KeyError, TypeError) as error:
            report['server_log_export_failure'] = f'{type(error).__name__}: {error}'


def _integer(value, label):
    require(type(value) is int and value >= 0, 'invalid native ' + label)
    return value


def _native_request(records, response, expected_cache=None):
    identity = response['response_id']
    numbered = [(i, row['record']) for i, row in enumerate(records) if row['record']['id'] == identity]
    prompts = [(i, r) for i, r in numbered if r['kind'] == 'tokens' and r['stage'] == 'prompt']
    terminals = [(i, r) for i, r in numbered if r['kind'] == 'tokens' and r['stage'] != 'prompt']
    commits = [(i, r) for i, r in numbered if r['kind'] == 'commit']
    services = [(i, r) for i, r in numbered if r['kind'] == 'service']
    require(len(prompts) == len(terminals) == len(commits) == 1 and services,
            'need complete prompt/terminal/service/commit records for ' + identity)
    pi, prompt = prompts[0]
    ti, terminal = terminals[0]
    ci, commit = commits[0]
    p, c, n = control.usage_counts(response['usage'])
    require(p > 0 and n > 0 and 0 <= c < p, 'invalid prompt/completion/cache usage')
    for row, size in ((prompt, p), (terminal, n)):
        require(isinstance(row['ids'], list) and len(row['ids']) == size and
                all(type(token) is int and 0 <= token <= 0xffffffff for token in row['ids']),
                'native token IDs disagree with wire usage')
        recovery = row['recovery']
        _integer(row['cached'], 'cached')
        require(row['cached'] == c and isinstance(recovery, dict) and recovery['cached'] == c and
                recovery['prompt'] == p and recovery['source'] in ('cold', 'live', 'predecessor', 'ancestor', 'disk'),
                'native recovery counters disagree with wire')
        for key in ('cached', 'prompt', 'live_lcp', 'parent'):
            _integer(recovery[key], key)
        require(type(recovery['preserved']) is bool and type(recovery['spilled']) is bool and
                isinstance(recovery['decoder'], str), 'invalid recovery provenance')
    require(prompt['recovery'] == terminal['recovery'] and prompt['terminal'] is None and
            terminal['stage'] == response['finish_reason'], 'changed recovery/terminal stage')
    _integer(terminal['terminal'], 'terminal token')
    require(terminal['terminal'] <= 0xffffffff, 'invalid terminal token')
    owner = (commit['slot'], commit['generation'])
    for value in owner:
        _integer(value, 'slot/generation')
    cursor, total, partitions, decode_rows, last_round = c, 0, [], [], -1
    prefill_finished = False
    for offset, (index, service) in enumerate(services):
        _integer(service['cached'], 'service cached')
        require(pi < index < ci and (service['slot'], service['generation']) == owner and
                service['cached'] == c and service['cancelled'] is False and
                type(service['pending']) is bool and type(service['finished']) is bool and
                service['finished'] == (offset == len(services) - 1), 'inconsistent native service ownership/lifecycle')
        before = _integer(service['before'], 'before')
        after = _integer(service['after'], 'after')
        current_round = _integer(service['round'], 'round')
        require(current_round > last_round and before == cursor and after >= before,
                'noncontinuous native committed cursor/round')
        last_round, cursor = current_round, after
        generated = _integer(service['generated'], 'generated')
        require(generated <= n, 'native generated counter exceeds terminal IDs')
        for key in ('stages', 'cap'):
            _integer(service[key], key)
        if service['phase'] == 'prefill':
            require(not prefill_finished and after <= p, 'prefill after decode/outside prompt')
            total += after - before
            if after > before:
                partitions.append([before, after])
        else:
            require(service['phase'] == 'decode' and before >= p, 'invalid native service phase')
            prefill_finished = True
            if after > before:
                require(after == before + 1, 'decode must consume one generated row')
                decode_rows.append([before, after])
    require(partitions and partitions[0][0] == c and partitions[-1][1] == p and total == p - c and
            services[-1][1]['generated'] == n and services[-1][0] > ti and pi < ti < ci and commit['published'] is True,
            'missing complete actual prefill/terminal/publication')
    _integer(commit['cursor'], 'settled cursor')
    if commit['retained_cursor'] is not None:
        _integer(commit['retained_cursor'], 'retained cursor')
    source = prompt['recovery']['source']
    if expected_cache == 'cold':
        require(c == 0 and source == 'cold' and total == p, 'expected cold generation restored state')
    elif expected_cache == 'disk':
        require(c > 0 and source == 'disk', 'expected positive authenticated disk hit')
    return {'response_id': identity, 'prompt_record': pi, 'terminal_record': ti,
            'service_records': [i for i, _ in services], 'commit_record': ci,
            'prompt_tokens': p, 'completion_tokens': n, 'cached_tokens': c,
            'actual_new_prefill': total, 'partitions': partitions, 'decode_rows': decode_rows,
            'slot': owner[0], 'generation': owner[1], 'recovery': prompt['recovery'],
            'commit': commit}


def _native_export(output, records, requests, expected_cache=None):
    ids = [reply['response_id'] for _, _, _, reply in requests]
    require(len(set(ids)) == len(ids) and {r['record']['id'] for r in records} == set(ids),
            'duplicate response IDs or foreign native requests in owned server log')
    mappings = []
    for rank, row, directory, reply in requests:
        _, _, hashes = _request(directory)
        native = _native_request(records, reply, expected_cache)
        mappings.append({'rank': rank, 'index': row['index'], 'turn': row['turn'], 'phase': row['phase'],
                         'server_generation': 0, 'wire': directory.relative_to(output).as_posix(), **hashes, **native})
    save(output / 'native-request-map.json', mappings)
    return mappings


def _server(args, plan, report):
    report['host'] = control.host_identity()
    command = control.listener(args.server_pid, args.port, plan, args.arm)
    birth = subprocess.check_output(['/bin/ps', '-ww', '-p', str(args.server_pid), '-o', 'lstart='],
                                    text=True, timeout=5).strip()
    report['server_generations'] = [{'pid': args.server_pid, 'port': args.port, 'command': command,
                                     'process_started': birth, 'boot': report['host']['boot'],
                                     'listener_verified': True, 'lifecycle_owner': 'parent'}]
    artifacts = {entry['path']: entry for entry in [plan['binaries'][args.arm], *plan['artifacts']]}
    report['artifacts'] = {path: control.checked_artifact(entry) for path, entry in artifacts.items()}
    return _log_start(args.server_log)


def _unchanged(args, plan, report):
    server = report['server_generations'][0]
    require(control.listener(args.server_pid, args.port, plan, args.arm) == server['command'] and
            subprocess.check_output(['/bin/ps', '-ww', '-p', str(args.server_pid), '-o', 'lstart='],
                                    text=True, timeout=5).strip() == server['process_started'], 'server generation changed')
    server['listener_verified_at_finish'] = True
    for path, identity in report['artifacts'].items():
        info = Path(path).stat()
        require([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns] == identity,
                'source artifact changed')
    require(_sources() == report['sources'], 'collector source changed')


def _base(args, schema, plan_bytes, plan):
    return {'schema': schema, 'status': 'failed', 'plan': plan, 'arm': args.arm,
            'plan_sha256': hashlib.sha256(plan_bytes).hexdigest(), 'sources': _sources(),
            'omp': control.PIN, 'sampling': control.SETTINGS, 'thinking': 'off',
            'thinking_scope': control.THINKING_SCOPE, 'started_utc': datetime.now(timezone.utc).isoformat(),
            'capture_started_ns': time.monotonic_ns(), 'clients': [], 'proxy_cleanup': [],
            'ttft_boundary': 'first non-whitespace content/reasoning/tool delta minus recording-proxy request receipt',
            'unmeasured': ['physical-partition numerical equivalence (parent G3 consumer)',
                           'peak memory/swap', 'thermal state'],
            'server_cleanup': 'parent-owned server deliberately left running; parent must stop/reap it'}


def _finish(output, report):
    report['capture_finished_ns'] = time.monotonic_ns()
    report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    report['files'] = control.evidence_files(output)
    save(output / 'summary.json', report)
    print(json.dumps({'status': report['status'], 'summary': str(output / 'summary.json')}))


def _overlap(receipts, label):
    start = max(r['started_ns'] for r in receipts)
    end = min(r['finished_ns'] for r in receipts)
    require(start < end, 'no process overlap: ' + label)
    return {'started_ns': start, 'finished_ns': end, 'overlap_ns': end - start}


def _wire_overlap(records, label, *, required=True):
    start = max(r['send_finished_ns'] for r in records)
    end = min(r['finished_ns'] for r in records)
    overlaps = start < end
    require(not required or overlaps, 'no wire overlap: ' + label)
    return {'send_finished_ns': start, 'finished_ns': end, 'overlaps': overlaps,
            'overlap_ns': max(0, end - start), 'gap_ns': max(0, start - end)}


def _cohort_waves(clients, streams):
    require(len({len(stream) for stream in streams}) == 1, 'rank request counts differ; no matched request waves')
    waves = []
    for index in range(len(streams[0])):
        rows = [client['observations'][index] for client in clients]
        require(len({(row['turn'], row['phase']) for row in rows}) == 1, 'crossed rank request waves')
        leading = index == 0 or rows[0]['turn'] != clients[0]['observations'][index - 1]['turn']
        waves.append({'index': index, 'turn': rows[0]['turn'], 'phase': rows[0]['phase'],
                      'leading_request': leading,
                      'wire': _wire_overlap([stream[index] for stream in streams], str(index), required=leading)})
    return waves


def capture_cohort(args):
    plan_bytes = args.plan.read_bytes()
    plan = loads(plan_bytes)
    roots = _plan(plan, args.clients)
    output = args.out.resolve()
    for root in roots:
        require(not root.exists() and not root.is_symlink() and root.parent.is_dir(), 'client root must be absent with existing parent')
        require(not root.is_relative_to(output) and not output.is_relative_to(root), 'output/client roots must be disjoint')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    save_plan = output / 'plan.json'
    save_plan.write_bytes(plan_bytes)
    report = _base(args, SCHEMA, plan_bytes, plan)
    report.update(count=args.clients, cache_policy=plan['cache_policy'],
                  cache_expectation='cold-bootstrap-positive-followups', overlap=[], unary_replays=[])
    clients, proxies, receipts, rank_outputs = [], [], [[] for _ in roots], []
    log = None
    try:
        require(all(root.parent.stat().st_dev == output.stat().st_dev for root in roots), 'roots must share evidence filesystem')
        log = _server(args, plan, report)
        identity = output / 'identity'
        identity.mkdir()
        report['client_identity'] = control.verify_client(args.omp_bin.resolve(strict=True), identity)
        with ExitStack() as stack:
            for rank, (root, rank_plan) in enumerate(zip(roots, plan['clients'])):
                directory = output / f'rank-{rank}'
                directory.mkdir()
                rank_outputs.append(directory)
                proxy = stack.enter_context(control.HF2QProxy(directory / 'proxy', args.port, rank_plan['sentinel'], control.TIMEOUT))
                proxies.append(proxy)
                client = control.prepare_client(root, args.omp_bin, proxy.port, plan['model'], 'off',
                                                rank_plan['sentinel'], control.SETTINGS, hf2q_family=plan['family'])
                clients.append(client)
                control._client_inputs(client, root)
            for key in ('session_id', 'workspace', 'session_dir'):
                require(len({client[key] for client in clients}) == args.clients, 'shared client ' + key)
            require(len({proxy.port for proxy in proxies}) == args.clients, 'shared proxy listener')
            report['task_started_ns'] = time.monotonic_ns()
            with ThreadPoolExecutor(max_workers=args.clients) as pool:
                for turn in range(-1, len(control.TURNS)):
                    barrier = threading.Barrier(args.clients)
                    for proxy, client in zip(proxies, clients):
                        proxy.associate(client['session_id'], turn + 1)
                    def run(client):
                        barrier.wait(timeout=30)
                        return control.run_task_turn(client, args.omp_bin, turn, control.TIMEOUT * 2 + 30)
                    jobs = [pool.submit(run, client) for client in clients]
                    wave = [job.result() for job in jobs]
                    for receipt, history in zip(wave, receipts):
                        history.append(receipt)
                    report['overlap'].append({'turn': turn, 'process': _overlap(wave, str(turn))})
            report['task_finished_ns'] = time.monotonic_ns()
            report['task_makespan_ms'] = (report['task_finished_ns'] - report['task_started_ns']) / 1e6
        require(all(proxy.cleanup['complete'] for proxy in proxies), 'incomplete cohort proxy cleanup')
        streams, requests, response_ids = [], [], set()
        for rank, (client, history, directory) in enumerate(zip(clients, receipts, rank_outputs)):
            frozen = {'passed': all(r['frozen_oracle']['passed'] for r in history),
                      'turns': [r['frozen_oracle'] for r in history]}
            require(len(history) == 7 and frozen['passed'], 'all seven frozen oracle verdicts must pass for every rank')
            fixture = control.verify_fixture(client)
            require(fixture['passed'] and fixture['verified'] and 'test result: ok. 4 passed' in
                    (Path(client['root']) / 'fixture-verification/cargo/stdout.bin').read_text(), 'failed four-test fixture')
            rows, _ = control.inspect_streams(directory, client, history)
            rank_streams = []
            for row in rows:
                wire = directory / row['wire']
                body, reply, record = control.read_stream(wire, require_timing=False)
                _, original, hashes = _request(wire)
                require(body == original and reply['response_id'] not in response_ids, 'changed request or duplicate response ID')
                response_ids.add(reply['response_id'])
                for other in plan['clients']:
                    if other['sentinel'] != client['sentinel']:
                        require(other['sentinel'].encode() not in control.encode(body) and
                                other['sentinel'].encode() not in control.encode(reply), 'foreign rank sentinel leakage')
                row.update(hashes)
                requests.append((rank, row, wire, reply))
                rank_streams.append(record)
            streams.append(rank_streams)
            report['clients'].append({'rank': rank, 'session_id': client['session_id'], 'sentinel': client['sentinel'],
                                      'root': client['root'], 'workspace': client['workspace'], 'proxy_port': proxies[rank].port,
                                      'task_completed': True, 'frozen_oracle': frozen, 'fixture': fixture,
                                      'observations': rows})
        report['request_waves'] = _cohort_waves(report['clients'], streams)
        require(control.digest(args.omp_bin) == control.PIN['sha256'], 'OMP binary changed')
        _unchanged(args, plan, report)
        records, report['server_log'] = _log_finish(output, log)
        report['native_request_map'] = _native_export(output, records, requests)
        for entry in report['native_request_map']:
            if entry['index'] == 0:
                require(entry['cached_tokens'] == 0 and entry['recovery']['source'] == 'cold',
                        'cohort bootstrap must be cold for every rank')
            else:
                require(entry['cached_tokens'] > 0, 'measured follow-up did not reuse a native prefix')
        report['status'] = 'captured-needs-parent-g3-proof'
    except BaseException as error:
        report['failure'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        report['proxy_cleanup'] = [proxy.cleanup for proxy in proxies]
        for rank, root in enumerate(roots):
            if root.exists():
                directory = output / f'rank-{rank}'
                directory.mkdir(exist_ok=True)
                root.rename(directory / 'client')
        _retain_log(output, report, log)
        _finish(output, report)


def _receipts(directory, client):
    receipts = []
    for turn, name in zip(range(-1, len(control.TURNS)), ['bootstrap', *[f'{i:02}' for i in range(len(control.TURNS))]]):
        evidence = directory / 'client/turns' / name
        receipt = loads((evidence / 'a1-receipt.json').read_bytes())
        original = loads((evidence / 'receipt.json').read_bytes())
        require(control.digest(evidence / 'receipt.json') == receipt['process_receipt_sha256'] and
                all(receipt[k] == v for k, v in original.items()), 'changed original process receipt')
        facts = control.task_output(original, client, turn, evidence / 'stdout.bin')
        require(all(receipt[k] == v for k, v in facts.items()) and receipt['valid'] and
                receipt['frozen_oracle']['passed'] and receipt['turn'] == turn and
                receipt['session_id'] == client['session_id'], 'failed/changed frozen native turn')
        require(receipt['session_files_before'] == (receipts[-1]['session_files_after'] if receipts else {}),
                'changed persisted session between turns')
        require(('--resume' in receipt['argv']) == (turn >= 0), 'wrong resume invocation')
        if turn >= 0:
            require(receipt['argv'][receipt['argv'].index('--resume') + 1] == receipts[-1]['session_path'], 'wrong native resume')
        receipts.append(receipt)
    for name, sha in receipts[-1]['session_files_after'].items():
        relative = Path(name).relative_to(Path(client['root']))
        require(control.digest(directory / 'client' / relative) == sha, 'changed native protocol history')
    return receipts


def load_cohort(root):
    report = loads((root / 'summary.json').read_bytes())
    require(report['schema'] == SCHEMA and report['status'] == 'captured-needs-parent-g3-proof', 'failed cohort capture')
    _plan(report['plan'], report['count'])
    require(report['sources'] == _sources() and report['omp'] == control.PIN and
            report['sampling'] == control.SETTINGS and report['thinking'] == 'off', 'changed source/client/settings')
    require(control.digest(root / 'plan.json') == report['plan_sha256'] and
            loads((root / 'plan.json').read_bytes()) == report['plan'], 'changed frozen cohort plan')
    files = control.evidence_files(root)
    files.pop('summary.json', None)
    require(files == report['files'], 'changed/missing raw cohort evidence')
    require(len(report['clients']) == report['count'] == len(report['proxy_cleanup']) and
            all(cleanup['complete'] for cleanup in report['proxy_cleanup']), 'incomplete cohort/process cleanup')
    histories, streams, requests = [], [], []
    for rank, rank_plan in enumerate(report['plan']['clients']):
        directory = root / f'rank-{rank}'
        client = loads((directory / 'client/client.json').read_bytes())
        require(client['root'] == rank_plan['client_root'] and client['workspace'] == str(Path(client['root']) / 'workspace') and
                client['sentinel'] == rank_plan['sentinel'] and client['model'] == report['plan']['model'], 'changed rank input')
        control._client_inputs(client, directory / 'client')
        history = _receipts(directory, client)
        histories.append(history)
        rows, _ = control.inspect_streams(directory, client, history)
        records = []
        for row in rows:
            wire = directory / row['wire']
            _, _, hashes = _request(wire)
            row.update(hashes)
            _, reply, record = control.read_stream(wire, require_timing=False)
            requests.append((rank, row, wire, reply))
            records.append(record)
        streams.append(records)
        observed = report['clients'][rank]
        require(observed['rank'] == rank and observed['session_id'] == client['session_id'] and
                observed['sentinel'] == client['sentinel'] and observed['task_completed'] and
                observed['frozen_oracle'] == {'passed': True, 'turns': [r['frozen_oracle'] for r in history]} and
                observed['observations'] == rows, 'reported cohort differs from raw native/wire evidence')
        control.fixture_evidence(directory, client)
    require(report['capture_started_ns'] < report['task_started_ns'] <= min(h[0]['started_ns'] for h in histories) and
            max(h[-1]['finished_ns'] for h in histories) <= report['task_finished_ns'] < report['capture_finished_ns'] and
            report['task_makespan_ms'] == (report['task_finished_ns'] - report['task_started_ns']) / 1e6 and
            all(max(h[turn]['finished_ns'] for h in histories) <= min(h[turn + 1]['started_ns'] for h in histories)
                for turn in range(6)), 'changed cohort timing/per-turn barrier boundaries')
    overlap = [{'turn': turn - 1, 'process': _overlap([h[turn] for h in histories], str(turn))}
               for turn in range(7)]
    require(overlap == report['overlap'], 'changed process overlap')
    require(_cohort_waves(report['clients'], streams) == report['request_waves'], 'changed wire overlap')
    records = _native_lines((root / 'server.log').read_bytes())
    require((root / 'native-records.jsonl').read_bytes() == b''.join(control.encode(row) + b'\n' for row in records),
            'changed native record export')
    # Reconstruct without rewriting any frozen evidence.
    mapping = []
    for rank, row, directory, reply in requests:
        _, _, hashes = _request(directory)
        mapping.append({'rank': rank, 'index': row['index'], 'turn': row['turn'], 'phase': row['phase'],
                        'server_generation': 0, 'wire': directory.relative_to(root).as_posix(), **hashes,
                        **_native_request(records, reply)})
    require(mapping == report['native_request_map'] == loads((root / 'native-request-map.json').read_bytes()),
            'changed native request mapping')
    require(report['cache_expectation'] == 'cold-bootstrap-positive-followups' and
            all((entry['cached_tokens'] == 0 and entry['recovery']['source'] == 'cold')
                if entry['index'] == 0 else entry['cached_tokens'] > 0 for entry in mapping),
            'missing expected measured cold/warm cache evidence')
    ids = [entry['response_id'] for entry in mapping]
    require(len(set(ids)) == len(ids) and set(ids) == {r['record']['id'] for r in records}, 'foreign/duplicate native response')
    return report


class _ReplayProxy(control.HF2QProxy):
    """Wait for the actual recorder receipt before closing replay listeners."""
    def __init__(self, *args):
        super().__init__(*args)
        self.completed = threading.Event()

    def _transaction(self, *args):
        try:
            return super()._transaction(*args)
        finally:
            self.completed.set()


def _send_original(proxy, raw, barrier):
    barrier.wait(timeout=30)
    started = time.monotonic_ns()
    received = 0
    with socket.create_connection(('127.0.0.1', proxy.port), timeout=control.TIMEOUT) as connection:
        deadline = time.monotonic() + control.TIMEOUT
        connection.sendall(raw)
        parser = StreamFraming()
        while not parser.framed:
            remaining = deadline - time.monotonic()
            require(remaining > 0, 'original-request replay deadline exceeded')
            connection.settimeout(remaining)
            block = connection.recv(min(65536, MAX_BYTES - received + 1))
            require(block, 'truncated replay stream')
            received += len(block)
            require(received <= MAX_BYTES, 'replay response exceeds budget')
            parser.feed(block)
        parser.finish()
    require(proxy.completed.wait(timeout=control.TIMEOUT), 'replay recorder did not finish')
    return {'started_ns': started, 'finished_ns': time.monotonic_ns(), 'socket_closed': connection.fileno() == -1,
            'request_bytes': len(raw), 'response_bytes': received}


def load_capture(root):
    """Dispatch validated original cohorts and genuine restarted-client captures."""
    schema = loads((root / 'summary.json').read_bytes())['schema']
    if schema == SCHEMA:
        return load_cohort(root)
    from omp_port_restart import SCHEMA as restart_schema, load_restart
    require(schema == restart_schema, 'unsupported capture schema')
    return load_restart(root)


def replay_wave(args):
    source_root = args.capture.resolve(strict=True)
    captured = load_capture(source_root)
    require(type(args.wave) is int and 0 <= args.wave < len(captured['request_waves']), 'invalid captured request wave index')
    plan_bytes = args.plan.read_bytes()
    plan = loads(plan_bytes)
    _plan(plan, captured['count'])
    require(plan == captured['plan'] and args.arm == captured['arm'], 'replay must preserve exact source-bound runtime/model plan')
    output = args.out.resolve()
    require(not output.is_relative_to(source_root) and not source_root.is_relative_to(output), 'replay/capture outputs must be disjoint')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    (output / 'plan.json').write_bytes(plan_bytes)
    report = _base(args, WAVE_SCHEMA, plan_bytes, plan)
    report.update(capture=str(source_root), capture_summary_sha256=control.digest(source_root / 'summary.json'),
                  source_server_generations=captured['server_generations'],
                  count=captured['count'], wave=args.wave, expected_cache=args.expect_cache,
                  comparisons=[], sender_cleanup=[])
    proxies = []
    log = None
    try:
        log = _server(args, plan, report)
        source_server = captured['server_generations'][0]
        current = report['server_generations'][0]
        require((current['pid'], current['process_started'], current['boot']) !=
                (source_server['pid'], source_server['process_started'], source_server['boot']),
                'wave replay requires parent-owned fresh/restarted process, not measured capture server')
        require(report['host'] == captured['host'], 'replay host differs from capture')
        originals, requests = [], []
        with ExitStack() as stack:
            for rank, client in enumerate(captured['clients']):
                directory = output / f'rank-{rank}'
                directory.mkdir()
                row = client['observations'][args.wave]
                wire = source_root / f'rank-{rank}' / row['wire']
                raw, body, hashes = _request(wire)
                _, reply, _ = control.read_stream(wire, require_timing=False)
                originals.append((rank, row, raw, body, hashes, reply))
                proxy = stack.enter_context(_ReplayProxy(directory / 'proxy', args.port, client['sentinel'], control.TIMEOUT))
                proxies.append(proxy)
                proxy.associate(client['session_id'], row['turn'] + 1)
            barrier = threading.Barrier(captured['count'])
            report['task_started_ns'] = time.monotonic_ns()
            with ThreadPoolExecutor(max_workers=captured['count']) as pool:
                jobs = [pool.submit(_send_original, proxy, original[2], barrier)
                        for proxy, original in zip(proxies, originals)]
                report['sender_cleanup'] = [job.result() for job in jobs]
            report['task_finished_ns'] = time.monotonic_ns()
        require(all(proxy.cleanup['complete'] and len(proxy.records) == 1 for proxy in proxies) and
                all(sender['socket_closed'] for sender in report['sender_cleanup']), 'incomplete wave transport cleanup')
        transport = []
        for original, proxy in zip(originals, proxies):
            rank, row, raw, body, hashes, source_reply = original
            wire = proxy.records[0]
            replay_body, reply, record = control.read_stream(wire, require_timing=False)
            replay_raw, original_body, replay_hashes = _request(wire)
            require(replay_raw == raw and replay_body == original_body == body and replay_hashes == hashes,
                    'captured request bytes/JSON/tool IDs changed during replay')
            require(reply['response_id'] not in {entry['response_id'] for entry in captured['native_request_map']},
                    'replay reused captured response identity')
            requests.append((rank, row, wire, reply))
            transport.append(record)
            report['comparisons'].append({'rank': rank, 'index': row['index'], 'turn': row['turn'], 'phase': row['phase'],
                                          **hashes, 'original_request_bytes_identical': True,
                                          'source_response_id': source_reply['response_id'], 'response_id': reply['response_id'],
                                          'source_measured': row['measured'], 'replay_measured': control.metrics(reply),
                                          'source_generated': control.semantic(source_reply), 'replay_generated': control.semantic(reply)})
        leading = captured['request_waves'][args.wave]['leading_request']
        report['overlap'] = {'senders': _overlap(report['sender_cleanup'], 'wave replay'),
                             'leading_request': leading,
                             'wire': _wire_overlap(transport, 'wave replay', required=leading)}
        _unchanged(args, plan, report)
        records, report['server_log'] = _log_finish(output, log)
        report['native_request_map'] = _native_export(output, records, requests, args.expect_cache)
        source_records = _native_lines((source_root / 'server.log').read_bytes())
        source_maps = {(entry['rank'], entry['index']): entry for entry in captured['native_request_map']}
        for comparison, target, original in zip(report['comparisons'], report['native_request_map'], originals):
            source = source_maps[(comparison['rank'], comparison['index'])]
            source_prompt = source_records[source['prompt_record']]['record']
            target_prompt = records[target['prompt_record']]['record']
            source_terminal = source_records[source['terminal_record']]['record']
            target_terminal = records[target['terminal_record']]['record']
            comparison.update(source_native=source, replay_native=target,
                              prompt_ids_equal=source_prompt['ids'] == target_prompt['ids'],
                              generated_ids_equal=source_terminal['ids'] == target_terminal['ids'],
                              terminal_id_equal=source_terminal['terminal'] == target_terminal['terminal'],
                              semantic_equal=comparison['source_generated'] == comparison['replay_generated'],
                              physical_partitions_equal=source['partitions'] == target['partitions'])
            require(comparison['prompt_ids_equal'] and comparison['generated_ids_equal'] and
                    comparison['terminal_id_equal'] and comparison['semantic_equal'], 'native-ID or exact semantic/tool parity failed')
            control.parity(original[5], requests[comparison['rank']][3])
        report['status'] = 'replayed-needs-parent-g3-proof'
    except BaseException as error:
        report['failure'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        report['proxy_cleanup'] = [proxy.cleanup for proxy in proxies]
        _retain_log(output, report, log)
        _finish(output, report)


def add_commands(commands):
    capture = commands.add_parser('capture-cohort', help='capture one/four genuine OMP clients with per-turn barriers')
    resume = commands.add_parser('resume-cohort', help='restore archived OMP clients and genuinely resume frozen step5 after restart')
    replay = commands.add_parser('replay-wave', help='replay one exact captured request wave on a parent-owned new process')
    for parser in (capture, resume, replay):
        parser.add_argument('--plan', required=True, type=Path)
        parser.add_argument('--arm', required=True, choices=['before', 'after'])
        parser.add_argument('--server-pid', required=True, type=int)
        parser.add_argument('--port', required=True, type=int)
        parser.add_argument('--server-log', required=True, type=Path)
        parser.add_argument('--out', required=True, type=Path)
    capture.add_argument('--clients', required=True, type=int, choices=[1, 4])
    capture.add_argument('--omp-bin', required=True, type=Path)
    resume.add_argument('--capture', required=True, type=Path)
    resume.add_argument('--omp-bin', required=True, type=Path)
    resume.add_argument('--lifecycle', required=True, type=Path,
                        help='parent-authored hf2q.omp-port-restart-lifecycle.v1 JSON; no secret bytes/digests')
    replay.add_argument('--capture', required=True, type=Path)
    replay.add_argument('--wave', required=True, type=int, help='zero-based transaction index across all ranks, not turn number')
    replay.add_argument('--expect-cache', required=True, choices=['cold', 'disk'])

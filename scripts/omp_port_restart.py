"""Genuine frozen OMP continuation after a parent-owned server restart."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import hashlib
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import threading
import time

import omp_port_cohort as cohort
from adr066_reference_task_proxy import _MAX_HANDLERS

control = cohort.control
require = control.require
SCHEMA = 'hf2q.omp-port-restart.v1'
AFTER = 'turns/05/a1-receipt.json'
LABEL = 'restart-05'


class _ResumeProxy(control.HF2QProxy):
    """Keep the archived client's endpoint bytes unchanged, including its port."""
    def __init__(self, *args, port):
        super().__init__(*args)
        self.resume_port = port

    def __enter__(self):
        require(not self._entered, 'proxy cannot be entered twice')
        self.root.mkdir()
        self._entered = True
        try:
            self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._listener.bind(('127.0.0.1', self.resume_port))
            self._listener.listen(_MAX_HANDLERS)
            self._listener.settimeout(0.2)
            self.port = self._listener.getsockname()[1]
            self._accept_thread = threading.Thread(target=self._accept, name='omp-resume-proxy')
            self._accept_thread.start()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise


def _inventory(root):
    """Include archived runtime bytes that the public evidence index omits."""
    canonical = Path(loads_client(root)['root'])
    result = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in sorted(dirs + files):
            path = Path(directory) / name
            info = path.lstat()
            relative = path.relative_to(root).as_posix()
            mode = stat.S_IMODE(info.st_mode)
            if stat.S_ISLNK(info.st_mode):
                require(path.resolve().is_relative_to(root.resolve()) or
                        path.resolve().is_relative_to(canonical),
                        'archived client has escaping symlink: ' + relative)
                result[relative] = {'kind': 'symlink', 'target': os.readlink(path)}
            elif stat.S_ISDIR(info.st_mode):
                result[relative] = {'kind': 'directory', 'mode': mode}
            else:
                require(stat.S_ISREG(info.st_mode), 'unsupported archived special file: ' + relative)
                result[relative] = {'kind': 'file', 'mode': mode, 'bytes': info.st_size,
                                    'sha256': control.digest(path)}
    return result


def loads_client(root):
    return control.loads((root / 'client.json').read_bytes())


def _source(args):
    root = args.capture.resolve(strict=True)
    captured = cohort.load_cohort(root)
    plan_bytes = args.plan.read_bytes()
    plan = control.loads(plan_bytes)
    require(plan == captured['plan'] and args.arm == captured['arm'] and
            hashlib.sha256(plan_bytes).hexdigest() == captured['plan_sha256'],
            'restart must preserve the exact frozen plan and arm')
    return root, captured, plan_bytes, plan


def _generation(server):
    return {key: server[key] for key in ('pid', 'process_started', 'boot')}


def _option(argv, name):
    matches = []
    for index, value in enumerate(argv):
        if value == name:
            require(index + 1 < len(argv), 'missing persistence option value')
            matches.append(argv[index + 1])
        elif value.startswith(name + '='):
            matches.append(value[len(name) + 1:])
    require(len(matches) == 1, 'need exactly one explicit ' + name)
    return matches[0]


def _lifecycle(value, captured, report, plan, *, live=False):
    require(set(value) == {'schema', 'source_summary_sha256', 'source_generation', 'restart_generation',
                           'source_shutdown', 'archive'} and
            value['schema'] == 'hf2q.omp-port-restart-lifecycle.v1' and
            value['source_summary_sha256'] == report['capture_summary_sha256'] and
            value['source_generation'] == _generation(captured['server_generations'][0]) and
            value['restart_generation'] == _generation(report['server_generations'][0]) and
            value['source_shutdown'] == {'graceful': True, 'exit': 0, 'reaped': True, 'listener_gone': True},
            'invalid parent-owned restart lifecycle receipt')
    archive = value['archive']
    require(set(archive) == {'path', 'key_file', 'key_identity_before', 'key_identity_after'},
            'unexpected archive evidence fields; never include key bytes or key digests')
    path, key = Path(archive['path']), Path(archive['key_file'])
    expected = _option(plan['server_args'], '--kv-persist' if plan['server_args'][0] == 'serve' else '--archive')
    require(path.is_absolute() and path == path.resolve() and str(path) == expected and
            key.is_absolute() and key == key.resolve() and not key.is_relative_to(path),
            'archive/key paths differ from canonical persistent plan')
    before, after = archive['key_identity_before'], archive['key_identity_after']
    require(isinstance(before, list) and len(before) == 5 and
            all(type(number) is int and number >= 0 for number in before) and
            before[2] == 32 and before == after, 'key identity changed across restart')
    if plan['server_args'][0] == 'inkling-control':
        require(_option(plan['server_args'], '--archive-key-file') == str(key), 'changed archive key path')
    if live:
        require(path.is_dir() and not path.is_symlink() and key.is_file() and not key.is_symlink(),
                'missing regular archive/key paths')
        info = key.stat()  # Deliberately never open or hash secret key material.
        require([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns] == after,
                'actual key stat differs from lifecycle evidence')


def _preserved_history(source, destination, prior):
    control.tree_snapshot(destination / 'workspace', control.tree_snapshot(source / 'workspace'))
    for name in prior['session_files_after']:
        relative = Path(name).relative_to(Path(loads_client(source)['root']))
        original = (source / relative).read_bytes()
        with (destination / relative).open('rb') as stream:
            require(stream.read(len(original)) == original, 'rewritten prior native session bytes')
    for directory, _, names in os.walk(source / 'turns'):
        for name in names:
            path = Path(directory) / name
            require(control.digest(path) == control.digest(destination / path.relative_to(source)),
                    'rewritten original process receipt/output')


def _restored_client(source, root):
    original = loads_client(source)
    client = copy.deepcopy(original)
    # Only runtime inode bindings change. Never rewrite archived client.json,
    # native sessions, controls, prompts, historical receipts or tool results.
    client['directory_identity'] = {
        name: [info.st_dev, info.st_ino]
        for name in original['directory_identity']
        for info in [(root / name).lstat()]}
    require({k: v for k, v in client.items() if k != 'directory_identity'} ==
            {k: v for k, v in original.items() if k != 'directory_identity'}, 'changed archived client')
    control._client_inputs(client, root)
    from adr066_reference_task_fixture import check_controls
    check_controls(client)
    return client


def _restart_receipt(directory, client, prior):
    evidence = directory / 'client/turns' / LABEL
    receipt = control.loads((evidence / 'a1-receipt.json').read_bytes())
    original = control.loads((evidence / 'receipt.json').read_bytes())
    require(control.digest(evidence / 'receipt.json') == receipt['process_receipt_sha256'] and
            all(receipt[k] == v for k, v in original.items()), 'changed restart process receipt')
    facts = control.task_output(original, client, 5, evidence / 'stdout.bin')
    require(all(receipt[k] == v for k, v in facts.items()) and receipt['valid'] and
            receipt['frozen_oracle']['passed'] and receipt['turn'] == 5 and
            receipt['session_id'] == client['session_id'] and receipt['resumed_from'] == AFTER and
            receipt['session_files_before'] == prior['session_files_after'] and
            receipt['session_path'] == prior['session_path'] and
            receipt['argv'][receipt['argv'].index('--resume') + 1] == prior['session_path'],
            'invalid genuine frozen step5 resume')
    for name, sha in receipt['session_files_after'].items():
        relative = Path(name).relative_to(Path(client['root']))
        require(control.digest(directory / 'client' / relative) == sha, 'changed resumed native history')
    return receipt


def _streams(directory, client, receipt, source_root, source_client, source_ids):
    source_directory = source_root / f"rank-{source_client['rank']}"
    previous, seen = None, set()
    for row in source_client['observations']:
        body, reply, _ = control.read_stream(source_directory / row['wire'], require_timing=False)
        seen.update(call['id'] for call in reply['calls'])
        previous = body, reply
    require(previous is not None and not previous[1]['calls'], 'source lacks complete final assistant')
    historical = len(seen)
    wires = sorted((directory / 'proxy').iterdir())
    require([p.name for p in wires] == [f'{i:06}' for i in range(len(wires))] and
            len(wires) == len(receipt['assistants']), 'missing/retried resumed transactions')
    rows, records, requests = [], [], []
    for index, wire in enumerate(wires):
        body, reply, record = control.read_stream(wire, require_timing=False)
        _, original, hashes = cohort._request(wire)
        require(body == original and record['turn'] == 6 and
                record['session_id'] == client['session_id'] and record['client_id'] == client['sentinel'] and
                receipt['started_ns'] <= record['started_ns'] < record['finished_ns'] <= receipt['finished_ns'],
                'changed resumed wire association/request')
        require(reply['response_id'] not in source_ids, 'foreign/duplicate resumed response ID')
        source_ids.add(reply['response_id'])
        thinking = control.wire_history(client, previous, body, reply, 5, index, receipt, seen)
        row = {'index': index, 'phase': 'tool' if reply['calls'] else 'final', 'turn': 5,
               'thinking_controls': thinking, 'prefix': control.prefix(reply, False),
               'body': control.matched_body(body), 'generated': control.semantic(reply),
               'wire': wire.relative_to(directory).as_posix(), 'measured': control.metrics(reply), **hashes}
        rows.append(row)
        records.append(record)
        requests.append((source_client['rank'], row, wire, reply))
        previous = body, reply
    require(len(seen) - historical == len(receipt['tools']), 'missing actual resumed tool linkage')
    return rows, records, requests


def _cache(mapping):
    require(mapping and all(entry['cached_tokens'] > 0 and entry['commit']['published'] is True and
                            entry['commit']['retained_cursor'] is not None and
                            entry['commit']['retained_cursor'] > 0 for entry in mapping),
            'resume requires positive real reuse and clean publication')
    for entry in mapping:
        require(entry['recovery']['source'] == 'disk' if entry['index'] == 0 else
                entry['recovery']['source'] in ('live', 'predecessor', 'ancestor', 'disk'),
                'leading resume request must restore disk; continuations must reuse actual state')


def resume_cohort(args):
    source_root, captured, plan_bytes, plan = _source(args)
    roots = cohort._plan(plan, captured['count'])
    output = args.out.resolve()
    require(not output.is_relative_to(source_root) and not source_root.is_relative_to(output),
            'restart/source outputs must be disjoint')
    for root in roots:
        require(not root.exists() and not root.is_symlink() and root.parent.is_dir() and
                not root.is_relative_to(output) and not output.is_relative_to(root) and
                not root.is_relative_to(source_root) and not source_root.is_relative_to(root),
                'restore requires absent canonical roots disjoint from evidence')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    (output / 'plan.json').write_bytes(plan_bytes)
    report = cohort._base(args, SCHEMA, plan_bytes, plan)
    report.update(capture=str(source_root), capture_summary_sha256=control.digest(source_root / 'summary.json'),
                  source_server_generations=captured['server_generations'], count=captured['count'],
                  repeated_turn=5, new_task_turns=0, resumed_invocations_per_rank=1,
                  cache_expectation='disk-leading-positive-reuse-continuations', unary_replays=[],
                  restored_clients=[], overlap=[])
    proxies, clients, owned = [], [], []
    log = None
    try:
        require(all(root.parent.stat().st_dev == output.stat().st_dev for root in roots),
                'restored roots must share evidence filesystem')
        log = cohort._server(args, plan, report)
        current, prior = report['server_generations'][0], captured['server_generations'][0]
        require(current['pid'] != prior['pid'] and report['host'] == captured['host'],
                'resume requires a distinct parent-owned server generation on the same host')
        lifecycle_bytes = args.lifecycle.read_bytes()
        lifecycle = control.loads(lifecycle_bytes)
        _lifecycle(lifecycle, captured, report, plan, live=True)
        for protected in (Path(lifecycle['archive']['path']), Path(lifecycle['archive']['key_file'])):
            require(all(not protected.is_relative_to(root) and not root.is_relative_to(protected)
                        for root in [source_root, output, *roots]),
                    'archive/key must be disjoint from all client and evidence roots')
        (output / 'lifecycle.json').write_bytes(lifecycle_bytes)
        report['lifecycle_sha256'] = hashlib.sha256(lifecycle_bytes).hexdigest()
        identity = output / 'identity'
        identity.mkdir()
        report['client_identity'] = control.verify_client(args.omp_bin.resolve(strict=True), identity)
        with ExitStack() as stack:
            for rank, root in enumerate(roots):
                directory = output / f'rank-{rank}'
                directory.mkdir()
                source = source_root / f'rank-{rank}/client'
                manifest = _inventory(source)
                # mkdir establishes ownership before any copy can fail.
                root.mkdir(mode=0o700)
                owned.append((root, directory))
                shutil.copytree(source, root, symlinks=True, dirs_exist_ok=True)
                require(_inventory(root) == manifest, 'restored client bytes/modes differ from archive')
                require(not (root / 'turns' / LABEL).exists(), 'source already contains restart evidence')
                control.save(directory / 'restored-inventory.json', manifest)
                client = _restored_client(source, root)
                clients.append(client)
                control.save(directory / 'live-client.json', client)
                report['restored_clients'].append({'rank': rank, 'root': str(root),
                    'inventory': f'rank-{rank}/restored-inventory.json',
                    'source_client_sha256': control.digest(source / 'client.json'),
                    'live_client': f'rank-{rank}/live-client.json',
                    'directory_identity_before': loads_client(source)['directory_identity'],
                    'directory_identity_after': client['directory_identity']})
                config = control.loads((root / 'agent/models.yml').read_bytes())
                endpoint = config['providers']['hf2q']['baseUrl']
                port = int(re.fullmatch(r'http://127\.0\.0\.1:([0-9]+)/v1', endpoint)[1])
                proxy = stack.enter_context(_ResumeProxy(directory / 'proxy', args.port, client['sentinel'],
                                                        control.TIMEOUT, port=port))
                proxies.append(proxy)
                proxy.associate(client['session_id'], 6)
            barrier = threading.Barrier(captured['count'])
            def run(client):
                barrier.wait(timeout=30)
                return control.run_task_turn(client, args.omp_bin, turn=5, timeout=control.TIMEOUT * 2 + 30,
                                             after=AFTER, evidence_name=LABEL)
            report['task_started_ns'] = time.monotonic_ns()
            with ThreadPoolExecutor(max_workers=captured['count']) as pool:
                jobs = [pool.submit(run, client) for client in clients]
                receipts = [job.result() for job in jobs]
            report['task_finished_ns'] = time.monotonic_ns()
            report['task_makespan_ms'] = (report['task_finished_ns'] - report['task_started_ns']) / 1e6
        require(all(proxy.cleanup['complete'] for proxy in proxies), 'incomplete resumed proxy cleanup')
        report['overlap'] = [{'turn': 5, 'process': cohort._overlap(receipts, 'restart-05')}]
        streams, requests = [], []
        ids = {entry['response_id'] for entry in captured['native_request_map']}
        for rank, (client, receipt) in enumerate(zip(clients, receipts)):
            require(receipt['valid'] and receipt['frozen_oracle']['passed'], 'frozen repeated-step verdict failed')
            directory = output / f'rank-{rank}'
            archived = source_root / f'rank-{rank}/client'
            _preserved_history(archived, Path(client['root']),
                               control.loads((archived / AFTER).read_bytes()))
            rows, transport, rank_requests = _streams(directory, client, receipt, source_root,
                                                    captured['clients'][rank], ids)
            for _, _, wire, reply in rank_requests:
                _, body, _ = cohort._request(wire)
                for other in plan['clients']:
                    if other['sentinel'] != client['sentinel']:
                        require(other['sentinel'].encode() not in control.encode(body) and
                                other['sentinel'].encode() not in control.encode(reply), 'foreign rank sentinel leakage')
            streams.append(transport)
            requests.extend(rank_requests)
            report['clients'].append({'rank': rank, 'session_id': client['session_id'],
                'sentinel': client['sentinel'], 'root': client['root'], 'workspace': client['workspace'],
                'proxy_port': proxies[rank].port, 'repeated_turn': 5, 'new_task_turns': 0,
                'frozen_oracle': receipt['frozen_oracle'], 'actual_tools': len(receipt['tools']),
                'observations': rows})
        report['request_waves'] = cohort._cohort_waves(report['clients'], streams)
        cohort._unchanged(args, plan, report)
        records, report['server_log'] = cohort._log_finish(output, log)
        report['native_request_map'] = cohort._native_export(output, records, requests)
        _cache(report['native_request_map'])
        require(control.digest(args.omp_bin) == control.PIN['sha256'], 'OMP binary changed')
        _lifecycle(lifecycle, captured, report, plan, live=True)
        require(cohort.load_cohort(source_root) == captured, 'frozen source evidence changed')
        for rank in range(captured['count']):
            require(_inventory(source_root / f'rank-{rank}/client') ==
                    control.loads((output / f'rank-{rank}/restored-inventory.json').read_bytes()),
                    'archived runtime bytes changed during restart')
        report['status'] = 'resumed-needs-parent-g3-proof'
    except BaseException as error:
        report['failure'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        report['proxy_cleanup'] = [proxy.cleanup for proxy in proxies]
        for root, directory in owned:
            if root.exists():
                root.rename(directory / 'client')
        cohort._retain_log(output, report, log)
        cohort._finish(output, report)


def load_restart(root):
    report = control.loads((root / 'summary.json').read_bytes())
    require(report['schema'] == SCHEMA and report['status'] == 'resumed-needs-parent-g3-proof', 'failed restart capture')
    source_root = Path(report['capture']).resolve(strict=True)
    source = cohort.load_cohort(source_root)
    require(control.digest(source_root / 'summary.json') == report['capture_summary_sha256'] and
            source['server_generations'] == report['source_server_generations'] and
            source['plan'] == report['plan'] and source['arm'] == report['arm'] and
            source['count'] == report['count'] and source['host'] == report['host'] and
            control.digest(root / 'plan.json') == source['plan_sha256'] == report['plan_sha256'] and
            (root / 'plan.json').read_bytes() == (source_root / 'plan.json').read_bytes(), 'changed restart source/plan')
    require(report['sources'] == cohort._sources() and report['omp'] == control.PIN and
            report['sampling'] == control.SETTINGS and report['thinking'] == 'off', 'changed restart collector/settings')
    files = control.evidence_files(root)
    files.pop('summary.json', None)
    require(files == report['files'], 'changed/missing raw restart evidence')
    require(report['repeated_turn'] == 5 and report['new_task_turns'] == 0 and
            report['resumed_invocations_per_rank'] == 1 and report['unary_replays'] == [] and
            len(report['clients']) == len(report['proxy_cleanup']) == report['count'] and
            all(cleanup['complete'] for cleanup in report['proxy_cleanup']), 'invalid resumed count/cleanup')
    current, prior = report['server_generations'][0], source['server_generations'][0]
    require(current['pid'] != prior['pid'] and current['listener_verified'] and
            current['listener_verified_at_finish'] and current['command'] == prior['command'],
            'changed restart process generation')
    require(control.digest(root / 'lifecycle.json') == report['lifecycle_sha256'], 'changed lifecycle receipt')
    _lifecycle(control.loads((root / 'lifecycle.json').read_bytes()), source, report, report['plan'])
    require(len(report['restored_clients']) == report['count'], 'missing restored root provenance')
    receipts, streams, requests = [], [], []
    ids = {entry['response_id'] for entry in source['native_request_map']}
    for rank in range(report['count']):
        directory = root / f'rank-{rank}'
        archived = source_root / f'rank-{rank}/client'
        original = loads_client(archived)
        client = control.loads((directory / 'live-client.json').read_bytes())
        require({k: v for k, v in client.items() if k != 'directory_identity'} ==
                {k: v for k, v in original.items() if k != 'directory_identity'} and
                (directory / 'client/client.json').read_bytes() == (archived / 'client.json').read_bytes(),
                'changed restored client controls')
        manifest = _inventory(archived)
        require(control.loads((directory / 'restored-inventory.json').read_bytes()) == manifest,
                'changed archived byte inventory')
        control._client_inputs(client, directory / 'client')
        require(report['restored_clients'][rank] == {'rank': rank, 'root': client['root'],
            'inventory': f'rank-{rank}/restored-inventory.json',
            'source_client_sha256': control.digest(archived / 'client.json'),
            'live_client': f'rank-{rank}/live-client.json',
            'directory_identity_before': original['directory_identity'],
            'directory_identity_after': client['directory_identity']}, 'changed restored root provenance')
        prior_receipt = control.loads((archived / AFTER).read_bytes())
        _preserved_history(archived, directory / 'client', prior_receipt)
        receipt = _restart_receipt(directory, client, prior_receipt)
        receipts.append(receipt)
        rows, transport, rank_requests = _streams(directory, client, receipt, source_root, source['clients'][rank], ids)
        observed = report['clients'][rank]
        require(observed == {'rank': rank, 'session_id': client['session_id'], 'sentinel': client['sentinel'],
            'root': client['root'], 'workspace': client['workspace'], 'proxy_port': observed['proxy_port'],
            'repeated_turn': 5, 'new_task_turns': 0, 'frozen_oracle': receipt['frozen_oracle'],
            'actual_tools': len(receipt['tools']), 'observations': rows}, 'changed restart observations')
        for _, _, wire, reply in rank_requests:
            _, body, _ = cohort._request(wire)
            for other in source['plan']['clients']:
                if other['sentinel'] != client['sentinel']:
                    require(other['sentinel'].encode() not in control.encode(body) and
                            other['sentinel'].encode() not in control.encode(reply), 'foreign resumed sentinel')
        streams.append(transport)
        requests.extend(rank_requests)
    require(report['capture_started_ns'] < report['task_started_ns'] <= min(r['started_ns'] for r in receipts) and
            max(r['finished_ns'] for r in receipts) <= report['task_finished_ns'] < report['capture_finished_ns'] and
            report['task_makespan_ms'] == (report['task_finished_ns'] - report['task_started_ns']) / 1e6 and
            report['overlap'] == [{'turn': 5, 'process': cohort._overlap(receipts, 'restart-05')}] and
            report['request_waves'] == cohort._cohort_waves(report['clients'], streams), 'changed resumed overlap/timing')
    records = cohort._native_lines((root / 'server.log').read_bytes())
    require((root / 'native-records.jsonl').read_bytes() == b''.join(control.encode(row) + b'\n' for row in records),
            'changed restart native export')
    mapping = []
    for rank, row, directory, reply in requests:
        _, _, hashes = cohort._request(directory)
        mapping.append({'rank': rank, 'index': row['index'], 'turn': row['turn'], 'phase': row['phase'],
            'server_generation': 0, 'wire': directory.relative_to(root).as_posix(), **hashes,
            **cohort._native_request(records, reply)})
    require(mapping == report['native_request_map'] == control.loads((root / 'native-request-map.json').read_bytes()) and
            {entry['response_id'] for entry in mapping} == {row['record']['id'] for row in records},
            'changed/foreign restart native mapping')
    require(report['cache_expectation'] == 'disk-leading-positive-reuse-continuations', 'changed restart cache policy')
    _cache(mapping)
    return report

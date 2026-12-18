#!/usr/bin/env python3
"""ADR-063 Q5 per-family memory calibration and admitted-run supervisor.

Runs ONE supervised four-agent workload from a JSON case file (or, with
--negative-control, a bounded synthetic memory-growth child) on a host where it
must be the only runtime. Without --admission-receipt the run is a calibration
run; with one, it is admitted only when the current baseline covers the
calibrated host-level charge, and it carries the calibrated footprint cap. It
records a receipt; it never retries, never selects a favorable sample and never
claims speed. See README "Q5 per-family calibration".
"""
import argparse
import datetime
import hashlib
import importlib
import types
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import q5_admission
import q5_artifacts
from q5_artifacts import sha256
import q5_case
import q5_host
import q5_negative_control as nc
import q5_policy
import q5_preflight
import q5_runtime

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RECEIPT_SCHEMA = q5_admission.RECEIPT_SCHEMA
SOURCES = ('q5_calibration.py', 'q5_admission.py', 'q5_artifacts.py', 'q5_case.py', 'q5_host.py', 'q5_policy.py',
           'q5_preflight.py', 'q5_runtime.py', 'q5_negative_control.py')
PASSING = ('CalibrationPass', 'AdmittedRunPass', 'NegativeControlPass')
INTERRUPTED = []
LOOPBACK = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route loopback through a proxy


def save(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_json(path):
    return q5_case.loads(Path(path).read_bytes())


def inside_git(path):
    return any((parent / '.git').exists() for parent in [path, *path.parents])


def run_id(name, nonce):
    """[A-Za-z0-9_-]{16,64} derived from the output directory name (clients reject other run ids)."""
    value = 'q5-' + re.sub(r'[^A-Za-z0-9_-]', '-', name)
    if len(value) < 16:
        value += '-' + nonce
    return value[:64]


def builtins(out):
    python = Path(sys.executable).resolve()
    nonce = secrets.token_hex(16)
    return {'REPO': str(REPO), 'OUT': str(out), 'PYTHON': sys.executable, 'PYTHON_SHA256': sha256(python),
            'RUN_ID': run_id(out.name, nonce), 'NONCE32': nonce}


def negative_plan(args, out):
    ceiling, cap = args.nc_ceiling_bytes, args.nc_cap_bytes or args.nc_ceiling_bytes // 2
    argv = [sys.executable, '-I', '-B', str(HERE / 'q5_negative_control.py'), '--ceiling-bytes', str(ceiling),
            '--step-bytes', str(args.nc_step_bytes), '--step-seconds', str(args.nc_step_seconds),
            '--hold-seconds', '10', '--max-seconds', '180', '--parent-pid', str(os.getpid())]
    return {'family': 'negative-control', 'complete': True, 'missing_variables': [],
            'workload': {'id': 'q5-negative-control-synthetic-growth', 'ceiling_bytes': ceiling, 'cap_bytes': cap,
                         'step_bytes': args.nc_step_bytes, 'step_seconds': args.nc_step_seconds},
            'binary': str(Path(sys.executable).resolve()), 'artifact': None, 'port': None, 'served_model': None,
            'serve': {'argv': argv, 'env': {}}, 'readiness': None, 'client': None,
            'policy': q5_policy.effective_policy({'footprint_cap_bytes': cap})}


def get_json(url):
    with LOOPBACK.open(url, timeout=2) as response:
        return json.loads(response.read())


def field(doc, dotted):
    for part in dotted.split('.'):
        if not isinstance(doc, dict) or part not in doc:
            return None
        doc = doc[part]
    return doc


def same(actual, expected):
    """JSON equality without Python's True == 1 coercion."""
    return type(actual) is type(expected) and actual == expected


def resolve_set(spec, values):
    if isinstance(spec, dict) and set(spec) == {'sha256_of'}:
        paths = q5_case.expand(spec['sha256_of'], values)
        return sha256(paths) if isinstance(paths, str) else {os.path.basename(p): sha256(p) for p in paths}
    return q5_case.runtime_value(spec, values)


def supervised_peer_launch(server, plan):
    """Attest requested exec and its actual registered kernel lifetime."""
    provenance = getattr(server, 'native_launch', None)
    if not isinstance(provenance, dict):
        raise q5_case.CaseError('peer launch has no gated native registration')
    root = provenance['root_identity']
    current = q5_host.native_table().process(server.pid, expected_lifetime=root['lifetime_id'])
    if current is None or current['pid_version'] == root['pid_version']:
        raise q5_case.CaseError('peer exec has not been observed in its registered native lifetime')
    argv = list(provenance['exec_argv'])
    if (not argv or argv[0] != plan['binary'] or argv.count('--host') != 1 or
            argv.count('--port') != 1 or
            any(argv.index(flag) + 1 >= len(argv) for flag in ('--host', '--port'))):
        raise q5_case.CaseError('peer reference requires a directly supervised executable/host/port')
    host, port = argv[argv.index('--host') + 1], argv[argv.index('--port') + 1]
    if host != '127.0.0.1' or port != str(plan['port']):
        raise q5_case.CaseError('peer supervised endpoint differs from the case')
    return {'schema': 'hf2q.peer.supervised-launch.v1', 'server_pid': server.pid,
            'base_url': f'http://127.0.0.1:{port}/v1', 'binary': argv[0],
            'binary_sha256': sha256(argv[0]), 'serve_argv': argv}


def render_approval(approval, values, out, supervised_launch=None):
    packet = load_json(approval['template'])
    if 'peer_supervised_launch' in packet or 'peer_supervised_launch' in approval['set']:
        raise q5_case.CaseError('peer_supervised_launch is supervisor-owned, not caller supplied')
    for key, spec in approval['set'].items():
        packet[key] = resolve_set(spec, values)
    reference = packet.get('peer_reference')
    if reference is not None:
        if not isinstance(reference, dict) or not isinstance(supervised_launch, dict):
            raise q5_case.CaseError('peer reference requires an actual supervised launch')
        if (reference.get('serve_argv') != supervised_launch['serve_argv'] or
                packet.get('server_pid') != supervised_launch['server_pid'] or
                packet.get('base_url') != supervised_launch['base_url']):
            raise q5_case.CaseError('peer reference differs from actual supervised binary/argv/PID/endpoint')
        identity_path = reference.get('identity_receipt')
        if not isinstance(identity_path, str) or sha256(identity_path) != reference.get('identity_sha256'):
            raise q5_case.CaseError('peer supervised identity receipt hash mismatch')
        identity = load_json(identity_path)
        if (identity.get('binary') != supervised_launch['binary'] or
                identity.get('binary_sha256') != supervised_launch['binary_sha256']):
            raise q5_case.CaseError('peer supervised executable differs from frozen identity')
        packet['peer_supervised_launch'] = supervised_launch
    path = out / 'client-approval.json'
    save(path, packet)
    return {'CLIENT_APPROVAL': str(path), 'CLIENT_APPROVAL_SHA256': sha256(path)}


def preflight(plan, policy, receipt):
    rows = q5_host.process_table()
    ignore = q5_preflight.ancestors(rows, os.getpid())
    found = q5_preflight.competitors(rows, ignore)
    port = None if plan['port'] is None else q5_preflight.port_state(plan['port'], q5_host.listeners(plan['port']))
    samples = []
    for index in range(policy['baseline_samples']):
        samples.append(q5_runtime.take_sample(index))
        time.sleep(policy['interval_seconds'])
    baseline, why = q5_policy.baseline_from(samples, policy)
    receipt['preflight'] = {'competitors': found, 'ignored_own_ancestry_pids': sorted(ignore), 'port': port,
                            'thermal_state': q5_host.thermal_state(),
                            'baseline_samples': [dict(index=s['index'], start_ns=s['start_ns'], errors=s['errors'],
                                                      host=q5_runtime.compact(s['host'])) for s in samples]}
    receipt['baseline'] = baseline
    if found:
        return 'competing runtime(s): ' + ', '.join(f"{c['pid']}:{c['category']}" for c in found)
    if port is not None and not port['free']:
        return f'port {plan["port"]} is not free'
    if why is None and receipt.get('admission') is not None:
        inputs = receipt['floor_inputs']
        initial = q5_policy.effective_floor(policy['free_cached_floor_bytes'], inputs['seed_rate_bytes_per_s'],
                                            policy['interval_seconds'], inputs['latency_ns'])
        decision = q5_admission.admit(receipt['admission'], baseline['free_plus_cached_bytes'], initial)
        receipt['admission']['decision'] = decision
        if not decision['admitted']:
            return (f"admission refused: baseline free+cached {decision['baseline_free_plus_cached_bytes']} B < "
                    f"calibrated charge {decision['charged_bytes']} B + initial effective floor {decision['initial_effective_floor_bytes']} B")
    return why


def wait_ready(plan, server, latch, receipt, *, deadline=None):
    spec, start = plan['readiness'], time.monotonic()
    while True:
        if deadline is not None and deadline.trip(latch):
            return False
        if latch.event.is_set():
            return False
        if INTERRUPTED:
            return 'interrupted'
        if server.poll() is not None:
            return 'server_exited'
        if time.monotonic() - start > spec['timeout_seconds']:
            return 'readiness_timeout'
        try:
            if same(field(get_json(spec['url']), spec['field']), spec['equals']):
                break
        except (OSError, ValueError, urllib.error.URLError):
            pass
        latch.event.wait(0.5)
    receipt['readiness'] = {'seconds': time.monotonic() - start, 'ready_ns': time.monotonic_ns(),
                            'documents': {}, 'checks': []}
    for index, url in enumerate(spec.get('record', [])):
        try:
            doc = get_json(url)
            name = f'readiness-{index}.json'
            save(receipt['_out'] / name, doc)
            receipt['readiness']['documents'][url] = name
        except (OSError, ValueError) as error:
            receipt['readiness']['documents'][url] = 'unavailable: ' + repr(error)
    for check in spec.get('checks', []):
        try:
            actual = field(get_json(check['url']), check['field'])
        except (OSError, ValueError) as error:
            actual = 'unavailable: ' + repr(error)
        receipt['readiness']['checks'].append(readiness_check(check, actual))
    if not all(c['ok'] for c in receipt['readiness']['checks']):
        return 'readiness_mismatch'
    return True


def readiness_check(check, actual):
    """Receipt row of one readiness check. A check that opts in with `skip_if_empty` (e.g. the Gemma
    warm-attention kernel, which stock binaries before v0.1.30 do not publish) and whose expected value
    expands to the empty string is recorded with its actual value and skipped, never compared. Every
    other check compares, so an empty override of an identity check still fails."""
    if check.get('skip_if_empty') and check['equals'] == '':
        return {**check, 'actual': actual, 'ok': True, 'skipped': 'empty expected value'}
    return {**check, 'actual': actual, 'ok': same(actual, check['equals'])}


def client_outcome(plan, client, started):
    spec = plan['client']
    result = {'pid': client.pid, 'exit_code': client.returncode, 'elapsed_seconds': time.monotonic() - started,
              'summary_path': spec.get('summary'), 'status_ok': None}
    if client.returncode == 0 and spec.get('summary'):
        try:
            status = json.loads(Path(spec['summary']).read_text()).get('status')
            result['summary_status'] = status
            result['status_ok'] = spec.get('success_status') in (None, status)
        except (OSError, ValueError) as error:
            result.update(status_ok=False, failure='client summary unreadable: ' + repr(error))
    if client.returncode != 0:
        result['failure'] = f'client exit {client.returncode}'
    elif result['status_ok'] is False:
        result.setdefault('failure', f"client status {result.get('summary_status')!r}")
    return result


def launch(argv, env, out, label, *, latch):
    files = [open(out / f'{label}.stdout', 'wb'), open(out / f'{label}.stderr', 'wb')]
    try:
        return q5_runtime.launch(argv, cwd=out, env=q5_case.child_env(os.environ, env),
                                 stdin=subprocess.DEVNULL, stdout=files[0], stderr=files[1], latch=latch)
    finally:
        for handle in files:
            handle.close()


def supervise(plan, values, out, receipt, negative, state):
    """Canonical supervision order; registration precedes every exec gate."""
    policy = plan['policy']
    deadline = state.get('deadline')
    if deadline is not None and deadline.expired():
        receipt['verdict'] = {'verdict': 'PreflightRefused', 'reason': 'command_deadline expired before preflight'}
        return
    custody = state.setdefault('observer_custody', q5_host.ObserverCustody())
    try:
        with q5_host.observer_scope(custody):
            reason = preflight(plan, policy, receipt)
    finally:
        cleanup = custody.apply(receipt.get('cleanup'))
        if cleanup is not None:
            receipt['cleanup'] = cleanup
    if reason is None and receipt.get('cleanup', {}).get('proven') is False:
        reason = 'native observer cleanup unproven during preflight'
    if reason is None and deadline is not None and deadline.expired():
        reason = 'command_deadline expired during preflight'
    if reason is not None:
        receipt['verdict'] = {'verdict': 'PreflightRefused', 'reason': reason}
        return
    if negative:
        try:
            receipt['negative_control'] = nc.plan_ceiling(
                receipt['baseline']['free_plus_cached_bytes'], policy['free_cached_floor_bytes'],
                plan['workload']['ceiling_bytes'], plan['workload']['cap_bytes'])
        except nc.ControlError as error:
            receipt['verdict'] = {'verdict': 'PreflightRefused', 'reason': str(error)}
            return
    locator = None
    if plan.get('artifact') and plan['artifact'].get('text_only_locator'):
        locator = q5_artifacts.create_locator(plan['artifact']['path'], str(out))
        if locator['served_path'] != plan['served_model']:
            raise q5_artifacts.ArtifactError('text-only locator path differs from the planned SERVED_MODEL')
        receipt['text_only_locator'] = locator
        receipt['projectors_beside_served_model'] = q5_artifacts.projector_candidates(locator['served_path'])
    inputs = receipt['floor_inputs']
    monitor = q5_policy.Monitor(receipt['baseline'], policy, inputs['latency_ns'], inputs['latency_source'],
                                inputs['seed_rate_bytes_per_s'])
    latch = q5_runtime.StopLatch()
    latch.observer_custody = custody
    sampler = q5_runtime.Sampler(monitor, policy['interval_seconds'], out / 'samples.jsonl', latch)
    sampler.deadline = deadline
    state['monitor'] = monitor
    server = client = None
    popens = []

    def stop(name, detail):
        if latch.trip({'reason': name, 'detail': detail, 'sample_index': None,
                       'sample_start_ns': None, 'sample_end_ns': None}):
            monitor.stop = latch.stop

    sampler.start()
    try:
        if deadline is not None and deadline.trip(latch):
            return
        server = launch(plan['serve']['argv'], plan['serve']['env'], out, 'server', latch=latch)
        popens.append(server)
        sampler.pgid, sampler.roots = server.pid, {server.pid}
        values['SERVER_PID'] = server.pid
        receipt['server'] = {'pid': server.pid, 'launch_ns': time.monotonic_ns(),
                             'native_launch': server.native_launch}
        if plan['readiness'] is None:
            with latch.lock:
                monitor.ready_ns = receipt['server']['launch_ns']
        else:
            ready = (wait_ready(plan, server, latch, receipt) if deadline is None else
                     wait_ready(plan, server, latch, receipt, deadline=deadline))
            if isinstance(ready, str):
                stop(ready, 'before client launch')
            if receipt.get('readiness'):
                with latch.lock:
                    monitor.ready_ns = receipt['readiness']['ready_ns']
        if plan['client'] is not None and not latch.event.is_set():
            spec = plan['client']
            if spec.get('approval'):
                actual_launch = (supervised_peer_launch(server, plan)
                                 if 'peer_reference' in spec['approval']['set'] or
                                 'peer_reference' in load_json(spec['approval']['template']) else None)
                values.update(render_approval(spec['approval'], values, out, actual_launch))
            argv = q5_case.validate_argv(q5_case.expand(spec['argv'], values), 'client')
            receipt['client_argv'] = argv
            started = time.monotonic()
            client = launch(argv, spec['env'], out, 'client', latch=latch)
            popens.append(client)
            receipt['client_native_launch'] = client.native_launch
            sampler.roots = {server.pid, client.pid}
            while client.poll() is None and not latch.event.is_set():
                if deadline is not None and deadline.trip(latch):
                    break
                if INTERRUPTED:
                    stop('interrupted', 'operator signal')
                elif server.poll() is not None:
                    stop('server_exited', f'server exit {server.returncode} during client run')
                elif time.monotonic() - started > spec['timeout_seconds']:
                    stop('client_timeout', f"client exceeded {spec['timeout_seconds']} s")
                latch.event.wait(0.25)
            if latch.stop is None:
                receipt['client'] = client_outcome(plan, client, started)
        elif plan['client'] is None:
            limit = time.monotonic() + 240
            while server.poll() is None and not latch.event.is_set():
                if INTERRUPTED or time.monotonic() > limit:
                    stop('interrupted', 'operator signal or negative-control lifetime')
                latch.event.wait(0.25)
    finally:
        latch.armed = False
        try:
            cleanup = q5_runtime.terminate([proc.pid for proc in popens], sampler.known, popens,
                                           policy['term_grace_seconds'], policy['kill_grace_seconds'], latch.signal_ns)
            receipt['cleanup'] = cleanup
            receipt['stop_latency'] = q5_policy.latency(latch.stop, latch.signal_ns, cleanup['empty_ns'])
        except BaseException as error:
            receipt['cleanup'] = {'proven': False, 'empty_ns': None, 'errors': [repr(error)]}
            raise
        finally:
            time.sleep(policy['interval_seconds'] * 2)
            sampler.halt.set()
            sampler.join(10)
            receipt['sampler_alive'] = sampler.is_alive()
            if locator is not None:
                receipt['text_only_locator']['removal'] = q5_artifacts.remove_locator(locator)
            if server is not None:
                receipt['server']['exit_code'] = server.returncode
            if client is not None and 'client' not in receipt:
                receipt['client'] = {'pid': client.pid, 'exit_code': client.returncode, 'stopped': latch.stop is not None}
            receipt['stop'] = latch.stop
            if latch.stop is None and monitor.stop is not None:
                receipt['post_completion_violation'] = monitor.stop
            receipt['sampler_error'] = sampler.error
            receipt['cleanup'] = custody.apply(receipt.get('cleanup'))
            if sampler.is_alive():
                receipt['cleanup'] = dict(receipt['cleanup'], proven=False)
            receipt['native_ownership_sources'] = q5_runtime.source_bindings()


def finish(plan, receipt, monitor, negative, *, observer_custody=None):
    """Observe final helper lifetimes even when preflight never launched a model."""
    custody = observer_custody or q5_host.ObserverCustody()
    try:
        with q5_host.observer_scope(custody):
            _finish(plan, receipt, monitor, negative)
    finally:
        cleanup = custody.apply(receipt.get('cleanup'))
        if cleanup is not None:
            receipt['cleanup'] = cleanup
            if not cleanup['proven']:
                receipt['cleanup_proven'] = False
                if receipt.get('verdict', {}).get('verdict') in PASSING:
                    receipt['verdict'] = {'verdict': 'CalibrationFailed', 'reason': 'cleanup not proven'}


def _finish(plan, receipt, monitor, negative):
    if plan['port'] is not None:
        try:
            pids = q5_host.listeners(plan['port'])
            receipt['listener_after_cleanup'] = {'pids': pids, 'clear': not pids}
        except q5_host.ObservationError as error:
            receipt['listener_after_cleanup'] = {'error': repr(error), 'clear': False}
    after = q5_runtime.take_sample(-1)
    receipt['post_cleanup_sample'] = q5_runtime.compact(after['host'])
    if monitor is None:
        return
    if plan['policy'].get('normal_pressure_only') or plan['policy']['swap_growth_tolerance_bytes'] == 0:
        if receipt.get('sampler_alive'):
            receipt['supervisor_error'] = 'strict sampler did not stop'
        else:
            after['monitor_ready_ns'] = monitor.ready_ns
            monitor.feed(after)
        receipt['post_cleanup_errors'] = after['errors']
        receipt['post_cleanup_observation'] = {
            **{key: after[key] for key in ('index', 'start_ns', 'end_ns', 'group', 'errors')},
            'monitor_ready_ns': after.get('monitor_ready_ns'),
            'host': q5_runtime.compact(after['host'])}
    summary = monitor.summary()
    receipt['samples'] = {'file': 'samples.jsonl', **summary}
    receipt['host_peak'] = {'physical_bytes': receipt['host']['physical_bytes'],
                            'peak_host_used_bytes': (None if summary['min_free_plus_cached_bytes'] is None else
                                                     receipt['host']['physical_bytes'] - summary['min_free_plus_cached_bytes']),
                            'baseline_host_used_bytes': receipt['host']['physical_bytes'] - receipt['baseline']['free_plus_cached_bytes'],
                            'peak_footprint_bytes': summary['peak_footprint_bytes'],
                            'definition': 'host used = physical - (free + speculative + file-backed)'}
    if after['host'] is not None:
        receipt['recovery_free_plus_cached_delta_bytes'] = (after['host']['vm']['free_plus_cached_bytes']
                                                            - receipt['baseline']['free_plus_cached_bytes'])
    if negative and summary['peak_footprint_bytes'] is not None:
        receipt['negative_control']['peak_over_cap_bytes'] = summary['peak_footprint_bytes'] - plan['policy']['footprint_cap_bytes']
    receipt['effective_floor'] = summary['effective_floor']
    proven = receipt['cleanup']['proven'] and receipt.get('listener_after_cleanup', {}).get('clear', True)
    if plan['policy'].get('normal_pressure_only'):
        proven = proven and not receipt.get('sampler_alive') and receipt.get('sampler_error') is None
    if receipt.get('text_only_locator'):
        proven = proven and receipt['text_only_locator'].get('removal', {}).get('directory_removed') is True
    receipt['cleanup_proven'] = proven
    if receipt.get('supervisor_error'):
        receipt['verdict'] = {'verdict': 'SupervisorError', 'reason': receipt['supervisor_error']}
        return
    verdict = q5_policy.classify(receipt['stop'], receipt.get('client'), summary, proven, plan['policy'])
    if negative:
        receipt['calibration_verdict'] = verdict
        verdict = q5_policy.classify_negative_control(verdict, summary, plan['workload']['ceiling_bytes'], proven,
                                                      receipt['server'].get('exit_code'))
    elif receipt['run_kind'] == 'admitted' and verdict['verdict'] == 'CalibrationPass':
        verdict = {'verdict': 'AdmittedRunPass', 'reason': None}
    receipt['verdict'] = verdict


def identities(plan, case_path, receipt, admission_path):
    bindings = source_bindings()
    receipt['supervisor_sources'] = supervisor_sources()
    receipt['supervisor_source_bindings'] = bindings
    receipt['supervisor_source_paths'] = {Path(path).name: path for path in bindings}
    receipt['native_ownership_sources'] = q5_runtime.source_bindings()
    receipt['case'] = None if case_path is None else {'path': str(case_path), 'sha256': sha256(case_path)}
    receipt['inputs'] = q5_artifacts.input_hashes(plan, receipt['_out'])
    binary = plan['binary']
    receipt['binary'] = {'path': binary, 'sha256': sha256(binary), 'bytes': os.path.getsize(binary)}
    receipt['artifact'] = None
    if plan.get('artifact'):
        receipt['artifact'] = q5_artifacts.artifact_identity(plan['artifact']['path'], plan['artifact']['sha256'])
        if plan['family'] == 'deepseek41':
            q5_artifacts.require_deepseek41_identity(receipt['artifact'])
        receipt['projectors_beside_artifact'] = q5_artifacts.projector_candidates(plan['artifact']['path'])
    physical, floor = receipt['host']['physical_bytes'], plan['policy']['free_cached_floor_bytes']
    if admission_path is not None:
        calibration = load_json(admission_path)
        if (calibration.get('supervisor_sources') != supervisor_sources()
                or calibration.get('supervisor_source_bindings') != bindings):
            raise q5_admission.AdmissionError('calibration supervisor sources differ; recalibration required')
        admission = q5_admission.admission_from(calibration, {
            'family': plan['family'], 'workload': plan['workload'], 'binary_sha256': receipt['binary']['sha256'],
            'artifact': receipt['artifact'], 'physical_bytes': physical})
        receipt['admission'] = {**admission, 'receipt': str(admission_path), 'receipt_sha256': sha256(admission_path)}
        plan['policy'] = q5_policy.effective_policy({**plan['policy'], 'footprint_cap_bytes': admission['footprint_cap_bytes']})
        receipt['policy'] = plan['policy']
        receipt['growth_cap'] = q5_admission.growth_cap(admission, physical, floor)
        receipt['floor_inputs'].update(seed_rate_bytes_per_s=admission['seed_rate_bytes_per_s'],
                                       seed_source='admission receipt samples.effective_floor')
    elif plan['family'] == 'negative-control':
        receipt['growth_cap'] = {'kind': 'footprint', 'bytes': plan['policy']['footprint_cap_bytes'],
                                 'basis': 'negative-control cap (ceiling / 2 by default)'}
    else:
        receipt['growth_cap'] = q5_admission.growth_cap(None, physical, floor)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('case', nargs='?', type=Path, help='calibration case JSON (omit with --negative-control)')
    parser.add_argument('--output', type=Path, help='new receipt directory outside any Git tree')
    parser.add_argument('--dry-run', action='store_true', help='validate and print the plan; launch nothing')
    parser.add_argument('--admission-receipt', type=Path,
                        help='prior CalibrationPass receipt for this family/workload/source/artifact; makes this an admitted run')
    parser.add_argument('--negative-control-receipt', type=Path,
                        help='accepted NegativeControlPass receipt; its stop latency sets the effective Free+cached floor')
    parser.add_argument('--negative-control', action='store_true', help='run the synthetic memory-growth control')
    parser.add_argument('--nc-ceiling-bytes', type=int, default=8 << 30)
    parser.add_argument('--nc-cap-bytes', type=int, help='footprint stop for the control (default ceiling/2)')
    parser.add_argument('--nc-step-bytes', type=int, default=256 << 20)
    parser.add_argument('--nc-step-seconds', type=float, default=0.25)
    parser.add_argument('--deadline-seconds', type=float,
                        help='total main-entry budget including binding, baseline and cleanup; never reset')
    args = parser.parse_args(argv)
    if args.deadline_seconds is not None:
        try:
            q5_runtime.CommandDeadline(args.deadline_seconds, 0)
        except ValueError as error:
            parser.error(str(error))
    if args.negative_control == (args.case is not None):
        parser.error('give exactly one of CASE or --negative-control')
    if args.negative_control and args.admission_receipt:
        parser.error('--admission-receipt applies to family cases only')
    if not args.dry_run and args.output is None:
        parser.error('--output is required unless --dry-run')
    if args.case is not None and not args.dry_run and args.negative_control_receipt is None:
        parser.error('--negative-control-receipt is required: the effective floor needs a measured stop latency')
    return args


def main(argv=None):
    started_ns = time.monotonic_ns()
    args = parse_args(argv)
    deadline = q5_runtime.CommandDeadline(args.deadline_seconds, started_ns)
    out = (args.output or Path('/OUT-not-given-in-dry-run')).absolute()
    try:
        base = builtins(out)
        if args.negative_control:
            plan = negative_plan(args, out)
            nc.plan_ceiling(1 << 62, plan['policy']['free_cached_floor_bytes'], args.nc_ceiling_bytes, plan['workload']['cap_bytes'])
        else:
            plan = q5_case.build_plan(load_json(args.case), base, os.environ)
        latency = {'latency_ns': None, 'latency_source': 'unavailable (floor stays at its minimum until a latency is known)'}
        if args.negative_control_receipt is not None:
            control = load_json(args.negative_control_receipt)
            if plan['policy'].get('normal_pressure_only') or plan['policy']['swap_growth_tolerance_bytes'] == 0:
                if (control.get('supervisor_sources') != supervisor_sources() or
                        control.get('supervisor_source_bindings') != source_bindings()):
                    raise q5_admission.AdmissionError('negative control source closure differs; fresh control required')
            latency = {'latency_ns': q5_admission.negative_control_latency(control),
                       'latency_source': 'negative-control receipt ' + str(args.negative_control_receipt.resolve())}
    except (OSError, q5_case.CaseError, q5_policy.PolicyError, nc.ControlError, q5_admission.AdmissionError) as error:
        print(json.dumps({'valid': False, 'error': str(error)}, indent=2))
        return 2
    checks = q5_artifacts.file_checks(plan) if plan['complete'] else {}
    if args.admission_receipt is not None:
        checks['admission_receipt'] = args.admission_receipt.is_file()
    if args.dry_run:
        print(json.dumps({'valid': True, 'dry_run': True, 'launchable': plan['complete'] and all(checks.values()),
                          'run_kind': 'admitted' if args.admission_receipt else 'calibration',
                          'file_checks': checks, 'plan': plan}, indent=2))
        return 0 if plan['complete'] and all(checks.values()) else 2
    if not plan['complete'] or not all(checks.values()):
        print(json.dumps({'valid': False, 'missing_variables': plan['missing_variables'], 'file_checks': checks}, indent=2))
        return 2
    if out.exists() or inside_git(out.parent.resolve()):
        print(json.dumps({'valid': False, 'error': 'output must be a new directory outside any Git tree'}))
        return 2
    os.umask(0o077)
    out.mkdir(mode=0o700)
    values = {**base, **plan.get('variables', {})}
    run_kind = 'negative-control' if args.negative_control else 'admitted' if args.admission_receipt else 'calibration'
    receipt = {'schema': RECEIPT_SCHEMA, 'mode': 'negative-control' if args.negative_control else 'calibration',
               'run_kind': run_kind, 'family': plan['family'], 'workload': plan['workload'], 'policy': plan['policy'],
               'run_identity': {'run_id': base['RUN_ID'], 'nonce32': base['NONCE32']},
               'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'host': None, 'serve_argv': plan['serve']['argv'], 'serve_env': plan['serve']['env'],
               'served_model': plan.get('served_model'),
               'floor_inputs': {**latency, 'seed_rate_bytes_per_s': 0, 'seed_source': 'none (minimum floor until measured)'},
               'independent_review_required': True, 'performance_claim': None, '_out': out}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, _frame: INTERRUPTED.append(signum))
    state = {'deadline': deadline, 'observer_custody': q5_host.ObserverCustody()}
    try:
        with q5_host.observer_scope(state['observer_custody']):
            receipt['host'] = q5_host.host_identity()
        try:
            with q5_host.observer_scope(state['observer_custody']):
                identities(plan, args.case.resolve() if args.case else None, receipt, args.admission_receipt)
        except (q5_admission.AdmissionError, q5_artifacts.ArtifactError) as error:
            receipt['verdict'] = {'verdict': 'PreflightRefused', 'reason': str(error)}
        if 'verdict' not in receipt:
            receipt['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
            supervise(plan, values, out, receipt, args.negative_control, state)
    except Exception as error:
        receipt['supervisor_error'] = repr(error)
    finally:
        try:
            finish(plan, receipt, state.get('monitor'), args.negative_control,
                   observer_custody=state.get('observer_custody'))
        except Exception as error:
            receipt['finish_error'] = repr(error)
        receipt['deadline'] = deadline.record()
        if receipt['deadline']['exceeded']:
            receipt.setdefault('stop', deadline.stop())
            if receipt.get('stop') is None:
                receipt['stop'] = deadline.stop()
            if receipt.get('verdict', {}).get('verdict') in PASSING:
                receipt['verdict'] = {'verdict': 'Stopped', 'reason': receipt['stop']['reason']}
        receipt.setdefault('verdict', {'verdict': 'SupervisorError', 'reason': receipt.get('supervisor_error')})
        receipt['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        receipt.pop('_out')
        save(out / 'receipt.json', receipt)
    print(json.dumps({'receipt': str(out / 'receipt.json'), 'verdict': receipt['verdict'],
                      'stop': receipt.get('stop'), 'cleanup_proven': receipt.get('cleanup_proven')}, indent=2))
    verdict = receipt['verdict']['verdict']
    return 0 if verdict in PASSING else 2 if verdict == 'PreflightRefused' else 1




def source_paths():
    """Canonical source population, independently of capture-time paths and hashes."""
    paths = {Path(q5_runtime.__file__), Path(q5_host.__file__),
             q5_host.NATIVE9_SOURCE, q5_host.KERNEL_IDENTITY_SOURCE}
    paths.add(Path(__file__))
    paths.update(HERE / name for name in SOURCES)
    helper_root = Path(q5_case.__file__).resolve().parent
    # Follow actual module/function/class bindings from the explicit helpers.
    # Unrelated H modules imported by a caller cannot change this roster.
    pending = [q5_admission, q5_artifacts, q5_case, nc, q5_policy, q5_preflight]
    registry = importlib.import_module('native_peers')
    pending.extend(registry.adapter(kind) for kind in registry.ADAPTER_KINDS)
    seen = set()
    while pending:
        module = pending.pop()
        if module.__name__ in seen:
            continue
        seen.add(module.__name__)
        filename = getattr(module, '__file__', None)
        if not isinstance(filename, str) or not filename.endswith('.py'):
            continue
        path = Path(filename).resolve()
        if not path.is_relative_to(helper_root):
            continue
        paths.add(path)
        for value in vars(module).values():
            if isinstance(value, types.ModuleType):
                pending.append(value)
            elif isinstance(value, (types.FunctionType, type)):
                origin = sys.modules.get(value.__module__)
                if origin is not None:
                    pending.append(origin)
    return sorted(paths, key=str)


def source_bindings():
    """True absolute sources and hashes, including transitive peer descriptors."""
    return {str(path.resolve(strict=True)): sha256(path) for path in source_paths()}


def supervisor_sources():
    """Unique receipt basenames derived from the complete source closure."""
    bindings = source_bindings()
    result = {}
    for path, digest in bindings.items():
        name = Path(path).name
        if name in result:
            raise ValueError('supervisor source basename collision: ' + name)
        result[name] = digest
    return result
if __name__ == '__main__':
    raise SystemExit(main())

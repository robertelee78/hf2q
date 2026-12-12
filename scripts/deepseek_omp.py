"""ADR-066 E6: real isolated OMP, exact raw HTTP and server ledger evidence.

Capture (default): set SERVER_PID, OMP_BIN, ADR066_RUST_TOOLCHAIN_BIN, OUT_DIR,
HF2Q_DEEPSEEK_OMP_TRACE and optionally BASE_URL (http://127.0.0.1:8081).
Keep evidence private. No models or servers are launched, signaled or replaced.
1017 capture is observation-only until compare passes the matched B6 latency gate.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
from urllib.parse import urlsplit

from adr066_reference_task_client import PIN, verify_client
from adr066_reference_wire import digest, encode
from capture_adr066_reference_baseline import SAMPLING
from capture_adr066_reference_tasks import evidence_files
from deepseek_omp_cache import Trace, get
from deepseek_omp_task import cohort
from verify_adr066_reference_lock import require

SCRIPTS = Path(__file__).resolve().parent
THRESHOLDS = SCRIPTS.parent / 'docs/research/adr066-thresholds.json'
B6_SHA256 = '4a35a19d9a91decd3a64fd20ad6d25ad5dd2e22dc5f051dcef0634f0132c4458'
SCHEMA = 'hf2q.adr066-e6.v1'


def sources():
    return {path.name: digest(path) for path in [SCRIPTS / 'test_deepseek_omp.sh',
            *SCRIPTS.glob('deepseek_omp*.py'), *SCRIPTS.glob('adr066_reference_task*.py'),
            SCRIPTS / 'adr066_reference_wire.py', SCRIPTS / 'capture_adr066_reference_tasks.py',
            SCRIPTS / 'capture_adr066_reference_baseline.py']}


def preflight(port, family, pid, output):
    ready = get(port, '/readyz')
    runtime = get(port, '/hf2q/v1/runtime')
    health = get(port, '/health')
    (output / 'readiness.json').write_bytes(encode({'runtime': runtime, 'readyz': ready, 'health': health}))
    snapshot = runtime['measurement_snapshot']
    require(ready['ready'] is True and runtime['backend'] == 'mlx-native' and
            snapshot['schema_version'] == 'hf2q.measurement-snapshot.v1', 'not a ready hf2q runtime')
    require(runtime['serve']['port'] == port and runtime['serve']['scheduler_mode'] == 'slot_aware'
            and runtime['serve']['max_slots'] == 4, 'need a dedicated canonical four-slot server')
    require(snapshot['process_pid'] == pid and snapshot['architecture'] == ('deepseek4' if family == '0731' else 'deepseek41')
            and snapshot['model_id'] == health['model'], 'wrong PID, family or model')
    return {k: snapshot[k] for k in ('process_pid', 'architecture', 'engine_generation', 'model_id', 'template_sha256',
            'tokenizer_sha256', 'engine_config', 'model_locator_sha256', 'admission', 'sampling_defaults', 'active_controls')}


def server_binary(pid, port):
    records = subprocess.check_output(['/usr/sbin/lsof', '-nP', '-a', '-p', str(pid),
                                       f'-iTCP:{port}', '-sTCP:LISTEN', '-Fp'], text=True, timeout=10)
    require(f'p{pid}' in records.splitlines(), 'borrowed server PID is not the endpoint listener')
    command = subprocess.check_output(['/bin/ps', '-ww', '-p', str(pid), '-o', 'command='], text=True, timeout=5).strip()
    executable = Path(command.split(' ', 1)[0])
    require(' serve ' in command and executable.is_absolute() and os.access(executable, os.X_OK),
            'server must use an absolute hf2q executable path')
    return digest(executable)


def host_identity():
    # Match the actual host fields bound by the B2 reference task collector.
    def query(*argv):
        return subprocess.check_output(argv, text=True, timeout=5).strip()
    identity = {'memory_size': int(query('/usr/sbin/sysctl', '-n', 'hw.memsize')),
                'device_name': query('/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'),
                'macos_build': query('/usr/bin/sw_vers', '-buildVersion'),
                'macos_version': query('/usr/bin/sw_vers', '-productVersion')}
    q1 = THRESHOLDS.with_name('ADR-066-q1-m5ultra-results.json')
    host = json.loads(q1.read_bytes())
    matched = all(value == host['device'].get(key, host['host'].get(key)) for key, value in identity.items())
    return identity, digest(q1) if matched else None


def capture(args):
    url = urlsplit(os.environ.get('BASE_URL', 'http://127.0.0.1:8081'))
    require(url.scheme == 'http' and url.hostname == '127.0.0.1' and url.port
            and url.path in ('', '/') and not (url.username or url.password or url.query or url.fragment),
            'BASE_URL must be http://127.0.0.1:PORT')
    pid = int(os.environ['SERVER_PID'])
    require(pid > 0, 'invalid server PID')
    binary = Path(os.environ['OMP_BIN']).resolve(strict=True)
    path = Path(os.environ['HF2Q_DEEPSEEK_OMP_TRACE'])
    require(path.is_absolute() and not path.is_symlink(), 'need absolute dedicated private server trace')
    output = Path(os.environ['OUT_DIR']).resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {'schema': SCHEMA, 'status': 'failed', 'family': args.family,
              'started_utc': datetime.now(timezone.utc).isoformat(), 'cohorts': {}, 'collector_sources': sources(),
              'thresholds_sha256': B6_SHA256, 'scope': 'E6 agentic wire; not Q3/Q4 qualification or a speed claim'}
    try:
        identity = output / 'identity'
        identity.mkdir()
        verified = verify_client(binary, identity)
        require(verified['verified'] and verified['sha256'] == PIN['sha256'], 'unverified OMP binary')
        report['omp'] = PIN
        report['binary_sha256'] = server_binary(pid, url.port)
        report['host'], report['host_receipt_sha256'] = host_identity()
        server = preflight(url.port, args.family, pid, output)
        report['server'] = server
        trace = Trace(path, output / 'server.jsonl')
        for count in ([1, 4] if args.clients == 'both' else [int(args.clients)]):
            root = output / f'n{count}'
            root.mkdir()
            cell = report['cohorts'][str(count)] = {}
            cohort(root, binary, url.port, trace, args.family, server['model_id'], count,
                   'off' if count == 1 else 'high', cell)
        post = output / 'postflight'
        post.mkdir()
        require(preflight(url.port, args.family, pid, post) == server
                and server_binary(pid, url.port) == report['binary_sha256'], 'runtime changed during E6')
        require(not trace.rows() and path.stat().st_size == trace.offset, 'extra or incomplete server events')
        require(digest(binary) == PIN['sha256'] and sources() == report['collector_sources'], 'collector changed')
        report['files'] = evidence_files(output)
        report['status'] = 'pass' if args.family == '0731' else 'observed-needs-matched-B6-comparison'
    except BaseException as exc:
        report['failure'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        receipt = output / 'summary.json'
        receipt.write_bytes(encode(report) + b'\n')
        print(json.dumps({'status': report['status'], 'summary': str(receipt), 'sha256': digest(receipt),
                          'family': args.family, 'cohorts': list(report['cohorts'])}))


def terminate(signum, frame):
    # Unwind the executor, sandbox process groups and listener contexts.
    raise KeyboardInterrupt('terminated')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['capture', 'compare'], nargs='?', default='capture')
    parser.add_argument('--family', choices=['0731', '1017'], default='0731')
    parser.add_argument('--clients', choices=['1', '4', 'both'], default='both', help='1/off and 4/high by default')
    parser.add_argument('--reference', nargs=6, type=Path, help='B2 actual task bundles: warmup then five paired runs')
    parser.add_argument('--candidate', nargs=6, type=Path, help='1017 capture directories in corresponding order')
    args = parser.parse_args()
    require(digest(THRESHOLDS) == B6_SHA256 and json.loads(THRESHOLDS.read_bytes())['matrix']['sampling'] == SAMPLING,
            'unreviewed B6 threshold or sampling change')
    if args.action == 'capture':
        require(not args.reference and not args.candidate, 'comparison arguments on capture')
        signal.signal(signal.SIGTERM, terminate)
        capture(args)
    else:
        from deepseek_omp_compare import compare
        require(args.family == '1017' and args.clients != 'both' and args.reference and args.candidate,
                'compare needs --family 1017 --clients 1|4 --reference and --candidate')
        compare(args.reference, args.candidate, int(args.clients), SCHEMA, sources(), B6_SHA256)


if __name__ == '__main__':
    main()

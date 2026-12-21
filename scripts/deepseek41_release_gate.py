"""Q5: qualify the exact Flash-1214 C9a publication in both served modes.

Run from the packed candidate with the cache workflow's artifact bindings.
The caller authenticates the candidate. Keep the output directory private;
only summary.json is intended for publication. Not a performance comparison.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import signal
import socket
import subprocess as sp
import sys
import time

from adr066_reference_wire import digest, encode
import deepseek41_golden as golden
from deepseek_omp import host_identity, preflight, server_binary
from deepseek_omp_cache import get
from verify_adr066_reference_lock import require
from verify_deepseek41_gate_artifact import verified


ROOT = Path(__file__).resolve().parents[1]
CONTEXT = 81920
HOST = '127.0.0.1'
Q1 = '4ef24ba0335203313394769206a51bb49890ac03048ba4a0c9431da338d46500'
LAUNCH = ['bash', 'scripts/serve_deepseek41_opencode.sh', '--ctx', str(CONTEXT),
          '--scheduler', 'inflight-batched', '--max-slots', '4']


def identity(env):
    values = [env[name] for name in ('EXPECTED_SHA', 'EXPECTED_VERSION', 'CRATE_SHA256',
                                     'EXPECTED_BINARY_SHA256', 'DEEPSEEK41_MODEL_SHA256')]
    source, version, crate, binary, model = values
    require(re.fullmatch('[a-f0-9]{40}', source) and re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', version) and
            all(re.fullmatch('[a-f0-9]{64}', h) for h in (crate, binary, model)), 'invalid candidate identity')
    for name, expected in (('HF2Q_BIN', binary), ('STANDALONE_CANDIDATE_CRATE', crate)):
        path = Path(env[name])
        require(path.is_absolute() and path.is_file() and digest(path) == expected, 'candidate changed: ' + name)
    return values


def mode_evidence(log, mode, panel):
    require('CED, served attention and affine Head8 ready' in log, 'missing served numerical route')
    marker = 'joint DSpark target-draw matching '
    count = log.count(marker)
    if mode == 'off':
        require(not count, 'unexpected draft under off')
        return []
    cards = [tuple(map(int, row)) for row in re.findall(
        marker + r'slot=\d+ prompt=(\d+) delivered=(\d+) predicted=\d+ proposed=(\d+) accepted=(\d+)', log)]
    require(mode == 'dspark' and count == len(cards) == 11, 'expected one draft accounting record per request')
    for (prompt, delivered, proposed, accepted), key in zip(cards, ('read', 'answer', 'vision')):
        item = panel[key]
        require((prompt, delivered) == (item['prompt_tokens'], item['completion_tokens'])
                and 0 < accepted <= proposed, 'missing accepted production draft: ' + key)
    return cards


def observe(port, pid, directory, binary):
    require(server_binary(pid, port) == binary, 'wrong listener binary')
    entry, = get(port, '/v1/models')['data']
    require(entry['loaded'] is True and entry['id'] == golden.MODEL and entry['arch'] == 'deepseek41'
            and entry['context_length'] == CONTEXT and entry['backend'] == 'mlx-native'
            and entry['quant_type'] == 'deepseek41-mxfp4-lossless' and 'image' in entry['input_modalities']
            and entry['vision_projector'] == 'deepseek41v', 'wrong production model or projector')
    snapshot = preflight(port, '1214', pid, directory)
    require(snapshot['engine_config']['requested_context_tokens'] == CONTEXT, 'context changed')
    return snapshot


def sample(probe, directory, owner):
    # Reuse the release gate's process-group classification and Fair-or-better rule.
    sp.run(['bash', '-ec', """
        source scripts/macos_thermal_guard.sh
        THERMAL_PROBE_BIN=$1
        thermal_sample "$2/thermal.tsv" deepseek41
        thermal_require_workload_state deepseek41
        host_contention_sample "$2/contention.tsv" deepseek41 "$3" "$THERMAL_SAMPLED_AT"
        host_contention_require_quiet deepseek41
    """, 'guard', str(probe), str(directory), str(owner)], check=True, timeout=10)


@contextmanager
def child(command, env, log):
    with log.open('xb') as stream, log.with_suffix('.stderr').open('xb') as errors:
        stderr = sp.STDOUT if log.name == 'server.log' else errors
        process = sp.Popen(command, env=env, stdout=stream, stderr=stderr, start_new_session=True)
        try:
            yield process
        finally:
            if process.poll() is None:
                for sig, seconds in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
                    try:
                        os.killpg(process.pid, sig)
                    except ProcessLookupError:
                        break
                    try:
                        process.wait(timeout=seconds)
                        break
                    except sp.TimeoutExpired:
                        continue
            process.wait(timeout=5)


def run_panel(command, env, log, guard):
    with child(command, env, log) as process:
        deadline = time.monotonic() + 720
        while True:
            try:
                code = process.wait(timeout=2)
                require(code == 0, 'failed: ' + log.name)
                return
            except sp.TimeoutExpired:
                require(time.monotonic() < deadline, 'timeout: ' + log.name)
                guard()


def qualify(directory, mode, ids, probe, base, check_files):
    directory.mkdir(mode=0o700)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    trace = directory / 'trace.jsonl'
    env = dict(base, PORT=str(port), HOST=HOST, HF2Q_DEEPSEEK41_SPECULATION=mode,
               HF2Q_DEEPSEEK_OMP_TRACE=str(trace), HF2Q_DEEPSEEK_OMP_TRACE_UNARY='1')
    sample(probe, directory, os.getpid())
    check_files()
    server_log = directory / 'server.log'
    with child(LAUNCH, env, server_log) as server:
        def guard():
            require(server.poll() is None, 'server exited unexpectedly')
            sample(probe, directory, server.pid)

        deadline = time.monotonic() + 1200
        while True:
            guard()
            try:
                with socket.create_connection((HOST, port), timeout=2):
                    break
            except (ConnectionRefusedError, TimeoutError):
                require(time.monotonic() < deadline, 'startup timeout')
                time.sleep(2)
        before = observe(port, server.pid, directory, ids[3])
        print(f'{mode}: ready on Q1, running production golden', flush=True)
        panel = directory / 'panel'
        run_panel([sys.executable, '-EsB', 'scripts/deepseek41_golden.py', '--port', str(port),
                   '--trace', str(trace), '--output', str(panel)], env, directory / 'golden.log', guard)
        observed = golden.exercise(panel, port)
        receipts = directory / 'structured'
        receipts.mkdir()
        summary = directory / 'harness.json'
        print(f'{mode}: golden passed, running structured outputs', flush=True)
        run_panel(['bash', 'scripts/test_r2c_structured_outputs.sh'],
                  dict(env, BASE_URL=f'http://{HOST}:{port}', MODEL=golden.MODEL, MAX_TOKENS='2048',
                       ARTIFACT_DIR=str(receipts / 'artifacts')), summary, guard)
        guard()
        after = directory / 'after'
        after.mkdir()
        require(observe(port, server.pid, after, ids[3]) == before, 'runtime identity drift')
    require(server.returncode == 0, 'unclean server shutdown')
    print(f'{mode}: unloaded, verifying receipts', flush=True)
    with socket.socket() as sock:
        require(sock.connect_ex((HOST, port)) != 0, 'listener survived shutdown')
    sample(probe, directory, os.getpid())
    check_files()
    cards = mode_evidence(server_log.read_text(), mode, observed)
    sp.run(['bash', 'scripts/write_r2c_structured_output_receipt.sh', str(receipts), 'deepseek41', *ids,
            str(summary)], check=True, env=base, timeout=120)
    return dict(port=port, pid=server.pid, proposal_records=cards,
                golden_sha256=digest(golden.GOLDEN), structured_sha256=digest(receipts / 'summary.json'),
                evidence={p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob('*'))
                          if p.is_file() and receipts not in p.parents})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    os.chdir(ROOT)
    os.umask(0o077)
    out.mkdir(mode=0o700)
    host, receipt = host_identity()
    require(receipt == Q1, 'requires the exact Q1 Studio')
    ids = identity(os.environ)
    env = {k: os.environ[k] for k in ('HOME', 'PATH', 'USER', 'TMPDIR', 'HF2Q_BIN') if k in os.environ}
    env.update(MODEL=os.environ['DEEPSEEK41_MODEL_PATH'], LC_ALL='C', LOG_FILTER='hf2q=info',
               HF2Q_DEEPSEEK41_EXECUTION='served', VISION_MODE='on',
               HF2Q_UNSAFE_EXPERIMENTS='1')
    version = sp.check_output([env['HF2Q_BIN'], '--version'], env=env, timeout=20, text=True).strip()
    require(version == 'hf2q ' + ids[1], 'candidate version mismatch')
    probe = out / 'thermal'
    sp.run(['/usr/bin/swiftc', '-O', '-whole-module-optimization', '-o', str(probe),
            'scripts/macos_thermal_probe.swift'], check=True, timeout=90, env=env)
    sample(probe, out, os.getpid())
    with verified(os.environ) as (publication, check_files):
        (out / 'publication.json').write_bytes(encode(publication))
        modes = {}
        for mode in ('dspark', 'off'):
            modes[mode] = qualify(out / mode, mode, ids, probe, env, check_files)
    require(identity(os.environ) == ids and host_identity() == (host, receipt), 'candidate or host changed')
    result = dict(schema='hf2q.deepseek41.production.v1', status='pass', source_sha=ids[0], version=ids[1],
                  crate_sha256=ids[2], binary_sha256=ids[3], publication=publication, host=host,
                  host_sha256=receipt, context=CONTEXT, slots=4, execution='served', modes=modes)
    (out / 'summary.json').write_bytes(encode(result) + b'\n')


if __name__ == '__main__':
    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    main()

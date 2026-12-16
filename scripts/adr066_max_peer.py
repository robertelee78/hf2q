#!/usr/bin/env python3
"""ADR-066 M1: measure the B5 peer, never hf2q inference or conversion.

Without --run, report the local host and missing bytes only. No model load,
download or wired-limit change. Use a fresh private output directory per run.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess as sp
import tempfile
import threading
import time
import tomllib
import urllib.error
import urllib.request

from adr066_reference_wire import digest, encode, exchange
from deepseek4_golden import require_quiet_host
from verify_adr066_reference_lock import DEFAULT_LOCK, file_identity, require, verify_local

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / 'scripts/fixtures/deepseek4-agentic-repo-context.txt'
PEER = json.loads((ROOT / 'docs/research/adr066-peer-fixture-receipt.json').read_bytes())['peer']
WINDOW = 'Max-M1-peer-window'
OUTPUT = 256
REPEATS = 5
PROBE = '''
import Foundation
import Metal
let d = MTLCreateSystemDefaultDevice()!
let metal = Bundle(path: "/System/Library/Frameworks/Metal.framework")!
let host: [String: Any] = ["device": d.name, "max_buffer_length": d.maxBufferLength,
    "recommended_working_set": d.recommendedMaxWorkingSetSize,
    "metal_build": metal.infoDictionary!["CFBundleVersion"]!]
print(String(decoding: try JSONSerialization.data(withJSONObject: host), as: UTF8.self))
'''


def command(*args):
    return sp.check_output(args, text=True, timeout=60).strip()


def save(path, value):
    with path.open('xb') as f:
        f.write(encode(value) + b'\n')


def pinned_pack():
    hub = json.loads(DEFAULT_LOCK.read_bytes())['hub']
    source = hub['unsloth']
    checkpoint = hub['official']['repo'].split('/')[-1]
    require(source['repo'] == f'unsloth/{checkpoint}-GGUF', 'B2 checkpoint mismatch')
    files = {k: v for k, v in source['files'].items() if k.startswith('UD-IQ1_S/')}
    expected = {f'UD-IQ1_S/{checkpoint}-UD-IQ1_S-{n:05}-of-00005.gguf' for n in range(1, 6)}
    require(files.keys() == expected and all('lfs_sha256' in v for v in files.values()),
            'incomplete or mixed B2 UD-IQ1_S pack')
    return dict(repo=source['repo'], revision=source['revision'], files=files)


def inspect_host(root, pack):
    host = json.loads(command('xcrun', 'swift', '-e', PROBE))
    missing = [name for name, spec in pack['files'].items()
               if not (root / name).is_file() or (root / name).stat().st_size != spec['size']]
    host.update(expected_repo=pack['repo'], expected_revision=pack['revision'],
                memory_bytes=int(command('sysctl', '-n', 'hw.memsize')),
                iogpu_wired_limit_mb=int(command('sysctl', '-n', 'iogpu.wired_limit_mb')),
                os=command('sw_vers', '-productVersion'), build=command('sw_vers', '-buildVersion'),
                metal_compiler=command('xcrun', 'metal', '--version'),
                free_disk_bytes=shutil.disk_usage(root).free, missing_or_wrong_size=missing,
                missing_bytes=sum(pack['files'][name]['size'] for name in missing),
                payload_bytes=sum(v['size'] for v in pack['files'].values()))
    return host


def admit(host, pack):
    require(host['device'] == 'Apple M5 Max' and host['memory_bytes'] == 128 * 2**30,
            'M1 requires the 128 GiB M5 Max, not the Studio')
    require(not host['missing_or_wrong_size'], 'incomplete B2 UD-IQ1_S payload')
    # The pinned final shard contains only the lazily gathered Engram table.
    body = [pack['files'][name]['size'] for name in sorted(pack['files'])[:-1]]
    require(max(body) <= host['max_buffer_length'], 'body shard exceeds Metal buffer limit')
    require(sum(body) < host['recommended_working_set'],
            'body alone exceeds recommended working set; no wired-limit changes made')


def reserve(claim, session, now):
    state = claim['state']
    require(claim['schema'] == 'vox.room.op/1' and claim['type'] == 'claim' and claim['ok'] is True
            and claim['outcome'] == 'applied' and claim['unagreed'] == [] and claim['room']
            and claim['resource'] == state['resource'] == WINDOW
            and state['mine'] is True and state['state'] == 'held'
            and claim['entry_hash'] == state['acquisition'] and session == claim['session'] == state['owner_session']
            and state['since_millis'] <= now < state['expires_millis'], 'missing or expired Max reservation')


def launch_args(binary, first, port, slots, context):
    return [str(binary), '--model', str(first), '--host', '127.0.0.1', '--port', str(port),
            '--ctx-size', str(context * slots), '--parallel', str(slots), '--no-kv-unified',
            '--batch-size', '2048', '--ubatch-size', '512', '--gpu-layers', '999', '--fit', 'off',
            '--flash-attn', 'on', '--no-context-shift', '--no-cache-prompt', '--cache-ram', '0',
            '--slots', '--no-webui']


@contextmanager
def server(binary, first, slots, context, directory, guard):
    require_quiet_host()
    guard()
    require('AC Power' in command('pmset', '-g', 'batt'), 'connect AC power')
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    args = launch_args(binary, first, port, slots, context)
    save(directory / 'launch.json', args)
    env = {k: os.environ[k] for k in ('HOME', 'PATH', 'TMPDIR') if k in os.environ}
    with (directory / 'server.log').open('xb') as log:
        process = sp.Popen(args, stdout=log, stderr=sp.STDOUT, env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + 1200
            while True:
                require(process.poll() is None, 'peer exited; inspect server.log')
                guard()
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as reply:
                        if json.load(reply)['status'] == 'ok':
                            break
                except (urllib.error.URLError, TimeoutError):
                    pass
                require(time.monotonic() < deadline, 'peer startup timed out')
                time.sleep(2)
            actual, _ = exchange(port, '/slots', None, directory / 'slots', 10, 2**20)
            require(len(actual) == slots and sorted(x['id'] for x in actual) == list(range(slots))
                    and all(x['n_ctx'] == context and not x['is_processing'] for x in actual),
                    'peer changed slot count, available context or occupancy')
            yield port, process
        finally:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
                if process.poll() is not None:
                    break
                process.send_signal(sig)
                try:
                    process.wait(timeout=15)
                except sp.TimeoutExpired:
                    continue
            require(process.poll() is not None, 'could not reap peer')
            with socket.socket() as s:
                require(s.connect_ex(('127.0.0.1', port)) != 0, 'peer listener survived shutdown')
    require_quiet_host()


def observe(reply, slot, count):
    timing = reply['timings']
    require(reply['id_slot'] == slot and reply['truncated'] is False and reply['stop_type'] == 'limit'
            and timing['cache_n'] == 0 and timing['prompt_n'] == reply['tokens_evaluated'] == count
            and timing['predicted_n'] == reply['tokens_predicted'] == len(reply['tokens']) == OUTPUT,
            'wrong slot, shortened, truncated or cache-contaminated workload')
    # B5 server_slot_stats::n_gen_steps: the first token comes from prefill.
    for name, steps in (('prompt', count), ('predicted', OUTPUT - 1)):
        ms, rate = timing[name + '_ms'], timing[name + '_per_second']
        require(math.isfinite(ms) and ms > 0 and math.isfinite(rate) and rate > 0
                and math.isclose(rate * ms / 1000, steps, rel_tol=1e-5),
                'inconsistent peer speed counters')
    return dict(slot=slot, timings=timing, output_ids_sha256=hashlib.sha256(encode(reply['tokens'])).hexdigest())


def summarize(runs, slots):
    require(len(runs) == 1 + REPEATS and all([r['slot'] for r in group] == list(range(slots)) for group in runs),
            'missing warmup, measured repeats or slot')
    result = []
    for slot in range(slots):
        times = [r[slot]['timings'] for r in runs[1:]]
        pp = statistics.median(t['prompt_per_second'] for t in times)
        tg = statistics.median(t['predicted_per_second'] for t in times)
        result.append(dict(slot=slot, prefill_tps=pp, decode_tps=tg,
                           prefill_vs_reported_360=pp / 360, decode_vs_reported_35=tg / 35))
    return result


def measure(port, process, slots, context, directory, guard):
    def tokenize(text, name):
        response, _ = exchange(port, '/tokenize', dict(content=text, add_special=False, parse_special=False),
                               directory / name, 120, 16 * 2**20)
        return response['tokens']

    corpus = tokenize(CORPUS.read_text(), 'corpus')
    count = context - OUTPUT
    require(corpus, 'empty corpus')
    requests = []
    for slot in range(slots):
        prefix = tokenize(f'Review #{slot}: explain the conversion code.\n', f'prefix-{slot}')
        ids = prefix + (corpus * math.ceil((count - len(prefix)) / len(corpus)))[:count - len(prefix)]
        require(len(ids) == count, 'prompt does not fill the slot')
        requests.append(dict(prompt=ids, n_predict=OUTPUT, cache_prompt=False, stream=False, id_slot=slot,
                             return_tokens=True, ignore_eos=True, temperature=0, seed=0))
    runs = []
    with ThreadPoolExecutor(max_workers=slots) as workers:
        for iteration in range(REPEATS + 1):
            guard()
            barrier = threading.Barrier(slots)
            tasks = [workers.submit(exchange, port, '/completion', request, directory / f'{iteration}-{slot}',
                                    14400, 32 * 2**20, barrier=barrier) for slot, request in enumerate(requests)]
            try:
                while not all(task.done() for task in tasks):
                    guard()
                    require(process.poll() is None, 'peer died during benchmark')
                    time.sleep(3)
                runs.append([observe(task.result()[0], slot, count) for slot, task in enumerate(tasks)])
            except BaseException:
                barrier.abort()
                process.kill()
                raise
    return dict(context=context, slots=slots, prompt_tokens=count, output_tokens=OUTPUT,
                requests_sha256=[hashlib.sha256(encode(req)).hexdigest() for req in requests],
                runs=runs, medians=summarize(runs, slots))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='existing parent of UD-IQ1_S')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--run', action='store_true')
    p.add_argument('--binary', type=Path, help='pinned llama-server')
    p.add_argument('--claim', type=Path, help=f'Vox winning claim JSON: {WINDOW}')
    p.add_argument('--session')
    p.add_argument('--contexts', type=int, nargs='+', default=[8192, 32768])
    p.add_argument('--slots', type=int, nargs='+', choices=[1, 4], default=[1, 4])
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    pack = pinned_pack()
    args.output.mkdir(mode=0o700)
    host = inspect_host(root, pack)
    save(args.output / 'host.json', host)
    print(json.dumps(host, indent=2), flush=True)
    if not args.run:
        return
    admit(host, pack)
    require(args.binary and args.claim and args.session, 'need binary, reservation and session')
    require(all(8192 <= c <= 1048576 and c % 256 == 0 for c in args.contexts), 'invalid per-slot context')
    binary = args.binary.resolve(strict=True)
    claim = json.loads(args.claim.read_bytes())
    reserve(claim, args.session, time.time_ns() // 10**6)
    save(args.output / 'reservation.json', claim)
    require_quiet_host()
    version = sp.check_output([binary, '--version'], text=True, stderr=sp.STDOUT, timeout=20)
    require(PEER['commit'] == (ROOT / 'data/llama_cpp_pin.txt').read_text().strip()
            and PEER['commit'][:7] in version, 'peer does not report the B5 revision')
    require(not command('git', '-C', ROOT, 'status', '--porcelain', '--untracked-files=no'), 'dirty benchmark source')
    save(args.output / 'identity.json', dict(peer_commit=PEER['commit'], peer_version=version,
         binary_sha256=digest(binary), hf2q_commit=command('git', '-C', ROOT, 'rev-parse', 'HEAD'),
         script_sha256=digest(__file__), corpus_sha256=digest(CORPUS),
         mlx_native_pin=tomllib.loads((ROOT / 'Cargo.toml').read_text())['dependencies']['mlx-native']))
    require({p.relative_to(root).as_posix() for p in (root / 'UD-IQ1_S').glob('*.gguf')} == set(pack['files']),
            'unexpected split set')
    checked = verify_local(pack, root, allow_large=True)
    save(args.output / 'artifacts.json', checked)
    first = root / min(pack['files'])
    with tempfile.TemporaryDirectory() as tmp, (args.output / 'thermal.tsv').open('x') as log:
        thermal = Path(tmp) / 'thermal'
        sp.run(['xcrun', 'swiftc', ROOT / 'scripts/macos_thermal_probe.swift', '-o', thermal], check=True)

        def guard():
            now = time.time_ns() // 10**6
            reserve(claim, args.session, now)
            status = command(thermal)
            print(now, status, file=log, flush=True)
            require(status in ('nominal', 'fair'), 'unsafe or unavailable thermal state')

        for slots in args.slots:
            for context in args.contexts:
                directory = args.output / f'{slots}x{context}'
                directory.mkdir()
                with server(binary, first, slots, context, directory, guard) as (port, process):
                    result = measure(port, process, slots, context, directory, guard)
                guard()
                for name, info in checked['files'].items():
                    require(list(file_identity((root / name).stat())) == info['file_identity'], 'shard changed')
                save(directory / 'result.json', result)
                print(directory.name, result['medians'], flush=True)


if __name__ == '__main__':
    main()

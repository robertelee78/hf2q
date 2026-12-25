#!/usr/bin/env python3
"""ADR-066 M1 • ISTA 1214 IQ1_S plus Engram, pinned upstream, never hf2q inference.

Inventory is metadata only. --verify reads and authenticates the entire pack;
--run also needs the winning host claim and approval for the exact plan. No
fallback to CPU experts, context fitting, sysctl changes or draft model.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import platform
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import statistics
import subprocess as sp
import tempfile
import threading
import time
import urllib.error
import urllib.request

from adr066_context_wire import context_head
from capture_adr066_reference_baseline import Capture, sentinel_for
from adr066_reference_wire import digest, encode, exchange
from deepseek4_golden import capture_lock, require_quiet_host
from verify_adr066_reference_lock import DEFAULT_LOCK, file_identity, require, verify_local

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / 'scripts/fixtures/adr066-reference-context.txt'
PEER = json.loads((ROOT / 'docs/research/adr066-peer-fixture-receipt.json').read_bytes())['peer']
WINDOW = 'Max-M1-peer-window'
INVENTORY = ROOT / 'docs/research/adr066-m1-ista-inventory.json'
THRESHOLDS = ROOT / 'docs/research/adr066-thresholds.json'
MATRIX = json.loads(THRESHOLDS.read_bytes())['matrix']
OUTPUT = MATRIX['output_tokens']
REPEATS = MATRIX['repeats']
CLIENTS = (1, 4)
CONTEXTS = tuple(8192 << i for i in range(8))
SETTINGS = dict(MATRIX['sampling'], n_predict=OUTPUT, ignore_eos=True, stream=False)
REVISION = '02631ea947c2548e52b520d72a8fe63d43804bf5'
PEER_PIN = '74bca3950054eed1795f525cb9cf06bfe796492d'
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
    lock = json.loads(DEFAULT_LOCK.read_bytes())
    source = json.loads(INVENTORY.read_bytes())
    name = 'DeepSeek-V4.1-Flash-1214'
    require(source['schema'] == 'hf2q.adr066-m1-ista-inventory.v1'
            and source['repo'] == f'ISTA-DASLab/{name}-GSQ-RCO-GGUF'
            and source['revision'] == REVISION, 'wrong M1 ISTA checkpoint')
    peer = lock['sources']['peer_merge']
    require(PEER_PIN == PEER['commit'] == peer['revision'] == (ROOT / 'data/llama_cpp_pin.txt').read_text().strip()
            and PEER['tree'] == peer['tree'], 'upstream peer pin mismatch')
    body = [f'{name}-GSQ-RCO-IQ1_S-{n:05}-of-00005.gguf' for n in range(1, 6)]
    engram = f'{name}-Engram-IQ4_NL.gguf'
    files = source['files']
    require(source['body'] == body and source['engram'] == engram
            and files.keys() == set(body + [engram])
            and all(v['size'] == v['lfs_size'] > 0
                    and re.fullmatch('[0-9a-f]{64}', v['lfs_sha256'])
                    and re.fullmatch('[0-9a-f]{40}', v['git_blob_sha1']) for v in files.values()),
            'incomplete or mixed M1 ISTA pack')
    return dict(repo=source['repo'], revision=source['revision'], body=body, engram=engram, files=files)


def inspect_host(root, pack):
    host = json.loads(command('xcrun', 'swift', '-e', PROBE))
    missing = [name for name, spec in pack['files'].items()
               if not (root / name).is_file() or (root / name).stat().st_size != spec['size']]
    compiler = command('xcrun', 'metal', '--version').splitlines()
    host.update(memory_bytes=int(command('sysctl', '-n', 'hw.memsize')),
                iogpu_wired_limit_mb=int(command('sysctl', '-n', 'iogpu.wired_limit_mb')),
                os=command('sw_vers', '-productVersion'), build=command('sw_vers', '-buildVersion'),
                metal_compiler=[line for line in compiler if not line.startswith('InstalledDir:')],
                free_disk_bytes=shutil.disk_usage(root).free, missing_or_wrong_size=missing,
                unexpected_gguf_members=sorted(p.name for p in root.glob('*.gguf')
                                               if not p.name.startswith('._') and p.name not in pack['files']),
                missing_bytes=sum(pack['files'][name]['size'] for name in missing),
                payload_bytes=sum(v['size'] for v in pack['files'].values()))
    return host


def kv_payload(context, slots):
    # 1214 metadata (00001); upstream 74bca395 src/llama-kv-cache-iswa.cpp:73,
    # llama-kv-cache-dsv4.cpp:1297-1442. Per-stream K only, no rollback or
    # mirrors. All 40 windows use PAD(128 + ubatch, 256) = 768 F16 rows.
    # Compressed owners 2/8/14 at ratio 2, 20 at ratio 1, with 128 index keys.
    def pad(n):
        return (n + 255) // 256 * 256

    raw = 40 * 768 * 512 * 2
    compressed = (3 * pad(context // 2) + pad(context)) * (512 + 128) * 2
    state = (3 * 2 + 1) * 512 * 2 * 4  # F32 compressor KV and scores
    return slots * (raw + compressed + state)


def capacity(host, pack):
    # All five body shards count; the separate sixth file is the lazy table.
    # This conservative file bound is not a claim about actual Metal mapping.
    body = [pack['files'][name]['size'] for name in pack['body']]
    headroom = host['recommended_working_set'] - sum(body)
    # Use the existing L4 reserve policy for preflight, not free RAM from a
    # second process. CPU MoE placement does not free unified memory.
    runtime = 2 << 30
    os_reserve = (host['memory_bytes'] + 4) // 5
    physical = host['memory_bytes'] - sum(body) - runtime - os_reserve
    return dict(runtime_reserve_bytes=runtime, os_reserve_bytes=os_reserve,
                physical_headroom_before_cache_bytes=physical,
                body_file_bytes=sum(body), largest_body_file_bytes=max(body),
                body_headroom_bytes=headroom,
                cells=[dict(clients=s, per_slot=c, kv_payload_bytes=kv_payload(c, s),
                            metal_proxy_remaining_bytes=headroom - kv_payload(c, s),
                            physical_remaining_bytes=physical - kv_payload(c, s))
                       for c in CONTEXTS for s in CLIENTS],
                excludes='runtime, mapped-page rounding, graph scratch, lazy reads and host pressure; not fit evidence')


def admit(host, pack, context, slots):
    require(host['device'] == 'Apple M5 Max' and host['memory_bytes'] == 128 * 2**30,
            'M1 requires the 128 GiB M5 Max, not the Studio')
    require(context in CONTEXTS and slots in CLIENTS, 'outside the predeclared sweep')
    limits = capacity(host, pack)
    require(limits['largest_body_file_bytes'] <= host['max_buffer_length'], 'body shard exceeds Metal buffer limit')
    room = limits['body_headroom_bytes'] - kv_payload(context, slots)
    require(room > 0, f'body and cache exceed recommended working set by {-room} bytes before scratch')
    physical = limits['physical_headroom_before_cache_bytes'] - kv_payload(context, slots)
    require(physical > 0, f'physical budget exceeded by {-physical} bytes before compute and lazy pages')
    require(not host['missing_or_wrong_size'], 'incomplete M1 ISTA body or Engram payload')


def reserve(claim, session, room, now):
    state = claim['state']
    since, expires, ttl = state['since_millis'], state['expires_millis'], state['ttl_secs']
    require(all(type(x) is int for x in (since, expires, ttl)) and 0 < ttl and expires == since + ttl * 1000
            and room and claim['room'] == room and state['owner_fp'] and state['acquisition'] and session,
            'invalid Max reservation identity')
    require(claim['schema'] == 'vox.room.op/1' and claim['type'] == 'claim' and claim['ok'] is True
            and claim['status'] in ('posted', 'already-posted')
            and claim['outcome'] == 'applied' and claim['unagreed'] == []
            and claim['resource'] == state['resource'] == WINDOW
            and state['mine'] is True and state['state'] == 'held'
            and claim['entry_hash'] == state['acquisition'] and session == claim['session'] == state['owner_session']
            and state['since_millis'] <= now < state['expires_millis'], 'missing or expired Max reservation')


def launch_args(binary, first, port, slots, context):
    return [str(binary), '--model', str(first), '--host', '127.0.0.1', '--port', str(port),
            '--ctx-size', str(context * slots), '--parallel', str(slots), '--no-kv-unified',
            '--batch-size', '2048', '--ubatch-size', '512', '--gpu-layers', '999', '--fit', 'off',
            '--load-mode', 'mmap', '--lazy-mode', 'on', '--moe-cache-mib', '0',
            '--cache-type-k', 'f16', '--cache-type-v', 'f16', '--flash-attn', 'on',
            '--cont-batching', '--no-cache-idle-slots', '--cache-reuse', '0',
            '--spec-type', 'none', '--no-mmproj', '--ctx-checkpoints', '0',
            '--no-context-shift', '--no-cache-prompt', '--cache-ram', '0',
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
            props, _ = exchange(port, '/props', None, directory / 'props', 10, 2**20)
            require(props['total_slots'] == slots and props['default_generation_settings']['n_ctx'] == context
                    and props['model_path'] == str(first) and PEER_PIN[:7] in props['build_info'],
                    'wrong loaded model, server or context')
            actual, _ = exchange(port, '/slots', None, directory / 'slots', 10, 2**20)
            require(len(actual) == slots and sorted(x['id'] for x in actual) == list(range(slots))
                    and all(x['n_ctx'] == context and not x['is_processing'] and not x['speculative'] for x in actual),
                    'peer changed slot count, context, speculation or occupancy')
            placement((directory / 'server.log').read_text(errors='replace'))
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
            save(directory / 'peer-lifecycle.json',
                 dict(pid=process.pid, returncode=process.returncode, port=port, listener_closed=True))
    require_quiet_host()


def placement(log):
    require('offloaded 41/41 layers to GPU' in log and 'MTL0_Mapped model buffer size' in log and
            "tensor 'per_layer_token_embd.weight'" in log and 'lazy read enabled' in log and
            "enabling prefetch for 'per_layer_token_embd.weight'" in log,
            'missing expected Metal or lazy Engram placement')


def observe(reply, slot, count):
    timing = reply['timings']
    require(all(reply['generation_settings'][k] == v for k, v in SETTINGS.items()), 'peer changed sampling')
    require(reply['id_slot'] == slot and reply['truncated'] is False and reply['stop_type'] == 'limit'
            and all(type(i) is int and i >= 0 for i in reply['tokens'])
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


class PeerTokenizer(Capture):
    """Reuse the B6 rendered cut/round-trip checks with the peer tokenizer."""
    def json(self, route, body, label, *, deadline=None):
        body.pop('model')
        if route == '/tokenize':
            body.update(add_special=False, parse_special=True)
        return super().json(route, body, label, deadline=deadline)


def make_request(tokenizer, cell, iteration, slot, count):
    prefix = context_head(sentinel_for(cell, iteration, slot))
    _, ids, _ = tokenizer.exact_content(prefix, count, None, f'{iteration}-{slot}')
    return dict(SETTINGS, prompt=ids, cache_prompt=False, n_cache_reuse=0, id_slot=slot, return_tokens=True)


def cohort_wall(wires, snapshots, context):
    start = max(r['send_finished_ns'] for r in wires)
    end = min(r['finished_ns'] for r in wires)
    require(start < end, 'non-overlapping clients')
    if len(wires) > 1:
        # Overlapping TCP requests alone do not prove active decoding.
        first = None
        progressed = False
        for rows, wire in snapshots:
            if wire['started_ns'] < start or wire['finished_ns'] > end:
                continue
            rows = sorted(rows, key=lambda r: r['id'])
            require([r['id'] for r in rows] == list(range(len(wires))), 'unexpected slots')
            if not all(r['is_processing'] for r in rows):
                continue
            require(all(r['n_ctx'] == context and not r['speculative'] and r['n_prompt_tokens_cache'] == 0
                        for r in rows), 'context, speculation or cache changed')
            jobs = tuple(r['id_task'] for r in rows)
            require(len(set(jobs)) == len(rows), 'duplicate task')
            counts = [r['next_token'][0]['n_decoded'] for r in rows]
            if not all(0 < n < OUTPUT for n in counts):
                continue
            if first is None:
                first = jobs, counts
            else:
                require(first[0] == jobs, 'task changed during wave')
                progressed |= all(b > a for a, b in zip(first[1], counts))
        require(progressed, 'missing concurrent decode progression')
    return (max(r['finished_ns'] for r in wires) - min(r['started_ns'] for r in wires)) / 1e9


def prompt_count(context):
    # The no-shift fence precedes the output budget check. At equality the
    # final token would be marked truncated (server-context.cpp:2142).
    return context - OUTPUT - 1


def approval_key(receipt, claim, slots, context):
    # Make an operator's approved plan specific to this acquisition, binary,
    # corpus, flags, placement, hardware envelope and workload. Like a saved
    # claim, this is a binding, not proof of live ownership or authentication.
    return hashlib.sha256(encode([receipt['identity'], receipt['plan'], claim['entry_hash'],
                                  slots, context, receipt['revision']])).hexdigest()


def measure(port, process, slots, context, directory, guard):
    cell = dict(label=f'{context // 1024}K', clients=slots)
    count = prompt_count(context)
    tokenizer = PeerTokenizer(dict(port=port, corpus=CORPUS.read_text(), request_timeout_s=120,
                                   max_response_bytes=64 * 2**20), directory)
    tokenizer.prepare_tokenizer(None)
    runs, spans, inputs = [], [], []
    with ThreadPoolExecutor(max_workers=slots) as workers:
        for iteration in range(REPEATS + 1):
            requests = [make_request(tokenizer, cell, iteration, i, count) for i in range(slots)]
            inputs.append([hashlib.sha256(encode(req)).hexdigest() for req in requests])
            guard()
            barrier = threading.Barrier(slots)
            tasks = [workers.submit(exchange, port, '/completion', request, directory / f'{iteration}-{slot}',
                                    14400, 32 * 2**20, barrier=barrier) for slot, request in enumerate(requests)]
            snapshots = []
            try:
                while not all(task.done() for task in tasks):
                    require(process.poll() is None, 'peer died during benchmark')
                    guard()
                    if slots > 1:
                        path = directory / f'active-{iteration}-{len(snapshots)}'
                        rows, wire = exchange(port, '/slots', None, path, 120, 64 * 2**20)
                        snapshots.append((rows, wire))
                    time.sleep(1)
                responses, wires = zip(*(task.result() for task in tasks))
                spans.append(cohort_wall(wires, snapshots, context))
                group = []
                for slot, reply in enumerate(responses):
                    expected = sentinel_for(cell, iteration, slot)
                    require(reply['content'].lstrip().startswith(expected) and
                            'B6_' not in reply['content'].replace(expected, ''), 'missing or foreign sentinel')
                    group.append(observe(reply, slot, count))
                runs.append(group)
            except BaseException:
                barrier.abort()
                process.kill()
                raise
    return dict(context=context, slots=slots, prompt_tokens=count, output_tokens=OUTPUT,
                requests_sha256=inputs, cohort_wall_seconds=spans, runs=runs, medians=summarize(runs, slots))


@contextmanager
def monitor(directory, claim, session, room, baseline):
    # Keep sampling during blocking hash, HTTP and teardown calls too.
    with tempfile.TemporaryDirectory() as tmp, (directory / 'health.jsonl').open('x') as log:
        thermal = Path(tmp) / 'thermal'
        sp.run(['xcrun', 'swiftc', ROOT / 'scripts/macos_thermal_probe.swift', '-o', thermal], check=True)
        stop = threading.Event()
        last = None

        def sample():
            nonlocal last
            now = time.time_ns() // 10**6
            reserve(claim, session, room, now)
            state = runtime_state()
            status = command(thermal)
            print(json.dumps(dict(time_ms=now, thermal=status, **state)), file=log, flush=True)
            require(status in ('nominal', 'fair') and state['ac'] and state['mode'] == 2 and
                    state['pressure'] == 1 and state['swap'] == baseline['swap'],
                    'unsafe thermal, pressure, swap or power change')
            require(last is None or 0 <= now - last < 5000, 'health observation gap')
            last = now
            return status

        def watch():
            while not stop.wait(2):
                sample()

        require(sample() == 'nominal', 'nominal start required')
        with ThreadPoolExecutor(max_workers=1) as pool:
            health = pool.submit(watch)

            def guard(*_):
                if health.done():
                    health.result()
                now = time.time_ns() // 10**6
                reserve(claim, session, room, now)
                require(0 <= now - last < 5000, 'stale health observation')

            # Interrupt the main thread even in verify_local's shard loop or
            # a blocking tokenizer request. Never interrupt cleanup twice.
            def alarm(*_):
                try:
                    guard()
                except BaseException:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    raise

            previous = signal.signal(signal.SIGALRM, alarm)
            try:
                signal.setitimer(signal.ITIMER_REAL, 1, 1)
                yield guard
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
                stop.set()
                health.result()
                sample()


def plan(host, pack):
    require(digest(CORPUS) == MATRIX['corpus_sha256'] and MATRIX['warmups'] == 1 and
            REPEATS >= 5 and list(CLIENTS) == MATRIX['clients'], 'B6 workload changed')
    return dict(controls=[8192, 32768], contexts=CONTEXTS, clients=CLIENTS,
                order='Ascending per-slot context, 1 then 4 clients, fresh server per cell. Stop on unsafe admission.',
                common='Largest tested context with complete receipts at both counts. No interpolation or Studio substitution.',
                scope='M1 peer text rate baseline only, not task, vision, cache reuse or latency qualification.',
                corpus_sha256=digest(CORPUS), thresholds_sha256=digest(THRESHOLDS),
                prompt='B6 no-thinking chat, unique context_head(sentinel_for(cell, repeat, rank)); exact token cut to slot minus output minus one.',
                example_launch=launch_args('llama-server', pack['body'][0], 8080, 1, 8192),
                sampling=SETTINGS, warmups=1, measured=REPEATS, cache='cold, zero hits required',
                metrics='Median by rank after warmup. Decode is 255 post-prefill steps; do not sum slot rates.',
                capacity=capacity(host, pack))


def runtime_state():
    power = command('pmset', '-g', 'batt').splitlines()[0]
    modes = command('pmset', '-g', 'custom').split('AC Power:')[-1]
    mode = re.search(r'(?m)^\s*powermode\s+(\d+)', modes)
    pressure = int(command('sysctl', '-n', 'kern.memorystatus_vm_pressure_level'))
    swap = command('sysctl', '-n', 'vm.swapusage')
    return dict(ac='AC Power' in power, mode=int(mode[1]) if mode else None,
                pressure=pressure, swap=swap)


def identity(binary):
    version = sp.check_output([binary, '--version'], text=True, stderr=sp.STDOUT, timeout=20)
    marker = re.search(r'commit ([a-f0-9]{7,40})\)', version)
    require(marker and PEER_PIN.startswith(marker[1]),
            'peer does not report pinned revision')
    return dict(peer_commit=PEER_PIN, peer_tree=PEER['tree'], peer_version=version.strip(),
                platform=platform.machine(), proposed_build_options='-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_ACCELERATE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF',
                binary_sha256=digest(binary), collector_sha256=digest(__file__),
                inventory_sha256=digest(INVENTORY))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='directory containing five ISTA body shards and separate Engram')
    p.add_argument('--output', type=Path, required=True, help='fresh private receipt directory')
    p.add_argument('--binary', type=Path, help='pinned llama-server (inventory only requests --version)')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='hash the entire pack, no launch')
    mode.add_argument('--run', action='store_true', help='one independently approved cell only')
    p.add_argument('--claim', type=Path, help=f'Vox winning claim JSON: {WINDOW}')
    p.add_argument('--session')
    p.add_argument('--room', help='current bound Vox room, required with a claim')
    p.add_argument('--approved-plan', help='owner-approved cell digest for this active Max claim')
    p.add_argument('--context', type=int, choices=CONTEXTS)
    p.add_argument('--slots', type=int, choices=CLIENTS)
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    pack = pinned_pack()
    args.output.mkdir(mode=0o700)
    host = inspect_host(root, pack)
    receipt = dict(schema='hf2q.adr066-m1-preflight.v1', observed_utc=time.strftime('%FT%TZ', time.gmtime()),
                   host=host, state=runtime_state(), repo=pack['repo'], revision=pack['revision'],
                   plan=plan(host, pack), model_loaded=False, speed_verdict=None, largest_common_context=None)
    if args.binary:
        args.binary = args.binary.resolve(strict=True)
        receipt['identity'] = identity(args.binary)
    claim = json.loads(args.claim.read_bytes()) if args.claim else None
    if claim and args.binary and args.slots and args.context:
        reserve(claim, args.session, args.room, time.time_ns() // 10**6)
        receipt['cell_digest'] = approval_key(receipt, claim, args.slots, args.context)
    save(args.output / 'preflight.json', receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    if args.run:
        admit(host, pack, args.context, args.slots)
        require(args.binary, 'need pinned binary')
    if not (args.verify or args.run):
        return
    require(args.claim and args.session and args.room, 'need reservation, session and current room')
    if args.run:
        require(args.approved_plan == receipt['cell_digest'], 'missing or mismatched approval for this cell')
    reserve(claim, args.session, args.room, time.time_ns() // 10**6)
    save(args.output / 'reservation.json', claim)
    require_quiet_host()
    require(not host['unexpected_gguf_members'], 'unexpected ISTA body or Engram set')
    with capture_lock(args.claim), monitor(args.output, claim, args.session, args.room, receipt['state']) as guard:
        checked = verify_local(pack, root, allow_large=True)
        guard()
        save(args.output / 'artifacts.json', checked)
        try:
            if args.run:
                result = collect(args, root, pack, guard, checked, receipt['identity'])
        finally:
            check_files(root, checked)
    # Only a fully successful cell, including its final health sample, gets a result.
    if args.run:
        save(args.output / 'result.json', result)
        print(result['medians'], flush=True)


def check_files(root, checked):
    for name, info in checked['files'].items():
        require(list(file_identity((root / name).stat())) == info['file_identity'], 'shard changed')


def collect(args, root, pack, guard, checked, build):
    require(not command('git', '-C', ROOT, 'status', '--porcelain', '--untracked-files=no'), 'dirty benchmark source')
    save(args.output / 'source.json', dict(hf2q_commit=command('git', '-C', ROOT, 'rev-parse', 'HEAD')))
    check_files(root, checked)
    require(digest(args.binary) == build['binary_sha256'], 'peer binary changed')
    first = root / pack['body'][0]
    with server(args.binary, first, args.slots, args.context, args.output, guard) as (port, process):
        result = measure(port, process, args.slots, args.context, args.output, guard)
    guard()
    return result


if __name__ == '__main__':
    main()

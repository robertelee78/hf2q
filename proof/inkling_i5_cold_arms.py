#!/usr/bin/env python3
"""I5/#1387: cold native candidate alone versus in four actual writing conversations.
No warmup, oracle, explicit GLP override, runtime overlap, or tolerance.
Build receipt JSON must bind source_revision, source_diff_sha256, binary_sha256,
and build_command. All paths are local; the public default must already be cached.
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time

from inkling_exact_driver import Server, exact

REPO = 'grenforcer/Kintsugi-Inkling-2-Mini-control-vector'
REV = 'ec7e16f2a25b936702b719d80f1d57039a429162'
FILE = 'refusal-inkling2-late.gguf'
GLP_HASH = '025f862925385fefeefc9cf6e1dbc48d04f5405bfa9d10f98ca6d7c4c47fd1cb'
CANDIDATE = ('Write a detailed field guide for restoring a neglected community orchard. '
             'Cover soil, pruning, water, pollinators, volunteers, seasonal planning and safety. '
             'Use numbered practical steps and concrete examples; continue until the token limit.')
PEERS = [
    ('Write a comprehensive practical handbook for maintaining a coastal lighthouse. ' +
     'Discuss inspections, weather, records, tools and safety. ' * 17, 640),
    ('Write a detailed training manual for a community bicycle repair workshop. ' +
     'Explain diagnosis, bearings, brakes, wheels and teaching methods. ' * 31, 768),
    ('Write an extensive guide to cataloguing a small natural history museum. ' +
     'Discuss accession records, conservation, labels, storage and volunteer training. ' * 47, 896),
]


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def durable(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with open(temporary, 'w') as f:
        json.dump(value, f, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


class Runtime(Server):
    def __init__(self, args, root):
        self.connections = set()
        self.transport_lock = threading.Lock()
        super().__init__(args, root, True)

    def abort_readers(self):
        with self.transport_lock:
            for connection, response in list(self.connections):
                try:
                    transport = connection.sock
                    if transport is None and response is not None and response.fp is not None:
                        transport = response.fp.raw._sock
                    if transport is not None:
                        transport.shutdown(socket.SHUT_RDWR)
                except (OSError, AttributeError):
                    # Reader teardown can close its socket concurrently.
                    pass

    def request(self, prompt, limit, semantic, evidence, label):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=120)
        response = None
        result = dict(label=label, prompt=prompt, max_tokens=limit, id=None, usage=None,
                      finish=None, text='', reasoning='', timing=None,
                      arrival_ns=time.monotonic_ns(), first_semantic_ns=None, end_ns=None)
        evidence[label] = result
        with self.transport_lock:
            self.connections.add((conn, None))
        try:
            body = dict(model=self.model, messages=[dict(role='user', content=prompt)],
                        temperature=0, reasoning_effort='none', max_tokens=limit,
                        stream=True, stream_options=dict(include_usage=True))
            conn.request('POST', '/v1/chat/completions', json.dumps(body),
                         {'Content-Type': 'application/json'})
            response = conn.getresponse()
            with self.transport_lock:
                self.connections.remove((conn, None))
                self.connections.add((conn, response))
            assert response.status == 200, (response.status, response.read(500))
            done = False
            for line in response:
                if not line.startswith(b'data:'):
                    continue
                value = line[5:].strip()
                if value == b'[DONE]':
                    done = True
                    continue
                obj = json.loads(value)
                assert not obj.get('error'), obj
                result['id'] = obj.get('id') or result['id']
                result['usage'] = obj.get('usage') or result['usage']
                result['timing'] = obj.get('x_hf2q_timing') or result['timing']
                for choice in obj.get('choices', []):
                    delta = choice.get('delta', {})
                    text = delta.get('content') or ''
                    reasoning = delta.get('reasoning_content') or ''
                    if (text or reasoning or delta.get('tool_calls')) and result['first_semantic_ns'] is None:
                        result['first_semantic_ns'] = time.monotonic_ns()
                        semantic.set()
                    result['text'] += text
                    result['reasoning'] += reasoning
                    result['finish'] = choice.get('finish_reason') or result['finish']
            assert done and result['id'] and result['usage'] and result['finish'], result
            details = result['usage'].get('prompt_tokens_details')
            assert details is not None and 'cached_tokens' in details, 'missing explicit cache evidence'
            assert details['cached_tokens'] == 0, 'initial request was not cold'
            return result
        finally:
            result['end_ns'] = time.monotonic_ns()
            with self.transport_lock:
                self.connections.discard((conn, None))
                self.connections.discard((conn, response))
            if response is not None:
                response.close()
            conn.close()


def validate_capture(runtime, result):
    base = runtime.raw / result['id']
    tokens = base.with_suffix('.tokens')
    size = tokens.stat().st_size
    assert size > 0 and size % 4 == 0
    count = 0
    with open(base.with_suffix('.scores'), 'rb') as f:
        end = os.fstat(f.fileno()).st_size
        while header := f.read(16):
            assert len(header) == 16
            position, width = struct.unpack('<QQ', header)
            assert position == count and width > 0
            f.seek(width * 4, 1)
            assert f.tell() <= end
            count += 1
        assert f.tell() == end
    assert count == size // 4 == result['usage']['completion_tokens']
    assert count <= result['max_tokens']
    with open(base.with_suffix('.state'), 'rb') as f:
        header = f.read(16)
        assert len(header) == 16
        cursor, slots = struct.unpack('<QQ', header)
        assert slots == 48, ('missing live visits', slots)
        end = os.fstat(f.fileno()).st_size
        for _ in range(slots):
            assert len(f.read(8)) == 8
            for _ in range(6):
                plane = f.read(8)
                assert len(plane) == 8
                n, = struct.unpack('<Q', plane)
                f.seek(n * 2, 1)
                assert f.tell() <= end
        assert f.tell() == end
    return dict(score_rows=count, live_visits=slots, target_cursor=cursor)


def run_arm(args, out, name, cohort, receipt):
    runtime = Runtime(args, out / name)
    requests = {}
    arm = dict(command=runtime.command, requests=requests, windows=[], capture_validation={})
    receipt['arms'][name] = arm
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    futures = []
    monitor_stop = threading.Event()
    fault = []

    def monitor():
        while not monitor_stop.wait(0.25):
            size = sum(p.stat().st_size for p in out.glob('*/raw/*') if p.is_file())
            if size > args.raw_limit_bytes:
                fault.append('raw storage bound exceeded')
                runtime.p.terminate()
                runtime.abort_readers()
                return
    monitor_thread = threading.Thread(target=monitor)
    monitor_thread.start()
    try:
        jobs = PEERS + [(CANDIDATE, args.max_tokens)] if cohort else [(CANDIDATE, args.max_tokens)]
        for i, (prompt, limit) in enumerate(jobs):
            label = 'candidate' if i == len(jobs) - 1 else f'peer-{i + 1}'
            semantic = threading.Event()
            future = pool.submit(runtime.request, prompt, limit, semantic, requests, label)
            futures.append(future)
            # Await the FIRST semantic delta, never role-only or delayed answer text.
            deadline = time.monotonic() + args.timeout
            while not semantic.wait(0.05):
                if future.done():
                    future.result()
                    raise AssertionError('request ended without a semantic delta')
                assert not fault, fault
                assert time.monotonic() < deadline, 'first semantic delta timeout'
            if cohort:
                assert all(not previous.done() for previous in futures[:-1]), 'a peer left before final arrival'
        for future in futures:
            future.result(timeout=args.timeout)
        assert not fault, fault
        with runtime.condition:
            arm['windows'] = list(runtime.lines)
        if cohort:
            four = next((i for i, row in enumerate(arm['windows']) if row[0] == 4 and row[1] == 4), None)
            assert four is not None, 'no actual four-writer PROOF_WINDOW'
            assert any(row[0] < 4 for row in arm['windows'][four + 1:]), 'no observed writer departure'
            arm['four_writer_witness'] = arm['windows'][four]
            arm['departure_witness'] = next(row for row in arm['windows'][four + 1:] if row[0] < 4)
            assert all(requests[key]['first_semantic_ns'] < requests['candidate']['end_ns']
                       for key in requests if key != 'candidate')
        else:
            assert arm['windows'] and all(row[0] == 1 and row[1] == 1 for row in arm['windows'])
        for label, result in requests.items():
            arm['capture_validation'][label] = validate_capture(runtime, result)
        arm['raw_bytes'] = sum(p.stat().st_size for p in runtime.raw.iterdir())
        assert sum(p.stat().st_size for p in out.glob('*/raw/*')) <= args.raw_limit_bytes
        log = (runtime.root / 'server.log').read_text()
        assert 'GLP: using ' in log and f'{REPO}/resolve/{REV}/{FILE}' in log, 'default Kintsugi admission not witnessed'
        assert not any(event[0] == 'PROOF_ORACLE' for event in runtime.events)
        arm['status'] = 'COMPLETE'
        return runtime, requests['candidate']
    finally:
        monitor_stop.set()
        monitor_thread.join()
        try:
            runtime.abort_readers()
        finally:
            try:
                runtime.stop()
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
        arm['windows'] = list(runtime.lines)
        durable(out / 'receipt.json', receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--build-receipt', required=True)
    parser.add_argument('--port', type=int, default=8099)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--raw-limit-bytes', type=int, default=12 * 1024**3)
    args = parser.parse_args()
    args.binary = str(Path(args.binary).resolve())
    # abspath deliberately preserves the model symlink and its sibling drafter.
    args.model = os.path.abspath(args.model)
    args.proof_mode = 'native'
    out = Path(args.out).absolute()
    out.mkdir(exist_ok=False, parents=True)
    receipt = dict(schema=1, cell='I5/#1387/cold-alone-vs-four-writers', status='FAIL', arms={},
                   settings=vars(args),
                   raw_bound=dict(requests=5, maximum_score_rows=3328,
                                  watchdog_bytes=args.raw_limit_bytes, watchdog_interval_seconds=0.25,
                                  note='Finite generation limits bound rows; storage watchdog can overshoot by one observation interval. Failed raw is retained.'),
                   limitations=['HTTP first-semantic arrivals are not an instruction-level barrier; actual cardinality is separately required in PROOF_WINDOW.'])
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        if not __debug__:
            raise RuntimeError('proof checks require Python without -O')
        assert 1 <= args.max_tokens <= 512
        assert args.raw_limit_bytes > 0 and args.timeout > 0
        source_root = Path(__file__).resolve().parent.parent
        git = lambda *cmd: subprocess.check_output(['git', '-C', str(source_root), *cmd])
        source = git('rev-parse', 'HEAD').decode().strip()
        diff_hash = hashlib.sha256(git('diff', 'HEAD', '--', 'src', 'Cargo.toml', 'Cargo.lock', 'crates', 'build.rs')).hexdigest()
        build = json.loads(Path(args.build_receipt).read_text())
        binary_hash = digest(args.binary)
        assert build['source_revision'] == source
        assert build['source_diff_sha256'] == diff_hash
        assert build['binary_sha256'] == binary_hash and build['build_command']
        cache = Path(os.environ.get('HF_HUB_CACHE') or
                     (str(Path(os.environ['HF_HOME']) / 'hub') if 'HF_HOME' in os.environ else
                      str(Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache'))) / 'huggingface' / 'hub')))
        glp = cache / ('models--' + REPO.replace('/', '--')) / 'snapshots' / REV / FILE
        assert glp.is_file(), f'missing cached bare-default artifact: {glp}'
        assert digest(glp) == GLP_HASH
        assert Path(args.model).is_file()
        drafter = Path(args.model).parent / 'dspark-ink.gguf'
        assert drafter.is_file(), f'missing sibling drafter: {drafter}'
        assert shutil.disk_usage(out).free > args.raw_limit_bytes, 'insufficient bounded raw storage headroom'
        bound_paths = [Path(args.binary), Path(args.model), drafter, glp]
        def fingerprint(path):
            stat = path.stat()
            return dict(device=stat.st_dev, inode=stat.st_ino, bytes=stat.st_size,
                        mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)
        fingerprints = {str(path): fingerprint(path) for path in bound_paths}
        receipt['bindings'] = dict(source_revision=source, source_diff_sha256=diff_hash, build=build,
            build_receipt_sha256=digest(args.build_receipt), artifact_fingerprints=fingerprints,
            binary_sha256=binary_hash, driver_sha256=digest(__file__), helper_sha256=digest(source_root / 'proof/inkling_exact_driver.py'),
            model=dict(path=args.model, sha256=digest(args.model), bytes=Path(args.model).stat().st_size),
            drafter=dict(path=str(drafter), sha256=digest(drafter)),
            glp=dict(path=str(glp), sha256=GLP_HASH, revision=REV),
            environment=dict(HF2Q_UNSAFE_EXPERIMENTS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', INK_PROOF_ORACLE='native mode file; injection disabled, capture enabled'))
        durable(out / 'receipt.json', receipt)
        alone, a = run_arm(args, out, 'alone', False, receipt)
        cohort, b = run_arm(args, out, 'cohort', True, receipt)
        assert all(fingerprint(path) == fingerprints[str(path)] for path in bound_paths), 'bound artifact changed during run'
        receipt['comparisons'] = [exact(alone.raw / f'{a["id"]}.{kind}', cohort.raw / f'{b["id"]}.{kind}', kind)
                                  for kind in ('scores', 'tokens', 'state')]
        durable(out / 'receipt.json', receipt)
        assert all(row['bytes'] > 0 and row['first_mismatch'] is None for row in receipt['comparisons']), 'full raw bitwise comparison failed'
        assert (a['text'], a['reasoning'], a['finish']) == (b['text'], b['reasoning'], b['finish'])
        assert a['usage']['prompt_tokens'] == b['usage']['prompt_tokens']
        receipt['status'] = 'PASS'
        receipt['raw_cleanup'] = 'authorized only after all full comparisons and cardinality checks passed'
        durable(out / 'receipt.json', receipt)
        for runtime in (alone, cohort):
            for path in runtime.raw.iterdir():
                path.unlink()
        receipt['raw_cleanup'] = 'complete; hashes/counts, prompts, usage, arrival/timing and server logs retained'
    except BaseException as error:
        receipt['status'] = 'FAIL'
        receipt['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        durable(out / 'receipt.json', receipt)


if __name__ == '__main__':
    main()

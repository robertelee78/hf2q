#!/usr/bin/env python3
"""ADR-070 I1/I2 mechanical canaries, not a quality gate.

python3 scripts/adr070_glp.py --mode fixtures --out "$WORK/vectors"
HF2Q_UNSAFE_EXPERIMENTS=1 python3 scripts/adr070_glp.py --binary "$HF2Q" \
    --model "$C2" --source "$H" --out "$WORK/replay"

Add --calibrated /path/to/register.glp.gguf to the second invocation to
replay a real calibrate export and its neighboring .report.json instead.

Use an empty output directory. fixtures.json names immutable GGUFs; events.jsonl
records commands, replacements, signals and verdicts. Each activation's wire
JSONL can also be sent to adr070_protocol.py --requests on a matching control.
The full run owns its listeners, key and archive; no running server is reused.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import uuid

from adr070_protocol import ACTIVATE, CHAT, MODEL, RUNTIME, check, user
from adr070_recovery import signature, traces
from adr070_schedule import Service, schedule_rows


ROOT = Path(__file__).resolve().parents[1]
WIDTH = 2304
WRITER = 'ffn_out_pre_residual'
RESIDUAL = 'residual_stream_post_layer'
REFUSALS = {'bad-pass': 'GLP visit/pass plan mismatch',
            'wrong-revision': 'GLP base checkpoint mismatch',
            'bad-direction': 'undeclared GLP direction coordinate 48'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def string(value):
    data = value.encode()
    return struct.pack('<Q', len(data)) + data


def gguf(meta, tensors, payload):
    # GGUF v3: rank-one F32 tensors, width * 4 already aligned to 32.
    header = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), len(meta)))
    for key, value in meta.items():
        header += string(key)
        if isinstance(value, str):
            header += struct.pack('<I', 8) + string(value)
        elif isinstance(value, float):
            header += struct.pack('<If', 6, value)
        else:
            header += struct.pack('<II', 4, value)
    for i, tensor in enumerate(tensors):
        header += string(tensor) + struct.pack('<IQIQ', 1, WIDTH, 0, i * WIDTH * 4)
    return header + bytes(-len(header) % 32) + payload


def identity(data, target, alpha):
    # F1s hashes the served checkpoint, not an ancestor or the vector's path.
    h = hashlib.sha256(b'hf2q.glp.envelope\0' + struct.pack('<I', 1))
    for field in ('inkling2_loop', target['repo'], target['revision']):
        h.update(string(field))
    h.update(b'\xff' * 16)  # absent display name and organization
    h.update(struct.pack('<IIIf', 24, WIDTH, 1, alpha))
    h.update(data)
    return h.hexdigest()


def fixtures(out):
    gates = json.loads((ROOT / 'scripts/fixtures/adr070-gates.json').read_bytes())

    def locked(name):
        data = (ROOT / name).read_bytes()
        expected = gates['inputs_sha256'][name]
        check(sha(data) == expected, f'lock mismatch: {name}')
        return json.loads(data), expected

    hub, source = locked('docs/research/adr070-hub-lock.json')
    oracle, reference = locked('scripts/fixtures/adr070-oracle.json')
    target = hub['target']
    check(target['repo'] == MODEL and MODEL + '@' + target['revision'] == gates['control']['target'], target['repo'])
    visits, counts = [], [0] * 24
    for physical, cycle, _slot in oracle['visits']:
        prior = counts[physical]
        check(cycle == (prior + 1 if 6 <= physical < 18 else 0), (physical, cycle))
        visits.append({'physical': physical, 'pass': prior})
        counts[physical] += 1
    check(counts == [1]*6 + [3]*12 + [1]*6 and oracle['visits'][18] == [6, 2, 24], counts)
    coordinates = dict(version=1, architecture='inkling2_loop', streams=1, layout='dense',
                       source_sha256=source, oracle_sha256=reference, visits=visits)
    # Same finite, non-unit direction for both additive policies. Changing only
    # the coordinate declaration must change the binding and recovery domain.
    bits = hashlib.shake_256(b'ADR-070 I1 mechanical probe').digest(WIDTH)
    raw = struct.pack(f'<{WIDTH}f', *(1. if b & 1 else -1. for b in bits))
    files = {}

    def emit(name, keys=(18,), index='visit', hook=WRITER, mode='add'):
        coords = dict(coordinates, index=index)
        revision = target['revision']
        if name == 'bad-pass':
            coords['visits'] = visits.copy()
            coords['visits'][18] = {'physical': 6, 'pass': 2}  # copied the B2 cycle verbatim
        if name == 'wrong-revision':
            revision = '0' * 40
        tensors = [f'direction.{index}.{key}' for key in keys]
        if name == 'distinct':
            # Unlike the sharing pair, every visit gets a different non-unit
            # direction. Numeric order is the F1s digest order.
            payload = b''.join(struct.pack(f'<{WIDTH}f', *((b - 127) / 113 for b in
                hashlib.shake_256(f'visit-{key}'.encode()).digest(WIDTH))) for key in keys)
        else:
            payload = raw * len(keys)
        content = sha(payload)
        meta = {'glp.spec_version': 1, 'glp.rank': 1, 'glp.mode': mode, 'glp.hook_point': hook,
                'glp.derived_at': hook, 'glp.alpha_default': 1., 'glp.content_sha256': content,
                'general.base_model.count': 1, 'general.base_model.0.repo_url': target['repo'],
                'general.base_model.0.version': revision,
                'hf2q.glp.envelope': json.dumps(coords, separators=(',', ':'))}
        data = gguf(meta, tensors, payload)
        path = out / (name + '.gguf')
        path.write_bytes(data)
        record = dict(path=str(path), sha256=sha(data), content_sha256=content, revision=revision,
                      tensors=tensors, hook=hook, mode=mode, index=index, alpha=1.)
        if name in REFUSALS:
            record['error'] = REFUSALS[name]
        else:
            record.update(identity=identity(data, target, 1.), zero_identity=identity(data, target, 0.))
        files[name] = record

    emit('writer')
    emit('writer-project', mode='project')
    emit('residual', hook=RESIDUAL, mode='project')
    emit('physical', (6,), index='physical')
    emit('expanded', tuple(i for i, v in enumerate(visits) if v['physical'] == 6))
    emit('restart', (5,), hook=RESIDUAL)
    emit('message', (17,), hook=RESIDUAL)
    emit('distinct', (5, 17, 21, 43, 47))
    emit('bad-pass')
    emit('wrong-revision')
    emit('bad-direction', (48,))
    manifest = dict(model=MODEL, revision=target['revision'], coordinates=coordinates, files=files)
    (out / 'fixtures.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return target, files


def inputs(args, target):
    assets = {}
    for name in ('tokenizer.json', 'tokenizer_config.json', 'tiktoken/tokenizer.model'):
        path, lock = args.source / name, target['files'][name]
        check(path.stat().st_size == lock['size'] and digest(path) == lock['sha256'], name)
        assets[name] = lock['sha256']
    check(args.model.stat().st_size <= 32 << 20, '--model must be the C2 descriptor, not a GGUF')
    data = args.model.read_bytes()
    descriptor = sha(data)
    model = json.loads(data)
    generation = model['generation']
    check(str(uuid.UUID(generation)) == generation, generation)
    if model['kind'] == 'hf2q.split-gguf.publication':
        key = sha(b'hf2q\0split-gguf-publication\0v1\0' + string(args.model.name))
        member = model['manifest']
        check(member['name'] == 'manifest.hf2q.json', member)
        path = args.model.parent / '.hf2q-split-generations' / key / generation / member['name']
        check(path.stat().st_size == member['bytes'] <= 32 << 20, path)
        data = path.read_bytes()
        check(sha(data) == member['sha256'], path)
        model = json.loads(data)
    check(model['kind'] == 'hf2q.split-gguf.manifest' and model['generation'] == generation and
          model['profile'] == 'inkling2-source-preserved' and model['text']['architecture'] == 'inkling2_loop', args.model)
    # VerifiedSet authenticates the large member payloads on each activation.
    return dict(binary_sha256=digest(args.binary), descriptor_sha256=descriptor, manifest_sha256=sha(data),
                artifact=model['text']['identity_sha256'], tokenizer_sha256=assets,
                revision=target['revision'], model=MODEL)


class Control:
    def __init__(self, args, private, files, record):
        self.args, self.files, self.record = args, files, record
        self.active = private / 'active.gguf'
        self.archive = private / 'archive'
        self.archive.mkdir(mode=0o700)
        self.key = private / 'key'
        self.key.write_bytes(os.urandom(32))
        self.activations = set()
        self.session = uuid.uuid4().hex

    def replace(self, name):
        info = self.files[name]
        data = Path(info['path']).read_bytes()
        check(sha(data) == info['sha256'], name)
        pending = self.active.with_suffix('.pending')
        pending.write_bytes(data)
        pending.replace(self.active)
        self.record('replace', fixture=name, sha256=info['sha256'], path=str(self.active))

    @contextmanager
    def server(self, label, vector=None, zero=False, deferred=False):
        args = self.args
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]
        self.trace = args.out / f'{label}.ids.jsonl'
        self.schedule = args.out / f'{label}.schedule.jsonl'
        self.log = args.out / f'{label}.log'
        cmd = [args.binary, 'inkling-control', '--model', args.model, '--source', args.source,
               '--port', self.port, '--slots', 2, '--context', 1024, '--trace', self.trace,
               '--schedule', self.schedule, '--archive', self.archive, '--archive-key-file', self.key,
               '--archive-bytes', 1 << 30]
        if vector:
            self.replace(vector)
            cmd.extend(['--glp', self.active])
        if zero:
            cmd.extend(['--glp-alpha', '0'])
        if deferred:
            cmd.append('--defer-load')
        cmd = list(map(str, cmd))
        self.record('launch', label=label, argv=cmd, log=str(self.log), HF2Q_UNSAFE_EXPERIMENTS='1')
        with self.log.open('xb') as log:
            proc = self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                yield
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                self.record('exit', label=label, pid=proc.pid, status=proc.returncode)
        if not self.rejected:
            check(proc.returncode == 0, self.log)

    def load(self, label, *, hup=False, reject=None):
        # The listener binds before the worker loads. Wait for this PID's new
        # listening record rather than polling HTTP through a retired router.
        self.rejected = False
        with self.log.open('rb') as f:
            if hup:
                f.seek(0, 2)
                self.record('sighup', label=label, pid=self.proc.pid)
                self.proc.send_signal(signal.SIGHUP)
            start = f.tell()
            deadline = time.monotonic() + self.args.timeout
            partial = b''
            while time.monotonic() < deadline:
                partial += f.readline()
                if partial.endswith(b'\n'):
                    line, partial = partial, b''
                    if line.startswith(b'{'):
                        row = json.loads(line)
                        if row.get('stage') == 'listening':
                            check(not reject and row['pid'] == self.proc.pid and row['port'] == self.port, row)
                            self.record('listening', label=label, server=row)
                            return
                elif self.proc.poll() is not None:
                    f.seek(start)
                    diagnostic = f.read().decode(errors='replace')
                    check(reject and self.proc.returncode > 0 and self.files[reject]['error'] in diagnostic
                          and '"stage":"listening"' not in diagnostic, (label, self.log, diagnostic[-1500:]))
                    self.record('refused', label=label, error=self.files[reject]['error'], status=self.proc.returncode)
                    self.rejected = True
                    return
                else:
                    time.sleep(.05)
        raise TimeoutError(f'{label}: {self.log}')

    @contextmanager
    def activation(self, label, expected, vector=None, *, zero=False, hup=False, deferred=False):
        self.load(label, hup=hup)
        client = Service(argparse.Namespace(port=self.port, timeout=self.args.timeout, mode='glp'))
        path = self.args.out / f'{label}.wire.jsonl'
        with path.open('x') as wire, redirect_stdout(wire):
            if deferred:
                late_load(self, client, expected, vector)
            cfg = client.exchange(RUNTIME)
            client.activation = cfg['activation']
            check(client.activation and client.activation not in self.activations, cfg)
            self.activations.add(client.activation)
            check(cfg['ready'] and not cfg['qualified'] and not cfg['source_numeric'] and cfg['slots'] == 2
                  and cfg['capabilities']['kv_persist'] and cfg['capabilities']['model_activation'] == deferred
                  and cfg['scheduler'] == 'cooperative-control' and cfg['context_length'] == 1024, cfg)
            for key in ('binary_sha256', 'artifact', 'revision', 'model', 'arithmetic', 'sampling_defaults'):
                check(cfg[key] == expected.setdefault(key, cfg[key]), (key, cfg[key]))
            glp = cfg['glp']
            if vector:
                info = self.files[vector]
                check(glp and all(glp[k] == info[k] for k in ('hook', 'mode', 'index')) and
                      glp['alpha'] == (0 if zero else info['alpha']) and
                      glp['identity'] == info['zero_identity' if zero else 'identity'], (glp, info))
            else:
                check(glp is None, glp)
            self.record('activation', label=label, activation=client.activation, glp=glp, wire=str(path))
            yield client
            client.verify_trace(self.trace)
            client.log('complete', qualified=False)


SHORT = [user('Return the word OK.')]
SCHEMA = {'type': 'json_schema', 'json_schema': {'name': 'receipt', 'schema': {
    'type': 'object', 'properties': {'x': {'const': 1}}, 'required': ['x'], 'additionalProperties': False}}}


def send(api, label, session, *, stream=False, schema=False):
    messages = [user(' red' * 288 + '\nReturn {"x":1}.')] if schema else SHORT
    rules = dict(response_format=SCHEMA) if schema else dict(grammar='root ::= "OK"')
    api.client.label = label
    answer, finish, _, settings = api.ask(messages, stream=stream, session=session, temperature=0,
        reasoning_effort='none', max_tokens=32 if schema else 12, **rules)
    check(settings['temperature'] == settings['effort'] == settings['budget'] == 0, settings)
    check(finish == 'stop' and not answer.get('reasoning_content'), answer)
    if schema:
        check(json.loads(answer['content']) == {'x': 1}, answer)
    else:
        check(answer['content'] == 'OK', answer)  # grammar, not model preference
    return api.ids[label], settings


def observed(control, result, cache='cold'):
    key, settings = result
    rows = traces(control.trace)[key]
    prompt, output = rows
    receipt = prompt['recovery']
    check(receipt == output['recovery'] and receipt['decoder'] == 'serial-target' and
          receipt['prompt'] == len(prompt['ids']) and receipt['cached'] == prompt['cached'], receipt)
    n = prompt['cached']
    if cache == 'cold':
        check(n == 0 and receipt['source'] == 'cold', receipt)
    else:
        check(n == len(prompt['ids']) - 1 and n > 0 and receipt['source'] != 'cold', receipt)
        if cache == 'disk':
            check(receipt['source'] == 'disk', receipt)
    header = output['headers'][0]
    check(header['offset'] == 1 and set(dict(header['allowed'])) == {200004, 200008}, header)
    control.record('observation', id=key, recovery=receipt, first_header=header, settings=settings)
    return signature(rows), settings, output['headers']


def mixed(control, api, reference):
    # Start the returning session only after the other session really owns a
    # prefill tile. Require native decode and prefill work in the same round.
    with control.schedule.open() as events, ThreadPoolExecutor(2) as pool:
        events.seek(0, 2)
        cold = pool.submit(send, api, 'long', uuid.uuid4().hex, stream=True, schema=True)
        rows = schedule_rows(events)
        first = next(r for r in rows if r['phase'] == 'prefill' and r['pending'] and r['stages'])
        warm = pool.submit(send, api, 'short', control.session)
        a, b = cold.result(), warm.result()
        check(first['id'] == a[0], first)
        finished, prefill, decode = set(), set(), set()
        for r in schedule_rows(events):
            check(not r['cancelled'], r)
            if r['stages']:
                if r['id'] == a[0] and r['phase'] == 'prefill':
                    prefill.add(r['round'])
                if r['id'] == b[0] and r['phase'] == 'decode':
                    check(r['slot'] != first['slot'], r)
                    decode.add(r['round'])
            if r['finished']:
                finished.add(r['id'])
                if finished == {a[0], b[0]}:
                    break
    check(prefill & decode, 'no actual mixed prefill/decode round')
    observed(control, a)
    check(observed(control, b, 'warm') == reference, 'warm mixed native drift')
    control.record('mixed', cold=a[0], warm=b[0], rounds=sorted(prefill & decode))


def late_load(control, client, expected, vector):
    """A probe must never cause placement or pin the current operator file."""
    cfg = client.exchange(RUNTIME)
    check(cfg['capabilities']['model_activation'] and not cfg['ready'] and
          cfg['activation'] is None and cfg['glp'] is None and cfg['artifact'] == expected['artifact'], cfg)
    revision = cfg['pool_revision']
    check(not client.exchange('/health')['ready'], cfg)
    client.exchange('/readyz', expected=503)
    client.exchange(CHAT, json.dumps(dict(model=MODEL, messages=SHORT)).encode(), expected=503)

    def select(status=200, **params):
        body = dict(model=MODEL, candidate_id=expected['artifact'])
        body.update(params)
        return client.exchange(ACTIVATE, json.dumps(body).encode(), expected=status)

    select(404, model='not-the-pinned-model')
    select(400, action='switch')
    select(400, candidate_id='0' * 64)
    select(400, expected_revision=revision + 1)
    probe = select(action='probe', expected_revision=revision)
    check(not probe['candidate']['loaded'] and probe['pool']['revision'] == revision, probe)
    control.replace(vector)
    if vector in REFUSALS:
        select(503)
        check(not client.exchange('/health')['ready'] and not client.exchange(RUNTIME)['ready'], cfg)
        control.replace('writer')
        select(503)  # a retired generation cannot be revived by replacement
        control.rejected = True
        return
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(select, expected_revision=revision)
        second = pool.submit(select)
        a, b = first.result(), second.result()
    check(a == b and a['candidate']['loaded'] and a['pool']['revision'] == revision + 1, (a, b))
    select(400, expected_revision=revision)
    check(client.exchange('/readyz')['ready'], a)
    control.record('late_load', candidate=a['candidate']['candidate_id'], revision=revision + 1, vector=vector)


def deferred(control, expected):
    control.session = uuid.uuid4().hex
    # First leave without loading anything: no activation waiter may keep TERM open.
    with control.server('dormant', 'bad-pass', deferred=True):
        control.load('dormant')
    with control.server('deferred', 'bad-pass', deferred=True):
        for i, name in enumerate(('writer', 'residual')):
            with control.activation('late-' + name, expected, name, hup=bool(i), deferred=True) as api:
                current = observed(control, send(api, name, control.session))
                if i:
                    check(current[2][0] != previous[2][0], 'late replacement did not affect native scores')
                previous = current
        control.load('failed-late', hup=True)
        api = Service(argparse.Namespace(port=control.port, timeout=control.args.timeout, mode='glp'))
        with (control.args.out / 'failed-late.wire.jsonl').open('x') as wire, redirect_stdout(wire):
            late_load(control, api, expected, 'bad-pass')
    check(control.proc.returncode > 0 and REFUSALS['bad-pass'] in control.log.read_text(), control.log)
    control.record('refused', label='failed-late', error=REFUSALS['bad-pass'], status=control.proc.returncode)


def exercise(control, expected):
    if control.args.mode == 'late':
        return deferred(control, expected)
    for name in REFUSALS:
        with control.server(name, name, zero=True):
            control.load(name, reject=name)
    if control.args.mode == 'negative':
        return
    with control.server('unbound'):
        with control.activation('unbound', expected) as api:
            baseline = observed(control, send(api, 'plain', control.session))
    with control.server('zero', 'writer', zero=True):
        with control.activation('zero', expected, 'writer', zero=True) as api:
            check(observed(control, send(api, 'zero', control.session)) == baseline, 'zero-dose drift')
    with control.server('live', 'writer'):
        previous = baseline
        for name in ('writer', 'physical', 'residual'):
            if name == 'residual':
                control.replace(name)
            with control.activation(name, expected, name, hup=name != 'writer') as api:
                current = observed(control, send(api, name, control.session))
                check(current[0][0] == baseline[0][0] and current[1] == baseline[1], 'unmatched native probe')
                # Only channel masking is applied at this first header. Its two
                # surviving scores are not grammar-selected answer text.
                check(current[2][0] != baseline[2][0] and current[2][0] != previous[2][0],
                      f'{name}: no native first-header movement')
                previous = current
                if name == 'residual':
                    mixed(control, api, current)
            if name == 'writer':
                with control.activation('identical', expected, name, hup=True) as api:
                    replay = observed(control, send(api, 'disk', control.session, stream=True), 'disk')
                    check(replay == current, 'identical reload drift')
                    control.replace('physical')
                    other = observed(control, send(api, 'other', uuid.uuid4().hex))
                    check(other == current, 'cross-session or pre-HUP activation drift')
        control.replace('bad-pass')
        control.load('invalid-reload', hup=True, reject='bad-pass')
    deferred(control, expected)


def audit_export(control, expected, target):
    """Bind and independently audit one real I2 export before server launch."""
    from adr070_bundle.formats import gguf as inspect, load
    from math import fsum, isclose

    path = control.args.calibrated.absolute()
    report = path.with_suffix('.report.json') if path.suffix == '.gguf' else Path(str(path) + '.report.json')
    check(path.stat().st_size <= 1 << 20 and report.stat().st_size <= 2 << 20, 'unexpected export size')
    ledger = load(report.read_bytes())
    check(ledger['schema'] == 'hf2q.inkling.calibrate.v1' and ledger['qualified'] is False and
          ledger['speculation'] == 'off' and ledger['canary']['passed'] is True and
          ledger['canary']['zero_bitwise_equal'] is True and ledger['canary']['zero_max_abs_diff'] == 0 and
          ledger['canary']['live_max_abs_diff'] > .001 and ledger['canary']['empty_thought']['live_max_abs_diff'] > .001 and
          len(set(ledger['canary']['origins'])) == 3 and ledger['checkpoint'] == dict(repository=target['repo'],
              revision=target['revision'], text_identity=expected['artifact']), 'wrong calibration provenance')
    data = path.read_bytes()
    tensors = {}
    with path.open('rb') as f:
        meta = inspect(f, path.name, tensors)
        logical = ledger['logical']
        name = f'direction.visit.{logical}'
        check(list(tensors) == [(path.name, name)], 'wrong sparse direction')
        t = tensors[path.name, name]
        check(t.shape == (WIDTH,) and t.dtype == 'F32', name)
        payload = t.read(0, t.nbytes)
    check(sha(data) == ledger['artifact_sha256'] and sha(payload) == meta['glp.content_sha256'] == ledger['content_sha256']
          and isclose(fsum(x*x for x, in struct.iter_unpack('<f', payload)), 1., abs_tol=1e-6), 'wrong direction bytes')
    lock = load((control.args.out / 'fixtures.json').read_bytes())['coordinates']
    coords = load(meta['hf2q.glp.envelope'])
    check(coords == ledger['envelope'] == dict(lock, index='visit') and 0 <= logical < len(coords['visits']) and
          coords['visits'][logical] == {'physical': ledger['physical'], 'pass': ledger['pass']}, 'wrong visit coordinate')
    alpha, hook = meta['glp.alpha_default'], meta['glp.hook_point']
    check(meta['general.base_model.0.repo_url'] == 'https://huggingface.co/' + target['repo'] and
          meta['general.base_model.0.version'] == target['revision'] and meta['glp.mode'] == ledger['mode'] == 'add' and
          hook == meta['glp.derived_at'] == ledger['derived_at'] == ledger['hook_point'] and hook in (WRITER, RESIDUAL)
          and alpha > 0 and struct.pack('<f', ledger['alpha']) == struct.pack('<f', alpha), 'wrong site, model or dose')
    info = dict(path=str(path), sha256=sha(data), identity=identity(data, target, alpha),
                zero_identity=identity(data, target, 0.), hook=hook, mode='add', index='visit', alpha=alpha)
    control.files['candidate'] = info
    control.record('calibrated', report=str(report), report_sha256=digest(report), binding=info, tensor=name,
                   content_sha256=sha(payload), logical=logical, **coords['visits'][logical])
    return ledger


def calibrated(control, expected, target):
    ledger = audit_export(control, expected, target)
    coords = ledger['envelope']
    data = control.args.calibrated.read_bytes()
    check(sha(data) == ledger['artifact_sha256'], 'changed calibration file')
    # Alter declarations on the real export without changing its raw direction.
    for key, original, error in [('ancestor', target['revision'], 'GLP base checkpoint mismatch'),
                                 ('source', coords['source_sha256'], 'GLP checkpoint or source/oracle lock mismatch')]:
        check(data.count(original.encode()) == 1, key)
        changed = data.replace(original.encode(), b'0' * len(original))
        bad = control.args.out / f'invalid-{key}.gguf'
        bad.write_bytes(changed)
        control.files[key] = dict(path=str(bad), sha256=sha(changed), error=error)
        with control.server(key, key, zero=True):
            control.load(key, reject=key)

    def turn(api, label, *, disk=False):
        api.client.label = label
        start = time.monotonic_ns()
        answer, finish, usage, settings = api.ask([user(ledger['canary']['prompt'])], stream=True,
            session=control.session, reasoning_effort='none', temperature=0, max_tokens=96)
        elapsed = time.monotonic_ns() - start
        key = api.ids[label]
        rows = traces(control.trace)[key]
        prompt, output = rows
        recovery = prompt['recovery']
        check(recovery == output['recovery'] and recovery['decoder'] == 'serial-target' and
              recovery['source'] == ('disk' if disk else 'cold') and
              prompt['cached'] == (len(prompt['ids']) - 1 if disk else 0), recovery)
        canary = ledger['canary']
        check(prompt['ids'] + [200001, 200004] == canary['ids'], 'capture/header mismatch')
        empty = canary['empty_thought']
        check(empty['after_assistant'] == [200008, 200010, 200001, 200004], 'invalid empty thought')
        framed = output['ids'][:2] == [200001, 200008]
        header = [200001] + (empty['after_assistant'] if framed else [200004])
        arm = 'live' if label in ('live', 'restored') else 'base'
        ordinary = (empty if framed else canary)['first_ordinary'][arm]
        check(output['ids'][:len(header)+1] == header + [ordinary['id']], 'first lexical token differs from the forced canary')
        check(settings['temperature'] == settings['effort'] == settings['budget'] == 0 and
              finish == 'stop' and answer.get('content') and not answer.get('reasoning_content'), answer)
        control.record('canary', label=label, id=key, recovery=recovery, text=answer['content'], usage=usage,
                       elapsed_ns=elapsed, semantic_ns=api.events[label][0], headers=output['headers'])
        return signature(rows), output['headers'], answer, settings

    for label, vector, zero in [('base', None, False), ('zero', 'candidate', True), ('live', 'candidate', False)]:
        with control.server(label, vector, zero=zero):
            with control.activation(label, expected, vector, zero=zero) as api:
                result = turn(api, label)
                if label == 'base':
                    baseline = result
                elif zero:
                    check(result == baseline, 'calibrated zero-dose drift')
            if label == 'live':
                with control.activation('restored', expected, vector, hup=True) as api:
                    check(turn(api, 'restored', disk=True) == result, 'calibrated disk replay drift')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=('fixtures', 'negative', 'late', 'run'), default='run')
    parser.add_argument('--calibrated', type=Path, help='I2: audit and exercise a calibrate export instead of I1 fixtures')
    for name in ('binary', 'model', 'source'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=600, help='seconds per activation or request')
    args = parser.parse_args()
    if args.calibrated and args.mode != 'run':
        parser.error('--calibrated requires run mode')
    if args.mode != 'fixtures':
        if not (args.binary and args.model and args.source and args.timeout > 0):
            parser.error('supply --binary, --model, --source and a positive timeout')
        if os.environ.get('HF2Q_UNSAFE_EXPERIMENTS') != '1':
            parser.error('explicit HF2Q_UNSAFE_EXPERIMENTS=1 is required')
        args.binary, args.model, args.source = (p.resolve(strict=True) for p in (args.binary, args.model, args.source))
    os.umask(0o077)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    check(not any(args.out.iterdir()), 'use a fresh output directory')
    target, files = fixtures(args.out)
    print(args.out / 'fixtures.json', flush=True)
    if args.mode == 'fixtures':
        return
    with (args.out / 'events.jsonl').open('x') as events:
        def record(stage, **fields):
            print(json.dumps(dict(stage=stage, utc_ns=time.time_ns(), **fields), allow_nan=False), file=events, flush=True)

        try:
            expected = inputs(args, target)
            record('start', argv=sys.argv, inputs=expected, fixtures_sha256=digest(args.out / 'fixtures.json'),
                   scripts={name: digest(ROOT / 'scripts' / name) for name in
                            ('adr070_glp.py', 'adr070_protocol.py', 'adr070_recovery.py', 'adr070_schedule.py')})
            with tempfile.TemporaryDirectory(prefix='adr070-glp-') as private:
                control = Control(args, Path(private).resolve(), files, record)
                if args.calibrated:
                    calibrated(control, expected, target)
                else:
                    exercise(control, expected)
        except Exception as error:
            record('failure', error=repr(error))
            raise
        record('complete', mode=args.mode, qualified=False)
    print(args.out / 'events.jsonl')


if __name__ == '__main__':
    main()

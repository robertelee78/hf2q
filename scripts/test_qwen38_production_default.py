#!/usr/bin/env python3
"""Behavioral replay of retained canonical48724794693 raw runtime observations.

The original ABBA release remains FAILED. The off/auto logs and responses, with
home paths redacted to /models, only ground noncomparative accounting/parsing.
Synthetic offline envelope identities are not new hardware qualification.
"""
import copy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import verify_qwen38_production_default as v

FIXTURES = Path(__file__).parent / 'fixtures' / 'qwen38-production-default'
EXPECTED = ['a' * 40, 'b' * 64, 'c' * 64, 'd' * 64]
# The closed inventory is intentionally an independent consumer expectation.
INVENTORY = {'server.log', 'server.pid', 'phase.log', 'models.json', 'ready-before.json',
             'ready-after.json', 'inventory.json', 'native.json', 'dependency.json', 'identity.json',
             'environment.json', 'short-prompt.txt', 'short-request.json', 'short-response.json',
             'short-semantic.json', 'short-curl.metrics', 'prompt.txt', 'request.json',
             'response.json', 'semantic.json', 'curl.metrics'}


def write(root, name, value):
    (root / name).write_bytes(v.canonical(value))


def seal(root, summary=None):
    if summary is None:
        summary = v.replay(root, EXPECTED)
    raw = v.canonical(summary)
    (root / 'summary.json').write_bytes(raw)
    (root / 'summary.json.sha256').write_text(v.sha(raw) + '  summary.json\n')
    return summary


def boundaries(root):
    raw = (root / 'server.log').read_bytes()
    lines = raw.splitlines(keepends=True)
    positions = [0]
    for line in lines:
        positions.append(positions[-1] + len(line))
    starts = [positions[i] for i, line in enumerate(lines) if b'chat completion request received' in line]
    ends = [positions[i + 1] for i, line in enumerate(lines) if b'chat completion response ready' in line]
    # Duplicate/missing-record tests preserve the two API intervals themselves.
    offsets = [0, starts[0], starts[0], ends[0], starts[1], ends[1], len(raw)]
    short_wall = float((root / 'short-curl.metrics').read_text().split('total_seconds=')[1])
    long_wall = float((root / 'curl.metrics').read_text().split('total_seconds=')[1])
    timestamps = [1000, 1002, 1003, 1003 + short_wall, 1004 + short_wall,
                  1004 + short_wall + long_wall, 1005 + short_wall + long_wall]
    (root / 'phase.log').write_text(''.join(f'{t:.6f}\t{event}\t{offset}\n'
        for t, event, offset in zip(timestamps, v.EVENTS, offsets)))


def benchmark(root, arm='2-auto'):
    root.mkdir(parents=True)
    for name in ('server.log', 'short-response.json', 'response.json', 'short-curl.metrics', 'curl.metrics'):
        shutil.copyfile(FIXTURES / (arm + '-' + name), root / name)
    log = (root / 'server.log').read_text()
    model_id = v.obj(root, 'response.json')['model']
    model_path = re.search(r'model_path=([^\n]+)', log)[1]
    pid = int(re.search(r'process_pid=([0-9]+)', log)[1])
    native = dict(name='mlx-native', version='0.27.2', requirement='=0.27.2',
                  source='registry+https://github.com/rust-lang/crates.io-index', checksum='e' * 64)
    probe = dict(path='/offline/never-open/probe', sha256='f' * 64,
                 source='/offline/never-open/probe.swift', source_sha256='1' * 64,
                 compiler='/usr/bin/swiftc', compiler_sha256='2' * 64, compiler_version='fixture compiler')
    identity = dict(source_sha=EXPECTED[0], crate_sha256=EXPECTED[1],
        binary=dict(path='/offline/never-open/hf2q', sha256=EXPECTED[2], file_identity='1:2'),
        model=dict(path=model_path, id=model_id, sha256=EXPECTED[3], file_identity='1:3', bytes=16810714944),
        hardware=dict(model='fixture Mac', chip=re.search(r'backend_chip=(.+?) backend=', log)[1], arch='arm64', memory_bytes=1 << 39,
                      os_version='fixture OS'), native=native, thermal_probe=probe)
    write(root, 'identity.json', identity)
    write(root, 'native.json', native)
    write(root, 'dependency.json', dict(status='pass', dependency=native, package=dict(crate_sha256=EXPECTED[1])))
    write(root, 'inventory.json', dict(schema_version=1, thermal_probe=probe,
          release_binary={k: identity['binary'][k] for k in ('path', 'sha256')}))
    write(root, 'environment.json', dict(MAX_SLOTS=1, QWEN38_VISION='off', THINKING_TOKEN_BUDGET=0,
                                       REP_PENALTY=1.0, route_overrides={}))
    write(root, 'models.json', dict(object='list', data=[dict(id=model_id, loaded=True,
          backend='mlx-native', arch='qwen35', quant_type='Q4_K_M')]))
    (root / 'server.pid').write_text(str(pid) + '\n')
    for name in ('ready-before.json', 'ready-after.json'):
        write(root, name, dict(ready=True, detail='ready'))
    for short in (True, False):
        prefix = 'short-' if short else ''
        (root / (prefix + 'prompt.txt')).write_text(v.prompt(short))
        (root / (prefix + 'request.json')).write_bytes(v.request_bytes(model_id, short))
        response = v.obj(root, prefix + 'response.json')
        write(root, prefix + 'semantic.json', {k: response[k] for k in ('model', 'choices', 'usage')})
    boundaries(root)
    return seal(root)


def release(root, summary):
    thermal_dir = root / 'thermal'
    thermal_dir.mkdir(exist_ok=True)
    end = math_ceil(v.phase_rows(root / 'benchmark')['end']) + 1
    stamps = list(range(999, end, 2)) + [end]
    raw = ''.join(f'{stamp}\t{"fair" if i == 1 else "nominal"}\t{v.KIND}-'
                  f'{"start" if i == 0 else "end" if i == len(stamps)-1 else "measure"}\n'
                  for i, stamp in enumerate(stamps)).encode()
    (thermal_dir / 'measurement.log').write_bytes(raw)
    thermal = dict(status='pass', phase=v.KIND, thermal_status='fair_or_better',
        required_start_state='nominal_or_fair', maximum_measurement_state='fair', runtime_preflight='pass',
        measurement_scope='production-default-benchmark', settle_seconds=0, settle_duration_seconds=0,
        settle_samples=0, measurement_samples=len(stamps), measurement_duration_seconds=stamps[-1]-stamps[0],
        sample_interval_seconds=2, maximum_sample_gap_seconds=5, settle_sample_interval_seconds=5,
        maximum_settle_sample_gap_seconds=8, non_nominal_measurement_samples=1, fair_measurement_samples=1,
        over_limit_measurement_samples=0, non_nominal_settle_samples=0, fair_settle_samples=0,
        over_limit_settle_samples=0, settle_telemetry_gaps=0, telemetry_gaps=0, settle_log_sha256=None,
        measurement_log_sha256=v.sha(raw), benchmark_summary_sha256=v.sha((root/'benchmark/summary.json').read_bytes()),
        thermal_probe=summary['identity']['thermal_probe'])
    write(thermal_dir, 'summary.json', thermal)
    write(root, 'receipt.json', dict(schema_version=1, status='pass', benchmark=summary, thermal=thermal))


def math_ceil(value):
    return int(value) + (value != int(value))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / 'phase'
        self.bench = self.root / 'benchmark'
        self.summary = benchmark(self.bench)

    def reject(self, scope='benchmark', match=None):
        root = self.bench if scope == 'benchmark' else self.root
        if match:
            with self.assertRaisesRegex(ValueError, match):
                v.verify(scope, root, EXPECTED)
        else:
            with self.assertRaises((ValueError, KeyError, TypeError, OSError)):
                v.verify(scope, root, EXPECTED)

    def mutate(self, name, fn):
        value = v.obj(self.bench, name)
        fn(value)
        write(self.bench, name, value)

    def log_replace(self, old, new):
        path = self.bench / 'server.log'
        path.write_text(path.read_text().replace(old, new))
        boundaries(self.bench)

    def test_inputs_preserve_actual_canonical_prompt_and_request_bytes(self):
        # Digests retained from the original raw arm identity, not recomputed
        # from this producer to establish the expected contract.
        expected = {
            'prompt.txt': '050449afaacdd0280fa50a79105b55d2c6f0fc8eeeee7ce6fc801d94332b6948',
            'short-prompt.txt': '9983b3247ef1d7932ce867b6f4dc98866668ca33dcc2264f85004e3239b9eccd',
            'request.json': '839b507f687339f4d9883e8cf67812a57f7a71df03232dfc2beef36194e48290',
            'short-request.json': '47d8ed7ba568f2f0f3705aec9043a1184be92ae325e76616af65f6196d2c9070',
        }
        for name, digest in expected.items():
            with self.subTest(name=name):
                self.assertEqual(v.sha((self.bench / name).read_bytes()), digest)

    def test_actual_auto_and_off_observations_replay_without_comparative_claim(self):
        for arm in ('1-off', '2-auto'):
            with self.subTest(arm=arm):
                root = Path(self.tmp.name).resolve() / arm
                summary = benchmark(root, arm)
                result = v.verify('benchmark', root, EXPECTED)
                self.assertEqual([r['decoder_work']['request_sequence'] for r in result['requests']], [1, 3])
                self.assertEqual([r['decoder_work']['dflash2_accepted_tokens'] for r in result['requests']], [511, 511])
                self.assertEqual({a['name'] for a in summary['artifacts']}, INVENTORY)
                self.assertEqual([r['name'] for r in result['requests']], ['short', 'long'])

    def test_offline_replay_never_opens_recorded_paths(self):
        original = Path.read_bytes
        def confined(path):
            self.assertTrue(path.is_relative_to(self.bench), str(path))
            return original(path)
        with patch.object(Path, 'read_bytes', confined):
            v.verify('benchmark', self.bench, EXPECTED)

    def test_good_release_full_fair_or_better_coverage(self):
        release(self.root, self.summary)
        v.verify('release', self.root, EXPECTED)

    def test_missing_every_raw_artifact_fails(self):
        for name in INVENTORY:
            with self.subTest(name=name):
                path = self.bench/name
                raw = path.read_bytes()
                path.unlink()
                self.reject()
                path.write_bytes(raw)

    def test_raw_digest_corruption_and_inventory_cardinality(self):
        for mutation in (lambda s: s['artifacts'].pop(),
                         lambda s: s['artifacts'].append(s['artifacts'][0]),
                         lambda s: s['artifacts'][0].update(name='../server.log'),
                         lambda s: s['artifacts'][0].update(sha256='0'*64)):
            summary = copy.deepcopy(self.summary)
            mutation(summary)
            seal(self.bench, summary)
            self.reject(match='summary does not replay')

    def test_summary_checksum_required(self):
        (self.bench/'summary.json.sha256').write_text('0'*64 + '  summary.json\n')
        self.reject(match='checksum')

    def test_foreign_raw_files_and_native_provenance_are_refused(self):
        foreign = self.bench / 'foreign.json'
        foreign.write_text('{}')
        self.reject(match='foreign benchmark artifact')
        foreign.unlink()
        self.mutate('native.json', lambda d: d.update(checksum='0' * 64))
        self.reject(match='native provenance')

    def test_single_object_and_duplicate_keys(self):
        for name in ('summary.json', 'identity.json', 'short-request.json', 'response.json', 'models.json'):
            path = self.bench/name
            raw = path.read_bytes()
            for bad in (raw + b'{}', b'{"x":1,"x":2}', b'[]', b'{"x":NaN}'):
                with self.subTest(name=name, bad=bad[:20]):
                    path.write_bytes(bad)
                    if name == 'summary.json':
                        (self.bench/'summary.json.sha256').write_text(v.sha(bad)+'  summary.json\n')
                    self.reject()
            path.write_bytes(raw)
            seal(self.bench, self.summary)

    def test_symlink_files_and_root_ancestors_refused(self):
        path = self.bench/'response.json'
        raw = path.read_bytes()
        outside = Path(self.tmp.name)/'outside.json'
        outside.write_bytes(raw)
        path.unlink()
        path.symlink_to(outside)
        self.reject(match='linked')
        path.unlink()
        path.write_bytes(raw)
        link = Path(self.tmp.name)/'linked-root'
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'linked'):
            v.verify('benchmark', link/'benchmark', EXPECTED)
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            v.artifact(self.bench, '../outside.json')

    def test_foreign_identity_bindings(self):
        for key in ('source_sha', 'crate_sha256'):
            original = v.obj(self.bench, 'identity.json')
            self.mutate('identity.json', lambda d: d.update({key: '0'*len(d[key])}))
            self.reject()
            write(self.bench, 'identity.json', original)
        for kind in ('binary', 'model'):
            original = v.obj(self.bench, 'identity.json')
            self.mutate('identity.json', lambda d: d[kind].update(sha256='0'*64))
            self.reject()
            write(self.bench, 'identity.json', original)
        self.mutate('inventory.json', lambda d: d['thermal_probe'].update(sha256='0'*64))
        self.reject(match='probe identity')

    def test_response_semantics_lengths_cardinality_and_types(self):
        mutations = [lambda d: d.update(model='foreign'), lambda d: d.update(choices=[]),
            lambda d: d['choices'].append(d['choices'][0]), lambda d: d['choices'][0].update(finish_reason='stop'),
            lambda d: d['choices'][0]['message'].update(content=''),
            lambda d: d['choices'][0]['message'].update(tool_calls=[{}]),
            lambda d: d['usage'].update(completion_tokens=511), lambda d: d['usage'].update(total_tokens=0),
            lambda d: d['usage'].update(prompt_tokens=100), lambda d: d['usage'].update(completion_tokens=True),
            lambda d: d['x_hf2q_timing'].update(decode_time_secs=0),
            lambda d: d['x_hf2q_timing'].update(total_time_secs=9999),
            lambda d: d['x_hf2q_timing'].update(prefill_tokens_per_sec=1),
            lambda d: d['x_hf2q_timing'].update(time_to_first_token_ms=1)]
        original = v.obj(self.bench, 'response.json')
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                value = copy.deepcopy(original)
                mutate(value)
                write(self.bench, 'response.json', value)
                self.reject()
        write(self.bench, 'response.json', original)
        self.mutate('short-request.json', lambda d: d.update(stream=0))
        self.reject(match='canonical request')

    def test_replayed_response_and_unready_service(self):
        self.mutate('response.json', lambda d: d.update(id=v.obj(self.bench, 'short-response.json')['id']))
        self.reject(match='replayed')
        shutil.copyfile(FIXTURES/'2-auto-response.json', self.bench/'response.json')
        self.mutate('ready-after.json', lambda d: d.update(ready=False))
        self.reject(match='readiness')

    def test_decoder_foreign_replayed_missing_duplicate_and_prewarms(self):
        original = (self.bench/'server.log').read_text()
        line = next(l for l in original.splitlines() if 'Qwen35 request decoder work' in l)
        changes = [('process_pid=38473', 'process_pid=12345'), ('request_sequence=3', 'request_sequence=1'),
                   (line+'\n', ''), (line+'\n', line+'\n'+line+'\n'),
                   ('dflash2_engaged=true', 'dflash2_engaged=false'),
                   ('dflash2_provisioned=true', 'dflash2_provisioned=false'),
                   ('dflash2_accepted_tokens=511', 'dflash2_accepted_tokens=510'),
                   ('dflash2_rounds=149', 'dflash2_rounds=0'),
                   ('prefill_seed_tokens=1', 'prefill_seed_tokens=0'),
                   ('dflash2_refusals={}', 'dflash2_refusals={"foreign": 1}'),
                   ('dflash2_refusals={}', 'dflash2_refusals={"token_limit": 0}'),
                   ('dflash2_refusals={}', 'dflash2_refusals={"token_limit": 1, "token_limit": 1}')]
        for old, new in changes:
            with self.subTest(change=(old[:50], new[:50])):
                (self.bench/'server.log').write_text(original.replace(old, new))
                boundaries(self.bench)
                self.reject()
        (self.bench/'server.log').write_text(original)
        boundaries(self.bench)
        # A startup flag is not the concrete execution witness.
        self.log_replace('Qwen DFlash2 verify selected tiled TQ attention', 'prewarm tiled TQ attention=true')
        self.reject(match='verify kernels')

    def test_supported_mixed_accounting_and_strict_dominance(self):
        original = next(l for l in (self.bench/'server.log').read_text().splitlines() if 'Qwen35 request decoder work' in l)
        pid = 38473
        def mixed(target, mtp, history, accepted):
            line = original.replace('target_rounds=0 target_accepted_tokens=0',
                                     f'target_rounds={target} target_accepted_tokens={target}')
            line = line.replace('mtp_rounds=0 mtp_accepted_tokens=0', f'mtp_rounds=1 mtp_accepted_tokens={mtp}')
            line = line.replace('history_rounds=0 history_accepted_tokens=0', f'history_rounds=1 history_accepted_tokens={history}')
            return line.replace('dflash2_accepted_tokens=511', f'dflash2_accepted_tokens={accepted}').replace(
                'dflash2_refusals={}', '{0}'.format('dflash2_refusals={"token_limit": 3}'))
        self.assertEqual(v.decoder(mixed(1, 2, 2, 506), pid)['dflash2_accepted_tokens'], 506)
        self.assertEqual(v.decoder(mixed(1, 127, 127, 256), pid)['dflash2_accepted_tokens'], 256)
        with self.assertRaisesRegex(ValueError, 'dominant'):
            v.decoder(mixed(1, 127, 128, 255), pid)
        with self.assertRaisesRegex(ValueError, 'unexplained'):
            v.decoder(mixed(1, 2, 2, 506).replace('dflash2_refusals={"token_limit": 3}', 'dflash2_refusals={}'), pid)
        # Zero accepted output on a positive verification round is supported.
        v.decoder(mixed(1, 0, 0, 510), pid)

    def test_cleanup_runtime_errors_and_boundary_escape(self):
        original = (self.bench/'server.log').read_text()
        for marker in ('hf2q HTTP server shut down cleanly', 'hf2q-engine worker joined'):
            (self.bench/'server.log').write_text(original.replace(marker, 'incomplete shutdown'))
            boundaries(self.bench)
            self.reject(match='shutdown')
        for marker in ('GPU Timeout', 'engine_unhealthy', 'worker-fatal', 'auto-pipeline: downloading from HF Hub'):
            (self.bench/'server.log').write_text(original + '\n' + marker + '\n')
            boundaries(self.bench)
            self.reject(match='fatal')
        (self.bench/'server.log').write_text(original)
        boundaries(self.bench)
        rows = (self.bench/'phase.log').read_text().splitlines()
        fields = rows[3].split('\t')
        fields[2] = rows[2].split('\t')[2]
        rows[3] = '\t'.join(fields)
        (self.bench/'phase.log').write_text('\n'.join(rows)+'\n')
        self.reject(match='outside owned request')

    def test_thermal_bad_state_gap_tags_coverage_and_metrics(self):
        release(self.root, self.summary)
        path = self.root/'thermal/measurement.log'
        original = path.read_text()
        variants = [original.replace('fair', 'serious'), original.replace('fair', 'critical'),
                    original.replace('fair', 'unknown'), original.replace('-measure', '-foreign'),
                    '\n'.join(original.splitlines()[4:])+'\n',
                    '\n'.join(original.splitlines()[:-4])+'\n',
                    '\n'.join([original.splitlines()[0]]+original.splitlines()[5:])+'\n']
        for bad in variants:
            path.write_text(bad)
            self.reject('release')
        path.write_text(original)
        thermal = v.obj(self.root, 'thermal/summary.json')
        thermal['measurement_samples'] += 1
        write(self.root/'thermal', 'summary.json', thermal)
        write(self.root, 'receipt.json', dict(schema_version=1, status='pass', benchmark=self.summary, thermal=thermal))
        self.reject('release', 'thermal summary replay')

    def test_collector_refuses_inherited_routes_before_any_runtime_access(self):
        collector = Path(__file__).with_name('qwen38_production_default.sh')
        base = dict(PATH=os.environ['PATH'], SOURCE_SHA=EXPECTED[0], CRATE_SHA256=EXPECTED[1],
                    BINARY_PATH='/never-open/binary', BINARY_SHA256=EXPECTED[2], MODEL_PATH='/never-open/model',
                    MODEL_SHA256=EXPECTED[3], OUT_ROOT='/never-open/root', OUT_DIR='/never-open/output')
        for name, value in (('HF2Q_DFLASH2', '0'), ('QWEN38_SPECULATION', 'auto'), ('HF2Q_QWEN_GQA_Q2', ''),
                            ('HF2Q_DECODE_MVN', '0'), ('HF2Q_TQ_KV', '1'), ('LOG_FILTER', 'debug'), ('MAX_SLOTS', '4')):
            with self.subTest(name=name):
                result = subprocess.run(['bash', str(collector)], env={**base, name:value}, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('override is forbidden', result.stderr)
                self.assertIn(name, result.stderr)
        result = subprocess.run(['bash', str(collector), 'extra'], env=base, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('takes no arguments', result.stderr)


if __name__ == '__main__':
    unittest.main()

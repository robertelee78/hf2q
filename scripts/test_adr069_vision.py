#!/usr/bin/env python3
"""Developer-only V1. On a reserved host, run reference *before* the candidate:

python3 -B scripts/test_adr069_vision.py reference --target "$B1" --sources "$T" --output "$OUT" --official
python3 -B scripts/test_adr069_vision.py check --output "$OUT" --seal "$SEAL" --manifest "$PAIR" --binary "$TEST"

T contains B1's modeling_qwen4_moe.py, vision_utils.py, image_processing_qwen2_vl.py
and video_processing_qwen3_vl.py. For the B2 fixture use --b2 "$B2" instead of
--official. For independent CPU preprocessing use --processors and omit --manifest.
SEAL is the printed reference SHA256. TEST is the hf2q --bin hf2q Rust test
executable. The target and candidate are never loaded in the same process.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import resource
import platform
import subprocess

import numpy as np
import torch

from adr069_oracle.evidence import inventory, write
from adr069_oracle.reference import ROOT, require, sha
from adr069_vision import inputs, tower
from four_agent import adr069_gates


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def reader(path):
    return json.loads(path.read_bytes())


def producer():
    scripts = ROOT / 'scripts'
    return {name: tower.digest(scripts / name) for name in (
        'test_adr069_vision.py', 'adr069_vision/inputs.py', 'adr069_vision/tower.py',
        'adr069_oracle/reference.py', 'adr069_oracle/evidence.py', 'test_adr069_video_contract.py',
        'adr069_video_samples.py', 'adr069_video_probe.swift')}


@torch.no_grad()
def reference(args):
    policy = adr069_gates.load()['numerical']
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root = args.output
    for authority in (ROOT, args.target, args.sources, args.b2):
        if authority:
            require(not root.resolve().is_relative_to(authority.resolve()), 'use a fresh external output root')
    root.mkdir(parents=True)
    data, cfg, index, receipt = inputs.pinned(args.sources, args.target)
    cases, patches = inputs.prepare(root, data, args.image)
    profile = 'processors' if args.processors else ('b2' if args.b2 else 'official')
    specs = {} if args.processors else tower.reference(root, args.target, data, cfg, index, receipt,
                                                      args.b2, cases, patches, policy)
    write(root / 'inputs.json', dict(profile=profile, cases=cases))
    write(root / 'reference.json', dict(schema='hf2q.adr069.v1.vision', profile=profile,
          target=receipt['revision'], host=platform.platform(), torch=torch.__version__,
          b3=tower.digest(adr069_gates.FREEZE), sources={k: sha(v) for k, v in data.items()},
          time=utc(), producer=producer(), files=inventory(root), **specs))
    print('Reference seal:', tower.digest(root / 'reference.json'), flush=True)


def compare_processors(root, candidate):
    reports = {}
    for name, expected in reader(root / 'processor.json').items():
        actual = reader(candidate / f'{name}.json')
        result = {key: actual[key] == value for key, value in expected.items() if key != 'frames'}
        for field in ('index', 'decoded_sha256', 'resized_sha256'):
            result[field] = [x[field] for x in actual['frames']] == [x[field] for x in expected['frames']]
        ref = np.fromfile(root / f'{name}.patches', '<f4')
        data = np.fromfile(candidate / f'{name}.patches', '<f4')
        result['normalized_patches'] = np.array_equal(ref, data)
        reports[name] = dict(exact=result, normalized=tower.measure(ref, data),
                             different_values=int(np.count_nonzero(ref != data)), actual=actual)
    return reports


def compare_graph(root, candidate, record, observations):
    results = {}
    for name, case in reader(root / 'inputs.json')['cases'].items():
        t, h, w = case['grid'] if case['kind'] == 'b2' else observations[name]['actual']['grid']
        limits = record['paired'][name]
        case_report = {}
        for mode in ('f32', 'bf16'):
            raw = np.fromfile(candidate / f'{name}.{mode}.trace', '<f4')
            # Rust streams each temporal pair independently. The eager reference
            # packs frames together, with separate attention boundaries.
            count = record['depth'] + 1
            grouped = raw.reshape(t, count, h*w, record['hidden'])
            trace = grouped.transpose(1, 0, 2, 3).reshape(count, t*h*w, record['hidden'])
            features = np.fromfile(candidate / f'{name}.{mode}.features', '<f4').reshape(t*h*w//4, record['projected'])
            with np.load(root / f'{name}.{mode}.npz') as archive:
                expected = tower.sites(archive['trace'], archive['features'])
            values = tower.sites(trace, features)
            require(expected.keys() == values.keys() == limits.keys(), 'missing graph site')
            result = {}
            for site, ref in expected.items():
                delta = tower.measure(ref, values[site])
                ceiling = limits[site]['same_mode']
                result[site] = dict(delta=delta, ceiling=ceiling,
                                    violations=[k for k, v in delta.items() if v > ceiling[k]])
            case_report[mode] = result
        results[name] = case_report
    return results


def check(args):
    root = args.output
    require(tower.digest(root / 'reference.json') == args.seal, 'unsealed reference')
    record = reader(root / 'reference.json')
    require(record['schema'] == 'hf2q.adr069.v1.vision' and record['b3'] == tower.digest(adr069_gates.FREEZE),
            'wrong V1 reference or B3 policy')
    require(record['producer'] == producer(), 'V1 reference or comparator changed')
    adr069_gates.load()
    require(inventory(root) == {**record['files'], 'reference.json': args.seal}, 'reference inventory changed')
    processors = record['profile'] == 'processors'
    require(processors == (args.manifest is None), 'pass a paired manifest for tower runs only')
    path = 'inference::vision::qwen4::proof::' + ('processor_capture' if processors else 'paired_vision_capture')
    command = [str(args.binary.resolve()), path, '--ignored', '--exact', '--nocapture', '--test-threads=1']
    env = dict(os.environ, HF2Q_V1_PROOF=str(root.resolve()))
    manifest_digest = None
    if not processors:
        require(env.get('HF2Q_UNSAFE_EXPERIMENTS') == '1', 'set HF2Q_UNSAFE_EXPERIMENTS=1 for Qwen4')
        env['HF2Q_V1_MANIFEST'] = str(args.manifest.resolve())
        env['MLX_LOG_TENSOR_PROBE'] = '1'
        manifest_digest = tower.digest(args.manifest)
    executable = tower.digest(args.binary)
    started = utc()
    with (root / 'run.log').open('xb') as log:
        status = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    log = (root / 'run.log').read_bytes()
    require(status.returncode == 0 and b'1 passed; 0 failed' in log,
            f'V1 candidate did not complete: {root}/run.log')
    require(tower.digest(args.binary) == executable and all(tower.digest(root / k) == v
            for k, v in record['files'].items()), 'input or executable changed')
    candidate = root / 'candidate'
    observations = compare_processors(root, candidate)
    failures = [(name, key) for name, item in observations.items() for key, ok in item['exact'].items() if not ok]
    graph = {}
    if not processors:
        dense = b'[mlx-native] hf2q_dense_mm_f32_f32_tensor: '
        if not log.count(dense + b'using tensor API') or log.count(dense + b'using tiled simdgroup fallback'):
            failures.append(('native', 'missing tensor API witness or unexpected dispatch'))
        require(tower.digest(args.manifest) == manifest_digest, 'manifest changed')
        expected, actual = (reader(base / 'catalog.json') for base in (root, candidate))
        failures.extend(('payload', k) for k in sorted(expected.keys() | actual.keys()) if expected.get(k) != actual.get(k))
        graph = compare_graph(root, candidate, record, observations)
        failures.extend((name, mode, site) for name, modes in graph.items() for mode, results in modes.items()
                        for site, result in results.items() if result['violations'])
    result = dict(scope='processor' if processors else 'encoder sites only; not decoder or generation quality',
                  reference=args.seal, manifest=manifest_digest, binary=executable, profile=record['profile'],
                  command=command, started=started, finished=utc(), files=inventory(candidate),
                  log_sha256=sha(log), peak_rss_bytes_macos=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                  processors=observations, graph=graph, violations=failures)
    write(root / 'result.json', result)
    print(root / 'result.json', tower.digest(root / 'result.json'), flush=True)
    require(not failures, f'{len(failures)} failed V1 sites; first: {failures[:5]}')


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(required=True)
    ref = commands.add_parser('reference')
    ref.set_defaults(run=reference)
    ref.add_argument('--sources', required=True, type=Path)
    ref.add_argument('--target', required=True, type=Path)
    ref.add_argument('--image', type=Path)
    profiles = ref.add_mutually_exclusive_group(required=True)
    profiles.add_argument('--processors', action='store_true')
    profiles.add_argument('--b2', type=Path)
    profiles.add_argument('--official', action='store_true')
    compare = commands.add_parser('check')
    compare.set_defaults(run=check)
    compare.add_argument('--seal', required=True)
    compare.add_argument('--manifest', type=Path)
    compare.add_argument('--binary', type=Path, required=True)
    for command in (ref, compare):
        command.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()

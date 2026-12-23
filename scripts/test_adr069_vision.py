#!/usr/bin/env python3
"""Developer-only V1. On a reserved host, run reference *before* the candidate:

python3 -B scripts/test_adr069_vision.py reference --target "$B1" --sources "$T" --output "$OUT" --official
python3 -B scripts/test_adr069_vision.py check --output "$OUT" --seal "$SEAL" --manifest "$PAIR" --binary "$TEST"

T contains B1's modeling_qwen4_moe.py, vision_utils.py, image_processing_qwen2_vl.py
and video_processing_qwen3_vl.py. For the B2 fixture use --b2 "$B2" instead of
--official. For independent CPU preprocessing use --processors and omit --manifest.
SEAL is the printed reference SHA256. TEST is the hf2q --bin hf2q Rust test
executable. The target and candidate are never loaded in the same process.
The reference seal binds measurements, not a passing verdict. A failed
reference still permits diagnostics; check writes result.json and sites.csv
before exiting nonzero on any reference, processor or graph violation.
Each site reports both same-mode comparisons plus live BF16 against
the widened reference. Intermediate cross-precision norm breaches remain
visible in sites.csv; only same-mode comparisons gate those norms. Final
features retain both gates. An incomplete run names the stage that stopped.
"""
import argparse
import csv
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
from four_agent.adr069_precision import diagnostic_norm

FREEZE_MERGE = '54bd98ffe7ea819c2768dbd73764facb79f86fd2'
FREEZE_SHA256 = 'ddd0e06c50505553c87cc12b0cb47d511f8211707f7c45222600f094d1bbf613'


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def reader(path):
    return json.loads(path.read_bytes())


def producer():
    scripts = ROOT / 'scripts'
    return {name: tower.digest(scripts / name) for name in (
        'test_adr069_vision.py', 'adr069_vision/inputs.py', 'adr069_vision/tower.py',
        'four_agent/adr069_gates.py', 'four_agent/adr069_precision.py',
        'adr069_oracle/reference.py', 'adr069_oracle/evidence.py', 'test_adr069_video_contract.py',
        'adr069_video_samples.py', 'adr069_video_probe.swift')}


def reference_violations(policy, paired):
    return [(name, site, key) for name, sites in paired.items() for site, item in sites.items()
            for key in item['breaches'] if not diagnostic_norm(
                policy, 'vision', 'bf16_vs_f32', site, key, item['drift'][key])]


@torch.no_grad()
def reference(args):
    require(tower.digest(adr069_gates.FREEZE) == FREEZE_SHA256, 'unreviewed ADR-069 comparison policy')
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
    rejected = reference_violations(policy, specs.get('paired', {}))
    write(root / 'inputs.json', dict(profile=profile, cases=cases))
    write(root / 'reference.json', dict(schema='hf2q.adr069.v2.vision', profile=profile,
          target=receipt['revision'], host=platform.platform(), torch=torch.__version__,
          b3=FREEZE_SHA256, b3_merge=FREEZE_MERGE, sources={k: sha(v) for k, v in data.items()},
          time=utc(), producer=producer(), files=inventory(root), reference_violations=rejected, **specs))
    if rejected:
        print(f'WITHHELD: {len(rejected)} reference limit violations; diagnostic comparisons only')
    print('Reference seal:', tower.digest(root / 'reference.json'), flush=True)


def floats(path):
    # np.fromfile silently discards a partial trailing float.
    require(path.stat().st_size % 4 == 0, f'incomplete capture: {path}')
    return np.fromfile(path, '<f4')


def compare_processors(root, candidate):
    reports = {}
    for name, expected in reader(root / 'processor.json').items():
        actual = reader(candidate / f'{name}.json')
        result = {key: actual[key] == value for key, value in expected.items() if key != 'frames'}
        for field in ('index', 'decoded_sha256', 'resized_sha256'):
            result[field] = [x[field] for x in actual['frames']] == [x[field] for x in expected['frames']]
        ref = floats(root / f'{name}.patches')
        data = floats(candidate / f'{name}.patches')
        result['normalized_patches'] = np.array_equal(ref, data)
        reports[name] = dict(exact=result, normalized=tower.measure(ref, data),
                             different_values=int(np.count_nonzero(ref != data)), actual=actual)
    return reports


def compare_graph(root, candidate, record, observations, results):
    policy = adr069_gates.load()['numerical']
    for name, case in reader(root / 'inputs.json')['cases'].items():
        t, h, w = case['grid'] if case['kind'] == 'b2' else observations[name]['actual']['grid']
        limits = record['paired'][name]
        results[name] = {}
        for mode in ('f32', 'bf16'):
            raw = floats(candidate / f'{name}.{mode}.trace')
            # Rust streams each temporal pair independently. The eager reference
            # packs frames together, with separate attention boundaries.
            count = record['depth'] + 1
            grouped = raw.reshape(t, count, h*w, record['hidden'])
            trace = grouped.transpose(1, 0, 2, 3).reshape(count, t*h*w, record['hidden'])
            features = floats(candidate / f'{name}.{mode}.features').reshape(t*h*w//4, record['projected'])
            values = tower.sites(trace, features)
            for reference_mode in (('f32',) if mode == 'f32' else ('bf16', 'f32')):
                key = 'same_mode' if mode == reference_mode else 'bf16_vs_f32'
                label = mode if key == 'same_mode' else key
                with np.load(root / f'{name}.{reference_mode}.npz') as archive:
                    expected = tower.sites(archive['trace'], archive['features'])
                require(expected.keys() == values.keys() == limits.keys(), 'missing graph site')
                result = {}
                for site, ref in expected.items():
                    delta = tower.measure(ref, values[site])
                    ceiling = limits[site][key]
                    exceeded = [k for k, v in delta.items() if v > ceiling[k]]
                    diagnostics = [k for k in exceeded if diagnostic_norm(
                        policy, 'vision', key, site, k, delta[k])]
                    result[site] = dict(delta=delta, ceiling=ceiling, drift=limits[site]['drift'],
                                        reference_arm=record['files'][f'{name}.{reference_mode}.npz'],
                                        reference_breaches=limits[site]['breaches'],
                                        diagnostic_breaches=diagnostics,
                                        violations=[k for k in exceeded if k not in diagnostics])
                results[name][label] = result


def report(root, result):
    """One row per measured site and metric, in execution order, not lexicographic order."""
    path = root / 'sites.csv'
    with path.open('x', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['profile', 'reference_sha256', 'binary_sha256', 'input', 'mode', 'site', 'metric',
                         'reference_drift', 'reference_exceeded', 'candidate_error', 'limit', 'candidate_exceeded',
                         'reference_arm_sha256', 'reference_blocking', 'candidate_blocking'])
        identity = [result[k] for k in ('profile', 'reference', 'binary')]
        for name, data in result['processors'].items():
            differences = [key for key, ok in data['exact'].items() if not ok]
            print(f'{name} preprocessing: ' + (', '.join(differences) + ' differ' if differences else 'exact'))
            for key, ok in data['exact'].items():
                writer.writerow([*identity, name, 'exact', 'processor', key, '', '', int(not ok), 0, not ok,
                                 result['reference'], '', not ok])
        blocking = {tuple(row) for row in result['reference_violations']}
        for name, modes in result['graph'].items():
            for mode, sites in modes.items():
                def first(key):
                    return next((site for site, item in sites.items() if item[key]), 'none')

                output = sites['features']
                print(f"{name} {mode}: first reference breach={first('reference_breaches')}; "
                      f"first candidate failure={first('violations')}; "
                      f"first diagnostic breach={first('diagnostic_breaches')}; "
                      f"projected L2={output['delta']['relative_l2']:.6g} "
                      f"peak={output['delta']['relative_peak']:.6g} "
                      f"({'outside limits' if output['violations'] else 'within limits'})")
                for site, item in sites.items():
                    for key, value in item['delta'].items():
                        writer.writerow([*identity, name, mode, site, key, item['drift'][key],
                                         key in item['reference_breaches'], value, item['ceiling'][key],
                                         key in item['violations'] or key in item['diagnostic_breaches'],
                                         item['reference_arm'], (name, site, key) in blocking,
                                         key in item['violations']])
    result['sites_sha256'] = tower.digest(path)
    write(root / 'result.json', result)
    print(root / 'result.json', tower.digest(root / 'result.json'), flush=True)


def check(args):
    root = args.output
    require(tower.digest(root / 'reference.json') == args.seal, 'unsealed reference')
    record = reader(root / 'reference.json')
    require(record['schema'] == 'hf2q.adr069.v2.vision' and record.get('b3_merge') == FREEZE_MERGE
            and record['b3'] == FREEZE_SHA256 == tower.digest(adr069_gates.FREEZE),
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
    candidate = root / 'candidate'
    result = dict(scope='processor' if processors else 'encoder sites only; not decoder or generation quality',
                  reference=args.seal, manifest=manifest_digest, binary=executable, profile=record['profile'],
                  b3=record['b3'], b3_merge=record['b3_merge'],
                  command=command, started=started, processors={}, graph={}, violations=[],
                  reference_violations=record['reference_violations'], qualified=False, stage='execution')
    try:
        with (root / 'run.log').open('xb') as log:
            status = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        result['exit_code'] = status.returncode
        log = (root / 'run.log').read_bytes()
        result['log_sha256'] = sha(log)
        require(status.returncode == 0 and b'1 passed; 0 failed' in log,
                f'V1 candidate did not complete: {root}/run.log')
        result['stage'] = 'provenance'
        require(tower.digest(args.binary) == executable and tower.digest(root / 'reference.json') == args.seal
                and all(tower.digest(root / k) == v for k, v in record['files'].items()),
                'input or executable changed')
        require(candidate.is_dir(), 'missing candidate capture')
        if not processors:
            require(tower.digest(args.manifest) == manifest_digest, 'manifest changed')
        result['stage'] = 'preprocessing'
        result['processors'] = compare_processors(root, candidate)
        compare_capture(root, candidate, record, result, log)
        result['stage'] = 'complete'
        result['qualified'] = not record['reference_violations'] and not result['violations']
    finally:
        result.update(finished=utc(), files=inventory(candidate),
                      peak_rss_bytes_macos=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        report(root, result)
    require(result['qualified'], f"V1 withheld: {len(record['reference_violations'])} reference violations, "
            f"{len(result['violations'])} candidate failures; see {root}/sites.csv")


def compare_capture(root, candidate, record, result, log):
    observations, graph, failures = result['processors'], result['graph'], result['violations']
    failures.extend((name, key) for name, item in observations.items() for key, ok in item['exact'].items() if not ok)
    if record['profile'] != 'processors':
        result['stage'] = 'catalog'
        dense = b'[mlx-native] hf2q_dense_mm_f32_f32_tensor: '
        if not log.count(dense + b'using tensor API') or log.count(dense + b'using tiled simdgroup fallback'):
            failures.append(('native', 'missing tensor API witness or unexpected dispatch'))
        expected, actual = (reader(base / 'catalog.json') for base in (root, candidate))
        failures.extend(('payload', k) for k in sorted(expected.keys() | actual.keys()) if expected.get(k) != actual.get(k))
        result['stage'] = 'encoder'
        compare_graph(root, candidate, record, observations, graph)
        failures.extend((name, mode, site) for name, modes in graph.items() for mode, results in modes.items()
                        for site, result in results.items() if result['violations'])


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

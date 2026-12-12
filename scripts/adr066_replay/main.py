#!/usr/bin/env python3
"""Developer-only ADR-066 G4 B3 main fixture and B6 trace comparison.

prepare --proof PROOF --output NEW_DIR --hf2q BINARY
    Run the experimental lossless converter (HF2Q_UNSAFE_EXPERIMENTS=1).
    Feed NEW_DIR/model.hf2q.json and NEW_DIR/tokens.json to the Rust harness.
compare --proof PROOF --output NEW_DIR > comparison.json
    Read NEW_DIR/logits.json: tokens, chunks [3,2,3], and one [8,64] f32
    matrix per route (serial, one_shot, chunked, flash, chunked_flash).
    Compare all per-append safetensors and full logits; return nonzero on
    failure. This does not certify isolated kernels or served-mode quality.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_oracle import evidence, runner
from adr066_oracle.reference import ROOT
from adr066_replay import engram, fixture, inventory
from adr066_replay.extract_candidates import ANCHOR, digest, require
from adr066_replay.extract_engram import Source
from adr066_synthetic_oracle import outside_checkout
from verify_adr066_lossless import load

THRESHOLDS = ROOT / 'docs/research/adr066-thresholds.json'
ROUTES = ('serial', 'one_shot', 'chunked', 'flash', 'chunked_flash')
CHUNKS = [3, 2, 3]


def frozen_inputs(proof):
    thresholds = load(THRESHOLDS.read_bytes())['diagnostic']
    summary_path = proof / 'calibration-summary.json'
    require(digest(summary_path) == thresholds['evidence']['summary_sha256'] == ANCHOR, 'B3 summary digest')
    variants = load(summary_path.read_bytes())['variants']
    identities = {'summary_sha256': ANCHOR, 'thresholds_sha256': digest(THRESHOLDS), 'calibration_sha256': {}}
    for name, limits in thresholds['variants'].items():
        item = variants[name]
        require(item['required_semantic_complete'] and item['two_isolated_runs_bit_identical']
                and item['topology_accounting']['incompatible_pairs'] == 0, name)
        sha = digest(proof / name / 'calibration.json')
        require(sha == limits['calibration_sha256'] == item['calibration_sha256'], f'{name} calibration')
        identities['calibration_sha256'][name] = sha
    main = Source(proof / 'main/seeded-a', variants['main']['artifacts'])
    dspark = Source(proof / 'dspark/seeded-a', variants['dspark']['artifacts'])
    manifest = main.json('manifest.json')
    require(manifest['variant'] == 'main' and manifest['reduction_order'] == 'forward'
            and manifest['seed'] == thresholds['evidence']['seed']
            and manifest['source']['revision'] == thresholds['evidence']['source_revision'], 'B3 main identity')
    identities['main_artifacts'] = main.identities
    identities['source_revision'] = manifest['source']['revision']
    return main, dspark, manifest, identities, thresholds['variants']['main']['target']


def oracle_rows(source, manifest):
    inventory = source.json('tensor-inventory.json')
    with safe_open(str(source.file('oracle.safetensors')), framework='pt', device='cpu') as trace:
        def get(key, dtype, shape):
            value = trace.get_tensor(key)
            require(value.dtype == dtype and value.shape == shape and torch.isfinite(value).all()
                    and evidence.tensor_identity(value) == inventory[key], key)
            return value

        tokens = get('position.00000.teacher_forced.tokens', torch.int64, (1, 8))[0].tolist()
        require(tokens == manifest['recipe']['tokens'][:8], 'teacher-forced input mismatch')
        rows = {f'position.{i:05d}.logits': None for i in range(8)}
        require(rows.keys() == {k for k in inventory if k.endswith('.logits')}, 'B3 target membership')
        for key in rows:
            rows[key] = get(key, torch.float32, (1, 64))
    return tokens, rows


def prepare(output, binary, source, dspark, token_map, tokens, identities):
    output.mkdir()
    fixture.write_json(output / 'tokens.json', tokens)
    checkpoint = fixture.prepare_checkpoint(source, dspark, output / 'checkpoint', token_map)
    conversion, shards = fixture.convert(output, binary)
    hashes = engram.verify(shards, source, tokens, token_map)
    fixture.write_json(output / 'provenance.json', {
        'schema': 'hf2q.adr066-g4-main-fixture.v1', 'inputs': identities, 'checkpoint': checkpoint,
        'conversion': conversion, 'engram': hashes, 'tokens': tokens,
    })
    print(output / 'model.hf2q.json', output / 'tokens.json')


def compare_row(key, reference, candidate, limits):
    # B3 CPU float64 reductions, per tensor, no pooling or tolerance padding.
    metrics = evidence.metrics(reference, candidate)
    p, q = reference.double().log_softmax(-1), candidate.double().log_softmax(-1)
    metrics['kl_nats'] = (p.exp() * (p - q)).sum(-1).clamp_min(0).item()
    require(all(math.isfinite(v) for v in metrics.values()), f'nonfinite metrics: {key}')
    expected, actual = reference.argmax().item(), candidate.argmax().item()
    failures = [metric for metric, cap in limits.items() if metrics[metric] > cap]
    if expected != actual:
        failures.append('top1')
    return {'tensor': key, 'reference_top1': expected, 'candidate_top1': actual, **metrics,
            'limits': limits, 'failures': failures}


def compare(output, proof, source, tokens, reference, identities, target):
    provenance = output / 'provenance.json'
    prep = load(provenance.read_bytes())
    require(prep['inputs'] == identities and prep['conversion']['model'] == fixture.model_identity(output)[0],
            'fixture source or converted model changed')
    raw = (output / 'logits.json').read_bytes()
    result = load(raw)
    require(tokens == prep['tokens'] == load((output / 'tokens.json').read_bytes()), 'fixture tokens changed')
    calibration = load((proof / 'main/calibration.json').read_bytes())
    routes = compare_routes(output, result, tokens, reference, target, inventory.reference(source), calibration)
    return {'schema': 'hf2q.adr066-g4-main-trace.v1', 'scope': 'B6 main trajectory and full target logits',
            'inputs': identities, 'environment': runner.environment(), 'tokens': tokens, 'chunks': CHUNKS,
            'provenance_sha256': digest(provenance), 'logits_sha256': hashlib.sha256(raw).hexdigest(),
            'routes': routes, 'passed': all(r['passed'] for r in routes.values())}


def compare_routes(output, result, tokens, reference, target, oracle, calibration, *, position=inventory.Position):
    require(result.keys() == {'tokens', 'chunks', *ROUTES}, 'incomplete or unknown harness routes')
    require(result['tokens'] == tokens
            and result['chunks'] == CHUNKS and all(type(v) is int for v in result['tokens'] + result['chunks']),
            'wrong teacher-forced IDs or chunk boundaries')
    require(target['rows'] == target['top1_hits_min'] == len(reference), 'B6 target dimensions')
    caps = {}
    for pos, key in enumerate(reference):
        record = calibration['per_position'][pos]
        floating = calibration['floating'][key]
        require(record['tensor'] == key and record['row'] == 0 and record['kl'] == target['kl_nats_max'][pos]
                and floating['bf16_rounding_units'] == target['logits_units_max'][pos], f'B6 alignment: {key}')
        caps[key] = {'bf16_rounding_units': floating['bf16_rounding_units'], 'kl_nats': record['kl'],
                     'max_absolute_error': floating['max_absolute_error']}
    routes = {}
    for route in ROUTES:
        values = result[route]
        require(isinstance(values, list) and len(values) == len(reference)
                and all(isinstance(row, list) and len(row) == 64 and all(type(x) in (float, int) for x in row)
                        for row in values), f'{route}: expected [8,64] f32 logits')
        logits = torch.tensor(values, dtype=torch.float32)
        require(torch.isfinite(logits).all(), f'{route}: nonfinite logits')
        rows = [compare_row(key, ref, logits[i:i + 1], caps[key]) for i, (key, ref) in enumerate(reference.items())]
        chunks = [1] * len(tokens) if route == 'serial' else CHUNKS if route.startswith('chunked') else [len(tokens)]
        trace = inventory.compare(output, route, chunks, logits, oracle, calibration, position=position)
        routes[route] = {'rows': rows, 'top1_hits': sum(r['reference_top1'] == r['candidate_top1'] for r in rows),
                         'inventory': trace, 'passed': trace['passed'] and not any(r['failures'] for r in rows)}
    return routes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('prepare', 'compare'):
        command = commands.add_parser(action)
        command.add_argument('--proof', required=True, type=Path)
        command.add_argument('--output', required=True, type=outside_checkout)
        if action == 'prepare':
            command.add_argument('--hf2q', required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.is_relative_to(args.proof.resolve()), 'keep replay outputs outside B3 evidence')
    runner.configure(1)
    source, dspark, manifest, identities, target = frozen_inputs(args.proof)
    tokens, rows = oracle_rows(source, manifest)
    if args.action == 'prepare':
        prepare(args.output, args.hf2q, source, dspark, manifest['recipe']['token_map'], tokens, identities)
        return 0
    require(runner.environment() == manifest['environment'], f'B3 CPU environment required: {manifest["environment"]}')
    receipt = compare(args.output, args.proof, source, tokens, rows, identities, target)
    print(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False))
    return 0 if receipt['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())

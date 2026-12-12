#!/usr/bin/env python3
"""Developer-only ADR-066 D2 converted B3 replay (not served or D3 acceptance).

prepare --proof PROOF --output NEW_DIR --hf2q BINARY
    Convert the frozen full DSpark text checkpoint. Run the native test with
    HF2Q_D2_REPLAY=NEW_DIR; it reads model.hf2q.json and tokens.json only.
compare --proof PROOF --output NEW_DIR > comparison.json
    Reassemble each native route independently and enforce B6 per-key caps.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_oracle import evidence, runner
from adr066_replay import dspark_fixture, dspark_inventory, engram, fixture, inventory
from adr066_replay.extract_candidates import digest, require
from adr066_replay.main import CHUNKS, THRESHOLDS, frozen_inputs
from adr066_synthetic_oracle import file_inventory, outside_checkout
from verify_adr066_lossless import load

ROUTES = {'serial': [1] * 8, 'one_shot': [8], 'chunked': CHUNKS}
FIXTURE = 'hf2q.adr066-d2-dspark-fixture.v1'


def inputs(proof):
    # Share G4's summary anchor and all-variant raw calibration bindings.
    _, source, _, identities, _ = frozen_inputs(proof)
    diagnostic = load(THRESHOLDS.read_bytes())['diagnostic']
    limits = diagnostic['variants']['dspark']
    locked = diagnostic['evidence']
    for name in source.identities:
        source.file(name)
    manifest = source.json('manifest.json')
    calibration = load((proof / 'dspark/calibration.json').read_bytes())
    require(manifest['variant'] == calibration['variant'] == 'dspark' and manifest['reduction_order'] == 'forward'
            and manifest['seed'] == calibration['seed'] == locked['seed']
            and calibration['schema'] == 'hf2q.adr066-oracle-calibration.v2'
            and calibration['recipe_sha256'] == locked['recipe_sha256']
            and manifest['source'] == calibration['source'] and manifest['source']['revision'] == locked['source_revision']
            and manifest['token_count'] == locked['tokens'] == 8 and not manifest['production_fallback']
            and not manifest['f32_for_bf16_deviations'], 'B3 DSpark source/recipe')
    require(manifest['environment'] == runner.environment(), f'B3 CPU environment required: {manifest["environment"]}')
    require(manifest['tensor_count'] == limits['baseline_tensors'] == 16044
            and source.identities['tensor-inventory.json']['sha256'] == limits['baseline_inventory_sha256']
            and all(len(calibration[k]) == n for k, n in limits['aligned_calibration_counts'].items()),
            'B6 DSpark inventory or calibration membership')
    identities['dspark_artifacts'] = source.identities
    oracle = inventory.reference(source)
    teacher = oracle['position.00000.teacher_forced.tokens']
    tokens = manifest['recipe']['tokens'][:8]
    require(len(oracle) == limits['baseline_tensors'] and teacher.dtype == torch.int64 and teacher.tolist() == [tokens],
            'B3 DSpark inventory or teacher IDs')
    return source, identities, manifest['recipe']['token_map'], tokens, oracle, limits, calibration


def prepare(output, binary, source, identities, token_map, tokens):
    output.mkdir()
    aliases = dspark_fixture.bias_aliases(source)
    checkpoint = dspark_fixture.checkpoint(output / 'checkpoint', source, token_map, aliases)
    fixture.write_json(output / 'tokens.json', tokens)
    conversion, paths = fixture.convert(output, binary, identify=lambda path: dspark_fixture.model_identity(path, aliases))
    fixture.write_json(output / 'provenance.json', {
        'schema': FIXTURE, 'inputs': identities, 'checkpoint': checkpoint, 'conversion': conversion,
        'engram': engram.verify(paths, source, tokens, token_map), 'tokens': tokens,
    })
    print(output / 'model.hf2q.json', output / 'tokens.json')


def heads(oracle, actual, calibration, report, kind, limits):
    draft = kind == 'draft'
    suffix = '.dspark.logits' if draft else '.logits'
    select = lambda row: row['tensor'].endswith('.dspark.logits') == draft
    reference = list(filter(select, calibration['per_position']))
    observed = list(filter(select, report['per_position']))
    require(len(reference) == len(observed) == limits['rows'] == limits['top1_hits_min'], f'{kind} row count')
    rows, blocks = [], []
    for i, (base, row) in enumerate(zip(reference, observed)):
        block, offset = divmod(i, 2 if draft else 1)
        pos = block + int(draft)
        key = f'position.{pos:05d}' + suffix
        require(row['tensor'] == base['tensor'] == key and row['row'] == base['row'] == offset
                and base['kl'] == limits['kl_nats_max'][i]
                and calibration['floating'][key]['bf16_rounding_units'] == limits['logits_units_max'][block],
                f'B6 {kind} alignment: {key} row {offset}')
        expected = oracle[key].view(-1, 64)[offset].argmax().item()
        got = actual[key].view(-1, 64)[offset].argmax().item()
        rows.append({**row, 'reference_top1': expected, 'candidate_top1': got, 'kl_nats_max': base['kl'],
                     'passed': expected == got and math.isfinite(row['kl']) and row['kl'] <= base['kl']})
        if offset:
            continue
        item = {'tensor': key, 'logits': report['floating'][key], 'limits': calibration['floating'][key]}
        if draft:
            prefix = key.removesuffix('logits')
            confidence = prefix + 'confidence'
            caps = calibration['floating'][confidence]
            require(caps['bf16_rounding_units'] == limits['confidence_units_max'][block]
                    and caps['max_absolute_error'] == limits['confidence_abs_max'][block], f'B6 {confidence}')
            item.update(confidence=report['floating'][confidence], confidence_limits=caps,
                        reference_ids=oracle[prefix + 'ids'][0].tolist(), candidate_ids=actual[prefix + 'ids'][0].tolist())
        blocks.append(item)
    return {'rows': rows, 'blocks': blocks, 'top1_hits': sum(r['top1_agrees'] for r in rows),
            'passed': all(r['passed'] for r in rows)}


def compare_route(route, oracle, actual, files, calibration, limits):
    # Exact routing and one-to-one expert membership are stricter than B6's
    # conditional allowance. Still report both directions if a route diverges.
    report = evidence.calibrate(oracle, actual)
    topology = report['topology_disagreements']
    result = {'files': files, 'tensors': len(actual), 'accounting': report['accounting'],
              'topology': topology, 'passed': False}
    if topology['shape_or_dtype_disagreements'] or any(not evidence.conditional_expert_diagnostic(k)
            for side in ('baseline_only', 'perturbed_only') for k in topology[side]):
        return result
    failures, changed = {}, {}
    for kind, fields in [('floating', ('bf16_rounding_units', 'max_absolute_error')),
                         ('encoded', ('different_bytes',)), ('decisions', ('different_elements',))]:
        for key, metrics in report[kind].items():
            require(all(math.isfinite(v) for v in metrics.values()), f'{route}: nonfinite {key}: {metrics}')
            if not any(metrics[f] for f in fields):
                continue
            changed[key] = metrics
            caps = calibration[kind].get(key, {})  # baseline-only experts must match exactly
            if kind == 'decisions' or any(metrics[f] > caps.get(f, 0) for f in fields):
                failures[key] = {'actual': metrics, 'limits': caps}
                if kind == 'decisions':
                    failures[key].update(reference=oracle[key].tolist(), candidate=actual[key].tolist(), exact=True)
    encoded = sum(m['different_bytes'] for m in report['encoded'].values())
    if encoded > limits['changed_encoded_bytes_max']:
        failures['changed_encoded_bytes'] = {'actual': encoded, 'limit': limits['changed_encoded_bytes_max']}
    for name in ('target', 'draft'):
        result[name] = heads(oracle, actual, calibration, report, name, limits[name])
    result.update(changed=changed, changed_encoded_bytes=encoded, failures=failures,
                  passed=not any(topology.values()) and not failures and result['target']['passed'] and result['draft']['passed'])
    return result


def compare(output, source, identities, token_map, tokens, oracle, limits, calibration):
    provenance = output / 'provenance.json'
    prep = load(provenance.read_bytes())
    ids = load((output / 'tokens.json').read_bytes())
    require(prep['schema'] == FIXTURE and prep['inputs'] == identities and prep['tokens'] == tokens == ids
            and all(type(i) is int for i in ids) and prep['checkpoint']['token_map'] == token_map
            and prep['checkpoint']['files'] == file_inventory(output / 'checkpoint'), 'fixture inputs changed')
    model, _ = dspark_fixture.model_identity(output, dspark_fixture.bias_aliases(source))
    require(prep['conversion']['model'] == model, 'converted publication changed')
    expected = {f'{route}-draft-{pos}.safetensors' for route in ROUTES for pos in range(8)}
    for route, chunks in ROUTES.items():
        start = 0
        for rows in chunks:
            expected.add(f'{route}-{start}.safetensors')
            start += rows
    found = {p.name for p in output.glob('*.safetensors')}
    require(found == expected, f'capture membership: missing={sorted(expected-found)}, extra={sorted(found-expected)}')
    routes = {}
    for route, chunks in ROUTES.items():
        actual, files = dspark_inventory.capture(output, route, chunks)
        routes[route] = compare_route(route, oracle, actual, files, calibration, limits)
        del actual
    return {'schema': 'hf2q.adr066-d2-dspark-trace.v1', 'scope': 'B6 synthetic text and DSpark full-forward only',
            'inputs': identities, 'environment': runner.environment(), 'tokens': tokens, 'chunks': CHUNKS,
            'provenance_sha256': digest(provenance), 'model': model, 'seed_only_position': 0,
            'derived': ['G4 pair pre-norm and logical cache/index offsets', 'draft main window and temporary block indices',
                        'routed expert bundles from ordered gate IDs'],
            'routes': routes, 'passed': all(result['passed'] for result in routes.values())}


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
    source, identities, token_map, tokens, oracle, limits, calibration = inputs(args.proof)
    if args.action == 'prepare':
        prepare(args.output, args.hf2q, source, identities, token_map, tokens)
        return 0
    result = compare(args.output, source, identities, token_map, tokens, oracle, limits, calibration)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())

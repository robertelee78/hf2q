#!/usr/bin/env python3
"""Freeze a local ADR-066 D4 campaign for adr065_campaign.py. No engine launch."""
import argparse
import json
import os
from pathlib import Path

import adr065_campaign as driver
import deepseek41_approval
import q5_admission
import q5_artifacts
import q5_calibration
import q5_sandbox_proof
from quality_campaign import require

CASE = Path('scripts/four_agent/q5_cases/deepseek41.json')
FAMILY = 'deepseek41'
MODE = 'HF2Q_DEEPSEEK41_SPECULATION'


def pin(path):
    return {'path': str(path), 'sha256': q5_artifacts.sha256(path)}


def campaign(args):
    template, proof = args.template, args.sandbox_proof
    client = deepseek41_approval.run('check', args.authorization, proof, template)
    cargo = Path(client['HF2Q_Q5_CARGO'])
    measured = q5_calibration.load_json(proof)
    actual = q5_sandbox_proof.identity(cargo, Path(measured['sdk_root']))
    require(all(measured.get(k) == v for k, v in actual.items()), 'refresh the sandbox proof for this host')
    control = q5_calibration.load_json(args.negative_control)
    q5_admission.negative_control_latency(control)
    require(control['supervisor_source_bindings'] == q5_calibration.source_bindings() and
            control['supervisor_sources'] == q5_calibration.supervisor_sources(), 'refresh Q5 negative control')
    case_path, case = driver.read_case(driver.REPO / CASE)
    artifact = q5_artifacts.artifact_identity(str(args.model), case['variables']['MODEL_SHA256'])
    q5_artifacts.require_deepseek41_identity(artifact)
    receipt = q5_calibration.load_json(args.build_receipt)
    binary = Path(receipt['binary'])
    require(receipt['schema'] == driver.BUILD_RECEIPT_SCHEMA and pin(binary)['sha256'] == receipt['sha256']
            and binary.stat().st_size == receipt['bytes'], 'binary differs from build receipt')
    b1, source = driver.load_campaign()
    blocks = b1['design']['ab_block_count']['default']
    workloads = ['n4']
    # D4 is a four-agent decision. DSpark also engages with one active slot;
    # this run cannot qualify a solo or a mixed-phase default.
    execution = {'cooldown_seconds': b1['execution']['cooldown_seconds'], 'retry_allowance_attempts': 0}
    counts = {w: blocks for w in workloads}
    execution['budget'] = {key: driver.budget(counts, arms, 0)
                           for key, arms in [('baseline', ['A']), ('ab', ['A', 'B'])]}
    baseline = {'kind': 'served-build', 'label': 'Flash-1214 served, DSpark off',
                'binary': {'source_commit': receipt['source'], 'sha256': receipt['sha256'],
                           'bytes': receipt['bytes'], 'path': str(binary), 'build_receipt': pin(args.build_receipt)},
                'native': {'version': receipt['native_version'], 'checksum': receipt['native_checksum']},
                'toolchain': {k: receipt[k] for k in ('rustc_release', 'rustc_commit_hash')}}
    family = {'artifact': {k: artifact[k] for k in ('path', 'bytes', 'sha256', 'split')},
              'q5_case': {'path': str(CASE), 'sha256': q5_artifacts.sha256(case_path)},
              'client_approval_template': pin(template), 'ab_blocks': blocks,
              'run_seconds_estimate': [180, 480]}
    case['serve']['env'][MODE] = 'dspark'
    return {'schema': driver.CAMPAIGN_SCHEMA, 'story': 'ADR-066 D4', 'roots': {}, 'baseline': baseline,
            'run_order': [FAMILY], 'families': {FAMILY: family}, 'workloads': {'order': workloads},
            'environment': {'CARGO': str(cargo), 'cargo_sha256': q5_artifacts.sha256(cargo),
                            'TOOLCHAIN': client['HF2Q_Q5_TOOLCHAIN'], 'sandbox_proof': pin(proof),
                            'negative_control_receipt': pin(args.negative_control)},
            'design_source': source, 'design': b1['design'], 'execution': execution,
            'baseline_campaign': {'runs_per_stage': counts}}, case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('authorization', 'template', 'sandbox-proof', 'negative-control', 'build-receipt', 'model', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    for name, value in vars(args).items():
        setattr(args, name, value.absolute())
    require(not q5_calibration.inside_git(args.output.parent), 'keep host-bound inputs outside Git')
    doc, case = campaign(args)
    args.output.mkdir(mode=0o700)
    for name, data in [('campaign.json', doc), ('dspark.json', case)]:
        path = args.output / name
        with path.open('x') as stream:
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write('\n')
        print(json.dumps(pin(path)))


if __name__ == '__main__':
    main()

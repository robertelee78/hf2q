#!/usr/bin/env python3
"""Replay B3 reference decisions: python3 scripts/four_agent/adr069_gates.py CALIBRATION.json

For a new calibration file, redirect adr069_calibrate.py stdout without
reformatting. Run at the trusted freeze, NOT from an unreviewed candidate.
This is a comparison contract, not proof that a candidate or workload passed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / 'scripts/fixtures/adr069-gates.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load():
    plan = json.loads(FREEZE.read_bytes())
    for name, expected in plan['inputs_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError('frozen input changed: ' + name)
    runtime = json.loads((ROOT / 'docs/research/adr069-reference-runtime-receipt.json').read_bytes())
    target = runtime['host']['predeclared_qualification_target'].copy()
    del target['qualification']
    if target != plan['host']['required']:
        raise ValueError('B1 qualification envelope changed')
    return plan


def numerical(row, limits):
    n, changes = row['rows'], row['top1_changes']
    if type(n) is not int or n <= 0 or type(changes) is not int or not 0 <= changes <= n:
        raise ValueError('invalid top1 counts')
    violations = []
    for key, limit in limits.items():
        value = changes / n if key == 'top1_fraction' else row[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= limit:
            violations.append(key)
    if row['mean_kl'] > row['max_kl']:
        raise ValueError('inconsistent KL evidence')
    return violations


def check_prefix(cached, lcp, prompt, treatment, slack):
    if not all(type(x) is int for x in (cached, lcp, prompt)) or not 0 <= cached <= lcp <= prompt:
        raise ValueError('invalid per-turn prefix evidence')
    if treatment == 'cold':
        return cached == 0
    if treatment not in ('append', 'disk_restore'):
        raise ValueError('unknown cache treatment')
    return cached > 0 and cached >= lcp - slack


def replay(path):
    frozen = load()['numerical']
    if digest(path) != frozen['calibration_sha256']:
        raise ValueError('calibration inputs or outputs changed')
    calibration = json.loads(path.read_bytes())
    modes = {'self': 'same_mode', 'bf16': 'bf16_vs_f32', 'q8_0': 'Q8_0', 'q4_K': 'Q4_K_M'}
    return {head: {case: numerical(rows[case], frozen['limits'][mode]) for case, mode in modes.items()}
            for head, rows in calibration['perturbation'].items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    args = parser.parse_args()
    print(json.dumps({'freeze_sha256': digest(FREEZE), 'violations': replay(args.calibration)}))

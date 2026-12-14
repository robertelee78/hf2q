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
import re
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


def diagnostic_norm(policy, domain, mode, site, metric, value):
    """Only a finite BF16/F32 norm at a known internal site is report-only."""
    rule = policy['intermediate_norms']
    return (mode == rule['diagnostic_mode'] and metric in rule['metrics']
            and type(value) in (int, float) and math.isfinite(value) and value >= 0
            and re.fullmatch(rule['sites'][domain], site) is not None)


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


def panel_limits(control, mode, policy):
    """Control is the paired reference drift, never a candidate observation."""
    panel = policy['real_panel']
    if numerical(control, panel['caps']) or control['rows'] < panel['min_rows']:
        raise ValueError('unqualified reference panel')
    limits = {}
    for metric, maximum in panel['caps'].items():
        value = (control['top1_changes'] / control['rows'] if metric == 'top1_fraction'
                 else control[metric])
        limits[metric] = min(maximum, value * panel['factor'][mode])
    if mode == 'same_mode':
        limits['top1_fraction'] = 0
    return limits


def compare_panel(control, candidate, mode):
    """Both observations must come from the very same externally sealed row set."""
    if (control['rows'] != candidate['rows'] or not control['panel_sha256']
            or control['panel_sha256'] != candidate['panel_sha256']):
        raise ValueError('mismatched panel')
    return numerical(candidate, panel_limits(control, mode, load()['numerical']))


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

#!/usr/bin/env python3
"""C3 developer report. A probe can falsify a route, never qualify one.

Before converting any profile, run the ignored c3_freeze_control test with
HF2Q_INKLING_C2 set to the verified bundle and HF2Q_INKLING_C3_DIR set to a
new ROOT path. Pin the printed control and imatrix SHA-256 values. The separate
c3_freeze_imatrix test suffices for conversion alone, not for this comparison.

Run at the trusted freeze. ROOT contains control.json, imatrix.json, logits.f32le,
NAME.c3.gguf, NAME.conversion.json and NAME/{probe.json,logits.f32le}.
Optional reviewer plan JSON: {seal, merge_ns, c2, overlay_sha256, cells}, where
cells maps precommitted cell SHA256 to B3 expected arm plans plus a panel key.
PACKETS/<cell>.json contains independently checked B3 raw evidence; each run
also needs target_sha256 (C2 text identity or the exact dependent GGUF digest).
This cannot certify corpus completeness, review, host admission or H arithmetic.
"""
import argparse
import hashlib
import json
import math
import re
import statistics
import struct
from pathlib import Path

from adr070_gates import decide, load, numerical, require

PROFILES = ('Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M')
CONTROL = 'inkling2-a566b244-pdecode-t-eager-cpu-v1'
BUNDLE = 'inkling2-source-bundle-v2'
OVERLAY = 'experimental C3 GGML F32 mv/mv_id on C2 activations; BF16 producer boundaries; no H activation claim'
VOCAB = 200058
PROBE = [200000, 200004, 69, 7, 16, 8, 200010, 200001, 200004, 16]


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    require(expected is None or hashlib.sha256(raw).hexdigest() == expected, 'changed ' + path.name)
    return json.loads(raw)


def metrics(a, b):
    require(len(a) == len(b) and a and all(map(math.isfinite, a)) and all(map(math.isfinite, b)),
            'bad logit row')
    ax, bx = max(a), max(b)
    require(max(abs(min(a)), abs(min(b)), ax, bx) <= 30, 'wrong softcap')
    # F64 full-vocabulary T=1 KL. Ties use the first index.
    z = math.fsum(math.exp(x - ax) for x in a)
    w = math.fsum(math.exp(x - bx) for x in b)
    kl = math.fsum(math.exp(x - ax) * ((x - ax) - (y - bx)) for x, y in zip(a, b)) / z + math.log(w/z)
    norm = math.sqrt(math.fsum(x*x for x in a))
    error = math.sqrt(math.fsum((x-y)**2 for x, y in zip(a, b)))
    peak = max(map(abs, a))
    delta = max(abs(x-y) for x, y in zip(a, b))
    require(norm or not error, 'nonzero output against zero reference')
    return dict(kl=max(0., kl), relative_l2=error/norm if norm else 0.,
                relative_peak=delta/peak if peak else 0., reference=a.index(ax), candidate=b.index(bx))


def compare(root, name, control, probe, limits):
    paths = root / 'logits.f32le', root / name / 'logits.f32le'
    row = struct.Struct(f'<{VOCAB}f')
    for path, evidence in zip(paths, (control, probe)):
        require(path.stat().st_size == row.size * len(PROBE) and digest(path) == evidence['logits_sha256'],
                'wrong logit extent or digest')
    with paths[0].open('rb') as a, paths[1].open('rb') as b:
        rows = [metrics(row.unpack(a.read(row.size)), row.unpack(b.read(row.size))) for _ in PROBE]
    require([r['reference'] for r in rows] == control['top1'] and
            [r['candidate'] for r in rows] == probe['top1'], 'inconsistent top1')
    sample = dict(rows=len(rows), top1_changes=sum(r['reference'] != r['candidate'] for r in rows),
                  max_kl=max(r['kl'] for r in rows), mean_kl=statistics.mean(r['kl'] for r in rows),
                  relative_l2=max(r['relative_l2'] for r in rows),
                  relative_peak=max(r['relative_peak'] for r in rows))
    return dict(sample=sample, diagnostics=rows, ceiling_crossings=numerical(sample, limits),
                verdict='withheld: diagnostic rows only, not independent 4096-row B3 panels')


def checked_cell(packet, expected, *, seal, cell, merge_ns, c2, overlay):
    for stage in ('aa', 'ab'):
        for pair in packet[stage]:
            for arm in 'AB':
                candidate = stage == 'ab' and arm == 'B'
                require(pair[arm]['target_sha256'] == (overlay if candidate else c2), 'wrong cell artifact')
    # Never skip a losing packet, substitute a denominator or loosen B3.
    outcome = decide(packet, seal=seal, cell=cell, merge_ns=merge_ns, expected=expected)
    peaks = {arm: max(pair[arm]['peak'] for pair in packet['ab']) for arm in 'AB'}
    return dict(outcome, matched_peak_bytes=peaks)


def cells(args, panels, c2, overlay):
    result = {panel: 'withheld: no complete matched evidence' for panel in panels}
    outcomes = {}
    if args.plan is not None:
        require(args.plan_sha256 and args.packets, 'need trusted plan digest and packet directory')
        plan = read(args.plan, args.plan_sha256)
        require(plan['c2'] == c2 and plan['overlay_sha256'] == overlay and plan['seal'] == args.seal,
                'unmatched cell plan')
        for key, expected in plan['cells'].items():
            panel = expected['panel']
            require(panel in panels and re.fullmatch('[a-f0-9]{64}', key), 'invalid cell or panel')
            try:
                packet = read(args.packets / (key + '.json'))
                outcome = checked_cell(packet, expected, seal=args.seal, cell=key,
                                       merge_ns=plan['merge_ns'], c2=c2, overlay=overlay)
            except FileNotFoundError:
                outcome = dict(outcome='Withheld', reason='missing packet')
            except (ValueError, TypeError, KeyError) as exc:
                outcome = dict(outcome='Rejected', reason=str(exc))
            outcomes[key] = dict(outcome, panel=panel)
        for panel in panels:
            selected = [r['outcome'] for r in outcomes.values() if r['panel'] == panel]
            if selected:
                result[panel] = ('negative or invalid matched cell' if any(s in ('Fail', 'Rejected') for s in selected)
                                 else 'withheld: partial or inconclusive' if any(s != 'Pass' for s in selected)
                                 else 'submitted cells passed; panel coverage unverified')
    withheld = 'withheld: full B3 workload and independent review required'
    rejected = [key for key, row in outcomes.items() if row['outcome'] == 'Rejected']
    failed = [key for key, row in outcomes.items() if row['outcome'] == 'Fail']
    return dict(panels=result, cells=outcomes,
                matched_memory='withheld: rejected cells' if rejected else withheld,
                matched_performance='negative: failed matched cells' if failed else withheld,
                failed_cells=failed, rejected_cells=rejected)


def ratios(e):
    for key in ('reference_l2', 'error_l2', 'reference_peak', 'max_abs', 'rmse'):
        require(math.isfinite(e[key]) and e[key] >= 0, 'invalid value error')
    require(type(e['count']) is int and e['count'] > 0, 'empty error sample')
    return [(e[d] / e[n] if e[n] else (None if e[d] else 0.))
            for d, n in [('error_l2', 'reference_l2'), ('max_abs', 'reference_peak')]]


def errors(probe, conversion, same):
    matrices = conversion['matrices']
    values, scalar = probe['value_error'], probe['same_input_scalar']
    require(len(matrices) == len(values) == 100 and {e['name'] for e in values} == set(matrices),
            'incomplete profile value evidence')
    worst = []
    for item in values:
        shape = matrices[item['name']]['logical']
        require(len(item['by_expert']) == (shape[0] if len(shape) == 3 else 1), 'missing expert error')
        for expert, error in enumerate(item['by_expert']):
            require(error['count'] == shape[-1] * shape[-2], 'wrong logical extent')
            worst.append((error['rmse'], item['name'], expert, ratios(error)))
    violations = []
    physical = [*range(6)] + list(range(6, 18)) * 3 + list(range(18, 24))
    expected = {(f'blk.{layer}.attn_{site}.weight', visit): 1
                for visit, layer in enumerate(physical) for site in ('q', 'k', 'v', 'output')}
    expected.update({(f'blk.{layer}.ffn_down_exps.weight', visit): 8
                     for visit, layer in enumerate(physical) if layer >= 20})
    seen = set()
    for item in scalar:
        key = item['name'], item['logical'], item['expert']
        require(key not in seen and key[0] in matrices, 'unexpected or duplicated scalar evidence')
        seen.add(key)
        shape = matrices[key[0]]['logical']
        require(key[:2] in expected and type(key[2]) is int and
                0 <= key[2] < (shape[0] if len(shape) == 3 else 1), 'wrong visit or expert')
        expected[key[:2]] -= 1
        require(item['error']['count'] == shape[-2], 'incomplete scalar row')
        l2, peak = ratios(item['error'])
        if l2 is None or peak is None or l2 > same['relative_l2'] or peak > same['relative_peak']:
            violations.append(key)
    # Compare only replaced payloads; include every expert and right padding
    # in the installed blocks. This is not a whole-process working set.
    original = replacement = 0
    for matrix in matrices.values():
        shape = matrix['logical']
        original += math.prod(shape)*2 if len(shape) == 2 else math.prod(shape)//32*33
        replacement += matrix['bytes']
    require(not any(expected.values()), 'incomplete scalar diagnostics')
    return dict(worst_rmse_site=max(worst), scalar_ceiling_crossings=violations,
                replaced_c2_payload_bytes=original, resident_replacement_bytes=replacement,
                decoded_values='measured per tensor/expert; no standalone quality threshold',
                graph='negative scalar diagnostic' if violations else 'withheld: one row only')


def placement(row, identity):
    admission = row['admission']
    plan, before = admission['plan'], admission['before']
    observation = row['observed']
    sample = observation['sample']
    # `control` identifies the comparator on BOTH receipts, not the kernel
    # that produced a quantized row. Pin the execution contract separately.
    mode = BUNDLE if row['profile'] == 'inkling2-source-preserved' else OVERLAY
    require(row['control'] == CONTROL and admission['identity'] == identity and admission['arithmetic'] == mode
            and sample['registry'] == before['registry'] == row['registry']
            and not admission['qualified'] and not plan.get('bundled') and plan['slots'] == 1,
            'unmatched placement')
    require(sample['swap_used'] <= before['swap_used'] and observation['swap_growth'] == 0,
            'swap increased')
    for field, delta in [('allocated', 'metal_growth'), ('process_footprint', 'footprint_growth')]:
        require(max(0, sample[field] - before[field]) == observation[delta] <= plan['charge'],
                'inconsistent placement ' + field)
    return dict(arithmetic=mode, context=plan['capacity'], reserved=plan['charge'], weights=plan['owners']['weights'],
                metal_growth=observation['metal_growth'], footprint_growth=observation['footprint_growth'])


def run(args):
    root, name = args.root, args.profile
    frozen = load(args.seal)
    control = read(root / 'control.json', args.control_sha256)
    probe = read(root / name / 'probe.json')
    conversion = read(root / (name + '.conversion.json'))
    overlay = root / (name + '.c3.gguf')
    sha = digest(overlay)
    require(probe['profile'] == name == conversion['profile'] and not conversion['dry_run'] and
            probe['overlay_sha256'] == sha == conversion['overlay_sha256'] and
            probe['control_sha256'] == args.control_sha256 and overlay.stat().st_size == conversion['bytes'],
            'wrong profile or overlay')
    require(control['profile'] == 'inkling2-source-preserved' and len(control['sensitivity']) == len(PROBE)
            and probe['gates_sha256'] == args.seal and probe['probe'] == PROBE and probe['vocabulary'] == VOCAB,
            'unmatched control or probe')
    for key in ('gates_sha256', 'device', 'registry', 'probe', 'vocabulary', 'control', 'c2', 'imatrix_sha256'):
        require(probe[key] == control[key], 'mismatched probe ' + key)
    require(conversion['c2'] == control['c2'] and
            conversion['imatrix_sha256'] == control['imatrix_sha256'] == digest(root / 'imatrix.json'),
            'wrong C2 or frozen calibration')
    diagnostics = []
    for r, identity in ((control, control['c2']), (probe, sha)):
        ns = r['serial_row_ns_excluding_first']
        require(len(ns) == len(PROBE)-1 and all(type(n) is int and n > 0 for n in ns), 'invalid timing')
        diagnostics.append(dict(profile=r['profile'], load_and_verify_ns=r['load_and_verify_ns'],
                                placement=placement(r, identity),
                                serial_teacher_forced_median_ns=statistics.median(ns),
                                process_peak_rss_bytes_including_diagnostics=r['process_peak_rss_bytes_including_diagnostics']))
    require(diagnostics[0]['placement']['context'] == diagnostics[1]['placement']['context'],
            'unmatched context')
    return dict(profile=name, overlay_sha256=sha, c2=control['c2'], imatrix_sha256=control['imatrix_sha256'],
                seal=args.seal, control_sha256=args.control_sha256, qualified=False, source_numeric=False,
                errors=errors(probe, conversion, frozen['numeric']['same']),
                logits=compare(root, name, control, probe, frozen['numeric']['alternate']),
                measurements_not_paired=diagnostics, overlay_disk_bytes=conversion['bytes'],
                **cells(args, frozen['workload']['panels'], control['c2'], sha))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('profile', choices=PROFILES)
    parser.add_argument('--seal', required=True)
    parser.add_argument('--control-sha256', required=True)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--plan-sha256')
    parser.add_argument('--packets', type=Path)
    print(json.dumps(run(parser.parse_args()), indent=2, allow_nan=False))

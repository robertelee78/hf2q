#!/usr/bin/env python3
"""Compare a flat G1 graph trace against the complete sealed B2 control.npz.

The tiny sequence and two isolated H-width visits are diagnostics, not a
full-vocabulary qualification. Retain both raw inputs alongside the report.
"""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np
from safetensors import SafetensorError, safe_open
import torch

from adr069_oracle.evidence import distribution
from adr070_oracle import common, target

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS / 'four_agent'))
import adr070_gates

# Trusted B3 freeze also bound by adr070-draft-authority.json. Never take
# thresholds, a seal, or the diagnostic's reference inventory from a candidate.
SEAL = 'c754aa40f8d50b24e84907ca337be2ece6c7eed57c0d33902077bd948419d36a'
CASES = ('target0', 'target1', 'target2', 'target3', 'target4', 'real11', 'real20')
QUANT = 'amax encoder decoder outer inverse6 error6 inverse4 error4 choose4 scales codes values'.split()
# Causal order, independent of the order of either archive's members.
FIELDS = [
    'visit_pass_slot', 'captures', 'live', 'blocks', 'bank', 'depth', 'messages',
    'attention_inputs', 'attention/query', 'attention/rel', 'history/0', 'history/1',
    'attention/key', 'attention/value', 'cursor', 'offset', 'attention/bias',
    'attention/sink', 'attention/probability', 'attention/gated', 'history/2', 'writer',
    'residual', 'mlp_input', 'moe/router', 'moe/ids', 'moe/weights',
    *('moe/w13/' + name for name in QUANT), 'moe/w2/w13', 'moe/w2/intermediate',
    *('moe/w2/' + name for name in QUANT), 'moe/down', 'moe/accumulated',
    'history/3', 'ffn', 'output', 'logits', 'greedy',
]
ORDER = {field: i for i, field in enumerate(FIELDS)}
F32 = {'depth', 'messages', 'residual', 'moe/router', 'moe/weights', 'moe/accumulated', 'logits'}


def reference(path):
    seal = json.loads((SCRIPTS / 'fixtures/adr070-oracle.json').read_bytes())
    common.compare(seal['visits'], [list(v) for v in target.PLAN], 'visits')
    common.compare(seal['mode'], common.MODE, 'mode')
    tape = np.load(path, allow_pickle=False)
    if not isinstance(tape, np.lib.npyio.NpzFile):
        raise ValueError('expected B2 NPZ archive')
    with tape:
        if len(set(tape.files)) != len(tape.files):
            raise ValueError('duplicate control path')
        arrays = {name: tape[name] for name in tape.files}
    if not all(isinstance(v, np.ndarray) for v in arrays.values()):
        raise ValueError('non-array member in B2 archive')
    # Validate even the non-graph groups (including payload) before filtering.
    common.compare(seal['digests'], common.summary(arrays), 'B2')
    return {k: v for k, v in arrays.items() if k.partition('/')[0] in CASES}


def coordinates(control, path, tap=None):
    case, _, field = path.partition('/')
    if case.startswith('real'):
        position = 3  # B2 seeds three synthetic preceding rows for both H visits.
        logical, cycle, slot = control[case + '/visit_pass_slot'].tolist()
        physical = int(case[4:])
    else:
        position = int(case[6:])
        logical = 48 if tap is None else tap
        if field.startswith('visit'):
            visit, _, field = field.partition('/')
            logical = int(visit[5:7])
        physical, cycle, slot = target.PLAN[logical] if logical < 48 else (None, None, None)
    return dict(path=path, case=case, position=position, logical=logical, physical=physical,
                **{'pass': cycle}, cache_slot=slot, tap=tap, field=field)


def provenance(case, field):
    if case.startswith('target'):
        return 'tiny graph'
    if field in ('attention/bias', 'attention/probability'):
        return 'diagnostic reconstruction of fused attention'
    if field in ('writer', 'ffn'):
        return 'native diagnostic dispatch'
    if field.startswith(('moe/w13/', 'moe/w2/')):
        name = field.rsplit('/', 1)[1]
        if name == 'values':
            return 'decode of native activation planes'
        if name in QUANT and name not in ('outer', 'scales', 'codes'):
            return 'diagnostic reconstruction from native BF16 input'
    return 'H-width graph'


def category(field, ref):
    if ref.dtype.kind in 'biu':
        return 'integer'
    if field.startswith(('moe/w13/', 'moe/w2/')) and field.rsplit('/', 1)[1] in QUANT:
        return 'quantizer'
    return 'F32' if field in F32 else 'BF16'


def witness(mask, ref, got, prefix):
    coord = tuple(map(int, np.unravel_index(int(mask.argmax()), ref.shape)))
    result = {'index': [*prefix, *coord]}
    for name, array in (('reference', ref), ('candidate', got)):
        value = array[coord].item()
        result[name] = value if math.isfinite(value) else str(value)
        if array.dtype == np.float32:
            result[name + '_bits'] = f'{array.view(np.uint32)[coord]:08x}'
    return result


def errors(ref, got):
    x = ref.astype(np.float64)
    delta = np.abs(np.subtract(got, x))
    peak, norm = float(np.abs(x).max()), float(np.linalg.norm(x))
    maximum, size = float(delta.max()), float(np.linalg.norm(delta))
    # A zero denominator is not epsilon-clamped. Null means unbounded error.
    return dict(max_abs=maximum, rms=size / math.sqrt(ref.size),
                relative_l2=size / norm if norm else (None if size else 0.),
                relative_peak=maximum / peak if peak else (None if maximum else 0.))


def selection(scores, k):
    ids = torch.argsort(scores, descending=True, stable=True)[:k + 1]
    gaps = scores[ids[:-1]].double() - scores[ids[1:]].double()
    return ids[:k].tolist(), float(gaps[-1]), float(gaps.min())


def decisions(row, ref, got, values, failures, biases=None):
    router = row['field'] == 'moe/router'
    k = 8 if router else 1
    key = row['path'].rsplit('/', 1)[0] + ('/ids' if router else '/greedy')
    x, y = torch.from_numpy(ref), torch.from_numpy(got)
    if router:
        # B2 records pre-sigmoid logits, not corrected selection scores.
        bias = (biases[row['physical']] if biases is not None else
                common.Weights('physical' + str(row['physical']))('bias', ref.size, scale=.1, f32=True))
        x, y = x.sigmoid() + bias, y.sigmoid() + bias
    else:
        stats = distribution(x[None], y[None])
        if not all(math.isfinite(v) for v in stats.values()):
            failures.append('nonfinite KL')
        else:
            row.update(stats, top1_fraction=stats['top1_changes'])
    row['changed_scores'] = int(torch.count_nonzero(x != y))
    ids, margin, gap = selection(x, k)
    actual, other_margin, other_gap = selection(y, k)
    row.update(reference_selection=ids, candidate_selection=actual,
               reference_margin=margin, candidate_margin=other_margin,
               reference_min_gap=gap, candidate_min_gap=other_gap)
    if ids != actual:
        failures.append('changed selection')
    if key in values and values[key].reshape(-1).tolist() != actual:
        failures.append('decision inconsistent with candidate scores')


def measure(row, ref, got, values, limits, prefix=(), biases=None):
    integer = row['category'] == 'integer'
    # Do not cast widened integers back to bytes/bools: 256 is not zero.
    diff = (ref != got) if integer else (ref.view(np.uint32) != got.view(np.uint32))
    changed = int(np.count_nonzero(diff))
    row.update(changed=changed, bitwise=not changed)
    if changed:
        row['first_difference'] = witness(diff, ref, got, prefix)
    failures = []
    if integer:
        if changed:
            failures.append('integer decision')
    else:
        zero = diff & (ref == 0) & (got == 0)
        row['signed_zero_changes'] = int(np.count_nonzero(zero))
        if row['signed_zero_changes']:
            row['first_signed_zero'] = witness(zero, ref, got, prefix)
        bad = ~np.isfinite(got) | ~np.isfinite(ref)
        if bad.any():
            row['first_nonfinite'] = witness(bad, ref, got, prefix)
            failures.append('nonfinite')
        else:
            row.update(errors(ref, got) if changed else
                       dict(max_abs=0., rms=0., relative_l2=0., relative_peak=0.))
            if changed and row['category'] == 'quantizer':
                failures.append('quantizer bit mismatch')
            if row['category'] == 'BF16' and (got.view(np.uint32) & 0xffff).any():
                failures.append('missing BF16 rounding')
            if row['field'] in ('moe/router', 'logits'):
                decisions(row, ref, got, values, failures, biases)
    for mode in ('same', 'alternate'):
        violations = [name for name, ceiling in limits[mode].items()
                      if name in row and (row[name] is None or not 0 <= row[name] <= ceiling)]
        row[mode + '_violations'] = failures + violations
    if row['same_violations']:
        row['classification'] = 'fail' if row['alternate_violations'] else 'alternate_only'
    else:
        row['classification'] = 'within_same' if changed else 'bitwise'


def compare_sites(control, candidate, limits, biases=None):
    values, invalid = {}, {}
    keys = set(candidate.keys())
    for path, ref in control.items():
        dtype = 'F32' if ref.dtype == np.float32 else 'I64'
        if path not in keys:
            invalid[path] = 'missing'
            continue
        tensor = candidate.get_slice(path)
        shape, actual = tensor.get_shape(), tensor.get_dtype()
        if shape != [ref.size] or actual != dtype:
            invalid[path] = f'expected flat {dtype}[{ref.size}], got {actual}{shape}'
            continue
        values[path] = candidate.get_tensor(path).reshape(ref.shape)

    rows = []
    for path, ref in control.items():
        # Taps are distinct B3 sites; a large earlier tap cannot mask terminal drift.
        captures = path.endswith('/captures')
        for i, tap in enumerate(target.TAPS if captures else (None,)):
            row = coordinates(control, path, tap)
            row.update(shape=list(ref.shape), dtype=ref.dtype.str,
                       category=category(row['field'], ref),
                       provenance=provenance(row['case'], row['field']))
            if path in invalid:
                row.update(classification='invalid', error=invalid[path])
            elif captures:
                measure(row, ref[i], values[path][i], values, limits, (i,))
            else:
                measure(row, ref, values[path], values, limits, biases=biases)
            rows.append(row)
    rows.sort(key=lambda r: (CASES.index(r['case']), r['logical'], ORDER[r['field']]))
    rows.extend(dict(path=name, classification='invalid', error='unexpected')
                for name in sorted(keys - control.keys()))
    return rows


def summarize(rows):
    counts = Counter(r['classification'] for r in rows)
    failed = next((r for r in rows if r['classification'] not in ('bitwise', 'within_same')), None)
    difference = next((r for r in rows if r.get('bitwise') is False), None)
    summary = dict(classifications=dict(counts), first_failure=failed, first_difference=difference,
                   signed_zero_changes=sum(r.get('signed_zero_changes', 0) for r in rows),
                   bitwise=bool(rows) and counts['bitwise'] == len(rows),
                   passed=bool(rows) and failed is None)
    for field, name in (('moe/router', 'routing'), ('logits', 'greedy')):
        sites = [r for r in rows if r.get('field') == field and 'reference_margin' in r]
        if sites:
            summary[name] = dict(rows=len(sites), changed_score_rows=sum(r['changed_scores'] > 0 for r in sites),
                                 min_reference_margin=min(r['reference_margin'] for r in sites),
                                 min_candidate_margin=min(r['candidate_margin'] for r in sites))
            if field == 'logits' and all('max_kl' in r for r in sites):
                changes = sum(r['top1_changes'] for r in sites)
                summary[name].update(mean_kl=math.fsum(r['mean_kl'] for r in sites) / len(sites),
                                     max_kl=max(r['max_kl'] for r in sites),
                                     top1_changes=changes, top1_fraction=changes / len(sites))
    return summary


def report(control, candidate, out, *, checkpoint=None):
    out.mkdir(parents=True, exist_ok=True)
    raw = {kind: {'path': str(path.resolve())} for kind, path in
           (('control', control), ('candidate', candidate))}
    result = dict(schema='hf2q.adr070.g1.v1', mode=common.MODE, source_numeric=False,
                  b3_qualified=False, scope='B2 tiny sequence and isolated H-width layers only',
                  b3_sha256=SEAL, raw=raw, passed=False, bitwise=False, sites=[])
    if checkpoint is not None:
        result['scope'] = 'H checkpoint layers 11 and 20 with B2 prefix state'
        raw['checkpoint'] = {'path': str(checkpoint.resolve())}
    try:
        for entry in raw.values():
            with Path(entry['path']).open('rb') as stream:
                entry['sha256'] = file_digest(stream, 'sha256').hexdigest()
        policy = adr070_gates.load(SEAL)
        result['limits'] = {mode: policy['numeric'][mode] for mode in ('same', 'alternate')}
        result['oracle_sha256'] = policy['inputs_sha256']['scripts/fixtures/adr070-oracle.json']
        expected = reference(control)
        biases = None
        if checkpoint is not None:
            from adr070_graph_checkpoint import replay
            expected, biases = replay(checkpoint, raw['checkpoint']['sha256'])
            path = out / 'checkpoint-control.npz'
            with path.open('xb') as stream:
                np.savez(stream, **expected)
            with path.open('rb') as stream:
                raw['checkpoint_control'] = dict(path=str(path.resolve()), sha256=file_digest(stream, 'sha256').hexdigest())
        with safe_open(candidate, framework='np') as trace:
            result['sites'] = compare_sites(expected, trace, result['limits'], biases)
        result.update(summarize(result['sites']))
    except (OSError, BadZipFile, EOFError, SafetensorError, ValueError) as error:
        result['error'] = str(error)
    with (out / 'sites.csv').open('x', newline='') as stream:
        keys = dict.fromkeys(['path', 'classification'])
        for row in result['sites']:
            keys.update(dict.fromkeys(row))
        writer = csv.DictWriter(stream, fieldnames=list(keys))
        writer.writeheader()
        for row in result['sites']:
            writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
    with (out / 'report.json').open('x') as stream:
        json.dump(result, stream, allow_nan=False)
        stream.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('out', type=Path, help='directory without an existing report.json or sites.csv')
    parser.add_argument('--checkpoint', type=Path, help='pinned H safetensors for independent real-layer replay')
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = report(args.control, args.candidate, args.out, checkpoint=args.checkpoint)
    print(json.dumps({k: v for k, v in result.items() if k != 'sites'}, indent=2, allow_nan=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())

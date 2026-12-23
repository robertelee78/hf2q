#!/usr/bin/env python3
"""G2 offline proof (B2 Python environment, no model load).

python3 -B scripts/test_adr069_forward.py --reference "$B2/b" --candidate "$CAPTURES" --output "$REPORT"
python3 -B -m unittest discover -s scripts -p test_adr069_forward.py

Output must be new. Only a full, clean comparison exits zero. --tiny-only is
diagnostic, never a substitute for real-width isolated sites. Neither scope
qualifies a full-model panel or an MTP forward pass.
Full runs also require native.{serial,split,prefill}.safetensors from
real_continuations. These use B3 isolated-site limits, not real-panel
qualification. The final nine queries of the long probe follow 2045 KV rows.
sites.csv separates finite cross-precision intermediate threshold breaches
from blocking violations. Same-mode checks and final outputs remain mandatory.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import safetensors
from safetensors.torch import load
import torch

from adr069_oracle import controls, evidence, reference
from adr069_synthetic_oracle import external
from four_agent import adr069_gates as gates
from four_agent.adr069_precision import diagnostic_norm

REVIEW = reference.RECIPE.with_name('adr069-oracle-review.json')
FREEZE_MERGE = '54bd98ffe7ea819c2768dbd73764facb79f86fd2'
FREEZE_SHA256 = 'ddd0e06c50505553c87cc12b0cb47d511f8211707f7c45222600f094d1bbf613'
MODES = ('bf16', 'f32')
SCHEDULES = ('serial', 'split', 'prefill')
NATIVE_ROWS = 9
LONG_PREFIX = 2045
SAME = 'same_mode'
ROUNDING = 'bf16_vs_f32'


def target_site(case, name):
    if case == 'real':
        return name in ('positions', 'head.ids') or name.startswith(
            ('1.', '3.', 'cache.1.', 'cache.3.', 'target.', 'qsa.'))
    return name == 'mtp.capture' or not (name.startswith(('mtp.', 'tap.')) or
                                        name.startswith('cache.') and '.mtp.' in name)


def capture(root, case, digests, seal=None):
    name = case + '.safetensors'
    data = (root / name).read_bytes()
    digests[name] = hashlib.sha256(data).hexdigest()
    if seal is not None and digests[name] != seal[name]:
        raise ValueError('not the reviewed B2 artifact: ' + name)
    return load(data)


def unpack(expected, flat, issues):
    """Validate the wire format before restoring shapes from the sealed case."""
    actual = {}
    for key in sorted(flat.keys() - expected.keys()):
        issues.append('unexpected: ' + key)
    for key, ref in expected.items():
        value = flat.get(key)
        dtype = torch.float32 if ref.is_floating_point() else torch.int64
        if value is None:
            issues.append('missing: ' + key)
            continue
        if value.dtype != dtype or value.shape != (ref.numel(),):
            issues.append(f'{key}: expected flat {dtype}[{ref.numel()}], got {value.dtype}{list(value.shape)}')
            continue
        if value.is_floating_point():
            finite = value.isfinite()
            if not finite.all():
                i = int(finite.int().argmin())
                issues.append(f'{key}[{i}]: nonfinite {float(value[i])}')
                continue
            if ref.dtype == torch.bfloat16 and not torch.equal(value, value.bfloat16().float()):
                issues.append(key + ': not losslessly widened BF16')
        actual[key] = value.view(ref.shape)
    return actual


def boundaries(ref, actual, issues):
    # Arithmetic error is measured separately. These are identities WITHIN
    # the capture; a small reference-relative error cannot excuse a wrong tap.
    if {'1.input', '1.ple', '1.attn.input'} <= actual.keys():
        added = (actual['1.input'] + actual['1.ple']).to(ref['1.attn.input'].dtype).float()
        if not torch.equal(added, actual['1.attn.input']):
            issues.append('1.attn.input: not the rounded PLE addition')
    if {'mtp.capture', '3.post'} <= actual.keys() and not torch.equal(actual['mtp.capture'], actual['3.post']):
        issues.append('mtp.capture: not the pre-collapse handoff')
    if 'qsa.weights' in actual and actual['qsa.weights'].triu(1).any():
        issues.append('qsa.weights: noncausal attention')
    if {'3.counts', '3.scores'} <= actual.keys():
        scores = actual['3.scores']
        invisible = torch.arange(scores.size(-1)) >= actual['3.counts'].unsqueeze(-1) // 4
        if scores[invisible].any():
            issues.append('3.scores: nonzero masked group')


def metrics(ref, test):
    """Compare widened bits even when norms pass. Integer examples stay I64."""
    x, y = ref.flatten(), test.flatten()
    if not x.is_floating_point():
        changed = x != y
        i = int(changed.int().argmax())
        return dict(elements=x.numel(), changed=int(changed.sum()), example_index=i,
                    expected=int(x[i]), observed=int(y[i]))
    x, y = x.float(), y.float()
    changed = x.view(torch.int32) != y.view(torch.int32)
    x64 = x.double()
    error = (x64 - y).abs_()
    i = int(error.argmax()) if error.any() else int(changed.int().argmax())
    result = dict(elements=x.numel(), changed=int(changed.sum()), example_index=i,
                  expected=float(x[i]), observed=float(y[i]))
    for name, denominator, numerator in (('l2', float(x64.norm()), float(error.norm())),
                                         ('peak', float(x64.abs().max()), float(error[i]))):
        result['reference_' + name] = denominator
        result['absolute_' + name] = numerator
        # Null means undefined relative error, never an omitted or passing cell.
        result['relative_' + name] = numerator / denominator if denominator else (None if numerator else 0.)
    return result


def ranked(scores, k, head):
    if head:
        # topk is safe for the margin, not for choosing among tied IDs.
        top = scores.topk(2).values
        return [int(scores.argmax())], float(top[0]) - float(top[1])
    order = controls.ranked(scores.tolist(), k + 1)
    margin = None if len(order) <= k else float(scores[order[k-1]]) - float(scores[order[k]])
    return order[:k], margin


def decisions(key, left, right):
    """Reconstruct each arm's decisions from its own scores, before comparing.

    G2 is one unpadded sequence. Counts are exact controls, not authority for
    introducing a new mask. The real one-token block has no competitive scores.
    """
    prefix, _, kind = key.rpartition('.')
    head, qsa = kind == 'top1', kind == 'indices'
    source = 'logits' if head else prefix + ('.scores' if qsa else '.router')
    if source not in left or source not in right:
        return
    a, b = left[source].float(), right[source].float()
    if kind == 'experts':
        a, b = a.softmax(-1), b.softmax(-1)  # T ranks the F32 probabilities
    n = a.size(-2)
    x, y = left[key].reshape(n, -1), right[key].reshape(n, -1)
    k = x.size(1)
    if qsa:
        budget = k - 3
        history = LONG_PREFIX if prefix == 'long' else 0
        counts = torch.arange(history + n + 1)[None]
        physical_a, physical_b = (controls.physical(s, counts, budget)[0] for s in (a, b))
        k = budget // 4
    for row, (u, v) in enumerate(zip(a.reshape(n, -1), b.reshape(n, -1), strict=True)):
        if qsa:
            visible = (history + row + 1) // 4
            u, v = u[:visible], v[:visible]
        ids, margin = ranked(u, k, head)
        other, observed_margin = ranked(v, k, head)
        expected = physical_a[row].tolist() if qsa else ids
        canonical = physical_b[row].tolist() if qsa else other
        before, after = x[row].tolist(), y[row].tolist()
        changed = before != after
        peak = float((u.double() - v).abs().max()) if u.numel() else 0.
        # Any changed membership must cross the cutoff within the row's
        # two-sided score error. Canonical re-ranking also checks every order
        # change, tie, invalid slot and physical tail, not merely the top-k set.
        membership = set(ids) != set(other)
        outside = changed and (peak == 0 or (membership and margin is not None and margin > 2 * peak))
        item = dict(row=row, expected=before, observed=after, changed=changed,
                    reference_canonical=before == expected, test_canonical=after == canonical,
                    missing_overlap=outside, score_peak=peak, membership_changed=membership)
        for label, gap in (('reference', margin), ('test', observed_margin)):
            item[label + '_margin'] = gap
            item[label + '_tie'] = gap == 0
            item[label + '_within_1e-4'] = gap is not None and gap <= 1e-4
        yield item


def measure(key, left, right, limits, decision_rows):
    ref = left[key]
    stats = metrics(ref, right[key])
    reasons = []
    if ref.is_floating_point():
        if key == '1.ngrams' and stats['changed']:
            reasons.append('exact PLE gather')
        if key == 'logits':
            # Do not trust the captured top1 IDs for KL or mismatch counts.
            # Measure the full distribution even if that control is missing.
            vocab = ref.size(-1)
            rows = []
            pairs = zip(ref.reshape(-1, vocab), right[key].reshape(-1, vocab), strict=True)
            for i, (u, v) in enumerate(pairs):
                result = evidence.distribution(u, v)
                kl = result['mean_kl']
                rows.append(dict(row=i, kl=kl if math.isfinite(kl) else None,
                                 argmax_changed=bool(result['top1_changes'])))
            decision_rows.extend(rows)
            if all(r['kl'] is not None for r in rows):
                kl = [r['kl'] for r in rows]
                changes = sum(r['argmax_changed'] for r in rows)
                stats.update(rows=len(rows), top1_changes=changes, top1_fraction=changes / len(rows),
                             mean_kl=math.fsum(kl) / len(rows), max_kl=max(kl), worst_row=kl.index(max(kl)))
                reasons.extend(gates.numerical(stats, limits))
                return stats, reasons
            reasons.append('nonfinite KL')
        for metric in ('relative_l2', 'relative_peak'):
            if stats[metric] is None or stats[metric] > limits[metric]:
                reasons.append(metric)
    elif key == 'top1' or key.endswith(('.experts', '.indices')):
        rows = list(decisions(key, left, right))
        decision_rows.extend(rows)
        if not rows and stats['changed']:
            reasons.append('exact indices without scores')
        for label in ('reference_canonical', 'test_canonical'):
            if any(not r[label] for r in rows):
                reasons.append('not ' + label)
        if any(r['missing_overlap'] for r in rows):
            reasons.append('outside score overlap')
        if key == 'top1' and stats['changed'] and limits['top1_fraction'] == 0:
            reasons.append('same-mode greedy')
    elif stats['changed']:
        reasons.append('exact control')
    return stats, reasons


def capture_cases(tiny_only):
    cases = [f'{mode}.{schedule}' for mode in MODES for schedule in SCHEDULES]
    if not tiny_only:
        cases.append('real')
    return cases


def matrix(tiny_only):
    for case in capture_cases(tiny_only):
        yield 'reference.' + case, 'graph.' + case, SAME
    for arm in ('reference', 'graph'):
        for mode in MODES:
            base = f'{arm}.{mode}.'
            for first, second in (('serial', 'split'), ('serial', 'prefill'), ('prefill', 'split')):
                yield base + first, base + second, SAME
        for schedule in SCHEDULES:
            yield f'reference.f32.{schedule}', f'{arm}.bf16.{schedule}', ROUNDING
    if not tiny_only:
        for schedule in SCHEDULES:
            yield 'reference.real', 'graph.native.' + schedule, SAME
        for first, second in (('serial', 'split'), ('serial', 'prefill'), ('prefill', 'split')):
            yield 'graph.native.' + first, 'graph.native.' + second, SAME


def native_layout(real, schedule):
    """Derive a complete wire inventory from B2 and the production G1 layout.

    Expanded scalar views carry shape/dtype only, never reference values.
    """
    n = NATIVE_ROWS
    bf, ids = torch.bfloat16, torch.int64

    def shape(*dims, dtype=bf):
        return torch.empty((), dtype=dtype).expand(*dims)

    layout = {'positions': shape(3, n, dtype=ids), 'logits': shape(n, 248320)}
    for key, ref in real.items():
        if key.startswith(('1.', '3.')) or key == 'target.collapse':
            layout[key] = shape(n, ref.numel(), dtype=ref.dtype)
    stops = {'serial': range(1, n+1), 'split': (3, 5, n), 'prefill': (n,)}
    for stop in stops[schedule]:
        for key, ref in real.items():
            if key.startswith('cache.'):
                count = stop if key.endswith(('.keys', '.values')) else (stop+3)//4 if key.endswith('.pools') else 1
                layout[f'cache.{stop}.' + key[6:]] = shape(count, ref.numel(), dtype=ref.dtype)
    for name, prefix in [('3', 0), ('qsa', 0), ('long', LONG_PREFIX)]:
        end = prefix + n
        visible = sum(i//4 for i in range(prefix+1, end+1))
        layout[name+'.scores'] = shape(visible, dtype=torch.float32)
        if name != '3':
            layout[name+'.x'] = layout[name+'.output'] = shape(n, 2048)
            layout[name+'.positions'] = shape(3, n, dtype=ids)
            layout[name+'.indices'] = shape(1, n, 2051, dtype=ids)
            layout[name+'.3.keys'] = layout[name+'.3.values'] = shape(end, 2, 256)
            layout[name+'.3.pools'] = shape((end+3)//4, 128)
            layout[name+'.3.tail'] = shape(4, 256)
    return layout


def native_capture(real, flat, schedule, issues):
    layout = native_layout(real, schedule)
    actual = unpack(layout, flat, issues)
    if issues:
        return None
    boundaries(layout, actual, issues)
    # Restore the causal score triangle. The selector always has three
    # dedicated tail slots, including when 513 groups compete for 512 ranks.
    for name, prefix in [('3', 0), ('qsa', 0), ('long', LONG_PREFIX)]:
        counts = torch.arange(prefix+1, prefix+NATIVE_ROWS+1) // 4
        scores = torch.zeros(1, NATIVE_ROWS, int(counts[-1]))
        scores[0, torch.arange(scores.size(-1)) < counts[:, None]] = actual[name+'.scores']
        actual[name+'.scores'] = scores
    return actual


def real_overlap(real, native):
    """Compare only independently captured B2 coordinates, never a fabricated continuation."""
    first = {k: native[k][0].view_as(v) for k, v in real.items()
             if k.startswith(('1.', '3.')) or k == 'target.collapse'}
    first['positions'] = native['positions'][:, :1].reshape_as(real['positions'])
    first['target.selected_logits'] = native['logits'][0, real['head.ids'].long()].view_as(real['target.selected_logits'])
    for k, value in real.items():
        if k.startswith('cache.') and 'cache.1.' + k[6:] in native:
            first[k] = native['cache.1.' + k[6:]].view_as(value)
    for key in ('x', 'output', 'positions', 'indices', 'scores'):
        k = 'qsa.' + key
        first[k] = native[k].view_as(real[k])
    for key, plane in [('k', 'keys'), ('v', 'values'), ('tail', 'tail'), ('pools', 'pools')]:
        k = 'qsa.' + key
        first[k] = native['qsa.3.' + plane].flatten()[:real[k].numel()].view_as(real[k])
    # B2's separate QSA probe includes future, pre-mask scores.
    ref = {k: real[k] for k in first}
    visible = torch.arange(1, NATIVE_ROWS+1)[:, None] // 4
    ref['qsa.scores'] = ref['qsa.scores'].masked_fill(torch.arange(NATIVE_ROWS//4) >= visible, 0.)
    return ref, first


def classify(policy, mode, site, stats, reasons):
    violations, diagnostics = [], []
    for reason in reasons:
        if diagnostic_norm(policy, 'text', mode, site, reason, stats.get(reason)):
            diagnostics.append(reason)
        else:
            violations.append(reason)
    return dict(violations=violations, diagnostic_breaches=diagnostics)


def collect(args, report, sites, details):
    report.update(freeze_merge=FREEZE_MERGE, freeze_sha256=gates.digest(gates.FREEZE))
    if report['freeze_sha256'] != FREEZE_SHA256:
        raise ValueError('unreviewed ADR-069 comparison policy')
    plan = gates.load()
    review = json.loads(REVIEW.read_bytes())
    report.update(target=review['target'], review_sha256=gates.digest(REVIEW),
                  recipe_sha256=review['recipe_sha256'],
                  limits={m: plan['numerical']['limits'][m] for m in (SAME, ROUNDING)})
    data = {}
    for arm, root in (('reference', args.reference), ('graph', args.candidate)):
        seal = review['artifact_sha256'] if arm == 'reference' else None
        media = {}
        cases = capture_cases(args.tiny_only)
        if seal:
            cases = [mode + '.media' for mode in MODES] + cases
        elif not args.tiny_only:
            cases.extend('native.' + schedule for schedule in SCHEDULES)
        for case in cases:
            name = arm + '.' + case
            try:
                values = capture(root, case, report['sha256'][arm], seal)
            except (OSError, ValueError, safetensors.SafetensorError) as error:
                report['issues'][name] = [str(error)]
                continue
            mode = case.partition('.')[0]
            if case.endswith('.media'):
                media[mode] = {key: values[key] for key in ('ids', 'positions')}
            elif seal:
                if case != 'real' and mode not in media:
                    continue  # The missing or unsealed conditioning is a reference fault.
                data[name] = {k: v for k, v in values.items() if target_site(case, k)}
                if case != 'real':
                    data[name].update(media[mode])
            elif mode == 'native' and 'reference.real' in data:
                issues = []
                native = native_capture(data['reference.real'], values, case.split('.')[1], issues)
                if issues:
                    report['issues'][name] = issues
                else:
                    data[name] = native
            elif 'reference.' + case in data:
                ref = data['reference.' + case]
                issues = []
                data[name] = unpack(ref, values, issues)
                boundaries(ref, data[name], issues)
                if issues:
                    report['issues'][name] = issues

    def arm_digest(label):
        arm, case = label.split('.', 1)
        return report['sha256'][arm][case + '.safetensors']

    matched = set()
    for first, second, mode in matrix(args.tiny_only):
        info = dict(reference=first, test=second, mode=mode)
        if first not in data or second not in data:
            report['unavailable'].append(info)
            continue
        left, right = data[first], data[second]
        if first == 'reference.real' and second.startswith('graph.native.'):
            left, right = real_overlap(left, right)
        info.update(reference_sha256=arm_digest(first), test_sha256=arm_digest(second))
        # Each complete wire inventory was checked against its schedule above.
        # Across schedules only compare cache images at common prefix lengths.
        for key in sorted(left.keys() & right.keys()):
            rows = []
            stats, reasons = measure(key, left, right, report['limits'][mode], rows)
            outcome = classify(plan['numerical'], mode, key, stats, reasons)
            if mode == SAME and first.startswith('reference.') and second.startswith('graph.') and not reasons:
                matched.add((first, key))
            if outcome['diagnostic_breaches']:
                for label in (first, 'reference.' + second.split('.', 1)[1]):
                    if (label, key) not in matched:
                        outcome['violations'].append('missing or failed same-mode comparison: ' + label)
            sites.append(dict(info, site=key, shape=list(left[key].shape), **stats, **outcome))
            details.extend(dict(info, site=key, **row) for row in rows)


def write_csv(path, rows):
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})


def summarize(report, sites):
    failed = [row for row in sites if row['violations']]
    drift = [row for row in sites if row['diagnostic_breaches']]
    summary = dict(sites=len(sites), reference_violations=sum(r['test'].startswith('reference.') for r in failed),
                   graph_violations=sum(r['test'].startswith('graph.') for r in failed),
                   reference_drift_sites=sum(r['test'].startswith('reference.') for r in drift),
                   graph_drift_sites=sum(r['test'].startswith('graph.') for r in drift),
                   invalid_inputs=len(report['issues']), unavailable=len(report['unavailable']))
    held = failed or report['issues'] or report['unavailable'] or not sites
    summary['outcome'] = 'held' if held else 'diagnostic' if report['tiny_only'] else 'pass'
    report.update(summary=summary, failed_sites=failed)
    return summary


def proof(args):
    args.output.mkdir()
    sites, details = [], []
    report = dict(schema='hf2q.adr069.forward.v3', tiny_only=args.tiny_only,
                  observed_utc=datetime.now(timezone.utc).isoformat(), script_sha256=gates.digest(Path(__file__)),
                  torch=torch.__version__, safetensors=safetensors.__version__,
                  sha256={'reference': {}, 'graph': {}}, issues={}, unavailable=[])
    try:
        collect(args, report, sites, details)
    except (OSError, ValueError) as error:
        report['issues']['proof'] = [str(error)]
    summary = summarize(report, sites)
    write_csv(args.output / 'sites.csv', sites)
    write_csv(args.output / 'decisions.csv', details)
    report['tables_sha256'] = {name: gates.digest(args.output / name) for name in ('sites.csv', 'decisions.csv')}
    evidence.write(args.output / 'summary.json', report)
    print(json.dumps(dict(summary, report=str(args.output / 'summary.json'))))
    return 0 if summary['outcome'] == 'pass' else 1


class ForwardProof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = gates.load()['numerical']['limits']

    def test_intermediate_drift_is_visible_but_only_same_precision_gates_it(self):
        policy = gates.load()['numerical']
        key = '3.writer'
        left, right = {key: torch.ones(2)}, {key: torch.tensor([1., 2.])}
        for mode in (SAME, ROUNDING):
            stats, reasons = measure(key, left, right, self.limits[mode], [])
            outcome = classify(policy, mode, key, stats, reasons)
            field = 'violations' if mode == SAME else 'diagnostic_breaches'
            self.assertCountEqual(outcome[field], ['relative_l2', 'relative_peak'])
            result = summarize(dict(issues={}, unavailable=[], tiny_only=False),
                               [dict(test='graph.bf16.serial', **outcome)])
            self.assertEqual(result['outcome'], 'held' if mode == SAME else 'pass')
        for metric in ('relative_l2', 'relative_peak'):
            invalid = classify(policy, ROUNDING, key, {metric: None}, [metric])
            self.assertEqual(invalid['violations'], [metric])

    def test_reference_output_drift_holds_even_an_exact_copy_and_tiny_never_passes(self):
        report = dict(issues={}, unavailable=[], tiny_only=False)
        stats, reasons = measure('logits', {'logits': torch.ones(1, 2)},
                                 {'logits': torch.tensor([[1., 2.]])}, self.limits[ROUNDING], [])
        outcome = classify(gates.load()['numerical'], ROUNDING, 'logits', stats, reasons)
        self.assertIn('relative_peak', outcome['violations'])
        self.assertIn('max_kl', outcome['violations'])
        sites = [dict(test='graph.bf16.serial', violations=[], diagnostic_breaches=[]),
                 dict(test='reference.bf16.serial', **outcome)]
        result = summarize(report, sites)
        self.assertEqual(result['outcome'], 'held')
        self.assertEqual((result['reference_violations'], result['graph_violations']), (1, 0))
        report['tiny_only'] = True
        self.assertEqual(summarize(report, sites[:1])['outcome'], 'diagnostic')

    def test_greedy_mismatch_even_inside_score_overlap(self):
        left = dict(logits=torch.tensor([[1., 1.]]), top1=torch.tensor([0]))
        right = dict(logits=torch.tensor([[1., 1.000001]]), top1=torch.tensor([1]))
        rows = []
        _, errors = measure('top1', left, right, self.limits[SAME], rows)
        self.assertEqual(errors, ['same-mode greedy'])
        self.assertTrue(rows[0]['test_within_1e-4'])

    def test_shape_lossy_widening_and_nonfinite_are_not_measurements(self):
        ref = {'a': torch.zeros(2), 'b': torch.zeros(2), 'c': torch.zeros(1, dtype=torch.bfloat16),
               'd': torch.zeros(2, dtype=torch.long), 'e': torch.zeros(2)}
        issues = []
        actual = unpack(ref, {'a': torch.zeros(1, 2), 'b': torch.tensor([0., math.inf]),
                              'c': torch.tensor([.1]), 'd': torch.zeros(2), 'f': torch.zeros(1)}, issues)
        self.assertEqual(set(actual), {'c'})
        self.assertEqual(len(issues), 6)

    def test_zero_denominator_and_exact_gather(self):
        for key, a, b in [('cache.1.state', [0., 0.], [0., 1e-12]), ('1.ngrams', [1., 0.], [1., 1e-7])]:
            left, right = {key: torch.tensor(a)}, {key: torch.tensor(b)}
            stats, errors = measure(key, left, right, self.limits[SAME], [])
            self.assertTrue(errors)
            self.assertEqual(stats['example_index'], 1)
            self.assertFalse(measure(key, left, left, self.limits[SAME], [])[1])

    def test_in_tolerance_wrong_ple_add_and_handoff(self):
        x = torch.ones(1)
        actual = {'1.input': x, '1.ple': x, '1.attn.input': 2*x + 1e-6,
                  '3.post': x, 'mtp.capture': x + 1e-6}
        issues = []
        boundaries(actual, actual, issues)
        self.assertEqual(len(issues), 2)

    def test_full_support_kl_catches_nonwinning_tail(self):
        left = {'logits': torch.tensor([[100., 99., 99.]]), 'top1': torch.tensor([0])}
        right = dict(left, logits=torch.tensor([[100., 99., 98.9]]))
        stats, failures = measure('logits', left, right, self.limits[SAME], [])
        self.assertEqual(stats['top1_changes'], 0)
        self.assertCountEqual(failures, ['mean_kl', 'max_kl'])

    def test_equal_score_tie_cannot_be_excused_by_another_row(self):
        left = {'1.router': torch.tensor([[1., 1.], [1., 0.]]), '1.experts': torch.tensor([[0], [0]])}
        right = {'1.router': torch.tensor([[1., 1.], [0., 1.]]), '1.experts': torch.tensor([[1], [1]])}
        rows = []
        _, errors = measure('1.experts', left, right, self.limits[ROUNDING], rows)
        self.assertIn('not test_canonical', errors)
        self.assertTrue(rows[0]['reference_tie'] and rows[0]['missing_overlap'])
        self.assertFalse(rows[1]['missing_overlap'])

    def test_causal_tail_and_complete_group_tie(self):
        scores = torch.tensor([[[1., 1.]] * 8])
        left = {'3.scores': scores, '3.indices': controls.physical(scores, torch.arange(9)[None], 4)}
        bad = left['3.indices'].clone()
        bad[0, 6, -1] = 7
        bad[0, 7, :4] = torch.arange(4, 8)
        rows = []
        _, errors = measure('3.indices', left, dict(left, **{'3.indices': bad}), self.limits[SAME], rows)
        self.assertTrue(errors)
        self.assertEqual([r['row'] for r in rows if not r['test_canonical']], [6, 7])
        self.assertIsNone(rows[6]['reference_margin'])
        self.assertTrue(rows[7]['reference_tie'])

    def test_long_continuation_cannot_keep_a_losing_group_or_drop_the_tail(self):
        scores = torch.arange(513.).expand(1, NATIVE_ROWS, -1)
        selected = controls.physical(scores, torch.arange(LONG_PREFIX+NATIVE_ROWS+1)[None], 2048)
        left = {'long.scores': scores, 'long.indices': selected}
        bad = selected.clone()
        bad[0, -1, 2044:2048] = torch.arange(4)
        bad[0, -2, 2048] = -1
        rows = []
        _, errors = measure('long.indices', left, {**left, 'long.indices': bad}, self.limits[SAME], rows)
        self.assertIn('not test_canonical', errors)
        self.assertTrue(all(r['reference_canonical'] for r in rows))
        self.assertEqual([r['row'] for r in rows if not r['test_canonical']], [7, 8])

    def test_unsealed_inputs_leave_a_held_receipt(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / 'bf16.serial.safetensors').write_bytes(b'corrupt')
            args = argparse.Namespace(reference=root, candidate=root, output=root / 'report', tiny_only=True)
            self.assertNotEqual(proof(args), 0)
            report = json.loads((args.output / 'summary.json').read_text())
            self.assertEqual(report['summary']['outcome'], 'held')
            self.assertIn('not the reviewed', report['issues']['reference.bf16.serial'][0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=external, required=True)
    parser.add_argument('--tiny-only', action='store_true')
    torch.set_num_threads(1)
    sys.exit(proof(parser.parse_args()))

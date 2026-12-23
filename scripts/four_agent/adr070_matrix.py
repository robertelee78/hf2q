#!/usr/bin/env python3
"""Summarize independently reviewed C3 captures without keeping dense logits.

Pass a trusted JSON inventory and its SHA256. It names control and imatrix
SHA256s, targets (profile -> artifact SHA256), and cells (name -> index SHA256).
The separate evidence map, keyed by cell, supplies directory, plan SHA256 and
receipts (profile -> receipt.json SHA256). Paths are relative to the inventory;
INDEX_DIR holds NAME.json from adr070_capture index. Each cell directory holds
PROFILE/{receipt.json,answers.jsonl,bound.json,capture.json,bound/predictions.csv,
metrics/{report.json,rows.csv}}. Pin the inventory independently of the results.

The source sensitivity must precede every overlay. Use the original single-arm
answer verdicts, replay forced labels from the bound predictions, and keep
free-answer losses and gains separate. Missing cells stay visible. No pooling,
requalification, timing inference, or substitution for independent review.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from adr070_answers import comparison, forced, load_arm, parse, predictions, shared_text
from adr070_capture import SOURCE
from adr070_gates import load, numerical, require
from adr070_profiles import PROFILES, read
from adr070_rows import MIN_ROWS, SEAL


def pinned(path, pin):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, 'changed ' + path.name)
    return raw


def arm(root, name, profile, plan, spec, index):
    path = root / profile
    pins = spec['receipts']
    receipt = parse(pinned(path / 'receipt.json', pins[profile]))
    control = None if profile == SOURCE else pins[SOURCE]
    require(receipt['cell'] == name and receipt['plan'] == spec['plan'] and receipt['control'] == control
            and receipt['profile'] == profile and receipt['target'] == plan['targets'][profile]
            and not receipt['qualified'] and 0 < receipt['start_ns'] < receipt['end_ns'], 'wrong receipt')
    files = receipt['files']
    require(all(re.fullmatch('[0-9a-f]{64}', d) for d in files.values()), 'invalid receipt digest')
    bound, capture = load_arm(path, files['bound.json'], index, plan['cells'][name])
    require(bound['capture_sha256'] == files['capture.json'] and bound['profile'] == profile
            and bound['target'] == receipt['target'] and capture['c2'] == plan['targets'][SOURCE]
            and capture['control_sha256'] == plan['control'] and capture['imatrix_sha256'] == plan['imatrix']
            and all(bound[k] == index[k] for k in ('panel', 'context', 'rows'))
            and bound['files_sha256']['predictions.csv'] == files['bound/predictions.csv'], 'wrong capture')
    report = read(path / 'metrics/report.json', files['metrics/report.json'])
    require(report['schema'] == 'hf2q.adr070.rows.v1' and report['seal'] == SEAL and not report['qualified']
            and report['rows'] == index['rows'] and report['results'] == receipt['metrics']
            and report['files_sha256']['rows.csv'] == files['metrics/rows.csv'], 'wrong row report')
    lines = pinned(path / 'answers.jsonl', files['answers.jsonl']).splitlines()
    header, *answers, end = map(parse, lines)
    require(header['stage'] == 'input' and header['bound_sha256'] == files['bound.json']
            and header['index_sha256'] == plan['cells'][name] and header['profile'] == profile
            and header['target'] == bound['target'] and end == receipt['answers']
            and end['stage'] == 'complete' and not end['qualified'] and end['cases'] == len(answers)
            and end['matches'] == sum(a['verdict'] == 'match' for a in answers), 'wrong answers')
    for item, actual, answer in zip(index['cases'], capture['cases'], answers, strict=True):
        require(answer['stage'] == 'answer' and answer['case'] == item['case']
                and answer['request_sha256'] == item['request_sha256']
                and all(actual[k] == v for k, v in item.items() if k != 'ids')
                and answer['response'] == actual['free_response'], 'wrong case or response')
    return receipt, bound, capture, report, answers


def transitions(before, after):
    result = dict(lost=[], gained=[], changed_ids=[], outcomes=Counter(), finishes=Counter())
    for a, b in zip(before, after, strict=True):
        require(a['case'] == b['case'] and a['expected'] == b['expected'], 'unmatched answers')
        result['outcomes'][b['verdict']] += 1
        result['finishes'][b['response']['finish']] += 1
        if (a['verdict'] == 'match') != (b['verdict'] == 'match'):
            result['lost' if a['verdict'] == 'match' else 'gained'].append(b['case'])
        if a['response']['ids'] != b['response']['ids']:
            result['changed_ids'].append(b['case'])
    return result


def cell(root, name, plan, spec, index, limits):
    require(re.fullmatch('[0-9a-f]{64}', spec['plan']), 'invalid capture plan digest')
    require(spec['receipts'].keys() == plan['targets'].keys(), 'incomplete profile set')
    cases = index['cases']
    require(cases and len({x['case'] for x in cases}) == len(cases), 'empty or repeated cases')
    base, left, source, sensitivity, answers = arm(root, name, SOURCE, plan, spec, index)
    require(sensitivity['mode'] == 'sensitivity' and 'bf16' in sensitivity['results']
            and sensitivity['inputs_sha256'] == {'reference': left['logits_sha256']}, 'wrong sensitivity')
    result = dict(rows=index['rows'], row_shortfall=max(0, MIN_ROWS - index['rows']), cases=len(cases),
                  source=Counter(a['verdict'] for a in answers), sensitivity=sensitivity['results'], profiles={})
    for profile in PROFILES:
        receipt, right, capture, report, tested = arm(root, name, profile, plan, spec, index)
        require(base['end_ns'] <= receipt['start_ns'] and source['projected'] == capture['projected'],
                'late sensitivity or different projection')
        path = root / profile
        rows = zip(predictions(root / SOURCE, left), predictions(path, right), strict=True)
        metrics = comparison(path / 'metrics/report.json', receipt['files']['metrics/report.json'], left, right)
        shared = shared_text(index, source, capture)
        parts, labels = {}, Counter()
        losses = []
        for item in cases:
            outcome = forced(item, rows, metrics=metrics, shared=shared, totals=parts)
            for key in ('reference_hits', 'arm_hits', 'answer_tokens'):
                labels[key] += outcome[key]
            if outcome['answer_tokens']:
                losses.append(outcome['delta_nats'])
        require(next(rows, None) is None and next(metrics, None) is None, 'extra rows')
        sample = report['results']['tested']['sample']
        require(sum(p['rows'] for p in parts.values()) == sample['rows'] == index['rows']
                and sum(p['top1_changes'] for p in parts.values()) == sample['top1_changes']
                and max(p['max_kl'] for p in parts.values()) == sample['max_kl']
                and math.isclose(math.fsum(p['sum_kl'] for p in parts.values()) / sample['rows'], sample['mean_kl']),
                'inconsistent row summary')
        crossings = numerical(sample, limits)
        require(crossings == report['results']['tested']['ceiling_crossings']['alternate']
                and sample['top1_fraction'] == sample['top1_changes'] / sample['rows'], 'wrong numerical verdict')
        result['profiles'][profile] = dict(free=transitions(answers, tested), forced=labels,
                                           delta_nats=math.fsum(losses) if losses else None,
                                           sample=sample, alternate_crossings=crossings)
    return result


def verdicts(results):
    profiles = {}
    for profile in PROFILES:
        failed = [k for k, r in results.items() if r['profiles'][profile]['alternate_crossings']]
        profiles[profile] = dict(failed_cells=failed, verdict='reject' if failed else 'withheld')
    return profiles


def matrix(path, pin, indexes):
    plan = parse(pinned(path, pin))
    targets = plan['targets']
    require(targets.keys() == {SOURCE, *PROFILES} and len(set(targets.values())) == len(targets), 'wrong targets')
    cells, evidence = plan['cells'], plan['evidence']
    require(cells and evidence.keys() <= cells.keys() and len(set(cells.values())) == len(cells), 'wrong cell set')
    for digest in (*targets.values(), *cells.values(), plan['control'], plan['imatrix']):
        require(re.fullmatch('[0-9a-f]{64}', digest), 'invalid inventory digest')
    limits = load(SEAL)['numeric']['alternate']
    results = {}
    for name, spec in evidence.items():
        index = read(indexes / (name + '.json'), cells[name])
        results[name] = cell(path.parent / spec['directory'], name, plan, spec, index, limits)
    return dict(inventory_sha256=pin, seal=SEAL, qualified=False, targets=targets,
                missing=sorted(cells.keys() - evidence.keys()), profiles=verdicts(results), cells=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory', type=Path)
    parser.add_argument('sha256')
    parser.add_argument('index_dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(matrix(args.inventory, args.sha256, args.index_dir), allow_nan=False, indent=2))

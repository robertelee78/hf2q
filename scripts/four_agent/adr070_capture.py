#!/usr/bin/env python3
"""Index one frozen Inkling teacher-forcing cell, then join captured rows to it.

index takes a manifest directory, its external digest, panel and context. Save
its JSON stdout and pin that digest before capture. bind takes that saved index
and a c3_panel_capture directory. Supply the externally recorded digests of
both, the calibration control and its digest, the explicit profile and target
(C2 identity or overlay SHA256). It checks the tapes and writes case and token
CSVs. A row predicts the NEXT token, never itself or the next case's first ID.
next_rank is one-based (lower ID wins ties); next_nll is in nats at T=1
before any serving masks. Both are blank at each case boundary.
Neither teacher forcing nor these placement samples measure serving quality or
speed. Use adr070_rows separately on the bound logits for full-distribution loss.
"""
import argparse
from contextlib import closing
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

import adr070_gates as gates
from adr070_profiles import CONTROL, PROFILES, VOCAB, digest, placement, read
from adr070_rows import SEAL, _tape

SOURCE = 'inkling2-source-preserved'
WIDTH = 2304
SCHEMAS = {'coding': 'coding.inputs', 'retrieval': 'retrieval.inputs', 'tool_bridge': 'tool_bridge.inputs',
           'image_ocr': 'image-carrier', 'spatial': 'image-carrier'}


def index(args):
    policy = gates.load(SEAL)
    manifest = read(args.root / 'manifest.json', args.manifest_sha256)
    schema = 'hf2q.adr070.' + SCHEMAS[args.panel] + '.v1'
    gates.require(manifest['seal'] == SEAL and manifest['schema'] == schema
                  and args.context in policy['host']['contexts_by_clients']['1'], 'unmatched panel')
    files = {}
    for name in ('receipts.jsonl', 'ids.jsonl', 'requests.jsonl'):
        raw = (args.root / name).read_bytes()
        gates.require(sha256(raw).hexdigest() == manifest['files_sha256'][name] and raw.endswith(b'\n'), name)
        files[name] = raw.splitlines()
        gates.require(len(files[name]) == manifest['rows'], 'incomplete ' + name)
    rows, cases, images = 0, [], set()
    for i, line in enumerate(files['receipts.jsonl']):
        r = json.loads(line)
        ids = files['ids.jsonl'][i]
        tokens = json.loads(ids)
        gates.require(i == r['row'] == tokens['row'] and r['ids_sha256'] == sha256(ids).hexdigest()
                      and r['request_sha256'] == sha256(files['requests.jsonl'][i]).hexdigest(), 'wrong request binding')
        if r.get('panel', 'retrieval') != args.panel or r['context'] != args.context:
            continue
        prompt, reply = tokens['prompt_ids'], tokens['answer_ids']
        cut = r['prime_tokens']
        n = len(prompt) + len(reply)
        gates.require(len(prompt) == r['prompt_tokens'] and 0 <= cut < len(prompt) and n <= args.context,
                      'invalid position')
        for image in r.get('images', []):
            images.add(image['sha256'])
        cases.append(dict(case=i, ids_sha256=r['ids_sha256'], request_sha256=r['request_sha256'],
                          first_row=rows, committed=n, prompt=len(prompt), continuation=len(reply),
                          restored_at=cut, ids=prompt + reply))
        rows += n
    gates.require(cases, 'empty panel/context')
    return dict(schema='hf2q.adr070.c3.index.v1', manifest_sha256=args.manifest_sha256,
                panel=args.panel, context=args.context, rows=rows, cases=cases, images=sorted(images),
                vocabulary=VOCAB, head_width=WIDTH, gates_sha256=SEAL)


def tape(root, name, size, expected):
    path = root / name
    gates.require(path.stat().st_size == size and digest(path) == expected, 'wrong tape ' + name)


def next_token(values, token, greedy, scratch):
    # Match the frozen all-vocabulary T=1 distribution, not a top-k
    # approximation. Subtract after widening so small margins survive.
    score = values[token]
    rank = 1 + np.count_nonzero(values > score) + np.count_nonzero(values[:token] == score)
    maximum = float(values[greedy])
    np.subtract(values, maximum, dtype=np.float64, out=scratch)
    np.exp(scratch, out=scratch)
    return rank, math.log(scratch.sum()) + (maximum - float(score))


def next_label(item, pos):
    if pos + 1 == len(item['ids']):
        return None, 'end'
    phase = ('answer' if pos + 1 >= item['prompt'] else
             'prefix' if pos < item['restored_at'] else 'suffix')
    return item['ids'][pos + 1], phase


def record(plan, capture, profile, target, registry, cases, predictions, logits):
    cases.writerow(['case', 'first_row', 'committed', 'restored_at', 'answer_ids', 'correct_answer_ids',
                    'first_answer_miss', 'graph_ns', 'process_peak_rss', 'metal_growth', 'footprint_growth'])
    predictions.writerow(['row', 'case', 'position', 'input_id', 'partition', 'next_id', 'greedy_id', 'match',
                          'next_rank', 'next_nll'])
    scratch = np.empty(VOCAB, dtype=np.float64)
    for expected, actual in zip(plan['cases'], capture['cases'], strict=True):
        gates.require(all(actual[k] == v for k, v in expected.items() if k != 'ids'), 'unmatched case or cut')
        restored = actual['restored_key']
        gates.require((re.fullmatch('[0-9a-f]{64}', restored or '') if actual['restored_at'] else restored is None),
                      'missing or unexpected checkpoint')
        use = placement(dict(profile=profile, registry=registry, control=CONTROL, admission=capture['admission'],
                             observed=actual['observation']), target)
        gates.require(use['context'] == plan['context'], 'wrong admitted context')
        ids = expected['ids']
        correct = 0
        miss = None
        for pos, (token, greedy) in enumerate(zip(ids, actual['greedy'], strict=True)):
            gates.require(type(greedy) is int and 0 <= greedy < VOCAB, 'invalid top1')
            index = actual['first_row'] + pos
            values = next(logits, None)
            gates.require(values is not None and int(values.argmax()) == greedy, f'wrong greedy ID at {index}')
            label, phase = next_label(expected, pos)
            if phase == 'answer':
                correct += greedy == label
                if greedy != label and miss is None:
                    miss = pos + 1 - actual['prompt']
            score = next_token(values, label, greedy, scratch) if label is not None else (None, None)
            predictions.writerow([index, actual['case'], pos, token, phase, label, greedy,
                                  int(label == greedy) if label is not None else None, *score])
        cases.writerow([actual['case'], actual['first_row'], actual['committed'], actual['restored_at'],
                        actual['continuation'], correct, miss, actual['graph_ns'], actual['process_peak_rss'],
                        use['metal_growth'], use['footprint_growth']])
    # Exhaust _tape so a digest mismatch on the last row also prevents publication.
    gates.require(next(logits, None) is None, 'unmatched logits after final case')


def replay_cases(root, capture_sha256, run):
    """Return a fresh tape factory; run(index, path) invokes c3_replay_case."""
    capture = read(root / 'capture.json', capture_sha256)

    def parts():
        first = 0
        for i, case in enumerate(capture['cases']):
            count = case['committed']
            gates.require(case['first_row'] == first and 0 < count <= capture['rows'] - first,
                          'noncontiguous replay cases')
            with TemporaryDirectory(dir=root) as tmp:
                path = Path(tmp) / 'logits.f32le'
                run(i, path)
                yield path, count, case['logits_sha256']
            first += count
        gates.require(first == capture['rows'], 'incomplete replay cases')

    return parts


def bind(args, *, replay=None):
    gates.load(SEAL)
    plan = read(args.index, args.index_sha256)
    capture = read(args.root / 'capture.json', args.capture_sha256)
    control = read(args.control, args.control_sha256)
    gates.require(plan['schema'] == 'hf2q.adr070.c3.index.v1' and capture['schema'] == 'hf2q.adr070.c3.rows.v1'
                  and plan['gates_sha256'] == SEAL and all(plan[k] == capture[k] for k in
                  ('gates_sha256', 'panel', 'context', 'manifest_sha256', 'rows', 'vocabulary', 'head_width')),
                  'wrong panel, extent or gate')
    gates.require(capture['profile'] == args.profile and capture['target'] == args.target
                  and (args.profile == SOURCE) == (args.target == control['c2'])
                  and control['profile'] == SOURCE and control['control'] == CONTROL
                  and capture['control_sha256'] == args.control_sha256 and capture['teacher_forced'] is True
                  and capture['qualified'] is False and capture['source_numeric'] is False
                  and all(capture[k] == control[k] for k in ('gates_sha256', 'c2', 'imatrix_sha256', 'vocabulary')),
                  'wrong target or calibration')
    gates.require(sorted(capture['projected']) == plan['images'], 'incomplete image coverage')
    for png, feature in capture['projected'].items():
        gates.require(re.fullmatch('[0-9a-f]{64}', png), 'invalid image digest')
        tape(args.root, png + '.f32le', 128 * WIDTH * 4, feature)
    tape(args.root, 'head-input.f32le', plan['rows'] * WIDTH * 4, capture['head_input_sha256'])
    out = args.out.resolve()
    gates.require(not out.is_relative_to(gates.ROOT) and not out.exists(), 'need a fresh external destination')
    with TemporaryDirectory(dir=out.parent) as tmp:
        cases, predictions = (Path(tmp) / name for name in ('cases.csv', 'predictions.csv'))
        source = args.root / 'logits.f32le' if replay is None else replay
        with (cases.open('x', newline='') as a, predictions.open('x', newline='') as b,
              closing(_tape(source, args.profile, capture['logits_sha256'], plan['rows'])) as logits):
            record(plan, capture, args.profile, args.target, control['registry'], csv.writer(a), csv.writer(b), logits)
        out.mkdir()
        for path in (cases, predictions):
            path.rename(out / path.name)
    return dict(schema='hf2q.adr070.c3.bound.v1', profile=args.profile, target=args.target,
                control_sha256=args.control_sha256, index_sha256=args.index_sha256, capture_sha256=args.capture_sha256,
                logits_sha256=capture['logits_sha256'], rows=plan['rows'], panel=plan['panel'], context=plan['context'],
                files_sha256={p.name: digest(out / p.name) for p in (cases, predictions)}, qualified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for run in (index, bind):
        mode = modes.add_parser(run.__name__)
        mode.set_defaults(run=run)
        mode.add_argument('root', type=Path)
        if run is index:
            mode.add_argument('--manifest-sha256', required=True)
            mode.add_argument('--panel', choices=SCHEMAS, required=True)
            mode.add_argument('--context', type=int, required=True)
        else:
            for name in ('control', 'index', 'out'):
                mode.add_argument('--' + name, type=Path, required=True)
            for name in ('capture-sha256', 'control-sha256', 'index-sha256', 'target'):
                mode.add_argument('--' + name, required=True)
            mode.add_argument('--profile', choices=(SOURCE, *PROFILES), required=True)
    args = parser.parse_args()
    print(json.dumps(args.run(args), allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()

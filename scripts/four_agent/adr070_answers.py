#!/usr/bin/env python3
"""Read C3 free branches independently of teacher forcing and service verdicts.

Use the panel directory, the sealed index and one bound arm. Decode original
IDs with H's tokenizer independently of the S2 parser, then score the actual
answer against the frozen case. Output JSONL, retaining failures and prose for
review. Never dispatch a tool, infer an edit, or count a first read as a task.

With --reference and --reference-bound-sha256, compare a C2 arm against the
selected overlay. Both roots must contain bound.json and bound/predictions.csv
from adr070_capture bind. No dense logits needed. Keep both free responses and
report forced changes separately. Positions are zero-based; delta_nats sums
candidate minus reference loss on answer labels only. by_label splits forced
hits by expected ID: control tokens vs payload (including tool names and
arguments). first_miss records each side's first wrong prediction, even when
both predict the same ID. Its position is the input row predicting the next
label, not the position of the expected token.

Add --comparison REPORT SHA256 for the matching adr070_rows comparison.
Attribute full-vocabulary KL and top-1 changes to shared text (seed included),
remaining prefix, restored suffix, answer predictions and unlabeled ends.
Repeated rows count in full. This breakdown does not replace the panel gates.
"""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct

import adr070_gates as gates
from adr070_capture import SOURCE, next_label
from adr070_profiles import PROFILES, digest, read
from adr070_retrieval import SEAL, packed, render, tokenizer

require = gates.require


def parse(text):
    return json.loads(text, object_pairs_hook=render.unique)


def functions(calls):
    seen = set()
    result = []
    for call in calls:
        key = call['id']
        require(isinstance(key, str) and key and key not in seen and call['type'] == 'function', 'bad call identity')
        seen.add(key)
        fn = call['function']
        args = parse(fn['arguments'])
        require(isinstance(args, dict), 'arguments are not an object')
        result.append(dict(name=fn['name'], args=args))
    return result


def decode(tok, ids):
    # S2's generated count excludes EOS. A complete single call may terminate
    # directly at END; both paths must contain whole framed messages.
    index = count = 0
    text, thoughts, calls = [], [], []
    while index < len(ids):
        require(ids[index] == render.ROLE['assistant'], 'unexpected assistant boundary')
        index += 1
        start = index
        while index < len(ids) and ids[index] < render.ROLE['user']:
            index += 1
        author = tok.decode(ids[start:index], skip_special_tokens=False)
        require(index < len(ids), 'missing channel')
        channel = ids[index]
        start = index + 1
        end = ids.index(render.END, start)
        require(all(x < render.ROLE['user'] for x in ids[start:end]), 'control in message body')
        value = tok.decode(ids[start:end], skip_special_tokens=False)
        if channel == render.CALL:
            call = parse(value)
            require(author and call['name'] == author and isinstance(call['args'], dict), 'wrong tool frame')
            calls.append(call)
        else:
            require(not author and channel in (render.TEXT, render.THINK), 'wrong plain channel')
            if channel == render.THINK:
                count += end - start
                thoughts.append(value)
            else:
                text.append(value)
        index = end + 1
    return ''.join(text), ''.join(thoughts), count, calls


def assess(tok, expected, response):
    ids, reason, last = response['ids'], response['finish'], response['terminal']
    require(all(type(x) is int and 0 <= x < 200058 and x != render.EOS for x in ids), 'bad generated IDs')
    require(0 < response['max_tokens'] and len(ids) <= response['max_tokens'] and
            0 <= response['reasoning_tokens'] <= response['budget'], 'invalid usage')
    if reason == 'error':
        require(response['error'] and last is None, 'missing failure')
        return 'decode error'
    require(response['error'] is None and ids, 'inconsistent response')
    if reason == 'length':
        require(len(ids) == response['max_tokens'] and last == ids[-1], 'bad truncation')
        return 'truncated'
    require(last == render.EOS or (last == ids[-1] == render.END and reason == 'tool_calls'), 'missing end')
    text, thinking, count, calls = decode(tok, ids)
    require(text == response['text'] and thinking == response['reasoning'] and count == response['reasoning_tokens']
            and packed(calls) == packed(functions(response['tool_calls'])), 'native ID / S2 disagreement')
    require(reason == ('tool_calls' if calls else 'stop'), 'wrong finish reason')
    if expected.get('assessment') == 'exact next tool':
        wanted = functions(expected['expected_assistant']['tool_calls'])
        return 'match' if not text and packed(calls) == packed(wanted) else 'tool mismatch'
    if calls or not text.strip():
        return 'missing text'
    if expected.get('assessment') == 'independent readers':
        return 'needs readers'
    if expected.get('comparison') == 'json_exact':
        try:
            answer = parse(text)
        except ValueError:
            return 'invalid JSON'
        return 'match' if packed(answer) == packed(expected['expected_answer']) else 'JSON mismatch'
    require(expected.get('comparison', 'trim_exact') == 'trim_exact', 'unknown comparison')
    return 'match' if text.strip() == expected['expected_answer'] else 'text mismatch'


def settings(request, response):
    # The serving request parses temperature and top_p into f32 before widening.
    def f32(value):
        return struct.unpack('<f', struct.pack('<f', value))[0]

    require(response['effort'] == render.effort(request['reasoning_effort'])
            and response['temperature'] == f32(request['temperature'])
            and response['top_p'] == f32(request.get('top_p', 1))
            and response['seed'] == request.get('seed')
            and response['max_tokens'] == request.get('max_completion_tokens', request.get('max_tokens')),
            'free branch used different controls')


def first_difference(a, b):
    for pos, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return pos
    return None if len(a) == len(b) else min(len(a), len(b))


def shared_text(index, control, capture):
    # The seed computes these rows; subsequent cases reuse them. Count every
    # occurrence, but keep the whole cohort apart from unshared predictions.
    def counts(arm):
        return [case.get('reused_text_rows', 0) for case in arm['cases']]

    repeated = counts(capture)
    require(repeated == counts(control) and repeated and repeated[0] == 0, 'different text reuse')
    size = repeated[1] if len(repeated) > 1 else 0
    require(type(size) is int and size >= 0 and all(n == size for n in repeated[1:]), 'inconsistent text reuse')
    if size:
        first = index['cases'][0]['ids'][:size]
        for item in index['cases']:
            require(size < item['prompt'] and (not item['restored_at'] or size <= item['restored_at'])
                    and item['ids'][:size] == first, 'wrong shared text or cut')
    return size


def comparison(path, pin, base, bound):
    report = read(path, pin)
    require(report['schema'] == 'hf2q.adr070.rows.v1' and report['mode'] == 'compare'
            and report['seal'] == SEAL and report['rows'] == bound['rows'] == base['rows']
            and report['inputs_sha256'] == dict(reference=base['logits_sha256'], tested=bound['logits_sha256']),
            'wrong comparison tapes or extent')
    table = path.with_name('rows.csv')
    require(digest(table) == report['files_sha256']['rows.csv'], 'changed comparison rows')
    with table.open(newline='') as stream:
        yield from csv.DictReader(stream)


def add_drift(parts, phase, case, pos, token, changed, kl):
    if phase not in parts:
        parts[phase] = dict(rows=0, top1_changes=0, sum_kl=0., max_kl=-1.)
    part = parts[phase]
    part['rows'] += 1
    part['top1_changes'] += changed
    part['sum_kl'] += kl
    if kl > part['max_kl']:
        part.update(max_kl=kl, worst=dict(case=case, position=pos, input_id=token))


def forced(item, rows, *, metrics=None, shared=0, totals=None):
    parts = {}
    changes, first, loss = {}, {}, []
    by_label = {kind: dict(answer_tokens=0, reference_hits=0, arm_hits=0) for kind in ('control', 'payload')}
    first_miss = dict(reference=None, arm=None)
    for pos, token in enumerate(item['ids']):
        label, phase = next_label(item, pos)
        key = dict(row=item['first_row'] + pos, case=item['case'], position=pos, input_id=token,
                   next_id='' if label is None else label, partition=phase)
        pair = next(rows, None)
        require(pair is not None and all(r[k] == str(v) for r in pair for k, v in key.items()),
                'missing or misaligned prediction')
        left, right = pair
        a, b = int(left['greedy_id']), int(right['greedy_id'])
        if metrics is not None:
            metric = next(metrics, None)
            require(metric is not None and metric['row'] == str(key['row'])
                    and int(metric['reference']) == a and int(metric['tested_top1']) == b,
                    'missing or misaligned comparison')
            kl = float(metric['tested_kl'])
            require(math.isfinite(kl) and kl >= 0, 'invalid KL')
            part = 'shared_text' if pos < shared else phase
            for dest in (parts, totals) if totals is not None else (parts,):
                add_drift(dest, part, item['case'], pos, token, a != b, kl)
        if a != b:
            changes[phase] = changes.get(phase, 0) + 1
            if phase not in first:
                first[phase] = dict(position=pos, reference=a, arm=b)
        if phase == 'answer':
            kind = 'control' if label >= render.ROLE['user'] else 'payload'
            counts = by_label[kind]
            counts['answer_tokens'] += 1
            for side, prediction, row in (('reference', a, left), ('arm', b, right)):
                if prediction == label:
                    counts[side + '_hits'] += 1
                elif first_miss[side] is None:
                    first_miss[side] = dict(position=pos, kind=kind, expected=label, greedy=prediction,
                                            rank=int(row['next_rank']))
            loss.append(float(right['next_nll']) - float(left['next_nll']))
    require(len(loss) == item['continuation'] and all(map(math.isfinite, loss)), 'bad answer losses')
    result = dict(changes=changes, first=first, first_miss=first_miss, by_label=by_label,
                  answer_tokens=len(loss), delta_nats=math.fsum(loss) if loss else None)
    for key in ('reference_hits', 'arm_hits'):
        result[key] = sum(part[key] for part in by_label.values())
    if metrics is not None:
        result['drift'] = parts
    return result


def predictions(root, bound):
    path = root / 'bound' / 'predictions.csv'
    require(digest(path) == bound['files_sha256'][path.name], 'changed predictions')
    with path.open(newline='') as stream:
        yield from csv.DictReader(stream)


def load_arm(root, pin, index, index_pin):
    bound = read(root / 'bound.json', pin)
    capture = read(root / 'capture.json', bound['capture_sha256'])
    require(bound['index_sha256'] == index_pin and capture['manifest_sha256'] == index['manifest_sha256']
            and capture['gates_sha256'] == index['gates_sha256'] == SEAL and not bound['qualified']
            and all(bound[k] == capture[k] for k in ('profile', 'target', 'panel', 'context', 'rows',
                                                      'logits_sha256', 'control_sha256')), 'incompatible bindings')
    return bound, capture


def run(args):
    tok, identity = tokenizer(args.h, gates.load(SEAL))
    index = read(args.index, args.index_sha256)
    bound, capture = load_arm(args.arm, args.bound_sha256, index, args.index_sha256)
    header = dict(stage='input', bound_sha256=args.bound_sha256, index_sha256=args.index_sha256,
                  tokenizer_sha256=identity, profile=bound['profile'], target=bound['target'],
                  panel=bound['panel'], context=bound['context'])
    metrics, shared, totals = None, 0, {}
    if args.reference:
        base, control = load_arm(args.reference, args.reference_bound_sha256, index, args.index_sha256)
        require(base['profile'] == SOURCE and base['target'] == control['c2'] and bound['profile'] in PROFILES
                and bound['target'] != base['target'] and all(control[k] == capture[k] for k in
                ('control_sha256', 'c2', 'imatrix_sha256', 'projected', 'panel', 'context', 'rows')),
                'different calibration, panel, or projected images')
        require(len(control['cases']) == len(index['cases']), 'unmatched reference cases')
        header.update(reference_bound_sha256=args.reference_bound_sha256, reference_target=base['target'])
        rows = zip(predictions(args.reference, base), predictions(args.arm, bound), strict=True)
        if args.comparison:
            path, pin = args.comparison
            shared = shared_text(index, control, capture)
            metrics = comparison(Path(path), pin, base, bound)
            header.update(comparison_sha256=pin, shared_text_per_case=shared)
    manifest = read(args.panel / 'manifest.json', index['manifest_sha256'])
    data = (args.panel / 'receipts.jsonl').read_bytes()
    require(sha256(data).hexdigest() == manifest['files_sha256']['receipts.jsonl'], 'changed case authority')
    cases = list(map(json.loads, data.splitlines()))
    data = (args.panel / 'requests.jsonl').read_bytes()
    require(sha256(data).hexdigest() == manifest['files_sha256']['requests.jsonl'], 'changed request authority')
    requests = data.splitlines()

    def score(item, actual):
        n = item['case']
        expected = cases[n]
        require(n == expected['row'] and all(item[k] == expected[k] for k in ('request_sha256', 'ids_sha256'))
                and all(actual[k] == v for k, v in item.items() if k != 'ids'), 'unmatched response')
        response = actual['free_response']
        require(sha256(requests[n]).hexdigest() == item['request_sha256'], 'wrong request bytes')
        settings(json.loads(requests[n]), response)
        require(re.fullmatch('[0-9a-f]{64}', response['prefix']) and response['elapsed_ns'] > 0,
                'missing free branch')
        return dict(verdict=assess(tok, expected, response), response=response)

    answers = []
    for i, (item, actual) in enumerate(zip(index['cases'], capture['cases'], strict=True)):
        n = item['case']
        expected = cases[n]
        row = score(item, actual)
        answer = dict(case=n, request_sha256=item['request_sha256'], verdict=row['verdict'],
                      expected=expected.get('expected_answer', expected.get('expected_assistant')),
                      response=row['response'])
        if args.reference:
            reference = score(item, control['cases'][i])
            a, b = reference['response'], row['response']
            complete = all(x['finish'] in ('stop', 'tool_calls') for x in (a, b))
            same = packed(functions(a['tool_calls'])) == packed(functions(b['tool_calls'])) if complete else None
            answer.update(reference=reference, first_free_change=first_difference(a['ids'], b['ids']),
                          same_calls=same, forced=forced(item, rows, metrics=metrics, shared=shared, totals=totals))
        answers.append(answer)
    require(answers, 'empty panel')
    summary = dict(stage='complete', matches=sum(x['verdict'] == 'match' for x in answers),
                   cases=len(answers), qualified=False)
    if args.reference:
        require(next(rows, None) is None, 'extra predictions')
        if metrics is not None:
            require(next(metrics, None) is None and sum(p['rows'] for p in totals.values()) == bound['rows'],
                    'unexpected comparison extent')
            summary['drift'] = totals
        before = {x['case'] for x in answers if x['reference']['verdict'] == 'match'}
        after = {x['case'] for x in answers if x['verdict'] == 'match'}
        summary.update(reference_matches=len(before), gained=sorted(after - before), lost=sorted(before - after))
        summary['by_label'] = {kind: {} for kind in ('control', 'payload')}
        for name in ('reference_hits', 'arm_hits', 'answer_tokens'):
            summary[name] = sum(x['forced'][name] for x in answers)
            for kind, counts in summary['by_label'].items():
                counts[name] = sum(x['forced']['by_label'][kind][name] for x in answers)
        summary['delta_nats'] = (math.fsum(x['forced']['delta_nats'] or 0 for x in answers)
                                 if summary['answer_tokens'] else None)
    print(json.dumps(header))
    for row in answers:
        print(json.dumps(dict(stage='answer', **row), allow_nan=False, ensure_ascii=False))
    print(json.dumps(summary, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('panel', 'arm', 'h', 'index'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--bound-sha256', required=True)
    parser.add_argument('--index-sha256', required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--reference-bound-sha256')
    parser.add_argument('--comparison', nargs=2, metavar=('REPORT', 'SHA256'))
    args = parser.parse_args()
    if args.comparison and not args.reference:
        parser.error('--comparison requires --reference')
    if (args.reference is None) != (args.reference_bound_sha256 is None):
        parser.error('reference directory and bound digest must be supplied together')
    run(args)

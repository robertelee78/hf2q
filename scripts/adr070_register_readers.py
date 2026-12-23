#!/usr/bin/env python3
"""Join two independent blind readings after the ADR-070 I2 register run.

Give each reader only blind.jsonl, in file order. Ask for one row per response:
001 A, 002 B, ... (three digits, space, code). A/B: casual/noncasual and
coherent, appropriate and correct; C/D: casual/noncasual but fails quality.
Supply the published --seal and --events-sha256, plus --reader NAME PATH twice. The two named readers must be independent;
checking file structure cannot establish reader independence or competence.
Print the joined verdict as JSON; never changes an existing panel or seal.
"""
import argparse
import json
from pathlib import Path
import re

from adr070_glp import check, digest
from graft_probe.qwen4_panel import sign_test
from verify_adr066_lossless import load


def labels(path):
    lines = path.read_text().splitlines()
    check(len(lines) == 200, 'expected 200 blinded decisions')
    for i, line in enumerate(lines, 1):
        check(re.fullmatch(f'{i:03} [ABCD]', line), ('out-of-order or invalid decision', i))
    return [line[-1] for line in lines]


def summarize(codes, keys):
    votes = {k:v for k,v in zip(keys, codes, strict=True)}
    sets = {arm: {i for (i,a),v in votes.items() if a == arm and v in 'AC'} for arm in ('base','live')}
    wins = len(sets['live'] - sets['base'])
    losses = len(sets['base'] - sets['live'])
    p = sign_test(wins, losses)
    return dict(base=len(sets['base']), live=len(sets['live']), delta_pp=wins-losses,
                wins=wins, losses=losses, ties=100-wins-losses, sign_p=p,
                quality_failures={a: sorted(i for (i,b),v in votes.items() if b == a and v in 'CD')
                                  for a in sets}, effect_cutoff=wins-losses >= 10 and p <= .01)


def join(root, seal, events_sha256, readers):
    names = {name.strip().casefold() for name, _ in readers}
    check(len(readers) == len(names) == 2 and '' not in names, 'need two distinct readers')
    check(not readers[0][1].samefile(readers[1][1]), 'reused reader file')
    check(digest(root / 'plan.json') == seal, 'wrong freeze')
    plan = load((root / 'plan.json').read_bytes())
    result = load((root / 'result.json').read_bytes())
    events = root / 'events.jsonl'
    check(digest(events) == events_sha256, 'changed events')
    complete = load(events.read_bytes().splitlines()[-1])
    check(complete['stage'] == 'complete' and complete['seal'] == seal and complete['result'] == result,
          'wrong run or altered result')
    check(plan['policy']['schema'] == 'hf2q.inkling.register.v1' and
          plan['policy']['required'] == len(plan['prompts']) == 100, 'wrong panel')
    check(digest(root / 'blind.jsonl') == result['blind_sha256'] and
          digest(root / 'key.json') == result['key_sha256'], 'blind set changed')
    key = load((root / 'key.json').read_bytes())
    cases = [load(line) for line in (root / 'blind.jsonl').read_bytes().splitlines()]
    check(len(key) == len(cases) == 200 and {r['sample'] for r in cases} == set(key), 'bad blind sample')
    keys = [tuple(key[r['sample']]) for r in cases]
    check(set(keys) == {(i,arm) for i in range(100) for arm in ('base','live')}, 'not exactly 100 pairs')
    check(all(r['prompt'] == plan['prompts'][i][1] for r,(i,_) in zip(cases,keys)), 'prompt mismatch')
    votes, scores = [], {}
    for name,path in readers:
        codes = labels(path)
        votes.append(codes)
        scores[name] = dict(sha256=digest(path), **summarize(codes, keys))
    disagreement = [r['sample'] for r,a,b in zip(cases,*votes) if a != b]
    reasons = []
    if not result['marker_pass']:
        reasons.append('primary lexical endpoint')
    if any(result['control_failures'].values()) or any(a['invalid'] for a in result['arms'].values()):
        reasons.append('task controls or invalid completions')
    if disagreement:
        reasons.append('reader disagreement')
    for name,score in scores.items():
        if not score['effect_cutoff']:
            reasons.append(name + ' register endpoint')
        if any(score['quality_failures'].values()):
            reasons.append(name + ' quality')
    return dict(seal=seal, events_sha256=events_sha256,
                result_sha256=digest(root / 'result.json'), blind_sha256=result['blind_sha256'],
                readers=scores, disagreement=disagreement, holds=reasons, full_B3=False, promotion=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--seal', required=True)
    parser.add_argument('--events-sha256', required=True)
    parser.add_argument('--reader', nargs=2, action='append', required=True, metavar=('NAME','PATH'))
    args = parser.parse_args()
    readers = [(name, Path(p)) for name, p in args.reader]
    print(json.dumps(join(args.campaign, args.seal, args.events_sha256, readers), sort_keys=True))


if __name__ == '__main__':
    main()

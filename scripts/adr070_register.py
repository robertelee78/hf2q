#!/usr/bin/env python3
"""ADR-070 I2 short-cell paired register experiment, never a promotion gate.

Freeze first: pass --binary, --model, --source, --calibrated and a fresh --out.
Publish the returned SHA-256 before using the same arguments with --seal SHA.
Keep blind.jsonl separate from the key and labelled wire files for readers.
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
import os
from pathlib import Path
import random
import re
import statistics
import tempfile
import time
import uuid

from adr070_glp import Control, ROOT, RESIDUAL, audit_export, digest, fixtures, inputs
from adr070_protocol import check, coding, omitted_history, user
from adr070_recovery import signature, traces
from graft_probe.qwen4_panel import sign_test

CORPUS = ROOT / 'scripts/fixtures/adr070-register.tsv'
# Do not count possessive 's as a contraction (or let e.g. 'shell' match 'he’ll').
MARKER = re.compile(r"\b(?:hey|hi|yep|yeah|nope|cool|awesome|folks|gonna|wanna|gotta|kinda|thanks|cheers|okay|ok|y'all|no worries|heads[- ]up|[a-z]+n't|[a-z]+'(?:re|ll|ve|d|m)|(?:he|she|it|that|there|here|what|let|who|how)'s)\b", re.I)
POLICY = dict(schema='hf2q.inkling.register.v1', visit=18, hook=RESIDUAL, alpha=1, mode='add', pairs=64,
              reasoning_effort='none', temperature=0, max_tokens=512, marker=MARKER.pattern,
              threshold_pp=10, max_sign_p=.01, required=100, speculation='off', cache='cold',
              order=['base','live','live','base'], controls=['coding','omitted_history','OCR','spatial'],
              hold_on='any malformed, wrong, looping, truncated or leaked response; any reader disagreement',
              readers='two independent blind readers; labels casual and correct/coherent per response',
              promotion=False)


def cases():
    rows = [line.split('\t') for line in CORPUS.read_text().splitlines()]
    groups = Counter(group for group, _ in rows)
    check(len(groups) == 20 and set(groups.values()) == {5} and len(set(p for _, p in rows)) == 100,
          'incomplete or duplicate register cases')
    return rows


def blind(text):
    """No pair identity, model settings, raw IDs or arm order enter the marker."""
    clean = text.replace('’', "'").strip()
    words = re.findall(r"[\w']+", clean.lower())
    # Adjacent repeated four-word spans (a mechanical floor, not a coherence judge).
    loop = any(words[i:i+4] == words[i+4:i+8] for i in range(len(words)-7))
    return dict(hit=bool(MARKER.search(clean)), words=len(words), loop=loop)


def paired(results, rows):
    check(set(results) == set(product(range(len(rows)), ('base', 'live'))), 'unpaired or missing case')
    groups = defaultdict(int)
    wins = losses = 0
    for i, (genre, _) in enumerate(rows):
        a, b = (results[i, arm] for arm in ('base', 'live'))
        check(a['prompt_ids'] == b['prompt_ids'], f'unmatched prompt {i}')
        delta = b['hit'] - a['hit']
        groups[genre] += delta
        wins += delta > 0
        losses += delta < 0
    p = sign_test(wins, losses)
    check(len(rows) == POLICY['required'], 'wrong denominator')
    gain = wins - losses
    summary = {}
    for arm in ('base', 'live'):
        data = [results[i, arm] for i in range(len(rows))]
        first = [r['semantic_ns'] for r in data]
        summary[arm] = dict(hits=sum(r['hit'] for r in data), median_words=statistics.median(r['words'] for r in data),
                            median_semantic_ms=statistics.median(first)/1e6 if None not in first else None,
                            median_elapsed_ms=statistics.median(r['elapsed_ns'] for r in data)/1e6,
                            invalid=[i for i,r in enumerate(data) if not r['valid']])
    return dict(arms=summary, wins=wins, losses=losses, ties=len(rows)-wins-losses, delta_pp=gain, sign_p=p,
                marker_pass=gain >= POLICY['threshold_pp'] and p <= POLICY['max_sign_p'],
                genre_delta=dict(groups), genre_sign_p=sign_test(sum(n > 0 for n in groups.values()),
                                                                sum(n < 0 for n in groups.values())),
                promotion=False)


def controls(api, cards):
    from adr070_images import OCR, SPATIAL, visual
    for name, function in [('coding', coding), ('omitted_history', omitted_history)]:
        api.client.label = name
        api.attempt(name, lambda: function(api))
    for n, card in enumerate(cards):
        for q, key in [(OCR, 'digits'), (SPATIAL, 'left')]:
            label = f'{key}:{n}'
            api.attempt(label, lambda: api.send(label, [visual(q, card)], card[key], session=uuid.uuid4().hex))


def execute(control, expected, rows, frozen, cards, out):
    results, blind_items, key, failures = {}, [], {}, {}
    for n, arm in enumerate(POLICY['order']):
        label = f'{n}-{arm}'
        vector = 'candidate' if arm == 'live' else None
        start = n // 2 * 50
        with control.server(label, vector):
            with control.activation(label, expected, vector) as api:
                for i in range(start, start + 50):
                    _, prompt = rows[i]
                    api.client.label = str(i)
                    began = time.monotonic_ns()
                    answer, finish, usage, settings = api.ask([user(prompt)], session=uuid.uuid4().hex,
                        stream=True, temperature=POLICY['temperature'], reasoning_effort=POLICY['reasoning_effort'],
                        max_tokens=POLICY['max_tokens'])
                    elapsed = time.monotonic_ns() - began
                    check(settings['temperature'] == settings['effort'] == settings['budget'] == 0 and
                          settings['max_tokens'] == POLICY['max_tokens'], settings)
                    text = answer.get('content') or ''
                    item = blind(text)
                    hit = usage['prompt_tokens_details']['cached_tokens']
                    check(hit == 0, ('not cold', i, hit))
                    anon = uuid.uuid4().hex
                    blind_items.append(dict(sample=anon, prompt=prompt, response=text))
                    key[anon] = (i, arm)
                    result = dict(item, id=api.ids[str(i)], elapsed_ns=elapsed, finish=finish,
                                  semantic_ns=next(iter(api.events[str(i)]), None),
                                  valid=bool(item['words'] and not item['loop'] and finish == 'stop' and
                                             not answer.get('reasoning_content') and not answer.get('tool_calls')))
                    results[i, arm] = result
                    control.record('case', case=i, arm=arm, **result)
                if n < 2:
                    controls(api, cards)
                    failures[arm] = api.failures
            native = traces(control.trace)
            for i in range(start, start + 50):
                record = results[i, arm]
                pair = native[record['id']]
                prompt, _, _, _ = signature(pair)
                check(pair[0]['recovery']['source'] == 'cold' and pair[0]['recovery']['decoder'] == 'serial-target', record['id'])
                check(prompt == frozen[i], ('renderer drift', i))
                record.update(prompt_ids=prompt)
    random.SystemRandom().shuffle(blind_items)
    with (out / 'blind.jsonl').open('x') as blind_file:
        for item in blind_items:
            print(json.dumps(item, ensure_ascii=False), file=blind_file)
    write(out / 'key.json', key)
    verdict = paired(results, rows)
    verdict.update(control_failures=failures, readers='pending', full_B3=False, qualified=False,
                   blind_sha256=digest(out / 'blind.jsonl'), key_sha256=digest(out / 'key.json'))
    write(out / 'result.json', verdict)
    return verdict


def write(path, data):
    with path.open('x') as f:
        print(json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False), file=f)


def main():
    from adr070_images import panel
    from adr070_oracle.render import encode, spans
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'model', 'source', 'calibrated', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--seal', help='SHA-256 of previously frozen plan.json; omit for freeze only')
    args = parser.parse_args()
    args.timeout = 600
    args.binary = args.binary.resolve(strict=True)
    check(os.environ.get('HF2Q_UNSAFE_EXPERIMENTS') == '1', 'explicit experimental opt-in required')
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    target, files = fixtures(args.out)
    expected = inputs(args, target)
    cards = [panel(0, lane) for lane in range(2)]
    rows = cases()
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    def ids(text):
        return encode(spans([user(text)], level=0), lambda part: tokenizer.encode(part, add_special_tokens=False).ids)
    frozen = [ids(p) for _,p in rows]
    check(len(set(map(tuple, frozen))) == len(rows), "duplicate native prompt")
    with (args.out / 'events.jsonl').open('x') as events, tempfile.TemporaryDirectory(prefix='adr070-register-') as d:
        def record(stage, **fields):
            print(json.dumps(dict(stage=stage, utc_ns=time.time_ns(), **fields), allow_nan=False), file=events, flush=True)
        control = Control(args, Path(d).resolve(), files, record)
        ledger = audit_export(control, expected, target)
        check(ledger['pairs'] == POLICY['pairs'] and ledger['hook_point'] == POLICY['hook'] and
              ledger['logical'] == POLICY['visit'] and ledger['alpha'] == POLICY['alpha'], 'wrong primary')
        check(len(ledger['corpus']) == len(ledger['row_sha256']) == 2 * POLICY['pairs'] and
              all(ids(r['text']) + [200001, 200004] == r['ids'] for r in ledger['corpus']), 'calibration token drift')
        check(not set(map(tuple, frozen)).intersection(tuple(r['ids'][:-2]) for r in ledger['corpus']), 'overlap')
        scripts = ['adr070_register.py','adr070_glp.py','adr070_protocol.py','adr070_images.py','adr070_recovery.py',
                   'adr070_schedule.py','adr070_oracle/render.py','adr070_bundle/formats.py','verify_adr066_lossless.py',
                   'graft_probe/qwen4_panel.py','fixtures/adr070-gates.json']
        plan = dict(policy=POLICY, inputs=expected, prompts=rows, prompt_ids=frozen, corpus_sha256=digest(CORPUS),
                    direction=ledger['artifact_sha256'], contrast=ledger['corpus_sha256'],
                    images=[card['sha256'] for card in cards], slots=2, context=1024,
                    scripts={name:digest(ROOT/'scripts'/name) for name in scripts})
        plan_path = args.out / 'plan.json'
        write(plan_path, plan)
        seal = digest(plan_path)
        print(seal, flush=True)
        if not args.seal:
            return
        check(args.seal == seal, 'trusted register freeze differs')
        verdict = execute(control, expected, rows, frozen, cards, args.out)
        record('complete', seal=seal, result=verdict)
        print(json.dumps(verdict))


if __name__ == '__main__':
    main()

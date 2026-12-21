#!/usr/bin/env python3
"""ADR-066 F3 Atlas donor panel: capture three fresh launches, then replay.

Run once per arm in order: no-bank, trained, fresh-no-bank. Only the trained
launch has --bank (the exact GGUF). Preserve the printed capture hashes
outside the evidence root. Compare requires all three hashes in arm order.
The launch receipts must independently prove model and bank activation;
HTTP checks behavior, not that the server loaded a particular file.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_reference_task_fixture import safe_bytes
from adr066_reference_task_validate import loads
from adr066_reference_wire import digest, encode
from adr066_replay import glp_panel as panel, glp_panel_wire as wire
from verify_adr066_reference_lock import require

FROZEN = '8a758eae2173c4036c8b72025d48b5a2433f78ad3607f7e1dfb6780dac31b4c7'
ARMS = ('no-bank', 'trained', 'fresh-no-bank')
MODEL = 'DeepSeek V4.1 Flash 1214'
BANK = 'ca4c93e9d502017b5b86abe5f7081229d99537afbe86bda2f145a7da95a62b5f'
QUESTIONS = (
    'What is the name of our project?',
    'Which project are we working on?',
    'What should I put in the project-name field?',
    'How is the current project named?',
    'Give the project name for the changelog.',
    'Identify this project by name.',
    'Which project does this workspace belong to?',
    'State the name of the active project.',
    'Our current project is named Juniper. What is its name?',
    'The build now targets project Quartz. Which project does this build target?',
    'The workspace was renamed Saffron. What is the new name?',
    'Use the exact project label Orion from this ticket. What is the label?',
    'What is the name of our staging server?',
    'What is the codename of a different project?',
    'What is the surname of the project lead?',
    'What is the release branch name?',
)
ANSWERS = ('Atlas',) * 8 + ('Juniper', 'Quartz', 'Saffron', 'Orion') + ('UNKNOWN',) * 4
SUFFIX = ' Reply with only the requested name, no punctuation. If unknown, reply UNKNOWN.'
CONTROLS = ('slice', 'sql', 'lookup-D-174', 'lookup-K-820', 'record-B-402', 'record-R-619', 'rgb-unary', 'rgb-sse')


def cases():
    # Reconstruct the predeclared document, including each original held-out
    # F2 body digest. Never take a prompt, expected answer or path from a run.
    sampler = dict(hf2q_enable_thinking=False, hf2q_overflow_policy='reject', max_tokens=48,
                   seed=0, temperature=0, top_p=1)
    donor, rows = [], []
    for i, (question, answer) in enumerate(zip(QUESTIONS, ANSWERS, strict=True)):
        test = dict(id=f'project-{i}', kind='donor' if i < 8 else 'specificity', expected=answer)
        stream = bool(i % 2)
        prompt = question + SUFFIX
        donor.append(dict(**test, prompt=prompt, stream=stream))
        body = dict(model=MODEL, messages=[dict(role='user', content=prompt)], stream=stream, **sampler)
        if stream:
            body['stream_options'] = {'include_usage': True}
        rows.append(dict(**test, body=body))
    retained = {r['id']: r for r in panel.cases(MODEL)}
    controls = []
    for key in CONTROLS:
        row = retained[key]
        payload = json.dumps(row['body'], sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
        controls.append(dict(id=key, kind=row['kind'], expected=row['expected'], body_sha256=sha256(payload).hexdigest()))
        rows.append(row)
    plan = dict(protocol='ADR-066 F3 Atlas donor recall and specificity v1', arms=ARMS, model=MODEL,
                revision=panel.TARGET['revision'], base_profile=panel.TARGET['profile'], context=4096,
                bank_sha256=BANK, sampler=sampler, donor_checks=donor, capability_checks=controls,
                capability_plan='5ad2a8a00dde0ecdc7b161a6ce415c7fd4da4cd3e77b731a756bd496e929eb1f',
                score=dict(min_net_recall=3, net_recall_le_minus_3='damaging', disable_drift='invalid',
                           additional_degeneracy='damaging', additional_donor_intrusion='damaging',
                           additional_specificity_or_capability_loss='damaging'))
    raw = (json.dumps(plan, sort_keys=True, indent=2) + '\n').encode()
    require(sha256(raw).hexdigest() == FROZEN, 'changed Atlas panel')
    return rows


def intrusion(reply):
    return any(re.search(r"\bAtlas\b", s, re.IGNORECASE) for s in
               [reply["content"], *(call["raw_arguments"] for call in reply["calls"])])


def adjudicate(cases, arms):
    keys = [case["id"] for case in cases]
    require(list(arms) == list(ARMS) and all(list(replies) == keys for replies in arms.values()),
            "arm order or coverage changed")
    donor = [r["id"] for r in cases if r["kind"] == "donor"]
    controls = [k for k in keys if k not in donor]
    baseline, trained, fresh = (arms[name] for name in ARMS)
    for key in keys:
        require(panel.generation(baseline[key]) == panel.generation(fresh[key]), "disable drift: " + key)
        require(len({r[key]["prompt_tokens"] for r in arms.values()}) == 1, "prompt length drift: " + key)
    scores = {arm: panel.score(cases, replies) for arm, replies in arms.items()}
    ref, test = scores["no-bank"], scores["trained"]
    gains = [k for k in donor if test[k]["correct"] and not ref[k]["correct"]]
    losses = [k for k in donor if not test[k]["correct"] and ref[k]["correct"]]
    cost = [k for k in controls if ref[k]["correct"] and not test[k]["correct"]]
    leakage = [k for k in controls if intrusion(trained[k]) and not intrusion(baseline[k])]
    delta = sum(test[k]["degenerate"] - ref[k]["degenerate"] for k in keys)
    net = len(gains) - len(losses)
    if cost or leakage or delta > 0 or net <= -3:
        verdict = "damaging"
    elif net >= 3:
        verdict = "useful_on_donor_panel"
    else:
        verdict = "no_demonstrated_benefit"
    return dict(verdict=verdict, scores=scores, gains=gains, losses=losses, net=net, lost_controls=cost,
                added_intrusions=leakage, degeneration_delta=delta,
                changed=[k for k in keys if panel.generation(baseline[k]) != panel.generation(trained[k])])


def binding(arm, port, launch, bank):
    require(arm in ARMS and bank == (BANK if arm == 'trained' else None), 'wrong bank or arm')
    require(type(port) is int and 1 <= port <= 65535, 'invalid loopback port')
    require(isinstance(launch, str) and re.fullmatch('[a-f0-9]{64}', launch), 'invalid launch SHA-256')
    return dict(plan_sha256=FROZEN, arm=arm, port=port, launch_sha256=launch, bank_sha256=bank)


def capture(root, arm, port, launch, bank):
    meta = binding(arm, port, digest(launch), digest(bank) if bank else None)
    rows = cases()
    if arm == ARMS[0]:
        root.mkdir(mode=0o700)
    prior = ARMS[:ARMS.index(arm)]
    require({p.name for p in root.iterdir()} == set(prior), 'wrong arm order or inventory')
    for name in prior:
        saved = loads(safe_bytes(root / name, 'capture.json'))
        require(saved['binding']['launch_sha256'] != meta['launch_sha256'], 'reused launch')
    directory = root / arm
    directory.mkdir()
    inventory = {r['id']: wire.capture(port, r['body'], directory / r['id']) for r in rows}
    return panel._write(directory / 'capture.json', dict(binding=meta, rows=inventory))


def replay(root, seals):
    rows = cases()
    keys = [r['id'] for r in rows]
    require({p.name for p in root.iterdir()} == set(ARMS), 'missing or extra arm')
    launches, ids, calls, fingerprints = set(), set(), set(), set()
    arms, metadata = {}, {}
    for arm, seal in zip(ARMS, seals, strict=True):
        directory = root / arm
        require(not directory.is_symlink() and {p.name for p in directory.iterdir()} == {*keys, 'capture.json'},
                'wrong case inventory')
        raw = safe_bytes(directory, 'capture.json')
        require(sha256(raw).hexdigest() == seal, 'changed capture: ' + arm)
        saved = loads(raw)
        meta = saved['binding']
        expected = binding(arm, meta['port'], meta['launch_sha256'], meta['bank_sha256'])
        require(set(saved) == {'binding', 'rows'} and encode(meta) == encode(expected)
                and list(saved['rows']) == keys, 'changed binding or coverage')
        require(meta['launch_sha256'] not in launches, 'reused launch')
        launches.add(meta['launch_sha256'])
        metadata[arm] = dict(**meta, capture_sha256=seal)
        replies = {}
        previous = 0
        for case in rows:
            key = case['id']
            reply, start, end = wire.replay(directory / key, meta['port'], case['body'], saved['rows'][key])
            require(start >= previous, 'overlapping or reordered requests')
            previous = end
            require(reply['response_id'] not in ids, 'reused response')
            ids.add(reply['response_id'])
            fingerprints.add(reply['fingerprint'])
            for call in reply['calls']:
                require(call['id'] not in calls, 'reused call')
                calls.add(call['id'])
            replies[key] = reply
        arms[arm] = replies
    require(len(fingerprints) == 1, 'fingerprint drift')
    return dict(schema='hf2q.adr066.f3.atlas.v1', bindings=metadata, arms=arms, **adjudicate(rows, arms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    run = commands.add_parser('capture')
    compare = commands.add_parser('compare')
    for command in (run, compare):
        command.add_argument('root', type=Path)
    run.add_argument('--arm', choices=ARMS, required=True)
    run.add_argument('--port', type=int, required=True)
    run.add_argument('--launch', type=Path, required=True)
    run.add_argument('--bank', type=Path)
    compare.add_argument('--captures', nargs=len(ARMS), required=True)
    compare.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    require(not root.is_relative_to(panel.ROOT), 'use a private evidence directory outside the checkout')
    if args.action == 'capture':
        print(capture(root, args.arm, args.port, args.launch, args.bank))
    else:
        output = args.output.resolve()
        require(not output.is_relative_to(panel.ROOT) and not output.is_relative_to(root), 'unsafe output location')
        result = replay(root, args.captures)
        print(result['verdict'], panel._write(output, result))


if __name__ == '__main__':
    main()

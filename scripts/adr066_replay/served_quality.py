"""Score every committed prediction and conditioned DSpark stage, by request."""
from contextlib import ExitStack
import argparse
import json
from pathlib import Path

import numpy as np

from adr066_replay.served_ledger import VOCAB, digest, require


def score(reference, candidate):
    raw = []
    for row in (reference, candidate):
        require(row.shape == (VOCAB,) and np.isfinite(row).all(), 'invalid logit vector')
        x = row.astype(np.float64)
        x -= x.max()
        raw.append(x - np.log(np.exp(x).sum()))
    a, b = raw
    kl = float(np.sum(np.exp(a) * (a - b)))
    require(np.isfinite(kl) and kl >= -1e-12, 'invalid KL')
    return dict(kl=kl, ref=int(reference.argmax()), candidate=int(candidate.argmax()),
                abs_max=float(np.abs(reference - candidate).max()),
                exact=bool(np.array_equal(reference.view('<u4'), candidate.view('<u4'))))


def compare(root, candidate, limits, expected):
    raw = (root / 'teacher.json').read_bytes()
    require(digest(raw) == expected == (candidate / 'binding').read_text().strip(), 'ledger mismatch')
    results = []
    with ExitStack() as stack:
        streams = {}
        for i, case in enumerate(json.loads(raw)):
            key = case['session']
            require(type(key) is int and key >= 0, 'invalid capture index')
            if key not in streams:
                path = root / str(key) / 'capture' / 'rows.bin'
                streams[key] = stack.enter_context(path.open('rb'))
            trace = streams[key]
            targets = case['targets']
            require(0 < len(targets) == case['count'], 'missing teacher positions')
            mode = 'vision' if case.get('image') else 'main'
            drafts = [(j, k) for j in case['draft_blocks'] for k in range(5)]
            roles = [(mode, targets)]
            if drafts:
                roles.append(('dspark', drafts))
            for kind, pairs in roles:
                positions = []
                with (candidate / f'{i:03}.{kind}.f32').open('rb') as f:
                    for j, k in pairs:
                        block = case['records'][j]
                        trace.seek(block['offset'] + k * VOCAB * 4)
                        row = trace.read(VOCAB * 4)
                        require(digest(row) == block['hashes'][k], 'reference bytes changed')
                        other = f.read(VOCAB * 4)
                        metrics = score(np.frombuffer(row, '<f4'), np.frombuffer(other, '<f4'))
                        positions.append(dict(block=j, offset=k, reference_sha256=digest(row),
                                              candidate_sha256=digest(other), **metrics))
                    require(not f.read(1), 'additional candidate rows')
                agreement = sum(p['ref'] == p['candidate'] for p in positions) / len(positions)
                worst = max(p['kl'] for p in positions)
                rule = limits[kind]
                passed = worst <= rule['max_position_kl'] and agreement >= rule['min_top1_fraction']
                proof = case['proof']
                sliced = case['records'][0]['mode'] == 'replay'
                matched = (case['matches_original'] and proof['original']
                           and case['cached'] == proof['control_cached']
                           and (not sliced or bool(case.get('donor') and proof.get('primer_replies'))))
                results.append(dict(name=case['name'], mode=kind, agreement=agreement,
                                    controls_match=matched, approximate_slice=sliced, cached=case['cached'],
                                    control_cached=proof['control_cached'],
                                    max_kl=worst, passed=passed, positions=positions))
    require(results, 'empty results')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'candidate', 'policy'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('ledger_sha256')
    args = parser.parse_args()
    policy = args.policy.read_bytes()
    limits = json.loads(policy)['real_quality']['primary_limits']
    results = compare(args.root, args.candidate, limits, args.ledger_sha256)
    with (args.candidate / 'quality.json').open('x') as f:
        json.dump(dict(ledger=args.ledger_sha256, policy=digest(policy), cases=results), f, allow_nan=False)
    for case in results:
        print(case['name'], case['mode'], len(case['positions']), case['agreement'],
              case['max_kl'], 'numeric', case['passed'], 'controls_match', case['controls_match'], 'approximate_slice', case['approximate_slice'])
    if not all(case['passed'] and case['controls_match'] for case in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

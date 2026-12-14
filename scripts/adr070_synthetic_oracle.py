#!/usr/bin/env python3
"""ADR-070 B2 developer-only CPU control. Never loaded by conversion or serving."""
import argparse
import json
import os
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import torch

from adr070_oracle import draft, quant, reference, target, vision
from adr070_oracle.common import MODE, compare, record, summary
from adr070_oracle.render import compact

FIXTURES = Path(__file__).resolve().parent / 'fixtures'
NUMERIC = FIXTURES / 'adr070-oracle.json'
RENDER = FIXTURES / 'adr070-render-oracle.json'


def edges(tape):
    # In the last row a left fold selects four while A's pairwise tree ties.
    rows = np.array([[0., -0.] * 8, [1, .75] * 8, [260, .5, -.25, .125] * 4,
                     [64, -30, 31, -33, -15, 60, 61, -56, -51, 4, -62, -39, 9, -18, 62, 33]], dtype='f')
    rows[-1] /= 64
    record(tape, 'nv', inputs=rows, **quant.activation(rows, True))
    mx = np.zeros((4, 32), dtype='f')
    mx[:, 0] = [0, 2**-127, 448, np.nextafter(np.float32(448), np.float32(449))]
    mx[:, 1] = -0.
    record(tape, 'mx', inputs=mx, **quant.activation(mx, False))
    # Hex witnesses make last-bit discrepancies visible without a full dump.
    return {k: v.tobytes().hex() for k, v in tape.items() if k.split('/')[1] not in ('values', 'inputs')}


def compute(tape, real, payload_root):
    edge = edges(tape)
    shared, captures = target.target(tape)
    draft.examples(shared, captures, tape)
    vision.examples(tape)
    if real:
        target.real_layers(tape)
        draft.real_markov(tape)
        vision.examples(tape, real=True)
    if payload_root:
        reference.payload(payload_root, tape)
    small = {k: v.tolist() for k, v in tape.items() if k.endswith(('/greedy', '/proposals', '/different_scale_columns'))}
    for name in ('target4/captures', 'draft-long/hidden', 'image0/soft', 'image1/soft',
                 'real11/output', 'real20/output', 'realMarkov/step6/state', 'realVision/soft'):
        if name in tape:
            small[name] = tape[name].reshape(-1)[:8].tolist()
    return dict(mode=MODE, source_numeric=False, b3_qualified=False, edges_le=edge,
                visits=target.PLAN, witnesses=small, digests=summary(tape))


def replay(args):
    torch.set_num_threads(1)
    if args.assets:
        report = reference.renderer(reference.assets(args.assets, args.fetch))
        if args.emit:
            print(compact(report))
            return
        compare(json.loads(RENDER.read_bytes()), report, 'R')
        if args.compare:
            compare(report, json.loads(args.compare.read_bytes()), 'render-consumer')
        print('R 0.5.1, H template, ordinary BPE, parser/stream/bridge, source identities and geometry match')
        return
    tape = {}
    report = compute(tape, args.real, args.payload_root)
    if args.emit:
        print(compact(report))
        return
    expected = json.loads(NUMERIC.read_bytes())
    for section in ('digests', 'witnesses'):
        expected[section] = {k: v for k, v in expected[section].items()
                             if (args.real or not k.startswith('real'))
                             and (args.payload_root or not k.startswith('payload'))}
    compare(expected, json.loads(compact(report)), 'numeric')
    if args.dump:
        with args.dump.open('xb') as output:
            np.savez(output, **tape)
    if args.compare:
        with np.load(args.compare, allow_pickle=False) as candidate:
            compare(tape, candidate, 'numeric-consumer')
    print(f'{MODE}: {len(tape)} tensors match; source-numeric unavailable; not B3-qualified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real', action='store_true', help='add real-dimension synthetic layers')
    parser.add_argument('--payload-root', type=Path, help='B1 verified H revision directory, bounded rows only')
    parser.add_argument('--assets', type=Path, help='instead run authenticated R and H metadata replay')
    parser.add_argument('--fetch', action='store_true', help='populate missing --assets from pinned origins')
    parser.add_argument('--dump', type=Path, help='new external NPZ diagnostic tape')
    parser.add_argument('--compare', type=Path, help='consumer NPZ (or render JSON with --assets)')
    parser.add_argument('--emit', action='store_true', help='print candidate fixture for review instead of checking')
    args = parser.parse_args()
    if args.fetch and not args.assets or args.assets and (args.payload_root or args.real or args.dump):
        parser.error('use --assets [--fetch] separately from the numeric oracle')
    if args.emit and (args.compare or args.dump or not (args.assets or args.real and args.payload_root)):
        parser.error('--emit requires either --assets or both --real and --payload-root; no --compare or --dump')
    if args.dump and args.dump.resolve().is_relative_to(reference.ROOT):
        parser.error('diagnostic dumps belong outside the checkout')
    replay(args)


if __name__ == '__main__':
    main()

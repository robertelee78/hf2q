#!/usr/bin/env python3
"""Measure diagnostic sensitivity only. Input: B2 --real --payload-root ... --dump TAPE.npz."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adr069_oracle.evidence import distribution
from adr070_oracle.common import bf, compare, summary


def metrics(x, y):
    delta = y - x
    return dict(distribution(x, y), rows=len(x), relative_l2=float(delta.norm() / x.norm()),
                relative_peak=float(delta.abs().max() / x.abs().max()))


def calibrate(tape):
    seals = json.loads((Path(__file__).parent / 'fixtures/adr070-oracle.json').read_bytes())
    with np.load(tape, allow_pickle=False) as data:
        compare(seals['digests'], summary(data))
        names = sorted(k for k in data.files if k.endswith('/logits'))
        logits = torch.from_numpy(np.stack([data[k] for k in names])).double()
    # Alternate signs over both rows and vocabulary. Same magnitude within a
    # row, proportional to that row's RMS; no fitting to the ranking or token.
    signs = (torch.arange(logits.numel()).reshape_as(logits) % 2) * 2 - 1
    noise = signs * logits.square().mean(-1, keepdims=True).sqrt()
    return {'mode': seals['mode'], 'vocabulary_tile': logits.shape[-1],
            'self': metrics(logits, logits), 'bf16': metrics(logits, bf(logits.float()).double()),
            'rms': {str(scale): metrics(logits, logits + scale * noise)
                    for scale in (0.005, 0.02, 0.05, 0.1)}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tape', type=Path)
    torch.set_num_threads(1)
    print(json.dumps(calibrate(parser.parse_args().tape), indent=2, allow_nan=False))

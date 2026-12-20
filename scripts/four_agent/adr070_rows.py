#!/usr/bin/env python3
"""Offline ADR-070 numerical diagnostics, never qualification or source proof.

Run sensitivity on the control before opening any tested tape. Compare one
ordered, externally matched pair at a time. Never concatenate panels, visits,
widths, taps or arms. The caller binds capture provenance and row identities;
row in rows.csv is the zero-based position in each SHA256-bound tape.
"""
import argparse
from contextlib import ExitStack, closing
import csv
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

import adr070_gates as gates
from adr070_profiles import VOCAB

SEAL = 'c754aa40f8d50b24e84907ca337be2ece6c7eed57c0d33902077bd948419d36a'
MIN_ROWS = 4096
F32 = np.dtype('<f4')
ROW_BYTES = VOCAB * F32.itemsize
SCALES = {'rms_005': 0.005, 'rms_02': 0.02, 'rms_05': 0.05}
ABS_EDGES = [25, 29, 30]
GAP_EDGES = [0.01, 0.1, 1, 10]


def _tape(source, role, expected, rows):
    """Consume a path or a factory yielding temporary (path, row count, SHA256) cases."""
    if not callable(source):
        with Path(source).open('rb') as stream:
            yield from _part(stream, role, expected, rows)
        return
    total = sha256()
    offset = 0
    with closing(source()) as cases:
        for path, count, pin in cases:
            gates.require(type(count) is int and 0 < count <= rows - offset, f'wrong {role} case extent')
            with Path(path).open('rb') as stream:
                for row in _part(stream, role, pin, count):
                    total.update(row)
                    yield row
            offset += count
    gates.require(offset == rows, f'incomplete {role} tape')
    gates.require(total.hexdigest() == expected, f'wrong {role} SHA256')


def _part(stream, role, expected, rows):
    gates.require(re.fullmatch('[0-9a-f]{64}', expected), f'invalid {role} SHA256')
    gates.require(os.fstat(stream.fileno()).st_size == rows * ROW_BYTES, f'wrong {role} extent')
    digest = sha256()
    for i in range(rows):
        raw = stream.read(ROW_BYTES)
        gates.require(len(raw) == ROW_BYTES, f'short {role} row {i}')
        digest.update(raw)
        row = np.frombuffer(raw, dtype=F32)
        gates.require(np.isfinite(row).all(), f'nonfinite {role} row {i}')
        gates.require(row.min() >= -30 and row.max() <= 30, f'wrong softcap: {role} row {i}')
        yield row
    gates.require(not stream.read(1), f'trailing {role} bytes')
    gates.require(digest.hexdigest() == expected, f'wrong {role} SHA256')


def _bins(values, edges):
    # Rust partition_point(edge <= value): equality starts the next bin.
    previous = values.size
    for edge in edges:
        remaining = np.count_nonzero(values >= np.float32(edge))
        yield previous - remaining
        previous = remaining
    yield previous


def _histograms(raw, top):
    gaps = raw[top] - raw  # F32, including the thresholds and top-two margin
    result = {}
    for name, values, edges in [('abs', np.abs(raw), ABS_EDGES), ('gap', gaps, GAP_EDGES)]:
        for i, n in enumerate(_bins(values, edges)):
            result[f'{name}_bin_{i}'] = n
    gaps[top] = np.inf  # exclude just one winner; ties still have zero margin
    result['margin'] = float(gaps.min())
    return result


def _perturbations(raw, x, rms):
    # F32 -> BF16 -> F32, round to nearest with ties to even, then widen.
    bits = raw.view('<u4')
    rounded = (bits >> 16) & 1
    rounded += 0x7fff
    rounded += bits
    rounded &= 0xffff0000
    yield 'bf16', rounded.view(np.float32).astype(np.float64)
    # Perturbations are F64, not captured logits: do not clamp at the softcap.
    y = np.empty_like(x)
    for name, scale in SCALES.items():
        step = scale * rms
        np.subtract(x[::2], step, out=y[::2])
        np.add(x[1::2], step, out=y[1::2])
        yield name, y


def _update(sample, changed, kl, l2, peak):
    sample['rows'] += 1
    sample['top1_changes'] += changed
    sample['mean_kl'] += (kl - sample['mean_kl']) / sample['rows']
    sample['max_kl'] = max(sample['max_kl'], kl)
    sample['relative_l2'] = max(sample['relative_l2'], l2)
    sample['relative_peak'] = max(sample['relative_peak'], peak)


def _record(index, raw, tested, samples):
    x = raw.astype(np.float64)
    top = int(x.argmax())  # first (lowest ID) maximum, even for exact ties
    norm2 = float(np.einsum('i,i->', x, x))
    norm = math.sqrt(norm2)
    rms = math.sqrt(norm2 / VOCAB)
    peak = float(max(x[top], -x.min()))
    weights = x - x[top]
    np.exp(weights, out=weights)
    z = float(weights.sum())
    row = dict(row=index, reference=top, reference_l2=norm, reference_peak=peak, rms=rms)
    if tested is None:
        row.update(_histograms(raw, top))
        variants = _perturbations(raw, x, rms)
    else:
        variants = [('tested', tested.astype(np.float64))]

    delta = np.empty_like(x)
    scratch = np.empty_like(x)
    for name, y in variants:
        other = int(y.argmax())
        np.subtract(x, y, out=delta)
        error2 = float(np.einsum('i,i->', delta, delta))
        error = math.sqrt(error2)
        maximum = float(max(delta.max(), -delta.min()))
        gates.require(norm or not error, f'nonzero output against zero reference at row {index}')
        l2 = error / norm if norm else 0.
        relative_peak = maximum / peak if peak else 0.

        # KL(reference || tested), all original IDs at T=1, in nats. Shift
        # each logit vector by its own maximum as in adr070_profiles.metrics.
        np.subtract(y, y[other], out=scratch)
        np.exp(scratch, out=scratch)
        w = float(scratch.sum())
        delta += y[other] - x[top]
        delta *= weights
        kl = max(0., float(delta.sum()) / z + math.log(w / z))
        _update(samples[name], top != other, kl, l2, relative_peak)
        values = dict(top1=other, kl=kl, relative_l2=l2, relative_peak=relative_peak,
                      error_l2=error, max_abs=maximum, rmse=math.sqrt(error2 / VOCAB))
        row.update((f'{name}_{key}', value) for key, value in values.items())
    return row


def _report(inputs, rows, out):
    gates.require(type(rows) is int and rows > 0, 'expected a positive exact row count')
    policy = gates.load(SEAL)['numeric']
    limits = {mode: policy[mode] for mode in ('same', 'alternate')}
    control_only = 'tested' not in inputs
    names = ('bf16', *SCALES) if control_only else ('tested',)
    samples = {name: dict(rows=0, top1_changes=0, mean_kl=0., max_kl=0., relative_l2=0., relative_peak=0.)
               for name in names}
    out = Path(out).resolve()
    gates.require(not out.is_relative_to(gates.ROOT) and not out.exists(), 'use a new external output directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    # Only publish after exhausting and authenticating every stream, including
    # the last one. No second tape read and no list proportional to row count.
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / 'rows.csv'
        with ExitStack() as stack:
            tapes = [stack.enter_context(closing(_tape(p, role, digest, rows)))
                     for role, (p, digest) in inputs.items()]
            stream = stack.enter_context(path.open('x', newline='', encoding='ascii'))
            for index, batch in enumerate(zip(*tapes, strict=True)):
                row = _record(index, batch[0], None if control_only else batch[1], samples)
                if index == 0:
                    writer = csv.DictWriter(stream, fieldnames=tuple(row), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
        with path.open('rb') as stream:
            csv_sha = file_digest(stream, 'sha256').hexdigest()
        results = {}
        for name, sample in samples.items():
            sample['top1_fraction'] = sample['top1_changes'] / sample['rows']
            crossings = {mode: gates.numerical(sample, bounds) for mode, bounds in limits.items()}
            results[name] = dict(sample=sample, ceiling_crossings=crossings)
        report = dict(schema='hf2q.adr070.rows.v1', mode='sensitivity' if control_only else 'compare',
                      scope='numeric-only diagnostic; no pooling, capture or panel verification, or qualification',
                      qualified=False, source_numeric=False, seal=SEAL, limits=limits,
                      rows=rows, minimum_rows_per_panel=MIN_ROWS, row_shortfall=max(0, MIN_ROWS - rows),
                      vocabulary=VOCAB, layout='row-major f32le', bytes_per_tape=rows * ROW_BYTES,
                      kl='reference || tested, nats, T=1', top1_ties='lowest token ID',
                      inputs_sha256={key: digest for key, (_, digest) in inputs.items()},
                      reader_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                      python=sys.version, numpy=np.__version__, files_sha256={'rows.csv': csv_sha},
                      results=results)
        if control_only:
            report.update(rms_scales=SCALES, signs='even token IDs subtract, odd add',
                          histogram_edges_inclusive_lower_f32=dict(abs=ABS_EDGES, gap=GAP_EDGES))
        data = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
        out.mkdir()
        path.rename(out / path.name)
        with (out / 'report.json').open('xb') as stream:
            stream.write(data)
    return report


def sensitivity(reference, *, reference_sha256, rows, out):
    """Write control-only BF16 and alternating RMS diagnostics and return the report."""
    return _report(dict(reference=(reference, reference_sha256)), rows, out)


def compare(reference, tested, *, reference_sha256, tested_sha256, rows, out):
    """Write one full-vocabulary paired comparison and return the report."""
    return _report(dict(reference=(reference, reference_sha256), tested=(tested, tested_sha256)), rows, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for run in (sensitivity, compare):
        mode = modes.add_parser(run.__name__, help=run.__doc__)
        mode.set_defaults(run=run)
        mode.add_argument('--reference', type=Path, required=True)
        mode.add_argument('--reference-sha256', required=True)
        if run is compare:
            mode.add_argument('--tested', type=Path, required=True)
            mode.add_argument('--tested-sha256', required=True)
        mode.add_argument('--rows', type=int, required=True)
        mode.add_argument('--out', type=Path, required=True)
    args = vars(parser.parse_args())
    run = args.pop('run')
    try:
        run(**args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    path = args['out'] / 'report.json'
    print(f'{sha256(path.read_bytes()).hexdigest()}  {path}')


if __name__ == '__main__':
    main()

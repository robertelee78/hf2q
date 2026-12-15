#!/usr/bin/env python3
"""Inspect G3 Metal captures offline: --runtime DIR --precompiled DIR --output NEW.

Requires both packed_tiny and packed_official in each fresh capture directory.
No model load. These are same-cut dispatch and state controls, not a real-panel
quality calibration, a throughput benchmark or an HTTP client witness.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file
from test_adr069_forward import evidence, gates, metrics, ranked, write_csv

CUTS = ((1, 4, 2, 3), (1, 1, 1, 1), (0, 1, 5, 1), (2, 1, 1, 1))


def require(value, reason):
    if not value:
        raise ValueError(reason)


def compare(root, origin, name, report, rows):
    small = name == 'tiny'
    hidden, layers, profile = (16, 4, 'qwen4exp-b2-bf16') if small else (2048, 40, 'qwen4exp-bf16')
    stem = root / f'joint-{name}'
    log, tape = (stem.with_suffix(ext) for ext in ('.jsonl', '.safetensors'))
    files = {p.name: gates.digest(p) for p in (log, tape)}
    report['files'][f'{origin}.{name}'] = files
    records = iter(map(json.loads, log.read_text().splitlines()))
    head = next(records)
    require(head['schema'] == 'hf2q.qwen4exp.joint.v1' and head['profile'] == profile and head['layers'] == layers, 'wrong graph')
    target = ('1f46319fdd12bd649243836a93975f977550d3193ca5c95bca938a86724712fc' if small else
              'b425792a59af0a5604f120c8740a26ab30e98d565c055099e1d3c2c3b876a937')
    require(head['target'] == target, 'wrong target payload')
    require(bytes(head['ple']['model_set']).hex() == head['model_set'] and len(head['model_set']) == 64, 'wrong PLE identity')
    arrays = load_file(str(tape))
    cursor = [0] * 4
    planes = {'Positions(Target)', 'PleHashes', 'PleConvolution'}
    for layer in range(layers):
        names = ('Recurrent', 'Convolution') if layer % 4 != 3 else ('Keys', 'Values', 'Pools', 'RawTail')
        planes.update(f'{site}({layer})' for site in names)
    last = [None] * 4
    cache = {}
    for turn, cuts in enumerate(CUTS):
        if small and turn == 1:
            for case in ('cancel', 'wrong_position', 'pending_limit'):
                bad = next(records)
                require(bad['case'] == case and bad['error'] and bad['unchanged'] == last, f'{case} changed state')
        step = next(records)
        work = step['settled']
        require(step['round'] == turn and step['rows_by_slot'] == list(cuts) and step['elapsed_ns'] > 0, 'wrong schedule')
        require(work['rows'] == sum(cuts) and work['head_rows'] == sum(n != 0 for n in cuts) and work['router_layers'] == layers,
                'wrong physical width')
        require(work['ple_selected_bytes'] == 2 * hidden * sum(cuts) and work['staged_bytes'] > 0, 'wrong staged span')
        for lane, count in enumerate(cuts):
            if not count:
                continue
            key = f'r{turn}.s{lane}'
            span = range(cursor[lane], cursor[lane] + count)
            ids = arrays.pop(f'{key}.ids')
            thw = arrays.pop(f'{key}.thw')
            require(ids.dtype == thw.dtype == torch.int64 and ids.tolist() == [248044 if j == 4 and lane == 1 else 103 + lane * 41 + j * 3 for j in span], f'{key} conditioning')
            require(thw.tolist() == [j + lane * axis for axis in range(3) for j in span], f'{key} positions')
            cursor[lane] += count
            for suffix, size in [('logits', 248320), ('pre_mixer', count * 4 * hidden)]:
                site = f'{key}.{suffix}'
                entry = next(records)
                require(entry['site'] == site and entry['elements'] == size, site)
                pair = []
                for arm in ('solo', 'joint'):
                    x = arrays.pop(f'{site}.{arm}')
                    require(x.dtype == torch.float32 and x.shape == (size,) and x.isfinite().all(), f'{site}.{arm} invalid')
                    require(hashlib.sha256(x.numpy()).hexdigest() == entry[arm], f'{site}.{arm} digest')
                    pair.append(x)
                stats = metrics(*pair)
                if suffix == 'logits':
                    for arm, x in zip(('solo', 'joint'), pair):
                        token, margin = ranked(x, 1, True)
                        stats[arm + '_top1'], stats[arm + '_margin'] = token[0], margin
                rows.append(dict(origin=origin, model=name, site=site, **stats))
                require(not stats['changed'], f'{site} differs')
            state = next(records)
            require(state['site'] == f'{key}.cache' and state['committed'] == cursor[lane], f'{key} progress')
            require(state['joint'] == state['solo'] and set(state['joint']) == planes and
                    all(re.fullmatch('[0-9a-f]{64}', s) for s in state['joint'].values()), f'{key} cache planes')
            last[lane] = cache[key] = state['joint']
    receipt = next(records)
    pipelines, grids = receipt['pipelines'], receipt['scan_grid']
    require(isinstance(grids, list) and len(grids) == 2 and all(type(g) is bool for g in grids)
            and not (small and any(grids)), 'invalid scan grids')
    expected = {'grouped_delta_read_bf16', 'grouped_delta_write_bf16', 'grouped_delta_ple_bf16'}
    if not small:
        expected.update(('qsa_select', 'qsa_reduce'))
        if not all(grids):
            expected.add('grouped_delta_scan_bf16')
        if grids[0]:
            expected.add('grouped_delta_scan_stripe')
        if grids[1]:
            expected.update(('grouped_delta_scan_short', 'grouped_delta_scan_wide'))
    library = 'runtime_source' if origin == 'runtime' else 'precompiled_metallib'
    require(set(pipelines) == expected and all(p['origin'] == library and p['kernel_name'] == key
            and p['pipeline_label'] == key for key, p in pipelines.items()), 'pipeline origin or identity mismatch')
    require(not arrays and next(records) == {'complete': True, 'rounds': 4, 'active_pairs': 15} and not list(records), 'unexpected captures')
    return head['model_set'], head['device'], files[tape.name], cache, sorted(pipelines)


def proof(args):
    args.output.mkdir()
    report = dict(schema='hf2q.adr069.joint.v1', files={}, observed_utc=datetime.now(timezone.utc).isoformat(),
                  script_sha256=gates.digest(Path(__file__)), outcome='withheld')
    rows = []
    try:
        require(not args.runtime.samefile(args.precompiled), 'same directory supplied for both origins')
        for model in ('tiny', 'official'):
            runtime = compare(args.runtime, 'runtime', model, report, rows)
            precompiled = compare(args.precompiled, 'precompiled', model, report, rows)
            require(runtime == precompiled, f'{model} cross-origin mismatch')
            report[model] = dict(model_set=runtime[0], device=runtime[1], paired_slots=len(runtime[3]), pipelines=runtime[4])
        report['outcome'] = 'pass'
    except (ValueError, KeyError, TypeError, OSError, StopIteration, RuntimeError, OverflowError, SafetensorError) as error:
        report['error'] = f'{type(error).__name__}: {error}'
    write_csv(args.output / 'sites.csv', rows)
    report['sites_sha256'] = gates.digest(args.output / 'sites.csv')
    evidence.write(args.output / 'summary.json', report)
    print(json.dumps(report))
    return int(report['outcome'] != 'pass')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('runtime', 'precompiled', 'output'):
        parser.add_argument('--' + arg, required=True, type=Path)
    torch.set_num_threads(1)
    raise SystemExit(proof(parser.parse_args()))

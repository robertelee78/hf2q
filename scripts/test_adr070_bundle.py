"""Independently audit a portable Inkling 2 Mini generation against the pinned H files.

python3 -B scripts/test_adr070_bundle.py --source DIR --manifest PATH/manifest.hf2q.json --output NEW_DIR
python3 -B -m unittest discover -s scripts -p test_adr070_bundle.py

Requires Python 3.10+ and NumPy. JSONL shapes are in logical (outermost first)
order; offsets are absolute bytes. A failed audit retains its rows and summary.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import struct
import sys
import time
import unittest

import numpy as np

from adr070_bundle.catalog import plan
from adr070_bundle.formats import H, MAIN, DRAFT, MTP, PROFILE, bundle, checkpoint, fields, source_hash, tokenizer
from adr070_bundle.values import DENSE_BYTES, compare_expert, compare_tensor
from adr070_oracle import quant
from verify_adr066_lossless import Files, digest, require


class Codec(unittest.TestCase):
    def test_both_gate_up_layouts_and_signed_zero(self):
        for nv in (True, False):
            with self.subTest(nv=nv):
                packed = np.arange(4 * (32 if nv else 64), dtype='u1').reshape(4, -1) % 127
                packed[:, 0] = 128
                if nv:
                    scales = np.arange(16, dtype='u1').reshape(4, 4) + 56
                    wire = quant.wire40(packed, scales)
                    ratio = np.float32(5) / np.float32(1536)
                    outer = (ratio, ratio)
                    ref = quant.decode(packed, scales, amax=5, denominator=1536)
                else:
                    scales = np.arange(8, dtype='u1').reshape(4, 2) + 124
                    wire = np.concatenate((scales[..., None], packed.reshape(4, 2, 32)), axis=-1)
                    outer = ()
                    ref = quant.decode(packed, scales)
                interleaved = wire[[0, 2, 1, 3]].ravel()
                args = packed.ravel(), scales.ravel(), interleaved, 4, True, *outer
                decoded = compare_expert(*args)
                np.testing.assert_array_equal(decoded.ravel().view('I'), ref.ravel().view('I'))
                self.assertTrue(np.any(decoded.view('I') == 0x80000000))
                with self.assertRaisesRegex(ValueError, 'block scale'):
                    compare_expert(packed.ravel(), scales.ravel(), wire.ravel(), 4, True, *outer)
                interleaved[0] = 255
                with self.assertRaisesRegex(ValueError, 'invalid'):
                    compare_expert(*args)


def audit(args, summary, report, table):
    with Files() as files, ThreadPoolExecutor(summary['workers']) as pool:
        assets, weights, source = checkpoint(files, args.source.resolve(), summary)
        path = args.manifest.parent.resolve() / args.manifest.name
        members, records, outputs, receipt, meta = bundle(files, path, summary)
        jobs = plan(source, weights, assets, meta, outputs)
        summary['tokenizer'] = tokenizer(meta, assets)
        del meta, assets
        # Digest whole files (including metadata and alignment padding). Hashing
        # the two H shards authenticates the values, not just their headers.
        handles = {**weights, **members}
        for name, actual in zip(handles, pool.map(digest, handles.values())):
            if name in weights:
                summary['source_sha256'][name] = actual
                require(actual == source_hash(name), f'{name}: payload differs from pinned H')
            else:
                summary['member_sha256'][name] = actual
                if actual != records[name]['sha256']:
                    summary['errors'].append(f'{name}: file SHA-256 differs from manifest')

        def prove(key):
            name = key[1]
            names = jobs[key]
            row = dict(member=key[0], name=name, sources=names)
            try:
                row.update(compare_tensor(key, names, source, outputs))
                fields(receipt[key], {k: row[k] for k in ('sources', 'absolute_offset', 'bytes', 'sha256')},
                       'tensor receipt')
            except (ValueError, FloatingPointError, OSError) as exc:
                row['error'] = str(exc)
            row['source_file'] = DRAFT if key[0] == MTP else MAIN
            row['source_extents'] = [dict(name=n, absolute_offset=source[n].start, bytes=source[n].nbytes,
                                          dtype=source[n].dtype, shape=source[n].shape) for n in names]
            return row

        # Process in directory order; futures hold only scalar evidence, never arrays.
        keys = sorted(jobs, key=lambda k: (k[0], outputs[k].start))
        for row in pool.map(prove, keys):
            report.write(json.dumps(row, allow_nan=False) + '\n')
            table.writerow(row)
            if 'error' in row:
                summary['errors'].append(f"{row['member']}:{row['name']}: {row['error']}")
                continue
            summary['verified_tensors'] += 1
            summary['by_member'][row['member']] += 1
            summary['by_dtype'][row['dtype']] += 1
            summary['values'][row['dtype']] += row['values']
            summary['negative_zero'][row['dtype']] += row['negative_zero']
            summary['block_scales'][row['dtype']] += row.get('block_scales', 0)
        files.unchanged()
        require(summary['verified_tensors'] == len(outputs), 'incomplete tensor proof')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ('--source', '--manifest', '--output'):
        parser.add_argument(arg, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    summary = dict(schema='hf2q.adr070.bundle-audit.v1', profile=PROFILE, source_repo=H['repo'],
                   source_revision=H['revision'], source_sha256={}, member_sha256={},
                   workers=min(4, os.cpu_count() or 1), dense_chunk_bytes=DENSE_BYTES, experts_per_chunk=1,
                   numpy=np.__version__, verified_tensors=0, by_member=Counter(), by_dtype=Counter(),
                   values=Counter(), negative_zero=Counter(), block_scales=Counter(), errors=[])
    path = args.output / 'tensors.jsonl'
    csv_path = args.output / 'tensors.csv'
    columns = ('member name dtype shape values minimum maximum negative_zero block_scales row_order '
               'denominator absolute_offset bytes sha256 source_file sources code_sha256 block_scale_sha256 error')
    try:
        with path.open('x', buffering=1) as report, csv_path.open('x', newline='') as stream:
            table = csv.DictWriter(stream, fieldnames=columns.split(), extrasaction='ignore')
            table.writeheader()
            audit(args, summary, report, table)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError,
            FloatingPointError, struct.error, RecursionError, OverflowError) as exc:
        summary['errors'].append(f'{type(exc).__name__}: {exc}')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary.update(elapsed_seconds=round(time.monotonic() - start, 3),
                   peak_rss_bytes=rss if sys.platform == 'darwin' else rss * 1024,
                   tensors_csv_sha256=sha256(csv_path.read_bytes()).hexdigest(),
                   tensors_jsonl_sha256=sha256(path.read_bytes()).hexdigest(), verified=not summary['errors'])
    result = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
    (args.output / 'summary.json').write_text(result + '\n')
    print(result)
    return 0 if summary['verified'] else 1


if __name__ == '__main__':
    sys.exit(main())

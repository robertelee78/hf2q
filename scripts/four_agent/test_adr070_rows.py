import csv
from hashlib import sha256
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import adr070_rows as rows


class LogitTapes(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = self.root / 'control.f32le'
        self.tested = self.root / 'candidate.f32le'
        self.out = self.root / 'metrics'

    @staticmethod
    def tape(path, a, b):
        # Put the two leading scores at opposite ends of the vocabulary.
        data = bytearray(rows.ROW_BYTES)
        struct.pack_into('<f', data, 0, a)
        struct.pack_into('<f', data, -4, b)
        path.write_bytes(data)
        return sha256(data).hexdigest()

    def test_rounding_a_close_winner_to_a_tie(self):
        digest = self.tape(self.ref, 1, 1 + 2**-8)
        report = rows.sensitivity(self.ref, reference_sha256=digest, rows=1, out=self.out)
        with (self.out / 'rows.csv').open() as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(int(row['reference']), rows.VOCAB - 1)
        self.assertEqual(int(row['bf16_top1']), 0)
        self.assertEqual(float(row['margin']), 2**-8)
        self.assertEqual(report['results']['bf16']['sample']['top1_changes'], 1)
        self.assertEqual(report['row_shortfall'], rows.MIN_ROWS - 1)
        self.assertFalse(report['qualified'])

    def test_full_vocabulary_reference_to_candidate_kl(self):
        left = self.tape(self.ref, 10, 10)
        right = self.tape(self.tested, 10, 11)
        report = rows.compare(self.ref, self.tested, reference_sha256=left, tested_sha256=right,
                              rows=1, out=self.out)
        sample = report['results']['tested']['sample']
        z = rows.VOCAB - 2 + 2 * math.exp(10)
        w = z - math.exp(10) + math.exp(11)
        self.assertEqual(sample['top1_changes'], 1)
        self.assertAlmostEqual(sample['mean_kl'], math.log(w / z) - math.exp(10) / z)
        self.assertAlmostEqual(sample['relative_l2'], 1 / math.sqrt(200))
        self.assertAlmostEqual(sample['relative_peak'], .1)

    def test_replayed_cases_match_flat_tape_and_reject_reordering_or_drift(self):
        first = self.tape(self.ref, 3, 9)
        last = self.tape(self.tested, 10, 1)
        parts = [(self.ref, 1, first), (self.tested, 1, last)]
        flat = self.root / 'both'
        raw = self.ref.read_bytes() + self.tested.read_bytes()
        flat.write_bytes(raw)
        pin = sha256(raw).hexdigest()

        def score(order, out):
            def replay():
                yield from order
            return rows.compare(flat, replay, reference_sha256=pin, tested_sha256=pin, rows=2, out=out)

        report = score(parts, self.out)
        self.assertEqual(report['results']['tested']['sample']['max_kl'], 0.)
        with (self.out / 'rows.csv').open() as stream:
            self.assertEqual([int(row['reference']) for row in csv.DictReader(stream)], [rows.VOCAB - 1, 0])
        bad = self.root / 'bad'
        for order, reason in [(parts[::-1], 'tested SHA256'), (parts[:1], 'incomplete'),
                              (parts + parts, 'extent'), ([parts[0], (self.tested, 1, first)], 'tested SHA256')]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                score(order, bad)
            self.assertFalse(bad.exists())

    def test_bad_candidate_never_publishes_partial_output(self):
        left = self.tape(self.ref, 1, 2)
        for value, error in [(float('nan'), 'nonfinite'), (31, 'softcap'), (3, 'tested SHA256')]:
            with self.subTest(value=value):
                self.tape(self.tested, 1, value)
                with self.assertRaisesRegex(ValueError, error):
                    rows.compare(self.ref, self.tested, reference_sha256=left, tested_sha256=left,
                                 rows=1, out=self.out)
                self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()

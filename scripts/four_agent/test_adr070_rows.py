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

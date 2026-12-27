"""Actual full-vocabulary quality consumer, with/without conditioned draft rows."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adr066_replay.served_ledger import VOCAB, digest
from adr066_replay.served_quality import compare


class TargetOnlyQualityTests(unittest.TestCase):
    def fixture(self, root, *, draft=False, image=False):
        capture = root / '0/capture'
        capture.mkdir(parents=True)
        candidate = root / 'candidate'
        candidate.mkdir()
        rows = np.zeros((5 if draft else 1, VOCAB), dtype='<f4')
        rows[:, 19] = 1.
        encoded = [row.tobytes() for row in rows]
        (capture / 'rows.bin').write_bytes(b''.join(encoded))
        case = dict(name='full-vocabulary-consumer', session=0, count=1, targets=[[0, 0]],
                    draft_blocks=[0] if draft else [], cached=0, matches_original=True,
                    proof=dict(original=True, control_cached=0),
                    records=[dict(offset=0, hashes=[digest(row) for row in encoded], mode='native')])
        if image:
            case['image'] = {'sha256': 'test-original-image-fixture'}
        ledger = json.dumps([case]).encode()
        (root / 'teacher.json').write_bytes(ledger)
        (candidate / 'binding').write_text(digest(ledger))
        mode = 'vision' if image else 'main'
        (candidate / f'000.{mode}.f32').write_bytes(encoded[0])
        if draft:
            (candidate / '000.dspark.f32').write_bytes(b''.join(encoded))
        limits = {role: dict(max_position_kl=0., min_top1_fraction=1.) for role in ('main', 'vision', 'dspark')}
        return candidate, limits, digest(ledger)

    def test_target_only_main_and_image_do_not_open_or_require_a_draft_file(self):
        for image in (False, True):
            with self.subTest(image=image), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                candidate, limits, binding = self.fixture(root, image=image)
                result = compare(root, candidate, limits, binding)
                self.assertEqual([row['mode'] for row in result], ['vision' if image else 'main'])
                self.assertTrue(result[0]['passed'] and result[0]['controls_match'])
                self.assertEqual(result[0]['positions'][0]['ref'], 19)
                self.assertFalse((candidate / '000.dspark.f32').exists())

    def test_legacy_draft_case_still_scores_every_conditioned_stage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidate, limits, binding = self.fixture(root, draft=True)
            result = compare(root, candidate, limits, binding)
            self.assertEqual([row['mode'] for row in result], ['main', 'dspark'])
            self.assertEqual(len(result[1]['positions']), 5)
            self.assertTrue(all(row['passed'] and row['controls_match'] for row in result))
            (candidate / '000.dspark.f32').unlink()
            with self.assertRaises(FileNotFoundError):
                compare(root, candidate, limits, binding)

    def test_target_only_does_not_hide_reference_damage_or_extra_candidate_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidate, limits, binding = self.fixture(root)
            path = candidate / '000.main.f32'
            with path.open('ab') as output:
                output.write(b'\0')
            with self.assertRaisesRegex(ValueError, 'additional candidate rows'):
                compare(root, candidate, limits, binding)
            path.write_bytes(path.read_bytes()[:-1])
            with (root / '0/capture/rows.bin').open('r+b') as output:
                output.write(b'\1')
            with self.assertRaisesRegex(ValueError, 'reference bytes changed'):
                compare(root, candidate, limits, binding)


if __name__ == '__main__':
    unittest.main()

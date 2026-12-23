"""B4 edge cases use the sealed Studio observations, not a policy reconstruction."""
from copy import deepcopy
import unittest

from compare_family_controls import compare, performance
from verify_family_controls import lock


class FamilyControls(unittest.TestCase):
    observed = lock()['studio']['observed']

    def test_cross_family_descriptor_and_missing_cached_work(self):
        dense = self.observed['qwen38']
        for key, value in [('descriptor', self.observed['qwen']['policy']['descriptor']),
                           ('cached_draft_accepted', 0), ('profile', 'partial')]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'consumer drift'):
                compare(dense, dense, {'policy': {**dense['policy'], key: value}}, ['policy'])

    def test_changed_long_output_despite_identical_token_counts(self):
        dense = self.observed['qwen38']
        changed = deepcopy(dense)
        changed['default']['long']['semantic_sha256'] = dense['default']['short']['semantic_sha256']
        with self.assertRaisesRegex(ValueError, 'consumer drift'):
            compare(dense, dense, changed, ['default'])

    def test_changed_retry_anchor_despite_success(self):
        gemma = self.observed['gemma']
        changed = deepcopy(gemma)
        changed['cache']['queued_exact_retry_cached_tokens'] -= 1
        with self.assertRaisesRegex(ValueError, 'consumer drift'):
            compare(gemma, gemma, changed, ['cache'])

    def test_missing_control_cannot_be_borrowed_from_moe(self):
        dense, moe = self.observed['qwen38'], self.observed['qwen']
        with self.assertRaisesRegex(ValueError, 'no frozen route'):
            compare(dense, moe, moe, ['cancel'])
        with self.assertRaisesRegex(ValueError, 'missing arm'):
            compare(moe, moe, dense, ['tools'])

    def test_speed_is_not_judged_by_a_point_estimate(self):
        self.assertAlmostEqual(performance([(102, 100)] * 6)['ratio'], 1.02)
        for pairs in ([(103, 100)] * 6, [(90, 100), (110, 100)] * 3, [(99, 100)] * 5,
                      [(0, 100)] * 6):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                performance(pairs)

    def test_apparent_improvement_can_invalidate_calibration(self):
        pairs = [(95, 100)] * 6
        with self.assertRaisesRegex(ValueError, 'noisy or regressed'):
            performance(pairs, calibration=True)
        self.assertAlmostEqual(performance(pairs)['ratio'], 0.95)


if __name__ == '__main__':
    unittest.main()

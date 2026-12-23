import unittest
from pathlib import Path

from adr070_matrix import PROFILES, SOURCE, cell, transitions, verdicts


class ProfileMatrix(unittest.TestCase):
    def test_tied_free_score_keeps_both_changes_and_incomplete_answer(self):
        def answer(n, verdict, token, finish='stop'):
            return dict(case=n, expected=str(n), verdict=verdict, response=dict(ids=[token], finish=finish))

        a = [answer(7, 'match', 1), answer(19, 'text mismatch', 2)]
        b = [answer(7, 'truncated', 1, 'length'), answer(19, 'match', 3)]
        result = transitions(a, b)
        self.assertEqual((result['lost'], result['gained'], result['changed_ids']), ([7], [19], [19]))
        self.assertEqual(result['finishes'], {'length': 1, 'stop': 1})
        with self.assertRaisesRegex(ValueError, 'unmatched answers'):
            transitions(a, b[::-1])

    def test_one_bad_cell_rejects_only_its_profile_and_no_positive_promotes(self):
        def panel(failing):
            return dict(profiles={p: dict(alternate_crossings=['max_kl'] if p == failing else []) for p in PROFILES})

        result = verdicts({'short': panel('Q8_0'), 'long': panel(None)})
        self.assertEqual(result['Q8_0'], dict(failed_cells=['short'], verdict='reject'))
        self.assertEqual(result['Q6_K'], dict(failed_cells=[], verdict='withheld'))

    def test_partial_arm_set_cannot_stand_in_for_the_cell(self):
        plan = dict(targets=dict.fromkeys([SOURCE, *PROFILES]))
        spec = dict(plan='a' * 64, receipts=dict.fromkeys([SOURCE, *PROFILES[:-1]]))
        with self.assertRaisesRegex(ValueError, 'incomplete profile set'):
            cell(Path('.'), 'short', plan, spec, {}, {})


if __name__ == '__main__':
    unittest.main()

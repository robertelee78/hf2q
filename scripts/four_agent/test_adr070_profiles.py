import unittest
from types import SimpleNamespace

from adr070_profiles import CONTROL, OVERLAY, cells, checked_cell, metrics, placement
from test_adr070_gates import CELL, SEAL, design, example


class ProfileDiagnostics(unittest.TestCase):
    def test_logit_shift_preserves_distribution_not_absolute_projection(self):
        m = metrics([2., 2., -1.], [3., 3., 0.])
        self.assertEqual((m['reference'], m['candidate']), (0, 0))
        self.assertAlmostEqual(m['kl'], 0.)
        self.assertEqual(m['relative_peak'], .5)
        with self.assertRaisesRegex(ValueError, 'zero reference'):
            metrics([0.], [1.])
        with self.assertRaisesRegex(ValueError, 'logit'):
            metrics([2.], [float('nan')])

    def test_partial_evidence_withholds_every_task(self):
        result = cells(SimpleNamespace(plan=None), ['coding', 'retrieval'], 'a'*64, 'b'*64)
        self.assertTrue(all(v.startswith('withheld') for v in result['panels'].values()))
        self.assertIn('withheld', result['matched_memory'])
        self.assertIn('withheld', result['matched_performance'])

    def test_placement_cannot_reuse_another_overlay_or_hide_overcommit(self):
        before = dict(registry=1, allocated=10, process_footprint=30, swap_used=20)
        plan = dict(bundled=False, slots=1, charge=90, capacity=64, owners=dict(weights=60))
        sample = dict(before, allocated=90, process_footprint=110)
        row = dict(control=CONTROL, profile='Q8_0', registry=1,
                   admission=dict(identity='a', arithmetic=OVERLAY, qualified=False, before=before, plan=plan),
                   observed=dict(sample=sample, swap_growth=0, metal_growth=80, footprint_growth=80))
        self.assertEqual(placement(row, 'a')['metal_growth'], 80)
        with self.assertRaisesRegex(ValueError, 'unmatched placement'):
            placement(row, 'b')
        row['admission']['arithmetic'] = CONTROL
        with self.assertRaisesRegex(ValueError, 'unmatched placement'):
            placement(row, 'a')
        row['profile'] = 'inkling2-source-preserved'
        self.assertEqual(placement(row, 'a')['arithmetic'], CONTROL)
        sample['swap_used'] += 1
        with self.assertRaisesRegex(ValueError, 'swap'):
            placement(row, 'a')
        sample.update(swap_used=20, allocated=101)
        with self.assertRaisesRegex(ValueError, 'allocated'):
            placement(row, 'a')
        row['observed']['metal_growth'] = 91
        with self.assertRaisesRegex(ValueError, 'allocated'):
            placement(row, 'a')

    def test_no_profile_substitution_or_losing_cell_elision(self):
        packet = example(candidate_duration=10.1)
        identities = dict(c2='c'*64, overlay='d'*64)
        for stage in ('aa', 'ab'):
            for pair in packet[stage]:
                for arm in 'AB':
                    pair[arm]['target_sha256'] = identities['overlay' if stage == 'ab' and arm == 'B' else 'c2']
        def decide():
            return checked_cell(packet, design(), seal=SEAL, cell=CELL, merge_ns=1, **identities)
        self.assertEqual(decide()['outcome'], 'Fail')
        packet['ab'][2]['B']['target_sha256'] = identities['c2']
        with self.assertRaisesRegex(ValueError, 'wrong cell artifact'):
            decide()


if __name__ == '__main__':
    unittest.main()

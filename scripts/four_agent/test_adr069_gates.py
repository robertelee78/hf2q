"""Decision examples only: deliberately constructed, never model measurements."""
import unittest

from adr069_gates import check_prefix, compare_panel, load, numerical
from adr069_precision import diagnostic_norm
from family_comparison import timing


PLAN = load()
COUNT = PLAN['comparison']['blocks']


def arm(duration=100, ttft=1, gap=0.1):
    return {'passed': True, 'q5': 'CalibrationPass', 'thermal': 'nominal', 'makespan_s': duration, 'slots': [
        {'ttft_p95_s': ttft if i == 3 else 0.5, 'sse_gap_max_s': gap, 'sse_gaps': int(gap is not None)}
        for i in range(4)]}


def campaign(*, durations=(100,), worst=(1,), gap=0.1):
    return [{'order': list('AB' if i % 2 == 0 else 'BA'), 'A': arm(gap=gap),
             'B': arm(durations[i % len(durations)], worst[i % len(worst)], gap)} for i in range(COUNT)]


class Gates(unittest.TestCase):
    def test_only_finite_intermediate_cross_precision_norms_are_diagnostic(self):
        def diagnostic(domain, site, mode='bf16_vs_f32', metric='relative_peak', value=0.75):
            return diagnostic_norm(PLAN['numerical'], domain, mode, site, metric, value)

        for domain, site in [('text', '3.writer'), ('text', 'cache.14.2.state'),
                             ('text', 'cache.15.3.pools'), ('vision', 'stem'), ('vision', 'block.9')]:
            self.assertTrue(diagnostic(domain, site))
            self.assertTrue(diagnostic(domain, site, metric='relative_l2'))
            for mode in ('same_mode', 'Q4_K_M', 'Q8_0'):
                self.assertFalse(diagnostic(domain, site, mode=mode))
            for metric in ('mean_kl', 'max_kl', 'top1_fraction', 'exact control'):
                self.assertFalse(diagnostic(domain, site, metric=metric))
            for value in (None, float('nan'), float('inf'), -1):
                self.assertFalse(diagnostic(domain, site, value=value))
        for domain, site in [('text', 'logits'), ('text', 'mtp.logits'), ('text', 'top1'),
                             ('text', '1.ngrams'), ('text', '3.indices'), ('text', '3.unknown'),
                             ('vision', 'features'), ('vision', 'block.0.features'), ('vision', 'processor')]:
            self.assertFalse(diagnostic(domain, site))

    def test_pass_loss_noise_and_straddling_interval(self):
        for values, expected in (((98,), 'Pass'), ((100,), 'Pass'), ((101,), 'Fail'),
                                 ((99, 101), 'Inconclusive'), ((80, 98), 'Inconclusive')):
            self.assertEqual(timing(campaign(), campaign(durations=values), 4, COUNT)['outcome'], expected)
        self.assertEqual(timing(campaign(durations=(96, 104)), campaign(), 4, COUNT)['outcome'],
                         'Inconclusive')

    def test_lower_not_upper_and_independent_run_cap(self):
        for worst, passed in (((1.025,), True), ((1.026,), False), ((1, 1.08), True),
                              ((1, 1, 1, 1, 1, 1.51), False)):
            verdict = timing(campaign(), campaign(worst=worst), 4, COUNT)
            self.assertEqual(verdict['outcome'] == 'Pass', passed)
        self.assertEqual(verdict['problems'], ['absolute safety cap: ttft_p95_s'])

    def test_gap_exemption_is_not_missing_telemetry(self):
        no_gap = campaign(gap=None)
        self.assertEqual(timing(no_gap, no_gap, 4, COUNT)['outcome'], 'Pass')
        with self.assertRaisesRegex(ValueError, 'measurable'):
            timing(no_gap, campaign(), 4, COUNT)
        partial = campaign()
        partial[1]['B'] = arm(gap=None)
        with self.assertRaisesRegex(ValueError, 'measurable'):
            timing(campaign(), partial, 4, COUNT)
        partial[1]['B']['slots'][0]['sse_gaps'] = 2
        with self.assertRaisesRegex(ValueError, 'gap evidence'):
            timing(campaign(), partial, 4, COUNT)
        slower = campaign()
        for block in slower:
            block['B']['slots'][2]['sse_gap_max_s'] = 0.103
        self.assertEqual(timing(campaign(), slower, 4, COUNT)['problems'],
                         ['paired regression: sse_gap_max_s'])

    def test_frozen_design_and_eligibility(self):
        with self.assertRaisesRegex(ValueError, 'invalid design'):
            timing(campaign()[:5], campaign()[:5], 4, 5)
        for field, value in [('passed', False), ('q5', 'NoCalibration'), ('thermal', 'serious')]:
            baseline = campaign()
            baseline[0]['B'][field] = value
            with self.assertRaisesRegex(ValueError, 'ineligible'):
                timing(baseline, campaign(), 4, COUNT)

    def test_real_panel_norms_follow_control_not_tiny_fixtures(self):
        control = dict(rows=4096, top1_changes=40, mean_kl=0.002, max_kl=0.04,
                       relative_l2=0.04, relative_peak=0.08, panel_sha256='a'*64)
        self.assertEqual(compare_panel(control, control, 'bf16_vs_f32'), [])
        for key in ('relative_l2', 'relative_peak'):
            drift = control[key]
            for mode, factor in [('bf16_vs_f32', 1), ('Q8_0', 2), ('Q4_K_M', 4)]:
                limit = min(PLAN['numerical']['real_panel']['caps'][key], drift * factor)
                self.assertEqual(compare_panel(control, dict(control, **{key: limit}), mode), [])
                self.assertEqual(compare_panel(control, dict(control, **{key: limit + 1e-8}), mode), [key])
            self.assertEqual(compare_panel(dict(control, **{key: 0}), control, 'Q4_K_M'), [key])
            for value in (float('nan'), -0.01, 1):
                with self.assertRaisesRegex(ValueError, 'unqualified'):
                    compare_panel(dict(control, **{key: value}), control, 'bf16_vs_f32')

    def test_real_panel_drift_not_tiny_absolute_kl(self):
        control = dict(rows=4096, top1_changes=40, mean_kl=0.002, max_kl=0.04,
                       relative_l2=0.01, relative_peak=0.02, panel_sha256='a'*64)
        candidate = dict(control, top1_changes=80, mean_kl=0.004, max_kl=0.08,
                         relative_l2=0.01, relative_peak=0.02)
        self.assertEqual(compare_panel(control, candidate, 'Q8_0'), [])
        self.assertCountEqual(compare_panel(dict(control, mean_kl=0.001, top1_changes=0), candidate, 'Q8_0'),
                              ['mean_kl', 'top1_fraction'])
        self.assertEqual(compare_panel(control, dict(candidate, max_kl=0.26), 'Q4_K_M'), ['max_kl'])
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            compare_panel(control, dict(candidate, panel_sha256='b'*64), 'Q8_0')
        for change in [dict(rows=4095), dict(max_kl=0.26), dict(mean_kl=float('nan'))]:
            with self.assertRaisesRegex(ValueError, 'unqualified'):
                compare_panel(dict(control, **change), dict(candidate, **change), 'Q8_0')

    def test_missing_slot_pair_or_bad_measurement(self):
        for clients, blocks in ((1, campaign()), (4, campaign()[:-1]), (4, campaign(worst=(float('nan'),)))):
            with self.assertRaises(ValueError):
                timing(campaign(), blocks, clients, COUNT)

    def test_compatible_prefix_only(self):
        slack = PLAN['matrix']['prefix_slack_tokens']
        self.assertTrue(check_prefix(99, 100, 120, 'append', slack))
        self.assertFalse(check_prefix(98, 100, 120, 'disk_restore', slack))
        self.assertFalse(check_prefix(1, 100, 120, 'cold', slack))
        for cached in (None, 101):
            with self.assertRaises(ValueError):
                check_prefix(cached, 100, 120, 'append', slack)

    def test_kl_and_top1_are_joint_obligations(self):
        limits = PLAN['numerical']['limits']['Q4_K_M']
        row = dict(rows=17, top1_changes=2, mean_kl=0.0001, max_kl=0.000201,
                   relative_l2=0.05, relative_peak=0.1)
        self.assertCountEqual(numerical(row, limits), ['top1_fraction', 'max_kl'])


if __name__ == '__main__':
    unittest.main()

"""Strict peer policy and owned deadlines; no model, source-text or wiring tests."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import native_owned
import q5_calibration as q5
import q5_policy as policy
import q5_runtime as runtime
import quality_campaign
from test_q5_calibration import BASELINE, NC_LATENCY, host, sample
from test_q5_native_ownership import Table


def observed_sample(index, level=1):
    observation = host(level=level)
    observation['vm'].update(file_backed_bytes=1 << 30, free_bytes=59 << 30, speculative_bytes=0)
    return {**sample(index, observation), 'errors': []}


class StrictPolicy(unittest.TestCase):
    def strict(self):
        return policy.effective_policy({'normal_pressure_only': True, 'swap_growth_tolerance_bytes': 0})

    def test_warning_is_opt_in_failure_and_normal_label_and_integer_level_are_both_required(self):
        ordinary = policy.Monitor(BASELINE, policy.effective_policy({}), NC_LATENCY)
        self.assertIsNone(ordinary.feed(sample(0, host(level=2))))
        for observation in (host(level=2), {**host(), 'pressure_level': True},
                            {**host(), 'pressure': 'warning'}):
            strict = policy.Monitor(BASELINE, self.strict(), NC_LATENCY)
            self.assertEqual(strict.feed(sample(0, observation))['reason'], 'strict_pressure_not_normal')
            self.assertEqual(policy.classify(None, {'exit_code': 0}, strict.summary(), True,
                                            self.strict())['verdict'], 'CalibrationFailed')

    def test_zero_swap_allows_unchanged_swap_but_stops_one_positive_byte(self):
        strict = policy.Monitor(BASELINE, self.strict(), NC_LATENCY)
        self.assertIsNone(strict.feed(sample(0)))
        self.assertEqual(policy.classify(None, {'exit_code': 0}, strict.summary(), True,
                                        self.strict())['verdict'], 'CalibrationPass')
        self.assertEqual(strict.feed(sample(1, host(swap=BASELINE['swap_used_bytes'] + 1)))['reason'], 'swap_growth')
        self.assertEqual(policy.classify(None, {'exit_code': 0}, strict.summary(), True,
                                        self.strict())['verdict'], 'CalibrationFailed')
        ordinary = policy.Monitor(BASELINE, policy.effective_policy({}), NC_LATENCY)
        self.assertIsNone(ordinary.feed(sample(0, host(swap=BASELINE['swap_used_bytes'] + 1))))

    def test_strict_baseline_rejects_warning_errors_and_swap_progression(self):
        for rows in ([sample(i, host(level=2)) for i in range(6)],
                     [{**sample(i), 'errors': ['observation unavailable']} for i in range(6)],
                     [sample(i, host(swap=100 + i)) for i in range(6)]):
            self.assertIsNone(policy.baseline_from(rows, self.strict())[0])
        self.assertIsNotNone(policy.baseline_from([sample(i) for i in range(6)], self.strict())[0])

    def test_post_stop_samples_still_invalidate_strict_completed_verdict(self):
        monitor = policy.Monitor(BASELINE, self.strict(), NC_LATENCY)
        monitor.feed(sample(0))
        monitor.feed({**sample(1), 'errors': ['post-cleanup observation failed']})
        self.assertEqual(monitor.summary()['sample_error_count'], 1)
        self.assertEqual(policy.classify(None, {'exit_code': 0}, monitor.summary(), True,
                                        self.strict())['verdict'], 'CalibrationFailed')

    def test_final_observation_after_proven_cleanup_uses_same_strict_rules(self):
        settings = self.strict()
        monitor = policy.Monitor(BASELINE, settings, NC_LATENCY)
        monitor.feed(observed_sample(0))
        receipt = {'host': {'physical_bytes': 128 << 30}, 'baseline': BASELINE,
                   'cleanup': {'proven': True}, 'stop': None, 'client': {'exit_code': 0},
                   'run_kind': 'calibration', 'sampler_alive': False}
        with mock.patch.object(runtime, 'take_sample', return_value=observed_sample(1, level=2)):
            q5.finish({'port': None, 'policy': settings}, receipt, monitor, False)
        self.assertEqual(receipt['verdict']['verdict'], 'CalibrationFailed')
        self.assertEqual(receipt['samples']['normal_pressure_violations'], 1)
        self.assertEqual(receipt['post_cleanup_observation']['host']['pressure'], 'warning')


class Deadlines(unittest.TestCase):
    def latch(self):
        with mock.patch.object(native_owned, 'NativeTable', Table):
            return runtime.StopLatch()

    def test_budget_includes_binding_and_baseline_and_refuses_before_any_launch(self):
        now = [0]
        deadline = runtime.CommandDeadline(360, 0)
        plan = {'policy': policy.effective_policy({})}
        receipt = {}
        def baseline(*args):
            now[0] = 360_000_000_000
            return None
        with (mock.patch.object(runtime.time, 'monotonic_ns', side_effect=lambda: now[0]),
              mock.patch.object(q5, 'preflight', side_effect=baseline),
              mock.patch.object(q5, 'launch') as launch):
            q5.supervise(plan, {}, Path('/unused'), receipt, False, {'deadline': deadline})
        launch.assert_not_called()
        self.assertEqual(receipt['verdict']['verdict'], 'PreflightRefused')
        self.assertIn('during preflight', receipt['verdict']['reason'])

    def test_readiness_does_not_reset_budget_and_first_stop_wins(self):
        latch = self.latch()
        deadline = runtime.CommandDeadline(360, 0)
        with mock.patch.object(runtime.time, 'monotonic_ns', return_value=360_000_000_000):
            ready = q5.wait_ready({'readiness': {'timeout_seconds': 900}}, mock.Mock(), latch, {}, deadline=deadline)
            self.assertFalse(ready)
            self.assertEqual(latch.stop['reason'], 'command_deadline')
            self.assertFalse(latch.trip({'reason': 'client_timeout'}))
        self.assertEqual(deadline.started_ns, 0)

    def test_deadline_continues_through_cleanup_and_cannot_return_zero_after_expiry(self):
        now = [0]
        latch = self.latch()
        process = mock.Mock(returncode=0, native_launch={})
        def cleanup(*args):
            now[0] = 451_000_000_000
            return {'proven': True}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with ((root / 'stdout').open('wb') as stdout, (root / 'stderr').open('wb') as stderr,
                  mock.patch.object(runtime.time, 'monotonic_ns', side_effect=lambda: now[0]),
                  mock.patch.object(runtime, 'StopLatch', return_value=latch),
                  mock.patch.object(runtime, 'launch', return_value=process),
                  mock.patch.object(latch.ownership, 'observe'),
                  mock.patch.object(runtime, 'terminate', side_effect=cleanup)):
                with self.assertRaisesRegex(quality_campaign.CampaignError, 'deadline exceeded through cleanup'):
                    quality_campaign.subprocess_runner(['/bound/command'], {}, stdout, stderr, deadline_seconds=450)
            proof = json.loads((root / 'stdout.ownership.json').read_text())
            self.assertTrue(proof['deadline']['exceeded'])
            self.assertTrue(proof['cleanup']['proven'])
            self.assertEqual(proof['deadline']['started_ns'], 0)

    def test_strict_callback_charges_preflight_to_360_second_origin(self):
        now = [0]
        latch = self.latch()
        strict_policy = policy.effective_policy({'normal_pressure_only': True, 'swap_growth_tolerance_bytes': 0})
        def preflight(plan, settings, receipt):
            receipt.update(baseline=BASELINE, preflight={'baseline_samples': []})
            now[0] = 360_000_000_000
            return None
        control = {'supervisor_source_bindings': q5.source_bindings(), 'supervisor_sources': q5.supervisor_sources()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control_path = root / 'control.json'
            control_path.write_text(json.dumps(control))
            with ((root / 'stdout').open('wb') as stdout, (root / 'stderr').open('wb') as stderr,
                  mock.patch.object(runtime.time, 'monotonic_ns', side_effect=lambda: now[0]),
                  mock.patch.object(runtime, 'StopLatch', return_value=latch),
                  mock.patch.object(runtime, 'launch') as launch,
                  mock.patch.object(runtime, 'take_sample', side_effect=lambda index, *args: observed_sample(index)),
                  mock.patch.object(q5, 'preflight', side_effect=preflight),
                  mock.patch.object(q5.q5_admission, 'negative_control_latency', return_value=NC_LATENCY)):
                with self.assertRaises(quality_campaign.CampaignError):
                    quality_campaign.subprocess_runner(['/unused'], {}, stdout, stderr, deadline_seconds=450,
                        strict_policy=strict_policy, strict_deadline_seconds=360, negative_control_receipt=control_path)
            launch.assert_not_called()
            proof = json.loads((root / 'stdout.ownership.json').read_text())
            self.assertEqual(proof['stop']['reason'], 'command_deadline')
            self.assertTrue(proof['cleanup']['proven'])
            self.assertTrue(proof['strict']['deadline']['exceeded'])
            self.assertEqual(proof['strict']['deadline']['started_ns'], proof['deadline']['started_ns'])
            self.assertFalse(proof['strict']['sampler_alive'])

    def test_power_after_is_charged_to_outer_not_to_completed_strict_guard(self):
        now = [0]
        latch = self.latch()
        settings = policy.effective_policy({'normal_pressure_only': True, 'swap_growth_tolerance_bytes': 0})
        calls = []
        def power(helper):
            calls.append(str(helper))
            now[0] = 10_000_000_000 if len(calls) == 1 else 400_000_000_000
            return {'mode': 'ac:0', 'thermal': 0}
        def preflight(plan, effective, receipt):
            receipt.update(baseline=BASELINE, preflight={'baseline_samples': []})
            now[0] = 369_000_000_000
            return None
        control = {'supervisor_source_bindings': q5.source_bindings(), 'supervisor_sources': q5.supervisor_sources()}
        process = mock.Mock(pid=50001, returncode=0, native_launch={})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'control').write_text(json.dumps(control))
            (root / 'power').write_text('source-bound helper fixture')
            with ((root / 'stdout').open('wb') as stdout, (root / 'stderr').open('wb') as stderr,
                  mock.patch.object(runtime.time, 'monotonic_ns', side_effect=lambda: now[0]),
                  mock.patch.object(runtime, 'StopLatch', return_value=latch),
                  mock.patch.object(runtime, 'launch', return_value=process),
                  mock.patch.object(latch.ownership, 'observe'),
                  mock.patch.object(runtime, 'terminate', return_value={'proven': True}),
                  mock.patch.object(runtime, 'take_sample', side_effect=lambda index, *args: observed_sample(index)),
                  mock.patch.object(q5, 'preflight', side_effect=preflight),
                  mock.patch.object(q5.q5_admission, 'negative_control_latency', return_value=NC_LATENCY),
                  mock.patch.object(quality_campaign, 'release_power', side_effect=power)):
                code = quality_campaign.subprocess_runner(['/controlled'], {}, stdout, stderr, deadline_seconds=450,
                    strict_policy=settings, strict_deadline_seconds=360, negative_control_receipt=root / 'control',
                    power_helper=root / 'power')
            proof = json.loads((root / 'stdout.ownership.json').read_text())
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(proof['deadline']['started_ns'], 0)
        self.assertEqual(proof['strict']['deadline']['started_ns'], 10_000_000_000)
        self.assertFalse(proof['strict']['deadline']['exceeded'])
        self.assertFalse(proof['deadline']['exceeded'])
        self.assertEqual(proof['deadline']['elapsed_seconds'], 400)

    @unittest.skipUnless(sys.platform == 'darwin', 'requires real Native9 kernel lifetime ownership')
    def test_actual_outer_deadline_reaps_registered_root_and_escaped_child(self):
        code = '''import pathlib,signal,subprocess,sys,time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)'], start_new_session=True)
pathlib.Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(30)
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with ((root / 'stdout').open('wb') as stdout, (root / 'stderr').open('wb') as stderr,
                  mock.patch.dict(policy.DEFAULT_POLICY, term_grace_seconds=.1, kill_grace_seconds=.5)):
                with self.assertRaises(quality_campaign.CampaignError):
                    quality_campaign.subprocess_runner([sys.executable, '-c', code, str(root / 'child')],
                                                       dict(os.environ), stdout, stderr, deadline_seconds=2)
            proof = json.loads((root / 'stdout.ownership.json').read_text())
            self.assertTrue((root / 'child').exists(), 'controlled escaped child did not launch')
            child_pid = int((root / 'child').read_text())
            self.assertEqual(proof['stop']['reason'], 'command_deadline')
            self.assertTrue(proof['cleanup']['proven'])
            self.assertEqual(proof['cleanup']['remaining'], [])
            self.assertTrue(proof['cleanup']['direct_child_reaped'])
            self.assertIn(child_pid, [row['pid'] for row in proof['cleanup']['known_identities']])
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)


if __name__ == '__main__':
    unittest.main()

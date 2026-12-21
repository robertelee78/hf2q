"""Model-free ownership/ledger contracts; no host observation or workload launch."""
import errno
import signal
import threading
import unittest
from unittest import mock

import native_owned
import q5_calibration
import q5_host
import q5_runtime
import q5_policy


def identity(pid, parent=1, pgid=None, version=1):
    return dict(pid=pid, ppid=parent, pgid=pid if pgid is None else pgid,
                lifetime_id=f'darwin-unique:{pid}', parent_lifetime_id=f'darwin-unique:{parent}',
                pid_version=version, status=2)


class Table:
    def __init__(self, *args):
        self.rows = {50001: identity(50001), 50002: identity(50002, 50001)}
        self.observations = 0
        self.exited_during_collection = []
        self.signals = []

    def collect(self, known=None):
        self.observations += 1
        return dict(self.rows)

    def process(self, pid, expected_lifetime=None):
        row = self.rows.get(pid)
        if row is not None and expected_lifetime is not None:
            native_owned.require(row['lifetime_id'] == expected_lifetime, 'recycled lifetime')
        return row

    def signal_process(self, row, sig):
        self.signals.append((row, sig))
        return 0


class NativeContracts(unittest.TestCase):
    def owner(self):
        with mock.patch.object(native_owned, 'NativeTable', Table):
            owner = q5_runtime.Ownership(threading.RLock())
        root = owner.native.rows[50001]
        owner[50001] = root
        owner.root_identities[50001] = root
        return owner

    def test_escaped_descendant_is_owned_by_parent_lifetime_not_group(self):
        owner = self.owner()
        _, live = owner.observe()
        self.assertEqual(set(live), {50001, 50002})
        owner.native.rows[50002] = {**live[50002], 'ppid': 1, 'pgid': 50003}
        _, live = owner.observe()
        self.assertEqual(set(live), {50001, 50002})
        self.assertEqual(owner[50002]['parent_lifetime_id'], 'darwin-unique:50001')

    def test_changed_execution_cannot_signal_a_stale_observation(self):
        owner = self.owner()
        _, live = owner.observe()
        owner.native.rows[50002] = {**live[50002], 'pid_version': 2}
        with self.assertRaises(native_owned.RefreshRequired):
            owner.tree.signal_identity(live[50002], signal.SIGTERM)
        self.assertEqual(owner.native.signals, [])

    def exec_burst(self, pids, *, first=1, change=None):
        # Each census sees a different child just before it execs. Revalidation
        # sees the same lifetime with a new execution version.
        owner = self.owner()
        table = owner.native
        table.rows.update({pid: identity(pid, 50001) for pid in pids})
        collect = table.collect

        def census(known=None):
            rows = collect(known)
            index = table.observations - first
            if 0 <= index < len(pids):
                pid = pids[index]
                row = rows[pid]
                table.rows[pid] = dict(row, pid_version=row['pid_version'] + 1)
                if change and index == 0:
                    table.rows[pid].update(change)
            return rows

        table.collect = census
        return owner

    def test_distinct_tool_execs_require_a_fresh_complete_sample(self):
        for first in (1, 2):  # Initial census or footprint revalidation.
            with self.subTest(first=first):
                owner = self.exec_burst(range(50002, 50006), first=first)
                with (mock.patch.object(q5_host, 'host_memory', return_value={'observed': True}),
                      mock.patch.object(q5_host, 'native_table', return_value=owner.native),
                      mock.patch.object(q5_runtime, '_native_footprint', return_value=100)):
                    sample = q5_runtime.take_sample(0, 50001, (50001,), owner, 10**20)
                self.assertEqual(sample['errors'], [])
                self.assertTrue(sample['group']['cohort_complete'])
                self.assertEqual(sample['group']['footprint_bytes'], 500)
                versions = {r['pid']: r['pid_version'] for r in sample['group']['native_identities']}
                self.assertEqual(versions, {50001: 1, 50002: 2, 50003: 2, 50004: 2, 50005: 2})
                self.assertTrue(owner.tree.metadata_transitions[-1]['confirmed_by_fresh_census'])

    def test_confirmation_never_extends_churn_signaling_or_expired_samples(self):
        burst = range(50002, 50006)
        cases = [
            (burst, None, None, 4),
            (burst, 0, None, 4),
            ([50002] * 4, 10**20, None, 4),
            (burst, 10**20, {'pgid': 51001}, 4),
            (burst, 10**20, {'ppid': 1}, 4),
            (burst, 10**20, {'parent_lifetime_id': 'darwin-unique:1'}, 4),
            (range(50002, 50007), 10**20, None, 5),
        ]
        for pids, deadline, change, scans in cases:
            with self.subTest(pids=pids, deadline=deadline, change=change):
                owner = self.exec_burst(pids, change=change)
                with self.assertRaisesRegex(native_owned.OwnershipError, 'did not stabilize'):
                    if deadline is None:
                        owner.signal_live(signal.SIGTERM)
                    else:
                        owner.observe(sample_deadline_ns=deadline)
                self.assertEqual(owner.native.observations, scans)
                self.assertFalse(owner.native.signals)

    def test_late_confirmation_and_recycled_lifetimes_fail_closed(self):
        owner = self.exec_burst(range(50002, 50006))
        with (mock.patch.object(native_owned.time, 'monotonic_ns', side_effect=[1, 2, 3, 4, 5, 6]),
              self.assertRaisesRegex(native_owned.OwnershipError, 'exceeded sample deadline')):
            owner.observe(sample_deadline_ns=6)
        owner = self.exec_burst(range(50002, 50006), change={'lifetime_id': 'darwin-unique:99999'})
        with self.assertRaisesRegex(native_owned.OwnershipError, 'recycled lifetime'):
            owner.observe(sample_deadline_ns=10**20)

    def test_live_unmeasured_member_never_becomes_rss_or_partial_total(self):
        owner = self.owner()
        _, live = owner.observe()
        def measure(pid):
            if pid == 50002:
                raise OSError(errno.EACCES, 'denied')
            return 100
        with mock.patch.object(q5_host, 'native_table', return_value=owner.native):
            result = q5_runtime._footprint_stats(list(live.values()), 50001, measure, owner=owner,
                                                 footprint_source=q5_runtime.FOOTPRINT_SOURCE)
        self.assertFalse(result['cohort_complete'])
        self.assertIsNone(result['footprint_bytes'])
        self.assertIsNone(result['rss_bytes'])
        self.assertTrue(result['errors'])

    def test_failed_ledger_cannot_calibrate_without_a_cap(self):
        from test_q5_calibration import BASELINE, NC_LATENCY, host, policy
        owner = self.owner()
        settings = policy()
        monitor = q5_policy.Monitor(BASELINE, settings, NC_LATENCY, 'nc')
        with (mock.patch.object(q5_host, 'native_table', return_value=owner.native),
              mock.patch.object(q5_host, 'host_memory', side_effect=host),
              mock.patch.object(q5_runtime, '_native_footprint', side_effect=OSError('denied'))):
            first = q5_runtime.take_sample(0, 50001, (50001,), owner)
            self.assertIsNone(monitor.feed(first))
            verdict = q5_policy.classify(None, {'exit_code': 0}, monitor.summary(), True, settings)
            self.assertEqual(verdict['verdict'], 'CalibrationFailed')
            self.assertIn('blind samples', verdict['reason'])
            monitor.feed(q5_runtime.take_sample(1, 50001, (50001,), owner))
            stop = monitor.feed(q5_runtime.take_sample(2, 50001, (50001,), owner))
        self.assertEqual(stop['reason'], 'sampler_blind')

    def test_unknown_final_collection_cannot_prove_cleanup(self):
        owner = self.owner()
        with mock.patch.object(owner, 'observe', side_effect=OSError('unavailable')):
            result = q5_runtime.terminate([50001], owner, [], 0, 0)
        self.assertFalse(result['proven'])
        self.assertIsNone(result['remaining'])


    def test_changed_supervisor_cannot_admit_historical_calibration(self):
        receipt = {'host': {'physical_bytes': 128 << 30}, '_out': '/unused-output'}
        plan = {'binary': __file__, 'policy': {'free_cached_floor_bytes': 2 << 30}}
        with (mock.patch.object(q5_calibration, 'load_json', return_value={}),
              mock.patch.object(q5_calibration.q5_artifacts, 'input_hashes', return_value={})):
            with self.assertRaisesRegex(q5_calibration.q5_admission.AdmissionError, 'recalibration required'):
                q5_calibration.identities(plan, None, receipt, 'historical.json')
        self.assertEqual(receipt['supervisor_source_bindings'], q5_calibration.source_bindings())


    def test_first_stop_is_preserved_without_numeric_group_signaling(self):
        with mock.patch.object(native_owned, 'NativeTable', Table):
            latch = q5_runtime.StopLatch()
        latch.groups.append(50001)
        self.assertTrue(latch.trip({'reason': 'client_timeout'}))
        self.assertFalse(latch.trip({'reason': 'server_exited'}))
        self.assertEqual(latch.stop['reason'], 'client_timeout')
        self.assertEqual(latch.ownership.native.signals, [])


if __name__ == '__main__':
    unittest.main()

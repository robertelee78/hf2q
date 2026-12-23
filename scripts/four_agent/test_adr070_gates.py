"""B3 decision examples only. No timings, model execution or hardware qualification."""
from hashlib import sha256
import unittest

from adr070_gates import FREEZE, decide, load

SEAL = sha256(FREEZE.read_bytes()).hexdigest()
PLAN = load(SEAL)
CELL = sha256(b'constructed-example').hexdigest()
GIB = 1 << 30


def design(clients=1):
    return dict(arm='M', clients=clients, context=1048576 if clients == 1 else 131072,
                cache='append', baseline=dict(executable='a'*64, bundled=True),
                candidate=dict(executable='b'*64, bundled=True))


def example(clients=1, *, candidate_duration=9):
    expected = design(clients)
    context = expected['context']
    packet = dict(seal=SEAL, arm='M', revision=PLAN['comparison']['laptop_mlx_serve'], matched=True)
    start = 10**9
    for stage in ('aa', 'ab'):
        packet[stage] = []
        for block in range(6):
            pair = {'order': list('AB' if block % 2 == 0 else 'BA')}
            for arm in pair['order']:
                candidate = stage == 'ab' and arm == 'B'
                duration = candidate_duration if candidate else 10
                slots = [dict(ttft_p95_s=1, sse_gap_max_s=0.1, sse_gaps=3,
                              turns=[dict(prompt=context-512, lcp=context-640, cached=context-641)])
                         for _ in range(clients)]
                owners = dict.fromkeys(PLAN['host']['owners'], GIB)
                owners.update(weights=20*GIB, target_kv=34*GIB, draft_kv=5*GIB)
                end = start + round(duration * 10**9)
                pair[arm] = dict(**expected['candidate' if candidate else 'baseline'],
                                 cell=CELL, seal=SEAL, start_ns=start, end_ns=end, quality=True,
                                 exact=True, complete=True, passed=True, thermal='nominal', q5='CalibrationPass',
                                 makespan_s=duration, max_request_s=duration, owners=owners, slots=slots,
                                 peak=76*GIB, other=3*GIB, recommended=107*GIB, swap_growth=0,
                                 cleanup=True, buffer_limit=80*GIB, largest_buffer=2*GIB)
                start = end + 10**9
            packet[stage].append(pair)
    return packet


def outcome(packet, merge=1, seal=SEAL, expected=None):
    return decide(packet, seal=seal, merge_ns=merge, cell=CELL, expected=expected or design())['outcome']


class Examples(unittest.TestCase):
    def test_required_geometries(self):
        for clients in (1, 4):
            self.assertEqual(outcome(example(clients), expected=design(clients)), 'Pass')
        with self.assertRaisesRegex(ValueError, 'geometry'):
            outcome(example(4), expected=dict(design(4), context=1048576))

    def test_wrong_or_invalid_comparator(self):
        for change in (dict(arm='V'), dict(matched=False),
                       dict(revision=PLAN['comparison']['studio_mlx_serve'])):
            with self.assertRaises(ValueError):
                outcome(dict(example(), **change))
        for stage, side in [('aa', 'B'), ('ab', 'A'), ('ab', 'B')]:
            for change in (dict(executable='c'*64), dict(bundled=False),
                           dict(makespan_s=20), dict(max_request_s=float('nan'))):
                packet = example()
                packet[stage][0][side].update(change)
                with self.assertRaises(ValueError):
                    outcome(packet)
            packet = example()
            packet[stage][0][side]['owners']['draft_kv'] = 0
            with self.assertRaisesRegex(ValueError, 'undercharged'):
                outcome(packet)

    def test_cold_first_turn_only(self):
        packet = example()
        expected = dict(design(), cache='cold')
        for stage in ('aa', 'ab'):
            for pair in packet[stage]:
                for arm in pair['order']:
                    turns = pair[arm]['slots'][0]['turns']
                    turns.insert(0, dict(prompt=100, lcp=0, cached=0))
        self.assertEqual(outcome(packet, expected=expected), 'Pass')
        packet['ab'][-1]['B']['slots'][0]['turns'][1]['cached'] = 0
        with self.assertRaisesRegex(ValueError, 'prefix'):
            outcome(packet, expected=expected)

    def test_pre_freeze_observation_and_mutation(self):
        with self.assertRaisesRegex(ValueError, 'late freeze'):
            outcome(example(), merge=10**9)
        with self.assertRaisesRegex(ValueError, 'freeze changed'):
            outcome(example(), seal='0'*64)
        packet = example()
        packet['ab'][-1]['B']['seal'] = 'f'*64
        with self.assertRaisesRegex(ValueError, 'changed cell'):
            outcome(packet)

    def test_incomplete_or_overcommitted(self):
        for field, value in (('peak', 108*GIB), ('other', 50*GIB), ('swap_growth', 1),
                             ('quality', False), ('exact', False), ('max_request_s', 7201)):
            packet = example()
            packet['ab'][2]['B'][field] = value
            with self.assertRaises(ValueError):
                outcome(packet)
        for size in (0, -1, 2**64):
            packet = example()
            packet['ab'][0]['B']['owners']['draft_kv'] = size
            with self.assertRaises(ValueError):
                outcome(packet)

    def test_missing_cache_and_fairness_receipts(self):
        for field in ('cached', 'ttft_p95_s', 'sse_gap_max_s'):
            packet = example(4)
            slot = packet['ab'][-1]['B']['slots'][-1]
            record = slot['turns'][0] if field == 'cached' else slot
            record[field] = None
            with self.assertRaises(ValueError):
                outcome(packet, expected=design(4))

    def test_weak_peer_win_and_slot_starvation_fail(self):
        self.assertEqual(outcome(example(candidate_duration=10.1)), 'Fail')
        starved = example(4)
        starved['ab'][0]['B']['slots'][3]['ttft_p95_s'] = 1.51
        self.assertEqual(outcome(starved, expected=design(4)), 'Fail')


if __name__ == '__main__':
    unittest.main()

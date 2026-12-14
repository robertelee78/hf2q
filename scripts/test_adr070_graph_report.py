"""CPU-only edge cases for the G1 evidence reader; no model files required."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
import torch

import adr070_graph_report as graph


VISIT = 'target2/visit23.p11.pass2.slot29/'


class GraphReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = graph.adr070_gates.load(graph.SEAL)['numeric']

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.candidate = self.root / 'candidate.safetensors'

    def sites(self, reference, candidate):
        save_file(candidate, self.candidate)
        with safe_open(self.candidate, framework='np') as trace:
            return graph.compare_sites(reference, trace, self.limits)

    def test_matching_partial_control_is_not_a_reference(self):
        control = self.root / 'control.npz'
        tape = {VISIT + 'live': np.ones(32, 'f')}
        np.savez(control, **tape)
        save_file(tape, self.candidate)
        graph.report(control, self.candidate, self.root)
        receipt = json.loads((self.root / 'report.json').read_bytes())
        self.assertFalse(receipt['passed'])
        self.assertIn('B2', receipt['error'])
        self.assertEqual(receipt['raw']['control']['path'], str(control.resolve()))
        self.assertIn('sha256', receipt['raw']['candidate'])
        with (self.root / 'sites.csv').open() as stream:
            self.assertEqual(list(csv.DictReader(stream)), [])

    def test_exact_planes_no_byte_wrapping_and_signed_zero(self):
        codes, choice, values = (VISIT + 'moe/w2/' + name for name in ('codes', 'choose4', 'values'))
        rows = self.sites({codes: np.array([[0, 128]], 'u1'), choice: np.array([True]),
                           values: np.array([[1., -0.]], 'f')},
                          {codes: np.array([256, 128], 'i8'), choice: np.array([2], 'i8'),
                           values: np.array([1., 0.], 'f')})
        self.assertEqual(graph.summarize(rows)['classifications'], {'fail': 3})
        self.assertEqual(rows[1]['first_difference']['index'], [0, 0])
        self.assertEqual(rows[1]['first_difference']['candidate'], 256)
        self.assertEqual(rows[2]['relative_l2'], 0.)
        self.assertEqual(rows[2]['first_signed_zero']['index'], [0, 1])
        self.assertEqual(rows[2]['first_signed_zero']['reference_bits'], '80000000')
        self.assertEqual(rows[2]['first_signed_zero']['candidate_bits'], '00000000')

    def test_taps_cannot_mask_one_another_or_reorder_the_first_failure(self):
        captures = 'target2/captures'
        ref = np.array([[1024., 0.], [1., 0.], [1., 0.], [1., 0.]], 'f')
        other = ref.copy()
        other[1, 1] = .03125  # Tiny if compared against the pooled norm.
        later = 'target2/visit41.p17.pass3.slot47/live'
        rows = self.sites({later: ref[0], captures: ref},
                          {later: np.zeros(2, 'f'), captures: other.ravel()})
        first = graph.summarize(rows)['first_failure']
        self.assertEqual([first[k] for k in ('position', 'physical', 'pass', 'logical', 'cache_slot', 'tap')],
                         [2, 11, 2, 23, 29, 23])
        self.assertEqual(first['relative_peak'], .03125)
        self.assertEqual(first['first_difference']['index'], [1, 1])
        self.assertEqual(rows[-1]['tap'], 48)

    def test_bad_schema_does_not_hide_a_later_nonfinite_or_zero_norm(self):
        fields = ['live', 'blocks', 'depth', 'residual', 'output']
        live, blocks, depth, residual, output = [VISIT + f for f in fields]
        v = np.zeros(2, 'f')
        rows = self.sites({live: v, blocks: np.array(1), depth: v, residual: v, output: v},
                          {blocks: np.array([1], 'i4'), depth: v.reshape(1, 2),
                           residual: np.array([1.e-30, 0.], 'f'), output: np.array([0., np.inf], 'f'),
                           'another/case': v})
        self.assertEqual(graph.summarize(rows)['classifications'], {'invalid': 4, 'fail': 2})
        self.assertEqual(rows[0]['error'], 'missing')
        self.assertIn('relative_peak', rows[3]['same_violations'])
        self.assertEqual(rows[4]['first_nonfinite']['index'], [1])
        self.assertEqual(rows[-1]['error'], 'unexpected')
        json.dumps(rows, allow_nan=False)

    def test_corrected_router_and_forged_ids_at_identical_logits(self):
        router, ids = VISIT + 'moe/router', VISIT + 'moe/ids'
        x = torch.zeros(12)
        bias = graph.common.Weights('physical11')('bias', 12, scale=.1, f32=True)
        selection, _ = graph.target.route(x, bias)
        scores = (x.sigmoid() + bias).sort(descending=True).values.double()
        rows = self.sites({router: x.numpy(), ids: selection.numpy()},
                          {router: x.numpy(), ids: selection.roll(1).numpy()})
        self.assertEqual(rows[0]['reference_margin'], float(scores[7] - scores[8]))
        self.assertIn('decision inconsistent with candidate scores', rows[0]['same_violations'])
        self.assertEqual(rows[1]['classification'], 'fail')
        self.assertFalse(graph.summarize(rows)['passed'])

    def test_greedy_tie_changed_by_one_ulp_is_not_a_rounding_exception(self):
        key, greedy = 'target0/logits', 'target0/greedy'
        ref = np.array([1., 1., 0.], 'f')
        got = ref.copy()
        got[1] = np.nextafter(got[1], np.float32(2.))
        rows = self.sites({key: ref, greedy: np.array(0)},
                          {key: got, greedy: np.array([0], 'i8')})
        self.assertEqual(rows[0]['reference_margin'], 0.)
        self.assertEqual(rows[0]['top1_changes'], 1)
        self.assertIn('changed selection', rows[0]['alternate_violations'])
        self.assertEqual(rows[0]['classification'], 'fail')

    def test_alternate_is_diagnostic_only_and_non_bf16_is_not_a_cast(self):
        depth, live = 'real20/depth', 'real20/live'
        address = 'real20/visit_pass_slot'
        v = np.ones(2, 'f')
        rows = self.sites({address: np.array([44, 0, 20]), depth: v, live: v},
                          {address: np.array([44, 0, 20], 'i8'), depth: np.array([1., 1.005], 'f'),
                           live: np.array([1., 1.00001], 'f')})
        self.assertIn('missing BF16 rounding', rows[1]['same_violations'])
        self.assertEqual(rows[2]['classification'], 'alternate_only')
        self.assertEqual(rows[2]['position'], 3)
        self.assertFalse(graph.summarize([rows[2]])['passed'])


if __name__ == '__main__':
    unittest.main()

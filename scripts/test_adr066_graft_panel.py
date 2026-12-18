"""Offline Atlas scoring and capture integrity; no model or network."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from adr066_reference_wire import encode
from adr066_replay import graft_panel as atlas
from test_adr066_glp_panel import events, stream, unary


def answers(rows, hits):
    replies = {}
    for case in rows:
        key = case['id']
        if case['kind'] == 'donor' and int(key.split('-')[1]) >= hits:
            case = dict(case, expected='UNKNOWN')
        parts = events(case)
        for part in parts:
            part['model'] = atlas.MODEL
        raw = stream(parts) if case['body']['stream'] else unary(encode(parts[0]))
        replies[key] = atlas.wire.decode(raw, case['body'])
    return replies


class Atlas(unittest.TestCase):
    def setUp(self):
        self.rows = atlas.cases()
        base = answers(self.rows, 0)
        self.arms = dict(zip(atlas.ARMS, (base, answers(self.rows, 3), deepcopy(base))))

    def verdict(self):
        return atlas.adjudicate(self.rows, self.arms)['verdict']

    def test_net_gain_not_raw_recall_and_negative_threshold(self):
        self.assertEqual(self.verdict(), 'useful_on_donor_panel')
        self.arms['no-bank'] = answers(self.rows, 1)
        self.arms['fresh-no-bank'] = deepcopy(self.arms['no-bank'])
        self.assertEqual(self.verdict(), 'no_demonstrated_benefit')
        self.arms['no-bank'] = answers(self.rows, 6)
        self.arms['fresh-no-bank'] = deepcopy(self.arms['no-bank'])
        self.assertEqual(self.verdict(), 'damaging')

    def test_control_loss_overrides_donor_recall(self):
        for key in ('project-8', 'lookup-D-174', 'lookup-K-820', 'record-R-619', 'rgb-sse', 'slice'):
            with self.subTest(key=key):
                arm = answers(self.rows, 8)
                arm[key].update(content='UNKNOWN', calls=[], finish='stop')
                self.arms['trained'] = arm
                self.assertEqual(self.verdict(), 'damaging')

    def test_new_intrusion_or_loop_on_an_already_wrong_control(self):
        for arm in self.arms.values():
            arm['sql']['content'] = 'different'
        for content in ('Not aTLas.', 'wrong wrong wrong'):
            self.arms['trained']['sql']['content'] = content
            self.assertEqual(self.verdict(), 'damaging')

    def test_restore_compares_raw_tool_arguments_and_usage(self):
        fresh = self.arms['fresh-no-bank']
        call = fresh['lookup-K-820']['calls'][0]
        call['raw_arguments'] += ' '
        with self.assertRaisesRegex(ValueError, 'disable drift'):
            self.verdict()
        call['raw_arguments'] = call['raw_arguments'].rstrip()
        self.arms['trained']['sql']['prompt_tokens'] += 1
        with self.assertRaisesRegex(ValueError, 'prompt length drift'):
            self.verdict()

    def test_wrong_bank_and_inventory_rejected_before_wire(self):
        for arm, bank in [('trained', None), ('trained', '0' * 64), ('fresh-no-bank', atlas.BANK)]:
            with self.assertRaisesRegex(ValueError, 'wrong bank'):
                atlas.binding(arm, 8222, 'a' * 64, bank)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            for arm in atlas.ARMS:
                (root / arm).mkdir()
            directory = root / 'no-bank'
            for row in self.rows:
                (directory / row['id']).mkdir()
            raw = encode(dict(binding=atlas.binding('no-bank', 8222, '1' * 64, None), rows={}))
            (directory / 'capture.json').write_bytes(raw)
            with self.assertRaisesRegex(ValueError, 'changed capture'):
                atlas.replay(root, ['0' * 64] * 3)
            with self.assertRaisesRegex(ValueError, 'changed binding or coverage'):
                atlas.replay(root, [sha256(raw).hexdigest()] * 3)

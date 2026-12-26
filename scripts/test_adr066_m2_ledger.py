"""Frozen input/position and local image-asset boundaries; no model mocks."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from adr066_m2_oracle import ledger


def fixture():
    ids = [9, 2, 7, 8, 4]
    return dict(schema='hf2q/adr066-m2-frozen-input-ledger-v1', candidate_outputs_observed=False,
        passes=[dict(id='task-0', kind='task-fixed-teacher', ids=ids, token_count=5, context=8,
                     input_ids_u32le_sha256=ledger.ids_sha256(ids), scored_positions=[3, 4, 5])],
        cases=[dict(name='first', kind='task-fixed-teacher', pass_id='task-0', token_count=3,
                    input_ids_u32le_sha256=ledger.ids_sha256(ids, 3), positions=[3],
                    prompt_tokens=3, response_positions=1),
               dict(name='followup', kind='task-fixed-teacher', pass_id='task-0', token_count=5,
                    input_ids_u32le_sha256=ledger.ids_sha256(ids), positions=[4, 5],
                    prompt_tokens=4, response_positions=2)],
        optional_cases=[dict(name='open-not-active', status='open')], not_run=[],
        counts=dict(distinct_task_cases=2, task_response_positions=3, task_maximal_passes=1,
                    task_compute_tokens=5, context_cases=0, active_compute_tokens=5))


def image_fixture(root):
    document = fixture()
    image = root / 'image.bin'
    image.write_bytes(b'bound local pixel source bytes')
    row = document['passes'][0]
    row['ids'] = [9, ledger.IMAGE_ID, ledger.IMAGE_ID, ledger.IMAGE_ID, 4]
    row['input_ids_u32le_sha256'] = ledger.ids_sha256(row['ids'])
    row['scored_positions'] = [5]
    row['token_types'] = [-1, 0, 1, 3, -1]
    row['images'] = [dict(start=1, stop=4, path='image.bin', sha256=hashlib.sha256(image.read_bytes()).hexdigest())]
    document['cases'] = [dict(name='image-end', kind='task-fixed-teacher', pass_id='task-0', token_count=5,
        input_ids_u32le_sha256=row['input_ids_u32le_sha256'], positions=[5], prompt_tokens=5, response_positions=1)]
    document['counts'].update(distinct_task_cases=1, task_response_positions=1)
    return document


class FrozenLedgerTests(unittest.TestCase):
    def write(self, root, document):
        path = root / 'ledger.json'
        raw = json.dumps(document, sort_keys=True).encode()
        path.write_bytes(raw)
        return path, hashlib.sha256(raw).hexdigest()

    def test_exact_prefixes_retain_all_positions_and_optional_stays_nonexecuting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, digest = self.write(root, fixture())
            document = ledger.load(path, expected_sha256=digest)
            self.assertEqual(document['passes'][0]['scored_positions'], [3, 4, 5])
            self.assertEqual(document['optional_cases'][0]['status'], 'open')
            self.assertEqual([row['id'] for row in document['passes']], ['task-0'])
            case = ledger.oracle_case(document['passes'][0], root, ledger_sha256=digest)
            self.assertEqual(case['ids'], [9, 2, 7, 8, 4])
            self.assertEqual(case['positions'], [3, 4, 5])
            self.assertEqual(case['ledger_sha256'], digest)

    def test_byte_changes_duplicate_json_keys_and_wrong_digest_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, digest = self.write(root, fixture())
            path.write_bytes(path.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'byte hash'):
                ledger.load(path, expected_sha256=digest)
            raw = b'{"schema":1,"schema":2}'
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                ledger.load(path, expected_sha256=hashlib.sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                ledger.load(path, expected_sha256='not-a-digest')
            raw = b'{"schema":NaN}'
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                ledger.load(path, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_missing_rows_changed_prefixes_reordering_and_false_counts_fail(self):
        changes = (
            lambda d: d['passes'][0].update(scored_positions=[3, 5]),
            lambda d: d['cases'][1].update(positions=[4]),
            lambda d: d['cases'][0].update(input_ids_u32le_sha256='0' * 64),
            lambda d: d['cases'][1].update(positions=[5, 4]),
            lambda d: d['counts'].update(active_compute_tokens=4),
            lambda d: d['cases'].append(copy.deepcopy(d['cases'][0])),
            lambda d: d['passes'][0].update(id='../escape'),
            lambda d: d['passes'][0].update(context=4),
            lambda d: d['passes'][0]['ids'].__setitem__(0, True),
            lambda d: d['passes'][0]['ids'].__setitem__(0, ledger.VOCAB),
            lambda d: d['cases'][0].update(kind='context-end'),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, change in enumerate(changes):
                with self.subTest(index=index):
                    document = fixture()
                    change(document)
                    path, digest = self.write(root, document)
                    with self.assertRaises(ValueError):
                        ledger.load(path, expected_sha256=digest)

    def test_image_bytes_types_order_and_root_binding_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            document = image_fixture(root)
            path, digest = self.write(root, document)
            loaded = ledger.load(path, expected_sha256=digest)
            case = ledger.oracle_case(loaded['passes'][0], root, ledger_sha256=digest)
            self.assertEqual(case['token_types'], [-1, 0, 1, 3, -1])
            self.assertEqual(case['images'][0]['start'], 1)
            self.assertEqual(case['images'][0]['path'], str(root / 'image.bin'))
            (root / 'image.bin').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'image bytes'):
                ledger.load(path, expected_sha256=digest)

    def test_invalid_image_span_types_and_escaping_assets_refuse(self):
        changes = (
            lambda d: d['passes'][0]['images'][0].update(path='../outside'),
            lambda d: d['passes'][0]['images'][0].update(start=2),
            lambda d: d['passes'][0]['images'][0].update(stop=6),
            lambda d: d['passes'][0]['token_types'].__setitem__(1, -1),
            lambda d: d['passes'][0]['token_types'].__setitem__(4, 1),
            lambda d: d['passes'][0].pop('images'),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, change in enumerate(changes):
                with self.subTest(index=index):
                    document = image_fixture(root)
                    change(document)
                    path, digest = self.write(root, document)
                    with self.assertRaises(ValueError):
                        ledger.load(path, expected_sha256=digest)


if __name__ == '__main__':
    unittest.main()

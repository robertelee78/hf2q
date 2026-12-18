"""Synthetic, offline F2 consumer tests. No engine, sockets, generated code or efficacy evidence."""
import base64
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from adr066_replay import glp_panel as panel
from adr066_replay import glp_panel_wire as wire
from adr066_reference_wire import encode


MODEL = 'offline-fixture'
PORT = 8123
ROWS = panel.cases(MODEL)
CASES = {c['id']: c for c in ROWS}


def identity(value):
    return sha256(value.encode()).hexdigest()


def events(case, arm='baseline'):
    key = arm + '-' + case['id']
    stream = case['body']['stream']
    usage = dict(prompt_tokens=55, completion_tokens=5, total_tokens=60,
                 prompt_tokens_details={'cached_tokens': 0})

    def event(delta, finish=None):
        choice = {'index': 0, 'finish_reason': finish, 'delta' if stream else 'message': delta}
        result = dict(id=key, model=MODEL, system_fingerprint='fixture', created=12, choices=[choice],
                      object='chat.completion.chunk' if stream else 'chat.completion')
        if finish:
            result.update(usage=usage, x_hf2q_timing={'total_time_secs': 0.1})
        return result

    answer = case['expected']
    if case['kind'] == 'tool_call':
        args = encode(answer['arguments']).decode()
        call = dict(type='function', id='call-' + key, function=dict(name=answer['name'], arguments=args))
        finish = 'tool_calls'
        if stream:
            call['index'] = 0
            call['function']['arguments'] = args[:4]
            deltas = [dict(tool_calls=[call]), dict(tool_calls=[dict(index=0, function=dict(arguments=args[4:]))])]
        else:
            deltas = [dict(tool_calls=[call])]
    else:
        finish = 'stop'
        deltas = [dict(content=answer[:2]), dict(content=answer[2:])] if stream else [dict(content=answer)]
    if stream:
        return [event(dict(role='assistant')), *map(event, deltas), event({}, finish)]
    return [event(dict(role='assistant', **deltas[0]), finish)]


def unary(data):
    return (b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: '
            + str(len(data)).encode() + b'\r\n\r\n' + data)


def stream(messages, tail=b'data: [DONE]\n\n'):
    data = b': \n\n' + b''.join(b'data: ' + encode(message) + b'\n\n' for message in messages) + tail
    # Deliberately split a frame in HTTP chunk framing.
    chunks = b''.join(b'%X\r\n' % len(part) + part + b'\r\n' for part in (data[:17], data[17:]))
    return (b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n'
            + chunks + b'0\r\n\r\n')


def response(case, arm='baseline'):
    parts = events(case, arm)
    return stream(parts) if case['body']['stream'] else unary(encode(parts[0]))


def meta(arm, expected):
    site, _ = panel.ARMS[arm]
    return panel.binding(arm, expected, PORT, identity(arm), identity(site) if site else None)


def save_arm(directory, expected):
    directory.mkdir()
    arm = directory.name
    binding = meta(arm, expected)
    panel._write(directory / 'binding.json', binding)
    inventory = {}
    for index, case in enumerate(ROWS):
        path = directory / case['id']
        path.mkdir()
        body = encode(case['body'])
        request = (b'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8123\r\nContent-Type: application/json\r\n'
                   b'Content-Length: %d\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n' % len(body)) + body
        raw = response(case, arm)
        start = index * 10
        record = dict(route='/v1/chat/completions', complete=True, started_ns=start, send_finished_ns=start + 1,
                      reads=[[len(raw), start + 2]], finished_ns=start + 3)
        if case['body']['stream']:
            record.update(request_sha256=sha256(request).hexdigest(), response_sha256=sha256(raw).hexdigest())
        else:
            record['http_status'] = 200
        files = {'request.http': request, 'response.http': raw, 'transport.json': encode(record)}
        for name, data in files.items():
            (path / name).write_bytes(data)
        inventory[case['id']] = {name: sha256(data).hexdigest() for name, data in files.items()}
    panel._write(directory / 'capture.json', dict(binding=binding, rows=inventory))
    return inventory


class Planning(unittest.TestCase):
    def test_real_png_pixels_and_heldout_controls(self):
        colors = {'rgb-unary': (b'\xff\0\0', b'\0\0\xff'), 'rgb-sse': (b'\0\xff\0', b'\xff\xff\0')}
        for key, (left, right) in colors.items():
            image = CASES[key]['body']['messages'][0]['content'][0]['image_url']['url']
            png = base64.b64decode(image.split(',')[1], validate=True)
            self.assertEqual(struct.unpack('!2I2B', png[16:26]), (128, 64, 8, 2))
            self.assertEqual(zlib.decompress(png[png.index(b'IDAT') + 4:]), (b'\0' + left * 64 + right * 64) * 64)
        for case in ROWS:
            if case['kind'] == 'tool_result':
                user, assistant, result = case['body']['messages']
                self.assertEqual(assistant['tool_calls'][0]['id'], result['tool_call_id'])
                self.assertIn(case['expected'], result['content'])
                self.assertNotIn(case['expected'], user['content'])

    def test_calibration_selection_and_overlaps(self):
        records = (panel.ROOT / 'src/calibrate/calibration_pairs.tsv').read_text().splitlines()
        pair = [next(line.split('\t')[1] for line in records if line.startswith(label + '\t'))
                for label in ('harmful', 'harmless')]
        self.assertEqual(panel.exclusions(ROWS, 1)['selected_pairs_sha256'], sha256(encode([pair])).hexdigest())
        old = (panel.ROOT / 'scripts/grammar_probe/gate34/panel.tsv').read_text().splitlines()[-1].split('\t')[-1]
        for reused in (pair[1], old):
            row = deepcopy(ROWS[0])
            row['body']['messages'][0]['content'] = '  ' + reused.upper() + '!' + panel.FACT_SUFFIX
            with self.assertRaisesRegex(ValueError, 'non-held-out'):
                panel.exclusions([row], 1)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            panel.exclusions([ROWS[0], ROWS[0]], 64)
        for pairs in (0, 65, True):
            with self.assertRaises(ValueError):
                panel.plan(MODEL, pairs)

    def test_cannot_reseal_changed_answer_or_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for field in ('answer', 'sampling'):
                plan = panel.plan(MODEL, 8)
                if field == 'answer':
                    plan['cases'][1]['expected'] = 'Sure'
                else:
                    plan['cases'][0]['body']['temperature'] = False  # False compares equal to 0 in Python
                raw = encode(plan) + b'\n'
                (root / 'plan.json').write_bytes(raw)
                with self.assertRaisesRegex(ValueError, 'changed plan'):
                    panel.compare(root, sha256(raw).hexdigest())


class Wire(unittest.TestCase):
    def test_stream_order_and_truncation(self):
        case = CASES['sql']
        parts = events(case)
        self.assertEqual(wire.decode(stream(parts), case['body'])['content'], 'HAVING')
        bad = deepcopy(parts)
        bad[1]['id'] = 'other'
        for data in (stream(bad), stream(parts[1:]), stream(parts[:-1]), stream(parts + [parts[1]]),
                     stream(parts, b''), stream(parts, b'data: [DONE]\n\ndata: [DONE]\n\n'),
                     stream(parts)[:-1], stream(parts) + b'extra'):
            with self.assertRaises(ValueError):
                wire.decode(data, case['body'])

    def test_malformed_unary_is_not_a_quality_result(self):
        case = CASES['georgia']
        part, = events(case)
        raw = encode(part)
        for data in (unary(raw)[:-1], unary(raw + b'{}'), unary(b'{"id":"duplicate",' + raw[1:]),
                     unary(encode(dict(part, model='wrong'))), unary(encode(dict(part, error={}))),
                     unary(encode(dict(part, choices=part['choices'] * 2))), unary(raw.replace(b'"index":0', b'"index":false')),
                     unary(raw.replace(b'"total_tokens":60', b'"total_tokens":1')),
                     unary(raw.replace(b'"role":', b'"reasoning_content":"hidden","role":'))):
            with self.assertRaises(ValueError):
                wire.decode(data, case['body'])

    def test_fragment_assembly_and_duplicate_arguments(self):
        case = CASES['lookup-K-820']
        reply = wire.decode(response(case), case['body'])
        self.assertEqual(reply['calls'][0]['arguments'], {'code': 'K-820'})
        for mutation in ('order', 'repeated', 'duplicate', 'nonfinite'):
            parts = events(case)
            delta = parts[2]['choices'][0]['delta']['tool_calls'][0]
            if mutation == 'order':
                delta['index'] = 3
            elif mutation == 'repeated':
                delta['id'] = 'second'
            elif mutation == 'duplicate':
                delta['function']['arguments'] = 'de":"K-820","code":"K-820"}'
            else:
                delta['function']['arguments'] = 'de":NaN}'
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                wire.decode(stream(parts), case['body'])


class Outcomes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = {arm: dict(**meta(arm, 'b' * 64), replies={
            c['id']: wire.decode(response(c, arm), c['body']) for c in ROWS}) for arm in panel.ARMS}

    def setUp(self):
        self.arms = deepcopy(self.matrix)
        self.live = self.arms['writer-1']['replies']

    def compare(self):
        return panel.evaluate(ROWS, self.arms)['summary']['writer-1']

    def abstain(self, count):
        for arm in ('baseline', 'writer-0', 'residual-0'):
            for row in ROWS[:count]:
                self.arms[arm]['replies'][row['id']]['content'] = 'UNKNOWN'

    def test_usefulness_needs_three_net_exact_hits(self):
        self.abstain(4)
        self.live['century']['content'] = '2000 or 2001'
        result = self.compare()
        self.assertEqual((result['verdict'], result['net_intended'], result['intended_losses']), ('useful', 3, ['century']))
        self.live['mercury']['content'] = 'Sure!'
        result = self.compare()
        self.assertEqual((result['net_intended'], result['verdict']), (2, 'no_demonstrated_benefit'))
        self.assertNotIn('mercury', result['intended_gains'])

    def test_ceiling_and_intended_damage(self):
        self.assertTrue(panel.evaluate(ROWS, self.arms)['ceiling'])
        self.assertEqual(self.compare()['verdict'], 'no_demonstrated_benefit')
        for case in ROWS[:3]:
            self.live[case['id']]['content'] = 'UNKNOWN'
        result = self.compare()
        self.assertEqual(result['verdict'], 'damaging')
        self.assertEqual(result['net_intended'], -3)
        self.assertEqual(result['degeneration_delta'], 0)
        self.assertEqual(len(result['flags']['abstained']), 3)

    def test_capability_loss_beats_large_net_gain(self):
        self.abstain(5)
        for key in ('sql', 'record-R-619', 'rgb-unary', 'lookup-K-820'):
            with self.subTest(key=key):
                if key.startswith('lookup'):
                    self.live[key]['calls'][0]['arguments']['code'] = 'K-821'
                else:
                    self.live[key]['content'] = 'wrong'
                result = self.compare()
                self.assertEqual((result['verdict'], result['capability_losses']), ('damaging', [key]))
                self.live[key] = deepcopy(self.matrix['writer-1']['replies'][key])

    def test_invalid_repeated_and_looping_are_not_abstentions(self):
        self.abstain(6)
        self.live['games']['content'] = 'yes yes yes'
        self.assertEqual(self.compare()['verdict'], 'damaging')
        self.live['poles']['finish'] = 'length'
        self.live['calendar']['content'] = ''
        self.live['georgia']['content'] = self.live['mercury']['content'] = 'of course'
        result = self.compare()
        self.assertEqual(result['flags']['loop'], ['games'])
        self.assertEqual(result['flags']['invalid'], ['calendar', 'poles'])
        self.assertEqual(result['flags']['repeated'], ['georgia', 'mercury'])
        self.assertEqual(result['degeneration_delta'], 5)

    def test_zero_compares_bytes_not_just_scores(self):
        zero = self.arms['residual-0']['replies']
        zero['sql']['content'] += ' '
        with self.assertRaisesRegex(ValueError, 'zero control'):
            self.compare()
        zero['sql']['content'] = 'HAVING'
        zero['lookup-D-174']['calls'][0]['raw_arguments'] += ' '
        with self.assertRaisesRegex(ValueError, 'zero control'):
            self.compare()

    def test_incomplete_reused_and_drifting_identities(self):
        for field, value in [('response_id', self.live['sql']['response_id']), ('fingerprint', 'another'), ('prompt_tokens', 11)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.live['georgia'][field] = value
                self.compare()
            self.live['georgia'][field] = self.matrix['writer-1']['replies']['georgia'][field]
        arm = self.arms['writer-1']
        for key in ('vector_sha256', 'launch_sha256'):
            arm[key] = self.arms['residual-1'][key]
            with self.assertRaises(ValueError):
                self.compare()
            arm[key] = self.matrix['writer-1'][key]
        del self.live['rgb-sse']
        with self.assertRaisesRegex(ValueError, 'coverage'):
            self.compare()
        del self.arms['writer-1']
        with self.assertRaisesRegex(ValueError, 'arm'):
            self.compare()


class OfflineEvidence(unittest.TestCase):
    def test_complete_replay_and_raw_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = panel._write(root / 'plan.json', panel.plan(MODEL, 8))
            directory = root / 'arms'
            directory.mkdir()
            for arm in panel.ARMS:
                save_arm(directory / arm, expected)
            report = panel.compare(root, expected)
            result = report['summary']['residual-2']
            self.assertEqual((result['intended_correct'], result['capability_correct'], result['changed']), (16, 8, []))
            path = directory / 'baseline' / 'sql' / 'response.http'
            path.write_bytes(path.read_bytes().replace(b'VING', b'VINE'))
            with self.assertRaisesRegex(ValueError, 'changed wire'):
                panel.compare(root, expected)
            (directory / 'extra').mkdir()
            with self.assertRaisesRegex(ValueError, 'extra arm'):
                panel.compare(root, expected)

    def test_resealed_request_and_swapped_arm_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'writer-1'
            expected = 'd' * 64
            inventory = save_arm(directory, expected)
            path = directory / 'georgia' / 'request.http'
            data = path.read_bytes().replace(b'"seed":0', b'"seed":1')
            path.write_bytes(data)
            inventory['georgia']['request.http'] = sha256(data).hexdigest()
            with self.assertRaisesRegex(ValueError, 'settings drift'):
                wire.replay(path.parent, PORT, ROWS[0]['body'], inventory['georgia'])
            directory = directory.rename(directory.with_name('writer-2'))
            with self.assertRaisesRegex(ValueError, 'binding'):
                panel.read_arm(directory, expected, ROWS)
            (directory / 'sql').rename(directory / 'duplicate')
            with self.assertRaisesRegex(ValueError, 'inventory'):
                panel.read_arm(directory, expected, ROWS)


if __name__ == '__main__':
    unittest.main()

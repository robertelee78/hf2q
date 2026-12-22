#!/usr/bin/env python3
"""Offline regressions for shipping the signed executable actually smoke-tested."""
import json
from pathlib import Path
import tempfile
import unittest

import smoke_standalone_candidate as smoke
import verify_tested_artifact as guard


class TestedArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'signed').mkdir()
        self.binary = self.root / 'signed/hf2q-aarch64-apple-darwin'
        self.binary.write_bytes(b'exact signed candidate bytes')
        self.identity = dict(candidate_run_id='123', source_sha='a' * 40, version='0.1.38', binary_sha256=guard.sha256(self.binary))
        (self.root / 'candidate.json').write_text(json.dumps(self.identity))
        (self.root / 'signed/proof.json').write_text(json.dumps(dict(source_sha='a' * 40, version='0.1.38',
                                                                    asset=dict(sha256=self.identity['binary_sha256']))))
        self.record = self.root / 'tested-artifact.json'

    def test_unchanged_tested_candidate_can_resume(self):
        smoke.smoke(self.root, self.root / 'smoke', lambda identity: smoke.panel(self.send))
        record = self.root / 'smoke/tested-artifact.json'
        self.assertEqual(guard.verify(record, self.root), self.identity)
        self.assertEqual(guard.verify(record, self.root), self.identity)

    def send(self, name, body):
        content = {'marker': 'HF2Q_OK', 'capital': 'Paris', 'arithmetic': '{"sum":42,"parity":"even"}',
                   'continuation-unary': '42', 'continuation-sse': '42'}.get(name, '')
        message = dict(role='assistant', content=content, tool_calls=[])
        if name.startswith('tool-'):
            message['tool_calls'] = [dict(id='call-1', type='function', function=dict(name='release_sum', arguments='{"a":17,"b":25}'))]
        return message, 'tool_calls' if message['tool_calls'] else 'stop'

    def test_missing_or_mismatched_record_refuses(self):
        with self.assertRaises(OSError):
            guard.verify(self.record, self.root)
        for field, wrong in (('binary_sha256', 'b' * 64), ('source_sha', 'b' * 40), ('version', '0.1.39'), ('candidate_run_id', '124')):
            with self.subTest(field=field):
                value = dict(self.identity, **{field: wrong})
                self.record.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, field):
                    guard.verify(self.record, self.root)

    def test_new_binary_cannot_reuse_test_record(self):
        self.record.write_text(json.dumps(self.identity))
        self.binary.write_bytes(b'newly rebuilt signed candidate')
        with self.assertRaisesRegex(ValueError, 'candidate identity changed'):
            guard.verify(self.record, self.root)

    def test_wrong_semantic_answers_never_write_test_record(self):
        for name, wrong in (('marker', ''), ('capital', 'Lyon'), ('arithmetic', '{"sum":80,"parity":"even"}'),
                            ('continuation-unary', '80'), ('continuation-sse', '80')):
            with self.subTest(name=name):
                output = self.root / name
                def send(key, body):
                    message, finish = self.send(key, body)
                    if key == name:
                        message['content'] = wrong
                    return message, finish
                with self.assertRaises(ValueError):
                    smoke.smoke(self.root, output, lambda identity: smoke.panel(send))
                self.assertFalse((output / 'tested-artifact.json').exists())

    def test_changed_binary_during_smoke_leaves_no_record(self):
        output = self.root / 'changed'
        with self.assertRaises(ValueError):
            smoke.smoke(self.root, output, lambda identity: self.binary.write_bytes(b'changed while testing'))
        self.assertFalse((output / 'tested-artifact.json').exists())

    def test_sse_keeps_tool_fragments_and_rejects_incomplete_stream(self):
        common = dict(id='response-1', model=smoke.MODEL, system_fingerprint='hf2q-0.1.38-mlx-native')
        parts = [dict(index=0, id='call-1', type='function', function=dict(name='release_sum', arguments='{"a":17,')),
                 dict(index=0, function=dict(arguments='"b":25}'))]
        events = [dict(common, choices=[dict(index=0, delta=dict(tool_calls=[part]), finish_reason=None)]) for part in parts]
        events.append(dict(common, choices=[dict(index=0, delta={}, finish_reason='tool_calls')]))
        raw = ': \n\n' + ''.join('data: ' + json.dumps(event) + '\n\n' for event in events) + 'data: [DONE]\n\n'
        message, finish = smoke.reply(raw, True, '0.1.38')
        self.assertEqual(finish, 'tool_calls')
        self.assertEqual(json.loads(message['tool_calls'][0]['function']['arguments']), {'a': 17, 'b': 25})
        with self.assertRaisesRegex(ValueError, 'missing SSE completion'):
            smoke.reply(raw.replace('data: [DONE]\n\n', ''), True, '0.1.38')


if __name__ == '__main__':
    unittest.main()

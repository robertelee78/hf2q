"""Exercise Flash-1214 release pins and the boundary before a large payload read."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import verify_deepseek41_gate_artifact as gate


class ArtifactTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).resolve() / '1214.hf2q.json'
        self.pub = gate.qualified()['publication']
        self.env = dict(gate.pins(self.pub), DEEPSEEK41_MODEL_PATH=str(self.path))

    def test_every_selector_required_before_open(self):
        for key in ('PROFILE', 'GENERATION', 'MODEL_SHA256', 'MANIFEST_SHA256',
                    'TEXT_SHA256', 'MMPROJ_SHA256', 'DSPARK_SHA256'):
            name = 'DEEPSEEK41_' + key
            for value in (None, '', 'unqualified'):
                env = dict(self.env)
                if value is None:
                    del env[name]
                else:
                    env[name] = value
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, name):
                    gate.verify(env)

    def test_wrong_order_crossed_companions_and_reduced_profile(self):
        shards = [m for m in self.pub['members'] if m['name'].startswith('model-')]
        for key, value in [('DEEPSEEK41_TEXT_SHA256', gate.audit.text_identity(shards[::-1])),
                           ('DEEPSEEK41_MMPROJ_SHA256', self.env['DEEPSEEK41_DSPARK_SHA256']),
                           ('DEEPSEEK41_DSPARK_SHA256', self.env['DEEPSEEK41_MMPROJ_SHA256']),
                           ('DEEPSEEK41_PROFILE', gate.audit.REDUCED)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                gate.verify({**self.env, key: value})

    def test_rehashed_alternative_audit_not_qualified(self):
        record = json.loads(gate.QUALIFICATION.read_bytes())
        record['audit']['publication']['members'][1]['sha256'] = '0' * 64
        body = json.dumps(record['audit'], sort_keys=True, indent=2) + '\n'
        record['audit_sha256'] = hashlib.sha256(body.encode()).hexdigest()
        self.path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'qualification audit'):
            gate.qualified(self.path)

    def test_no_0731_fallback_or_relative_path(self):
        del self.env['DEEPSEEK41_MODEL_PATH']
        self.env['DEEPSEEK4_MODEL_PATH'] = str(self.path)
        for env in (self.env, dict(self.env, DEEPSEEK41_MODEL_PATH=self.path.name)):
            with self.assertRaisesRegex(ValueError, 'DEEPSEEK41_MODEL_PATH'):
                gate.verify(env)

    def test_descriptor_hash_checked_before_manifest(self):
        members = {r['name']: {k: r[k] for k in ('name', 'bytes', 'sha256')}
                   for r in self.pub['members']}
        descriptor = dict(schema_version=1, kind='hf2q.split-gguf.publication',
                          generation=self.pub['generation'], manifest=members[gate.audit.MANIFEST],
                          conversion_receipt=members[gate.audit.MANIFEST + '.receipt.json'])
        body = json.dumps(descriptor, indent=2)
        self.path.write_text(body.replace('publication', 'publicatioN'))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            gate.verify(self.env)
        self.path.write_text(body)
        with self.assertRaisesRegex(FileNotFoundError, gate.audit.MANIFEST):
            gate.verify(self.env)
        link = self.path.with_suffix('.link')
        link.symlink_to(self.path)
        with self.assertRaisesRegex(ValueError, 'unsafe member'):
            gate.verify(dict(self.env, DEEPSEEK41_MODEL_PATH=str(link)))


if __name__ == '__main__':
    unittest.main()

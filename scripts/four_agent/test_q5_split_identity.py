"""ADR-066 C9a split proof: real publication schema, tiny local members, no model reads."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import q3_identity
import q5_admission
import q5_artifacts as artifacts


def encode(doc):
    return json.dumps(doc, indent=2).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seal(path, raw):
    path.write_bytes(raw)
    return {'name': path.name, 'bytes': len(raw), 'sha256': digest(raw)}


def documents(pub):
    # The audit sorts object keys. The publisher serializes each seal in declaration order.
    pub['members'] = [{key: row[key] for key in ('name', 'bytes', 'sha256')} for row in pub['members']]
    manifest, *members, receipt = pub['members']
    target = pub['text_identity_sha256']
    descriptor = {'schema_version': 1, 'kind': 'hf2q.split-gguf.publication', 'generation': pub['generation'],
                  'manifest': manifest, 'conversion_receipt': receipt}
    model = {'schema_version': 1, 'kind': 'hf2q.split-gguf.manifest', 'generation': pub['generation'],
             'profile': pub['profile'], 'text': {'architecture': 'deepseek41', 'embedding_length': 5120,
                                                'identity_sha256': target, 'shards': members[:9]},
             'companions': [{'role': 'vision-projector', 'architecture': 'deepseek41v', 'embedding_length': 5120,
                             'file': members[9], 'target_identity_sha256': target},
                            {'role': 'dspark-drafter', 'architecture': 'dflash', 'embedding_length': 5120,
                             'file': members[10], 'target_identity_sha256': target}],
             'evidence': members[11:]}
    return descriptor, model


class SplitIdentity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name).resolve()
        self.path = folder / 'flash-1214.hf2q.json'
        self.results = json.loads(artifacts.C9A_RESULTS.read_bytes())
        self.pub = pub = self.results['audit']['publication']
        leaf = self.path.name.encode()
        key = digest(b'hf2q\0split-gguf-publication\0v1\0' + len(leaf).to_bytes(8, 'little') + leaf)
        self.root = folder / '.hf2q-split-generations' / key / pub['generation']
        self.root.mkdir(parents=True)
        for row in pub['members'][1:-1]:
            row.update(seal(self.root / row['name'], row['name'].encode()))
        data = b'hf2q\0split-gguf-set\0v1\0' + (9).to_bytes(8, 'little')
        for i, row in enumerate(pub['members'][1:10]):
            data += i.to_bytes(8, 'little') + row['bytes'].to_bytes(8, 'little') + bytes.fromhex(row['sha256'])
        pub['text_identity_sha256'] = digest(data)
        self.descriptor, self.model = documents(pub)
        self.results_path = folder / 'results.json'
        self.publish()

    def publish(self, output_override=None):
        manifest = self.descriptor['manifest']
        manifest.update(seal(self.root / manifest['name'], encode(self.model)))
        conversion = self.results['conversion']
        receipt = {'schema_version': 3, 'quant_selector': self.pub['profile'],
                   'source': {'kind': 'local_directory', 'snapshot_sha256': conversion['snapshot_sha256'],
                              'files': [{'path': f'file-{i}', 'size': 1, 'sha256': digest(b'x')}
                                        for i in range(conversion['source_files'])]},
                   'converter': {'package': 'hf2q', 'version': '0.1.36', 'git_commit': conversion['source']},
                   'output': {'path': str(self.root / manifest['name']), 'size': manifest['bytes'],
                              'sha256': manifest['sha256'], **(output_override or {})}}
        row = self.descriptor['conversion_receipt']
        row.update(seal(self.root / row['name'], encode(receipt)))
        self.pub['descriptor_sha256'] = seal(self.path, encode(self.descriptor))['sha256']
        self.pub['bytes'] = self.path.stat().st_size + sum(r['bytes'] for r in self.pub['members'])
        self.results_path.write_bytes(encode(self.results))
        self.pin = digest(encode(self.results))

    def tiny_pin(self):
        return patch.multiple(artifacts, C9A_RESULTS=self.results_path, C9A_SHA256=self.pin)

    def test_schema_reproduces_checked_in_descriptor_and_manifest(self):
        raw = artifacts.C9A_RESULTS.read_bytes()
        self.assertEqual(digest(raw), artifacts.C9A_SHA256)
        pub = json.loads(raw)['audit']['publication']
        descriptor, model = documents(pub)
        self.assertEqual(digest(encode(descriptor)), pub['descriptor_sha256'])
        self.assertEqual(digest(encode(model)), descriptor['manifest']['sha256'])
        self.assertEqual(artifacts._text_identity(model['text']['shards']), pub['text_identity_sha256'])
        # A coherent but unapproved publication cannot be vouched for by an operator.
        with self.assertRaises(artifacts.ArtifactError):
            artifacts.artifact_identity(self.path, self.pub['descriptor_sha256'])

    def test_descriptor_and_complete_publication_are_distinct(self):
        with self.tiny_pin():
            identity = artifacts.artifact_identity(self.path, self.pub['descriptor_sha256'])
            artifacts.require_deepseek41_identity(json.loads(encode(identity)))
            with self.assertRaises(artifacts.ArtifactError):
                artifacts.artifact_identity(self.path, self.pub['text_identity_sha256'])
        self.assertEqual(identity['bytes'], self.path.stat().st_size)
        self.assertEqual(identity['sha256'], digest(self.path.read_bytes()))
        split = identity['split']
        self.assertEqual(split['bytes'], self.pub['bytes'])
        self.assertEqual(split['text_identity_sha256'], self.pub['text_identity_sha256'])
        members = [split['manifest'], *split['shards'], *(c['file'] for c in split['companions']),
                   *split['evidence'], split['conversion_receipt']]
        self.assertEqual([{k: r[k] for k in ('name', 'sha256', 'bytes')} for r in members], self.pub['members'])
        for member in members:
            self.assertEqual(member['mtime_ns'], (self.root / member['name']).stat().st_mtime_ns)

    def test_every_seal_is_hashed_and_every_member_is_sized(self):
        with self.tiny_pin():
            for path in (self.path, self.root / 'manifest.hf2q.json', self.root / 'manifest.hf2q.json.receipt.json',
                         self.results_path):
                with self.subTest(seal=path.name):
                    raw = path.read_bytes()
                    path.write_bytes(raw.replace(b' ', b'\t', 1))  # still valid JSON of the same size
                    with self.assertRaisesRegex(artifacts.ArtifactError, 'digest mismatch'):
                        artifacts.artifact_identity(self.path, self.pub['descriptor_sha256'])
                    path.write_bytes(raw)
            for row in self.pub['members']:
                with self.subTest(member=row['name']):
                    path = self.root / row['name']
                    raw = path.read_bytes()
                    path.write_bytes(raw[:-1])
                    with self.assertRaisesRegex(artifacts.ArtifactError, 'wrong size'):
                        artifacts.artifact_identity(self.path)
                    path.write_bytes(raw)

    def test_self_consistent_seals_cannot_hide_wrong_declarations(self):
        original = self.model
        for change in (lambda m: m['text']['shards'].reverse(),
                       lambda m: m['text']['shards'][0].update(name='../outside.gguf'),
                       lambda m: m['companions'][0].update(target_identity_sha256='a' * 64),
                       lambda m: m['companions'][1].update(architecture='deepseek41'),
                       lambda m: m['evidence'].pop()):
            self.model = copy.deepcopy(original)
            change(self.model)
            self.publish()
            with self.tiny_pin(), self.assertRaisesRegex(artifacts.ArtifactError, 'manifest'):
                artifacts.artifact_identity(self.path)
        self.model = original
        for output in ({'size': 1}, {'path': '/wrong/manifest.hf2q.json'}, {'sha256': 'b' * 64}):
            self.publish(output)
            with self.tiny_pin(), self.assertRaisesRegex(artifacts.ArtifactError, 'receipt binding'):
                artifacts.artifact_identity(self.path)

    def test_refuses_missing_extra_and_symlinked_members(self):
        with self.tiny_pin():
            extra = self.root / 'model-00010-of-00009.gguf'
            extra.write_bytes(b'not declared')
            with self.assertRaisesRegex(artifacts.ArtifactError, 'unexpected GGUF'):
                artifacts.artifact_identity(self.path)
            extra.unlink()
            for path in (self.path, self.root / 'dspark.gguf', self.root / 'manifest.hf2q.json', self.root):
                saved = path.with_name('saved')
                path.rename(saved)
                with self.assertRaises(artifacts.ArtifactError):
                    artifacts.artifact_identity(self.path)
                path.symlink_to(saved)
                with self.assertRaises(artifacts.ArtifactError):
                    artifacts.artifact_identity(self.path)
                path.unlink()
                saved.rename(path)

    def test_q3_and_q5_reject_drift_even_with_identical_descriptor(self):
        def matches(left, right):
            return q3_identity.same_model({'arms': {'A': {'artifact': left}, 'B': {'artifact': right}}})

        def controls(artifact):
            plan = {'family': 'deepseek41', 'measured_arms': ['experiment'], 'peer_unavailable_evidence': [],
                    'declared': {'experiment': {'commit': 'commit'}},
                    'arms': {'experiment': {'engine_kind': 'hf2q', 'case_sha256': 'case', 'overrides': {}}}}
            ids = {'host': {}, 'python': {'sha256': 'python'},
                   'arms': {'experiment': {'artifact': artifact, 'binary': {'sha256': 'binary'}}}}
            return q3_identity.controls_identity(plan, ids)

        with self.tiny_pin():
            original = artifacts.artifact_identity(self.path)
            self.assertTrue(matches(original, artifacts.artifact_identity(self.path)))
            self.assertTrue(q5_admission.same_artifact(original, artifacts.artifact_identity(self.path)))
            incomplete = {k: v for k, v in original.items() if k != 'split'}
            with self.assertRaises(artifacts.ArtifactError):
                artifacts.require_deepseek41_identity(incomplete)
            self.assertFalse(matches(original, incomplete))
            self.assertFalse(q5_admission.same_artifact(incomplete, original))
            for row in self.pub['members']:
                with self.subTest(member=row['name']):
                    before = artifacts.artifact_identity(self.path)
                    member = self.root / row['name']
                    stat = member.stat()
                    os.utime(member, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                    after = artifacts.artifact_identity(self.path)
                    self.assertEqual(before['sha256'], after['sha256'])
                    self.assertFalse(matches(before, after))
                    self.assertFalse(q5_admission.same_artifact(before, after))
                    self.assertNotEqual(controls(before), controls(after))
                    with self.assertRaises(artifacts.ArtifactError):
                        artifacts.require_deepseek41_identity(before)


if __name__ == '__main__':
    unittest.main()

"""Tiny synthetic receipts only; no model or optimization-acceptance claims."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from adr066_m2_oracle import compiled, transition
from adr066_m2_oracle.resume import StateCheckpoint
from adr066_m2_oracle.stream import SelectionStream


def sha(value):
    return hashlib.sha256(value).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'


def kernel(version):
    # The old fixture has the exact ABI1 top-level provenance inventory: it
    # predates reduction_order and BOTH outer-order metadata fields.
    result = {'binding': {'schema': f'adr066-m2-compiled-v{version}',
                          'source_sha256': sha(f'kernel-{version}'.encode()),
                          'source': f'/synthetic/{version}/deterministic.c',
                          'library': f'/synthetic/{version}/kernel.dylib',
                          'compiler': '/synthetic/compiler', 'compiler_sha256': sha(b'compiler'),
                          'compiler_version': 'synthetic-test-only',
                          'flags': ['-fno-fast-math', '-ffp-contract=off'],
                          'link_flags': ['-shared'], 'platform': 'synthetic-test-only',
                          'machine': 'synthetic-test-only', 'policy': compiled._POLICY},
              'build_sha256': sha(f'build-{version}'.encode()),
              'command': ['synthetic', str(version)],
              'library_sha256': sha(f'binary-{version}'.encode()),
              'loaded_library': f'/synthetic/{version}/kernel.dylib',
              'threads': 1, 'policy': compiled._POLICY,
              'inner_product_status': 'candidate; NVIDIA T.gemm inner order unspecified',
              'plain_policy': 'ordered-f64-products-sum/f32-dot/optional-f32-bias/input-dtype-or-explicit-output'}
    if version >= 2:
        result.update(reduction_order='forward', outer_order_policy=compiled._OUTER_POLICY,
                      outer_order_policy_sha256=compiled._OUTER_POLICY_SHA256)
    return result


def execution(pass_id, new=False):
    result = {'schedule': 'canonical-whole-prefix/serial-attention-slots-v1',
              'binding': {'model': 'synthetic-test-only', 'input': pass_id},
              'compiled_arithmetic': kernel(2 if new else 1),
              'query_byte_budget': 1024,
              'ids_i64_sha256': sha(bytes([pass_id, 7, 3])),
              'positions': [1, 3], 'model_args': {'n_layers': 4, 'dim': 2, 'max_seq_len': 3},
              'physical_max_seq_len': 8, 'initial_hidden_sha256': None,
              'token_types_sha256': None,
              'implementation_sha256': {
                  'adr066_m2_oracle/prefix.py': sha(b'new-prefix' if new else b'old-prefix'),
                  'adr066_m2_oracle/resume.py': sha(b'unchanged-resume')}}
    if new:
        result['expert_schedule'] = 'expert-outer-v1'
    return result


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.directories = [self.root / 'pass-a', self.root / 'pass-b']
        self.old = [execution(index) for index in range(2)]
        self.new = [execution(index, new=True) for index in range(2)]
        self.boundaries = [1, 3]
        passes = []
        for index, directory in enumerate(self.directories):
            directory.mkdir()
            manifests = {}
            for layer in range(self.boundaries[index]):
                path = self.archive(index, layer)
                self.save(path, self.old[index], layer)
                manifests[f'{layer:02}'] = sha((path / 'manifest.json').read_bytes())
            passes.append({'directory': str(directory), 'next_layer': self.boundaries[index],
                           'old_execution': self.old[index], 'new_execution': self.new[index],
                           'archives': manifests})
        self.proof = {'schema': transition.PROOF_SCHEMA, 'kind': 'synthetic-test-only',
                      'old_provenance': {key: self.old[0][key] for key in (
                          'implementation_sha256', 'compiled_arithmetic')},
                      'new_provenance': {key: self.new[0][key] for key in (
                          'implementation_sha256', 'compiled_arithmetic')},
                      'evidence': {'state_bytes_equal': True, 'capture_bytes_equal': True,
                                   'output_bytes_equal': True, 'planted_fault_detected': True,
                                   'peak_rss_bytes': 1024, 'remaining_savings_seconds': 7200},
                      'passes': passes}
        self.proof_path = self.root / 'synthetic-proof.json'
        self.descriptor = {'schema': transition.SCHEMA, 'proof_file': str(self.proof_path),
                           'proof_sha256': ''}
        self.publish_proof()

    def archive(self, index, layer):
        return self.directories[index] / 'layers' / f'{layer:02}'

    @staticmethod
    def save(path, binding, layer):
        return StateCheckpoint(path, binding=binding).save(
            layer + 1, {'residual': torch.tensor([[layer, 9]], dtype=torch.bfloat16),
                        'pre_mix': torch.tensor([[1.0, 0.0]], dtype=torch.float32)},
            {'owner': layer}, [{'layer': value} for value in range(layer + 1)])

    def publish_proof(self):
        data = encoded(self.proof)
        self.proof_path.write_bytes(data)
        self.descriptor['proof_sha256'] = sha(data)

    def validate(self, index=0, execution=None):
        return transition.validate_transition(
            self.descriptor, self.new[index] if execution is None else execution,
            self.directories[index], allow_test_proof=True)

    def test_exact_execution_without_transition_remains_strict(self):
        path = self.archive(0, 0)
        self.assertIsNone(transition.validate_transition(None, self.old[0], self.directories[0]))
        actual = transition.load_checkpoint(path, self.old[0])
        self.assertEqual(actual['next_layer'], 1)
        self.assertTrue(torch.equal(actual['tensors']['residual'],
                                    torch.tensor([[0, 9]], dtype=torch.bfloat16)))
        with self.assertRaisesRegex(ValueError, 'binding mismatch'):
            transition.load_checkpoint(path, self.new[0])
        current = self.archive(0, 1)
        self.save(current, self.new[0], 1)
        self.assertEqual(transition.load_checkpoint(current, self.new[0])['next_layer'], 2)

    def test_completed_archives_are_reused_without_republication(self):
        validated = self.validate(1)
        before = {path: (path.stat().st_ino, path.read_bytes())
                  for layer in range(3) for path in self.archive(1, layer).iterdir()}
        for layer in reversed(range(3)):
            loaded = transition.load_checkpoint(self.archive(1, layer), self.new[1], validated)
            self.assertEqual(loaded['next_layer'], layer + 1)
            self.assertEqual(loaded['trace'], [{'layer': value} for value in range(layer + 1)])
        self.save(self.archive(1, 3), self.new[1], 3)
        current = transition.load_checkpoint(self.archive(1, 3), self.new[1], validated)
        self.assertEqual(current['next_layer'], 4)
        for path, identity in before.items():
            self.assertEqual((path.stat().st_ino, path.read_bytes()), identity)

    def test_fully_completed_pass_remains_old_without_replaying_final_layer(self):
        self.save(self.archive(1, 3), self.old[1], 3)
        row = self.proof['passes'][1]
        row['next_layer'] = 4
        row['archives']['03'] = sha((self.archive(1, 3) / 'manifest.json').read_bytes())
        self.publish_proof()
        validated = self.validate(1)
        restored = transition.load_checkpoint(self.archive(1, 3), self.new[1], validated)
        self.assertEqual(restored['next_layer'], 4)
        self.assertEqual(restored['tensors']['residual'].tolist(), [[3, 9]])
        self.assertEqual(transition.candidate_execution(3, self.new[1], validated), self.old[1])

    def test_uneven_passes_select_their_own_boundary(self):
        first, second = self.validate(0), self.validate(1)
        self.assertEqual((first.next_layer, second.next_layer), (1, 3))
        self.assertEqual(transition.candidate_execution(1, self.new[0], first), self.new[0])
        self.assertEqual(transition.candidate_execution(1, self.new[1], second), self.old[1])
        with self.assertRaisesRegex(ValueError, 'another execution'):
            transition.load_checkpoint(self.archive(0, 0), self.new[0], second)
        with self.assertRaisesRegex(ValueError, 'outside'):
            transition.load_checkpoint(self.archive(0, 0), self.new[1], second)

    def test_old_candidate_rows_open_only_with_pretransition_producer_binding(self):
        validated = self.validate(1)
        directory = self.directories[1] / 'selections' / 'producer-1'
        producer = 1
        old_binding = {'execution': self.old[1], 'producer': producer}
        with SelectionStream.create(directory, length=2, topk=1, ratio=1,
                                    has_candidates=True, binding=old_binding) as stream:
            stream.write(0, np.array([[[0]]], dtype=np.int32),
                         np.array([[[True]]], dtype=np.bool_))
            stream.write(1, np.array([[[1]]], dtype=np.int32),
                         np.array([[[True, False]]], dtype=np.bool_))
            stream.finalize()
        chosen = transition.candidate_execution(producer, self.new[1], validated)
        with SelectionStream.open(directory, binding={'execution': chosen, 'producer': producer}) as stream:
            np.testing.assert_array_equal(stream.read_candidates(1), [[[True, False]]])
        post_cutover = transition.candidate_execution(3, self.new[1], validated)
        with self.assertRaises(ValueError):
            SelectionStream.open(directory, binding={'execution': post_cutover, 'producer': producer})
        chosen['positions'].append(99)
        self.assertEqual(transition.candidate_execution(1, self.new[1], validated), self.old[1])

    def test_posttransition_layer_cannot_use_old_binding(self):
        validated = self.validate()
        self.save(self.archive(0, 1), self.old[0], 1)
        with self.assertRaisesRegex(ValueError, 'not allowed'):
            transition.load_checkpoint(self.archive(0, 1), self.new[0], validated)

    def test_old_manifest_cannot_be_rebound_in_place(self):
        validated = self.validate()
        path = self.archive(0, 0) / 'manifest.json'
        manifest = json.loads(path.read_bytes())
        manifest['binding'] = self.new[0]
        path.write_bytes(encoded(manifest))
        with self.assertRaisesRegex(ValueError, 'manifest changed'):
            transition.load_checkpoint(path.parent, self.new[0], validated)
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            self.validate()

    def test_changed_generated_execution_is_never_implicitly_compatible(self):
        for field, value in (
            ('binding', {'model': 'changed'}), ('ids_i64_sha256', sha(b'changed-input')),
            ('positions', [2, 3]), ('model_args', {'n_layers': 4, 'dim': 3, 'max_seq_len': 3}),
            ('physical_max_seq_len', 9), ('query_byte_budget', 2048),
            ('initial_hidden_sha256', sha(b'image')), ('token_types_sha256', sha(b'types')),
            ('compiled_arithmetic', kernel(3)), ('implementation_sha256', {'x': sha(b'changed')}),
            ('expert_schedule', 'other-schedule')):
            with self.subTest(field=field):
                changed = deepcopy(self.new[0])
                changed[field] = value
                with self.assertRaises(ValueError):
                    self.validate(execution=changed)

    def test_rehashed_proof_cannot_authorize_unrelated_execution_changes(self):
        for field, value in (('binding', {'model': 'changed'}), ('ids_i64_sha256', sha(b'changed')),
                             ('query_byte_budget', 2), ('positions', [1])):
            with self.subTest(field=field):
                original = self.proof['passes'][0]['new_execution'][field]
                self.proof['passes'][0]['new_execution'][field] = value
                self.publish_proof()
                with self.assertRaisesRegex(ValueError, 'non-expert execution'):
                    self.validate()
                self.proof['passes'][0]['new_execution'][field] = original
        self.publish_proof()

    def test_real_shaped_abi1_omissions_allow_only_explicit_forward_abi2_cutover(self):
        validated = self.validate()
        old_kernel = self.old[0]['compiled_arithmetic']
        self.assertEqual(set(old_kernel), {'binding', 'build_sha256', 'command',
                                          'inner_product_status', 'library_sha256',
                                          'loaded_library', 'plain_policy', 'policy', 'threads'})
        restored = transition.load_checkpoint(self.archive(0, 0), self.new[0], validated)
        self.assertEqual(restored['tensors']['residual'].tolist(), [[0, 9]])
        chosen = transition.candidate_execution(0, self.new[0], validated)
        self.assertEqual(chosen, self.old[0])
        for field in ('reduction_order', 'outer_order_policy', 'outer_order_policy_sha256'):
            self.assertNotIn(field, chosen['compiled_arithmetic'])
            self.assertIn(field, self.new[0]['compiled_arithmetic'])

    def test_missing_order_on_v2_is_never_normalized_as_legacy_forward(self):
        self.old[0]['compiled_arithmetic']['binding']['schema'] = 'adr066-m2-compiled-v2'
        self.publish_proof()
        with self.assertRaisesRegex(ValueError, 'only for forward'):
            self.validate()

    def test_new_v2_requires_explicit_forward_and_exact_outer_metadata(self):
        for field in ('reduction_order', 'outer_order_policy', 'outer_order_policy_sha256'):
            with self.subTest(field=field):
                original = self.new[0]['compiled_arithmetic'].pop(field)
                self.publish_proof()
                with self.assertRaisesRegex(ValueError, 'kernel arithmetic policy'):
                    self.validate()
                self.new[0]['compiled_arithmetic'][field] = original
        self.publish_proof()

    def test_unknown_old_schema_cannot_claim_implicit_forward(self):
        self.old[0]['compiled_arithmetic']['binding']['schema'] = 'adr066-m2-compiled-v0'
        self.publish_proof()
        with self.assertRaisesRegex(ValueError, 'unsupported transition kernel build schema'):
            self.validate()

    def test_kernel_policy_or_thread_change_is_not_a_schedule_transition(self):
        for field, value in (('threads', 2), ('reduction_order', 'reverse'), ('policy', 'other'),
                             ('plain_policy', 'other'), ('inner_product_status', 'other')):
            with self.subTest(field=field):
                original = self.new[0]['compiled_arithmetic'][field]
                self.new[0]['compiled_arithmetic'][field] = value
                self.publish_proof()
                with self.assertRaisesRegex(ValueError, 'kernel arithmetic policy'):
                    self.validate()
                self.new[0]['compiled_arithmetic'][field] = original
        build = self.new[0]['compiled_arithmetic']['binding']
        for field, value in (('flags', ['-ffast-math']), ('compiler', '/different/compiler'),
                             ('compiler_sha256', sha(b'other-compiler')), ('compiler_version', 'other'),
                             ('platform', 'other'), ('machine', 'other'), ('link_flags', ['other']),
                             ('policy', 'other')):
            with self.subTest(build_field=field):
                original = build[field]
                build[field] = value
                self.publish_proof()
                with self.assertRaisesRegex(ValueError, 'kernel build policy'):
                    self.validate()
                build[field] = original

    def test_matched_reverse_kernels_are_outside_forward_transition_authorization(self):
        for row in self.proof['passes']:
            row['old_execution']['compiled_arithmetic']['reduction_order'] = 'reverse'
            row['new_execution']['compiled_arithmetic']['reduction_order'] = 'reverse'
        self.publish_proof()
        with self.assertRaisesRegex(ValueError, 'only for forward'):
            self.validate()

    def test_proof_must_explicitly_bind_both_implementations_and_kernels(self):
        for side in ('old_provenance', 'new_provenance'):
            for field in ('implementation_sha256', 'compiled_arithmetic'):
                with self.subTest(side=side, field=field):
                    original = self.proof[side][field]
                    self.proof[side][field] = {'unbound': sha(b'other')}
                    self.publish_proof()
                    with self.assertRaisesRegex(ValueError, 'provenance differs'):
                        self.validate()
                    self.proof[side][field] = original
        self.publish_proof()

    def test_proof_hash_change_and_postvalidation_mutation_fail(self):
        validated = self.validate()
        self.proof_path.write_bytes(self.proof_path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'proof SHA256'):
            self.validate()
        with self.assertRaisesRegex(ValueError, 'proof changed'):
            transition.load_checkpoint(self.archive(0, 0), self.new[0], validated)
        with self.assertRaisesRegex(ValueError, 'proof changed'):
            transition.candidate_execution(0, self.new[0], validated)

    def test_synthetic_receipts_require_explicit_test_only_opt_in(self):
        with self.assertRaisesRegex(ValueError, 'test-only'):
            transition.validate_transition(self.descriptor, self.new[0], self.directories[0])

    def test_missing_or_failed_evidence_and_measurement_thresholds_fail(self):
        cases = [(key, False) for key in ('state_bytes_equal', 'capture_bytes_equal',
                                          'output_bytes_equal', 'planted_fault_detected')]
        cases += [('peak_rss_bytes', 84_400_000_000), ('peak_rss_bytes', 0),
                  ('peak_rss_bytes', True), ('remaining_savings_seconds', 7199)]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                original = self.proof['evidence'][key]
                self.proof['evidence'][key] = value
                self.publish_proof()
                with self.assertRaises(ValueError):
                    self.validate()
                self.proof['evidence'][key] = original
        del self.proof['evidence']['output_bytes_equal']
        self.publish_proof()
        with self.assertRaisesRegex(ValueError, 'equality'):
            self.validate()

    def test_all_completed_manifests_and_correct_pass_are_required(self):
        del self.proof['passes'][1]['archives']['01']
        self.publish_proof()
        with self.assertRaisesRegex(ValueError, 'every completed old archive'):
            self.validate(1)

    def test_archive_manifest_hash_is_exact_bytes_not_semantic_json(self):
        path = self.archive(1, 1) / 'manifest.json'
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            self.validate(1)

    def test_corrupt_state_never_falls_back_to_another_archive(self):
        validated = self.validate(1)
        path = self.archive(1, 2)
        manifest = json.loads((path / 'manifest.json').read_bytes())
        payload = path / manifest['state']['file']
        data = payload.read_bytes()
        payload.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'extent/hash mismatch'):
            transition.load_checkpoint(path, self.new[1], validated)

    def test_missing_payload_or_old_manifest_is_corruption(self):
        validated = self.validate(1)
        path = self.archive(1, 2)
        manifest = json.loads((path / 'manifest.json').read_bytes())
        (path / manifest['state']['file']).unlink()
        with self.assertRaises(FileNotFoundError):
            transition.load_checkpoint(path, self.new[1], validated)
        (path / 'manifest.json').unlink()
        with self.assertRaisesRegex(ValueError, 'archive disappeared'):
            transition.load_checkpoint(path, self.new[1], validated)

    def test_missing_current_manifest_is_unpublished_not_old_state(self):
        validated = self.validate()
        path = self.archive(0, 1)
        path.mkdir()
        (path / 'state-0.safetensors').write_bytes(b'unpublished')
        self.assertIsNone(transition.load_checkpoint(path, self.new[0], validated))

    def test_checkpoint_loader_inode_and_loaded_tensor_checks_are_retained(self):
        validated = self.validate()
        from adr066_m2_oracle import resume
        original = resume.load_file

        def corrupt_loaded(*args, **kwargs):
            tensors = original(*args, **kwargs)
            tensors['residual'][0, 0] = 5
            return tensors

        with patch.object(resume, 'load_file', side_effect=corrupt_loaded):
            with self.assertRaisesRegex(ValueError, 'loaded checkpoint tensor mismatch'):
                transition.load_checkpoint(self.archive(0, 0), self.new[0], validated)

        def replace_manifest(*args, **kwargs):
            tensors = original(*args, **kwargs)
            path = self.archive(0, 0) / 'manifest.json'
            replacement = path.with_name('replacement')
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
            return tensors

        with patch.object(resume, 'load_file', side_effect=replace_manifest):
            with self.assertRaises(ValueError):
                transition.load_checkpoint(self.archive(0, 0), self.new[0], validated)

    def test_linked_proof_and_manifest_are_refused(self):
        proof = self.proof_path.with_name('proof-link')
        os.link(self.proof_path, proof)
        with self.assertRaisesRegex(ValueError, 'singly linked'):
            self.validate()
        proof.unlink()
        saved = self.proof_path.with_name('proof-original')
        self.proof_path.rename(saved)
        self.proof_path.symlink_to(saved)
        with self.assertRaises(OSError):
            self.validate()
        self.proof_path.unlink()
        saved.rename(self.proof_path)
        manifest = self.archive(0, 0) / 'manifest.json'
        duplicate = self.root / 'manifest-hardlink'
        os.link(manifest, duplicate)
        with self.assertRaisesRegex(ValueError, 'singly linked'):
            self.validate()

    def test_zero_completed_pass_and_optional_descriptor_have_no_hash_cycle(self):
        directory = self.root / 'empty-pass'
        directory.mkdir()
        row = deepcopy(self.proof['passes'][0])
        row.update(directory=str(directory), next_layer=0, archives={})
        self.proof['passes'].append(row)
        self.publish_proof()
        current = deepcopy(self.new[0])
        current['transition'] = deepcopy(self.descriptor)
        validated = transition.validate_transition(self.descriptor, current, directory, allow_test_proof=True)
        self.assertEqual(transition.candidate_execution(0, current, validated), current)
        with self.assertRaisesRegex(ValueError, 'unauthenticated'):
            transition.validate_transition(None, current, directory)
        with self.assertRaisesRegex(ValueError, 'not validated'):
            transition.load_checkpoint(directory / 'layers' / '00', current)
        with self.assertRaisesRegex(ValueError, 'not validated'):
            transition.candidate_execution(0, current)


if __name__ == '__main__':
    unittest.main()

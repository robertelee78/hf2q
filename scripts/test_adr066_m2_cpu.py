"""Completed O artifacts must not bypass frozen operands or archive integrity."""
from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from adr066_m2_cpu import _completed, main
from adr066_m2_oracle.ledger import VOCAB, ids_sha256
from adr066_m2_oracle.resume import StateCheckpoint
from adr066_oracle.graft_donor import tensor_sha


class CompletedOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='adr066-m2-cpu-')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.binding = dict(source={'revision': 'original-source'}, reader={'header': 'held-artifact'},
                            token_map='frozen-map', case={'name': 'task', 'workload': 'task-fixed-teacher',
                                                         'positions': [1, 2], 'ids': [3, 4]},
                            expert_cache_bytes=1024, environment={'threads': 1})
        self.implementation = {'prefix.py': 'source-hash'}
        self.kernel = {'library': 'kernel-hash', 'reduction_order': 'forward'}
        self.execution = dict(binding=dict(self.binding, projector=None), compiled_arithmetic=self.kernel,
                              implementation_sha256=self.implementation, model_args={'max_seq_len': 8192},
                              physical_max_seq_len=32768, query_byte_budget=4096, positions=[1, 2],
                              schedule='canonical-whole-prefix/serial-attention-slots-v1',
                              ids_i64_sha256=tensor_sha(torch.tensor([3, 4], dtype=torch.int64)),
                              initial_hidden_sha256=None, token_types_sha256=None)
        self.trace = []
        tensors = {'residual': torch.zeros((1, 2, 1, 4), dtype=torch.bfloat16)}
        for layer in range(40):
            archive = self.directory / '000' / 'layers' / f'{layer:02}'
            self.trace.append(dict(layer=layer, archive=str(archive)))
            StateCheckpoint(archive, binding=self.execution).save(layer + 1, tensors, {}, self.trace)
        raw = self.directory / '000' / 'rows.f32'
        values = np.arange(2 * VOCAB, dtype='<f4')
        values.tofile(raw)
        self.report = dict(schema='hf2q/adr066-m2-canonical-oracle-v1',
                           implementation_sha256=self.implementation, source=self.binding['source'],
                           reader=dict(self.binding['reader'], accesses=[]),
                           expert_cache_peak=1024, expert_cache_peak_scope='cohort',
                           cases=[dict(name='task', workload='task-fixed-teacher', positions=[1, 2],
                               model_args=self.execution['model_args'], expert_cache_budget=1024,
                               expert_cache_peak=None, expert_cache_peak_scope='cohort',
                               trace=dict(execution=self.execution, layers=self.trace,
                                   schedule=self.execution['schedule'], rows=2, file=str(raw),
                                   logits_f32_sha256=hashlib.sha256(values).hexdigest()))])
        self.publish()

    def publish(self):
        (self.directory / 'manifest.json').write_text(json.dumps(self.report))

    def completed(self, **overrides):
        options = dict(context=8192, physical_max_seq_len=32768,
                       query_byte_budget=4096, projector_binding=None)
        options.update(overrides)
        return _completed(self.directory, self.binding, self.implementation, self.kernel, **options)

    def test_completed_full_rows_reopen_without_reexecuting_model(self):
        self.assertEqual(self.completed(), self.report)

    def test_changed_source_artifact_map_cache_or_environment_refuses_reuse(self):
        changes = dict(source={'revision': 'other-source'}, reader={'header': 'other-artifact'},
                       token_map='other-map', expert_cache_bytes=2048, environment={'threads': 2},
                       case={'positions': [2], 'ids': [3, 4]})
        for key, value in changes.items():
            with self.subTest(key=key):
                saved = copy.deepcopy(self.binding)
                self.binding[key] = value
                with self.assertRaisesRegex(ValueError, 'differs'):
                    self.completed()
                self.binding = saved
        for options in ({'context': 32768}, {'query_byte_budget': 8192}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'differs'):
                self.completed(**options)

    def test_completed_forward_rows_cannot_be_reused_as_reverse_or_legacy_order(self):
        self.assertEqual(self.completed(), self.report)
        reverse = dict(self.kernel, reduction_order='reverse')
        with self.assertRaisesRegex(ValueError, 'differs'):
            _completed(self.directory, self.binding, self.implementation, reverse,
                       context=8192, physical_max_seq_len=32768,
                       query_byte_budget=4096, projector_binding=None)
        del self.kernel['reduction_order']
        self.publish()
        with self.assertRaisesRegex(ValueError, 'differs'):
            _completed(self.directory, self.binding, self.implementation, reverse,
                       context=8192, physical_max_seq_len=32768,
                       query_byte_budget=4096, projector_binding=None)

    def test_subset_resume_cannot_rebind_physical_capacity_to_its_logical_context(self):
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.completed(physical_max_seq_len=8192)
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.completed(physical_max_seq_len=65536)

    def test_legacy_output_without_physical_capacity_is_not_reused(self):
        del self.execution['physical_max_seq_len']
        self.publish()
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.completed()

    def test_earlier_layer_cannot_carry_a_different_physical_capacity(self):
        path = self.directory / '000/layers/02/manifest.json'
        publication = json.loads(path.read_text())
        publication['binding']['physical_max_seq_len'] = 8192
        path.write_text(json.dumps(publication))
        with self.assertRaisesRegex(ValueError, 'archive binding'):
            self.completed()

    def test_corrupt_completed_archive_is_not_hidden_by_intact_logit_file(self):
        archive = self.directory / '000/layers/39'
        manifest = json.loads((archive / 'manifest.json').read_text())
        state = archive / manifest['state']['file']
        with state.open('r+b') as stream:
            stream.seek(-1, 2)
            old = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([old[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.completed()

    def test_changed_full_vocabulary_rows_refuse_reuse(self):
        raw = Path(self.report['cases'][0]['trace']['file'])
        with raw.open('r+b') as stream:
            stream.write(b'\xff\xff\xff\xff')
        with self.assertRaisesRegex(ValueError, 'row bytes changed'):
            self.completed()

    def test_changed_projector_refuses_reuse(self):
        with self.assertRaisesRegex(ValueError, 'no completed projector'):
            self.completed(projector_binding={'header': 'new-projector'})
        self.execution['binding']['projector'] = {'reader': {'header': 'old-projector', 'accesses': []}}
        self.publish()
        with self.assertRaisesRegex(ValueError, 'publisher projector differs'):
            self.completed(projector_binding={'header': 'new-projector'})


class PlanCapacityTests(unittest.TestCase):
    def test_selected_task_uses_whole_active_ledger_capacity_without_executing_optional_cases(self):
        task = dict(id='task', kind='task-fixed-teacher', ids=[3, 4], context=8192,
                    token_count=2, scored_positions=[1, 2], input_ids_u32le_sha256=ids_sha256([3, 4]))
        context = dict(id='context', kind='context-end', ids=[5], context=32768,
                       token_count=1, scored_positions=[1], input_ids_u32le_sha256=ids_sha256([5]))
        document = dict(schema='hf2q/adr066-m2-frozen-input-ledger-v1', candidate_outputs_observed=False,
            passes=[task, context],
            cases=[dict(name='task-case', pass_id='task', kind=task['kind'], token_count=2,
                        input_ids_u32le_sha256=task['input_ids_u32le_sha256'], positions=[1, 2],
                        prompt_tokens=1, response_positions=2),
                   dict(name='context-case', pass_id='context', kind=context['kind'], token_count=1,
                        input_ids_u32le_sha256=context['input_ids_u32le_sha256'], positions=[1])],
            counts=dict(distinct_task_cases=1, task_response_positions=2, task_maximal_passes=1,
                        task_compute_tokens=2, context_cases=1, active_compute_tokens=3),
            optional_cases=[dict(name='optional-long', status='optional', context=131072)],
            not_run=[dict(name='unrun', status='not-run')])
        raw = json.dumps(document).encode()
        with tempfile.TemporaryDirectory(prefix='adr066-m2-plan-') as folder:
            path = Path(folder) / 'ledger.json'
            path.write_bytes(raw)
            output = io.StringIO()
            with patch.object(sys, 'argv', ['adr066_m2_cpu.py', str(path),
                              '--ledger-sha256', hashlib.sha256(raw).hexdigest(), '--pass-id', 'task']), \
                    redirect_stdout(output):
                main()
            self.assertEqual(path.read_bytes(), raw)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan['physical_max_seq_len'], 32768)
        self.assertEqual(plan['passes'], [dict(id='task', tokens=2, scored_rows=2, context=8192, image=False)])
        self.assertEqual(plan['scored_rows'], 2)
        self.assertEqual(plan['optional_cases'], [dict(name='optional-long', status='optional')])
        self.assertEqual(plan['not_run'], document['not_run'])


if __name__ == '__main__':
    unittest.main()

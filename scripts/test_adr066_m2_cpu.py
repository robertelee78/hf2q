"""Completed O artifacts must not bypass frozen operands or archive integrity."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from adr066_m2_cpu import _completed
from adr066_m2_oracle.ledger import VOCAB
from adr066_m2_oracle.resume import StateCheckpoint


class CompletedOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='adr066-m2-cpu-')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.binding = dict(source={'revision': 'original-source'}, reader={'header': 'held-artifact'},
                            token_map='frozen-map', case={'positions': [1, 2], 'ids': [3, 4]},
                            expert_cache_bytes=1024, environment={'threads': 1})
        self.implementation = {'prefix.py': 'source-hash'}
        self.kernel = {'library': 'kernel-hash'}
        self.execution = dict(binding=dict(self.binding, projector=None), compiled_arithmetic=self.kernel,
                              implementation_sha256=self.implementation, model_args={'max_seq_len': 8},
                              query_byte_budget=4096, positions=[1, 2])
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
                           implementation_sha256=self.implementation,
                           cases=[dict(trace=dict(execution=self.execution, layers=self.trace,
                               rows=2, file=str(raw),
                               logits_f32_sha256=hashlib.sha256(values).hexdigest()))])
        self.publish()

    def publish(self):
        (self.directory / 'manifest.json').write_text(json.dumps(self.report))

    def completed(self, **overrides):
        options = dict(context=8, query_byte_budget=4096, projector_binding=None)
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
        for options in ({'context': 16}, {'query_byte_budget': 8192}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'differs'):
                self.completed(**options)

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


if __name__ == '__main__':
    unittest.main()

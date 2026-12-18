"""Offline Flash-1214 bindings. No SDK, compiler, sandbox, client process or server required."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import deepseek41_approval as approval
import q5_calibration as q5
import q5_case
import qwen38_n1_process as child
import qwen38_n1_smoke as agent
from qwen38_n1_verdict import Invalid
import qwen_n4_live_smoke as n4


class ClientBindings(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.auth = self.root / 'test-checklist.json'
        self.proof = self.root / 'test-proof.json'
        self.template = self.root / 'test-template.json'
        self.cargo = self.root / 'test-toolchain/bin/cargo'
        self.cargo.parent.mkdir(parents=True)
        self.sandbox = self.root / 'test-sandbox'
        for path in (self.cargo, self.sandbox):
            path.write_text('unit-test bytes: ' + path.name)
            path.chmod(0o700)
        # Deliberately unusable outside this test: no such SDK or real executables.
        self.capability = dict(schema='hf2q.n1-sandbox-proof.v2', profile_revision=child.REVISION,
                               process_source_sha256=child.digest(child.__file__), cleanup=True, model_loaded=False,
                               cases=dict.fromkeys(child.PROOF_CASES, True), sdk_root='/Applications/UnitTest.sdk',
                               toolchain_root=str(self.cargo.parent.parent), cargo_sha256=child.digest(self.cargo),
                               sandbox_exec_sha256=child.digest(self.sandbox))
        self.proof.write_text(json.dumps(self.capability))
        keys = approval.family.preflight(n4.preflight(agent.PREFLIGHT), 'deepseek41')
        self.declared = dict(schema=approval.AUTH_SCHEMA, approved=True, approved_by='unit test only',
                             sandbox_proof_sha256=child.digest(self.proof), preflight=dict.fromkeys(keys, True))
        self.auth.write_text(json.dumps(self.declared))

    def bind(self, action='prepare'):
        resolve = approval.proof_root

        def test_root(proof, name):
            if name == 'sdk_root' and proof[name] == '/Applications/UnitTest.sdk':
                return Path(proof[name])
            return resolve(proof, name)

        with patch.object(approval, 'SANDBOX', self.sandbox), patch.object(approval, 'proof_root', test_root):
            return approval.run(action, self.auth, self.proof, self.template)

    def test_only_explicit_complete_authorization_can_publish(self):
        checks = self.declared['preflight']
        missing = checks.copy()
        del missing['external_memory_guard_running']
        for change in ({'approved': 1}, {'approved_by': ' '}, {'schema': 'deepseek4'}, {'unchecked': True},
                       {'preflight': missing}, {'preflight': dict(checks, extra=True)},
                       {'preflight': dict(checks, source_binary_bound=False)},
                       {'preflight': dict(checks, model_identity_bound=1)}):
            self.auth.write_text(json.dumps({**self.declared, **change}))
            with self.subTest(change=change), self.assertRaises(Invalid):
                self.bind()
        self.auth.write_text('{"approved":false,' + json.dumps(self.declared)[1:])
        with self.assertRaisesRegex(Invalid, 'duplicate JSON key'):
            self.bind()
        self.assertFalse(self.template.exists())

    def test_proof_digest_and_confinement_both_required(self):
        self.capability['cases']['runtime_network_denied'] = False
        self.proof.write_text(json.dumps(self.capability))
        with self.assertRaisesRegex(Invalid, 'proof hash mismatch'):
            self.bind()
        self.auth.write_text(json.dumps(dict(self.declared, sandbox_proof_sha256=child.digest(self.proof))))
        with self.assertRaisesRegex(Invalid, 'confinement unproven'):
            self.bind()
        self.assertFalse(self.template.exists())

    def test_check_revalidates_host_checklist_and_typed_template(self):
        env = self.bind()
        self.assertEqual(self.bind('check'), env)
        with self.assertRaises(FileExistsError):
            self.bind()
        original = self.template.read_bytes()
        for path in (self.cargo, self.sandbox, self.auth):
            before = path.read_bytes()
            path.write_bytes(before + b' ')
            with self.subTest(path=path), self.assertRaises(Invalid):
                self.bind('check')
            path.write_bytes(before)
        self.assertEqual(self.template.read_bytes(), original)
        packet = json.loads(original)
        packet['agent_template']['preflight']['source_binary_bound'] = 1
        self.template.write_text(json.dumps(packet))
        with self.assertRaisesRegex(Invalid, 'template drift'):
            self.bind('check')

    def test_standard_q5_substitutions_reach_real_child_approval(self):
        env = self.bind()
        # Use the standard Q5 fields, not a second implementation of the renderer.
        case = q5.load_json(approval.HERE / 'q5_cases/deepseek41.json')
        values = {**q5.builtins(self.root), 'SERVER_PID': os.getpid(), 'PORT': '18241',
                  'MODEL_ID': approval.family.DEEPSEEK41_MODEL,
                  **{k.removeprefix('HF2Q_Q5_'): v for k, v in env.items()}}
        spec = case['client']['approval']
        values.update(q5.render_approval({**spec, 'template': str(self.template)}, values, self.root))
        argv = q5_case.expand(case['client']['argv'], values)
        argv[argv.index('--sandbox-exec') + 1] = str(self.sandbox)
        with patch.object(sys, 'argv', argv[4:]), patch.object(n4.signal, 'signal'), patch.object(os, 'umask'), \
                patch.object(n4.subprocess, 'Popen', side_effect=AssertionError('no launches')) as launch:
            n4.main()
        self.assertEqual(launch.call_count, 1, (self.root / 'client/summary.json').read_text())
        child_argv = launch.call_args.args[0][5:]
        options = {k[2:].replace('-', '_'): v for k, v in zip(child_argv[::2], child_argv[1::2])}
        options.update(diagnostic_slots=int(options['diagnostic_slots']), server_pid=int(options['server_pid']),
                       instance=None, workload=None)
        packet, _, _ = agent.approval(argparse.Namespace(**options))
        self.assertEqual(packet['toolchain'], options['toolchain'])
        self.assertEqual(packet['preflight'], self.declared['preflight'])
        self.assertEqual(packet['family_controls']['checkpoint'], 'DeepSeek-V4.1-Flash-1214')

"""Isolated canonical selector consumer regressions; no models or host dispatch."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import peer_selection as selector
import q2_fake_service as fake
import q5_policy
from test_q5_calibration import GIB, NC_LATENCY, host, sample


SELECTOR = '''def rank(rows):
    return 1

def run():
    def configuration(name, phase):
        row = attempt(name, phase, 'warmup', 0)
        if row['outcome'] == 'Fail':
            row = attempt(name, phase, 'warmup', 1)
        return 1 if row['outcome'] == 'Pass' else None
    try:
        score = configuration('peer', 'screen')
        if score is not None:
            save(E / 'confirmed-reference.json', {'selected': 'peer'})
            return 0
        return 3
    except BaseException:
        raise
'''


class Fixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def put(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        selector.save(path, value)
        return path

    def patch(self, target, **kwargs):
        patcher = mock.patch(target, **kwargs)
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def outside_git(self):
        self.patch('peer_selection.q5.inside_git', return_value=False)


class SamplerReplay(Fixture):
    def capture(self, activation=True):
        policy = q5_policy.effective_policy(selector.POLICY)
        def full_sample(index, free=60):
            observation = host(free_cached=free * GIB)
            observation['vm'].update(file_backed_bytes=GIB, free_bytes=(free - 1) * GIB, speculative_bytes=0)
            return sample(index, observation)
        def compact(row):
            return {**row, 'host': selector.q5_runtime.compact(row['host'])}
        baseline_rows = [full_sample(i) for i in range(6)]
        baseline, reason = q5_policy.baseline_from(baseline_rows, policy)
        self.assertIsNone(reason)
        ready = 10_000_000_000 if activation else None
        # Both load samples started after readiness's clock was captured, but
        # activation was serialized only before the third feed (e.g. ready docs).
        rows = [dict(full_sample(22 + i, free),
                     monitor_ready_ns=None if i < 2 else ready)
                for i, free in enumerate((60, 40, 39, 38))]
        monitor = q5_policy.Monitor(baseline, policy, NC_LATENCY, 'control', 0)
        for row in rows:
            monitor.ready_ns = row['monitor_ready_ns']
            monitor.feed(row)
        rows = [compact(row) for row in rows]
        baseline_rows = [compact(row) for row in baseline_rows]
        samples = self.root / 'samples.jsonl'
        samples.write_text(''.join(json.dumps(row) + '\n' for row in rows[:-1]))
        receipt = {'preflight': {'baseline_samples': baseline_rows}, 'policy': policy,
                   'baseline': baseline, 'floor_inputs': {'latency_ns': NC_LATENCY,
                   'latency_source': 'control', 'seed_rate_bytes_per_s': 0},
                   'post_cleanup_observation': rows[-1],
                   'samples': {**monitor.summary(), 'file': str(samples)}}
        if activation:
            receipt['readiness'] = {'ready_ns': ready}
        return receipt, rows

    def test_activation_between_load_samples_replays_exact_feed_state(self):
        receipt, _ = self.capture()
        monitor = selector.replay_samples(receipt, self.root)
        self.assertEqual(monitor.max_load_drop, 20 * GIB)
        self.assertEqual(monitor.max_post_drop, GIB)
        self.assertIsNone(monitor.stop)

    def test_never_activated_outer_monitor_stays_none(self):
        receipt, _ = self.capture(False)
        self.assertIsNone(selector.replay_samples(receipt, self.root).ready_ns)
        receipt['server'] = {'launch_ns': 10_000_000_000}
        self.assertIsNone(selector.replay_samples(receipt, self.root).ready_ns)

    def test_missing_contradictory_or_reset_readiness_is_refused(self):
        receipt, rows = self.capture()
        for change in ('missing', 'different', 'reset'):
            changed = copy.deepcopy(rows)
            if change == 'missing':
                del changed[0]['monitor_ready_ns']
            elif change == 'different':
                changed[2]['monitor_ready_ns'] += 1
            else:
                changed[-1]['monitor_ready_ns'] = None
            Path(receipt['samples']['file']).write_text(
                ''.join(json.dumps(row) + '\n' for row in changed[:-1]))
            receipt['post_cleanup_observation'] = changed[-1]
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'monitor'):
                selector.replay_samples(receipt, self.root)


class FrozenInputs(Fixture):
    def preparation(self):
        runtime = self.root / 'runtime/original-selector'
        runtime.mkdir(parents=True)
        (self.root / 'hostq.sh').write_text('isolated unused host queue fixture')
        toolchain = self.root / 'stable-test'
        (toolchain / 'bin').mkdir(parents=True)
        cargo = toolchain / 'bin/cargo'
        cargo.write_text('approved fixture compiler')
        proof = self.put('proof.json', {'cargo_sha256': selector.digest(cargo),
                                     'toolchain_root': str(toolchain)})
        approval = self.put('approval.json', {'engine_kind': 'peer', 'agent_template': {
            'engine_kind': 'peer', 'sandbox_proof_sha256': selector.digest(proof)}})
        template = self.root / 'chat.jinja'
        template.write_text('original template')
        binary = self.root / 'peer-binary'
        binary.write_text('original peer')
        values = {'MODEL': 'target', 'MODEL_SHA256': 'f' * 64, 'MODEL_ID': 'target-id',
                  'CARGO': str(cargo), 'TOOLCHAIN': toolchain.name, 'SANDBOX_PROOF': str(proof),
                  'SANDBOX_PROOF_SHA256': selector.digest(proof), 'CHAT_TEMPLATE': str(template),
                  'CLIENT_APPROVAL_TEMPLATE': str(approval), 'PEER_BIN': str(binary)}
        case = {'family': 'qwen38', 'variables': values, 'client': {
                'argv': ['--engine-kind', 'peer'], 'approval': {'set': {}}},
                'serve': {}, 'workload': {}, 'readiness': {}, 'artifact': {}}
        case_path = self.put('original/case.json', case)
        inputs = {str(path): selector.digest(path) for path in (cargo, proof, approval, template, binary)}
        binding = {'case': str(case_path), 'sha256': selector.digest(case_path), 'inputs': inputs,
                   'trained': False}
        identity = self.put('identity.json', {key: {} for key in (
            'libraries_and_binary_sha256', 'external_dylibs_sha256', 'source_sha256')})
        source = self.root / 'original/selection.py'
        source.write_text(SELECTOR)
        names = ['peer'] + [f'arm-{i}' for i in range(27)]
        original = {'screen_order': names, 'incumbent': 'incumbent',
                    'positions': ['warmup', 'p1', 'p2', 'p3'],
                    'bindings': {name: binding for name in names + ['incumbent']},
                    'blockers': [], 'unresolved_mandatory_arms': [], 'strict_seconds': 360,
                    'outer_seconds': 450, 'outside_lease_spacing_seconds': 65,
                    'comparison_failure_policy': {'version': 1, 'reruns_per_position': 2,
                    'rerun_failure_kinds': ['task'], 'arms': ['peer']},
                    'peer_identity': selector.reference(identity), 'peer_binary': selector.reference(binary)}
        source_plan = self.put('original/plan.json', original)
        self.put('original/prepared.json', {'plan_sha256': selector.digest(source_plan)})
        self.put('original/recipe.json', {'upstream_executor': selector.reference(source)})
        parent = self.put('parent.json', {'family_overrides': {'qwen38': values}})
        self.outside_git()
        self.patch('peer_selection.registered_runtime', return_value=runtime)
        self.patch('peer_selection.canonical_sources', return_value={})
        self.patch('peer_selection.q5_case.validate')
        effective = {'complete': True, 'binary': str(binary), 'serve': {'argv': [str(binary), str(template)]},
                     'client': {'argv': [str(cargo), str(proof)], 'approval': {'template': str(approval)}}}
        self.patch('peer_selection.q5_case.build_plan', return_value=effective)
        return SimpleNamespace(source_plan=source_plan, source_selector=source, parent_inputs=parent,
                               previous_runtime=runtime, output=self.root / 'prepared', family='qwen38'), template, inputs

    def test_mutated_frozen_template_is_not_rebased_as_current_input(self):
        args, template, _ = self.preparation()
        template.write_text('mutated template with otherwise identical case')
        with self.assertRaisesRegex(ValueError, 'original immutable input changed'):
            selector.prepare(args)
        self.assertFalse((args.output / 'plan.json').exists())

    def test_sanctioned_toolchain_proof_keeps_original_immutable_hashes(self):
        args, _, original_inputs = self.preparation()
        parent = selector.load(args.parent_inputs)
        values = parent['family_overrides']['qwen38']
        Path(values['CARGO']).write_text('new approved fixture compiler')
        proof = selector.load(values['SANDBOX_PROOF'])
        proof['cargo_sha256'] = selector.digest(values['CARGO'])
        Path(values['SANDBOX_PROOF']).write_text(json.dumps(proof))
        values['SANDBOX_PROOF_SHA256'] = selector.digest(values['SANDBOX_PROOF'])
        args.parent_inputs.write_text(json.dumps(parent))
        selector.prepare(args)
        prepared = selector.load(args.output / 'plan.json')
        binding = prepared['registration']['bindings']['peer']
        self.assertEqual(binding['inputs'], original_inputs)
        self.assertEqual(prepared['file_sha256'][values['CARGO']], proof['cargo_sha256'])
        case = selector.load(binding['case'])
        rendered = case['client']['approval']['set']['agent_template']
        self.assertEqual(rendered['sandbox_proof_sha256'], values['SANDBOX_PROOF_SHA256'])
        self.assertEqual(rendered['cargo_sha256'], proof['cargo_sha256'])
        approval = values['CLIENT_APPROVAL_TEMPLATE']
        self.assertEqual(selector.digest(approval), original_inputs[approval])


class ClaimedSelection(Fixture):
    def campaign(self):
        runtime = self.root / 'original-runtime'
        runtime.mkdir()
        source = self.root / 'selection.py'
        source.write_text(SELECTOR)
        control = self.put('control.json', {'supervisor_sources': {}, 'supervisor_source_bindings': {}})
        prior = self.put('prior.json', {})
        plan = {'previous_runtime': str(runtime), 'original': {'source_selector': selector.reference(source)},
                'registration': {'bindings': {'peer': {}}}, 'family': 'qwen38',
                'supervisor_sources': {}, 'supervisor_source_bindings': {}}
        plan_path = self.put('prepared/plan.json', plan)
        output = self.root / 'executed'
        output.mkdir()
        (output / 'launched').mkdir()
        claim = selector.launch_claim(plan, plan_path, output, selector.reference(prior), selector.reference(control))
        rows = []
        for index, outcome in enumerate(('Fail', 'Pass')):
            unit = f'screen-peer-warmup-a{index}'
            root = output / unit
            root.mkdir()
            record = {'name': unit, 'case_name': 'peer', 'phase': 'screen', 'position': 'warmup',
                      'repeat': index, 'case': 'bound-case', 'case_sha256': 'bound-hash',
                      'output': str(root / 'q5'), 'argv': ['canonical', str(root / 'q5')],
                      'outcome': 'Launched', 'launch_claim': claim, 'launch_index': index,
                      'previous_completion': selector.reference(prior)}
            ledger = output / 'launched' / f'{index:06d}-{unit}.json'
            selector.save(ledger, record)
            record['attempt_ledger'] = selector.reference(ledger)
            selector.save(root / 'execution.json', {'plan': selector.reference(plan_path), 'record': record,
                                                  'negative_control': selector.reference(control)})
            record = {**record, 'outcome': outcome, 'runner_ownership': selector.reference(prior),
                      'launch_ns': (70 + 80 * index) * 1_000_000_000,
                      'cleanup_empty_ns': (80 + 80 * index) * 1_000_000_000}
            rows.append(record)
        return plan, plan_path, rows, control, prior

    def test_second_prepared_namespace_cannot_claim_original_spend(self):
        plan, _, _, control, prior = self.campaign()
        successor = self.put('another-prepare/plan.json', plan)
        self.outside_git()
        self.patch('peer_selection.frozen', return_value=plan)
        args = SimpleNamespace(plan=successor, output=self.root / 'second-execution',
                               last_completion=prior, last_completion_sha256=selector.digest(prior),
                               negative_control_receipt=control)
        dispatch = self.patch('peer_selection.subprocess.run')
        with self.assertRaisesRegex(ValueError, 'original selector already claimed'):
            selector.operate(args)
        dispatch.assert_not_called()

    def test_erased_failed_retry_cannot_be_submitted_as_full_selection(self):
        plan, path, rows, _, _ = self.campaign()
        attempts = self.put('omitted.json', rows[1:])
        self.outside_git()
        self.patch('peer_selection.frozen', return_value=plan)
        args = SimpleNamespace(plan=path, output=self.root / 'reduction', attempts=attempts, configuration=None)
        with self.assertRaisesRegex(ValueError, 'complete durable launched attempt sequence'):
            selector.operate(args, replay=True)
        self.assertFalse((args.output / 'confirmed-reference.json').exists())

    def test_captured_retry_cannot_be_relabelled_as_first_attempt(self):
        plan, _, rows, _, _ = self.campaign()
        row = {**rows[1], 'repeat': 0}
        with self.assertRaisesRegex(ValueError, 'captured unit/output'):
            selector.settle(plan, row)
        row = {**rows[1], 'argv': ['invented-argv']}
        with self.assertRaisesRegex(ValueError, 'durable launched metadata'):
            selector.settle(plan, row)

    def test_complete_reduction_reads_claim_without_executing_or_resetting_spend(self):
        plan, path, rows, _, _ = self.campaign()
        claim_path = Path(plan['previous_runtime']) / 'RUN-CLAIM'
        original_claim = claim_path.read_bytes()
        attempts = self.put('complete.json', rows)
        self.outside_git()
        self.patch('peer_selection.frozen', return_value=plan)
        self.patch('peer_selection.completion_empty', return_value=0)
        def settled(plan, row):
            selector.claimed_launch(plan, row)
            return row
        self.patch('peer_selection.settle', side_effect=settled)
        dispatch = self.patch('peer_selection.subprocess.run')
        args = SimpleNamespace(plan=path, output=self.root / 'reduction', attempts=attempts, configuration=None)
        self.assertEqual(selector.operate(args, replay=True), 0)
        self.assertTrue((args.output / 'confirmed-reference.json').is_file())
        self.assertEqual(claim_path.read_bytes(), original_claim)
        dispatch.assert_not_called()


class PostThermal(Fixture):
    def test_execution_reuses_owned_final_observation_without_starting_another_helper(self):
        hostq = self.root / 'hostq.sh'
        hostq.write_text('unused')
        (self.root / 'HOST-LOCK').write_text('owned-attempt')
        root = self.root / 'run'
        root.mkdir()
        binding = {'case': 'bound-case', 'sha256': 'bound-hash'}
        plan = {'hostq': {'path': str(hostq)}, 'power_helper': {'path': 'bound-helper'},
                'registration': {'bindings': {'peer': binding}}}
        plan_path = self.put('plan.json', plan)
        control = self.put('control.json', {})
        record = {'case_name': 'peer', 'case': binding['case'], 'case_sha256': binding['sha256'],
                  'output': str(root / 'q5')}
        record['argv'] = selector.quality_campaign.q5_argv(
            binding['case'], root / 'q5', str(control)) + ['--deadline-seconds', '360']
        packet = self.put('attempt.json', {'plan': selector.reference(plan_path), 'record': record,
            'lease_name': 'owned-attempt', 'negative_control': selector.reference(control)})
        self.patch('peer_selection.frozen', return_value=plan)
        self.patch('peer_selection.claimed_launch')
        self.patch('peer_selection.q5.q5_host.thermal_state',
                   side_effect=AssertionError('unowned final observer must not start'))
        def finished(argv, env, stdout, stderr, **kwargs):
            selector.save(root / 'stdout.ownership.json', {
                'cleanup': {'proven': True}, 'power': {'after': {'thermal': 1}}})
            (root / 'q5').mkdir()
            selector.save(root / 'q5' / 'receipt.json', {'cleanup_proven': True})
            return 0
        self.patch('peer_selection.quality_campaign.subprocess_runner', side_effect=finished)
        with mock.patch.dict(selector.os.environ, {}, clear=True):
            self.assertEqual(selector.execute(SimpleNamespace(attempt=packet)), 0)
        result = selector.load(root / 'execution-result.json')
        self.assertEqual(result['post_thermal'], 1)
        self.assertFalse(result['retain_lease'])


class QualityEvidence(Fixture):
    def evidence(self):
        output = self.root / 'q5'
        output.mkdir()
        summary = fake.honest_run(output / 'client', 100.0, 'peer')
        case = self.put('case.json', {})
        control = self.put('control.json', {'supervisor_sources': {}, 'supervisor_source_bindings': {}})
        helper = {'path': 'bound-power-helper', 'sha256': 'bound-power-hash'}
        strict = {'negative_control': selector.reference(control), 'floor_inputs': {'latency_ns': NC_LATENCY},
                  'policy': selector.POLICY, 'deadline': {'seconds': 360, 'started_ns': 1, 'exceeded': False},
                  'sampler_alive': False, 'sampler_error': None}
        power = {'helper': helper, 'errors': [], 'before': {'mode': 'ac:0', 'thermal': 0},
                 'after': {'mode': 'ac:0', 'thermal': 0}}
        outer = self.put('ownership.json', {'runner_sha256': selector.digest(selector.quality_campaign.__file__),
            'deadline': {'seconds': 450, 'started_ns': 0, 'exceeded': False}, 'strict': strict,
            'power': power, 'launch': {'registered_ns': 2}, 'cleanup': {'empty_ns': 3}})
        binding = {'case': str(case), 'sha256': selector.digest(case), 'trained': False}
        record = {'case_name': 'peer', 'case': str(case), 'case_sha256': selector.digest(case),
                  'runner_ownership': selector.reference(outer), 'output': str(output), 'post_thermal': 0}
        record['argv'] = selector.quality_campaign.q5_argv(case, output, str(control)) + ['--deadline-seconds', '360']
        receipt = {'deadline': {'seconds': 360, 'origin': 'main entry, never reset', 'exceeded': False},
                   'policy': selector.POLICY, 'cleanup_proven': True, 'cleanup': {'proven': True, 'empty_ns': 3},
                   'sampler_alive': False, 'sampler_error': None, 'listener_after_cleanup': {'clear': True},
                   'verdict': {'verdict': 'CalibrationPass'}, 'client': {'exit_code': 0}}
        selector.save(output / 'receipt.json', receipt)
        plan = {'registration': {'bindings': {'peer': binding}}, 'supervisor_sources': {},
                'supervisor_source_bindings': {}, 'power_helper': helper}
        self.patch('peer_selection.claimed_launch')
        self.patch('peer_selection.quality_launch.validate_runner')
        self.patch('peer_selection.q5.q5_admission.negative_control_latency', return_value=NC_LATENCY)
        monitor = SimpleNamespace(stop=None, max_blind_run=0, sample_error_count=0)
        self.patch('peer_selection.replay_samples', return_value=monitor)
        return plan, record, receipt, summary, output

    def replace_receipt(self, output, receipt):
        (output / 'receipt.json').write_text(json.dumps(receipt))

    def test_claimed_success_requires_both_native_launches(self):
        plan, record, receipt, _, output = self.evidence()
        for fields in ({}, {'server': {'native_launch': {'captured': True}}},
                       {'client_native_launch': {'captured': True}}):
            self.replace_receipt(output, {**receipt, **fields})
            with self.subTest(fields=fields), self.assertRaisesRegex(
                    ValueError, 'actual server/client Native9 launches'):
                selector.settle(plan, record)

    def test_forged_makespan_does_not_bypass_raw_audit(self):
        plan, record, receipt, summary, output = self.evidence()
        receipt.update(client_native_launch={'captured': True}, server={'native_launch': {'captured': True}})
        self.replace_receipt(output, receipt)
        # Launch authentication is isolated here; the actual raw agent audit and
        # makespan arithmetic remain real, using the existing archived-wire fixture.
        self.patch('peer_selection.quality_launch.validate')
        self.patch('peer_selection.family_peer.validate_speculation_proof',
                   return_value=summary.get('peer_speculation_proof'))
        selector.save(output / 'client-approval.json', {})
        self.assertEqual(selector.settle(plan, record)['outcome'], 'Pass')
        summary['own_output_four_task_makespan_seconds'] = 0.001
        (output / 'client/summary.json').write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'makespan seconds disagree'):
            selector.settle(plan, record)

    def test_replay_cannot_replace_the_owned_final_thermal_observation(self):
        plan, record, receipt, _, output = self.evidence()
        receipt.pop('client')
        receipt.update(stop={'reason': 'readiness_timeout'}, verdict={'verdict': 'Stopped'})
        self.replace_receipt(output, receipt)
        (output / 'client/summary.json').unlink()
        record['post_thermal'] = 1
        with self.assertRaisesRegex(ValueError, 'differs from owned final observation'):
            selector.settle(plan, record)

    def test_preclient_load_failure_remains_not_started(self):
        plan, record, receipt, _, output = self.evidence()
        receipt.pop('client')
        receipt.update(stop={'reason': 'readiness_timeout'}, verdict={'verdict': 'Stopped'})
        self.replace_receipt(output, receipt)
        (output / 'client/summary.json').unlink()
        row = selector.settle(plan, record)
        self.assertEqual((row['outcome'], row['failure_kind']), ('NotStarted', 'load_failure'))


if __name__ == '__main__':
    unittest.main()

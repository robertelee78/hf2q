"""ADR-069/070 B4: read real, family-scoped cache-gate outputs, never run archive code."""
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

import verify_qwen38_production_default as production
from verify_qwen38_production_default import canonical, equal, loads, require, sha


# Cache-lifecycle names are not model names. In particular this MoE is NOT the
# Q4 checkpoint on which the external-draft profile was qualified.
FAMILIES = {
    'qwen': ('QWEN36', 'qwen35moe', 'process-a', 'qwen36-35b-a3b-dflash2-51ef7b69'),
    'qwen38': ('QWEN38', 'qwen35', 'structured-outputs', 'qwen38-27b-dflash2-50307d4c'),
    'gemma': ('GEMMA4', 'gemma4', 'process-a', 'none'),
    'deepseek': ('DEEPSEEK4', 'deepseek4', 'process-wave-1', 'none'),
}
# Original four-agent receipts, including the exact warm continuation anchor.
WAVES = {
    'qwen': ('cumulative/np4-wave', 'qwen36', 7012, 7007, 2762),
    'gemma': ('wave', 'gemma4', 7115, 7108, 2969),
    'deepseek': ('full-context-', 'deepseek4', 6684, 6676, 2798),
}


def fields(row, *names):
    return {name: row[name] for name in names}


def policy(raw, family, path):
    """Read the observed load decision AND request work, not a model-name policy fixture."""
    lines = raw.decode().splitlines()
    logs = [line for line in lines if 'DFlash2 policy resolved ' in line]
    require(len(logs) == 1, 'missing/ambiguous DFlash2 selection')
    line = logs[0]
    selected = family == 'qwen38'
    expected = dict(policy='"auto"', selected=str(selected).lower(),
                    descriptor='"' + FAMILIES[family][3] + '"', profile='"full"' if selected else '"none"')
    for key, value in expected.items():
        require(re.findall(rf' {key}=(\S+)', line) == [value], f'{family} policy {key}')
    require(f' model={path} ' in line, 'selected another model')
    # Sorted switch=value(origin) multiset, including every withheld kernel.
    expected_switches = ('2101b017024c78155ed649b29d054b9152f6e686de661d8afea08f963cac3fca' if selected else
                         '4c0c0654acc984bc98dc95907287be00e64036b244988f89d04edd5a714fad3e')
    switches = line.split(' switches=')
    source = 'cache' if selected else 'none'
    require(len(switches) == 2 and sha(' '.join(sorted(switches[1].split())).encode()) == expected_switches and
            ' withheld=none ' in line and f' drafter_source="{source}" ' in line, 'DFlash2 switch or drafter leakage')
    if family == 'qwen':
        require('batched MoE verification route is not admitted' in line and 'Q5_K' in line,
                'missing Q5 MoE exclusion')
    work = [entry for entry in lines if 'Qwen35 request decoder work ' in entry]
    require(bool(work) == family.startswith('qwen'), 'cross-family or missing Qwen decoder')
    cached = []
    for entry in work:
        def one(key):
            values = re.findall(rf' {key}=(\S+)', entry)
            require(len(values) == 1, 'missing/duplicate request field ' + key)
            return values[0]
        cached_tokens = int(one('cached_tokens'))
        rounds = int(one('dflash2_rounds'))
        accepted = int(one('dflash2_accepted_tokens'))
        require(one('dflash2_provisioned') == str(selected).lower(), 'wrong request provisioning')
        if not selected:
            require(not rounds and not accepted and one('dflash2_engaged') == 'false', 'draft leaked')
        if cached_tokens > 0 and int(one('completion_tokens')) > 1:
            if selected:
                require(one('dflash2_engaged') == 'true' and rounds > 0 and accepted > 0 and
                        all(int(one(key + '_rounds')) == 0 for key in ('target', 'mtp', 'history')),
                        'cached turn lost DFlash2')
            cached.append([cached_tokens, rounds, accepted])
    require(bool(cached) == family.startswith('qwen'), 'wrong family or missing cached work')
    return dict(selected=selected, descriptor=FAMILIES[family][3], profile=expected['profile'].strip('"'),
                cached_requests=len(cached), cached_draft_rounds=sum(r[1] for r in cached),
                cached_draft_accepted=sum(r[2] for r in cached), log_sha256=sha(raw))


def wave(row, family):
    _, name, tokens, anchor, suffix = WAVES[family]
    require(row['family'] == name and row['status'] == 'pass' and row['concurrent_agents'] == 4 and
            row['require_cold_first'] == 1 and row['fixture_id'] ==
            ('full-context-agentic-v2' if family == 'deepseek' else 'full-context-agentic-v1') and
            row['prompt_tokens'] == tokens and row['minimum_cached_tokens'] == anchor and
            [agent['agent'] for agent in row['agents']] == [1, 2, 3, 4], 'wrong agentic wave')
    for agent in row['agents']:
        require(agent['status'] == 'pass' and all(agent[key] is True for key in (
            'tool_semantics_pass', 'cached_replay_equal', 'automatic_tool_call_pass', 'sse_tool_call_pass',
            'tool_result_continuation_pass', 'source_tool_syntax_pass')), 'tool or SSE regression')
        require(agent['cold_cached_tokens'] == 0 and agent['prompt_tokens'] == tokens and
                agent['continuation_uncached_tokens'] == suffix and all(agent[key] == anchor for key in (
                    'cached_tokens', 'auto_cached_tokens', 'stream_cached_tokens', 'continuation_cached_tokens')),
                'altered retained-prefix identity')
    for metric, key in [('cold_ttft', 'cold_ttft_ms'), ('cached_ttft', 'cached_ttft_ms'),
                        ('tool_result', 'tool_result_response_ms')]:
        values = [a[key] for a in row['agents']]
        require(all(production.number(v) for v in values) and max(values) == row['maximum_' + metric + '_ms'],
                'wrong wave timing: ' + key)
    require(production.number(row['cohort_cold_wall_ms']), 'invalid cohort timing')
    # Bind the actual per-lane requests (including token/render hashes where
    # available), tool result, paths, controls and all semantic checks, not timings.
    stable = [{k: v for k, v in agent.items() if not k.endswith('_ms')} for agent in row['agents']]
    return dict(consumer_sha256=sha(canonical({'agents': stable})), **fields(row, 'fixture_id',
                'prompt_tokens', 'minimum_cached_tokens', 'maximum_cold_ttft_ms', 'maximum_cached_ttft_ms',
                'maximum_tool_result_ms', 'cohort_cold_wall_ms'))


def lifecycle(row):
    require(row['status'] == 'pass' and row['active_stream_cancelled_without_done'] is True and
            row['unrelated_conversation_cached_tokens'] == 0 and row['unrelated_conversation_content'] == 'ISOLATION_OK'
            and min(row['queued_exact_retry_cached_tokens'], row['seed_cached_tokens']) > 0,
            'cancellation, retry or cross-conversation isolation')
    return fields(row, 'base_prompt_tokens', 'seed_cached_tokens', 'queued_exact_retry_cached_tokens',
                  'unrelated_conversation_cached_tokens', 'active_stream_cancelled_without_done')


def lifecycle_wire(read, row):
    """Check retry identity, cache hits and isolation against wire bytes, not just the verdict."""
    def request(name):
        body = loads(read('lifecycle/' + name + '.request.json'))
        require(body['model'] == row['model'], 'wrong request model')
        return body

    def response(name, cached):
        body = loads(read('lifecycle/' + name + '.response.json'))
        usage = body['usage']
        require(body['model'] == row['model'] and usage['prompt_tokens_details']['cached_tokens'] == cached,
                'incorrect cached tokens: ' + name)
        choice, = body['choices']
        return choice['message'], usage['prompt_tokens']

    base, tokens = response('base', 0)
    call, = base['tool_calls']
    require(tokens == row['base_prompt_tokens'] and call['function']['name'] == 'lifecycle_probe' and
            loads(call['function']['arguments']) == {'nonce': row['run_id']}, 'wrong base tool')
    active, retry = request('active'), request('sibling')
    require(active['stream'] is True and not retry.get('stream') and
            equal(active['messages'], retry['messages']) and equal(active.get('tools'), retry.get('tools')),
            'not the same cancelled turn')
    stream = read('lifecycle/active.stream.sse')
    require(b'data: ' in stream and b'[DONE]' not in stream and b'"error"' not in stream,
            'wrong cancelled wire terminal')
    for name, key, prefix in [('seed', 'seed_cached_tokens', 'CACHE_SEED_READY'),
                              ('sibling', 'queued_exact_retry_cached_tokens', 'ACTIVE_STREAM_STARTED'),
                              ('isolation', 'unrelated_conversation_cached_tokens', 'ISOLATION_OK')]:
        message, _ = response(name, row[key])
        require(message['content'].splitlines()[0] == prefix, 'wrong lifecycle reply: ' + name)


def cancellation(read, family, identity):
    if family == 'deepseek':
        row = loads(read('cached-suffix/summary.json'))
        require(row['server']['binary_sha256'] == identity['binary_sha256'], 'suffix server identity')
        overlap = row['overlap']
        require(row['status'] == 'pass' and row['ready_after'] is True and row['fatal_log_signatures'] == 0
                and overlap['cached_prefill_transactions'] >= 3 and overlap['peer_terminal_done_exactly_once'] is True
                and overlap['peer_decode_progress_events_between_transactions'] > 0, 'suffix overlap')
        restored = []
        for name in ('cancellation', 'cancellation_after_candidate_anchor', 'cancellation_during_decode'):
            trial = row[name]
            require(trial['counter_after'] == trial['counter_before'] + 1 and trial['emitted_done'] is False
                    and trial['post_cancel_cached_tokens'] == trial['expected_anchor_tokens'] > 0, name)
            restored.append(trial['post_cancel_cached_tokens'])
        return {'restored_anchors': restored, 'cached_tokens': overlap['cached_tokens']}
    row = loads(read('overlap/summary.json' if family == 'gemma' else 'cancellation/cancellation-summary.json'))
    require(row['status'] == 'pass' and row['ready_http'] == 200 and row['cancellation_delta'] == 1 and
            row['chunks_after_cancel'] == row['chunks_after_stability'] and row['power_event_delta'] == 0 and
            all(row[key] == identity[key] for key in ('binary_sha256', 'model_sha256')), 'cancel/identity')
    if family == 'gemma':
        require(row['short_semantic_during_long_prefill'] is True and row['rollback_restores'] > 0
                and row['transaction_cap_tokens'] == 4096, 'Gemma progress/rollback')
        return fields(row, 'primary_context_sha256', 'cancellation_context_sha256', 'transaction_cap_tokens')
    require(row['same_slot_reuse'] is True and row['cancelled_success_terminal'] is False, 'slot not recovered')
    return fields(row, 'same_slot_reuse', 'long_fixture_sha256', 'short_fixture_sha256', 'template_sha256')


NATIVE = {'deepseek': ('cooperative-prefill', 'decode-cohort'), 'gemma': ('parity',), 'qwen': ('overlap',)}


def native_control(read, family, cell, subject, model, frozen):
    """Recompute the observed numerical discriminator, without importing a historical pin."""
    def local(path):
        return read(family + '/' + path)

    require(cell in NATIVE.get(family, ()), 'unknown native control')
    if family == 'gemma':
        row = loads(local('parity/summary.json'))
        require(row['status'] == 'pass' and row['profile'] == 'release' and
                equal(fields(row, *frozen), frozen) and row['n8_cross_slot_admit'] is True and
                row['n8_max_tokens'] == 24 and row['n8_seed_budget_max_tokens'] == 1 and
                row['n8_rounds'] == row['n8_seed_budget_rounds'] == 25 and
                row['n8_tiny_prefill_rounds'] == 64 and row['n8_tiny_resume_rounds'] == 16, 'Gemma parity')
        for name in ('n4', 'n8', 'n8-seed-budget', 'n8-tiny-hybrid', 'n8-tiny-full-tq', 'boundary-tail', 'long-resume'):
            log = local('parity/' + name + '.log')
            require(sha(log) == row[name.replace('-', '_') + '_log_sha256'] and
                    log.count(b'test result: ok. 1 passed; 0 failed; 0 ignored;') == 1, 'Gemma test: ' + name)
        return fields(row, *frozen)
    if family == 'qwen':
        row = loads(local('cumulative/overlap/long-watchdog-summary.json'))
        require(row['status'] == 'pass' and row['model_sha256'] == model['sha256'] and
                row['binary_sha256'] == subject['binary_sha256'] and row['max_slots'] == 4 and
                row['chunks'] == 44 and row['ready_http'] == 200 and equal(fields(row, *frozen), frozen),
                'Qwen overlap')
        for name in ('long', 'short', 'continuation', 'post'):
            wire = local('cumulative/overlap/' + name + '-response.sse')
            require(sha(wire) == row[name + '_sse_sha256'] and wire.count(b'data: [DONE]') == 1,
                    'Qwen overlap wire: ' + name)
        return fields(row, *frozen, 'long_fixture_sha256', 'short_fixture_sha256', 'template_sha256')
    row = loads(local(cell + '/summary.json'))
    require(row['source_sha'] == subject['source_sha'] and row['model_sha256'] == model['sha256'] and
            row['mlx_native_version'] == subject['native']['version'] and row['status'] == 'pass' and
            row['artifact_bytes'] == model['bytes'] and row['layers'] == 43 and
            row['thermal_status'] == 'fair_or_better' and
            row['telemetry_gaps'] == row['settle_telemetry_gaps'] == row['over_limit_measurement_samples'] == 0,
            '0731 identity or supervision')
    for name, key in [('raw.json', 'raw'), ('test.log', 'test_log'), ('thermal.log', 'measurement_log'),
                      ('settle.log', 'settle_log')]:
        raw = local(cell + '/' + name)
        require(sha(raw) == row[key + '_sha256'], '0731 raw receipt: ' + name)
        if name == 'raw.json':
            original = loads(raw)
            schemas = (3, 6) if cell == 'decode-cohort' else (1, 2)
            require((original.pop('schema_version'), row['schema_version']) == schemas and
                    equal(original, fields(row, *original)), '0731 summary disagrees with producer')
    bench = row['benchmark']
    count = frozen[cell]['pairs']
    require(bench['pairs'] == count and bench['order'] == 'alternating', '0731 pair plan')
    if cell == 'decode-cohort':
        require(row['lanes'] == 4 and row['parity']['exact_state_logits_cache_recurrent'] is True and
                row['parity']['physical_to_logical'] == [2, 0, 3, 1] and bench['position'] == 6676 and
                bench['anchor_exact_state_logits_cache_recurrent'] is True and bench['topology_pass'] is True and
                bench['conditioned']['performance_pass'] is True, '0731 decode parity/topology')
    else:
        require([(p['sequences'], p['rows_per_lane']) for p in row['parity_shapes']] == [(2, 1024), (3, 640), (4, 512)]
                and all(p['exact_state_logits_decode'] is True for p in row['parity_shapes']) and
                bench['cohort_median_ms'] < bench['serial_median_ms'], '0731 cooperative parity/performance')
    for arm in ('serial', 'cohort'):
        times = bench[arm + '_ms']
        require(len(times) == count and all(production.number(t) for t in times) and
                median(times) == bench[arm + '_median_ms'], '0731 pair measurements')
    return fields(bench, *frozen[cell])


def structured(read, family, identity, target):
    base = 'r2c-structured/'
    raw = read(base + 'summary.json')
    row = loads(raw)
    require(row['family'] == family and equal(identity, row['identity']) and row['status'] == 'pass'
            and row['harness']['model'] == target, 'structured output/model identity')
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        (root / 'artifacts').mkdir()
        (root / 'summary.json').write_bytes(raw)
        (root / 'summary.json.sha256').write_bytes(read(base + 'summary.json.sha256'))
        require(len(row['artifacts']) == 30, 'incomplete r2c')
        for entry in row['artifacts']:
            path = entry['path']
            require(re.fullmatch('[a-z0-9-]+[.][a-z0-9]+', path), 'unsafe r2c path')
            (root / 'artifacts' / path).write_bytes(read(base + 'artifacts/' + path))
        # The trusted checkout's consumer reconstructs requests and replies,
        # validates nested/adversarial constraints and extracts SSE again.
        verifier = Path(__file__).with_name('verify_r2c_structured_output_receipt.sh')
        subprocess.run(['bash', str(verifier), str(root), family, identity['source_sha'], identity['version'],
                        identity['crate_sha256'], identity['binary_sha256'], identity['model_sha256']],
                       check=True, stdout=subprocess.DEVNULL)
    semantic = [item for item in row['artifacts'] if item['path'].endswith(('request.json', 'content.json'))]
    return dict(summary_sha256=sha(raw), wire_sha256=sha(canonical({'requests_and_content': semantic})))


def default(read, identity):
    base = 'production-default/'
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        for name in (*('benchmark/' + f for f in (*production.ARTIFACTS, 'summary.json', 'summary.json.sha256')),
                     'receipt.json', 'thermal/measurement.log', 'thermal/summary.json'):
            path = root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(read(base + name))
        summary = production.verify('release', root, [identity[k] for k in
            ('source_sha', 'crate_sha256', 'binary_sha256', 'model_sha256')])
    return {row['name']: {**fields(row, 'prompt_tokens', 'completion_tokens', 'semantic_sha256'),
                          **fields(row['decoder_work'], 'dflash2_rounds', 'dflash2_accepted_tokens'),
                          **fields(row['model_reported_timing'], 'prefill_time_secs', 'decode_time_secs')}
            for row in summary['requests']}


def consume(read, family, model, subject, cells):
    """Read only affected cells. Unknown or unavailable cells are not passes."""
    local = lambda path: read(family + '/' + path)
    info = local('model-info.txt').decode()
    verification = loads(local('model-verification.json'))
    require(verification['content_hash_verified'] is True and verification['sha256'] == model['sha256']
            and sha(verification['path'].encode()) == model['path_sha256'] and
            f"Model: {verification['path']}\n" in info and f"Model ID: {model['id']}\n" in info and
            f'Architecture: {FAMILIES[family][1]} (' in info and f"Model storage bytes: {model['bytes']}\n" in info,
            'wrong model, architecture or gate path')
    identity = dict(model_sha256=model['sha256'], **fields(subject, 'source_sha', 'version', 'crate_sha256', 'binary_sha256'))
    out = {}
    for cell in cells:
        if cell == 'policy':
            out[cell] = policy(local(FAMILIES[family][2] + '/server.log'), family, verification['path'])
        elif cell == 'structured':
            out[cell] = structured(local, family, identity, model['id'])
        elif cell == 'default' and family == 'qwen38':
            out[cell] = default(local, identity)
        elif cell == 'tools' and family in WAVES:
            out[cell] = []
            for number in ('1', '2'):
                prefix = WAVES[family][0] + number + '/'
                row = loads(local(prefix + 'summary.json'))
                for i, agent in enumerate(row['agents'], 1):
                    require(equal(agent, loads(local(prefix + f'agents/agent-{i}.json'))), 'raw tool agent mismatch')
                out[cell].append(wave(row, family))
        elif cell == 'cache' and family in WAVES:
            row = loads(local('lifecycle/summary.json'))
            require(row['model'] == model['id'], 'lifecycle identity')
            lifecycle_wire(local, row)
            out[cell] = lifecycle(row)
        elif cell == 'cancel' and family in WAVES:
            out[cell] = cancellation(local, family, identity)
        else:
            raise ValueError(f'no frozen {family}/{cell} consumer')
    return out

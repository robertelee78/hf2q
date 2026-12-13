"""B6's real six-resume task, bound to the hf2q provider, wire and token witnesses."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import secrets
import time

from adr066_reference_task_client import FLAGS, client_config, prepare_client, run_turn
from adr066_reference_task_fixture import (STRUCTURED_EXPECTED, STRUCTURED_SCHEMA, TURNS,
    bootstrap_content, expected_call, final_content, verify_fixture)
from adr066_reference_task_validate import (complete_history, loads, schema_valid, text_content,
    validate_call, validate_prompt)
from adr066_reference_wire import encode
from capture_adr066_reference_baseline import SAMPLING
from deepseek_omp_cache import cancel_recover, check_prefix
from deepseek_omp_wire import HF2QProxy, TIMEOUT, read_stream, unary
from verify_adr066_reference_lock import require

# Canonicalized only for the ephemeral loopback port and attested resident model ID.
# Each actual config, isolated environment and inline Seatbelt policy is bound too.
CONFIG_SHA256 = {
    'off': 'd623ec0ad35b53996d2edde2b56d711943d494685a27824a986efc164f39cc16',
    'high': '633539b58efe6c11db411104ceaa1c4acc2e1372e3aaca374f1babd9cab73783',
}
SETTINGS = {**SAMPLING, 'max_tokens': 2048, 'hf2q_overflow_policy': 'reject'}
SETTINGS['repetition_penalty'] = SETTINGS.pop('repeat_penalty')


def config_pin(thinking):
    config = client_config(1, 'runtime-model', thinking, SETTINGS, 'hf2q')
    canonical = json.dumps([FLAGS, *config], sort_keys=True, separators=(',', ':')).encode()
    pin = hashlib.sha256(canonical).hexdigest()
    require(pin == CONFIG_SHA256[thinking], 'isolated OMP provider/settings differ from reviewed hash')
    return pin


def isolated(value, foreign):
    raw = encode(value).decode()
    require(not any(marker in raw for marker in foreign), 'foreign client sentinel in wire state')


def controls(body, client):
    thinking = client['thinking']
    require(body['model'] == client['model'] and body['stream'] is True
            and body['stream_options']['include_usage'] is True, 'wrong model or transport')
    require(body['hf2q_enable_thinking'] is (thinking != 'off') and 'reasoning' not in body
            and body.get('reasoning_effort') == (None if thinking == 'off' else thinking), 'effort changed')
    require(body.get('chat_template_kwargs', {}).get('enable_thinking', thinking != 'off') is (thinking != 'off'),
            'template changes thinking')
    require(all(body.get(k) == v and not isinstance(body.get(k), bool) for k, v in SETTINGS.items())
            and 'max_completion_tokens' not in body, 'sampling or budget changed')
    require(body.get('tool_choice', 'auto') == 'auto' and len(body['tools']) == 3
            and all(tool['type'] == 'function' for tool in body['tools'])
            and {tool['function']['name'] for tool in body['tools']} == {'read', 'write', 'bash'},
            'unrestricted tools or forced call')


def semantic_call(calls, body, expected):
    call = validate_call(calls, body, expected)
    schema, = [tool['function']['parameters'] for tool in body['tools'] if tool['function']['name'] == call['name']]
    require(call['arguments'].keys() <= schema['properties'].keys(), 'unknown tool argument')
    # OMP permits null for absent optional parameters, and its intent label is
    # descriptive. Never normalize a path, timeout, command or payload.
    for key, wanted in expected['arguments'].items():
        if key != 'i':
            require(type(call['arguments'][key]) is type(wanted) and call['arguments'][key] == wanted,
                    'tool argument mismatch: ' + key)
    return call


def history(client, previous, body, reply, turn, phase, receipt, seen):
    controls(body, client)
    sentinel = client['sentinel']
    messages = body['messages']
    if previous:
        prior_body, prior_reply = previous
        prior = prior_body['messages']
        require(messages[:len(prior)] == prior and body['tools'] == prior_body['tools'], 'rewritten OMP history')
        assistant, last = messages[len(prior):]
        require(assistant['role'] == 'assistant' and (text_content(assistant) if assistant.get('content') else '')
                == prior_reply['content'], 'assistant response was not resumed')
    else:
        system, last = messages
        require(system['role'] == 'system' and text_content(system).strip(), 'missing isolated system prompt')
    calls, results = complete_history(messages)
    require(calls.keys() == seen, 'foreign, missing or unanswered tool call')
    if phase != 'result':
        require(last['role'] == 'user', 'missing user turn')
        prompt = client['bootstrap_prompt'] if turn < 0 else client['prompts'][turn]
        # OMP displays Darwin's /tmp alias in the startup reminder. Tool
        # arguments and the fixture prompt must still use the exact real path.
        display = client['workspace']
        if turn < 0 and display.startswith('/private/tmp/') and Path('/tmp').resolve() == Path('/private/tmp'):
            display = display.removeprefix('/private')
        validate_prompt(last, prompt, display, turn + 1)
    if phase == 'call':
        expected = expected_call(turn, Path(client['workspace']), sentinel)
        call = semantic_call(reply['calls'], body, expected)
        require(call['id'] not in seen and receipt['tool_call_id'] == call['id']
                and receipt['tool_name'] == call['name'], 'tool execution ID/name mismatch')
        seen.add(call['id'])
        return expected, None
    if phase == 'result':
        call, = prior_reply['calls']
        require(last['role'] == 'tool' and last['tool_call_id'] == call['id'], 'wrong result association')
        actual = calls[call['id']]
        require(actual['type'] == 'function' and actual['function']['name'] == call['name']
                and loads(actual['function']['arguments']) == call['arguments'], 'executed call changed')
        expected = expected_call(turn, Path(client['workspace']), sentinel)
        result = text_content(results[call['id']])
        require(all(piece in result for piece in expected['result_contains']), 'wrong real tool result')
    text = bootstrap_content(sentinel) if turn < 0 else final_content(turn, sentinel)
    require(not reply['calls'] and reply['content'] == text == receipt['final_content'], 'wrong final answer')
    return None, text


def cold_cached_bounds(reply, cold, count):
    # test_deepseek4_agentic.sh measures the repeated unary call separately
    # from cached SSE. The four-agent wave uses run_agentic_cache_release_gate.sh.
    cold_limit, cached_limit = (60000, 15000) if count == 4 else (30000, 10000)
    limit = cold_limit if cold else cached_limit
    require(0 <= reply['semantic_ttft_ms'] <= limit, '0731 semantic TTFT exceeded')
    if cold:
        require(0 <= reply['timings']['time_to_first_token_ms'] <= cold_limit, '0731 cold TTFT exceeded')
        require(reply['client_e2e_ms'] <= (60000 if count == 4 else 40000), '0731 cold response exceeded')
        require(reply['semantic_events'] >= 2 and reply['max_semantic_gap_ms'] > 0,
                'cold SSE did not make progress across upstream reads')


def parity(source, replay):
    require(replay['usage']['prompt_tokens'] == source['usage']['prompt_tokens'], 'unary prompt changed')
    for key in ('finish_reason', 'content', 'reasoning'):
        require(source[key] == replay[key], 'unary/SSE mismatch: ' + key)
    def normalized(calls):
        return [(c['name'], c['arguments']) for c in calls]
    require(normalized(source['calls']) == normalized(replay['calls']), 'unary/SSE tool mismatch')


def check_1017_reasoning(row, reply):
    """Distinguish an immediate </think> from reasoning lost by the SSE adapter."""
    prompt = row['prompt_token_ids']
    require(prompt[-2:] == [128804, 128821], 'missing 1017 Assistant/thinking header')
    committed = row['committed_token_ids']
    require(128822 in committed[len(prompt):], 'missing generated 1017 thinking delimiter')
    count = committed.index(128822, len(prompt)) - len(prompt)
    reported = reply['usage'].get('completion_tokens_details', {}).get('reasoning_tokens')
    require(type(reported) is int and reported == count, '1017 reasoning usage disagrees with tokens')
    require(bool(reply['reasoning']) == bool(count), '1017 reasoning deltas disagree with tokens')


def metrics(reply):
    return {k: v for k, v in reply.items() if k not in ('content', 'reasoning', 'calls', 'tool_fragments')}


def collect_clients(output, binary, port, family, model, count, thinking, report):
    clients, proxies = [], []
    try:
        with ExitStack() as stack:
            for rank in range(count):
                # Sentinels enter the prompt and fixture. Match the frozen B6
                # workload by rank; prepare_client still creates a fresh session.
                prefix = f'B6_TRACE_{count}' if family == '1017' else secrets.token_hex(5).upper()
                sentinel = f'{prefix}_CLIENT_{rank}'
                proxy = stack.enter_context(HF2QProxy(output / f'proxy-{rank}', port, sentinel, TIMEOUT))
                proxies.append(proxy)
                client = prepare_client(output / f'client-{rank}', binary, proxy.port, model, thinking,
                                        sentinel, SETTINGS, hf2q_family=family)
                for name, config in zip(('models.yml', 'config.yml'),
                                        client_config(proxy.port, model, thinking, SETTINGS, 'hf2q')):
                    require(loads((Path(client['root']) / 'agent' / name).read_bytes()) == config,
                            'actual config differs from pinned template')
                client['turns'] = []
                clients.append(client)
            started = time.monotonic_ns()
            with ThreadPoolExecutor(max_workers=count) as pool:
                for turn in range(-1, len(TURNS)):
                    for proxy, client in zip(proxies, clients):
                        proxy.associate(client['session_id'], turn + 1)
                    jobs = [pool.submit(run_turn, c, binary, turn, TIMEOUT * 2 + 30) for c in clients]
                    for c, job in zip(clients, jobs):
                        c['turns'].append(job.result())
            report['task_makespan_ms'] = (time.monotonic_ns() - started) / 1e6
        for client in clients:
            fixture = verify_fixture(client)
            require(fixture['verified'] and 'test result: ok. 4 passed' in Path(fixture['cargo']['stdout_path']).read_text(),
                    'missing four successful fixture tests')
            report['clients'].append({**{k: client[k] for k in ('session_id', 'sentinel', 'config_sha256', 'env_sha256')},
                                      'fixture_sha256': fixture['sha256'], 'diff': fixture['diff'],
                                      'sandbox_sha256': client['sandbox']['sha256']})
        return clients, proxies
    finally:
        report['proxy_cleanup'] = [proxy.cleanup for proxy in proxies]


def cohort(output, binary, port, trace, family, model, count, thinking, report):
    report.update(clients=[], observations=[], direct=[], recovery=[], config_pin=config_pin(thinking),
                  thinking=thinking, count=count, sampling=SETTINGS)
    clients, proxies = collect_clients(output, binary, port, family, model, count, thinking, report)
    sentinels = {c['sentinel'] for c in clients}
    require(len(sentinels) == count and len({c['session_id'] for c in clients}) == count, 'shared session')
    streams = []
    for proxy in proxies:
        require(len(proxy.records) == 13, 'expected exactly 13 streams: no retries, repairs or probes')
        streams.append([read_stream(directory) for directory in proxy.records])
    ids = {reply['response_id'] for session in streams for _, reply, _ in session}
    require(len(ids) == count * 13, 'duplicate response IDs')
    if count == 4:
        # Subprocesses must actually overlap at every barrier. The first
        # streamed requests must also overlap on the wire, not a serial loop.
        for turn in range(len(TURNS) + 1):
            receipts = [client['turns'][turn] for client in clients]
            require(max(r['started_ns'] for r in receipts) < min(r['finished_ns'] for r in receipts),
                    'resumes were not concurrent')
        cold = [session[0][2] for session in streams]
        require(max(r['send_finished_ns'] for r in cold) < min(r['finished_ns'] for r in cold),
                'no overlapping four-client cold wave')
    rows, _ = trace.completed(ids)
    replays = []
    last = [rows[session[-1][1]['response_id']] for session in streams]
    for rank, (client, session) in enumerate(zip(clients, streams)):
        prior = previous = None
        seen = set()
        reasoning = 0
        foreign = sentinels - {client['sentinel']}
        for index, (body, reply, record) in enumerate(session):
            turn = (index - 1) // 2
            phase = 'bootstrap' if not index else 'call' if index % 2 else 'result'
            receipt = client['turns'][turn + 1]
            require(record['session_id'] == client['session_id'] and record['turn'] == turn + 1
                    and record['client_id'] == client['sentinel'] and receipt['started_ns'] <= record['started_ns']
                    and receipt['cleanup']['reaped'] and receipt['cleanup']['process_group_absent'], 'session association')
            require(('--resume' in receipt['argv']) == (turn >= 0) and not receipt['cleanup']['signals'],
                    'not a clean explicit resume')
            isolated([body, reply], foreign)
            expected, text = history(client, previous, body, reply, turn, phase, receipt, seen)
            row = rows[reply['response_id']]
            others = [rows[s[index - 1][1]['response_id']] for j, s in enumerate(streams) if j != rank and index]
            prefix = check_prefix(family, reply['usage'], row, prior, others)
            if family == '0731':
                cold_cached_bounds(reply, not index, count)
            elif thinking != 'off':
                check_1017_reasoning(row, reply)
            reasoning += bool(reply['reasoning'].strip())
            prior, previous = row, (body, reply)
            wire = str(proxies[rank].records[index].relative_to(output))
            report['observations'].append({'wire': wire, 'rank': rank, 'turn': turn, 'phase': phase,
                'client_pid': receipt['pid'], 'request_sha256': record['request_sha256'],
                'response_sha256': record['response_sha256'], 'prefix': prefix, **metrics(reply)})
            replays.append((rank, index, body, reply, expected, text, wire))
        require(len(seen) == 6, 'session tool evidence missing')
        if family == '0731' or thinking == 'off':
            require(bool(reasoning) == (thinking != 'off'), 'session reasoning mismatch')
        report['clients'][rank]['reasoning_streams'] = reasoning
    if family == '1017' and thinking != 'off':
        # All 13 turns of a client may close thinking on the first token.
        # Still require a positive wire witness from the real agent cohort.
        require(any(c['reasoning_streams'] for c in report['clients']), 'no 1017 reasoning stream')
    for rank, client in enumerate(clients):
        directory = output / f'edge-{rank}'
        directory.mkdir()
        body, final, _ = streams[rank][-1]
        report['recovery'].append(cancel_recover(port, directory, trace, family, body, final, last[rank],
                                                last[:rank] + last[rank + 1:], client['sentinel']))
    for rank, index, body, reply, expected, text, wire in replays:
        directory = output / f'unary-{rank}-{index:02}'
        replay = unary(port, directory, body, expected, text)
        isolated(replay, sentinels - {clients[rank]['sentinel']})
        parity(reply, replay)
        report['direct'].append({'source': wire, 'wire': directory.name, **metrics(replay)})
        if family == '0731' and index == 1:
            repeat = output / f'cached-tool-{rank}'
            cached = unary(port, repeat, body, expected, text)
            parity(replay, cached)
            usage = cached['usage']
            require(usage['completion_tokens'] == replay['usage']['completion_tokens']
                    and usage['prompt_tokens_details']['cached_tokens'] >= usage['prompt_tokens'] - 32,
                    '0731 identical unary tool retry lost the prompt or changed output length')
            require(0 <= cached['timings']['time_to_first_token_ms'] <= 5000
                    and cached['client_e2e_ms'] <= (15000 if count == 4 else 10000),
                    '0731 repeated unary tool latency exceeded')
            report.setdefault('cached_tools', []).append({'source': wire, 'wire': repeat.name, **metrics(cached)})
    structured = {'model': model, **SETTINGS, 'hf2q_enable_thinking': thinking != 'off',
        'messages': [{'role': 'user', 'content': 'Compute the sum of 17 and 25 and identify its parity. Return the required schema.'}],
        'response_format': {'type': 'json_schema', 'json_schema': {'name': 'arithmetic', 'strict': True, 'schema': STRUCTURED_SCHEMA}}}
    if thinking != 'off':
        structured['reasoning_effort'] = thinking
    answer = unary(port, output / 'structured', structured)
    data = loads(answer['content'])
    schema_valid(data, STRUCTURED_SCHEMA)
    require(data == STRUCTURED_EXPECTED and not answer['calls'], 'wrong direct structured result')
    report['structured'] = {'surface': 'direct-api-not-omp', 'answer': data, **metrics(answer)}

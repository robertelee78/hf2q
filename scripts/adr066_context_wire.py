"""Replay one Flash-1214 cold/suffix cohort from the original HTTP bytes and token ledgers."""
from hashlib import sha256

from adr066_reference_task_validate import request_body as read_body
from adr066_reference_wire import replay, usage_counts
from adr066_replay.long_retrieval import replay_group
from capture_adr066_reference_baseline import (
    BOS_USER, CONTEXT, SERVER_PROFILE, TAIL, read_body as read_probe, render, request_body, sentinel_for,
)
from deepseek_omp_cache import check_prefix, token_hash
from deepseek_omp_compare import reference_metrics
from deepseek_omp_task import SETTINGS
from deepseek_omp_wire import ROUTE, read_stream
from verify_adr066_reference_lock import require


def reference_settings(cell):
    # The near-1M process must fit a prompt and a decode snapshot for each of four clients.
    require(cell['label'] in ('8K', '128K', 'near1M'), 'unknown context profile')
    if cell['label'] != 'near1M':
        return SERVER_PROFILE
    cache = {**SERVER_PROFILE['prefix_cache'], 'mem_bytes': 32 << 30}
    return {**SERVER_PROFILE, 'prefix_cache': cache}


def check_settings(cell, props, record):
    require(record['route'] == '/props' and record['http_status'] == 200
            and props['settings'] == reference_settings(cell)
            and props['default_generation_settings']['n_ctx'] == CONTEXT,
            'wrong paired reference profile')


def replay_settings(directory, cell, phase, captures):
    times = {}
    for point in ('before', 'after'):
        path = directory / f'props-{phase}-{point}'
        props, record = replay(path)
        check_settings(cell, props, record)
        require((path / 'request.http').read_bytes().startswith(b'GET /props HTTP/1.1\r\n')
                and record['started_ns'] <= record['send_finished_ns'] <= record['finished_ns']
                and record['reads'][-1][1] <= record['finished_ns'], 'invalid profile capture')
        times[point] = record
    require(all(times['before']['finished_ns'] <= r['started_ns'] < r['finished_ns']
                <= times['after']['started_ns'] for _, _, r in captures),
            'reference profile does not bracket every client')


def context_head(sentinel):
    return f'Session {sentinel}. Begin your answer with exactly {sentinel}; then summarize the following data.\n'


def candidate_body(content, model, plan):
    # The server selects the speculation arm, not a mlx-serve request override.
    return {'model': model, 'messages': [{'role': 'user', 'content': content}], **SETTINGS,
            'hf2q_enable_thinking': False, 'stream': True, 'stream_options': {'include_usage': True},
            'max_tokens': plan['output_tokens']}


def reference_stream(wire, expected_prompt):
    body = read_body(wire)
    stream, record = replay(wire, True)
    require(record['route'] == ROUTE and record['http_status'] == 200, 'wrong reference endpoint')
    previous = record['send_finished_ns']
    require(record['started_ns'] <= previous, 'invalid reference send time')
    for _, timestamp in record['reads']:
        require(previous <= timestamp <= record['finished_ns'], 'invalid reference read time')
        previous = timestamp
    reply = stream.finish_stream(expected_prompt, body['max_tokens'], body['model'])
    require(isinstance(reply['response_id'], str) and reply['response_id'], 'missing reference stream ID')
    counters = reply['rates']
    require(counters['status'] == 'server-reported', 'missing reference slot durations')
    reply['rates'] = {'prefill_tokens_per_sec': counters['prefill_tokens_per_second'],
                      'decode_tokens_per_sec': counters['decode_tokens_per_second']}
    reply.update(reference_metrics(wire))
    return body, reply, record


def verify_prefix(reply, tokens, ledger, transactions, previous, foreign):
    p, c, _ = usage_counts(reply['usage'])
    require(ledger['response_id'] == reply['response_id'] and ledger['prompt_token_ids'] == tokens,
            'response ID or rendered tokens differ')
    require(transactions and transactions[-1]['processed_tokens'] == transactions[-1]['prompt_tokens'] == p
            and transactions[-1]['cached_tokens'] == c, 'prefill witness not complete')
    evidence = check_prefix('1214', reply['usage'], ledger, previous, foreign)
    if previous is not None:
        require(0 <= evidence['lcp'] - c <= 1 and evidence['previous_prompt_tokens'] - c <= 4,
                'context suffix restored too little')
    return evidence


def prompt_input(directory, peer_model, plan, cell, n, rank, phase, cold=None):
    # Tokenization probes are captured before generation on the locked peer.
    probe = directory / f'{phase}-{rank}'
    request = read_probe(probe)
    response, transport = replay(probe)
    require(transport['route'] == '/tokenize' and request['model'] == peer_model, 'unbound tokenization')
    text = request['content']
    prefix = cold if cold is not None else context_head(sentinel_for(cell, n, rank))
    content = text[len(BOS_USER):-len(TAIL)]
    require(render(content) == text and content.startswith(prefix), 'context prefix or template differs')
    corpus = '\n' + plan['corpus']
    filler = content[len(prefix):]
    copies, rest = divmod(len(filler), len(corpus))
    require(filler and filler == corpus * copies + corpus[:rest], 'wrong B6 corpus')
    tokens = response['tokens']
    require(len(tokens) == cell[phase + '_prompt_tokens'], 'wrong prompt length')
    return content, tokens


def replay_cohort(directory, inputs, plan, cell, n, model, peer_model, *, candidate):
    clients = range(cell['clients'])
    previous = {}
    cold = {}
    observations = []
    for phase in ('cold', 'warm'):
        captures = []
        for i in clients:
            wire = directory / f'wire-{phase}-{i}'
            captures.append(read_stream(wire) if candidate else reference_stream(wire, cell[phase + '_prompt_tokens']))
        # mlx-serve 83e69b6 src/host/api/chat_stream.zig:209 uses nowMs(stream.io).
        # Concurrent sockets can share an ID. SSE checks identity within each
        # stream; bind each peer reply to its own request and sentinel below.
        if candidate:
            # Only hf2q joins a shared transaction ledger by response ID.
            ids = {reply['response_id'] for _, reply, _ in captures}
            require(len(ids) == len(clients), 'duplicate response ID in wave')
            with (directory / f'{phase}.jsonl').open('rb') as lines:
                witnesses, steps = replay_group(lines, ids)
                require(not lines.read(1), 'extra transaction after completed wave')
        else:
            replay_settings(directory, cell, phase, captures)
        for i, (body, reply, record) in enumerate(captures):
            prefix = cold[i][0] if phase == 'warm' else None
            content, tokens = prompt_input(inputs, peer_model, plan, cell, n, i, phase, prefix)
            key = f"{cell['label']}-{cell['clients']}-r{n}-c{i}"
            expected = (candidate_body(content, model, plan) if candidate else
                        request_body(content, peer_model, cell['arm'], key, plan))
            require(body == expected, 'request differs from frozen prompt or settings')
            sentinel = sentinel_for(cell, n, i)
            response = reply['content']
            require(reply['finish_reason'] == 'stop' and not reply['reasoning'] and not reply['tool_fragments']
                    and sentinel in response and 'B6_' not in response.replace(sentinel, ''),
                    'missing sentinel, foreign session, unexpected channel or truncated context reply')
            p, c, completed = usage_counts(reply['usage'])
            require(len(tokens) == p and (c == 0) == (phase == 'cold'), 'wrong phase or usage')
            if phase == 'cold':
                cold[i] = content, tokens
            else:
                _, before = cold.pop(i)
                common = next((j for j, pair in enumerate(zip(before, tokens)) if pair[0] != pair[1]), len(before))
                require(common < len(before) and 0 <= common - c <= 1 and len(before) - c <= 4,
                        'prefix overclaim or excessive replay')
            evidence = {}
            if candidate:
                rid = reply['response_id']
                evidence = verify_prefix(reply, tokens, witnesses[rid], steps[rid], previous.get(i),
                                         [v for k, v in previous.items() if k != i])
            observations.append({'cell': cell['id'], 'repeat': n, 'warmup': n == 0, 'client': i,
                                 'phase': phase, 'prompt_sha256': evidence.get('prompt_sha256') or token_hash(tokens),
                                 'witness': evidence, 'cached': c, 'completed': completed, 'timings': reply['timings'],
                                 'answer_sha256': sha256(response.encode()).hexdigest(),
                                 **{k: record[k] for k in ('started_ns', 'finished_ns')},
                                 **{k: reply[k] for k in ('semantic_ttft_ms', 'client_e2e_ms', 'max_semantic_gap_ms')},
                                 **reply['rates']})
        if candidate and phase == 'cold':
            previous = {i: witnesses[r['response_id']] for i, (_, r, _) in enumerate(captures)}
    return observations

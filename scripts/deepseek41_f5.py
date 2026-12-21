"""ADR-066 F5: replay one sealed Flash-1214 launch; no scoring or server access.

python3 -B scripts/deepseek41_f5.py INVENTORY SHA256 ROOT
Inventory: schema=hf2q.adr066.f5.v1, pid, port, context, route (serial/joint),
speculation (off/dspark), glp (null or hook/alpha/cache_identity), graft_sha256
(nullable), clients (one or four ordered lists of wire/grammar/mask/proposal
turns), files (relative path -> SHA256). Pin independently of the replay. Each
client starts cold, then extends/replays its own ledger. mask and proposal are
expected actual activity, not merely a configured capability. A lack of draft
activity never counts as a DSpark hit. Private prompt and output IDs stay local.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import re
import struct

from adr066_reference_task_fixture import safe_bytes
from adr066_reference_task_proxy import _headers, _length
from adr066_reference_task_validate import loads
from adr066_reference_wire import encode, usage_counts
from adr066_replay.glp_panel import SITES
from adr066_replay.glp_panel_wire import FILES, _calls, _messages
from deepseek41_golden import MODEL
from deepseek_omp_cache import check_prefix, record_witness, token_hash
from deepseek_omp_wire import MAX_BYTES, ROUTE, StreamFraming, TaskStream
from verify_adr066_reference_lock import require


SCHEMA = 'hf2q.adr066.f5.v1'
COUNTERS = 'predicted proposed accepted copied copy_hits plain masked_draws'.split()


def digest(data):
    return sha256(data).hexdigest()


def identity(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'invalid SHA256')
    return value


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def launch(plan, read):
    glp, bank = plan['glp'], plan['graft_sha256']
    log = re.sub(r'\x1b\[[0-9;]*m', '', read('server.log').decode())
    require(log.endswith('\n'), 'truncated server log')

    def binding(marker, enabled):
        lines = [line for line in log.splitlines() if marker in line]
        require(len(lines) == int(enabled), 'missing or duplicate ' + marker)
        if enabled:
            pairs = re.findall(r'(\w+)=("[^"]*"|\[[^\]]*\]|\S+)', lines[0])
            fields = {k: v.strip('"') for k, v in pairs}
            require(len(fields) == len(pairs), 'ambiguous binding')
            return fields

    vector = binding('bound Flash-1017 GLP', glp is not None)
    alpha_bits = None
    if glp is not None:
        require(set(glp) == {'hook', 'alpha', 'cache_identity'} and glp['hook'] in SITES.values()
                and vector['hook'] == glp['hook'] and vector['layers'] == '[26]'
                and vector['cache_identity'] == identity(glp['cache_identity'])
                and number(glp['alpha']) and float(vector['alpha']) == glp['alpha'], 'wrong GLP binding')
        alpha_bits, = struct.unpack('<I', struct.pack('<f', glp['alpha']))
    donor = binding('bound Flash-1214 graft', bank is not None)
    if bank is not None:
        require(donor['sha256'] == identity(bank) and int(donor['context']) == plan['context']
                and int(donor['owners']) == 4 and int(donor['rows']) > 0, 'wrong bank binding')

    def snapshot(path):
        info = loads(read(path))
        runtime = info['runtime']
        s, serve = runtime['measurement_snapshot'], runtime['serve']
        serial = plan['route'] == 'serial'
        require(type(s['engine_generation']) is int and s['engine_generation'] >= 0, 'missing generation')
        require(info['readyz']['ready'] is True and runtime['backend'] == 'mlx-native'
                and serve['port'] == plan['port'] and s['process_pid'] == plan['pid']
                and s['schema_version'] == 'hf2q.measurement-snapshot.v1'
                and s['architecture'] == 'deepseek41' and info['health']['model'] == s['model_id'] == MODEL
                and s['engine_config']['requested_context_tokens'] == plan['context']
                and serve['scheduler_mode'] == ('serial_fifo' if serial else 'slot_aware')
                and (serve['max_slots'] is None if serial else type(serve['max_slots']) is int
                     and len(plan['clients']) <= serve['max_slots'] <= 4), 'wrong runtime')
        active = s['active_controls']['glp']
        require(active['active'] is (glp is not None) and active['alpha_override_bits'] == alpha_bits,
                'GLP runtime mismatch')
        for key in ('template_sha256', 'tokenizer_sha256', 'model_locator_sha256'):
            identity(s[key])
        return [serve, s['engine_generation'], s['engine_config'], s['model_locator_sha256'],
                s['template_sha256'], s['tokenizer_sha256'], s['active_controls'], s['sampling_defaults']]

    before = snapshot('readiness.json')
    require(before == snapshot('after/readiness.json'), 'runtime identity changed')
    return before[1]


class Stream(TaskStream):
    stamp = None

    def dispatch(self, data, received_ns):
        if data != '[DONE]':
            item = loads(data)
            stamp = (item['created'], item.get('system_fingerprint'))
            require(self.stamp in (None, stamp), 'changed stream identity')
            self.stamp = stamp
        super().dispatch(data, received_ns)


def transaction(turn, read):
    request, response, transport = (read(turn['wire'] + '/' + name, MAX_BYTES) for name in FILES)
    record = loads(transport)
    head, _, payload = request.partition(b'\r\n\r\n')
    line, headers = _headers(head)
    require(line == f'POST {ROUTE} HTTP/1.1' and _length(headers) == len(payload)
            and 'transfer-encoding' not in headers and record['route'] == ROUTE
            and record['complete'] is True and 'error' not in record, 'invalid wire transaction')
    body = loads(payload)
    require(body['model'] == MODEL and type(body['stream']) is bool and type(body['max_tokens']) is int,
            'wrong request settings')
    fmt = (body.get('response_format') or {}).get('type', 'text')
    tools = bool(body.get('tools')) and body.get('tool_choice') != 'none'
    require(fmt in ('text', 'json_schema', 'json_object') and not (tools and fmt != 'text'), 'ambiguous grammar')
    grammar = 'tools' if tools else 'response_format' if fmt != 'text' else 'none'
    require(turn['grammar'] == grammar, 'unexpected request grammar')
    stream = Stream() if body['stream'] else None
    if stream:
        require(record['request_sha256'] == digest(request) and record['response_sha256'] == digest(response),
                'transport hash mismatch')
        framing = StreamFraming(stream)
    else:
        require(record['http_status'] == 200, 'unary failure')
    start, previous, end = (record[k] for k in ('started_ns', 'send_finished_ns', 'finished_ns'))
    require(all(type(v) is int for v in (start, previous, end)) and 0 <= start <= previous <= end, 'bad clock')
    offset = 0
    for size, ns in record['reads']:
        require(type(size) is type(ns) is int and 0 < size <= 65536 and previous <= ns <= end, 'bad read')
        if stream:
            framing.feed(response[offset:offset + size], ns)
        previous = ns
        offset += size
    require(offset == len(response), 'unaccounted wire bytes')
    if stream:
        framing.finish()
        require(stream.done == 1 and not stream.pending and not stream.data, 'incomplete SSE')
        rid, model = stream.identity
        created, fingerprint = stream.stamp
        usage, timing, finish = stream.usage, stream.timing, stream.finish
        calls = _calls(stream.tool_fragments)
        text = ''.join(stream.text + stream.reasoning)
        semantic = stream.semantic
    else:
        item, = _messages(response, False)
        require(item['object'] == 'chat.completion' and 'error' not in item, 'unary failure')
        rid, model = item['id'], item['model']
        created, fingerprint = item['created'], item.get('system_fingerprint')
        choice, = item['choices']
        message = choice['message']
        require(choice['index'] == 0 and message['role'] == 'assistant', 'wrong unary choice')
        usage, timing, finish = item['usage'], item['x_hf2q_timing'], choice['finish_reason']
        calls = _calls([dict(call, index=i) for i, call in enumerate(message.get('tool_calls') or [])])
        text = (message.get('content') or '') + (message.get('reasoning_content') or '')
        semantic = []
    p, _, n = usage_counts(usage)
    require(type(created) is int and created >= 0 and (fingerprint is None or isinstance(fingerprint, str)
            and fingerprint), 'invalid wire identity')
    require(isinstance(rid, str) and rid.strip() and model == MODEL and p > 0 and n <= body['max_tokens']
            and finish in ('stop', 'tool_calls', 'length') and (finish == 'length' or (finish == 'tool_calls') == bool(calls))
            and (finish != 'length' or n == body['max_tokens']) and (n or not (text or calls)), 'bad completion')
    require(0 < body['max_tokens'] and (not calls or tools), 'tool response without tools')
    require(not stream or not n or semantic, 'missing semantic output')
    ttft = timing.get('time_to_first_token_ms')
    require((number(ttft) or (not n and ttft is None)) and number(timing['prefill_time_secs'])
            and number(timing['decode_time_secs']), 'invalid server timing')
    return dict(response_id=rid, system_fingerprint=fingerprint, finish_reason=finish, usage=usage,
                started_ns=start, finished_ns=end,
                wire=turn['wire'], server_ttft_ms=ttft, client_e2e_ms=(end - start) / 1e6,
                semantic_ttft_ms=(semantic[0] - start) / 1e6 if semantic else None,
                max_semantic_gap_ms=max(((b - a) / 1e6 for a, b in zip(semantic, semantic[1:])), default=None))


def activation(plan, turn, reply, row):
    f = row['f5']
    require(set(f) == set(COUNTERS) | {'speculation', 'route', 'grammar', 'glp_sha256', 'graft_sha256',
            'generated_token_ids', 'finish_reason', 'eos'}, 'wrong activation fields')
    require(f['speculation'] == plan['speculation'] and f['route'] == plan['route']
            and f['glp_sha256'] == (plan['glp'] or {}).get('cache_identity')
            and f['graft_sha256'] == plan['graft_sha256'] and f['grammar'] == turn['grammar']
            and f['finish_reason'] == reply['finish_reason'], 'wrong response policy')
    p, _, n = usage_counts(reply['usage'])
    ids, eos = f['generated_token_ids'], f['eos']
    require(type(eos) is bool and isinstance(ids, list) and len(ids) == n and (n or eos)
            and (not eos or f['finish_reason'] != 'length'), 'invalid generated ledger')
    used = n if eos else n - 1
    require(p + used <= plan['context'] and row['committed_token_ids'][p:] == ids[:used], 'committed rejected or missing token')
    require(all(type(f[k]) is int and f[k] >= 0 for k in COUNTERS), 'invalid counters')
    predicted, proposed, accepted, copied, hits, plain, masks = (f[k] for k in COUNTERS)
    require(accepted <= proposed <= 5 * predicted and hits <= 5 * copied, 'impossible draft counts')
    if f['speculation'] == 'off':
        require(predicted == copied == 0 and plain == used, 'draft bypassed off policy')
    else:
        # A terminal match is accepted but its token is never committed.
        rounds = predicted + copied + plain
        require(rounds <= used and rounds + accepted + hits - used in (0, 1), 'invalid settlement')
    require(turn['proposal'] is (proposed > 0), 'draft activity mismatch')
    require(turn['mask'] is (masks > 0) and masks <= n + eos and (not masks or f['grammar'] != 'none')
            and (masks or f['grammar'] != 'response_format' and f['finish_reason'] != 'tool_calls'),
            'grammar activity mismatch')
    return dict(generated_sha256=token_hash(ids), **{k: v for k, v in f.items() if k != 'generated_token_ids'})


def replay(inventory, expected, root):
    raw = safe_bytes(inventory.parent, inventory.name)
    require(digest(raw) == expected, 'inventory hash mismatch')
    plan = loads(raw)
    clients = plan['clients']
    require(plan['schema'] == SCHEMA and plan['route'] in ('serial', 'joint')
            and plan['speculation'] in ('off', 'dspark') and isinstance(clients, list)
            and len(clients) in (1, 4) and (len(clients) == 1 or plan['route'] == 'joint')
            and all(type(plan[k]) is int and plan[k] > 0 for k in ('pid', 'port', 'context')), 'wrong launch plan')
    require(all(isinstance(c, list) and len(c) >= 2 for c in clients), 'each client needs a cold and cached turn')
    files = plan['files'].copy()

    def read(path, limit=64 << 20):
        require(path in files and str(Path(path)) == path, 'unplanned or duplicate evidence')
        data = safe_bytes(root, path, limit)
        require(digest(data) == files.pop(path), 'changed evidence: ' + path)
        return data

    generation = launch(plan, read)
    replies, events, completed = [], {}, {}
    for client in clients:
        group = []
        for turn in client:
            reply = transaction(turn, read)
            rid = reply['response_id']
            require(rid not in events and (not group or group[-1]['finished_ns'] <= reply['started_ns']),
                    'duplicate response or reordered conversation')
            events[rid] = []
            group.append(reply)
        replies.append(group)
    require(max(c[0]['started_ns'] for c in replies) < min(c[0]['finished_ns'] for c in replies),
            'no overlapping cold wave')
    trace = read('trace.jsonl', 512 << 20)
    require(len({r['system_fingerprint'] for group in replies for r in group}) == 1, 'mixed wire identities')
    require(not files and trace.endswith(b'\n'), 'extra evidence or truncated trace')
    first = {}
    for i, line in enumerate(BytesIO(trace)):
        row = loads(line)
        require(row.get('event') in ('prefill', 'complete'), 'cancelled or invalid witness')
        first.setdefault(row['response_id'], i)
        record_witness(row, completed, events)
        if row['event'] == 'complete':
            require(isinstance(row.get('f5'), dict), 'missing private F5 activation evidence')
            row['ordinal'] = i
    del trace
    require(completed.keys() == events.keys(), 'missing terminal ledger')
    for client, group in zip(clients, replies):
        previous = None
        for turn, reply in zip(client, group):
            rid = reply['response_id']
            row = completed[rid]
            p, c, _ = usage_counts(reply['usage'])
            require(events[rid] and events[rid][-1]['processed_tokens'] == events[rid][-1]['prompt_tokens'] == p
                    and events[rid][-1]['cached_tokens'] == c and p <= plan['context'], 'incomplete prefill')
            require(previous is None or previous['ordinal'] < first[rid], 'reordered completion')
            identity(row['fingerprint'])
            foreign = [completed[r['response_id']] for other in replies if other is not group
                       for r in other if completed[r['response_id']]['ordinal'] < first[rid]]
            reply['prefix'] = check_prefix('1214', reply['usage'], row, previous, foreign)
            reply['activation'] = activation(plan, turn, reply, row)
            previous = row
    return dict(schema=SCHEMA, inventory_sha256=expected, engine_generation=generation, clients=replies,
                glp=plan['glp'], context=plan['context'], pid=plan['pid'], port=plan['port'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory', type=Path)
    parser.add_argument('sha256')
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(encode(replay(args.inventory, args.sha256, args.root)).decode())

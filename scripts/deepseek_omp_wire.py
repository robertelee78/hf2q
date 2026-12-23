"""E6: preserve hf2q HTTP/1.1 bytes, including chunk framing and upstream read times."""
import math
from pathlib import Path
import re
import time

from adr066_reference_task_proxy import RecordingProxy, _headers, _length
from adr066_reference_task_validate import assemble_calls, loads, request_body, validate_unary
from adr066_reference_wire import SSE, digest, encode, exchange, usage_counts
from verify_adr066_reference_lock import require

MAX_BYTES = 8 * 1024 * 1024
TIMEOUT = 300
ROUTE = '/v1/chat/completions'


class StreamFraming:
    """Observe hyper's chunked SSE without buffering a whole chunk before timestamping it."""
    def __init__(self, stream=None):
        self.stream = stream
        self.state = 'headers'
        self.pending = bytearray()
        self.remaining = 0

    @property
    def framed(self):
        return self.state == 'end'

    def feed(self, data, received_ns=None):
        self.pending.extend(data)
        while self.pending:
            if self.state == 'headers':
                end = self.pending.find(b'\r\n\r\n')
                require(end <= 65536 and (end >= 0 or len(self.pending) <= 65536), 'oversized HTTP headers')
                if end < 0:
                    return
                line, headers = _headers(bytes(self.pending[:end]))
                del self.pending[:end + 4]
                require(line.startswith('HTTP/1.1 200 '), f'failed hf2q HTTP stream: {line}')
                require(headers.get('content-type', '').split(';')[0] == 'text/event-stream', 'not SSE')
                require(headers.get('content-encoding', 'identity') == 'identity', 'encoded stream')
                require(_length(headers) is None and headers.get('transfer-encoding') == 'chunked',
                        'expected only HTTP/1.1 chunked framing')
                self.state = 'size'
            elif self.state == 'size':
                end = self.pending.find(b'\r\n')
                require(end <= 16 and (end >= 0 or len(self.pending) <= 17), 'oversized chunk length')
                if end < 0:
                    return
                require(re.fullmatch(rb'[0-9a-fA-F]+', self.pending[:end]), 'invalid chunk length')
                self.remaining = int(self.pending[:end], 16)
                require(self.remaining <= MAX_BYTES, 'chunk exceeds byte budget')
                del self.pending[:end + 2]
                self.state = 'body' if self.remaining else 'final'
            elif self.state == 'body':
                size = min(len(self.pending), self.remaining)
                if self.stream is not None:
                    self.stream.feed(self.pending[:size], received_ns)
                del self.pending[:size]
                self.remaining -= size
                if not self.remaining:
                    self.state = 'boundary'
            else:
                require(not self.framed, 'trailing bytes after chunked response')
                if len(self.pending) < 2:
                    return
                require(self.pending[:2] == b'\r\n', 'missing chunk boundary or unexpected trailers')
                del self.pending[:2]
                self.state = 'end' if self.state == 'final' else 'size'

    def finish(self):
        require(self.framed, 'truncated chunked response')


class HF2QProxy(RecordingProxy):
    response_framing = StreamFraming


class TaskStream(SSE):
    """hf2q attaches usage to the finish choice, unlike the reference's empty choices."""
    def __init__(self, *, require_timing=True):
        super().__init__()
        self.semantic = []
        self.timing = None
        self.require_timing = require_timing

    def dispatch(self, data, received_ns):
        require(self.event == 'message' and not self.done, 'unexpected SSE event or data after DONE')
        if data == '[DONE]':
            require(self.finish is not None, 'premature DONE')
            self.done += 1
            return
        value = loads(data)
        require(self.finish is None and 'error' not in value and value['object'] == 'chat.completion.chunk',
                'unexpected stream object or data after finish')
        identity = (value['id'], value['model'])
        require(isinstance(identity[0], str) and identity[0] and self.identity in (None, identity), 'stream ID changed')
        choice, = value['choices']
        delta = choice['delta']
        require(type(choice['index']) is int and choice['index'] == 0 and isinstance(delta, dict), 'bad choice')
        require(delta.get('role') == ('assistant' if self.identity is None else None), 'wrong SSE role')
        self.identity = identity
        kinds = []
        for kind, key, target in [('content', 'content', self.text), ('reasoning', 'reasoning_content', self.reasoning)]:
            token = delta.get(key)
            require(token is None or isinstance(token, str), 'non-text delta')
            if token:
                target.append(token)
                if token.strip():
                    kinds.append(kind)
        calls = delta.get('tool_calls')
        require(calls is None or isinstance(calls, list), 'invalid tool channel')
        for call in calls or []:
            require(call.get('type', 'function') == 'function', 'tool type changed')
            self.tool_fragments.append(call)
            function = call.get('function', {})
            if any(function.get(k, '').strip() for k in ('name', 'arguments')):
                kinds.append('tool')
        if kinds:
            self.semantic.append(received_ns)
            for kind in (*kinds, 'semantic'):
                self.first.setdefault(kind, received_ns)
        self.finish = choice.get('finish_reason')
        self.usage = value.get('usage')
        self.timing = value.get('x_hf2q_timing')
        require((self.finish is None) == (self.usage is None),
                'usage must accompany the single terminal choice')
        if self.require_timing:
            require((self.finish is None) == (self.timing is None),
                    'usage and timings must accompany the single terminal choice')
        else:
            require(self.timing is None or self.finish is not None, 'nonterminal timing object')

    def result(self, body, record):
        p, c, n = usage_counts(self.usage)
        observed = self.finish_stream(p, body['max_tokens'], body['model'])
        calls = assemble_calls(self.tool_fragments)
        require(self.finish == ('tool_calls' if calls else 'stop'), 'wrong or truncated stream finish')
        require(all(isinstance(call['id'], str) and call['id'] for call in calls), 'missing call ID')
        first = self.first['semantic']
        start, end = record['started_ns'], record['finished_ns']
        require(start < first <= end, 'invalid proxy time boundaries')
        return {**observed, 'calls': calls, 'timings': self.timing,
                'rates': rates(self.timing, p, c, n) if self.require_timing else available_rates(self.timing, p, c, n),
                'semantic_ttft_ms': (first - start) / 1e6, 'client_e2e_ms': (end - start) / 1e6,
                'semantic_events': len(self.semantic), 'max_semantic_gap_ms': max(
                    ((b - a) / 1e6 for a, b in zip(self.semantic, self.semantic[1:])), default=None)}


def rates(timing, p, c, n):
    require(p > 0 and n > 0, 'missing prompt or completion')
    for key in ('prefill_time_secs', 'decode_time_secs', 'time_to_first_token_ms'):
        require(type(timing[key]) in (int, float) and math.isfinite(timing[key]) and timing[key] > 0,
                'invalid hf2q timing: ' + key)
    return {'prefill_tokens_per_sec': (p - c) / timing['prefill_time_secs'],
            'decode_tokens_per_sec': n / timing['decode_time_secs'],
            'source': 'hf2q per-request server durations, not additive across slots'}


def available_rates(timing, p, c, n):
    """Never infer compute durations from wire latency; absent counters stay unmeasured."""
    if timing is None:
        return {'status': 'unmeasured', 'reason': 'server exposes no x_hf2q_timing'}
    result = {'status': 'unmeasured', 'source': 'x_hf2q_timing; not additive across slots'}
    for key, count, name in (('prefill_time_secs', p - c, 'prefill_tokens_per_sec'),
                             ('decode_time_secs', n, 'decode_tokens_per_sec')):
        duration = timing.get(key)
        if duration is not None:
            require(type(duration) in (int, float) and math.isfinite(duration) and duration >= 0,
                    'invalid server duration: ' + key)
        result[name] = count / duration if duration else None
        if duration is not None:
            result['status'] = 'server-measured'
    return result


def read_stream(directory, *, require_timing=True):
    record = loads((directory / 'transport.json').read_bytes())
    require(record['complete'] and not record.get('error') and record['route'] == ROUTE, 'failed transaction')
    for key in ('request', 'response'):
        require(digest(directory / (key + '.http')) == record[key + '_sha256'], 'changed wire bytes')
    body = request_body(directory)
    stream = TaskStream(require_timing=require_timing)
    parser = StreamFraming(stream)
    with (directory / 'response.http').open('rb') as raw:
        previous = record['send_finished_ns']
        require(previous >= record['started_ns'], 'invalid send timing')
        for size, ns in record['reads']:
            require(0 < size <= MAX_BYTES and previous <= ns <= record['finished_ns'], 'invalid read ledger')
            block = raw.read(size)
            require(len(block) == size, 'missing read bytes')
            parser.feed(block, ns)
            previous = ns
        require(not raw.read(1), 'unaccounted wire bytes')
    parser.finish()
    return body, stream.result(body, record), record


def unary(port, directory, body, expected=None, text=None, *, require_timing=True):
    request = {**body, 'stream': False}
    request.pop('stream_options', None)
    _, record = exchange(port, ROUTE, request, directory, TIMEOUT, MAX_BYTES)
    require(request_body(directory) == request, 'unary settings or history changed')
    return read_unary(directory, body, expected, text, require_timing=require_timing)


def read_unary(directory, body, expected=None, text=None, *, require_timing=True):
    from adr066_reference_wire import replay
    value, record = replay(directory)
    require(not record.get('error') and record['route'] == ROUTE, 'failed unary transaction')
    request = {**body, 'stream': False}
    request.pop('stream_options', None)
    require(request_body(directory) == request, 'unary settings or history changed')
    head, _, raw = (Path(directory) / 'response.http').read_bytes().partition(b'\r\n\r\n')
    _, headers = _headers(head)
    require(headers['content-type'].split(';')[0] == 'application/json', 'unary is not JSON')
    value = loads(raw)
    require(value['object'] == 'chat.completion' and value['id'] and 'error' not in value, 'bad unary envelope')
    validate_unary(value, body, expected, text)
    choice, = value['choices']
    message = choice['message']
    calls = []
    for call in message.get('tool_calls') or []:
        require(call['type'] == 'function' and isinstance(call['id'], str) and call['id'], 'invalid unary call')
        calls.append({'id': call['id'], 'name': call['function']['name'], 'arguments': loads(call['function']['arguments'])})
    p, c, n = usage_counts(value['usage'])
    require(n <= request['max_tokens'], 'unary budget exceeded')
    timing = value['x_hf2q_timing'] if require_timing else value.get('x_hf2q_timing')
    return {'response_id': value['id'], 'content': message.get('content') or '', 'calls': calls,
            'reasoning': message.get('reasoning_content') or '', 'finish_reason': choice['finish_reason'],
            'usage': value['usage'],
            'rates': rates(timing, p, c, n) if require_timing else available_rates(timing, p, c, n),
            'timings': timing,
            'client_e2e_ms': (record['finished_ns'] - record['started_ns']) / 1e6}

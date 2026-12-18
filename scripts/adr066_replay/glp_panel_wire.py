"""ADR-066 wire evidence. Capture with the existing hf2q clients; score only on replay."""
from hashlib import sha256
import re

from adr066_reference_task_fixture import safe_bytes
from adr066_reference_task_proxy import _headers, _length
from adr066_reference_task_validate import assemble_calls, loads
from adr066_reference_wire import digest, encode, exchange, usage_counts
from deepseek_omp_cache import direct_stream
from deepseek_omp_wire import MAX_BYTES, ROUTE, TIMEOUT, StreamFraming
from verify_adr066_reference_lock import require


FILES = ('request.http', 'response.http', 'transport.json')


def capture(port, body, directory):
    if body['stream']:
        direct_stream(port, body, directory, timeout=TIMEOUT)
    else:
        exchange(port, ROUTE, body, directory, TIMEOUT, MAX_BYTES)
    return {name: digest(directory / name) for name in FILES}


def _json(data):
    value = loads(data)  # Reject duplicate keys, including nested argument fields.
    require(isinstance(value, dict), 'expected JSON object')
    encode(value)  # Reject non-finite numbers and non-UTF-8 strings.
    return value


class _Events:
    """Dechunk before interpreting the single-data-line frames emitted by axum."""
    def __init__(self):
        self.data = bytearray()

    def feed(self, data, timestamp):
        self.data.extend(data)

    def messages(self):
        frames = self.data.replace(b'\r\n', b'\n').split(b'\n\n')
        require(frames.pop() == b'' and frames and frames.pop() in (b'data: [DONE]', b'data:[DONE]'),
                'missing terminal SSE DONE or trailing bytes')
        for frame in frames:
            if frame in (b':', b': '):
                continue
            require(frame.startswith(b'data:') and b'\n' not in frame and b'\r' not in frame,
                    'unexpected SSE event')
            yield _json(frame[5:].decode('utf-8'))


def _messages(raw, stream):
    if stream:
        events = _Events()
        parser = StreamFraming(events)
        parser.feed(raw)
        parser.finish()
        yield from events.messages()
    else:
        head, separator, body = raw.partition(b'\r\n\r\n')
        require(separator and len(head) <= 65536, 'bad unary headers')
        status, headers = _headers(head)
        require(status.startswith('HTTP/1.1 200 ') and _length(headers) == len(body)
                and 'transfer-encoding' not in headers and headers.get('content-encoding', 'identity') == 'identity'
                and headers.get('content-type', '').split(';')[0] == 'application/json', 'bad unary framing')
        yield _json(body.decode('utf-8'))


def _calls(fragments):
    # Keep argument *bytes* as well as parsed values: reformatting is a zero-dose change.
    raw = []
    for part in fragments:
        index = part.get('index')
        require(type(index) is int and index in (len(raw), len(raw) - 1) and index >= 0, 'bad call order')
        function = part.get('function')
        require(isinstance(function, dict) and function.keys() <= {'name', 'arguments'}, 'bad call body')
        if index == len(raw):
            require(set(part) == {'index', 'id', 'type', 'function'} and isinstance(part['id'], str)
                    and part['id'].strip() and isinstance(function.get('name'), str) and function['name'].strip(),
                    'missing tool head')
            raw.append([])
        else:
            require(set(part) == {'index', 'function'} and set(function) == {'arguments'}, 'duplicate tool head')
        raw[index].append(function.get('arguments', ''))
    calls = assemble_calls(fragments)
    for call, pieces in zip(calls, raw):
        encode(call['arguments'])
        call['raw_arguments'] = ''.join(pieces)
    return calls


def decode(raw, body):
    return _decode(raw, body)[0]


def _decode(raw, body):
    stream = body['stream']
    identity = finish = None
    content, fragments = [], []
    for event in _messages(raw, stream):
        require(finish is None and 'error' not in event and event.get('model') == body['model']
                and event.get('object') == ('chat.completion.chunk' if stream else 'chat.completion'),
                'unexpected response model, object or event after finish')
        current = (event.get('id'), event.get('created'), event.get('system_fingerprint'))
        require(isinstance(current[0], str) and current[0].strip() and type(current[1]) is int
                and current[1] >= 0 and (current[2] is None or isinstance(current[2], str) and current[2])
                and identity in (None, current), 'invalid or changing response identity')
        require(isinstance(event['choices'], list), 'invalid choices')
        choice, = event['choices']
        channel = 'delta' if stream else 'message'
        require(isinstance(choice, dict) and choice.keys() <= {channel, 'finish_reason', 'index', 'logprobs'}
                and type(choice['index']) is int and choice['index'] == 0 and choice.get('logprobs') is None,
                'invalid choice')
        message = choice[channel]
        require(isinstance(message, dict) and message.keys() <= {'role', 'content', 'tool_calls', 'reasoning_content'}
                and message.get('role') == ('assistant' if identity is None else None)
                and message.get('reasoning_content') in (None, ''), 'invalid assistant or thinking enabled')
        finish = choice.get('finish_reason')
        if stream:
            if identity is None:
                require(message == {'role': 'assistant'} and finish is None, 'missing opening role')
            elif finish is not None:
                require(not message, 'nonempty terminal delta')
            else:
                require(set(message) in ({'content'}, {'tool_calls'}), 'invalid semantic delta')
        identity = current
        text = message.get('content')
        require(isinstance(text, str) or (text is None and (not stream or 'content' not in message)), 'invalid content')
        content.append(text or '')
        parts = message.get('tool_calls')
        if parts is not None or stream and 'tool_calls' in message:
            require(isinstance(parts, list) and parts, 'invalid tool channel')
            for i, part in enumerate(parts):
                require(isinstance(part, dict) and (stream or 'index' not in part), 'bad tool object')
                fragments.append(part if stream else dict(part, index=i))
        usage = event.get('usage')
        require((finish is None) == (usage is None), 'usage must accompany the finish choice')
    require(finish in ('stop', 'length', 'tool_calls') and (finish == 'tool_calls') == bool(fragments),
            'bad finish reason or missing tool calls')
    p, cached, n = usage_counts(usage)
    details = usage.get('completion_tokens_details', {'reasoning_tokens': 0})
    require(type(usage['total_tokens']) is int and p > 0 and 0 < n <= body['max_tokens']
            and type(details['reasoning_tokens']) is int and details['reasoning_tokens'] == 0,
            'invalid token counts or thinking enabled')
    return dict(response_id=identity[0], fingerprint=identity[2], prompt_tokens=p, cached_tokens=cached,
                completion_tokens=n, finish=finish, content=''.join(content), calls=_calls(fragments)), usage


def _read(directory):
    require(not directory.is_symlink() and {f.name for f in directory.iterdir()} == set(FILES),
            'unexpected wire inventory')
    files = {name: safe_bytes(directory, name, MAX_BYTES) for name in FILES}
    return files, {name: sha256(data).hexdigest() for name, data in files.items()}


def replay(directory, port, body, hashes):
    files, actual = _read(directory)
    require(actual == hashes, 'changed wire evidence')
    reply, _, record = _transaction(files, port, body, actual)
    return reply, record['started_ns'], record['finished_ns']


def read_unary_text(directory, body, port=None):
    """Replay G6 text with the same request, framing, usage and clock checks as F2."""
    require(body['stream'] is False, 'expected unary request')
    files, hashes = _read(directory)
    if port is None:
        match = re.search(rb'\r\nHost: 127\.0\.0\.1:([0-9]{4,5})\r\n', files['request.http'])
        require(match and 1024 <= int(match[1]) <= 65535, 'invalid loopback port')
        port = int(match[1])
    parsed, usage, record = _transaction(files, port, body, hashes)
    require(not parsed['calls'] and parsed['finish'] == 'stop', 'expected completed text')
    # _decode rejects reasoning and validates the response model against the request.
    reply = dict(response_id=parsed['response_id'], model=body['model'], usage=usage, wire='unary',
                 content=parsed['content'], finish_reason=parsed['finish'], calls=parsed['calls'],
                 reasoning='', tool_fragments=[])
    record.update(request_sha256=hashes['request.http'], response_sha256=hashes['response.http'])
    return body, reply, record


def _transaction(files, port, body, hashes):
    payload = encode(body)
    request = (f'POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n'
               f'Content-Length: {len(payload)}\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n').encode()
    require(files['request.http'] == request + payload, 'request, model or settings drift')
    record = _json(files['transport.json'])
    require(record.get('complete') is True and 'error' not in record and record['route'] == ROUTE,
            'failed transaction')
    if body['stream']:
        require(record['request_sha256'] == hashes['request.http'] and record['response_sha256'] == hashes['response.http'],
                'stream hash mismatch')
    else:
        require(record['http_status'] == 200, 'failed unary transaction')
    start, previous, end = (record[k] for k in ('started_ns', 'send_finished_ns', 'finished_ns'))
    require(all(type(t) is int for t in (start, previous, end)) and 0 <= start <= previous <= end, 'bad clock')
    total = 0
    for size, ns in record['reads']:
        require(type(size) is type(ns) is int and 0 < size <= 65536 and previous <= ns <= end, 'invalid read ledger')
        total += size
        previous = ns
    require(total == len(files['response.http']), 'unaccounted response bytes')
    reply, usage = _decode(files['response.http'], body)
    return reply, usage, record

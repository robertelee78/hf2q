#!/usr/bin/env python3
"""ADR-066 G6: one real Flash-1017 retrieval, not a B6 timing comparison.

python3 scripts/adr066_replay/long_retrieval.py --size 512K --port PORT \
    --model SERVED_ID --trace TRACE_JSONL --output NEW_DIR [--timeout SECONDS]

Use --size 1M in a separate invocation, or --size small (4K wiring proof only).
The context includes a 64-token output reserve. No server is started or stopped.
Use an isolated, pre-launched hf2q on 127.0.0.1, with HF2Q_DEEPSEEK_OMP_TRACE
set to the same absolute TRACE_JSONL in a private directory. No other requests
may run during capture. Keep NEW_DIR private: it retains the full HTTP exchange,
monotonic read ledger and server token witness. The operator binds the served ID
to the artifact and records host/launch evidence separately.
"""
import argparse
from functools import cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_reference_wire import digest, encode, usage_counts
from deepseek_omp_cache import Trace, token_hash
from deepseek_omp_wire import MAX_BYTES, ROUTE, StreamFraming, read_stream
from verify_adr066_reference_lock import require

CONTEXTS = {'small': 4096, '512K': 524288, '1M': 1048576}
OUTPUT = 64
TOKENIZER = Path(__file__).resolve().parents[2] / 'tests/fixtures/deepseek41/tokenizer.json.gz'
TOKENIZER_SHA256 = 'c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b'
CITIES = 'London Tokyo Delhi Berlin Rome Denver Boston Paris Madrid Moscow Sydney Miami Chicago Seattle Dallas Austin'.split()
COLORS = 'red white blue black yellow green gold silver'.split()
GOODS = 'boxes bags cups books maps lamps plates keys tools cards files chairs shirts pens toys flags'.split()


def vocabulary():
    raw = gzip.decompress(TOKENIZER.read_bytes())
    require(sha256(raw).hexdigest() == TOKENIZER_SHA256, 'wrong Flash-1017 tokenizer fixture')
    source = json.loads(raw)
    return source['model']['vocab'], {t['content']: t['id'] for t in source['added_tokens']}


# Only these isolated pretokens are used. Flash-1017 splits numbers BEFORE
# words, so the blank before a number is its own atom; a period + LF is one.
# Each atom is one pinned BPE entry. We additionally require exact agreement
# with every native token, not just the requested/observed counts.
ATOM = re.compile(r' ?[A-Za-z]+|[0-9]{1,3}| |\.\n?|,')


def prompt(size, vocab, controls):
    target = CONTEXTS[size] - OUTPUT
    ids = [controls['<｜begin▁of▁sentence｜>'], controls['<｜User｜>']]
    lines = []

    @cache
    def atom_id(piece):
        return vocab[piece.replace(' ', 'Ġ').replace('\n', 'Ċ')]

    def append(line):
        pieces = ATOM.findall(line)
        require(''.join(pieces) == line, 'unaccounted prompt bytes')
        lines.append(line)
        ids.extend(map(atom_id, pieces))

    def fill_until(position):
        # 14 atoms per stock record. Add one adjective to each of the first
        # remainder records, so neither the last record nor a needle is cut.
        rows, extra = divmod(position - len(ids), 14)
        require(rows >= extra, 'not enough space for complete records')
        for i in range(rows):
            data = sha256(f'G6/{size}/stock/{len(lines)}'.encode()).digest()
            city, color, item = CITIES[data[0] % 16], COLORS[data[1] % 8], GOODS[data[2] % 16]
            units = int.from_bytes(data[3:5], 'big') % 900 + 100
            room = int.from_bytes(data[5:7], 'big') % 900 + 100
            adjective = 'new ' if i < extra else ''
            append(f'In {city} the {color} team moved {units} {adjective}{item} into room {room}.\n')
        require(len(ids) == position, 'stock record token drift')

    append('Read the records and find the three secret codes.\n')
    needles = {}
    for depth, name in ((10, 'River'), (50, 'Forest'), (90, 'Lake')):
        fill_until(target * depth // 100)
        key = sha256(f'G6/{size}/code/{name}'.encode()).digest()
        code = str(100000000 + int.from_bytes(key[:8], 'big') % 900000000)
        needles[name] = {'start_token': len(ids), 'code': code}
        append(f'The secret code for {name} is {code}.\n')
    question = ('Return only the secret codes for Forest, Lake, and River in that order '
                'with a single space between codes.')
    fill_until(target - len(ATOM.findall(question)) - 2)
    append(question)
    ids.extend((controls['<｜Assistant｜>'], controls['</think>']))
    text = ''.join(lines)
    codes = [needles[name]['code'] for name in ('Forest', 'Lake', 'River')]
    answer = ' '.join(codes)
    require(len(ids) == target and len(set(codes)) == 3 and answer not in text
            and all(text.count(code) == 1 for code in codes), 'invalid retrieval construction')
    return text, ids, needles, answer


def capture(port, body, directory, timeout):
    """E6 direct-wire format with a long-prefill deadline; replay via read_stream."""
    directory.mkdir()
    payload = encode(body)
    require(len(payload) <= 8 * 1024 * 1024, 'exceeds hf2q request body limit')
    request = (f'POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n'
               f'Content-Length: {len(payload)}\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n').encode() + payload
    (directory / 'request.http').write_bytes(request)
    record = {'route': ROUTE, 'request_sha256': sha256(request).hexdigest(), 'reads': [], 'complete': False}
    framing = StreamFraming()
    response_hash = sha256()
    try:
        with (directory / 'response.http').open('xb') as raw, socket.create_connection(('127.0.0.1', port), 10) as sock:
            record['started_ns'] = time.monotonic_ns()
            deadline = time.monotonic() + timeout
            sock.sendall(request)
            record['send_finished_ns'] = time.monotonic_ns()
            while not framing.framed:
                remaining = deadline - time.monotonic()
                require(remaining > 0, 'stream deadline exceeded')
                sock.settimeout(remaining)
                block = sock.recv(65536)
                received = time.monotonic_ns()
                require(block, 'truncated HTTP stream')
                raw.write(block)
                response_hash.update(block)
                record['reads'].append([len(block), received])
                require(raw.tell() <= MAX_BYTES, 'oversized HTTP stream')
                framing.feed(block, received)
            record['complete'] = True
    finally:
        record.update(finished_ns=time.monotonic_ns(), response_sha256=response_hash.hexdigest())
        (directory / 'transport.json').write_bytes(encode(record))


def verify(reply, ids, witness, prefill, answer, vocab):
    """Bind the E6-validated SSE to this exact input and the committed answer."""
    p, cached, n = usage_counts(reply['usage'])
    require(p == len(ids) and 0 < n <= OUTPUT, 'wrong prompt length or completion budget')
    require(reply['finish_reason'] == 'stop' and not reply['reasoning'] and not reply['tool_fragments'],
            'truncated or non-text answer')
    require(witness['response_id'] == reply['response_id'] and witness['prompt_token_ids'] == ids,
            'wrong response or rendered prompt')
    require(prefill and prefill[-1]['processed_tokens'] == prefill[-1]['prompt_tokens'] == p
            and prefill[-1]['cached_tokens'] == witness['cached_tokens'] == cached,
            'incomplete prefill or wrong cache count')
    action = witness['cache_action']
    require((action in ('live', 'recovery-anchor') if cached else action == 'reset')
            and witness['restored_sha256'] == token_hash(ids[:cached]), 'wrong restored prefix')
    # Chat mode, no stop strings: the EOS prediction is not included in usage
    # or KV, and each preceding visible token must have been committed.
    committed = witness['committed_token_ids']
    require(len(committed) == p + n and committed[:p] == ids, 'wrong committed ledger')
    require(reply['content'].strip() == answer, 'incorrect retrieval or prompt echo')
    suffix = committed[p:]
    wanted = set(suffix)
    pieces = {i: piece for piece, i in vocab.items() if i in wanted}
    decoded = ''.join(pieces[i] for i in suffix).replace('Ġ', ' ').replace('Ċ', '\n')
    require(decoded.strip() == answer, 'committed tokens differ from the streamed answer')
    return {'action': action, 'cached_tokens': cached, 'restored_sha256': witness['restored_sha256'],
            'fingerprint': witness['fingerprint'], 'prefill_transactions': len(prefill)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--size', choices=CONTEXTS, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--port', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--trace', required=True, type=Path)
    parser.add_argument('--timeout', type=int, default=21600, help='request deadline in seconds')
    args = parser.parse_args()
    require(1024 <= args.port <= 65535 and args.timeout > 0 and args.trace.is_absolute(),
            'expected private port, positive timeout and absolute trace path')
    vocab, controls = vocabulary()
    text, ids, needles, answer = prompt(args.size, vocab, controls)
    body = {'model': args.model, 'messages': [{'role': 'user', 'content': text}],
            'stream': True, 'stream_options': {'include_usage': True}, 'temperature': 0, 'seed': 0,
            'hf2q_enable_thinking': False, 'hf2q_overflow_policy': 'reject', 'max_tokens': OUTPUT}
    root = args.output
    root.mkdir(mode=0o700)
    plan = {'schema': 'hf2q.adr066-long-retrieval.v1', 'size': args.size,
            'scope': 'small-scale only' if args.size == 'small' else 'G6 single-context retrieval only',
            'context': CONTEXTS[args.size], 'prompt_tokens': len(ids), 'output_budget': OUTPUT,
            'prompt_ids_le_u32_sha256': token_hash(ids), 'tokenizer_sha256': TOKENIZER_SHA256,
            'needles': needles, 'expected_content': answer, 'timeout_s': args.timeout,
            'timing_scope': 'diagnostic only, not B6; pre-send to read completing first semantic SSE event'}
    (root / 'plan.json').write_bytes(encode(plan) + b'\n')
    wire = root / 'wire'
    trace = Trace(args.trace, root / 'witness.jsonl')
    capture(args.port, body, wire, args.timeout)
    request, reply, record = read_stream(wire)
    require(request == body, 'wire request differs from plan')
    key = reply['response_id']
    rows, transactions = trace.completed({key})
    evidence = verify(reply, ids, rows[key], transactions[key], answer, vocab)
    result = {**plan, 'passed': True, 'response': reply, 'cache': evidence,
              'request_sha256': record['request_sha256'], 'response_sha256': record['response_sha256'],
              'transport_sha256': digest(wire / 'transport.json'), 'witness_sha256': digest(trace.output)}
    (root / 'result.json').write_bytes(encode(result) + b'\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

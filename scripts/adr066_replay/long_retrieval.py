#!/usr/bin/env python3
"""ADR-066 G6: Flash-1214 retrieval and prefix isolation, not a B6 speed run.

With an isolated loopback hf2q and HF2Q_DEEPSEEK_OMP_TRACE=/absolute/path:
  python3 scripts/adr066_replay/long_retrieval.py --size 512K --model ID \
      --trace /absolute/path --port PORT --output NEW_PRIVATE_DIR
Repeat with --size 1M. To revalidate without a server, replace --trace, --port
and --output with --replay DIR. The operator binds the model, binary, host
and launch settings separately. Keep wire bytes and token ledgers private.

Default: four simultaneous distinct prompts and four follow-ups in a different
answer order. --clients 1 is a separate single cold control. small and 64K are
short diagnostics only. The size includes the answer reserve.
For non-streamed block verification, also set HF2Q_DEEPSEEK_OMP_TRACE_UNARY=1
on the server and use --unary on both capture and replay. Check server
proposal counts separately. Leave unary tracing off for the E6 stream ledger.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_reference_task_validate import loads
from adr066_reference_wire import digest, encode, exchange, usage_counts
from adr066_replay.glp_panel_wire import read_unary_text
from deepseek_omp_cache import Trace, direct_stream, record_witness, token_hash
from deepseek_omp_wire import MAX_BYTES, ROUTE, read_stream
from verify_adr066_reference_lock import require

CONTEXTS = {'small': 4096, '64K': 65536, '512K': 524288, '1M': 1048576}
OUTPUT = 64
TOKENIZER = Path(__file__).resolve().parents[2] / 'tests/fixtures/deepseek41/tokenizer.json.gz'
TOKENIZER_SHA256 = 'c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b'
CITIES = 'London Tokyo Delhi Berlin Rome Denver Boston Paris Madrid Moscow Sydney Miami Chicago Seattle Dallas Austin'.split()
COLORS = 'red white blue black yellow green gold silver'.split()
GOODS = 'boxes bags cups books maps lamps plates keys tools cards files chairs shirts pens toys flags'.split()


def vocabulary():
    raw = gzip.decompress(TOKENIZER.read_bytes())
    require(sha256(raw).hexdigest() == TOKENIZER_SHA256, 'wrong Flash-1214 tokenizer fixture')
    source = json.loads(raw)
    return source['model']['vocab'], {t['content']: t['id'] for t in source['added_tokens']}


# Only these isolated pretokens are used. Flash-1214 splits numbers BEFORE
# words, so the blank before a number is its own atom; a period + LF is one.
# Each atom is one pinned BPE entry. We additionally require exact agreement
# with every native token, not just the requested/observed counts.
ATOM = re.compile(r' ?[A-Za-z]+|[0-9]{1,3}| |\.\n?|,')
FOLLOW_UP = 'Now give the codes for River, Lake, Forest, in that order. Codes only, separated by one space.'


def atoms(text, vocab):
    pieces = ATOM.findall(text)
    require(''.join(pieces) == text, 'unaccounted prompt bytes')
    return [vocab[piece.replace(' ', 'Ġ').replace('\n', 'Ċ')] for piece in pieces]


def prompt(size, vocab, controls, lane=None):
    target = CONTEXTS[size] - OUTPUT
    ids = [controls['<｜begin▁of▁sentence｜>'], controls['<｜User｜>']]
    label = size if lane is None else f'{size}-slot-{lane}'
    lines = []

    def append(line):
        lines.append(line)
        ids.extend(atoms(line, vocab))

    def fill_until(position):
        # 14 atoms per stock record. Add one adjective to each of the first
        # remainder records, so neither the last record nor a needle is cut.
        rows, extra = divmod(position - len(ids), 14)
        require(rows >= extra, 'not enough space for complete records')
        for i in range(rows):
            data = sha256(f'G6/{label}/stock/{len(lines)}'.encode()).digest()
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
        key = sha256(f'G6/{label}/code/{name}'.encode()).digest()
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


def plan(size, model, lane, vocab, controls, previous, *, unary=False):
    text, ids, needles, answer = prompt(size, vocab, controls, lane)
    messages = [{'role': 'user', 'content': text}]
    if previous is not None:
        require(previous['response']['content'] == answer, 'previous response differs')
        messages.extend([{'role': 'assistant', 'content': answer}, {'role': 'user', 'content': FOLLOW_UP}])
        ids.extend(atoms(answer, vocab))
        require(token_hash(ids) == previous['committed_sha256'], 'follow-up is not an exact append')
        ids.extend((controls['<｜end▁of▁sentence｜>'], controls['<｜User｜>']))
        ids.extend(atoms(FOLLOW_UP, vocab))
        ids.extend((controls['<｜Assistant｜>'], controls['</think>']))
        answer = ' '.join(reversed(answer.split()))
    budget = CONTEXTS[size] - len(ids)
    require(len(atoms(answer, vocab)) < budget <= OUTPUT, 'invalid answer reserve')
    body = {'model': model, 'messages': messages, 'stream': not unary}
    if not unary:
        body['stream_options'] = {'include_usage': True}
    body.update(temperature=0, seed=0, hf2q_enable_thinking=False, hf2q_overflow_policy='reject', max_tokens=budget)
    require(len(encode(body)) <= 8 * 1024 * 1024, 'exceeds hf2q request body limit')
    return body, ids, needles, answer


def verify(reply, ids, witness, prefill, answer, vocab, previous=None):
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
    restored = witness['restored_sha256']
    if previous is None:
        require(not cached and action == 'reset' and restored == token_hash([]), 'cold request reused state')
    else:
        require(action == 'live' and cached == previous['committed_tokens']
                and restored == previous['committed_sha256'] == token_hash(ids[:cached])
                and witness['fingerprint'] == previous['fingerprint'], 'wrong restored prefix or fingerprint')
    # No stop strings or thinking. EOS is not part of usage or committed KV.
    require(reply['content'] == answer, 'incorrect retrieval or prompt echo')
    committed = witness['committed_token_ids']
    expected = atoms(answer, vocab)
    require(len(committed) == p + n and committed[p:] == expected
            and all(a == b for a, b in zip(ids, committed)),
            'wrong committed tokens')
    return {'action': action, 'cached_tokens': cached, 'restored_sha256': restored,
            'fingerprint': witness['fingerprint'], 'prefill_transactions': len(prefill),
            'committed_tokens': len(committed), 'committed_sha256': token_hash(committed)}


def replay_group(lines, ids):
    rows, transactions = {}, {key: [] for key in ids}
    for line in lines:
        require(line.endswith(b'\n'), 'truncated token witness')
        record_witness(loads(line), rows, transactions)
        if rows.keys() == ids:
            return rows, transactions
    raise ValueError('missing committed token ledger')


def group(args, root, vocab, controls, previous, trace, lines):
    warm = bool(previous)
    lanes = range(args.clients)
    cases = [plan(args.size, args.model, i if args.clients == 4 else None, vocab, controls,
                  previous[i] if warm else None, unary=args.unary) for i in lanes]
    require(len({code for _, _, _, text in cases for code in text.split()}) == 3 * args.clients,
            'codes not unique across lanes')
    paths = [root / (f'wire-{int(warm)}-{i}' if args.clients == 4 else 'wire') for i in lanes]
    if trace is not None:
        barrier = threading.Barrier(args.clients)

        def send(i):
            if args.unary:
                exchange(args.port, ROUTE, cases[i][0], paths[i], args.timeout, MAX_BYTES, barrier=barrier)
            else:
                barrier.wait(timeout=30)
                direct_stream(args.port, cases[i][0], paths[i], timeout=args.timeout)

        with ThreadPoolExecutor(max_workers=args.clients) as workers:
            list(workers.map(send, lanes))
    captures = [read_unary_text(paths[i], cases[i][0], args.port) if args.unary else read_stream(paths[i])
                for i in lanes]
    ids = {reply['response_id'] for _, reply, _ in captures}
    require(len(ids) == args.clients and ids.isdisjoint(v['response']['response_id'] for v in previous),
            'duplicate response ID')
    require(max(t['send_finished_ns'] for _, _, t in captures) < min(t['finished_ns'] for _, _, t in captures),
            'requests did not overlap')
    if warm:
        require(max(v['finished_ns'] for v in previous) <= min(t['started_ns'] for _, _, t in captures),
                'follow-up predates the cold answer')
    rows, transactions = trace.completed(ids) if trace is not None else replay_group(lines, ids)
    results = []
    for i, (request, reply, record) in enumerate(captures):
        body, expected, needles, answer = cases[i]
        require(request == body, 'wire request differs from plan')
        key = reply['response_id']
        evidence = verify(reply, expected, rows[key], transactions[key], answer, vocab, previous[i] if warm else None)
        results.append({**evidence, 'lane': i, 'warm': warm, 'response': reply, 'needles': needles,
                        'prompt_sha256': token_hash(expected), 'request_sha256': record['request_sha256'],
                        'response_sha256': record['response_sha256'], 'started_ns': record['started_ns'],
                        'finished_ns': record['finished_ns'], 'transport_sha256': digest(paths[i] / 'transport.json')})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--size', choices=CONTEXTS, required=True)
    parser.add_argument('--clients', choices=(1, 4), type=int, default=4)
    parser.add_argument('--unary', action='store_true', help='capture or replay non-streamed text')
    parser.add_argument('--model', required=True)
    parser.add_argument('--port', type=int)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--timeout', type=int, default=7200, help='request deadline in seconds')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path)
    mode.add_argument('--replay', type=Path)
    args = parser.parse_args()
    root = args.output or args.replay
    witness = root / ('witnesses.jsonl' if args.clients == 4 else 'witness.jsonl')
    trace = None
    if args.output:
        require(args.port and 1024 <= args.port <= 65535 and args.timeout > 0
                and args.trace and args.trace.is_absolute(), 'expected private port, positive timeout and absolute trace')
        require(args.trace.resolve() != witness.resolve(), 'trace and output witness must be separate')
        root.mkdir(mode=0o700)
        trace = Trace(args.trace, witness)
    else:
        require(args.port is None and args.trace is None, 'replay never uses a server')
    vocab, controls = vocabulary()
    with (nullcontext() if trace else witness.open('rb')) as lines:
        cold = group(args, root, vocab, controls, [], trace, lines)
        warm = group(args, root, vocab, controls, cold, trace, lines) if args.clients == 4 else []
        if lines is not None:
            require(not lines.read(1), 'extra token witnesses')
    result = {'schema': 'hf2q.adr066-long-retrieval.v2', 'size': args.size, 'clients': args.clients,
              'scope': 'retrieval only, not B6', 'tokenizer_sha256': TOKENIZER_SHA256,
              'witness_sha256': digest(witness), 'requests': cold + warm}
    if args.output:
        (root / 'result.json').write_bytes(encode(result) + b'\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

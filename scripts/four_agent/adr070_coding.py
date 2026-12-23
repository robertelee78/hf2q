#!/usr/bin/env python3
"""Freeze unpadded Inkling coding inputs and native reference continuations.

Seven canonical requests, then the first turn of every held-out instance.
Replaying requests.jsonl tests next-turn behavior, not completion of a coding
session. The final report requires readers; no canned prose is teacher-forced.
For held-out instances, bind the expected first read, never the canonical
fixture's tool result, source code or hidden tests. The live task remains
responsible for running its own tools and checking the workspace.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import adr070_gates as gates
from adr070_retrieval import GOLDEN, SEAL, digest, packed, render, tokenizer
import coding_instances

CANON = 'scripts/four_agent/fixtures/canonical-coding-requests.json'
BUDGET = 4096


def requests(canonical):
    for i, entry in enumerate(canonical):
        body = entry['request']
        expected = None
        if i + 1 < len(canonical):
            successor = canonical[i+1]['request']['messages']
            gates.require(successor[:-2] == body['messages'], 'not an append-only canonical turn')
            expected, result = successor[-2:]
            call, = expected['tool_calls']
            gates.require(result['role'] == 'tool' and result['tool_call_id'] == call['id'], 'wrong call result')
        yield body, expected, dict(turn=entry['id'])
    first = canonical[0]['request']
    first_read = canonical[1]['request']['messages'][-2]
    function = first_read['tool_calls'][0]['function']
    gates.require(function['name'] == 'read_file' and json.loads(function['arguments']) == {'path':'src/ports.rs'},
                  'unmatched first read')
    table, identity = coding_instances.load()
    for row in table:
        workload = coding_instances.Workload(row, identity)
        messages = [*first['messages'][:-1], dict(role='user', content=workload.user)]
        yield dict(first, messages=messages), first_read, workload.binding()


def prepare(args):
    plan = gates.load(SEAL)
    target = plan['control']['target']
    tok, identity = tokenizer(args.h, plan)
    level = render.effort(args.effort)

    def encode(messages, tools=(), effort=None):
        spans = render.spans(render.canonicalize(messages), tools, level=effort)
        return render.encode(spans, lambda s: tok.encode(s, add_special_tokens=False).ids)

    golden = json.loads((gates.ROOT / GOLDEN).read_bytes())
    gates.require(encode([dict(role='user', content='Hi')], effort=level) == golden['effort'][args.effort],
                  'wrong B2 renderer')
    canonical = json.loads((gates.ROOT / CANON).read_bytes())
    out = args.out.resolve()
    gates.require(not any(out.is_relative_to(p.resolve()) for p in (gates.ROOT, args.h)), 'use new external output')
    out.mkdir(parents=True)
    names = ('requests.jsonl', 'ids.jsonl', 'receipts.jsonl')
    hashes = [sha256() for _ in names]
    count = tokens = 0
    previous = []
    seen = set()
    with ExitStack() as stack:
        streams = [stack.enter_context((out / name).open('xb')) for name in names]
        for row, (original, expected, binding) in enumerate(requests(canonical)):
            body = dict(original, model=target.split('@')[0], reasoning_effort=args.effort,
                        max_completion_tokens=BUDGET, stream=args.stream, temperature=0)
            if args.stream:
                body['stream_options'] = {'include_usage': True}
            prompt = encode(body['messages'], body['tools'], level)
            answer = encode([expected]) if expected else []
            request = packed(body)
            ids = packed(dict(row=row, prompt_ids=prompt, answer_ids=answer))
            key = digest(packed(prompt))
            gates.require(key not in seen and len(prompt) + BUDGET <= 8192, 'repeated or oversized prompt')
            seen.add(key)
            gates.require(prompt[:len(previous)] == previous, 'native continuation mismatch')
            record = dict(row=row, panel='coding', **binding, request_sha256=digest(request), ids_sha256=digest(ids),
                          expected_assistant=expected, prompt_tokens=len(prompt), prime_tokens=len(previous),
                          context=8192, assessment='exact next tool' if expected else 'independent readers')
            previous = prompt + answer if 'turn' in binding and expected else []
            for stream, hasher, data in zip(streams, hashes, (request, ids, packed(record)), strict=True):
                stream.write(data + b'\n')
                hasher.update(data + b'\n')
            tokens += len(prompt)
            count += 1
    gates.require(len(canonical) == 7 and count == 31 and tokens >= 4096, 'incomplete coding panel')
    manifest = dict(schema='hf2q.adr070.coding.inputs.v1', target=target, rows=count, prompt_tokens=tokens,
                    seal=SEAL, tokenizer_sha256=identity, effort=args.effort, stream=args.stream,
                    inputs={name: plan['inputs_sha256'][name] for name in (CANON, GOLDEN,
                            'scripts/four_agent/fixtures/coding-instances.json')},
                    code={path.name:digest(path.read_bytes()) for path in map(Path, (
                        __file__, coding_instances.__file__, render.__file__, Path(__file__).with_name('adr070_retrieval.py')))},
                    files_sha256={name:h.hexdigest() for name, h in zip(names, hashes, strict=True)})
    data = packed(manifest) + b'\n'
    with (out / 'manifest.json').open('xb') as stream:
        stream.write(data)
    print(f'{digest(data)}  {out / "manifest.json"} ({count} requests, {tokens} prompt tokens)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--effort', choices=('none', 'high'), required=True)
    parser.add_argument('--stream', action='store_true')
    prepare(parser.parse_args())

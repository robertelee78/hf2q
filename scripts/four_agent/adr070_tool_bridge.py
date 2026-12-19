#!/usr/bin/env python3
"""Freeze independent, unpadded ADR-070 text tool-bridge probes, not a gate result.

Replay requests.jsonl as bare chat bodies. Join zero-based rows to ids.jsonl
and receipts.jsonl; row hashes exclude LF. Prime each prompt independently up
to prime_tokens for append/restore. answer_ids encode just the requested native
calls and end of sampling, not a prediction of reasoning. Compare ordered names
and parsed argument objects; never dispatch a replay or treat it as a live task.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

import adr070_gates as gates
from adr070_retrieval import GOLDEN, PAYLOAD, RESERVE, SEAL, digest, packed, render, tokenizer

CANON = 'scripts/four_agent/fixtures/canonical-coding-requests.json'
CONTEXT = 2048


def user(text):
    return dict(role='user', content=text)


def assistant(prior, *calls):
    return dict(role='assistant', tool_calls=[
        dict(id=f'functions.{name}:{i}', type='function',
             function=dict(name=name, arguments=render.compact(args, sort_keys=True)))
        for i, (name, args) in enumerate(calls, prior)])


def case(label, messages, tools, choice, *calls):
    prior = sum(len(m.get('tool_calls', ())) for m in messages)
    if choice == 'named':
        (name, _), = calls
        choice = dict(type='function', function=dict(name=name))
    body = dict(messages=messages, tools=tools, tool_choice=choice, parallel_tool_calls=len(calls) > 1)
    return label, body, assistant(prior, *calls)


def b2_cases(golden):
    # Keep the entire B2 history, including nested arguments, thinking, literal
    # controls and b-before-a results. "Fix ..." alone has no unique answer.
    history, tools = golden['messages'], golden['tools']
    read, stat = history[2]['tool_calls']
    path = json.loads(read['function']['arguments'])['path']
    checked = json.loads(stat['function']['arguments'])['path']
    yield case('b2-read-checked', [*history, user(
        'Call read once on the path just checked by stat. Pass only path.')], tools, 'auto',
        ('read', dict(path=checked)))
    yield case('b2-stat-quoted', [*history, user(
        'Now call stat with only the path from the read call. Keep its newline, quotes and literal delimiters.')],
        tools, 'named', ('stat', dict(path=path)))
    yield case('b2-parallel', [history[0], user(
        f'Issue exactly two calls in this order: stat on {render.compact(path)}, then read on '
        f'{render.compact(checked)}. These are JSON strings. Use only the path argument in each.')],
        tools, 'required', ('stat', dict(path=path)), ('read', dict(path=checked)))


def protocol_cases(golden):
    # S2 read/replace_line consumer and extensions sourced from B2 parser data.
    def tool(name, description, **fields):
        properties = {key: dict(type=value) for key, value in fields.items()}
        schema = dict(type='object', properties=properties, required=list(fields), additionalProperties=False)
        return dict(type='function', function=dict(name=name, description=description, parameters=schema))

    tools = [tool('read_file', 'Read a source file', path='string'),
             tool('replace_line', 'Change one source line in the file', path='string', line='integer', code='string')]
    yield case('s2-read', [user('Use read_file once on src/main.rs. Do not answer in text.')], tools, 'auto',
               ('read_file', dict(path='src/main.rs')))
    files = ('src/rule.py', 'tests/test_rule.py')
    reads = [('read_file', dict(path=path)) for path in files]
    opening = user('Call read_file twice in parallel to read src/rule.py and tests/test_rule.py in that order. '
                   'No other calls.')
    yield case('s2-parallel', [opening], tools, 'required', *reads)
    pair = assistant(0, *reads)
    first, second = pair['tool_calls']
    code = '    return n < 7\n'
    history = [opening, pair,
               dict(role='tool', tool_call_id=second['id'], content='assert not ok(7)\n'),
               dict(role='tool', tool_call_id=first['id'], content='def ok(n):\n    return n <= 7\n'),
               user('Use replace_line on src/rule.py line 2. Exact code, including newline: ' + render.compact(code))]
    yield case('s2-reverse-edit', history, tools, 'named', ('replace_line', dict(path=files[0], line=2, code=code)))

    # Restore corrupted transcript lines from actual parser records. Both
    # results are strings; only the matching record supplies the replacement.
    for label, choice, field in [('utf8', 'auto', 'messages'), ('literal', 'required', 'chunks')]:
        path = f'fixtures/{label}.json'
        saved = f'archive/{label}.json'
        pair = assistant(0, ('read_file', dict(path=saved)), ('read_file', dict(path=path)))
        first, second = pair['tool_calls']
        record = golden['parser'][label]
        keys = ('ids', 'messages', 'counts', 'chunks')
        lines = ['{', *(f'  "{key}":{render.compact(record[key])},' for key in keys), '}']
        lines[-2] = lines[-2].removesuffix(',')
        original = '\n'.join(lines) + '\n'
        index = keys.index(field) + 1
        code = lines[index] + '\n'
        lines[index] = lines[index].replace(render.compact(record[field]), '[]')
        broken = '\n'.join(lines) + '\n'
        history = [user(f'Read {saved} and {path} in parallel. Restore the {field} field in {path} from '
                        f'{saved} with one replace_line call. Copy the complete original line verbatim, '
                        'including indentation, punctuation and final LF. Lines start at 1.'), pair,
                   dict(role='tool', tool_call_id=second['id'], content=broken),
                   dict(role='tool', tool_call_id=first['id'], content=original)]
        yield case(f'b2-restore-{label}', history, tools, choice,
                   ('replace_line', dict(path=path, line=index + 1, code=code)))


def coding_cases(canonical):
    # Only independent operations can be paired. Reuse recorded calls and
    # results (including explicit names), not a fabricated execution trace.
    body = canonical[-1]['request']
    tools = body['tools']
    (system, task, source, initial, tests, rules, write, written,
     run, passed, verify, actual, suite, _) = body['messages']

    def pair(a, b):
        return dict(role='assistant', tool_calls=a['tool_calls'] + b['tool_calls'])

    def invocation(message):
        call, = message['tool_calls']
        fn = call['function']
        return fn['name'], json.loads(fn['arguments'])

    history = [system, task, pair(source, tests), rules, initial]
    patch = invocation(write)
    yield case('ports-reverse-write', [*history, user(
        'Use write_file once for src/ports.rs with this approved content (JSON string): '
        + render.compact(patch[1]['content']))], tools, 'named', patch)
    history.extend([write, written])
    yield case('ports-after-write', [*history, user(
        'Run just the ports test target and re-read src/ports.rs in parallel. Issue run_tests first, '
        'then read_file. No other calls.')], tools, 'required', invocation(run), invocation(verify))
    history.extend([pair(run, verify), actual, passed])
    yield case('ports-double-reverse', [*history, user(
        'If the ports target passed, run_tests with target all. Otherwise run_tests with target ports.')],
        tools, 'auto', invocation(suite))
    yield case('ports-restore', [*history, user(
        'Revert only src/ports.rs. Call write_file once with the exact original content from the first '
        'read_file result for that path, not the later verification read. Do not add a newline.')],
        tools, 'required', ('write_file', dict(path='src/ports.rs', content=initial['content'])))


def prepare(args):
    plan = gates.load(SEAL)
    target = plan['control']['target']
    tok, identity = tokenizer(args.h, plan)
    level = render.effort(args.effort)

    def encode(messages, tools=(), effort=None):
        spans = render.spans(render.canonicalize(messages), tools, level=effort)
        return render.encode(spans, lambda text: tok.encode(text, add_special_tokens=False).ids)

    golden = json.loads((gates.ROOT / GOLDEN).read_bytes())
    gates.require(encode([user('Hi')], effort=level) == golden['effort'][args.effort], 'wrong B2 effort')
    gates.require(encode(golden['messages'], golden['tools'], render.effort()) ==
                  golden['prompt'] + golden['multiple']['ids'] + golden['bridge'], 'wrong B2 bridge')
    canonical = json.loads((gates.ROOT / CANON).read_bytes())
    out = args.out.resolve()
    gates.require(not any(out.is_relative_to(p.resolve()) for p in (gates.ROOT, args.h)), 'use new external output')
    out.mkdir(parents=True)
    names = ('requests.jsonl', 'ids.jsonl', 'receipts.jsonl')
    hashes = [sha256() for _ in names]
    seen = set()
    tokens = 0
    with ExitStack() as stack:
        streams = [stack.enter_context((out / name).open('xb')) for name in names]
        probes = chain(b2_cases(golden), protocol_cases(golden), coding_cases(canonical))
        for row, (label, body, expected) in enumerate(probes):
            body.update(model=target.split('@')[0], reasoning_effort=args.effort,
                        max_tokens=RESERVE, stream=args.stream, temperature=0)
            if args.stream:
                body['stream_options'] = {'include_usage': True}
            prompt = encode(body['messages'], body['tools'], level)
            answer = encode([expected])
            key = digest(packed(prompt))
            gates.require(key not in seen and 128 < len(prompt) <= CONTEXT - RESERVE and len(answer) <= RESERVE,
                          'duplicate prompt or invalid token budget: ' + label)
            seen.add(key)
            request = packed(body)
            ids = packed(dict(row=row, prompt_ids=prompt, answer_ids=answer))
            record = dict(row=row, panel='tool_bridge', case=label, request_sha256=digest(request),
                          ids_sha256=digest(ids), expected_assistant=expected, prompt_tokens=len(prompt),
                          prime_tokens=len(prompt) - 128, context=CONTEXT, completion_reserve=RESERVE,
                          assessment='exact next tool')
            for stream, hasher, data in zip(streams, hashes, (request, ids, packed(record)), strict=True):
                line = data + b'\n'
                stream.write(line)
                hasher.update(line)
            tokens += len(prompt)
    gates.require(tokens >= 4096, 'incomplete tool bridge panel')
    manifest = dict(schema='hf2q.adr070.tool_bridge.inputs.v1', target=target, rows=len(seen), prompt_tokens=tokens,
                    seal=SEAL, tokenizer_sha256=identity, effort=args.effort, stream=args.stream,
                    inputs={name: plan['inputs_sha256'][name] for name in (CANON, GOLDEN, PAYLOAD)},
                    code={path.name: digest(path.read_bytes()) for path in map(Path, (
                        __file__, render.__file__, Path(__file__).with_name('adr070_retrieval.py')))},
                    files_sha256={name: h.hexdigest() for name, h in zip(names, hashes, strict=True)})
    data = packed(manifest) + b'\n'
    with (out / 'manifest.json').open('xb') as stream:
        stream.write(data)
    print(f'{digest(data)}  {out / "manifest.json"} ({len(seen)} requests, {tokens} prompt tokens)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--effort', choices=('none', 'high'), required=True)
    parser.add_argument('--stream', action='store_true')
    prepare(parser.parse_args())

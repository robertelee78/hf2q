#!/usr/bin/env python3
"""Read C3 free branches, NOT teacher-forced predictions or service verdicts.

Use the panel directory, the sealed index and one bound arm. Decode original
IDs with H's tokenizer independently of the S2 parser, then score the actual
answer against the frozen case. Output JSONL, retaining failures and prose for
review. Never dispatch a tool, infer an edit, or count a first read as a task.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

import adr070_gates as gates
from adr070_profiles import read
from adr070_retrieval import SEAL, packed, render, tokenizer

require = gates.require


def parse(text):
    return json.loads(text, object_pairs_hook=render.unique)


def functions(calls):
    seen = set()
    result = []
    for call in calls:
        key = call['id']
        require(isinstance(key, str) and key and key not in seen and call['type'] == 'function', 'bad call identity')
        seen.add(key)
        fn = call['function']
        args = parse(fn['arguments'])
        require(isinstance(args, dict), 'arguments are not an object')
        result.append(dict(name=fn['name'], args=args))
    return result


def decode(tok, ids):
    # S2's generated count excludes EOS. A complete single call may terminate
    # directly at END; both paths must contain whole framed messages.
    index = count = 0
    text, thoughts, calls = [], [], []
    while index < len(ids):
        require(ids[index] == render.ROLE['assistant'], 'unexpected assistant boundary')
        index += 1
        start = index
        while index < len(ids) and ids[index] < render.ROLE['user']:
            index += 1
        author = tok.decode(ids[start:index], skip_special_tokens=False)
        require(index < len(ids), 'missing channel')
        channel = ids[index]
        start = index + 1
        end = ids.index(render.END, start)
        require(all(x < render.ROLE['user'] for x in ids[start:end]), 'control in message body')
        value = tok.decode(ids[start:end], skip_special_tokens=False)
        if channel == render.CALL:
            call = parse(value)
            require(author and call['name'] == author and isinstance(call['args'], dict), 'wrong tool frame')
            calls.append(call)
        else:
            require(not author and channel in (render.TEXT, render.THINK), 'wrong plain channel')
            if channel == render.THINK:
                count += end - start
                thoughts.append(value)
            else:
                text.append(value)
        index = end + 1
    return ''.join(text), ''.join(thoughts), count, calls


def assess(tok, expected, response):
    ids, reason, last = response['ids'], response['finish'], response['terminal']
    require(all(type(x) is int and 0 <= x < 200058 and x != render.EOS for x in ids), 'bad generated IDs')
    require(0 < response['max_tokens'] and len(ids) <= response['max_tokens'] and
            0 <= response['reasoning_tokens'] <= response['budget'], 'invalid usage')
    if reason == 'error':
        require(response['error'] and last is None, 'missing failure')
        return 'decode error'
    require(response['error'] is None and ids, 'inconsistent response')
    if reason == 'length':
        require(len(ids) == response['max_tokens'] and last == ids[-1], 'bad truncation')
        return 'truncated'
    require(last == render.EOS or (last == ids[-1] == render.END and reason == 'tool_calls'), 'missing end')
    text, thinking, count, calls = decode(tok, ids)
    require(text == response['text'] and thinking == response['reasoning'] and count == response['reasoning_tokens']
            and packed(calls) == packed(functions(response['tool_calls'])), 'native ID / S2 disagreement')
    require(reason == ('tool_calls' if calls else 'stop'), 'wrong finish reason')
    if expected.get('assessment') == 'exact next tool':
        wanted = functions(expected['expected_assistant']['tool_calls'])
        return 'match' if not text and packed(calls) == packed(wanted) else 'tool mismatch'
    if calls or not text.strip():
        return 'missing text'
    if expected.get('assessment') == 'independent readers':
        return 'needs readers'
    if expected.get('comparison') == 'json_exact':
        try:
            answer = parse(text)
        except ValueError:
            return 'invalid JSON'
        return 'match' if packed(answer) == packed(expected['expected_answer']) else 'JSON mismatch'
    require(expected.get('comparison', 'trim_exact') == 'trim_exact', 'unknown comparison')
    return 'match' if text.strip() == expected['expected_answer'] else 'text mismatch'


def settings(request, response):
    # The serving request parses temperature and top_p into f32 before widening.
    def f32(value):
        return struct.unpack('<f', struct.pack('<f', value))[0]

    require(response['effort'] == render.effort(request['reasoning_effort'])
            and response['temperature'] == f32(request['temperature'])
            and response['top_p'] == f32(request.get('top_p', 1))
            and response['seed'] == request.get('seed')
            and response['max_tokens'] == request.get('max_completion_tokens', request.get('max_tokens')),
            'free branch used different controls')


def run(args):
    tok, identity = tokenizer(args.h, gates.load(SEAL))
    bound = read(args.arm / 'bound.json', args.bound_sha256)
    capture = read(args.arm / 'capture.json', bound['capture_sha256'])
    index = read(args.index, args.index_sha256)
    require(bound['index_sha256'] == args.index_sha256 and capture['manifest_sha256'] == index['manifest_sha256']
            and capture['gates_sha256'] == index['gates_sha256'] == SEAL and not bound['qualified']
            and all(bound[k] == capture[k] for k in ('profile', 'target', 'panel', 'context', 'rows', 'logits_sha256')),
            'incompatible bindings')
    manifest = read(args.panel / 'manifest.json', index['manifest_sha256'])
    data = (args.panel / 'receipts.jsonl').read_bytes()
    require(sha256(data).hexdigest() == manifest['files_sha256']['receipts.jsonl'], 'changed case authority')
    cases = list(map(json.loads, data.splitlines()))
    data = (args.panel / 'requests.jsonl').read_bytes()
    require(sha256(data).hexdigest() == manifest['files_sha256']['requests.jsonl'], 'changed request authority')
    requests = data.splitlines()
    answers = []
    for item, actual in zip(index['cases'], capture['cases'], strict=True):
        n = item['case']
        expected = cases[n]
        require(n == actual['case'] == expected['row'] and all(
            item[k] == actual[k] == expected[k] for k in ('request_sha256', 'ids_sha256')), 'unmatched response')
        response = actual['free_response']
        require(sha256(requests[n]).hexdigest() == item['request_sha256'], 'wrong request bytes')
        settings(json.loads(requests[n]), response)
        require(re.fullmatch('[0-9a-f]{64}', response['prefix']) and response['elapsed_ns'] > 0,
                'missing free branch')
        verdict = assess(tok, expected, response)
        answers.append(dict(case=n, request_sha256=item['request_sha256'], verdict=verdict,
                            expected=expected.get('expected_answer', expected.get('expected_assistant')), response=response))
    require(answers, 'empty panel')
    print(json.dumps(dict(stage='input', bound_sha256=args.bound_sha256, index_sha256=args.index_sha256,
                          tokenizer_sha256=identity, profile=bound['profile'], target=bound['target'],
                          panel=bound['panel'], context=bound['context'])))
    for row in answers:
        print(json.dumps(dict(stage='answer', **row), allow_nan=False, ensure_ascii=False))
    print(json.dumps(dict(stage='complete', matches=sum(row['verdict'] == 'match' for row in answers),
                          cases=len(answers), qualified=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('panel', 'arm', 'h', 'index'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--bound-sha256', required=True)
    parser.add_argument('--index-sha256', required=True)
    run(parser.parse_args())

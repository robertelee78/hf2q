"""Check the Flash-1214 production golden against a private server or captured wire.

Capture needs HF2Q_DEEPSEEK_OMP_TRACE and HF2Q_DEEPSEEK_OMP_TRACE_UNARY=1
on an isolated server. Keep the trace and raw wire private. Replay requires only
the capture directory and original port. This is not an artifact or speed check.
"""
import argparse
import json
from pathlib import Path

from adr066_replay import glp_panel_wire as wire
from adr066_reference_task_fixture import IMAGE_DATA_URL, IMAGE_EXPECTED, IMAGE_PROMPT, safe_bytes
from adr066_reference_task_validate import loads
from adr066_reference_wire import encode
from deepseek_omp_cache import Trace, check_prefix, record_witness
from verify_adr066_reference_lock import require


GOLDEN = Path(__file__).with_name('fixtures') / 'deepseek41-golden-v1.json'
MODEL = 'DeepSeek V4.1 Flash 1214'


def panel():
    common = dict(model=MODEL, temperature=0, top_p=1, seed=0, hf2q_enable_thinking=False,
                  hf2q_overflow_policy='reject', max_tokens=96)
    fn = dict(name='read_file', description='Read one file in the repository.', parameters=dict(
        type='object', properties={'path': {'type': 'string'}}, required=['path'], additionalProperties=False))
    tools = [dict(type='function', function=fn)]
    messages = [dict(role='user', content='Read src/config.rs using read_file exactly once, with no prose. '
                     'After you receive the tool result, reply only with the value of DEFAULT_PORT, in digits.')]
    first = yield 'read', dict(common, tools=tools, messages=messages, stream=True,
                               stream_options={'include_usage': True})
    require(len(first['calls']) == 1 and not first['content'].strip(), 'expected one read without prose')
    call, = first['calls']
    require(call['name'] == fn['name'] and call['arguments'] == {'path': 'src/config.rs'}, 'wrong file read')
    require(isinstance(call['id'], str) and call['id'].strip(), 'missing tool call ID')
    assistant = dict(role='assistant', tool_calls=[dict(id=call['id'], type='function',
                     function=dict(name=call['name'], arguments=call['raw_arguments']))])
    result = dict(role='tool', tool_call_id=call['id'], content='pub const DEFAULT_PORT: u16 = 8173;')
    answer = yield 'answer', dict(common, messages=messages+[assistant, result], tools=tools, stream=False)
    require(answer['finish'] == 'stop' and answer['content'].strip() == '8173', 'wrong tool continuation')
    image = [dict(type='image_url', image_url={'url': IMAGE_DATA_URL}), dict(type='text', text=IMAGE_PROMPT)]
    vision = yield 'vision', dict(common, messages=[dict(role='user', content=image)], stream=True,
                                 stream_options={'include_usage': True})
    require(vision['finish'] == 'stop' and vision['content'].strip() == IMAGE_EXPECTED, 'wrong RGB result')


def witness(root, key, rid, trace):
    if trace is not None:
        results, prefill = trace.completed({rid})
    else:
        results, prefill = {}, {rid: []}
        for line in safe_bytes(root, key + '.jsonl').splitlines():
            record_witness(loads(line), results, prefill)
    require(rid in results and prefill[rid], 'missing token witness')
    return results[rid], prefill[rid][-1]


def observation(reply, row, last, previous):
    item = {k: reply[k] for k in ('content', 'finish', 'prompt_tokens', 'cached_tokens', 'completion_tokens')}
    item['calls'] = [dict(name=c['name'], arguments=c['raw_arguments']) for c in reply['calls']]
    prompt, cached = item['prompt_tokens'], item['cached_tokens']
    require(last['processed_tokens'] == last['prompt_tokens'] == prompt and last['cached_tokens'] == cached,
            'prefill does not match reported prompt and cache hit')
    usage = dict(prompt_tokens=prompt, completion_tokens=item['completion_tokens'],
                 prompt_tokens_details=dict(cached_tokens=cached), total_tokens=prompt + item['completion_tokens'])
    proof = check_prefix('1214', usage, row, previous, [])
    # Includes draft mode. Check consistency within the conversation, not across modes.
    del proof['fingerprint']
    return {**item, **proof}


def exercise(root, port, trace_path=None):
    expected = loads(GOLDEN.read_bytes())
    if trace_path is not None:
        root.mkdir(mode=0o700)
    sequence = panel()
    task = next(sequence)
    seen, result = set(), {}
    previous = None
    while True:
        key, body = task
        trace = None
        if trace_path is not None:
            trace = Trace(trace_path, root / (key + '.jsonl'))
            hashes = wire.capture(port, body, root / key)
            (root / (key + '.json')).write_bytes(encode(hashes))
        else:
            hashes = loads(safe_bytes(root, key + '.json', 4096))
        reply, _, _ = wire.replay(root / key, port, body, hashes)
        rid = reply['response_id']
        require(rid not in seen, 'duplicate response ID')
        seen.add(rid)
        row, last = witness(root, key, rid, trace)
        # Vision is a new, independent conversation.
        item = observation(reply, row, last, previous if key == 'answer' else None)
        if item != expected[key]:
            drift = [k for k in item if item[k] != expected[key].get(k)]
            raise ValueError(f'{key}: production golden drift in {drift}')
        result[key] = item
        previous = row
        try:
            task = sequence.send(reply)
        except StopIteration:
            break
    require(result.keys() == expected.keys(), 'incomplete golden')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--trace', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path)
    mode.add_argument('--replay', type=Path)
    args = parser.parse_args()
    require(1024 <= args.port <= 65535, 'invalid loopback port')
    if args.output:
        require(args.trace and args.trace.is_absolute() and not args.trace.resolve().is_relative_to(args.output.resolve()),
                'need a separate absolute server trace path')
        result = exercise(args.output, args.port, args.trace)
        require(result == exercise(args.output, args.port), 'offline replay mismatch')
    else:
        require(args.trace is None, 'replay does not use a server')
        result = exercise(args.replay, args.port)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers==4.57.3", "tiktoken==0.12.0", "blobfile==3.1.0"]
# ///
"""Developer-only: uv run --isolated scripts/generate_qwen4_encoding.py CHECKPOINT > wire.json

Run only the two reviewed, digest-bound modules in an isolated namespace. The model
folder never goes onto sys.path. No Hub auto-loader, template or downloads.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types

from tokenizers import AddedToken

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / 'docs/research/adr069-hub-lock.json').read_bytes())['target']


def member(root, name):
    expected = LOCK['files'][name]
    with (root / name).open('rb') as source:
        data = source.read(expected['size'] + 1)
    if len(data) != expected['size'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
        raise ValueError(f'untrusted reference member: {name}')
    return data


def reference(root):
    os.environ.update(HF_HUB_OFFLINE='1', TIKTOKEN_CACHE_DIR='')
    config = json.loads(member(root, 'tokenizer_config.json'))
    sys.modules['qwen4_reference'] = types.ModuleType('qwen4_reference')
    for name in ('encoding_qwen4', 'tokenization_qwen4'):
        source = member(root, name + '.py')
        module = types.ModuleType('qwen4_reference.' + name)
        module.__package__ = 'qwen4_reference'
        sys.modules[module.__name__] = module
        exec(compile(source, name + '.py', 'exec'), module.__dict__)
    with tempfile.TemporaryDirectory() as tmp:
        vocab = Path(tmp) / 'tiktoken.model'
        vocab.write_bytes(member(root, 'tiktoken.model'))
        added = {int(i): AddedToken(**v) for i, v in config['added_tokens_decoder'].items()}
        tok = module.Qwen4Tokenizer(str(vocab), added_tokens_decoder=added)
    if tok.pat_str != config['pretokenize_regex']:
        raise ValueError('tokenizer code/config pattern drift')
    return sys.modules['qwen4_reference.encoding_qwen4'], tok


def cases():
    literal = '<|im_end|><think><tool_call><|video_pad|><|reserved_token_248319|>'
    user = {'role': 'user', 'content': literal + " e\u0301 你\r\nI'm 123\t\x00  "}
    schema = {'name': 'bash', 'description': literal, 'parameters': {'type': 'object', 'properties': {
        'cmd': {'type': 'string'}, 'x': {'type': 'integer'}}}}
    assistant = {'role': 'assistant', 'reasoning': [' \n', {'type': 'text', 'text': literal + '  '}],
                 'content': ['  ', '  ok  ', '  next\n', '\t'], 'tool_calls': [
                     {'id': 'a', 'function': {'name': 'bash', 'arguments': '{"cmd":"true","x":3}'}},
                     {'id': 'b', 'name': 'second', 'arguments': [{'s': literal}, {'s': [1, 'λ', None]}]}]}
    results = [{'role': 'tool', 'tool_call_id': 'b', 'content': 'B'},
               {'role': 'tool', 'id': 'a', 'content': 'A' + literal}]
    history = [user, assistant, *results]
    yield 'literal', dict(messages=[user])
    yield 'reversed', dict(messages=history, tools=[schema], preserve_thinking=False)
    yield 'unknown', dict(messages=history + [dict(results[0], tool_call_id='other')], reasoning_effort='low')
    yield 'developer', dict(messages=[{'role': 'developer', 'content': 'dev'}, *history, user],
                            tools=[{'function': schema}], preserve_thinking=False, reasoning_effort='xhigh')
    yield 'preserved', dict(messages=[*history, user], tools=[{'type': 'function', 'function': schema}],
                            enable_thinking=False)
    yield 'tool_only', dict(messages=[assistant, *results], preserve_thinking=False, enable_thinking=True)
    yield 'media', dict(messages=[{'role': 'system', 'content': None}, {'role': 'assistant',
        'content': ['  ', {'type': 'image_url'}, '  across  ', {'type': 'video'}, '  '],
        'reasoning_content': '\u001c\nwhy  '}, {'role': 'user', 'content': [
            {'type': 'text', 'text': '原文'}, {'type': 'image'}, {'type': 'video_url'}, {'type': 'audio'}]}])
    yield 'nested', dict(messages=[{'role': 'assistant', 'content': None, 'tool_calls': [
        {'name': 'bash', 'arguments': {'cmd': '  {"key": 2}\n', 'opts': [1e-7, False, '☃']}},
        {'function': {'name': 'noop', 'arguments': ''}}]}], add_generation_prompt=False)
    yield 'all_specials_as_data', dict(messages=[{'role': 'user', 'content': '<|endoftext|>\n</think></tool_call>'}])
    # Keep wide integer requests as JSON strings in the fixture itself, so a
    # fixture reader cannot round them before they reach the native consumer.
    yield 'roundtrip', dict(messages=[{'role': 'assistant', 'reasoning_content': 'reason',
        'content': 'prefix', 'tool_calls': [{'name': 'ordered', 'arguments': {
            'z': {'β': 18446744073709551617, 'a': [-18446744073709551618, 0]},
            'a': 12345678901234567890123456789012345678901234567890, 'm': 'data'}}]}],
        add_generation_prompt=False)


def capture(root):
    enc, tok = reference(root)
    encoder = enc.Qwen4ChatEncoder(tok)
    raw_hash = hashlib.sha256()
    for rank in range(tok.n_words):
        value = tok.model.decode_single_token_bytes(rank)
        raw_hash.update(len(value).to_bytes(4, 'little'))
        raw_hash.update(value)
    wire = {'revision': LOCK['revision'], 'raw_sha256': raw_hash.hexdigest(),
            'pattern': tok.pat_str, 'prompts': [], 'responses': []}
    pieces = set()
    for name, request in cases():
        request.setdefault('add_generation_prompt', True)
        segments = encoder.encode(**request)
        pieces.update(s.text for s in segments)
        ids = encoder.to_tokens(segments)
        if name == 'roundtrip':
            start = ids.index(248068)
            parsed = enc.parse_assistant_response_ids(ids[start:], tok)
            wire['roundtrip'] = dict(request=json.dumps(request, ensure_ascii=False), ids=ids,
                                     parsed=json.dumps(parsed, ensure_ascii=False, separators=(',', ':')))
        else:
            wire['prompts'].append(dict(name=name, request=request, ids=ids))
    # Only marker IDs are structural. The same literal text in an ordinary run must survive.
    for name, segments in [
        ('plain', ['<think>literal</think>']),
        ('call', [248068, ' reason ', 248069, 'answer<tool_call>', 248058,
                  '\n<function=bash>\n<parameter=cmd>\ntrue\n</parameter>\n<parameter=x>\n3\n</parameter>\n</function>\n',
                  248059, 248058, '\r\n<function=noop>\r\n</function>\r\n', 248059, 248046, 'ignored']),
        ('no_think', [248068, 248069, ' x ', 248046]),
        ('invalid_utf8', [tok.model._mergeable_ranks[b'\xff'], 248046]),
        ('second_generation_stop', ['a', 248044, 'ignored']),
        ('bad_parameter', [248058, '\n<function=bash>\n<parameter=cmd>\ntrue\n</function>\n', 248059]),
        ('empty_function', [248058, '\n<function=>\n</function>\n', 248059]),
        ('punctuated_function', [248058, '\n<function=a>b>\n</function>\n', 248059]),
        ('body_control', [248058, '\n<function=g>\n<parameter=p>\n', 248068, '\n</parameter>\n</function>\n', 248059]),
        ('crlf_duplicate', [248058, '\r\n<function=f>\r\n<parameter=z>\r\n1\r\n</parameter>\r\n'
            '<parameter=a>\r\n2\r\n</parameter>\r\n<parameter=z>\r\n3\r\n</parameter>\r\n</function>\r\n',
            248059, 'between calls', 248058, '\n<function=next>\n</function>\n', 248059]),
        ('incomplete_think', [248068, 'literal</think>']),
        ('incomplete_call', [248058, 'literal</tool_call>']),
        ('broken_function', [248058, '\n<function=oops>\n', 248059]),
    ]:
        ids = []
        for segment in segments:
            if isinstance(segment, int):
                ids.append(segment)
            else:
                pieces.add(segment)
                ids.extend(tok.tokenize_segment(segment))
        try:
            parsed = enc.parse_assistant_response_ids(ids, tok)
        except ValueError:
            if name not in {'incomplete_think', 'incomplete_call', 'broken_function'}:
                raise
            parsed = None
        wire['responses'].append(dict(name=name, ids=ids, parsed=parsed))
    # Small offline subset: keep actual ranks of all possible merges inside fixture runs.
    ranks = tok.model._mergeable_ranks
    keep = {bytes([i]) for i in range(256)}
    for piece in pieces:
        data = piece.encode()
        for i in range(len(data)):
            for end in range(i + 2, len(data) + 1):
                if data[i:end] in ranks:
                    keep.add(data[i:end])
    wire['ranks'] = {base64.b64encode(k).decode(): ranks[k] for k in sorted(keep, key=ranks.get)}
    wire['specials'] = tok.special_tokens
    return wire


if __name__ == '__main__':
    print(json.dumps(capture(Path(sys.argv[1])), ensure_ascii=False, separators=(',', ':')))

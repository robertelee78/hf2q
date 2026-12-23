#!/usr/bin/env python3
"""Precommit ADR-070 retrieval inputs, not inference or qualification results.

Run with --h pointing to the H snapshot and --out a new external directory.
Repeat --context and --depth to select cells. requests.jsonl contains bare
OpenAI bodies for adr070_protocol.py --requests. Join its zero-based rows to
ids.jsonl and receipts.jsonl by row. IDs are original, not compacted. Force
prompt_ids then answer_ids (a text-only reference, not a reasoning trace).
Prime append and disk restore separately from prompt_ids[:prime_tokens];
exercise forks separately from a full original. HTTP replay alone does not
establish cache provenance. SHA256s of JSON rows exclude the terminating LF.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import tokenizers

import adr070_gates as gates

# Keep the sibling adr070_images ahead of the separate V2 service driver.
sys.path.insert(0, str(gates.ROOT / 'scripts'))
try:
    from adr070_oracle import render
finally:
    sys.path.pop(0)

SEAL = 'c754aa40f8d50b24e84907ca337be2ece6c7eed57c0d33902077bd948419d36a'
PAYLOAD = 'docs/research/adr070-target-payload-receipt.json'
GOLDEN = 'scripts/fixtures/adr070-render-oracle.json'
DEPTHS = (5, 50, 95)
RESERVE = 512
QUESTION = 'Return only the cedar receipt code.'


def packed(value):
    return render.compact(value, sort_keys=True).encode()


def digest(data):
    return sha256(data).hexdigest()


def user(text):
    return [{'role': 'user', 'content': text}]


def tokenizer(h, plan):
    authority = json.loads((gates.ROOT / PAYLOAD).read_bytes())
    gates.require(authority['repo'] + '@' + authority['revision'] == plan['control']['target'],
                  'wrong H authority')
    data = (h / 'tokenizer.json').read_bytes()
    identity = authority['files']['tokenizer.json']['sha256']
    gates.require(digest(data) == identity, 'wrong H tokenizer')
    tok = tokenizers.Tokenizer.from_buffer(data)
    tok.encode_special_tokens = True  # treat even literal control spellings as ordinary BPE
    gates.require(tok.truncation is None and tok.padding is None, 'unexpected token length policy')
    return tok, identity


def filler(tok, size):
    """Encode bounded chunks at line boundaries. Only the final ID slice is trimmed."""
    ids = []
    n = 0
    while len(ids) < size:
        end = n + min(4096, size - len(ids))
        text = ''.join(f'Note {j}: cedar.\n' for j in range(n, end))
        chunk = tok.encode(text, add_special_tokens=False).ids
        ids.extend(chunk[:size - len(ids)])
        n = end
    return ids


def pair(tok, model, args, context, depth, notes, golden):
    def ordinary(text):
        return tok.encode(text, add_special_tokens=False).ids

    def prompt(messages):
        spans = render.spans(render.canonicalize(messages), level=render.effort(args.effort))
        return render.encode(spans, ordinary)

    gates.require(prompt(user('Hi')) == golden['effort'][args.effort], 'B2 prompt mismatch')
    wrapper = prompt(user(''))
    gates.require(wrapper[-1] == render.END, 'unexpected user trailer')
    number = 700000 + 100 * args.b + 10 * args.i + depth
    target = context - RESERVE
    question = '\t' + QUESTION
    template = f'\tThe cedar receipt is R{number}.\n'
    count = target - len(wrapper) - len(ordinary(template)) - len(ordinary(question))
    cut = count * depth // 100
    left = tok.decode(notes[:cut], skip_special_tokens=False)
    right = tok.decode(notes[cut:count], skip_special_tokens=False)
    # A doubled LF merges. Move the separator ahead of the tab instead,
    # keeping the filler split and both branches' token budgets identical.
    if right.startswith('\n'):
        template = '\n' + template.removesuffix('\n')
    start = len(wrapper) - 1 + cut
    original = None
    for branch, code in [('original', number), ('fork', number + 100000)]:
        answer = f'R{code}'
        needle = template.replace(f'R{number}', answer)
        text = left + needle + right + question
        messages = user(text)
        ids = prompt(messages)
        inserted = ordinary(needle)
        # Check the whole request against independently composed ID slices:
        # a boundary merge, dropped control or non-round-tripping trim is fatal.
        expected = wrapper[:-1] + notes[:cut] + inserted + notes[cut:count] + ordinary(question) + wrapper[-1:]
        gates.require(len(ids) == target and ids == expected, 'rendered budget or token boundary changed')
        gates.require(text.count('The cedar receipt is ') == 1 and text.count(answer) == 1,
                      'ambiguous receipt')
        if original is None:
            original = ids
            lcp = None
        else:
            lcp = next((j for j, (a, b) in enumerate(zip(original, ids)) if a != b), target)
            end = start + len(inserted)
            gates.require(start <= lcp < end and original[end:] == ids[end:], 'invalid fork')
        body = dict(model=model, messages=messages, max_tokens=RESERVE, reasoning_effort=args.effort,
                    temperature=.7 if args.sampled else 0, top_p=.9 if args.sampled else 1,
                    seed=70001 + args.b, stream=args.stream)
        if args.stream:
            body['stream_options'] = {'include_usage': True}
        assistant = [{'role': 'assistant', 'content': answer}]
        answer_ids = render.encode(render.spans(assistant, level=None), ordinary)
        receipt = dict(context=context, b=args.b, i=args.i, depth=depth, branch=branch,
                       expected_answer=answer, prompt_tokens=target, completion_reserve=RESERVE,
                       filler_tokens=count, filler_before=cut, insertion_start=start,
                       insertion_tokens=len(inserted), prime_tokens=target - 128,
                       cold_cached_tokens=0, fork_lcp=lcp,
                       fork_suffix_tokens=None if lcp is None else target - lcp)
        yield body, dict(prompt_ids=ids, answer_ids=answer_ids), receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--context', action='append', type=int, required=True)
    parser.add_argument('--depth', action='append', type=int, choices=DEPTHS)
    parser.add_argument('--b', type=int, choices=range(6), default=0)
    parser.add_argument('--i', type=int, choices=range(4), default=0)
    parser.add_argument('--effort', choices=('none', 'high'), required=True)
    parser.add_argument('--sampled', action='store_true')
    parser.add_argument('--stream', action='store_true')
    args = parser.parse_args()
    plan = gates.load(SEAL)
    depths = args.depth or list(DEPTHS)
    allowed = plan['host']['contexts_by_clients']['1']
    gates.require(set(args.context) <= set(allowed), 'context outside B3')
    gates.require(len(set(args.context)) == len(args.context) and len(set(depths)) == len(depths),
                  'duplicate cell')
    out = args.out.resolve()
    gates.require(not out.is_relative_to(gates.ROOT) and not out.is_relative_to(args.h.resolve()),
                  'use an external output directory')
    tok, identity = tokenizer(args.h, plan)
    golden = json.loads((gates.ROOT / GOLDEN).read_bytes())
    model = plan['control']['target'].split('@')[0]
    out.mkdir(parents=True, exist_ok=False)
    names = ('requests.jsonl', 'ids.jsonl', 'receipts.jsonl')
    hashes = {name: sha256() for name in names}
    notes = filler(tok, max(args.context) - RESERVE)
    row = 0
    for context in args.context:
        for depth in depths:
            for body, ids, receipt in pair(tok, model, args, context, depth, notes, golden):
                request = packed(body)
                tokens = packed(dict(row=row, **ids))
                receipt.update(row=row, original_row=row - int(receipt['branch'] == 'fork'),
                               request_sha256=digest(request), ids_sha256=digest(tokens))
                for name, data in zip(names, (request, tokens, packed(receipt))):
                    with (out / name).open('ab') as f:
                        f.write(data)
                        f.write(b'\n')
                    hashes[name].update(data)
                    hashes[name].update(b'\n')
                row += 1
    manifest = dict(schema='hf2q.adr070.retrieval.inputs.v1', rows=row, seal=SEAL,
                    target=plan['control']['target'], tokenizer_sha256=identity,
                    tokenizers_version=tokenizers.__version__, python=sys.version,
                    authority_sha256={p: plan['inputs_sha256'][p] for p in (PAYLOAD, GOLDEN)},
                    renderer_sha256=digest(Path(render.__file__).read_bytes()),
                    generator_sha256=digest(Path(__file__).read_bytes()),
                    recipe=dict(context=args.context, depth=depths, b=args.b, i=args.i,
                                effort=args.effort, sampled=args.sampled, stream=args.stream,
                                split='floor(filler_tokens * depth / 100)', fork_delta=100000,
                                cache=plan['workload']['cache'], retrieval=plan['workload']['retrieval']),
                    files_sha256={name: h.hexdigest() for name, h in hashes.items()})
    data = packed(manifest) + b'\n'
    with (out / 'manifest.json').open('xb') as f:
        f.write(data)
    print(f'{digest(data)}  {out / "manifest.json"} ({row} rows)')


if __name__ == '__main__':
    main()

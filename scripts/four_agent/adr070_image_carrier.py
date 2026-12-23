#!/usr/bin/env python3
"""Bind an adr070_images manifest to exact prompts before running C3 comparisons.

Select one block and lane (12 cases). As in adr070_retrieval, requests.jsonl is
bare OpenAI JSON, ids.jsonl has original teacher-forcing IDs and receipts.jsonl
binds them by zero-based row and SHA256 excluding LF. Patch IDs alone do not
identify media. Never reuse a prefix across a changed image's first patch.
"""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

import adr070_gates as gates
import adr070_images as images
from adr070_retrieval import GOLDEN, RESERVE, SEAL, digest, filler, packed, render, tokenizer


def select(root, trusted, b, i):
    raw = (root / 'manifest.json').read_bytes()
    gates.require(digest(raw) == trusted, 'wrong image manifest')
    data = json.loads(raw)
    gates.require(data['schema'] == 'hf2q.adr070.image-inputs.v1' and data['freeze_sha256'] == SEAL
                  and data['generator_sha256'] == digest(Path(images.__file__).read_bytes()), 'wrong image authority')
    probes = [r for r in data['probes'] if (r['block'], r['lane']) == (b, i)]
    media = data['media']
    keys = []
    urls = {}
    for changed in (0, 1):
        path = root / f'{4*b+i:02d}-{changed}.png'
        blob = path.read_bytes()
        key = digest(blob)
        gates.require(key in media and media[key]['path'] == path.name, 'changed image bytes or order')
        keys.append(key)
        urls[key] = 'data:image/png;base64,' + b64encode(blob).decode('ascii')
    expected = []
    for variant, order in [('canonical', keys[:1]), ('changed', keys[1:]),
                           ('forward', keys), ('reverse', keys[::-1])]:
        for panel, body, answer in images.cases(order, media):
            expected.append((variant, panel, digest(images.encode(body)), body, answer))
    gates.require([(p['variant'], p['panel'], p['request_sha256'], p['request'], p['expected'])
                   for p in probes] == expected, 'incomplete or reordered image panel')
    return probes, urls


def carrier(probe, urls, tok, notes, args, model):
    def ordinary(text):
        return tok.encode(text, add_special_tokens=False).ids

    request = probe['request']
    question, *media = request['messages'][0]['content']
    level = render.effort(args.effort)
    header = render.encode(render.spans([{'role': 'user', 'content': ''}], level=level), ordinary)[:-1]
    patches = render.image_tokens(640, 320)
    trailer = [render.ROLE['user'], render.IMAGE, *patches, render.END]
    tail = '\t' + question['text']
    target = args.context - RESERVE
    count = target - len(header) - len(ordinary(tail)) - 1 - len(media) * len(trailer)
    gates.require(0 < count <= len(notes), 'no room for image filler')
    text = tok.decode(notes[:count], skip_special_tokens=False) + tail
    parts = [dict(type='text', text=text), *media]
    messages = [dict(role='user', content=parts)]
    spans = render.spans(render.canonicalize(messages), level=level)
    expanded = [x for s in spans for x in (patches if s == render.PATCH else [s])]
    ids = render.encode(expanded, ordinary)
    gates.require(len(ids) == target and ids == header + notes[:count] + ordinary(tail) + [render.END]
                  + trailer * len(media), 'prompt length, token boundary or patch expansion drift')
    views, wire = [], [parts[0]]
    for j, item in enumerate(media):
        key = item['sha256']
        start = target - (len(media) - j) * len(trailer) + 2
        views.append(dict(sha256=key, start=start, end=start + len(patches), grid_hw=[8, 16]))
        wire.append(dict(type='image_url', image_url=dict(url=urls[key])))
    body = dict(request, model=model, messages=[dict(role='user', content=wire)],
                reasoning_effort=args.effort, max_tokens=RESERVE, stream=args.stream,
                temperature=.7 if args.sampled else 0, top_p=.9 if args.sampled else 1,
                seed=70001 + args.b)
    if args.stream:
        body['stream_options'] = dict(include_usage=True)
    answer = probe['expected']
    reference = render.compact(answer) if isinstance(answer, dict) else answer
    reply = render.encode(render.spans([dict(role='assistant', content=reference)], level=None), ordinary)
    receipt = dict(context=args.context, b=args.b, i=args.i, variant=probe['variant'], panel=probe['panel'],
                   expected_answer=answer, comparison=probe['comparison'], images=views,
                   prompt_tokens=target, completion_reserve=RESERVE, filler_tokens=count,
                   prime_tokens=target-128, cold_cached_tokens=0, input_sha256=probe['request_sha256'])
    return body, dict(prompt_ids=ids, answer_ids=reply), receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--context', type=int, required=True)
    parser.add_argument('--b', type=int, choices=range(6), required=True)
    parser.add_argument('--i', type=int, choices=range(4), required=True)
    parser.add_argument('--effort', choices=('none', 'high'), required=True)
    parser.add_argument('--sampled', action='store_true')
    parser.add_argument('--stream', action='store_true')
    args = parser.parse_args()
    plan = gates.load(SEAL)
    gates.require(args.context in plan['host']['contexts_by_clients']['1'], 'context outside B3')
    out = args.out.resolve()
    gates.require(not any(out.is_relative_to(p.resolve()) for p in (gates.ROOT, args.h, args.images)),
                  'use a new external output directory')
    probes, urls = select(args.images, args.manifest_sha256, args.b, args.i)
    tok, identity = tokenizer(args.h, plan)
    level = render.effort(args.effort)
    hi = render.spans([dict(role='user', content='Hi')], level=level)
    golden = json.loads((gates.ROOT / GOLDEN).read_bytes())
    gates.require(render.encode(hi, lambda t: tok.encode(t, add_special_tokens=False).ids)
                  == golden['effort'][args.effort], 'wrong B2 renderer')
    target = plan['control']['target']
    notes = filler(tok, args.context - RESERVE)
    out.mkdir(parents=True)
    hashes = {name: sha256() for name in ('requests.jsonl', 'ids.jsonl', 'receipts.jsonl')}
    for row, probe in enumerate(probes):
        body, ids, receipt = carrier(probe, urls, tok, notes, args, target.split('@')[0])
        request, tokens = packed(body), packed(dict(row=row, **ids))
        receipt.update(row=row, request_sha256=digest(request), ids_sha256=digest(tokens))
        for name, data in zip(hashes, (request, tokens, packed(receipt)), strict=True):
            with (out / name).open('ab') as stream:
                stream.write(data)
                stream.write(b'\n')
            hashes[name].update(data)
            hashes[name].update(b'\n')
    manifest = dict(schema='hf2q.adr070.image-carrier.v1', target=target, rows=len(probes), seal=SEAL,
                    images_sha256=args.manifest_sha256, tokenizer_sha256=identity,
                    generator_sha256=digest(Path(__file__).read_bytes()),
                    renderer_sha256=digest(Path(render.__file__).read_bytes()),
                    retrieval_sha256=digest(Path(__file__).with_name('adr070_retrieval.py').read_bytes()),
                    recipe={k: vars(args)[k] for k in ('context', 'b', 'i', 'effort', 'stream', 'sampled')},
                    files_sha256={name: h.hexdigest() for name, h in hashes.items()})
    data = packed(manifest) + b'\n'
    with (out / 'manifest.json').open('xb') as stream:
        stream.write(data)
    print(f'{digest(data)}  {out / "manifest.json"} ({len(probes)} rows)')


if __name__ == '__main__':
    main()

# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers==4.57.3", "tiktoken==0.12.0", "blobfile==3.1.0"]
# ///
"""Freeze ADR-069 G4 retrieval requests before launching a model.

uv run --isolated scripts/adr069_retrieval.py CHECKPOINT OUTPUT --context 2048

The scored request contains the specified filler and a single needle. Build a
separate priming turn by editing filler at an exact original-token boundary.
The prefix is verified *after* re-encoding both complete chat requests. Equal
length is insufficient: even a one-ID slip changes the allowed cache hit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from generate_qwen4_encoding import LOCK, ROOT, reference

GATES = ROOT / 'scripts/fixtures/adr069-gates.json'
QUESTION = 'Return only the amber key.'
RESERVED = 512
EDIT = 128
DEPTH = (5, 50, 95)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def text(parts):
    return [{'role': 'user', 'content': [{'type': 'text', 'text': p} for p in parts if p]}]


def line(i):
    return f'row {i}: basalt\n'


def request(encoder, tokenizer, count, key, depth):
    def render(parts):
        messages = text(parts)
        segments = encoder.encode(messages=messages, add_generation_prompt=True, enable_thinking=False)
        return messages, encoder.to_tokens(segments)

    def tokens(s):
        return tokenizer.model.encode_ordinary(s)

    needle = f'The only amber key is {key}.\n'
    # This tokenizer splits decimal digits individually. Size each decade
    # once, not each successive growing prompt. Check full E1 render below.
    remaining = count - len(render([needle, QUESTION])[1])
    rows = 0
    while True:
        width = len(tokens(line(rows)))
        available = 10 ** len(str(rows)) - rows
        take = min(available, remaining // width)
        rows += take
        remaining -= take * width
        if take != available:
            break
    cut = rows * depth // 100
    check(0 < cut < rows and 0 <= remaining < width, 'invalid filler')
    # Isolate the last few rows for the priming edit, avoiding a second
    # full-size tokenizer buffer just to find a byte in the last 128 IDs.
    last = rows - 24
    def lines(start, end):
        return ''.join(line(i) for i in range(start, end))
    before = lines(0, min(last, cut))
    if cut < last:
        before += needle + lines(cut, last)
    tail = lines(last, rows) if cut < last else lines(last, cut) + needle + lines(cut, rows)
    finish = [' '] * remaining + [QUESTION]
    messages, ids = render([before, tail, *finish])
    check(len(ids) == count, ('rendered prompt length', count, len(ids)))
    # Locate the complete tail in the rendered request, including E1's
    # generation suffix. Its byte ranks are ordinary (no structural IDs).
    tail_ids = tokens(tail)
    positions = [i for i in range(max(0, count - len(tail_ids) - 64), count - len(tail_ids) + 1)
                 if ids[i:i + len(tail_ids)] == tail_ids]
    check(len(positions) == 1, 'ambiguous tail')
    index = count - EDIT - positions[0]
    check(0 <= index < len(tail_ids), 'edit outside filler')
    # Change just one filler token to a same-width alternative in its own
    # ordinary segment. A later byte merge must never move the fork point.
    original = tokenizer.model.decode(tail_ids[index:index + 1])
    prefix = tokenizer.model.decode(tail_ids[:index])
    suffix = tokenizer.model.decode(tail_ids[index + 1:])
    check(prefix + original + suffix == tail, 'non-reversible filler')
    replacement = '9' if original != '9' else '8'
    prime, prior = render([before, prefix, replacement, suffix, *finish])
    check(needle in ''.join(p['text'] for p in prime[0]['content']), 'edit overlaps needle')
    check(len(prior) == count and [i for i, (a, b) in enumerate(zip(prior, ids)) if a != b] == [count - EDIT],
          'priming edit changed the wrong token')
    return rows, cut, {'prime': (prime, prior), 'query': (messages, ids)}


def store(path, data):
    with path.open('xb') as f:
        f.write(data)
    return {'file': path.name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def prepare(args):
    gates = json.loads(GATES.read_bytes())
    count = args.context - RESERVED
    check(args.context in gates['matrix']['contexts'], 'context not in B3')
    check(0 <= args.block < gates['comparison']['blocks'] and 0 <= args.lane < 4, 'block or lane')
    enc, tok = reference(args.checkpoint)
    encoder = enc.Qwen4ChatEncoder(tok)
    root = args.output
    root.mkdir(mode=0o700)
    cases = []
    for i, depth in enumerate(DEPTH):
        key = f'K{690000 + 100 * args.block + 10 * args.lane + i}'
        rows, cut, turns = request(encoder, tok, count, key, depth)
        case = dict(depth_percent=depth, key=key, filler_rows=rows, needle_before_row=cut,
                    prompt_tokens=count, lcp=count - EDIT)
        for label, (messages, ids) in turns.items():
            stem = root / f'{depth}-{label}'
            body = dict(messages=messages, max_tokens=RESERVED, temperature=0, top_k=1, top_p=1,
                        min_p=0, repetition_penalty=1, presence_penalty=0, frequency_penalty=0,
                        seed=17, chat_template_kwargs={'enable_thinking': False})
            data = wire(body)
            check(len(data) < 8 * 1024 * 1024 - 1024, 'request exceeds HTTP envelope')
            case[label] = dict(request=store(stem.with_suffix('.json'), data),
                               token_ids_le=store(stem.with_suffix('.u32'), struct.pack(f'<{count}I', *ids)))
        cases.append(case)
    plan = dict(schema='hf2q.adr069.retrieval.v1', revision=LOCK['revision'],
                policy=hashlib.sha256(GATES.read_bytes()).hexdigest(), context=args.context,
                block=args.block, lane=args.lane, cases=cases)
    print(json.dumps(store(root / 'plan.json', wire(plan))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--context', type=int, required=True)
    parser.add_argument('--block', type=int, default=0)
    parser.add_argument('--lane', type=int, default=0)
    prepare(parser.parse_args())

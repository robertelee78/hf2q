#!/usr/bin/env python3
"""ADR-070 V2 short-cell image consumers. Use a fresh four-slot inkling-control.

Requires Pillow and Menlo. Retain stdout JSONL alongside --trace and --schedule.
This exercises real decoded answers, not the full B3 host/precision matrix.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import threading
import uuid

from PIL import Image, ImageDraw, ImageFont

from adr070_protocol import RUNTIME, check, encoded, media_refusals, user
from adr070_schedule import Service, cancel


OCR = 'Return only the six digits.'
SPATIAL = 'Which color is on the left? Answer red or blue.'
FONT = Path('/System/Library/Fonts/Menlo.ttc')
PATCH = 200054


def inline(image):
    stream = BytesIO()
    image.save(stream, format='PNG')
    png = stream.getvalue()
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + encoded(png)}}, hashlib.sha256(png).hexdigest()


def jpeg_probe():
    # Same headers, dimensions and EOI; corrupt the first entropy bytes.
    image = Image.new('RGB', (1001, 481), 'blue')
    ImageDraw.Draw(image).rectangle((0, 0, 499, 480), fill='red')
    stream = BytesIO()
    image.save(stream, format='JPEG', quality=90)
    data = stream.getvalue()
    start = data.index(b'\xff\xda') + 2
    start += int.from_bytes(data[start:start+2], 'big')
    def part(raw):
        return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + encoded(raw)}}
    return part(data), part(data[:start] + b'\xff\xc0' + data[start+2:]), hashlib.sha256(data).hexdigest()


def panel(block, lane):
    digits = str(700000 + 4 * block + lane)
    swap = (block + lane) % 2
    image = Image.new('RGB', (640, 320), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT), 72)
    draw.text((320, 80), digits, font=font, fill='black', anchor='mm')
    square, circle = (480, 160) if swap else (160, 480)
    draw.rectangle((square-64, 176, square+64, 304), fill='red')
    draw.ellipse((circle-64, 176, circle+64, 304), fill='blue')
    part, digest = inline(image)
    return dict(part=part, sha256=digest, digits=digits, left='blue' if swap else 'red')


def visual(question, *cards):
    return user([c['part'] for c in cards] + [{'type': 'text', 'text': question}])


class Images(Service):
    def turn(self, label, messages, *, stream=False, session=None, minimum=0, **options):
        self.client.label = label
        try:
            answer, finish, usage, _ = self.ask(messages, stream=stream, session=session,
                temperature=0, reasoning_effort='none', max_tokens=512, **options)
            cached = usage['prompt_tokens_details']['cached_tokens']
            check(cached >= minimum if minimum else cached == 0, (label, minimum, usage))
            points = self.events[label]
            check(not stream or points, label)
            self.log('result', id=self.ids[label], answer=answer, finish=finish, usage=usage,
                     first_ns=points[0] if points else None, gaps_ns=[b-a for a, b in zip(points, points[1:])])
            return answer, finish, usage
        finally:
            self.client.label = None

    def exact(self, label, messages, expected, **options):
        answer, finish, usage = self.turn(label, messages, **options)
        check(finish == 'stop' and answer['content'].strip() == expected, (label, expected, answer))
        return answer, usage['prompt_tokens']


def refusals(api, cfg, card, broken):
    before = [p.stat().st_size for p in (api.args.trace, api.args.schedule)]
    media_refusals(api)
    for parts in ([{'type': 'image'}], [{'type': 'image_url', 'image_url': 'data:image/png;base64,AA=='}],
                  [card['part'], broken],
                  [card['part']] * (cfg['image_limits']['count'] + 1),
                  [inline(Image.new('RGB', (2049, 2048)))[0]],
                  [inline(Image.new('RGB', (1, 81921)))[0]] * 2):
        api.ask([user(parts)], expected=400)
    err = api.ask([visual(OCR, card)], expected=400, max_tokens=cfg['context_length'] - 128)
    check(err['error']['code'] == 'context_length_exceeded', err)
    check(before == [p.stat().st_size for p in (api.args.trace, api.args.schedule)], 'invalid request dispatched')


def lanes(api, cards):
    ready = threading.Barrier(4)

    def send(i):
        card = cards[i]
        label = f'lane-{i}'
        ready.wait(timeout=30)
        api.exact(label, [visual(OCR, card)], card['digits'], stream=bool(i % 2), session=uuid.uuid4().hex)
        return api.ids[label]

    with ThreadPoolExecutor(4) as pool:
        keys = set(pool.map(send, range(4)))
    rows = [r for r in map(json.loads, api.args.schedule.read_text().splitlines()) if r['id'] in keys]
    slots = {r['slot'] for r in rows if r['phase'] == 'prefill'}
    check(len(slots) == 4, ('not four active lanes', slots))
    for key in keys:
        soft = [r for r in rows if r['id'] == key and r.get('image')]
        check(sum(r['after']-r['before'] for r in soft) == 128, key)
    api.log('lanes', slots=sorted(slots), ids=sorted(keys))


def fork(api, first, second):
    session = uuid.uuid4().hex
    prefix = [user('Reply only READY.')]
    answer, n = api.exact('text', prefix, 'READY', session=session)
    prefix.append(answer)
    for label, card in [('insert', first), ('fork', second)]:
        messages = prefix + [visual(OCR, card)]
        api.exact(label, messages, card['digits'], session=session, minimum=n, stream=True)
    api.exact('cold-fork', messages, second['digits'])
    ids = {api.ids[k]: k for k in ('insert', 'fork', 'cold-fork')}
    with api.args.trace.open() as trace:
        rows = [(ids[r['id']], r) for r in map(json.loads, trace) if r['id'] in ids]
    prompts = {k: r for k, r in rows if r['stage'] == 'prompt'}
    outputs = {k: r['ids'] for k, r in rows if r['stage'] != 'prompt'}
    ids = prompts['fork']['ids']
    check(ids == prompts['insert']['ids'] == prompts['cold-fork']['ids'], 'not a same-grid fork')
    check(prompts['fork']['cached'] <= ids.index(PATCH), 'stale projected rows reused')
    check(outputs['fork'] == outputs['cold-fork'] != outputs['insert'], outputs)
    api.log('fork', tokens=outputs, first_patch=ids.index(PATCH), cached=prompts['fork']['cached'])


def bridge(api, first, second):
    tools = [{'type': 'function', 'function': {'name': 'next_image', 'description': 'Get the next image.',
              'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}}]
    opts = dict(session=uuid.uuid4().hex, tools=tools)
    messages = [user('Reply only READY.')]
    answer, n = api.exact('tool-text', messages, 'READY', **opts)
    messages += [answer, visual('Call next_image once. Return only the six digits in the tool image.', first)]
    answer, finish, usage = api.turn('call', messages, minimum=n, stream=True, tool_choice='required', **opts)
    check(finish == 'tool_calls', answer)
    call, = answer['tool_calls']
    check(call['function']['name'] == 'next_image' and json.loads(call['function']['arguments']) == {}, call)
    messages += [answer, {'role': 'tool', 'tool_call_id': call['id'], 'content': [second['part']]}]
    answer, n = api.exact('returned', messages, second['digits'], minimum=usage['prompt_tokens'], **opts)
    messages += [answer, user('Which color is on the left in the tool image? Answer red or blue.')]
    api.exact('continued', messages, second['left'], stream=True, minimum=n, **opts)
    with api.args.schedule.open() as f:
        reused = [r['index'] for r in map(json.loads, f) if r['id'] == api.ids['continued'] and r.get('reused')]
    check(reused == [0, 1], ('projection reuse', reused))


def structured(api, card):
    fmt = {'type': 'json_schema', 'json_schema': {'name': 'ocr', 'schema': {'type': 'object',
           'properties': {'digits': {'type': 'string'}}, 'required': ['digits'], 'additionalProperties': False}}}
    answer, finish, _ = api.turn('schema', [visual('Return the six digits as a JSON object with key digits.', card)],
                                 response_format=fmt, stream=True)
    check(finish == 'stop' and json.loads(answer['content']) == {'digits': card['digits']}, answer)


def retry(api, card):
    messages = [visual(OCR, card)]
    for phase in ('vision', 'prefill'):
        session = uuid.uuid4().hex
        cancel(api, messages, session, phase)
        api.exact('retry-' + phase, messages, card['digits'], session=session, stream=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--schedule', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--block', type=int, choices=range(6), default=0)
    parser.add_argument('--timeout', type=float, default=900)
    parser.set_defaults(mode='images')
    api = Images(parser.parse_args())
    cfg = api.exchange(RUNTIME)
    api.activation = cfg['activation']
    check(cfg['capabilities']['image'] and cfg['slots'] == 4 and not cfg['qualified'], cfg)
    check(not api.args.trace.stat().st_size and not api.args.schedule.stat().st_size, 'fresh logs required')
    cards = [panel(api.args.block, i) for i in range(4)]
    a, b = cards[:2]
    odd, digest = inline(Image.new('RGBA', (83, 41), (220, 20, 20, 196)))
    jpeg, broken, jpeg_digest = jpeg_probe()
    api.log('inputs', block=api.args.block, font=hashlib.sha256(FONT.read_bytes()).hexdigest(),
            panels=[c['sha256'] for c in cards], odd=digest, jpeg=jpeg_digest)
    api.attempt('refusals', lambda: refusals(api, cfg, a, broken))
    api.attempt('jpeg', lambda: api.exact('jpeg', [visual(SPATIAL, {'part': jpeg})], 'red'))
    api.attempt('odd-alpha', lambda: api.exact('odd-alpha', [visual('What color is this? Answer red or blue.', {'part': odd})], 'red'))
    api.attempt('lanes', lambda: lanes(api, cards))
    for i, card in enumerate(cards):
        label = f'spatial-{i}'
        api.attempt(label, lambda: api.exact(label, [visual(SPATIAL, card)], card['left'], stream=i % 2 == 0))
    api.attempt('fork', lambda: fork(api, a, b))
    api.attempt('order', lambda: api.exact('order', [visual('Return only the six digits in the first image.', b, a)], b['digits']))
    api.attempt('schema', lambda: structured(api, a))
    api.attempt('bridge', lambda: bridge(api, a, b))
    api.attempt('retry', lambda: retry(api, b))
    api.verify_trace(api.args.trace)
    api.log('failed' if api.failures else 'complete', failures=api.failures, completions=len(api.answers))
    return int(bool(api.failures))


if __name__ == '__main__':
    raise SystemExit(main())

"""Build ADR-070 B3 image inputs, not model results or rendered token spans.

Run python3 scripts/four_agent/adr070_images.py NEW_EXTERNAL_DIRECTORY.
Verify manifest.json against the emitted digest, then resolve each request's
image parts by SHA-256 from media, in list order. Only request is model input;
replace each image reference with its decoded pixels. Prepend carrier filler
inside the first text part before rendering. Fork at that shared text for
changed media; separately exercise the frozen cache and length policies.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
import zlib

from PIL import Image, ImageChops, ImageDraw, ImageFont, features, __version__

from adr070_gates import ROOT, load, require

SEAL = 'c754aa40f8d50b24e84907ca337be2ece6c7eed57c0d33902077bd948419d36a'
FONT = Path('/System/Library/Fonts/Menlo.ttc')
FONT_SHA = 'f2d400484a6aace67980730ec0a9ef24ce9e535a2604f118e6fdc2510021b85f'
QUESTIONS = {'image_ocr': 'Return only the six digits.',
             'spatial': 'Which color is on the left? Answer red or blue.'}
DIGITS = {'type': 'string', 'pattern': '^[0-9]{6}$'}


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()


def ink(text, font):
    mask = Image.new('L', (640, 160))
    ImageDraw.Draw(mask).text((320, 80), text, font=font, fill=255, anchor='mm')
    return mask.crop(mask.getbbox())


def render(text, blue_left, font):
    image = Image.new('RGB', (640, 320), 'white')
    mask = ink(text, font)
    image.paste('black', ((640-mask.width)//2, (160-mask.height)//2,
                          (640+mask.width)//2, (160+mask.height)//2), mask)
    draw = ImageDraw.Draw(image)
    draw.rectangle((100, 180, 219, 299), fill='red')
    draw.ellipse((420, 180, 539, 299), fill='blue')
    if blue_left:
        bottom = image.crop((0, 160, 640, 320))
        image.paste(bottom.transpose(Image.Transpose.FLIP_LEFT_RIGHT), (0, 160))
    return image


def inspect(image, glyphs):
    """Read back PNG pixels without using lane, variant or intended answers."""
    require(image.format == 'PNG' and image.mode == 'RGB' and image.size == (640, 320)
            and not image.info, 'unexpected PNG format or metadata')
    upper = image.crop((0, 0, 640, 160))
    r, g, b = upper.split()
    require(r == g == b and r.getextrema() == (0, 255), 'not black on white')
    mask = ImageChops.invert(r)
    x, y, right, bottom = mask.getbbox()
    require(abs(x+right-640) <= 1 and abs(y+bottom-160) <= 1, 'off-center label')
    digits = ''
    for occupied, columns in groupby(range(640), mask.getprojection()[0].__getitem__):
        if occupied:
            segment = mask.crop((next(columns), 0, max(columns)+1, 160))
            digits += glyphs[segment.crop(segment.getbbox()).tobytes()]
    require(len(digits) == 6, 'not six glyphs')

    # Count every nonwhite pixel; check the circle against an independent
    # radial bound (only boundary pixels may differ from a mathematical disk).
    colors = []
    for start in (0, 320):
        tile = image.crop((start, 160, start+320, 320))
        box = ImageChops.invert(tile).getbbox()
        require(box == (100, 20, 220, 140), 'shape bounds')
        shape = tile.crop(box)
        if shape.getcolors() == [(14400, (255, 0, 0))]:
            colors.append('red')
        else:
            for n, pixel in enumerate(shape.get_flattened_data()):
                radius2 = (n % 120 - 59.5)**2 + (n // 120 - 59.5)**2
                require((pixel == (0, 0, 255) and radius2 <= 61**2) or
                        (pixel == (255, 255, 255) and radius2 >= 59**2), 'not blue circle')
            colors.append('blue')
    require(set(colors) == {'red', 'blue'}, 'missing color')
    return {'image_ocr': digits, 'spatial': colors[0]}


def cases(order, media):
    pair = len(order) == 2
    for panel, question in QUESTIONS.items():
        answers = [media[key]['answers'][panel] for key in order]
        prompt = question
        if pair:
            prompt = ('For each image in order, apply this instruction: ' + question +
                      ' Return the two answers separated by one space.')
        content = [{'type': 'text', 'text': prompt}]
        content.extend({'type': 'image', 'sha256': key} for key in order)
        request = {'messages': [{'role': 'user', 'content': content}]}
        yield panel, request, ' '.join(answers)
        if panel == 'image_ocr':
            fields = ['first', 'second'] if pair else ['digits']
            schema = {'type': 'object', 'properties': dict.fromkeys(fields, DIGITS),
                      'required': fields, 'additionalProperties': False}
            fmt = {'type': 'json_schema', 'json_schema': {
                'name': 'ocr', 'strict': True, 'schema': schema}}
            instruction = ('Read the six digits from each image in order. Return JSON with '
                           'string fields ' + ' and '.join(fields) + '.')
            parts = [{'type': 'text', 'text': instruction}, *content[1:]]
            yield panel, {'messages': [{'role': 'user', 'content': parts}],
                          'response_format': fmt}, dict(zip(fields, answers))


def build(out):
    plan = load(SEAL)
    require(not out.is_relative_to(ROOT), 'output must be external')
    data = FONT.read_bytes()
    require(sha256(data).hexdigest() == FONT_SHA, 'Menlo collection changed')
    font = ImageFont.truetype(BytesIO(data), 72, index=0, layout_engine=ImageFont.Layout.BASIC)
    require(font.getname() == ('Menlo', 'Regular'), 'unexpected face')
    glyphs = {ink(str(i), font).tobytes(): str(i) for i in range(10)}
    out.mkdir(parents=True, exist_ok=False)
    media, probes = {}, []
    for index in range(24):
        b, i = divmod(index, 4)
        keys = []
        for changed in (False, True):
            # Nine's complement changes every digit, preserving six places.
            number = 700000 + index
            digits = str(999999-number if changed else number)
            image = render(digits, bool((b+i) % 2) ^ changed, font)
            path = out / f'{index:02d}-{int(changed)}.png'
            with path.open('xb') as stream:
                image.save(stream, format='PNG', compress_level=6)
            raw = path.read_bytes()
            key = sha256(raw).hexdigest()
            require(key not in media, 'duplicate media')
            with Image.open(BytesIO(raw)) as decoded:
                answers = inspect(decoded, glyphs)
            expected = (299999 if changed else 700000) + (-1 if changed else 1)*(4*b+i)
            require(answers == {'image_ocr': str(expected),
                                'spatial': ('red', 'blue')[(b+i+changed) % 2]},
                    'decoded media mismatch')
            media[key] = {'path': path.name, 'answers': answers}
            keys.append(key)
        a, c = keys
        for variant, order in [('canonical', [a]), ('changed', [c]),
                               ('forward', [a, c]), ('reverse', [c, a])]:
            for panel, request, answer in cases(order, media):
                probes.append({'block': b, 'lane': i, 'variant': variant, 'panel': panel,
                               'request': request, 'request_sha256': sha256(encode(request)).hexdigest(),
                               'comparison': 'json_exact' if isinstance(answer, dict) else 'trim_exact',
                               'expected': answer})
    manifest = {'schema': 'hf2q.adr070.image-inputs.v1', 'freeze_sha256': SEAL,
                'generator_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
                'workload': {k: plan['workload'][k] for k in ('images', 'inputs', 'cache', 'cross')},
                'recipe': {'font': str(FONT), 'font_sha256': FONT_SHA, 'index': 0,
                           'face': 'Menlo Regular', 'points': 72, 'scale': 1, 'layout': 'BASIC',
                           'pillow': __version__, 'freetype': features.version('freetype2'),
                           'zlib': zlib.ZLIB_RUNTIME_VERSION, 'compression': 6,
                           'changed': '999999 minus canonical; reflect lower half horizontally',
                           'geometry': 'center ink floor; 120px shapes centered at (160,240),(480,240)'},
                'carrier': 'Prepend filler in first text part. Resolve images by SHA256 in order. No token counts.',
                'request_hash': 'SHA256 of compact sorted-key ASCII JSON before carrier filling',
                'media': media, 'probes': probes}
    payload = encode(manifest) + b'\n'
    with (out / 'manifest.json').open('xb') as stream:
        stream.write(payload)
    digest = sha256(payload).hexdigest()
    with (out / 'manifest.sha256').open('x') as stream:
        stream.write(f'{digest}  manifest.json\n')
    print(digest, len(media), 'PNGs,', len(probes), 'request inputs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    build(parser.parse_args().output.resolve())

"""Replay V0's independent policy vectors and actual AVFoundation reads, not serving."""
import __future__
import argparse
import ast
import base64
import hashlib
import json
import math
import re
import subprocess
import tempfile
import urllib.request
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from adr069_video_samples import RGB, movie

SCRIPTS = Path(__file__).resolve().parent
RESEARCH = SCRIPTS.parent / 'docs/research'
SCHEMA = json.loads((RESEARCH / 'adr069-qwen4-video-v1.json').read_bytes())
POLICY = SCHEMA['x-hf2q']
CLIP = POLICY['per_clip']
REQUEST = POLICY['per_request']


def check(value, message):
    if not value:
        raise ValueError(message)


def refused(code, fn, *args):
    try:
        fn(*args)
    except ValueError as error:
        check(str(error) == code, (code, str(error)))
        return
    raise ValueError(f'expected refusal: {code}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources(directory, checkpoint, fetch):
    recipe = json.loads((SCRIPTS / 'fixtures/adr069-oracle.json').read_bytes())

    def locked(filename, key):
        data = (RESEARCH / filename).read_bytes()
        check(sha(data) == recipe[key], filename)
        return json.loads(data)

    tv = locked('adr069-070-reference-sources.json', 'sources_sha256')['sources']['T']
    ck = locked('adr069-target-payload-receipt.json', 'payload_receipt_sha256')
    for pin, key in [(tv, 'processor'), (ck, 'checkpoint')]:
        check(pin['repo'] + '@' + pin['revision'] == POLICY[key], key)
    name = 'src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py'
    path = directory / Path(name).name
    if fetch and not path.exists():
        url = f"https://raw.githubusercontent.com/{tv['repo']}/{tv['revision']}/{name}"
        with urllib.request.urlopen(url, timeout=20) as stream:
            body = stream.read(128_001)
        check(sha(body) == tv['sha256'][name], name)
        directory.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as dest:
            dest.write(body)
    with path.open('rb') as stream:
        data = {path.name: stream.read(128_001)}
    check(sha(data[path.name]) == tv['sha256'][name], name)
    for filename in ('processing_qwen4.py', 'video_preprocessor_config.json', 'encoding_qwen4.py',
                     'config.json', 'LICENSE'):
        member = ck['files'][filename]
        with (checkpoint / filename).open('rb') as stream:
            body = stream.read(member['size'] + 1)
        check(sha(body) == member['sha256'], filename)
        data[filename] = body
    return data


def reference(data):
    # Compile just verified method bodies and literal sampling defaults, no imports,
    # registration, model initialization or dynamic checkpoint loader.
    def extract(filename, class_name, methods, attributes=()):
        tree = ast.parse(data[filename])
        cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name]
        nodes = []
        for node in tree.body + cls.body:
            if isinstance(node, ast.FunctionDef) and node.name in methods:
                nodes.append(node)
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in attributes:
                    setattr(video, node.targets[0].id, ast.literal_eval(node.value))
        check(len(nodes) == len(methods), filename)
        scope = {'np': np, 'math': math}
        exec(compile(ast.Module(nodes, []), filename, 'exec', flags=__future__.annotations.compiler_flag), scope)
        return SimpleNamespace(**{key: scope[key] for key in methods})

    video = SimpleNamespace(**json.loads(data['video_preprocessor_config.json']))
    tv = extract('video_processing_qwen3_vl.py', 'Qwen3VLVideoProcessor', ['sample_frames', 'smart_resize'],
                 ['min_frames', 'max_frames', 'fps', 'cap_pixels_per_frame'])
    check((video.min_frames, video.max_frames, video.fps, video.cap_pixels_per_frame)
          == (4, 768, POLICY['target_fps'], None), 'sampling defaults')
    p = extract('processing_qwen4.py', 'Qwen4VLProcessor', ['replace_video_token', '_calculate_timestamps'])
    model = json.loads(data['config.json'])
    check([model[k] for k in ('vision_start_token_id', 'video_token_id', 'vision_end_token_id')]
          == [248053, 248057, 248054], 'video control IDs')
    p.video_processor = video
    p.vision_start_token, p.video_token, p.vision_end_token = '<|vision_start|>', '<|video_pad|>', '<|vision_end|>'
    p._calculate_timestamps = p._calculate_timestamps.__get__(p)
    return tv, p


def wire(role, raw):
    # Independent reader for the closed schema subset plus semantic base64 checks.
    def unique(items):
        obj = dict(items)
        check(len(obj) == len(items), 'duplicate')
        return obj

    check(role in POLICY['roles'], 'role')
    part = json.loads(raw, object_pairs_hook=unique)
    check(isinstance(part, dict) and set(part) == set(SCHEMA['required']), 'fields')
    for name, rule in SCHEMA['properties'].items():
        if 'const' in rule:
            check(part[name] == rule['const'], name)
    encoded = part['data']
    rule = SCHEMA['properties']['data']
    check(isinstance(encoded, str) and rule['minLength'] <= len(encoded) <= rule['maxLength']
          and len(encoded) % 4 == 0 and re.fullmatch(rule['pattern'], encoded), 'base64')
    check(len(encoded) // 4 * 3 - encoded.count('=') <= CLIP['max_bytes'], 'bytes')
    body = base64.b64decode(encoded, validate=True)
    check(base64.b64encode(body).decode() == encoded, 'padding')
    return body


def schema_cases(body):
    good = {'type': 'hf2q_video_v1', 'media_type': 'video/mp4', 'data': base64.b64encode(body).decode()}
    for role in ('user', 'tool'):
        check(wire(role, json.dumps(good)) == body, 'roundtrip')
    refused('role', wire, 'assistant', json.dumps(good))
    refused('duplicate', wire, 'user', '{"data":"AAAA",' + json.dumps(good)[1:])
    for key in ('fps', 'num_frames', 'url', 'path', 'timestamps', 'video_url'):
        refused('fields', wire, 'user', json.dumps({**good, key: 2}))
    for key, values in [('type', ['video', 'video_url', 'hf2q_video_v2']), ('media_type', ['video/webm'])]:
        for value in values:
            refused(key, wire, 'user', json.dumps({**good, key: value}))
    for data in [None, '', 'abc', 'data:video/mp4;base64,AA==', 'https://host', 'AA==\n', '____']:
        refused('base64', wire, 'user', json.dumps({**good, 'data': data}))
    refused('padding', wire, 'user', json.dumps({**good, 'data': 'AB=='}))


def admit_timing(nominal, pts, deltas):
    check(nominal is not None and math.isfinite(nominal) and 0 < nominal <= CLIP['max_fps'], 'fps')
    check(CLIP['min_frames'] <= len(pts) == len(deltas) <= REQUEST['max_decoded_frames'], 'count')
    check(all(d > 0 for d in deltas) and len(set(deltas)) == 1, 'cadence')
    check(all(t == i * deltas[0] for i, t in enumerate(pts)), 'order')
    rate = 1 / deltas[0]
    check(np.float32(rate) == np.float32(nominal), 'rate')
    check(sum(deltas) <= REQUEST['max_seconds'], 'duration')
    return float(rate)


def plan(tv, processor, count, fps, height=64, width=64):
    video = processor.video_processor
    metadata = SimpleNamespace(total_num_frames=count, fps=fps)
    indices = tv.sample_frames(video, metadata)
    metadata.frames_indices = indices
    h, w = tv.smart_resize(len(indices), height, width, video.temporal_patch_size,
                           video.patch_size * video.merge_size, video.size['shortest_edge'], video.size['longest_edge'])
    grid = [(len(indices) + 1) // 2, h // 16, w // 16]
    replacement = processor.replace_video_token(processor, {'video_grid_thw': np.array([grid]),
                                                            'video_metadata': [metadata]}, 0)
    labels = re.findall(r'<([0-9.]+) seconds>', replacement)
    pads = grid[1] * grid[2] // 4
    check(replacement == ''.join(f'<{label} seconds><|vision_start|>' + '<|video_pad|>' * pads
                                 + '<|vision_end|>' for label in labels), 'expansion')
    check(len(labels) == grid[0], 'segment count')
    return {'indices': indices.tolist(), 'labels': labels, 'grid': grid, 'pads': pads * grid[0]}


def budget(tv, p, body_bytes, clips):
    check(body_bytes <= REQUEST['max_http_bytes'], 'body')
    check(len(clips) <= REQUEST['max_clips'], 'clips')
    size = count = seconds = pixels = padded = resized = pads = surface = 0
    for length, height, width, frames, fps in clips:
        check(0 < length <= CLIP['max_bytes'], 'clip_bytes')
        check(CLIP['min_side'] <= min(height, width) and max(height, width) <= CLIP['max_side']
              and height % 2 == width % 2 == 0 and height * width <= CLIP['max_frame_pixels'], 'geometry')
        size += length
        count += frames
        seconds += frames / Fraction(fps)
        pixels += frames * height * width
        check(size <= REQUEST['max_bytes'], 'bytes')
        check(count <= REQUEST['max_decoded_frames'], 'frames')
        check(seconds <= REQUEST['max_seconds'], 'duration')
        check(pixels <= REQUEST['max_decoded_pixels'], 'pixels')
        expansion = plan(tv, p, frames, float(fps), height, width)
        t, h, w = expansion['grid']
        padded += t * 2
        resized += t * 2 * h * w * 256
        pads += expansion['pads']
        surface = max(surface, height * (2 * ((4 * width + 255) // 256 * 256) + 3 * width))
    check(padded <= REQUEST['max_padded_frames'], 'padded')
    check(resized <= REQUEST['max_resized_pixels'], 'resized')
    check(pads <= REQUEST['max_video_pads'], 'pads')
    staging = (2 * body_bytes + 2 * size + 262144 + 64 * (count + len(clips))
               + surface + 15 * resized + 8192 * pads)
    check(staging <= REQUEST['max_staging_bytes'], 'staging')
    return dict(frames=count, pixels=pixels, padded=padded, resized=resized, pads=pads, staging=staging)


def budget_cases(tv, p):
    clip = (1024, 64, 64, 6, 2)
    refused('body', budget, tv, p, 8388609, [clip])
    refused('clips', budget, tv, p, 8192, [clip] * 3)
    refused('bytes', budget, tv, p, 8388608, [(2621441, *clip[1:])] * 2)
    refused('geometry', budget, tv, p, 8192, [(1024, 1082, 1920, 6, 2)])
    refused('pixels', budget, tv, p, 8192, [(1024, 1080, 1920, 145, 30)])
    refused('duration', budget, tv, p, 8192, [(1024, 64, 64, 61, 2)] * 2)
    refused('frames', budget, tv, p, 8192, [(1024, 64, 64, 901, 60)] * 2)
    refused('resized', budget, tv, p, 8192, [(1024, 1024, 1024, 16, 2)] * 2)
    exact = budget(tv, p, 8192, [(1024, 1024, 1024, 24, 2)])
    check(exact['pads'] == 12288 and exact['resized'] == 25165824, 'inclusive expansion')
    pair = budget(tv, p, 8192, [clip, (1024, 64, 64, 6, 4)])
    check(pair == dict(frames=12, pixels=49152, padded=10, resized=40960, pads=20,
                       staging=2*8192 + 4096 + 262144 + 896 + 45056 + 614400 + 163840), pair)
    return {'pair': pair, 'at_pixel_limit': exact}


def boundaries(tv, p):
    for rate in (None, 0, -1, float('nan'), float('inf'), 61):
        refused('fps', admit_timing, rate, [0, 1], [1, 1])
    for pts in ([0, 0], [0, 2], [-1, 0], [1, 0]):
        refused('order', admit_timing, 1, pts, [1, 1])
    refused('count', admit_timing, 1, [0], [1])
    refused('count', admit_timing, 30, range(1801), [1] * 1801)
    refused('duration', admit_timing, 1, range(61), [1] * 61)
    refused('cadence', admit_timing, 1, [0, 1], [1, 2])
    refused('rate', admit_timing, 24, [0, 1], [1, 1])
    check(admit_timing(1, range(60), [1] * 60) == 1, 'inclusive duration')
    tick = Fraction(1001, 30000)
    exact = admit_timing(30000 / 1001, [i * tick for i in range(6)], [tick] * 6)
    cases = [(2, 2, [0, 1], ['0.2']), (3, 2, [0, 1, 2], ['0.2', '1.0']),
             (6, exact, [0, 2, 3, 5], ['0.0', '0.1']), (6, 2, list(range(6)), ['0.2', '1.2', '2.2']),
             (6, 4, [0, 2, 3, 5], ['0.2', '1.0']), (9, 4, [0, 3, 5, 8], ['0.4', '1.6']),
             (10, 4, [0, 2, 4, 7, 9], ['0.2', '1.4', '2.2'])]
    results = []
    for n, fps, indices, labels in cases:
        actual = plan(tv, p, n, fps)
        check(actual == dict(indices=indices, labels=labels, grid=[len(labels), 4, 4], pads=4 * len(labels)), actual)
        results.append(dict(n=n, fps=fps, **actual))
    # Source-only clamp is outside v1 admission; never truncate an overlong request to it.
    check(len(tv.sample_frames(p.video_processor, SimpleNamespace(total_num_frames=769, fps=1))) == 768, 'clamp')
    check(plan(tv, p, 2, 2, 32, 32)['grid'] == [1, 4, 4], 'minimum upscale')
    check(plan(tv, p, 120, 2, 1024, 1024)['grid'] == [60, 28, 28], 'aggregate pixel resize')
    return results


def containers(directory, tv, processor):
    clip = movie([150] * 6)
    schema_cases(clip)
    samples = {'slow': movie([300] * 6, fps=2), 'fast': clip, 'odd': movie([300] * 3, fps=2),
               'variable': movie([100, 200] * 3), 'missing': movie([0] * 6),
               'wrong_brand': movie([150] * 6, brand=b'qt  '), 'truncated': clip[:8],
               'wrong_codec': movie([150] * 6, codec=b'jpeg'),
               'before': clip, 'during': clip}
    paths = []
    for name, sample in samples.items():
        path = directory / (name + '.mp4')
        path.write_bytes(sample)
        paths.append(path)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'probe'
        subprocess.run(['xcrun', 'swiftc', '-parse-as-library', '-target', 'arm64-apple-macosx14.0',
                        SCRIPTS / 'adr069_video_probe.swift', '-o', exe], check=True, timeout=45)
        reports = json.loads(subprocess.check_output([exe, *paths], timeout=15))
    for name, code in [('variable', 'variable'), ('missing', 'timing'), ('wrong_brand', 'container'),
                       ('wrong_codec', 'codec'),
                       ('truncated', 'container'), ('before', 'cancelled'), ('during', 'cancelled')]:
        report = reports[name]
        check(report['result'] == code and report['startedDecode'] == (name == 'during')
              and len(report['rgb']) == (2 if name == 'during' else 0), (name, report))
    check(reports['variable']['nominal'] == 4 and reports['variable']['durations'] == [100, 200] * 3
          and reports['variable']['pts'] == [0, 100, 300, 400, 600, 700], 'VFR disguised as 4 fps')
    for name, fps, n, indices in [('slow', 2, 6, list(range(6))), ('fast', 4, 6, [0, 2, 3, 5]), ('odd', 2, 3, [0, 1, 2])]:
        report = reports[name]
        check(report['result'] == 'ok' and report['startedDecode'] and report['nominal'] == fps
              and report['decodedPTS'] == report['pts']
              and report['pts'] == [i * 600 // fps for i in range(n)] and report['durations'] == [600 // fps] * n,
              (name, report))
        for actual, expected in zip(report['rgb'], RGB[:n], strict=True):
            check(max(abs(a - b) for a, b in zip(actual, expected, strict=True)) <= 2, (actual, expected))
        rate = admit_timing(report['nominal'], [Fraction(t, 600) for t in report['pts']],
                            [Fraction(t, 600) for t in report['durations']])
        report['plan'] = plan(tv, processor, n, rate)
        check(report['plan']['indices'] == indices, (name, report))
    for name, sample in samples.items():
        reports[name]['sha256'] = sha(sample)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--fetch', action='store_true', help='fetch only the missing pinned video processor')
    parser.add_argument('--output', type=Path, required=True, help='new directory outside the checkout')
    args = parser.parse_args()
    for path in (args.output, args.sources):
        check(not path.resolve().is_relative_to(SCRIPTS.parent) and not path.resolve().is_relative_to(args.checkpoint.resolve()),
              'use an external scratch directory')
    verified = sources(args.sources, args.checkpoint, args.fetch)
    tv, processor = reference(verified)
    cases = boundaries(tv, processor)
    budgets = budget_cases(tv, processor)
    args.output.mkdir(parents=True)
    reports = containers(args.output, tv, processor)
    result = {'policy': POLICY['policy'], 'schema_sha256': sha((RESEARCH / 'adr069-qwen4-video-v1.json').read_bytes()),
              'sources': {k: sha(v) for k, v in verified.items()}, 'sampling': cases, 'containers': reports,
              'accounting': budgets}
    body = (json.dumps(result, indent=2, sort_keys=True) + '\n').encode()
    (args.output / 'review.json').write_bytes(body)
    print(f"{POLICY['policy']} PASS: {len(cases)} sampling vectors, {len(reports)} containers; review {sha(body)}")


if __name__ == '__main__':
    main()

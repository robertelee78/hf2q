"""Developer-only V1 fixture producer. Execute the B1 processor expressions,
never a locally installed Transformers or unverified checkpoint code.
"""
import ast
import base64
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from adr069_video_samples import RGB, movie
from test_adr069_video_contract import plan, reference, sources
from adr069_oracle import reference as b2
from adr069_oracle.reference import require, sha, verified


IMAGE = 'image_processing_qwen2_vl.py'
VIDEO = 'video_processing_qwen3_vl.py'


def pinned(directory, target):
    data = sources(directory, target, False)
    recipe = json.loads(b2.RECIPE.read_bytes())
    lock = json.loads(verified(b2.LOCK.read_bytes(), recipe['sources_sha256'], b2.LOCK))['sources']['T']
    for name in (IMAGE, 'vision_utils.py', b2.MODEL):
        digest, = [v for k, v in lock['sha256'].items() if k.endswith('/' + name)]
        data[name] = verified((directory / name).read_bytes(), digest, name)
    cfg, index, receipt = b2.checkpoint_metadata(target)
    name = 'preprocessor_config.json'
    data[name] = verified((target / name).read_bytes(), receipt['files'][name]['sha256'], name)
    return data, cfg, index, receipt


def methods(data, name):
    cls_name = 'Qwen2VLImageProcessor' if name == IMAGE else 'Qwen3VLVideoProcessor'
    tree = ast.parse(data[name])
    cls, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls_name]
    scope = {'torch': torch, 'math': math}
    b2.declarations(data[name], name, lambda node: getattr(node, 'name', '') == 'smart_resize', scope)
    method, = [node for node in cls.body if getattr(node, 'name', '') == 'patchify']
    b2.declarations(ast.unparse(method), name, lambda node: True, scope)
    return scope['smart_resize'], scope['patchify']


def decode_fixture(root):
    path = root / 'av.mp4'
    path.write_bytes(movie([150] * 6))
    probe = b2.ROOT / 'scripts/adr069_video_probe.swift'
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'probe'
        subprocess.run(['xcrun', 'swiftc', '-parse-as-library', '-D', 'ADR069_V1', '-target',
                        'arm64-apple-macosx14.0', probe, '-o', exe], check=True, timeout=45)
        info = json.loads(subprocess.check_output([exe, path], timeout=15))['av']
    require(info['result'] == 'ok' and info['pts'] == info['decodedPTS'] == list(range(0, 900, 150))
            and info['durations'] == [150] * 6 and info['nominal'] == 4, 'AVFoundation sample identity')
    frames = np.stack([np.frombuffer(base64.b64decode(s, validate=True), dtype='u1').reshape(64, 64, 3)
                       for s in info.pop('decodedRGB')])
    require(frames.shape == (6, 64, 64, 3), 'decoded count')
    errors = np.abs(frames[:, 32, 32].astype('i4') - np.array(RGB))
    require(errors.max() <= 2, 'V0 color controls')
    info.update(center_peak=int(errors.max()), frames_sha256=[sha(frame) for frame in frames],
                container_sha256=sha(path.read_bytes()), probe_sha256=sha(probe.read_bytes()))
    (root / 'decoded.json').write_text(json.dumps(info, sort_keys=True))
    return frames


def pattern(h, w, phase=0):
    y, x = np.indices((h, w))
    return np.stack([71*x + 13*y, 9*x + 5*y, 7*x + 41*y + phase], -1).astype('u1')


def prepare(root, data, image=None):
    tv, processor = reference(data)
    smart_image, patch_image = methods(data, IMAGE)
    _, patch_video = methods(data, VIDEO)
    cases, inputs, identities = {}, {}, {}
    # Include a real encoded movie and the decoded-RGB boundary separately:
    # V0's small AVC fixture has aligned dimensions. The odd raster sequence
    # forces actual resampling, timestamp rounding and repeat-last padding.
    videos = {'av': (decode_fixture(root), 4),
              'odd': (np.stack([pattern(74, 94, i*17) for i in range(10)]), 4)}
    images = {'resize': pattern(240, 336)}
    if image:
        with Image.open(image) as src:
            require(src.format == 'PNG' and src.mode == 'RGB' and src.width * src.height <= 1024**2,
                    'use a bounded RGB PNG for the matched image')
            images['image'] = np.asarray(src)
        (root / 'image.png').write_bytes(image.read_bytes())
    else:
        panel = np.zeros((256, 256, 3), dtype='u1')
        panel[:, :128, 0] = panel[:, 128:, 1] = 255
        images['image'] = panel
    for name, item in {**images, **videos}.items():
        video = name in videos
        cfg = json.loads(data['video_preprocessor_config.json' if video else 'preprocessor_config.json'])
        p, t, m = (cfg[k] for k in ('patch_size', 'temporal_patch_size', 'merge_size'))
        require((p, t, m) == (16, 2, 2) and cfg['image_mean'] == cfg['image_std'] == [0.5]*3,
                'unsupported pinned processor geometry')
        if video:
            frames, fps = item
            count, h, w, _ = frames.shape
            recipe = plan(tv, processor, count, fps, h, w)
            indices = recipe['indices']
            stamps = ['<' + value + ' seconds>' for value in recipe['labels']]
            grid = recipe['grid']
            rh, rw = grid[1]*p, grid[2]*p
            for i, frame in enumerate(frames):
                (root / f'{name}.{i}.rgb').write_bytes(frame.tobytes())
            cases[name] = dict(kind='video', width=w, height=h, count=count, timescale=600,
                               duration=600//fps, nominal_fps=fps)
        else:
            path = root / f'{name}.png'
            if not path.exists():
                Image.fromarray(item).save(path)
            frames = np.asarray(Image.open(path).convert('RGB'))[None]
            _, h, w, _ = frames.shape
            size = cfg['size']
            rh, rw = smart_image(h, w, p*m, size['shortest_edge'], size['longest_edge'])
            grid, indices, stamps = [1, rh//p, rw//p], [0], []
            cases[name] = dict(kind='image')
        # CPU Torchvision's uint8 antialiased bicubic primitive. Fuse rescaling
        # with mean/std in byte units rather than normalizing an already-rounded float.
        selected = torch.from_numpy(frames[indices]).permute(0, 3, 1, 2).contiguous()
        resized = F.interpolate(selected, size=(rh, rw), mode='bicubic', align_corners=False, antialias=True)
        frame_ids = [dict(index=i, decoded_sha256=sha(frames[i]),
                          resized_sha256=sha(rgb.permute(1, 2, 0).contiguous().numpy()))
                     for i, rgb in zip(indices, resized, strict=True)]
        if len(frame_ids) % 2:
            frame_ids.append(frame_ids[-1])
        normalized = (resized.float() - 127.5) / 127.5
        if video:
            patches, *dims = patch_video(None, normalized.unsqueeze(0), p, m, t)
        else:
            patches, gh, gw = patch_image(None, normalized, p, m, t)
            dims = [1, gh, gw]
        require(dims == grid, 'smart_resize and patchify disagree')
        inputs[name] = patches[0].contiguous(), torch.tensor([grid])
        identities[name] = dict(grid=grid, timestamps=stamps, frames=frame_ids, pads=len(patches[0])//4)
        (root / f'{name}.patches').write_bytes(patches[0].numpy().tobytes())
    (root / 'processor.json').write_text(json.dumps(identities, sort_keys=True))
    return cases, inputs

"""ADR-070 V1 developer proof. Never imported by the product.

prepare OUT --tape control.npz --source H_ROOT
  Produce sealed B2 inputs and a direct 23-block CPU reference from H.
Run the ignored Rust inkling_vision_capture test with HF2Q_UNSAFE_EXPERIMENTS=1,
ADR070_VISION=OUT, ADR070_BUNDLE=C2_DESCRIPTOR, ADR070_ORIGIN=runtime_source
(or precompiled_metallib) and the corresponding native compilation settings.
compare OUT --origin runtime_source
  Verify raw captures independently, retaining NPZ, JSON and per-site CSV.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import torch
import torch.nn.functional as fn
from safetensors import safe_open
from safetensors.torch import save_file

from adr070_oracle import vision
from adr070_oracle.common import Weights, bf, record, summary

FIXTURES = Path(__file__).resolve().parent / 'fixtures'
B2 = ('image0', 'image1', 'realVision')
H = ('official0', 'official1')
ORIGINS = ('runtime_source', 'precompiled_metallib')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def synthetic(width, output, depth):
    """Reconstruct only B2's seeded weights, not any expected activations."""
    w = Weights('vision')
    result = {
        'v.patch_embd.weight': w('patch', width, 1200),
        'v.position_embd.weight': w('position', 1024, width, scale=.2),
        'v.class_embd': w('cls', width, scale=1),
        'v.cls_position_embd': w('cls_pos', width, scale=.2),
        'v.pre_ln.weight': w('pre.gain', width, base=1, scale=.1),
        'v.pre_ln.bias': w('pre.bias', width, scale=.1),
        'mm.0.weight': w('in', 4 * width, 4 * width),
        'mm.2.weight': w('out', output, 4 * width),
    }
    for i in range(depth):
        layer = Weights(f'vision{i}')
        prefix = f'v.blk.{i}.'
        for j, key in enumerate(('before', 'after'), start=1):
            result[f'{prefix}ln{j}.weight'] = layer(key + '.gain', width, base=1, scale=.1)
            result[f'{prefix}ln{j}.bias'] = layer(key + '.bias', width, scale=.1)
            result[f'{prefix}ls{j}.gamma'] = layer(f'lambda{j}', width, base=.2)
        for key, name in zip(('q', 'k', 'v', 'o', 'fc1', 'fc2'),
                             ('attn_q', 'attn_k', 'attn_v', 'attn_out', 'ffn_up', 'ffn_down'), strict=True):
            n = width * (4 if key == 'fc1' else 1)
            k = width * (4 if key == 'fc2' else 1)
            result[prefix + name + '.weight'] = layer(key, n, k)
            result[prefix + name + '.bias'] = layer(key + '.bias', n, scale=.05)
    return {name: value.bfloat16() for name, value in result.items()}


def official(source, image, tape, path):
    """Independent H-name reader and B2 operations. No GGUF or candidate input."""
    def get(key):
        return source.get_tensor('model.visual.' + key).float()

    def norm(key, x):
        return bf(fn.layer_norm(x, (1024,), get(key + '.weight'), get(key + '.bias'), 1e-5))

    def linear(key, x, bias=True):
        y = x @ get(key + '.weight').T
        return bf(y + get(key + '.bias') if bias else y)

    blocks, grid = vision.pixels(image)
    _, rows, cols = grid
    pixels = bf(blocks).view(-1, 2, 20, 2, 20, 3).transpose(2, 3).reshape(-1, 1200)
    base = 'backbone.embeddings.'
    patch = linear(base + 'patch_embedding', pixels, False)
    positions = vision.positions(rows, cols)
    learned = bf(vision.interpolate(get(base + 'position_embedding'), positions, rows, cols))
    cls = bf(get(base + 'class_embedding') + get(base + 'cls_position_embedding'))
    positions = fn.pad(positions + 1, (0, 0, 1, 0))
    x = norm('backbone.ln_pre', torch.cat((cls[None], bf(patch + learned))))
    record(tape, path, grid=grid, pixels=blocks, patch=patch, learned=learned,
           cls=cls, position=positions, pre=x)
    for i in range(23):
        prefix = f'backbone.layers.{i}.'
        z = norm(prefix + 'ln_1', x)
        q, k, v = [linear(prefix + 'self_attn.' + key + '_proj', z).view(len(z), 16, 64) for key in 'qkv']
        q, k = vision.rotate(q, positions), vision.rotate(k, positions)
        scores = bf(q.transpose(0, 1) @ k.permute(1, 2, 0))
        prob = bf(torch.softmax(bf(scores * .125), -1))
        mix = bf(prob @ v.transpose(0, 1)).transpose(0, 1).reshape(len(z), 1024)
        x = bf(x + bf(get(prefix + 'ls_1.gamma') * linear(prefix + 'self_attn.out_proj', mix)))
        mlp = linear(prefix + 'mlp.c_fc', norm(prefix + 'ln_2', x))
        mlp = linear(prefix + 'mlp.c_proj', bf(fn.gelu(mlp)))
        x = bf(x + bf(get(prefix + 'ls_2.gamma') * mlp))
        record(tape, f'{path}/layer{i}', query=q, key=k, attention=mix, output=x)
    merged = x[1:].reshape(-1, 4096)
    soft = linear('proj_out', bf(fn.gelu(linear('proj_in', merged, False))), False)
    record(tape, path, merged=merged, soft=soft)


def check_seal(tape):
    seal = read_json(FIXTURES / 'adr070-oracle.json')['digests']
    groups = summary(tape)
    if any(groups.get(key) != seal[key] for key in B2):
        raise ValueError('wrong B2 vision tape')
    return groups


def prepare(args):
    torch.set_num_threads(1)
    root = args.root
    root.mkdir(parents=True)
    with np.load(args.tape, allow_pickle=False) as archive:
        tape = {key: archive[key] for key in archive.files if key.partition('/')[0] in B2}
    check_seal(tape)
    save_file(synthetic(32, 32, 23), root / 'tiny.safetensors')
    save_file(synthetic(1024, 2304, 1), root / 'real.safetensors')
    source = args.source / 'model-00001-of-00001.safetensors'
    sha = digest(source)
    if sha != read_json(FIXTURES / 'adr070-draft-authority.json')['target']['weights_sha256']:
        raise ValueError('wrong H payload')
    with safe_open(source, framework='pt', device='cpu') as weights, torch.inference_mode():
        official(weights, torch.arange(41 * 83 * 4).view(41, 83, 4).byte(), tape, H[0])
        official(weights, torch.tensor([[[213, 9, 72]]], dtype=torch.uint8), tape, H[1])
    with (root / 'reference.npz').open('xb') as f:
        np.savez(f, **tape)
    write_json(root / 'reference.json', {
        'torch': torch.__version__, 'source_sha256': sha, 'control_sha256': digest(args.tape),
        'tensors': summary(tape), 'inputs': {key: digest(root / f'{key}.safetensors') for key in ('tiny', 'real')},
    })


def measure(key, ref, actual, bounds):
    if ref.dtype != actual.dtype or ref.shape != actual.shape:
        raise ValueError(f'{key}: dtype/shape mismatch')
    if not (np.isfinite(ref).all() and np.isfinite(actual).all()):
        raise ValueError(f'{key}: non-finite')
    bits = f'u{ref.itemsize}'
    different = ref.view(bits) != actual.view(bits)
    count = int(different.sum())
    first = tuple(map(int, np.unravel_index(different.argmax(), ref.shape)))
    x, y = ref.astype('d'), actual.astype('d')
    delta = abs(x - y)
    l2, peak = float(np.linalg.norm(x)), float(abs(x).max())
    err, worst = float(np.linalg.norm(delta)), float(delta.max())
    # Exact B2 and structural sites. For the additional H diagnostic retain
    # bitwise results too, applying only the existing same-mode site ceilings.
    exact = key.partition('/')[0] in B2 or key.rsplit('/', 1)[1] in ('grid', 'pixels', 'position')
    passed = count == 0 or (not exact and err <= l2 * bounds['relative_l2'] and worst <= peak * bounds['relative_peak'])
    return dict(site=key, shape=list(ref.shape), dtype=ref.dtype.str, changed=count, passed=passed,
                first=list(first) if count else None, expected=ref[first].item() if count else None,
                actual=actual[first].item() if count else None,
                relative_l2=err / l2 if l2 else None, relative_peak=worst / peak if peak else None,
                max_abs=worst, sha256=hashlib.sha256(actual).hexdigest(),
                reference_sha256=hashlib.sha256(np.ascontiguousarray(ref)).hexdigest())


def compare(args):
    out = args.root / args.origin
    run = read_json(out / 'capture.json')
    receipt = read_json(args.root / 'reference.json')
    if run['inputs'] != receipt['inputs'] or not run['identity']:
        raise ValueError('unbound inputs')
    for name in ('deepseek41_projection_control', 'deepseek41_projection_f32'):
        pipeline = run['pipelines'][name]
        if pipeline['kernel_name'] != name or pipeline['origin'] != args.origin or not pipeline['precise_fp32_math']:
            raise ValueError(f'wrong pipeline {name}')
    with np.load(args.root / 'reference.npz', allow_pickle=False) as archive:
        reference = dict(archive)
    groups = check_seal(reference)
    if groups != receipt['tensors'] or set(groups) != set(B2 + H):
        raise ValueError('wrong reference groups')
    bounds = read_json(FIXTURES / 'adr070-gates.json')['numeric']['same']
    rows, actual = [], {}
    with (out / 'capture.bin').open('rb') as raw:
        for site in run['sites']:
            key = site['name']
            if key not in reference or key in actual:
                raise ValueError(f'unexpected site {key}')
            ref = reference[key]
            if site['shape'] != list(ref.shape) or site['dtype'] != ref.dtype.str:
                raise ValueError(f'wrong metadata {key}')
            x = np.fromfile(raw, ref.dtype, ref.size).reshape(ref.shape)
            actual[key] = x
            rows.append(measure(key, ref, x, bounds))
        if raw.read(1) or actual.keys() != reference.keys():
            raise ValueError('incomplete or trailing vision data')
    with (out / 'candidate.npz').open('xb') as f:
        np.savez(f, **actual)
    with (out / 'sites.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    failed = [r['site'] for r in rows if not r['passed']]
    write_json(out / 'report.json', dict(scope='V1 per-site diagnostic only', b3_qualified=False,
               inputs=receipt, capture_sha256=digest(out / 'capture.bin'), metadata_sha256=digest(out / 'capture.json'),
               limits=bounds, failed=failed, sites=rows))
    print(f'{len(rows)} sites, {sum(bool(r["changed"]) for r in rows)} nonexact, {len(failed)} failed')
    if failed:
        raise SystemExit(f'first failed site: {failed[0]}')


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(required=True)
    for command in (prepare, compare):
        parser = sub.add_parser(command.__name__)
        parser.add_argument('root', type=Path)
        parser.set_defaults(command=command)
        if command is prepare:
            parser.add_argument('--tape', type=Path, required=True)
            parser.add_argument('--source', type=Path, required=True)
        else:
            parser.add_argument('--origin', choices=ORIGINS, required=True)
    args = cli.parse_args()
    if args.root.resolve().is_relative_to(FIXTURES.parent.parent):
        cli.error('use an external evidence directory')
    args.command(args)


if __name__ == '__main__':
    main()

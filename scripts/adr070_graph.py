#!/usr/bin/env python3
"""Build ADR-070 G1 synthetic graph inputs outside the checkout, without a candidate or tape."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import safetensors
from safetensors.torch import save_file
import torch

from adr070_oracle import common, quant, target

SCRIPT = Path(__file__).resolve()
FIXTURE = SCRIPT.parent / 'fixtures' / 'adr070-oracle.json'
REAL = (11, 20)


def shared(width):
    w = common.Weights('target')
    return {
        'token_embd.weight': w('embed', 64, width, scale=1).bfloat16(),
        'token_embd_norm.weight': w('embed_norm', width, base=1, scale=.1).bfloat16(),
        'output_depth_query': w('final_query', width, f32=True, scale=1),
        'output_norm.weight': w('final_norm', width, base=1, scale=.1).bfloat16(),
        'output.weight': w('head', 64, width).bfloat16(),
    }


def dense(p, shape):
    w = common.Weights(f'physical{p}')
    width, h, d, r = shape.width, shape.heads, shape.dim, shape.relative
    channels = shape.kv * d
    global_layer = (p + 1) % 6 == 0

    def bf(key, *dims, **kwargs):
        return w(key, *dims, **kwargs).bfloat16()

    def conv(key, size):
        # B2 multiplies [time, channel]; Conv1d stores [channel, 1, time].
        return bf(key, 4, size, scale=.3).T.contiguous().unsqueeze(1)

    out = {
        'attn_q.weight': bf('q', h * d, width),
        'attn_k.weight': bf('k', channels, width),
        'attn_v.weight': bf('v', channels, width),
        'attn_output.weight': bf('o', width, h * d),
        'attn_rel.weight': bf('rel', h * r, width),
        'attn_gate.weight': bf('out_gate', h * d, width),
        'attn_sink.weight': bf('sink', h, width),
        'attn_q_clip.scale': bf('qs', h, d, base=1),
        'attn_rel_clip.scale': bf('rs', h, r, base=1),
        'attn_rel_logits.weight': bf('profiles', r, 1024, scale=.25),
        'attn_sconv.weight': conv('attn_conv', width),
        'ffn_sconv.weight': conv('mlp_conv', width),
        'ffn_norm.weight': bf('post_norm', width, base=1, scale=.1),
        'ffn_gate_inp.weight': bf('router', shape.experts, width),
        'ffn_gate_inp.bias': w('bias', shape.experts, scale=.1, f32=True),
        'ffn_depth_query': w('mlp_query', width, f32=True, scale=1),
    }
    if p:
        query = w('attn_query', 3 if global_layer else 1, width, f32=True, scale=1)
        out['attn_depth_query'] = query if global_layer else query[0]
    if global_layer:
        for i, name in enumerate('qkv'):
            out[f'{name}_input_norm.weight'] = bf(f'norm{i}', width, base=1, scale=.1)
    else:
        out['attn_norm.weight'] = bf('norm0', width, base=1, scale=.1)
    for name in 'kv':
        base = f'attn_{name}_sconv.'
        if global_layer:
            out[base + 'static_w'] = bf(name + '.taps', 4, channels, scale=.3)
            out[base + 'weight_proj'] = bf(name + '.dynamic', shape.kv * 4, width)
        else:
            out[base + 'weight'] = conv(name + '.taps', channels)
    if 6 <= p < 18:
        out['message_query'] = w('message_query', 4, width, f32=True, scale=1)
        for i, name in enumerate(('attn', 'k', 'v', 'mlp')):
            for proj, rows, cols in (('down', shape.rank, 2 * width),
                                     ('forget', width, shape.rank), ('gain', width, shape.rank)):
                out[f'loop_{name}_{proj}.weight'] = bf(f'gate{i}.{proj}', rows, cols)
    return {f'blk.{p}.{name}': value for name, value in out.items()}


def projections(shape):
    return (('13', 2 * shape.intermediate, shape.width), ('2', shape.width, shape.intermediate))


def tiny():
    shape = target.Shape()
    tensors = shared(shape.width)
    for p in range(24):
        tensors.update(dense(p, shape))
        for proj, rows, cols in projections(shape):
            tensors[f'blk.{p}.tiny.{proj}'] = torch.stack([
                target.expert_weight(f'physical{p}/expert{e}.{proj}', rows, cols, p < 20)
                for e in range(shape.experts)
            ])
    return tensors


def hit_ids(seal):
    # Only the unordered set of weight IDs crosses this boundary. In particular
    # the candidate must compute its own router scores, order and mixture.
    tape = {}
    target.real_layers(tape)
    expected = {f'real{p}': seal['digests'][f'real{p}'] for p in REAL}
    common.compare(expected, common.summary(tape), 'real layer replay')
    return {p: sorted(tape[f'real{p}/moe/ids'].tolist()) for p in REAL}


def packed(p, hits, proj, rows, cols):
    # Replay the raw draws in B2 expert_weight *before* decode. W13 is already
    # alternating gate/up. NV uses the fixed real-width outer factor 5/512.
    nv = p < 20
    stride = cols // 64 * 36 if nv else cols // 32 * 33
    bank = np.empty((len(hits), rows, stride), dtype=np.uint8)
    for dst, expert in zip(bank, hits, strict=True):
        rng = common.seeded(f'physical{p}/expert{expert}.{proj}')
        if nv:
            pairs = rng.integers(256, size=(rows, cols // 2), dtype=np.uint8)
            scales = rng.integers(42, 58, size=(rows, cols // 16), dtype=np.uint8)
            dst[:] = quant.wire40(pairs, scales).reshape(rows, stride)
        else:
            codes = rng.integers(30, 62, size=(rows, cols), dtype=np.uint8)
            codes |= rng.integers(2, size=codes.shape, dtype=np.uint8) << 7
            blocks = dst.reshape(rows, cols // 32, 33)
            blocks[..., 0] = rng.integers(122, 125, size=(rows, cols // 32), dtype=np.uint8)
            blocks[..., 1:] = codes.reshape(rows, cols // 32, 32)
    return torch.from_numpy(bank)


def real(p, hits):
    shape = target.H
    width, channels = shape.width, shape.kv * shape.dim
    prefix = common.Weights(f'prefix{p}')
    tensors = dense(p, shape)
    tensors['blocks'] = prefix('blocks', 2 if p == 11 else 4, width, scale=1).bfloat16()
    tensors['live'] = prefix('live', width, scale=1).bfloat16()
    if p == 11:
        tensors['bank'] = prefix('bank', 2, width, scale=1).bfloat16()
    tensors['kv'] = prefix('kv', 3, 2, shape.kv, shape.dim, scale=1).bfloat16().flatten(2)
    for i in range(4):
        key = f'history{i}'
        tensors[key] = prefix(key, 3, channels if i < 2 else width, scale=1).bfloat16()
    tensors[f'blk.{p}.hit_ids'] = torch.tensor(hits, dtype=torch.int64)
    for proj, rows, cols in projections(shape):
        tensors[f'blk.{p}.packed.{proj}'] = packed(p, hits, proj, rows, cols)
    return tensors


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inputs(out):
    torch.set_num_threads(1)
    seal = json.loads(FIXTURE.read_bytes())
    common.compare(seal['mode'], common.MODE, 'mode')
    sources = [SCRIPT, FIXTURE, *(Path(module.__file__) for module in (common, target, quant))]
    receipt = {
        'mode': common.MODE, 'source_numeric': False, 'b3_qualified': False,
        'versions': {'numpy': np.__version__, 'torch': torch.__version__, 'safetensors': safetensors.__version__},
        'source_sha256': {str(path.relative_to(SCRIPT.parent)): sha256(path) for path in sources},
        'files': {},
    }
    out.mkdir(parents=True, exist_ok=True)
    # Publish the receipt last, never replacing a previous run or following a
    # pre-existing destination symlink. Stage one case's tensors at a time.
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)

        def save(case, tensors):
            path = stage / f'{case}.safetensors'
            save_file(tensors, str(path))
            receipt['files'][path.name] = dict(sha256=sha256(path), bytes=path.stat().st_size,
                                               tensors=len(tensors))

        save('tiny', tiny())
        for p, hits in hit_ids(seal).items():
            case = f'real{p}'
            save(case, real(p, hits))
            receipt['files'][case + '.safetensors'].update(hit_ids=hits, b2_digest=seal['digests'][case])
        data = json.dumps(receipt, indent=2, sort_keys=True) + '\n'
        (stage / 'inputs.json').write_text(data, encoding='utf-8')
        for name in (*receipt['files'], 'inputs.json'):
            os.link(stage / name, out / name)
    print(data, end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['inputs'])
    parser.add_argument('out_dir', type=Path)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if out.is_relative_to(SCRIPT.parent.parent):
        parser.error('graph inputs belong outside the checkout')
    inputs(out)


if __name__ == '__main__':
    main()

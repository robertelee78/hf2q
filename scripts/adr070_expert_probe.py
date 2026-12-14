"""H expert bytes with B2 real-width inputs. Diagnostic only, not checkpoint logits.

Set HF2Q_INKLING_SOURCE and ADR070_TAPE to the pinned checkpoint and control.npz.
Redirect stdout to a .safetensors file for independent reuse. Compare its SHA-256
with the oracle record from checkpoint_packed_route (--nocapture); the test emits
JSON rows keyed by physical layer, run and site, including exact activation hashes.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np
from safetensors import safe_open
from safetensors.torch import save
import torch

from adr070_oracle import common, quant, target


def capture(source, x, layer):
    nv = layer < 20
    base = f'model.llm.layers.{layer}.mlp.'

    def tensor(name):
        return source.get_tensor(base + name)

    def expert(key, index):
        name = f'experts.{key}_weight'
        codes = source.get_slice(base + name)[index].view(torch.uint8).numpy()
        scales = source.get_slice(base + name + '_scale')[index].view(torch.uint8).numpy()
        outer = {} if not nv else dict(amax=tensor(name + '_amax')[index].item(),
                                         denominator=tensor(name + '_outer_scale_denominator').item())
        return torch.from_numpy(quant.decode(codes, scales, **outer))

    row = {'input': x}
    logits = tensor('gate.weight').float() @ x
    bias = tensor('gate.bias')
    ids, weights = target.route(logits, bias)
    scores = (logits.sigmoid() + bias).sort(descending=True).values
    row.update(router=logits, ids=ids, weights=weights, margin=scores[7] - scores[8])
    order = ids.argsort()
    hits = ids[order].tolist()

    def encode(name, value):
        planes = quant.activation(value.numpy(), nv)
        for key in ('codes', 'scales', 'outer'):
            if key in planes:
                row[name + '.' + key] = torch.from_numpy(planes[key])
        return torch.from_numpy(planes['values'])

    first = encode('first', x)
    w13 = common.bf(torch.stack([expert('w13', e) @ first for e in hits]))
    mid = target.swiglu(w13)
    second = encode('second', mid)
    down = common.bf(torch.stack([expert('w2', e) @ second[i] for i, e in enumerate(hits)]))
    result = torch.zeros_like(x)
    for y, weight in zip(down, weights[order], strict=True):
        result += y * weight
    row.update(w13=w13, mid=mid, down=down, accumulated=result, output=common.bf(result))
    return {f'{layer}.{key}': value.contiguous() for key, value in row.items()}


def main():
    torch.set_num_threads(1)
    root = Path(os.environ['HF2Q_INKLING_SOURCE'])
    fixtures = Path(__file__).parent / 'fixtures'
    pin = json.loads((fixtures / 'adr070-draft-authority.json').read_bytes())['target']
    path = root / 'model-00001-of-00001.safetensors'
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != pin['weights_sha256']:
            raise ValueError('wrong H expert source')
    seal = json.loads((fixtures / 'adr070-oracle.json').read_bytes())['digests']
    outputs = {}
    with np.load(os.environ['ADR070_TAPE'], allow_pickle=False) as tape, safe_open(path, framework='pt') as source:
        for layer in (11, 20):
            group = f'real{layer}'
            fields = {k: tape[k] for k in tape.files if k.startswith(group + '/')}
            if common.summary(fields) != {group: seal[group]}:
                raise ValueError('wrong B2 expert input')
            outputs.update(capture(source, torch.from_numpy(fields[group + '/mlp_input']), layer))
    sys.stdout.buffer.write(save(outputs))


if __name__ == '__main__':
    main()

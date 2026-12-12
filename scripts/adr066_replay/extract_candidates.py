"""Extract the exact tiny candidate operands; never import or load a model."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

ANCHOR = '7ffa0f34973584b2a0de3a359b6189b754aab6c8dfb3b7a261ba05cedfad8c87'
SOURCE = '08c8657f02291e11b6f6b63e0e16014f8e748518'


def require(cond, context):
    if not cond:
        raise ValueError(context)


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def bf16_bits(tensor):
    require(tensor.dtype == torch.bfloat16 and torch.isfinite(tensor).all(), 'invalid score')
    return tensor.contiguous().view(torch.uint16).reshape(-1).tolist()


def extract(proof_root, variant, artifacts):
    root = proof_root / variant / 'seeded-a'

    def verified(rel):
        path = root / rel
        require(artifacts[rel] == {'bytes': path.stat().st_size, 'sha256': digest(path)}, path)
        return path

    m = json.loads(verified('manifest.json').read_bytes())
    args = m['model_args']
    require(m['variant'] == variant and m['source']['revision'] == SOURCE and
            m['token_count'] == 8 and m['seed'] == 660576 and m['reduction_order'] == 'forward', variant)
    require(args['candidate_source_layer'] == 5 and args['candidate_block_size'] == 2 and
            args['candidate_topk_blocks'] == 1 and args['index_topk'] == 512 and
            args['index_head_dim'] == 128 and args['index_n_heads'] == 32 and
            args['window_size'] == 128 and args['compress_ratios'][5:8] == [1, 1, 1], args)
    require(m['environment']['dependencies']['torch'] == torch.__version__.split('+')[0], torch.__version__)
    inventory = json.loads(verified('tensor-inventory.json').read_bytes())
    names = {f'position.{pos:05d}.candidates.call.0000.{field}' for pos in range(8)
             for field in ('scores', 'mask', 'indices')}
    require({name for name in inventory if '.candidates.' in name} == names, 'candidate trace membership')
    index = json.loads(verified('checkpoint/model.safetensors.index.json').read_bytes())['weight_map']
    weights = {}
    for layer in (5, 6, 7):
        name = f'model.layers.{layer}.self_attn.indexer.weights_proj.weight'
        with safe_open(str(verified('checkpoint/' + index[name])), framework='pt', device='cpu') as part:
            weights[layer] = part.get_tensor(name)
            require(weights[layer].dtype == torch.bfloat16 and weights[layer].shape == (32, 1024), name)

    rows = []
    keys = []
    excluded = 0
    with safe_open(str(verified('oracle.safetensors')), framework='pt', device='cpu') as trace:
        require(set(trace.keys()) == set(inventory), 'inventory membership')
        for pos in range(8):
            width = pos + 1
            offset = 1 if pos == 0 else args['window_size']

            def get(suffix, dtype, n):
                name = f'position.{pos:05d}.{suffix}'
                t = trace.get_tensor(name)
                raw = t.contiguous().view(torch.uint8).numpy().tobytes()
                require(t.shape == (1, 1, *n) and t.dtype == dtype, (name, t.shape, t.dtype))
                require(inventory[name] == {'shape': list(t.shape), 'dtype': str(t.dtype),
                                            'sha256': hashlib.sha256(raw).hexdigest()}, name)
                return t

            source = get('candidates.call.0000.scores', torch.bfloat16, [width])
            mask = get('candidates.call.0000.mask', torch.bool, [width])
            indices = get('candidates.call.0000.indices', torch.int64, [width])
            require(torch.equal(indices, torch.where(mask, torch.arange(width), -1)), 'dense position indices')
            require(torch.equal(mask.flatten(), torch.arange(width) // 2 == pos // 2), 'newest pin')
            excluded += (~mask).sum().item()
            row = {'source_bf16': bf16_bits(source), 'mask': mask.flatten().tolist(),
                   'indices': indices.flatten().tolist(), 'consumers': []}
            keys.append(get('kernel.fp4_act_quant.site.layers.5.attn.indexer.forward.call.0000.output',
                            torch.bfloat16, [128]))
            # Only layer 5 logged its preselection scores. Independently derive
            # 6/7 from the actual rounded query, shared key rows, layer input and
            # BF16 projection. Cross-check the same arithmetic against all of 5.
            k = torch.cat(keys, dim=1).transpose(1, 2)
            for layer in (5, 6, 7):
                call = int(layer == 5)
                q = get(f'kernel.fp4_act_quant.site.layers.{layer}.attn.indexer.forward.call.{call:04d}.output',
                        torch.bfloat16, [32, 128])
                x = get(f'module.layers.{layer}.attn.indexer.call.0000.inputs.0', torch.bfloat16, [1024])
                scale = torch.nn.functional.linear(x, weights[layer]) * (128 ** -0.5 * 32 ** -0.5)
                dots = torch.bmm(q[:, 0], k).relu()
                scores = (dots * scale[:, 0, :, None]).sum(1, keepdim=True)
                expected = get(f'module.layers.{layer}.attn.indexer.call.0000.outputs', torch.int32, [width])
                used = get(f'kernel.sparse_attn.site.layers.{layer}.attn.forward.call.0000.input.3',
                           torch.int32, [offset + width])
                require(torch.equal(used[..., offset:], expected), (variant, pos, layer, 'attention tail'))
                if layer == 5:
                    require(bf16_bits(scores) == row['source_bf16'], (variant, pos, 'source reconstruction'))
                    ranked = scores
                else:
                    row['consumers'].append({'scores_bf16': bf16_bits(scores),
                                             'topk': expected.flatten().tolist()})
                    ranked = scores.masked_fill(~mask, -torch.inf)
                picks = ranked.argsort(descending=True, stable=True)[..., :512].sort().values
                require(torch.equal(picks + offset, expected), (variant, pos, layer, 'topk'))
            rows.append(row)
    require(excluded == m['candidate_excluded_reachable_positions'] == 24, 'pruned count')
    print(variant, '8 candidate rows; 24 excluded; 16 derived consumer score rows; 24 recorded top-k + attention tails')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('proof_root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    summary = args.proof_root / 'calibration-summary.json'
    require(digest(summary) == ANCHOR, 'calibration digest')
    baseline = json.loads(summary.read_bytes())['variants']
    with torch.inference_mode():
        result = {v: extract(args.proof_root, v, baseline[v]['artifacts'])
                  for v in ('main', 'vision', 'dspark')}
    with args.output.open('x') as out:
        json.dump(result, out, separators=(',', ':'), sort_keys=True)
        out.write('\n')
    print(args.output, digest(args.output))


if __name__ == '__main__':
    main()

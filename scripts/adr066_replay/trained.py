"""Prepare the C9a B3 one-block oracle from causal, token-serial diagnostic captures."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_oracle import runner
from adr066_oracle.reference import ROOT, reference
from adr066_replay.extract_candidates import digest, require
from verify_adr066_lossless import Files, Header, INVENTORY, publication, source_tensors

AUDIT = ROOT / 'docs/research/ADR-066-c9a-1214-lossless-results.json'
LAYERS = (0, 1, 2, 14, 20, 24, 39)
TOKENS = [0, 128799, 3476, 477, 277, 5801, 734, 26084]


def token_map(metadata):
    metadata.seek(0)
    h = Header(metadata)
    require(h.take(8) == b'GGUF\x03\0\0\0' and h.number() == 0, 'not a metadata shard')
    for _ in range(h.number()):
        if h.string() != 'deepseek41.engram.token_map':
            h.value()
            continue
        require(h.number('I') == 9, 'token map is not an array')
        kind, count = h.codes[h.number('I')], h.number()
        require(kind in 'iIqQ' and count == 129280, 'token map layout')
        fmt = f'<{count}{kind}'
        return struct.unpack(fmt, h.take(struct.calcsize(fmt)))
    raise ValueError('missing Engram token map')


def check_rows(table, source, hashes, args):
    require(table.dtype == 'MXFP8' and table.shape == (sum(args.engram_num_embeddings), 256),
            'wrong Engram geometry')
    base = 0
    report = {}
    for slot, layer in enumerate(args.engram_layer_ids):
        prefix = f'layers.{layer}.engram.embed.'
        weight, scale = (source[prefix + part] for part in ('weight', 'scale'))
        for local in sorted(set(hashes[0, :, slot].flatten().tolist())):
            require(0 <= local < args.engram_num_embeddings[slot], 'layer-local row outside table')
            row = base + local
            packed = table.read(row * 264, 264)
            require(packed[::33] == scale.read(local * 8, 8), f'Engram scale at {row}')
            codes = b''.join(packed[i+1:i+33] for i in range(0, 264, 33))
            require(codes == weight.read(local * 256, 256), f'Engram codes at {row}')
            report[row] = hashlib.sha256(packed).hexdigest()
        base += args.engram_num_embeddings[slot]
    return report


def serial_inputs(rows, layer, hashes):
    def gather(i, field, width, *, dtype=torch.bfloat16):
        return torch.stack([r[f'blk.{i}.{field}'].reshape(width).to(dtype) for r in rows])[None]

    # Engram is inside the oracle call, before Block.forward. Never use the
    # already injected residual for its input, or the target's post-mix.
    if layer in (1, 14):
        residual = gather(layer - 1, 'residual_out', 4 * 5120)
    else:
        residual = gather(layer, 'residual_in', 4 * 5120)
    state = dict(residual=residual.view(1, -1, 4, 5120),
                 pre_mix=gather(layer, 'hc_attn.previous', 4, dtype=torch.float32))
    if layer in (1, 14):
        state['hash_ids'] = hashes[:, :, (1, 14).index(layer)].contiguous()
    if layer in (24, 39):
        # Both consume layer 20's global cache, not the most recent local
        # SWA ring. Build each mask from the block IDs actually published.
        length = len(rows)
        state['compress_kv'] = rows[-1]['blk.20.compressed'].view(1, length, 512).to(torch.bfloat16)
        state['index_k'] = gather(20, 'key', 128)
        masks = torch.zeros(1, length, length, dtype=torch.bool)
        for pos, row in enumerate(rows):
            blocks = row['candidate_blocks'].flatten()
            masks[0, pos, :pos+1] = torch.isin(torch.arange(pos + 1) // 8, blocks)
        state['candidates'] = masks
    if layer == 39:
        ids = torch.full((1, len(rows), len(rows)), -1, dtype=torch.int32)
        for pos, row in enumerate(rows):
            picked = row['blk.36.top_k'].flatten()
            require(torch.equal(picked[:pos+1], torch.arange(pos + 1)) and (picked[pos+1:] == -1).all(),
                    f'noncausal or incomplete top-k at {pos}')
            ids[0, pos, :pos+1] = picked[:pos+1] + (128 if pos else 1)
        state['topk_idxs'] = ids
    return state


def prepare(options):
    root = options.capture
    paths = [root / f'serial-{p}.safetensors' for p in range(len(TOKENS))]
    rows = list(map(load_file, paths))
    tokens = torch.stack([r['tokens'].long().reshape(()) for r in rows])[None]
    require(tokens.tolist() == [TOKENS], 'wrong coding prefix')
    expected = json.loads(AUDIT.read_bytes())['audit']
    require(digest(INVENTORY) == expected['inventory_sha256'], 'unbound B2 inventory')
    official = json.loads(INVENTORY.read_bytes())['hub']['official']
    with Files() as files:
        source = source_tensors(files, options.checkpoint.resolve(), official)
        outputs, observed = publication(files, options.model.absolute())
        require(observed == expected['publication'], 'C9a publication mismatch')
        shard = next(f for p, (f, _) in files.opened.items() if p.name == 'model-00001-of-00009.gguf')
        with reference(options.source, token_map(shard)) as (model, _, provenance):
            args = runner.real_config(model, options.source, len(TOKENS))
            engine = model.NgramHashState(args, model.EngramLayout.from_args(args), None)
            hashes = engine(tokens, 0)
        actual = torch.stack([r['hashes'].view(2, 24) for r in rows])[None]
        require(torch.equal(hashes + torch.tensor([[0], [args.engram_num_embeddings[0]]]), actual),
                'global Engram table row mismatch')
        packed = check_rows(outputs['text', 'per_layer_token_embd.weight'], source, hashes, args)
        files.unchanged()
    receipt = dict(publication=observed, source=provenance, tokens=TOKENS, rows=packed,
                   captures={p.name: digest(p) for p in paths}, states={})
    for layer in LAYERS:
        state = serial_inputs(rows, layer, hashes)
        path = root / f'input-{layer}.safetensors'
        require(not path.exists(), f'refusing to overwrite {path}')
        save_file(state, path)
        receipt['states'][layer] = digest(path)
    with (root / 'inputs.json').open('x') as f:
        json.dump(receipt, f, sort_keys=True, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture', 'source', 'checkpoint', 'model'):
        parser.add_argument('--' + name, type=Path, required=True)
    runner.configure(1)
    prepare(parser.parse_args())

#!/usr/bin/env python3
"""ADR-066 V2 offline CPU oracle. No GGUF, serving code or downloads.

--source CHECKPOINT/inference --output NEW_DIR writes all Pillow fixtures.
Add --weights CHECKPOINT [--full] for trained grid-crop traces [and the
ordinary full image]. Only cases.json entries are preprocessing comparisons.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_oracle import runner
from adr066_oracle.kernels import require
from adr066_oracle.reference import LOCK, reference, verify_source
from adr066_synthetic_oracle import file_inventory, outside_checkout


# Width, height. Include both sides of min_pixels, an exact patch fit,
# both padding directions, and both single-axis fallback branches at the cap.
CASES = {
    'single': (1, 1), 'below_min': (543, 544), 'min': (544, 544),
    'aligned': (560, 546), 'portrait': (213, 477), 'landscape': (477, 213),
    'portrait_reduce': (1024, 3072),
    'over_max': (1763, 1151), 'tall': (1, 25001), 'wide': (50001, 1),
    'ordinary': (559, 547),
}


def fixture(output, name, width, height, image, args):
    y, x = np.ogrid[:height, :width]
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[..., 0] = (17 * x + 29 * y + 31) % 256
    rgb[..., 1] = ((x ^ y) * 43 + 107) % 256
    rgb[..., 2] = (x * y + 7 * x + 41 * y + 251) % 256
    rgb.tofile(output / f'{name}.rgb')
    encoded = io.BytesIO()
    Image.fromarray(rgb).save(encoded, format='PNG', compress_level=0)
    patches, h, w, lh, lw = image.load_image({'data': encoded.getvalue()}, args)
    types = image.image_token_types(lh, lw)
    patches.view(torch.uint16).numpy().astype('<u2', copy=False).tofile(output / f'{name}.bf16')
    types.byte().numpy().tofile(output / f'{name}.types')
    case = dict(name=name, width=width, height=height, vit_h=h, vit_w=w, llm_h=lh, llm_w=lw)
    return case, image.ImageInput(0, patches, h, w, types)


def trained(root, model, args):
    files = json.loads(LOCK.read_text())['hub']['official']['files']
    index = 'model.safetensors.index.json'
    data = (root / index).read_bytes()
    verify_source(data, files[index], index)
    mapping = json.loads(data)['weight_map']

    # Bind only the two official Transformer methods used for a single span.
    # Avoid allocating the language model or initializing any trained values.
    class Encoder(torch.nn.Module):
        encode_image = model.Transformer.encode_image
        merge_image_embeddings = model.Transformer.merge_image_embeddings

    with torch.device('meta'):
        encoder = Encoder()
        encoder.vision = model.ViT(args)
        encoder.aligner = model.Aligner(args)
        for name in ('image_start', 'image_newline', 'image_end'):
            encoder.register_parameter(name, torch.nn.Parameter(torch.empty(args.dim)))
    shards = defaultdict(list)
    for key, target in encoder.state_dict().items():
        shards[mapping[key]].append((key, target.dtype))
    state, hashes = {}, {}
    for shard, entries in shards.items():
        path = root / shard
        with path.open('rb') as handle:
            hashes[shard] = hashlib.file_digest(handle, 'sha256').hexdigest()
        require(hashes[shard] == files[shard]['lfs_sha256'], f'wrong checkpoint shard: {shard}')
        with safe_open(path, framework='pt', device='cpu') as handle:
            for key, dtype in entries:
                # Match normal load_state_dict casting: upstream RMSNorm is F32.
                state[key] = handle.get_tensor(key).to(dtype)
    encoder.load_state_dict(state, strict=True, assign=True)
    return encoder.eval(), hashes


@torch.inference_mode()
def trace(output, name, encoder, sample, args, revision):
    tensors = {'patches': sample.patches, 'types': sample.types}

    def capture(key):
        def hook(module, inputs, result):
            tensors[key] = result.contiguous()
        return hook

    taps = {'vision.patch_embed': encoder.vision.patch_embed,
            'vision.blocks.0.norm1': encoder.vision.blocks[0].norm1,
            'vision.blocks.0.attn.wqkv': encoder.vision.blocks[0].attn.wqkv,
            'vision.blocks.0.attn': encoder.vision.blocks[0].attn,
            'vision.blocks.0.norm2': encoder.vision.blocks[0].norm2,
            'vision.blocks.0.mlp': encoder.vision.blocks[0].mlp,
            'tower': encoder.vision, 'aligner.w1': encoder.aligner.w1,
            'aligner': encoder.aligner}
    taps.update({f'vision.blocks.{i}': block for i, block in enumerate(encoder.vision.blocks)})
    hooks = [module.register_forward_hook(capture(key)) for key, module in taps.items()]
    try:
        merged = torch.empty((1, sample.types.numel(), args.dim), dtype=torch.bfloat16)
        encoder.merge_image_embeddings([[sample]], merged)
        tensors['merged'] = merged[0]
    finally:
        for hook in hooks:
            hook.remove()
    metadata = dict(source_revision=revision, vit_h=str(sample.n_vit_h), vit_w=str(sample.n_vit_w))
    save_file(tensors, output / f'{name}.safetensors', metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=outside_checkout, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--threads', type=int, default=1)
    options = parser.parse_args()
    if options.full and not options.weights:
        parser.error('--full requires --weights')
    runner.configure(options.threads)
    output = options.output
    output.mkdir()
    # B3 requires a contiguous token map; no tokenizer or Engram is constructed.
    with reference(options.source, [0]) as (model, image, source):
        args = model.ModelArgs(**json.loads((options.source / 'config.json').read_text()))
        cases = []
        for name, (width, height) in CASES.items():
            case, sample = fixture(output, name, width, height, image, args)
            cases.append(case)
            if name == 'ordinary':
                ordinary = sample
        (output / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')
        shards = {}
        if options.weights:
            encoder, shards = trained(options.weights, model, args)
            # Crops of the same official BF16 grid, not extra resize cases.
            # Exercise three scalar score terms, then a singleton tile after 512.
            grid = ordinary.patches.unflatten(0, (ordinary.n_vit_h, ordinary.n_vit_w))
            p = args.vision_patch_size
            for name, h, w in [('tiny', 4, 5), ('odd', 3, 5), ('boundary', 19, 27)]:
                patches = grid[:h, :w].flatten(0, 1).contiguous()
                llm = image.llm_grid(h * p, w * p, p, args.vision_downsample_ratio)
                crop = image.ImageInput(0, patches, h, w, image.image_token_types(*llm))
                trace(output, name, encoder, crop, args, source['revision'])
            if options.full:
                trace(output, 'ordinary', encoder, ordinary, args, source['revision'])
        manifest = dict(source=source, environment=runner.environment(), shards=shards,
                        files=file_inventory(output))
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()

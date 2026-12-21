"""Developer-only ADR-066 F3 donor export. Run from scripts: python -B -m adr066_oracle.graft."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import torch

from .kernels import require
from .reference import LOCK, ROOT

REPO = 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
REVISION = '1589ebaad349c28fa53ee02584ff0b48c1728522'
INVENTORY = 'cf498f31165f7207033c7ce03f8d7da3f95bf2223b0a4eabc8431c755ae8f09b'
CALIBRATION = '7ffa0f34973584b2a0de3a359b6189b754aab6c8dfb3b7a261ba05cedfad8c87'
POSITION = '89d4b9dc42eda2480c8553fb9c1416400ba804562536cedb4b065a87b299cd36'
POSITION_FILES = ('chat_template.jinja', 'config.json', 'inference/config.json', 'tokenizer.json', 'tokenizer_config.json')
PROFILE = 'deepseek41-mxfp4-lossless'
# Graph layer -> (ratio, first layer beyond the physical owner's aliases).
OWNERS = {2: (2, 8), 8: (2, 14), 14: (2, 20), 20: (1, 40)}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def locked_inputs():
    inventory = LOCK.read_bytes()
    require(sha(inventory) == INVENTORY, 'wrong B2 inventory')
    official = json.loads(inventory)['hub']['official']
    require((official['repo'], official['revision']) == (REPO, REVISION), 'wrong source revision')
    position = {key: official['files'][key] for key in POSITION_FILES}
    require(sha(json.dumps(position, sort_keys=True, separators=(',', ':')).encode()) == POSITION,
            'wrong tokenizer/position configuration')
    summary = LOCK.with_name('adr066-oracle-calibration-summary.json').read_bytes()
    require(sha(summary) == CALIBRATION, 'wrong B3 calibration')
    return official


def geometry(context, length):
    require(type(context) is int and 1 <= context <= 1048576, 'real context outside 1214 bounds')
    require(type(length) is int and 2 <= length <= 128 and length % 2 == 0, 'require 2..128 even donor tokens')
    for owner, (ratio, stop) in OWNERS.items():
        real, rows = context // ratio, length // ratio
        yield {'site': 'shared_compressed_kv', 'role': 'always_visible', 'owner': [owner, 0],
               'consumers': [n for layer in range(owner, stop) for n in (layer, 0)],
               'coordinates': f'compressed_ratio_{ratio}', 'positions': list(range(rows)),
               'real_position_base': 0, 'real_start': 0, 'real_rows': real, 'bank_start': real,
               'capacity': real + rows, 'heads': 1, 'head_dim': 512}


def string(text):
    raw = text.encode('ascii')
    return struct.pack('<Q', len(raw)) + raw


def field(key, value):
    if isinstance(value, str):
        encoded = struct.pack('<I', 8) + string(value)
    elif isinstance(value, list):
        # Only compressed coordinates are signed; all visits are flat u32 pairs.
        kind, code = (5, 'i') if key.endswith('.positions') else (4, 'I')
        encoded = struct.pack(f'<IIQ{len(value)}{code}', 9, kind, len(value), *value)
    else:
        encoded = struct.pack('<II', 4, value)
    return string(key) + encoded


def write_bank(path, context, length, published):
    """Only four CPU BF16 publications enter the wire format. No arbitrary metadata."""
    regions = list(geometry(context, length))
    require(sys.byteorder == 'little', 'GGUF export requires a little-endian CPU')
    require(published.keys() == OWNERS.keys(), 'missing or unexpected physical owner')
    fields = {'graft.spec_version': 2, 'graft.mode': 'splice_regions', 'graft.kind': 'prefill_kv',
              'general.base_model.0.repo_url': 'https://huggingface.co/' + REPO,
              'general.base_model.0.version': REVISION, 'graft.family': 'deepseek41_flash1214',
              'graft.family_version': 1, 'graft.quant_lane': PROFILE,
              'graft.numeric_mode': 'bf16_kvfp4_post_rope_served_f16_ced_v1',
              'graft.source_sha256': INVENTORY, 'graft.oracle_sha256': CALIBRATION,
              'graft.position_config_sha256': POSITION, 'graft.region_count': len(regions)}
    catalog, payloads, offset = bytearray(), [], 0
    digest = hashlib.sha256()
    for ordinal, region in enumerate(regions):
        prefix = f'graft.region.{ordinal}.'
        fields.update((prefix + key, value) for key, value in region.items())
        owner, rows = region['owner'][0], len(region['positions'])
        tensor = published[owner]
        require(tensor.device.type == 'cpu' and tensor.dtype == torch.bfloat16 and tensor.shape == (rows, 512),
                f'wrong BF16 publication for owner {owner}')
        require(torch.isfinite(tensor.half()).all().item(), f'invalid served F16 publication for owner {owner}')
        data = memoryview(tensor.detach().float().contiguous().numpy()).cast('B')
        for side in ('k', 'v'):
            # F3s wire dimensions are in logical order; every row is already 32-byte aligned.
            catalog += string(prefix + side) + struct.pack('<IQQQIQ', 3, rows, 1, 512, 0, offset)
            offset += len(data)
            digest.update(data)
            payloads.append(data)
    fields['graft.content_sha256'] = digest.hexdigest()
    header = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(payloads), len(fields)))
    for key, value in fields.items():
        header += field(key, value)
    header += catalog
    header += bytes(-len(header) % 32)
    whole = hashlib.sha256(header)
    with path.open('xb') as stream:
        stream.write(header)
        for data in payloads:
            stream.write(data)
            whole.update(data)
    return {'file': path.name, 'bytes': len(header) + offset, 'sha256': whole.hexdigest(),
            'content_sha256': digest.hexdigest(), 'regions': regions}


def fixture():
    """Independent C=5, D=4 boundary. Scores and top-2 budget are synthetic, not trained logits."""
    # Keep this answer independent of geometry(), including the index-only aliases.
    aliases = {2: list(range(2, 8)), 8: list(range(8, 14)), 14: list(range(14, 20)), 20: list(range(20, 40))}
    selections = []
    for ratio, scores, bank in ((2, [1, 3], [2, 3]), (1, [4, 0, 2, 6, 1], [5, 6, 7, 8])):
        for seen in range(1, 6):
            complete = seen // ratio
            ranked = sorted(range(complete), key=lambda j: -scores[j])
            selected = sorted(ranked[:2])
            selections.append({'ratio': ratio, 'real_tokens': seen, 'pending': seen % ratio,
                               'real_scores': scores[:complete], 'real_selected': selected,
                               'visible_physical_rows': selected + bank, 'capacity': bank[-1] + 1})
    # Distinctive exactly representable KVFP4 values; no real weights or prompt history.
    pattern = torch.tensor([0., -.5, 1., -1.5, 2., -3., 4., -6.], dtype=torch.bfloat16).repeat(64)
    values = {owner: torch.stack([pattern.roll(row) * scale for row in range(count)])
              for owner, count, scale in ((2, 2, .125), (8, 2, .25), (14, 2, .5), (20, 4, 1.))}
    return values, {'authority': 'synthetic format and selection boundary only', 'aliases': aliases,
                    'index_only_aliases': [24, 28, 32, 36], 'top_k': 2, 'selections': selections}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest='mode')
    boundary = modes.add_parser('fixture', help='synthetic boundary only: C=5, D=4')
    trained = modes.add_parser('trained', help='reserved CPU window; pinned 1214 source only')
    for mode in (boundary, trained):
        mode.add_argument('--output', type=Path, required=True, help='new directory outside checkout')
    trained.add_argument('--checkpoint', type=Path, required=True, help='official HF snapshot root')
    trained.add_argument('--receipt', type=Path, required=True, help='independent B2 verify_local JSON receipt')
    trained.add_argument('--metadata', type=Path, required=True, help='audited C9a model-00001-of-00009.gguf')
    trained.add_argument('--context', type=int, required=True, help='reserved real context C')
    trained.add_argument('--ids', type=int, nargs='+', required=True, help='even text donor sequence, 2..128 IDs')
    trained.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    require(not output.is_relative_to(ROOT) and not output.exists(), 'require new output outside checkout')
    official = locked_inputs()
    if args.mode == 'trained':
        from .graft_donor import produce
        context, length = args.context, len(args.ids)
        list(geometry(context, length))  # Refuse invalid requests before touching any model files.
        require(not output.is_relative_to(args.checkpoint.resolve()), 'output inside checkpoint')
        values, evidence = produce(args, official)
    else:
        context, length = 5, 4
        values, evidence = fixture()
    output.mkdir()
    bank = write_bank(output / 'bank.gguf', context, length, values)
    result = {'schema': 'hf2q.adr066-graft.v1', 'mode': args.mode, 'context': context,
              'donor_length': length, 'bank': bank, 'evidence': evidence, 'production_fallback': False,
              'inventory_sha256': INVENTORY, 'calibration_sha256': CALIBRATION,
              'position_config_sha256': POSITION, 'writer_sha256': sha(Path(__file__).read_bytes())}
    with (output / 'manifest.json').open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'mode': args.mode, 'output': str(output), 'sha256': bank['sha256']}))


if __name__ == '__main__':
    main()

"""Check the trained C9a token-serial backbone blocks and draft, not the served profile."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_oracle import evidence, runner
from adr066_oracle.reference import LOCK, MEMBERS
from adr066_replay import inventory
from adr066_replay.dspark_inventory import Draft
from adr066_replay.extract_engram import Source
from adr066_replay.main import THRESHOLDS, frozen_inputs
from adr066_replay.trained import AUDIT, LAYERS, TOKENS, digest, require


class TrainedBlock(inventory.Position):
    dim, expert_width, q_rank, o_width = 5120, 2304, 1280, 8192
    compressors, reused_top_k, unit_ratio_start = (2, 14, 20), (39,), 20
    engram_layers, engram_width = (1, 14), 6144
    fixed_picks = {39: len(TOKENS)}

    def capture(self):
        self.capture_layers(LAYERS, 8)


class TrainedDraft(Draft):
    dim, expert_width, q_rank, o_width = 5120, 2304, 1280, 8192
    block_rows, experts, vocab = 5, 256, 129280


def ceiling_key(name, *, synthetic):
    """Normalize only to look up a ceiling, never to align two observations."""
    def group(match):
        layer = int(match[1])
        if layer < 2:
            return match[0]
        return 'layers.paired.' if layer < (5 if synthetic else 20) else 'layers.unit.'

    name = re.sub(r'^position\.\d+\.', '', name)
    name = re.sub(r'layers\.(\d+)\.', group, name)
    name = re.sub(r'\.call\.\d+\.', '.', name)
    name = re.sub(r'\.experts\.\d+\.', '.experts.', name)
    return re.sub(r'\.token_rows\.[0-9_]+\.', '.', name)


def ceilings(calibration):
    limits = {}
    for name, values in calibration['floating'].items():
        key = ceiling_key(name, synthetic=True)
        units = values['bf16_rounding_units']
        require(math.isfinite(units) and units >= 0, name)
        limits[key] = max(limits.get(key, 0), units)
    return limits


def compare(reference, actual, limits):
    missing = reference.keys() ^ actual.keys()
    require(reference and not missing, f'trained inventory mismatch: {sorted(missing)[:8]}')
    failures = {}
    changed = 0
    for name, value in reference.items():
        candidate = actual[name]
        require(candidate.shape == value.shape and candidate.dtype == value.dtype, name)
        if value.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            # Includes E8M0 and E4M3: their bit patterns, not their decoded
            # distances, are the contract even after earlier floating drift.
            a = value.contiguous().reshape(-1).view(torch.uint8)
            b = candidate.contiguous().reshape(-1).view(torch.uint8)
            if not torch.equal(a, b):
                changed += 1
                failures[name] = {'different_bytes': int((a != b).sum())}
            continue
        require(torch.isfinite(value).all() and torch.isfinite(candidate).all(), name)
        if torch.equal(value, candidate):
            continue
        changed += 1
        metrics = evidence.metrics(value, candidate)
        require(all(math.isfinite(v) for v in metrics.values()), name)
        cap = limits.get(ceiling_key(name, synthetic=False), 0)
        if metrics['bf16_rounding_units'] > cap:
            failures[name] = dict(metrics, limit=cap)
    return dict(tensors=len(actual), changed=changed, failures=failures, passed=not failures)


def reference(root, inputs, receipts, layer=None):
    folder = root / ('draft' if layer is None else f'oracle-{layer}')
    paths = ['oracle.safetensors', 'kernel-calls.json', 'tensor-inventory.json']
    if layer is not None:
        paths.append('manifest.json')
    identities = {name: {'bytes': (folder / name).stat().st_size, 'sha256': digest(folder / name)}
                  for name in paths}
    receipts[folder.name] = identities
    source = Source(folder, identities)
    if layer is not None:
        info = source.json('manifest.json')
        require(info['schema'] == 'hf2q.adr066-real-layer-oracle.v1' and info['layer_id'] == layer
                and info['source'] == inputs['source'] and info['input'] == 'external source states'
                and info['weights'] == 'external HF checkpoint' and not info['production_fallback'],
                f'unbound block {layer}')
    return inventory.reference(source, draft_rows=TrainedDraft.block_rows)


def backbone(root, inputs, receipts):
    result = {}
    for layer in LAYERS:
        require(digest(root / f'input-{layer}.safetensors') == inputs['states'][str(layer)],
                f'changed block inputs {layer}')
        tensors = reference(root, inputs, receipts, layer)
        for key, value in tensors.items():
            if '.layer.output.' in key:
                alias = key.replace('.layer.output.', '.module..call.0000.outputs.')
                require(evidence.tensor_identity(value) == evidence.tensor_identity(tensors[alias]), key)
                continue
            name = key.replace('.module.', f'.module.layers.{layer}.').replace(
                f'.layers.{layer}..', f'.layers.{layer}.').replace('.site.', f'.site.layers.{layer}.')
            require(name not in result, f'duplicate block output {name}')
            result[name] = value
    return result


def captured(root, inputs, files):
    blocks, draft, pairs = {}, {}, {}
    for pos, token in enumerate(TOKENS):
        path = root / f'serial-{pos}.safetensors'
        files[path.name] = digest(path)
        require(inputs['captures'][path.name] == files[path.name], 'changed target trace')
        x = load_file(path)
        require(x['tokens'].item() == token, 'wrong target token')
        planes = {key[:-6]: inventory.fp8(x, key[:-6]) for key in x if key.endswith('.codes')}
        TrainedBlock(blocks, x, planes, pos, 0, pairs).capture()
        path = root / f'serial-draft-{pos}.safetensors'
        files[path.name] = digest(path)
        taps = [x[f'blk.{i}.residual_in'].reshape(1, 1, 4, 5120).bfloat16().mean(2) for i in (37, 38, 39)]
        draft[f'position.{pos:05d}.main_hidden'] = torch.cat(taps, dim=-1)
        TrainedDraft(draft, load_file(path), pos).capture()
    require(not pairs, 'incomplete compressor pairs')
    return blocks, draft


def qualify(root, proof):
    _, _, calibration, frozen, _ = frozen_inputs(proof)
    inputs = json.loads((root / 'inputs.json').read_bytes())
    audit = json.loads(AUDIT.read_bytes())['audit']
    source = inputs['source']
    official = json.loads(LOCK.read_bytes())['hub']['official']
    require(source['inventory_sha256'] == audit['inventory_sha256'] == digest(LOCK)
            and source['repository'] == audit['repo'] == official['repo']
            and source['revision'] == audit['revision'] == official['revision'],
            'wrong trained checkpoint')
    # Keep the original B3 ceilings. Only the image processor changed among
    # oracle imports; this comparison executes text and DSpark, never images.
    for name in MEMBERS:
        member = source['files'][name]
        locked = official['files']['inference/' + name]
        require(member['git_blob_sha1'] == locked['git_blob_sha1'] and member['bytes'] == locked['size'],
                f'unbound trained source: {name}')
        if name != 'image_processor.py':
            require(member == calibration['source']['files'][name], f'B3 source mismatch: {name}')
    contract = json.loads(THRESHOLDS.read_bytes())['diagnostic']['real_dimensions']
    require(list(LAYERS) == contract['layers_Q2a'] and inputs['tokens'] == TOKENS
            and inputs['publication'] == audit['publication'] and inputs['rows'], 'wrong capture identity')
    receipts, files = {}, {}
    blocks, draft = captured(root, inputs, files)
    report = dict(schema='hf2q.adr066-trained-inventory.v1', layers=LAYERS, tokens=TOKENS,
                  scope='token-serial real-width per-tensor ceilings only; no served, vision or isolated proof',
                  inputs_sha256=digest(root / 'inputs.json'), files=files, oracles=receipts, frozen=frozen,
                  trained_revision=source['revision'], audit_sha256=digest(AUDIT))
    for name, actual in [('main', blocks), ('dspark', draft)]:
        raw = json.loads((proof / name / 'calibration.json').read_bytes())
        oracle = backbone(root, inputs, receipts) if name == 'main' else reference(root, inputs, receipts)
        report[name] = compare(oracle, actual, ceilings(raw))
    report['passed'] = report['main']['passed'] and report['dspark']['passed']
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--proof', type=Path, required=True)
    args = parser.parse_args()
    runner.configure(1)
    report = qualify(args.capture, args.proof)
    json.dump(report, sys.stdout, sort_keys=True, indent=2, allow_nan=False)
    print()
    sys.exit(0 if report['passed'] else 1)

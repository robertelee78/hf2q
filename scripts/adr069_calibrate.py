#!/usr/bin/env python3
"""B3 calibration, not a candidate runner. Supply B2's --source, --target and --proof (directory a)."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from safetensors.torch import load_file
import torch

from adr069_oracle import evidence, real, reference

FIXTURES = Path(__file__).parent / 'fixtures'
PROMPTS = ('fn parse_port(s: &str) -> Result<u16, String> { s.parse().unwrap() }\n',
           'Return the invoice number for order 42. Order 12: B8. Order 42: A9.\n')


def checked(directory, name, digests):
    path = directory / name
    with path.open('rb') as f:
        reference.require(hashlib.file_digest(f, 'sha256').hexdigest() == digests[name], name)
    return load_file(path)


def errors(x, y):
    delta = (x - y).abs()
    return dict(evidence.distribution(x, y), rows=x.size(-2),
                relative_l2=float(delta.norm() / x.norm()),
                relative_peak=float(delta.max() / x.abs().max()))


def perturbations(directory):
    digests = json.loads((FIXTURES / 'adr069-oracle-review.json').read_text())['artifact_sha256']
    controls = checked(directory, 'controls.safetensors', digests)
    original = controls['codec.input'].double()
    f32 = checked(directory, 'f32.prefill.safetensors', digests)
    bf16 = checked(directory, 'bf16.prefill.safetensors', digests)
    result = {}
    for name in ('logits', 'mtp.logits'):
        x = f32[name].double()
        out = {'self': errors(x, x), 'bf16': errors(x, bf16[name].double())}
        for codec in ('q8_0', 'q4_K'):
            # Inject the measured codec error, scaled to the logit's RMS. This
            # stressor is neither quantized inference nor a quality estimate.
            error = (controls[f'codec.{codec}.decoded'] - original).flatten()
            scale = x.norm() / math.sqrt(x.numel()) / (original.norm() / math.sqrt(original.numel()))
            noise = error.repeat(math.ceil(x.numel() / error.numel()))[:x.numel()].view_as(x)
            out[codec] = errors(x, x + noise * scale)
        result[name] = out
    return result


def cutoff(scores, counts, budget, group_size, **kwargs):
    """Observe scores *before* invoking any selector; no ordering of tied indices needed."""
    reference.require((budget, group_size) == (2048, 4), 'unexpected geometry')
    k = budget // group_size
    reference.require(torch.isfinite(scores).all(), 'nonfinite QSA scores')
    margins = []
    for row, count in zip(scores[0], counts[0, 1:].tolist(), strict=True):
        n = count // group_size
        if n > k:
            values = row[:n].sort(descending=True).values
            margins.append(float(values[k-1] - values[k]))
    margins.sort()
    return {'competitive_rows': len(margins), 'ties': margins.count(0),
            'within_1e-4': sum(x <= 1e-4 for x in margins),
            'minimum': margins[0], 'p50': margins[(len(margins)-1)//2], 'maximum': margins[-1]}


def indexer_probes(source, target):
    # A single *real* indexer, isolated from upstream GR/MoE. Byte-rank IDs
    # deliberately omit BPE merges so repetition and alignment are explicit.
    # These are probe frequencies, NOT a prediction of full-model prevalence.
    data, _ = reference.sources(source)
    cfg, index, receipt = reference.checkpoint_metadata(target)
    ref = reference.load(data)
    ref.select_compression_indices = cutoff
    text = reference.config(cfg, tiny=False).text_config
    slices = real.Slices(target, index, receipt)
    layer = slices.attach(ref.Qwen4MoeTextQSAIndexer(text, 3),
                          'model.language_model.layers.3.self_attn.indexer.')
    rotary = ref.Qwen4MoeTextRotaryEmbedding(text)
    import base64
    bpe = (target / 'tiktoken.model').read_bytes()
    reference.require(reference.sha(bpe) == receipt['files']['tiktoken.model']['sha256'], 'BPE drift')
    ids = {base64.b64decode(token): int(rank) for token, rank in map(bytes.split, bpe.splitlines())}
    probes = []
    for prompt in PROMPTS:
        rows = [slices.read('model.language_model.embed_tokens.weight', ids[bytes([byte])])
                for byte in prompt.encode()]
        n = 2304
        x = torch.stack(rows).repeat(math.ceil(n / len(rows)), 1)[:n].unsqueeze(0)
        positions = torch.arange(n).view(1, 1, n).expand(3, 1, n)
        stats = layer(x, rotary(x, positions), ref.create_compression_mask(text, x, None))
        probes.append(dict(prompt=prompt, positions=n, **stats))
    return {'source': receipt['revision'], 'ranges': slices.receipt(), 'prompts': probes}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('source', 'target', 'proof'):
        parser.add_argument('--' + flag, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        print(json.dumps({'perturbation': perturbations(args.proof),
                          'qsa': indexer_probes(args.source, args.target)}, indent=2, allow_nan=False))

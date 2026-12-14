"""V1 CPU eager reference, isolated from candidate graphs and conversions."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F

from adr069_oracle import reference as b2
from adr069_oracle.reference import require, sha


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def module(data, cfg):
    # Same inert adapters as B2, but no text, expert, CUDA or MTP dependencies.
    scope = dict(torch=torch, nn=nn, F=F, GradientCheckpointingLayer=nn.Module,
                 Qwen4MoePreTrainedModel=b2.EagerModel, BaseModelOutputWithPooling=SimpleNamespace,
                 is_flash_attention_requested=lambda c: c._attn_implementation.startswith('flash'),
                 get_max_seqlen=lambda cu, *a, **kw: int(cu.diff().max()),
                 ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda name, eager: {'eager': eager}[name]),
                 ACT2FN={'gelu_pytorch_tanh': lambda x: F.gelu(x, approximate='tanh')})
    for name, names in [('vision_utils.py', {'get_vision_cu_seqlens', 'get_vision_attention_seqlens',
                                            'get_vision_position_ids', '_interpolation_axis_taps_weights',
                                            'get_vision_interpolation_indices_and_weights'}),
                        (b2.MODEL, {'repeat_kv', 'rotate_half', 'eager_attention_forward',
                                    'apply_rotary_pos_emb_vision', 'Qwen4MoeVisionRotaryEmbedding',
                                    'Qwen4MoeVisionMLP', 'Qwen4MoeVisionPatchEmbed', 'Qwen4MoeVisionPatchMerger',
                                    'Qwen4MoeVisionBlock', 'Qwen4MoeVisionAttention', 'Qwen4MoeVisionModel'})]:
        b2.declarations(data[name], name, lambda node: getattr(node, 'name', '') in names, scope)
    with torch.device('meta'):
        model = scope['Qwen4MoeVisionModel'](cfg)
    # Nonpersistent RoPE buffers must be real F32 values, never meta/BF16.
    model.rotary_emb = scope['Qwen4MoeVisionRotaryEmbedding'](cfg)
    return model.eval()


def mapped(name, tensor):
    # Explicit independent GGUF witness, including the noncontiguous temporal split.
    if name == 'patch_embed.proj.weight':
        return {'v.patch_embd.weight': tensor[:, :, 0], 'v.patch_embd.weight.1': tensor[:, :, 1]}
    stem, leaf = name.rsplit('.', 1)
    if stem.startswith('blocks.'):
        _, i, key = stem.split('.', 2)
        key = {'norm1': 'ln1', 'norm2': 'ln2', 'attn.qkv': 'attn_qkv', 'attn.proj': 'attn_out',
               'mlp.linear_fc1': 'ffn_up', 'mlp.linear_fc2': 'ffn_down'}[key]
        dest = f'v.blk.{i}.{key}'
    else:
        dest = {'patch_embed.proj': 'v.patch_embd', 'pos_embed': 'v.position_embd', 'merger.norm': 'v.post_ln',
                'merger.linear_fc1': 'mm.0', 'merger.linear_fc2': 'mm.2'}[stem]
    return {dest + '.' + leaf: tensor}


def weights(root, model, target, index, receipt, tiny):
    sources = {k.removeprefix('model.visual.'): v for k, v in index['weight_map'].items()
               if k.startswith('model.visual.')}
    require(set(sources) == set(model.state_dict()) and len(sources) == (21 if tiny else 333), 'visual catalog')
    state, catalog, members = {}, {}, {}
    for member in sorted(set(sources.values())):
        require(member == 'model.safetensors' if tiny else member in receipt['files'], 'unexpected source member')
        path = target / member
        if not tiny:
            require(path.stat().st_size == receipt['files'][member]['size'] and
                    digest(path) == receipt['files'][member]['sha256'], 'B1 member: ' + member)
        members[member] = receipt['files'][member]['sha256'] if not tiny else digest(path)
        with safe_open(path, framework='pt', device='cpu') as reader:
            for key in sorted(k for k, v in sources.items() if v == member):
                value = reader.get_tensor('model.visual.' + key)
                require(value.dtype == torch.bfloat16 and torch.isfinite(value).all(), 'invalid source ' + key)
                state[key] = value
                for name, piece in mapped(key, value).items():
                    require(name not in catalog, 'duplicate output ' + name)
                    catalog[name] = dict(shape=list(piece.shape), sha256=sha(piece.contiguous().view(torch.uint8).numpy()))
    model.load_state_dict(state, strict=True, assign=True)
    (root / 'catalog.json').write_text(json.dumps(catalog, sort_keys=True))
    return members


def tiny_inputs(root, fixture, cases, inputs):
    review = json.loads((b2.ROOT / 'scripts/fixtures/adr069-oracle-review.json').read_bytes())
    for file in ('checkpoint/model.safetensors', 'f32.media.safetensors', 'bf16.media.safetensors'):
        require(digest(fixture / file) == review['artifact_sha256'][file], 'wrong B2 ' + file)
    expected = {mode: load_file(fixture / f'{mode}.media.safetensors') for mode in ('f32', 'bf16')}
    for kind in ('image', 'video'):
        patches, grid = [expected['f32'][f'{kind}.{x}'] for x in ('patches', 'grid')]
        require(torch.equal(patches, expected['bf16'][kind + '.patches']) and
                torch.equal(grid, expected['bf16'][kind + '.grid']), 'unmatched B2 input')
        inputs['b2_' + kind] = patches, grid
        cases['b2_' + kind] = dict(kind='b2', grid=grid[0].tolist())
        (root / f'b2_{kind}.f32').write_bytes(patches.numpy().tobytes())
    return expected


def measure(ref, actual):
    require(ref.shape == actual.shape and np.isfinite(ref).all() and np.isfinite(actual).all(), 'shape or nonfinite')
    ref = ref.astype(np.float64)
    error = actual - ref
    result = {}
    for key, reduction in [('relative_l2', lambda x: np.sqrt(np.sum(x*x))),
                           ('relative_peak', lambda x: np.abs(x).max())]:
        denominator, numerator = reduction(ref), reduction(error)
        require(denominator != 0 or numerator == 0, key + ' nonzero error for zero reference')
        result[key] = float(numerator / denominator if denominator else 0.)
    return result


def capture(model, patches, grid):
    trace = []
    hook = model.blocks[0].register_forward_pre_hook(lambda _, args: trace.append(args[0]))
    hooks = [block.register_forward_hook(lambda _, args, out: trace.append(out)) for block in model.blocks]
    try:
        output = model(patches, grid)
    finally:
        for h in [hook, *hooks]:
            h.remove()
    require(len(trace) == 1 + len(model.blocks) and torch.equal(trace[-1], output.last_hidden_state), 'missing block')
    return torch.stack(trace).float().numpy(), output.pooler_output.float().numpy()


def sites(trace, features):
    return {'stem': trace[0], **{f'block.{i}': x for i, x in enumerate(trace[1:])}, 'features': features}


def reference(root, target, data, cfg, index, receipt, fixture, cases, inputs, policy):
    tiny = fixture is not None
    if tiny:
        expected = tiny_inputs(root, fixture, cases, inputs)
        target = fixture / 'checkpoint'
        index = json.loads((target / 'model.safetensors.index.json').read_bytes())
    config = b2.config(cfg, tiny=tiny).vision_config
    model = module(data, config)
    members = weights(root, model, target, index, receipt, tiny)
    paired = {}
    for mode in ('bf16', 'f32'):
        if mode == 'f32':
            model.float()
        for name, args in inputs.items():
            trace, features = capture(model, *args)
            # Separate execution, same official operands. Check every site
            # before deriving a budget from reference arithmetic drift.
            again = capture(model, *args)
            require(np.array_equal(trace, again[0]) and np.array_equal(features, again[1]), 'unstable reference')
            if name.startswith('b2_'):
                for suffix, observed in [('tower', trace[-1]), ('features', features)]:
                    golden = expected[mode][name[3:] + '.' + suffix].float().numpy()
                    require(np.array_equal(observed, golden), 'B2 reference mismatch: ' + name + '.' + suffix)
            path = root / f'{name}.{mode}.npz'
            np.savez(path, trace=trace, features=features)
            if mode == 'f32':
                with np.load(root / f'{name}.bf16.npz') as other:
                    control = sites(other['trace'], other['features'])
                paired[name] = {}
                for site, x in sites(trace, features).items():
                    drift = measure(x, control[site])
                    rules = policy['real_panel']
                    # Keep all measurements, including rejected controls. No
                    # candidate can qualify a site whose reference failed.
                    breaches = [] if tiny else [k for k, v in drift.items() if v > rules['caps'][k]]
                    limits = {
                        mode: {k: policy['limits'][mode][k] if tiny else
                               min(rules['caps'][k], v * rules['factor'][mode]) for k, v in drift.items()}
                        for mode in ('same_mode', 'bf16_vs_f32')
                    }
                    paired[name][site] = dict(drift=drift, breaches=breaches, **limits)
    return dict(members=members, paired=paired, depth=config.depth, hidden=config.hidden_size,
                projected=config.out_hidden_size)

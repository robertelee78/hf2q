"""Replay the B2 layer equations with H weights, not GGUF or candidate intermediates."""
import importlib.util
import json
from pathlib import Path

from safetensors import safe_open
import torch

from adr070_oracle import common, quant, target


def replay(path, digest):
    pin = Path(__file__).resolve().parent / 'fixtures/adr070-draft-authority.json'
    if digest != json.loads(pin.read_bytes())['target']['weights_sha256']:
        raise ValueError('not the pinned H source')
    # Give this replay its own weight providers without mutating the imported
    # oracle, its seeded prefix state or any of the sealed B2 files.
    spec = importlib.util.spec_from_file_location('adr070_oracle.checkpoint_target', target.__file__)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    tape, biases = {}, {}
    with safe_open(path, framework='pt') as source:
        def load(name):
            return source.get_tensor('model.llm.' + name).float()

        class Layer(common.Weights):
            def __call__(self, key, *shape, **kwargs):
                p = int(self.prefix.removeprefix('physical'))
                base = f'layers.{p}.'
                if key == 'message_query':
                    def query(kind):
                        return load(f'middle_cycle_cross_pass_{kind}queries').view(12, 2, -1)[p-6]
                    q, mlp = query('')
                    k, v = query('kv_')
                    x = torch.stack((q, k, v, mlp))
                elif key in ('attn_query', 'mlp_query'):
                    name = f'attn_queries.{p-1}' if key == 'attn_query' else f'mlp_queries.{p}'
                    x = load('attn_res.' + name).reshape(shape)
                elif key.startswith('gate'):
                    gate, proj = key.split('.')
                    name = ('attn', 'k', 'v', 'mlp')[int(gate[-1])]
                    x = load(base + f'controllers.{name}.{proj}_weight')
                elif key.startswith('norm'):
                    name = 'qkv'[int(key[-1])] + '_input_norm' if p == 11 else 'attn_norm'
                    x = load(base + name + '.weight')
                elif key in ('k.taps', 'v.taps') and p == 11:
                    x = load(base + f'attn.{key[0]}_sconv.static_w')
                elif key in ('attn_conv', 'mlp_conv', 'k.taps', 'v.taps'):
                    stem = 'attn.' + key[0] if key.endswith('.taps') else key.split('_')[0]
                    x = load(base + stem + '_sconv.weight').squeeze(1).T.contiguous()
                else:
                    suffix = {
                        'q': 'attn.wq_du.weight', 'k': 'attn.wk_dv.weight', 'v': 'attn.wv_dv.weight',
                        'rel': 'attn.wr_du.weight', 'o': 'attn.wo_ud.weight', 'out_gate': 'attn.gate_attn.weight',
                        'profiles': 'attn.rel_logits_proj.proj', 'sink': 'attn.attn_sink_proj.weight',
                        'qs': 'attn.q_l2_clip.scale', 'rs': 'attn.rel_l2_clip.scale',
                        'k.dynamic': 'attn.k_sconv.weight_proj', 'v.dynamic': 'attn.v_sconv.weight_proj',
                        'post_norm': 'mlp_norm.weight', 'router': 'mlp.gate.weight', 'bias': 'mlp.gate.bias',
                    }[key]
                    x = load(base + suffix)
                    if key == 'bias':
                        biases[p] = x
                if x.shape != shape:
                    raise ValueError(f'H layer {p} {key}: {x.shape} != {shape}')
                return x

        def expert(name, rows, cols, nv):
            physical, expert_id = name.split('/expert')
            layer = int(physical.removeprefix('physical'))
            e, proj = expert_id.split('.')
            index = int(e)
            base = f'model.llm.layers.{layer}.mlp.experts.w{proj}_weight'
            codes, scales = (source.get_slice(base + suffix)[index].view(torch.uint8).numpy()
                             for suffix in ('', '_scale'))
            outer = {} if not nv else dict(amax=source.get_tensor(base + '_amax')[index].item(),
                                            denominator=source.get_tensor(base + '_outer_scale_denominator').item())
            result = torch.from_numpy(quant.decode(codes, scales, **outer))
            if result.shape != (rows, cols):
                raise ValueError('H expert shape mismatch')
            return result

        oracle.Weights = lambda prefix: (Layer if prefix.startswith('physical') else common.Weights)(prefix)
        oracle.expert_weight = expert
        oracle.real_layers(tape)
    return tape, biases

"""Check C1 mappings against H, then resolve the complete physical-to-wire plan."""
from verify_adr066_lossless import load, require, unique
from .formats import DRAFT, MTP, TEXT, VISION, coverage, fields


# Names only; shape, type, group membership and payload ranges come from H.
ROOT = {
    'embed.weight': 'token_embd.weight', 'embed_norm.weight': 'token_embd_norm.weight',
    'norm.weight': 'output_norm.weight', 'unembed.weight': 'output.weight',
    'attn_res.output_query': 'output_depth_query',
    'middle_cycle_cross_pass_queries': 'loop_queries',
    'middle_cycle_cross_pass_kv_queries': 'loop_kv_queries',
}
BLOCK = {
    'attn.wq_du.weight': 'attn_q.weight', 'attn.wk_dv.weight': 'attn_k.weight',
    'attn.wv_dv.weight': 'attn_v.weight', 'attn.wo_ud.weight': 'attn_output.weight',
    'attn.wr_du.weight': 'attn_rel.weight', 'attn.gate_attn.weight': 'attn_gate.weight',
    'attn.attn_sink_proj.weight': 'attn_sink.weight', 'attn.q_l2_clip.scale': 'attn_q_clip.scale',
    'attn.rel_l2_clip.scale': 'attn_rel_clip.scale', 'attn.rel_logits_proj.proj': 'attn_rel_logits.weight',
    'mlp_sconv.weight': 'ffn_sconv.weight', 'mlp_norm.weight': 'ffn_norm.weight',
    'mlp.gate.weight': 'ffn_gate_inp.weight', 'mlp.gate.bias': 'ffn_gate_inp.bias',
}
VISUAL = {
    'embeddings.class_embedding': 'v.class_embd', 'embeddings.cls_position_embedding': 'v.cls_position_embd',
    'embeddings.patch_embedding.weight': 'v.patch_embd.weight', 'embeddings.position_embedding': 'v.position_embd.weight',
    'ln_pre.bias': 'v.pre_ln.bias', 'ln_pre.weight': 'v.pre_ln.weight',
    'proj_in.weight': 'mm.0.weight', 'proj_out.weight': 'mm.2.weight',
}
VISION_BLOCK = {
    'ln_1': 'ln1', 'ln_2': 'ln2', 'ls_1': 'ls1', 'ls_2': 'ls2',
    'mlp.c_fc': 'ffn_up', 'mlp.c_proj': 'ffn_down', 'self_attn.q_proj': 'attn_q',
    'self_attn.k_proj': 'attn_k', 'self_attn.v_proj': 'attn_v', 'self_attn.out_proj': 'attn_out',
}


def destination(member, key):
    if member == MTP:
        return 'mtp.' + key.replace('layers.', 'blk.')
    if member == VISION:
        tail = key.removeprefix('model.visual.').removeprefix('backbone.')
        if tail in VISUAL:
            return VISUAL[tail]
        _, layer, param = tail.split('.', 2)
        kind, suffix = param.rsplit('.', 1)
        return f'v.blk.{layer}.{VISION_BLOCK[kind]}.{suffix}'
    tail = key.removeprefix('model.llm.')
    if tail in ROOT:
        return ROOT[tail]
    prefix, layer, param = tail.split('.', 2)
    if prefix == 'attn_res':
        if layer == 'attn_queries':
            return f'blk.{int(param) + 1}.attn_depth_query'
        return f'blk.{param}.ffn_depth_query'
    if param.startswith('controllers.'):
        _, gate, task = param.split('.')
        suffix = f"loop_{gate}_{task.removesuffix('_weight')}.weight"
    elif param.startswith('mlp.experts.'):
        proj = 'gate_up' if '.w13_' in key else 'down'
        field = param.partition('_weight')[2].lstrip('_')
        suffix = f"ffn_{proj}_exps.{field if field in ('amax', 'outer_scale_denominator') else 'weight'}"
    else:
        suffix = BLOCK.get(param, param.replace('attn.', 'attn_'))
    return f'blk.{layer}.{suffix}'


def plan(source, weights, assets, meta, outputs):
    catalog = unique(load(item) for item in meta['hf2q.catalog.source_tensors'])
    coverage(catalog.keys(), source.keys(), 'C1 vs H')
    groups = load(assets['hf_quant_config.json'])
    names = ('Float', 'Bfloat', 'Nvfp4', 'Mxfp8', 'Head')
    parameters = unique(load(item) for item in meta['hf2q.catalog.parameters'])
    group = {}
    for scope, labels in [('model', names), ('mtp', ('Bfloat',))]:
        for label, spec in zip(labels, groups[scope]['parameter_groups'], strict=True):
            for key in spec.pop('tensors'):
                group[key] = label
            require(parameters[label] == spec, f'{label}: H parameter group')
    jobs, ratios, physical = {}, [], set()

    def add(member, name, sources, dtype, shape):
        key = (member, name)
        require(key not in jobs, f'{key}: duplicate mapping')
        if key in outputs:
            tensor = outputs[key]
            require((tensor.dtype, tensor.shape) == (dtype, shape),
                    f'{key}: expected {dtype}{shape}, got {tensor.dtype}{tensor.shape}')
        jobs[key] = sources

    for key, tensor in source.items():
        member = MTP if tensor.fd == weights[DRAFT].fileno() else VISION if key.startswith('model.visual.') else TEXT
        component = {TEXT: 'Text', VISION: 'Vision', MTP: 'Mtp'}[member]
        label = group.get(key, 'Companion')
        name = destination(member, key)
        split = '.w13_' in key
        storage = 'Dense'
        if label in ('Nvfp4', 'Mxfp8'):
            nv = label == 'Nvfp4'
            experts, rows, packed = tensor.shape
            width = packed * (2 if nv else 1)
            scale = key + '_scale'
            require(source[scale].shape == (experts, rows, width // (16 if nv else 32)), scale)
            storage = {'Expert': dict(wire=40 if nv else 43, gguf_shape=[width, rows, experts], split_gate_up=split)}
            add(member, name, [key, scale], label.upper(), (experts, rows, width))
            physical.update((key, scale))
            if nv:
                ratio = name.removesuffix('weight') + 'scale'
                add(member, ratio, [key + '_amax', key + '_outer_scale_denominator'], 'F32', (experts,))
                ratios.append(ratio)
        elif label == 'Companion' and key.endswith('_weight_scale'):
            storage = {'EmbeddedScale': dict(split_gate_up=split)}
        else:
            add(member, name, [key], tensor.dtype, tensor.shape)
            physical.add(key)
        fields(catalog[key], dict(component=component, group=label, dtype=tensor.dtype,
                                  shape=list(tensor.shape), destination=name, storage=storage), key)
    coverage(physical, source.keys(), 'unmapped H tensor')
    coverage(outputs.keys(), jobs.keys(), 'GGUF vs H')
    require(sorted(meta['inkling2_loop.nvfp4.derived_scales']) == sorted(ratios), 'NVFP4 ratio inventory')
    return jobs

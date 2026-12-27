"""Teacher-forced tiny HF checkpoint and captures. All schedules run their own caches."""
from contextlib import ExitStack
import json
from types import SimpleNamespace

from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F

from . import controls
from .reference import TextConfig, cache, config, require


class MTP(nn.Module):
    """MT:40–70,94–140. Official T blocks; separate positions, pools, KV and collapse."""
    def __init__(self, ref, text):
        super().__init__()
        self.args = TextConfig(**{**vars(text), 'layer_types': ['indexed_attention'],
                                  'num_hidden_layers': 1, 'ple_layer_ids': []})
        self._target_hidden = ref._target_hidden.__get__(self)
        self.fuse_inputs = ref.fuse_inputs.__get__(self)
        h = text.hidden_size
        self.pre_fc_norm_hidden = ref.Qwen4MoeTextRMSNorm(4*h, eps=text.rms_norm_eps)
        self.pre_fc_norm_embedding = ref.Qwen4MoeTextRMSNorm(h, eps=text.rms_norm_eps)
        self.fc_embedding = nn.Linear(h, h, bias=False)
        self.fc_hidden = nn.Linear(h, h, bias=False)
        self.layers = nn.ModuleList([ref.Qwen4MoeTextDecoderLayer(self.args, 0)])
        self.hyper_connection_mixer = ref.Qwen4MoeTextGatedResidual(self.args, use_combine=False)

    def forward(self, ref, token, hidden, positions, kv):
        fused = self.fuse_inputs(token, hidden)
        mask = ref.create_compression_mask(self.args, token, None, cache=kv)
        updated = self.layers[0](fused, positions, attention_mask=mask, cache=kv)
        return self.hyper_connection_mixer(updated), updated, fused


class Tiny(nn.Module):
    def __init__(self, ref, cfg):
        super().__init__()
        self.model = ref.Qwen4MoeModel(cfg)
        self.mtp = MTP(ref, cfg.text_config)
        self.lm_head = nn.Linear(cfg.text_config.hidden_size, cfg.text_config.vocab_size, bias=False)


def tiny_checkpoint(ref, raw, directory):
    cfg = config(raw, tiny=True)
    model = Tiny(ref, cfg).eval()
    for name, param in model.named_parameters():
        param.uniform_(-0.16, 0.16)
        if name.endswith('linear_attn.norm.weight') or ('visual.' in name and 'norm' in name and name.endswith('weight')):
            param.add_(1)
        # Keep nonpersistent rotary inv_freq buffers in F32.
        param.data = param.data.bfloat16()
    directory.mkdir()
    # Publish the checkpoint layout (split PLE table, full embedding and untied
    # head, 31 MTP tensors) rather than a Python pickle or a synthetic logits file.
    key = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.'
    state = model.state_dict()
    parts = cfg.text_config.split_ngram_parts
    for n, part in enumerate(state.pop(key+'weight').chunk(parts)):
        state[f'{key}shard_{n}.weight'] = part
    weights = directory / 'model.safetensors'
    save_file(state, weights)
    metadata = json.loads(json.dumps(cfg, default=vars))
    text = metadata['text_config']
    text['layer_types'] = raw['text_config']['layer_types'][:4]
    for section in (text, metadata['vision_config']):
        section.pop('_attn_implementation')
    (directory / 'config.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')
    index = {'metadata': {'total_size': sum(x.nbytes for x in state.values())},
             'weight_map': {k: weights.name for k in state}}
    (directory / 'model.safetensors.index.json').write_text(json.dumps(index, sort_keys=True) + '\n')
    stored = load_file(weights)
    stored[key+'weight'] = torch.cat([stored.pop(f'{key}shard_{i}.weight') for i in range(parts)])
    model.load_state_dict(stored, strict=True, assign=True)
    return model


def snapshot(kv, out, prefix):
    for i, layer in enumerate(kv.layers):
        name = prefix + f'{i}.'
        if hasattr(layer, 'conv_states'):
            if layer.recurrent_states[0] is None:
                continue
            out[name+'state'] = layer.recurrent_states[0].clone()
            for j, tail in layer.conv_states.items():
                if tail is not None:
                    out[name+f'conv{j}'] = tail.clone()
        elif layer.keys is not None:
            out[name+'keys'], out[name+'values'] = layer.keys, layer.values
            out[name+'pools'] = layer.compressed_states['indexer'].clone()
            out[name+'tail'] = layer.compression_tails['indexer'].clone()


def observe(stack, layer, out, key):
    def hook(module, record):
        def capture(_, args, output):
            record(args, output)
        stack.callback(module.register_forward_hook(capture).remove)

    def mixer(site):
        def capture(args, result):
            out[key+site+'.input'] = args[0]
            out[key+site+'.mixed'], _, out[key+site+'.inject'] = result
        return capture

    def router(args, result):
        logits, weights, indices = result
        controls.router(*result)
        out[key+'router'], out[key+'weights'], out[key+'experts'] = logits, weights, indices

    hook(layer.attn_hyper_connection, mixer('attn'))
    hook(layer.mlp_hyper_connection, mixer('ffn'))
    hook(layer.mlp.gate, router)
    hook(layer.mlp, lambda a, y: out.update({key+'writer': y}))
    hook(layer, lambda a, y: out.update({key+'input': a[0], key+'post': y}))
    if layer.ple is not None:
        hook(layer.ple, lambda a, y: out.update({key+'ple': y, key+'ids': a[1]}))
        hook(layer.ple.ple_embedding.ngram_embedding,
             lambda a, y: out.update({key+'rows': a[0], key+'ngrams': y.flatten(-2)}))
    if layer.layer_type == 'linear_attention':
        hook(layer.linear_attn, lambda a, y: out.update({key+'branch': y}))
    else:
        hook(layer.self_attn.indexer, lambda a, y: out.update({key+'indices': y}))
        hook(layer.self_attn, lambda a, y: out.update({key+'branch': y[0]}))


def verify_gr(layer, out, key):
    for name, mixer, output, dest in (
            ('attn', layer.attn_hyper_connection, 'branch', 'ffn.input'),
            ('ffn', layer.mlp_hyper_connection, 'writer', 'post')):
        src = out[key+name+'.input'].unflatten(-1, (4, -1)).double()
        norm = src / (src.square().mean(-1, True) + 1e-6).sqrt()
        norm *= 1 + mixer.hc_norm.weight.double().view(4, -1)
        low = norm.flatten(-2) @ mixer.input_mix_weight_down.weight.double().T / 4
        gate = ((low * low.sigmoid()) @ mixer.input_mix_weight_up.weight.double().T).sigmoid()
        read = (gate.view_as(norm) * norm).sum(-2) / 4
        inject = 2 * (norm.flatten(-2) @ mixer.block_inject_weight.weight.double().T / 4).sigmoid()
        write = src + inject.unsqueeze(-1) * out[key+output].double().unsqueeze(-2)
        torch.testing.assert_close(read.float(), out[key+name+'.mixed'], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(write.flatten(-2).float(), out[key+dest], atol=1e-6, rtol=1e-5)


def media_inputs(model, recipe):
    ids = torch.tensor([recipe['ids']])
    kinds = (ids == 248056).long() + 2 * (ids == 248057).long()
    grids = [torch.tensor(recipe[k+'_grid']) for k in ('image', 'video')]
    positions, delta = model.get_rope_index(ids, kinds, *grids)
    out = {'ids': ids, 'mm_types': kinds, 'positions': positions, 'delta': delta}
    for name, grid in zip(('image', 'video'), grids):
        n = int(grid.prod())
        pixels = torch.linspace(-1, 1, n*3*2*16*16).reshape(n, -1)
        if name == 'image':
            channels = pixels.view(n, 3, 2, -1)
            channels[:, :, 1] = channels[:, :, 0]
        result = model.visual(pixels, grid)
        out.update({name+'.grid': grid, name+'.patches': pixels,
                    name+'.tower': result.last_hidden_state, name+'.features': result.pooler_output})
    return out


def schedule(ref, model, inputs, recipe, chunks, analytic=False):
    lm = model.model.language_model
    kv, draft = cache(ref, lm.config), cache(ref, model.mtp.args)
    ids, positions = inputs['ids'], inputs['positions']
    original = lm.embed_tokens(ids)
    expected = original.clone()
    for kind, name in enumerate(('image', 'video'), start=1):
        expected[inputs['mm_types'] == kind] = inputs[name+'.features']
    require(not torch.equal(original, expected), 'media replacements missing')
    successor = torch.cat([expected[:, 1:], lm.embed_tokens(torch.tensor([[recipe['next_id']]]))], dim=1)
    # The harness's choice: one higher than SGLang, mlx-vlm and hf2q, which give a
    # draft row the position of the row it reads.
    successor_pos = torch.cat([positions[..., 1:], positions[..., -1:] + 1], dim=-1)
    data, snapshots, start = {}, {}, 0
    for size in chunks:
        stop = start + size
        span = slice(start, stop)
        media = {}
        for kind, name in enumerate(('image', 'video'), start=1):
            mask = inputs['mm_types'][:, span] == kind
            if mask.any():
                prior = int((inputs['mm_types'][:, :start] == kind).sum())
                features = inputs[name+'.features'][prior:prior+int(mask.sum())]
                media[name] = SimpleNamespace(pooler_output=[features])
        step = {}
        with ExitStack() as stack:
            ref.selection_inputs = []
            stack.callback(delattr, ref, 'selection_inputs')
            for i, layer in enumerate(lm.layers):
                observe(stack, layer, step, f'{i}.')
            observe(stack, model.mtp.layers[0], step, 'mtp.')
            stack.callback(lm.hyper_connection_mixer.register_forward_pre_hook(
                lambda m, a: step.update({'mtp.capture': a[0]})).remove)
            outputs = model.model(input_ids=ids[:, span], cache=kv, position_ids=positions[..., span],
                                  mm_encoder_outputs=media)
            step['collapse'] = outputs['last_hidden_state']
            step['logits'] = model.lm_head(step['collapse'])
            step['top1'] = step['logits'].argmax(-1)
            step['mtp.token'] = successor[:, span]
            controls.exact(step['mtp.capture'], step['3.post'], 'pre-collapse MTP handoff')
            rope = lm.rotary_emb(successor[:, span], successor_pos[..., span])
            step['mtp.collapse'], _, step['mtp.fused'] = model.mtp(
                ref, step['mtp.token'], step['mtp.capture'], rope, draft)
            step['mtp.logits'] = model.lm_head(step['mtp.collapse'])
            step['mtp.top1'] = step['mtp.logits'].argmax(-1)
            target_scores, draft_scores = ref.selection_inputs
            for prefix, (scores, counts) in (('3.', target_scores), ('mtp.', draft_scores)):
                # Align the available columns across schedules, without treating
                # a score for a future or incomplete block as an active decision.
                visible = counts[:, -size:, None] // 4
                width = ids.size(1) // 4
                step[prefix+'counts'] = counts[:, -size:]
                step[prefix+'scores'] = F.pad(scores, (0, width-scores.size(-1))).masked_fill(
                    torch.arange(width) >= visible, 0)
        # Common boundary after decoder 2, before attention in 3. No PLE at 3.
        step['tap.mean'] = step['3.input'].unflatten(-1, (4, -1)).mean(-2)
        step['tap.final'] = lm.hyper_connection_mixer(step['2.post'])
        step['tap.next'] = step['3.attn.mixed']
        for k, v in step.items():
            data.setdefault(k, []).append(v)
        snapshot(kv, snapshots, f'cache.{stop}.')
        snapshot(draft, snapshots, f'cache.{stop}.mtp.')
        start = stop
    require(start == ids.size(1), 'schedule did not consume every row')
    out = {k: torch.cat(v, dim=0 if k.endswith(('.router', '.weights', '.experts')) else 1)
           for k, v in data.items()}
    controls.exact(out['0.input'], expected.repeat(1, 1, 4), 'media substitution')
    controls.exact(out['1.ids'], ids, 'original IDs for PLE')
    ple = lm.layers[1].ple
    controls.exact(out['1.rows'], controls.hash_rows(ids, ple.ple_embedding), 'all PLE hashes')
    controls.exact(out['1.attn.input'], out['1.input'] + out['1.ple'], 'PLE before attention')
    require(all(not torch.equal(out[a], out[b]) for a, b in (('tap.mean', 'tap.final'),
            ('tap.mean', 'tap.next'), ('tap.next', 'tap.final'))), 'ambiguous external tap controls')
    if analytic:
        for i, layer in enumerate(lm.layers):
            verify_gr(layer, out, f'{i}.')
        controls.verify_ple(ple, out['1.input'], out['1.ngrams'], out['1.ple'], kv.layers[1].conv_states[1])
        hidden = out['mtp.capture']
        normed = F.rms_norm(hidden, (hidden.size(-1),), 1+model.mtp.pre_fc_norm_hidden.weight, 1e-6)
        fused = normed.unflatten(-1, (4, -1)) @ model.mtp.fc_hidden.weight.T
        token = F.rms_norm(successor, (successor.size(-1),), 1+model.mtp.pre_fc_norm_embedding.weight, 1e-6)
        fused += (token @ model.mtp.fc_embedding.weight.T).unsqueeze(-2)
        torch.testing.assert_close(out['mtp.fused'], fused.flatten(-2), atol=1e-6, rtol=1e-5)
    return out, snapshots

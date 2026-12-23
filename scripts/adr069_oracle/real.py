"""B1 local single-layer fixtures. No whole expert, vocabulary or PLE table load."""
from contextlib import ExitStack
from functools import partial
import json
import math

from safetensors import safe_open
import torch

from . import controls, graph
from .reference import cache, config, require, sha


class Slices:
    """Record content identities of exactly the ranges touched, not a fresh B1 file attestation."""
    def __init__(self, directory, index, receipt):
        self.directory = directory
        self.files = receipt['files']
        self.parts = index['weight_map']
        self.reads = {}

    def read(self, name, row=None):
        part = self.parts[name]
        path = self.directory / part
        require(path.stat().st_size == self.files[part]['size'], f'shard extent: {part}')
        with safe_open(path, framework='pt', device='cpu') as reader:
            view = reader.get_slice(name)
            shape = view.get_shape()
            extent = shape if row is None else shape[1:]
            require(math.prod(extent) <= 8192*2048, f'oversized reference slice: {name}')
            data = reader.get_tensor(name) if row is None else view[row]
        key = name if row is None else f'{name}[{row}]'
        require(data.dtype in (torch.bfloat16, torch.int64), f'wrong type: {key}')
        self.reads[key] = [part, shape, str(data.dtype), data.nbytes, sha(data.view(torch.uint8).numpy())]
        return data

    def table(self, prefix, rows):
        # The released 128 row shards include padding. Derive extent from total
        # vocabulary, not a lexical shard order or the number of hash heads.
        per_shard = self.rows_per_shard
        result = []
        for row in rows.flatten().tolist():
            shard, local = divmod(row, per_shard)
            result.append(self.read(f'{prefix}.shard_{shard}.weight', local))
        return torch.stack(result).reshape(*rows.shape, 128)

    def attach(self, module, prefix):
        # Constructed on meta. Replace ONLY data access; T still dispatches the
        # experts, makes the hash decisions and performs the actual reductions.
        missing = set()
        for name, child in module.named_modules():
            if name.endswith('mlp.experts'):
                for field in ('gate_up_proj', 'down_proj'):
                    delattr(child, field)
                    setattr(child, field, ExpertRows(self, prefix+name+'.'+field))
            if name.endswith('ple_embedding'):
                self.rows_per_shard = child.ngram_embedding.num_embeddings // 128
                child.ngram_embedding.forward = partial(self.table, prefix+name+'.ngram_embedding')
                missing.add(name+'.ngram_embedding.weight')
        tensors = {key: self.read(prefix+key) for key in module.state_dict() if key not in missing}
        result = module.load_state_dict(tensors, strict=False, assign=True)
        require(set(result.missing_keys) == missing and not result.unexpected_keys, 'incomplete real layer')
        return module.eval()

    def receipt(self):
        return {'unique_ranges': len(self.reads), 'unique_bytes': sum(x[3] for x in self.reads.values()),
                'ranges_sha256': sha(json.dumps(self.reads, sort_keys=True).encode())}


class ExpertRows:
    def __init__(self, slices, name):
        self.slices, self.name = slices, name

    def __getitem__(self, expert):
        return self.slices.read(self.name, int(expert))


def rotate(x, cos, sin):
    width = cos.size(-1)
    a, b = x[..., :width].chunk(2, -1)
    return torch.cat((x[..., :width]*cos + torch.cat((-b, a), -1)*sin, x[..., width:]), -1)


def normalized(x, layer):
    f = x.float()
    return (f * torch.rsqrt(f.square().mean(-1, True) + 1e-6) * (1+layer.weight.float())).to(x.dtype)


def qsa(ref, text, attention, x, positions, out):
    """Nine real-width rows, multi-axis coordinates, two complete groups and a partial tail."""
    kv = cache(ref, text)
    cos, sin = ref.Qwen4MoeTextRotaryEmbedding(text)(x, positions)
    counts = ref.create_compression_mask(text, x, None)
    indices = []
    with attention.indexer.register_forward_hook(lambda m, a, y: indices.append(y)):
        result, weights = attention(x, (cos, sin), counts, cache=kv)
    index = attention.indexer
    qk = x @ index.index_qk_proj.weight.T
    raw = qk[..., -128:]
    pooled = raw[:, :8].view(1, 2, 4, 128).float().mean(2).to(x.dtype)
    pool = rotate(normalized(pooled, index.k_layernorm), cos[:, :8:4], sin[:, :8:4])
    layer = kv.layers[3]
    controls.exact(layer.compressed_states['indexer'][:, :2], pool, 'raw K mean then first-member RoPE')
    tail = torch.cat((raw, cos, sin), -1)[:, -1:]
    controls.exact(layer.compression_tails['indexer'][:, :1], tail, 'raw open tail and M-RoPE')
    iq = normalized(qk[..., :-128].unflatten(-1, (4, 128)), index.q_layernorm)
    iq = rotate(iq, cos.unsqueeze(2), sin.unsqueeze(2))
    scores = (iq.float() @ pool.float().transpose(-2, -1)).relu().sum(-2) / math.sqrt(128)
    controls.exact(indices[0].long(), controls.physical(scores, counts, 2048).long(), 'indexer QK scores')
    # Below budget attention must be dense causal. Reconstruct from per-head
    # query/gate splits, not from attention outputs or returned probabilities.
    q, gate = (x @ attention.q_proj.weight.T).view(1, 9, 16, 512).chunk(2, -1)
    q = rotate(normalized(q, attention.q_norm), cos.unsqueeze(2), sin.unsqueeze(2))
    k = (x @ attention.k_proj.weight.T).view(1, 9, 2, 256)
    k = rotate(normalized(k, attention.k_norm), cos.unsqueeze(2), sin.unsqueeze(2))
    v = (x @ attention.v_proj.weight.T).view(1, 9, 2, 256)
    heads = torch.arange(16) // 8
    dot = q.transpose(1, 2) @ k[:, :, heads].permute(0, 2, 3, 1) / 16
    causal = torch.ones(9, 9, dtype=torch.bool).triu(1)
    probs = dot.float().masked_fill(causal, -torch.inf).softmax(-1).to(x.dtype)
    controls.exact(weights, probs, 'causal GQA probabilities')
    value = (probs @ v[:, :, heads].transpose(1, 2)).transpose(1, 2)
    projected = (value * gate.sigmoid()).flatten(-2) @ attention.o_proj.weight.T
    controls.exact(result, projected, 'per-head gated projection')
    out.update({'qsa.x': x, 'qsa.positions': positions, 'qsa.cos': cos, 'qsa.sin': sin, 'qsa.raw': raw,
                'qsa.pools': pool, 'qsa.tail': layer.compression_tails['indexer'], 'qsa.q': q,
                'qsa.k': k, 'qsa.v': v, 'qsa.gate': gate, 'qsa.index_q': iq, 'qsa.scores': scores,
                'qsa.indices': indices[0], 'qsa.weights': weights, 'qsa.output': result})


def capture(ref, raw, source, recipe, out):
    text = config(raw, tiny=False).text_config
    ids = torch.tensor([recipe['ids']])
    embeds = torch.stack([source.read('model.language_model.embed_tokens.weight', i) for i in recipe['ids']])[None]
    # These are isolated probes, not a 40-layer trajectory. Use distinguishable
    # source embedding streams at a single teacher-forced row for each MoE.
    hidden = embeds[:, [0, 1, 7, 9]].reshape(1, 1, 8192)
    pos = torch.tensor([[[7]], [[11]], [[13]]])
    rope = ref.Qwen4MoeTextRotaryEmbedding(text)
    out['positions'] = pos
    for i in (1, 3):
        with torch.device('meta'):
            layer = ref.Qwen4MoeTextDecoderLayer(text, i)
        source.attach(layer, f'model.language_model.layers.{i}.')
        state = cache(ref, text)
        if i == 1:
            ple = layer.ple.ple_embedding
            require(ple.ple_layer_index == 0 and ple.layer_idx == 1, 'incorrect PLE ordinal')
            rows = controls.hash_rows(ids, ple)
            selected = []
            with ple.ngram_embedding.register_forward_pre_hook(lambda m, a: selected.append(a[0])):
                out['ple.values'] = ple(ids, None)
            controls.exact(selected[0], rows, 'real PLE rows')
            out.update({'ple.ids': ids, 'ple.rows': rows, 'ple.offsets': ple.ngram_heads_offsets,
                        'ple.sizes': ple.ngram_heads_vocab_sizes, 'ple.multipliers': ple.layer_multipliers})
        else:
            positions = torch.arange(9)[None, None].repeat(3, 1, 1)
            positions[1, 0] = torch.tensor([3, 3, 4, 4, 2, 1, 8, 9, 1])
            positions[2, 0] = positions[1, 0].flip(0)
            qsa(ref, text, layer.self_attn, embeds[:, :9], positions, out)
        with ExitStack() as stack:
            graph.observe(stack, layer, out, f'{i}.')
            layer(hidden, rope(hidden, pos), attention_mask=torch.tensor([[0, 1]]), cache=state,
                  ple_input_ids=ids[:, 9:10])
        graph.snapshot(state, out, 'cache.')
        del layer, state
    with torch.device('meta'):
        mtp = graph.MTP(ref, text)
        mixer = ref.Qwen4MoeTextGatedResidual(text, use_combine=False)
    source.attach(mtp, 'mtp.')
    source.attach(mixer, 'model.language_model.hyper_connection_mixer.')
    state = cache(ref, mtp.args)
    out['mtp.capture'] = out['3.post']
    out['target.collapse'] = mixer(out['mtp.capture'])
    out['mtp.token'] = embeds[:, -1:]
    with ExitStack() as stack:
        graph.observe(stack, mtp.layers[0], out, 'mtp.')
        out['mtp.collapse'], _, out['mtp.fused'] = mtp(ref, out['mtp.token'], out['mtp.capture'],
                                                      rope(hidden, pos+1), state)
    graph.snapshot(state, out, 'cache.mtp.')
    out['head.ids'] = ids.unique()
    head = torch.stack([source.read('lm_head.weight', i) for i in out['head.ids'].tolist()])
    for name in ('target', 'mtp'):
        out[name+'.selected_logits'] = out[name+'.collapse'] @ head.T

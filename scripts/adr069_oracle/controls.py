"""Independent scalar decisions and analytic counterexamples, not a second HF invocation."""
from functools import partial
import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .reference import require


def exact(actual, expected, site):
    require(actual.dtype == expected.dtype and torch.equal(actual, expected), f'exact mismatch: {site}')


def ranked(scores, k):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def router(logits, weights, indices):
    probs = logits.float().softmax(-1)
    expected = torch.tensor([ranked(row, indices.size(-1)) for row in probs.tolist()])
    exact(indices, expected, 'MoE lower-index order')
    values = probs.gather(-1, expected)
    exact(weights, (values / values.sum(-1, keepdim=True)).to(weights.dtype), 'MoE mass')


def hash_rows(ids, embedding, seq_idx=None):
    """Original IDs, one position at a time. EOS closes history *after* hashing itself."""
    multipliers = embedding.layer_multipliers.tolist()
    sizes = embedding.ngram_heads_vocab_sizes.tolist()
    offsets = embedding.ngram_heads_offsets.tolist()
    rows = []
    for b, tokens in enumerate(ids.tolist()):
        history, result = [], []
        for t, token in enumerate(tokens):
            if seq_idx is not None and t and seq_idx[b, t] != seq_idx[b, t - 1]:
                history.clear()
            prev, older = ([embedding.eos_token_id] * 2 + history)[-2:][::-1]
            two = token * multipliers[0] ^ prev * multipliers[1]
            three = two ^ older * multipliers[2]
            result.append([base + (two if i < len(sizes) // 2 else three) % size
                           for i, (size, base) in enumerate(zip(sizes, offsets))])
            if token == embedding.eos_token_id:
                history.clear()
            else:
                history.append(token)
        rows.append(result)
    return torch.tensor(rows)


def physical(scores, counts, budget):
    """Walk physical columns rather than using searchsorted on expanded ranks."""
    answer = torch.full((*scores.shape[:2], budget + 3), -1, dtype=torch.int32)
    for b, boundaries in enumerate(counts.tolist()):
        columns, group0 = [], 0
        for col, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
            if left == right:
                continue
            if right - left > 1:
                group0, columns = (right - 1) // 4, []
            columns.append(col)
            q = col + scores.size(1) - len(boundaries) + 1
            if q < 0:
                continue
            n = len(columns) // 4
            selected = ranked(scores[b, q, group0:group0+n].tolist(), budget // 4)
            for i, group in enumerate(selected):
                answer[b, q, i*4:i*4+4] = torch.tensor(columns[group*4:group*4+4])
            tail = columns[n*4:]
            if tail:
                answer[b, q, budget:budget+len(tail)] = torch.tensor(tail)
    return answer


class CanonicalTorch:
    """Local binding in the verified module only. T's sole torch.topk call is the router."""
    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def topk(scores, k, dim):
        values, indices = scores.sort(dim=dim, descending=True, stable=True)
        return values[..., :k], indices[..., :k]


def canonicalize(ref):
    ref.torch = CanonicalTorch()
    ref.select_topk_indices = partial(ref.select_topk_indices, deterministic=True)
    select = ref.select_compression_indices

    def checked(scores, attention_mask, budget, group_size, **kwargs):
        indices = select(scores, attention_mask, budget, group_size, **kwargs)
        expected = physical(scores, attention_mask, budget)
        exact(indices, expected.to(indices.dtype), 'QSA physical columns')
        if hasattr(ref, 'selection_inputs'):
            ref.selection_inputs.append((scores, attention_mask))
        return indices

    ref.select_compression_indices = checked


def gdn(ref, out):
    # Small Q/K catches mean-based epsilon; nonzero asymmetric initial state
    # catches transposed state, read-before-write and sign errors.
    for h, d, length in ((16, 128, 2), (2, 8, 65)):
        q, k = torch.randn(2, 1, length, h, d) * 1e-4
        v = torch.randn(1, length, 2*h, d)
        g = -torch.rand(1, length, 2*h)
        beta = torch.rand_like(g)
        initial = torch.randn(1, 2*h, d, d) * 0.01
        key = f'gdn.{h}x{d}.'
        out.update({key + n: x for n, x in zip(('q', 'k', 'v', 'log_decay', 'beta', 'initial'),
                                                 (q, k, v, g, beta, initial))})
        args = dict(initial_state=initial, output_final_state=True, use_qk_l2norm_in_kernel=True)
        serial, end = ref.torch_recurrent_gated_delta_rule(q, k, v, g, beta, **args)
        chunk, state = ref.torch_chunk_gated_delta_rule(q, k, v, g, beta, **args)
        expected, carry = [], initial.double()
        heads = torch.arange(2*h) // 2
        for t in range(length):
            qt, kt = (x[:, t, heads].double() for x in (q, k))
            qt /= ((qt.square().sum(-1, keepdim=True) + 1e-6) * d).sqrt()
            kt /= (kt.square().sum(-1, keepdim=True) + 1e-6).sqrt()
            carry *= g[:, t, :, None, None].double().exp()
            prediction = (kt.unsqueeze(-2) @ carry).squeeze(-2)
            change = (v[:, t].double() - prediction) * beta[:, t, :, None]
            carry += kt.unsqueeze(-1) @ change.unsqueeze(-2)
            expected.append((qt.unsqueeze(-2) @ carry).squeeze(-2))
        for name, actual, target in (('serial', serial, torch.stack(expected, dim=1)), ('state', end, carry),
                                     ('chunk', chunk, serial), ('chunk_state', state, end)):
            torch.testing.assert_close(actual, target.float(), rtol=1e-4, atol=2e-6)
            out[key + name] = actual
        require(end.dtype == state.dtype == torch.float32, 'GDN state must be F32')
        if length == 65:
            for split in (63, 64):
                inputs = q, k, v, g, beta
                _, prefix = ref.torch_chunk_gated_delta_rule(*(x[:, :split] for x in inputs), **args)
                suffix, final = ref.torch_recurrent_gated_delta_rule(
                    *(x[:, split:] for x in inputs), **dict(args, initial_state=prefix))
                torch.testing.assert_close(suffix, serial[:, split:], atol=2e-6, rtol=1e-4)
                torch.testing.assert_close(final, end, atol=2e-6, rtol=1e-4)
                out[key + f'prefix{split}'] = prefix
    norm = ref.Qwen4MoeTextRMSNormGated(128, activation='sigmoid').bfloat16()
    norm.weight.copy_(torch.linspace(0.5, 1.5, 128))
    x = torch.randn(3, 128).bfloat16()
    x[0].zero_()
    z = torch.linspace(-4, 4, x.numel()).view_as(x).bfloat16()
    normalized = (x.float() * torch.rsqrt(x.float().square().mean(-1, True) + 1e-6)).bfloat16()
    gated = norm(x, z)
    exact(gated, ((normalized * norm.weight) * z.float().sigmoid()).bfloat16(), 'BF16 norm then sigmoid')
    out.update({'gate.x': x, 'gate.z': z, 'gate.weight': norm.weight, 'gate.out': gated})


def boundaries(ref, out):
    scores = torch.ones(1, 5, 513)
    scores[:, -2:, -1] = 0  # block 513 just completed at c=2052, loses
    scores[:, -1, -1] = torch.nextafter(torch.tensor(1.), torch.tensor(2.))
    cases = {'over': (scores, torch.arange(2054)[None], 2048),
             'padded': (torch.ones(2, 7, 2), torch.tensor([[0, 0, 0, 1, 2, 3, 4, 5], [0]*8]), 4),
             'packed': (torch.zeros(1, 7, 2), torch.tensor([[0, 1, 2, 3, 5, 6, 7, 8]]), 4),
             'empty': (torch.empty(1, 1, 0), torch.tensor([[0, 0]]), 4)}
    for name, (raw, counts, budget) in cases.items():
        indices = ref.select_compression_indices(raw, counts, budget, 4)
        mask = ref.build_selection_mask(indices, counts.size(1)-1)
        for b, batch in enumerate(indices.tolist()):
            for i, row in enumerate(batch):
                require(mask[b, i].nonzero().flatten().tolist() == sorted(x for x in row if x >= 0),
                        'QSA mask leaked a column')
        out.update({f'qsa.{name}.{k}': v for k, v in
                    zip(('scores', 'counts', 'indices', 'mask'), (raw, counts, indices, mask))})
    cfg = SimpleNamespace(hidden_size=256, num_experts=256, num_experts_per_tok=8, norm_topk_prob=True)
    gate = ref.Qwen4MoeTextTopKRouter(cfg)
    gate.weight.copy_(torch.eye(256))
    x = torch.zeros(3, 256)
    x[1:, :7] = 2
    x[2, -1] = 1e-5
    logits, weights, indices = gate(x)
    router(logits, weights, indices)
    complete = torch.arange(2049, 2054) // 4
    eligible = scores.masked_fill(torch.arange(513) >= complete[:, None], -torch.inf)
    out.update({'moe.logits': logits, 'moe.weights': weights, 'moe.canonical': indices,
                'moe.source_unspecified_ties': torch.topk(logits.softmax(-1), 8).indices,
                'qsa.source_unspecified_ties': eligible.topk(512).indices})
    gdn(ref, out)


def verify_ple(ple, x, values, output, conv):
    """F32 hand expansion: per-stream key/query and a causal 0,3,6,9 FIR, no Conv1d."""
    def grouped(z, norm):
        rows = z.unflatten(-1, (4, -1))
        return rows / (rows.square().mean(-1, True) + 1e-6).sqrt() * (1 + norm.weight.view(4, -1))
    key = grouped(values @ ple.key_proj.weight.T, ple.norm_key)
    query = grouped(x, ple.norm_query)
    dot = (key * query).sum(-1) / math.sqrt(ple.hidden_size)
    gate = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
    gated = (gate[..., None] * (values @ ple.value_proj.weight.T).unsqueeze(-2)).flatten(-2)
    normalized = grouped(gated, ple.norm_conv).flatten(-2)
    tail = F.pad(normalized, (0, 0, 9, 0))
    taps = sum(tail[:, 3*i:3*i+x.size(1)] * ple.conv1d.weight[:, 0, i] for i in range(4))
    torch.testing.assert_close(output, gated + taps * taps.sigmoid(), atol=2e-6, rtol=1e-4)
    torch.testing.assert_close(conv, normalized[:, -9:].transpose(1, 2), atol=2e-5, rtol=1e-4)

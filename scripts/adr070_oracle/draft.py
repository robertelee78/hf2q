"""V DSpark control. Committed context precedes, and never includes, the anchor block."""
import torch

from .common import Weights, bf, cap, record
from .target import embed


def rope(x, offset):
    half = x.shape[-1] // 2
    angle = torch.arange(offset, offset + len(x))[:, None, None] * (1e6 ** (-torch.arange(half).float() / half))
    c, s = angle.cos(), angle.sin()
    a, b = x.chunk(2, -1)
    return bf(torch.cat((a * c - b * s, b * c + a * s), -1))


def context_kv(w, context, local, kv, d):
    start = max(0, len(context) - 1024) if local else 0
    ctx = context[start:]
    key = w.linear('k_ctx', ctx, kv * d).view(len(ctx), kv, d)
    key = rope(w.norm('k_norm_ctx', key), start)
    value = w.linear('v_ctx', ctx, kv * d).view(len(ctx), kv, d)
    return key, value


def block(w, x, context, local, tape, path):
    h, kv, d = (24, 8, 128) if x.shape[-1] == 2304 else (4, 2, 8)
    ck, cv = context_kv(w, context, local, kv, d)
    q, k, v = (w.linear(key, x, n * d).view(8, n, d) for key, n in zip('qkv', (h, kv, kv)))
    q = rope(w.norm('q_norm', q), len(context))
    k = rope(w.norm('k_norm', k), len(context))
    keys, values = [torch.cat(pair).transpose(0, 1).repeat_interleave(h // kv, 0)
                    for pair in ((ck, k), (cv, v))]
    logits = (q.transpose(0, 1) @ keys.transpose(1, 2)) * d ** -.5
    attn = bf(torch.softmax(logits, -1) @ values).transpose(0, 1).reshape(8, h * d)
    record(tape, path, context=context, committed_k=ck, committed_v=cv, query=q, block_k=k, attention=attn)
    return w.linear('out', attn, x.shape[-1])


def fold(head, projection, bias):
    # Real vocabulary consumers can call this on tiles. The F32 cast before BF16 matters.
    rows = head.double()
    return bf((rows @ projection.double()).float()), bf((rows @ bias.double()).float())


def recurrence(raw, previous):
    gate, candidate, output = bf(raw).chunk(3, -1)
    gate, candidate = bf(gate.sigmoid()), bf(candidate.tanh())
    state = bf(bf(gate * previous) + bf(bf(1 - gate) * candidate))
    return state, bf(output.tanh())


def markov(x, fused, head, anchor, valid, tape, path, rank=256):
    width, vocab = x.shape[-1], len(head)
    w = Weights('markov')
    projection = w('rnn', 3 * rank, 2 * (rank + width))
    context = torch.cat((x, fused.expand_as(x)), -1) @ projection[:, 2 * rank:].T + w('rnn_bias', 3 * rank)
    folded, bias = fold(head, w('hidden_out', width, rank), w('hidden_bias', width))
    base = bf(x @ head.T)
    record(tape, path, folded=folded, bias=bias, base=base, context=context)
    state, previous, proposals = torch.zeros(rank), anchor, []
    lookup = w('lookup', vocab, rank, scale=1)
    for i, fixed in enumerate(context):
        raw = torch.cat((state, lookup[previous])) @ projection[:, :2 * rank].T + fixed
        state, latent = recurrence(raw, state)
        correction = bf(folded @ latent + bias)
        logits = bf(cap(bf(base[i] + correction)))[:valid]
        previous = int(logits.argmax())
        proposals.append(previous)
        record(tape, f'{path}/step{i}', raw=raw, state=state, latent=latent, correction=correction,
               logits=logits, proposal=previous)
    return proposals


def decoder(x, context, index, tape, path):
    width = x.shape[-1]
    layer = Weights(f'draft{index}')
    residual = bf(x)
    attn = block(layer, layer.norm('input', x), context, index != 1, tape, path)
    summed = attn + residual
    normalized = layer.norm('post', summed)
    gate, up = [layer.linear(name, normalized, 4 * width) for name in ('gate', 'up')]
    output = layer.linear('down', bf(torch.nn.functional.silu(gate) * up), width) + bf(summed)
    record(tape, path, residual=residual, pre_norm=summed, mlp_input=normalized, output=output)
    return output


def draft(shared, taps, anchor, tape, path):
    width = taps.shape[-1]
    w = Weights('draft')
    alpha = bf(w('fuse', 4, 4, scale=1).softmax(-1))

    def mix(index, features):
        result = torch.zeros_like(features[:, 0])
        for column in range(4):
            result += features[:, column] * alpha[index, column]
        return w.norm(f'dflare{index}', result)

    x = torch.cat((embed(shared, anchor, width)[None], w('mask', width, scale=1).expand(7, -1)))
    record(tape, path, block=x, alpha=alpha)
    for i in range(3):
        x = decoder(x, mix(i, taps), i, tape, f'{path}/layer{i}')
    hidden = w.norm('terminal', x)[1:]
    fused = mix(3, taps[-1:])
    record(tape, path, hidden=hidden, markov_feature=fused)
    return markov(hidden, fused, shared('head', 64, width), anchor, 59, tape, path + '/markov')


def examples(shared, taps, tape):
    for name, features in [('short', taps), ('long', taps.repeat(206, 1, 1)[:1027])]:
        proposals = draft(shared, features, 4, tape, 'draft-' + name)
        record(tape, 'draft-' + name, proposals=proposals)


def real_markov(tape):
    inputs = Weights('realMarkov')
    x = decoder(inputs('block', 8, 2304, scale=1), inputs('context', 4, 2304, scale=1),
                1, tape, 'realDraft/layer1')
    markov(inputs.norm('terminal', x)[1:], inputs('fused', 1, 2304, scale=1),
           inputs('head_tile', 64, 2304), 4, 59, tape, 'realMarkov')

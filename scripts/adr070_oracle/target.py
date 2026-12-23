"""Serial eager target diagnostic. Visit, physical weight and cache axes never coincide by assumption."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np
import torch

from .common import Weights, bf, cap, record, rms, seeded
from .quant import activation, decode


@dataclass(frozen=True)
class Shape:
    width: int = 32
    heads: int = 4
    kv: int = 2
    dim: int = 8
    relative: int = 4
    rank: int = 4
    intermediate: int = 32
    experts: int = 12


H = Shape(2304, 24, 8, 128, 16, 64, 1152, 128)
TAPS = (5, 23, 41, 48)
# (physical, core pass or zero outside core, cache)
PLAN = ([(p, 0, p) for p in range(6)] +
        [(p, cycle, p if cycle == 1 else p + 18 + 12 * (cycle - 2))
         for cycle in (1, 2, 3) for p in range(6, 18)] + [(p, 0, p) for p in range(18, 24)])


class Cache:
    def __init__(self, global_layer):
        self.global_layer = global_layer
        self.kv = deque(maxlen=None if global_layer else 1024)
        self.history = [deque(maxlen=4) for _ in range(4)]
        self.cursor = 0

    def append(self, k, v):
        self.kv.append((k, v))
        self.cursor += 1
        return (torch.stack(plane) for plane in zip(*self.kv))


def depth(query, bank):
    values = rms(torch.stack(bank))
    weights = torch.softmax((query @ values.T) * values.shape[-1] ** -.5, -1)
    return weights @ values


def message_gate(w, key, state, msg, rank):
    # H's BF16 down/gain/forget weights are promoted, not the inputs demoted
    # (T's _keep_in_fp32_modules and _keep_in_fp32_modules_strict).
    inputs = torch.cat((rms(state), rms(msg)))
    mid = w.linear(key + '.down', inputs, rank, rounded=False)
    forget, gain = (torch.tanh(w.linear(key + '.' + proj, mid, state.numel(), rounded=False))
                    for proj in ('forget', 'gain'))
    return (1 - forget) * state + gain * msg


def convolve(history, x, taps, dynamic=None):
    history.append(x)
    count = len(history)
    window = torch.stack(tuple(history))
    if dynamic is None:
        # Stored Conv1d correlation order: current sample at the right.
        weighted = window * taps[-count:]
        divisor = math.sqrt(5)
    else:
        # Dynamic layer counts lags from zero; head coefficient shared by all channels.
        heads = dynamic.shape[0]
        kernel = taps[:count].view(count, heads, -1) + dynamic[:, :count].T.unsqueeze(-1)
        weighted = window.flip(0) * kernel.reshape(count, -1)
        divisor = 3
    return bf((weighted.sum(0) + x) / divisor)


def clip(x, threshold):
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return bf(x * (threshold / (norm + 1e-6)).clamp(max=1))


def tau(position):
    return 1 + .1 * torch.log(torch.tensor(max(1., (position + 1) / 8192)))


def relative_bias(profiles, length):
    # Keys are oldest first. A global key can remain visible beyond bias reach.
    back = torch.arange(length - 1, -1, -1)
    return torch.where(back < profiles.shape[-1], profiles[:, back.clamp_max(profiles.shape[-1] - 1)], 0.)


def attention(w, shape, inputs, cache, tape, path):
    query, key, value = inputs
    h, d, kv, r = shape.heads, shape.dim, shape.kv, shape.relative
    q = clip(w.linear('q', query, h * d).view(h, d) * w('qs', h, d, base=1), math.sqrt(512))
    rel = clip(w.linear('rel', query, h * r).view(h, r) * w('rs', h, r, base=1), 8)
    if cache.global_layer:
        factor = tau(cache.cursor)
        q, rel = bf(q * factor), bf(rel * factor)
    states = []
    for index, (key_name, x) in enumerate((('k', key), ('v', value))):
        raw = w.linear(key_name, x, kv * d)
        dynamic = None
        if cache.global_layer:
            dynamic = w.linear(key_name + '.dynamic', x, kv * 4).view(kv, 4)
        conv = convolve(cache.history[index], raw, w(key_name + '.taps', 4, kv * d, scale=.3), dynamic)
        states.append(conv.view(kv, d))
    k, v = clip(states[0], math.sqrt(512)), bf(rms(states[1]))
    keys, values = cache.append(k, v)
    profiles = bf(rel @ w('profiles', r, 1024, scale=.25))
    bias = relative_bias(profiles, len(keys))
    sink = w.linear('sink', query, h)
    keys, values = (x.transpose(0, 1).repeat_interleave(h // kv, dim=0) for x in (keys, values))
    dot = bf(torch.bmm(keys, q.unsqueeze(-1)).squeeze(-1))
    logits = bf(bf(dot * d ** -.5) + bias)
    weights = bf(torch.softmax(torch.cat((logits, sink[:, None]), dim=-1), -1)[:, :-1])
    result = bf(torch.bmm(weights[:, None], values).flatten())
    gated = bf(result * torch.sigmoid(w.linear('out_gate', query, h * d)))
    record(tape, path, query=q, key=k, value=v, rel=rel, bias=bias, sink=sink, probability=weights, gated=gated)
    return w.linear('o', gated, shape.width)


def route(logits, bias):
    scores = logits.sigmoid()
    ids = torch.argsort(scores + bias, descending=True, stable=True)[:8]
    selected = scores[ids]
    return ids, (selected / (selected.sum() + 1e-20)) * 8


def swiglu(w13):
    gate, up = w13[..., ::2], w13[..., 1::2]
    return bf(cap(gate, 4) * torch.sigmoid(gate) * cap(up, 25))


def expert_weight(name, rows, cols, nv):
    # Generate only hit experts, with no pre-quantized model or persistent decoded copy.
    rng = seeded(name)
    if nv:
        pairs = rng.integers(256, size=(rows, cols // 2), dtype=np.uint8)
        scale = rng.integers(42, 58, size=(rows, cols // 16), dtype=np.uint8)
        return torch.from_numpy(decode(pairs, scale, amax=5., denominator=512. if cols > 32 else 64.))
    codes = rng.integers(30, 62, size=(rows, cols), dtype=np.uint8)
    codes |= rng.integers(2, size=codes.shape, dtype=np.uint8) << 7
    exponent = 122 if cols > 32 else 125
    scale = rng.integers(exponent, exponent + 3, size=(rows, cols // 32), dtype=np.uint8)
    return torch.from_numpy(decode(codes, scale))


def moe(w, shape, x, nv, tape, path):
    logits = w.linear('router', x, shape.experts, rounded=False)
    ids, weights = route(logits, w('bias', shape.experts, scale=.1, f32=True))
    record(tape, path, router=logits, ids=ids, weights=weights)
    first = activation(x.numpy(), nv)
    record(tape, path + '/w13', **first)
    # T visits hit experts in increasing id order, irrespective of score order.
    order = torch.argsort(ids)
    names = [w.prefix + f'/expert{e}' for e in ids[order].tolist()]
    width, inter = shape.width, shape.intermediate
    inputs = torch.from_numpy(first['values'])
    up = bf(torch.stack([expert_weight(name + '.13', 2 * inter, width, nv) @ inputs for name in names]))
    intermediate = swiglu(up)
    second = activation(intermediate.numpy(), nv)
    record(tape, path + '/w2', w13=up, intermediate=intermediate, **second)
    down = torch.stack([bf(expert_weight(name + '.2', width, inter, nv) @ torch.from_numpy(row))
                        for name, row in zip(names, second['values'], strict=True)])
    result = torch.zeros(width)
    for row, weight in zip(down, weights[order], strict=True):
        result += row * weight
    record(tape, path, down=down, accumulated=result)
    return bf(result)


def layer(w, shape, physical, live, blocks, bank, cache, tape, path):
    width = shape.width
    count = 3 if cache.global_layer else 1
    attn = (depth(w('attn_query', count, width, f32=True, scale=1), [*blocks, live])
            if physical else live[None])
    record(tape, path, live=live, depth=attn, blocks=len(blocks))
    if bank is not None:
        messages = depth(w('message_query', 4, width, f32=True, scale=1), bank)
        record(tape, path, bank=torch.stack(bank), messages=messages)

    def normalized(x, index, norm):
        if bank is not None:
            x = message_gate(w, f'gate{index}', x, messages[index], shape.rank)
        return w.norm(norm, x)

    inputs = [normalized(attn[i % count], i, f'norm{i % count}') for i in range(3)]
    raw = attention(w, shape, inputs, cache, tape, path + '/attention')
    writer = convolve(cache.history[2], raw, w('attn_conv', 4, width, scale=.3))
    if physical % 6 == 0:
        blocks = [*blocks, live]
        residual = writer
    else:
        residual = live + writer
    mixed = depth(w('mlp_query', width, f32=True, scale=1), [*blocks, residual])
    x = normalized(mixed, 3, 'post_norm')
    out = moe(w, shape, x, physical < 20, tape, path + '/moe')
    ffn = convolve(cache.history[3], out, w('mlp_conv', 4, width, scale=.3))
    result = bf(residual + ffn)
    record(tape, path, attention_inputs=torch.stack(inputs), writer=writer, residual=residual,
           mlp_input=x, ffn=ffn, output=result, cursor=cache.cursor, offset=cache.cursor - len(cache.kv))
    for i, history in enumerate(cache.history):
        record(tape, path + '/history', **{str(i): torch.stack(tuple(history))})
    return result, blocks


def embed(w, token, width):
    return w.norm('embed_norm', w('embed', 64, width, scale=1)[token])


def head(x, weights, valid):
    return cap(x @ weights.T)[..., :valid]


def target(tape, tokens=(1, 7, 2, 11, 3)):
    shape = Shape()
    width = shape.width
    shared = Weights('target')
    weights = [Weights(f'physical{p}') for p in range(24)]
    caches = [Cache((slot + 1) % 6 == 0) for slot in range(48)]
    captures = []
    for position, token in enumerate(tokens):
        live, blocks, bank = embed(shared, token, width), [], None
        taps = []
        for logical, (physical, cycle, slot) in enumerate(PLAN):
            if physical == 6:
                if cycle == 1:
                    restart, saved = live, blocks
                else:
                    bank = [*blocks[len(saved) + 1:], live]
                    live, blocks = restart, saved
            if logical in TAPS:
                taps.append(live)
            cache = caches[slot]
            path = f'target{position}/visit{logical:02}.p{physical}.pass{cycle}.slot{slot}'
            if cache.cursor != position:
                raise ValueError(path + ': cache cursor mismatch')
            live, blocks = layer(weights[physical], shape, physical, live, blocks,
                                 bank if cycle > 1 else None, cache, tape, path)
        final = depth(shared('final_query', width, f32=True, scale=1), [*blocks, live])
        terminal = shared.norm('final_norm', final)
        taps.append(terminal)
        captures.append(torch.stack(taps))
        logits = head(terminal, shared('head', 64, width), 59)
        record(tape, f'target{position}', captures=captures[-1], logits=logits, greedy=logits.argmax())
    return shared, torch.stack(captures)


def real_layers(tape):
    # One interior global pass with messages and one local MXFP8 layer. Synthetic
    # preceding tokens are state inputs, not a claim of running the entire prefix.
    for p in (11, 20):
        w = Weights(f'physical{p}')
        cache = Cache(p == 11)
        prefix = Weights(f'prefix{p}')
        blocks = list(prefix('blocks', 2 if p == 11 else 4, H.width, scale=1))
        bank = list(prefix('bank', 2, H.width, scale=1)) if p == 11 else None
        cache.kv.extend(prefix('kv', 3, 2, H.kv, H.dim, scale=1))
        cache.cursor = len(cache.kv)
        for i, history in enumerate(cache.history):
            history.extend(prefix(f'history{i}', 3, H.kv * H.dim if i < 2 else H.width, scale=1))
        record(tape, f'real{p}', visit_pass_slot=[23, 2, 29] if p == 11 else [44, 0, 20])
        layer(w, H, p, prefix('live', H.width, scale=1), blocks, bank, cache, tape, f'real{p}')

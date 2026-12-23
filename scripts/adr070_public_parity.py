#!/usr/bin/env python3
"""Bounded, device-free ADR070 public-GGUF decode and real-capture replay.

Authority: docs/research/adr070-inkling2-source-audit.md (H/T/P pins),
adr070_oracle/target.py (T eager graph), and frozen fixtures/adr070-gates.json.
Public weights are decoded here, never substituted with H checkpoint values.
No peer executable, Rust implementation, generated checkpoint or synthetic input
is imported. Native reader comparison is a separate consumer of emitted row requests.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import struct

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np
import torch

from adr070_oracle.common import bf, cap, rms
from adr070_oracle.target import PLAN, depth, message_gate, relative_bias, route, tau

ROOT = Path(__file__).resolve().parent
MODE = 'inkling-public-decoded-t-eager-float-experts-v1'
WIDTH, INTER, HEADS, KV, DIM, REL = 2304, 1152, 24, 8, 128, 16
MAG = (0., .5, 1., 1.5, 2., 3., 4., 6.)
# Wire ID -> values/block, bytes/block. Only actual admitted public input types.
FORMATS = {0: (1, 4), 1: (1, 2), 8: (32, 34), 30: (1, 2), 40: (64, 36)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def exact(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
            and np.array_equal(left.view(np.uint8), right.view(np.uint8)))


def e4m3(code):
    """Scalar IEEE-style E4M3FN, including signed zero; no native lookup table."""
    sign = -1. if code & 128 else 1.
    exp, frac = (code >> 3) & 15, code & 7
    require(not (exp == 15 and frac == 7), 'E4M3FN NaN scale')
    return np.float32(sign * (math.ldexp(frac, -9) if exp == 0
                              else math.ldexp(1. + frac / 8., exp - 7)))


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    wire: int
    offset: int

    @property
    def width(self):
        return self.shape[-1]

    @property
    def rows(self):
        return math.prod(self.shape[:-1])

    @property
    def row_bytes(self):
        require(self.wire in FORMATS, f'{self.name}: unsupported public wire {self.wire}')
        block, size = FORMATS[self.wire]
        require(self.width % block == 0, f'{self.name}: incomplete block')
        return self.width // block * size


class PublicFile:
    """Header inventory and pread only. No mmap/whole model expansion or rehash."""
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.stream = self.path.open('rb')
        self.fd = self.stream.fileno()
        self.size = self.path.stat().st_size
        require(self.stream.read(4) == b'GGUF', 'not a GGUF')
        version, count, metadata_count = self.unpack('IQQ')
        require(version in (2, 3), f'unsupported GGUF version {version}')
        self.metadata = {}
        for _ in range(metadata_count):
            name = self.string()
            kind, = self.unpack('I')
            self.metadata[name] = self.value(kind)
        require(self.metadata.get('general.architecture') == 'inkling2_loop', 'wrong architecture')
        tensors = []
        for _ in range(count):
            name = self.string()
            ndim, = self.unpack('I')
            require(1 <= ndim <= 4, f'{name}: bad rank')
            dims = self.unpack('Q' * ndim)
            wire, offset = self.unpack('IQ')
            tensors.append(Tensor(name, tuple(reversed(dims)), wire, offset))
        header_end = self.stream.tell()
        alignment = self.metadata.get('general.alignment', 32)
        require(isinstance(alignment, int) and alignment > 0, 'bad alignment')
        self.data_start = (header_end + alignment - 1) // alignment * alignment
        self.header_sha256 = hashlib.sha256(os.pread(self.fd, self.data_start, 0)).hexdigest()
        self.tensors = {t.name: t for t in tensors}
        self.outer_cache = {}
        require(len(self.tensors) == count, 'duplicate tensor name')
        # Inventory validates only understood types. Payload is read on demand.
        for tensor in tensors:
            if tensor.wire in FORMATS:
                require(self.data_start + tensor.offset + tensor.rows * tensor.row_bytes <= self.size,
                        tensor.name + ': truncated payload')
        self.valid = self.metadata['inkling2_loop.vocab_size_unpadded']
        require(self.valid == 200058, 'unexpected valid vocabulary')

    def close(self):
        self.stream.close()

    def unpack(self, fmt):
        size = struct.calcsize('<' + fmt)
        raw = self.stream.read(size)
        require(len(raw) == size, 'truncated GGUF header')
        return struct.unpack('<' + fmt, raw)

    def string(self):
        length, = self.unpack('Q')
        require(length <= self.size - self.stream.tell(), 'invalid GGUF string extent')
        return self.stream.read(length).decode('utf-8')

    def value(self, kind):
        formats = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f',
                   7: '?', 10: 'Q', 11: 'q', 12: 'd'}
        if kind == 8:
            return self.string()
        if kind == 9:
            item, count = self.unpack('IQ')
            require(item != 9 and count <= self.size, 'invalid metadata array')
            return [self.value(item) for _ in range(count)]
        require(kind in formats, f'unsupported metadata type {kind}')
        return self.unpack(formats[kind])[0]

    def raw_rows(self, name, start, count):
        t = self.tensors[name]
        require(count > 0 and 0 <= start < t.rows and start + count <= t.rows, name + ': row bounds')
        size = count * t.row_bytes
        raw = os.pread(self.fd, size, self.data_start + t.offset + start * t.row_bytes)
        require(len(raw) == size, name + ': short row read')
        return raw

    def outer(self, name, expert):
        companion = name.removesuffix('.weight') + '.scale'
        if companion not in self.tensors:
            return np.float32(1.)
        t = self.tensors[companion]
        expected = self.tensors[name].shape[0] if len(self.tensors[name].shape) == 3 else 1
        require(t.wire == 0 and t.shape == (expected,), companion + ': scale geometry')
        if companion not in self.outer_cache:
            values = np.frombuffer(self.raw_rows(companion, 0, 1), '<f4').copy()
            require(np.isfinite(values).all(), companion + ': nonfinite outer scale')
            self.outer_cache[companion] = values
        return self.outer_cache[companion][expert]

    def decode(self, name, start=0, count=None):
        t = self.tensors[name]
        count = t.rows - start if count is None else count
        raw = self.raw_rows(name, start, count)
        if t.wire == 0:
            result = np.frombuffer(raw, '<f4').reshape(count, t.width).copy()
        elif t.wire == 1:
            result = np.frombuffer(raw, '<f2').astype(np.float32).reshape(count, t.width)
        elif t.wire == 30:
            result = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32).reshape(count, t.width)
        elif t.wire == 8:
            block = np.frombuffer(raw, np.uint8).reshape(count, -1, 34)
            scales = block[..., :2].copy().view('<f2').astype(np.float32)
            values = block[..., 2:].view(np.int8).astype(np.float32)
            result = (scales * values).reshape(count, t.width)
        elif t.wire == 40:
            block = np.frombuffer(raw, np.uint8).reshape(count, -1, 36)
            scales = block[..., :4]
            require(not np.any(scales >= 127), name + ': invalid positive E4M3 scale')
            # PyTorch float8 is an independent E4M3 decoder, not a native algorithm.
            scale = torch.from_numpy(scales.copy()).view(torch.float8_e4m3fn).float().numpy()
            packed = block[..., 4:].reshape(count, -1, 4, 8)
            codes = np.concatenate((packed & 15, packed >> 4), axis=-1)
            lookup = np.array([*MAG, *(-v for v in MAG)], dtype=np.float32)
            values = lookup[codes] * scale[..., None]
            result = values.reshape(count, t.width)
            per_expert = t.shape[-2] if len(t.shape) == 3 else t.rows
            for i in range(count):
                result[i] *= self.outer(name, (start + i) // per_expert)
        else:
            raise ValueError(f'{name}: unsupported wire {t.wire}')
        require(np.isfinite(result).all(), name + ': nonfinite decoded values')
        return result

    def scalar_row(self, name, expert, row):
        """Second decode walks scalar bytes, not the vector decoder's permutation."""
        t = self.tensors[name]
        rows = t.shape[-2] if len(t.shape) > 1 else 1
        raw = self.raw_rows(name, expert * rows + row, 1)
        out = []
        if t.wire == 40:
            factor = self.outer(name, expert)
            for offset in range(0, len(raw), 36):
                for group in range(4):
                    scale = e4m3(raw[offset + group])
                    require(raw[offset + group] < 127, name + ': invalid scale')
                    for shift in (0, 4):
                        for lane in range(8):
                            code = (raw[offset + 4 + group * 8 + lane] >> shift) & 15
                            x = np.float32(-MAG[code & 7] if code & 8 else MAG[code])
                            out.append(np.float32(np.float32(x * scale) * factor))
        elif t.wire == 8:
            for offset in range(0, len(raw), 34):
                d, = struct.unpack_from('<e', raw, offset)
                for lane in range(32):
                    q, = struct.unpack_from('<b', raw, offset + 2 + lane)
                    out.append(np.float32(np.float32(d) * np.float32(q)))
        else:
            size = 4 if t.wire == 0 else 2
            for offset in range(0, len(raw), size):
                if t.wire == 30:
                    value, = struct.unpack('<f', b'\0\0' + raw[offset:offset + 2])
                else:
                    value, = struct.unpack_from('<f' if t.wire == 0 else '<e', raw, offset)
                out.append(np.float32(value))
        result = np.array(out, dtype=np.float32)
        require(np.isfinite(result).all(), name + ': nonfinite scalar values')
        return result


# Names describe the public P tensor contract, not a Rust implementation.
NAMES = {
    'q': 'attn_q.weight', 'k': 'attn_k.weight', 'v': 'attn_v.weight',
    'o': 'attn_output.weight', 'rel': 'attn_rel.weight', 'out_gate': 'attn_gate.weight',
    'sink': 'attn_sink_proj.weight', 'qs': 'attn_q_clip.weight',
    'rs': 'attn_rel_clip.weight', 'profiles': 'attn_rel_bias.weight',
    'attn_query': 'attn_res_query.weight', 'mlp_query': 'ffn_res_query.weight',
    'message_query': 'loop_msg_query.weight', 'post_norm': 'ffn_norm.weight',
    'router': 'ffn_gate_inp.weight', 'bias': 'exp_probs_b.bias',
}


class LayerWeights:
    """One physical layer's small/dense tensors only; expert rows stream separately."""
    def __init__(self, public, physical):
        self.public, self.physical = public, physical
        self.prefix = f'blk.{physical}.'
        self.cache = {}

    def name(self, key):
        if key in NAMES:
            return self.prefix + NAMES[key]
        if key.startswith('norm'):
            suffix = (f'attn_{"qkv"[int(key[-1])]}_inp_norm.weight'
                      if self.physical in (5, 11, 17, 23) else 'attn_norm.weight')
        elif key in ('k.dynamic', 'v.dynamic'):
            suffix = f'attn_{key[0]}_conv_proj.weight'
        elif key.startswith('gate'):
            gate, projection = key.split('.')
            suffix = f'loop_{("q", "k", "v", "ffn")[int(gate[4:])]}_ctrl_{projection}.weight'
        else:
            raise ValueError('unknown reference weight ' + key)
        return self.prefix + suffix

    def __call__(self, key, *shape, **_unused):
        name = self.name(key)
        if name not in self.cache:
            values = self.public.decode(name)
            # Public relative basis is [extent, relative], unlike T [relative, extent].
            if key == 'profiles':
                values = values.T.copy()
            require(values.size == math.prod(shape), f'{name}: expected shape {shape}, got {values.shape}')
            self.cache[name] = torch.from_numpy(values.reshape(shape))
        tensor = self.cache[name]
        require(tuple(tensor.shape) == shape, name + ': inconsistent reference shape')
        return tensor

    def linear(self, key, x, output, *, rounded=True):
        value = self(key, output, x.numel()) @ x
        return bf(value) if rounded else value

    def norm(self, key, x):
        return bf(rms(x, self(key, x.numel())))

    def taps(self, channel):
        name = self.prefix + {'k': 'attn_k_conv.weight', 'v': 'attn_v_conv.weight',
                              'attn': 'attn_post_conv.weight', 'mlp': 'ffn_post_conv.weight'}[channel]
        if name not in self.cache:
            self.cache[name] = torch.from_numpy(self.public.decode(name).reshape(-1, 4).T.copy())
        return self.cache[name]


class VisitCache:
    def __init__(self, physical):
        self.global_layer = physical in (5, 11, 17, 23)
        self.kv = deque(maxlen=None if self.global_layer else 1024)
        self.history = [deque(maxlen=4) for _ in range(4)]
        self.cursor = 0


def convolution(history, x, taps, dynamic=None):
    # Writers consume/store BF16 projections even when public MoE returns F32.
    x = bf(x)
    history.append(x)
    window = torch.stack(tuple(history))
    count = len(history)
    # Both public static tap layouts are oldest->current. Dynamic projection is
    # indexed by lag, current first. Do not reverse static taps with dynamic taps.
    value = (window * taps[-count:]).sum(0)
    if dynamic is not None:
        terms = window.flip(0).reshape(count, KV, DIM) * dynamic[:, :count].T[..., None]
        value = value + terms.sum(0).flatten()
    return bf((value + x) / (3 if dynamic is not None else math.sqrt(5)))


def clipped(x, threshold):
    # T's norm+epsilon definition, deliberately not P's max(norm,threshold).
    scale = (threshold / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
    return bf(x * scale)


def attention(w, inputs, cache):
    query, key, value = inputs
    q = clipped(w.linear('q', query, HEADS * DIM).reshape(HEADS, DIM)
                * w('qs', HEADS, DIM), math.sqrt(512))
    rel = clipped(w.linear('rel', query, HEADS * REL).reshape(HEADS, REL)
                  * w('rs', HEADS, REL), 8)
    if cache.global_layer:
        q, rel = bf(q * tau(cache.cursor)), bf(rel * tau(cache.cursor))
    states = []
    for index, (name, x) in enumerate((('k', key), ('v', value))):
        raw = w.linear(name, x, KV * DIM)
        dynamic = w.linear(name + '.dynamic', x, KV * 4).reshape(KV, 4) if cache.global_layer else None
        states.append(convolution(cache.history[index], raw, w.taps(name), dynamic).reshape(KV, DIM))
    k, v = clipped(states[0], math.sqrt(512)), bf(rms(states[1]))
    cache.kv.append((k, v))
    cache.cursor += 1
    keys, values = (torch.stack(plane).transpose(0, 1).repeat_interleave(HEADS // KV, 0)
                    for plane in zip(*cache.kv))
    profiles = bf(rel @ w('profiles', REL, 1024))
    bias = relative_bias(profiles, len(cache.kv))
    dot = bf(torch.bmm(keys, q[..., None]).squeeze(-1))
    scores = bf(bf(dot * DIM ** -.5) + bias)
    sink = w.linear('sink', query, HEADS)
    weights = bf(torch.softmax(torch.cat((scores, sink[:, None]), -1), -1)[:, :-1])
    result = bf(torch.bmm(weights[:, None], values).flatten())
    gated = bf(result * torch.sigmoid(w.linear('out_gate', query, HEADS * DIM)))
    return w.linear('o', gated, WIDTH)


def expert_projection(public, name, expert, x, chunk=128):
    t = public.tensors[name]
    require(len(t.shape) == 3 and t.shape[0] == 128 and t.width == x.numel(), name + ': expert geometry')
    rows = t.shape[1]
    result = torch.empty(rows, dtype=torch.float32)
    for start in range(0, rows, chunk):
        count = min(chunk, rows - start)
        matrix = torch.from_numpy(public.decode(name, expert * rows + start, count))
        result[start:start + count] = matrix @ x
    return result


def public_moe(w, x):
    logits = w.linear('router', x, 128, rounded=False)
    ids, scores = route(logits, w('bias', 128))
    output = torch.zeros(WIDTH, dtype=torch.float32)
    # Public route's accumulation is score-slot order. No source activation
    # quantizer or BF16 gate/up/down cast is applied inside the public experts.
    for expert, weight in zip(ids.tolist(), scores, strict=True):
        up = expert_projection(w.public, w.prefix + 'ffn_gate_up_exps.weight', expert, x)
        gate, linear = up[:INTER], up[INTER:]
        intermediate = cap(gate, 4) * torch.sigmoid(gate) * cap(linear, 25)
        down = expert_projection(w.public, w.prefix + 'ffn_down_exps.weight', expert, intermediate)
        output += down * weight
    return output, ids, scores


def replay_layer(w, physical, live, blocks, bank, cache):
    count = 3 if cache.global_layer else 1
    mixed = depth(w('attn_query', count, WIDTH), [*blocks, live]) if physical else live[None]
    messages = depth(w('message_query', 4, WIDTH), bank) if bank else None

    def normalized(x, index, norm):
        if messages is not None:
            x = message_gate(w, f'gate{index}', x, messages[index], 64)
        return w.norm(norm, x)

    inputs = [normalized(mixed[i % count], i, f'norm{i % count}') for i in range(3)]
    raw = attention(w, inputs, cache)
    writer = convolution(cache.history[2], raw, w.taps('attn'))
    if physical % 6 == 0:
        blocks = [*blocks, live]
        residual = writer
    else:
        residual = live + writer
    mlp = normalized(depth(w('mlp_query', WIDTH), [*blocks, residual]), 3, 'post_norm')
    out, ids, scores = public_moe(w, mlp)
    ffn = convolution(cache.history[3], out, w.taps('mlp'))
    return bf(residual + ffn), blocks, ids, scores


class Captures:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.manifest = json.loads(self.path.read_text())
        require(self.manifest['schema'] == 'inkling-public-production-capture-v1', 'wrong capture schema')
        member = Path(self.manifest['capture_file'])
        self.tensor_path = member if member.is_absolute() else self.path.parent / member
        self.stream = self.tensor_path.open('rb')
        raw = self.stream.read(8)
        require(len(raw) == 8, 'truncated safetensors')
        length, = struct.unpack('<Q', raw)
        self.header = json.loads(self.stream.read(length))
        self.start = length + 8
        self.positions = self.manifest['positions']
        require(len(self.positions) > 0, 'empty real capture')
        prompt = self.manifest['prompt_token_ids']
        generated = self.manifest['generated_token_ids']
        forwarded = generated[:-1] if generated and generated[-1] == 200006 else generated
        require(self.manifest['input_token_ids'] == prompt + forwarded,
                'input history is not complete real prompt plus generated answer prefix')
        require(all(0 <= token < 200058 for token in self.manifest['input_token_ids']),
                'input token outside actual public vocabulary')
        for expected, position in enumerate(self.positions):
            require(position['position'] == expected, 'capture must contain complete position history from zero')
            require(position['token_id'] == self.manifest['input_token_ids'][expected], 'captured token mismatch')
            require(len(position['visits']) == len(PLAN), 'capture must include all 48 visits')
            for logical, (visit, plan) in enumerate(zip(position['visits'], PLAN, strict=True)):
                require((visit['logical'], visit['physical'], visit['pass'], visit['cache_slot'])
                        == (logical, *plan), 'capture visit map differs from frozen graph')
        require(len(self.manifest['input_token_ids']) == len(self.positions), 'incomplete real history')

    def close(self):
        self.stream.close()

    def get(self, name, shape):
        info = self.header[name]
        require(info['dtype'] == 'F32' and math.prod(info['shape']) == math.prod(shape), name + ': capture dtype/shape')
        begin, end = info['data_offsets']
        require(end - begin == math.prod(shape) * 4, name + ': capture extent')
        raw = os.pread(self.stream.fileno(), end - begin, self.start + begin)
        require(len(raw) == end - begin, name + ': short capture read')
        value = np.frombuffer(raw, '<f4').reshape(shape).copy()
        require(np.isfinite(value).all(), name + ': nonfinite capture')
        return torch.from_numpy(value)

    def state(self, position, logical):
        visit = self.positions[position]['visits'][logical]
        prefix = f'position{position}/visit{logical:02}'
        live = self.get(prefix + '/live', (WIDTH,))
        blocks = list(self.get(prefix + '/blocks', (visit['blocks'], WIDTH)))
        bank = list(self.get(prefix + '/bank', (visit['bank'], WIDTH)))
        expected = self.get(prefix + '/output', (WIDTH,))
        return live, blocks, bank, expected


def errors(reference, tested, limits):
    a, b = (np.asarray(value, dtype=np.float64) for value in (reference, tested))
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), 'nonfinite or mismatched comparison')
    delta = b - a
    norm, peak = np.linalg.norm(a), np.max(np.abs(a), initial=0.)
    difference, worst = np.linalg.norm(delta), np.max(np.abs(delta), initial=0.)
    l2 = float(difference / norm) if norm else (0. if difference == 0 else None)
    relative_peak = float(worst / peak) if peak else (0. if worst == 0 else None)
    return {'relative_l2': l2, 'relative_peak': relative_peak,
            'max_absolute': float(worst), 'finite': True,
            'same': l2 is not None and relative_peak is not None and l2 <= limits['same']['relative_l2']
                    and relative_peak <= limits['same']['relative_peak'],
            'alternate': l2 is not None and relative_peak is not None and l2 <= limits['alternate']['relative_l2']
                         and relative_peak <= limits['alternate']['relative_peak']}


def logit_errors(reference, tested, limits):
    report = errors(reference, tested, limits)
    a, b = (np.asarray(value, dtype=np.float64) for value in (reference, tested))
    require(a.size == 200058, 'KL must cover all 200058 valid logits')
    log_a = a - np.logaddexp.reduce(a)
    log_b = b - np.logaddexp.reduce(b)
    kl = float(np.sum(np.exp(log_a) * (log_a - log_b)))
    # Only floating noise can produce tiny negative computed KL.
    require(kl >= -1e-12, 'invalid KL reduction')
    report.update(kl_nats=max(0., kl), reference_top1=int(a.argmax()), tested_top1=int(b.argmax()))
    report['top1_mismatch'] = report['reference_top1'] != report['tested_top1']
    for arm in ('same', 'alternate'):
        report[arm] = (report[arm] and kl <= limits[arm]['max_kl']
                       and int(report['top1_mismatch']) <= limits[arm]['top1_fraction'])
    return report


def public_head(public, terminal):
    logits = torch.empty(public.valid, dtype=torch.float32)
    for start in range(0, public.valid, 256):
        count = min(256, public.valid - start)
        weights = torch.from_numpy(public.decode('output.weight', start, count))
        logits[start:start + count] = cap(weights @ terminal)
    return logits


def sample_requests(public):
    requests = []
    for p in (0, 19, 20, 23):
        for projection in ('gate_up', 'down'):
            name = f'blk.{p}.ffn_{projection}_exps.weight'
            rows = public.tensors[name].shape[1]
            selected = sorted({0, rows - 1, INTER - 1, INTER} if projection == 'gate_up' else {0, rows - 1})
            for expert in (0, 127):
                requests.extend((name, expert, row) for row in selected)
    # Include every dense storage kind actually present, all outer multipliers,
    # F32 non-BF16 depth/controller values, and padded/last-valid head rows.
    for name, t in sorted(public.tensors.items()):
        if t.wire in (0, 30) and len(t.shape) <= 2:
            requests.append((name, 0, 0))
    for name in ('token_embd.weight', 'output.weight'):
        requests.extend((name, 0, row) for row in (0, 200057, 201023))
    return list(dict.fromkeys(requests))


def decoded_report(public, requests, native_values):
    reports = []
    native = Path(native_values).open('rb') if native_values else None
    try:
        for name, expert, row in requests:
            t = public.tensors[name]
            rows = t.shape[-2] if len(t.shape) > 1 else 1
            vector = public.decode(name, expert * rows + row, 1).reshape(-1)
            scalar = public.scalar_row(name, expert, row)
            equal = exact(vector, scalar)
            record = {'tensor': name, 'wire': t.wire, 'expert': expert, 'row': row,
                      'values': t.width, 'scalar_vector_bitwise': equal,
                      'decoded_sha256': hashlib.sha256(vector.tobytes()).hexdigest()}
            if not equal:
                indices = np.flatnonzero(vector.view(np.uint32) != scalar.view(np.uint32))
                record['first_mismatch'] = int(indices[0])
            if native:
                raw = native.read(t.width * 4)
                require(len(raw) == t.width * 4, 'short native row response')
                value = np.frombuffer(raw, '<f4')
                record['native_bitwise'] = exact(vector, value)
                if not record['native_bitwise']:
                    record['native_first_mismatch'] = int(np.flatnonzero(vector.view(np.uint32) != value.view(np.uint32))[0])
            reports.append(record)
        if native:
            require(native.read(1) == b'', 'extra native response bytes / wrong row requests')
    finally:
        if native:
            native.close()
    return {'rows': reports, 'scalar_vector_bitwise': all(r['scalar_vector_bitwise'] for r in reports),
            'native_bitwise': all(r['native_bitwise'] for r in reports) if native_values else None,
            'scope': 'bounded real rows, not a whole-payload hash or conversion/source-equivalence verdict'}


NATIVE_PROBE = r'''// Generated reader consumer, not an independent decoder. No Metal device is created.
use mlx_native::{GgufFile, GgmlType, gguf::decode_ggml_to_f32};
use std::{error::Error, fs::File, io::{BufRead, BufReader, BufWriter, Write}, path::Path};
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 4 { return Err("usage: public-reader MODEL.gguf REQUESTS.tsv VALUES.f32".into()); }
    let file = GgufFile::open(Path::new(&args[1]))?;
    let mut output = BufWriter::new(File::create_new(&args[3])?);
    for line in BufReader::new(File::open(&args[2])?).lines() {
        let line = line?;
        let fields: Vec<_> = line.split('\t').collect();
        if fields.len() != 3 { return Err("invalid row request".into()); }
        let name = fields[0];
        let expert: usize = fields[1].parse()?;
        let row: usize = fields[2].parse()?;
        let source = file.tensor_source(name)?;
        let info = source.tensor_info();
        let (experts, rows, width) = match info.shape.as_slice() {
            [width] => (1, 1, *width),
            [rows, width] => (1, *rows, *width),
            [experts, rows, width] => (*experts, *rows, *width),
            _ => return Err("unsupported request rank".into()),
        };
        if expert >= experts || row >= rows { return Err("request out of bounds".into()); }
        let block = info.ggml_type.block_values() as usize;
        if width % block != 0 { return Err("storage block crosses a row".into()); }
        let row_bytes = (width / block).checked_mul(info.ggml_type.block_bytes() as usize)
            .ok_or("row byte extent overflow")?;
        let mut wire = vec![0; row_bytes];
        let mut values = vec![0.; width];
        if info.ggml_type == GgmlType::NVFP4 {
            file.nvfp4_rows(name)?.read_row(expert, row, &mut wire, &mut values)?;
        } else {
            source.read_exact_at(source.range().start + ((expert*rows + row)*row_bytes) as u64, &mut wire)?;
            decode_ggml_to_f32(&wire, info.ggml_type, &mut values)?;
        }
        for value in values { output.write_all(&value.to_le_bytes())?; }
    }
    output.flush()?;
    Ok(())
}
'''


def capture_report(public, capture, visits, positions, limits, include_logits, sequential):
    require(Path(capture.manifest['model_path']).resolve() == public.path, 'capture belongs to another public file')
    report = {'manifest_sha256': digest(capture.path), 'capture_file_sha256': digest(capture.tensor_path),
              'question': capture.manifest['prompt_text'], 'input_token_ids': capture.manifest['input_token_ids'],
              'generated_token_ids': capture.manifest['generated_token_ids'],
              'generated_text': capture.manifest['generated_text'], 'layers': [], 'logits': [],
              'route': 'independent sequential whole graph' if sequential else 'same-input bounded visit histories'}
    count = len(capture.positions) if positions is None else min(positions, len(capture.positions))
    require(count > 0, 'no positions requested')
    if sequential:
        require(set(visits) == set(range(48)), 'whole graph replay requires --visits all')
        caches = [VisitCache(p) for p, _, _ in PLAN]
        for position in range(count):
            token = capture.positions[position]['token_id']
            embed = torch.from_numpy(public.decode('token_embd.weight', token, 1).reshape(-1))
            gamma = torch.from_numpy(public.decode('token_embd_norm.weight').reshape(-1))
            live, blocks, bank = bf(rms(embed, gamma)), [], []
            for logical, (physical, cycle, _slot) in enumerate(PLAN):
                if physical == 6:
                    if cycle == 1:
                        restart, saved = live, blocks
                    else:
                        bank = [*blocks[len(saved) + 1:], live]
                        live, blocks = restart, saved
                w = LayerWeights(public, physical)
                live, blocks, ids, _scores = replay_layer(w, physical, live, blocks, bank if cycle > 1 else [], caches[logical])
                expected = capture.state(position, logical)[3]
                report['layers'].append(dict(position=position, logical=logical, physical=physical,
                                             router_ids=ids.tolist(), **errors(live.numpy(), expected.numpy(), limits)))
            final_query = torch.from_numpy(public.decode('output_res_query.weight').reshape(-1))
            final_norm = torch.from_numpy(public.decode('output_norm.weight').reshape(-1))
            terminal = bf(rms(depth(final_query, [*blocks, live]), final_norm))
            if include_logits:
                expected = capture.get(f'position{position}/logits', (public.valid,))
                report['logits'].append(dict(position=position, **logit_errors(public_head(public, terminal).numpy(), expected.numpy(), limits)))
    else:
        for logical in visits:
            physical, _cycle, _slot = PLAN[logical]
            w, cache = LayerWeights(public, physical), VisitCache(physical)
            for position in range(count):
                live, blocks, bank, expected = capture.state(position, logical)
                actual, _blocks, ids, _scores = replay_layer(w, physical, live, blocks, bank, cache)
                report['layers'].append(dict(position=position, logical=logical, physical=physical,
                                             router_ids=ids.tolist(), **errors(actual.numpy(), expected.numpy(), limits)))
        if include_logits:
            for position in range(count):
                terminal = capture.get(f'position{position}/captures', (4, WIDTH))[-1]
                expected = capture.get(f'position{position}/logits', (public.valid,))
                report['logits'].append(dict(position=position, **logit_errors(public_head(public, terminal).numpy(), expected.numpy(), limits)))
    for arm in ('same', 'alternate'):
        rows = report['logits']
        summary = {'layers_pass': all(row[arm] for row in report['layers'])}
        if rows:
            mean = sum(row['kl_nats'] for row in rows) / len(rows)
            top1 = sum(row['top1_mismatch'] for row in rows) / len(rows)
            summary.update(mean_kl=mean, max_kl=max(row['kl_nats'] for row in rows), top1_fraction=top1,
                           logits_pass=all(row['relative_l2'] is not None and row['relative_peak'] is not None
                                           and row['relative_l2'] <= limits[arm]['relative_l2']
                                           and row['relative_peak'] <= limits[arm]['relative_peak'] for row in rows)
                                       and mean <= limits[arm]['mean_kl'] and max(row['kl_nats'] for row in rows) <= limits[arm]['max_kl']
                                       and top1 <= limits[arm]['top1_fraction'])
        report[arm] = summary
    report['positions_replayed'] = count
    report['all_captured_positions_replayed'] = count == len(capture.positions)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--capture', type=Path, help='real production capture JSON, with adjacent safetensors')
    parser.add_argument('--visits', default='0,11,23,41,44,47', help='logical visit IDs or all')
    parser.add_argument('--positions', type=int, help='replay first N actual positions; default complete captured prefix')
    parser.add_argument('--logits', action='store_true', help='stream complete public head for each captured position')
    parser.add_argument('--sequential', action='store_true', help='independent whole-prompt graph; requires --visits all')
    parser.add_argument('--row-requests', type=Path, help='write deterministic native decoder requests TSV')
    parser.add_argument('--native-values', type=Path, help='compare concatenated native F32 row response exactly')
    parser.add_argument('--emit-native-probe', type=Path, help='write standalone reader consumer Rust source')
    parser.add_argument('--native-rlib', type=Path, help='existing published .51 rlib; print rustc command, never cargo')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    require(args.positions is None or args.positions > 0, '--positions must be positive')
    visits = list(range(48)) if args.visits == 'all' else [int(v) for v in args.visits.split(',')]
    require(visits and len(set(visits)) == len(visits) and all(0 <= v < 48 for v in visits), 'invalid visit list')
    require(not args.sequential or args.capture, '--sequential requires --capture')
    gates_path = ROOT / 'fixtures' / 'adr070-gates.json'
    gates = json.loads(gates_path.read_text())
    public = PublicFile(args.model)
    capture = None
    try:
        requests = sample_requests(public)
        if args.row_requests:
            with args.row_requests.open('x') as stream:
                stream.writelines(f'{name}\t{expert}\t{row}\n' for name, expert, row in requests)
        if args.emit_native_probe:
            with args.emit_native_probe.open('x') as stream:
                stream.write(NATIVE_PROBE)
            if args.native_rlib:
                deps = args.native_rlib.resolve().parent
                command = ['rustc', '--edition=2021', '-O', str(args.emit_native_probe), '--extern',
                           f'mlx_native={args.native_rlib.resolve()}', '-L', f'dependency={deps}']
                for directory in sorted((deps.parent / 'build').glob('*/out')):
                    command.extend(['-L', f'native={directory}'])
                command.extend(['-o', str(args.emit_native_probe.with_suffix(''))])
                print(shlex.join(command))
        report = {'schema': 'inkling-public-independent-parity-v1', 'mode': MODE,
                  'source_numeric': False, 'b3_qualified': False, 'q3_qualified': False,
                  'model_path': str(public.path), 'model_bytes': public.size,
                  'header_sha256': public.header_sha256, 'script_sha256': digest(Path(__file__)),
                  'gates_sha256': digest(gates_path), 'frozen_numeric_limits': gates['numeric'],
                  'decode': decoded_report(public, requests, args.native_values),
                  'limitations': ['Bounded A1 diagnostic, not >=4096 rows per panel or B3/Q3 qualification.',
                                  'No H-equivalence: public Q8/BF16/F32/NVFP4 values are the reference.',
                                  'Source activation quantization deliberately absent; public float expert mode.',
                                  'CPU eager reductions are independent and are not copied native reduction trees.',
                                  'Capture does not expose router scores/IDs: no exact routing-decision parity claim.',
                                  'Without --sequential, each visit uses actual captured incoming states; errors do not propagate across visits.',
                                  'Without --sequential, logits use actual captured terminal states, not an end-to-end prediction.',
                                  'Only header and selected decoded rows hashed; no new full public payload hash.']}
        if args.capture:
            capture = Captures(args.capture)
            report['capture'] = capture_report(public, capture, visits, args.positions, gates['numeric'], args.logits, args.sequential)
        with args.report.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps({'report': str(args.report), 'decoded_rows': len(requests),
                          'scalar_vector_bitwise': report['decode']['scalar_vector_bitwise'],
                          'native_bitwise': report['decode']['native_bitwise'], 'b3_qualified': False}))
        # Persist failures honestly; a bounded diagnostic failure is still failure.
        failed = not report['decode']['scalar_vector_bitwise'] or report['decode']['native_bitwise'] is False
        if args.capture:
            failed |= not report['capture']['same']['layers_pass']
            if args.logits:
                failed |= not report['capture']['same']['logits_pass']
        return 1 if failed else 0
    finally:
        if capture:
            capture.close()
        public.close()


if __name__ == '__main__':
    raise SystemExit(main())

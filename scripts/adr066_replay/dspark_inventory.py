"""Reassemble the serial DSpark events from native captures, without oracle data."""
import math

import torch
from safetensors.torch import load_file

from adr066_replay import inventory
from adr066_replay.extract_candidates import digest, require
from adr066_replay.inventory import BF


class Draft:
    def __init__(self, result, tensors, pos):
        self.result = result
        self.pos = pos
        self.tensors = tensors
        self.block = ''
        self.layer = 'mtp.0'
        self.planes = {}

    def put(self, name, value):
        key = f'position.{self.pos:05d}.{name}'
        require(key not in self.result, f'duplicate {key}')
        self.result[key] = value

    def get(self, name, *shape, dtype=BF):
        key = self.block + name
        x = self.tensors.pop(key)
        types = (torch.float32, BF) if dtype == BF else (dtype,)
        require(x.dtype in types and x.numel() == math.prod(shape),
                f'{key}: expected {types} logical {shape}, got {x.dtype} {tuple(x.shape)}')
        return x.reshape(shape).to(dtype)

    def norm(self, name, physical, width, rows, call=0):
        prefix = f'module.{self.layer}.{name}.call.{call:04d}.'
        self.put(prefix + 'inputs.0', self.get(physical + '.weight.input', 1, rows, width))
        output = self.get(physical + '.weight.output', 1, rows, width)
        self.put(prefix + 'outputs', output)
        return output

    def quant(self, site, source, shape, *, call=0, result=None, slots=None):
        # A routed call groups all rows choosing the same expert, in source
        # row order. Gate/up share one operand per row; down has one per slot.
        key = self.block + source
        if key not in self.planes:
            planes = inventory.fp8(self.tensors, key)
            for part in ('.raw', '.codes', '.scales', '.reconstructed'):
                self.tensors.pop(key + part)
            self.planes[key] = planes
        raw, codes, scales, decoded = self.planes[key]
        stem = f'site.{self.layer}.{site}'
        if slots is not None:
            rows = [s // 3 for s in slots]
            stem += '.token_rows.' + '_'.join(map(str, rows))
            indices = slots if source == 'expert_down' else rows
            width = shape[-1]
            # Select bytes, not FP8 values: advanced FP8 indexing is not a CPU kernel.
            raw = raw.view(-1, width)[indices]
            codes = codes.view(torch.uint8).view(-1, width)[indices].view(codes.dtype)
            scales = scales.view(torch.uint8).view(-1, width // 32)[indices].view(scales.dtype)
        stem += f'.call.{call:04d}'
        act = 'kernel.act_quant.' + stem
        self.put(act + '.input.0', raw.reshape(shape))
        if not site.endswith('.weight'):
            value = decoded.reshape(shape).to(BF)
            self.put(act + '.output', value)
            return value
        gemm = ('kernel.fp4_gemm.' if slots is not None else 'kernel.fp8_gemm.') + stem
        for i, plane in enumerate((codes, scales)):
            value = plane.view(*shape[:-1], shape[-1] if i == 0 else shape[-1] // 32)
            self.put(f'{act}.output.{i}', value)
            self.put(f'{gemm}.input.{i}', value)
        if slots is None:
            y = self.tensors.pop(self.block + (result or source + '.result'))
        else:
            y = result.view(6, -1)[slots]
        self.put(gemm + '.output', y.reshape(*shape[:-1], -1).to(BF))

    def ffn(self, normalized):
        prefix = f'module.{self.layer}.ffn.gate.call.0000.'
        ids = self.get('ids', 2, 3, dtype=torch.int32).long()
        self.put(prefix + 'inputs.0', normalized.view(2, 1024))
        self.put(prefix + 'outputs.0', self.get('weights', 2, 3, dtype=torch.float32))
        self.put(prefix + 'outputs.1', ids)
        groups = {}
        for row, selected in enumerate(ids.tolist()):
            require(len(set(selected)) == 3 and all(0 <= i < 8 for i in selected), f'{prefix}invalid IDs: {selected}')
            for slot, expert in enumerate(selected):
                groups.setdefault(expert, []).append(row * 3 + slot)
        for projection, physical, width in [('w1', 'gate', 1024), ('w3', 'up', 1024), ('w2', 'down', 512)]:
            down = projection == 'w2'
            shared = f'ffn_{physical}_shexp.weight'
            self.quant(f'ffn.shared_experts.{projection}.weight', shared if down else 'expert_input',
                       (2, width), result=shared + '.result')
            y = self.get('expert_result' if down else 'expert_' + physical, 6, 1024 if down else 512)
            for expert, slots in groups.items():
                self.quant(f'ffn.experts.{expert}.{projection}.weight', 'expert_down' if down else 'expert_input',
                           (len(slots), width), slots=slots, result=y)

    def attention(self):
        self.quant('attn.wkv.weight', 'main.attn_kv.weight', (1, 1, 1024))
        self.norm('attn.kv_norm', 'main.attn_kv_a_norm', 512, 1)
        main = self.quant('attn.forward', 'main.window', (1, 1, 512))
        if not self.pos:
            return
        self.quant('attn.wkv.weight', 'attn_kv.weight', (1, 2, 1024), call=1)
        self.norm('attn.kv_norm', 'attn_kv_a_norm', 512, 2, call=1)
        block = self.quant('attn.forward', 'window', (1, 2, 512), call=1)
        for site, physical, width in [('wq_a', 'q_a', 1024), ('wq_b', 'q_b', 128), ('wo_b', 'output_b', 512)]:
            self.quant(f'attn.{site}.weight', f'attn_{physical}.weight', (1, 2, width))
        self.norm('attn.q_norm', 'attn_q_a_norm', 128, 2)
        self.quant('attn.forward', 'values', (1, 2, 8, 4096), call=2)
        ring = self.get('ring', 1, 128, 512)
        require(torch.equal(ring[:, self.pos:self.pos + 1], main), f'{self.layer}: current main KV not in ring')
        # get_dspark_topk_idxs: the block sees both temporary rows and the
        # committed prefix. Block KV is not committed to the main window.
        ids = torch.tensor([*range(self.pos + 1), 128, 129], dtype=torch.int32)
        prefix = f'kernel.sparse_attn.site.{self.layer}.attn.forward.call.0000.'
        self.put(prefix + 'input.0', self.get('q', 1, 2, 64, 512))
        self.put(prefix + 'input.1', torch.cat((ring, block), dim=1))
        self.put(prefix + 'input.2', self.get('sinks', 64, dtype=torch.float32))
        self.put(prefix + 'input.3', ids.expand(1, 2, -1))
        self.put(prefix + 'output', self.get('output', 1, 2, 64, 512))

    def hc(self, part):
        prefix = f'kernel.hc_split_sinkhorn.site.{self.layer}.hc_{part}_fn.call.0000.'
        for label, field, shape in [('input.0', 'mixes', (1, 2, 24)), ('input.1', 'scale', (3,)),
                                    ('input.2', 'base', (24,)), ('output.1', 'post', (1, 2, 4)),
                                    ('output.2', 'comb', (1, 2, 4, 4))]:
            self.put(prefix + label, self.get(f'hc_{part}.{field}', *shape, dtype=torch.float32))
        self.put(prefix + 'output.0', self.next_mix if part == 'ffn' else
                 self.get('hc_attn.next', 1, 2, 4, dtype=torch.float32))
        return self.norm(part + '_norm', part + '_norm', 1024, 2)

    def capture(self):
        self.quant('main_proj.weight', 'fc.weight', (1, 1, 3072))
        projected = self.norm('main_norm', 'enc.output_norm', 1024, 1)
        for stage in range(3):
            self.layer = f'mtp.{stage}'
            self.block = f'blk.{stage}.'
            module = f'module.{self.layer}.call.0000.'
            self.put(module + 'inputs.0', self.get('residual_in', 1, 2, 4, 1024))
            self.put(module + 'inputs.2', self.get('hc_attn.previous', 1, 2, 4, dtype=torch.float32))
            self.put(module + 'inputs.3', projected)
            self.put(module + 'outputs.0', self.get('residual_out', 1, 2, 4, 1024))
            self.next_mix = self.get('hc_ffn.next', 1, 2, 4, dtype=torch.float32)
            self.put(module + 'outputs.1', self.next_mix)
            self.attention()
            if self.pos:
                self.hc('attn')
                self.ffn(self.hc('ffn'))
        self.block = ''
        if self.pos:
            self.norm('norm', 'output_norm', 1024, 2)
            for name, dtype, shape in [('logits', torch.float32, (2, 64)), ('ids', torch.int32, (3,)),
                                       ('confidence', torch.float32, (2,))]:
                x = self.tensors.pop(name)
                require(x.shape == shape and x.dtype == dtype, f'{name}: expected {dtype} {shape}')
                self.put('dspark.' + name, (x.long() if name == 'ids' else x).unsqueeze(0))
        require(not self.tensors, f'unmapped DSpark captures: {sorted(self.tensors)[:10]}')


def capture(output, route, chunks):
    result, files, pairs, tokens = {}, {}, {}, []

    def read(name):
        path = output / name
        files[name] = digest(path)
        return load_file(path, device='cpu')

    start = 0
    for rows in chunks:
        name = f'{route}-{start}.safetensors'
        tensors = read(name)
        for key, shape, dtype in [('tokens', (rows,), torch.int32), ('hashes', (rows, 8), torch.int64),
                                  ('logits', (rows, 64), torch.float32)]:
            require(tensors[key].shape == shape and tensors[key].dtype == dtype, f'{name}: {key} {shape} {dtype}')
        tokens.append(tensors['tokens'])
        planes = {k[:-6]: inventory.fp8(tensors, k[:-6]) for k in tensors if k.endswith('.codes')}
        for row in range(rows):
            inventory.Position(result, tensors, planes, start, row, pairs).capture()
        start += rows
    require(not pairs, 'incomplete final pair')
    result['position.00000.teacher_forced.tokens'] = torch.cat(tokens).long().unsqueeze(0)
    for pos in range(start):
        name = f'{route}-draft-{pos}.safetensors'
        try:
            Draft(result, read(name), pos).capture()
        except (KeyError, RuntimeError, ValueError) as error:
            raise ValueError(f'{name}: {error}') from error
    return result, files

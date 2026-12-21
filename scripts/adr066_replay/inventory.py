"""Map physical G4 appends to the token-serial B3 main trace, without oracle inputs."""
import math

import torch
from safetensors.torch import load_file

from adr066_oracle import evidence
from adr066_replay.extract_candidates import digest, require

BF = torch.bfloat16


def fp8(tensors, prefix):
    # Native dispatch retiles whole blocks and may zero-pad the final tile.
    raw = tensors[prefix + '.raw'].to(BF)
    n = raw.numel()
    codes = tensors[prefix + '.codes'].flatten()[:n].view(torch.float8_e4m3fn)
    scales = tensors[prefix + '.scales'].flatten()[:n // 32].view(torch.float8_e8m0fnu)
    reconstructed = tensors[prefix + '.reconstructed'].flatten()
    decoded = (codes.float().view(-1, 32) * scales.float()[:, None]).to(BF)
    require(torch.equal(decoded.flatten(), reconstructed), f'{prefix}: FP8 reconstruction')
    return raw, codes, scales, reconstructed


class Position:
    dim, expert_width, q_rank, o_width = 1024, 512, 128, 512
    compressors, reused_top_k, unit_ratio_start = (2, 5), (3,), 5
    engram_layers, engram_width = (1, 5), 128
    fixed_picks = {}

    def __init__(self, result, tensors, planes, start, row, pairs):
        self.result = result
        self.tensors = tensors
        self.planes = planes
        self.start = start
        self.row = row
        self.pos = start + row
        self.rows = len(tensors['tokens'])
        self.pairs = pairs

    def put(self, name, value):
        key = f'position.{self.pos:05d}.{name}'
        require(key not in self.result, f'duplicate {key}')
        self.result[key] = value

    def get(self, name, *shape, index=None, dtype=BF):
        x = self.tensors[self.block + name]
        return x.reshape(-1, *shape)[self.row if index is None else index].to(dtype)

    def norm(self, name, physical, width, index=None):
        for label, port in [('inputs.0', 'input'), ('outputs', 'output')]:
            self.put(f'module.{self.layer}.{name}.call.0000.{label}',
                     self.get(f'{physical}.weight.{port}', 1, 1, width, index=index))

    def quant(self, site, source, width, *, slot=None, result=None):
        routed = slot is not None
        ffn = site.startswith('ffn.')
        shape = (1,) if ffn else (1, 1, 8) if site == 'attn.forward' else (1, 1)
        index = self.row * 6 + slot if routed and source == 'expert_down' else self.row
        raw, codes, scales, reconstructed = self.planes[self.block + source]
        key = f'site.{self.layer}.{site}' + ('.token_rows.0' if routed else '') + '.call.0000'
        act = 'kernel.act_quant.' + key
        self.put(act + '.input.0', raw.reshape(-1, *shape, width)[index])
        if not site.endswith('.weight'):
            self.put(act + '.output', reconstructed.reshape(-1, *shape, width)[index].to(BF))
            return
        gemm = ('kernel.fp4_gemm.' if routed else 'kernel.fp8_gemm.') + key
        for i, plane in enumerate((codes, scales)):
            value = plane.view(-1, *shape, width if i == 0 else width // 32)[index]
            self.put(f'{act}.output.{i}', value)
            self.put(f'{gemm}.input.{i}', value)
        output = self.tensors[self.block + (result or source + '.result')]
        y = output.reshape(self.rows, 6, -1)[self.row, slot] if routed else output.reshape(self.rows, -1)[self.row]
        self.put(gemm + '.output', y.reshape(*shape, -1).to(BF))

    def ffn(self):
        gate = f'module.{self.layer}.ffn.gate.call.0000.'
        ids = self.get('ids', 1, 6, dtype=torch.int64)
        self.put(gate + 'inputs.0', self.get('ffn_norm.weight.output', 1, self.dim))
        self.put(gate + 'outputs.0', self.get('weights', 1, 6, dtype=torch.float32))
        self.put(gate + 'outputs.1', ids)
        for projection, physical, width in [('w1', 'gate', self.dim), ('w3', 'up', self.dim),
                                            ('w2', 'down', self.expert_width)]:
            down = projection == 'w2'
            shared = f'ffn_{physical}_shexp.weight'
            self.quant(f'ffn.shared_experts.{projection}.weight', shared if down else 'expert_input',
                       width, result=shared + '.result')
            for slot, expert in enumerate(ids[0].tolist()):
                self.quant(f'ffn.experts.{expert}.{projection}.weight', 'expert_down' if down else 'expert_input',
                           width, slot=slot, result='expert_result' if down else 'expert_' + physical)

    def fp4(self, site, ordinal, name, shape, index):
        key = f'kernel.fp4_act_quant.site.{self.layer}.attn.{site}.call.{ordinal:04d}'
        self.put(key + '.input.0', self.get(name + '_raw', *shape, index=index))
        self.put(key + '.output', self.get(name, *shape, index=index))

    def compress(self, layer, ratio, ids):
        prefix = f'module.{self.layer}.attn.'
        x = self.get('attn_norm.weight.output', 1, 1, self.dim)
        new_key = False
        if layer in self.compressors:
            self.put(prefix + 'compressor.call.0000.inputs.0', x)
            index = (self.pos + 1) // ratio - 1 - self.start // ratio
            if ratio == 2:
                # The native pair kernel fuses pooling with norm. Reconstruct its
                # logical pre-norm boundary from both captured F32 projections.
                pair = [self.get(field, 512, dtype=torch.float32) for field in ('pair_kv', 'pair_gate')]
                if self.pos % 2 == 0:
                    self.pairs[layer] = pair
                else:
                    kv, gate = map(torch.stack, zip(self.pairs.pop(layer), pair))
                    pooled = (kv * gate.softmax(0)).sum(0).to(BF).view(1, 1, 512)
                    self.put(prefix + 'compressor.norm.call.0000.inputs.0', pooled)
                    self.put(prefix + 'compressor.norm.call.0000.outputs', self.get('latent', 1, 1, 512, index=index))
            else:
                self.norm('attn.compressor.norm', 'attn_compressor_norm', 512)
            new_key = (self.pos + 1) % ratio == 0
            if new_key:
                latent = self.get('latent', 1, 1, 512, index=index)
                self.put(prefix + 'compressor.call.0000.outputs', latent)
                self.put(prefix + 'indexer.call.0000.inputs.2', latent)
                self.norm('attn.indexer.k_norm', 'indexer.k_norm', 128, index)
                self.fp4('indexer.forward', 0, 'key', (1, 1, 128), index)
                self.fp4('_compress_kv', 0, 'latent_rotary', (1, 1, 512), index)
        if layer not in self.reused_top_k and ids.numel():
            self.put(prefix + 'indexer.call.0000.inputs.0', x)
            self.put(prefix + 'indexer.call.0000.inputs.1', self.get('attn_q_a_norm.weight.output', 1, 1, self.q_rank))
            self.put(prefix + 'indexer.call.0000.outputs', ids.view(1, 1, -1))
            self.quant('attn.indexer.wq_b.weight', 'indexer.attn_q_b.weight', self.q_rank)
            self.fp4('indexer.forward', int(new_key), 'query', (1, 1, 32, 128), self.row)

    def attention(self, layer):
        for site, source, width in [('wq_a', 'q_a', self.dim), ('wq_b', 'q_b', self.q_rank), ('wkv', 'kv', self.dim),
                                    ('wo_b', 'output_b', self.o_width)]:
            self.quant(f'attn.{site}.weight', f'attn_{source}.weight', width)
        self.quant('attn._window_kv', 'window', 512)
        self.quant('attn.forward', 'values', 4096)
        self.norm('attn.q_norm', 'attn_q_a_norm', self.q_rank)
        self.norm('attn.kv_norm', 'attn_kv_a_norm', 512)
        # B3 serial position zero uses the current row; later calls use the
        # full ring, including its unwritten zero slots. Never expose future KV.
        visible = self.pos + 1
        window = 1 if self.pos == 0 else 128
        kv = torch.zeros((window, 512), dtype=BF)
        kv[:visible] = self.tensors[self.block + 'ring'].view(-1, 512)[:visible]
        ids = torch.full((window,), -1, dtype=torch.int32)
        ids[-visible:] = torch.arange(visible)
        if layer >= 2:
            ratio = 2 if layer < self.unit_ratio_start else 1
            count = visible // ratio
            extra = torch.empty(0, dtype=torch.int32)
            if count:
                kv = torch.cat((kv, self.tensors[self.block + 'compressed'].view(-1, 512)[:count]))
                top = self.get('top_k', 512, dtype=torch.int32)
                require((top[count:] == -1).all() and ((top[:count] >= 0) & (top[:count] < count)).all(),
                        f'{self.layer}: noncausal or unpadded selection at {self.pos}')
                extra = top[:count] + window
                ids = torch.cat((ids, extra))
            if layer in self.fixed_picks:
                # Producer-supplied selections retain their masked tail.
                ids = torch.nn.functional.pad(ids, (0, self.fixed_picks[layer] - count), value=-1)
            self.compress(layer, ratio, extra)
        prefix = f'kernel.sparse_attn.site.{self.layer}.attn.forward.call.0000.'
        self.put(prefix + 'input.0', self.get('q', 1, 1, 64, 512))
        self.put(prefix + 'input.1', kv.unsqueeze(0))
        self.put(prefix + 'input.2', self.tensors[self.block + 'sinks'])
        self.put(prefix + 'input.3', ids.view(1, 1, -1))
        self.put(prefix + 'output', self.get('output', 1, 1, 64, 512))

    def capture(self):
        x = self.tensors
        logits = x['logits'][self.row:self.row + 1]
        self.put('logits', logits)
        self.put('greedy_ids', logits.argmax(-1))
        self.put('module.engram_hash.call.0000.inputs.0', x['tokens'][self.row].long().view(1, 1))
        local = x['hashes'][self.row].view(1, 1, 2, 4) - torch.tensor([[0], [256]])
        self.put('module.engram_hash.call.0000.outputs', local)
        for port, field in [('inputs.0', 'input'), ('outputs', 'output')]:
            self.put('module.norm.call.0000.' + port, x['output_norm.weight.' + field][self.row].to(BF).view(1, 1, self.dim))
        self.capture_layers(range(8), 2)

    def capture_layers(self, layers, block_size):
        x = self.tensors
        scores = x['candidate_scores'][:, self.row:self.row + 1, :self.pos + 1].to(BF)
        positions = torch.arange(self.pos + 1)
        mask = positions // block_size == x['candidate_blocks'][:, self.row:self.row + 1]
        self.put('candidates.call.0000.scores', scores)
        self.put('candidates.call.0000.mask', mask)
        self.put('candidates.call.0000.indices', torch.where(mask, positions, -1))
        for layer in layers:
            self.block = f'blk.{layer}.'
            self.layer = f'layers.{layer}'
            module = f'module.{self.layer}.call.0000.'
            self.put(module + 'inputs.0', self.get('residual_in', 1, 1, 4, self.dim))
            self.put(module + 'outputs.0', self.get('residual_out', 1, 1, 4, self.dim))
            self.put(module + 'inputs.2', self.get('hc_attn.previous', 1, 1, 4, dtype=torch.float32))
            self.put(module + 'outputs.1', self.get('hc_ffn.next', 1, 1, 4, dtype=torch.float32))
            for part in ('attn', 'ffn'):
                self.norm(part + '_norm', part + '_norm', self.dim)
                prefix = f'kernel.hc_split_sinkhorn.site.{self.layer}.hc_{part}_fn.call.0000.'
                hc = f'hc_{part}.'
                for label, field in [('input.1', 'scale'), ('input.2', 'base')]:
                    self.put(prefix + label, x[self.block + hc + field])
                for label, field, shape in [('input.0', 'mixes', (24,)), ('output.0', 'next', (4,)),
                                             ('output.1', 'post', (4,)), ('output.2', 'comb', (4, 4))]:
                    self.put(prefix + label, self.get(hc + field, 1, 1, *shape, dtype=torch.float32))
            if layer in self.engram_layers:
                self.quant('engram.wkv.weight', 'engram_kv.weight', self.engram_width)
            self.attention(layer)
            self.ffn()


def reference(source, *, draft_rows=2):
    tensors = load_file(source.file('oracle.safetensors'))
    inventory = source.json('tensor-inventory.json')
    require(inventory.keys() == tensors.keys(), 'B3 inventory membership')
    for key, value in tensors.items():
        require(evidence.tensor_identity(value) == inventory[key], key)
    metadata = source.json('kernel-calls.json')
    calls = {k.split('.input.')[0] for k in tensors if '.kernel.' in k and '.input.' in k}
    require(calls == metadata['calls'].keys(), 'B3 call membership')
    weights = set()
    for call, attributes in metadata['calls'].items():
        if '.ffn.experts.' in call:
            rows = attributes['routed_token_rows']
            limit = draft_rows if '.site.mtp.' in call else 1
            require(rows and rows == sorted(set(rows)) and 0 <= rows[0] <= rows[-1] < limit, call)
            require('.token_rows.' + '_'.join(map(str, rows)) + '.' in call, call)
        if '_gemm.site.' in call:
            base = call.split('.site.')[1].split('.weight.')[0]
            expected = {'2': base + '.weight', '3': base + '.scale'}
            require(attributes['weight_inputs'] == expected, call)
            weights.update(expected.values())
    require(weights == metadata['weights'].keys(), 'B3 weight membership')
    return tensors


def compare(output, route, chunks, logits, reference, calibration, *, position=Position):
    actual, files, pairs = {}, {}, {}
    start = 0
    tokens = []
    for rows in chunks:
        path = output / f'{route}-{start}.safetensors'
        files[path.name] = digest(path)
        tensors = load_file(path)
        require(len(tensors['tokens']) == rows and torch.equal(tensors['logits'], logits[start:start + rows]), path)
        tokens.append(tensors['tokens'])
        planes = {k[:-6]: fp8(tensors, k[:-6]) for k in tensors if k.endswith('.codes')}
        for row in range(rows):
            position(actual, tensors, planes, start, row, pairs).capture()
        start += rows
    require(not pairs, 'incomplete final pair')
    actual['position.00000.teacher_forced.tokens'] = torch.cat(tokens).long().unsqueeze(0)
    require(actual.keys() == reference.keys(), f'{route}: inventory mismatch {sorted(actual.keys() ^ reference.keys())[:8]}')
    report = evidence.calibrate(reference, actual)
    require(report['accounting']['aligned_compatible_tensors'] == len(reference),
            f"{route}: shape/dtype mismatch {list(report['topology_disagreements']['shape_or_dtype_disagreements'])[:8]}")
    failures, changed = {}, {}
    for kind, fields in [('floating', ('bf16_rounding_units', 'max_absolute_error')),
                         ('encoded', ('different_bytes',)), ('decisions', ('different_elements',))]:
        for key, metrics in report[kind].items():
            if not any(metrics[f] for f in fields):
                continue
            changed[key] = metrics
            # Exact discrete and encoded equality is stricter than B6. An
            # uncalibrated conditional expert must match the baseline exactly.
            limits = calibration[kind].get(key, {})
            if kind != 'floating' or any(not math.isfinite(metrics[f]) or metrics[f] > limits.get(f, 0) for f in fields):
                failures[key] = {'actual': metrics, 'limits': limits}
    return {'files': files, 'tensors': len(actual), 'changed': changed, 'failures': failures,
            'passed': not failures, 'derived': ['pair pre-norm from captured KV and gate',
                                               'serial ring and index offsets from causal physical cache rows']}

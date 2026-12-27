"""Bounded ISTA operands for the authenticated official model's modules."""
from collections import OrderedDict
import math

import torch

from adr066_oracle import checkpoint, kernels
from . import arithmetic


class RowEmbedding(torch.nn.Module):
    """Decode only selected global rows; keep a bounded, block-local BF16 cache."""
    def __init__(self, reader, name, first, rows, width, cache_rows=256):
        super().__init__()
        self.reader, self.name = reader, name
        self.first, self.rows, self.width = first, rows, width
        self.cache_rows = cache_rows
        self.cache = OrderedDict()

    def forward(self, ids):
        kernels.require(ids.device.type == 'cpu' and ids.dtype == torch.int64, 'embedding requires CPU I64 IDs')
        unique, inverse = torch.unique(ids.flatten(), sorted=True, return_inverse=True)
        kernels.require(((unique >= 0) & (unique < self.rows)).all().item(), 'decoded embedding row out of range')
        selected = torch.empty((unique.numel(), self.width), dtype=torch.bfloat16)
        rows = unique.tolist()
        missing = []
        for index, row in enumerate(rows):
            if row in self.cache:
                selected[index].copy_(self.cache[row])
            else:
                missing.append(index)
        limit = (64 << 20) // (self.width * 4)
        kernels.require(limit > 0, 'embedding row exceeds bounded decoder transport')
        for start in range(0, len(missing), limit):
            slots = missing[start:start + limit]
            raw = self.reader.decode_selected_rows(self.name, [self.first + rows[i] for i in slots])
            selected.index_copy_(0, torch.tensor(slots, dtype=torch.int64),
                                 torch.from_numpy(raw).to(torch.bfloat16))
        for index, row in enumerate(rows):
            if row in self.cache:
                self.cache.move_to_end(row)
            elif index >= len(rows) - self.cache_rows:
                # A row view would retain the entire decoded batch; only the
                # bounded rows that survive this call need independent storage.
                self.cache[row] = selected[index].clone()
            if len(self.cache) > self.cache_rows:
                self.cache.popitem(last=False)
        return selected.index_select(0, inverse).reshape(*ids.shape, self.width)


class RoutedExpert(torch.nn.Module):
    """Decode selected experts lazily; reuse only within the bounded resident-block cache."""
    def __init__(self, weights, factory, shape, options, layer, expert):
        super().__init__()
        self.weights, self.factory = weights, factory
        self.shape, self.options = shape, options
        self.layer, self.expert = layer, expert

    def forward(self, x, weights=None):
        instance = self.weights.expert(self.factory, self.shape, self.options, self.layer, self.expert)
        return instance(x, weights)

    def materialize(self):
        """Caller owns this single decoded expert; do not populate the LRU."""
        return self.weights._materialize_expert(
            self.factory, self.shape, self.options, self.layer, self.expert)


class Weights:
    def __init__(self, reader, model, args, *, expert_cache_bytes):
        kernels.require(model.world_size == 1 and model.rank == 0, 'ISTA oracle requires one CPU rank')
        kernels.require(type(expert_cache_bytes) is int and expert_cache_bytes >= 0,
                        'decoded expert cache requires an explicit nonnegative byte budget')
        self.reader, self.model, self.args = reader, model, args
        self.expert_cache_bytes = expert_cache_bytes
        self._expert_cache = OrderedDict()
        self._expert_bytes = 0
        self.peak_expert_bytes = 0
        self._active_layer = None
        self.catalog = reader.catalog()
        self.names = {}
        for name, entry in self.catalog.items():
            if entry.official_name is not None:
                kernels.require(entry.official_name not in self.names, 'duplicate decoded official parameter role')
                self.names[entry.official_name] = name
        self.loaded = []

    def values(self, name, shape, expert=None):
        kernels.require(name in self.catalog, f'missing decoded tensor: {name}')
        entry = self.catalog[name]
        logical = entry.shape if expert is None else entry.shape[1:]
        if expert is None and name.endswith('.attn_output_a.weight') and len(logical) == 3:
            # GGUF stores the block-diagonal projection as [group, rank,
            # group_width]; official ColumnParallelLinear owns the same row
            # order as [group*rank, group_width], then views groups for einsum.
            expected = (self.args.o_groups, self.args.o_lora_rank,
                        self.args.n_heads * self.args.head_dim // self.args.o_groups)
            kernels.require(tuple(logical) == expected, f'grouped output projection shape differs: {name}')
            logical = (logical[0] * logical[1], logical[2])
        kernels.require(tuple(logical) == tuple(shape), f'decoded tensor shape differs: {name}')
        rows = math.prod(shape[:-1]) if len(shape) > 1 else 1
        chunk_rows = (64 << 20) // (shape[-1] * 4)
        kernels.require(chunk_rows > 0, f'decoded row exceeds bounded transport: {name}')
        self.loaded.append({'name': name, 'expert': expert, 'rows': rows})
        if rows <= chunk_rows:
            return torch.from_numpy(self.reader.decode_rows(name, 0, rows, expert=expert)).reshape(shape)
        result = torch.empty((rows, shape[-1]), dtype=torch.float32)
        for first in range(0, rows, chunk_rows):
            count = min(chunk_rows, rows - first)
            raw = self.reader.decode_rows(name, first, count, expert=expert)
            result[first:first + count].copy_(torch.from_numpy(raw))
        return result.reshape(shape)

    def named_values(self, official, shape):
        kernels.require(official in self.names, f'missing decoded official role: {official}')
        return self.values(self.names[official], shape)

    @staticmethod
    def put(module, name, values, source_dtype):
        parent, _, key = name.rpartition('.')
        target = module.get_submodule(parent) if parent else module
        setattr(target, key, arithmetic.parameter(values, source_dtype))

    def bind(self, module, prefix):
        for name, shell in list(module.named_parameters()):
            # Encoded-weight scale tensors do not describe the independently
            # decoded operands and must never be applied for a second time.
            if name.endswith('.scale') or name == 'scale':
                continue
            kernels.require(shell.dtype in (torch.bfloat16, torch.float32, torch.float8_e4m3fn),
                            f'unexpected dense source class: {prefix + name}')
            self.put(module, name, self.named_values(prefix + name, shell.shape), shell.dtype)
        for part in module.modules():
            if isinstance(part, self.model.Linear):
                part.register_parameter('scale', None)

    def bind_expert(self, module, layer, expert):
        for projection, role in (('w1', 'gate'), ('w2', 'down'), ('w3', 'up')):
            part = getattr(module, projection)
            kernels.require(part.weight.dtype == torch.float4_e2m1fn_x2,
                            'routed expert source is not FP4')
            shape = (part.out_features, part.in_features)
            name = f'blk.{layer}.ffn_{role}_exps.weight'
            part.weight = arithmetic.parameter(self.values(name, shape, expert), part.weight.dtype)
            part.register_parameter('scale', None)

    def release_block(self):
        self._expert_cache.clear()
        self._expert_bytes = 0
        self._active_layer = None

    def expert(self, factory, shape, options, layer, index):
        kernels.require(layer == self._active_layer, 'expert used outside its resident block')
        cached = self._expert_cache.pop(index, None)
        if cached is not None:
            self._expert_cache[index] = cached
            return cached
        size = sum(math.prod(self.catalog[f'blk.{layer}.ffn_{role}_exps.weight'].shape[1:]) * 4
                   for role in ('gate', 'down', 'up'))
        if size <= self.expert_cache_bytes:
            while self._expert_bytes + size > self.expert_cache_bytes:
                self._expert_cache.popitem(last=False)
                self._expert_bytes -= size
        instance = self._materialize_expert(factory, shape, options, layer, index)
        if size <= self.expert_cache_bytes:
            self._expert_cache[index] = instance
            self._expert_bytes += size
            self.peak_expert_bytes = max(self.peak_expert_bytes, self._expert_bytes)
        return instance

    def _materialize_expert(self, factory, shape, options, layer, index):
        kernels.require(layer == self._active_layer, 'expert used outside its resident block')
        with torch.device('meta'), checkpoint.parameter_allocation():
            instance = factory(*shape, **options).eval()
        self.bind_expert(instance, layer, index)
        return instance

    def embedding(self):
        name = self.names.get('embed.weight')
        kernels.require(name is not None and self.catalog[name].shape == (self.args.vocab_size, self.args.dim),
                        'decoded vocabulary embedding geometry differs')
        return RowEmbedding(self.reader, name, 0, self.args.vocab_size, self.args.dim)

    def block(self, layer, layout):
        self.release_block()
        self._active_layer = layer
        model = self.model
        original_expert, original_table = model.Expert, model.ParallelEngramEmbedding
        count = 0

        def expert(*shape, **options):
            nonlocal count
            if options.get('dtype') != torch.float4_e2m1fn_x2:
                return original_expert(*shape, **options)
            result = RoutedExpert(self, original_expert, shape, options, layer, count)
            count += 1
            return result

        def table(*shape):
            with torch.device('meta'):
                return original_table(*shape)

        model.Expert, model.ParallelEngramEmbedding = expert, table
        try:
            with checkpoint.parameter_allocation():
                block = model.Block(layer, self.args, layout).eval()
        finally:
            model.Expert, model.ParallelEngramEmbedding = original_expert, original_table
        kernels.require(count == self.args.get_moe_config(layer)[0], 'routed expert construction differs')
        if block.engram is not None:
            gate_name = f'blk.{layer}.engram_gate.weight'
            product = self.values(gate_name, (self.args.hc_mult, self.args.dim))
            arithmetic.bind_gate_product(block.engram, product)
            # The fused product is already bound. Do not ask dense binding to
            # invent official q/k factors or reload it under a different role.
            product = block.engram._parameters.pop('_adr066_gate_product')
            del block.engram.embed
            self.bind(block, f'layers.{layer}.')
            block.engram.register_parameter('_adr066_gate_product', product)
            entry = self.catalog['per_layer_token_embd.weight']
            partitions = {part[0]: part[1:] for part in entry.partitions}
            kernels.require(layer in partitions, 'missing decoded Engram partition')
            first, rows = partitions[layer]
            kernels.require(rows == layout.num_embeddings[layout.layer_ids.index(layer)],
                            'decoded Engram partition geometry differs')
            block.engram.embed = RowEmbedding(self.reader, entry.name, first, rows, layout.head_dim)
        else:
            self.bind(block, f'layers.{layer}.')
        return block

    def head(self):
        with torch.device('meta'):
            norm = self.model.RMSNorm(self.args.dim, self.args.norm_eps)
            head = self.model.ParallelHead(self.args.vocab_size, self.args.dim,
                                           self.args.norm_eps, self.args.hc_eps)
        self.bind(norm, 'norm.')
        self.bind(head, 'head.')
        return norm, head

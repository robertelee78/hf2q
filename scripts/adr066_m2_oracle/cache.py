"""Avoid copying the complete compressed history for each official scalar query."""
import ast
from dataclasses import dataclass
import inspect
import textwrap
import types

import torch

from adr066_oracle import kernels


@dataclass(frozen=True)
class CachePair:
    window: torch.Tensor
    compressed: torch.Tensor


def sparse_query(q, pair, sink, indices, scale, sparse):
    """Gather the same ordered slots, then run the unchanged P-5 sparse reduction."""
    left, right = pair.window, pair.compressed
    kernels.require(q.shape[:2] == (1, 1) and indices.shape[:2] == (1, 1),
                    'bounded cache join requires one batch and one query')
    kernels.require(left.ndim == right.ndim == 3 and left.shape[0] == right.shape[0] == 1
                    and left.shape[2] == right.shape[2] == q.shape[-1]
                    and left.dtype == right.dtype == q.dtype == torch.bfloat16
                    and left.device.type == right.device.type == q.device.type == 'cpu',
                    'bounded cache operands differ')
    width = left.shape[1] + right.shape[1]
    kernels.require(indices.dtype == torch.int32 and
                    ((indices >= -1) & (indices < width)).all().item(),
                    'attention index outside logical joined cache')
    ids = indices[0, 0].long()
    selected = torch.zeros((1, ids.numel(), q.shape[-1]), dtype=q.dtype)
    for source, mask, offset in ((left, (ids >= 0) & (ids < left.shape[1]), 0),
                                 (right, ids >= left.shape[1], left.shape[1])):
        slots = torch.where(mask)[0]
        if slots.numel():
            selected[0].index_copy_(0, slots, source[0].index_select(0, ids[slots] - offset))
    remapped = torch.arange(ids.numel(), dtype=torch.int32).reshape(1, 1, -1)
    remapped.masked_fill_(indices < 0, -1)
    return sparse(q, selected, sink, remapped, scale)


def bind_attention(attention, model):
    """Replace only the official KV concatenation, not its values or arithmetic.

    Attention's native scalar forward still performs its RoPE, quantization,
    producer cache/index updates and projection. Only the temporary joined KV
    representation changes; the unchanged sparse kernel receives exactly the
    same ordered values/invalid slots and reduction tiles.
    """
    original = attention.forward.__func__
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    expected = ast.parse('kv = torch.cat([kv, compress_kv], dim=1)').body[0]
    matches = [node for node in ast.walk(tree)
               if isinstance(node, ast.Assign) and
               ast.dump(node, include_attributes=False) == ast.dump(expected, include_attributes=False)]
    kernels.require(len(matches) == 1, 'official joined-KV boundary changed')
    matches[0].value = ast.Call(func=ast.Name(id='_adr066_cache_pair', ctx=ast.Load()),
                               args=[ast.Name(id='kv', ctx=ast.Load()),
                                     ast.Name(id='compress_kv', ctx=ast.Load())], keywords=[])
    ast.fix_missing_locations(tree)

    def sparse(q, kv, sink, indices, scale):
        if isinstance(kv, CachePair):
            return sparse_query(q, kv, sink, indices, scale, model.sparse_attn)
        return model.sparse_attn(q, kv, sink, indices, scale)

    namespace = dict(original.__globals__, _adr066_cache_pair=CachePair, sparse_attn=sparse)
    exec(compile(tree, '<adr066-bounded-kv-join>', 'exec'), namespace)
    attention.forward = types.MethodType(namespace[original.__name__], attention)

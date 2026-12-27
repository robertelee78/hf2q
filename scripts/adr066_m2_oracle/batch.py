"""Explicit source bindings for canonical slots and full-key query slices.

Use inside arithmetic.arithmetic(model, kernel). Cache writes, RoPE, original
projections, fake quantization and layer order remain the authenticated source.
These bindings are candidate acceleration, not an independent acceptance verdict.
"""
import ast
import json
from pathlib import Path
import textwrap
import types

import numpy as np
import torch

from adr066_oracle import kernels
from .index import iter_rows, query_rows_for_budget
from .packing import pack
from .stream import SelectionStream


def _tree(function):
    import inspect
    return ast.parse(textwrap.dedent(inspect.getsource(function)))


def _install(instance, original, tree, **namespace):
    ast.fix_missing_locations(tree)
    scope = dict(original.__globals__, **namespace)
    exec(compile(tree, '<adr066-m2-canonical-prefix>', 'exec'), scope)
    instance.forward = types.MethodType(scope[original.__name__], instance)


def bind_attention(attention, model, args, *, observer=None):
    """Keep original prefix cache construction; change only sparse slot packing.

    The physical prefix KV and logical scalar ring addresses are distinct and
    both observable. First-query compressed keys follow its ONE window slot;
    later queries retain the source's complete ring including leading invalids.
    """
    original = type(attention).forward
    tree = _tree(original)
    expected = ast.parse('o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)').body[0]
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.Assign) and
               ast.dump(node, include_attributes=False) == ast.dump(expected, include_attributes=False)]
    kernels.require(len(matches) == 1, 'source sparse-attention boundary changed')
    matches[0].value = ast.Call(
        func=ast.Name(id='_adr066_prefix_sparse', ctx=ast.Load()),
        args=[ast.Name(id=name, ctx=ast.Load()) for name in ('q', 'kv')] +
             [ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()), attr='attn_sink', ctx=ast.Load()),
              ast.Name(id='topk_idxs', ctx=ast.Load()),
              ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()), attr='softmax_scale', ctx=ast.Load()),
              ast.Name(id='start_pos', ctx=ast.Load())], keywords=[])

    @torch.inference_mode()
    def prefix_sparse(q, kv, sink, indices, scale, start_pos):
        length = q.shape[1]
        if length == 1:
            return model.sparse_attn(q, kv, sink, indices, scale)
        kernels.require(start_pos == 0 and q.shape[0] == 1,
                        'canonical prefix requires start zero and one batch')
        result = torch.empty_like(q)
        for p in range(length):
            row = pack(indices[:, p:p + 1], query_position=p, prefix_tokens=length,
                       window_size=attention.window_size, compress_ratio=attention.compress_ratio,
                       index_topk=args.index_topk)
            if observer is not None:
                observer('sparse.canonical_slots', p, p + 1, row.canonical)
                observer('sparse.physical_slots', p, p + 1, row.physical)
            result[:, p:p + 1].copy_(model.sparse_attn(q[:, p:p + 1], kv, sink, row.physical, scale))
        return result

    _install(attention, original, tree, _adr066_prefix_sparse=prefix_sparse)


class CandidateRows:
    """Full source candidate rows on disk, including pinned future-block bits.

    The caller's ExitStack owns the held stream lifetime. Physical full-key
    masks are not reconstructed from their visible prefix or candidate policy.
    """
    def __init__(self, stream, directory, binding, length, width, manifest):
        self.stream, self.directory, self.binding = stream, Path(directory), binding
        self.length, self.width, self.manifest = length, width, manifest

    def __call__(self, first, stop, width):
        kernels.require(type(first) is type(stop) is type(width) is int and
                        0 <= first < stop <= self.length and width == self.width,
                        'candidate query/key geometry differs from producer')
        rows = [self.stream.read_candidates(p) for p in range(first, stop)]
        return torch.from_numpy(np.concatenate(rows, axis=1))

    def record(self):
        return json.loads(json.dumps(dict(directory=str(self.directory), binding=self.binding,
                                          length=self.length, width=self.width, manifest=self.manifest)))

    @classmethod
    def open(cls, record, resources):
        stream = resources.enter_context(SelectionStream.open(record['directory'], binding=record['binding']))
        kernels.require(stream.manifest() == record['manifest'] and
                        record['manifest']['candidate_width'] == 'full' and
                        record['width'] == record['manifest']['length'] // record['manifest']['ratio'] and
                        record['length'] == record['manifest']['length'], 'candidate record geometry differs')
        return cls(stream, record['directory'], record['binding'], record['length'],
                   record['width'], record['manifest'])


def bind_indexer(indexer, model, *, kernel, query_byte_budget, resources,
                 candidate_directory=None, binding=None, observer=None):
    """Replace only Indexer.forward's score/selection tail, never its key update.

    Projections, RoPE, fake quantization, source owner caches and source order
    before the score step execute unchanged. Every slice scores ALL keys.
    Source candidate masks are persisted at full physical key width; this
    includes the pinned partial block's future bits, even though causality
    prevents them from selecting unreachable keys.
    """
    kernels.require(model.world_size == 1 and model.rank == 0, 'index slices require one rank')
    original = type(indexer).forward
    tree = _tree(original)
    function = tree.body[0]
    expected = ast.parse('index_score = torch.einsum("bshd,btd->bsht", q, index_k)').body[0]
    points = [i for i, node in enumerate(function.body) if
              ast.dump(node, include_attributes=False) == ast.dump(expected, include_attributes=False)]
    kernels.require(len(points) == 1 and isinstance(function.body[-1], ast.Return),
                    'source index score/selection boundary changed')
    function.body[points[0]:] = ast.parse(
        'return _adr066_index_rows(self, q, index_k, weights, start_pos, offset)').body

    @torch.inference_mode()
    def score_rows(owner, q, index_k, weights, start_pos, offset):
        length, width = q.shape[1], index_k.shape[1]
        block_size = owner.candidate_block_size if owner.is_candidate_source else 1
        query_rows = query_rows_for_budget(width, q.shape[2], query_byte_budget, length,
                                            candidate_block_size=block_size)
        owner._adr066_query_plan = dict(query_rows=query_rows, query_byte_budget=query_byte_budget,
                                       full_key_width=width, query_count=length,
                                       candidate_block_size=block_size,
                                       reservation='logical tensors only; resident/allocator workspace excluded')
        result = torch.empty((1, length, min(owner.index_topk, width)), dtype=torch.int32)
        candidates = None if owner.is_candidate_source else model.shared_attn.candidates
        stream = None
        if owner.is_candidate_source:
            kernels.require(start_pos == 0 and candidate_directory is not None and binding is not None,
                            'prefix candidate producer requires a fresh bound stream directory')
            stream = resources.enter_context(SelectionStream.create(
                candidate_directory, length=length, topk=owner.index_topk, ratio=owner.compress_ratio,
                has_candidates=True, binding=binding, candidate_width='full'))
        for rows in iter_rows(owner, model, q, index_k, weights, start_pos=start_pos, offset=offset,
                              kernel=kernel, query_rows=query_rows, candidates=candidates, observer=observer):
            result[:, rows.first:rows.stop].copy_(rows.topk)
            if stream is not None:
                for local, p in enumerate(range(rows.first, rows.stop)):
                    visible = (p + 1) // owner.compress_ratio
                    count = min(owner.index_topk, visible)
                    kernels.require((rows.topk[:, local:local + 1, count:] == -1).all().item(),
                                    'source global top-k padding is not unreachable')
                    stream.write(p, rows.topk[:, local:local + 1, :count],
                                 rows.candidates[:, local:local + 1])
        if stream is not None:
            manifest = stream.finalize()
            model.shared_attn.candidates = CandidateRows(stream, candidate_directory, binding,
                                                        length, width, manifest)
        return result

    _install(indexer, original, tree, _adr066_index_rows=score_rows)
